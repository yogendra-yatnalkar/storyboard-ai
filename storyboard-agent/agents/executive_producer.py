"""ExecutiveProducerAgent for Storyboard AI v2.

Runs on ``gemini-4-helium`` with ``thinking_level="medium"``.
Responsibilities:
1. Dynamically plans sequential vs. parallel ``execution_group`` dispatch across
   approved scenes, honoring per-scene ``use_prev_scene_ref`` visual continuity
   dependencies (scenes requiring the prior scene's final panel frame execute
   sequentially after their predecessor; independent scenes in the same
   ``execution_group`` run in parallel up to ``max_parallel_scenes`` via
   ``core.run_context.submit_in_current_context``).
2. Persists resumable ``manifest.json`` checkpoints atomically after EVERY scene,
   and skips already-completed scenes on resume.
3. Enforces configured budget warnings (``warn_at_usd``) and optional hard caps
   (``max_run_usd`` when ``enforce_hard_cap=True``).
"""

from __future__ import annotations

import inspect
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence

from google.adk import Agent, Context
from pydantic import BaseModel, Field

from agents.av_sync_agent import create_av_sync_agent
from agents.motion_director import (
    annotate_scenes_with_motion_plan,
    create_motion_director_agent,
    plan_video_motion_tiers,
)
from agents.scene_producer import SceneProductionResult, create_scene_producer_agent, produce_scene
from core.config import StoryboardConfig, get_default_config
from core.cost_engine import BudgetExceededError, attribution_scope, get_current_ledger
from core.manifest import (
    BudgetStatus,
    RunManifest,
    SceneManifestEntry,
    load_manifest,
    save_manifest,
)
from core.model_registry import get_model_registry
from core.run_context import (
    get_current_config,
    get_current_run_context,
    submit_in_current_context,
)
from tools import utils
from tools.adk_tools import (
    concat_videos,
    estimate_plan_cost,
    save_manifest_checkpoint,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dispatch & Execution Result Schemas
# ---------------------------------------------------------------------------


class ExecutionBatch(BaseModel):
    """A single scheduled execution wave (either sequential or parallel)."""

    batch_index: int
    execution_group: int
    mode: Literal["sequential", "parallel"]
    scene_numbers: List[int]
    uses_prev_scene_ref: Dict[int, bool] = Field(default_factory=dict)
    reason: str = ""


class ExecutionSchedule(BaseModel):
    """Full dynamic dispatch plan produced by ``ExecutiveProducerAgent``."""

    max_parallel_scenes: int
    batches: List[ExecutionBatch] = Field(default_factory=list)


class ExecutiveProductionResult(BaseModel):
    """Aggregate outcome across all scenes orchestrated by ``ExecutiveProducerAgent``."""

    status: Literal["completed", "partial", "budget_halted", "failed"] = "completed"
    schedule: ExecutionSchedule
    completed_part_videos: List[str] = Field(default_factory=list)
    scene_results: List[SceneProductionResult] = Field(default_factory=list)
    skipped_resumed_scenes: List[int] = Field(default_factory=list)
    missing_scene_numbers: List[int] = Field(default_factory=list)
    manifest_path: Optional[str] = None
    budget_warning_triggered: bool = False
    budget_halted: bool = False
    error: Optional[str] = None


def _resolve_cfg(config: Optional[StoryboardConfig] = None) -> StoryboardConfig:
    if config is not None:
        return config
    try:
        return get_current_config()
    except Exception:  # pylint: disable=broad-exception-caught
        return get_default_config()


# ---------------------------------------------------------------------------
# Dynamic Parallel vs Sequential Batch Scheduler
# ---------------------------------------------------------------------------


def build_execution_schedule(
    scenes: Sequence[Dict[str, Any]],
    *,
    max_parallel_scenes: Optional[int] = None,
    config: Optional[StoryboardConfig] = None,
) -> ExecutionSchedule:
    """Dynamically partition scenes into sequential and parallel execution waves.

    Invariants:
    - Any scene with ``use_prev_scene_ref=True`` depends on the immediately
      preceding scene's final panel frame, so it MUST NOT execute in the same
      parallel wave as its predecessor.
    - Consecutive independent scenes sharing the same ``execution_group`` with
      ``use_prev_scene_ref=False`` are batched into parallel waves capped at
      ``max_parallel_scenes``.
    """
    cfg = _resolve_cfg(config)
    max_workers = max(
        1,
        int(max_parallel_scenes)
        if max_parallel_scenes is not None
        else int(cfg.execution.parallel_batch_size),
    )

    ordered = sorted(scenes, key=lambda s: int(s.get("part_number") or 0))
    batches: List[ExecutionBatch] = []

    idx = 0
    while idx < len(ordered):
        scene = ordered[idx]
        p_num = int(scene.get("part_number") or (idx + 1))
        group_id = int(scene.get("execution_group") or p_num)
        needs_prev = bool(scene.get("use_prev_scene_ref", False))

        if needs_prev or max_workers == 1:
            batches.append(
                ExecutionBatch(
                    batch_index=len(batches) + 1,
                    execution_group=group_id,
                    mode="sequential",
                    scene_numbers=[p_num],
                    uses_prev_scene_ref={p_num: needs_prev},
                    reason=(
                        "Requires previous scene's final panel frame for visual continuity."
                        if needs_prev
                        else "max_parallel_scenes == 1."
                    ),
                )
            )
            idx += 1
            continue

        # Collect consecutive independent scenes in the same execution_group
        wave_nums = [p_num]
        wave_flags = {p_num: False}
        next_idx = idx + 1
        while next_idx < len(ordered) and len(wave_nums) < max_workers:
            nxt = ordered[next_idx]
            nxt_num = int(nxt.get("part_number") or (next_idx + 1))
            nxt_group = int(nxt.get("execution_group") or nxt_num)
            nxt_needs_prev = bool(nxt.get("use_prev_scene_ref", False))
            if nxt_group == group_id and not nxt_needs_prev:
                wave_nums.append(nxt_num)
                wave_flags[nxt_num] = False
                next_idx += 1
            else:
                break

        mode: Literal["sequential", "parallel"] = "parallel" if len(wave_nums) > 1 else "sequential"
        batches.append(
            ExecutionBatch(
                batch_index=len(batches) + 1,
                execution_group=group_id,
                mode=mode,
                scene_numbers=wave_nums,
                uses_prev_scene_ref=wave_flags,
                reason=(
                    f"Independent scenes in execution_group={group_id}; dispatching up to {max_workers} in parallel."
                    if mode == "parallel"
                    else f"Single scene in execution_group={group_id}."
                ),
            )
        )
        idx = next_idx

    return ExecutionSchedule(max_parallel_scenes=max_workers, batches=batches)


# ---------------------------------------------------------------------------
# Manifest Checkpointing & Budget Enforcement Helpers
# ---------------------------------------------------------------------------


def _load_or_init_manifest(
    manifest_path: Path,
    *,
    title: str,
    target_language: str,
    script_editable: bool,
    audio_locked: bool,
    scenes: Sequence[Dict[str, Any]],
    cfg: StoryboardConfig,
) -> RunManifest:
    if manifest_path.is_file():
        manifest = load_manifest(manifest_path)
        if scenes and "planned_scenes" not in manifest.config_snapshot:
            manifest.config_snapshot = dict(manifest.config_snapshot)
            manifest.config_snapshot["planned_scenes"] = list(scenes)
        return manifest

    run_ctx = get_current_run_context()
    run_id = run_ctx.run_id if run_ctx is not None else "run"
    snapshot = cfg.safe_dump()
    snapshot["planned_scenes"] = list(scenes)
    return RunManifest(
        run_id=run_id,
        title=title,
        status="producing",
        source_language=cfg.language.default_language,
        target_language=target_language,
        audio_locked=audio_locked,
        script_editable=script_editable,
        models_used={
            "director": cfg.models.director,
            "subagent": cfg.models.subagent,
            "image_gen": cfg.models.image_gen,
            "tts": cfg.models.tts,
            "transcribe": cfg.models.transcribe,
            "video_gen": cfg.models.video_gen,
            "bgm": cfg.models.bgm,
        },
        config_snapshot=snapshot,
        total_scenes=len(scenes),
    )


def _checkpoint_scene_to_manifest(
    manifest: RunManifest,
    manifest_path: Path,
    scene_entry: SceneManifestEntry,
) -> RunManifest:
    updated_scenes = [s for s in manifest.scenes if s.scene_id != scene_entry.scene_id]
    updated_scenes.append(scene_entry)
    updated_scenes.sort(key=lambda s: s.scene_number)
    manifest.scenes = updated_scenes
    manifest.total_scenes = max(manifest.total_scenes, len(updated_scenes))
    manifest.total_subscenes = sum(len(s.subscenes) for s in updated_scenes)
    manifest.status = "producing"
    manifest.artifacts.manifest_path = str(manifest_path)
    save_manifest(manifest, manifest_path)
    return manifest


def _check_budget_guardrails(cfg: StoryboardConfig) -> BudgetStatus:
    ledger = get_current_ledger()
    if ledger is None:
        return BudgetStatus(
            warn_at_usd=cfg.budget.warn_at_usd,
            max_run_usd=cfg.budget.max_run_usd,
            enforce_hard_cap=cfg.budget.enforce_hard_cap,
        )
    status = ledger.check_budget(raise_on_hard_cap=cfg.budget.enforce_hard_cap)
    if status.warning_triggered:
        logger.warning(
            "[ExecutiveProducer] Spend ($%.4f) crossed warn_at_usd ($%.2f).",
            ledger.total_cost_usd,
            cfg.budget.warn_at_usd,
        )
    return status


# ---------------------------------------------------------------------------
# Primary Execution Orchestrator
# ---------------------------------------------------------------------------


def execute_production_plan(
    scenes: Sequence[Dict[str, Any]],
    *,
    title: str = "Storyboard AI",
    target_language: str = "english",
    script_editable: bool = True,
    audio_locked: bool = False,
    master_audio_path: Optional[str] = None,
    max_parallel_scenes: Optional[int] = None,
    max_grid_retries: int = 2,
    keep_intermediates: bool = False,
    resume_completed_scenes: bool = True,
    output_dir: Optional[str] = None,
    config: Optional[StoryboardConfig] = None,
    state: Optional[Dict[str, Any]] = None,
    scene_runner: Optional[Callable[..., SceneProductionResult]] = None,
) -> ExecutiveProductionResult:
    """Orchestrate multi-scene production with dynamic batching, checkpoints, and budget guards."""
    cfg = _resolve_cfg(config)
    run_ctx = get_current_run_context()
    eff_output_dir = Path(
        output_dir
        or (str(run_ctx.output_dir) if run_ctx is not None else utils.get_output_dir())
    )
    eff_output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = eff_output_dir / "manifest.json"

    # RV4 MotionDirectorAgent: allocate selective Omni Hero (720p) / Action (360p) vs SB.* code_animation
    # globally across the entire video respecting max_omni_ratio, clip caps & budget!
    motion_plan = plan_video_motion_tiers(scenes, config=cfg)
    annotated_scenes = annotate_scenes_with_motion_plan(scenes, motion_plan)
    if state is not None:
        state["motion_directive_plan"] = motion_plan.model_dump(mode="json")

    schedule = build_execution_schedule(
        annotated_scenes,
        max_parallel_scenes=max_parallel_scenes,
        config=cfg,
    )
    scene_by_num = {int(s.get("part_number") or (i + 1)): s for i, s in enumerate(annotated_scenes)}

    manifest = _load_or_init_manifest(
        manifest_path,
        title=title,
        target_language=target_language,
        script_editable=script_editable,
        audio_locked=audio_locked,
        scenes=annotated_scenes,
        cfg=cfg,
    )
    save_manifest(manifest, manifest_path)

    existing_completed: Dict[int, SceneManifestEntry] = {}
    if resume_completed_scenes:
        for entry in manifest.scenes:
            if (
                entry.status == "completed"
                and entry.scene_video_path
                and os.path.isfile(entry.scene_video_path)
            ):
                existing_completed[entry.scene_number] = entry

    runner_fn = scene_runner or produce_scene
    results_by_num: Dict[int, SceneProductionResult] = {}
    last_panel_by_num: Dict[int, Optional[str]] = {}
    skipped_resumed: List[int] = []
    budget_warned = False
    cost_report_path = eff_output_dir / "cost_report.json"

    def _persist_cost_and_manifest() -> None:
        ledger = get_current_ledger()
        if ledger is not None:
            try:
                ledger.save_report(cost_report_path)
            except OSError as save_exc:
                logger.warning("Failed persisting cost_report.json: %s", save_exc)
        try:
            manifest.artifacts.manifest_path = str(manifest_path)
            if cost_report_path.is_file():
                manifest.artifacts.cost_report_path = str(cost_report_path)
            save_manifest(manifest, manifest_path)
        except OSError as save_exc:
            logger.warning("Failed persisting manifest.json: %s", save_exc)

    def _is_scene_complete(res: Optional[SceneProductionResult]) -> bool:
        return bool(
            res is not None
            and res.status == "completed"
            and res.part_clean_video_path
            and os.path.exists(res.part_clean_video_path)
        )

    def _runner_accepts_skip_web_refs(runner_callable: Callable[..., Any]) -> bool:
        try:
            sig = inspect.signature(runner_callable)
            if "skip_web_refs" in sig.parameters:
                return True
            return any(
                param.kind == inspect.Parameter.VAR_KEYWORD
                for param in sig.parameters.values()
            )
        except (TypeError, ValueError):
            return False

    def _compute_missing_scene_numbers() -> List[int]:
        return [
            num
            for num in sorted(scene_by_num)
            if not _is_scene_complete(results_by_num.get(num))
        ]

    def _build_budget_halted_result(exc: BudgetExceededError) -> ExecutiveProductionResult:
        manifest.status = "failed"
        manifest.error_message = str(exc)
        completed_so_far = [
            results_by_num[n].part_clean_video_path
            for n in sorted(results_by_num)
            if results_by_num[n].part_clean_video_path
        ]
        missing_so_far = _compute_missing_scene_numbers()
        if state is not None:
            state["completed_part_videos"] = completed_so_far
            state["missing_scene_numbers"] = missing_so_far
            state["execution_schedule"] = schedule.model_dump(mode="json")
            state["manifest_path"] = str(manifest_path)
        return ExecutiveProductionResult(
            status="budget_halted",
            schedule=schedule,
            completed_part_videos=completed_so_far,
            scene_results=[results_by_num[n] for n in sorted(results_by_num)],
            skipped_resumed_scenes=skipped_resumed,
            missing_scene_numbers=missing_so_far,
            manifest_path=str(manifest_path),
            budget_warning_triggered=True,
            budget_halted=True,
            error=str(exc),
        )

    with attribution_scope(agent_name="ExecutiveProducerAgent"):
        try:
            for batch in schedule.batches:
                # Budget check before dispatching each execution wave
                try:
                    b_status = _check_budget_guardrails(cfg)
                    if b_status.warning_triggered:
                        budget_warned = True
                except BudgetExceededError as exc:
                    return _build_budget_halted_result(exc)

                # Separate resumed scenes from pending scenes in this wave
                pending_nums: List[int] = []
                for p_num in batch.scene_numbers:
                    if p_num in existing_completed:
                        entry = existing_completed[p_num]
                        skipped_resumed.append(p_num)
                        resumed_panel = (
                            entry.subscenes[-1].panel_image_path if entry.subscenes else None
                        )
                        last_panel_by_num[p_num] = resumed_panel
                        results_by_num[p_num] = SceneProductionResult(
                            part_number=p_num,
                            scene_id=entry.scene_id,
                            status="completed",
                            references_used=list(entry.reference_image_paths),
                            grid_image_path=entry.grid_image_path,
                            part_clean_video_path=entry.scene_video_path,
                            duration_seconds=entry.duration_seconds,
                            last_panel_path=resumed_panel,
                        )
                    else:
                        pending_nums.append(p_num)

                if not pending_nums:
                    continue

                if batch.mode == "parallel" and len(pending_nums) > 1:
                    workers = min(schedule.max_parallel_scenes, len(pending_nums))
                    with ThreadPoolExecutor(max_workers=workers) as executor:
                        futures = {}
                        for p_num in pending_nums:
                            sc_plan = scene_by_num[p_num]
                            fut = submit_in_current_context(
                                executor,
                                runner_fn,
                                sc_plan,
                                target_language=target_language,
                                script_editable=script_editable,
                                audio_locked=audio_locked,
                                master_audio_path=master_audio_path,
                                prev_scene_ref=None,
                                max_grid_retries=max_grid_retries,
                                keep_intermediates=keep_intermediates,
                                config=cfg,
                                state=state,
                            )
                            futures[p_num] = fut

                        for p_num in pending_nums:
                            sc_res = futures[p_num].result()
                            results_by_num[p_num] = sc_res
                            last_panel_by_num[p_num] = sc_res.last_panel_path
                            entry = sc_res.to_manifest_entry(scene_by_num[p_num])
                            manifest = _checkpoint_scene_to_manifest(manifest, manifest_path, entry)
                else:
                    for p_num in pending_nums:
                        sc_plan = scene_by_num[p_num]
                        use_prev = bool(batch.uses_prev_scene_ref.get(p_num, False))
                        prev_ref = last_panel_by_num.get(p_num - 1) if use_prev else None
                        sc_res = runner_fn(
                            sc_plan,
                            target_language=target_language,
                            script_editable=script_editable,
                            audio_locked=audio_locked,
                            master_audio_path=master_audio_path,
                            prev_scene_ref=prev_ref,
                            max_grid_retries=max_grid_retries,
                            keep_intermediates=keep_intermediates,
                            config=cfg,
                            state=state,
                        )
                        results_by_num[p_num] = sc_res
                        last_panel_by_num[p_num] = sc_res.last_panel_path
                        entry = sc_res.to_manifest_entry(sc_plan)
                        manifest = _checkpoint_scene_to_manifest(manifest, manifest_path, entry)

            # RV5 Automatic Sequential Recovery Pass: retry any failed scenes once with skip_web_refs=True
            failed_nums = _compute_missing_scene_numbers()
            if failed_nums:
                logger.warning(
                    "[ExecutiveProducer] Running 1 automatic sequential recovery pass "
                    "(skip_web_refs=True) for failed scene(s): %s",
                    failed_nums,
                )
                pass_skip_flag = _runner_accepts_skip_web_refs(runner_fn)
                for p_num in failed_nums:
                    try:
                        rec_budget = _check_budget_guardrails(cfg)
                        if rec_budget.warning_triggered:
                            budget_warned = True
                    except BudgetExceededError as exc:
                        return _build_budget_halted_result(exc)

                    sc_plan = scene_by_num[p_num]
                    use_prev = bool(sc_plan.get("use_prev_scene_ref", False))
                    prev_ref = last_panel_by_num.get(p_num - 1) if use_prev else None
                    rec_kwargs: Dict[str, Any] = {
                        "target_language": target_language,
                        "script_editable": script_editable,
                        "audio_locked": audio_locked,
                        "master_audio_path": master_audio_path,
                        "prev_scene_ref": prev_ref,
                        "max_grid_retries": max_grid_retries,
                        "keep_intermediates": keep_intermediates,
                        "config": cfg,
                        "state": state,
                    }
                    if pass_skip_flag:
                        rec_kwargs["skip_web_refs"] = True
                    sc_res = runner_fn(sc_plan, **rec_kwargs)
                    results_by_num[p_num] = sc_res
                    last_panel_by_num[p_num] = sc_res.last_panel_path
                    entry = sc_res.to_manifest_entry(sc_plan)
                    manifest = _checkpoint_scene_to_manifest(manifest, manifest_path, entry)

            # Final post-batch budget guardrail check (handled cleanly without crashing!)
            try:
                post_status = _check_budget_guardrails(cfg)
                if post_status.warning_triggered:
                    budget_warned = True
            except BudgetExceededError as exc:
                return _build_budget_halted_result(exc)
        finally:
            _persist_cost_and_manifest()

    ordered_results = [results_by_num[n] for n in sorted(results_by_num)]
    part_videos = [
        r.part_clean_video_path
        for r in ordered_results
        if r.part_clean_video_path and os.path.exists(r.part_clean_video_path)
    ]
    missing_nums = _compute_missing_scene_numbers()
    failed = [r for r in ordered_results if r.status != "completed"]

    if state is not None:
        state["completed_part_videos"] = part_videos
        state["missing_scene_numbers"] = missing_nums
        state["execution_schedule"] = schedule.model_dump(mode="json")
        state["manifest_path"] = str(manifest_path)

    return ExecutiveProductionResult(
        status="completed" if not missing_nums else ("partial" if part_videos else "failed"),
        schedule=schedule,
        completed_part_videos=part_videos,
        scene_results=ordered_results,
        skipped_resumed_scenes=skipped_resumed,
        missing_scene_numbers=missing_nums,
        manifest_path=str(manifest_path),
        budget_warning_triggered=budget_warned,
        budget_halted=False,
        error="; ".join(r.error for r in failed if r.error) or None,
    )


# ---------------------------------------------------------------------------
# ADK Tool Wrappers & Real ADK 2.11 ExecutiveProducerAgent Factory
# ---------------------------------------------------------------------------


def plan_execution_schedule_tool(
    tool_context: Context,
    max_parallel_scenes: Optional[int] = None,
) -> str:
    """Inspect approved scenes in session state and produce a sequential/parallel dispatch schedule."""
    state = getattr(tool_context, "state", {}) or {}
    scenes = state.get("storyboard_script") or (state.get("production_plan") or {}).get("scenes") or []
    schedule = build_execution_schedule(scenes, max_parallel_scenes=max_parallel_scenes)
    state["execution_schedule"] = schedule.model_dump(mode="json")
    return schedule.model_dump_json()


def execute_production_schedule_tool(
    tool_context: Context,
    max_parallel_scenes: Optional[int] = None,
    keep_intermediates: bool = False,
) -> str:
    """Execute the full multi-scene production schedule with manifest checkpointing and budget guards."""
    state = getattr(tool_context, "state", {}) or {}
    plan = state.get("production_plan") or {}
    scenes = state.get("storyboard_script") or plan.get("scenes") or []
    result = execute_production_plan(
        scenes=scenes,
        title=str(plan.get("title") or state.get("story_topic") or "Storyboard AI"),
        target_language=str(state.get("target_language") or "english"),
        script_editable=bool(state.get("script_editable", not state.get("verbatim_mode", False))),
        audio_locked=bool(state.get("audio_locked", False)),
        master_audio_path=state.get("master_audio_path"),
        max_parallel_scenes=max_parallel_scenes,
        keep_intermediates=keep_intermediates,
        output_dir=state.get("output_dir"),
        state=state,
    )
    return result.model_dump_json()


EXECUTIVE_PRODUCER_INSTRUCTION = (
    "You are ExecutiveProducerAgent (gemini-4-helium, medium thinking) for Storyboard AI v2.\n"
    "RESPONSIBILITIES:\n"
    "1. Call `plan_execution_schedule_tool` to analyze scene dependencies: scenes with "
    "`use_prev_scene_ref=True` MUST execute sequentially after their predecessor; independent scenes "
    "in the same `execution_group` dispatch in parallel up to `max_parallel_scenes`.\n"
    "2. Call `execute_production_schedule_tool` to dispatch scenes, persist resumable "
    "`manifest.json` checkpoints after every scene, and enforce budget warnings/ceilings.\n"
    "3. Coordinate SceneProducerAgent and AVSyncAgent cleanly."
)


def create_executive_producer_agent(
    config: Optional[StoryboardConfig] = None,
    model: Optional[Any] = None,
    include_sub_agents: bool = True,
) -> Agent:
    """Build the real ADK 2.11 ``ExecutiveProducerAgent`` pinned to ``gemini-4-helium`` (``medium``)."""
    cfg = _resolve_cfg(config)
    registry = get_model_registry()
    model_id = cfg.models.subagent
    gen_cfg = registry.build_generate_content_config(
        model_id=model_id,
        thinking_level=cfg.models.subagent_thinking_level,
        temperature=0.2,
    )
    sub_agents = (
        [
            create_motion_director_agent(config=cfg, model=model),
            create_scene_producer_agent(config=cfg, model=model, include_sub_agents=False),
            create_av_sync_agent(config=cfg, model=model),
        ]
        if include_sub_agents
        else []
    )
    return Agent(
        name="ExecutiveProducerAgent",
        description=(
            "Post-HITL Executive Producer (gemini-4-helium medium). Dynamically schedules "
            "sequential vs. parallel scene batches, manages prev-scene continuity, checkpoints "
            "manifest.json after every scene, and enforces budget guardrails."
        ),
        model=model if model is not None else model_id,
        instruction=EXECUTIVE_PRODUCER_INSTRUCTION,
        generate_content_config=gen_cfg,
        sub_agents=sub_agents,
        tools=[
            plan_execution_schedule_tool,
            execute_production_schedule_tool,
            save_manifest_checkpoint,
            concat_videos,
            estimate_plan_cost,
        ],
    )


__all__ = [
    "EXECUTIVE_PRODUCER_INSTRUCTION",
    "ExecutionBatch",
    "ExecutionSchedule",
    "ExecutiveProductionResult",
    "build_execution_schedule",
    "create_executive_producer_agent",
    "execute_production_plan",
    "execute_production_schedule_tool",
    "plan_execution_schedule_tool",
]
