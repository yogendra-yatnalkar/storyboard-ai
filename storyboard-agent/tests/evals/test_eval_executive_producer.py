"""Behavioral & trajectory evals for ``ExecutiveProducerAgent`` ($0.00 offline).

Verifies:
1. Model & thinking tiering: ``gemini-4-helium`` with ``thinking_level="medium"``.
2. Dynamic sequential vs. parallel ``execution_group`` scheduling:
   - Independent scenes in the same ``execution_group`` with ``use_prev_scene_ref=False``
     dispatch in parallel up to ``max_parallel_scenes`` via ``submit_in_current_context``
     (propagating active ``RunContext`` & ``RunCostLedger`` across worker threads).
   - Scenes with ``use_prev_scene_ref=True`` execute sequentially AFTER their predecessor
     and receive the previous scene's ``last_panel_path`` as ``prev_scene_ref``.
3. Resumable ``manifest.json`` checkpointing after every scene, and skipping completed
   scenes on resume without regenerating them.
4. Budget guardrails: soft warning at ``warn_at_usd`` and hard-cap stop when
   ``enforce_hard_cap=True`` and ``max_run_usd`` is reached.
5. Real ADK ``ExecutiveProducerAgent`` trajectory execution with ``CostTrackingPlugin``.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from agents.executive_producer import (
    build_execution_schedule,
    create_executive_producer_agent,
    execute_production_plan,
)
from agents.scene_producer import SceneProductionResult, SubSceneProductionResult
from core.config import load_config
from core.cost_engine import get_current_ledger
from core.manifest import load_manifest
from core.run_context import create_run_context, get_current_run_context, run_context_scope
from tests.evals.eval_harness import ScriptedLlmStep, ScriptedMockLlm, run_adk_agent_eval


def _make_scene_specs() -> List[Dict[str, Any]]:
    return [
        {
            "part_number": 1,
            "scene_id": "part_1",
            "title": "Scene 1 (Independent A)",
            "synopsis": "Parallel group 1A",
            "execution_group": 1,
            "use_prev_scene_ref": False,
            "subscenes": [{"subscene_number": 1, "narration": "S1 beat", "visual_description": "V1"}],
        },
        {
            "part_number": 2,
            "scene_id": "part_2",
            "title": "Scene 2 (Independent B)",
            "synopsis": "Parallel group 1B",
            "execution_group": 1,
            "use_prev_scene_ref": False,
            "subscenes": [{"subscene_number": 1, "narration": "S2 beat", "visual_description": "V2"}],
        },
        {
            "part_number": 3,
            "scene_id": "part_3",
            "title": "Scene 3 (Continuity After 2)",
            "synopsis": "Depends on Scene 2 last panel",
            "execution_group": 2,
            "use_prev_scene_ref": True,
            "subscenes": [{"subscene_number": 1, "narration": "S3 beat", "visual_description": "V3"}],
        },
    ]


def test_executive_producer_model_and_medium_thinking_config() -> None:
    """ExecutiveProducerAgent must use gemini-4-helium with thinking_level='medium'."""
    cfg = load_config()
    agent = create_executive_producer_agent(config=cfg)
    assert agent.model == "gemini-4-helium"
    thinking_cfg = getattr(agent.generate_content_config, "thinking_config", None)
    assert thinking_cfg is not None
    assert "medium" in str(getattr(thinking_cfg, "thinking_level", "")).lower()


def test_dynamic_parallel_and_sequential_dispatch_with_context_propagation_and_resume(
    tmp_path: Path,
) -> None:
    """Verify parallel dispatch, contextvar propagation, prev_scene_ref chaining, and manifest resume."""
    cfg = load_config(overrides={"execution.parallel_batch_size": 2})
    scenes = _make_scene_specs()

    schedule = build_execution_schedule(scenes, config=cfg)
    assert len(schedule.batches) == 2
    assert schedule.batches[0].mode == "parallel"
    assert schedule.batches[0].scene_numbers == [1, 2]
    assert schedule.batches[1].mode == "sequential"
    assert schedule.batches[1].scene_numbers == [3]
    assert schedule.batches[1].uses_prev_scene_ref[3] is True

    run_dir = tmp_path / "exec_run"
    run_ctx = create_run_context(run_id="eval_exec_1", output_dir=run_dir, config=cfg)
    run_ctx.ensure_dirs()

    observed_threads: Dict[int, int] = {}
    observed_prev_refs: Dict[int, Optional[str]] = {}
    observed_ctx_ids: Dict[int, Optional[str]] = {}
    call_counts: Dict[int, int] = {}
    lock = threading.Lock()

    def _fake_scene_runner(
        scene_plan: Dict[str, Any],
        *,
        prev_scene_ref: Optional[str] = None,
        **_kwargs: Any,
    ) -> SceneProductionResult:
        p_num = int(scene_plan["part_number"])
        time.sleep(0.05)  # Encourage concurrent thread overlap for batch 1
        active_ctx = get_current_run_context()
        ledger = get_current_ledger()
        if ledger is not None:
            ledger.record_image_generation(
                model_id="gemini-nano-banana-3",
                count=1,
                resolution="2K",
                agent_name="SceneProducerAgent",
                scene_id=f"part_{p_num}",
            )
        out_vid = run_dir / "work" / f"part_{p_num}_clean.mp4"
        out_vid.write_bytes(b"fake_part_clean_mp4")
        last_panel = run_dir / "work" / f"part_{p_num}_panel_6.png"
        last_panel.write_bytes(b"fake_panel_png")

        with lock:
            observed_threads[p_num] = threading.get_ident()
            observed_prev_refs[p_num] = prev_scene_ref
            observed_ctx_ids[p_num] = active_ctx.run_id if active_ctx is not None else None
            call_counts[p_num] = call_counts.get(p_num, 0) + 1

        return SceneProductionResult(
            part_number=p_num,
            scene_id=f"part_{p_num}",
            status="completed",
            part_clean_video_path=str(out_vid),
            last_panel_path=str(last_panel),
            duration_seconds=12.0,
            subscenes=[
                SubSceneProductionResult(
                    subscene_number=1,
                    subscene_id=f"part_{p_num}_sub_1",
                    panel_image_path=str(last_panel),
                    video_path=str(out_vid),
                    duration_seconds=12.0,
                )
            ],
        )

    with run_context_scope(run_ctx):
        res = execute_production_plan(
            scenes=scenes,
            output_dir=str(run_dir),
            config=cfg,
            scene_runner=_fake_scene_runner,
        )

    assert res.status == "completed"
    assert len(res.completed_part_videos) == 3
    # Parallel batch propagated RunContext cleanly to all threads!
    assert observed_ctx_ids == {1: "eval_exec_1", 2: "eval_exec_1", 3: "eval_exec_1"}
    assert observed_prev_refs[1] is None
    assert observed_prev_refs[2] is None
    assert observed_prev_refs[3] == str(run_dir / "work" / "part_2_panel_6.png")
    # Ledger recorded all 3 parallel+sequential scenes
    report = run_ctx.ledger.build_cost_report()
    assert report.totals.images_generated == 3

    # Verify manifest.json checkpoint persisted all 3 completed scenes
    manifest = load_manifest(run_dir / "manifest.json")
    assert len(manifest.scenes) == 3
    assert all(sc.status == "completed" for sc in manifest.scenes)

    # Now test RESUME: delete Scene 3's output & re-run -> Scenes 1 & 2 MUST be skipped!
    (run_dir / "work" / "part_3_clean.mp4").unlink()
    with run_context_scope(run_ctx):
        resumed = execute_production_plan(
            scenes=scenes,
            output_dir=str(run_dir),
            config=cfg,
            resume_completed_scenes=True,
            scene_runner=_fake_scene_runner,
        )

    assert resumed.status == "completed"
    assert resumed.skipped_resumed_scenes == [1, 2]
    assert call_counts == {1: 1, 2: 1, 3: 2}
    assert observed_prev_refs[3] == str(run_dir / "work" / "part_2_panel_6.png")


def test_executive_producer_budget_warning_and_hard_cap(tmp_path: Path) -> None:
    """Verify soft warning threshold and hard-cap halt before next scene wave."""
    cfg = load_config(
        overrides={
            "budget.warn_at_usd": 0.04,
            "budget.max_run_usd": 0.05,
            "budget.enforce_hard_cap": True,
            "execution.parallel_batch_size": 1,
        }
    )
    scenes = _make_scene_specs()
    run_dir = tmp_path / "budget_run"
    run_ctx = create_run_context(run_id="eval_budget", output_dir=run_dir, config=cfg)
    run_ctx.ensure_dirs()

    executed: List[int] = []

    def _expensive_runner(scene_plan: Dict[str, Any], **_kwargs: Any) -> SceneProductionResult:
        p_num = int(scene_plan["part_number"])
        executed.append(p_num)
        ledger = get_current_ledger()
        assert ledger is not None
        # Each 2K image (~$0.052) immediately exceeds $0.05 hard cap after scene 1
        ledger.record_image_generation(
            model_id="gemini-nano-banana-3",
            count=1,
            resolution="2K",
            agent_name="SceneProducerAgent",
            scene_id=f"part_{p_num}",
        )
        out_vid = run_dir / "work" / f"part_{p_num}_clean.mp4"
        out_vid.write_bytes(b"mp4")
        return SceneProductionResult(
            part_number=p_num,
            scene_id=f"part_{p_num}",
            status="completed",
            part_clean_video_path=str(out_vid),
        )

    with run_context_scope(run_ctx):
        res = execute_production_plan(
            scenes=scenes,
            output_dir=str(run_dir),
            config=cfg,
            scene_runner=_expensive_runner,
        )

    assert res.status == "budget_halted"
    assert res.budget_halted is True
    assert res.budget_warning_triggered is True
    assert executed == [1], "Hard budget cap must halt before dispatching scene 2"
    # Verify cost_report.json & manifest.json were persisted on halt with exact spend (not stale!)
    from core.manifest import load_cost_report

    assert (run_dir / "cost_report.json").is_file()
    persisted_cost = load_cost_report(run_dir / "cost_report.json")
    assert persisted_cost.total_cost_usd >= 0.05
    persisted_manifest = load_manifest(run_dir / "manifest.json")
    assert persisted_manifest.status == "failed"


def test_executive_producer_post_batch_budget_cap_caught_and_persists_final_cost(
    tmp_path: Path,
) -> None:
    """Regression (#44 fix #1): Post-batch BudgetExceededError on single parallel wave is caught cleanly
    and persists final cost_report.json + manifest.json in finally (never stale Turn-1 spend!).
    """
    from core.manifest import load_cost_report

    cfg = load_config(
        overrides={
            "budget.warn_at_usd": 0.04,
            "budget.max_run_usd": 0.08,
            "budget.enforce_hard_cap": True,
            "execution.parallel_batch_size": 2,
        }
    )
    # Single parallel batch of 2 scenes -> exceeds $0.08 AFTER the batch finishes!
    two_parallel_scenes = _make_scene_specs()[:2]
    run_dir = tmp_path / "post_batch_budget_run"
    run_ctx = create_run_context(run_id="eval_post_budget", output_dir=run_dir, config=cfg)
    run_ctx.ensure_dirs()

    def _parallel_runner(scene_plan: Dict[str, Any], **_kwargs: Any) -> SceneProductionResult:
        p_num = int(scene_plan["part_number"])
        ledger = get_current_ledger()
        assert ledger is not None
        ledger.record_image_generation(
            model_id="gemini-nano-banana-3",
            count=1,
            resolution="2K",
            agent_name="SceneProducerAgent",
            scene_id=f"part_{p_num}",
        )
        out_vid = run_dir / "work" / f"part_{p_num}_clean.mp4"
        out_vid.write_bytes(b"mp4")
        return SceneProductionResult(
            part_number=p_num,
            scene_id=f"part_{p_num}",
            status="completed",
            part_clean_video_path=str(out_vid),
        )

    with run_context_scope(run_ctx):
        res = execute_production_plan(
            scenes=two_parallel_scenes,
            output_dir=str(run_dir),
            config=cfg,
            scene_runner=_parallel_runner,
        )

    assert res.status == "budget_halted"
    assert res.budget_halted is True
    assert len(res.completed_part_videos) == 2
    assert (run_dir / "cost_report.json").is_file()
    final_cost = load_cost_report(run_dir / "cost_report.json")
    assert final_cost.total_cost_usd >= 0.08
    assert final_cost.totals.images_generated == 2
    final_manifest = load_manifest(run_dir / "manifest.json")
    assert final_manifest.status == "failed"
    assert len(final_manifest.scenes) == 2


def test_executive_producer_adk_agent_trajectory(tmp_path: Path, monkeypatch: Any) -> None:
    """Run real ADK ExecutiveProducerAgent through Runner + CostTrackingPlugin."""
    cfg = load_config()
    run_dir = tmp_path / "adk_exec"
    run_ctx = create_run_context(run_id="eval_adk_exec", output_dir=run_dir, config=cfg)
    run_ctx.ensure_dirs()

    def _stub_produce_scene(scene_plan: Dict[str, Any], **_kw: Any) -> SceneProductionResult:
        p_num = int(scene_plan["part_number"])
        out_vid = run_dir / "work" / f"part_{p_num}_clean.mp4"
        out_vid.write_bytes(b"fake_mp4")
        return SceneProductionResult(
            part_number=p_num,
            scene_id=f"part_{p_num}",
            status="completed",
            part_clean_video_path=str(out_vid),
            duration_seconds=10.0,
        )

    monkeypatch.setattr("agents.executive_producer.produce_scene", _stub_produce_scene)

    mock_llm = ScriptedMockLlm(
        model="gemini-4-helium",
        steps=[
            ScriptedLlmStep(tool_name="plan_execution_schedule_tool", tool_args={"max_parallel_scenes": 2}),
            ScriptedLlmStep(tool_name="execute_production_schedule_tool", tool_args={"max_parallel_scenes": 2}),
            ScriptedLlmStep(text="Executed 2 parallel scenes and 1 continuity scene with checkpoints."),
        ],
    )
    agent = create_executive_producer_agent(config=cfg, model=mock_llm, include_sub_agents=False)

    res = asyncio.run(
        run_adk_agent_eval(
            agent=agent,
            prompt="Schedule and execute all approved storyboard scenes.",
            initial_state={
                "storyboard_script": _make_scene_specs(),
                "output_dir": str(run_dir),
                "target_language": "english",
            },
            run_context=run_ctx,
            rubric_fn=lambda traj, state, _txt: [
                (
                    "planned_before_executed",
                    traj.first_index("plan_execution_schedule_tool")
                    < traj.first_index("execute_production_schedule_tool"),
                    str(traj.tool_names),
                ),
                ("all_three_parts_completed", len(state.get("completed_part_videos") or []) == 3, ""),
                ("manifest_saved", (run_dir / "manifest.json").is_file(), ""),
            ],
        )
    )
    assert res.passed_all, res.rubric_results
    assert res.total_cost_usd > 0.0
