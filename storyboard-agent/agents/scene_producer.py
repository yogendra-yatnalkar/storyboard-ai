"""SceneProducerAgent for Storyboard AI v2.

Runs on ``gemini-4-helium`` with ``thinking_level="medium"``.
Executes end-to-end production of a single storyboard Scene (Part):
1. Reference Selection: caps refs at ``max_references`` (2-3) via contact-sheet
   Vision search across local assets, optional ``prev_scene_ref``, and free web.
2. 2K Whiteboard + Selective-Color Grid Generation (``nano-banana-3`` with
   ``thinking_level="minimal"``) + borderless panel slicing.
3. Vision QA Self-Healing Loop (``evaluate_grid_quality`` with ``<= max_grid_retries``):
   automatically retries with corrective guidance on hands/tools, panel numbers,
   or grid artifacts.
4. Selective Pure-Vector SVG Overlays: applies ``apply_text_overlays`` ONLY when
   Vision QA identifies missing/mangled text or high-value storyboard annotations.
5. Per Sub-Scene Production:
   - ALWAYS executes hand-drawing FIRST (``segment_panel`` -> ``animate_panel_drawing``).
   - Optionally runs ``video_gen_provider`` AT MOST ONCE (``<= 1``) after hand-drawing.
   - Generates TTS propagating dynamic runtime ``target_language`` OR slices locked
     user audio (``audio_locked=True``).
   - Delegates AV alignment to ``AVSyncAgent.sync_subscene_av(...)``.
6. Concatenates sub-scenes into ``part_{N}_clean.mp4`` and purges intermediate
   work files when ``keep_intermediates=False``.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from google.adk import Agent, Context
from pydantic import BaseModel, Field

from agents.av_sync_agent import AVSyncDecision, create_av_sync_agent, sync_subscene_av
from agents.liveliness_agent import create_liveliness_agent
from agents.motion_director import select_scene_motion_decisions
from core.config import StoryboardConfig, get_default_config
from core.cost_engine import BudgetExceededError, attribution_scope
from core.manifest import SceneManifestEntry, SubSceneManifestEntry
from core.model_registry import get_model_registry
from core.run_context import get_current_config, get_current_run_context
from tools import utils
from tools.adk_tools import (
    animate_panel_liveliness,
    animate_whiteboard_drawing,
    apply_vector_text_overlay,
    concat_videos,
    evaluate_grid_quality,
    generate_motion_video_once,
    generate_storyboard_grid,
    merge_av_clip,
    normalize_scene_plan_for_grid,
    segment_panel_sam3,
    select_scene_references,
    slice_grid_panels,
    slice_user_audio,
    synthesize_tts_audio,
)
from tools.draw_animation import animate_panel_drawing
from tools.grid_panel_tool import (
    GridQualityReport,
    evaluate_grid_quality as _eval_grid_impl,
    generate_storyboard_grid as _gen_grid_impl,
    slice_grid_into_panels as _slice_grid_impl,
)
from tools.media_tools import (
    composite_svg_overlay_on_video,
    concatenate_scene_videos_tool_fn,
    mix_marker_foley,
)
from tools.reference_evaluator import select_scene_references as _select_refs_impl
from tools.segmentation_tool import segment_panel
from tools.sfx_library_tool import mix_studio_sound_design
from tools.text_overlay_tool import (
    TextCallout,
    apply_text_overlays,
    load_svg_overlays_manifest,
    render_callout_overlay_rgba,
    save_svg_overlays_manifest,
)
from tools.tts_tool import (
    SceneNarrationResult,
    slice_user_audio_segment,
    synthesize_scene_narration_and_align,
    synthesize_tts_audio as _synth_tts_impl,
)
from tools.video_gen_provider import (
    extract_video_first_frame,
    generate_subscene_motion_video,
    stitch_hand_draw_and_motion,
)

logger = logging.getLogger(__name__)
_SVG_MANIFEST_LOCK = threading.Lock()


class SubSceneProductionResult(BaseModel):
    """Execution trace for one sub-scene inside a scene."""

    subscene_number: int
    subscene_id: str
    panel_image_path: str
    hand_draw_ran_first: bool = True
    used_motion_first_frame: bool = False
    motion_tier: str = "code_animation"
    motion_resolution: Optional[str] = None
    draw_target_duration_sec: Optional[float] = None
    motion_video_calls: int = 0
    motion_video_applied: bool = False
    liveliness_applied: bool = False
    svg_overlay_applied: bool = False
    svg_overlay_stage: Optional[str] = None
    overlay_metadata_path: Optional[str] = None
    audio_path: Optional[str] = None
    video_path: Optional[str] = None
    duration_seconds: float = 0.0
    av_sync_action: str = "pass_tpad"
    narration: str = ""


class SceneProductionResult(BaseModel):
    """Complete output contract of ``SceneProducerAgent`` for one Scene (Part)."""

    part_number: int
    scene_id: str
    status: str = "completed"
    references_used: List[str] = Field(default_factory=list)
    references_dropped_on_retry: bool = False
    grid_image_path: Optional[str] = None
    grid_attempts: int = 1
    grid_qa_passed: bool = True
    panel_paths: List[str] = Field(default_factory=list)
    overlay_metadata_paths: List[str] = Field(default_factory=list)
    deferred_svg_overlays: List[Dict[str, Any]] = Field(default_factory=list)
    subscenes: List[SubSceneProductionResult] = Field(default_factory=list)
    part_clean_video_path: Optional[str] = None
    duration_seconds: float = 0.0
    last_panel_path: Optional[str] = None
    purged_intermediates: int = 0
    single_pass_tts_used: bool = False
    marker_foley_applied: bool = False
    studio_sfx_applied: bool = False
    draw_windows: List[tuple[float, float]] = Field(default_factory=list)
    transition_times: List[float] = Field(default_factory=list)
    callout_times: List[float] = Field(default_factory=list)
    error: Optional[str] = None

    def to_manifest_entry(self, scene_plan: Dict[str, Any]) -> SceneManifestEntry:
        """Build a canonical ``SceneManifestEntry`` for ``manifest.json`` checkpointing."""
        return SceneManifestEntry(
            scene_id=self.scene_id,
            scene_number=self.part_number,
            status=self.status,
            narration=str(scene_plan.get("synopsis") or ""),
            grid_image_path=self.grid_image_path,
            scene_video_path=self.part_clean_video_path,
            reference_image_paths=list(self.references_used),
            duration_seconds=round(float(self.duration_seconds), 3),
            subscenes=[
                SubSceneManifestEntry(
                    subscene_id=sub.subscene_id,
                    panel_index=sub.subscene_number,
                    narration_beat=sub.narration,
                    panel_image_path=sub.panel_image_path,
                    video_clip_path=sub.video_path,
                    video_motion_used=sub.motion_video_applied,
                    duration_seconds=round(float(sub.duration_seconds), 3),
                    text_overlay_applied=sub.svg_overlay_applied,
                )
                for sub in self.subscenes
            ],
        )


def _resolve_cfg(config: Optional[StoryboardConfig] = None) -> StoryboardConfig:
    if config is not None:
        return config
    try:
        return get_current_config()
    except Exception:  # pylint: disable=broad-exception-caught
        return get_default_config()


def _should_run_motion_for_subscene(
    sub_plan: Dict[str, Any],
    sub_index: int,
    total_subscenes: int,
    cfg: StoryboardConfig,
) -> bool:
    if not cfg.video_gen.enabled or cfg.video_gen.max_calls_per_subscene <= 0:
        return False
    scope = cfg.video_gen.scope
    if scope == "all_panels":
        return True
    if scope == "climax":
        return bool(sub_plan.get("is_motion_candidate") or sub_plan.get("is_veo_candidate"))
    if scope == "none":
        return bool(sub_plan.get("is_motion_candidate") or sub_plan.get("is_veo_candidate"))
    if scope == "last_panel":
        return sub_index == total_subscenes
    if scope == "random_50":
        return (sub_index % 2) == 0 or bool(sub_plan.get("is_motion_candidate"))
    return False


def _select_overlay_callouts_for_panel(
    panel_number: int,
    sub_plan: Dict[str, Any],
    qa_report: Optional[GridQualityReport],
    target_language: str,
    color_bible: Optional[Dict[str, str]] = None,
    proactive_callouts: bool = True,
    zero_text_in_image_gen: bool = True,
) -> List[TextCallout]:
    """Return vector SVG callouts for planned callouts (zero-text mode), QA fixes, or proactive suggestions."""
    assessment = None
    if qa_report is not None:
        assessment = next(
            (a for a in qa_report.panel_assessments if a.panel_number == panel_number),
            None,
        )

    default_accent = (
        str(color_bible.get("primary_hex") or "").strip()
        if isinstance(color_bible, dict)
        else ""
    ) or "#C62828"

    raw_callout = sub_plan.get("text_callout")
    planned_text = ""
    planned_subtitle = None
    planned_style = "card"
    planned_color = default_accent
    if isinstance(raw_callout, dict) and raw_callout.get("text"):
        planned_text = str(raw_callout["text"]).strip()
        planned_subtitle = raw_callout.get("subtitle")
        planned_style = str(raw_callout.get("style") or "card")
        planned_color = str(raw_callout.get("color") or default_accent)
    elif isinstance(raw_callout, str) and raw_callout.strip():
        planned_text = raw_callout.strip()

    # In zero-text mode, Nano Banana intentionally omitted all in-art text so any
    # planned `text_callout` renders as crisp native-720p vector <svg>.
    should_overlay = bool(zero_text_in_image_gen and planned_text)
    callout_text = planned_text
    callout_subtitle = planned_subtitle
    callout_style = planned_style
    callout_color = planned_color
    x_pct: Optional[float] = None
    y_pct: Optional[float] = None

    if assessment is not None:
        if assessment.needs_svg_overlay:
            should_overlay = True
            callout_text = (assessment.recommended_callout_text or planned_text or "").strip()
            callout_subtitle = assessment.recommended_subtitle or planned_subtitle
        elif planned_text and assessment.text_quality_score < 7:
            should_overlay = True
        elif (
            not should_overlay
            and proactive_callouts
            and isinstance(getattr(assessment, "suggested_callout", None), dict)
        ):
            sugg = assessment.suggested_callout or {}
            sugg_text = str(sugg.get("text") or "").strip()
            if sugg_text:
                should_overlay = True
                callout_text = sugg_text
                callout_subtitle = sugg.get("subtitle") or planned_subtitle
                callout_style = str(sugg.get("style") or "badge")
                callout_color = str(sugg.get("color") or default_accent)
                if sugg.get("x_pct") is not None:
                    x_pct = float(sugg["x_pct"])
                if sugg.get("y_pct") is not None:
                    y_pct = float(sugg["y_pct"])

        if isinstance(assessment.whitespace_box_pct, dict):
            raw_x = assessment.whitespace_box_pct.get("x_pct", assessment.whitespace_box_pct.get("x"))
            raw_y = assessment.whitespace_box_pct.get("y_pct", assessment.whitespace_box_pct.get("y"))
            if x_pct is None and raw_x is not None:
                x_pct = float(raw_x)
            if y_pct is None and raw_y is not None:
                y_pct = float(raw_y)
    elif qa_report is not None and panel_number in qa_report.panels_needing_svg_overlay:
        should_overlay = bool(planned_text)

    if not should_overlay or not callout_text:
        return []

    return [
        TextCallout(
            text=callout_text,
            subtitle=callout_subtitle,
            x_pct=x_pct,
            y_pct=y_pct,
            style=callout_style,
            color=callout_color,
            language=target_language,
        )
    ]


def _purge_intermediate_files(
    candidates: Sequence[str],
    *,
    preserve: Sequence[str],
) -> int:
    preserve_abs = {os.path.abspath(p) for p in preserve if p}
    removed = 0
    for path in candidates:
        if not path:
            continue
        abs_path = os.path.abspath(path)
        if abs_path in preserve_abs or not os.path.isfile(abs_path):
            continue
        try:
            os.remove(abs_path)
            removed += 1
        except OSError:
            pass
    return removed


def produce_scene(
    scene_plan: Dict[str, Any],
    *,
    target_language: str = "english",
    script_editable: bool = True,
    audio_locked: bool = False,
    master_audio_path: Optional[str] = None,
    prev_scene_ref: Optional[str] = None,
    skip_web_refs: bool = False,
    max_grid_retries: int = 2,
    keep_intermediates: bool = False,
    config: Optional[StoryboardConfig] = None,
    state: Optional[Dict[str, Any]] = None,
) -> SceneProductionResult:
    """Produce a single storyboard scene end-to-end into ``part_{N}_clean.mp4``."""
    cfg = _resolve_cfg(config)
    run_ctx = get_current_run_context()
    part_num = int(scene_plan.get("part_number") or 1)
    scene_id = str(scene_plan.get("scene_id") or f"part_{part_num}")
    work_dir = utils.get_work_dir()
    os.makedirs(work_dir, exist_ok=True)
    subscenes_plan = list(scene_plan.get("subscenes") or [])
    expected_panels = len(subscenes_plan) or cfg.image_gen.panels_per_scene
    cfg_layout = getattr(cfg.image_gen, "grid_layout", None)
    if cfg_layout and expected_panels == cfg.image_gen.panels_per_scene:
        layout = cfg_layout
    elif expected_panels <= 4:
        layout = "2x2"
    elif expected_panels <= 6:
        layout = "3x2"
    else:
        layout = "3x3"
    selective_colors = list(scene_plan.get("selective_colors") or ["crimson red", "warm gold"])
    raw_cb = scene_plan.get("color_bible") or (state.get("color_bible") if isinstance(state, dict) else None)
    color_bible: Optional[Dict[str, str]] = dict(raw_cb) if isinstance(raw_cb, dict) else None
    panel_narrations = [str(sub.get("narration") or "").strip() for sub in subscenes_plan[:expected_panels]]

    with attribution_scope(scene_id=scene_id, agent_name="SceneProducerAgent"):
        # Step 1: Select up to max_references (2-3) via contact-sheet Vision
        ref_cap = min(3, cfg.reference_search.max_references)
        local_refs_in = list(scene_plan.get("local_asset_refs") or [])
        eff_prev_ref = prev_scene_ref if scene_plan.get("use_prev_scene_ref", False) else None
        effective_search_queries = [] if skip_web_refs else list(scene_plan.get("search_queries") or [])
        if skip_web_refs and not local_refs_in and not eff_prev_ref:
            selected_refs: List[str] = []
        else:
            ref_bundle = _select_refs_impl(
                search_queries=effective_search_queries,
                local_asset_paths=local_refs_in,
                prev_scene_ref=eff_prev_ref,
                scene_context=f"{scene_plan.get('title', '')}: {scene_plan.get('synopsis', '')}",
                max_references=ref_cap,
                output_dir=work_dir,
            )
            selected_refs = list(
                ref_bundle.get("selected_paths")
                or ref_bundle.get("selected_references")
                or []
            )[:ref_cap]
        if state is not None:
            state[f"part_{part_num}_references"] = selected_refs

        # Step 2 + 3: Generate 2K grid + slice + Vision QA self-healing retry loop
        expected_texts = {}
        for idx, sub in enumerate(subscenes_plan, start=1):
            callout = sub.get("text_callout")
            if isinstance(callout, dict) and callout.get("text"):
                expected_texts[idx] = str(callout["text"])
            elif isinstance(callout, str) and callout.strip():
                expected_texts[idx] = callout.strip()

        grid_path: Optional[str] = None
        panel_paths: List[str] = []
        qa_report: Optional[GridQualityReport] = None
        corrective_style = str(scene_plan.get("visual_style") or "").strip()
        attempts = 0
        max_attempts = max(1, int(max_grid_retries) + 1)
        effective_refs: Optional[List[str]] = list(selected_refs) if selected_refs else None
        references_dropped_on_retry = False

        normalized_grid_plan = normalize_scene_plan_for_grid(scene_plan, scene_number=part_num)

        for attempt in range(1, max_attempts + 1):
            attempts = attempt
            grid_err: Optional[str] = None
            try:
                grid_path = _gen_grid_impl(
                    scene_plan=normalized_grid_plan,
                    reference_image_paths=effective_refs or None,
                    layout=layout,
                    selective_colors=selective_colors,
                    color_bible=color_bible,
                    style_override=corrective_style or None,
                    output_dir=work_dir,
                    config=cfg,
                    run_context=run_ctx,
                    scene_id=scene_id,
                )
            except BudgetExceededError:
                raise
            except Exception as exc:  # pylint: disable=broad-exception-caught
                grid_path = None
                grid_err = str(exc)

            if not grid_path or not os.path.exists(grid_path):
                if effective_refs and attempt < max_attempts:
                    logger.warning(
                        "[SceneProducer] Grid generation failed on attempt %d for %s (%s); "
                        "dropping %d external reference(s) and retrying pure-text grid.",
                        attempt,
                        scene_id,
                        grid_err or "empty grid output",
                        len(effective_refs),
                    )
                    effective_refs = None
                    references_dropped_on_retry = True
                continue

            panel_paths = _slice_grid_impl(
                grid_image_path=grid_path,
                output_dir=work_dir,
                target_width=cfg.execution.output_width,
                target_height=cfg.execution.output_height,
                layout=layout,
                config=cfg,
                run_context=run_ctx,
            )
            if not panel_paths:
                if effective_refs and attempt < max_attempts:
                    logger.warning(
                        "[SceneProducer] Grid slicing produced 0 panels on attempt %d for %s; "
                        "dropping %d external reference(s) and retrying pure-text grid.",
                        attempt,
                        scene_id,
                        len(effective_refs),
                    )
                    effective_refs = None
                    references_dropped_on_retry = True
                continue
            qa_report = _eval_grid_impl(
                grid_image_path=grid_path,
                panel_image_paths=panel_paths,
                expected_panel_count=expected_panels,
                expected_texts=expected_texts or None,
                panel_narrations=panel_narrations or None,
                target_language=target_language,
                color_bible=color_bible,
                proactive_callouts=bool(getattr(cfg.image_gen, "proactive_svg_callouts", True)),
                config=cfg,
                run_context=run_ctx,
                scene_id=scene_id,
                agent_name="SceneProducerAgent",
            )
            if qa_report.passed and len(panel_paths) >= expected_panels:
                break
            issues_str = "; ".join(qa_report.issues) if qa_report.issues else "Fix grid framing & purity."
            corrective_style = (
                f"{scene_plan.get('visual_style') or cfg.image_gen.whiteboard_outline_style} "
                f"FIX PREVIOUS QA ISSUES STRICTLY: {issues_str}"
            ).strip()

        final_refs_used = list(effective_refs or [])
        if state is not None:
            state[f"part_{part_num}_references"] = final_refs_used

        if not panel_paths:
            return SceneProductionResult(
                part_number=part_num,
                scene_id=scene_id,
                status="failed",
                references_used=final_refs_used,
                references_dropped_on_retry=references_dropped_on_retry,
                grid_image_path=grid_path,
                grid_attempts=attempts,
                grid_qa_passed=False,
                error=f"Grid generation or slicing produced 0 panels for {scene_id}.",
            )

        if state is not None:
            state[f"part_{part_num}_grid_image"] = grid_path
            state[f"part_{part_num}_panel_images"] = panel_paths

        # Step 4: Optional Single-Pass Full-Scene TTS -> Word-Timestamp Slicing (RV3)
        # Produces one continuous human storytelling arc across all beats without cold TTS cuts.
        overlay_metadata_paths: List[str] = []
        sub_results: List[SubSceneProductionResult] = []
        subscene_video_paths: List[str] = []
        subscene_draw_durations: List[float] = []
        subscene_clip_durations: List[float] = []
        subscene_callout_local_times: List[Optional[float]] = []
        subscene_deferred_overlays: List[Optional[Dict[str, Any]]] = []
        intermediates_to_purge: List[str] = []

        # Resolve per-subscene RV4 motion tiers (omni_hero 720p / omni_action 360p / code_animation)
        has_preannotated_tiers = any(bool(s.get("motion_tier")) for s in subscenes_plan)
        standalone_motion_map = (
            {}
            if has_preannotated_tiers
            else select_scene_motion_decisions(scene_plan, config=cfg)
        )

        single_pass_result: Optional[SceneNarrationResult] = None
        single_pass_tts_used = False
        if (
            bool(getattr(cfg.tts, "single_pass_scene_narration", True))
            and not audio_locked
            and any(panel_narrations)
        ):
            scene_voice_dir = (
                scene_plan.get("voice_direction")
                or next((s.get("voice_direction") for s in subscenes_plan if s.get("voice_direction")), None)
                or None
            )
            primary_spk = str(getattr(cfg.tts, "primary_speaker", "Host") or "Host")
            beat_speakers = [
                str(sub.get("speaker") or primary_spk).strip() or primary_spk
                for sub in subscenes_plan[:expected_panels]
            ]
            beat_styles = [
                str(
                    sub.get("voice_style")
                    or sub.get("voice_direction")
                    or scene_voice_dir
                    or ""
                ).strip()
                for sub in subscenes_plan[:expected_panels]
            ]
            try:
                single_pass_result = synthesize_scene_narration_and_align(
                    beats=panel_narrations,
                    language=target_language,
                    style_direction=scene_voice_dir,
                    beat_speakers=beat_speakers,
                    beat_styles=beat_styles,
                    dual_voice_enabled=bool(getattr(cfg.tts, "dual_voice_enabled", True)),
                    secondary_voice=str(getattr(cfg.tts, "secondary_voice", "Puck") or "Puck"),
                    speaking_rate=float(getattr(cfg.tts, "speaking_rate", 0.88)),
                    output_dir=work_dir,
                    scene_id=scene_id,
                    enable_mastering=bool(getattr(cfg.audio, "enable_mastering", True)),
                    agent_name="SceneProducerAgent",
                )
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.warning("Single-pass scene TTS failed (%s); falling back to per-beat TTS.", exc)
                single_pass_result = None
            if (
                single_pass_result is not None
                and len(single_pass_result.beat_audio_paths) >= expected_panels
            ):
                single_pass_tts_used = True
                if single_pass_result.scene_audio_path:
                    intermediates_to_purge.append(single_pass_result.scene_audio_path)

        # Step 5: Audio-First -> Frame #0 Omni -> Ink-Stroke Draw -> AVSync -> Post-Video / Deferred 720p SVG!
        svg_stage = str(getattr(cfg.image_gen, "svg_overlay_stage", "post_video") or "post_video").strip().lower()
        defer_svg_to_master = bool(getattr(cfg.image_gen, "defer_svg_to_master", True))
        zero_text_mode = bool(getattr(cfg.image_gen, "zero_text_in_image_gen", True))
        run_output_dir = Path(run_ctx.output_dir) if run_ctx is not None else Path(work_dir).parent

        for idx, raw_panel_path in enumerate(panel_paths[:expected_panels], start=1):
            sub_plan = subscenes_plan[idx - 1] if idx - 1 < len(subscenes_plan) else {}
            subscene_id = f"{scene_id}_sub_{idx}"
            narration = str(sub_plan.get("narration") or "").strip()
            prev_beat = str(subscenes_plan[idx - 2].get("narration", "")) if idx > 1 else ""
            next_beat = str(subscenes_plan[idx].get("narration", "")) if idx < len(subscenes_plan) else ""

            with attribution_scope(scene_id=scene_id, subscene_id=subscene_id, agent_name="SceneProducerAgent"):
                active_panel_path = raw_panel_path
                svg_applied = False
                svg_stage_used: Optional[str] = None
                overlay_meta_path: Optional[str] = None

                callouts = _select_overlay_callouts_for_panel(
                    panel_number=idx,
                    sub_plan=sub_plan,
                    qa_report=qa_report,
                    target_language=target_language,
                    color_bible=color_bible,
                    proactive_callouts=bool(getattr(cfg.image_gen, "proactive_svg_callouts", True)),
                    zero_text_in_image_gen=zero_text_mode,
                )
                # Legacy pre-video mode: bake onto static panel before Omni/draw.
                # Default post_video mode keeps artwork 100% text-free through 360p Omni & draw!
                if callouts and svg_stage == "pre_video":
                    ov_res = apply_text_overlays(
                        panel_image_path=raw_panel_path,
                        callouts=callouts,
                        output_dir=work_dir,
                        auto_place_whitespace=True,
                        language=target_language,
                        color_bible=color_bible,
                        persist_metadata=True,
                        run_context=run_ctx,
                    )
                    active_panel_path = ov_res.output_image_path
                    svg_applied = True
                    svg_stage_used = "pre_video"
                    overlay_meta_path = ov_res.metadata_path
                    if overlay_meta_path:
                        overlay_metadata_paths.append(overlay_meta_path)

                # AUDIO-FIRST PACING: Use single-pass aligned beat WAV, locked user slice, or per-beat TTS
                audio_path: Optional[str] = None
                audio_dur = 0.0
                if audio_locked and master_audio_path and os.path.isfile(master_audio_path):
                    start_s = float(sub_plan.get("audio_start_sec") or 0.0)
                    end_s = float(sub_plan.get("audio_end_sec") or (start_s + 8.0))
                    audio_path = slice_user_audio_segment(
                        master_audio_path=master_audio_path,
                        start_sec=start_s,
                        end_sec=end_s,
                        output_dir=work_dir,
                    )
                    if audio_path:
                        measured = float(utils.get_audio_duration(audio_path))
                        audio_dur = measured if measured > 0 else max(0.0, end_s - start_s)
                elif single_pass_tts_used and single_pass_result is not None:
                    audio_path = single_pass_result.beat_audio_paths[idx - 1]
                    if idx - 1 < len(single_pass_result.beat_timings):
                        beat_start, beat_end = single_pass_result.beat_timings[idx - 1]
                        timed_dur = max(0.0, float(beat_end) - float(beat_start))
                    else:
                        timed_dur = 0.0
                    measured = float(utils.get_audio_duration(audio_path)) if audio_path else 0.0
                    audio_dur = measured if measured > 0 else timed_dur
                else:
                    voice_dir = (
                        sub_plan.get("voice_style")
                        or sub_plan.get("voice_direction")
                        or scene_plan.get("voice_direction")
                        or None
                    )
                    tts_res = _synth_tts_impl(
                        text=narration,
                        language=target_language,
                        style_direction=voice_dir,
                        speaking_rate=float(getattr(cfg.tts, "speaking_rate", 0.88)),
                        output_dir=work_dir,
                        scene_id=scene_id,
                        subscene_id=subscene_id,
                        agent_name="SceneProducerAgent",
                    )
                    audio_path = (tts_res or {}).get("audio_path")
                    if audio_path:
                        measured = float(utils.get_audio_duration(audio_path))
                        audio_dur = (
                            measured
                            if measured > 0
                            else float((tts_res or {}).get("duration_seconds") or 0.0)
                        )

                if audio_path:
                    intermediates_to_purge.append(audio_path)

                # Determine RV4 selective motion tier (omni_hero 720p / omni_action 360p / code_animation)
                if sub_plan.get("motion_tier"):
                    motion_tier = str(sub_plan["motion_tier"])
                    motion_resolution = sub_plan.get("motion_resolution")
                elif subscene_id in standalone_motion_map:
                    dec_m = standalone_motion_map[subscene_id]
                    motion_tier = dec_m.tier
                    motion_resolution = dec_m.resolution
                else:
                    legacy_run = _should_run_motion_for_subscene(
                        sub_plan, idx, expected_panels, cfg
                    )
                    motion_tier = "omni_action" if legacy_run else "code_animation"
                    motion_resolution = (
                        str(getattr(cfg.video_gen, "action_resolution", cfg.video_gen.resolution))
                        if legacy_run
                        else None
                    )

                will_run_motion = (
                    motion_tier in ("omni_hero", "omni_action")
                    and cfg.video_gen.enabled
                    and cfg.video_gen.max_calls_per_subscene > 0
                    and (run_ctx.can_call_video(subscene_id) if run_ctx is not None else True)
                )
                use_motion_frame0 = bool(
                    getattr(cfg.video_gen, "use_motion_first_frame_for_drawing", True)
                )
                motion_prompt = str(
                    sub_plan.get("motion_prompt")
                    or sub_plan.get("veo_motion_prompt")
                    or sub_plan.get("visual_description")
                    or narration
                )

                motion_calls = 0
                motion_applied = False
                used_motion_first_frame = False
                precomputed_motion_path: Optional[str] = None
                draw_source_image = active_panel_path
                draw_end_duration_sec = 1.0
                planned_motion_dur = float(cfg.video_gen.duration_seconds) if will_run_motion else 0.0

                # RV2.5 Seamless Frame #0 Handoff:
                # Compute 1x Omni clip FIRST (at motion_resolution: 720p hero or 360p action)
                # -> extract exact Frame #0 -> SAM 3 + draw_animation on Frame #0 (0s tail)
                # -> stitch [draw, motion] with crossfade_sec=0.0.
                if will_run_motion and use_motion_frame0:
                    motion_res = generate_subscene_motion_video(
                        panel_image_path=active_panel_path,
                        motion_prompt=motion_prompt,
                        scene_id=scene_id,
                        subscene_id=subscene_id,
                        resolution=motion_resolution,
                        output_dir=work_dir,
                        config=cfg,
                        run_context=run_ctx,
                        agent_name="SceneProducerAgent",
                    )
                    motion_calls = 1
                    if str(motion_res.status).lower() == "success" and motion_res.video_path:
                        precomputed_motion_path = motion_res.video_path
                        intermediates_to_purge.append(motion_res.video_path)
                        planned_motion_dur = float(
                            motion_res.duration_seconds or cfg.video_gen.duration_seconds
                        )
                        frame0_path = extract_video_first_frame(
                            motion_res.video_path,
                            run_context=run_ctx,
                        )
                        if frame0_path and os.path.exists(frame0_path):
                            draw_source_image = frame0_path
                            used_motion_first_frame = True
                            intermediates_to_purge.append(frame0_path)
                        draw_end_duration_sec = 0.0
                    else:
                        # Graceful fallback: Omni disabled/failed -> draw original panel directly
                        planned_motion_dur = 0.0
                        draw_end_duration_sec = 1.0

                # Pace hand-drawing cleanly:
                # - Omni sub-scenes: audio_dur - planned_motion_dur clamped to [4.0, 7.5]
                # - code_animation sub-scenes with Liveliness ON: smooth [4.0, 6.0] draw so
                #   primary SB.* code motion animates SAM cutouts cleanly for the remaining beat!
                if audio_dur > 0.0:
                    if (
                        not precomputed_motion_path
                        and motion_tier == "code_animation"
                        and cfg.liveliness.enabled
                        and audio_dur > (4.0 + float(cfg.liveliness.max_static_hold_sec))
                    ):
                        draw_target_sec = round(min(max(4.0, audio_dur * 0.55), 6.0), 2)
                    else:
                        draw_target_sec = round(
                            min(max(4.0, audio_dur - planned_motion_dur), 7.5), 2
                        )
                else:
                    draw_target_sec = 5.0

                # Hand-drawing ALWAYS plays FIRST in the final video (SAM 3 -> draw_animation)
                seg_res = segment_panel(image_path=draw_source_image, output_dir=work_dir)
                if seg_res.json_path:
                    intermediates_to_purge.append(seg_res.json_path)

                draw_res = animate_panel_drawing(
                    image_path=draw_source_image,
                    segmentation_results_path=seg_res.json_path,
                    frame_rate=cfg.execution.fps,
                    resize_wd=cfg.execution.output_width,
                    resize_ht=cfg.execution.output_height,
                    end_duration_sec=draw_end_duration_sec,
                    target_duration_sec=draw_target_sec,
                    draw_style=cfg.draw.style,
                    output_dir=work_dir,
                    run_context=run_ctx,
                )
                if str(draw_res.mode).lower() == "error" or not draw_res.video_path:
                    logger.warning(
                        "Hand-drawing animation failed for %s: %s",
                        subscene_id,
                        getattr(draw_res, "error", "no output video"),
                    )
                    continue
                active_visual_path = draw_res.video_path
                intermediates_to_purge.append(draw_res.video_path)

                if precomputed_motion_path:
                    stitched = stitch_hand_draw_and_motion(
                        draw_video_path=active_visual_path,
                        motion_video_path=precomputed_motion_path,
                        crossfade_sec=0.0,
                        fps=cfg.execution.fps,
                        width=cfg.execution.output_width,
                        height=cfg.execution.output_height,
                        run_context=run_ctx,
                    )
                    active_visual_path = stitched
                    intermediates_to_purge.append(stitched)
                    motion_applied = True
                elif will_run_motion and not use_motion_frame0:
                    # Legacy mode when use_motion_first_frame_for_drawing=False
                    motion_res = generate_subscene_motion_video(
                        panel_image_path=active_panel_path,
                        motion_prompt=motion_prompt,
                        scene_id=scene_id,
                        subscene_id=subscene_id,
                        resolution=motion_resolution,
                        output_dir=work_dir,
                        config=cfg,
                        run_context=run_ctx,
                        agent_name="SceneProducerAgent",
                    )
                    motion_calls = 1
                    if str(motion_res.status).lower() == "success" and motion_res.video_path:
                        intermediates_to_purge.append(motion_res.video_path)
                        stitched = stitch_hand_draw_and_motion(
                            draw_video_path=active_visual_path,
                            motion_video_path=motion_res.video_path,
                            crossfade_sec=0.15,
                            fps=cfg.execution.fps,
                            width=cfg.execution.output_width,
                            height=cfg.execution.output_height,
                            run_context=run_ctx,
                        )
                        active_visual_path = stitched
                        intermediates_to_purge.append(stitched)
                        motion_applied = True

                # Delegate remaining AV sync (Liveliness Canvas 2D / Visual Expansion / tpad) to AVSyncAgent
                sync_decision: AVSyncDecision = sync_subscene_av(
                    visual_video_path=active_visual_path,
                    audio_path=audio_path or "",
                    narration=narration,
                    panel_image_path=active_panel_path,
                    segmentation_path=seg_res.json_path,
                    motion_applied=motion_applied,
                    script_editable=script_editable,
                    audio_locked=audio_locked,
                    language=target_language,
                    style_direction=sub_plan.get("voice_direction") or scene_plan.get("voice_direction"),
                    prev_beat=prev_beat,
                    next_beat=next_beat,
                    scene_context=str(scene_plan.get("synopsis") or ""),
                    visual_description=str(sub_plan.get("visual_description") or ""),
                    is_primary_code_animator=(motion_tier == "code_animation" and not motion_applied),
                    reference_image_paths=selected_refs,
                    selective_colors=selective_colors,
                    color_bible=color_bible,
                    scene_id=scene_id,
                    subscene_id=subscene_id,
                    config=cfg,
                )
                sub_video = sync_decision.merged_video_path or active_visual_path
                draw_dur_actual = float(getattr(draw_res, "duration_sec", 0.0) or draw_target_sec or 0.0)
                callout_fade_local: Optional[float] = None
                deferred_entry: Optional[Dict[str, Any]] = None

                # Post-Video Native 1280x720 Pure-Vector <svg> Handling:
                # - RV7 default (defer_svg_to_master=True): saves crisp .svg/.png into
                #   `<output_dir>/overlays/<lang>/` and records timing in `svg_overlays.json`
                #   so `master_clean.mp4` stays 100% callout-free for zero-collision multilingual swaps!
                # - Legacy inline mode (defer_svg_to_master=False): composites onto `sub_video` immediately.
                if callouts and svg_stage != "pre_video" and sub_video and os.path.exists(sub_video):
                    overlay_layer = render_callout_overlay_rgba(
                        callouts=callouts,
                        panel_image_path=raw_panel_path,
                        width=cfg.execution.output_width,
                        height=cfg.execution.output_height,
                        color_bible=color_bible,
                        language=target_language,
                        safe_top_zone_pct=22.0,
                        supersample=2,
                        run_context=run_ctx,
                    )
                    if (
                        overlay_layer is not None
                        and overlay_layer.rgba_png_path
                        and os.path.exists(overlay_layer.rgba_png_path)
                    ):
                        intermediates_to_purge.append(overlay_layer.rgba_png_path)
                        if overlay_layer.svg_path:
                            intermediates_to_purge.append(overlay_layer.svg_path)
                        fade_start = max(0.0, round(draw_dur_actual - 0.35, 3))
                        if defer_svg_to_master:
                            ov_lang_dir = run_output_dir / "overlays" / target_language
                            ov_lang_dir.mkdir(parents=True, exist_ok=True)
                            ov_id = f"ov_{subscene_id}"
                            persisted_png = ov_lang_dir / f"{ov_id}.png"
                            shutil.copy2(overlay_layer.rgba_png_path, persisted_png)
                            persisted_svg_str: Optional[str] = None
                            if overlay_layer.svg_path and os.path.isfile(overlay_layer.svg_path):
                                persisted_svg = ov_lang_dir / f"{ov_id}.svg"
                                shutil.copy2(overlay_layer.svg_path, persisted_svg)
                                persisted_svg_str = str(persisted_svg)
                            primary_callout = callouts[0]
                            deferred_entry = {
                                "overlay_id": ov_id,
                                "panel_id": subscene_id,
                                "scene_number": part_num,
                                "subscene_number": idx,
                                "title": primary_callout.text,
                                "subtitle": primary_callout.subtitle,
                                "accent_hex": primary_callout.color,
                                "style": primary_callout.style,
                                "position": "top_left",
                                "language": target_language,
                                "svg_path": persisted_svg_str,
                                "png_path": str(persisted_png),
                                "start_offset_in_panel_sec": fade_start,
                                "timing_resolved": False,
                            }
                            svg_applied = True
                            svg_stage_used = "deferred_master"
                            callout_fade_local = fade_start
                            overlay_meta_path = overlay_layer.metadata_path
                            if overlay_meta_path:
                                overlay_metadata_paths.append(overlay_meta_path)
                        else:
                            composited = composite_svg_overlay_on_video(
                                video_path=sub_video,
                                overlay_rgba_png=overlay_layer.rgba_png_path,
                                fade_in_start_sec=fade_start,
                                fade_in_dur_sec=0.35,
                                fade_out_dur_sec=0.20,
                                fps=cfg.execution.fps,
                            )
                            if composited and os.path.exists(composited):
                                intermediates_to_purge.append(sub_video)
                                sub_video = composited
                                svg_applied = True
                                svg_stage_used = "post_video"
                                callout_fade_local = fade_start
                                overlay_meta_path = overlay_layer.metadata_path
                                if overlay_meta_path:
                                    overlay_metadata_paths.append(overlay_meta_path)

                sub_dur = utils.get_video_duration(sub_video) if sub_video and os.path.exists(sub_video) else 0.0
                if sub_video:
                    subscene_video_paths.append(sub_video)
                    subscene_draw_durations.append(draw_dur_actual)
                    subscene_clip_durations.append(
                        sub_dur if sub_dur > 0 else max(draw_dur_actual, audio_dur)
                    )
                    subscene_callout_local_times.append(callout_fade_local)
                    subscene_deferred_overlays.append(deferred_entry)
                    intermediates_to_purge.append(sub_video)
                    if state is not None:
                        state[f"part_{part_num}_sub_{idx}"] = sub_video

                sub_results.append(
                    SubSceneProductionResult(
                        subscene_number=idx,
                        subscene_id=subscene_id,
                        panel_image_path=active_panel_path,
                        hand_draw_ran_first=True,
                        used_motion_first_frame=used_motion_first_frame,
                        motion_tier=motion_tier,
                        motion_resolution=motion_resolution if motion_applied else None,
                        draw_target_duration_sec=draw_target_sec,
                        motion_video_calls=motion_calls,
                        motion_video_applied=motion_applied,
                        liveliness_applied=sync_decision.liveliness_applied,
                        svg_overlay_applied=svg_applied,
                        svg_overlay_stage=svg_stage_used,
                        overlay_metadata_path=overlay_meta_path,
                        audio_path=sync_decision.final_audio_path or audio_path,
                        video_path=sub_video,
                        duration_seconds=round(float(sub_dur), 3),
                        av_sync_action=sync_decision.action,
                        narration=sync_decision.final_narration or narration,
                    )
                )

        # Step 6: Concatenate into part_{N}_clean.mp4 with RV3 cinema fadewhite + calm breathing pauses (24fps)
        eff_transition = str(getattr(cfg.execution, "scene_transition", "fadewhite") or "none").strip().lower()
        eff_transition_sec = float(getattr(cfg.execution, "scene_transition_sec", 0.45))
        eff_breath_sec = float(getattr(cfg.execution, "subscene_breath_sec", 0.35))
        part_filename = f"part_{part_num}_clean.mp4"
        part_clean = concatenate_scene_videos_tool_fn(
            scene_video_paths=subscene_video_paths,
            output_filename=part_filename,
            output_dir=work_dir,
            width=cfg.execution.output_width,
            height=cfg.execution.output_height,
            fps=cfg.execution.fps,
            transition=eff_transition,
            transition_sec=eff_transition_sec,
            breath_sec=eff_breath_sec,
        )

        # Compute exact sound-design timestamps across the stitched scene timeline:
        # - draw_windows: active ink-stroke drawing intervals
        # - transition_times: sub-scene wipe/fade boundaries for subtle wipe whoosh
        # - callout_times: post-video <svg> callout fade-in moments for crisp pop chime
        draw_windows: List[tuple[float, float]] = []
        transition_times: List[float] = []
        callout_times: List[float] = []
        multi_clip = len(subscene_video_paths) >= 2
        if multi_clip and eff_transition in ("fadewhite", "fade"):
            between_clip_shift = max(0.0, eff_breath_sec)
        elif multi_clip and eff_transition in ("slideleft", "smoothleft"):
            between_clip_shift = max(0.0, eff_breath_sec) - max(0.0, eff_transition_sec)
        else:
            between_clip_shift = 0.0

        scene_deferred_overlays: List[Dict[str, Any]] = []
        cursor_sec = 0.0
        for clip_idx, (clip_dur, draw_dur, callout_local, def_ov) in enumerate(
            zip(
                subscene_clip_durations,
                subscene_draw_durations,
                subscene_callout_local_times,
                subscene_deferred_overlays,
            )
        ):
            clip_start = max(0.0, cursor_sec + (between_clip_shift if clip_idx > 0 else 0.0))
            if clip_idx > 0 and eff_transition != "none":
                transition_times.append(round(max(0.0, cursor_sec), 3))
            if draw_dur > 0.05:
                win_end = round(clip_start + min(clip_dur, draw_dur), 3)
                if win_end > clip_start + 0.05:
                    draw_windows.append((round(clip_start, 3), win_end))
            if callout_local is not None:
                callout_times.append(round(clip_start + float(callout_local), 3))
            if def_ov is not None:
                local_start = round(
                    clip_start + float(def_ov.get("start_offset_in_panel_sec", 0.0)), 3
                )
                local_end = round(max(local_start + 0.5, clip_start + max(0.5, clip_dur) - 0.1), 3)
                def_ov["scene_local_start_sec"] = local_start
                def_ov["scene_local_end_sec"] = local_end
                def_ov["duration_sec"] = round(local_end - local_start, 3)
                def_ov["start_sec"] = local_start
                def_ov["end_sec"] = local_end
                scene_deferred_overlays.append(def_ov)
            cursor_sec = clip_start + max(0.0, clip_dur)

        if scene_deferred_overlays:
            svg_manifest_path = run_output_dir / "svg_overlays.json"
            with _SVG_MANIFEST_LOCK:
                existing_ovs = load_svg_overlays_manifest(svg_manifest_path)
                filtered = [
                    item
                    for item in existing_ovs
                    if int(item.get("scene_number") or 0) != part_num
                ]
                filtered.extend(scene_deferred_overlays)
                filtered.sort(
                    key=lambda it: (
                        int(it.get("scene_number") or 0),
                        int(it.get("subscene_number") or 0),
                    )
                )
                save_svg_overlays_manifest(filtered, svg_manifest_path)

        marker_foley_applied = False
        studio_sfx_applied = False
        sfx_enabled = bool(getattr(cfg.audio, "enable_sfx_library", True))
        has_sfx_events = bool(draw_windows or transition_times or callout_times)
        if sfx_enabled and part_clean and os.path.exists(part_clean) and has_sfx_events:
            sfx_out = mix_studio_sound_design(
                video_path=part_clean,
                draw_windows=draw_windows,
                transition_times=transition_times,
                callout_times=callout_times,
                chapter_times=None,
                enable_ambient_bed=False,  # Seamless ambient pad mixed once across full master_clean!
                enable_marker_foley=bool(getattr(cfg.audio, "enable_marker_foley", True)),
                enable_whoosh=bool(getattr(cfg.audio, "enable_transition_whoosh", True)),
                enable_callout_pop=bool(getattr(cfg.audio, "enable_callout_pop", True)),
                enable_chapter_swell=False,
                output_path=part_clean,
                library_dir=getattr(cfg.audio, "sfx_library_dir", None),
                config=cfg,
            )
            if sfx_out and os.path.exists(sfx_out):
                part_clean = sfx_out
                studio_sfx_applied = True
                marker_foley_applied = bool(getattr(cfg.audio, "enable_marker_foley", True) and draw_windows)
        elif (
            bool(getattr(cfg.audio, "enable_marker_foley", True))
            and draw_windows
            and part_clean
            and os.path.exists(part_clean)
        ):
            foley_out = mix_marker_foley(
                video_path=part_clean,
                draw_windows=draw_windows,
                output_path=part_clean,
                volume_db=float(getattr(cfg.audio, "marker_foley_volume_db", -24.0)),
            )
            if foley_out and os.path.exists(foley_out):
                part_clean = foley_out
                marker_foley_applied = True

        part_dur = utils.get_video_duration(part_clean) if part_clean and os.path.exists(part_clean) else 0.0
        last_panel = panel_paths[-1] if panel_paths else None

        if state is not None:
            state[f"part_{part_num}_master_video"] = part_clean
            if overlay_metadata_paths:
                existing_meta = list(state.get("overlay_metadata_paths") or [])
                for meta_path in overlay_metadata_paths:
                    if meta_path not in existing_meta:
                        existing_meta.append(meta_path)
                state["overlay_metadata_paths"] = existing_meta
            if scene_deferred_overlays:
                existing_def = [
                    item
                    for item in (state.get("deferred_svg_overlays") or [])
                    if int(item.get("scene_number") or 0) != part_num
                ]
                existing_def.extend(scene_deferred_overlays)
                state["deferred_svg_overlays"] = existing_def

        # Step 7: Purge intermediate subscene work files when keep_intermediates=False
        purged = 0
        if not keep_intermediates and part_clean and os.path.exists(part_clean):
            # Preserve part_N_clean.mp4, last_panel (for prev_scene_ref), and overlay metadata
            preserve_list = [part_clean]
            if last_panel:
                preserve_list.append(last_panel)
            preserve_list.extend(overlay_metadata_paths)
            purged = _purge_intermediate_files(intermediates_to_purge, preserve=preserve_list)

        return SceneProductionResult(
            part_number=part_num,
            scene_id=scene_id,
            status="completed" if (part_clean and os.path.exists(part_clean)) else "failed",
            references_used=final_refs_used,
            references_dropped_on_retry=references_dropped_on_retry,
            grid_image_path=grid_path,
            grid_attempts=attempts,
            grid_qa_passed=bool(qa_report.passed) if qa_report is not None else True,
            panel_paths=panel_paths,
            overlay_metadata_paths=overlay_metadata_paths,
            deferred_svg_overlays=scene_deferred_overlays,
            subscenes=sub_results,
            part_clean_video_path=part_clean,
            duration_seconds=round(float(part_dur), 3),
            last_panel_path=last_panel,
            purged_intermediates=purged,
            single_pass_tts_used=single_pass_tts_used,
            marker_foley_applied=marker_foley_applied,
            studio_sfx_applied=studio_sfx_applied,
            draw_windows=draw_windows,
            transition_times=transition_times,
            callout_times=callout_times,
        )


def produce_scene_tool(
    tool_context: Context,
    scene_number: int,
    prev_scene_ref: str = "",
    max_grid_retries: int = 2,
    keep_intermediates: bool = False,
) -> str:
    """ADK tool wrapper executing full production of ``scene_number`` into ``part_N_clean.mp4``."""
    state = getattr(tool_context, "state", {}) or {}
    script = state.get("storyboard_script") or (state.get("production_plan") or {}).get("scenes") or []
    scene_plan = next((s for s in script if int(s.get("part_number", 0)) == int(scene_number)), None)
    if not scene_plan:
        return json.dumps({"status": "FAILED", "error": f"Scene {scene_number} not found in state."})

    res = produce_scene(
        scene_plan=scene_plan,
        target_language=str(state.get("target_language") or "english"),
        script_editable=bool(state.get("script_editable", not state.get("verbatim_mode", False))),
        audio_locked=bool(state.get("audio_locked", False)),
        master_audio_path=state.get("master_audio_path"),
        prev_scene_ref=prev_scene_ref.strip() or None,
        max_grid_retries=max_grid_retries,
        keep_intermediates=keep_intermediates,
        state=state,
    )
    return res.model_dump_json()


SCENE_PRODUCER_INSTRUCTION = (
    "You are SceneProducerAgent (gemini-4-helium, medium thinking) for Storyboard AI v2.\n"
    "WORKFLOW PER SCENE:\n"
    "1. Call `select_scene_references` capping visual references strictly at <= max_references (2-3).\n"
    "2. Call `generate_storyboard_grid` (2K whiteboard + selective color, minimal thinking) and "
    "`slice_grid_panels` (borderless 16:9 panels).\n"
    "3. Call `evaluate_grid_quality` Vision QA; retry up to max_grid_retries if hands, panel numbers, "
    "or artifacts are detected.\n"
    "4. Call `apply_vector_text_overlay` ONLY on panels where Vision QA flags missing/mangled text "
    "or high-value annotations (never force text onto clean panels).\n"
    "5. Per sub-scene: synthesize TTS propagating dynamic `target_language` (or `slice_user_audio` "
    "if audio_locked) FIRST for audio-paced timing; when motion is enabled, generate at most 1x "
    "motion clip (`generate_motion_video_once`), draw its exact Frame #0 (`segment_panel_sam3` -> "
    "`animate_whiteboard_drawing` with `end_duration_sec=0`), and stitch `[hand_draw, motion]` "
    "with `crossfade_sec=0.0` so hand-drawing ALWAYS plays FIRST seamlessly into live motion; "
    "delegate AV sync to AVSyncAgent and concatenate `part_N_clean.mp4`."
)


def create_scene_producer_agent(
    config: Optional[StoryboardConfig] = None,
    model: Optional[Any] = None,
    include_sub_agents: bool = True,
) -> Agent:
    """Build the real ADK 2.11 ``SceneProducerAgent`` pinned to ``gemini-4-helium`` (``medium``)."""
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
            create_av_sync_agent(config=cfg, model=model),
            create_liveliness_agent(config=cfg, model=model),
        ]
        if include_sub_agents
        else []
    )
    return Agent(
        name="SceneProducerAgent",
        description=(
            "Per-scene production agent (gemini-4-helium medium). Handles capped references, "
            "full-bleed 2x2/3x3/3x2 2K whiteboard grids + Vision QA retries, selective vector SVG "
            "overlays, audio-first hand-drawing, bounded <=1 motion video, Canvas 2D liveliness, "
            "dynamic-language TTS, and AVSync."
        ),
        model=model if model is not None else model_id,
        instruction=SCENE_PRODUCER_INSTRUCTION,
        generate_content_config=gen_cfg,
        sub_agents=sub_agents,
        tools=[
            produce_scene_tool,
            select_scene_references,
            generate_storyboard_grid,
            slice_grid_panels,
            evaluate_grid_quality,
            apply_vector_text_overlay,
            segment_panel_sam3,
            animate_whiteboard_drawing,
            animate_panel_liveliness,
            generate_motion_video_once,
            synthesize_tts_audio,
            slice_user_audio,
            merge_av_clip,
            concat_videos,
        ],
    )


__all__ = [
    "SCENE_PRODUCER_INSTRUCTION",
    "SceneProductionResult",
    "SubSceneProductionResult",
    "create_scene_producer_agent",
    "produce_scene",
    "produce_scene_tool",
]
