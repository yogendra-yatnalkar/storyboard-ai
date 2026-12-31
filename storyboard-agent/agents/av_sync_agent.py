"""AVSyncAgent for Storyboard AI v2.

Runs on ``gemini-4-helium`` with ``thinking_level="medium"``.
Resolves audio/visual duration mismatches cleanly without brittle cuts or
unauthorized script/audio edits:

1. Short static hold (``audio - visual <= max_static_hold_sec`` and
   ``visual - audio <= max_silence_pad_sec``):
   Passes directly through ``merge_audio_video_tool_fn`` (gentle ``tpad`` hold).
2. Long audio (``audio - visual > max_static_hold_sec``) -> **Dynamic Visual Expansion**:
   - Leaves script and audio 100% UNTOUCHED!
   - Splits the long narration at natural sentence/clause boundaries into extra
     whiteboard panel beats.
   - When ``>= 3`` extra panels are needed, batches them into a single ``2x2`` (3-4)
     or ``3x2`` (5-6) storyboard grid call + slices borderless panels; when 1-2
     extra panels are needed, generates clean individual whiteboard panels.
   - Hand-draws each extra panel, concatenates them after the base visual clip,
     and merges with the untouched audio.
3. Long visual (``visual - audio > max_silence_pad_sec``):
   - If ``script_editable=True and not audio_locked``: generates cohesive filler
     narration via ``generate_filler_narration``, synthesizes updated TTS audio
     in the active target language, and merges.
   - Else (``script_editable=False`` OR ``audio_locked=True``): NEVER touches
     script or audio! Retimes ``animate_panel_drawing(target_duration_sec=audio_dur)``
     so hand-drawing finishes gracefully with the locked audio.
"""

from __future__ import annotations

import logging
import math
import os
import re
from typing import Any, List, Literal, Optional, Sequence

from google.adk import Agent, Context
from pydantic import BaseModel, Field

from agents.liveliness_agent import extract_video_final_frame, generate_panel_liveliness
from core.config import StoryboardConfig, get_default_config
from core.cost_engine import BudgetExceededError, attribution_scope, get_current_ledger
from core.model_registry import get_model_registry
from core.run_context import get_current_config, get_current_run_context
from tools import utils
from tools.adk_tools import (
    animate_panel_liveliness,
    animate_whiteboard_drawing,
    concat_videos,
    generate_storyboard_grid,
    merge_av_clip,
    normalize_scene_plan_for_grid,
    refine_or_expand_narration,
    segment_panel_sam3,
    slice_grid_panels,
    synthesize_tts_audio,
)
from tools.draw_animation import animate_panel_drawing
from tools.grid_panel_tool import generate_storyboard_grid as _gen_grid_impl
from tools.grid_panel_tool import slice_grid_into_panels as _slice_grid_impl
from tools.image_gen_tool import generate_image
from tools.media_tools import concatenate_scene_videos_tool_fn, merge_audio_video_tool_fn
from tools.narration_refiner import generate_filler_narration
from tools.segmentation_tool import segment_panel
from tools.tts_tool import synthesize_tts_audio as _synth_tts_impl

logger = logging.getLogger(__name__)

AVSyncAction = Literal[
    "pass_tpad",
    "liveliness_canvas",
    "expand_visuals",
    "add_filler_narration",
    "retime_drawing",
]

DEFAULT_MAX_SILENCE_PAD_SEC = 2.0
DEFAULT_EXTRA_PANEL_DRAW_SEC = 6.0


class AVSyncDecision(BaseModel):
    """Structured outcome returned by ``AVSyncAgent`` for a single sub-scene."""

    action: AVSyncAction
    audio_duration_sec: float
    visual_duration_sec: float
    delta_sec: float
    script_editable: bool = True
    audio_locked: bool = False
    liveliness_applied: bool = False
    liveliness_backend: Optional[str] = None
    liveliness_duration_sec: float = 0.0
    extra_panels_generated: int = 0
    grid_batched: bool = False
    grid_layout_used: Optional[str] = None
    extra_panel_paths: List[str] = Field(default_factory=list)
    filler_added: bool = False
    retimed_duration_sec: Optional[float] = None
    merged_video_path: Optional[str] = None
    final_audio_path: Optional[str] = None
    final_narration: str = ""
    notes: str = ""


def _resolve_cfg(config: Optional[StoryboardConfig] = None) -> StoryboardConfig:
    if config is not None:
        return config
    try:
        return get_current_config()
    except Exception:  # pylint: disable=broad-exception-caught
        return get_default_config()


def split_narration_into_expansion_beats(
    narration: str,
    target_segments: int,
) -> List[str]:
    """Split a long narration at natural sentence/clause boundaries for visual expansion.

    Never alters words; only groups clauses to guide extra whiteboard panel prompts.
    """
    clean = (narration or "").strip()
    count = max(1, int(target_segments))
    if not clean:
        return [f"Continuation visual beat {i}" for i in range(1, count + 1)]

    # Split first by sentences, then clauses if more segments are required
    sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", clean) if s.strip()]
    units: List[str] = sentences
    if len(units) < count:
        clauses: List[str] = []
        for sent in units:
            parts = [c.strip() for c in re.split(r"(?<=[,;:\u2014-])\s+", sent) if c.strip()]
            clauses.extend(parts if parts else [sent])
        units = clauses

    if len(units) < count:
        words = clean.split()
        if len(words) >= count:
            step = max(1, len(words) // count)
            grouped = []
            for idx in range(count):
                chunk = words[idx * step :] if idx == count - 1 else words[idx * step : (idx + 1) * step]
                grouped.append(" ".join(chunk))
            return grouped
        return units + [units[-1]] * (count - len(units))

    # Group units evenly into `count` buckets preserving chronological order
    buckets: List[str] = []
    per_bucket = len(units) / float(count)
    for idx in range(count):
        start = int(round(idx * per_bucket))
        end = int(round((idx + 1) * per_bucket))
        if idx == count - 1:
            end = len(units)
        slice_units = units[start:end] or [units[min(start, len(units) - 1)]]
        buckets.append(" ".join(slice_units))
    return buckets


def _is_budget_capped() -> bool:
    ledger = get_current_ledger()
    return bool(ledger is not None and ledger.is_hard_cap_exceeded())


def _generate_extra_expansion_panels(
    expansion_beats: Sequence[str],
    *,
    scene_id: Optional[str],
    subscene_id: Optional[str],
    reference_image_paths: Optional[Sequence[str]],
    selective_colors: Optional[Sequence[str]],
    color_bible: Optional[dict[str, str]] = None,
    cfg: StoryboardConfig,
    run_context: Any,
) -> tuple[List[str], bool, Optional[str], bool]:
    """Generate extra whiteboard panels, batching into 2x2/3x2 grid when >= 3 panels needed.

    Short-circuits immediately upon ``BudgetExceededError`` or budget-guardrail abort
    (returns ``budget_aborted=True``) instead of looping repeated retries.
    """
    if _is_budget_capped():
        return [], False, None, True

    needed = len(expansion_beats)
    work_dir = utils.get_work_dir()
    refs = list(reference_image_paths or [])[: cfg.reference_search.max_references]

    if needed >= 3:
        layout = "2x2" if needed <= 4 else "3x2"
        grid_slots = 4 if layout == "2x2" else 6
        padded_subscenes = []
        for idx in range(grid_slots):
            beat_text = (
                expansion_beats[idx]
                if idx < needed
                else f"Visual epilogue continuing: {expansion_beats[-1]}"
            )
            padded_subscenes.append(
                {
                    "subscene_number": idx + 1,
                    "visual_description": (
                        f"Clean whiteboard selective-color continuation panel illustrating: {beat_text}"
                    ),
                }
            )
        normalized_expansion_plan = normalize_scene_plan_for_grid(
            {
                "title": f"Visual Expansion ({scene_id or 'scene'})",
                "description": f"Visual Expansion ({scene_id or 'scene'})",
                "selective_colors": list(selective_colors or []),
                "subscenes": padded_subscenes,
            }
        )
        try:
            grid_path = _gen_grid_impl(
                scene_plan=normalized_expansion_plan,
                reference_image_paths=refs or None,
                layout=layout,
                selective_colors=selective_colors,
                color_bible=color_bible,
                output_dir=work_dir,
                config=cfg,
                run_context=run_context,
                scene_id=scene_id,
            )
        except BudgetExceededError:
            logger.warning("[AVSyncAgent] Grid visual expansion short-circuited on BudgetExceededError.")
            return [], False, None, True

        if grid_path and os.path.exists(grid_path):
            sliced = _slice_grid_impl(
                grid_image_path=grid_path,
                output_dir=work_dir,
                target_width=cfg.execution.output_width,
                target_height=cfg.execution.output_height,
                layout=layout,
                config=cfg,
                run_context=run_context,
            )
            if sliced:
                return sliced[:needed], True, layout, False
        elif _is_budget_capped():
            logger.warning("[AVSyncAgent] Grid visual expansion aborted due to hard budget cap.")
            return [], False, None, True

    # 1-2 extra panels (or non-budget fallback): generate individual panels with immediate abort on budget cap
    panel_paths: List[str] = []
    color_hint = ", ".join(selective_colors or ["crimson red", "warm gold"])
    for idx, beat in enumerate(expansion_beats, start=1):
        if _is_budget_capped():
            return panel_paths, False, None, True
        prompt = (
            f"Single 16:9 whiteboard marker illustration on pure #FFFFFF white canvas, "
            f"crisp bold black ink contours with selective {color_hint} accents, "
            f"zero hands, zero markers, zero panel numbers. Scene continuation {idx}: {beat}"
        )
        try:
            res = generate_image(
                prompt=prompt,
                reference_image_paths=refs or None,
                output_dir=work_dir,
                filename_prefix=f"expand_panel_{subscene_id or 'sub'}_{idx}",
                config=cfg,
                run_context=run_context,
                scene_id=scene_id,
                subscene_id=subscene_id,
                agent_name="AVSyncAgent",
            )
        except BudgetExceededError:
            logger.warning("[AVSyncAgent] Individual visual expansion short-circuited on BudgetExceededError.")
            return panel_paths, False, None, True

        err_low = str(getattr(res, "error", "") or "").lower()
        if not res.image_path or not os.path.exists(res.image_path):
            if _is_budget_capped() or "budget" in err_low:
                logger.warning("[AVSyncAgent] Short-circuiting visual expansion after budget abort.")
                return panel_paths, False, None, True
            break
        panel_paths.append(res.image_path)
    return panel_paths, False, None, False


def sync_subscene_av(
    visual_video_path: str,
    audio_path: str,
    narration: str,
    *,
    panel_image_path: Optional[str] = None,
    segmentation_path: Optional[str] = None,
    motion_applied: bool = False,
    script_editable: bool = True,
    audio_locked: bool = False,
    language: str = "english",
    voice: Optional[str] = None,
    style_direction: Optional[str] = None,
    prev_beat: str = "",
    next_beat: str = "",
    scene_context: str = "",
    visual_description: str = "",
    is_primary_code_animator: bool = False,
    reference_image_paths: Optional[Sequence[str]] = None,
    selective_colors: Optional[Sequence[str]] = None,
    color_bible: Optional[dict[str, str]] = None,
    max_static_hold_sec: Optional[float] = None,
    max_silence_pad_sec: float = DEFAULT_MAX_SILENCE_PAD_SEC,
    target_extra_panel_sec: float = DEFAULT_EXTRA_PANEL_DRAW_SEC,
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
    config: Optional[StoryboardConfig] = None,
) -> AVSyncDecision:
    """Synchronize a single sub-scene's visual clip and narration audio cleanly."""
    cfg = _resolve_cfg(config)
    run_ctx = get_current_run_context()
    if max_static_hold_sec is not None:
        eff_max_hold = float(max_static_hold_sec)
    elif cfg.liveliness.enabled:
        eff_max_hold = float(cfg.liveliness.max_static_hold_sec)
    else:
        eff_max_hold = float(cfg.execution.static_hold_max_seconds)

    with attribution_scope(scene_id=scene_id, subscene_id=subscene_id, agent_name="AVSyncAgent"):
        audio_dur = float(utils.get_audio_duration(audio_path))
        visual_dur = float(utils.get_video_duration(visual_video_path))
        delta = round(audio_dur - visual_dur, 3)

        # Case 1: Within tolerances -> gentle tpad hold / minimal silence pad
        if delta <= eff_max_hold and (visual_dur - audio_dur) <= max_silence_pad_sec:
            merged = merge_audio_video_tool_fn(
                video_path=visual_video_path,
                audio_path=audio_path,
                output_dir=utils.get_work_dir(),
            )
            return AVSyncDecision(
                action="pass_tpad",
                audio_duration_sec=audio_dur,
                visual_duration_sec=visual_dur,
                delta_sec=delta,
                script_editable=script_editable,
                audio_locked=audio_locked,
                merged_video_path=merged,
                final_audio_path=audio_path,
                final_narration=narration,
                notes=f"Audio/visual delta ({delta:+.2f}s) within hold/silence bounds; merged via tpad.",
            )

        # Case 2a: Zero-Freeze Liveliness Canvas 2D when remaining <= max_canvas_duration_sec (12s)
        max_canvas_dur = float(cfg.liveliness.max_canvas_duration_sec)
        if (
            eff_max_hold < delta <= max_canvas_dur
            and cfg.liveliness.enabled
            and (panel_image_path or motion_applied)
        ):
            # 0-Jump-Cut Handoff: when Omni motion ran before Liveliness (hand_draw -> omni -> liveliness),
            # extract the exact final frame of the visual clip as t=0 base image and omit pre-Omni SAM layers!
            liveliness_base_img = panel_image_path
            liveliness_seg_path = segmentation_path
            if motion_applied:
                extracted_end = extract_video_final_frame(
                    visual_video_path,
                    work_dir=utils.get_work_dir(),
                    prefix=f"omni_end_{subscene_id or 'sub'}",
                )
                if extracted_end and os.path.exists(extracted_end):
                    liveliness_base_img = extracted_end
                liveliness_seg_path = None

            if liveliness_base_img and os.path.exists(liveliness_base_img):
                live_res = generate_panel_liveliness(
                    panel_image_path=liveliness_base_img,
                    duration_sec=delta,
                    narration=narration,
                    visual_description=visual_description,
                    is_primary_code_animator=is_primary_code_animator,
                    segmentation_path=liveliness_seg_path,
                    selective_colors=selective_colors,
                    color_bible=color_bible,
                    scene_id=scene_id,
                    subscene_id=subscene_id,
                    output_dir=utils.get_work_dir(),
                    config=cfg,
                )
                if live_res.video_path and os.path.exists(live_res.video_path):
                    combined_name = f"liveliness_{subscene_id or 'sub'}.mp4"
                    stitched_visual = concatenate_scene_videos_tool_fn(
                        scene_video_paths=[visual_video_path, live_res.video_path],
                        output_filename=combined_name,
                        output_dir=utils.get_work_dir(),
                        width=cfg.execution.output_width,
                        height=cfg.execution.output_height,
                        fps=cfg.liveliness.fps,
                        transition="none",
                        breath_sec=0.0,
                    )
                    active_visual = (
                        stitched_visual
                        if (stitched_visual and os.path.exists(stitched_visual))
                        else visual_video_path
                    )
                    merged = merge_audio_video_tool_fn(
                        video_path=active_visual,
                        audio_path=audio_path,
                        output_dir=utils.get_work_dir(),
                    )
                    return AVSyncDecision(
                        action="liveliness_canvas",
                        audio_duration_sec=audio_dur,
                        visual_duration_sec=visual_dur,
                        delta_sec=delta,
                        script_editable=script_editable,
                        audio_locked=audio_locked,
                        liveliness_applied=True,
                        liveliness_backend=live_res.backend,
                        liveliness_duration_sec=round(float(live_res.duration_sec or delta), 3),
                        merged_video_path=merged,
                        final_audio_path=audio_path,
                        final_narration=narration,
                        notes=(
                            f"Eliminated {delta:.2f}s static hold via LivelinessAgent "
                            f"({live_res.backend}, motion_handoff={motion_applied}, 0-jump-cut)."
                        ),
                    )

        # Case 2b: audio - visual > max_canvas_duration_sec (or liveliness disabled) -> Dynamic Visual Expansion!
        if delta > eff_max_hold:
            deficit = audio_dur - visual_dur
            extra_count = max(1, min(6, math.ceil(deficit / max(3.5, target_extra_panel_sec))))
            # Split entire narration into (1 base + extra_count) beats; take trailing extra beats
            all_beats = split_narration_into_expansion_beats(narration, target_segments=extra_count + 1)
            extra_beats = all_beats[1:] if len(all_beats) > 1 else all_beats

            continuity_refs = list(reference_image_paths or [])
            if panel_image_path and os.path.exists(panel_image_path) and panel_image_path not in continuity_refs:
                continuity_refs.insert(0, panel_image_path)

            extra_panels, grid_batched, grid_layout, budget_aborted = _generate_extra_expansion_panels(
                extra_beats,
                scene_id=scene_id,
                subscene_id=subscene_id,
                reference_image_paths=continuity_refs,
                selective_colors=selective_colors,
                color_bible=color_bible,
                cfg=cfg,
                run_context=run_ctx,
            )

            if budget_aborted and not extra_panels:
                merged = merge_audio_video_tool_fn(
                    video_path=visual_video_path,
                    audio_path=audio_path,
                    output_dir=utils.get_work_dir(),
                )
                return AVSyncDecision(
                    action="pass_tpad",
                    audio_duration_sec=audio_dur,
                    visual_duration_sec=visual_dur,
                    delta_sec=delta,
                    script_editable=script_editable,
                    audio_locked=audio_locked,
                    merged_video_path=merged,
                    final_audio_path=audio_path,
                    final_narration=narration,
                    notes=(
                        "Visual expansion short-circuited due to budget cap; "
                        "merged cleanly via tpad without repeated retries."
                    ),
                )

            extra_videos: List[str] = []
            per_extra_dur = max(3.0, deficit / max(1, len(extra_panels)))
            for extra_panel in extra_panels:
                seg_res = segment_panel(image_path=extra_panel, output_dir=utils.get_work_dir())
                draw_res = animate_panel_drawing(
                    image_path=extra_panel,
                    segmentation_results_path=seg_res.json_path,
                    frame_rate=cfg.execution.fps,
                    resize_wd=cfg.execution.output_width,
                    resize_ht=cfg.execution.output_height,
                    target_duration_sec=per_extra_dur,
                    draw_style=cfg.draw.style,
                    output_dir=utils.get_work_dir(),
                    run_context=run_ctx,
                )
                if (
                    str(draw_res.mode).lower() != "error"
                    and draw_res.video_path
                    and os.path.exists(draw_res.video_path)
                ):
                    extra_videos.append(draw_res.video_path)

            active_visual = visual_video_path
            if extra_videos:
                combined_name = f"avsync_expanded_{subscene_id or 'sub'}.mp4"
                concat_res = concatenate_scene_videos_tool_fn(
                    scene_video_paths=[visual_video_path] + extra_videos,
                    output_filename=combined_name,
                    output_dir=utils.get_work_dir(),
                    width=cfg.execution.output_width,
                    height=cfg.execution.output_height,
                    fps=cfg.execution.fps,
                    transition=cfg.execution.scene_transition,
                    transition_sec=cfg.execution.scene_transition_sec,
                    breath_sec=cfg.execution.subscene_breath_sec,
                )
                if concat_res and os.path.exists(concat_res):
                    active_visual = concat_res

            merged = merge_audio_video_tool_fn(
                video_path=active_visual,
                audio_path=audio_path,
                output_dir=utils.get_work_dir(),
            )
            return AVSyncDecision(
                action="expand_visuals",
                audio_duration_sec=audio_dur,
                visual_duration_sec=visual_dur,
                delta_sec=delta,
                script_editable=script_editable,
                audio_locked=audio_locked,
                extra_panels_generated=len(extra_panels),
                grid_batched=grid_batched,
                grid_layout_used=grid_layout,
                extra_panel_paths=extra_panels,
                merged_video_path=merged,
                final_audio_path=audio_path,
                final_narration=narration,  # Script & audio 100% untouched!
                notes=(
                    f"Dynamic Visual Expansion generated {len(extra_panels)} extra panel(s) "
                    f"(grid_batched={grid_batched}, layout={grid_layout}); script/audio untouched."
                ),
            )

        # Case 3: visual - audio > max_silence_pad_sec
        excess_visual = visual_dur - audio_dur
        if script_editable and not audio_locked:
            expanded_narration = generate_filler_narration(
                current_beat=narration,
                prev_beat=prev_beat,
                next_beat=next_beat,
                target_add_seconds=excess_visual,
                language=language,
                script_editable=True,
                scene_context=scene_context or None,
                scene_id=scene_id,
                subscene_id=subscene_id,
                agent_name="AVSyncAgent",
            )
            tts_res = _synth_tts_impl(
                text=expanded_narration,
                voice=voice,
                language=language,
                style_direction=style_direction,
                output_dir=utils.get_work_dir(),
                scene_id=scene_id,
                subscene_id=subscene_id,
                agent_name="AVSyncAgent",
            )
            new_audio = (tts_res or {}).get("audio_path") or audio_path
            merged = merge_audio_video_tool_fn(
                video_path=visual_video_path,
                audio_path=new_audio,
                output_dir=utils.get_work_dir(),
            )
            return AVSyncDecision(
                action="add_filler_narration",
                audio_duration_sec=audio_dur,
                visual_duration_sec=visual_dur,
                delta_sec=delta,
                script_editable=script_editable,
                audio_locked=audio_locked,
                filler_added=True,
                merged_video_path=merged,
                final_audio_path=new_audio,
                final_narration=expanded_narration,
                notes=f"Added cohesive filler narration (+{excess_visual:.2f}s) in {language}.",
            )

        # Locked script OR locked audio -> retime hand-drawing speed without touching script/audio!
        retimed_visual = visual_video_path
        if panel_image_path and os.path.exists(panel_image_path):
            draw_res = animate_panel_drawing(
                image_path=panel_image_path,
                segmentation_results_path=segmentation_path,
                frame_rate=cfg.execution.fps,
                resize_wd=cfg.execution.output_width,
                resize_ht=cfg.execution.output_height,
                target_duration_sec=max(1.5, audio_dur),
                draw_style=cfg.draw.style,
                output_dir=utils.get_work_dir(),
                run_context=run_ctx,
            )
            if (
                str(draw_res.mode).lower() != "error"
                and draw_res.video_path
                and os.path.exists(draw_res.video_path)
            ):
                retimed_visual = draw_res.video_path

        merged = merge_audio_video_tool_fn(
            video_path=retimed_visual,
            audio_path=audio_path,
            output_dir=utils.get_work_dir(),
        )
        return AVSyncDecision(
            action="retime_drawing",
            audio_duration_sec=audio_dur,
            visual_duration_sec=visual_dur,
            delta_sec=delta,
            script_editable=script_editable,
            audio_locked=audio_locked,
            retimed_duration_sec=round(max(1.5, audio_dur), 3),
            merged_video_path=merged,
            final_audio_path=audio_path,
            final_narration=narration,  # Untouched!
            notes=(
                f"Script/audio locked (script_editable={script_editable}, audio_locked={audio_locked}); "
                f"retimed draw_animation to {max(1.5, audio_dur):.2f}s without altering script/audio."
            ),
        )


def resolve_av_sync_tool(
    tool_context: Context,
    visual_video_path: str,
    audio_path: str,
    narration: str,
    panel_image_path: str = "",
    segmentation_path: str = "",
    scene_number: int = 1,
    subscene_number: int = 1,
    prev_beat: str = "",
    next_beat: str = "",
    scene_context: str = "",
) -> str:
    """Resolve audio/visual duration sync for a sub-scene using AVSyncAgent policies."""
    state = getattr(tool_context, "state", {}) or {}
    decision = sync_subscene_av(
        visual_video_path=visual_video_path,
        audio_path=audio_path,
        narration=narration,
        panel_image_path=panel_image_path.strip() or None,
        segmentation_path=segmentation_path.strip() or None,
        script_editable=bool(state.get("script_editable", not state.get("verbatim_mode", False))),
        audio_locked=bool(state.get("audio_locked", False)),
        language=str(state.get("target_language") or "english"),
        prev_beat=prev_beat,
        next_beat=next_beat,
        scene_context=scene_context,
        reference_image_paths=state.get(f"part_{scene_number}_references") or [],
        scene_id=f"part_{scene_number}",
        subscene_id=f"part_{scene_number}_sub_{subscene_number}",
    )
    state[f"part_{scene_number}_sub_{subscene_number}_sync"] = decision.model_dump(mode="json")
    return decision.model_dump_json()


AV_SYNC_INSTRUCTION = (
    "You are AVSyncAgent (gemini-4-helium, medium thinking) for Storyboard AI v2.\n"
    "RULES:\n"
    "1. Short static hold (audio - visual <= cfg.liveliness.max_static_hold_sec, default 1.5s): "
    "pass cleanly via `merge_av_clip`.\n"
    "2. Remaining gap > 1.5s and <= cfg.liveliness.max_canvas_duration_sec (12s): invoke "
    "LivelinessAgent (`animate_panel_liveliness`) to animate SAM objects & accents in HTML5 Canvas 2D "
    "with zero jump cut — NEVER leave 10-15s frozen still frames!\n"
    "3. Remaining gap > 12s (long autobiography / user audio): run Dynamic Visual Expansion "
    "(split long audio at clause boundaries, batch extra full-bleed 16:9 panels, hand-draw, concat, "
    "merge) while keeping script & audio 100% UNTOUCHED.\n"
    "4. Long visual (visual - audio > max_silence_pad_sec): add cohesive filler narration ONLY if "
    "script_editable=True and audio_locked=False; otherwise retime `animate_whiteboard_drawing` with "
    "`target_duration_sec` without touching script or audio.\n"
    "Use `resolve_av_sync_tool` or the shared ADK tools to align every sub-scene cleanly."
)


def create_av_sync_agent(
    config: Optional[StoryboardConfig] = None,
    model: Optional[Any] = None,
) -> Agent:
    """Build the real ADK 2.11 ``AVSyncAgent`` pinned to ``gemini-4-helium`` (``medium``)."""
    cfg = _resolve_cfg(config)
    registry = get_model_registry()
    model_id = cfg.models.subagent
    gen_cfg = registry.build_generate_content_config(
        model_id=model_id,
        thinking_level=cfg.models.subagent_thinking_level,
        temperature=0.2,
    )
    return Agent(
        name="AVSyncAgent",
        description=(
            "Sub-scene audio/visual synchronization agent (gemini-4-helium medium). "
            "Eliminates frozen still frames via Canvas 2D LivelinessAgent, Dynamic Visual "
            "Expansion, cohesive filler narration (when editable), and draw-speed retiming."
        ),
        model=model if model is not None else model_id,
        instruction=AV_SYNC_INSTRUCTION,
        generate_content_config=gen_cfg,
        tools=[
            resolve_av_sync_tool,
            animate_panel_liveliness,
            generate_storyboard_grid,
            slice_grid_panels,
            segment_panel_sam3,
            animate_whiteboard_drawing,
            refine_or_expand_narration,
            synthesize_tts_audio,
            merge_av_clip,
            concat_videos,
        ],
    )


__all__ = [
    "AVSyncAction",
    "AVSyncDecision",
    "AV_SYNC_INSTRUCTION",
    "DEFAULT_MAX_SILENCE_PAD_SEC",
    "create_av_sync_agent",
    "resolve_av_sync_tool",
    "split_narration_into_expansion_beats",
    "sync_subscene_av",
]
