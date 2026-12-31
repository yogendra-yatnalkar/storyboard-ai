"""Director Agent, Lifecycle Workflow & ADK 2.11 App for Storyboard AI v2.

Thin lifecycle Graph Workflow built on Google ADK 2.11:
    START -> intake_node -> story_architect_node -> hitl_review_node (multi-turn RequestInput)
          -> executive_producer_node -> master_assembly_node

Wires:
- ``google.adk.App`` with ``CostTrackingPlugin``, ``ContextCacheConfig``, and
  ``ResumabilityConfig``.
- ``DatabaseSessionService`` (``sqlite+aiosqlite``) for resumable multi-turn HITL
  and crash recovery (with optional ``InMemorySessionService`` for lightweight runs).
- Clean single-pass ``gemini-transcribe-1`` transcription, optional Lyria BGM,
  persistent ``master_clean.mp4`` + ``master_subtitled_{lang}.mp4`` +
  ``manifest.json`` + ``transcript.json`` + ``cost_report.json``, and safe
  ``work/`` cleanup after verified assembly.
- Full compatibility with ``web/runner_service.py``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from google.adk import Context, Runner, Workflow
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps import App, ResumabilityConfig
from google.adk.events.request_input import RequestInput
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.sessions import DatabaseSessionService, InMemorySessionService
from google.adk.workflow import START, FunctionNode

from agents.executive_producer import execute_production_plan
from agents.music_composer import compose_procedural_soundtrack_for_plan
from agents.story_architect import (
    ProductionPlan,
    build_story_architect_plan,
    default_bgm_mood_prompt,
    default_color_bible_for_story,
    is_personal_or_local_subject,
    revise_production_plan,
    sync_plan_to_state,
)
from core.config import StoryboardConfig, get_default_config, normalize_language_name
from core.cost_engine import attribution_scope, get_current_ledger
from core.ingestion import (
    IngestionRequest,
    IngestionResult,
    InputIngestionService,
    extract_video_audio_track,
)
from core.manifest import (
    RunManifest,
    TranscriptDocument,
    cleanup_work_dir,
    load_manifest,
    load_transcript,
    save_manifest,
    save_transcript,
)
from core.run_context import RunContext, get_current_config, get_current_run_context
from tools import utils
from tools.adk_tools import google_search_grounding
from tools.bgm_tool import (  # pylint: disable=unused-import
    generate_bgm_track,
    mix_bgm_with_narration,
    select_or_generate_bgm,
)
from tools.intro_outro_tool import generate_intro_bumper, generate_outro_bumper
from tools.media_tools import burn_subtitles, concatenate_scene_videos_tool_fn
from tools.sfx_library_tool import mix_studio_sound_design
from tools.text_overlay_tool import (
    composite_timed_svg_overlays,
    load_svg_overlays_manifest,
    save_svg_overlays_manifest,
)
from tools.transcribe_tool import transcribe_audio_tool_fn, write_srt_from_transcript

logger = logging.getLogger(__name__)

_APPROVAL_SINGLE_WORDS = frozenset(
    {"approve", "approved", "approval", "yes", "proceed", "continue", "confirm", "confirmed"}
)
_APPROVAL_PHRASES = ("looks good", "go ahead", "thumbs up", "lgtm", "ship it", "start production")
_REVISION_PREFIX_RE = re.compile(r"^\s*revision\s+requested\b", re.IGNORECASE)


def _resolve_cfg(config: Optional[StoryboardConfig] = None) -> StoryboardConfig:
    if config is not None:
        return config
    try:
        return get_current_config()
    except Exception:  # pylint: disable=broad-exception-caught
        return get_default_config()


def _extract_user_text(ctx: Context) -> str:
    parts_text: List[str] = []
    if ctx.user_content and getattr(ctx.user_content, "parts", None):
        for part in ctx.user_content.parts:
            txt = getattr(part, "text", None)
            if txt:
                parts_text.append(str(txt).strip())
    return "\n".join(t for t in parts_text if t).strip()


def _is_user_approval(user_text: str) -> bool:
    cleaned = (user_text or "").strip()
    if not cleaned:
        return False
    if _REVISION_PREFIX_RE.search(cleaned):
        return False
    low = cleaned.lower()
    if any(kw in low for kw in ("revise", "change ", "modify ", "update ", "instead of", "do not start")):
        return False
    if low == "y":
        return True
    words = set(re.findall(r"\b\w+\b", low))
    if words.intersection(_APPROVAL_SINGLE_WORDS):
        return True
    return any(phrase in low for phrase in _APPROVAL_PHRASES)


def _resolve_run_output_dir(ctx: Context) -> Path:
    run_ctx = get_current_run_context()
    if run_ctx is not None:
        run_ctx.ensure_dirs()
        return run_ctx.output_dir
    state_out = ctx.state.get("output_dir")
    if state_out:
        path = Path(str(state_out))
        path.mkdir(parents=True, exist_ok=True)
        return path
    path = Path(utils.get_output_dir())
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# 1. Screenplay / ProductionPlan HITL Formatter
# ---------------------------------------------------------------------------


def format_and_review_screenplay_tool(tool_context: Context) -> str:
    """Format the ProductionPlan (scenes, asset plan, clarifying questions, cost) for HITL review."""
    plan_raw = tool_context.state.get("production_plan")
    script = tool_context.state.get("storyboard_script", [])
    if not script and not plan_raw:
        return "No production plan found in state to review."

    topic = tool_context.state.get("story_topic", "Storyboard Movie")
    target_lang = tool_context.state.get("target_language", "english")
    est = tool_context.state.get("estimated_cost_report") or {}
    questions = tool_context.state.get("clarifying_questions") or []
    asset_plan = tool_context.state.get("asset_plan") or {}
    rev_num = (plan_raw or {}).get("revision_number", 0) if isinstance(plan_raw, dict) else 0

    lines = [
        "=" * 75,
        f"  [STORYBOARD AI v2 — PRODUCTION PLAN REVIEW (Revision #{rev_num})]",
        "=" * 75,
        f"Topic:           {topic}",
        f"Target Language: {target_lang}",
        f"Script Locked:   {not tool_context.state.get('script_editable', True)}",
        f"Audio Locked:    {bool(tool_context.state.get('audio_locked', False))}",
        f"Total Scenes:    {len(script)}",
    ]
    if est.get("estimated_total_usd") is not None:
        lines.append(
            f"Upfront Est.:    ${float(est['estimated_total_usd']):.4f} USD "
            f"(~{est.get('estimated_duration_minutes', 0)} min, "
            f"${float(est.get('estimated_usd_per_minute', 0.0)):.4f}/min)"
        )

    lines.append(
        f"Asset Plan:      {asset_plan.get('local_count', 0)} local asset(s), "
        f"{asset_plan.get('web_count', 0)} web search quer(ies)"
    )

    if questions:
        lines.append("\nClarifying Questions:")
        for q_item in questions:
            if isinstance(q_item, dict):
                lines.append(f"  - [{q_item.get('id', 'q')}] {q_item.get('question', '')}")
            else:
                lines.append(f"  - {q_item}")

    lines.append("")
    for scene in script:
        p_num = scene.get("part_number")
        colors = ", ".join(scene.get("selective_colors") or [])
        lines.append(
            f"[SCENE {p_num}]: {scene.get('title', f'Scene {p_num}')} "
            f"(group={scene.get('execution_group', p_num)}, "
            f"prev_ref={scene.get('use_prev_scene_ref', False)}, colors=[{colors}])"
        )
        lines.append(f"   Synopsis:    {scene.get('synopsis', '')}")
        if scene.get("local_asset_refs"):
            lines.append(f"   Local Refs:  {scene.get('local_asset_refs')}")
        if scene.get("search_queries"):
            lines.append(f"   Web Queries: {scene.get('search_queries')}")
        for sub in scene.get("subscenes", []):
            s_num = sub.get("subscene_number")
            callout = sub.get("text_callout")
            callout_tag = (
                f" [Callout: {callout.get('text') if isinstance(callout, dict) else callout}]"
                if callout
                else ""
            )
            motion_tag = (
                " [Motion<=1]"
                if (sub.get("is_motion_candidate") or sub.get("is_veo_candidate"))
                else ""
            )
            narr = str(sub.get("narration") or "")
            lines.append(f"     [{p_num}.{s_num}]{motion_tag}{callout_tag} \"{narr[:85]}\"")
        lines.append("-" * 75)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Lifecycle Workflow Nodes
# ---------------------------------------------------------------------------


def intake_node(ctx: Context) -> str:
    """Node 1: Multimodal intake (native PDFs, local folders, audio, video, verbatim & language)."""
    if ctx.state.get("ingestion_completed") and ctx.state.get("ingestion_result"):
        return json.dumps({"status": "REUSED", "modality": ctx.state["ingestion_result"].get("modality")})

    topic = str(ctx.state.get("story_topic") or "").strip()
    user_text = _extract_user_text(ctx)
    if not topic and user_text:
        match = re.search(r"on:\s*['\"](.*?)['\"]", user_text)
        topic = match.group(1).strip() if match else user_text
        ctx.state["story_topic"] = topic

    out_dir = _resolve_run_output_dir(ctx)
    work_dir = out_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    ctx.state["output_dir"] = str(out_dir)
    ctx.state["work_dir"] = str(work_dir)

    file_paths = [str(p) for p in (ctx.state.get("uploaded_files") or []) if p]
    folder_paths: List[str] = []
    if ctx.state.get("input_folder"):
        folder_paths.append(str(ctx.state["input_folder"]))
    for fp in ctx.state.get("folder_paths") or []:
        if fp and str(fp) not in folder_paths:
            folder_paths.append(str(fp))

    explicit_script_editable = (
        False
        if ctx.state.get("verbatim_mode") is True
        else ctx.state.get("script_editable")
    )
    explicit_audio_locked = ctx.state.get("audio_locked")
    explicit_lang = ctx.state.get("explicit_language") or ctx.state.get("target_language")

    req = IngestionRequest(
        user_prompt=topic or user_text,
        file_paths=file_paths,
        folder_paths=folder_paths,
        script_editable=explicit_script_editable,
        audio_locked=explicit_audio_locked,
        explicit_language=str(explicit_lang) if explicit_lang else None,
        work_dir=str(work_dir),
    )

    with attribution_scope(agent_name="DirectorWorkflow"):
        ingestion = InputIngestionService(default_work_dir=str(work_dir)).ingest(req)

    ctx.state["ingestion_result"] = ingestion.model_dump(mode="json")
    ctx.state["ingestion_completed"] = True
    ctx.state["target_language"] = ingestion.target_language
    ctx.state["script_editable"] = ingestion.script_editable
    ctx.state["audio_locked"] = ingestion.audio_locked
    ctx.state["verbatim_mode"] = not ingestion.script_editable
    if ingestion.audio is not None:
        ctx.state["master_audio_path"] = ingestion.audio.normalized_path
    if ingestion.folder_inventories:
        local_map = dict(ctx.state.get("local_assets") or {})
        for inv in ingestion.folder_inventories:
            key = str(inv.get("folder_path") or inv.get("folder") or "local_folder")
            local_map[key] = inv
        ctx.state["local_assets"] = local_map

    # Update RunContext target language dynamically
    run_ctx = get_current_run_context()
    if run_ctx is not None:
        run_ctx.target_language = ingestion.target_language

    return json.dumps(
        {
            "status": "SUCCESS",
            "modality": ingestion.modality.value,
            "target_language": ingestion.target_language,
            "script_editable": ingestion.script_editable,
            "audio_locked": ingestion.audio_locked,
            "local_refs": len(ingestion.visual_references),
            "native_pdfs": len(ingestion.native_documents),
        }
    )


def story_architect_node(ctx: Context) -> str:
    """Node 2: Local-first StoryArchitect planning on ``gemini-4-neon`` (``xhigh``)."""
    if ctx.state.get("production_plan") and ctx.state.get("storyboard_script"):
        return json.dumps({"status": "REUSED", "scenes_count": len(ctx.state["storyboard_script"])})

    cfg = _resolve_cfg()
    topic = str(ctx.state.get("story_topic") or _extract_user_text(ctx) or "Storyboard AI").strip()
    raw_ing = ctx.state.get("ingestion_result")
    ingestion = IngestionResult.model_validate(raw_ing) if isinstance(raw_ing, dict) else None

    personal_subject = is_personal_or_local_subject(topic, ingestion)
    research_notes = ""
    if (
        cfg.execution.research_mode == "web_search"
        and ctx.state.get("script_editable", True)
        and not personal_subject
    ):
        with attribution_scope(agent_name="story_architect"):
            grounding_json = google_search_grounding(ctx, query=topic)
        try:
            g_data = json.loads(grounding_json)
            if g_data.get("status") == "SUCCESS":
                research_notes = str(g_data.get("summary") or "")
        except ValueError:
            pass

    plan = build_story_architect_plan(
        user_prompt=topic,
        num_parts=ctx.state.get("requested_parts"),
        script_editable=ctx.state.get("script_editable"),
        audio_locked=ctx.state.get("audio_locked"),
        explicit_language=ctx.state.get("target_language"),
        research_notes=research_notes,
        ingestion_result=ingestion,
        config=cfg,
    )
    sync_plan_to_state(ctx.state, plan)

    # Save initial planning checkpoint into manifest.json (including full planned_scenes for resume)
    out_dir = _resolve_run_output_dir(ctx)
    run_ctx = get_current_run_context()
    manifest_path = out_dir / "manifest.json"
    cfg_snap = cfg.safe_dump()
    cfg_snap["planned_scenes"] = plan.to_legacy_screenplay()
    cfg_snap["color_bible"] = plan.color_bible.model_dump(mode="json")
    cfg_snap["bgm_mood_prompt"] = plan.bgm_mood_prompt
    manifest = RunManifest(
        run_id=run_ctx.run_id if run_ctx is not None else str(ctx.state.get("run_id") or "run"),
        title=plan.title,
        status="planning",
        source_language=cfg.language.default_language,
        target_language=plan.target_language,
        audio_locked=plan.audio_locked,
        script_editable=plan.script_editable,
        input_modalities=[plan.modality],
        input_files=[item.path_or_query for item in plan.local_assets],
        models_used={
            "director": cfg.models.director,
            "subagent": cfg.models.subagent,
            "image_gen": cfg.models.image_gen,
            "tts": cfg.models.tts,
            "transcribe": cfg.models.transcribe,
            "video_gen": cfg.models.video_gen,
            "bgm": cfg.models.bgm,
        },
        config_snapshot=cfg_snap,
        total_scenes=len(plan.scenes),
        total_subscenes=sum(len(s.subscenes) for s in plan.scenes),
    )
    manifest.artifacts.manifest_path = str(manifest_path)
    save_manifest(manifest, manifest_path)
    ctx.state["manifest_path"] = str(manifest_path)

    # Persist interim cost_report.json after StoryArchitect planning
    ledger = get_current_ledger()
    if ledger is not None:
        ledger.save_report(out_dir / "cost_report.json")

    return json.dumps(
        {
            "status": "SUCCESS",
            "title": plan.title,
            "target_language": plan.target_language,
            "scenes_count": len(plan.scenes),
            "estimated_cost_usd": plan.estimated_cost_usd,
            "clarifying_questions": len(plan.clarifying_questions),
        }
    )


# Backward-compatible alias
plan_story_node = story_architect_node


def review_story_node(ctx: Context):
    """Node 3: Multi-turn Human-in-the-Loop Gate with REAL plan revision mutation."""
    if ctx.state.get("approved") is True:
        return "Screenplay approved by human."

    if ctx.state.get("auto_approve") is True:
        ctx.state["screenplay_presented"] = True
        ctx.state["approved"] = True
        return "Auto-approved."

    out_dir = _resolve_run_output_dir(ctx)
    manifest_path = out_dir / "manifest.json"

    # Turn 1: Present formatted plan + cost estimate + clarifying questions and pause
    if not ctx.state.get("screenplay_presented"):
        ctx.state["screenplay_presented"] = True
        review_summary = format_and_review_screenplay_tool(ctx)
        ctx.state["review_summary"] = review_summary
        if manifest_path.is_file():
            manifest = load_manifest(manifest_path)
            manifest.status = "awaiting_approval"
            save_manifest(manifest, manifest_path)
        est_usd = (ctx.state.get("estimated_cost_report") or {}).get("estimated_total_usd")
        cost_hint = f" (Est. ${float(est_usd):.3f} USD)" if est_usd is not None else ""
        return RequestInput(
            message=(
                f"Production plan ready{cost_hint}. Reply 'approve' to begin rendering, "
                "or provide revision feedback / clarifying answers."
            )
        )

    # Subsequent turn: decide between Approval vs REAL Multi-Turn Revision
    user_text = _extract_user_text(ctx)
    if _is_user_approval(user_text):
        ctx.state["approved"] = True
        return "Screenplay approved by human."

    # REAL plan mutation via StoryArchitect.revise_production_plan
    feedback = str(ctx.state.get("hitl_feedback") or user_text or "").strip()
    answers = ctx.state.get("clarifying_answers")
    raw_plan = ctx.state.get("production_plan")

    if raw_plan is None and ctx.state.get("storyboard_script"):
        raw_plan = ProductionPlan(
            title=str(ctx.state.get("story_topic") or "Storyboard AI"),
            topic=str(ctx.state.get("story_topic") or "Storyboard AI"),
            target_language=str(ctx.state.get("target_language") or "english"),
            script_editable=bool(ctx.state.get("script_editable", True)),
            audio_locked=bool(ctx.state.get("audio_locked", False)),
            scenes=ctx.state["storyboard_script"],
        ).model_dump(mode="json")

    if raw_plan is not None:
        revised = revise_production_plan(
            raw_plan,
            feedback=feedback,
            answers=answers if isinstance(answers, dict) else None,
        )
        sync_plan_to_state(ctx.state, revised)
        ctx.state["hitl_feedback"] = ""
        ctx.state["review_summary"] = format_and_review_screenplay_tool(ctx)
        ctx.state["revision_round"] = revised.revision_number

        # Immediately persist updated planned_scenes & metadata to manifest.json + cost_report.json
        if manifest_path.is_file():
            manifest = load_manifest(manifest_path)
            manifest.title = revised.title
            manifest.target_language = revised.target_language
            manifest.total_scenes = len(revised.scenes)
            manifest.total_subscenes = sum(len(s.subscenes) for s in revised.scenes)
            manifest.status = "awaiting_approval"
            snap = dict(manifest.config_snapshot)
            snap["planned_scenes"] = revised.to_legacy_screenplay()
            snap["color_bible"] = revised.color_bible.model_dump(mode="json")
            snap["bgm_mood_prompt"] = revised.bgm_mood_prompt
            manifest.config_snapshot = snap
            save_manifest(manifest, manifest_path)
        ledger = get_current_ledger()
        if ledger is not None:
            ledger.save_report(out_dir / "cost_report.json")

        return RequestInput(
            message=(
                f"Applied Revision #{revised.revision_number} "
                f"(Est. ${revised.estimated_cost_usd:.3f} USD). "
                "Reply 'approve' to proceed or share further edits."
            )
        )

    return RequestInput(message="Feedback noted. Reply 'approve' to begin rendering.")


def executive_producer_node(ctx: Context) -> str:
    """Node 4: Post-HITL dynamic scene scheduling, checkpointing, and budget-guarded production."""
    scenes = ctx.state.get("storyboard_script") or (ctx.state.get("production_plan") or {}).get("scenes") or []
    if not scenes:
        return json.dumps({"status": "FAILED", "error": "No approved scenes in state."})

    cfg = _resolve_cfg()
    out_dir = _resolve_run_output_dir(ctx)
    plan_dict = ctx.state.get("production_plan") or {}
    exec_res = execute_production_plan(
        scenes=scenes,
        title=str(plan_dict.get("title") or ctx.state.get("story_topic") or "Storyboard AI"),
        target_language=str(ctx.state.get("target_language") or cfg.language.default_language),
        script_editable=bool(ctx.state.get("script_editable", True)),
        audio_locked=bool(ctx.state.get("audio_locked", False)),
        master_audio_path=ctx.state.get("master_audio_path"),
        keep_intermediates=bool(ctx.state.get("keep_intermediates", False)),
        resume_completed_scenes=bool(ctx.state.get("resume_completed_scenes", True)),
        output_dir=str(out_dir),
        config=cfg,
        state=ctx.state,
    )
    ctx.state["executive_production_result"] = exec_res.model_dump(mode="json")
    return exec_res.model_dump_json()


# Backward-compatible aliases
production_director_node = executive_producer_node
director_parts_loop_node = executive_producer_node


def shift_transcript_timestamps(
    transcript_doc: TranscriptDocument,
    offset_sec: float,
    extra_tail_sec: float = 0.0,
) -> TranscriptDocument:
    """Return a copy of ``transcript_doc`` with all word & segment timestamps shifted by ``+offset_sec``."""
    shift = max(0.0, float(offset_sec))
    tail = max(0.0, float(extra_tail_sec))
    shifted = transcript_doc.model_copy(deep=True)
    if shift > 0.0:
        for word in shifted.words:
            word.start_sec = round(float(word.start_sec) + shift, 4)
            word.end_sec = round(float(word.end_sec) + shift, 4)
        for seg in shifted.segments:
            seg.start_sec = round(float(seg.start_sec) + shift, 4)
            seg.end_sec = round(float(seg.end_sec) + shift, 4)
    if shift > 0.0 or tail > 0.0:
        shifted.duration_seconds = round(float(shifted.duration_seconds) + shift + tail, 4)
    return shifted


def _resolve_planned_and_missing_scenes(
    eff_out: Path,
    completed_parts: List[str],
    state: Optional[Dict[str, Any]],
    planned_scene_count: Optional[int],
) -> tuple[int, List[int], List[str]]:
    """Return ``(planned_count, missing_scene_numbers, missing_scene_ids)`` for completeness gate."""
    manifest_path = eff_out / "manifest.json"
    manifest_obj: Optional[RunManifest] = None
    if manifest_path.is_file():
        try:
            manifest_obj = load_manifest(manifest_path)
        except Exception:  # pylint: disable=broad-exception-caught
            manifest_obj = None

    planned_nums: List[int] = []
    if isinstance(state, dict):
        state_scenes = state.get("storyboard_script") or (state.get("production_plan") or {}).get("scenes")
        if isinstance(state_scenes, list) and state_scenes:
            planned_nums = [
                int(sc.get("part_number") or (idx + 1))
                for idx, sc in enumerate(state_scenes)
                if isinstance(sc, dict)
            ]

    if not planned_nums and manifest_obj is not None:
        snap_scenes = manifest_obj.config_snapshot.get("planned_scenes")
        if isinstance(snap_scenes, list) and snap_scenes:
            planned_nums = [
                int(sc.get("part_number") or (idx + 1))
                for idx, sc in enumerate(snap_scenes)
                if isinstance(sc, dict)
            ]
        elif manifest_obj.total_scenes > 0:
            planned_nums = list(range(1, int(manifest_obj.total_scenes) + 1))

    eff_planned_count = max(
        int(planned_scene_count or 0),
        len(planned_nums),
        int(manifest_obj.total_scenes) if manifest_obj is not None else 0,
    )
    if not planned_nums and eff_planned_count > 0:
        planned_nums = list(range(1, eff_planned_count + 1))

    # Detect explicit missing scene numbers from ExecutiveProducer result, manifest, or filename cues
    missing_nums: List[int] = []
    if isinstance(state, dict) and isinstance(state.get("missing_scene_numbers"), list):
        missing_nums = [int(n) for n in state["missing_scene_numbers"]]
    elif planned_nums:
        completed_nums: set[int] = set()
        for part_path in completed_parts:
            match = re.search(r"part_(\d+)", Path(part_path).name)
            if match:
                completed_nums.add(int(match.group(1)))
        if manifest_obj is not None:
            for entry in manifest_obj.scenes:
                if (
                    entry.status == "completed"
                    and entry.scene_video_path
                    and os.path.exists(entry.scene_video_path)
                ):
                    completed_nums.add(int(entry.scene_number))
        if completed_nums:
            missing_nums = [n for n in planned_nums if n not in completed_nums]
        elif len(completed_parts) < eff_planned_count:
            missing_nums = planned_nums[len(completed_parts) :]

    missing_ids = [f"part_{n}" for n in sorted(set(missing_nums))]
    return eff_planned_count, sorted(set(missing_nums)), missing_ids


def assemble_master_movie(
    out_dir: Path | str,
    completed_part_videos: List[str],
    *,
    target_language: str = "english",
    topic: str = "Storyboard AI",
    title: Optional[str] = None,
    run_id: str = "run",
    fallback_audio_path: Optional[str] = None,
    color_bible: Optional[Dict[str, str]] = None,
    bgm_mood_prompt: Optional[str] = None,
    keep_intermediates: bool = False,
    allow_partial_assembly: bool = False,
    planned_scene_count: Optional[int] = None,
    config: Optional[StoryboardConfig] = None,
    state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Shared master assembly helper used by both ``assemble_master_movie_node`` and ``main.py resume``."""
    cfg = _resolve_cfg(config)
    eff_out = Path(out_dir)
    eff_out.mkdir(parents=True, exist_ok=True)
    work_dir = eff_out / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    target_lang = normalize_language_name(target_language or cfg.language.default_language)
    parts = [p for p in completed_part_videos if p and os.path.exists(p)]

    # RV5 Completeness Gate (No Silent Incomplete Story):
    # Refuse silent partial assembly & preserve work/ whenever planned chapters are missing!
    eff_planned_count, missing_nums, missing_ids = _resolve_planned_and_missing_scenes(
        eff_out=eff_out,
        completed_parts=parts,
        state=state,
        planned_scene_count=planned_scene_count,
    )
    if eff_planned_count > len(parts) and not allow_partial_assembly:
        recovery_cmd = f'python storyboard-agent/main.py resume --run-dir "{eff_out}"'
        err_msg = (
            f"Incomplete story: {len(parts)}/{eff_planned_count} scenes completed; "
            f"missing {missing_ids or missing_nums}. Refusing silent partial assembly "
            f"and preserving work/. Resume with: {recovery_cmd}"
        )
        logger.error("[DirectorWorkflow] %s", err_msg)

        cost_report_path = str(eff_out / "cost_report.json")
        ledger = get_current_ledger()
        if ledger is not None:
            ledger.save_report(cost_report_path)

        manifest_path = eff_out / "manifest.json"
        if manifest_path.is_file():
            inc_manifest = load_manifest(manifest_path)
        else:
            run_ctx_inc = get_current_run_context()
            inc_manifest = RunManifest(
                run_id=run_ctx_inc.run_id if run_ctx_inc is not None else run_id,
                title=title or topic,
                target_language=target_lang,
                total_scenes=eff_planned_count,
            )
        inc_manifest.status = "incomplete"
        inc_manifest.error_message = err_msg
        inc_manifest.work_dir_cleaned = False
        inc_snap = dict(inc_manifest.config_snapshot)
        inc_snap["missing_scene_numbers"] = missing_nums
        inc_snap["missing_scene_ids"] = missing_ids
        inc_snap["recovery_command"] = recovery_cmd
        inc_manifest.config_snapshot = inc_snap
        inc_manifest.artifacts.manifest_path = str(manifest_path)
        if os.path.isfile(cost_report_path):
            inc_manifest.artifacts.cost_report_path = cost_report_path
        save_manifest(inc_manifest, manifest_path)

        incomplete_payload: Dict[str, Any] = {
            "status": "incomplete",
            "error": err_msg,
            "planned_scene_count": eff_planned_count,
            "completed_scene_count": len(parts),
            "missing_scene_numbers": missing_nums,
            "missing_scene_ids": missing_ids,
            "recovery_command": recovery_cmd,
            "manifest_path": str(manifest_path),
            "cost_report_path": cost_report_path,
            "work_dir_cleaned": False,
        }
        if state is not None:
            state["assembly_status"] = "incomplete"
            state["missing_scene_numbers"] = missing_nums
            state["missing_scene_ids"] = missing_ids
            state["recovery_command"] = recovery_cmd
            state["manifest_path"] = str(manifest_path)
            state["cost_report_path"] = cost_report_path
        return incomplete_payload

    if not parts:
        return {"status": "FAILED", "error": "No completed scene videos found for assembly."}

    # Resolve Color Bible, story-tailored BGM mood prompt & display title (falling back cleanly from manifest)
    eff_color_bible = color_bible or (state.get("color_bible") if isinstance(state, dict) else None)
    eff_bgm_prompt = bgm_mood_prompt or (state.get("bgm_mood_prompt") if isinstance(state, dict) else None)
    plan_title = (
        (state.get("production_plan") or {}).get("title")
        if isinstance(state, dict) and isinstance(state.get("production_plan"), dict)
        else None
    )
    eff_title = str(title or plan_title or "").strip()
    manifest_path = eff_out / "manifest.json"
    if (not eff_color_bible or not eff_bgm_prompt or not eff_title) and manifest_path.is_file():
        try:
            snap_manifest = load_manifest(manifest_path)
            eff_color_bible = eff_color_bible or snap_manifest.config_snapshot.get("color_bible")
            eff_bgm_prompt = eff_bgm_prompt or snap_manifest.config_snapshot.get("bgm_mood_prompt")
            if not eff_title and snap_manifest.title:
                eff_title = snap_manifest.title
        except Exception:  # pylint: disable=broad-exception-caught
            pass
    eff_title = eff_title or topic
    if not isinstance(eff_color_bible, dict):
        eff_color_bible = default_color_bible_for_story(topic, target_lang).model_dump(mode="json")
    eff_bgm_prompt = str(eff_bgm_prompt or default_bgm_mood_prompt(topic, target_lang)).strip()
    accent_hex = str(eff_color_bible.get("primary_hex") or "#E68A00")
    run_ctx = get_current_run_context()

    with attribution_scope(agent_name="DirectorWorkflow"):
        # Compute chapter boundary timestamps across parts BEFORE stitching into master_clean.mp4
        eff_transition = str(getattr(cfg.execution, "scene_transition", "fadewhite") or "none").strip().lower()
        eff_trans_sec = float(getattr(cfg.execution, "scene_transition_sec", 0.45))
        eff_scene_breath = float(getattr(cfg.execution, "scene_breath_sec", 0.65))
        chapter_times: List[float] = []
        part_start_map: Dict[int, float] = {}
        chap_shift = (
            max(0.0, eff_scene_breath)
            if eff_transition in ("fadewhite", "fade")
            else (
                max(0.0, eff_scene_breath) - max(0.0, eff_trans_sec)
                if eff_transition in ("slideleft", "smoothleft")
                else 0.0
            )
        )
        chap_cursor = 0.0
        for p_idx, part_path in enumerate(parts):
            p_dur = max(0.0, float(utils.get_video_duration(part_path)))
            if p_idx > 0:
                chapter_times.append(round(max(0.0, chap_cursor), 3))
                chap_cursor = max(0.0, chap_cursor + chap_shift)
            match_part = re.search(r"part_(\d+)", Path(part_path).name)
            part_key = int(match_part.group(1)) if match_part else (p_idx + 1)
            part_start_map[part_key] = round(max(0.0, chap_cursor), 3)
            chap_cursor += p_dur

        # Step 1: Assemble master_clean.mp4 (unsubtitled clean master at unified 24fps + calm fadewhite pause)
        master_clean = concatenate_scene_videos_tool_fn(
            scene_video_paths=parts,
            output_filename="master_clean.mp4",
            output_dir=eff_out,
            width=cfg.execution.output_width,
            height=cfg.execution.output_height,
            fps=cfg.execution.fps,
            transition=eff_transition,
            transition_sec=eff_trans_sec,
            breath_sec=eff_scene_breath,
        )
        if not master_clean or not os.path.isfile(master_clean):
            return {"status": "FAILED", "error": "Master clean video assembly failed."}

        # Step 2: Optional Lyria 3.5 BGM with BACKLOG-05 reusable library selection (OFF by default!)
        bgm_applied = False
        bgm_source = "disabled"
        bgm_track_id: Optional[str] = None
        if cfg.bgm.enabled:
            try:
                bgm_sel = select_or_generate_bgm(
                    mood_prompt=eff_bgm_prompt,
                    output_dir=str(work_dir),
                    library_dir=str(getattr(cfg.bgm, "music_library_dir", "assets/bgm_library")),
                    library_mode=str(getattr(cfg.bgm, "library_mode", "reuse_or_generate")),
                    force_enable=False,
                    agent_name="DirectorWorkflow",
                )
                bgm_source = str(getattr(bgm_sel, "source", "failed"))
                bgm_track_id = getattr(bgm_sel, "track_id", None)
                bgm_track = getattr(bgm_sel, "audio_path", None)
                if bgm_track and os.path.isfile(bgm_track):
                    mixed_path = str(work_dir / "master_clean_bgm.mp4")
                    mixed = mix_bgm_with_narration(
                        video_path=master_clean,
                        bgm_path=bgm_track,
                        output_path=mixed_path,
                        ducking_db=cfg.bgm.duck_volume_db,
                    )
                    if mixed and os.path.isfile(mixed):
                        os.replace(mixed, master_clean)
                        bgm_applied = True
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.warning("Lyria/library BGM selection/mix skipped cleanly (%s).", exc)

        # Step 2.5: RV6 Code-Composed Procedural Soundtrack ($0.00) + Studio SFX / Ambient Bed
        studio_ambient_applied = False
        procedural_music_applied = False
        procedural_music_path: Optional[str] = None
        want_proc_music = bool(getattr(cfg.bgm, "procedural_music_enabled", True)) and not bgm_applied
        want_ambient = bool(getattr(cfg.audio, "enable_ambient_bed", True)) and not bgm_applied
        want_chapter_swell = bool(getattr(cfg.audio, "enable_chapter_swell", True)) and bool(chapter_times)

        if want_proc_music and bool(getattr(cfg.audio, "enable_sfx_library", True)):
            try:
                planned_for_music: List[Dict[str, Any]] = []
                if isinstance(state, dict):
                    planned_for_music = list(
                        state.get("storyboard_script")
                        or (state.get("production_plan") or {}).get("scenes")
                        or []
                    )
                if not planned_for_music and manifest_path.is_file():
                    try:
                        m_for_music = load_manifest(manifest_path)
                        planned_for_music = list(m_for_music.config_snapshot.get("planned_scenes") or [])
                    except Exception:  # pylint: disable=broad-exception-caught
                        planned_for_music = []
                body_dur = max(1.0, float(utils.get_video_duration(master_clean)))
                music_res = compose_procedural_soundtrack_for_plan(
                    scenes=planned_for_music,
                    duration_sec=body_dur,
                    output_path=str(work_dir / "procedural_soundtrack.wav"),
                    title=eff_title,
                    default_mood_hint=eff_bgm_prompt,
                    save_to_library=True,
                    use_llm=False,
                    config=cfg,
                )
                if (
                    music_res.status == "success"
                    and music_res.audio_path
                    and os.path.isfile(music_res.audio_path)
                ):
                    procedural_music_path = music_res.audio_path
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.warning("Procedural musical soundtrack skipped cleanly (%s).", exc)

        if bool(getattr(cfg.audio, "enable_sfx_library", True)) and (
            procedural_music_path or want_ambient or want_chapter_swell
        ):
            try:
                sfx_master = mix_studio_sound_design(
                    video_path=master_clean,
                    draw_windows=None,
                    transition_times=None,
                    callout_times=None,
                    chapter_times=chapter_times if want_chapter_swell else None,
                    enable_ambient_bed=want_ambient or bool(procedural_music_path),
                    enable_marker_foley=False,
                    enable_whoosh=False,
                    enable_callout_pop=False,
                    enable_chapter_swell=want_chapter_swell,
                    music_bed_path=procedural_music_path,
                    music_bed_volume_db=float(getattr(cfg.bgm, "procedural_music_volume_db", -22.0)),
                    output_path=master_clean,
                    library_dir=getattr(cfg.audio, "sfx_library_dir", None),
                    config=cfg,
                )
                if sfx_master and os.path.isfile(sfx_master):
                    master_clean = sfx_master
                    procedural_music_applied = bool(procedural_music_path)
                    studio_ambient_applied = want_ambient or procedural_music_applied
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.warning("Studio ambient/chapter SFX mix skipped cleanly (%s).", exc)

        # Step 3: Single-pass gemini-transcribe-1 on story body FIRST (so transcribe never sees bumper chimes!)
        audio_for_transcribe = extract_video_audio_track(master_clean, str(work_dir))
        if (
            (not audio_for_transcribe or not os.path.isfile(str(audio_for_transcribe)))
            and fallback_audio_path
            and os.path.isfile(str(fallback_audio_path))
        ):
            audio_for_transcribe = str(fallback_audio_path)

        transcript_path = str(eff_out / "transcript.json")
        srt_path = str(eff_out / f"subtitles_{target_lang}.srt")
        if audio_for_transcribe and os.path.isfile(str(audio_for_transcribe)):
            tr_res = transcribe_audio_tool_fn(
                audio_path=str(audio_for_transcribe),
                language=target_lang,
                output_dir=eff_out,
                transcript_path=transcript_path,
                srt_path=srt_path,
                run_id=run_ctx.run_id if run_ctx is not None else run_id,
                agent_name="DirectorWorkflow",
            )
            transcript_path = tr_res.get("transcript_path") or transcript_path
            srt_path = tr_res.get("srt_path") or srt_path

        transcript_doc: Optional[TranscriptDocument] = None
        if os.path.isfile(transcript_path):
            try:
                transcript_doc = load_transcript(transcript_path)
            except Exception:  # pylint: disable=broad-exception-caught
                transcript_doc = None

        # Step 3.5: Language-Agnostic YouTube Intro (2.5s) & Outro (3.0s) Bumpers ($0.00 local render)
        intro_dur_actual = 0.0
        outro_dur_actual = 0.0
        intro_cfg = getattr(cfg, "intro_outro", None)
        if intro_cfg is not None and bool(getattr(intro_cfg, "enabled", True)):
            intro_clip: Optional[str] = None
            outro_clip: Optional[str] = None
            try:
                intro_clip = generate_intro_bumper(
                    title=eff_title,
                    language=target_lang,
                    color_bible=eff_color_bible,
                    duration_sec=float(intro_cfg.intro_duration_sec),
                    fps=cfg.execution.fps,
                    width=cfg.execution.output_width,
                    height=cfg.execution.output_height,
                    show_title=bool(intro_cfg.show_title_on_intro),
                    include_chime=bool(intro_cfg.include_chime_audio),
                    chime_volume_db=float(intro_cfg.chime_volume_db),
                    output_path=str(work_dir / "youtube_intro_bumper.mp4"),
                    run_context=run_ctx,
                )
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.warning("Intro bumper generation skipped cleanly (%s).", exc)

            try:
                outro_clip = generate_outro_bumper(
                    color_bible=eff_color_bible,
                    duration_sec=float(intro_cfg.outro_duration_sec),
                    fps=cfg.execution.fps,
                    width=cfg.execution.output_width,
                    height=cfg.execution.output_height,
                    include_chime=bool(intro_cfg.include_chime_audio),
                    chime_volume_db=float(intro_cfg.chime_volume_db),
                    output_path=str(work_dir / "youtube_outro_bumper.mp4"),
                    run_context=run_ctx,
                )
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.warning("Outro bumper generation skipped cleanly (%s).", exc)

            wrapped_clips: List[str] = []
            if intro_clip and os.path.isfile(intro_clip):
                measured_in = float(utils.get_video_duration(intro_clip))
                intro_dur_actual = (
                    round(measured_in, 4)
                    if measured_in > 0.0
                    else round(float(intro_cfg.intro_duration_sec), 4)
                )
                wrapped_clips.append(intro_clip)
            wrapped_clips.append(master_clean)
            if outro_clip and os.path.isfile(outro_clip):
                measured_out = float(utils.get_video_duration(outro_clip))
                outro_dur_actual = (
                    round(measured_out, 4)
                    if measured_out > 0.0
                    else round(float(intro_cfg.outro_duration_sec), 4)
                )
                wrapped_clips.append(outro_clip)

            if len(wrapped_clips) > 1:
                wrapped_master = concatenate_scene_videos_tool_fn(
                    scene_video_paths=wrapped_clips,
                    output_filename="master_clean.mp4",
                    output_dir=eff_out,
                    width=cfg.execution.output_width,
                    height=cfg.execution.output_height,
                    fps=cfg.execution.fps,
                    transition="none",
                    breath_sec=0.0,
                )
                if wrapped_master and os.path.isfile(wrapped_master):
                    master_clean = wrapped_master
                    if intro_dur_actual > 0.0 and transcript_doc is not None:
                        transcript_doc = shift_transcript_timestamps(
                            transcript_doc,
                            offset_sec=intro_dur_actual,
                            extra_tail_sec=outro_dur_actual,
                        )
                        save_transcript(transcript_doc, transcript_path)
                        write_srt_from_transcript(transcript_doc, srt_path)
                else:
                    intro_dur_actual = 0.0
                    outro_dur_actual = 0.0

        # Step 3.75: RV7 Deferred Timed SVG Overlays onto working copy (keeps master_clean.mp4 100% callout-free!)
        svg_overlays_json_path = eff_out / "svg_overlays.json"
        video_for_delivery = master_clean
        deferred_svg_applied = False
        if svg_overlays_json_path.is_file():
            raw_overlays = load_svg_overlays_manifest(svg_overlays_json_path)
            if raw_overlays:
                resolved_overlays: List[Dict[str, Any]] = []
                for entry in raw_overlays:
                    overlay_item = dict(entry)
                    if not overlay_item.get("timing_resolved"):
                        scene_num = int(overlay_item.get("scene_number") or 1)
                        scene_offset = float(part_start_map.get(scene_num, 0.0))
                        local_s = float(
                            overlay_item.get("scene_local_start_sec", overlay_item.get("start_sec", 0.0))
                        )
                        local_e = float(
                            overlay_item.get("scene_local_end_sec", overlay_item.get("end_sec", 0.0))
                        )
                        if local_e <= local_s and overlay_item.get("duration_sec"):
                            local_e = local_s + float(overlay_item["duration_sec"])
                        overlay_item["start_sec"] = round(scene_offset + intro_dur_actual + local_s, 3)
                        overlay_item["end_sec"] = round(scene_offset + intro_dur_actual + local_e, 3)
                        overlay_item["timing_resolved"] = True
                    resolved_overlays.append(overlay_item)
                save_svg_overlays_manifest(resolved_overlays, svg_overlays_json_path)
                try:
                    comp_out = composite_timed_svg_overlays(
                        video_path=master_clean,
                        overlays=resolved_overlays,
                        output_path=str(work_dir / f"master_with_svg_{target_lang}.mp4"),
                    )
                    if comp_out and os.path.isfile(comp_out):
                        video_for_delivery = comp_out
                        deferred_svg_applied = True
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    logger.warning("Deferred timed SVG compositing skipped cleanly (%s).", exc)

        # Step 4: Burn UTF-8 dynamic word-pop ASS subtitles (HarfBuzz shaping=complex + Color Bible accent!)
        master_subtitled = str(eff_out / f"master_subtitled_{target_lang}.mp4")
        if os.path.isfile(srt_path) or transcript_doc is not None:
            burned = burn_subtitles(
                video_path=video_for_delivery,
                srt_path=srt_path if os.path.isfile(srt_path) else None,
                output_path=master_subtitled,
                language=target_lang,
                transcript_doc=transcript_doc,
                accent_hex=accent_hex,
                word_pop=bool(getattr(cfg.subtitles, "word_pop_enabled", True)),
                words_per_chunk=int(getattr(cfg.subtitles, "words_per_chunk", 4)),
            )
            final_video = burned if (burned and os.path.isfile(burned)) else video_for_delivery
        elif video_for_delivery != master_clean and os.path.isfile(video_for_delivery):
            shutil.copy2(video_for_delivery, master_subtitled)
            final_video = master_subtitled
        else:
            final_video = master_clean

        duration_sec = utils.get_video_duration(final_video)

        # Step 5: Persist itemized cost_report.json and manifest.json
        cost_report_path = str(eff_out / "cost_report.json")
        ledger = get_current_ledger()
        if ledger is not None:
            ledger.save_report(cost_report_path, video_duration_seconds=duration_sec or None)

        manifest_path = eff_out / "manifest.json"
        if manifest_path.is_file():
            manifest = load_manifest(manifest_path)
        else:
            run_ctx = get_current_run_context()
            manifest = RunManifest(
                run_id=run_ctx.run_id if run_ctx is not None else run_id,
                title=topic,
                target_language=target_lang,
            )

        manifest.status = "completed"
        manifest.duration_seconds = round(float(duration_sec), 3)
        snap_final = dict(manifest.config_snapshot)
        snap_final["intro_duration_sec"] = intro_dur_actual
        snap_final["outro_duration_sec"] = outro_dur_actual
        snap_final["color_bible"] = dict(eff_color_bible)
        manifest.config_snapshot = snap_final
        manifest.artifacts.manifest_path = str(manifest_path)
        manifest.artifacts.master_clean_video_path = master_clean
        if os.path.isfile(transcript_path):
            manifest.artifacts.transcript_path = transcript_path
        if os.path.isfile(cost_report_path):
            manifest.artifacts.cost_report_path = cost_report_path
        if svg_overlays_json_path.is_file():
            manifest.artifacts.svg_overlays_path = str(svg_overlays_json_path)
        if os.path.isfile(srt_path):
            manifest.artifacts.subtitles_srt[target_lang] = srt_path
        manifest.artifacts.master_subtitled_videos[target_lang] = final_video
        save_manifest(manifest, manifest_path)

        # Step 6: Safe work/ cleanup ONLY after verified root outputs exist
        cleanup_res = None
        if cfg.execution.cleanup_work_dir and not keep_intermediates:
            cleanup_res = cleanup_work_dir(
                run_dir=eff_out,
                work_subdir="work",
                require_verified_outputs=True,
            )
            if cleanup_res.cleaned:
                manifest.work_dir_cleaned = True
                save_manifest(manifest, manifest_path)

    payload = {
        "status": "SUCCESS",
        "master_clean_path": master_clean,
        "final_movie_path": final_video,
        "transcript_path": transcript_path,
        "srt_path": srt_path,
        "cost_report_path": cost_report_path,
        "manifest_path": str(manifest_path),
        "duration_seconds": round(float(duration_sec), 3),
        "bgm_applied": bgm_applied,
        "bgm_source": bgm_source,
        "bgm_track_id": bgm_track_id,
        "deferred_svg_applied": deferred_svg_applied,
        "svg_overlays_path": str(svg_overlays_json_path) if svg_overlays_json_path.is_file() else None,
        "procedural_music_applied": procedural_music_applied,
        "procedural_music_path": procedural_music_path,
        "studio_ambient_applied": studio_ambient_applied,
        "chapter_times": chapter_times,
        "accent_hex": accent_hex,
        "intro_duration_sec": intro_dur_actual,
        "outro_duration_sec": outro_dur_actual,
        "work_dir_cleaned": bool(cleanup_res.cleaned) if cleanup_res else False,
    }
    if state is not None:
        state["master_clean_path"] = master_clean
        state["master_subtitled_path"] = final_video
        state["final_movie_path"] = final_video
        state["master_movie_path"] = final_video
        state["final_movie_duration"] = payload["duration_seconds"]
        state["transcript_path"] = transcript_path
        state["srt_path"] = srt_path
        state["cost_report_path"] = cost_report_path
        state["manifest_path"] = str(manifest_path)
    return payload


def assemble_master_movie_node(ctx: Context) -> str:
    """Node 5: Master assembly, optional Lyria BGM, single-pass transcription, subtitles, & cleanup."""
    cfg = _resolve_cfg()
    out_dir = _resolve_run_output_dir(ctx)
    run_ctx = get_current_run_context()
    payload = assemble_master_movie(
        out_dir=out_dir,
        completed_part_videos=list(ctx.state.get("completed_part_videos") or []),
        target_language=str(ctx.state.get("target_language") or cfg.language.default_language),
        topic=str(ctx.state.get("story_topic") or "Storyboard AI"),
        run_id=run_ctx.run_id if run_ctx is not None else str(ctx.state.get("run_id") or "run"),
        fallback_audio_path=ctx.state.get("master_audio_path"),
        color_bible=ctx.state.get("color_bible"),
        bgm_mood_prompt=ctx.state.get("bgm_mood_prompt"),
        keep_intermediates=bool(ctx.state.get("keep_intermediates", False)),
        allow_partial_assembly=bool(ctx.state.get("allow_partial_assembly", False)),
        config=cfg,
        state=ctx.state,
    )
    return json.dumps(payload)


# ---------------------------------------------------------------------------
# 3. Workflow, App & Session Service Builders
# ---------------------------------------------------------------------------


def create_director_workflow() -> Workflow:
    """Construct the ADK 2.11 lifecycle Graph Workflow for Storyboard AI v2."""
    exec_node = FunctionNode(
        name="executive_producer_node",
        func=executive_producer_node,
        rerun_on_resume=True,
    )
    return Workflow(
        name="director_workflow",
        description="Storyboard AI v2 ADK 2.11 Lifecycle Director Workflow",
        edges=[
            (
                START,
                intake_node,
                story_architect_node,
                review_story_node,
                exec_node,
                assemble_master_movie_node,
            )
        ],
    )


def create_director_agent(
    run_context: Optional[RunContext] = None,
    config: Optional[StoryboardConfig] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
    output_dir: Optional[str] = None,
    cost_ledger: Optional[Any] = None,
) -> Workflow:
    """Factory compatible with zero-arg callers and ``web/runner_service.py``."""
    del run_context, config, config_overrides, output_dir, cost_ledger
    return create_director_workflow()


def create_session_service(
    db_path: Optional[str | Path] = None,
    *,
    in_memory: bool = False,
) -> Any:
    """Build persistent ``DatabaseSessionService`` (sqlite+aiosqlite) or ``InMemorySessionService``."""
    if in_memory or not db_path:
        return InMemorySessionService()
    resolved = Path(db_path).resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    db_url = f"sqlite+aiosqlite:///{resolved.as_posix()}"
    return DatabaseSessionService(db_url=db_url)


def create_storyboard_app(
    *,
    app_name: str = "storyboard_agent",
    run_context: Optional[RunContext] = None,
    plugins: Optional[List[BasePlugin]] = None,
    enable_context_cache: bool = True,
    enable_resumability: bool = True,
) -> App:
    """Build the canonical ``google.adk.App`` wired with CostTrackingPlugin, caching, & resumability."""
    eff_plugins: List[BasePlugin] = list(plugins or [])
    if run_context is not None and not any(
        getattr(p, "name", "") == "storyboard_cost_tracking" for p in eff_plugins
    ):
        # auto_persist=False prevents after_run_callback from overwriting
        # assemble_master_movie_node's cost_report.json (which carries video_duration_seconds).
        eff_plugins.append(run_context.create_cost_plugin(auto_persist=False))

    cache_cfg = (
        ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10)
        if enable_context_cache
        else None
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        resumable_cfg = ResumabilityConfig(is_resumable=True) if enable_resumability else None
        return App(
            name=app_name,
            root_agent=create_director_workflow(),
            plugins=eff_plugins,
            context_cache_config=cache_cfg,
            resumability_config=resumable_cfg,
        )


def create_director_runner(
    *,
    run_context: Optional[RunContext] = None,
    db_path: Optional[str | Path] = None,
    in_memory: bool = False,
    plugins: Optional[List[BasePlugin]] = None,
    app_name: str = "storyboard_agent",
) -> Tuple[App, Runner, Any]:
    """Create a wired ``(App, Runner, SessionService)`` triple ready for CLI or tests."""
    eff_db = db_path
    if eff_db is None and not in_memory and run_context is not None:
        run_context.ensure_dirs()
        eff_db = run_context.output_dir / "sessions.db"

    session_service = create_session_service(db_path=eff_db, in_memory=in_memory)
    app = create_storyboard_app(
        app_name=app_name,
        run_context=run_context,
        plugins=plugins,
    )
    runner = Runner(app=app, session_service=session_service)
    return app, runner, session_service


__all__ = [
    "assemble_master_movie",
    "assemble_master_movie_node",
    "create_director_agent",
    "create_director_runner",
    "create_director_workflow",
    "create_session_service",
    "create_storyboard_app",
    "director_parts_loop_node",
    "executive_producer_node",
    "format_and_review_screenplay_tool",
    "intake_node",
    "plan_story_node",
    "production_director_node",
    "review_story_node",
    "shift_transcript_timestamps",
    "story_architect_node",
]
