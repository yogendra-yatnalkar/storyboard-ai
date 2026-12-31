"""Single shared Google ADK 2.11 tool registry for Storyboard AI v2.

Every ADK tool function shared across StoryArchitectAgent, ExecutiveProducerAgent,
SceneProducerAgent, AVSyncAgent, TranslationAgent, and DirectorWorkflow lives here
so zero tool logic is duplicated across sub-agents.

Design invariants:
- Delegates cleanly to verified ``core.*`` and ``tools.*`` implementations.
- Wraps every billable call in ``core.cost_engine.attribution_scope(...)`` so
  costs are accurately attributed by ``agent_name``, ``scene_id``, and ``subscene_id``.
- Stores bulky payloads and artifact paths in ``tool_context.state`` and returns
  compact, structured JSON summaries to minimize LLM context token usage.
- Respects active ``core.run_context.RunContext`` isolation (zero global mutations).
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from google.adk import Context
from google.genai import types

from core.config import StoryboardConfig, get_default_config, resolve_target_language
from core.cost_engine import attribution_scope, get_current_attribution, get_current_ledger
from core.manifest import (
    RunManifest,
    SceneManifestEntry,
    load_manifest,
    save_manifest,
)
from core.model_registry import get_model_registry
from core.pricing_registry import PricingRegistry
from core.run_context import get_current_config, get_current_run_context
from tools import utils
from tools.bgm_tool import mix_bgm_with_narration, select_or_generate_bgm
from tools.draw_animation import animate_panel_drawing
from tools.grid_panel_tool import (
    evaluate_grid_quality as _evaluate_grid_quality_impl,
    generate_storyboard_grid as _generate_storyboard_grid_impl,
    slice_grid_into_panels as _slice_grid_into_panels_impl,
)
from tools.intro_outro_tool import generate_intro_bumper, generate_outro_bumper
from tools.local_assets_tool import load_local_asset_fn, scan_local_assets_fn
from tools.media_tools import (
    burn_subtitles as _burn_subtitles_impl,
    composite_svg_overlay_on_video as _composite_svg_overlay_impl,
    concatenate_scene_videos_tool_fn,
    merge_audio_video_tool_fn,
)
from tools.narration_refiner import generate_filler_narration, refine_narration_tool_fn
from tools.reference_evaluator import select_scene_references as _select_scene_references_impl
from tools.segmentation_tool import segment_panel
from tools.sfx_library_tool import mix_studio_sound_design as _mix_studio_sound_design_impl
from tools.text_overlay_tool import (
    apply_text_overlays,
    render_callout_overlay_rgba as _render_callout_overlay_rgba_impl,
)
from tools.transcribe_tool import transcribe_audio_tool_fn
from tools.tts_tool import (
    slice_user_audio_segment,
    synthesize_tts_audio as _synthesize_tts_audio_impl,
)
from tools.video_gen_provider import (
    extract_video_first_frame,
    generate_subscene_motion_video,
    stitch_hand_draw_and_motion,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _safe_state(tool_context: Optional[Context]) -> Dict[str, Any]:
    if tool_context is None:
        return {}
    state = getattr(tool_context, "state", None)
    return state if state is not None else {}


def _resolve_agent_name(tool_context: Optional[Context], default: str) -> str:
    _, _, scoped_agent = get_current_attribution()
    if scoped_agent and str(scoped_agent).strip().lower() != "unknown":
        return str(scoped_agent)
    if tool_context is not None:
        name = getattr(tool_context, "agent_name", None)
        if name and str(name).strip().lower() != "unknown":
            return str(name)
    return default


def _parse_json_list(raw: Any) -> List[Any]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, tuple):
        return list(raw)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return parsed
            return [parsed]
        except ValueError:
            return [item.strip() for item in text.split(",") if item.strip()]
    return [raw]


def _parse_json_dict(raw: Any) -> Dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}
    return {}


def _resolve_cfg() -> StoryboardConfig:
    try:
        return get_current_config()
    except Exception:  # pylint: disable=broad-exception-caught
        return get_default_config()


def _resolve_language(tool_context: Optional[Context], explicit_language: str = "") -> str:
    state = _safe_state(tool_context)
    run_ctx = get_current_run_context()
    if explicit_language and explicit_language.strip():
        return resolve_target_language(explicit_target=explicit_language.strip())
    state_lang = state.get("target_language")
    if isinstance(state_lang, str) and state_lang.strip():
        return resolve_target_language(explicit_target=state_lang.strip())
    if run_ctx is not None and run_ctx.target_language:
        return run_ctx.target_language
    return _resolve_cfg().language.default_language


def _scene_tag(scene_number: Optional[int]) -> Optional[str]:
    return f"part_{scene_number}" if scene_number is not None else None


def _subscene_tag(scene_number: Optional[int], subscene_number: Optional[int]) -> Optional[str]:
    if scene_number is not None and subscene_number is not None:
        return f"part_{scene_number}_sub_{subscene_number}"
    if subscene_number is not None:
        return f"sub_{subscene_number}"
    return None


def _json_ok(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def normalize_scene_plan_for_grid(
    scene_plan: Any,
    scene_number: Optional[int] = None,
) -> Dict[str, Any]:
    """Normalize a v2 ``ScenePlanItem``/legacy dict into ``tools.grid_panel_tool``'s exact contract.

    ``tools.grid_panel_tool._extract_panel_entries`` reads ``panels``, ``description``,
    ``visual_description``, ``selective_color_focus``, and ``text_banner``.
    """
    if isinstance(scene_plan, list):
        raw_dict: Dict[str, Any] = {
            "part_number": scene_number or 1,
            "subscenes": scene_plan,
        }
    elif isinstance(scene_plan, dict):
        raw_dict = dict(scene_plan)
    elif hasattr(scene_plan, "model_dump"):
        raw_dict = scene_plan.model_dump(mode="json")
    else:
        raw_dict = {"part_number": scene_number or 1, "subscenes": []}

    eff_scene_num = int(
        scene_number
        or raw_dict.get("scene_number")
        or raw_dict.get("part_number")
        or 1
    )
    selective_colors = [str(c) for c in (raw_dict.get("selective_colors") or []) if c]
    default_color_focus = ", ".join(selective_colors[:2]) if selective_colors else None
    raw_items = raw_dict.get("panels") or raw_dict.get("subscenes") or []

    panels: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_items, start=1):
        if isinstance(item, dict):
            callout = item.get("text_callout")
            callout_text = (
                callout.get("text")
                if isinstance(callout, dict)
                else (str(callout).strip() if callout else None)
            )
            panels.append(
                {
                    "panel_number": int(
                        item.get("panel_number") or item.get("subscene_number") or idx
                    ),
                    "visual_description": str(
                        item.get("visual_description")
                        or item.get("description")
                        or item.get("narration")
                        or f"Sequential whiteboard story beat {idx}"
                    ).strip(),
                    "selective_color_focus": (
                        item.get("selective_color_focus") or default_color_focus
                    ),
                    "text_banner": (
                        item.get("text_banner")
                        or item.get("text_overlay")
                        or callout_text
                    ),
                }
            )
        else:
            panels.append(
                {
                    "panel_number": idx,
                    "visual_description": str(item).strip(),
                    "selective_color_focus": default_color_focus,
                    "text_banner": None,
                }
            )

    description = str(
        raw_dict.get("description")
        or raw_dict.get("synopsis")
        or raw_dict.get("title")
        or ""
    ).strip()
    return {
        "scene_number": eff_scene_num,
        "part_number": eff_scene_num,
        "title": str(raw_dict.get("title") or f"Scene {eff_scene_num}"),
        "description": description,
        "synopsis": description,
        "selective_colors": selective_colors,
        "panels": panels,
    }


# ---------------------------------------------------------------------------
# 1. Ingestion, Local Asset Inspection & Research Grounding Tools
# ---------------------------------------------------------------------------


def ingest_inputs(
    tool_context: Context,
    user_prompt: str,
    file_paths_json: str = "[]",
    folder_paths_json: str = "[]",
    script_editable: Optional[bool] = None,
    audio_locked: Optional[bool] = None,
    explicit_language: Optional[str] = None,
) -> str:
    """Ingest multimodal user inputs (text, verbatim script, PDFs, DOCX, audio, video, folders).

    PDFs are kept as native multimodal attachments (never lossily scraped for
    general reading); PyMuPDF is only invoked for embedded reference images or
    strict verbatim mode. Saves normalized ingestion state into session state.
    """
    state = _safe_state(tool_context)
    agent_name = _resolve_agent_name(tool_context, "StoryArchitectAgent")
    file_paths = [str(p) for p in _parse_json_list(file_paths_json) if p]
    folder_paths = [str(p) for p in _parse_json_list(folder_paths_json) if p]

    # Merge any uploaded files or input_folder pre-populated in ADK session state
    for state_file in state.get("uploaded_files") or []:
        if state_file and str(state_file) not in file_paths:
            file_paths.append(str(state_file))
    state_folder = state.get("input_folder")
    if state_folder and str(state_folder) not in folder_paths:
        folder_paths.append(str(state_folder))

    work_dir = state.get("work_dir")
    run_ctx = get_current_run_context()
    if not work_dir and run_ctx is not None:
        run_ctx.ensure_dirs()
        work_dir = str(run_ctx.work_dir)

    # Lazy import avoids core.ingestion -> tools.__init__ -> tools.adk_tools cycle
    from core.ingestion import IngestionRequest, InputIngestionService

    req = IngestionRequest(
        user_prompt=user_prompt,
        file_paths=file_paths,
        folder_paths=folder_paths,
        script_editable=script_editable,
        audio_locked=audio_locked,
        explicit_language=explicit_language,
        work_dir=work_dir,
    )

    with attribution_scope(agent_name=agent_name):
        service = InputIngestionService(default_work_dir=work_dir)
        result = service.ingest(req)

    dumped = result.model_dump(mode="json")
    state["ingestion_result"] = dumped
    state["target_language"] = result.target_language
    state["script_editable"] = result.script_editable
    state["audio_locked"] = result.audio_locked
    state["verbatim_mode"] = not result.script_editable
    if result.visual_references:
        state["local_visual_references"] = list(result.visual_references)
    if result.folder_inventories:
        local_map = dict(state.get("local_assets") or {})
        for inv in result.folder_inventories:
            folder_key = inv.get("folder_path") or inv.get("folder") or "local_folder"
            local_map[str(folder_key)] = inv
        state["local_assets"] = local_map

    return _json_ok(
        {
            "status": "SUCCESS",
            "modality": result.modality.value,
            "target_language": result.target_language,
            "script_editable": result.script_editable,
            "audio_locked": result.audio_locked,
            "native_documents_count": len(result.native_documents),
            "parsed_documents_count": len(result.parsed_documents),
            "visual_references_count": len(result.visual_references),
            "folder_inventories_count": len(result.folder_inventories),
            "has_audio": result.audio is not None,
            "has_video": result.video is not None,
            "warnings": result.warnings,
        }
    )


def inspect_local_asset(
    tool_context: Context,
    asset_path: str = "",
    folder_path: str = "",
    max_depth: int = 3,
    max_files: int = 200,
) -> str:
    """Inspect a local file asset or scan a local asset folder before any web search.

    For directories, catalogs images, native PDFs, DOCX, audio, and video with
    bounded traversal. For single files, inspects metadata/content safely
    without lossy PDF scraping.
    """
    state = _safe_state(tool_context)
    agent_name = _resolve_agent_name(tool_context, "StoryArchitectAgent")

    with attribution_scope(agent_name=agent_name):
        target_folder = folder_path.strip() if folder_path else ""
        target_asset = asset_path.strip() if asset_path else ""

        if target_folder or (target_asset and os.path.isdir(target_asset)):
            scan_dir = target_folder or target_asset
            scan_data = scan_local_assets_fn(scan_dir, max_depth=max_depth, max_files=max_files)
            if scan_data.get("status") == "SUCCESS":
                local_map = dict(state.get("local_assets") or {})
                local_map[scan_dir] = scan_data
                state["local_assets"] = local_map
            return _json_ok(scan_data)

        if not target_asset:
            return _json_ok({"status": "ERROR", "error": "Provide either asset_path or folder_path."})

        asset_data = load_local_asset_fn(target_asset)
        inspected = dict(state.get("inspected_local_assets") or {})
        inspected[target_asset] = {
            "status": asset_data.get("status"),
            "type": asset_data.get("type"),
            "filename": os.path.basename(target_asset),
        }
        state["inspected_local_assets"] = inspected
        return _json_ok(asset_data)


def google_search_grounding(
    tool_context: Context,
    query: str,
    scene_id: Optional[str] = None,
) -> str:
    """Perform real-time Google Search grounding using Gemini for factual/public subjects.

    Do NOT call this for private/personal subjects located in local user folders.
    Saves the full dossier in ``tool_context.state['research_dossier']`` and
    records LLM + grounding costs in the active ``RunCostLedger``.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return _json_ok({"status": "ERROR", "error": "Empty grounding query."})

    client = utils.get_genai_client()
    if client is None:
        return _json_ok({"status": "ERROR", "error": "GenAI client unavailable."})

    cfg = _resolve_cfg()
    registry = get_model_registry()
    model_id = cfg.models.subagent
    agent_name = _resolve_agent_name(tool_context, "StoryArchitectAgent")
    state = _safe_state(tool_context)

    with attribution_scope(scene_id=scene_id, agent_name=agent_name):
        try:
            gen_cfg = registry.build_generate_content_config(
                model_id=model_id,
                thinking_level=cfg.models.subagent_thinking_level,
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.3,
            )
            prompt = (
                "Provide verified, concise factual context, dates, key figures, "
                f"locations, and authentic visual details for: {clean_query}"
            )
            resp = client.models.generate_content(
                model=model_id,
                contents=prompt,
                config=gen_cfg,
            )
            ledger = get_current_ledger()
            if ledger is not None:
                grounding_meta = None
                candidates = getattr(resp, "candidates", None) or []
                if candidates:
                    grounding_meta = getattr(candidates[0], "grounding_metadata", None)
                ledger.record_llm_usage(
                    model_id=model_id,
                    usage_metadata=getattr(resp, "usage_metadata", None),
                    grounding_metadata=grounding_meta,
                    agent_name=agent_name,
                    scene_id=scene_id,
                    metadata={"tool": "google_search_grounding", "query": clean_query},
                )

            summary = (getattr(resp, "text", None) or "").strip()
            dossier = list(state.get("research_dossier") or [])
            dossier.append({"query": clean_query, "full_text": summary})
            state["research_dossier"] = dossier

            preview = summary[:900] + ("..." if len(summary) > 900 else "")
            return _json_ok(
                {
                    "status": "SUCCESS",
                    "query": clean_query,
                    "chars": len(summary),
                    "summary": preview,
                }
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning("google_search_grounding failed for '%s': %s", clean_query, exc)
            return _json_ok({"status": "ERROR", "query": clean_query, "error": str(exc)})


def fetch_url_context(tool_context: Context, url: str) -> str:
    """Fetch cleaned textual context from an explicit HTTP(S) URL for research grounding."""
    clean_url = (url or "").strip()
    if not clean_url.startswith(("http://", "https://")):
        return _json_ok({"status": "ERROR", "error": "Invalid URL; must start with http:// or https://."})

    state = _safe_state(tool_context)
    agent_name = _resolve_agent_name(tool_context, "StoryArchitectAgent")

    with attribution_scope(agent_name=agent_name):
        try:
            req = urllib.request.Request(
                clean_url,
                headers={"User-Agent": "StoryboardAI-v2/2.0"},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                html = resp.read().decode("utf-8", errors="ignore")
            clean_text = re.sub(r"<[^>]+>", " ", html)
            clean_text = re.sub(r"\s+", " ", clean_text).strip()[:4000]

            contexts = dict(state.get("url_contexts") or {})
            contexts[clean_url] = clean_text
            state["url_contexts"] = contexts
            return _json_ok(
                {
                    "status": "SUCCESS",
                    "url": clean_url,
                    "chars": len(clean_text),
                    "preview": clean_text[:600],
                }
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            return _json_ok({"status": "ERROR", "url": clean_url, "error": str(exc)})


# ---------------------------------------------------------------------------
# 2. Visual Reference, Grid Generation, Vision QA & Vector SVG Tools
# ---------------------------------------------------------------------------


def select_scene_references(
    tool_context: Context,
    scene_number: int,
    search_queries_json: str = "[]",
    local_asset_paths_json: str = "[]",
    prev_scene_ref: str = "",
    scene_context: str = "",
    max_references: Optional[int] = None,
) -> str:
    """Select up to 2-3 best visual references across local assets, previous scene, and free web search.

    Uses the free multi-engine cascade + contact-sheet Gemini Vision selection
    and strictly enforces ``max_references <= cfg.reference_search.max_references``.
    """
    cfg = _resolve_cfg()
    state = _safe_state(tool_context)
    agent_name = _resolve_agent_name(tool_context, "SceneProducerAgent")
    scene_id = _scene_tag(scene_number)

    queries = [str(q).strip() for q in _parse_json_list(search_queries_json) if str(q).strip()]
    local_paths = [str(p).strip() for p in _parse_json_list(local_asset_paths_json) if str(p).strip()]
    eff_cap = min(
        cfg.reference_search.max_references,
        max(1, int(max_references)) if max_references is not None else cfg.reference_search.max_references,
    )

    with attribution_scope(scene_id=scene_id, agent_name=agent_name):
        res = _select_scene_references_impl(
            search_queries=queries,
            local_asset_paths=local_paths,
            prev_scene_ref=prev_scene_ref.strip() or None,
            scene_context=scene_context,
            max_references=eff_cap,
            output_dir=utils.get_work_dir(),
        )

    selected = list(
        res.get("selected_paths") or res.get("selected_references") or []
    )[:eff_cap]
    state[f"part_{scene_number}_references"] = selected
    return _json_ok(
        {
            "status": "SUCCESS",
            "scene_number": scene_number,
            "count": len(selected),
            "max_references": eff_cap,
            "selected_paths": selected,
            "selected_references": selected,
            "details": res.get("details") or [],
        }
    )


def generate_storyboard_grid(
    tool_context: Context,
    scene_number: int,
    scene_plan_json: str,
    reference_paths_json: str = "[]",
    layout: str = "",
    selective_colors_json: str = "[]",
    color_bible_json: str = "{}",
    style_override: str = "",
) -> str:
    """Generate a 2K whiteboard + selective-color storyboard grid (2x2, 3x2, or 3x3) via Nano Banana."""
    state = _safe_state(tool_context)
    agent_name = _resolve_agent_name(tool_context, "SceneProducerAgent")
    scene_id = _scene_tag(scene_number)
    run_ctx = get_current_run_context()

    scene_plan: Any = _parse_json_dict(scene_plan_json)
    if not scene_plan:
        parsed_list = _parse_json_list(scene_plan_json)
        scene_plan = {"part_number": scene_number, "subscenes": parsed_list}

    refs = [str(p) for p in _parse_json_list(reference_paths_json) if p]
    if not refs:
        refs = list(state.get(f"part_{scene_number}_references") or [])
    cfg = _resolve_cfg()
    refs = refs[: cfg.reference_search.max_references]

    selective_colors = [str(c) for c in _parse_json_list(selective_colors_json) if c]
    color_bible = _parse_json_dict(color_bible_json) or state.get("color_bible") or None

    normalized_plan = normalize_scene_plan_for_grid(scene_plan, scene_number=scene_number)

    with attribution_scope(scene_id=scene_id, agent_name=agent_name):
        grid_path = _generate_storyboard_grid_impl(
            scene_plan=normalized_plan,
            reference_image_paths=refs or None,
            layout=layout.strip() or None,
            selective_colors=selective_colors or normalized_plan.get("selective_colors") or None,
            color_bible=color_bible if isinstance(color_bible, dict) else None,
            style_override=style_override.strip() or None,
            output_dir=utils.get_work_dir(),
            config=cfg,
            run_context=run_ctx,
            scene_id=scene_id,
        )

    if not grid_path or not os.path.exists(grid_path):
        return _json_ok({"status": "FAILED", "scene_number": scene_number, "error": "Grid generation failed."})

    state[f"part_{scene_number}_grid_image"] = grid_path
    eff_layout = layout or getattr(
        cfg.image_gen,
        "grid_layout",
        f"{cfg.image_gen.grid_cols}x{cfg.image_gen.grid_rows}",
    )
    return _json_ok(
        {
            "status": "SUCCESS",
            "scene_number": scene_number,
            "grid_image_path": grid_path,
            "references_used": len(refs),
            "layout": eff_layout,
        }
    )


def slice_grid_panels(
    tool_context: Context,
    scene_number: int,
    grid_image_path: str = "",
    layout: str = "",
) -> str:
    """Slice a generated 3x2 or 2x2 storyboard grid into borderless 16:9 panels."""
    state = _safe_state(tool_context)
    agent_name = _resolve_agent_name(tool_context, "SceneProducerAgent")
    scene_id = _scene_tag(scene_number)
    cfg = _resolve_cfg()
    run_ctx = get_current_run_context()

    target_grid = grid_image_path.strip() or str(state.get(f"part_{scene_number}_grid_image") or "")
    if not target_grid or not os.path.exists(target_grid):
        return _json_ok({"status": "FAILED", "scene_number": scene_number, "error": "Grid image not found."})

    with attribution_scope(scene_id=scene_id, agent_name=agent_name):
        panels = _slice_grid_into_panels_impl(
            grid_image_path=target_grid,
            output_dir=utils.get_work_dir(),
            target_width=cfg.execution.output_width,
            target_height=cfg.execution.output_height,
            layout=layout.strip() or None,
            config=cfg,
            run_context=run_ctx,
        )

    if not panels:
        return _json_ok({"status": "FAILED", "scene_number": scene_number, "error": "Grid slicing produced 0 panels."})

    state[f"part_{scene_number}_panel_images"] = panels
    return _json_ok(
        {
            "status": "SUCCESS",
            "scene_number": scene_number,
            "panels_count": len(panels),
            "panel_paths": panels,
        }
    )


def evaluate_grid_quality(
    tool_context: Context,
    scene_number: int,
    grid_image_path: str = "",
    panel_paths_json: str = "[]",
    expected_panel_count: Optional[int] = None,
    expected_texts_json: str = "{}",
    panel_narrations_json: str = "[]",
    target_language: str = "",
    color_bible_json: str = "{}",
    proactive_callouts: Optional[bool] = None,
) -> str:
    """Inspect generated grid/panels via Gemini Vision QA for artifacts, hands, text quality & proactive callouts."""
    state = _safe_state(tool_context)
    agent_name = _resolve_agent_name(tool_context, "SceneProducerAgent")
    scene_id = _scene_tag(scene_number)
    cfg = _resolve_cfg()
    run_ctx = get_current_run_context()

    target_grid = grid_image_path.strip() or state.get(f"part_{scene_number}_grid_image")
    panels = [str(p) for p in _parse_json_list(panel_paths_json) if p]
    if not panels:
        panels = list(state.get(f"part_{scene_number}_panel_images") or [])

    raw_texts = _parse_json_dict(expected_texts_json)
    expected_texts: Dict[int, str] = {}
    for key, val in raw_texts.items():
        try:
            expected_texts[int(key)] = str(val)
        except (TypeError, ValueError):
            continue

    panel_narrations = [str(n) for n in _parse_json_list(panel_narrations_json) if n]
    eff_lang = _resolve_language(tool_context, target_language)
    color_bible = _parse_json_dict(color_bible_json) or state.get("color_bible") or None
    eff_proactive = (
        bool(proactive_callouts)
        if proactive_callouts is not None
        else bool(getattr(cfg.image_gen, "proactive_svg_callouts", True))
    )

    with attribution_scope(scene_id=scene_id, agent_name=agent_name):
        report = _evaluate_grid_quality_impl(
            grid_image_path=str(target_grid) if target_grid else None,
            panel_image_paths=panels or None,
            expected_panel_count=expected_panel_count,
            expected_texts=expected_texts or None,
            panel_narrations=panel_narrations or None,
            target_language=eff_lang,
            color_bible=color_bible if isinstance(color_bible, dict) else None,
            proactive_callouts=eff_proactive,
            config=cfg,
            run_context=run_ctx,
            scene_id=scene_id,
            agent_name=agent_name,
        )

    dumped = report.model_dump(mode="json")
    state[f"part_{scene_number}_qa_report"] = dumped
    return _json_ok({"status": "SUCCESS", "scene_number": scene_number, "report": dumped})


def apply_vector_text_overlay(
    tool_context: Context,
    panel_image_path: str,
    callouts_json: str,
    language: str = "",
    color_bible_json: str = "{}",
    auto_place_whitespace: bool = True,
    scene_number: Optional[int] = None,
    subscene_number: Optional[int] = None,
) -> str:
    """Apply crisp pure-vector SVG text callouts rendered via PyMuPDF onto panel whitespace.

    Call ONLY when Vision QA detects missing/mangled text or high-value storyboard
    annotations are needed. Persists metadata for $0 translation re-rendering.
    """
    state = _safe_state(tool_context)
    agent_name = _resolve_agent_name(tool_context, "SceneProducerAgent")
    run_ctx = get_current_run_context()
    eff_lang = _resolve_language(tool_context, language)
    callouts = _parse_json_list(callouts_json)
    color_bible = _parse_json_dict(color_bible_json) or state.get("color_bible") or None

    if not callouts:
        return _json_ok({"status": "SKIPPED", "output_image_path": panel_image_path, "reason": "No callouts provided."})

    with attribution_scope(
        scene_id=_scene_tag(scene_number),
        subscene_id=_subscene_tag(scene_number, subscene_number),
        agent_name=agent_name,
    ):
        result = apply_text_overlays(
            panel_image_path=panel_image_path,
            callouts=callouts,
            output_dir=utils.get_work_dir(),
            auto_place_whitespace=auto_place_whitespace,
            language=eff_lang,
            color_bible=color_bible if isinstance(color_bible, dict) else None,
            persist_metadata=True,
            run_context=run_ctx,
        )

    if result.metadata_path:
        meta_list = list(state.get("overlay_metadata_paths") or [])
        if result.metadata_path not in meta_list:
            meta_list.append(result.metadata_path)
        state["overlay_metadata_paths"] = meta_list

    return _json_ok(
        {
            "status": "SUCCESS",
            "output_image_path": result.output_image_path,
            "svg_path": result.svg_path,
            "metadata_path": result.metadata_path,
            "language": result.language,
            "callouts_applied": len(result.applied_callouts),
            "whitespace_nudged": result.whitespace_nudged,
        }
    )


def render_and_composite_svg_overlay(
    tool_context: Context,
    video_path: str,
    callouts_json: str,
    panel_image_path: str = "",
    language: str = "",
    color_bible_json: str = "{}",
    fade_in_start_sec: float = 0.0,
    fade_in_dur_sec: float = 0.35,
    fade_out_dur_sec: float = 0.20,
    output_path: str = "",
    scene_number: Optional[int] = None,
    subscene_number: Optional[int] = None,
) -> str:
    """Render 2x-supersampled transparent RGBA <svg> callouts and composite post-video at native 1280x720."""
    state = _safe_state(tool_context)
    cfg = _resolve_cfg()
    agent_name = _resolve_agent_name(tool_context, "SceneProducerAgent")
    run_ctx = get_current_run_context()
    eff_lang = _resolve_language(tool_context, language)
    callouts = _parse_json_list(callouts_json)
    color_bible = _parse_json_dict(color_bible_json) or state.get("color_bible") or None

    if not callouts:
        return _json_ok({"status": "SKIPPED", "video_path": video_path, "reason": "No callouts provided."})

    with attribution_scope(
        scene_id=_scene_tag(scene_number),
        subscene_id=_subscene_tag(scene_number, subscene_number),
        agent_name=agent_name,
    ):
        layer = _render_callout_overlay_rgba_impl(
            callouts=callouts,
            panel_image_path=panel_image_path.strip() or None,
            width=cfg.execution.output_width,
            height=cfg.execution.output_height,
            color_bible=color_bible if isinstance(color_bible, dict) else None,
            language=eff_lang,
            safe_top_zone_pct=22.0,
            supersample=2,
            run_context=run_ctx,
        )
        if layer is None or not os.path.exists(layer.rgba_png_path):
            return _json_ok({"status": "FAILED", "video_path": video_path, "error": "RGBA overlay render failed."})

        composited = _composite_svg_overlay_impl(
            video_path=video_path,
            overlay_rgba_png=layer.rgba_png_path,
            output_path=output_path.strip() or None,
            fade_in_start_sec=float(fade_in_start_sec),
            fade_in_dur_sec=float(fade_in_dur_sec),
            fade_out_dur_sec=float(fade_out_dur_sec),
            fps=cfg.execution.fps,
        )

    if layer.metadata_path:
        meta_list = list(state.get("overlay_metadata_paths") or [])
        if layer.metadata_path not in meta_list:
            meta_list.append(layer.metadata_path)
        state["overlay_metadata_paths"] = meta_list

    return _json_ok(
        {
            "status": "SUCCESS" if composited else "FAILED",
            "video_path": composited or video_path,
            "rgba_png_path": layer.rgba_png_path,
            "metadata_path": layer.metadata_path,
            "language": eff_lang,
            "callouts_applied": layer.callout_count,
        }
    )


def generate_intro_outro_bumpers(
    tool_context: Context,
    title: str = "",
    language: str = "",
    color_bible_json: str = "{}",
    intro_duration_sec: Optional[float] = None,
    outro_duration_sec: Optional[float] = None,
) -> str:
    """Generate language-agnostic YouTube Intro (2.5s) and Outro (3.0s) bumpers locally ($0.00)."""
    state = _safe_state(tool_context)
    cfg = _resolve_cfg()
    run_ctx = get_current_run_context()
    eff_lang = _resolve_language(tool_context, language)
    color_bible = _parse_json_dict(color_bible_json) or state.get("color_bible") or None
    intro_cfg = getattr(cfg, "intro_outro", None)
    eff_intro_sec = (
        float(intro_duration_sec)
        if intro_duration_sec is not None
        else float(getattr(intro_cfg, "intro_duration_sec", 2.5))
    )
    eff_outro_sec = (
        float(outro_duration_sec)
        if outro_duration_sec is not None
        else float(getattr(intro_cfg, "outro_duration_sec", 3.0))
    )
    intro_path = generate_intro_bumper(
        title=title.strip() or str(state.get("story_topic") or ""),
        language=eff_lang,
        color_bible=color_bible if isinstance(color_bible, dict) else None,
        duration_sec=eff_intro_sec,
        fps=cfg.execution.fps,
        width=cfg.execution.output_width,
        height=cfg.execution.output_height,
        show_title=bool(getattr(intro_cfg, "show_title_on_intro", True)),
        include_chime=bool(getattr(intro_cfg, "include_chime_audio", True)),
        chime_volume_db=float(getattr(intro_cfg, "chime_volume_db", -18.0)),
        run_context=run_ctx,
    )
    outro_path = generate_outro_bumper(
        color_bible=color_bible if isinstance(color_bible, dict) else None,
        duration_sec=eff_outro_sec,
        fps=cfg.execution.fps,
        width=cfg.execution.output_width,
        height=cfg.execution.output_height,
        include_chime=bool(getattr(intro_cfg, "include_chime_audio", True)),
        chime_volume_db=float(getattr(intro_cfg, "chime_volume_db", -18.0)),
        run_context=run_ctx,
    )
    return _json_ok(
        {
            "status": "SUCCESS" if (intro_path or outro_path) else "FAILED",
            "intro_video_path": intro_path,
            "outro_video_path": outro_path,
            "intro_duration_sec": eff_intro_sec,
            "outro_duration_sec": eff_outro_sec,
        }
    )


# ---------------------------------------------------------------------------
# 3. SAM 3 Segmentation, Hand-Drawing & Bounded Motion Video Tools
# ---------------------------------------------------------------------------


def segment_panel_sam3(
    tool_context: Context,
    panel_image_path: str,
    scene_number: Optional[int] = None,
    subscene_number: Optional[int] = None,
) -> str:
    """Run client-optimized Cloud Run SAM 3 segmentation (3-5 coarse groups) with graceful fallback."""
    agent_name = _resolve_agent_name(tool_context, "SceneProducerAgent")
    scene_id = _scene_tag(scene_number)
    subscene_id = _subscene_tag(scene_number, subscene_number)

    with attribution_scope(scene_id=scene_id, subscene_id=subscene_id, agent_name=agent_name):
        res = segment_panel(image_path=panel_image_path, output_dir=utils.get_work_dir())

    return _json_ok(
        {
            "status": res.status,
            "segmentation_path": res.json_path,
            "groups_found": len(res.groups),
            "gpu_seconds": round(float(res.gpu_wall_seconds), 4),
            "masks_count": int(res.masks_count),
            "fallback_single_pass": res.json_path is None,
        }
    )


def animate_whiteboard_drawing(
    tool_context: Context,
    panel_image_path: str,
    segmentation_path: str = "",
    target_duration_sec: Optional[float] = None,
    end_duration_sec: float = 1.0,
    draw_style: str = "",
    scene_number: Optional[int] = None,
    subscene_number: Optional[int] = None,
) -> str:
    """Render whiteboard hand-drawing animation (always played FIRST per sub-scene)."""
    agent_name = _resolve_agent_name(tool_context, "SceneProducerAgent")
    cfg = _resolve_cfg()
    run_ctx = get_current_run_context()

    with attribution_scope(
        scene_id=_scene_tag(scene_number),
        subscene_id=_subscene_tag(scene_number, subscene_number),
        agent_name=agent_name,
    ):
        res = animate_panel_drawing(
            image_path=panel_image_path,
            segmentation_results_path=segmentation_path.strip() or None,
            frame_rate=cfg.execution.fps,
            resize_wd=cfg.execution.output_width,
            resize_ht=cfg.execution.output_height,
            end_duration_sec=float(end_duration_sec),
            target_duration_sec=target_duration_sec,
            draw_style=draw_style.strip() or cfg.draw.style,
            output_dir=utils.get_work_dir(),
            run_context=run_ctx,
        )

    if str(res.mode).lower() == "error" or not res.video_path:
        return _json_ok(
            {
                "status": "FAILED",
                "video_path": None,
                "duration_seconds": 0.0,
                "mode": res.mode,
                "used_segmentation": False,
                "error": res.error or "Whiteboard drawing animation failed.",
            }
        )

    return _json_ok(
        {
            "status": "SUCCESS",
            "video_path": res.video_path,
            "duration_seconds": round(float(res.duration_sec), 3),
            "mode": res.mode,
            "used_segmentation": res.mode == "sam_segmented",
        }
    )


def animate_panel_liveliness(
    tool_context: Context,
    panel_image_path: str,
    duration_sec: float,
    narration: str = "",
    segmentation_path: str = "",
    selective_colors_json: str = "[]",
    color_bible_json: str = "{}",
    scene_number: Optional[int] = None,
    subscene_number: Optional[int] = None,
) -> str:
    """Generate smooth HTML5 Canvas 2D liveliness motion for a completed 16:9 whiteboard panel."""
    # Lazy import avoids agents -> tools.adk_tools circular dependency
    from agents.liveliness_agent import generate_panel_liveliness

    state = _safe_state(tool_context)
    agent_name = _resolve_agent_name(tool_context, "LivelinessAgent")
    scene_id = _scene_tag(scene_number)
    subscene_id = _subscene_tag(scene_number, subscene_number)
    colors = [str(c) for c in _parse_json_list(selective_colors_json) if c]
    color_bible = _parse_json_dict(color_bible_json) or state.get("color_bible") or None

    with attribution_scope(scene_id=scene_id, subscene_id=subscene_id, agent_name=agent_name):
        res = generate_panel_liveliness(
            panel_image_path=panel_image_path,
            duration_sec=float(duration_sec),
            narration=narration,
            segmentation_path=segmentation_path.strip() or None,
            selective_colors=colors or None,
            color_bible=color_bible if isinstance(color_bible, dict) else None,
            scene_id=scene_id,
            subscene_id=subscene_id,
        )

    if scene_id and subscene_id:
        state[f"{subscene_id}_liveliness"] = res.model_dump(mode="json")
    return _json_ok(res.model_dump(mode="json"))


def generate_motion_video_once(
    tool_context: Context,
    panel_image_path: str,
    motion_prompt: str,
    scene_number: int = 1,
    subscene_number: int = 1,
    resolution: str = "",
    draw_video_path: str = "",
    crossfade_sec: float = 0.0,
) -> str:
    """Generate optional short motion video AT MOST ONCE per sub-scene (with Frame #0 extraction)."""
    agent_name = _resolve_agent_name(tool_context, "SceneProducerAgent")
    cfg = _resolve_cfg()
    run_ctx = get_current_run_context()
    scene_id = _scene_tag(scene_number)
    subscene_id = _subscene_tag(scene_number, subscene_number) or f"sub_{subscene_number}"

    with attribution_scope(scene_id=scene_id, subscene_id=subscene_id, agent_name=agent_name):
        res = generate_subscene_motion_video(
            panel_image_path=panel_image_path,
            motion_prompt=motion_prompt,
            scene_id=scene_id,
            subscene_id=subscene_id,
            resolution=resolution.strip() or None,
            output_dir=utils.get_work_dir(),
            config=cfg,
            run_context=run_ctx,
            agent_name=agent_name,
        )

        first_frame_path: Optional[str] = None
        if str(res.status).lower() == "success" and res.video_path:
            first_frame_path = extract_video_first_frame(
                res.video_path,
                run_context=run_ctx,
            )

        stitched_path: Optional[str] = None
        if (
            str(res.status).lower() == "success"
            and res.video_path
            and draw_video_path
            and os.path.exists(draw_video_path)
        ):
            stitched_path = stitch_hand_draw_and_motion(
                draw_video_path=draw_video_path,
                motion_video_path=res.video_path,
                crossfade_sec=float(crossfade_sec),
                fps=cfg.execution.fps,
                width=cfg.execution.output_width,
                height=cfg.execution.output_height,
                run_context=run_ctx,
            )

    return _json_ok(
        {
            "status": res.status,
            "video_path": stitched_path or res.video_path,
            "motion_clip_path": res.video_path,
            "first_frame_path": first_frame_path,
            "stitched_with_drawing": bool(stitched_path),
            "model_id": res.model_id,
            "requested_resolution": res.requested_resolution,
            "output_resolution": res.output_resolution,
            "upscaled_from_360p": res.upscaled_from_360p,
            "duration_seconds": res.duration_seconds,
            "cost_usd": res.cost_usd,
            "error": res.error,
        }
    )


# ---------------------------------------------------------------------------
# 4. Audio, TTS, Transcription, BGM, Narration Refiner & Media Assembly Tools
# ---------------------------------------------------------------------------


def synthesize_tts_audio(
    tool_context: Context,
    text: str,
    language: str = "",
    voice: str = "",
    style_direction: str = "",
    speaking_rate: Optional[float] = None,
    scene_number: Optional[int] = None,
    subscene_number: Optional[int] = None,
) -> str:
    """Synthesize narration audio via Gemini TTS propagating dynamic runtime target language."""
    cfg = _resolve_cfg()
    agent_name = _resolve_agent_name(tool_context, "SceneProducerAgent")
    eff_lang = _resolve_language(tool_context, language)
    scene_id = _scene_tag(scene_number)
    subscene_id = _subscene_tag(scene_number, subscene_number)
    eff_rate = (
        float(speaking_rate)
        if speaking_rate is not None
        else float(getattr(cfg.tts, "speaking_rate", 0.88))
    )

    with attribution_scope(scene_id=scene_id, subscene_id=subscene_id, agent_name=agent_name):
        res = _synthesize_tts_audio_impl(
            text=text,
            voice=voice.strip() or None,
            language=eff_lang,
            style_direction=style_direction.strip() or None,
            speaking_rate=eff_rate,
            output_dir=utils.get_work_dir(),
            scene_id=scene_id,
            subscene_id=subscene_id,
            agent_name=agent_name,
        )

    if not res or not res.get("audio_path"):
        return _json_ok({"status": "FAILED", "error": "TTS synthesis returned no audio."})

    return _json_ok(
        {
            "status": "SUCCESS",
            "audio_path": res["audio_path"],
            "duration_seconds": round(float(res.get("duration_seconds", 0.0)), 3),
            "language": eff_lang,
            "voice": res.get("voice"),
            "model_id": res.get("model_id"),
        }
    )


def slice_user_audio(
    tool_context: Context,
    master_audio_path: str,
    start_sec: float,
    end_sec: float,
    scene_number: Optional[int] = None,
    subscene_number: Optional[int] = None,
) -> str:
    """Slice a locked user-provided audio segment cleanly without altering the master audio."""
    agent_name = _resolve_agent_name(tool_context, "SceneProducerAgent")
    with attribution_scope(
        scene_id=_scene_tag(scene_number),
        subscene_id=_subscene_tag(scene_number, subscene_number),
        agent_name=agent_name,
    ):
        seg_path = slice_user_audio_segment(
            master_audio_path=master_audio_path,
            start_sec=start_sec,
            end_sec=end_sec,
            output_dir=utils.get_work_dir(),
        )
    dur = utils.get_audio_duration(seg_path)
    return _json_ok(
        {
            "status": "SUCCESS",
            "audio_path": seg_path,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "duration_seconds": round(float(dur), 3),
        }
    )


def transcribe_audio_track(
    tool_context: Context,
    audio_path: str,
    language: str = "",
    custom_vocabulary_json: str = "[]",
    save_files: bool = True,
) -> str:
    """Run single-pass ``gemini-transcribe-1`` producing word-timestamped transcript.json + SRT."""
    state = _safe_state(tool_context)
    agent_name = _resolve_agent_name(tool_context, "DirectorAgent")
    eff_lang = _resolve_language(tool_context, language)
    vocab = [str(v) for v in _parse_json_list(custom_vocabulary_json) if v]
    run_ctx = get_current_run_context()
    out_dir = str(run_ctx.output_dir) if run_ctx is not None else utils.get_output_dir()
    run_id = run_ctx.run_id if run_ctx is not None else str(state.get("run_id") or "run")

    with attribution_scope(agent_name=agent_name):
        res = transcribe_audio_tool_fn(
            audio_path=audio_path,
            language=eff_lang,
            custom_vocabulary=vocab or None,
            output_dir=out_dir if save_files else None,
            run_id=run_id,
            agent_name=agent_name,
        )

    if res.get("transcript_path"):
        state["transcript_path"] = res["transcript_path"]
    if res.get("srt_path"):
        state["srt_path"] = res["srt_path"]
    return _json_ok(
        {
            "status": "SUCCESS",
            "language": res.get("language", eff_lang),
            "transcript_path": res.get("transcript_path"),
            "srt_path": res.get("srt_path"),
            "duration_seconds": res.get("duration_seconds", 0.0),
            "word_count": res.get("word_count", 0),
            "segment_count": res.get("segment_count", 0),
        }
    )


def generate_and_mix_bgm(
    tool_context: Context,
    video_path: str,
    prompt: str,
    mood: str = "",
    output_path: str = "",
    ducking_db: Optional[float] = None,
    library_dir: str = "",
    library_mode: str = "",
    force_enable: bool = False,
) -> str:
    """Reuse a matching BGM library track ($0) or generate Lyria BGM and duck underneath narration."""
    cfg = _resolve_cfg()
    agent_name = _resolve_agent_name(tool_context, "DirectorAgent")
    if not cfg.bgm.enabled and not force_enable:
        return _json_ok(
            {
                "status": "SKIPPED",
                "source": "disabled",
                "video_path": video_path,
                "reason": "BGM disabled in config.",
            }
        )

    mood_prefix = f"{mood.strip()}: " if mood and mood.strip() else ""
    combined_prompt = f"{mood_prefix}{(prompt or '').strip()}".strip()
    eff_lib_dir = library_dir.strip() or str(getattr(cfg.bgm, "music_library_dir", "assets/bgm_library"))
    eff_lib_mode = library_mode.strip() or str(getattr(cfg.bgm, "library_mode", "reuse_or_generate"))

    with attribution_scope(agent_name=agent_name):
        selection = select_or_generate_bgm(
            mood_prompt=combined_prompt,
            output_dir=utils.get_work_dir(),
            library_dir=eff_lib_dir,
            library_mode=eff_lib_mode,
            force_enable=force_enable,
            agent_name=agent_name,
        )
        if not selection.audio_path:
            return _json_ok(
                {
                    "status": "SKIPPED",
                    "source": selection.source,
                    "video_path": video_path,
                    "reason": selection.reasoning or "BGM track not selected or generated.",
                }
            )

        eff_duck = ducking_db if ducking_db is not None else cfg.bgm.duck_volume_db
        mixed = mix_bgm_with_narration(
            video_path=video_path,
            bgm_path=selection.audio_path,
            output_path=output_path.strip() or None,
            ducking_db=eff_duck,
        )

    return _json_ok(
        {
            "status": "SUCCESS" if mixed else "FAILED",
            "source": selection.source,
            "track_id": selection.track_id,
            "reasoning": selection.reasoning,
            "bgm_path": selection.audio_path,
            "video_path": mixed or video_path,
        }
    )


def compose_procedural_music(
    tool_context: Context,
    duration_sec: float,
    chapter_moods_json: str = "[]",
    title: str = "",
    output_path: str = "",
    save_to_library: bool = True,
) -> str:
    """Compose & render a chapter-reactive ``$0.00`` procedural studio WAV soundtrack."""
    from agents.music_composer import compose_procedural_soundtrack_for_plan  # pylint: disable=import-outside-toplevel

    state = _safe_state(tool_context)
    cfg = _resolve_cfg()
    agent_name = _resolve_agent_name(tool_context, "MusicComposerAgent")
    raw_moods = [str(m) for m in _parse_json_list(chapter_moods_json) if m]
    if raw_moods:
        scenes_for_music = [
            {"part_number": idx + 1, "music_mood": mood} for idx, mood in enumerate(raw_moods)
        ]
    else:
        scenes_for_music = list(
            state.get("storyboard_script")
            or (state.get("production_plan") or {}).get("scenes")
            or []
        )
    eff_title = title.strip() or str(state.get("story_topic") or "documentary")

    with attribution_scope(agent_name=agent_name):
        res = compose_procedural_soundtrack_for_plan(
            scenes=scenes_for_music,
            duration_sec=float(duration_sec),
            output_path=output_path.strip() or None,
            title=eff_title,
            save_to_library=save_to_library,
            use_llm=False,
            config=cfg,
        )
    if res.audio_path:
        state["procedural_music_path"] = res.audio_path
    return res.model_dump_json()


def apply_studio_sound_design(
    tool_context: Context,
    video_path: str,
    draw_windows_json: str = "[]",
    transition_times_json: str = "[]",
    callout_times_json: str = "[]",
    chapter_times_json: str = "[]",
    enable_ambient_bed: Optional[bool] = None,
    music_bed_path: str = "",
    music_bed_volume_db: Optional[float] = None,
    output_path: str = "",
) -> str:
    """Mix $0.00 procedural studio sound design (marker, whoosh, callout pop, swell, music/ambient bed)."""
    cfg = _resolve_cfg()
    agent_name = _resolve_agent_name(tool_context, "SceneProducerAgent")
    if not bool(getattr(cfg.audio, "enable_sfx_library", True)):
        return _json_ok({"status": "SKIPPED", "video_path": video_path, "reason": "SFX library disabled."})

    raw_windows = _parse_json_list(draw_windows_json)
    draw_windows = [
        (float(w[0]), float(w[1])) for w in raw_windows if isinstance(w, (list, tuple)) and len(w) >= 2
    ]
    transition_times = [float(x) for x in _parse_json_list(transition_times_json)]
    callout_times = [float(x) for x in _parse_json_list(callout_times_json)]
    chapter_times = [float(x) for x in _parse_json_list(chapter_times_json)]

    with attribution_scope(agent_name=agent_name):
        mixed = _mix_studio_sound_design_impl(
            video_path=video_path,
            draw_windows=draw_windows or None,
            transition_times=transition_times or None,
            callout_times=callout_times or None,
            chapter_times=chapter_times or None,
            enable_ambient_bed=enable_ambient_bed,
            music_bed_path=music_bed_path.strip() or None,
            music_bed_volume_db=music_bed_volume_db,
            output_path=output_path.strip() or None,
            library_dir=getattr(cfg.audio, "sfx_library_dir", None),
            config=cfg,
        )

    return _json_ok(
        {
            "status": "SUCCESS" if mixed else "FAILED",
            "video_path": mixed or video_path,
            "draw_windows_count": len(draw_windows),
            "transition_times_count": len(transition_times),
            "callout_times_count": len(callout_times),
            "chapter_times_count": len(chapter_times),
        }
    )


def refine_or_expand_narration(
    tool_context: Context,
    original_narration: str,
    video_duration: float = 0.0,
    language: str = "",
    mode: str = "refine",
    prev_beat: str = "",
    next_beat: str = "",
    target_add_seconds: float = 3.0,
    scene_context: str = "",
    image_path: str = "",
    scene_number: Optional[int] = None,
    subscene_number: Optional[int] = None,
) -> str:
    """Refine or expand narration ONLY when ``script_editable=True`` and ``audio_locked=False``."""
    state = _safe_state(tool_context)
    agent_name = _resolve_agent_name(tool_context, "AVSyncAgent")
    script_editable = bool(state.get("script_editable", not state.get("verbatim_mode", False)))
    audio_locked = bool(state.get("audio_locked", False))

    if not script_editable or audio_locked:
        return _json_ok(
            {
                "status": "LOCKED",
                "narration": original_narration,
                "modified": False,
                "reason": "script_editable=False or audio_locked=True",
            }
        )

    eff_lang = _resolve_language(tool_context, language)
    scene_id = _scene_tag(scene_number)
    subscene_id = _subscene_tag(scene_number, subscene_number)

    with attribution_scope(scene_id=scene_id, subscene_id=subscene_id, agent_name=agent_name):
        if mode.strip().lower() == "filler":
            updated = generate_filler_narration(
                current_beat=original_narration,
                prev_beat=prev_beat,
                next_beat=next_beat,
                target_add_seconds=target_add_seconds,
                language=eff_lang,
                script_editable=True,
                scene_context=scene_context or None,
                scene_id=scene_id,
                subscene_id=subscene_id,
                agent_name=agent_name,
            )
        else:
            updated = refine_narration_tool_fn(
                original_narration=original_narration,
                image_path=image_path.strip() or None,
                video_duration=video_duration if video_duration > 0 else None,
                language=eff_lang,
                scene_context=scene_context or None,
                script_editable=True,
                scene_id=scene_id,
                subscene_id=subscene_id,
                agent_name=agent_name,
            )

    return _json_ok(
        {
            "status": "SUCCESS",
            "narration": updated,
            "modified": updated.strip() != original_narration.strip(),
            "language": eff_lang,
        }
    )


def merge_av_clip(
    tool_context: Context,
    video_path: str,
    audio_path: str,
    output_path: str = "",
    scene_number: Optional[int] = None,
    subscene_number: Optional[int] = None,
) -> str:
    """Merge visual clip and narration audio cleanly using ``tpad`` hold or ``apad`` silence."""
    agent_name = _resolve_agent_name(tool_context, "AVSyncAgent")
    with attribution_scope(
        scene_id=_scene_tag(scene_number),
        subscene_id=_subscene_tag(scene_number, subscene_number),
        agent_name=agent_name,
    ):
        merged = merge_audio_video_tool_fn(
            video_path=video_path,
            audio_path=audio_path,
            output_path=output_path.strip() or None,
            output_dir=utils.get_work_dir(),
        )
    if not merged or not os.path.exists(merged):
        return _json_ok({"status": "FAILED", "error": "AV clip merge failed."})
    dur = utils.get_video_duration(merged)
    return _json_ok(
        {
            "status": "SUCCESS",
            "video_path": merged,
            "duration_seconds": round(float(dur), 3),
        }
    )


def concat_videos(
    tool_context: Context,
    video_paths_json: str,
    output_filename: str = "master_clean.mp4",
    output_dir: str = "",
    transition: str = "",
    transition_sec: Optional[float] = None,
    breath_sec: Optional[float] = None,
) -> str:
    """Concatenate normalized 16:9 video clips into a single clean master or part video."""
    agent_name = _resolve_agent_name(tool_context, "ExecutiveProducerAgent")
    cfg = _resolve_cfg()
    paths = [str(p) for p in _parse_json_list(video_paths_json) if p and os.path.exists(str(p))]
    if not paths:
        return _json_ok({"status": "FAILED", "error": "No valid video paths provided for concatenation."})

    target_dir = output_dir.strip() or utils.get_output_dir()
    eff_transition = transition.strip() or str(getattr(cfg.execution, "scene_transition", "fadewhite") or "none")
    eff_trans_sec = (
        float(transition_sec)
        if transition_sec is not None
        else float(getattr(cfg.execution, "scene_transition_sec", 0.45))
    )
    default_breath = (
        float(getattr(cfg.execution, "scene_breath_sec", 0.65))
        if "master" in output_filename.lower()
        else float(getattr(cfg.execution, "subscene_breath_sec", 0.35))
    )
    eff_breath_sec = float(breath_sec) if breath_sec is not None else default_breath
    with attribution_scope(agent_name=agent_name):
        out_path = concatenate_scene_videos_tool_fn(
            scene_video_paths=paths,
            output_filename=output_filename,
            output_dir=target_dir,
            width=cfg.execution.output_width,
            height=cfg.execution.output_height,
            fps=cfg.execution.fps,
            transition=eff_transition,
            transition_sec=eff_trans_sec,
            breath_sec=eff_breath_sec,
        )

    if not out_path or not os.path.exists(out_path):
        return _json_ok({"status": "FAILED", "error": f"Concatenation failed for {output_filename}."})
    dur = utils.get_video_duration(out_path)
    return _json_ok(
        {
            "status": "SUCCESS",
            "video_path": out_path,
            "duration_seconds": round(float(dur), 3),
            "clips_count": len(paths),
        }
    )


def burn_subtitles(
    tool_context: Context,
    video_path: str,
    srt_path: str,
    language: str = "",
    output_path: str = "",
    transcript_path: str = "",
    accent_hex: str = "",
    word_pop: Optional[bool] = None,
) -> str:
    """Burn UTF-8 Unicode / dynamic word-pop subtitles onto a clean video."""
    from core.manifest import load_transcript

    state = _safe_state(tool_context)
    cfg = _resolve_cfg()
    agent_name = _resolve_agent_name(tool_context, "DirectorAgent")
    eff_lang = _resolve_language(tool_context, language)
    eff_tx = transcript_path.strip() or str(state.get("transcript_path") or "")
    tx_doc = load_transcript(eff_tx) if eff_tx and os.path.isfile(eff_tx) else None
    cb_state = state.get("color_bible") if isinstance(state.get("color_bible"), dict) else {}
    eff_accent = accent_hex.strip() or str(cb_state.get("primary_hex") or "#E68A00")
    eff_word_pop = (
        bool(word_pop)
        if word_pop is not None
        else bool(getattr(cfg.subtitles, "word_pop_enabled", True))
    )
    with attribution_scope(agent_name=agent_name):
        out_path = _burn_subtitles_impl(
            video_path=video_path,
            srt_path=srt_path,
            output_path=output_path.strip() or None,
            language=eff_lang,
            transcript_doc=tx_doc,
            accent_hex=eff_accent,
            word_pop=eff_word_pop,
            words_per_chunk=int(getattr(cfg.subtitles, "words_per_chunk", 4)),
        )
    if not out_path or not os.path.exists(out_path):
        return _json_ok({"status": "FAILED", "error": "Subtitle burning failed."})
    return _json_ok(
        {
            "status": "SUCCESS",
            "video_path": out_path,
            "srt_path": srt_path,
            "language": eff_lang,
        }
    )


# ---------------------------------------------------------------------------
# 5. Checkpointing & Upfront Cost Estimation Tools
# ---------------------------------------------------------------------------


def save_manifest_checkpoint(
    tool_context: Context,
    status: str = "",
    completed_scene_json: str = "",
    error_message: str = "",
) -> str:
    """Atomically save or update the resumable ``manifest.json`` checkpoint on disk."""
    state = _safe_state(tool_context)
    run_ctx = get_current_run_context()
    out_dir = Path(run_ctx.output_dir) if run_ctx is not None else Path(
        str(state.get("output_dir") or utils.get_output_dir())
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    cfg = _resolve_cfg()

    if manifest_path.is_file():
        manifest = load_manifest(manifest_path)
    else:
        run_id = run_ctx.run_id if run_ctx is not None else str(state.get("run_id") or "run")
        manifest = RunManifest(
            run_id=run_id,
            title=str(state.get("story_topic") or "Storyboard AI"),
            source_language=cfg.language.default_language,
            target_language=_resolve_language(tool_context),
            audio_locked=bool(state.get("audio_locked", False)),
            script_editable=bool(state.get("script_editable", True)),
            models_used={
                "director": cfg.models.director,
                "subagent": cfg.models.subagent,
                "image_gen": cfg.models.image_gen,
                "tts": cfg.models.tts,
                "transcribe": cfg.models.transcribe,
                "video_gen": cfg.models.video_gen,
                "bgm": cfg.models.bgm,
            },
            config_snapshot=cfg.safe_dump(),
        )

    if status:
        manifest.status = status  # type: ignore[assignment]
    if error_message:
        manifest.error_message = error_message

    scene_data = _parse_json_dict(completed_scene_json)
    if scene_data and scene_data.get("scene_id"):
        entry = SceneManifestEntry.model_validate(scene_data)
        updated_scenes = [s for s in manifest.scenes if s.scene_id != entry.scene_id]
        updated_scenes.append(entry)
        updated_scenes.sort(key=lambda s: s.scene_number)
        manifest.scenes = updated_scenes
        manifest.total_scenes = max(manifest.total_scenes, len(updated_scenes))
        manifest.total_subscenes = sum(len(s.subscenes) for s in updated_scenes)

    manifest.artifacts.manifest_path = str(manifest_path)
    saved = save_manifest(manifest, manifest_path)
    state["manifest_path"] = str(saved)
    return _json_ok(
        {
            "status": "SUCCESS",
            "manifest_path": str(saved),
            "run_status": manifest.status,
            "completed_scenes": sum(1 for s in manifest.scenes if s.status == "completed"),
        }
    )


def estimate_plan_cost_dict(
    num_scenes: int,
    subscenes_per_scene: Optional[int] = None,
    *,
    config: Optional[StoryboardConfig] = None,
    enable_video_gen: Optional[bool] = None,
    video_clip_count: int = 0,
    enable_bgm: Optional[bool] = None,
    enable_sam: Optional[bool] = None,
    estimated_duration_minutes: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute an offline upfront itemized USD estimate from ``PricingRegistry`` ($0.00 live spend)."""
    cfg = config or _resolve_cfg()
    run_ctx = get_current_run_context()
    pricing = (
        run_ctx.pricing_registry
        if run_ctx is not None
        else PricingRegistry(pricing_config=cfg.pricing, auto_fetch_online=False)
    )

    n_scenes = max(1, int(num_scenes))
    eff_subs = (
        int(subscenes_per_scene)
        if subscenes_per_scene is not None and subscenes_per_scene > 0
        else int(cfg.image_gen.panels_per_scene)
    )
    n_subscenes = n_scenes * max(1, eff_subs)
    est_minutes = (
        float(estimated_duration_minutes)
        if estimated_duration_minutes is not None and estimated_duration_minutes > 0
        else round((n_subscenes * 11.0) / 60.0, 2)
    )
    est_seconds = est_minutes * 60.0

    use_batch_llm = cfg.should_use_batch(cfg.models.subagent)
    use_batch_img = cfg.should_use_batch(cfg.models.image_gen)
    use_video = cfg.video_gen.enabled if enable_video_gen is None else bool(enable_video_gen)
    use_bgm = cfg.bgm.enabled if enable_bgm is None else bool(enable_bgm)
    use_sam = cfg.sam.enabled if enable_sam is None else bool(enable_sam)

    director_cost, _ = pricing.calculate_llm_cost(
        model_id=cfg.models.director,
        prompt_tokens=2500 + n_scenes * 350,
        output_tokens=1400 + n_scenes * 500,
        thoughts_tokens=2400,
        batch=False,
    )
    subagent_cost, _ = pricing.calculate_llm_cost(
        model_id=cfg.models.subagent,
        prompt_tokens=n_scenes * 3500 + n_subscenes * 600,
        output_tokens=n_scenes * 900 + n_subscenes * 220,
        thoughts_tokens=n_scenes * 700,
        batch=use_batch_llm,
    )
    img_cost, _ = pricing.calculate_image_cost(
        model_id=cfg.models.image_gen,
        count=n_scenes,
        resolution=cfg.image_gen.resolution,
        prompt_tokens=n_scenes * 600,
        thoughts_tokens=n_scenes * 120,
        batch=use_batch_img,
    )
    tts_cost, _ = pricing.calculate_tts_cost(
        model_id=cfg.models.tts,
        audio_seconds=est_seconds,
        input_text_tokens=n_subscenes * 45,
    )
    transcribe_cost, _ = pricing.calculate_transcribe_cost(
        model_id=cfg.models.transcribe,
        audio_seconds=est_seconds,
    )

    eff_video_clips = video_clip_count if video_clip_count > 0 else (n_scenes if use_video else 0)
    video_cost = 0.0
    if use_video and eff_video_clips > 0:
        video_cost, _ = pricing.calculate_video_cost(
            model_id=cfg.models.video_gen,
            duration_seconds=eff_video_clips * cfg.video_gen.duration_seconds,
            resolution=cfg.video_gen.resolution,
        )

    bgm_cost = 0.0
    if use_bgm:
        bgm_cost, _ = pricing.calculate_bgm_cost(model_id=cfg.models.bgm, tracks=1)

    sam_cost = 0.0
    if use_sam:
        # 3-5 coarse groups -> ~1.5s L4 GPU per panel
        sam_cost, _ = pricing.calculate_sam3_gpu_cost(gpu_seconds=n_subscenes * 1.5)

    breakdown = {
        "director_llm_usd": round(director_cost, 5),
        "subagent_llm_usd": round(subagent_cost, 5),
        "storyboard_grids_usd": round(img_cost, 5),
        "tts_narration_usd": round(tts_cost, 5),
        "transcription_usd": round(transcribe_cost, 5),
        "motion_video_usd": round(video_cost, 5),
        "bgm_usd": round(bgm_cost, 5),
        "sam3_gpu_usd": round(sam_cost, 5),
    }
    total_usd = round(sum(breakdown.values()), 5)
    return {
        "status": "SUCCESS",
        "num_scenes": n_scenes,
        "total_subscenes": n_subscenes,
        "estimated_duration_minutes": round(est_minutes, 2),
        "estimated_total_usd": total_usd,
        "estimated_usd_per_minute": round(total_usd / est_minutes, 4) if est_minutes > 0 else 0.0,
        "pricing_source": pricing.source,
        "breakdown_usd": breakdown,
    }


def estimate_plan_cost(
    tool_context: Context,
    num_scenes: int,
    subscenes_per_scene: Optional[int] = None,
    enable_video_gen: Optional[bool] = None,
    video_clip_count: int = 0,
    enable_bgm: Optional[bool] = None,
    enable_sam: Optional[bool] = None,
    estimated_duration_minutes: Optional[float] = None,
) -> str:
    """Compute and store an upfront itemized USD estimate before HITL approval."""
    state = _safe_state(tool_context)
    estimate = estimate_plan_cost_dict(
        num_scenes=num_scenes,
        subscenes_per_scene=subscenes_per_scene,
        enable_video_gen=enable_video_gen,
        video_clip_count=video_clip_count,
        enable_bgm=enable_bgm,
        enable_sam=enable_sam,
        estimated_duration_minutes=estimated_duration_minutes,
    )
    state["estimated_cost_report"] = estimate
    return _json_ok(estimate)


def get_shared_adk_tools() -> Dict[str, Any]:
    """Return mapping of all canonical shared ADK tool functions."""
    return {
        "ingest_inputs": ingest_inputs,
        "inspect_local_asset": inspect_local_asset,
        "google_search_grounding": google_search_grounding,
        "fetch_url_context": fetch_url_context,
        "select_scene_references": select_scene_references,
        "generate_storyboard_grid": generate_storyboard_grid,
        "slice_grid_panels": slice_grid_panels,
        "evaluate_grid_quality": evaluate_grid_quality,
        "apply_vector_text_overlay": apply_vector_text_overlay,
        "render_and_composite_svg_overlay": render_and_composite_svg_overlay,
        "segment_panel_sam3": segment_panel_sam3,
        "animate_whiteboard_drawing": animate_whiteboard_drawing,
        "animate_panel_liveliness": animate_panel_liveliness,
        "generate_motion_video_once": generate_motion_video_once,
        "synthesize_tts_audio": synthesize_tts_audio,
        "slice_user_audio": slice_user_audio,
        "transcribe_audio_track": transcribe_audio_track,
        "generate_and_mix_bgm": generate_and_mix_bgm,
        "compose_procedural_music": compose_procedural_music,
        "apply_studio_sound_design": apply_studio_sound_design,
        "generate_intro_outro_bumpers": generate_intro_outro_bumpers,
        "refine_or_expand_narration": refine_or_expand_narration,
        "merge_av_clip": merge_av_clip,
        "concat_videos": concat_videos,
        "burn_subtitles": burn_subtitles,
        "save_manifest_checkpoint": save_manifest_checkpoint,
        "estimate_plan_cost": estimate_plan_cost,
    }


__all__ = [
    "animate_panel_liveliness",
    "animate_whiteboard_drawing",
    "apply_studio_sound_design",
    "apply_vector_text_overlay",
    "burn_subtitles",
    "compose_procedural_music",
    "concat_videos",
    "estimate_plan_cost",
    "estimate_plan_cost_dict",
    "evaluate_grid_quality",
    "fetch_url_context",
    "generate_and_mix_bgm",
    "generate_intro_outro_bumpers",
    "generate_motion_video_once",
    "generate_storyboard_grid",
    "get_shared_adk_tools",
    "google_search_grounding",
    "ingest_inputs",
    "inspect_local_asset",
    "merge_av_clip",
    "normalize_scene_plan_for_grid",
    "refine_or_expand_narration",
    "render_and_composite_svg_overlay",
    "save_manifest_checkpoint",
    "segment_panel_sam3",
    "select_scene_references",
    "slice_grid_panels",
    "slice_user_audio",
    "synthesize_tts_audio",
    "transcribe_audio_track",
]
