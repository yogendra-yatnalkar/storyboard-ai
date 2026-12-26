"""Backward-compatible thin re-export shim delegating to ``tools.adk_tools``.

All canonical shared ADK 2.11 tool implementations live in
``storyboard-agent/tools/adk_tools.py`` so zero tool logic is duplicated.
"""

from __future__ import annotations

import json
import os
from typing import Optional

from google.adk import Context

from tools.adk_tools import (
    animate_whiteboard_drawing,
    apply_vector_text_overlay,
    burn_subtitles,
    concat_videos,
    estimate_plan_cost,
    evaluate_grid_quality,
    fetch_url_context,
    generate_and_mix_bgm,
    generate_motion_video_once,
    generate_storyboard_grid,
    get_shared_adk_tools,
    google_search_grounding,
    ingest_inputs,
    inspect_local_asset,
    merge_av_clip,
    refine_or_expand_narration,
    save_manifest_checkpoint,
    segment_panel_sam3,
    select_scene_references,
    slice_grid_panels,
    slice_user_audio,
    synthesize_tts_audio,
    transcribe_audio_track,
)
from tools.local_assets_tool import (
    extract_folder_paths_from_text,
    load_local_asset_fn,
    load_local_asset_tool,
    scan_local_assets_fn,
    scan_local_assets_tool,
)
from tools.reference_evaluator import evaluate_reference_image, search_and_download_reference

# Legacy aliases pointing directly to tools.adk_tools
google_search_grounding_tool = google_search_grounding
fetch_url_context_tool = fetch_url_context


def concatenate_master_movie_tool(tool_context: Context, part_video_paths_json: str = "") -> str:
    """Backward-compatible wrapper delegating master concatenation to ``tools.adk_tools.concat_videos``."""
    raw = part_video_paths_json
    if not raw or not raw.strip():
        raw = json.dumps(tool_context.state.get("completed_part_videos", []))
    res_str = concat_videos(tool_context, video_paths_json=raw, output_filename="master_clean.mp4")
    info = json.loads(res_str)
    if info.get("status") == "SUCCESS":
        out = info["video_path"]
        tool_context.state["final_movie_path"] = out
        tool_context.state["master_movie_path"] = out
        tool_context.state["final_movie_duration"] = info.get("duration_seconds", 0.0)
        return json.dumps(
            {
                "status": "SUCCESS",
                "movie_path": out,
                "duration_seconds": info.get("duration_seconds", 0.0),
                "parts_count": info.get("clips_count", 0),
            }
        )
    return res_str


def search_and_download_reference_tool(
    tool_context: Context,
    query: str,
    max_results: int = 5,
    part_num: int = 1,
) -> str:
    """Backward-compatible wrapper delegating reference search to ``tools.reference_evaluator``."""
    del tool_context, part_num
    path = search_and_download_reference(query=query, max_results=max_results)
    if path and os.path.exists(path):
        return json.dumps(
            {"status": "SUCCESS", "query": query, "image_path": path, "filename": os.path.basename(path)}
        )
    return json.dumps({"status": "NOT_FOUND", "query": query, "image_path": None})


def evaluate_reference_image_tool(
    tool_context: Context,
    image_path: str,
    query: str,
    scene_context: str = "",
) -> str:
    """Backward-compatible wrapper delegating Vision ref evaluation to ``tools.reference_evaluator``."""
    del tool_context
    return json.dumps(evaluate_reference_image(image_path=image_path, query=query, scene_context=scene_context))


def search_part_references_tool(tool_context: Context, entity_names_json: str, part_num: int = 1) -> str:
    """Backward-compatible wrapper delegating to ``tools.adk_tools.select_scene_references``."""
    return select_scene_references(
        tool_context=tool_context,
        scene_number=part_num,
        search_queries_json=entity_names_json,
    )


def generate_part_grid_tool(
    tool_context: Context,
    part_num: int,
    panels_json: str,
    reference_paths_json: Optional[str] = None,
    story_theme: str = "",
    visual_style_prompt: str = "",
    visual_cues: str = "",
) -> str:
    """Backward-compatible wrapper delegating to ``tools.adk_tools.generate_storyboard_grid``."""
    del story_theme, visual_cues
    return generate_storyboard_grid(
        tool_context=tool_context,
        scene_number=part_num,
        scene_plan_json=panels_json,
        reference_paths_json=reference_paths_json or "[]",
        style_override=visual_style_prompt,
    )


def slice_part_grid_tool(tool_context: Context, part_num: int, grid_image_path: Optional[str] = None) -> str:
    """Backward-compatible wrapper delegating to ``tools.adk_tools.slice_grid_panels``."""
    return slice_grid_panels(
        tool_context=tool_context,
        scene_number=part_num,
        grid_image_path=grid_image_path or "",
    )


def concatenate_part_subscenes_tool(tool_context: Context, part_num: int, subscene_video_paths_json: str) -> str:
    """Backward-compatible wrapper delegating to ``tools.adk_tools.concat_videos``."""
    res_str = concat_videos(
        tool_context=tool_context,
        video_paths_json=subscene_video_paths_json,
        output_filename=f"part_{part_num}_clean.mp4",
    )
    info = json.loads(res_str)
    if info.get("status") == "SUCCESS":
        tool_context.state[f"part_{part_num}_master_video"] = info["video_path"]
        return json.dumps(
            {
                "status": "SUCCESS",
                "part_number": part_num,
                "part_master_path": info["video_path"],
                "duration_seconds": info.get("duration_seconds", 0.0),
            }
        )
    return res_str


__all__ = [
    "animate_whiteboard_drawing",
    "apply_vector_text_overlay",
    "burn_subtitles",
    "concat_videos",
    "concatenate_master_movie_tool",
    "concatenate_part_subscenes_tool",
    "estimate_plan_cost",
    "evaluate_grid_quality",
    "evaluate_reference_image_tool",
    "extract_folder_paths_from_text",
    "fetch_url_context",
    "fetch_url_context_tool",
    "generate_and_mix_bgm",
    "generate_motion_video_once",
    "generate_part_grid_tool",
    "generate_storyboard_grid",
    "get_shared_adk_tools",
    "google_search_grounding",
    "google_search_grounding_tool",
    "ingest_inputs",
    "inspect_local_asset",
    "load_local_asset_fn",
    "load_local_asset_tool",
    "merge_av_clip",
    "refine_or_expand_narration",
    "save_manifest_checkpoint",
    "scan_local_assets_fn",
    "scan_local_assets_tool",
    "search_and_download_reference_tool",
    "search_part_references_tool",
    "segment_panel_sam3",
    "select_scene_references",
    "slice_grid_panels",
    "slice_part_grid_tool",
    "slice_user_audio",
    "synthesize_tts_audio",
    "transcribe_audio_track",
]
