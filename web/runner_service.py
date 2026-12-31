"""
Storyboard AI - Web Runner Service.
Orchestrates Google ADK Director & Translation Workflow execution, manages multi-turn HITL
review & revision loops, monitors per-run directories for intermediate outputs without
mutating global state, loads historical runs read-only with strict path-traversal guards,
exposes live/final itemized cost reports, and streams live updates via Server-Sent Events (SSE).
"""
import asyncio
import contextlib
import datetime
import inspect
import json
import os
import re
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# Ensure storyboard-agent root is on path before importing agent modules
AGENT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "storyboard-agent"))
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_BASE_DIR = os.path.join(PROJECT_ROOT, "output")

if AGENT_ROOT not in sys.path:
    sys.path.insert(0, AGENT_ROOT)

# pylint: disable=wrong-import-position
from google.adk import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agents.director_agent import create_director_agent
from cost_tracker import tracker
from tools import utils
from web import agy_bridge
import config
# pylint: enable=wrong-import-position


# ---------------------------------------------------------------------------
# Security & Pure Filesystem Helpers
# ---------------------------------------------------------------------------

VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
DOCUMENT_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
ALLOWED_UPLOAD_EXTENSIONS = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS | IMAGE_EXTENSIONS | DOCUMENT_EXTENSIONS
VALID_GRID_LAYOUTS = ("2x2", "3x2", "3x3")
VALID_HARNESSES = ("adk", "agy")
VALID_VIDEO_SCOPES = (
    "agent_selective",
    "all_panels",
    "climax",
    "last_panel",
    "random_50",
    "none",
)
VALID_VIDEO_RESOLUTIONS = ("360p", "720p")
GRID_LAYOUT_DIMS = {
    "2x2": (2, 2, 4),
    "3x2": (2, 3, 6),
    "3x3": (3, 3, 9),
}
FORBIDDEN_SCAN_PREFIXES = (
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/root",
    "c:\\windows",
    "c:/windows",
    "c:\\program files",
    "c:/program files",
)


class PathTraversalError(ValueError):
    """Raised when a caller supplies a path attempting traversal or escaping allowed directories."""


def resolve_safe_output_path(folder_name: str, base_dir: str = OUTPUT_BASE_DIR) -> str:
    """
    Strictly validates that `folder_name` is a single safe directory name strictly inside `base_dir`.
    Rejects empty strings, null bytes, '..', '.', slashes, drive letters, hidden/internal dirs,
    absolute paths, or symlink escapes outside `base_dir`.
    """
    if not folder_name or not isinstance(folder_name, str):
        raise PathTraversalError("Folder name cannot be empty.")

    raw = folder_name.strip()
    if not raw or "\x00" in raw:
        raise PathTraversalError("Invalid folder name.")

    if raw in (".", "..") or raw.startswith(".") or "/" in raw or "\\" in raw or ":" in raw:
        raise PathTraversalError(f"Unsafe folder name rejected: '{folder_name}'")

    if os.path.isabs(raw) or Path(raw).is_absolute():
        raise PathTraversalError(f"Absolute path rejected: '{folder_name}'")

    if raw == "_uploads":
        raise PathTraversalError("Access to internal uploads directory is forbidden.")

    base = Path(base_dir).resolve()
    target = (base / raw).resolve()

    if target == base:
        raise PathTraversalError("Target cannot resolve to the output root directory.")

    try:
        is_inside = target.is_relative_to(base)
    except AttributeError:
        is_inside = os.path.commonpath([str(base), str(target)]) == str(base)

    if not is_inside or target.parent != base:
        raise PathTraversalError(f"Path escapes allowed output directory: '{folder_name}'")

    return str(target)


def resolve_safe_video_path(video_path: str, base_dir: str = OUTPUT_BASE_DIR) -> str:
    """
    Validates a user-supplied video path or `/output/...` URL for translation.
    Rejects null bytes, `..` traversal components, non-video extensions, and escapes from OUTPUT_DIR.
    """
    if not video_path or not isinstance(video_path, str):
        raise PathTraversalError("Video path cannot be empty.")

    raw = video_path.strip()
    if not raw or "\x00" in raw:
        raise PathTraversalError("Invalid video path.")

    normalized_slashes = raw.replace("\\", "/")
    raw_segments = [seg for seg in normalized_slashes.split("/") if seg]
    if any(seg == ".." for seg in raw_segments):
        raise PathTraversalError(f"Path traversal not allowed in video_path: '{video_path}'")

    base = Path(base_dir).resolve()

    if normalized_slashes.startswith("/output/"):
        rel = normalized_slashes[len("/output/"):].lstrip("/")
        if not rel or ":" in rel:
            raise PathTraversalError(f"Invalid /output/ video path: '{video_path}'")
        target = (base / rel).resolve()
        try:
            is_inside = target.is_relative_to(base)
        except AttributeError:
            is_inside = os.path.commonpath([str(base), str(target)]) == str(base)
        if not is_inside or target == base:
            raise PathTraversalError(f"Video path escapes output directory: '{video_path}'")
    elif not os.path.isabs(raw) and not Path(raw).is_absolute():
        if ":" in raw:
            raise PathTraversalError(f"Invalid relative video path: '{video_path}'")
        target = (base / raw).resolve()
        try:
            is_inside = target.is_relative_to(base)
        except AttributeError:
            is_inside = os.path.commonpath([str(base), str(target)]) == str(base)
        if not is_inside or target == base:
            raise PathTraversalError(f"Relative video path escapes output directory: '{video_path}'")
    else:
        target = Path(raw).resolve()
        try:
            is_inside = target.is_relative_to(base)
        except AttributeError:
            is_inside = os.path.commonpath([str(base), str(target)]) == str(base)
        if not is_inside or target == base:
            raise PathTraversalError(f"Absolute video path escapes output directory: '{video_path}'")

    if target.suffix.lower() not in VIDEO_EXTENSIONS:
        raise PathTraversalError(f"Unsupported video file extension: '{target.suffix}'")

    return str(target)


def resolve_safe_input_folder(folder_path: str) -> str:
    """Validates a local asset directory path (rejects null bytes, '..' traversal, and OS system roots)."""
    if not folder_path or not isinstance(folder_path, str):
        raise PathTraversalError("Input folder path cannot be empty.")
    raw = folder_path.strip()
    if not raw or "\x00" in raw:
        raise PathTraversalError("Invalid input folder path.")
    segments = [seg for seg in raw.replace("\\", "/").split("/") if seg]
    if any(seg == ".." for seg in segments):
        raise PathTraversalError(f"Path traversal not allowed in input_folder: '{folder_path}'")

    raw_norm = raw.replace("\\", "/").rstrip("/").lower()
    resolved = Path(raw).resolve()
    if resolved == resolved.parent or raw_norm == "":
        raise PathTraversalError(f"Scanning filesystem root is forbidden: '{folder_path}'")

    norm_lower = str(resolved).replace("\\", "/").rstrip("/").lower()
    for forbidden in FORBIDDEN_SCAN_PREFIXES:
        forb_norm = forbidden.replace("\\", "/").rstrip("/").lower()
        for candidate in (raw_norm, norm_lower):
            if candidate == forb_norm or candidate.startswith(forb_norm + "/"):
                raise PathTraversalError(f"Scanning system directory is forbidden: '{folder_path}'")

    return str(resolved)


def load_sfx_library_manifest(library_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Loads procedural sound design library metadata from `assets/sfx_library/library.json`.
    Checks configured directory, project root `assets/sfx_library`, and `storyboard-agent/assets/sfx_library`.
    """
    candidates: List[Path] = []
    if library_dir:
        lib_p = Path(library_dir)
        candidates.append(lib_p if lib_p.is_absolute() else (Path(PROJECT_ROOT) / lib_p))
        candidates.append(Path(AGENT_ROOT) / lib_p)
    else:
        try:
            cfg = _load_core_config()
            audio_cfg = getattr(cfg, "audio", None)
            cfg_dir = getattr(audio_cfg, "sfx_library_dir", None) if audio_cfg is not None else None
            if cfg_dir:
                cfg_p = Path(str(cfg_dir))
                candidates.append(cfg_p if cfg_p.is_absolute() else (Path(PROJECT_ROOT) / cfg_p))
                candidates.append(Path(AGENT_ROOT) / cfg_p)
        except (AttributeError, TypeError, ValueError):
            pass
        candidates.append(Path(PROJECT_ROOT) / "assets" / "sfx_library")
        candidates.append(Path(AGENT_ROOT) / "assets" / "sfx_library")

    seen: set = set()
    chosen_json: Optional[Path] = None
    for cand_dir in candidates:
        resolved = cand_dir.resolve()
        if str(resolved) in seen:
            continue
        seen.add(str(resolved))
        manifest_file = resolved / "library.json"
        if manifest_file.is_file():
            chosen_json = manifest_file
            break

    if chosen_json is None:
        return {
            "available": False,
            "library_dir": str((Path(PROJECT_ROOT) / "assets" / "sfx_library").resolve()),
            "library_json_path": None,
            "count": 0,
            "assets": [],
        }

    raw = _safe_read_json(str(chosen_json))
    normalized_assets: List[Dict[str, Any]] = []

    if isinstance(raw, dict):
        items_src = raw.get("assets") or raw.get("sounds") or raw.get("entries")
        if isinstance(items_src, list):
            for entry in items_src:
                if isinstance(entry, dict):
                    normalized_assets.append(dict(entry))
        elif isinstance(items_src, dict):
            for key, val in items_src.items():
                if isinstance(val, dict):
                    item = dict(val)
                    item.setdefault("name", key)
                    normalized_assets.append(item)
                else:
                    normalized_assets.append({"name": key, "filename": str(val)})
        else:
            for key, val in raw.items():
                if isinstance(val, dict) and any(
                    field in val for field in ("path", "filename", "file", "duration_sec", "duration")
                ):
                    item = dict(val)
                    item.setdefault("name", key)
                    normalized_assets.append(item)
    elif isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, dict):
                normalized_assets.append(dict(entry))

    return {
        "available": True,
        "library_dir": str(chosen_json.parent),
        "library_json_path": str(chosen_json),
        "count": len(normalized_assets),
        "assets": normalized_assets,
        "raw": raw,
    }


def create_unique_run_dir(topic: str, run_id: str, base_dir: str = OUTPUT_BASE_DIR) -> str:
    """
    Creates a unique, collision-free dated output directory for a single run WITHOUT
    mutating `utils.GLOBAL_OUTPUT_DIR`.
    """
    now = datetime.datetime.now()
    timestamp_str = now.strftime("%Y-%m-%d-%H-%M-%S")
    clean_title = utils.slugify_title(topic or "storyboard")
    uid_suffix = run_id.split("_")[-1] if "_" in run_id else uuid.uuid4().hex[:6]
    dir_name = f"{timestamp_str}-{clean_title}-{uid_suffix}"
    full_path = os.path.abspath(os.path.join(base_dir, dir_name))
    os.makedirs(full_path, exist_ok=True)
    return full_path


def _safe_read_json(path: str) -> Optional[Any]:
    """Reads and parses a JSON file safely, returning None if absent or invalid."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError, TypeError):
        return None


def classify_upload_modality(filename: str) -> str:
    ext = os.path.splitext(filename)[1].lower()
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    if ext in IMAGE_EXTENSIONS:
        return "image"
    if ext in VIDEO_EXTENSIONS:
        return "video"
    if ext in DOCUMENT_EXTENSIONS:
        return "document"
    return "other"


def categorize_output_file(
    fname: str,
    fpath: str,
    size: int,
    folder_slug: str,
    run_id: Optional[str] = None,
    session_state: Optional[dict] = None,
) -> dict:
    """
    Pure, stateless categorizer for output artifacts in a run or historical directory.
    Never mutates global state or creates files/runs.
    """
    ext = os.path.splitext(fname)[1].lower()
    url = f"/output/{folder_slug}/{fname}"

    media_type = "other"
    if ext in IMAGE_EXTENSIONS:
        media_type = "image"
    elif ext in VIDEO_EXTENSIONS:
        media_type = "video"
    elif ext in AUDIO_EXTENSIONS:
        media_type = "audio"
    elif ext in [".srt", ".txt", ".json", ".md"]:
        media_type = "text"

    info: Dict[str, Any] = {
        "run_id": run_id or folder_slug,
        "filename": fname,
        "url": url,
        "path": fpath,
        "size_bytes": size,
        "timestamp": time.time(),
        "category": "other",
        "media_type": media_type,
        "label": fname,
    }

    if fname.startswith("ref_") and media_type == "image":
        info["category"] = "reference"
        match = re.search(r"ref_\d+_([a-zA-Z0-9_\-]+?)(?:_ddgs|_openverse|_wiki|$)", fname)
        label = match.group(1).replace("_", " ") if match else "Reference Portrait"
        info["label"] = f"Reference: {label}"

    elif (fname.startswith("gen_image_") or fname.startswith("grid_")) and media_type == "image":
        info["category"] = "grid"
        if "2x2" in fname:
            info["label"] = "2x2 Full-Bleed Grid"
        elif "3x3" in fname:
            info["label"] = "3x3 Full-Bleed Grid"
        else:
            info["label"] = "3x2 Comic Grid"

    elif fname.startswith("panel_") and media_type == "image":
        info["category"] = "panel"
        match = re.search(r"panel_.*?_(\d+)\.(?:png|jpg|jpeg|webp)$", fname, re.IGNORECASE)
        panel_idx = int(match.group(1)) if match else None
        info["panel_index"] = panel_idx
        info["label"] = f"Panel {panel_idx}" if panel_idx else "Sliced Panel"

    elif (fname.startswith("liveliness_") or fname.startswith("canvas_")) and ext == ".mp4":
        info["category"] = "liveliness"
        info["label"] = "Canvas 2D Liveliness Clip"

    elif (fname.startswith("whiteboard_animation_") or fname.startswith("draw_")) and ext == ".mp4":
        info["category"] = "drawing"
        info["label"] = "Whiteboard Animation"

    elif (
        fname.startswith("veo_")
        or fname.startswith("omni_")
        or fname.startswith("video_motion_")
    ) and ext == ".mp4":
        info["category"] = "veo"
        info["label"] = "AI Motion Clip"

    elif fname.startswith("part_") and "master" in fname and ext == ".mp4":
        info["category"] = "part_master"
        match = re.search(r"part_(\d+)_master", fname)
        part_num = int(match.group(1)) if match else None
        info["part_number"] = part_num
        info["label"] = f"Part {part_num} Master Video" if part_num else "Part Master Video"

    elif fname == "master_clean.mp4":
        info["category"] = "master_clean"
        info["label"] = "Clean Master Video (Unsubtitled)"

    elif fname.startswith("master_subtitled_") and ext == ".mp4":
        lang = fname[len("master_subtitled_"):-len(".mp4")]
        info["category"] = "master_movie"
        info["language"] = lang
        info["label"] = f"Final Master Movie ({lang.title()})"

    elif (
        fname.startswith("sub_")
        or fname.startswith("subtitled_")
        or fname.startswith("merged_")
    ) and ext == ".mp4":
        info["category"] = "subscene"
        match = re.search(r"sub_(\d+)_(\d+)", fname)
        if match:
            p_num = int(match.group(1))
            s_num = int(match.group(2))
            info["part_number"] = p_num
            info["subscene_number"] = s_num
            info["label"] = f"Scene {p_num}.{s_num}"
        elif fname.startswith("subtitled_"):
            info["label"] = "Subtitled Working Scene"
        elif fname.startswith("merged_"):
            info["label"] = "Merged AV Scene"
        else:
            info["label"] = "Working Scene Video"

    elif "master.mp4" in fname and not fname.startswith("part_"):
        info["category"] = "master_movie"
        info["label"] = "Final Master Movie"

    elif fname.startswith("bgm_") and media_type == "audio":
        info["category"] = "bgm"
        info["label"] = "Background Music"

    elif fname.startswith("tts_") or ext in (".wav", ".mp3", ".m4a"):
        info["category"] = "audio"
        info["label"] = "Narration Voiceover"

    elif ext == ".srt":
        info["category"] = "subtitles"
        match = re.search(r"subtitles_([a-zA-Z0-9_\-]+)\.srt$", fname)
        if match:
            info["language"] = match.group(1)
            info["label"] = f"Subtitles ({match.group(1).title()})"
        else:
            info["label"] = "Subtitles (.srt)"

    elif fname == "manifest.json":
        info["category"] = "manifest"
        info["label"] = "Run Manifest (manifest.json)"
    elif fname == "cost_report.json":
        info["category"] = "cost_report"
        info["label"] = "Cost Report (cost_report.json)"
    elif fname == "transcript.json":
        info["category"] = "transcript"
        info["label"] = "Transcript (transcript.json)"

    if session_state:
        try:
            norm_fpath = os.path.normpath(fpath)
            for part_idx in range(1, 21):
                grid_p = session_state.get(f"part_{part_idx}_grid_image")
                if grid_p and os.path.normpath(grid_p) == norm_fpath:
                    info["category"] = "grid"
                    info["part_number"] = part_idx
                    info["label"] = f"Part {part_idx} 3x2 Comic Grid"

                panels_list = session_state.get(f"part_{part_idx}_panel_images", [])
                for idx, pan_p in enumerate(panels_list):
                    if pan_p and os.path.normpath(pan_p) == norm_fpath:
                        info["category"] = "panel"
                        info["part_number"] = part_idx
                        info["panel_index"] = idx + 1
                        info["label"] = f"Part {part_idx} Panel {idx + 1}"

                for sub_idx in range(1, 10):
                    sub_p = session_state.get(f"part_{part_idx}_sub_{sub_idx}")
                    if sub_p and os.path.normpath(sub_p) == norm_fpath:
                        info["category"] = "subscene"
                        info["part_number"] = part_idx
                        info["subscene_number"] = sub_idx
                        info["label"] = f"Scene {part_idx}.{sub_idx}"

                pm_p = session_state.get(f"part_{part_idx}_master_video")
                if pm_p and os.path.normpath(pm_p) == norm_fpath:
                    info["category"] = "part_master"
                    info["part_number"] = part_idx
                    info["label"] = f"Part {part_idx} Master Video"

            final_p = session_state.get("final_movie_path") or session_state.get("master_movie_path")
            if final_p and os.path.normpath(final_p) == norm_fpath:
                info["category"] = "master_movie"
                info["label"] = "Final Master Movie"
        except (TypeError, ValueError, AttributeError):
            pass

    return info


def _normalize_cost_report(
    raw: Optional[Dict[str, Any]],
    *,
    run_id: str,
    folder_name: Optional[str] = None,
    status: str = "UNKNOWN",
    source: str = "none",
    video_duration_seconds: float = 0.0,
) -> Dict[str, Any]:
    """
    Normalizes either a v2 `cost_report.json` / `RunCostLedger` payload or a legacy `CostTracker`
    metrics dict into a consistent itemized schema for `/api/runs/{run_id}/cost` and the UI drawer.
    """
    if not raw or not isinstance(raw, dict):
        return {
            "run_id": run_id,
            "folder_name": folder_name,
            "status": status,
            "available": False,
            "source": source,
            "currency": "USD",
            "total_usd": 0.0,
            "total_cost_usd": 0.0,
            "video_duration_seconds": round(video_duration_seconds, 2),
            "usd_per_minute": 0.0,
            "by_modality": {},
            "by_agent": {},
            "by_scene": {},
            "line_items": [],
            "pricing_source": "unavailable",
            "summary_text": "",
        }

    v2_keys = (
        "by_modality",
        "by_agent",
        "by_scene",
        "total_usd",
        "total_cost_usd",
        "line_items",
        "events",
        "entries",
    )
    is_v2 = any(key in raw for key in v2_keys)

    duration_s = float(
        raw.get("video_duration_seconds")
        or raw.get("duration_seconds")
        or video_duration_seconds
        or 0.0
    )

    if is_v2:
        total_usd = float(raw.get("total_usd", raw.get("total_cost_usd", raw.get("estimated_cost_usd", 0.0))))
        usd_per_min = raw.get("usd_per_minute", raw.get("cost_per_minute_usd"))
        if usd_per_min is None:
            usd_per_min = (total_usd / (duration_s / 60.0)) if duration_s > 0 else 0.0
        result = dict(raw)
        result.update({
            "run_id": raw.get("run_id", run_id),
            "folder_name": folder_name or raw.get("folder_name"),
            "status": status if status != "UNKNOWN" else raw.get("status", "COMPLETED"),
            "available": True,
            "source": source,
            "currency": raw.get("currency", "USD"),
            "total_usd": round(total_usd, 6),
            "total_cost_usd": round(total_usd, 6),
            "video_duration_seconds": round(duration_s, 2),
            "usd_per_minute": round(float(usd_per_min), 4),
            "by_modality": raw.get("by_modality") or {},
            "by_agent": raw.get("by_agent") or {},
            "by_scene": raw.get("by_scene") or {},
            "line_items": raw.get("line_items") or raw.get("events") or raw.get("entries") or [],
            "pricing_source": raw.get("pricing_source", "pricing_registry"),
            "summary_text": raw.get("summary_text") or raw.get("summary_report") or "",
        })
        return result

    prompt_tokens = int(raw.get("prompt_tokens", 0))
    candidate_tokens = int(raw.get("candidate_tokens", 0))
    total_tokens = int(raw.get("total_tokens", prompt_tokens + candidate_tokens))
    images = int(raw.get("images_generated", 0))
    audio_sec = float(raw.get("audio_seconds", 0.0))
    videos = int(raw.get("videos_generated", 0))
    searches = int(raw.get("search_queries", 0))
    total_usd = float(raw.get("estimated_cost_usd", 0.0))
    usd_per_min = (total_usd / (duration_s / 60.0)) if duration_s > 0 else 0.0

    llm_cost = round((prompt_tokens / 1_000_000.0) * 0.15 + (candidate_tokens / 1_000_000.0) * 0.60, 6)
    img_cost = round(images * 0.035, 6)
    tts_cost = round(audio_sec * 0.0001, 6)
    vid_cost = round(videos * 0.08, 6)

    return {
        "run_id": run_id,
        "folder_name": folder_name,
        "status": status,
        "available": True,
        "source": source,
        "currency": "USD",
        "total_usd": round(total_usd, 6),
        "total_cost_usd": round(total_usd, 6),
        "video_duration_seconds": round(duration_s, 2),
        "usd_per_minute": round(usd_per_min, 4),
        "by_modality": {
            "llm_tokens": {
                "cost_usd": llm_cost,
                "prompt_tokens": prompt_tokens,
                "output_tokens": candidate_tokens,
                "total_tokens": total_tokens,
            },
            "images": {"cost_usd": img_cost, "count": images},
            "tts": {"cost_usd": tts_cost, "seconds": round(audio_sec, 1)},
            "video_gen": {"cost_usd": vid_cost, "count": videos},
            "grounding": {"cost_usd": 0.0, "queries": searches},
        },
        "by_agent": {},
        "by_scene": {},
        "line_items": [],
        "pricing_source": "legacy_tracker",
        "summary_text": raw.get("summary_report", ""),
    }


def _build_asset_plan(
    state: Dict[str, Any],
    screenplay: List[dict],
    uploaded_files: Optional[List[str]] = None,
    input_folder: Optional[str] = None,
) -> Dict[str, Any]:
    """Builds a clean Local vs Web Asset Plan summary for the HITL review UI."""
    existing = state.get("asset_plan")
    if isinstance(existing, dict) and ("local_assets" in existing or "web_references" in existing):
        local_list = existing.get("local_assets") or []
        web_list = existing.get("web_references") or []
        return {
            "local_assets": local_list,
            "web_references": web_list,
            "local_count": len(local_list),
            "web_count": len(web_list),
            "notes": existing.get("notes", ""),
        }

    local_assets: List[Dict[str, Any]] = []
    seen_local = set()

    for fpath in (uploaded_files or []):
        name = os.path.basename(fpath)
        if name not in seen_local:
            seen_local.add(name)
            local_assets.append({
                "name": name,
                "path": fpath,
                "modality": classify_upload_modality(name),
                "source": "upload",
            })

    local_scan = state.get("local_assets") or {}
    if isinstance(local_scan, dict):
        for scan_info in local_scan.values():
            if not isinstance(scan_info, dict):
                continue
            for img in scan_info.get("images", []) or []:
                fname = os.path.basename(img) if isinstance(img, str) else img.get("filename", str(img))
                if fname not in seen_local:
                    seen_local.add(fname)
                    local_assets.append({
                        "name": fname,
                        "path": img if isinstance(img, str) else img.get("path", ""),
                        "modality": "image",
                        "source": "local_folder",
                    })
            for doc in scan_info.get("documents", []) or []:
                fname = os.path.basename(doc) if isinstance(doc, str) else doc.get("filename", str(doc))
                if fname not in seen_local:
                    seen_local.add(fname)
                    local_assets.append({
                        "name": fname,
                        "path": doc if isinstance(doc, str) else doc.get("path", ""),
                        "modality": "document",
                        "source": "local_folder",
                    })
            for aud in scan_info.get("audio", []) or []:
                fname = os.path.basename(aud) if isinstance(aud, str) else aud.get("filename", str(aud))
                if fname not in seen_local:
                    seen_local.add(fname)
                    local_assets.append({
                        "name": fname,
                        "path": aud if isinstance(aud, str) else aud.get("path", ""),
                        "modality": "audio",
                        "source": "local_folder",
                    })

    web_references: List[Dict[str, Any]] = []
    for part in (screenplay or []):
        p_num = part.get("part_number")
        for ref_name in part.get("local_asset_refs", []) or []:
            key = os.path.basename(str(ref_name))
            if key not in seen_local:
                seen_local.add(key)
                local_assets.append({
                    "name": key,
                    "path": str(ref_name),
                    "modality": classify_upload_modality(key),
                    "part_number": p_num,
                    "source": "screenplay_local_ref",
                })
        for query in part.get("search_queries", []) or []:
            web_references.append({
                "part_number": p_num,
                "query": str(query),
                "source": "web_search",
            })

    return {
        "local_assets": local_assets,
        "web_references": web_references,
        "local_count": len(local_assets),
        "web_count": len(web_references),
        "input_folder": input_folder,
    }


def _extract_clarifying_questions(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extracts clarifying questions from ADK session state in normalized list-of-dict format."""
    raw = state.get("clarifying_questions") or state.get("hitl_questions") or []
    normalized: List[Dict[str, Any]] = []
    if isinstance(raw, list):
        for idx, item in enumerate(raw):
            if isinstance(item, str) and item.strip():
                normalized.append({"id": f"q_{idx + 1}", "question": item.strip(), "default": ""})
            elif isinstance(item, dict) and item.get("question"):
                normalized.append({
                    "id": str(item.get("id") or f"q_{idx + 1}"),
                    "question": str(item["question"]).strip(),
                    "default": str(item.get("default") or ""),
                    "options": item.get("options") or [],
                })
    return normalized


# ---------------------------------------------------------------------------
# Soft Optional Core / ADK Adapters (Wave-1 & Wave-2 Compatible)
# ---------------------------------------------------------------------------

def _model_has_field(model_cls: Any, field_name: str) -> bool:
    """Safely checks whether a Pydantic model class declares `field_name`."""
    if model_cls is None:
        return True
    fields = getattr(model_cls, "model_fields", None)
    return isinstance(fields, dict) and field_name in fields


def _map_ui_overrides_to_core(overrides: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Maps flat Web UI config overrides into core.config's nested Pydantic override structure."""
    if not overrides:
        return {}
    nested: Dict[str, Any] = {}

    try:
        from core import config as core_config  # type: ignore
    except ImportError:
        core_config = None

    img_cls = getattr(core_config, "ImageGenConfig", None)
    vid_cls = getattr(core_config, "VideoGenConfig", None)
    root_cls = getattr(core_config, "StoryboardConfig", None)
    audio_cls = getattr(core_config, "AudioConfig", None)
    bgm_cls = getattr(core_config, "BgmConfig", None)
    tts_cls = getattr(core_config, "TtsConfig", None)
    budget_cls = getattr(core_config, "BudgetConfig", None)

    if "grid_layout" in overrides and overrides["grid_layout"] in GRID_LAYOUT_DIMS:
        layout = overrides["grid_layout"]
        rows, cols, panels = GRID_LAYOUT_DIMS[layout]
        img_override: Dict[str, Any] = {
            "grid_rows": rows,
            "grid_cols": cols,
            "panels_per_scene": panels,
        }
        if _model_has_field(img_cls, "grid_layout"):
            img_override["grid_layout"] = layout
        nested["image_gen"] = img_override

    vid: Dict[str, Any] = {}
    if "enable_video_gen" in overrides:
        vid["enabled"] = bool(overrides["enable_video_gen"])
    if "video_scope" in overrides and overrides["video_scope"] in VALID_VIDEO_SCOPES:
        scope_val = overrides["video_scope"]
        if scope_val == "none":
            vid["enabled"] = False
            vid["scope"] = "none"
        else:
            vid["scope"] = scope_val
            if "enable_video_gen" not in overrides:
                vid["enabled"] = True
    if "video_resolution" in overrides:
        vid["resolution"] = overrides["video_resolution"]
    if "action_resolution" in overrides:
        vid["resolution"] = overrides["action_resolution"]
        if _model_has_field(vid_cls, "action_resolution"):
            vid["action_resolution"] = overrides["action_resolution"]
    if "hero_resolution" in overrides and _model_has_field(vid_cls, "hero_resolution"):
        vid["hero_resolution"] = overrides["hero_resolution"]
    if (
        "guarantee_opening_hook_omni" in overrides
        and _model_has_field(vid_cls, "guarantee_opening_hook_omni")
    ):
        vid["guarantee_opening_hook_omni"] = bool(overrides["guarantee_opening_hook_omni"])
    if vid:
        nested["video_gen"] = vid

    if "enable_liveliness" in overrides and _model_has_field(root_cls, "liveliness"):
        nested["liveliness"] = {"enabled": bool(overrides["enable_liveliness"])}

    if "enable_dual_voice" in overrides and _model_has_field(tts_cls, "dual_voice_enabled"):
        nested["tts"] = {"dual_voice_enabled": bool(overrides["enable_dual_voice"])}

    audio_override: Dict[str, Any] = {}
    if "enable_sfx_library" in overrides and _model_has_field(audio_cls, "enable_sfx_library"):
        audio_override["enable_sfx_library"] = bool(overrides["enable_sfx_library"])
    if "enable_ambient_bed" in overrides and _model_has_field(audio_cls, "enable_ambient_bed"):
        audio_override["enable_ambient_bed"] = bool(overrides["enable_ambient_bed"])
    if audio_override and _model_has_field(root_cls, "audio"):
        nested["audio"] = audio_override

    if "enable_intro_outro" in overrides and _model_has_field(root_cls, "intro_outro"):
        nested["intro_outro"] = {"enabled": bool(overrides["enable_intro_outro"])}

    if "max_run_usd" in overrides and overrides["max_run_usd"] is not None:
        budget_override: Dict[str, Any] = {"max_run_usd": float(overrides["max_run_usd"])}
        if "enforce_budget_cap" in overrides and _model_has_field(budget_cls, "enforce_hard_cap"):
            budget_override["enforce_hard_cap"] = bool(overrides["enforce_budget_cap"])
        if _model_has_field(root_cls, "budget"):
            nested["budget"] = budget_override

    if "batch_api_mode" in overrides:
        nested["execution"] = {"batch_api_mode": bool(overrides["batch_api_mode"])}
    if "enable_sam" in overrides:
        nested["sam"] = {"enabled": bool(overrides["enable_sam"])}

    bgm_override: Dict[str, Any] = {}
    if "enable_bgm" in overrides:
        bgm_override["enabled"] = bool(overrides["enable_bgm"])
    if (
        "enable_procedural_music" in overrides
        and _model_has_field(bgm_cls, "procedural_music_enabled")
    ):
        bgm_override["procedural_music_enabled"] = bool(overrides["enable_procedural_music"])
    if bgm_override:
        nested["bgm"] = bgm_override
    return nested


def _load_core_config(overrides: Optional[Dict[str, Any]] = None) -> Any:
    """Attempts to load v2 StoryboardConfig via `core.config`, falling back to a dict."""
    try:
        from core import config as core_config  # type: ignore

        loader = getattr(core_config, "load_config", None)
        if callable(loader):
            mapped = _map_ui_overrides_to_core(overrides)
            sig = inspect.signature(loader)
            if mapped and "overrides" in sig.parameters:
                return loader(overrides=mapped)
            cfg_obj = loader()
            if mapped and hasattr(cfg_obj, "with_overrides"):
                return cfg_obj.with_overrides(mapped)
            return cfg_obj
    except (ImportError, AttributeError, ValueError, TypeError):
        pass
    return overrides or {}


def _create_run_context_bundle(run: "StoryboardRun") -> Any:
    """Attempts to create a per-run `core.run_context.RunContext` (with isolated RunCostLedger)."""
    try:
        from core import run_context as rc_mod  # type: ignore

        factory = getattr(rc_mod, "create_run_context", None)
        if callable(factory):
            return factory(
                run_id=run.run_id,
                output_dir=run.output_dir,
                overrides=_map_ui_overrides_to_core(run.config_overrides) or None,
                user_instruction=run.topic,
            )
    except (ImportError, AttributeError, ValueError, TypeError, OSError):
        pass
    return None


@contextlib.contextmanager
def _per_run_context_scope(run: "StoryboardRun"):
    """
    Binds a per-run context via `core.run_context.run_context_scope` (contextvars) when available,
    without ever mutating `utils.GLOBAL_OUTPUT_DIR`.
    """
    if run.run_context is not None:
        try:
            from core import run_context as rc_mod  # type: ignore

            ctx_mgr = getattr(rc_mod, "run_context_scope", None)
            if callable(ctx_mgr):
                with ctx_mgr(run.run_context):
                    yield run.run_context
                    return
        except (ImportError, AttributeError, TypeError):
            pass
    yield None


def _extract_ledger_report_dict(
    ledger: Any,
    video_duration_seconds: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Extracts a serializable report dict from a `RunCostLedger` instance safely."""
    if ledger is None:
        return None
    builder = getattr(ledger, "build_cost_report", None)
    if callable(builder):
        try:
            report_obj = builder(video_duration_seconds=video_duration_seconds)
            if hasattr(report_obj, "model_dump"):
                return report_obj.model_dump()
            if isinstance(report_obj, dict):
                return report_obj
        except (ValueError, TypeError, AttributeError):
            return None
    for attr in ("to_report_dict", "to_dict", "get_metrics_dict"):
        exporter = getattr(ledger, attr, None)
        if callable(exporter):
            try:
                data = exporter()
                if hasattr(data, "model_dump"):
                    return data.model_dump()
                if isinstance(data, dict):
                    return data
            except (ValueError, TypeError, AttributeError):
                continue
    return None


# ---------------------------------------------------------------------------
# Output Folder Watcher
# ---------------------------------------------------------------------------

class OutputFolderWatcher:
    """Monitors a run's output directory and categorizes created/updated assets."""

    def __init__(self, run_id: str, folder_path: str, on_new_asset_cb, run_ref=None):
        self.run_id = run_id
        self.folder_path = folder_path
        self.on_new_asset_cb = on_new_asset_cb
        self.run_ref = run_ref
        self.seen_files: Dict[str, int] = {}
        self.is_running = False
        self._task: Optional[asyncio.Task] = None

    @property
    def has_active_task(self) -> bool:
        """Returns True iff a background polling asyncio.Task is currently active."""
        return self._task is not None and not self._task.done()

    async def start(self):
        if self.is_running and self.has_active_task:
            return
        self.is_running = True
        self._task = asyncio.create_task(self._watch_loop())

    async def stop(self):
        self.is_running = False
        task = self._task
        self._task = None
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def _watch_loop(self):
        try:
            while self.is_running:
                try:
                    self.scan_folder()
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    print(f"[Watcher Error {self.run_id}]: {exc}")
                await asyncio.sleep(0.5)
        except asyncio.CancelledError:
            self.is_running = False
            raise

    def scan_folder(self):
        if not os.path.exists(self.folder_path):
            return

        current_files = os.listdir(self.folder_path)
        for fname in sorted(current_files):
            fpath = os.path.join(self.folder_path, fname)
            if not os.path.isfile(fpath):
                continue

            try:
                size = os.path.getsize(fpath)
            except OSError:
                continue

            if size == 0:
                continue

            last_size = self.seen_files.get(fname)
            if last_size is None or (last_size != size and (size - last_size) > 2048):
                self.seen_files[fname] = size
                asset_info = self._categorize_file(fname, fpath, size)
                if asset_info and self.on_new_asset_cb:
                    self.on_new_asset_cb(asset_info)

    def _categorize_file(self, fname: str, fpath: str, size: int) -> dict:
        folder_slug = os.path.basename(self.folder_path)
        session_state = None
        if self.run_ref and getattr(self.run_ref, "session", None):
            session_state = getattr(self.run_ref.session, "state", None)
        return categorize_output_file(
            fname=fname,
            fpath=fpath,
            size=size,
            folder_slug=folder_slug,
            run_id=self.run_id,
            session_state=session_state,
        )


# ---------------------------------------------------------------------------
# Run & Translation Models
# ---------------------------------------------------------------------------

class TranslationJob:
    """Tracks state and output artifacts of an on-demand video translation job."""

    def __init__(
        self,
        job_id: str,
        target_language: str,
        source_video: str,
        source_folder: Optional[str] = None,
        transcript_path: Optional[str] = None,
        voice_name: Optional[str] = None,
        burn_subtitles: bool = True,
        output_dir: Optional[str] = None,
    ):
        self.job_id = job_id
        self.target_language = target_language
        self.source_video = source_video
        self.source_folder = source_folder
        self.transcript_path = transcript_path
        self.reused_transcript = bool(transcript_path and os.path.isfile(transcript_path))
        self.voice_name = voice_name
        self.burn_subtitles = burn_subtitles
        self.output_dir = output_dir or os.path.dirname(source_video)
        self.status = "QUEUED"
        self.created_at = datetime.datetime.now().isoformat()
        self.output_video_path: Optional[str] = None
        self.output_video_url: Optional[str] = None
        self.subtitles_path: Optional[str] = None
        self.subtitles_url: Optional[str] = None
        self.cost_report: Optional[Dict[str, Any]] = None
        self.error: Optional[str] = None
        self.notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "target_language": self.target_language,
            "source_folder": self.source_folder,
            "source_video": self.source_video,
            "reused_transcript": self.reused_transcript,
            "transcript_path": self.transcript_path,
            "voice_name": self.voice_name,
            "burn_subtitles": self.burn_subtitles,
            "output_video_path": self.output_video_path,
            "output_video_url": self.output_video_url,
            "subtitles_path": self.subtitles_path,
            "subtitles_url": self.subtitles_url,
            "cost_report": self.cost_report,
            "error": self.error,
            "notes": self.notes,
            "created_at": self.created_at,
        }


class StoryboardRun:
    """Manages state, ADK workflow, and event dispatch for a single storyboard generation run."""

    def __init__(
        self,
        run_id: str,
        topic: str,
        verbatim_mode: bool = False,
        requested_parts: Optional[int] = None,
        harness: str = "adk",
        input_folder: Optional[str] = None,
        uploaded_files: Optional[List[str]] = None,
        config_overrides: Optional[Dict[str, Any]] = None,
        output_base_dir: Optional[str] = None,
    ):
        self.run_id = run_id
        self.topic = topic
        self.verbatim_mode = verbatim_mode
        self.requested_parts = requested_parts
        self.harness = (harness or "adk").strip().lower()
        self.agy_conversation_id: Optional[str] = None
        self.agy_conversation_state: Optional[str] = None
        self.agy_conversation_summary: str = ""
        self.agy_conversation_link: Optional[str] = None
        self.input_folder = input_folder
        self.uploaded_files: List[str] = list(uploaded_files or [])
        self.config_overrides: Dict[str, Any] = dict(config_overrides or {})

        # Dedicated unique output directory for EVERY run (ZERO global state mutation)
        self.output_dir = create_unique_run_dir(
            topic=topic,
            run_id=run_id,
            base_dir=output_base_dir or OUTPUT_BASE_DIR,
        )
        self.work_dir = os.path.join(self.output_dir, "work")
        self.folder_name = os.path.basename(self.output_dir)

        self.created_at = datetime.datetime.now().isoformat()
        self.status = "INITIALIZING"
        self.logs: List[dict] = []
        self.subscribers: List[asyncio.Queue] = []

        self.screenplay: List[dict] = []
        self.clarifying_questions: List[dict] = []
        self.asset_plan: Dict[str, Any] = {
            "local_assets": [],
            "web_references": [],
            "local_count": 0,
            "web_count": 0,
        }
        self.revision_round: int = 0
        self.revision_history: List[Dict[str, Any]] = []
        self.hitl_message: str = ""
        self.final_movie_url: Optional[str] = None
        self.final_movie_duration: float = 0.0
        self.error: Optional[str] = None
        self.cost_summary: str = ""

        # Isolated core-infra RunContext & RunCostLedger (soft-wired if core/ is available)
        self.run_context: Any = _create_run_context_bundle(self)
        self.cost_ledger: Any = getattr(self.run_context, "ledger", None)

        self.parts_status: Dict[int, dict] = {}
        self.assets: Dict[str, List[dict]] = {
            "reference": [],
            "grid": [],
            "panel": [],
            "drawing": [],
            "liveliness": [],
            "veo": [],
            "subscene": [],
            "part_master": [],
            "master_clean": [],
            "master_movie": [],
            "audio": [],
            "bgm": [],
            "subtitles": [],
            "other": [],
        }

        self.session_service: Optional[InMemorySessionService] = None
        self.runner: Optional[Runner] = None
        self.session = None

        self.watcher = OutputFolderWatcher(
            run_id=self.run_id,
            folder_path=self.output_dir,
            on_new_asset_cb=self._handle_new_asset,
            run_ref=self,
        )

    @property
    def effective_total_parts(self) -> int:
        if self.screenplay:
            return len(self.screenplay)
        if self.parts_status:
            return len(self.parts_status)
        if self.requested_parts:
            return int(self.requested_parts)
        return 0

    def get_live_cost_metrics(self) -> Dict[str, Any]:
        """Returns compact live cost metrics from cost_report.json, isolated ledger, or tracker."""
        cost_path = os.path.join(self.output_dir, "cost_report.json")
        on_disk = _safe_read_json(cost_path)
        if isinstance(on_disk, dict):
            norm = _normalize_cost_report(
                on_disk,
                run_id=self.run_id,
                folder_name=self.folder_name,
                status=self.status,
                source="cost_report.json",
                video_duration_seconds=self.final_movie_duration,
            )
            return {
                "estimated_cost_usd": norm["total_usd"],
                "total_usd": norm["total_usd"],
                "usd_per_minute": norm["usd_per_minute"],
                "totals": norm.get("totals", {}),
                "by_modality": norm["by_modality"],
            }

        ledger_data = _extract_ledger_report_dict(
            self.cost_ledger,
            video_duration_seconds=self.final_movie_duration or None,
        )
        if isinstance(ledger_data, dict):
            norm = _normalize_cost_report(
                ledger_data,
                run_id=self.run_id,
                folder_name=self.folder_name,
                status=self.status,
                source="live_ledger",
                video_duration_seconds=self.final_movie_duration,
            )
            return {
                "estimated_cost_usd": norm["total_usd"],
                "total_usd": norm["total_usd"],
                "usd_per_minute": norm["usd_per_minute"],
                "totals": norm.get("totals", {}),
                "by_modality": norm["by_modality"],
            }

        if hasattr(tracker, "get_metrics_dict"):
            return tracker.get_metrics_dict()
        return {}

    def get_cost_report(self) -> Dict[str, Any]:
        """Returns full itemized cost breakdown from cost_report.json, per-run ledger, or tracker."""
        cost_path = os.path.join(self.output_dir, "cost_report.json")
        on_disk = _safe_read_json(cost_path)
        if isinstance(on_disk, dict):
            return _normalize_cost_report(
                on_disk,
                run_id=self.run_id,
                folder_name=self.folder_name,
                status=self.status,
                source="cost_report.json",
                video_duration_seconds=self.final_movie_duration,
            )

        ledger_data = _extract_ledger_report_dict(
            self.cost_ledger,
            video_duration_seconds=self.final_movie_duration or None,
        )
        if isinstance(ledger_data, dict):
            return _normalize_cost_report(
                ledger_data,
                run_id=self.run_id,
                folder_name=self.folder_name,
                status=self.status,
                source="live_ledger",
                video_duration_seconds=self.final_movie_duration,
            )

        legacy = tracker.get_metrics_dict() if hasattr(tracker, "get_metrics_dict") else None
        return _normalize_cost_report(
            legacy,
            run_id=self.run_id,
            folder_name=self.folder_name,
            status=self.status,
            source="legacy_tracker",
            video_duration_seconds=self.final_movie_duration,
        )

    def log(self, text: str, author: str = "Director", level: str = "info"):
        entry = {
            "timestamp": time.time(),
            "time_str": datetime.datetime.now().strftime("%H:%M:%S"),
            "author": author,
            "text": text,
            "level": level,
        }
        self.logs.append(entry)
        self.broadcast("log", entry)
        try:
            print(f"[{entry['time_str']}][{author}] {text}")
        except UnicodeEncodeError:
            safe_text = text.encode("ascii", errors="replace").decode("ascii")
            print(f"[{entry['time_str']}][{author}] {safe_text}")

    def broadcast(self, event_type: str, data: Any):
        dead_queues = []
        payload = dict(data) if isinstance(data, dict) else data
        if isinstance(payload, dict) and "cost_metrics" not in payload:
            payload["cost_metrics"] = self.get_live_cost_metrics()
        msg = {"type": event_type, "data": payload}
        for queue in list(self.subscribers):
            try:
                queue.put_nowait(msg)
            except (asyncio.QueueFull, RuntimeError):
                dead_queues.append(queue)
        for dead_queue in dead_queues:
            if dead_queue in self.subscribers:
                self.subscribers.remove(dead_queue)

    def _handle_new_asset(self, asset: dict):
        cat = asset.get("category", "other")
        media_type = asset.get("media_type", "other")
        if cat not in self.assets:
            self.assets[cat] = []

        existing = next((a for a in self.assets[cat] if a["filename"] == asset["filename"]), None)
        if existing:
            existing["size_bytes"] = asset["size_bytes"]
        else:
            self.assets[cat].append(asset)
            self.log(f"Asset Created: {asset.get('label')} ({asset['filename']})", author="FileSystem", level="success")
            self.broadcast("new_asset", asset)

        if media_type in ["image", "video"] and cat in [
            "grid",
            "panel",
            "reference",
            "drawing",
            "liveliness",
            "veo",
            "subscene",
            "part_master",
            "master_clean",
            "master_movie",
        ]:
            self.broadcast("live_scene_update", {
                "media_type": media_type,
                "category": cat,
                "asset": asset,
                "active_part": asset.get("part_number"),
                "active_subscene": asset.get("subscene_number"),
                "label": asset.get("label", "Live Working Output"),
            })

        if cat == "master_movie":
            self.final_movie_url = asset["url"]
            self.broadcast("master_movie_ready", asset)

    def check_part_intermediate_outputs(self, part_num: int, state: dict) -> dict:
        """
        Inspects session state and run output directory for intermediate outputs of a completed Part:
        comic grid, sliced panels, subscene videos, and part master video.
        """
        folder_slug = os.path.basename(self.output_dir)

        grid_path = state.get(f"part_{part_num}_grid_image")
        grid_info = None
        if grid_path and os.path.exists(grid_path):
            grid_info = {
                "filename": os.path.basename(grid_path),
                "url": f"/output/{folder_slug}/{os.path.basename(grid_path)}",
                "size_bytes": os.path.getsize(grid_path),
            }

        panel_paths = state.get(f"part_{part_num}_panel_images", [])
        panels_info = []
        for panel_path in panel_paths:
            if panel_path and os.path.exists(panel_path):
                panels_info.append({
                    "filename": os.path.basename(panel_path),
                    "url": f"/output/{folder_slug}/{os.path.basename(panel_path)}",
                })

        subscenes_info = []
        for s_idx in range(1, 10):
            s_path = state.get(f"part_{part_num}_sub_{s_idx}")
            if s_path and os.path.exists(s_path):
                subscenes_info.append({
                    "subscene_number": s_idx,
                    "filename": os.path.basename(s_path),
                    "url": f"/output/{folder_slug}/{os.path.basename(s_path)}",
                    "duration": utils.get_video_duration(s_path),
                })

        part_master = state.get(f"part_{part_num}_master_video")
        if not part_master or not os.path.exists(part_master):
            candidate = os.path.join(self.output_dir, f"part_{part_num}_master.mp4")
            if os.path.exists(candidate):
                part_master = candidate

        master_info = None
        dur = 0.0
        if part_master and os.path.exists(part_master):
            dur = utils.get_video_duration(part_master)
            master_info = {
                "filename": os.path.basename(part_master),
                "url": f"/output/{folder_slug}/{os.path.basename(part_master)}",
                "duration": dur,
                "size_bytes": os.path.getsize(part_master),
            }

        script = state.get("storyboard_script", self.screenplay)
        part_meta = next((item for item in script if item.get("part_number") == part_num), {})

        summary_text = (
            f"Part {part_num} Master assembled ({dur:.1f}s) with "
            f"{len(panels_info)} sliced panels and {len(subscenes_info)} subscenes."
        )

        part_data = {
            "part_number": part_num,
            "title": part_meta.get("title", f"Part {part_num}"),
            "synopsis": part_meta.get("synopsis", ""),
            "status": "COMPLETED",
            "grid_image": grid_info,
            "panels_count": len(panels_info),
            "panels": panels_info,
            "subscenes_count": len(subscenes_info),
            "subscenes": subscenes_info,
            "part_master": master_info,
            "summary": summary_text,
        }

        self.parts_status[part_num] = part_data
        return part_data

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "topic": self.topic,
            "verbatim_mode": self.verbatim_mode,
            "requested_parts": self.requested_parts,
            "effective_total_parts": self.effective_total_parts,
            "harness": self.harness,
            "agy_conversation_id": self.agy_conversation_id,
            "agy_conversation_state": self.agy_conversation_state,
            "agy_conversation_summary": self.agy_conversation_summary,
            "agy_conversation_link": self.agy_conversation_link,
            "input_folder": self.input_folder,
            "uploaded_files": self.uploaded_files,
            "config_overrides": self.config_overrides,
            "output_dir": self.output_dir,
            "folder_name": self.folder_name,
            "created_at": self.created_at,
            "status": self.status,
            "revision_round": self.revision_round,
            "hitl_message": self.hitl_message,
            "clarifying_questions": self.clarifying_questions,
            "asset_plan": self.asset_plan,
            "screenplay": self.screenplay,
            "parts_status": self.parts_status,
            "final_movie_url": self.final_movie_url,
            "final_movie_duration": self.final_movie_duration,
            "error": self.error,
            "cost_summary": self.cost_summary,
            "cost_metrics": self.get_live_cost_metrics(),
            "asset_counts": {k: len(v) for k, v in self.assets.items()},
            "assets": self.assets,
        }


# ---------------------------------------------------------------------------
# Runner Service
# ---------------------------------------------------------------------------

class RunnerService:
    """Singleton service to manage runs, read-only history, cost reports, and translations."""

    def __init__(self, output_base_dir: str = OUTPUT_BASE_DIR):
        self.output_base_dir = output_base_dir
        self.runs: Dict[str, StoryboardRun] = {}
        self.translations: Dict[str, TranslationJob] = {}
        self.director_agent_factory: Optional[Callable[..., Any]] = None
        self.translation_executor: Optional[Callable[[TranslationJob], Any]] = None
        self.agy_poll_interval_sec: float = 2.5
        self.agy_max_poll_iterations: int = 360
        os.makedirs(self.output_base_dir, exist_ok=True)

    # ---- Config & Harness Detection ----

    def get_agy_harness_status(self) -> Dict[str, Any]:
        """Auto-detects whether the local Antigravity ConversationService harness is available."""
        return agy_bridge.detect_agy_harness()

    def get_pipeline_config(self) -> Dict[str, Any]:
        """Returns active pipeline config (reads v2 core.config when available, else config.py)."""
        base = {
            "model_name": getattr(config, "MODEL_NAME", "gemini-4-neon"),
            "director_model": getattr(config, "DIRECTOR_MODEL", getattr(config, "MODEL_NAME", "gemini-4-neon")),
            "subagent_model": getattr(config, "SUBAGENT_MODEL", "gemini-4-helium"),
            "image_gen_model": getattr(config, "IMAGE_GEN_MODEL", "gemini-nano-banana-3"),
            "tts_model": getattr(config, "TTS_MODEL", "gemini-3.8-flash-lite-tts"),
            "transcribe_model": getattr(config, "TRANSCRIBE_MODEL", "gemini-transcribe-1"),
            "veo_model": getattr(config, "VEO_MODEL", "gemini-omni-1.2-flash"),
            "video_gen_model": getattr(
                config,
                "VIDEO_GEN_MODEL",
                getattr(config, "VEO_MODEL", "gemini-omni-1.2-flash"),
            ),
            "bgm_model": getattr(config, "BGM_MODEL", "lyria-3.5"),
            "output_width": getattr(config, "OUTPUT_WIDTH", 1280),
            "output_height": getattr(config, "OUTPUT_HEIGHT", 720),
            "grid_layout": getattr(config, "GRID_LAYOUT", "2x2"),
            "panels_per_scene": getattr(config, "PANELS_PER_SCENE", 4),
            "enable_veo": getattr(config, "ENABLE_VEO", True),
            "enable_video_gen": getattr(config, "ENABLE_VIDEO_GEN", True),
            "video_gen_provider": getattr(config, "VIDEO_GEN_PROVIDER", "gemini_omni"),
            "video_resolution": getattr(config, "VIDEO_RESOLUTION", "360p"),
            "hero_resolution": getattr(config, "HERO_RESOLUTION", "720p"),
            "action_resolution": getattr(config, "ACTION_RESOLUTION", "360p"),
            "video_scope": getattr(config, "VEO_SCOPE", "agent_selective"),
            "veo_scope": getattr(config, "VEO_SCOPE", "agent_selective"),
            "max_omni_ratio": getattr(config, "MAX_OMNI_RATIO", 0.12),
            "max_hero_clips_per_video": getattr(config, "MAX_HERO_CLIPS_PER_VIDEO", 2),
            "max_action_clips_per_video": getattr(config, "MAX_ACTION_CLIPS_PER_VIDEO", 2),
            "guarantee_opening_hook_omni": getattr(config, "GUARANTEE_OPENING_HOOK_OMNI", True),
            "enable_liveliness": getattr(config, "ENABLE_LIVELINESS", True),
            "liveliness_backend": getattr(config, "LIVELINESS_BACKEND", "canvas_2d"),
            "liveliness_model": getattr(config, "LIVELINESS_MODEL", "gemini-4-neon"),
            "use_motion_primitives_library": True,
            "max_static_hold_sec": getattr(config, "MAX_STATIC_HOLD_SEC", 1.5),
            "enable_dual_voice": getattr(config, "DUAL_VOICE_ENABLED", True),
            "tts_voice": getattr(config, "TTS_VOICE", "Sulafat"),
            "tts_secondary_voice": getattr(config, "SECONDARY_TTS_VOICE", "Puck"),
            "tts_speaking_rate": getattr(config, "TTS_SPEAKING_RATE", 0.88),
            "enable_procedural_music": getattr(config, "PROCEDURAL_MUSIC_ENABLED", True),
            "enable_sfx_library": True,
            "enable_ambient_bed": True,
            "enable_intro_outro": True,
            "enable_sam": getattr(config, "ENABLE_SAM", True),
            "enable_bgm": getattr(config, "ENABLE_BGM", False),
            "batch_api_mode": getattr(config, "BATCH_API_MODE", False),
            "max_run_usd": getattr(config, "MAX_RUN_USD", 8.0),
            "default_language": getattr(config, "DEFAULT_LANGUAGE", "english"),
            "max_parts": getattr(config, "MAX_PARTS", 3),
            "defer_svg_to_master": getattr(config, "DEFER_SVG_TO_MASTER", True),
            "translated_word_pop": getattr(config, "TRANSLATED_WORD_POP", True),
            "bgm_library_mode": getattr(config, "BGM_LIBRARY_MODE", "reuse_or_generate"),
            "agy_harness": self.get_agy_harness_status(),
        }

        try:
            cfg = _load_core_config()
            if cfg and hasattr(cfg, "model_dump"):
                dumped = cfg.model_dump()
                models = dumped.get("models", {}) or {}
                image_cfg = dumped.get("image_gen", {}) or {}
                video_cfg = dumped.get("video_gen", {}) or {}
                liveliness_cfg = dumped.get("liveliness", {}) or {}
                audio_cfg = dumped.get("audio", {}) or {}
                tts_cfg = dumped.get("tts", {}) or {}
                intro_cfg = dumped.get("intro_outro", {}) or {}
                bgm_cfg = dumped.get("bgm", {}) or {}
                sam_cfg = dumped.get("sam", {}) or {}
                exec_cfg = dumped.get("execution", {}) or {}
                budget_cfg = dumped.get("budget", {}) or {}
                base.update({
                    "director_model": models.get("director", base["director_model"]),
                    "subagent_model": models.get("subagent", base["subagent_model"]),
                    "image_gen_model": models.get("image_gen", base["image_gen_model"]),
                    "tts_model": models.get("tts", base["tts_model"]),
                    "transcribe_model": models.get("transcribe", base["transcribe_model"]),
                    "video_gen_model": models.get("video_gen", base["video_gen_model"]),
                    "bgm_model": models.get("bgm", base["bgm_model"]),
                    "grid_layout": image_cfg.get("grid_layout", base["grid_layout"]),
                    "panels_per_scene": int(image_cfg.get("panels_per_scene", base["panels_per_scene"])),
                    "enable_video_gen": bool(video_cfg.get("enabled", base["enable_video_gen"])),
                    "enable_veo": bool(video_cfg.get("enabled", base["enable_veo"])),
                    "video_gen_provider": video_cfg.get("provider", base["video_gen_provider"]),
                    "video_resolution": video_cfg.get("resolution", base["video_resolution"]),
                    "hero_resolution": video_cfg.get("hero_resolution", base["hero_resolution"]),
                    "action_resolution": video_cfg.get(
                        "action_resolution",
                        video_cfg.get("resolution", base["action_resolution"]),
                    ),
                    "video_scope": video_cfg.get("scope", base["video_scope"]),
                    "veo_scope": video_cfg.get("scope", base["veo_scope"]),
                    "max_omni_ratio": float(video_cfg.get("max_omni_ratio", base["max_omni_ratio"])),
                    "max_hero_clips_per_video": int(
                        video_cfg.get("max_hero_clips_per_video", base["max_hero_clips_per_video"])
                    ),
                    "max_action_clips_per_video": int(
                        video_cfg.get("max_action_clips_per_video", base["max_action_clips_per_video"])
                    ),
                    "guarantee_opening_hook_omni": bool(
                        video_cfg.get("guarantee_opening_hook_omni", base["guarantee_opening_hook_omni"])
                    ),
                    "enable_liveliness": bool(liveliness_cfg.get("enabled", base["enable_liveliness"])),
                    "liveliness_backend": liveliness_cfg.get("backend", base["liveliness_backend"]),
                    "liveliness_model": liveliness_cfg.get("model", base["liveliness_model"]),
                    "use_motion_primitives_library": bool(
                        liveliness_cfg.get("use_motion_primitives_library", True)
                    ),
                    "max_static_hold_sec": float(
                        liveliness_cfg.get("max_static_hold_sec", base["max_static_hold_sec"])
                    ),
                    "enable_dual_voice": bool(tts_cfg.get("dual_voice_enabled", base["enable_dual_voice"])),
                    "tts_voice": tts_cfg.get("voice", base["tts_voice"]),
                    "tts_secondary_voice": tts_cfg.get("secondary_voice", base["tts_secondary_voice"]),
                    "tts_speaking_rate": float(tts_cfg.get("speaking_rate", base["tts_speaking_rate"])),
                    "enable_procedural_music": bool(
                        bgm_cfg.get("procedural_music_enabled", base["enable_procedural_music"])
                    ),
                    "enable_sfx_library": bool(audio_cfg.get("enable_sfx_library", base["enable_sfx_library"])),
                    "enable_ambient_bed": bool(audio_cfg.get("enable_ambient_bed", base["enable_ambient_bed"])),
                    "enable_intro_outro": bool(intro_cfg.get("enabled", base["enable_intro_outro"])),
                    "enable_bgm": bool(bgm_cfg.get("enabled", base["enable_bgm"])),
                    "bgm_library_mode": bgm_cfg.get("library_mode", base["bgm_library_mode"]),
                    "defer_svg_to_master": bool(
                        image_cfg.get("defer_svg_to_master", base["defer_svg_to_master"])
                    ),
                    "translated_word_pop": bool(
                        (dumped.get("subtitles", {}) or {}).get(
                            "translated_word_pop", base["translated_word_pop"]
                        )
                    ),
                    "enable_sam": bool(sam_cfg.get("enabled", base["enable_sam"])),
                    "batch_api_mode": bool(exec_cfg.get("batch_api_mode", base["batch_api_mode"])),
                    "max_run_usd": (
                        float(budget_cfg["max_run_usd"])
                        if budget_cfg.get("max_run_usd") is not None
                        else base["max_run_usd"]
                    ),
                })
        except (AttributeError, TypeError, ValueError):
            pass

        return base

    # ---- Run Lifecycle ----

    def create_run(
        self,
        topic: str,
        verbatim_mode: bool = False,
        requested_parts: Optional[int] = None,
        harness: str = "adk",
        input_folder: Optional[str] = None,
        uploaded_files: Optional[List[str]] = None,
        config_overrides: Optional[Dict[str, Any]] = None,
        output_base_dir: Optional[str] = None,
    ) -> StoryboardRun:
        run_id = f"run_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}"
        run = StoryboardRun(
            run_id=run_id,
            topic=topic,
            verbatim_mode=verbatim_mode,
            requested_parts=requested_parts,
            harness=harness,
            input_folder=input_folder,
            uploaded_files=uploaded_files,
            config_overrides=config_overrides,
            output_base_dir=output_base_dir or self.output_base_dir,
        )
        self.runs[run_id] = run
        return run

    def get_run(self, run_id: str) -> Optional[StoryboardRun]:
        return self.runs.get(run_id)

    def list_runs(self) -> List[dict]:
        return [r.to_dict() for r in sorted(self.runs.values(), key=lambda x: x.created_at, reverse=True)]

    # ---- Pure Read-Only History & Cost Loading ----

    def list_history_folders(self, output_base_dir: Optional[str] = None) -> List[dict]:
        """Scans output directory read-only to list previous runs (skips internal _uploads and dot dirs)."""
        base_dir = output_base_dir or self.output_base_dir
        if not os.path.exists(base_dir):
            return []

        history = []
        for entry_name in sorted(os.listdir(base_dir), reverse=True):
            if entry_name.startswith(".") or entry_name.startswith("_"):
                continue
            full_p = os.path.join(base_dir, entry_name)
            if not os.path.isdir(full_p):
                continue

            try:
                files = [f for f in os.listdir(full_p) if os.path.isfile(os.path.join(full_p, f))]
            except OSError:
                continue

            subtitled_masters = [f for f in files if f.startswith("master_subtitled_") and f.endswith(".mp4")]
            clean_master = "master_clean.mp4" if "master_clean.mp4" in files else None
            legacy_masters = [
                f for f in files
                if "master" in f and f.endswith(".mp4") and not f.startswith("part_") and f != "master_clean.mp4"
            ]
            best_master = (subtitled_masters[0] if subtitled_masters else None) or (
                legacy_masters[0] if legacy_masters else clean_master
            )

            part_files = [f for f in files if f.startswith("part_") and f.endswith(".mp4")]
            grid_files = [
                f for f in files
                if (f.startswith("gen_image_") or f.startswith("grid_"))
                and f.endswith((".png", ".jpg", ".jpeg", ".webp"))
            ]

            manifest = _safe_read_json(os.path.join(full_p, "manifest.json"))
            cost_report = _safe_read_json(os.path.join(full_p, "cost_report.json"))
            has_transcript = os.path.isfile(os.path.join(full_p, "transcript.json"))

            total_cost_usd = None
            if isinstance(cost_report, dict):
                val = cost_report.get(
                    "total_usd",
                    cost_report.get("total_cost_usd", cost_report.get("estimated_cost_usd")),
                )
                if val is not None:
                    try:
                        total_cost_usd = round(float(val), 4)
                    except (TypeError, ValueError):
                        pass

            history.append({
                "folder_name": entry_name,
                "created_time": os.path.getctime(full_p),
                "total_files": len(files),
                "has_final_movie": best_master is not None,
                "final_movie_url": f"/output/{entry_name}/{best_master}" if best_master else None,
                "has_clean_master": clean_master is not None,
                "clean_master_url": f"/output/{entry_name}/{clean_master}" if clean_master else None,
                "has_transcript": has_transcript,
                "has_manifest": isinstance(manifest, dict),
                "has_cost_report": isinstance(cost_report, dict),
                "total_cost_usd": total_cost_usd,
                "title": (manifest.get("title") or manifest.get("topic")) if isinstance(manifest, dict) else None,
                "language": manifest.get("language") if isinstance(manifest, dict) else None,
                "parts_count": len(part_files),
                "grid_count": len(grid_files),
            })
        return history

    def load_history_folder(self, folder_name: str, output_base_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Pure read-only history loader for GET /api/history/{folder_name}.
        - Validates `folder_name` strictly inside `output_base_dir` (raises PathTraversalError).
        - Raises FileNotFoundError if folder does not exist.
        - Reads manifest.json, cost_report.json, transcript.json summary, and categorizes media files
          WITHOUT creating runs, creating directories, or mutating GLOBAL_OUTPUT_DIR.
        """
        base_dir = output_base_dir or self.output_base_dir
        target_dir = resolve_safe_output_path(folder_name, base_dir=base_dir)
        if not os.path.exists(target_dir) or not os.path.isdir(target_dir):
            raise FileNotFoundError(f"Folder '{folder_name}' not found.")

        assets: List[Dict[str, Any]] = []
        languages: set = set()
        clean_master_url: Optional[str] = None
        final_movie_url: Optional[str] = None

        for fname in sorted(os.listdir(target_dir)):
            fpath = os.path.join(target_dir, fname)
            if not os.path.isfile(fpath):
                continue
            try:
                size = os.path.getsize(fpath)
            except OSError:
                continue

            cat_info = categorize_output_file(
                fname=fname,
                fpath=fpath,
                size=size,
                folder_slug=folder_name,
            )
            assets.append(cat_info)

            if cat_info.get("language"):
                languages.add(cat_info["language"])
            if cat_info["category"] == "master_clean":
                clean_master_url = cat_info["url"]
            elif cat_info["category"] == "master_movie" and final_movie_url is None:
                final_movie_url = cat_info["url"]

        if final_movie_url is None:
            final_movie_url = clean_master_url

        manifest_data = _safe_read_json(os.path.join(target_dir, "manifest.json"))
        raw_cost = _safe_read_json(os.path.join(target_dir, "cost_report.json"))
        cost_report = (
            _normalize_cost_report(
                raw_cost,
                run_id=folder_name,
                folder_name=folder_name,
                status="COMPLETED",
                source="cost_report.json",
            )
            if isinstance(raw_cost, dict)
            else None
        )

        transcript_raw = _safe_read_json(os.path.join(target_dir, "transcript.json"))
        transcript_summary = None
        if isinstance(transcript_raw, dict):
            transcript_summary = {
                "language": transcript_raw.get("language", "english"),
                "segments_count": len(transcript_raw.get("segments", []) or []),
                "words_count": len(transcript_raw.get("words", []) or []),
                "duration_seconds": transcript_raw.get("duration_seconds"),
            }
        elif isinstance(transcript_raw, list):
            transcript_summary = {
                "language": "english",
                "segments_count": len(transcript_raw),
                "words_count": 0,
            }

        return {
            "folder_name": folder_name,
            "total_files": len(assets),
            "assets": assets,
            "manifest": manifest_data,
            "cost_report": cost_report,
            "has_transcript": transcript_summary is not None,
            "transcript_summary": transcript_summary,
            "has_clean_master": clean_master_url is not None,
            "clean_master_url": clean_master_url,
            "final_movie_url": final_movie_url,
            "languages_available": sorted(languages),
        }

    def get_run_cost(self, run_id: str, output_base_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Returns live or final itemized cost breakdown for an active run_id or a historical folder.
        Validates non-active IDs against path traversal.
        """
        run = self.get_run(run_id)
        if run is not None:
            return run.get_cost_report()

        base_dir = output_base_dir or self.output_base_dir
        target_dir = resolve_safe_output_path(run_id, base_dir=base_dir)
        if not os.path.isdir(target_dir):
            raise FileNotFoundError(f"Run or folder '{run_id}' not found.")

        raw_cost = _safe_read_json(os.path.join(target_dir, "cost_report.json"))
        if isinstance(raw_cost, dict):
            return _normalize_cost_report(
                raw_cost,
                run_id=run_id,
                folder_name=run_id,
                status="COMPLETED",
                source="cost_report.json",
            )
        return _normalize_cost_report(
            None,
            run_id=run_id,
            folder_name=run_id,
            status="COMPLETED",
            source="none",
        )

    # ---- ADK Agent & Runner Adapter Hooks ----

    def _build_director_agent(self, run: StoryboardRun):
        """
        Clean adapter hook for creating the ADK 2.11 Director Agent.
        Compatible with both Wave-1 zero-arg `create_director_agent()` and Wave-2
        config/context-aware signatures.
        """
        factory = self.director_agent_factory or create_director_agent
        try:
            sig = inspect.signature(factory)
            kwargs: Dict[str, Any] = {}
            if "run_context" in sig.parameters and run.run_context is not None:
                kwargs["run_context"] = run.run_context
            if "config" in sig.parameters:
                kwargs["config"] = (
                    getattr(run.run_context, "config", None)
                    or _load_core_config(run.config_overrides)
                )
            if "config_overrides" in sig.parameters:
                kwargs["config_overrides"] = run.config_overrides
            if "output_dir" in sig.parameters:
                kwargs["output_dir"] = run.output_dir
            if "cost_ledger" in sig.parameters and run.cost_ledger is not None:
                kwargs["cost_ledger"] = run.cost_ledger
            return factory(**kwargs)
        except (TypeError, ValueError):
            return factory()

    def _build_runner(self, run: StoryboardRun, agent: Any) -> Runner:
        """
        Builds an ADK Runner and automatically attaches `core.cost_engine.CostTrackingPlugin`
        when both the plugin and Runner `plugins` parameter are available.
        """
        runner_kwargs: Dict[str, Any] = {
            "agent": agent,
            "session_service": run.session_service,
            "app_name": "storyboard_agent",
        }

        try:
            sig = inspect.signature(Runner.__init__)
            if "plugins" in sig.parameters:
                if run.run_context is not None and hasattr(run.run_context, "create_cost_plugin"):
                    runner_kwargs["plugins"] = [run.run_context.create_cost_plugin(auto_persist=True)]
        except (TypeError, ValueError, AttributeError):
            pass

        return Runner(**runner_kwargs)

    # ---- Antigravity (AGY) Native Harness Launcher & Live Poller ----

    async def start_agy_run(self, run: StoryboardRun):
        """
        Launches a native Antigravity conversation via `web.agy_bridge` (`CreateConversation`),
        tracks its `conversation_id`, streams live `GetConversation` status & output folder
        updates over SSE, and guarantees `watcher.stop()` in `try/finally`.
        """
        run.status = "PLANNING"
        run.broadcast("status_change", {"status": "PLANNING", "harness": "agy"})
        run.log(
            f"Launching Antigravity (AGY $0 LLM) session for: '{run.topic}'",
            author="AGYBridge",
            level="info",
        )
        run.log(f"Per-run output folder created: {run.output_dir}", author="AGYBridge")

        await run.watcher.start()

        try:
            launched = await asyncio.to_thread(
                agy_bridge.launch_agy_conversation,
                topic=run.topic,
                output_dir=run.output_dir,
                verbatim_mode=run.verbatim_mode,
                requested_parts=run.requested_parts,
                input_folder=run.input_folder,
                uploaded_files=run.uploaded_files,
                config_overrides=run.config_overrides,
            )

            run.agy_conversation_id = launched["conversation_id"]
            run.agy_conversation_state = launched.get("run_state") or "RUN_STATE_RUNNING"
            run.agy_conversation_summary = launched.get("summary") or launched.get("title") or ""
            run.agy_conversation_link = launched.get("conversation_link")

            run.log(
                f"Antigravity conversation started: {run.agy_conversation_id} "
                f"(state: {run.agy_conversation_state})",
                author="AGYBridge",
                level="success",
            )
            run.broadcast("agy_conversation_started", {
                "run_id": run.run_id,
                "harness": "agy",
                "conversation_id": run.agy_conversation_id,
                "run_state": run.agy_conversation_state,
                "summary": run.agy_conversation_summary,
                "conversation_link": run.agy_conversation_link,
            })

            run.status = "PRODUCING_VIDEO"
            run.broadcast("status_change", {
                "status": "PRODUCING_VIDEO",
                "harness": "agy",
                "conversation_id": run.agy_conversation_id,
            })

            last_state = run.agy_conversation_state
            last_summary = run.agy_conversation_summary
            poll_count = 0

            while run.status not in ("CANCELLED", "COMPLETED", "FAILED") and poll_count < self.agy_max_poll_iterations:
                poll_count += 1
                if self.agy_poll_interval_sec > 0:
                    await asyncio.sleep(self.agy_poll_interval_sec)
                if run.status == "CANCELLED":
                    break

                state_info = await asyncio.to_thread(
                    agy_bridge.get_agy_conversation_state,
                    run.agy_conversation_id,
                )
                cur_state = state_info.get("run_state") or ""
                cur_summary = state_info.get("summary") or ""
                run.agy_conversation_state = cur_state
                if cur_summary:
                    run.agy_conversation_summary = cur_summary

                if cur_state != last_state or cur_summary != last_summary:
                    last_state = cur_state
                    last_summary = cur_summary
                    run.log(
                        f"AGY Conversation {run.agy_conversation_id}: {cur_state}"
                        + (f" — {cur_summary}" if cur_summary else ""),
                        author="AGYBridge",
                    )
                    run.broadcast("agy_state_update", {
                        "run_id": run.run_id,
                        "conversation_id": run.agy_conversation_id,
                        "run_state": cur_state,
                        "summary": cur_summary,
                        "conversation_link": run.agy_conversation_link,
                    })

                if cur_state == "RUN_STATE_IDLE":
                    break
                if cur_state == "RUN_STATE_CANCELLING":
                    run.status = "CANCELLED"
                    run.broadcast("status_change", {"status": "CANCELLED"})
                    break

            if run.status != "CANCELLED":
                try:
                    run.watcher.scan_folder()
                except OSError:
                    pass
                manifest_data = _safe_read_json(os.path.join(run.output_dir, "manifest.json"))
                manifest_status = (
                    str(manifest_data.get("status", "")).lower()
                    if isinstance(manifest_data, dict)
                    else ""
                )
                if manifest_status in ("awaiting_approval", "planning"):
                    run.status = "AWAITING_APPROVAL"
                    run.log(
                        "Antigravity session paused for HITL plan confirmation in Antigravity.",
                        author="AGYBridge",
                        level="warning",
                    )
                    run.broadcast("status_change", {
                        "status": "AWAITING_APPROVAL",
                        "harness": "agy",
                        "conversation_id": run.agy_conversation_id,
                    })
                else:
                    cost_report = run.get_cost_report()
                    run.status = "COMPLETED"
                    run.log(
                        f"Antigravity session idle (conversation: {run.agy_conversation_id}).",
                        author="AGYBridge",
                        level="success",
                    )
                    run.broadcast("status_change", {
                        "status": "COMPLETED",
                        "harness": "agy",
                        "conversation_id": run.agy_conversation_id,
                        "final_movie_url": run.final_movie_url,
                        "cost_report": cost_report,
                    })

        except asyncio.CancelledError:
            run.status = "CANCELLED"
            run.log("Antigravity bridge run cancelled.", author="AGYBridge", level="warning")
            run.broadcast("status_change", {"status": "CANCELLED"})
            raise
        except Exception as exc:  # pylint: disable=broad-exception-caught
            run.error = str(exc)
            run.status = "FAILED"
            run.log(f"Antigravity bridge error: {exc}", author="AGYBridge", level="error")
            run.broadcast("status_change", {"status": "FAILED", "error": str(exc)})
        finally:
            try:
                run.watcher.scan_folder()
            except OSError:
                pass
            await run.watcher.stop()

    # ---- Turn 1: Planning & Grounding -> HITL Gate ----

    async def start_turn_1(self, run: StoryboardRun):
        """Executes Turn 1: Ingestion, Research, Story Architecture, and pauses at HITL Gate."""
        run.status = "PLANNING"
        run.broadcast("status_change", {"status": "PLANNING"})
        run.log(
            f"Starting Storyboard Run for: '{run.topic}' "
            f"(Parts: {run.requested_parts or 'Auto'}, Mode: {'Verbatim' if run.verbatim_mode else 'Creative'})"
        )
        run.log(f"Per-run output folder created: {run.output_dir}")

        await run.watcher.start()

        try:
            with _per_run_context_scope(run):
                director = self._build_director_agent(run)
                run.session_service = InMemorySessionService()
                run.runner = self._build_runner(run, director)

                init_state: Dict[str, Any] = {
                    "verbatim_mode": run.verbatim_mode,
                    "script_editable": not run.verbatim_mode,
                    "requested_parts": run.requested_parts,
                    "story_topic": run.topic,
                    "output_dir": run.output_dir,
                    "work_dir": run.work_dir,
                    "folder_name": run.folder_name,
                    "run_id": run.run_id,
                    "input_folder": run.input_folder,
                    "uploaded_files": list(run.uploaded_files),
                    "config_overrides": dict(run.config_overrides),
                }

                run.session = await run.session_service.create_session(
                    app_name="storyboard_agent",
                    user_id=f"web_user_{run.run_id}",
                    state=init_state,
                )

                p_desc = f"{run.requested_parts}-Part " if run.requested_parts else ""
                prompt_parts = [
                    f"Please produce a {p_desc}storyboard movie on: '{run.topic}'. "
                    f"Mode: {'verbatim' if run.verbatim_mode else 'creative'}."
                ]
                if run.input_folder:
                    prompt_parts.append(f"Local asset folder: {run.input_folder}")
                if run.uploaded_files:
                    prompt_parts.append(f"Attached local files: {', '.join(run.uploaded_files)}")
                agent_prompt = "\n".join(prompt_parts)

                user_content = types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=agent_prompt)],
                )

                run.log("Stage 1: Architecting screenplay and performing grounding search...", author="Director")

                paused_for_hitl = False
                hitl_msg = "Do you approve this screenplay to proceed with video generation?"

                async for event in run.runner.run_async(
                    session_id=run.session.id,
                    user_id=f"web_user_{run.run_id}",
                    new_message=user_content,
                ):
                    content = getattr(event, "content", None)
                    if content and content.parts:
                        for part in content.parts:
                            if getattr(part, "text", None):
                                run.log(part.text, author=event.author or "Agent")
                            if getattr(part, "function_call", None):
                                func_call = part.function_call
                                run.log(f"Executing tool: {func_call.name}", author=event.author or "AgentTool")
                                if "request_input" in func_call.name:
                                    paused_for_hitl = True
                                    if (
                                        hasattr(func_call, "args")
                                        and isinstance(func_call.args, dict)
                                        and "message" in func_call.args
                                    ):
                                        hitl_msg = func_call.args["message"]

                updated_session = await run.session_service.get_session(
                    app_name="storyboard_agent",
                    user_id=f"web_user_{run.run_id}",
                    session_id=run.session.id,
                )
                state = updated_session.state if updated_session else {}
                run.screenplay = state.get("storyboard_script", [])
                run.clarifying_questions = _extract_clarifying_questions(state)
                run.asset_plan = _build_asset_plan(
                    state=state,
                    screenplay=run.screenplay,
                    uploaded_files=run.uploaded_files,
                    input_folder=run.input_folder,
                )
                run.hitl_message = hitl_msg

                if paused_for_hitl:
                    run.revision_round = max(1, run.revision_round)
                    run.status = "AWAITING_APPROVAL"
                    run.log(
                        "Turn 1 Complete: Plan architected. Paused at Human-in-the-Loop review gate.",
                        author="Director",
                        level="warning",
                    )
                    run.broadcast("hitl_gate", {
                        "prompt_message": run.hitl_message,
                        "screenplay": run.screenplay,
                        "clarifying_questions": run.clarifying_questions,
                        "asset_plan": run.asset_plan,
                        "revision_round": run.revision_round,
                        "topic": run.topic,
                        "parts_count": len(run.screenplay),
                    })
                    run.broadcast("status_change", {"status": "AWAITING_APPROVAL"})
                else:
                    run.status = "COMPLETED"
                    run.broadcast("status_change", {"status": "COMPLETED"})

        except asyncio.CancelledError:
            run.status = "CANCELLED"
            run.log("Turn 1 cancelled.", author="System", level="warning")
            run.broadcast("status_change", {"status": "CANCELLED"})
            raise
        except Exception as exc:  # pylint: disable=broad-exception-caught
            err_str = f"Error during Turn 1 execution: {traceback.format_exc()}"
            run.error = err_str
            run.status = "FAILED"
            run.log(err_str, author="System", level="error")
            run.broadcast("status_change", {"status": "FAILED", "error": str(exc)})
        finally:
            try:
                run.watcher.scan_folder()
            except OSError:
                pass
            await run.watcher.stop()

    # ---- Multi-Turn HITL Revision Flow ----

    async def revise_run(
        self,
        run: StoryboardRun,
        feedback: str = "",
        answers: Optional[Dict[str, str]] = None,
        edited_screenplay: Optional[List[dict]] = None,
    ) -> Dict[str, Any]:
        """
        Multi-turn HITL revision handler:
        Forwards human revision feedback and clarifying-question answers to the active ADK session
        without approving production, returning the updated plan and re-pausing at AWAITING_APPROVAL.
        """
        if run.status != "AWAITING_APPROVAL":
            raise ValueError(f"Run {run.run_id} cannot be revised in state '{run.status}'.")

        run.status = "REVISING"
        run.broadcast("status_change", {"status": "REVISING"})

        clean_feedback = (feedback or "").strip()
        clean_answers = {str(k): str(v).strip() for k, v in (answers or {}).items() if str(v).strip()}

        revision_entry = {
            "round": run.revision_round + 1,
            "timestamp": datetime.datetime.now().isoformat(),
            "feedback": clean_feedback,
            "answers": clean_answers,
        }
        run.revision_history.append(revision_entry)

        if edited_screenplay and isinstance(edited_screenplay, list) and len(edited_screenplay) > 0:
            run.screenplay = edited_screenplay

        run.log(
            f"HITL Revision #{revision_entry['round']} requested: "
            f"{clean_feedback or '(clarifying answers / inline edits)'}",
            author="User",
            level="info",
        )

        await run.watcher.start()

        try:
            with _per_run_context_scope(run):
                if run.session is not None:
                    run.session.state["approved"] = False
                    run.session.state["hitl_revision_history"] = list(run.revision_history)
                    run.session.state["hitl_feedback"] = clean_feedback
                    if clean_answers:
                        existing_ans = dict(run.session.state.get("clarifying_answers") or {})
                        existing_ans.update(clean_answers)
                        run.session.state["clarifying_answers"] = existing_ans
                    if edited_screenplay and isinstance(edited_screenplay, list) and len(edited_screenplay) > 0:
                        run.session.state["storyboard_script"] = edited_screenplay

                msg_lines = ["REVISION REQUESTED (please revise the storyboard plan; do not start rendering):"]
                if clean_feedback:
                    msg_lines.append(f"Director Feedback: {clean_feedback}")
                if clean_answers:
                    msg_lines.append("Clarifying Question Answers:")
                    for q_key, ans in clean_answers.items():
                        msg_lines.append(f"- {q_key}: {ans}")
                revision_prompt = "\n".join(msg_lines)

                hitl_msg = (
                    "Plan revised based on your feedback. "
                    "Review the updated breakdown or request further changes."
                )

                if run.runner is not None and run.session is not None:
                    rev_content = types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=revision_prompt)],
                    )
                    async for event in run.runner.run_async(
                        session_id=run.session.id,
                        user_id=f"web_user_{run.run_id}",
                        new_message=rev_content,
                    ):
                        content = getattr(event, "content", None)
                        if content and content.parts:
                            for part in content.parts:
                                if getattr(part, "text", None):
                                    run.log(part.text, author=event.author or "Agent")
                                if getattr(part, "function_call", None):
                                    func_call = part.function_call
                                    run.log(f"Executing tool: {func_call.name}", author=event.author or "AgentTool")
                                    if (
                                        "request_input" in func_call.name
                                        and hasattr(func_call, "args")
                                        and isinstance(func_call.args, dict)
                                        and "message" in func_call.args
                                    ):
                                        hitl_msg = func_call.args["message"]

                    updated_session = await run.session_service.get_session(
                        app_name="storyboard_agent",
                        user_id=f"web_user_{run.run_id}",
                        session_id=run.session.id,
                    )
                    state = updated_session.state if updated_session else {}
                    if state.get("storyboard_script"):
                        run.screenplay = state["storyboard_script"]
                    run.clarifying_questions = _extract_clarifying_questions(state)
                    run.asset_plan = _build_asset_plan(
                        state=state,
                        screenplay=run.screenplay,
                        uploaded_files=run.uploaded_files,
                        input_folder=run.input_folder,
                    )

                run.revision_round = revision_entry["round"]
                run.hitl_message = hitl_msg
                run.status = "AWAITING_APPROVAL"

                gate_payload = {
                    "prompt_message": run.hitl_message,
                    "screenplay": run.screenplay,
                    "clarifying_questions": run.clarifying_questions,
                    "asset_plan": run.asset_plan,
                    "revision_round": run.revision_round,
                    "topic": run.topic,
                    "parts_count": len(run.screenplay),
                }
                run.log(
                    f"Revision #{run.revision_round} ready for Director review.",
                    author="Director",
                    level="warning",
                )
                run.broadcast("hitl_gate", gate_payload)
                run.broadcast("status_change", {"status": "AWAITING_APPROVAL"})
                return gate_payload

        except asyncio.CancelledError:
            run.status = "CANCELLED"
            run.log("Revision cancelled.", author="System", level="warning")
            run.broadcast("status_change", {"status": "CANCELLED"})
            raise
        except Exception as exc:  # pylint: disable=broad-exception-caught
            err_str = f"Error during HITL revision: {traceback.format_exc()}"
            run.error = err_str
            run.status = "FAILED"
            run.log(err_str, author="System", level="error")
            run.broadcast("status_change", {"status": "FAILED", "error": str(exc)})
            return {"error": str(exc)}
        finally:
            try:
                run.watcher.scan_folder()
            except OSError:
                pass
            await run.watcher.stop()

    # ---- Turn 2: Approval -> Production & Assembly ----

    async def approve_and_start_turn_2(
        self,
        run: StoryboardRun,
        user_approval_text: str = "",
        edited_screenplay: Optional[List[dict]] = None,
    ):
        """Executes Turn 2: User approval received -> Part production loop & Master movie assembly."""
        if run.status != "AWAITING_APPROVAL":
            raise ValueError(f"Run {run.run_id} is not waiting for approval (Current status: {run.status})")

        if edited_screenplay and isinstance(edited_screenplay, list) and len(edited_screenplay) > 0:
            run.screenplay = edited_screenplay
            if run.session:
                run.session.state["storyboard_script"] = edited_screenplay
                run.log(
                    f"Screenplay updated with {len(edited_screenplay)} director-revised parts.",
                    author="User",
                    level="info",
                )

        run.status = "PRODUCING_VIDEO"
        run.broadcast("status_change", {"status": "PRODUCING_VIDEO"})

        approval_message = (user_approval_text or "").strip() or "Approved. Proceed with video production and assembly."
        run.log(f"HITL Approval Confirmed: '{approval_message}'", author="User", level="success")
        run.log("Stage 2: Beginning multi-part video production & master assembly...", author="Director")

        await run.watcher.start()
        completed_parts_seen = set()

        try:
            with _per_run_context_scope(run):
                turn2_content = types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=approval_message)],
                )

                async for event in run.runner.run_async(
                    session_id=run.session.id,
                    user_id=f"web_user_{run.run_id}",
                    new_message=turn2_content,
                ):
                    content = getattr(event, "content", None)
                    if content and content.parts:
                        for part in content.parts:
                            if getattr(part, "text", None):
                                run.log(part.text, author=event.author or "Agent")
                            if getattr(part, "function_call", None):
                                func_call = part.function_call
                                run.log(f"Executing tool: {func_call.name}", author=event.author or "AgentTool")

                    if run.session_service and run.session:
                        updated_session = await run.session_service.get_session(
                            app_name="storyboard_agent",
                            user_id=f"web_user_{run.run_id}",
                            session_id=run.session.id,
                        )
                        state = updated_session.state
                        completed_list = state.get("completed_part_videos", [])

                        total_parts = (
                            len(run.screenplay)
                            or len(state.get("storyboard_script", []))
                            or (run.requested_parts or 1)
                        )
                        for p_num in range(1, total_parts + 1):
                            p_master = state.get(f"part_{p_num}_master_video")
                            is_part_done = (p_num <= len(completed_list)) or (p_master and os.path.exists(p_master))
                            if is_part_done and p_num not in completed_parts_seen:
                                completed_parts_seen.add(p_num)
                                part_summary = run.check_part_intermediate_outputs(p_num, state)
                                run.log(
                                    f"Part #{p_num} Complete! Checked state & folder: {part_summary['summary']}",
                                    author="Director",
                                    level="success",
                                )
                                run.broadcast("part_completed", {
                                    "part_number": p_num,
                                    "total_parts": total_parts,
                                    "part_summary": part_summary,
                                })

                updated_session = await run.session_service.get_session(
                    app_name="storyboard_agent",
                    user_id=f"web_user_{run.run_id}",
                    session_id=run.session.id,
                )
                final_state = updated_session.state if updated_session else {}
                final_total_parts = (
                    len(run.screenplay)
                    or len(final_state.get("storyboard_script", []))
                    or (run.requested_parts or len(completed_parts_seen) or 1)
                )
                for p_num in range(1, final_total_parts + 1):
                    if p_num not in completed_parts_seen:
                        part_summary = run.check_part_intermediate_outputs(p_num, final_state)
                        completed_parts_seen.add(p_num)
                        run.broadcast("part_completed", {
                            "part_number": p_num,
                            "total_parts": final_total_parts,
                            "part_summary": part_summary,
                        })

                master_path = (
                    final_state.get("final_movie_path")
                    or final_state.get("master_movie_path")
                    or final_state.get("master_subtitled_path")
                )

                if not master_path or not os.path.exists(master_path):
                    candidates = [
                        f for f in os.listdir(run.output_dir)
                        if "master" in f
                        and f.endswith(".mp4")
                        and not f.startswith("part_")
                        and f != "master_clean.mp4"
                    ]
                    if not candidates and os.path.isfile(os.path.join(run.output_dir, "master_clean.mp4")):
                        candidates = ["master_clean.mp4"]
                    if candidates:
                        master_path = os.path.join(run.output_dir, candidates[0])

                if master_path and os.path.exists(master_path):
                    dur = utils.get_video_duration(master_path)
                    run.final_movie_duration = dur
                    run.final_movie_url = f"/output/{run.folder_name}/{os.path.basename(master_path)}"
                    run.log(
                        f"Master Movie Generated: {os.path.basename(master_path)} ({dur:.1f}s)",
                        author="Director",
                        level="success",
                    )

                cost_report = run.get_cost_report()
                run.cost_summary = cost_report.get("summary_text") or tracker.get_summary_report()
                run.status = "COMPLETED"
                run.log("Storyboard Movie Production COMPLETE 100%!", author="Director", level="success")
                if run.cost_summary:
                    run.log(f"\n{run.cost_summary}", author="BudgetReport")

                run.broadcast("status_change", {
                    "status": "COMPLETED",
                    "final_movie_url": run.final_movie_url,
                    "duration": run.final_movie_duration,
                    "cost_summary": run.cost_summary,
                    "cost_report": cost_report,
                })

        except asyncio.CancelledError:
            run.status = "CANCELLED"
            run.log("Turn 2 production cancelled.", author="System", level="warning")
            run.broadcast("status_change", {"status": "CANCELLED"})
            raise
        except Exception as exc:  # pylint: disable=broad-exception-caught
            err_str = f"Error during Turn 2 production: {traceback.format_exc()}"
            run.error = err_str
            run.status = "FAILED"
            run.log(err_str, author="System", level="error")
            run.broadcast("status_change", {"status": "FAILED", "error": str(exc)})
        finally:
            try:
                run.watcher.scan_folder()
            except OSError:
                pass
            await run.watcher.stop()

    async def cancel_run(self, run: StoryboardRun):
        """Cancels an active run and guarantees its folder watcher is stopped."""
        run.status = "CANCELLED"
        run.log("Production halted by user request.", author="Director", level="warning")
        await run.watcher.stop()
        run.broadcast("status_change", {"status": "CANCELLED"})

    # ---- Translation Flow & TranslationAgent Adapter ----

    def _path_to_output_url(self, file_path: Optional[str], output_base_dir: Optional[str] = None) -> Optional[str]:
        if not file_path:
            return None
        base = Path(output_base_dir or self.output_base_dir).resolve()
        try:
            target = Path(file_path).resolve()
            rel = target.relative_to(base)
            return "/output/" + rel.as_posix()
        except ValueError:
            return None

    def create_translation_job(
        self,
        *,
        target_language: str,
        run_id: Optional[str] = None,
        folder_name: Optional[str] = None,
        video_path: Optional[str] = None,
        voice_name: Optional[str] = None,
        burn_subtitles: bool = True,
        output_base_dir: Optional[str] = None,
    ) -> TranslationJob:
        """
        Resolves translation target safely (active run, historical folder, or validated video path),
        preferring `master_clean.mp4` and existing `transcript.json` (0 re-transcription calls).
        """
        base_dir = output_base_dir or self.output_base_dir
        clean_lang = (target_language or "").strip()
        if not clean_lang:
            raise ValueError("target_language cannot be empty.")

        source_dir: Optional[str] = None
        source_folder: Optional[str] = None
        resolved_video: Optional[str] = None
        transcript_path: Optional[str] = None

        if run_id and run_id in self.runs:
            run = self.runs[run_id]
            source_dir = run.output_dir
            source_folder = run.folder_name
        elif folder_name or run_id:
            candidate_folder = folder_name or run_id
            source_dir = resolve_safe_output_path(candidate_folder, base_dir=base_dir)
            if not os.path.isdir(source_dir):
                raise FileNotFoundError(f"Run or folder '{candidate_folder}' not found.")
            source_folder = os.path.basename(source_dir)

        if video_path:
            resolved_video = resolve_safe_video_path(video_path, base_dir=base_dir)
            if not os.path.isfile(resolved_video):
                raise FileNotFoundError(f"Video file not found: '{video_path}'")
            if source_dir is None:
                source_dir = os.path.dirname(resolved_video)
                try:
                    rel = Path(source_dir).resolve().relative_to(Path(base_dir).resolve())
                    source_folder = rel.as_posix()
                except ValueError:
                    source_folder = None
        elif source_dir:
            clean_candidate = os.path.join(source_dir, "master_clean.mp4")
            if os.path.isfile(clean_candidate):
                resolved_video = clean_candidate
            else:
                mp4s = sorted(
                    f for f in os.listdir(source_dir)
                    if f.lower().endswith(".mp4") and os.path.isfile(os.path.join(source_dir, f))
                )
                masters = [f for f in mp4s if "master" in f and not f.startswith("part_")]
                chosen = masters[0] if masters else (mp4s[0] if mp4s else None)
                if chosen:
                    resolved_video = os.path.join(source_dir, chosen)

        if not resolved_video or not os.path.isfile(resolved_video):
            raise FileNotFoundError("No video file found to translate.")

        if source_dir:
            t_candidate = os.path.join(source_dir, "transcript.json")
            if os.path.isfile(t_candidate):
                transcript_path = t_candidate

        job_id = f"tr_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}"
        job = TranslationJob(
            job_id=job_id,
            target_language=clean_lang,
            source_video=resolved_video,
            source_folder=source_folder,
            transcript_path=transcript_path,
            voice_name=voice_name,
            burn_subtitles=burn_subtitles,
            output_dir=source_dir or os.path.dirname(resolved_video),
        )
        self.translations[job_id] = job
        return job

    def get_translation_job(self, job_id: str) -> Optional[TranslationJob]:
        return self.translations.get(job_id)

    def list_translations(self) -> List[Dict[str, Any]]:
        return [j.to_dict() for j in sorted(self.translations.values(), key=lambda x: x.created_at, reverse=True)]

    async def execute_translation(self, job: TranslationJob, output_base_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Adapter hook that runs the TranslationAgent workflow cleanly.
        Supports:
        1. Injected `self.translation_executor` (for testing / custom wiring)
        2. Wave-2 `agents.translation_agent` (`translate_video`, `run_translation`, or `create_translation_agent`)
        """
        job.status = "TRANSLATING"
        base_dir = output_base_dir or self.output_base_dir
        try:
            result: Any = None
            if self.translation_executor is not None:
                res = self.translation_executor(job)
                result = await res if inspect.isawaitable(res) else res
            else:
                result = await self._invoke_translation_agent(job)

            if isinstance(result, str):
                try:
                    result = json.loads(result)
                except ValueError:
                    result = {"output_video_path": result}

            if isinstance(result, dict):
                out_vid = (
                    result.get("output_video_path")
                    or result.get("video_path")
                    or result.get("master_subtitled_path")
                    or result.get("translated_video_path")
                )
                out_srt = result.get("subtitles_path") or result.get("srt_path")
                if out_vid:
                    job.output_video_path = out_vid
                    job.output_video_url = result.get("output_video_url") or self._path_to_output_url(out_vid, base_dir)
                if out_srt:
                    job.subtitles_path = out_srt
                    job.subtitles_url = result.get("subtitles_url") or self._path_to_output_url(out_srt, base_dir)
                if "reused_transcript" in result:
                    job.reused_transcript = bool(result["reused_transcript"])
                if result.get("cost_report"):
                    job.cost_report = result["cost_report"]
                job.notes = str(result.get("notes") or result.get("message") or "")

                if result.get("status") == "FAILED" or result.get("error"):
                    job.status = "FAILED"
                    job.error = str(result.get("error") or "Translation failed.")
                    return job.to_dict()

            job.status = "COMPLETED"
            return job.to_dict()

        except Exception as exc:  # pylint: disable=broad-exception-caught
            job.status = "FAILED"
            job.error = str(exc)
            return job.to_dict()

    async def _invoke_translation_agent(self, job: TranslationJob) -> Dict[str, Any]:
        """Dynamically binds to Wave-2 `agents.translation_agent` when available."""
        try:
            import agents.translation_agent as ta  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "TranslationAgent (agents.translation_agent) is not installed yet. "
                "It will become active automatically once Wave-2 agents land."
            ) from exc

        candidate_kwargs = {
            "source_video": job.source_video,
            "video_path": job.source_video,
            "source_folder": job.output_dir,
            "run_dir": job.output_dir,
            "output_dir": job.output_dir,
            "target_language": job.target_language,
            "transcript_path": job.transcript_path,
            "voice_name": job.voice_name,
            "burn_subtitles": job.burn_subtitles,
        }

        for fn_name in ("translate_video", "run_translation", "translate_run"):
            handler = getattr(ta, fn_name, None)
            if callable(handler):
                sig = inspect.signature(handler)
                filtered = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
                res = handler(**filtered)
                return await res if inspect.isawaitable(res) else res

        factory = getattr(ta, "create_translation_agent", None)
        if callable(factory):
            agent = factory()
            session_svc = InMemorySessionService()
            runner = Runner(agent=agent, session_service=session_svc, app_name="storyboard_translation")
            session = await session_svc.create_session(
                app_name="storyboard_translation",
                user_id=f"web_tr_{job.job_id}",
                state={
                    "output_dir": job.output_dir,
                    "source_video": job.source_video,
                    "transcript_path": job.transcript_path,
                    "target_language": job.target_language,
                    "voice_name": job.voice_name,
                    "burn_subtitles": job.burn_subtitles,
                },
            )
            prompt = f"Translate video '{job.source_video}' to {job.target_language}."
            msg = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
            async for _ in runner.run_async(
                session_id=session.id,
                user_id=f"web_tr_{job.job_id}",
                new_message=msg,
            ):
                pass
            final_session = await session_svc.get_session(
                app_name="storyboard_translation",
                user_id=f"web_tr_{job.job_id}",
                session_id=session.id,
            )
            final_state = final_session.state if final_session else {}
            return {
                "output_video_path": (
                    final_state.get("translated_video_path")
                    or final_state.get("master_subtitled_path")
                ),
                "subtitles_path": (
                    final_state.get("translated_subtitles_path")
                    or final_state.get("subtitles_path")
                ),
                "reused_transcript": bool(job.transcript_path),
            }

        raise RuntimeError("agents.translation_agent does not expose a recognized entrypoint.")


# Global service instance
service = RunnerService()
