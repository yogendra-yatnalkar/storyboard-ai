"""Non-LLM atomic media gateway shared by ``mcp_server.py`` and ``tool_cli.py``.

Provides all 21 strictly non-LLM operations (`sb_*`) so Antigravity (AGY) can
act natively as Director, Vision QA, Reference Selector, SAM Group Author,
Motion Director, Canvas 2D Coder, Music Composer, and Translator while delegating
deterministic local media rendering and billed media APIs (Nano Banana 3, SAM 3
Cloud Run, Gemini Omni 1.2 Flash, Gemini 3.8 Flash TTS, Gemini Transcribe 1,
opt-in Lyria) to the single shared ``storyboard-agent/core/`` + ``tools/`` codebase.

Architectural invariants:
- ZERO text/vision LLM API calls are ever made inside this module.
- Stateless ``run_dir`` hydration restores exact ``StoryboardConfig``,
  ``RunCostLedger`` events, and per-sub-scene video call caps from
  ``manifest.json`` + ``cost_report.json`` across every call.
- Hard budget guardrails (``enforce_hard_cap`` + ``max_run_usd``) are checked
  BEFORE every billed media API call.
- Secrets (``GEMINI_API_KEY``) are never logged or returned in any payload.
"""

from __future__ import annotations

import datetime
import json
import logging
import math
import os
import re
import subprocess
import uuid
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import cv2
import numpy as np
from dotenv import load_dotenv
from PIL import Image

from core.config import (
    StoryboardConfig,
    find_repo_root,
    load_config,
    normalize_language_name,
    resolve_project_path,
    resolve_target_language,
)
from core.cost_engine import BudgetExceededError, attribution_scope
from core.ingestion import (
    IngestionRequest,
    InputIngestionService,
    extract_video_audio_track,
)
from core.manifest import (
    CostReport,
    RunArtifacts,
    RunManifest,
    SceneManifestEntry,
    SubSceneManifestEntry,
    TranscriptDocument,
    TranscriptSegment,
    TranslationArtifact,
    atomic_write_json,
    cleanup_work_dir,
    load_cost_report,
    load_manifest,
    save_manifest,
    save_transcript,
)
from core.pricing_registry import PricingRegistry
from core.run_context import (
    RunContext,
    VideoCallLimitExceededError,
    create_run_context,
    run_context_scope,
)

logger = logging.getLogger(__name__)

_FORBIDDEN_JS_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bfetch\s*\(", re.IGNORECASE), "Forbidden network call: fetch()"),
    (re.compile(r"\bXMLHttpRequest\b", re.IGNORECASE), "Forbidden network API: XMLHttpRequest"),
    (re.compile(r"\bWebSocket\b", re.IGNORECASE), "Forbidden network API: WebSocket"),
    (re.compile(r"\beval\s*\(", re.IGNORECASE), "Forbidden dynamic execution: eval()"),
    (re.compile(r"\bnew\s+Function\s*\(", re.IGNORECASE), "Forbidden dynamic execution: new Function()"),
    (re.compile(r"\bwhile\s*\(\s*true\s*\)", re.IGNORECASE), "Forbidden infinite loop: while(true)"),
    (re.compile(r"\bfor\s*\(\s*;\s*;\s*\)", re.IGNORECASE), "Forbidden infinite loop: for(;;)"),
    (re.compile(r"\bimportScripts\s*\(", re.IGNORECASE), "Forbidden external loader: importScripts()"),
)


def load_environment_silently() -> None:
    """Silently load workspace and user-home ``.env`` files without printing secrets."""
    repo_root = find_repo_root()
    candidates = [
        repo_root / ".env",
        repo_root / "storyboard-agent" / ".env",
        Path.home() / ".env",
    ]
    for env_path in candidates:
        if env_path.is_file():
            load_dotenv(dotenv_path=env_path, override=False)


def _slugify(text: str, max_len: int = 40) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "storyboard").strip().lower()).strip("-")
    return (cleaned[:max_len].strip("-") or "storyboard")


def _build_offline_safe_pricing(cfg: StoryboardConfig) -> PricingRegistry:
    """Construct ``PricingRegistry`` honoring config without crashing when offline."""
    return PricingRegistry(pricing_config=cfg.pricing)


def _hydrate_run_context(
    run_dir: str,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Tuple[RunContext, RunManifest]:
    """Hydrate ``RunContext``, ``RunCostLedger``, and ``RunManifest`` from ``run_dir``."""
    load_environment_silently()
    root = Path(run_dir).resolve()
    manifest_path = root / "manifest.json"
    cost_path = root / "cost_report.json"

    if manifest_path.is_file():
        manifest = load_manifest(manifest_path)
    else:
        manifest = RunManifest(
            run_id=f"run_{uuid.uuid4().hex[:10]}",
            title=root.name,
            status="created",
        )

    base_cfg = load_config()
    snapshot_cfg = manifest.config_snapshot or {}
    # Extract only valid StoryboardConfig sections from config_snapshot (ignore planned_scenes, etc.)
    valid_sections = set(base_cfg.safe_dump().keys())
    cfg_patch: Dict[str, Any] = {
        key: val for key, val in snapshot_cfg.items() if key in valid_sections and isinstance(val, dict)
    }
    if cfg_patch:
        base_cfg = base_cfg.with_overrides(cfg_patch)
    if overrides:
        base_cfg = base_cfg.with_overrides(overrides)

    pricing_reg = _build_offline_safe_pricing(base_cfg)
    ctx = create_run_context(
        run_id=manifest.run_id,
        output_dir=root,
        config=base_cfg,
        explicit_target_language=manifest.target_language,
        pricing_registry=pricing_reg,
    )
    ctx.ensure_dirs()

    # Rehydrate prior cumulative CostEvents + per-subscene video call counts
    if cost_path.is_file():
        try:
            prior_report = load_cost_report(cost_path)
            ctx.ledger.load_events(prior_report.events)
            video_counts: Dict[str, int] = {}
            for event in prior_report.events:
                if event.modality == "video" and event.subscene_id:
                    sub_key = event.subscene_id
                    video_counts[sub_key] = video_counts.get(sub_key, 0) + 1
                    if (
                        event.scene_id
                        and not sub_key.startswith(f"{event.scene_id}_")
                        and not sub_key.startswith(f"{event.scene_id}:")
                    ):
                        scoped_key = f"{event.scene_id}:{sub_key}"
                        video_counts[scoped_key] = video_counts.get(scoped_key, 0) + 1
            if video_counts:
                ctx.load_video_call_counts(video_counts)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning("Could not hydrate prior cost_report.json at %s: %s", cost_path, exc)

    # Also honor video_motion_used flags recorded in manifest scenes
    manifest_vid_counts: Dict[str, int] = {}
    for scene in manifest.scenes:
        for sub in scene.subscenes:
            if sub.video_motion_used:
                manifest_vid_counts[sub.subscene_id] = max(
                    1, manifest_vid_counts.get(sub.subscene_id, 0)
                )
    if manifest_vid_counts:
        ctx.load_video_call_counts(manifest_vid_counts)

    return ctx, manifest


def _persist_cost_report(
    ctx: RunContext,
    video_duration_seconds: Optional[float] = None,
) -> CostReport:
    return ctx.ledger.save_report(ctx.cost_report_path, video_duration_seconds=video_duration_seconds)


def _remaining_budget(ctx: RunContext) -> Optional[float]:
    cap = ctx.config.budget.max_run_usd
    if cap is None:
        return None
    return round(max(0.0, float(cap) - ctx.ledger.total_cost_usd), 6)


def _normalize_image_to_rgb_png(
    image_path: str,
    output_dir: str,
    max_dim: int = 1024,
) -> Optional[str]:
    """Normalize any image (including .webp, RGBA, CMYK, P) into crisp RGB PNG."""
    try:
        from tools.grid_panel_tool import normalize_reference_image_to_png

        return normalize_reference_image_to_png(image_path, output_dir=output_dir, max_dim=max_dim)
    except (ImportError, AttributeError):
        pass

    if not image_path or not os.path.isfile(image_path):
        return None
    try:
        with Image.open(image_path) as raw_img:
            img = raw_img.copy()
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            rgb = bg
        else:
            rgb = img.convert("RGB")
        if max(rgb.size) > max_dim:
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        os.makedirs(output_dir, exist_ok=True)
        stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(image_path).stem)[:40] or "ref"
        out_path = os.path.abspath(
            os.path.join(output_dir, f"{stem}_rgb_{uuid.uuid4().hex[:8]}.png")
        )
        rgb.save(out_path, format="PNG")
        return out_path
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("Skipping unreadable reference image '%s': %s", image_path, exc)
        return None


def _validate_canvas_js_code(js_code: str) -> Optional[str]:
    code = (js_code or "").strip()
    if not code:
        return "Empty Canvas 2D JavaScript code."
    if "renderFrame" not in code:
        return "Missing required `function renderFrame(ctx, t, duration, assets, SB)` definition."
    for pattern, reason in _FORBIDDEN_JS_PATTERNS:
        if pattern.search(code):
            return f"Pre-flight JS security/safety violation: {reason}"
    return None


def _probe_media_info(video_path: str) -> Dict[str, Any]:
    """Run ``ffprobe`` returning width, height, fps, codec, durations, and A/V parity."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"error": proc.stderr.strip() or "ffprobe failed"}

    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), {})

    fps = 0.0
    r_rate = str(v_stream.get("r_frame_rate") or "0/1")
    if "/" in r_rate:
        num, den = r_rate.split("/", 1)
        if float(den) > 0:
            fps = round(float(num) / float(den), 3)
    elif r_rate:
        fps = float(r_rate)

    v_dur = float(v_stream.get("duration") or fmt.get("duration") or 0.0)
    a_dur = float(a_stream.get("duration") or 0.0) if a_stream else 0.0
    parity = round(abs(v_dur - a_dur), 4) if a_stream else 0.0

    return {
        "width": int(v_stream.get("width") or 0),
        "height": int(v_stream.get("height") or 0),
        "fps": fps,
        "video_codec": str(v_stream.get("codec_name") or ""),
        "pix_fmt": str(v_stream.get("pix_fmt") or ""),
        "audio_codec": str(a_stream.get("codec_name") or "") if a_stream else "",
        "audio_sample_rate": int(a_stream.get("sample_rate") or 0) if a_stream else 0,
        "video_duration_sec": round(v_dur, 4),
        "audio_duration_sec": round(a_dur, 4),
        "av_parity_sec": parity,
        "size_bytes": int(fmt.get("size") or (os.path.getsize(video_path) if os.path.isfile(video_path) else 0)),
    }


def _detect_volume_stats(video_path: str) -> Dict[str, Optional[float]]:
    """Run FFmpeg ``volumedetect`` returning ``mean_volume_db`` and ``max_volume_db``."""
    null_sink = "NUL" if os.name == "nt" else "/dev/null"
    cmd = [
        "ffmpeg",
        "-v",
        "info",
        "-i",
        str(video_path),
        "-af",
        "volumedetect",
        "-vn",
        "-f",
        "null",
        null_sink,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    stderr = proc.stderr or ""
    mean_match = re.search(r"mean_volume:\s*([+-]?[0-9]+(?:\.[0-9]+)?)\s*dB", stderr)
    max_match = re.search(r"max_volume:\s*([+-]?[0-9]+(?:\.[0-9]+)?)\s*dB", stderr)
    return {
        "mean_volume_db": float(mean_match.group(1)) if mean_match else None,
        "max_volume_db": float(max_match.group(1)) if max_match else None,
    }


def _compute_canvas_motion_and_preview(
    video_path: str,
    panel_image_path: str,
    work_dir: str,
) -> Tuple[float, float, Optional[str]]:
    """Compute OpenCV motion score, ``t=0`` absdiff vs panel, and save mid-clip PNG preview."""
    if not video_path or not os.path.isfile(video_path):
        return 0.0, 0.0, None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0.0, 0.0, None

    frames: List[np.ndarray] = []
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        step = max(1, int(round(fps * 0.5)))
        idx = 0
        mid_frame: Optional[np.ndarray] = None
        mid_target = max(0, total_frames // 2)
        first_frame: Optional[np.ndarray] = None

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx == 0:
                first_frame = frame.copy()
            if idx == mid_target:
                mid_frame = frame.copy()
            if idx % step == 0:
                frames.append(frame.copy())
            idx += 1
    finally:
        cap.release()

    deltas: List[float] = []
    for i in range(1, len(frames)):
        diff = cv2.absdiff(frames[i - 1], frames[i])
        deltas.append(float(np.mean(diff)))
    mean_delta = round(sum(deltas) / len(deltas), 4) if deltas else 0.0

    t0_absdiff = 0.0
    if first_frame is not None and panel_image_path and os.path.isfile(panel_image_path):
        panel_bgr = cv2.imread(panel_image_path, cv2.IMREAD_COLOR)
        if panel_bgr is not None:
            if panel_bgr.shape[:2] != first_frame.shape[:2]:
                panel_bgr = cv2.resize(
                    panel_bgr,
                    (first_frame.shape[1], first_frame.shape[0]),
                    interpolation=cv2.INTER_AREA,
                )
            t0_absdiff = round(float(np.mean(cv2.absdiff(first_frame, panel_bgr))), 4)

    preview_path: Optional[str] = None
    chosen = mid_frame if mid_frame is not None else (frames[-1] if frames else first_frame)
    if chosen is not None:
        os.makedirs(work_dir, exist_ok=True)
        preview_path = os.path.abspath(
            os.path.join(work_dir, f"canvas_preview_{uuid.uuid4().hex[:8]}.png")
        )
        cv2.imwrite(preview_path, chosen)

    return mean_delta, t0_absdiff, preview_path


def _write_silence_wav(path: str, duration_sec: float, sample_rate: int = 44100) -> str:
    n_frames = max(1, int(round(max(0.02, duration_sec) * sample_rate)))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    wav_writer: Any = wave.open(path, "wb")
    with wav_writer:
        wav_writer.setnchannels(1)
        wav_writer.setsampwidth(2)
        wav_writer.setframerate(sample_rate)
        wav_writer.writeframes(b"\x00\x00" * n_frames)
    return path


# ---------------------------------------------------------------------------
# 1..5: Session & Governance Operations
# ---------------------------------------------------------------------------


def sb_init_run(
    title: str = "",
    topic: str = "",
    run_dir: Optional[str] = None,
    output_base_dir: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
    user_instruction: str = "",
    explicit_target_language: Optional[str] = None,
    max_run_usd: Optional[float] = None,
    enforce_hard_cap: Optional[bool] = None,
) -> Dict[str, Any]:
    """Allocate a dated run directory, initialize manifest + cost report, and ensure SFX library."""
    load_environment_silently()
    merged_overrides: Dict[str, Any] = dict(overrides or {})
    if max_run_usd is not None:
        merged_overrides["budget.max_run_usd"] = float(max_run_usd)
    if enforce_hard_cap is not None:
        merged_overrides["budget.enforce_hard_cap"] = bool(enforce_hard_cap)

    cfg = load_config(overrides=merged_overrides or None)
    base_dir = Path(output_base_dir or cfg.execution.output_dir)
    if run_dir:
        resolved_dir = Path(run_dir).resolve()
    else:
        stamp = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        slug = _slugify(title or topic or user_instruction or "storyboard")
        resolved_dir = (base_dir / f"{stamp}-{slug}").resolve()

    pricing_reg = _build_offline_safe_pricing(cfg)
    ctx = create_run_context(
        output_dir=resolved_dir,
        config=cfg,
        user_instruction=user_instruction or topic or title,
        explicit_target_language=explicit_target_language,
        pricing_registry=pricing_reg,
    )
    ctx.ensure_dirs()

    from tools.sfx_library_tool import ensure_sfx_library

    sfx_manifest = ensure_sfx_library(library_dir=cfg.audio.sfx_library_dir)

    manifest = RunManifest(
        run_id=ctx.run_id,
        title=title or topic or resolved_dir.name,
        status="created",
        source_language=cfg.language.default_language,
        target_language=ctx.target_language,
        config_snapshot=cfg.safe_dump(),
        artifacts=RunArtifacts(
            manifest_path=str(ctx.manifest_path),
            cost_report_path=str(ctx.cost_report_path),
        ),
    )
    save_manifest(manifest, ctx.manifest_path)
    _persist_cost_report(ctx)

    # Compact live unit-rate summary for AGY upfront budgeting
    neon_r = pricing_reg.resolve_rate(cfg.models.director).rates
    nb3_r = pricing_reg.resolve_rate(cfg.models.image_gen).rates
    omni_r = pricing_reg.resolve_rate(cfg.models.video_gen).rates
    tts_r = pricing_reg.resolve_rate(cfg.models.tts).rates
    tr_r = pricing_reg.resolve_rate(cfg.models.transcribe).rates

    return {
        "status": "ok",
        "run_id": ctx.run_id,
        "run_dir": str(ctx.output_dir),
        "work_dir": str(ctx.work_dir),
        "target_language": ctx.target_language,
        "manifest_path": str(ctx.manifest_path),
        "cost_report_path": str(ctx.cost_report_path),
        "sfx_library_dir": str(sfx_manifest.get("library_dir", cfg.audio.sfx_library_dir)),
        "config_summary": {
            "grid_layout": cfg.image_gen.grid_layout,
            "panels_per_scene": cfg.image_gen.panels_per_scene,
            "zero_text_in_image_gen": cfg.image_gen.zero_text_in_image_gen,
            "svg_overlay_stage": cfg.image_gen.svg_overlay_stage,
            "defer_svg_to_master": cfg.image_gen.defer_svg_to_master,
            "video_scope": cfg.video_gen.scope,
            "hero_resolution": cfg.video_gen.hero_resolution,
            "action_resolution": cfg.video_gen.action_resolution,
            "max_omni_ratio": cfg.video_gen.max_omni_ratio,
            "max_hero_clips_per_video": cfg.video_gen.max_hero_clips_per_video,
            "max_action_clips_per_video": cfg.video_gen.max_action_clips_per_video,
            "guarantee_opening_hook_omni": cfg.video_gen.guarantee_opening_hook_omni,
            "liveliness_model": cfg.liveliness.model,
            "dual_voice_enabled": cfg.tts.dual_voice_enabled,
            "voice": cfg.tts.voice,
            "secondary_voice": cfg.tts.secondary_voice,
            "speaking_rate": cfg.tts.speaking_rate,
            "bgm_enabled": cfg.bgm.enabled,
            "bgm_library_mode": cfg.bgm.library_mode,
            "procedural_music_enabled": cfg.bgm.procedural_music_enabled,
            "procedural_music_volume_db": cfg.bgm.procedural_music_volume_db,
            "music_library_dir": cfg.bgm.music_library_dir,
            "translated_word_pop": cfg.subtitles.translated_word_pop,
            "intro_outro_enabled": cfg.intro_outro.enabled,
            "max_run_usd": cfg.budget.max_run_usd,
            "enforce_hard_cap": cfg.budget.enforce_hard_cap,
            "fps": cfg.execution.fps,
        },
        "pricing_rates_usd": {
            "pricing_source": pricing_reg.source,
            "grid_2k": nb3_r.per_image_usd.get("2K", 0.0504),
            "omni_360p_per_sec": omni_r.per_video_second_usd.get("360p", 0.023172),
            "omni_720p_per_sec": omni_r.per_video_second_usd.get("720p", 0.069504),
            "tts_per_sec": tts_r.per_audio_second_usd,
            "transcribe_per_sec": tr_r.per_audio_second_usd,
            "sam3_gpu_per_sec": pricing_reg.get_sam3_gpu_per_second_usd(),
            "director_input_per_1m": neon_r.input_per_1m_usd,
        },
    }


def sb_ingest_assets(
    run_dir: str,
    user_prompt: str = "",
    file_paths: Optional[List[str]] = None,
    folder_paths: Optional[List[str]] = None,
    script_editable: Optional[bool] = None,
    audio_locked: Optional[bool] = None,
    video_intent: Optional[str] = None,
    explicit_language: Optional[str] = None,
    extract_pdf_images: bool = True,
) -> Dict[str, Any]:
    """Ingest user text, local images, native PDFs, DOCX, audio, video, or folders ($0.00)."""
    ctx, manifest = _hydrate_run_context(run_dir)
    service = InputIngestionService(default_work_dir=str(ctx.work_dir))
    req = IngestionRequest(
        user_prompt=user_prompt,
        file_paths=list(file_paths or []),
        folder_paths=list(folder_paths or []),
        script_editable=script_editable,
        audio_locked=audio_locked,
        video_intent=video_intent,  # type: ignore[arg-type]
        explicit_language=explicit_language,
        work_dir=str(ctx.work_dir),
        extract_pdf_images=extract_pdf_images,
    )
    with run_context_scope(ctx):
        res = service.ingest(req)

    target_lang = resolve_target_language(
        user_instruction=user_prompt,
        explicit_target=explicit_language or res.target_language,
        default_language=ctx.config.language.default_language,
    )
    native_docs = [doc.path for doc in res.native_documents]
    local_images = list(res.visual_references)
    master_audio_path = res.audio.normalized_path if res.audio is not None else None
    audio_dur = res.audio.duration_sec if res.audio is not None else 0.0
    video_paths = [res.video.source_path] if res.video is not None else []
    keyframes = list(res.video.keyframe_paths) if res.video is not None else []
    parsed_text = "\n\n".join(doc.text for doc in res.parsed_documents if doc.text)
    text_content = res.verbatim_text or parsed_text or res.user_prompt

    manifest.target_language = target_lang
    manifest.audio_locked = res.audio_locked
    manifest.script_editable = res.script_editable
    manifest.input_modalities = [res.modality.value]
    manifest.input_files = list(dict.fromkeys(list(file_paths or []) + native_docs + local_images))
    save_manifest(manifest, ctx.manifest_path)

    return {
        "status": "ok",
        "run_dir": str(ctx.output_dir),
        "primary_modality": res.modality.value,
        "detected_modalities": [res.modality.value],
        "target_language": target_lang,
        "script_editable": res.script_editable,
        "audio_locked": res.audio_locked,
        "text_content": text_content,
        "word_count": len((text_content or "").split()),
        "native_document_paths": native_docs,
        "local_image_paths": local_images,
        "master_audio_path": master_audio_path,
        "audio_duration_sec": round(float(audio_dur), 3),
        "video_paths": video_paths,
        "video_keyframes": keyframes,
        "folder_inventories": list(res.folder_inventories),
        "warnings": list(res.warnings),
    }


def _normalize_plan_payload(plan: Mapping[str, Any]) -> Dict[str, Any]:
    """Accept canonical ``ProductionPlan`` fields as well as ergonomic AGY aliases."""
    normalized = dict(plan)
    raw_scenes = normalized.get("scenes")
    if isinstance(raw_scenes, list):
        norm_scenes: List[Dict[str, Any]] = []
        for idx, raw_scene in enumerate(raw_scenes, start=1):
            scene_copy = dict(raw_scene)
            if "part_number" not in scene_copy:
                scene_copy["part_number"] = int(scene_copy.get("scene_number") or idx)
            if "title" not in scene_copy:
                scene_copy["title"] = str(
                    scene_copy.get("scene_title") or f"Scene {scene_copy['part_number']}"
                )
            raw_subs = scene_copy.get("subscenes")
            if isinstance(raw_subs, list):
                norm_subs: List[Dict[str, Any]] = []
                for sub_idx, raw_sub in enumerate(raw_subs, start=1):
                    sub_copy = dict(raw_sub)
                    if "subscene_number" not in sub_copy:
                        sub_copy["subscene_number"] = int(sub_copy.get("panel_number") or sub_idx)
                    if "narration" not in sub_copy:
                        sub_copy["narration"] = str(sub_copy.get("narration_beat") or "")
                    norm_subs.append(sub_copy)
                scene_copy["subscenes"] = norm_subs
            norm_scenes.append(scene_copy)
        normalized["scenes"] = norm_scenes
    return normalized


def _normalize_motion_plan_payload(motion_plan: Mapping[str, Any]) -> Dict[str, Any]:
    """Accept canonical ``MotionDirectivePlan`` fields as well as ``panel_number`` aliases."""
    normalized = dict(motion_plan)
    raw_decisions = normalized.get("decisions")
    if isinstance(raw_decisions, list):
        norm_decisions: List[Dict[str, Any]] = []
        for idx, raw_dec in enumerate(raw_decisions, start=1):
            dec_copy = dict(raw_dec)
            scene_num = int(dec_copy.get("scene_number") or dec_copy.get("part_number") or 1)
            sub_num = int(
                dec_copy.get("subscene_number") or dec_copy.get("panel_number") or idx
            )
            dec_copy["scene_number"] = scene_num
            dec_copy["subscene_number"] = sub_num
            if not dec_copy.get("subscene_id"):
                dec_copy["subscene_id"] = f"part_{scene_num}_sub_{sub_num}"
            norm_decisions.append(dec_copy)
        normalized["decisions"] = norm_decisions
    return normalized


def sb_save_plan(
    run_dir: str,
    plan: Dict[str, Any],
    motion_plan: Optional[Dict[str, Any]] = None,
    source_verbatim_text: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate ``ProductionPlan`` & ``MotionDirectivePlan``, enforce caps/verbatim locks, persist."""
    from agents.motion_director import (
        MotionDirectivePlan,
        annotate_scenes_with_motion_plan,
        plan_video_motion_tiers,
    )
    from agents.story_architect import ProductionPlan, assert_verbatim_fidelity

    ctx, manifest = _hydrate_run_context(run_dir)
    validated_plan = ProductionPlan.model_validate(_normalize_plan_payload(plan))

    if not validated_plan.script_editable and source_verbatim_text:
        all_beats = [
            sub.narration
            for scene in validated_plan.scenes
            for sub in scene.subscenes
        ]
        assert_verbatim_fidelity(source_verbatim_text, all_beats, context="sb_save_plan")

    raw_scenes = validated_plan.to_legacy_screenplay()
    warnings_list: List[str] = []

    if motion_plan is not None:
        validated_motion = MotionDirectivePlan.model_validate(
            _normalize_motion_plan_payload(motion_plan)
        )
        # Enforce configured Omni ratio & hard hero/action clip ceilings strictly
        total_subs = max(1, len(validated_motion.decisions))
        max_hero = ctx.config.video_gen.max_hero_clips_per_video
        max_action = ctx.config.video_gen.max_action_clips_per_video
        max_total_omni = int(math.floor(total_subs * ctx.config.video_gen.max_omni_ratio))
        if ctx.config.video_gen.scope == "agent_selective" and max_total_omni == 0 and total_subs >= 4:
            max_total_omni = 1

        hero_seen = 0
        action_seen = 0
        omni_seen = 0
        downshifted = False
        for dec in validated_motion.decisions:
            if dec.tier == "omni_hero":
                if (
                    not ctx.config.video_gen.enabled
                    or hero_seen >= max_hero
                    or (ctx.config.video_gen.scope == "agent_selective" and omni_seen >= max_total_omni)
                ):
                    dec.tier = "code_animation"
                    dec.resolution = None
                    dec.estimated_cost_usd = 0.0
                    dec.reason = f"{dec.reason} [capped to code_animation]".strip()
                    downshifted = True
                else:
                    hero_seen += 1
                    omni_seen += 1
            elif dec.tier == "omni_action":
                if (
                    not ctx.config.video_gen.enabled
                    or action_seen >= max_action
                    or (ctx.config.video_gen.scope == "agent_selective" and omni_seen >= max_total_omni)
                ):
                    dec.tier = "code_animation"
                    dec.resolution = None
                    dec.estimated_cost_usd = 0.0
                    dec.reason = f"{dec.reason} [capped to code_animation]".strip()
                    downshifted = True
                else:
                    action_seen += 1
                    omni_seen += 1

        validated_motion.hero_count = sum(1 for d in validated_motion.decisions if d.tier == "omni_hero")
        validated_motion.action_count = sum(1 for d in validated_motion.decisions if d.tier == "omni_action")
        validated_motion.code_count = sum(1 for d in validated_motion.decisions if d.tier == "code_animation")
        validated_motion.total_subscenes = len(validated_motion.decisions)
        validated_motion.omni_ratio = round(
            (validated_motion.hero_count + validated_motion.action_count) / total_subs, 4
        )
        if downshifted:
            validated_motion.budget_downshifted = True
            warnings_list.append("Some Omni clips were capped to code_animation per config limits.")
    else:
        validated_motion = plan_video_motion_tiers(
            raw_scenes,
            config=ctx.config,
            budget_remaining_usd=_remaining_budget(ctx),
        )

    annotated_scenes = annotate_scenes_with_motion_plan(raw_scenes, validated_motion)
    total_subscenes = sum(len(s.get("subscenes", [])) for s in annotated_scenes)

    # Estimate AGY-native out-of-pocket media API spend (0 LLM spend!)
    est_grids = len(annotated_scenes) * 0.0504
    est_video = validated_motion.estimated_video_cost_usd
    est_tts = (total_subscenes * 12.0) * ctx.pricing_registry.resolve_rate(
        ctx.config.models.tts
    ).rates.per_audio_second_usd
    est_transcribe = (total_subscenes * 24.0) * ctx.pricing_registry.resolve_rate(
        ctx.config.models.transcribe
    ).rates.per_audio_second_usd
    est_sam = total_subscenes * 3.0 * ctx.pricing_registry.get_sam3_gpu_per_second_usd()
    est_bgm = 0.08 if ctx.config.bgm.enabled else 0.0
    est_total = round(est_grids + est_video + est_tts + est_transcribe + est_sam + est_bgm, 4)

    manifest.title = validated_plan.title
    manifest.target_language = normalize_language_name(validated_plan.target_language)
    manifest.script_editable = validated_plan.script_editable
    manifest.audio_locked = validated_plan.audio_locked
    manifest.status = "awaiting_approval"
    manifest.total_scenes = len(annotated_scenes)
    manifest.total_subscenes = total_subscenes
    manifest.config_snapshot["planned_scenes"] = annotated_scenes
    manifest.config_snapshot["color_bible"] = validated_plan.color_bible.model_dump(mode="json")
    manifest.config_snapshot["motion_plan"] = validated_motion.model_dump(mode="json")
    manifest.config_snapshot["bgm_mood_prompt"] = validated_plan.bgm_mood_prompt
    manifest.scenes = [
        SceneManifestEntry(
            scene_id=f"scene_{int(sc.get('part_number') or sc.get('scene_number') or (idx + 1)):02d}",
            scene_number=int(sc.get("part_number") or sc.get("scene_number") or (idx + 1)),
            status="pending",
            narration=str(
                sc.get("narration")
                or " ".join(
                    str(sub.get("narration") or sub.get("narration_beat") or "").strip()
                    for sub in sc.get("subscenes", [])
                ).strip()
            ),
            subscenes=[
                SubSceneManifestEntry(
                    subscene_id=(
                        f"scene_{int(sc.get('part_number') or sc.get('scene_number') or (idx + 1)):02d}"
                        f"_sub_{int(sub.get('subscene_number') or sub.get('panel_number') or (j + 1)):02d}"
                    ),
                    panel_index=int(sub.get("subscene_number") or sub.get("panel_number") or (j + 1)),
                    narration_beat=str(sub.get("narration") or sub.get("narration_beat") or ""),
                    visual_description=str(sub.get("visual_description") or ""),
                )
                for j, sub in enumerate(sc.get("subscenes", []))
            ],
        )
        for idx, sc in enumerate(annotated_scenes)
    ]
    save_manifest(manifest, ctx.manifest_path)

    return {
        "status": "ok",
        "run_dir": str(ctx.output_dir),
        "manifest_path": str(ctx.manifest_path),
        "title": manifest.title,
        "target_language": manifest.target_language,
        "total_scenes": manifest.total_scenes,
        "total_subscenes": manifest.total_subscenes,
        "color_bible": manifest.config_snapshot["color_bible"],
        "motion_summary": {
            "scope": validated_motion.scope,
            "hero_count": validated_motion.hero_count,
            "action_count": validated_motion.action_count,
            "code_count": validated_motion.code_count,
            "omni_ratio": validated_motion.omni_ratio,
            "budget_downshifted": validated_motion.budget_downshifted,
        },
        "estimated_media_cost_usd": est_total,
        "estimated_breakdown_usd": {
            "grids_api_key": round(est_grids, 4),
            "omni_video": round(est_video, 4),
            "tts": round(est_tts, 4),
            "transcribe": round(est_transcribe, 4),
            "sam3_gpu": round(est_sam, 4),
            "bgm": round(est_bgm, 4),
            "llm_agy_native": 0.0,
        },
        "warnings": warnings_list,
    }


def sb_checkpoint_scene(
    run_dir: str,
    scene_number: int,
    status: str,
    scene_video_path: Optional[str] = None,
    audio_path: Optional[str] = None,
    grid_image_path: Optional[str] = None,
    reference_image_paths: Optional[List[str]] = None,
    duration_seconds: float = 0.0,
    narration: str = "",
    subscenes: Optional[List[Dict[str, Any]]] = None,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    """Atomically checkpoint a completed or failed scene entry in ``manifest.json``."""
    ctx, manifest = _hydrate_run_context(run_dir)
    scene_id = f"scene_{int(scene_number):02d}"

    existing = next((s for s in manifest.scenes if s.scene_number == int(scene_number)), None)
    sub_entries: List[SubSceneManifestEntry] = []
    if subscenes is not None:
        for idx, sub in enumerate(subscenes):
            sub_entries.append(
                SubSceneManifestEntry(
                    subscene_id=str(sub.get("subscene_id") or f"{scene_id}_sub_{idx + 1:02d}"),
                    panel_index=int(sub.get("panel_index") or sub.get("panel_number") or (idx + 1)),
                    narration_beat=str(sub.get("narration_beat") or ""),
                    visual_description=str(sub.get("visual_description") or ""),
                    panel_image_path=sub.get("panel_image_path"),
                    video_clip_path=sub.get("video_clip_path"),
                    video_motion_used=bool(sub.get("video_motion_used", False)),
                    duration_seconds=float(sub.get("duration_seconds") or 0.0),
                    text_overlay_applied=bool(sub.get("text_overlay_applied", False)),
                )
            )
    elif existing is not None:
        sub_entries = list(existing.subscenes)

    updated_entry = SceneManifestEntry(
        scene_id=scene_id,
        scene_number=int(scene_number),
        status=str(status),
        narration=narration or (existing.narration if existing else ""),
        audio_path=audio_path or (existing.audio_path if existing else None),
        grid_image_path=grid_image_path or (existing.grid_image_path if existing else None),
        scene_video_path=scene_video_path or (existing.scene_video_path if existing else None),
        reference_image_paths=list(
            reference_image_paths
            if reference_image_paths is not None
            else (existing.reference_image_paths if existing else [])
        ),
        duration_seconds=float(
            duration_seconds or (existing.duration_seconds if existing else 0.0)
        ),
        subscenes=sub_entries,
    )

    if existing is not None:
        manifest.scenes = [
            updated_entry if s.scene_number == int(scene_number) else s for s in manifest.scenes
        ]
    else:
        manifest.scenes.append(updated_entry)
        manifest.scenes.sort(key=lambda s: s.scene_number)

    if manifest.status in ("created", "planning", "awaiting_approval"):
        manifest.status = "producing"
    if error:
        manifest.error_message = error

    save_manifest(manifest, ctx.manifest_path)
    report = _persist_cost_report(ctx)

    completed_nums = sorted(
        s.scene_number
        for s in manifest.scenes
        if s.status == "completed" and s.scene_video_path
    )
    return {
        "status": "ok",
        "scene_id": scene_id,
        "scene_number": int(scene_number),
        "scene_status": updated_entry.status,
        "completed_scenes": completed_nums,
        "planned_scenes": manifest.total_scenes or len(manifest.scenes),
        "total_cost_usd": report.total_cost_usd,
    }


def sb_get_cost_report(run_dir: str) -> Dict[str, Any]:
    """Return itemized ``cost_report.json`` summary and remaining budget for ``run_dir``."""
    ctx, _manifest = _hydrate_run_context(run_dir)
    report = ctx.ledger.build_cost_report()
    return {
        "status": "ok",
        "run_id": report.run_id,
        "total_cost_usd": report.total_cost_usd,
        "remaining_budget_usd": _remaining_budget(ctx),
        "budget_status": report.budget_status.model_dump(mode="json"),
        "totals": report.totals.model_dump(mode="json"),
        "by_modality": {k: v.model_dump(mode="json") for k, v in report.by_modality.items()},
        "by_model": {k: v.model_dump(mode="json") for k, v in report.by_model.items()},
        "by_scene": {k: v.model_dump(mode="json") for k, v in report.by_scene.items()},
        "pricing_metadata": report.pricing_metadata,
        "cost_report_path": str(ctx.cost_report_path),
    }


# ---------------------------------------------------------------------------
# 6..10: Free Reference Search, Visual Grids & SAM 3 Segmentation
# ---------------------------------------------------------------------------


def sb_build_ref_contact_sheet(
    run_dir: str,
    query: str,
    max_candidates: int = 8,
    exclude_urls: Optional[List[str]] = None,
    grounding_urls: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run $0 free multi-engine image cascade & build numbered contact sheet (0 LLM calls)."""
    from tools import reference_search

    ctx, _manifest = _hydrate_run_context(run_dir)
    with run_context_scope(ctx):
        with attribution_scope(agent_name="agy_media_gateway"):
            if hasattr(reference_search, "build_reference_contact_sheet"):
                result = reference_search.build_reference_contact_sheet(
                    query=query,
                    output_dir=str(ctx.work_dir),
                    max_candidates=max_candidates,
                    config=ctx.config,
                    exclude_urls=set(exclude_urls) if exclude_urls else None,
                    grounding_urls=grounding_urls,
                )
            else:
                ctx.ledger.record_free_search(count=1, provider="multi_engine_contact_sheet")
                candidates = reference_search.search_reference_candidates(
                    query=query,
                    max_candidates=max_candidates,
                    exclude_urls=set(exclude_urls or []),
                    grounding_urls=grounding_urls,
                )
                thumbs = reference_search.fetch_thumbnails_concurrently(
                    candidates,
                    max_thumbnails=max_candidates,
                )
                sheet_path = os.path.abspath(
                    os.path.join(
                        str(ctx.work_dir),
                        f"contact_sheet_{_slugify(query, 24)}_{uuid.uuid4().hex[:8]}.png",
                    )
                )
                bundle = (
                    reference_search.build_contact_sheet(thumbs, output_path=sheet_path)
                    if thumbs
                    else None
                )
                result = {
                    "query": query,
                    "contact_sheet_path": bundle.saved_path if bundle else None,
                    "candidates": [
                        {
                            "index": t.index,
                            "url": t.candidate.image_url,
                            "title": t.candidate.title,
                            "width": t.candidate.width or t.thumb_width,
                            "height": t.candidate.height or t.thumb_height,
                            "source": t.candidate.engine,
                        }
                        for t in thumbs
                    ],
                }
            _persist_cost_report(ctx)

    return {
        "status": "ok" if result.get("contact_sheet_path") else "empty",
        "query": result.get("query", query),
        "contact_sheet_path": result.get("contact_sheet_path"),
        "candidate_count": len(result.get("candidates", [])),
        "candidates": result.get("candidates", []),
    }


def sb_download_selected_refs(
    run_dir: str,
    urls: List[str],
    query: str = "reference",
    max_references: Optional[int] = None,
) -> Dict[str, Any]:
    """Download AGY-selected reference URLs and normalize .webp/non-RGB into crisp RGB PNG."""
    from tools import reference_search

    ctx, _manifest = _hydrate_run_context(run_dir)
    cap = max(
        0,
        min(
            max_references if max_references is not None else ctx.config.reference_search.max_references,
            ctx.config.reference_search.max_references,
        ),
    )
    requested = [str(u).strip() for u in (urls or []) if str(u).strip()][:cap]
    downloaded: List[str] = []
    succeeded_urls: set[str] = set()

    with run_context_scope(ctx):
        if requested and hasattr(reference_search, "download_reference_images"):
            items = reference_search.download_reference_images(
                urls=requested,
                output_dir=str(ctx.work_dir),
                query=query,
                max_refs=cap,
            )
            for item in items:
                img_path = item.get("image_path")
                if not img_path:
                    continue
                norm = _normalize_image_to_rgb_png(str(img_path), output_dir=str(ctx.work_dir))
                if norm:
                    downloaded.append(norm)
                    if item.get("url"):
                        succeeded_urls.add(str(item["url"]))
        else:
            for url in requested:
                cand = reference_search.ReferenceCandidate(
                    image_url=url,
                    title=query,
                    engine="agy_selected",
                )
                downloaded_ref = reference_search.download_full_res_candidate(
                    cand,
                    query=query,
                    output_dir=str(ctx.work_dir),
                )
                if downloaded_ref is None or not downloaded_ref.image_path:
                    continue
                norm = _normalize_image_to_rgb_png(
                    downloaded_ref.image_path, output_dir=str(ctx.work_dir)
                )
                if norm:
                    downloaded.append(norm)
                    succeeded_urls.add(url)

    failed = [u for u in requested if u not in succeeded_urls]
    return {
        "status": "ok" if downloaded else "empty",
        "downloaded_paths": downloaded,
        "failed_urls": failed,
        "count": len(downloaded),
    }


def _normalize_grid_scene_plan(scene_plan: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize ``manifest.json`` ``planned_scenes`` dicts (``subscenes``/``title``/``synopsis``)
    into ``grid_panel_tool``'s expected ``panels`` + ``description`` shape.
    """
    normalized = dict(scene_plan or {})
    if not normalized.get("description") and not normalized.get("visual_setup"):
        title_str = str(normalized.get("title") or normalized.get("scene_title") or "").strip()
        synopsis_str = str(normalized.get("synopsis") or "").strip()
        combined = ": ".join(part for part in (title_str, synopsis_str) if part)
        if combined:
            normalized["description"] = combined

    if not normalized.get("panels") and isinstance(normalized.get("subscenes"), list):
        mapped_panels: List[Dict[str, Any]] = []
        for idx, raw_sub in enumerate(normalized["subscenes"], start=1):
            if isinstance(raw_sub, str):
                mapped_panels.append({"panel_number": idx, "visual_description": raw_sub})
            elif isinstance(raw_sub, Mapping):
                mapped_panels.append(
                    {
                        "panel_number": int(
                            raw_sub.get("panel_number") or raw_sub.get("subscene_number") or idx
                        ),
                        "visual_description": str(
                            raw_sub.get("visual_description") or raw_sub.get("description") or ""
                        ),
                        "selective_color_focus": raw_sub.get("selective_color_focus"),
                        "text_banner": raw_sub.get("text_banner") or raw_sub.get("text_overlay"),
                    }
                )
        if mapped_panels:
            normalized["panels"] = mapped_panels

    return normalized


def sb_generate_grid(
    run_dir: str,
    scene_plan: Dict[str, Any],
    scene_number: int = 1,
    reference_image_paths: Optional[List[str]] = None,
    color_bible: Optional[Dict[str, str]] = None,
    layout: Optional[str] = None,
    image_size: Optional[str] = None,
    style_override: Optional[str] = None,
    retry_drop_refs: bool = True,
) -> Dict[str, Any]:
    """Generate a zero-text 2K storyboard grid via Nano Banana 3 with automatic ref-drop retry."""
    from tools.grid_panel_tool import generate_storyboard_grid

    ctx, manifest = _hydrate_run_context(run_dir)
    ctx.ledger.check_budget(raise_on_hard_cap=True)

    normalized_plan = _normalize_grid_scene_plan(scene_plan)
    eff_color_bible = color_bible or manifest.config_snapshot.get("color_bible")
    eff_layout = layout or ctx.config.image_gen.grid_layout
    eff_size = image_size or ctx.config.image_gen.resolution
    scene_id = f"scene_{int(scene_number):02d}"

    # Normalize & cap references cleanly before hitting Nano Banana 3
    norm_refs: List[str] = []
    for raw_ref in list(reference_image_paths or [])[: ctx.config.reference_search.max_references]:
        norm = _normalize_image_to_rgb_png(str(raw_ref), output_dir=str(ctx.work_dir))
        if norm:
            norm_refs.append(norm)

    before_cost = ctx.ledger.total_cost_usd
    refs_dropped = False
    grid_path: Optional[str] = None
    error_msg: Optional[str] = None

    try:
        with run_context_scope(ctx):
            with attribution_scope(scene_id=scene_id, agent_name="agy_media_gateway"):
                try:
                    grid_path = generate_storyboard_grid(
                        scene_plan=normalized_plan,
                        reference_image_paths=norm_refs or None,
                        layout=eff_layout,
                        color_bible=eff_color_bible,
                        style_override=style_override,
                        output_dir=str(ctx.work_dir),
                        image_size=eff_size,
                        config=ctx.config,
                        run_context=ctx,
                        scene_id=scene_id,
                    )
                except BudgetExceededError:
                    raise
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    error_msg = str(exc)
                    grid_path = None
                    if not (norm_refs and retry_drop_refs):
                        raise

                if not grid_path and norm_refs and retry_drop_refs:
                    logger.warning(
                        "[sb_generate_grid:%s] Attempt 1 with %d refs failed (%s); retrying ref-free.",
                        scene_id,
                        len(norm_refs),
                        error_msg or "no image returned",
                    )
                    ctx.ledger.check_budget(raise_on_hard_cap=True)
                    refs_dropped = True
                    error_msg = None
                    grid_path = generate_storyboard_grid(
                        scene_plan=normalized_plan,
                        reference_image_paths=None,
                        layout=eff_layout,
                        color_bible=eff_color_bible,
                        style_override=style_override,
                        output_dir=str(ctx.work_dir),
                        image_size=eff_size,
                        config=ctx.config,
                        run_context=ctx,
                        scene_id=scene_id,
                    )
    except BudgetExceededError:
        raise
    except Exception as exc:  # pylint: disable=broad-exception-caught
        error_msg = str(exc)
    finally:
        report = _persist_cost_report(ctx)

    return {
        "status": "ok" if grid_path else "error",
        "grid_image_path": grid_path,
        "scene_id": scene_id,
        "layout": eff_layout,
        "resolution": eff_size,
        "references_used": [] if refs_dropped else norm_refs,
        "references_dropped_on_retry": refs_dropped,
        "cost_delta_usd": round(ctx.ledger.total_cost_usd - before_cost, 6),
        "total_cost_usd": report.total_cost_usd,
        "error": error_msg or (None if grid_path else "Grid generation returned no image."),
    }


def sb_slice_grid(
    run_dir: str,
    grid_image_path: str,
    layout: Optional[str] = None,
    target_width: Optional[int] = None,
    target_height: Optional[int] = None,
    full_bleed: Optional[bool] = None,
) -> Dict[str, Any]:
    """Slice storyboard grid into borderless 16:9 panels with near-white paper-floor lift ($0.00)."""
    from tools.grid_panel_tool import slice_grid_into_panels

    ctx, _manifest = _hydrate_run_context(run_dir)
    eff_layout = layout or ctx.config.image_gen.grid_layout
    with run_context_scope(ctx):
        panels = slice_grid_into_panels(
            grid_image_path=grid_image_path,
            output_dir=str(ctx.work_dir),
            target_width=target_width,
            target_height=target_height,
            layout=eff_layout,
            full_bleed=full_bleed,
            config=ctx.config,
            run_context=ctx,
        )

    return {
        "status": "ok" if panels else "error",
        "panel_paths": panels,
        "panel_count": len(panels),
        "layout": eff_layout,
    }


def sb_sam3_segment(
    run_dir: str,
    image_path: str,
    semantic_groups: List[str],
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
    extract_rgba_layers: bool = True,
) -> Dict[str, Any]:
    """Run Cloud Run SAM 3 segmentation with AGY-authored semantic groups (0 LLM calls)."""
    from tools import segmentation_tool
    from tools.canvas_animator import extract_sam_rgba_layers

    ctx, _manifest = _hydrate_run_context(run_dir)
    cleaned_groups = [str(g).strip() for g in (semantic_groups or []) if str(g).strip()][:5]
    if not cleaned_groups:
        return {"status": "error", "error": "semantic_groups must contain 1 to 5 non-empty labels."}

    before_cost = ctx.ledger.total_cost_usd
    seg_json_path: Optional[str] = None
    seg_metadata_path: Optional[str] = None
    masks_found = 0
    gpu_wall_seconds = 0.0
    backdrop_path: Optional[str] = None
    layers_mode = "single_layer"
    layers_inventory: List[Dict[str, Any]] = []
    status_str = "ok"
    seg_error: Optional[str] = None

    try:
        with run_context_scope(ctx):
            with attribution_scope(
                scene_id=scene_id,
                subscene_id=subscene_id,
                agent_name="agy_media_gateway",
            ):
                if hasattr(segmentation_tool, "segment_panel_with_groups"):
                    seg_res = segmentation_tool.segment_panel_with_groups(
                        image_path=image_path,
                        semantic_groups=cleaned_groups,
                        output_dir=str(ctx.work_dir),
                        config=ctx.config,
                        scene_id=scene_id,
                        subscene_id=subscene_id,
                    )
                    if isinstance(seg_res, dict):
                        seg_json_path = seg_res.get("segmentation_json_path") or seg_res.get("output_path")
                        seg_metadata_path = seg_res.get("seg_metadata_path")
                        masks_found = int(
                            seg_res.get("masks_count")
                            or seg_res.get("masks_found")
                            or seg_res.get("num_masks")
                            or 0
                        )
                        gpu_wall_seconds = float(seg_res.get("gpu_wall_seconds") or 0.0)
                        status_str = str(seg_res.get("status") or ("ok" if seg_json_path else "fallback"))
                        seg_error = seg_res.get("error")
                        if extract_rgba_layers:
                            backdrop_path = seg_res.get("backdrop_path")
                            layers_mode = str(seg_res.get("layers_mode") or layers_mode)
                            raw_layers = seg_res.get("layers") or []
                            if isinstance(raw_layers, list):
                                layers_inventory = list(raw_layers)
                    else:
                        seg_json_path = getattr(seg_res, "json_path", None) or getattr(
                            seg_res, "output_path", None
                        )
                        masks_found = int(
                            getattr(seg_res, "masks_count", 0)
                            or getattr(seg_res, "num_masks", 0)
                            or 0
                        )
                        gpu_wall_seconds = float(getattr(seg_res, "gpu_wall_seconds", 0.0) or 0.0)
                        status_str = str(getattr(seg_res, "status", "ok"))
                        seg_error = getattr(seg_res, "error", None)
                else:
                    status_str = "fallback_unavailable"

                if extract_rgba_layers and not layers_inventory and os.path.isfile(image_path):
                    extracted = extract_sam_rgba_layers(
                        panel_image_path=image_path,
                        segmentation_json_path=seg_json_path,
                        work_dir=str(ctx.work_dir),
                        width=ctx.config.execution.output_width,
                        height=ctx.config.execution.output_height,
                        run_context=ctx,
                    )
                    backdrop_path = extracted.backdrop_path
                    layers_mode = extracted.mode
                    layers_inventory = [layer.model_dump() for layer in extracted.layers]
    finally:
        report = _persist_cost_report(ctx)

    return {
        "status": status_str,
        "segmentation_json_path": seg_json_path,
        "seg_metadata_path": seg_metadata_path,
        "groups_requested": cleaned_groups,
        "masks_found": masks_found,
        "masks_count": masks_found,
        "gpu_wall_seconds": round(gpu_wall_seconds, 4),
        "layers_mode": layers_mode,
        "backdrop_path": backdrop_path,
        "layers": layers_inventory,
        "cost_delta_usd": round(ctx.ledger.total_cost_usd - before_cost, 6),
        "total_cost_usd": report.total_cost_usd,
        "error": seg_error,
    }


# ---------------------------------------------------------------------------
# 11..14: Motion, Hand-Draw, Canvas 2D Liveliness & Post-Video SVG
# ---------------------------------------------------------------------------


def _normalize_video_call_key(scene_id: Optional[str], subscene_id: str) -> str:
    clean_sub = (subscene_id or "").strip()
    clean_scene = (scene_id or "").strip()
    if not clean_scene or clean_sub.startswith(f"{clean_scene}_") or clean_sub.startswith(f"{clean_scene}:"):
        return clean_sub
    return f"{clean_scene}:{clean_sub}"


def sb_generate_omni_motion(
    run_dir: str,
    panel_image_path: str,
    motion_prompt: str,
    scene_id: Optional[str] = None,
    subscene_id: str = "sub_1",
    resolution: Optional[str] = None,
    duration_seconds: Optional[int] = None,
) -> Dict[str, Any]:
    """Generate <=1 Omni motion clip per sub-scene + extract exact Frame #0 PNG."""
    from tools.video_gen_provider import extract_video_first_frame, generate_subscene_motion_video

    ctx, _manifest = _hydrate_run_context(run_dir)
    ctx.ledger.check_budget(raise_on_hard_cap=True)
    call_key = _normalize_video_call_key(scene_id, subscene_id)
    ctx.assert_video_call_allowed(call_key)

    before_cost = ctx.ledger.total_cost_usd
    first_frame: Optional[str] = None
    try:
        with run_context_scope(ctx):
            with attribution_scope(
                scene_id=scene_id,
                subscene_id=subscene_id,
                agent_name="agy_media_gateway",
            ):
                res = generate_subscene_motion_video(
                    panel_image_path=panel_image_path,
                    motion_prompt=motion_prompt,
                    scene_id=scene_id,
                    subscene_id=subscene_id,
                    resolution=resolution,
                    duration_seconds=duration_seconds,
                    output_dir=str(ctx.work_dir),
                    config=ctx.config,
                    run_context=ctx,
                    agent_name="agy_media_gateway",
                )
                if res.status == "success" and res.video_path:
                    first_frame = extract_video_first_frame(
                        res.video_path,
                        run_context=ctx,
                    )
    finally:
        report = _persist_cost_report(ctx)

    return {
        "status": res.status,
        "video_path": res.video_path,
        "first_frame_path": first_frame,
        "duration_sec": round(float(res.duration_seconds), 4),
        "resolution": res.output_resolution,
        "requested_resolution": res.requested_resolution,
        "model_id": res.model_id,
        "subscene_id": subscene_id,
        "cost_delta_usd": round(ctx.ledger.total_cost_usd - before_cost, 6),
        "total_cost_usd": report.total_cost_usd,
        "error": res.error,
    }


def sb_render_hand_draw(
    run_dir: str,
    image_path: str,
    segmentation_json_path: Optional[str] = None,
    target_duration_sec: Optional[float] = None,
    end_duration_sec: float = 0.0,
    draw_style: Optional[str] = None,
    fps: Optional[int] = None,
) -> Dict[str, Any]:
    """Render continuous ink-stroke hand-drawing animation MP4 ($0.00)."""
    from tools.draw_animation import animate_panel_drawing

    ctx, _manifest = _hydrate_run_context(run_dir)
    eff_fps = int(fps or ctx.config.execution.fps)
    eff_style = draw_style or ctx.config.draw.style
    with run_context_scope(ctx):
        res = animate_panel_drawing(
            image_path=image_path,
            segmentation_results_path=segmentation_json_path,
            frame_rate=eff_fps,
            resize_wd=ctx.config.execution.output_width,
            resize_ht=ctx.config.execution.output_height,
            end_duration_sec=end_duration_sec,
            target_duration_sec=target_duration_sec,
            draw_style=eff_style,
            output_dir=str(ctx.work_dir),
            run_context=ctx,
        )

    return {
        "status": "ok" if res.video_path else "error",
        "video_path": res.video_path,
        "duration_sec": round(float(res.duration_sec), 4),
        "draw_style": eff_style,
        "frame_count": int(res.frame_count),
        "fps": eff_fps,
    }


def sb_render_canvas_animation(
    run_dir: str,
    panel_image_path: str,
    js_render_code: str,
    duration_sec: float,
    segmentation_json_path: Optional[str] = None,
    layers: Optional[List[Dict[str, Any]]] = None,
    backdrop_path: Optional[str] = None,
    fps: Optional[int] = None,
    allow_fallback: bool = False,
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate & render AGY-authored ``window.SB.*`` Canvas 2D/WebGL JS offline ($0.00)."""
    from tools.canvas_animator import extract_sam_rgba_layers, render_canvas_animation

    ctx, _manifest = _hydrate_run_context(run_dir)
    preflight_err = _validate_canvas_js_code(js_render_code)
    if preflight_err is not None:
        return {
            "status": "js_error",
            "video_path": None,
            "js_path": None,
            "preview_frame_path": None,
            "duration_sec": 0.0,
            "frame_count": 0,
            "backend": "canvas_2d",
            "motion_mean_delta": 0.0,
            "t0_absdiff": 0.0,
            "js_error": preflight_err,
            "error": preflight_err,
        }

    eff_fps = int(fps or ctx.config.liveliness.fps)
    tag = _slugify(f"{scene_id or 's'}_{subscene_id or 'sub'}", 28)
    js_path = os.path.abspath(
        os.path.join(str(ctx.work_dir), f"liveliness_{tag}_{uuid.uuid4().hex[:8]}.js")
    )
    Path(js_path).write_text(js_render_code, encoding="utf-8")

    eff_layers: Any = layers
    eff_backdrop = backdrop_path
    with run_context_scope(ctx):
        if eff_layers is None and segmentation_json_path:
            extracted = extract_sam_rgba_layers(
                panel_image_path=panel_image_path,
                segmentation_json_path=segmentation_json_path,
                work_dir=str(ctx.work_dir),
                width=ctx.config.execution.output_width,
                height=ctx.config.execution.output_height,
                run_context=ctx,
            )
            eff_layers = extracted
            if eff_backdrop is None:
                eff_backdrop = extracted.backdrop_path

        res = render_canvas_animation(
            panel_image_path=panel_image_path,
            js_render_code=js_render_code,
            duration_sec=float(duration_sec),
            layers=eff_layers,
            backdrop_path=eff_backdrop,
            fps=eff_fps,
            width=ctx.config.execution.output_width,
            height=ctx.config.execution.output_height,
            output_dir=str(ctx.work_dir),
            run_context=ctx,
            allow_fallback=allow_fallback,
        )

    motion_delta = 0.0
    t0_diff = 0.0
    preview_path: Optional[str] = None
    if res.status == "success" and res.video_path:
        motion_delta, t0_diff, preview_path = _compute_canvas_motion_and_preview(
            res.video_path, panel_image_path, str(ctx.work_dir)
        )

    return {
        "status": res.status,
        "video_path": res.video_path,
        "js_path": js_path,
        "preview_frame_path": preview_path,
        "duration_sec": round(float(res.duration_sec), 4),
        "frame_count": int(res.frame_count),
        "backend": res.backend,
        "motion_mean_delta": motion_delta,
        "t0_absdiff": t0_diff,
        "js_error": res.js_error,
        "error": res.error,
    }


def _parse_scene_subscene_numbers(
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
    scene_number: Optional[int] = None,
    subscene_number: Optional[int] = None,
) -> Tuple[Optional[int], Optional[int]]:
    """Parse integer scene and sub-scene numbers from explicit ints or identifier strings."""
    sc_num = int(scene_number) if scene_number is not None else None
    sub_num = int(subscene_number) if subscene_number is not None else None
    if sc_num is None and scene_id:
        match = re.search(r"(?:scene|part)_?(\d+)", str(scene_id), re.IGNORECASE)
        if match:
            sc_num = int(match.group(1))
    if subscene_id:
        if sc_num is None:
            match_sc = re.search(r"(?:scene|part)_?(\d+)", str(subscene_id), re.IGNORECASE)
            if match_sc:
                sc_num = int(match_sc.group(1))
        if sub_num is None:
            match_sub = re.search(r"sub_?(\d+)", str(subscene_id), re.IGNORECASE)
            if match_sub:
                sub_num = int(match_sub.group(1))
    return sc_num, sub_num


def _load_svg_overlays_list(manifest_path: Path) -> List[Dict[str, Any]]:
    """Load persisted ``svg_overlays.json`` list safely."""
    if not manifest_path.is_file():
        return []
    try:
        from tools import text_overlay_tool

        if hasattr(text_overlay_tool, "load_svg_overlays_manifest"):
            loaded = text_overlay_tool.load_svg_overlays_manifest(str(manifest_path))
            return list(loaded) if isinstance(loaded, list) else []
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [dict(item) for item in raw if isinstance(item, dict)]
        if isinstance(raw, dict) and isinstance(raw.get("overlays"), list):
            return [dict(item) for item in raw["overlays"] if isinstance(item, dict)]
    except (OSError, ValueError):
        pass
    return []


def _save_svg_overlays_list(entries: List[Dict[str, Any]], manifest_path: Path) -> str:
    """Persist ``svg_overlays.json`` using ``text_overlay_tool`` or atomic JSON write."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from tools import text_overlay_tool

        if hasattr(text_overlay_tool, "save_svg_overlays_manifest"):
            text_overlay_tool.save_svg_overlays_manifest(entries, str(manifest_path))
            return str(manifest_path)
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    atomic_write_json(manifest_path, entries)
    return str(manifest_path)


def _upsert_svg_overlay_manifest_entry(
    output_dir: Path,
    entry: Dict[str, Any],
) -> Tuple[Path, List[Dict[str, Any]]]:
    """Append or replace an overlay record by ``overlay_id`` in ``<output_dir>/svg_overlays.json``."""
    manifest_path = output_dir / "svg_overlays.json"
    entries = _load_svg_overlays_list(manifest_path)
    oid = str(entry.get("overlay_id") or "")
    replaced = False
    for idx, existing in enumerate(entries):
        if oid and str(existing.get("overlay_id") or "") == oid:
            entries[idx] = entry
            replaced = True
            break
    if not replaced:
        entries.append(entry)
    _save_svg_overlays_list(entries, manifest_path)
    return manifest_path, entries


def _build_overlay_manifest_entry(
    overlay_id: str,
    panel_id: str,
    scene_number: Optional[int],
    subscene_number: Optional[int],
    callouts: List[Dict[str, Any]],
    eff_lang: str,
    eff_color: Optional[Dict[str, str]],
    svg_path: Optional[str],
    png_path: str,
    start_offset_sec: float,
    duration_sec: float,
    deferred: bool = True,
) -> Dict[str, Any]:
    """Construct a normalized ``svg_overlays.json`` entry matching RV7 contract."""
    first = dict(callouts[0]) if callouts else {}
    default_accent = str((eff_color or {}).get("primary_hex") or "#C62828")
    dur = max(0.0, float(duration_sec))
    offset = max(0.0, float(start_offset_sec))
    return {
        "overlay_id": overlay_id,
        "panel_id": panel_id,
        "scene_number": scene_number,
        "subscene_number": subscene_number,
        "title": str(first.get("text") or first.get("title") or ""),
        "subtitle": str(first.get("subtitle") or ""),
        "accent_hex": str(first.get("color") or first.get("accent_hex") or default_accent),
        "position": str(first.get("placement_hint") or first.get("position") or "top"),
        "callouts": [dict(c) for c in callouts],
        "svg_path": svg_path,
        "png_path": png_path,
        "language": eff_lang,
        "start_offset_in_panel_sec": round(offset, 4),
        "duration_sec": round(dur, 4),
        "start_sec": round(offset, 4),
        "end_sec": round(max(offset, dur), 4) if dur > 0 else 0.0,
        "deferred": bool(deferred),
        "global_timed": False,
    }


def sb_render_and_overlay_svg(
    run_dir: str,
    video_path: str,
    callouts: List[Dict[str, Any]],
    panel_image_path: Optional[str] = None,
    color_bible: Optional[Dict[str, str]] = None,
    language: Optional[str] = None,
    fade_in_start_sec: float = 0.0,
    fade_in_dur_sec: float = 0.35,
    fade_out_dur_sec: float = 0.20,
    safe_top_zone_pct: float = 22.0,
    defer_to_master: Optional[bool] = None,
    scene_number: Optional[int] = None,
    subscene_number: Optional[int] = None,
    panel_id: Optional[str] = None,
    duration_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Render 2x-supersampled transparent RGBA <svg> into ``overlays/<lang>/`` and optionally defer."""
    from tools import utils
    from tools.media_tools import composite_svg_overlay_on_video
    from tools.text_overlay_tool import render_callout_overlay_rgba

    ctx, manifest = _hydrate_run_context(run_dir)
    if not callouts:
        return {
            "status": "skipped",
            "video_path": video_path,
            "output_video_path": video_path,
            "deferred": False,
            "overlay_rgba_png": None,
            "metadata_path": None,
            "callout_count": 0,
        }

    eff_color = color_bible or manifest.config_snapshot.get("color_bible")
    eff_lang = normalize_language_name(language or manifest.target_language)
    eff_defer = (
        ctx.config.image_gen.defer_svg_to_master
        if defer_to_master is None
        else bool(defer_to_master)
    )
    sc_num, sub_num = _parse_scene_subscene_numbers(
        scene_number=scene_number,
        subscene_number=subscene_number,
        subscene_id=panel_id,
    )
    if sc_num is not None and sub_num is not None:
        overlay_id = f"s{sc_num:02d}_sub{sub_num:02d}"
    elif panel_id:
        overlay_id = _slugify(panel_id, 32)
    else:
        overlay_id = f"ov_{uuid.uuid4().hex[:8]}"

    overlays_dir = ctx.output_dir / "overlays" / eff_lang
    overlays_dir.mkdir(parents=True, exist_ok=True)
    target_png_path = str((overlays_dir / f"{overlay_id}.png").resolve())

    with run_context_scope(ctx):
        overlay_res = render_callout_overlay_rgba(
            callouts=callouts,
            panel_image_path=panel_image_path,
            output_png_path=target_png_path,
            width=ctx.config.execution.output_width,
            height=ctx.config.execution.output_height,
            color_bible=eff_color,
            language=eff_lang,
            safe_top_zone_pct=safe_top_zone_pct,
            supersample=2,
            run_context=ctx,
        )
        if overlay_res is None or not overlay_res.rgba_png_path:
            return {
                "status": "error",
                "video_path": video_path,
                "output_video_path": video_path,
                "deferred": eff_defer,
                "overlay_rgba_png": None,
                "metadata_path": None,
                "callout_count": 0,
                "error": "Failed to render RGBA SVG overlay.",
            }

        clip_dur = (
            float(duration_sec)
            if duration_sec is not None
            else (
                float(utils.get_video_duration(video_path) or 0.0)
                if video_path and os.path.isfile(video_path)
                else 0.0
            )
        )
        entry = _build_overlay_manifest_entry(
            overlay_id=overlay_id,
            panel_id=panel_id or overlay_id,
            scene_number=sc_num,
            subscene_number=sub_num,
            callouts=callouts,
            eff_lang=eff_lang,
            eff_color=eff_color,
            svg_path=overlay_res.svg_path,
            png_path=overlay_res.rgba_png_path,
            start_offset_sec=fade_in_start_sec,
            duration_sec=clip_dur,
            deferred=eff_defer,
        )
        svg_manifest_path, _entries = _upsert_svg_overlay_manifest_entry(ctx.output_dir, entry)
        manifest.artifacts.svg_overlays_path = str(svg_manifest_path)
        save_manifest(manifest, ctx.manifest_path)

        if eff_defer:
            return {
                "status": "ok",
                "video_path": video_path,
                "output_video_path": video_path,
                "deferred": True,
                "overlay_id": overlay_id,
                "overlay_svg_path": overlay_res.svg_path,
                "overlay_rgba_png": overlay_res.rgba_png_path,
                "metadata_path": overlay_res.metadata_path,
                "svg_overlays_path": str(svg_manifest_path),
                "callout_count": overlay_res.callout_count,
            }

        out_video = composite_svg_overlay_on_video(
            video_path=video_path,
            overlay_rgba_png=overlay_res.rgba_png_path,
            fade_in_start_sec=float(fade_in_start_sec),
            fade_in_dur_sec=float(fade_in_dur_sec),
            fade_out_dur_sec=float(fade_out_dur_sec),
            fps=ctx.config.execution.fps,
        )

    final_vid = out_video or video_path
    return {
        "status": "ok" if out_video else "error",
        "video_path": final_vid,
        "output_video_path": final_vid,
        "deferred": False,
        "overlay_id": overlay_id,
        "overlay_svg_path": overlay_res.svg_path,
        "overlay_rgba_png": overlay_res.rgba_png_path,
        "metadata_path": overlay_res.metadata_path,
        "svg_overlays_path": str(svg_manifest_path),
        "callout_count": overlay_res.callout_count,
    }


# ---------------------------------------------------------------------------
# 15..21: Audio, Procedural Music, Assembly, Video Audit & Translation
# ---------------------------------------------------------------------------


def sb_tts_and_align_scene(
    run_dir: str,
    beats: List[str],
    scene_id: str = "scene_01",
    language: Optional[str] = None,
    voice: Optional[str] = None,
    style_direction: Optional[str] = None,
    custom_vocabulary: Optional[List[str]] = None,
    enable_mastering: Optional[bool] = None,
    beat_speakers: Optional[List[str]] = None,
    beat_styles: Optional[List[str]] = None,
    dual_voice_enabled: Optional[bool] = None,
    secondary_voice: Optional[str] = None,
    speaking_rate: Optional[float] = None,
) -> Dict[str, Any]:
    """Synthesize single-pass (dual- or single-voice) scene TTS narration + word-aligned slices."""
    from tools.tts_tool import synthesize_scene_narration_and_align

    ctx, manifest = _hydrate_run_context(run_dir)
    ctx.ledger.check_budget(raise_on_hard_cap=True)

    eff_lang = normalize_language_name(language or manifest.target_language)
    eff_dual = (
        ctx.config.tts.dual_voice_enabled
        if dual_voice_enabled is None
        else bool(dual_voice_enabled)
    )
    eff_secondary = secondary_voice or ctx.config.tts.secondary_voice
    eff_rate = (
        ctx.config.tts.speaking_rate if speaking_rate is None else float(speaking_rate)
    )
    before_cost = ctx.ledger.total_cost_usd
    try:
        with run_context_scope(ctx):
            with attribution_scope(scene_id=scene_id, agent_name="agy_media_gateway"):
                res = synthesize_scene_narration_and_align(
                    beats=beats,
                    language=eff_lang,
                    voice=voice or ctx.config.tts.voice,
                    style_direction=style_direction,
                    custom_vocabulary=custom_vocabulary,
                    output_dir=str(ctx.work_dir),
                    scene_id=scene_id,
                    enable_mastering=(
                        ctx.config.audio.enable_mastering
                        if enable_mastering is None
                        else enable_mastering
                    ),
                    agent_name="agy_media_gateway",
                    beat_speakers=beat_speakers,
                    beat_styles=beat_styles,
                    dual_voice_enabled=eff_dual,
                    secondary_voice=eff_secondary,
                    speaking_rate=eff_rate,
                    primary_speaker=ctx.config.tts.primary_speaker,
                    secondary_speaker=ctx.config.tts.secondary_speaker,
                )
    finally:
        report = _persist_cost_report(ctx)

    if res is None:
        return {
            "status": "error",
            "error": "Single-pass scene TTS synthesis returned None.",
            "cost_delta_usd": round(ctx.ledger.total_cost_usd - before_cost, 6),
            "total_cost_usd": report.total_cost_usd,
        }

    beat_durs = [round(max(0.0, end - start), 4) for start, end in res.beat_timings]
    return {
        "status": "ok",
        "scene_id": scene_id,
        "scene_audio_path": res.scene_audio_path,
        "total_duration_sec": round(float(res.total_duration_sec), 4),
        "beat_timings": [[round(s, 4), round(e, 4)] for s, e in res.beat_timings],
        "beat_audio_paths": list(res.beat_audio_paths),
        "beat_durations": beat_durs,
        "mastered": res.mastered,
        "voice": res.voice,
        "secondary_voice": getattr(res, "secondary_voice", eff_secondary),
        "dual_voice": bool(getattr(res, "dual_voice", False)),
        "beat_speakers": list(getattr(res, "beat_speakers", beat_speakers or [])),
        "beat_styles": list(getattr(res, "beat_styles", beat_styles or [])),
        "speaking_rate": float(getattr(res, "speaking_rate", eff_rate)),
        "language": res.language,
        "cost_delta_usd": round(ctx.ledger.total_cost_usd - before_cost, 6),
        "total_cost_usd": report.total_cost_usd,
    }


def sb_render_procedural_music(
    run_dir: str,
    score_spec: Optional[Dict[str, Any]] = None,
    duration_sec: float = 60.0,
    output_name: Optional[str] = None,
    save_to_library: bool = True,
) -> Dict[str, Any]:
    """Render $0.00 pure-NumPy organic musical soundtrack WAV via ``tools.music_primitives``."""
    from tools.music_primitives import (
        build_default_documentary_score,
        render_musical_score,
    )

    ctx, manifest = _hydrate_run_context(run_dir)
    eff_dur = max(1.0, float(duration_sec))

    if score_spec and isinstance(score_spec, dict):
        eff_score = dict(score_spec)
    else:
        planned = manifest.config_snapshot.get("planned_scenes") or []
        moods = [
            str(sc.get("music_mood") or "curious_explainer")
            for sc in planned
            if isinstance(sc, dict)
        ] or ["curious_explainer"]
        eff_score = build_default_documentary_score(
            chapter_moods=moods,
            duration_sec=eff_dur,
            title=manifest.title or "documentary",
        )

    if output_name:
        safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(output_name).name).strip("_")
        if not safe_name.lower().endswith(".wav"):
            safe_name = f"{safe_name}.wav"
    else:
        safe_name = f"procedural_music_{uuid.uuid4().hex[:8]}.wav"

    out_path = os.path.abspath(os.path.join(str(ctx.work_dir), safe_name))
    lib_dir = (
        str(resolve_project_path(ctx.config.bgm.music_library_dir))
        if save_to_library
        else None
    )

    with run_context_scope(ctx):
        rendered = render_musical_score(
            score_spec=eff_score,
            duration_sec=eff_dur,
            output_path=out_path,
            save_to_library_dir=lib_dir,
        )

    manifest.config_snapshot["procedural_music_path"] = rendered["audio_path"]
    if rendered.get("library_path"):
        manifest.config_snapshot["procedural_music_library_path"] = rendered["library_path"]
    save_manifest(manifest, ctx.manifest_path)

    return {
        "status": "ok",
        **rendered,
    }


def sb_stitch_subscene(
    run_dir: str,
    audio_path: str,
    draw_video_path: str,
    motion_video_path: Optional[str] = None,
    liveliness_video_path: Optional[str] = None,
    callouts: Optional[List[Dict[str, Any]]] = None,
    panel_image_path: Optional[str] = None,
    color_bible: Optional[Dict[str, str]] = None,
    language: Optional[str] = None,
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Compose [draw -> omni -> liveliness] + post-video 720p SVG + exact A/V sync ($0.00)."""
    from tools import utils
    from tools.media_tools import (
        composite_svg_overlay_on_video,
        concatenate_scene_videos_tool_fn,
        merge_audio_video_tool_fn,
    )
    from tools.text_overlay_tool import render_callout_overlay_rgba
    from tools.video_gen_provider import stitch_hand_draw_and_motion

    ctx, manifest = _hydrate_run_context(run_dir)
    fps = ctx.config.execution.fps
    width = ctx.config.execution.output_width
    height = ctx.config.execution.output_height

    with run_context_scope(ctx):
        draw_dur = float(utils.get_video_duration(draw_video_path) or 0.0)
        visual_path = draw_video_path

        if motion_video_path:
            visual_path = stitch_hand_draw_and_motion(
                draw_video_path=visual_path,
                motion_video_path=motion_video_path,
                crossfade_sec=0.0,
                fps=fps,
                width=width,
                height=height,
                run_context=ctx,
            )

        if liveliness_video_path:
            tag = _slugify(f"{scene_id or 's'}_{subscene_id or 'sub'}", 24)
            stitched = concatenate_scene_videos_tool_fn(
                [visual_path, liveliness_video_path],
                output_filename=f"visual_live_{tag}_{uuid.uuid4().hex[:8]}.mp4",
                output_dir=str(ctx.work_dir),
                width=width,
                height=height,
                fps=fps,
                transition="none",
                breath_sec=0.0,
            )
            if stitched:
                visual_path = stitched

        overlay_png: Optional[str] = None
        overlay_meta: Optional[str] = None
        overlay_svg: Optional[str] = None
        callout_applied = False
        callout_deferred = False
        defer_svg = ctx.config.image_gen.defer_svg_to_master
        if callouts and ctx.config.image_gen.svg_overlay_stage == "post_video":
            eff_color = color_bible or manifest.config_snapshot.get("color_bible")
            eff_lang = normalize_language_name(language or manifest.target_language)
            sc_num, sub_num = _parse_scene_subscene_numbers(
                scene_id=scene_id, subscene_id=subscene_id
            )
            if sc_num is not None and sub_num is not None:
                ov_id = f"s{sc_num:02d}_sub{sub_num:02d}"
            elif subscene_id:
                ov_id = _slugify(subscene_id, 32)
            else:
                ov_id = f"ov_{uuid.uuid4().hex[:8]}"
            overlays_dir = ctx.output_dir / "overlays" / eff_lang
            overlays_dir.mkdir(parents=True, exist_ok=True)
            target_png = str((overlays_dir / f"{ov_id}.png").resolve())
            overlay_res = render_callout_overlay_rgba(
                callouts=callouts,
                panel_image_path=panel_image_path,
                output_png_path=target_png,
                width=width,
                height=height,
                color_bible=eff_color,
                language=eff_lang,
                safe_top_zone_pct=22.0,
                supersample=2,
                run_context=ctx,
            )
            if overlay_res and overlay_res.rgba_png_path:
                overlay_png = overlay_res.rgba_png_path
                overlay_meta = overlay_res.metadata_path
                overlay_svg = overlay_res.svg_path
                fade_start = max(0.0, draw_dur - 0.35)
                if defer_svg:
                    callout_applied = True
                    callout_deferred = True
                else:
                    composited = composite_svg_overlay_on_video(
                        video_path=visual_path,
                        overlay_rgba_png=overlay_res.rgba_png_path,
                        fade_in_start_sec=fade_start,
                        fade_in_dur_sec=0.35,
                        fade_out_dur_sec=0.20,
                        fps=fps,
                    )
                    if composited:
                        visual_path = composited
                        callout_applied = True

        merged = merge_audio_video_tool_fn(
            video_path=visual_path,
            audio_path=audio_path,
            output_dir=str(ctx.work_dir),
        )
        final_dur = float(utils.get_video_duration(merged) or 0.0) if merged else 0.0

        if callout_applied and overlay_png:
            eff_color = color_bible or manifest.config_snapshot.get("color_bible")
            eff_lang = normalize_language_name(language or manifest.target_language)
            sc_num, sub_num = _parse_scene_subscene_numbers(
                scene_id=scene_id, subscene_id=subscene_id
            )
            ov_id = (
                f"s{sc_num:02d}_sub{sub_num:02d}"
                if sc_num is not None and sub_num is not None
                else (_slugify(subscene_id or "", 32) or Path(overlay_png).stem)
            )
            entry = _build_overlay_manifest_entry(
                overlay_id=ov_id,
                panel_id=subscene_id or ov_id,
                scene_number=sc_num,
                subscene_number=sub_num,
                callouts=callouts or [],
                eff_lang=eff_lang,
                eff_color=eff_color,
                svg_path=overlay_svg,
                png_path=overlay_png,
                start_offset_sec=max(0.0, draw_dur - 0.35),
                duration_sec=final_dur,
                deferred=callout_deferred,
            )
            svg_mpath, _ = _upsert_svg_overlay_manifest_entry(ctx.output_dir, entry)
            manifest.artifacts.svg_overlays_path = str(svg_mpath)
            save_manifest(manifest, ctx.manifest_path)

    return {
        "status": "ok" if merged else "error",
        "subscene_video_path": merged,
        "duration_sec": round(final_dur, 4),
        "draw_duration_sec": round(draw_dur, 4),
        "callout_applied": callout_applied,
        "callout_deferred": callout_deferred,
        "overlay_svg_path": overlay_svg,
        "overlay_rgba_png": overlay_png,
        "overlay_metadata_path": overlay_meta,
    }


def sb_assemble_scene(
    run_dir: str,
    scene_number: int,
    subscene_video_paths: List[str],
    draw_windows: Optional[List[List[float]]] = None,
    callout_times: Optional[List[float]] = None,
    transition: Optional[str] = None,
    transition_sec: Optional[float] = None,
    breath_sec: Optional[float] = None,
    enable_sfx: Optional[bool] = None,
) -> Dict[str, Any]:
    """Assemble sub-scenes with fadewhite breaths and $0.00 procedural Studio SFX."""
    from tools import utils
    from tools.media_tools import concatenate_scene_videos_tool_fn
    from tools.sfx_library_tool import mix_studio_sound_design

    ctx, _manifest = _hydrate_run_context(run_dir)
    if not subscene_video_paths:
        return {"status": "error", "error": "subscene_video_paths is empty."}

    eff_trans = transition or ctx.config.execution.scene_transition
    eff_tsec = (
        ctx.config.execution.scene_transition_sec if transition_sec is None else float(transition_sec)
    )
    eff_breath = (
        ctx.config.execution.subscene_breath_sec if breath_sec is None else float(breath_sec)
    )
    use_sfx = ctx.config.audio.enable_sfx_library if enable_sfx is None else bool(enable_sfx)

    with run_context_scope(ctx):
        # Compute exact sub-scene boundary timestamps for transition whooshes
        transition_times: List[float] = []
        cursor = 0.0
        for idx, clip_path in enumerate(subscene_video_paths):
            clip_dur = float(utils.get_video_duration(clip_path) or 0.0)
            if idx < len(subscene_video_paths) - 1:
                if eff_trans in ("fadewhite", "fade"):
                    transition_times.append(round(cursor + clip_dur + eff_breath * 0.5, 4))
                    cursor += clip_dur + eff_breath
                elif eff_trans in ("slideleft", "smoothleft"):
                    transition_times.append(round(cursor + clip_dur, 4))
                    cursor += clip_dur + eff_breath - eff_tsec
                else:
                    cursor += clip_dur

        scene_path = concatenate_scene_videos_tool_fn(
            scene_video_paths=list(subscene_video_paths),
            output_filename=f"part_{int(scene_number)}_clean.mp4",
            output_dir=str(ctx.work_dir),
            width=ctx.config.execution.output_width,
            height=ctx.config.execution.output_height,
            fps=ctx.config.execution.fps,
            transition=eff_trans,
            transition_sec=eff_tsec,
            breath_sec=eff_breath,
        )
        sfx_applied = False
        if scene_path and use_sfx:
            norm_windows = [
                (float(w[0]), float(w[1])) for w in (draw_windows or []) if len(w) >= 2
            ]
            sfx_out = mix_studio_sound_design(
                video_path=scene_path,
                draw_windows=norm_windows or None,
                transition_times=transition_times or None,
                callout_times=[float(t) for t in (callout_times or [])] or None,
                enable_ambient_bed=False,
                enable_chapter_swell=False,
                config=ctx.config,
            )
            if sfx_out:
                scene_path = sfx_out
                sfx_applied = True
        final_dur = float(utils.get_video_duration(scene_path) or 0.0) if scene_path else 0.0

    return {
        "status": "ok" if scene_path else "error",
        "scene_video_path": scene_path,
        "scene_number": int(scene_number),
        "duration_sec": round(final_dur, 4),
        "transition": eff_trans,
        "breath_sec": eff_breath,
        "sfx_applied": sfx_applied,
    }


def _resolve_procedural_music_bed(
    ctx: RunContext,
    manifest: RunManifest,
    body_path: str,
    planned_scenes_raw: List[Any],
    explicit_path: Optional[str],
    title: str,
) -> Optional[str]:
    """Resolve explicit, manifest-saved, or auto-composed $0.00 procedural musical WAV."""
    if explicit_path and os.path.isfile(explicit_path):
        return os.path.abspath(explicit_path)

    saved_path = manifest.config_snapshot.get("procedural_music_path")
    if isinstance(saved_path, str) and os.path.isfile(saved_path):
        return os.path.abspath(saved_path)

    try:
        from tools import utils
        from tools.music_primitives import (
            build_default_documentary_score,
            render_musical_score,
        )

        body_dur = max(4.0, float(utils.get_video_duration(body_path) or 10.0))
        moods = [
            str(sc.get("music_mood") or "curious_explainer")
            for sc in planned_scenes_raw
            if isinstance(sc, dict)
        ] or ["curious_explainer"]
        score_spec = build_default_documentary_score(
            chapter_moods=moods,
            duration_sec=body_dur,
            title=title or "documentary",
        )
        out_wav = os.path.abspath(
            os.path.join(str(ctx.work_dir), f"procedural_music_{uuid.uuid4().hex[:8]}.wav")
        )
        lib_dir = str(resolve_project_path(ctx.config.bgm.music_library_dir))
        res = render_musical_score(
            score_spec=score_spec,
            duration_sec=body_dur,
            output_path=out_wav,
            save_to_library_dir=lib_dir,
        )
        return str(res.get("audio_path") or out_wav)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("Auto procedural music composition skipped cleanly: %s", exc)
        return None


def _compute_global_svg_overlay_timings(
    entries: List[Dict[str, Any]],
    manifest: RunManifest,
    chapter_start_map: Mapping[int, float],
    chapter_dur_map: Mapping[int, float],
    intro_dur: float,
    subscene_breath_sec: float,
) -> List[Dict[str, Any]]:
    """Resolve exact global ``[start_sec, end_sec]`` for deferred ``svg_overlays.json`` entries."""
    if not entries:
        return []

    # Build exact per-(scene_number, subscene_number) local offset map from manifest checkpoints
    sub_offset_map: Dict[Tuple[int, int], Tuple[float, float]] = {}
    for scene_entry in manifest.scenes:
        local_cursor = 0.0
        for idx, sub in enumerate(sorted(scene_entry.subscenes, key=lambda item: item.panel_index)):
            dur = float(sub.duration_seconds or 0.0)
            if dur > 0.0:
                sub_offset_map[(scene_entry.scene_number, sub.panel_index)] = (local_cursor, dur)
                local_cursor += dur + (
                    subscene_breath_sec if idx < len(scene_entry.subscenes) - 1 else 0.0
                )

    # Group entries by scene_number for clean sequential fallback when manifest sub durations absent
    scene_entry_counts: Dict[int, int] = {}
    for item in entries:
        sc_n = item.get("scene_number")
        if sc_n is not None:
            scene_entry_counts[int(sc_n)] = scene_entry_counts.get(int(sc_n), 0) + 1
    scene_running_cursor: Dict[int, float] = {}

    updated: List[Dict[str, Any]] = []
    for raw in entries:
        entry = dict(raw)
        sc_n = int(entry["scene_number"]) if entry.get("scene_number") is not None else None
        sub_n = int(entry["subscene_number"]) if entry.get("subscene_number") is not None else None
        if sc_n is not None and sc_n in chapter_start_map:
            ch_start = float(chapter_start_map[sc_n])
            ch_dur = float(chapter_dur_map.get(sc_n, 0.0))
            if sub_n is not None and (sc_n, sub_n) in sub_offset_map:
                local_off, panel_dur = sub_offset_map[(sc_n, sub_n)]
            else:
                local_off = scene_running_cursor.get(sc_n, 0.0)
                rec_dur = float(entry.get("duration_sec") or 0.0)
                cnt = max(1, scene_entry_counts.get(sc_n, 1))
                panel_dur = rec_dur if rec_dur > 0.0 else (ch_dur / float(cnt) if ch_dur > 0.0 else 4.0)
                scene_running_cursor[sc_n] = local_off + panel_dur + subscene_breath_sec
            panel_global_start = intro_dur + ch_start + local_off
            start_off = float(entry.get("start_offset_in_panel_sec") or 0.0)
            g_start = panel_global_start + min(start_off, max(0.0, panel_dur - 0.5))
            g_end = max(g_start + 0.5, panel_global_start + max(panel_dur - 0.15, 0.5))
            entry["start_sec"] = round(g_start, 4)
            entry["end_sec"] = round(g_end, 4)
            entry["global_timed"] = True
        elif not entry.get("global_timed") and float(entry.get("end_sec") or 0.0) > 0.0:
            entry["start_sec"] = round(float(entry.get("start_sec") or 0.0) + intro_dur, 4)
            entry["end_sec"] = round(float(entry.get("end_sec") or 0.0) + intro_dur, 4)
            entry["global_timed"] = True
        updated.append(entry)
    return updated


def _composite_master_svg_overlays(
    video_path: str,
    overlays: List[Dict[str, Any]],
    output_path: str,
) -> Optional[str]:
    """Invoke ``tools.text_overlay_tool.composite_timed_svg_overlays`` cleanly when available."""
    if not overlays:
        return None
    from tools import text_overlay_tool

    if hasattr(text_overlay_tool, "composite_timed_svg_overlays"):
        return text_overlay_tool.composite_timed_svg_overlays(
            video_path=video_path,
            overlays=overlays,
            output_path=output_path,
        )
    return None


def _select_and_mix_opt_in_bgm(
    ctx: RunContext,
    manifest: RunManifest,
    body_path: str,
    bgm_mood_prompt: Optional[str],
) -> Tuple[str, Optional[str], Optional[str]]:
    """Select from BGM library or generate via Lyria (``BACKLOG-05``) and mix onto ``body_path``."""
    from tools import bgm_tool

    ctx.ledger.check_budget(raise_on_hard_cap=True)
    mood = bgm_mood_prompt or str(
        manifest.config_snapshot.get("bgm_mood_prompt")
        or "gentle warm instrumental documentary underscore"
    )
    bgm_track: Optional[str] = None
    bgm_source: Optional[str] = None
    bgm_track_id: Optional[str] = None
    if hasattr(bgm_tool, "select_or_generate_bgm"):
        sel = bgm_tool.select_or_generate_bgm(
            mood_prompt=mood,
            output_dir=str(ctx.work_dir),
            library_dir=str(resolve_project_path(ctx.config.bgm.music_library_dir)),
            library_mode=ctx.config.bgm.library_mode,
            force_enable=True,
            agent_name="agy_media_gateway",
        )
        bgm_track = getattr(sel, "audio_path", None)
        bgm_source = getattr(sel, "source", None)
        bgm_track_id = getattr(sel, "track_id", None)
    else:
        bgm_track = bgm_tool.generate_bgm_track(
            prompt=mood,
            output_dir=str(ctx.work_dir),
            force_enable=True,
            agent_name="agy_media_gateway",
        )
        bgm_source = "lyria_generated" if bgm_track else "failed"
    if bgm_track:
        mixed = bgm_tool.mix_bgm_with_narration(
            body_path,
            bgm_track,
            ducking_db=ctx.config.bgm.duck_volume_db,
        )
        if mixed:
            return mixed, bgm_source, bgm_track_id
    return body_path, bgm_source, bgm_track_id


def sb_assemble_master(
    run_dir: str,
    scene_video_paths: Optional[List[str]] = None,
    title: Optional[str] = None,
    language: Optional[str] = None,
    color_bible: Optional[Dict[str, str]] = None,
    custom_vocabulary: Optional[List[str]] = None,
    allow_partial_assembly: bool = False,
    enable_intro_outro: Optional[bool] = None,
    enable_bgm: Optional[bool] = None,
    bgm_mood_prompt: Optional[str] = None,
    enable_ambient_bed: Optional[bool] = None,
    procedural_music_path: Optional[str] = None,
    enable_procedural_music: Optional[bool] = None,
    cleanup_work: Optional[bool] = None,
) -> Dict[str, Any]:
    """Assemble master movie with 100% chapter completeness gate, deferred SVGs, music & subtitles."""
    from agents.director_agent import shift_transcript_timestamps
    from tools import utils
    from tools.intro_outro_tool import generate_intro_bumper, generate_outro_bumper
    from tools.media_tools import burn_subtitles, concatenate_scene_videos_tool_fn
    from tools.sfx_library_tool import mix_studio_sound_design
    from tools.transcribe_tool import transcribe_audio, write_srt_from_transcript

    ctx, manifest = _hydrate_run_context(run_dir)
    planned_scenes_raw = manifest.config_snapshot.get("planned_scenes") or []
    planned_nums = [
        int(s.get("part_number") or s.get("scene_number") or (idx + 1))
        for idx, s in enumerate(planned_scenes_raw)
    ] or [s.scene_number for s in manifest.scenes]

    # Resolve scene videos either from explicit arg or completed manifest checkpoints
    resolved_videos: List[str] = []
    completed_nums: List[int] = []
    if scene_video_paths is not None:
        resolved_videos = [p for p in scene_video_paths if p and os.path.isfile(p)]
        completed_nums = list(range(1, len(resolved_videos) + 1))
    else:
        for scene_entry in sorted(manifest.scenes, key=lambda item: item.scene_number):
            if (
                scene_entry.status == "completed"
                and scene_entry.scene_video_path
                and os.path.isfile(scene_entry.scene_video_path)
            ):
                resolved_videos.append(scene_entry.scene_video_path)
                completed_nums.append(scene_entry.scene_number)

    missing_nums = [n for n in planned_nums if n not in completed_nums]
    if not resolved_videos or (missing_nums and not allow_partial_assembly):
        manifest.status = "incomplete"
        manifest.error_message = (
            f"Refused silent partial assembly: missing chapters {missing_nums}."
            if missing_nums
            else "No completed scene videos found."
        )
        save_manifest(manifest, ctx.manifest_path)
        _persist_cost_report(ctx)
        return {
            "status": "incomplete",
            "missing_scene_numbers": missing_nums,
            "completed_scene_numbers": completed_nums,
            "work_dir_cleaned": False,
            "error": manifest.error_message,
            "recovery_hint": (
                f"Complete missing scenes {missing_nums} and re-run sb_assemble_master, "
                "or pass allow_partial_assembly=True explicitly."
            ),
        }

    eff_title = title or manifest.title
    eff_lang = normalize_language_name(language or manifest.target_language)
    eff_color = color_bible or manifest.config_snapshot.get("color_bible") or {}
    accent_hex = str(eff_color.get("primary_hex") or "#E68A00")
    use_io = ctx.config.intro_outro.enabled if enable_intro_outro is None else bool(enable_intro_outro)
    use_bgm = ctx.config.bgm.enabled if enable_bgm is None else bool(enable_bgm)
    use_procedural_music = (
        ctx.config.bgm.procedural_music_enabled
        if enable_procedural_music is None
        else bool(enable_procedural_music)
    )
    use_ambient = (
        ctx.config.audio.enable_ambient_bed if enable_ambient_bed is None else bool(enable_ambient_bed)
    )
    do_cleanup = ctx.config.execution.cleanup_work_dir if cleanup_work is None else bool(cleanup_work)

    eff_trans = ctx.config.execution.scene_transition
    eff_tsec = ctx.config.execution.scene_transition_sec
    eff_breath = ctx.config.execution.scene_breath_sec
    fps = ctx.config.execution.fps
    width = ctx.config.execution.output_width
    height = ctx.config.execution.output_height

    intro_dur = 0.0
    outro_dur = 0.0
    resolved_music_bed: Optional[str] = None
    bgm_source: Optional[str] = None
    bgm_track_id: Optional[str] = None
    master_clean_path = str(ctx.output_dir / "master_clean.mp4")
    srt_path = str(ctx.output_dir / f"subtitles_{eff_lang}.srt")
    subtitled_path = str(ctx.output_dir / f"master_subtitled_{eff_lang}.mp4")

    try:
        with run_context_scope(ctx):
            with attribution_scope(agent_name="agy_media_gateway"):
                # Compute chapter start times for chapter swells & deferred SVG global timings
                chapter_times: List[float] = []
                chapter_start_map: Dict[int, float] = {}
                chapter_dur_map: Dict[int, float] = {}
                cursor = 0.0
                for idx, vid in enumerate(resolved_videos):
                    sc_num = completed_nums[idx] if idx < len(completed_nums) else (idx + 1)
                    dur = float(utils.get_video_duration(vid) or 0.0)
                    chapter_start_map[sc_num] = round(cursor, 4)
                    chapter_dur_map[sc_num] = round(dur, 4)
                    if idx > 0:
                        chapter_times.append(round(cursor, 4))
                    cursor += dur + (eff_breath if idx < len(resolved_videos) - 1 else 0.0)

                body_path = concatenate_scene_videos_tool_fn(
                    scene_video_paths=resolved_videos,
                    output_filename="master_body_work.mp4",
                    output_dir=str(ctx.work_dir),
                    width=width,
                    height=height,
                    fps=fps,
                    transition=eff_trans,
                    transition_sec=eff_tsec,
                    breath_sec=eff_breath,
                )
                if not body_path:
                    return {"status": "error", "error": "Failed to concatenate chapter videos."}

                # $0.00 Code-Composed Musical Soundtrack / ambient bed + swells OR opt-in BGM library/Lyria
                if use_bgm:
                    body_path, bgm_source, bgm_track_id = _select_and_mix_opt_in_bgm(
                        ctx=ctx,
                        manifest=manifest,
                        body_path=body_path,
                        bgm_mood_prompt=bgm_mood_prompt,
                    )
                else:
                    if use_procedural_music:
                        resolved_music_bed = _resolve_procedural_music_bed(
                            ctx=ctx,
                            manifest=manifest,
                            body_path=body_path,
                            planned_scenes_raw=planned_scenes_raw,
                            explicit_path=procedural_music_path,
                            title=eff_title,
                        )
                    if (
                        resolved_music_bed
                        or use_ambient
                        or ctx.config.audio.enable_chapter_swell
                    ):
                        styled = mix_studio_sound_design(
                            video_path=body_path,
                            chapter_times=chapter_times or None,
                            enable_ambient_bed=use_ambient,
                            enable_marker_foley=False,
                            enable_whoosh=False,
                            enable_callout_pop=False,
                            enable_chapter_swell=ctx.config.audio.enable_chapter_swell,
                            music_bed_path=resolved_music_bed,
                            music_bed_volume_db=ctx.config.bgm.procedural_music_volume_db,
                            config=ctx.config,
                        )
                        if styled:
                            body_path = styled

                # Extract clean mono 24kHz WAV FIRST so large multi-chapter MP4 video bodies
                # are never sent directly to gemini-transcribe-1 (before prepending chimes!)
                ctx.ledger.check_budget(raise_on_hard_cap=True)
                extracted_audio = extract_video_audio_track(body_path, str(ctx.work_dir))
                audio_for_transcribe = (
                    extracted_audio
                    if extracted_audio and os.path.isfile(extracted_audio)
                    else body_path
                )
                transcript_doc = transcribe_audio(
                    audio_path=audio_for_transcribe,
                    language=eff_lang,
                    custom_vocabulary=custom_vocabulary,
                    output_dir=str(ctx.output_dir),
                    transcript_path=str(ctx.transcript_path),
                    srt_path=srt_path,
                    run_id=ctx.run_id,
                    save_files=True,
                    agent_name="agy_media_gateway",
                )

                # Prepend dynamic SVG Intro & append zero-text YouTube Outro ($0.00)
                final_parts: List[str] = []
                if use_io:
                    intro_clip = generate_intro_bumper(
                        title=eff_title,
                        language=eff_lang,
                        color_bible=eff_color or None,
                        duration_sec=ctx.config.intro_outro.intro_duration_sec,
                        fps=fps,
                        width=width,
                        height=height,
                        show_title=ctx.config.intro_outro.show_title_on_intro,
                        include_chime=ctx.config.intro_outro.include_chime_audio,
                        chime_volume_db=ctx.config.intro_outro.chime_volume_db,
                        run_context=ctx,
                    )
                    if intro_clip and os.path.isfile(intro_clip):
                        intro_dur = float(utils.get_video_duration(intro_clip) or 0.0)
                        final_parts.append(intro_clip)

                final_parts.append(body_path)

                if use_io:
                    outro_clip = generate_outro_bumper(
                        color_bible=eff_color or None,
                        duration_sec=ctx.config.intro_outro.outro_duration_sec,
                        fps=fps,
                        width=width,
                        height=height,
                        include_chime=ctx.config.intro_outro.include_chime_audio,
                        chime_volume_db=ctx.config.intro_outro.chime_volume_db,
                        run_context=ctx,
                    )
                    if outro_clip and os.path.isfile(outro_clip):
                        outro_dur = float(utils.get_video_duration(outro_clip) or 0.0)
                        final_parts.append(outro_clip)

                if len(final_parts) > 1:
                    assembled_clean = concatenate_scene_videos_tool_fn(
                        scene_video_paths=final_parts,
                        output_filename="master_clean.mp4",
                        output_dir=str(ctx.output_dir),
                        width=width,
                        height=height,
                        fps=fps,
                        transition="none",
                        breath_sec=0.0,
                    )
                    if assembled_clean:
                        master_clean_path = assembled_clean
                else:
                    # Copy body directly to master_clean.mp4
                    Path(master_clean_path).write_bytes(Path(body_path).read_bytes())

                if intro_dur > 0.0:
                    transcript_doc = shift_transcript_timestamps(
                        transcript_doc,
                        offset_sec=intro_dur,
                        extra_tail_sec=outro_dur,
                    )
                    save_transcript(transcript_doc, ctx.transcript_path)
                    write_srt_from_transcript(transcript_doc, srt_path)

                # Keep master_clean.mp4 100% callout-free; composite deferred overlays onto temp copy!
                subtitle_source_video = master_clean_path
                svg_manifest_path = ctx.output_dir / "svg_overlays.json"
                raw_svg_overlays = _load_svg_overlays_list(svg_manifest_path)
                deferred_composited_count = 0
                if raw_svg_overlays:
                    timed_svg_overlays = _compute_global_svg_overlay_timings(
                        entries=raw_svg_overlays,
                        manifest=manifest,
                        chapter_start_map=chapter_start_map,
                        chapter_dur_map=chapter_dur_map,
                        intro_dur=intro_dur,
                        subscene_breath_sec=ctx.config.execution.subscene_breath_sec,
                    )
                    _save_svg_overlays_list(timed_svg_overlays, svg_manifest_path)
                    manifest.artifacts.svg_overlays_path = str(svg_manifest_path)
                    deferred_overlays = [
                        item for item in timed_svg_overlays if item.get("deferred", True)
                    ]
                    if ctx.config.image_gen.defer_svg_to_master and deferred_overlays:
                        svg_temp = str(ctx.work_dir / f"master_svg_{eff_lang}.mp4")
                        svg_composited = _composite_master_svg_overlays(
                            video_path=master_clean_path,
                            overlays=deferred_overlays,
                            output_path=svg_temp,
                        )
                        if svg_composited and os.path.isfile(svg_composited):
                            subtitle_source_video = svg_composited
                            deferred_composited_count = len(deferred_overlays)

                burned = burn_subtitles(
                    video_path=subtitle_source_video,
                    srt_path=srt_path,
                    output_path=subtitled_path,
                    language=eff_lang,
                    transcript_doc=transcript_doc,
                    accent_hex=accent_hex,
                    word_pop=ctx.config.subtitles.word_pop_enabled,
                    words_per_chunk=ctx.config.subtitles.words_per_chunk,
                )
                if burned:
                    subtitled_path = burned

                total_dur = float(utils.get_video_duration(master_clean_path) or 0.0)
                manifest.status = "completed"
                manifest.duration_seconds = round(total_dur, 4)
                manifest.config_snapshot["intro_duration_sec"] = round(intro_dur, 4)
                manifest.config_snapshot["outro_duration_sec"] = round(outro_dur, 4)
                manifest.artifacts.manifest_path = str(ctx.manifest_path)
                manifest.artifacts.transcript_path = str(ctx.transcript_path)
                manifest.artifacts.cost_report_path = str(ctx.cost_report_path)
                manifest.artifacts.master_clean_video_path = master_clean_path
                manifest.artifacts.master_subtitled_videos[eff_lang] = subtitled_path
                manifest.artifacts.subtitles_srt[eff_lang] = srt_path
                save_manifest(manifest, ctx.manifest_path)
                report = _persist_cost_report(ctx, video_duration_seconds=total_dur)

                cleaned = False
                if do_cleanup:
                    c_res = cleanup_work_dir(ctx.output_dir)
                    cleaned = c_res.cleaned
                    if cleaned:
                        manifest.work_dir_cleaned = True
                        save_manifest(manifest, ctx.manifest_path)
    except BudgetExceededError:
        _persist_cost_report(ctx)
        raise

    return {
        "status": "ok",
        "master_clean_path": master_clean_path,
        "master_subtitled_path": subtitled_path,
        "transcript_path": str(ctx.transcript_path),
        "srt_path": srt_path,
        "manifest_path": str(ctx.manifest_path),
        "cost_report_path": str(ctx.cost_report_path),
        "svg_overlays_path": manifest.artifacts.svg_overlays_path,
        "svg_overlays_composited": deferred_composited_count,
        "bgm_source": bgm_source,
        "bgm_track_id": bgm_track_id,
        "duration_sec": round(total_dur, 4),
        "intro_duration_sec": round(intro_dur, 4),
        "outro_duration_sec": round(outro_dur, 4),
        "procedural_music_path": resolved_music_bed,
        "total_cost_usd": report.total_cost_usd,
        "usd_per_minute": report.usd_per_minute,
        "work_dir_cleaned": cleaned,
    }


def _audit_video_frames(
    video_path: str,
    output_dir: Path,
    extract_keyframes: int,
    sample_interval_sec: float,
    fallback_fps: float,
) -> Tuple[float, float, int, List[str]]:
    """Measure artwork motion % (upper 84% band) and extract evenly spaced QA keyframes."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0.0, 0.0, 0, []

    keyframe_paths: List[str] = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or fallback_fps or 24.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(fps * max(0.1, sample_interval_sec))))
        prev_band: Optional[np.ndarray] = None
        pairs = 0
        active_pairs = 0
        cur_static_pairs = 0
        max_static_pairs = 0
        stretches_over_1_5s = 0

        kf_count = max(0, int(extract_keyframes))
        kf_indices: Dict[int, int] = {}
        if kf_count > 0 and total_frames > 0:
            for k_idx in range(kf_count):
                frac = (k_idx + 0.5) / kf_count if kf_count > 1 else 0.5
                kf_indices[min(total_frames - 1, int(total_frames * frac))] = k_idx + 1

        qa_dir = output_dir / "qa_frames"
        if kf_indices:
            qa_dir.mkdir(parents=True, exist_ok=True)

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx in kf_indices:
                kf_file = qa_dir / f"kf{kf_indices[frame_idx]:02d}.png"
                cv2.imwrite(str(kf_file), frame)
                keyframe_paths.append(str(kf_file))
            if frame_idx % step != 0:
                frame_idx += 1
                continue

            band_h = max(1, int(frame.shape[0] * 0.84))
            band = cv2.cvtColor(frame[:band_h, :], cv2.COLOR_BGR2GRAY)
            if prev_band is not None:
                pairs += 1
                diff_mean = float(np.mean(cv2.absdiff(prev_band, band)))
                if diff_mean >= 0.45:
                    active_pairs += 1
                    if cur_static_pairs * sample_interval_sec > 1.5:
                        stretches_over_1_5s += 1
                    cur_static_pairs = 0
                else:
                    cur_static_pairs += 1
                    max_static_pairs = max(max_static_pairs, cur_static_pairs)
            prev_band = band
            frame_idx += 1

        if cur_static_pairs * sample_interval_sec > 1.5:
            stretches_over_1_5s += 1
        active_pct = round((active_pairs / pairs) * 100.0, 2) if pairs > 0 else 0.0
        max_static_sec = round(max_static_pairs * sample_interval_sec, 3)
        return active_pct, max_static_sec, stretches_over_1_5s, sorted(keyframe_paths)
    finally:
        cap.release()


def sb_audit_video(
    run_dir: str,
    video_path: Optional[str] = None,
    extract_keyframes: int = 6,
    sample_interval_sec: float = 0.5,
) -> Dict[str, Any]:
    """Run local $0.00 ffprobe, volumedetect, OpenCV motion audit, and keyframe extraction."""
    ctx, manifest = _hydrate_run_context(run_dir)
    target = video_path
    if not target:
        lang = manifest.target_language
        target = (
            manifest.artifacts.master_subtitled_videos.get(lang)
            or manifest.artifacts.master_clean_video_path
        )
    if not target or not os.path.isfile(target):
        return {"status": "error", "error": f"Video file not found: {target}"}

    probe = _probe_media_info(target)
    if "error" in probe:
        return {"status": "error", "error": probe["error"]}
    vol = _detect_volume_stats(target)

    active_pct, max_static_sec, stretches_over_1_5s, keyframe_paths = _audit_video_frames(
        video_path=target,
        output_dir=ctx.output_dir,
        extract_keyframes=extract_keyframes,
        sample_interval_sec=sample_interval_sec,
        fallback_fps=float(probe.get("fps") or 24.0),
    )

    return {
        "status": "ok",
        "video_path": str(Path(target).resolve()),
        **probe,
        **vol,
        "active_motion_pct": active_pct,
        "max_static_artwork_sec": max_static_sec,
        "stretches_over_1_5s": stretches_over_1_5s,
        "keyframe_paths": keyframe_paths,
    }


_TTS_CUE_TAG_RE = re.compile(r"<[^>]+>")
_SUBTITLE_CLAUSE_SPLIT_RE = re.compile(r"(?<=[।?!,.;—–])\s+")


def _chunk_translated_segment_for_subtitles(
    seg_id: str,
    text: str,
    start_sec: float,
    end_sec: float,
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
    max_words: int = 8,
) -> List[TranscriptSegment]:
    """Split a beat-level translated segment into concise ``<= max_words`` SRT cues.

    Strips Gemini TTS angle-bracket cues (``<short pause>``, ``<breath>``, ``<chuckle>``),
    splits cleanly along natural punctuation (``।``, ``?``, ``!``, ``,``, ``.``) and word
    boundaries, and allocates timestamps proportionally by character count across
    ``[start_sec, end_sec]``.
    """
    cleaned = " ".join(_TTS_CUE_TAG_RE.sub(" ", text or "").split()).strip()
    if not cleaned:
        return []

    cap = max(1, int(max_words))
    words = cleaned.split()
    if len(words) <= cap:
        return [
            TranscriptSegment(
                segment_id=seg_id,
                text=cleaned,
                start_sec=round(float(start_sec), 4),
                end_sec=round(float(end_sec), 4),
                scene_id=scene_id,
                subscene_id=subscene_id,
            )
        ]

    # Split along punctuation first, then balance any over-long clause to <= cap words
    raw_clauses = [c.strip() for c in _SUBTITLE_CLAUSE_SPLIT_RE.split(cleaned) if c.strip()]
    atomic_chunks: List[str] = []
    for clause in raw_clauses:
        c_words = clause.split()
        if len(c_words) <= cap:
            atomic_chunks.append(clause)
        else:
            num_parts = max(2, math.ceil(len(c_words) / float(cap)))
            base_sz, rem = divmod(len(c_words), num_parts)
            pos = 0
            for part_idx in range(num_parts):
                take = base_sz + (1 if part_idx < rem else 0)
                atomic_chunks.append(" ".join(c_words[pos : pos + take]))
                pos += take

    # Greedily merge adjacent short clauses while strictly respecting <= cap words
    merged_chunks: List[str] = []
    for chunk in atomic_chunks:
        if not merged_chunks:
            merged_chunks.append(chunk)
            continue
        prev_words = len(merged_chunks[-1].split())
        cur_words = len(chunk.split())
        if prev_words + cur_words <= cap:
            merged_chunks[-1] = f"{merged_chunks[-1]} {chunk}"
        else:
            merged_chunks.append(chunk)

    total_chars = sum(max(1, len(c)) for c in merged_chunks)
    total_span = max(0.25, float(end_sec) - float(start_sec))
    cursor = float(start_sec)
    out_segments: List[TranscriptSegment] = []

    for c_idx, chunk_text in enumerate(merged_chunks):
        if c_idx == len(merged_chunks) - 1:
            c_end = float(end_sec)
        else:
            weight = max(1, len(chunk_text)) / float(total_chars)
            c_end = min(float(end_sec), cursor + total_span * weight)
        out_segments.append(
            TranscriptSegment(
                segment_id=f"{seg_id}_c{c_idx + 1:02d}" if len(merged_chunks) > 1 else seg_id,
                text=chunk_text,
                start_sec=round(cursor, 4),
                end_sec=round(max(cursor + 0.05, c_end), 4),
                scene_id=scene_id,
                subscene_id=subscene_id,
            )
        )
        cursor = c_end

    return out_segments


def _resolve_translated_segment_voice(
    raw: Mapping[str, Any],
    default_voice_override: Optional[str],
    ctx: RunContext,
) -> str:
    """Resolve per-segment voice honoring explicit voice, speaker dual-voice, and defaults."""
    explicit_seg_voice = str(raw.get("voice") or raw.get("voice_name") or "").strip()
    if explicit_seg_voice:
        return explicit_seg_voice
    if default_voice_override:
        return default_voice_override
    if ctx.config.tts.dual_voice_enabled:
        speaker = str(raw.get("speaker") or "").strip().lower()
        secondary_label = (ctx.config.tts.secondary_speaker or "cohost").strip().lower()
        if speaker and speaker == secondary_label:
            return ctx.config.tts.secondary_voice
    return ctx.config.tts.voice


def _resolve_translation_music_bed(
    explicit_music_path: Optional[str],
    manifest: RunManifest,
) -> Optional[str]:
    """Find an existing procedural music WAV from explicit arg or manifest snapshots."""
    candidates = [
        explicit_music_path,
        manifest.config_snapshot.get("procedural_music_path"),
        manifest.config_snapshot.get("procedural_music_library_path"),
    ]
    for cand in candidates:
        if isinstance(cand, str) and cand.strip() and os.path.isfile(cand.strip()):
            return os.path.abspath(cand.strip())
    return None


def _cleanup_translation_temps(
    temp_files: List[str],
    work_dir: Path,
    keep_work_clean: bool,
) -> None:
    """Remove temporary translation WAV/MP4 files and empty ``work/`` if previously cleaned."""
    for path_str in temp_files:
        try:
            if path_str and os.path.isfile(path_str):
                os.remove(path_str)
        except OSError:
            pass
    if keep_work_clean and work_dir.is_dir():
        try:
            if not any(work_dir.iterdir()):
                work_dir.rmdir()
        except OSError:
            pass


def _prepare_translated_overlays(
    ctx: RunContext,
    eff_lang: str,
    eff_color: Dict[str, str],
    translated_overlays: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Render target-language SVG overlays into ``<output_dir>/overlays/<eff_lang>/``."""
    from tools.text_overlay_tool import render_callout_overlay_rgba

    base_manifest = ctx.output_dir / "svg_overlays.json"
    base_entries = _load_svg_overlays_list(base_manifest)
    if not translated_overlays and not base_entries:
        return []

    by_id = {str(item.get("overlay_id") or ""): item for item in base_entries if item.get("overlay_id")}
    by_sc_sub = {
        (item.get("scene_number"), item.get("subscene_number")): item
        for item in base_entries
        if item.get("scene_number") is not None and item.get("subscene_number") is not None
    }

    target_dir = ctx.output_dir / "overlays" / eff_lang
    target_dir.mkdir(parents=True, exist_ok=True)
    source_items = list(translated_overlays) if translated_overlays is not None else list(base_entries)
    ready: List[Dict[str, Any]] = []

    for idx, raw_item in enumerate(source_items):
        item = dict(raw_item)
        oid = str(item.get("overlay_id") or "")
        sc_n = item.get("scene_number")
        sub_n = item.get("subscene_number")
        base_match = (
            by_id.get(oid)
            or (by_sc_sub.get((sc_n, sub_n)) if sc_n is not None and sub_n is not None else None)
            or (base_entries[idx] if idx < len(base_entries) else None)
        )
        merged_entry = dict(base_match or {})
        merged_entry.update({k: v for k, v in item.items() if v is not None})
        eff_oid = str(merged_entry.get("overlay_id") or f"ov_{idx + 1:02d}")
        merged_entry["overlay_id"] = eff_oid
        merged_entry["language"] = eff_lang

        # Build callout spec for target-language SVG render
        raw_callouts = merged_entry.get("callouts")
        if translated_overlays is not None or not raw_callouts:
            title_txt = str(merged_entry.get("title") or merged_entry.get("text") or "").strip()
            if title_txt:
                callout_obj: Dict[str, Any] = {
                    "text": title_txt,
                    "color": str(
                        merged_entry.get("accent_hex")
                        or eff_color.get("primary_hex")
                        or "#C62828"
                    ),
                    "placement_hint": str(merged_entry.get("position") or "top"),
                }
                if merged_entry.get("subtitle"):
                    callout_obj["subtitle"] = str(merged_entry["subtitle"])
                callouts_to_render = [callout_obj]
            else:
                callouts_to_render = list(raw_callouts or [])
        else:
            callouts_to_render = list(raw_callouts)

        if not callouts_to_render:
            continue

        out_png = str((target_dir / f"{eff_oid}.png").resolve())
        rendered = render_callout_overlay_rgba(
            callouts=callouts_to_render,
            output_png_path=out_png,
            width=ctx.config.execution.output_width,
            height=ctx.config.execution.output_height,
            color_bible=eff_color or None,
            language=eff_lang,
            safe_top_zone_pct=22.0,
            supersample=2,
            run_context=ctx,
        )
        if rendered and rendered.rgba_png_path:
            merged_entry["png_path"] = rendered.rgba_png_path
            merged_entry["svg_path"] = rendered.svg_path
            ready.append(merged_entry)

    if ready:
        _save_svg_overlays_list(ready, target_dir / f"svg_overlays_{eff_lang}.json")
    return ready


def _resolve_translated_word_pop_transcript(
    ctx: RunContext,
    merged_audio: str,
    eff_lang: str,
    srt_path: str,
    fallback_doc: TranscriptDocument,
    want_word_pop: bool,
) -> Tuple[TranscriptDocument, bool]:
    """Run optional single-pass transcription on ``merged_audio`` for color-pop word highlighting."""
    if not want_word_pop:
        return fallback_doc, False
    try:
        from tools.transcribe_tool import transcribe_audio

        ctx.ledger.check_budget(raise_on_hard_cap=True)
        word_doc = transcribe_audio(
            audio_path=merged_audio,
            language=eff_lang,
            output_dir=str(ctx.output_dir),
            transcript_path=str(ctx.output_dir / f"transcript_{eff_lang}.json"),
            srt_path=srt_path,
            run_id=ctx.run_id,
            save_files=True,
            agent_name="agy_media_gateway",
        )
        has_words = bool(
            word_doc
            and (word_doc.words or any(seg.words for seg in (word_doc.segments or [])))
        )
        if has_words:
            return word_doc, True
    except BudgetExceededError:
        raise
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning(
            "Translated word-pop transcription skipped cleanly (%s); using proportional cues.",
            exc,
        )
    return fallback_doc, False


def sb_translate_video(
    run_dir: str,
    target_language: str,
    translated_segments: List[Dict[str, Any]],
    voice_name: Optional[str] = None,
    master_clean_path: Optional[str] = None,
    color_bible: Optional[Dict[str, str]] = None,
    burn_subtitles_flag: bool = True,
    procedural_music_path: Optional[str] = None,
    translated_overlays: Optional[List[Dict[str, Any]]] = None,
    word_pop: Optional[bool] = None,
) -> Dict[str, Any]:
    """Synthesize AGY-translated segments -> remux onto master_clean.mp4 + SVG overlays + subs."""
    from tools import utils
    from tools.media_tools import (
        align_translated_audio_segment,
        burn_subtitles,
        concat_audio_segments,
        mux_audio_onto_video,
    )
    from tools.sfx_library_tool import mix_studio_sound_design
    from tools.transcribe_tool import write_srt_from_transcript
    from tools.tts_tool import generate_tts_audio_tool_fn

    ctx, manifest = _hydrate_run_context(run_dir)
    ctx.ledger.check_budget(raise_on_hard_cap=True)
    keep_work_clean = bool(manifest.work_dir_cleaned)
    ctx.work_dir.mkdir(parents=True, exist_ok=True)

    eff_lang = normalize_language_name(target_language)
    clean_vid = master_clean_path or manifest.artifacts.master_clean_video_path
    if not clean_vid or not os.path.isfile(clean_vid):
        _cleanup_translation_temps([], ctx.work_dir, keep_work_clean)
        return {"status": "error", "error": f"master_clean.mp4 not found: {clean_vid}"}
    if not translated_segments:
        _cleanup_translation_temps([], ctx.work_dir, keep_work_clean)
        return {"status": "error", "error": "translated_segments must be non-empty."}

    before_cost = ctx.ledger.total_cost_usd
    eff_color = color_bible or manifest.config_snapshot.get("color_bible") or {}
    accent_hex = str(eff_color.get("primary_hex") or "#E68A00")
    resolved_music = _resolve_translation_music_bed(procedural_music_path, manifest)
    want_word_pop = (
        ctx.config.subtitles.translated_word_pop if word_pop is None else bool(word_pop)
    )

    subtitle_segments: List[TranscriptSegment] = []
    audio_parts: List[str] = []
    temp_files: List[str] = []
    timeline_cursor = 0.0
    music_applied = False
    processed_input_count = 0
    overlays_applied = 0
    word_pop_applied = False

    try:
        with run_context_scope(ctx):
            with attribution_scope(agent_name="agy_media_gateway"):
                for idx, raw in enumerate(translated_segments):
                    seg_start = max(0.0, float(raw.get("start_sec", 0.0)))
                    seg_end = max(seg_start + 0.25, float(raw.get("end_sec", seg_start + 2.0)))
                    seg_text = str(raw.get("text") or "").strip()
                    seg_id = str(raw.get("segment_id") or f"seg_{idx + 1:03d}")
                    if not seg_text:
                        continue

                    processed_input_count += 1
                    subtitle_segments.extend(
                        _chunk_translated_segment_for_subtitles(
                            seg_id=seg_id,
                            text=seg_text,
                            start_sec=seg_start,
                            end_sec=seg_end,
                            scene_id=raw.get("scene_id"),
                            subscene_id=raw.get("subscene_id"),
                            max_words=8,
                        )
                    )

                    # Pad silence gap before this segment if needed
                    if seg_start > timeline_cursor + 0.04:
                        gap_wav = os.path.join(
                            str(ctx.work_dir),
                            f"tr_gap_{eff_lang}_{idx}_{uuid.uuid4().hex[:6]}.wav",
                        )
                        _write_silence_wav(gap_wav, seg_start - timeline_cursor)
                        audio_parts.append(gap_wav)
                        temp_files.append(gap_wav)
                        timeline_cursor = seg_start

                    seg_voice = _resolve_translated_segment_voice(raw, voice_name, ctx)
                    seg_style = raw.get("style") or raw.get("style_direction") or raw.get("voice_style")
                    raw_rate = raw.get("speaking_rate")
                    seg_rate = (
                        float(raw_rate)
                        if raw_rate is not None
                        else float(ctx.config.tts.speaking_rate)
                    )

                    ctx.ledger.check_budget(raise_on_hard_cap=True)
                    tts_wav = generate_tts_audio_tool_fn(
                        text=seg_text,
                        voice=seg_voice,
                        language=eff_lang,
                        style_direction=str(seg_style).strip() if seg_style else None,
                        speaking_rate=seg_rate,
                        output_dir=str(ctx.work_dir),
                        prefix=f"tr_{eff_lang}_{idx + 1}",
                        scene_id=raw.get("scene_id"),
                        subscene_id=raw.get("subscene_id"),
                        agent_name="agy_media_gateway",
                    )
                    if tts_wav and os.path.isfile(tts_wav):
                        temp_files.append(tts_wav)
                        aligned = align_translated_audio_segment(
                            tts_wav,
                            target_duration_sec=max(0.3, seg_end - seg_start),
                        )
                        if aligned and aligned != tts_wav:
                            temp_files.append(aligned)
                        chosen_wav = aligned or tts_wav
                        audio_parts.append(chosen_wav)
                        dur = float(utils.get_audio_duration(chosen_wav) or (seg_end - seg_start))
                        timeline_cursor += dur

                if not audio_parts:
                    return {"status": "error", "error": "No translated audio segments synthesized."}

                full_audio_path = str(ctx.output_dir / f"translated_audio_{eff_lang}.wav")
                merged_audio = concat_audio_segments(audio_parts, output_path=full_audio_path)
                if not merged_audio:
                    return {"status": "error", "error": "Failed to concatenate translated audio."}

                muxed_video = str(ctx.work_dir / f"translated_muxed_{eff_lang}.mp4")
                muxed = mux_audio_onto_video(clean_vid, merged_audio, output_path=muxed_video)
                if not muxed:
                    return {"status": "error", "error": "Failed to mux translated audio onto master_clean."}
                temp_files.append(muxed)

                if resolved_music:
                    styled = mix_studio_sound_design(
                        video_path=muxed,
                        enable_ambient_bed=False,
                        enable_marker_foley=False,
                        enable_whoosh=False,
                        enable_callout_pop=False,
                        enable_chapter_swell=False,
                        music_bed_path=resolved_music,
                        music_bed_volume_db=ctx.config.bgm.procedural_music_volume_db,
                        config=ctx.config,
                    )
                    if styled and os.path.isfile(styled):
                        if styled != muxed:
                            temp_files.append(styled)
                        muxed = styled
                        music_applied = True

                # Render & composite swappable target-language SVG overlays onto clean video!
                ready_overlays = _prepare_translated_overlays(
                    ctx=ctx,
                    eff_lang=eff_lang,
                    eff_color=eff_color,
                    translated_overlays=translated_overlays,
                )
                if ready_overlays:
                    svg_temp = str(ctx.work_dir / f"translated_svg_{eff_lang}.mp4")
                    svg_out = _composite_master_svg_overlays(
                        video_path=muxed,
                        overlays=ready_overlays,
                        output_path=svg_temp,
                    )
                    if svg_out and os.path.isfile(svg_out):
                        if svg_out != muxed:
                            temp_files.append(svg_out)
                        muxed = svg_out
                        overlays_applied = len(ready_overlays)

                video_dur = float(utils.get_video_duration(clean_vid) or timeline_cursor)
                fallback_doc = TranscriptDocument(
                    run_id=ctx.run_id,
                    language=eff_lang,
                    source_audio_path=merged_audio,
                    duration_seconds=round(video_dur, 4),
                    full_text=" ".join(seg.text for seg in subtitle_segments),
                    segments=subtitle_segments,
                )
                srt_path = str(ctx.output_dir / f"subtitles_{eff_lang}.srt")
                tr_doc, word_pop_applied = _resolve_translated_word_pop_transcript(
                    ctx=ctx,
                    merged_audio=merged_audio,
                    eff_lang=eff_lang,
                    srt_path=srt_path,
                    fallback_doc=fallback_doc,
                    want_word_pop=want_word_pop,
                )
                write_srt_from_transcript(tr_doc, srt_path)

                final_video = str(ctx.output_dir / f"master_subtitled_{eff_lang}.mp4")
                if burn_subtitles_flag:
                    burned = burn_subtitles(
                        video_path=muxed,
                        srt_path=srt_path,
                        output_path=final_video,
                        language=eff_lang,
                        transcript_doc=tr_doc,
                        accent_hex=accent_hex,
                        word_pop=word_pop_applied,
                        words_per_chunk=ctx.config.subtitles.words_per_chunk,
                    )
                    if burned:
                        final_video = burned
                else:
                    Path(final_video).write_bytes(Path(muxed).read_bytes())

                manifest.artifacts.master_subtitled_videos[eff_lang] = final_video
                manifest.artifacts.subtitles_srt[eff_lang] = srt_path
                manifest.artifacts.translations[eff_lang] = TranslationArtifact(
                    language=eff_lang,
                    subtitles_srt_path=srt_path,
                    audio_path=merged_audio,
                    subtitled_video_path=final_video,
                    cost_report_path=str(ctx.cost_report_path),
                )
                save_manifest(manifest, ctx.manifest_path)
    finally:
        report = _persist_cost_report(ctx)
        _cleanup_translation_temps(temp_files, ctx.work_dir, keep_work_clean)

    return {
        "status": "ok",
        "target_language": eff_lang,
        "subtitled_video_path": final_video,
        "audio_path": merged_audio,
        "srt_path": srt_path,
        "segment_count": len(tr_doc.segments),
        "input_segment_count": processed_input_count,
        "procedural_music_applied": music_applied,
        "procedural_music_path": resolved_music,
        "translated_overlays_applied": overlays_applied,
        "word_pop_applied": word_pop_applied,
        "cost_delta_usd": round(ctx.ledger.total_cost_usd - before_cost, 6),
        "total_cost_usd": report.total_cost_usd,
    }


GATEWAY_OPERATIONS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "sb_init_run": sb_init_run,
    "sb_ingest_assets": sb_ingest_assets,
    "sb_save_plan": sb_save_plan,
    "sb_checkpoint_scene": sb_checkpoint_scene,
    "sb_get_cost_report": sb_get_cost_report,
    "sb_build_ref_contact_sheet": sb_build_ref_contact_sheet,
    "sb_download_selected_refs": sb_download_selected_refs,
    "sb_generate_grid": sb_generate_grid,
    "sb_slice_grid": sb_slice_grid,
    "sb_sam3_segment": sb_sam3_segment,
    "sb_generate_omni_motion": sb_generate_omni_motion,
    "sb_render_hand_draw": sb_render_hand_draw,
    "sb_render_canvas_animation": sb_render_canvas_animation,
    "sb_render_and_overlay_svg": sb_render_and_overlay_svg,
    "sb_tts_and_align_scene": sb_tts_and_align_scene,
    "sb_render_procedural_music": sb_render_procedural_music,
    "sb_stitch_subscene": sb_stitch_subscene,
    "sb_assemble_scene": sb_assemble_scene,
    "sb_assemble_master": sb_assemble_master,
    "sb_audit_video": sb_audit_video,
    "sb_translate_video": sb_translate_video,
}

__all__ = [
    "BudgetExceededError",
    "GATEWAY_OPERATIONS",
    "VideoCallLimitExceededError",
    "load_environment_silently",
    *GATEWAY_OPERATIONS.keys(),
]
