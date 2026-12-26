"""LivelinessAgent for Storyboard AI v2 (RV2 Zero-Freeze Motion Engine).

Runs on ``gemini-4-neon`` with ``thinking_level="medium"`` (configurable via
``cfg.liveliness``). Takes a completed 16:9 whiteboard panel, optional SAM 3
RGBA object layers, the spoken narration beat, and the exact remaining audio
duration ``T`` seconds, and generates clean, self-contained HTML5 Canvas 2D
``function renderFrame(ctx, t, duration, assets) { ... }`` code that:
1. Matches the completed panel pixel-for-pixel at ``t === 0`` (zero jump cut!).
2. Animates SAM-segmented objects gently (breathing, floating, sway), pulses
   selective-color glows, adds tasteful whiteboard vector accents/sparkles/arrows,
   and applies subtle focus pan/zoom — completely eliminating frozen still frames!
3. Self-heals automatically on JS syntax/runtime errors (up to
   ``cfg.liveliness.max_codegen_retries`` retries feeding the exact ``js_error``
   diagnostic back to Gemini).
4. Falls back cleanly to ``render_layered_motion_fallback`` if headless Chrome
   is unavailable so output NEVER freezes on a still frame.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import uuid
from pathlib import Path
from typing import Any, Optional, Sequence

from google.adk import Agent, Context
from google.genai import types
from pydantic import BaseModel

from core.config import StoryboardConfig, get_default_config
from core.cost_engine import attribution_scope, get_current_ledger
from core.model_registry import get_model_registry
from core.run_context import get_current_config, get_current_run_context
from tools import utils
from tools.canvas_animator import (
    CanvasRenderResult,
    ExtractedLayersResult,
    extract_sam_rgba_layers,
    render_canvas_animation,
    render_layered_motion_fallback,
)

logger = logging.getLogger(__name__)


_FORBIDDEN_JS_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bfetch\s*\(", re.IGNORECASE), "Forbidden network call: fetch()"),
    (re.compile(r"\bXMLHttpRequest\b", re.IGNORECASE), "Forbidden network API: XMLHttpRequest"),
    (re.compile(r"\bWebSocket\b", re.IGNORECASE), "Forbidden network API: WebSocket"),
    (re.compile(r"\beval\s*\(", re.IGNORECASE), "Forbidden dynamic execution: eval()"),
    (re.compile(r"\bnew\s+Function\s*\(", re.IGNORECASE), "Forbidden dynamic execution: new Function()"),
    (re.compile(r"\bwhile\s*\(\s*true\s*\)", re.IGNORECASE), "Forbidden infinite loop: while(true)"),
    (re.compile(r"\bfor\s*\(\s*;\s*;\s*\)", re.IGNORECASE), "Forbidden infinite loop: for(;;)"),
    (re.compile(r"\bimportScripts\s*\(", re.IGNORECASE), "Forbidden external loader: importScripts()"),
)


class LivelinessResult(BaseModel):
    """Structured outcome returned by ``LivelinessAgent``."""

    status: str  # "success" | "fallback" | "disabled" | "error"
    video_path: Optional[str] = None
    duration_sec: float = 0.0
    frame_count: int = 0
    backend: str = "canvas_2d"
    attempts: int = 0
    js_retries: int = 0
    layers_used: int = 0
    js_path: Optional[str] = None
    js_code: str = ""
    error: Optional[str] = None


def validate_canvas_js(js_code: str) -> Optional[str]:
    """Fast <1ms pre-flight static validator run BEFORE launching headless Chrome.

    Returns ``None`` when valid, or an exact error description for self-healing retry.
    """
    code = (js_code or "").strip()
    if not code:
        return "Empty Canvas 2D JavaScript code."
    if "renderFrame" not in code:
        return "Missing required `function renderFrame(ctx, t, duration, assets)` definition."
    for pattern, reason in _FORBIDDEN_JS_PATTERNS:
        if pattern.search(code):
            return f"Pre-flight JS security/safety violation: {reason}"
    return None


def _save_liveliness_js_to_work_dir(
    js_code: str,
    work_dir: str,
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
) -> str:
    """Persist generated Canvas 2D JS strictly inside ``work_dir`` (auto-cleaned with work/)."""
    os.makedirs(work_dir, exist_ok=True)
    part_match = re.search(r"(\d+)", str(scene_id or ""))
    sub_match = re.search(r"sub_(\d+)", str(subscene_id or ""))
    p_tag = part_match.group(1) if part_match else "0"
    s_tag = sub_match.group(1) if sub_match else "0"
    uid = uuid.uuid4().hex[:8]
    out_path = os.path.abspath(os.path.join(work_dir, f"liveliness_p{p_tag}_s{s_tag}_{uid}.js"))
    Path(out_path).write_text(js_code, encoding="utf-8")
    return out_path


def extract_video_final_frame(
    video_path: str,
    work_dir: str,
    prefix: str = "liveliness_handoff",
) -> Optional[str]:
    """Extract the exact final frame of ``video_path`` via FFmpeg ``-sseof -0.08`` for 0-jump-cut handoff."""
    if not video_path or not os.path.isfile(video_path):
        return None
    os.makedirs(work_dir, exist_ok=True)
    out_png = os.path.abspath(os.path.join(work_dir, f"{prefix}_{uuid.uuid4().hex[:8]}.png"))
    cmd = [
        "ffmpeg",
        "-y",
        "-sseof",
        "-0.08",
        "-i",
        video_path,
        "-frames:v",
        "1",
        out_png,
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=20)
        if os.path.isfile(out_png) and os.path.getsize(out_png) > 0:
            return out_png
    except (subprocess.SubprocessError, OSError) as exc:
        logger.warning("[LivelinessAgent] Final-frame extraction failed for %s: %s", video_path, exc)
    return None


def _resolve_cfg(config: Optional[StoryboardConfig] = None) -> StoryboardConfig:
    if config is not None:
        return config
    try:
        return get_current_config()
    except Exception:  # pylint: disable=broad-exception-caught
        return get_default_config()


def _extract_js_code(raw_text: str) -> str:
    """Strip markdown code fences and isolate executable Canvas 2D JavaScript."""
    text = (raw_text or "").strip()
    if not text:
        return ""
    fenced = re.search(r"```(?:javascript|js)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    return text


def _pick_accent_hexes(
    selective_colors: Optional[Sequence[str]],
    color_bible: Optional[dict[str, str]] = None,
) -> tuple[str, str]:
    if isinstance(color_bible, dict):
        p_hex = str(color_bible.get("primary_hex") or "").strip()
        s_hex = str(color_bible.get("secondary_hex") or "").strip()
        if p_hex.startswith("#"):
            return (p_hex, s_hex if s_hex.startswith("#") else p_hex)
    joined = " ".join(str(c).lower() for c in (selective_colors or []))
    if "gold" in joined or "amber" in joined or "saffron" in joined:
        return ("#E68A00", "#C62828")
    if "blue" in joined or "cobalt" in joined or "indigo" in joined:
        return ("#1D4ED8", "#C62828")
    if "green" in joined or "emerald" in joined or "teal" in joined:
        return ("#047857", "#D4A017")
    return ("#C62828", "#D4A017")


def build_default_liveliness_js(
    narration: str = "",
    selective_colors: Optional[Sequence[str]] = None,
    color_bible: Optional[dict[str, str]] = None,
) -> str:
    """Deterministic zero-jump-cut HTML5 Canvas 2D fallback script (offline-safe).

    Guarantees pixel-exact match to ``assets.panel`` at ``t === 0``, gentle
    breathing/floating on SAM RGBA layers (or subtle Ken-Burns focus zoom when
    no SAM layers exist), and crisp selective-color whiteboard accent glints.
    """
    del narration
    accent, secondary = _pick_accent_hexes(selective_colors, color_bible=color_bible)
    return (
        "function renderFrame(ctx, t, duration, assets) {\n"
        "  const w = assets.width || 1280;\n"
        "  const h = assets.height || 720;\n"
        "  const dur = Math.max(0.25, duration || 1.0);\n"
        "  const p = Math.max(0, Math.min(1, t / dur));\n"
        "  const ramp = Math.sin(Math.min(1, t / Math.min(0.6, dur)) * Math.PI * 0.5);\n"
        "  ctx.fillStyle = '#FFFFFF';\n"
        "  ctx.fillRect(0, 0, w, h);\n"
        "  const hasMultiLayers = Array.isArray(assets.layers) && assets.layers.length > 1 && assets.backdrop;\n"
        "  if (hasMultiLayers) {\n"
        "    const zoom = 1.0 + 0.018 * p * ramp;\n"
        "    ctx.save();\n"
        "    ctx.translate(w * 0.5, h * 0.5);\n"
        "    ctx.scale(zoom, zoom);\n"
        "    ctx.translate(-w * 0.5, -h * 0.5);\n"
        "    ctx.drawImage(assets.backdrop, 0, 0, w, h);\n"
        "    for (let i = 0; i < assets.layers.length; i++) {\n"
        "      const layer = assets.layers[i];\n"
        "      if (!layer || !layer.img) continue;\n"
        "      const phase = i * 1.35;\n"
        "      const dy = Math.sin(t * 2.1 + phase) * 5.0 * ramp;\n"
        "      const dx = Math.cos(t * 1.4 + phase) * 2.5 * ramp;\n"
        "      const sc = 1.0 + Math.sin(t * 1.7 + phase) * 0.012 * ramp;\n"
        "      const cx = layer.x + layer.w * 0.5;\n"
        "      const cy = layer.y + layer.h * 0.5;\n"
        "      ctx.save();\n"
        "      ctx.translate(cx + dx, cy + dy);\n"
        "      ctx.scale(sc, sc);\n"
        "      ctx.drawImage(layer.img, -layer.w * 0.5, -layer.h * 0.5, layer.w, layer.h);\n"
        "      ctx.restore();\n"
        "    }\n"
        "    ctx.restore();\n"
        "  } else if (assets.panel) {\n"
        "    const zoom = 1.0 + 0.032 * p * ramp;\n"
        "    const panX = Math.sin(p * Math.PI) * 10.0 * ramp;\n"
        "    ctx.save();\n"
        "    ctx.translate(w * 0.5 - panX, h * 0.5);\n"
        "    ctx.scale(zoom, zoom);\n"
        "    ctx.translate(-w * 0.5, -h * 0.5);\n"
        "    ctx.drawImage(assets.panel, 0, 0, w, h);\n"
        "    ctx.restore();\n"
        "  }\n"
        "  if (ramp > 0.001) {\n"
        "    ctx.save();\n"
        "    ctx.globalAlpha = 0.22 * Math.sin(p * Math.PI) * ramp;\n"
        "    for (let k = 0; k < 4; k++) {\n"
        f"      const col = (k % 2 === 0) ? '{accent}' : '{secondary}';\n"
        "      ctx.strokeStyle = col;\n"
        "      ctx.fillStyle = col;\n"
        "      const angle = t * 1.2 + k * 1.57;\n"
        "      const sx = w * (0.22 + 0.19 * k) + Math.cos(angle) * 12.0;\n"
        "      const sy = h * (0.18 + 0.15 * (k % 2)) + Math.sin(angle) * 8.0;\n"
        "      const r = 4.0 + 2.5 * Math.sin(t * 3.0 + k);\n"
        "      ctx.beginPath();\n"
        "      ctx.moveTo(sx - r, sy);\n"
        "      ctx.lineTo(sx + r, sy);\n"
        "      ctx.moveTo(sx, sy - r);\n"
        "      ctx.lineTo(sx, sy + r);\n"
        "      ctx.lineWidth = 1.8;\n"
        "      ctx.stroke();\n"
        "    }\n"
        "    ctx.restore();\n"
        "  }\n"
        "}\n"
    )


def _record_liveliness_llm_usage(
    resp: Any,
    model_id: str,
    *,
    scene_id: Optional[str],
    subscene_id: Optional[str],
    attempt: int,
) -> None:
    ledger = get_current_ledger()
    if ledger is None or resp is None:
        return
    ledger.record_llm_usage(
        model_id=model_id,
        usage_metadata=getattr(resp, "usage_metadata", None),
        agent_name="LivelinessAgent",
        scene_id=scene_id,
        subscene_id=subscene_id,
        metadata={"action": "canvas_2d_codegen", "attempt": attempt},
    )


def generate_liveliness_js_code(
    panel_image_path: str,
    extracted_layers: ExtractedLayersResult,
    duration_sec: float,
    *,
    narration: str = "",
    selective_colors: Optional[Sequence[str]] = None,
    color_bible: Optional[dict[str, str]] = None,
    previous_js_code: Optional[str] = None,
    previous_js_error: Optional[str] = None,
    attempt: int = 1,
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
    config: Optional[StoryboardConfig] = None,
    client: Any = None,
) -> str:
    """Ask ``gemini-4-neon`` (``medium`` thinking) to author Canvas 2D ``renderFrame`` code."""
    cfg = _resolve_cfg(config)
    ledger = get_current_ledger()
    if ledger is not None and ledger.is_hard_cap_exceeded():
        return build_default_liveliness_js(
            narration=narration,
            selective_colors=selective_colors,
            color_bible=color_bible,
        )

    eff_client = client if client is not None else utils.get_genai_client()
    if eff_client is None:
        return build_default_liveliness_js(
            narration=narration,
            selective_colors=selective_colors,
            color_bible=color_bible,
        )

    model_id = cfg.liveliness.model
    thinking_level = cfg.liveliness.thinking_level
    registry = get_model_registry()
    layer_inventory = extracted_layers.to_prompt_inventory()
    primary_hex, secondary_hex = _pick_accent_hexes(selective_colors, color_bible=color_bible)
    primary_name = (
        str(color_bible.get("primary_name") or "").strip()
        if isinstance(color_bible, dict)
        else ""
    ) or (str(selective_colors[0]) if selective_colors else "Primary Accent")
    secondary_name = (
        str(color_bible.get("secondary_name") or "").strip()
        if isinstance(color_bible, dict)
        else ""
    ) or (str(selective_colors[1]) if selective_colors and len(selective_colors) > 1 else "Secondary Accent")

    retry_section = ""
    if previous_js_error:
        retry_section = (
            f"\nPREVIOUS ATTEMPT FAILED WITH JS ERROR:\n{previous_js_error}\n"
            f"PREVIOUS BROKEN CODE:\n{previous_js_code or ''}\n"
            "FIX the JavaScript error completely and output clean, valid, bug-free JS!\n"
        )

    prompt = (
        "You are LivelinessAgent (gemini-4-neon) for Storyboard AI v2.\n"
        "Write ONE clean, self-contained HTML5 Canvas 2D JavaScript function:\n"
        "    function renderFrame(ctx, t, duration, assets) { ... }\n\n"
        f"TARGET DURATION: {duration_sec:.2f} seconds (1280x720 whiteboard panel @ {cfg.liveliness.fps}fps).\n"
        f"SPOKEN NARRATION BEAT: {narration or 'Smooth whiteboard storytelling continuation.'}\n"
        f"COLOR BIBLE (USE THESE EXACT HEXES FOR ALL GLOWS/SPARKLES/ACCENTS): "
        f"Primary {primary_name} ({primary_hex}), Secondary {secondary_name} ({secondary_hex}).\n"
        f"SAM 3 RGBA LAYERS INVENTORY ({len(layer_inventory)} layer(s), mode={extracted_layers.mode}):\n"
        f"{json.dumps(layer_inventory, indent=2)}\n\n"
        "ASSETS CONTRACT PROVIDED AT RUNTIME:\n"
        "- assets.panel: HTMLImageElement of the completed 1280x720 whiteboard panel\n"
        "- assets.backdrop: HTMLImageElement of the clean #FFFFFF-filled backdrop (objects removed)\n"
        "- assets.width (1280), assets.height (720)\n"
        "- assets.layers: Array of {id, label, x, y, w, h, img} transparent RGBA cutouts\n"
        "- assets.byId: Object mapping layer.id -> layer\n\n"
        "NON-NEGOTIABLE RULES:\n"
        "1. ZERO JUMP CUT AT t === 0: Ease all offsets/rotations/overlays smoothly from 0 at t === 0 "
        "(e.g. ramp = Math.sin(Math.min(1, t / 0.5) * Math.PI * 0.5)) so frame 0 matches "
        "assets.panel pixel-for-pixel!\n"
        "2. ZERO DEAD STATIC FRAMES: Keep continuous, tasteful whiteboard motion across the full duration:\n"
        "   - Gently float/breathe/sway individual assets.layers around their original (x, y) "
        "anchor over assets.backdrop.\n"
        "   - Add subtle selective-color glow pulses, delicate hand-drawn vector sparkles/orbits/arrows, "
        "or gentle focus zoom/pan synchronized to the narration beat.\n"
        "   - Keep the #FFFFFF whiteboard crisp and readable (NEVER cover artwork with heavy dark overlays).\n"
        "3. STRICTLY OFFLINE & DETERMINISTIC: Pure Canvas 2D API only. NO network requests, NO external fonts/images, "
        "NO setTimeout/requestAnimationFrame, NO DOM manipulation outside ctx.\n"
        "4. Return ONLY the raw JavaScript code defining `function renderFrame(ctx, t, duration, assets)`.\n"
        f"{retry_section}"
    )

    contents: list[Any] = [prompt]
    if panel_image_path and os.path.isfile(panel_image_path):
        try:
            img_bytes = Path(panel_image_path).read_bytes()
            mime = "image/jpeg" if panel_image_path.lower().endswith((".jpg", ".jpeg")) else "image/png"
            contents.append(types.Part.from_bytes(data=img_bytes, mime_type=mime))
        except OSError:
            pass

    gen_cfg = registry.build_generate_content_config(
        model_id=model_id,
        thinking_level=thinking_level,
        temperature=0.3,
    )
    try:
        resp = eff_client.models.generate_content(
            model=model_id,
            contents=contents,
            config=gen_cfg,
        )
        _record_liveliness_llm_usage(
            resp,
            model_id=model_id,
            scene_id=scene_id,
            subscene_id=subscene_id,
            attempt=attempt,
        )
        js_code = _extract_js_code(getattr(resp, "text", "") or "")
        if "renderFrame" in js_code:
            return js_code
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("[LivelinessAgent] Neon JS codegen failed on attempt %d: %s", attempt, exc)

    return build_default_liveliness_js(
        narration=narration,
        selective_colors=selective_colors,
        color_bible=color_bible,
    )


def generate_panel_liveliness(
    panel_image_path: str,
    duration_sec: float,
    *,
    narration: str = "",
    segmentation_path: Optional[str] = None,
    selective_colors: Optional[Sequence[str]] = None,
    color_bible: Optional[dict[str, str]] = None,
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
    output_dir: Optional[str] = None,
    config: Optional[StoryboardConfig] = None,
    client: Any = None,
    browser_executable_path: Optional[str] = None,
) -> LivelinessResult:
    """Generate a smooth, continuous animated MP4 continuation for a completed whiteboard panel."""
    cfg = _resolve_cfg(config)
    run_ctx = get_current_run_context()

    if not cfg.liveliness.enabled or duration_sec <= 0.1:
        return LivelinessResult(
            status="disabled",
            duration_sec=0.0,
            backend="disabled",
        )

    eff_duration = min(float(duration_sec), float(cfg.liveliness.max_canvas_duration_sec))
    work_dir = output_dir or utils.get_work_dir()
    os.makedirs(work_dir, exist_ok=True)
    fps = int(cfg.liveliness.fps)
    width = int(cfg.execution.output_width)
    height = int(cfg.execution.output_height)

    with attribution_scope(scene_id=scene_id, subscene_id=subscene_id, agent_name="LivelinessAgent"):
        extracted = extract_sam_rgba_layers(
            panel_image_path=panel_image_path,
            segmentation_json_path=segmentation_path,
            work_dir=work_dir,
            width=width,
            height=height,
            run_context=run_ctx,
        )

        # Direct Python layered fallback when configured
        if cfg.liveliness.backend == "python_layered":
            fb_res = render_layered_motion_fallback(
                panel_image_path=panel_image_path,
                duration_sec=eff_duration,
                layers=extracted,
                backdrop_path=extracted.backdrop_path,
                fps=fps,
                width=width,
                height=height,
                output_dir=work_dir,
                run_context=run_ctx,
            )
            return LivelinessResult(
                status="fallback" if fb_res.status == "success" else "error",
                video_path=fb_res.video_path,
                duration_sec=fb_res.duration_sec,
                frame_count=fb_res.frame_count,
                backend=fb_res.backend,
                attempts=1,
                js_retries=0,
                layers_used=len(extracted.layers),
                error=fb_res.error,
            )

        # Canvas 2D Neon codegen + pre-flight validation + sandboxed Playwright render
        # Hard-capped strictly at cfg.liveliness.max_codegen_retries retries (default 2 -> max 3 tries)
        max_retries = max(0, int(cfg.liveliness.max_codegen_retries))
        max_attempts = max_retries + 1
        prev_js: Optional[str] = None
        prev_err: Optional[str] = None
        js_retries = 0
        last_js_path: Optional[str] = None
        last_render: Optional[CanvasRenderResult] = None

        for attempt in range(1, max_attempts + 1):
            js_code = generate_liveliness_js_code(
                panel_image_path=panel_image_path,
                extracted_layers=extracted,
                duration_sec=eff_duration,
                narration=narration,
                selective_colors=selective_colors,
                color_bible=color_bible,
                previous_js_code=prev_js,
                previous_js_error=prev_err,
                attempt=attempt,
                scene_id=scene_id,
                subscene_id=subscene_id,
                config=cfg,
                client=client,
            )
            last_js_path = _save_liveliness_js_to_work_dir(
                js_code,
                work_dir=work_dir,
                scene_id=scene_id,
                subscene_id=subscene_id,
            )

            # Fast <1ms pre-flight static check BEFORE launching Chrome
            preflight_err = validate_canvas_js(js_code)
            if preflight_err is not None:
                if attempt < max_attempts:
                    js_retries += 1
                    prev_js = js_code
                    prev_err = preflight_err
                    logger.warning(
                        "[LivelinessAgent] Pre-flight JS check rejected (retry %d/%d): %s",
                        js_retries,
                        max_retries,
                        preflight_err,
                    )
                    continue
                prev_js = js_code
                prev_err = preflight_err
                break

            render_res = render_canvas_animation(
                panel_image_path=panel_image_path,
                js_render_code=js_code,
                duration_sec=eff_duration,
                layers=extracted,
                backdrop_path=extracted.backdrop_path,
                fps=fps,
                width=width,
                height=height,
                output_dir=work_dir,
                run_context=run_ctx,
                allow_fallback=False,
                browser_executable_path=browser_executable_path,
            )
            last_render = render_res
            if render_res.status == "success" and render_res.video_path:
                return LivelinessResult(
                    status="success",
                    video_path=render_res.video_path,
                    duration_sec=render_res.duration_sec,
                    frame_count=render_res.frame_count,
                    backend=render_res.backend,
                    attempts=attempt,
                    js_retries=js_retries,
                    layers_used=len(extracted.layers),
                    js_path=last_js_path,
                    js_code=js_code,
                )

            if render_res.status == "js_error" and attempt < max_attempts:
                js_retries += 1
                prev_js = js_code
                prev_err = render_res.js_error or render_res.error or "Unknown Canvas 2D JS error"
                logger.warning(
                    "[LivelinessAgent] Canvas 2D JS error (retry %d/%d): %s",
                    js_retries,
                    max_retries,
                    prev_err,
                )
                continue
            break

        # Final clean fallback: never leave a frozen still frame when browser is absent or retries exhausted!
        fb_res = render_layered_motion_fallback(
            panel_image_path=panel_image_path,
            duration_sec=eff_duration,
            layers=extracted,
            backdrop_path=extracted.backdrop_path,
            fps=fps,
            width=width,
            height=height,
            output_dir=work_dir,
            run_context=run_ctx,
        )
        return LivelinessResult(
            status="fallback" if fb_res.status == "success" else "error",
            video_path=fb_res.video_path,
            duration_sec=fb_res.duration_sec,
            frame_count=fb_res.frame_count,
            backend=fb_res.backend,
            attempts=min(max_attempts, js_retries + 1),
            js_retries=js_retries,
            layers_used=len(extracted.layers),
            js_path=last_js_path,
            js_code=prev_js or "",
            error=fb_res.error or prev_err or (last_render.error if last_render else None),
        )


def animate_panel_liveliness_tool(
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
    """ADK tool generating lively HTML5 Canvas 2D animation for a completed whiteboard panel."""
    state = getattr(tool_context, "state", {}) or {}
    try:
        colors = json.loads(selective_colors_json) if selective_colors_json.strip() else []
    except ValueError:
        colors = []
    try:
        parsed_cb = json.loads(color_bible_json) if color_bible_json.strip() else {}
    except ValueError:
        parsed_cb = {}
    eff_color_bible = parsed_cb or state.get("color_bible") or None

    scene_id = f"part_{scene_number}" if scene_number is not None else None
    subscene_id = (
        f"part_{scene_number}_sub_{subscene_number}"
        if scene_number is not None and subscene_number is not None
        else None
    )
    res = generate_panel_liveliness(
        panel_image_path=panel_image_path,
        duration_sec=float(duration_sec),
        narration=narration,
        segmentation_path=segmentation_path.strip() or None,
        selective_colors=colors or None,
        color_bible=eff_color_bible if isinstance(eff_color_bible, dict) else None,
        scene_id=scene_id,
        subscene_id=subscene_id,
    )
    if scene_id and subscene_id:
        state[f"{subscene_id}_liveliness"] = res.model_dump(mode="json")
    return res.model_dump_json()


LIVELINESS_AGENT_INSTRUCTION = (
    "You are LivelinessAgent (gemini-4-neon, medium thinking) for Storyboard AI v2.\n"
    "MISSION: Eliminate frozen still frames after whiteboard hand-drawing completes.\n"
    "Invoke `animate_panel_liveliness_tool` with the completed 16:9 panel image, SAM 3 RGBA "
    "segmentation path (when available), spoken narration beat, and exact remaining duration `T` "
    "seconds. The generated HTML5 Canvas 2D animation MUST match the panel pixel-for-pixel at "
    "`t === 0` (zero jump cut) and animate SAM objects & selective-color whiteboard accents "
    "smoothly across the full duration."
)


def create_liveliness_agent(
    config: Optional[StoryboardConfig] = None,
    model: Optional[Any] = None,
) -> Agent:
    """Build the real ADK 2.11 ``LivelinessAgent`` pinned to ``gemini-4-neon`` (``medium``)."""
    cfg = _resolve_cfg(config)
    registry = get_model_registry()
    model_id = cfg.liveliness.model
    gen_cfg = registry.build_generate_content_config(
        model_id=model_id,
        thinking_level=cfg.liveliness.thinking_level,
        temperature=0.3,
    )
    return Agent(
        name="LivelinessAgent",
        description=(
            "HTML5 Canvas 2D liveliness agent (gemini-4-neon medium). Animates SAM-segmented "
            "whiteboard objects & selective-color accents cleanly after hand-drawing with "
            "0-jump-cut continuity and automatic JS-error self-healing."
        ),
        model=model if model is not None else model_id,
        instruction=LIVELINESS_AGENT_INSTRUCTION,
        generate_content_config=gen_cfg,
        tools=[animate_panel_liveliness_tool],
    )


__all__ = [
    "LIVELINESS_AGENT_INSTRUCTION",
    "LivelinessResult",
    "animate_panel_liveliness_tool",
    "build_default_liveliness_js",
    "create_liveliness_agent",
    "extract_video_final_frame",
    "generate_liveliness_js_code",
    "generate_panel_liveliness",
    "validate_canvas_js",
]
