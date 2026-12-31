"""HTML5 Canvas 2D Sandbox Animator & SAM RGBA Layer Extractor for Storyboard AI v2.

Eliminates dead static holds by turning completed whiteboard panels + SAM 3
DSU-merged RGBA cutouts into crisp, deterministic 1280x720 @ 24fps H.264
animated clips powered by the offline ``window.SB`` Motion Graphics Primitives
Toolkit (``tools/motion_primitives.js``):

1. ``extract_sam_rgba_layers(...)``: Extracts transparent RGBA cutouts per
   SAM 3 DSU-merged semantic group + a clean ``#FFFFFF``-filled backdrop PNG
   and lightweight layer inventory ``[{id, label, x, y, w, h, path}]`` for
   ``LivelinessAgent`` (falls back cleanly to a single base layer when SAM
   segmentation is absent).
2. ``render_canvas_animation(...)``: Sandboxed offline Playwright + system
   Chrome/Edge/Chromium Canvas 2D/WebGL2 renderer (ALL external network requests
   strictly aborted via ``page.route``). Automatically injects
   ``motion_primitives.js`` so ``window.SB`` is always available, loads base
   panel + RGBA layers as data URIs, calls
   ``window.renderFrame(ctx, t, duration, assets, SB)`` deterministically at
   ``t = i / fps`` (backward-compatible with 4-arg ``renderFrame``; ``t = 0``
   matches the completed panel pixel-for-pixel for 0-jump-cut continuity), and
   pipes lossless PNG frames directly into FFmpeg H.264 ``1280x720 @ 24fps
   yuv420p`` in ``work_dir``. Safe inside both sync contexts AND running
   ``asyncio`` event loops.
3. ``render_layered_motion_fallback(...)``: Pure Python/NumPy/OpenCV gentle
   SAM-layer breathing/float + smooth Ken-Burns focus zoom fallback used ONLY
   when Playwright/Chrome is unavailable — never leaves a frozen frame.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from pydantic import BaseModel, Field

from core.run_context import RunContext, get_current_run_context
from . import utils

logger = logging.getLogger(__name__)

DEFAULT_CANVAS_FPS = 24
DEFAULT_CANVAS_WIDTH = 1280
DEFAULT_CANVAS_HEIGHT = 720
MOTION_PRIMITIVES_JS_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "motion_primitives.js")
)


def load_motion_primitives_js() -> str:
    """Reads the offline ``motion_primitives.js`` (``window.SB``) toolkit source."""
    if not os.path.isfile(MOTION_PRIMITIVES_JS_PATH):
        raise FileNotFoundError(
            f"Motion primitives library not found: '{MOTION_PRIMITIVES_JS_PATH}'"
        )
    with open(MOTION_PRIMITIVES_JS_PATH, "r", encoding="utf-8") as handle:
        return handle.read()


class CanvasLayer(BaseModel):
    """Extracted RGBA cutout metadata passed to ``LivelinessAgent`` & Canvas 2D."""

    id: str
    label: str
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: int = Field(ge=1)
    h: int = Field(ge=1)
    path: str


class ExtractedLayersResult(BaseModel):
    """Structured output returned by ``extract_sam_rgba_layers``."""

    panel_image_path: str
    backdrop_path: str
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    mode: str = "single_layer"  # "sam_layers" | "single_layer"
    layers: List[CanvasLayer] = Field(default_factory=list)

    def to_prompt_inventory(self) -> List[Dict[str, Any]]:
        """Returns compact serializable layer descriptors for ``LivelinessAgent``."""
        return [layer.model_dump() for layer in self.layers]


class CanvasRenderResult(BaseModel):
    """Structured outcome returned by ``render_canvas_animation`` & fallback."""

    status: str  # "success" | "js_error" | "browser_unavailable" | "error"
    video_path: Optional[str] = None
    duration_sec: float = 0.0
    frame_count: int = 0
    js_error: Optional[str] = None
    backend: str = "canvas_2d"  # "canvas_2d" | "python_fallback"
    error: Optional[str] = None


def _resolve_work_dir(
    work_dir: Optional[str] = None,
    run_context: Optional[RunContext] = None,
) -> str:
    if work_dir:
        os.makedirs(work_dir, exist_ok=True)
        return os.path.abspath(work_dir)
    ctx = run_context or get_current_run_context()
    if ctx is not None:
        ctx.ensure_dirs()
        return os.path.abspath(str(ctx.work_dir))
    fallback = utils.get_output_dir()
    os.makedirs(fallback, exist_ok=True)
    return os.path.abspath(fallback)


def _safe_slug(text: str, max_len: int = 24) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (text or "").strip().lower()).strip("_")
    return (cleaned or "obj")[:max_len]


def _merge_labeled_masks_dsu(
    labeled_masks: Sequence[Tuple[str, np.ndarray]],
    height: int,
    width: int,
    overlap_threshold: float = 0.3,
) -> List[Tuple[str, np.ndarray]]:
    """Merges overlapping SAM masks via Disjoint Set Union while preserving labels."""
    count = len(labeled_masks)
    if count == 0:
        return []

    parent = list(range(count))

    def _find(idx: int) -> int:
        while parent[idx] != idx:
            parent[idx] = parent[parent[idx]]
            idx = parent[idx]
        return idx

    def _union(i: int, j: int) -> None:
        root_i = _find(i)
        root_j = _find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    for i in range(count):
        for j in range(i + 1, count):
            mask_a = labeled_masks[i][1]
            mask_b = labeled_masks[j][1]
            intersect = cv2.bitwise_and(mask_a, mask_b)
            intersect_area = int(np.sum(intersect == 255))
            if intersect_area > 0:
                area_a = int(np.sum(mask_a == 255))
                area_b = int(np.sum(mask_b == 255))
                min_area = min(area_a, area_b)
                if min_area > 0 and (intersect_area / float(min_area)) > overlap_threshold:
                    _union(i, j)

    grouped_masks: Dict[int, np.ndarray] = {}
    grouped_labels: Dict[int, List[str]] = {}
    for idx, (label, mask) in enumerate(labeled_masks):
        root = _find(idx)
        if root not in grouped_masks:
            grouped_masks[root] = np.zeros((height, width), dtype=np.uint8)
            grouped_labels[root] = []
        grouped_masks[root] = cv2.bitwise_or(grouped_masks[root], mask)
        if label and label not in grouped_labels[root]:
            grouped_labels[root].append(label)

    merged: List[Tuple[str, np.ndarray]] = []
    for root, combined_mask in grouped_masks.items():
        combined_label = " + ".join(grouped_labels[root][:2]) or f"object_{root}"
        merged.append((combined_label, combined_mask))
    return merged


def extract_sam_rgba_layers(
    panel_image_path: str,
    segmentation_json_path: Optional[str] = None,
    work_dir: Optional[str] = None,
    width: int = DEFAULT_CANVAS_WIDTH,
    height: int = DEFAULT_CANVAS_HEIGHT,
    run_context: Optional[RunContext] = None,
) -> ExtractedLayersResult:
    """Extracts clean RGBA transparent cutouts per SAM 3 DSU-merged object + #FFFFFF backdrop.

    When ``segmentation_json_path`` is absent, unreadable, or contains no valid focal
    masks, returns the full panel cleanly as a single RGBA layer (``mode="single_layer"``).
    """
    if not panel_image_path or not os.path.isfile(panel_image_path):
        raise FileNotFoundError(f"Panel image not found: '{panel_image_path}'")

    panel_bgr = cv2.imread(panel_image_path)
    if panel_bgr is None:
        raise ValueError(f"OpenCV could not read panel image: '{panel_image_path}'")

    if panel_bgr.shape[1] != width or panel_bgr.shape[0] != height:
        panel_bgr = cv2.resize(panel_bgr, (width, height), interpolation=cv2.INTER_LANCZOS4)

    target_dir = _resolve_work_dir(work_dir=work_dir, run_context=run_context)
    token = uuid.uuid4().hex[:8]
    abs_panel_path = os.path.abspath(panel_image_path)

    labeled_masks: List[Tuple[str, np.ndarray]] = []
    if segmentation_json_path and os.path.isfile(segmentation_json_path):
        try:
            with open(segmentation_json_path, "r", encoding="utf-8") as handle:
                seg_data = json.load(handle)
            for obj_name, obj_seg in (seg_data.get("segmentations") or {}).items():
                if not isinstance(obj_seg, dict) or "masks_base64" not in obj_seg:
                    continue
                full_mask = np.zeros((height, width), dtype=np.uint8)
                has_pixels = False
                for b64_mask in obj_seg.get("masks_base64") or []:
                    try:
                        mask_bytes = base64.b64decode(b64_mask)
                        mask_arr = np.frombuffer(mask_bytes, np.uint8)
                        decoded = cv2.imdecode(mask_arr, cv2.IMREAD_GRAYSCALE)
                    except Exception:  # pylint: disable=broad-exception-caught
                        continue
                    if decoded is not None:
                        resized_mask = cv2.resize(decoded, (width, height))
                        _, binary = cv2.threshold(resized_mask, 127, 255, cv2.THRESH_BINARY)
                        full_mask = cv2.bitwise_or(full_mask, binary)
                        has_pixels = True
                if has_pixels and np.any(full_mask == 255):
                    labeled_masks.append((str(obj_name).strip() or "object", full_mask))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                "Could not parse SAM segmentation '%s' (%s); using single base layer.",
                segmentation_json_path,
                exc,
            )

    merged_groups = _merge_labeled_masks_dsu(labeled_masks, height=height, width=width)
    total_area = float(width * height)
    valid_groups: List[Tuple[str, np.ndarray]] = []
    for label, mask in merged_groups:
        area = float(np.sum(mask == 255))
        # Skip tiny noise specks and degenerate full-canvas masks
        if 64.0 <= area <= 0.88 * total_area:
            valid_groups.append((label, mask))

    if not valid_groups:
        # Clean single-layer mode: full panel RGBA + pure #FFFFFF backdrop
        layer_bgra = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2BGRA)
        layer_path = os.path.abspath(
            os.path.join(target_dir, f"layer_0_full_panel_{token}.png")
        )
        backdrop_path = os.path.abspath(os.path.join(target_dir, f"backdrop_{token}.png"))
        cv2.imwrite(layer_path, layer_bgra)
        white_backdrop = np.full((height, width, 3), 255, dtype=np.uint8)
        cv2.imwrite(backdrop_path, white_backdrop)
        return ExtractedLayersResult(
            panel_image_path=abs_panel_path,
            backdrop_path=backdrop_path,
            width=width,
            height=height,
            mode="single_layer",
            layers=[
                CanvasLayer(
                    id="layer_0",
                    label="full_panel",
                    x=0,
                    y=0,
                    w=width,
                    h=height,
                    path=layer_path,
                )
            ],
        )

    # Extract each DSU-merged object into a tight transparent RGBA cutout + #FFFFFF backdrop
    layers: List[CanvasLayer] = []
    union_mask = np.zeros((height, width), dtype=np.uint8)
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for idx, (label, mask) in enumerate(valid_groups):
        rect_x, rect_y, rect_w, rect_h = cv2.boundingRect(mask)
        pad = 2
        box_x = max(0, rect_x - pad)
        box_y = max(0, rect_y - pad)
        box_x2 = min(width, rect_x + rect_w + pad)
        box_y2 = min(height, rect_y + rect_h + pad)
        box_w = max(1, box_x2 - box_x)
        box_h = max(1, box_y2 - box_y)

        crop_bgr = panel_bgr[box_y:box_y2, box_x:box_x2].copy()
        crop_mask = mask[box_y:box_y2, box_x:box_x2]

        # Set transparent pixels RGB to white to avoid dark edge halo when compositing
        crop_bgr[crop_mask == 0] = (255, 255, 255)
        crop_bgra = np.dstack([crop_bgr, crop_mask])

        layer_id = f"layer_{idx}"
        layer_filename = f"{layer_id}_{_safe_slug(label)}_{token}.png"
        layer_path = os.path.abspath(os.path.join(target_dir, layer_filename))
        cv2.imwrite(layer_path, crop_bgra)

        layers.append(
            CanvasLayer(
                id=layer_id,
                label=label,
                x=int(box_x),
                y=int(box_y),
                w=int(box_w),
                h=int(box_h),
                path=layer_path,
            )
        )
        union_mask = cv2.bitwise_or(union_mask, mask)

    # Slightly dilate union mask so no dark fringe residue remains on the #FFFFFF backdrop
    clean_union = cv2.dilate(union_mask, dilate_kernel, iterations=1)
    backdrop_bgr = panel_bgr.copy()
    backdrop_bgr[clean_union == 255] = (255, 255, 255)
    backdrop_path = os.path.abspath(os.path.join(target_dir, f"backdrop_{token}.png"))
    cv2.imwrite(backdrop_path, backdrop_bgr)

    return ExtractedLayersResult(
        panel_image_path=abs_panel_path,
        backdrop_path=backdrop_path,
        width=width,
        height=height,
        mode="sam_layers",
        layers=layers,
    )


# ---------------------------------------------------------------------------
# System Browser Auto-Detection & Sandboxed Playwright Canvas 2D Renderer
# ---------------------------------------------------------------------------


def detect_browser_executable(explicit_path: Optional[str] = None) -> Optional[str]:
    """Auto-detects installed Chrome/Edge/Chromium binary for headless Playwright."""
    candidates: List[str] = []
    if explicit_path:
        candidates.append(explicit_path)

    for env_var in (
        "PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH",
        "PLAYWRIGHT_CHROME_PATH",
        "STORYBOARD_CHROME_PATH",
        "CHROME_PATH",
    ):
        val = os.environ.get(env_var)
        if val:
            candidates.append(val)

    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA", "")
        candidates.extend(
            [
                r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                os.path.join(local_app_data, r"Google\Chrome\Application\chrome.exe")
                if local_app_data
                else "",
                r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            ]
        )
    else:
        for name in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable"):
            found = shutil.which(name)
            if found:
                candidates.append(found)
        candidates.extend(
            [
                "/usr/bin/chromium",
                "/usr/bin/chromium-browser",
                "/usr/bin/google-chrome",
                "/usr/bin/google-chrome-stable",
            ]
        )

    for path in candidates:
        if path and os.path.isfile(path):
            return os.path.abspath(path)
    return None


def _strip_js_fences(raw_code: str) -> str:
    cleaned = (raw_code or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:javascript|js|ts)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _encode_file_data_uri(image_path: str) -> str:
    low = image_path.lower()
    mime = "image/jpeg" if low.endswith((".jpg", ".jpeg")) else "image/png"
    with open(image_path, "rb") as handle:
        encoded = base64.b64encode(handle.read()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _normalize_layers_arg(
    layers: Optional[Union[ExtractedLayersResult, Sequence[Union[CanvasLayer, Mapping[str, Any]]]]],
    backdrop_path: Optional[str],
) -> Tuple[List[CanvasLayer], Optional[str]]:
    eff_backdrop = backdrop_path
    if layers is None:
        return [], eff_backdrop
    if isinstance(layers, ExtractedLayersResult):
        if not eff_backdrop:
            eff_backdrop = layers.backdrop_path
        return list(layers.layers), eff_backdrop

    parsed: List[CanvasLayer] = []
    for item in layers:
        if isinstance(item, CanvasLayer):
            parsed.append(item)
        elif isinstance(item, Mapping):
            parsed.append(CanvasLayer.model_validate(dict(item)))
        else:
            raise TypeError(f"Unsupported canvas layer type: {type(item).__name__}")
    return parsed, eff_backdrop


def _build_canvas_host_html(width: int, height: int) -> str:
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<style>html,body{margin:0;padding:0;background:#fff;overflow:hidden;}"
        "canvas{display:block;}</style></head><body>"
        f"<canvas id='stage' width='{width}' height='{height}'></canvas>"
        "<script>"
        "window.__ASSETS__ = null;"
        "window.__LOAD_IMAGE__ = function(src) {"
        "  return new Promise(function(resolve, reject) {"
        "    var img = new Image();"
        "    img.onload = function() { resolve(img); };"
        "    img.onerror = function() { reject(new Error('Failed loading data URI image')); };"
        "    img.src = src;"
        "  });"
        "};"
        "window.__INIT_ASSETS__ = async function(manifest) {"
        "  var panelImg = await window.__LOAD_IMAGE__(manifest.panelUri);"
        "  var backdropImg = manifest.backdropUri ? await window.__LOAD_IMAGE__(manifest.backdropUri) : panelImg;"
        "  var loadedLayers = [];"
        "  var byId = {};"
        "  for (var i = 0; i < manifest.layers.length; i++) {"
        "    var entry = manifest.layers[i];"
        "    var img = await window.__LOAD_IMAGE__(entry.uri);"
        "    var obj = {"
        "      id: entry.id, label: entry.label,"
        "      x: entry.x, y: entry.y, w: entry.w, h: entry.h, img: img"
        "    };"
        "    loadedLayers.push(obj);"
        "    byId[entry.id] = obj;"
        "  }"
        "  window.__ASSETS__ = {"
        "    panel: panelImg, backdrop: backdropImg,"
        "    width: manifest.width, height: manifest.height,"
        "    layers: loadedLayers, byId: byId"
        "  };"
        "  return { count: loadedLayers.length };"
        "};"
        "window.__RENDER_AT__ = function(t, duration) {"
        "  if (typeof window.renderFrame !== 'function') {"
        "    return { error: 'window.renderFrame(ctx, t, duration, assets, SB) is not defined.' };"
        "  }"
        "  var canvas = document.getElementById('stage');"
        "  var ctx = canvas.getContext('2d');"
        "  var assets = window.__ASSETS__;"
        "  ctx.save();"
        "  try {"
        "    ctx.setTransform(1, 0, 0, 1, 0, 0);"
        "    ctx.globalAlpha = 1.0;"
        "    ctx.globalCompositeOperation = 'source-over';"
        "    ctx.fillStyle = '#FFFFFF';"
        "    ctx.fillRect(0, 0, canvas.width, canvas.height);"
        "    if (assets && assets.panel) {"
        "      ctx.drawImage(assets.panel, 0, 0, canvas.width, canvas.height);"
        "    }"
        "    window.renderFrame(ctx, t, duration, assets, window.SB);"
        "  } catch (err) {"
        "    return { error: String(err && err.stack ? err.stack : err) };"
        "  } finally {"
        "    ctx.restore();"
        "  }"
        "  return { png: canvas.toDataURL('image/png').slice(22) };"
        "};"
        "</script></body></html>"
    )


def _render_canvas_via_playwright_sync(
    panel_image_path: str,
    cleaned_js: str,
    duration_sec: float,
    parsed_layers: Sequence[CanvasLayer],
    eff_backdrop_path: Optional[str],
    fps: int,
    width: int,
    height: int,
    final_mp4: str,
    browser_executable_path: Optional[str],
    timeout_sec: float,
) -> CanvasRenderResult:
    """Runs headless sandboxed Chromium Canvas 2D capture piped straight into FFmpeg."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        return CanvasRenderResult(
            status="browser_unavailable",
            backend="canvas_2d",
            error=f"Playwright is not installed: {exc}",
        )

    executable = detect_browser_executable(browser_executable_path)
    total_frames = max(2, int(round(duration_sec * fps)))

    manifest_payload: Dict[str, Any] = {
        "panelUri": _encode_file_data_uri(panel_image_path),
        "backdropUri": (
            _encode_file_data_uri(eff_backdrop_path)
            if eff_backdrop_path and os.path.isfile(eff_backdrop_path)
            else None
        ),
        "width": width,
        "height": height,
        "layers": [
            {
                "id": layer.id,
                "label": layer.label,
                "x": layer.x,
                "y": layer.y,
                "w": layer.w,
                "h": layer.h,
                "uri": _encode_file_data_uri(layer.path),
            }
            for layer in parsed_layers
            if os.path.isfile(layer.path)
        ],
    }

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "warning",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-vf",
        "scale=flags=accurate_rnd+full_chroma_int",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-preset",
        "fast",
        "-r",
        str(fps),
        "-an",
        final_mp4,
    ]

    page_errors: List[str] = []

    try:
        with sync_playwright() as playwright_ctx:
            launch_kwargs: Dict[str, Any] = {
                "headless": True,
                "args": [
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-background-networking",
                    "--disable-sync",
                    "--disable-extensions",
                ],
            }
            if executable:
                launch_kwargs["executable_path"] = executable

            try:
                browser = playwright_ctx.chromium.launch(**launch_kwargs)
            except Exception as launch_exc:  # pylint: disable=broad-exception-caught
                return CanvasRenderResult(
                    status="browser_unavailable",
                    backend="canvas_2d",
                    error=f"Could not launch Chromium/Chrome for Canvas 2D: {launch_exc}",
                )

            try:
                context = browser.new_context(
                    viewport={"width": width, "height": height},
                    offline=True,
                )
                page = context.new_page()
                page.set_default_timeout(int(timeout_sec * 1000))

                # Strictly abort ALL external network requests (zero outbound HTTP/WS/file)
                def _sandbox_route(route: Any) -> None:
                    req_url = str(getattr(route.request, "url", "") or "")
                    if req_url.startswith(("data:", "about:", "blob:")):
                        route.continue_()
                    else:
                        route.abort("blockedbyclient")

                page.route("**/*", _sandbox_route)
                page.on("pageerror", lambda err: page_errors.append(str(err)))

                page.set_content(_build_canvas_host_html(width, height), wait_until="load")
                # Automatically inject deterministic window.SB Motion Primitives Toolkit
                page.add_script_tag(content=load_motion_primitives_js())
                page.evaluate("(m) => window.__INIT_ASSETS__(m)", manifest_payload)

                # Inject user/LivelinessAgent JS renderFrame code with syntax error capture
                try:
                    page.add_script_tag(content=cleaned_js)
                except Exception as script_exc:  # pylint: disable=broad-exception-caught
                    err_msg = "; ".join(page_errors) if page_errors else str(script_exc)
                    return CanvasRenderResult(
                        status="js_error",
                        js_error=f"JS syntax/load error: {err_msg}",
                        backend="canvas_2d",
                        error=err_msg,
                    )

                if page_errors:
                    err_msg = "; ".join(page_errors)
                    return CanvasRenderResult(
                        status="js_error",
                        js_error=f"JS page error during load: {err_msg}",
                        backend="canvas_2d",
                        error=err_msg,
                    )

                has_fn = page.evaluate("() => typeof window.renderFrame === 'function'")
                if not has_fn:
                    err_msg = (
                        "Injected JS did not define global function "
                        "renderFrame(ctx, t, duration, assets, SB)."
                    )
                    return CanvasRenderResult(
                        status="js_error",
                        js_error=err_msg,
                        backend="canvas_2d",
                        error=err_msg,
                    )

                with tempfile.TemporaryFile() as stderr_tmp:
                    with subprocess.Popen(
                        ffmpeg_cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=stderr_tmp,
                    ) as ffmpeg_proc:
                        for frame_idx in range(total_frames):
                            time_sec = round(frame_idx / float(fps), 6)
                            step_res = page.evaluate(
                                "([tVal, durVal]) => window.__RENDER_AT__(tVal, durVal)",
                                [time_sec, float(duration_sec)],
                            )
                            if not isinstance(step_res, dict) or step_res.get("error") or page_errors:
                                err_msg = (
                                    str(step_res.get("error"))
                                    if isinstance(step_res, dict) and step_res.get("error")
                                    else "; ".join(page_errors) or "Unknown JS frame render error."
                                )
                                _abort_ffmpeg_process(ffmpeg_proc, final_mp4)
                                return CanvasRenderResult(
                                    status="js_error",
                                    js_error=f"Frame {frame_idx} (t={time_sec}s): {err_msg}",
                                    backend="canvas_2d",
                                    error=err_msg,
                                )

                            png_b64 = step_res.get("png") or ""
                            if not png_b64 or ffmpeg_proc.stdin is None:
                                _abort_ffmpeg_process(ffmpeg_proc, final_mp4)
                                return CanvasRenderResult(
                                    status="error",
                                    backend="canvas_2d",
                                    error=f"Empty PNG frame at index {frame_idx}.",
                                )
                            ffmpeg_proc.stdin.write(base64.b64decode(png_b64))

                        if ffmpeg_proc.stdin is not None:
                            ffmpeg_proc.stdin.flush()
                            ffmpeg_proc.stdin.close()
                        ffmpeg_proc.wait(timeout=timeout_sec)
                        if ffmpeg_proc.returncode != 0:
                            stderr_tmp.seek(0)
                            stderr_txt = stderr_tmp.read().decode("utf-8", errors="ignore")[-600:]
                            return CanvasRenderResult(
                                status="error",
                                backend="canvas_2d",
                                error=f"FFmpeg encode failed (rc={ffmpeg_proc.returncode}): {stderr_txt}",
                            )
            finally:
                browser.close()
    except Exception as exc:  # pylint: disable=broad-exception-caught
        _abort_ffmpeg_process(None, final_mp4)
        return CanvasRenderResult(
            status="error",
            backend="canvas_2d",
            error=f"Canvas 2D render failed: {exc}",
        )

    actual_dur = round(total_frames / float(max(1, fps)), 3)
    return CanvasRenderResult(
        status="success",
        video_path=os.path.abspath(final_mp4),
        duration_sec=actual_dur,
        frame_count=total_frames,
        js_error=None,
        backend="canvas_2d",
    )


def _abort_ffmpeg_process(
    proc: Optional[subprocess.Popen[bytes]],
    partial_output: str,
) -> None:
    if proc is not None:
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.kill()
            proc.wait(timeout=5.0)
        except Exception:  # pylint: disable=broad-exception-caught
            pass
    if partial_output and os.path.isfile(partial_output):
        try:
            os.remove(partial_output)
        except OSError:
            pass


def render_canvas_animation(
    panel_image_path: str,
    js_render_code: str,
    duration_sec: float,
    layers: Optional[
        Union[ExtractedLayersResult, Sequence[Union[CanvasLayer, Mapping[str, Any]]]]
    ] = None,
    backdrop_path: Optional[str] = None,
    fps: int = DEFAULT_CANVAS_FPS,
    width: int = DEFAULT_CANVAS_WIDTH,
    height: int = DEFAULT_CANVAS_HEIGHT,
    output_dir: Optional[str] = None,
    run_context: Optional[RunContext] = None,
    allow_fallback: bool = False,
    browser_executable_path: Optional[str] = None,
    timeout_sec: float = 60.0,
) -> CanvasRenderResult:
    """Renders sandboxed HTML5 Canvas 2D JS animation to 1280x720@25fps H.264 MP4.

    Safe to call from both synchronous code and running ``asyncio`` event loops.
    Returns ``status="js_error"`` with exact diagnostics when injected JS throws so
    ``LivelinessAgent`` can self-heal and retry.
    """
    if not panel_image_path or not os.path.isfile(panel_image_path):
        return CanvasRenderResult(
            status="error",
            backend="canvas_2d",
            error=f"Panel image not found: '{panel_image_path}'",
        )
    if float(duration_sec) <= 0.0:
        return CanvasRenderResult(
            status="error",
            backend="canvas_2d",
            error=f"duration_sec must be > 0, got {duration_sec}",
        )

    cleaned_js = _strip_js_fences(js_render_code)
    if not cleaned_js:
        return CanvasRenderResult(
            status="js_error",
            js_error="Empty js_render_code provided.",
            backend="canvas_2d",
            error="Empty js_render_code provided.",
        )

    parsed_layers, eff_backdrop = _normalize_layers_arg(layers, backdrop_path)
    target_dir = _resolve_work_dir(work_dir=output_dir, run_context=run_context)
    final_mp4 = os.path.abspath(
        os.path.join(target_dir, f"canvas_anim_{uuid.uuid4().hex[:8]}.mp4")
    )

    try:
        asyncio.get_running_loop()
        in_running_loop = True
    except RuntimeError:
        in_running_loop = False

    if in_running_loop:
        # Avoid Playwright sync-API-inside-asyncio-loop error cleanly via worker thread
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(
                _render_canvas_via_playwright_sync,
                panel_image_path,
                cleaned_js,
                float(duration_sec),
                parsed_layers,
                eff_backdrop,
                int(fps),
                int(width),
                int(height),
                final_mp4,
                browser_executable_path,
                float(timeout_sec),
            ).result()
    else:
        result = _render_canvas_via_playwright_sync(
            panel_image_path=panel_image_path,
            cleaned_js=cleaned_js,
            duration_sec=float(duration_sec),
            parsed_layers=parsed_layers,
            eff_backdrop_path=eff_backdrop,
            fps=int(fps),
            width=int(width),
            height=int(height),
            final_mp4=final_mp4,
            browser_executable_path=browser_executable_path,
            timeout_sec=float(timeout_sec),
        )

    if result.status == "browser_unavailable" and allow_fallback:
        logger.warning(
            "Headless browser unavailable (%s); invoking pure-Python layered motion fallback.",
            result.error,
        )
        return render_layered_motion_fallback(
            panel_image_path=panel_image_path,
            duration_sec=duration_sec,
            layers=parsed_layers,
            backdrop_path=eff_backdrop,
            fps=fps,
            width=width,
            height=height,
            output_dir=target_dir,
            run_context=run_context,
        )
    return result


async def render_canvas_animation_async(
    panel_image_path: str,
    js_render_code: str,
    duration_sec: float,
    layers: Optional[
        Union[ExtractedLayersResult, Sequence[Union[CanvasLayer, Mapping[str, Any]]]]
    ] = None,
    backdrop_path: Optional[str] = None,
    fps: int = DEFAULT_CANVAS_FPS,
    width: int = DEFAULT_CANVAS_WIDTH,
    height: int = DEFAULT_CANVAS_HEIGHT,
    output_dir: Optional[str] = None,
    run_context: Optional[RunContext] = None,
    allow_fallback: bool = False,
    browser_executable_path: Optional[str] = None,
    timeout_sec: float = 60.0,
) -> CanvasRenderResult:
    """Async wrapper for ADK agents executing Canvas 2D rendering off the event loop."""
    return await asyncio.to_thread(
        render_canvas_animation,
        panel_image_path=panel_image_path,
        js_render_code=js_render_code,
        duration_sec=duration_sec,
        layers=layers,
        backdrop_path=backdrop_path,
        fps=fps,
        width=width,
        height=height,
        output_dir=output_dir,
        run_context=run_context,
        allow_fallback=allow_fallback,
        browser_executable_path=browser_executable_path,
        timeout_sec=timeout_sec,
    )


# ---------------------------------------------------------------------------
# Pure Python/NumPy/OpenCV Layered Motion Fallback (Zero Frozen Frames!)
# ---------------------------------------------------------------------------


def _alpha_blit_layer(
    canvas_bgr: np.ndarray,
    layer_bgra: np.ndarray,
    dest_x: int,
    dest_y: int,
) -> None:
    """Alpha-blends a BGRA cutout onto ``canvas_bgr`` in-place with bounds clipping."""
    canvas_h, canvas_w = canvas_bgr.shape[:2]
    layer_h, layer_w = layer_bgra.shape[:2]

    src_x0 = max(0, -dest_x)
    src_y0 = max(0, -dest_y)
    dst_x0 = max(0, dest_x)
    dst_y0 = max(0, dest_y)

    copy_w = min(layer_w - src_x0, canvas_w - dst_x0)
    copy_h = min(layer_h - src_y0, canvas_h - dst_y0)
    if copy_w <= 0 or copy_h <= 0:
        return

    src_patch = layer_bgra[src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w]
    alpha = src_patch[:, :, 3:4].astype(np.float32) / 255.0
    fg_bgr = src_patch[:, :, :3].astype(np.float32)
    dst_slice = canvas_bgr[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w]
    blended = fg_bgr * alpha + dst_slice.astype(np.float32) * (1.0 - alpha)
    canvas_bgr[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = np.clip(
        np.rint(blended), 0.0, 255.0
    ).astype(np.uint8)


def _apply_smooth_ken_burns(
    frame_bgr: np.ndarray,
    zoom: float,
    pan_x_px: float,
    pan_y_px: float,
) -> np.ndarray:
    """Applies subtle sub-pixel Ken-Burns zoom + pan preserving crisp whiteboard edges."""
    if abs(zoom - 1.0) < 1e-4 and abs(pan_x_px) < 1e-3 and abs(pan_y_px) < 1e-3:
        return frame_bgr
    height, width = frame_bgr.shape[:2]
    center_x = width / 2.0
    center_y = height / 2.0
    matrix = np.array(
        [
            [zoom, 0.0, center_x * (1.0 - zoom) + pan_x_px],
            [0.0, zoom, center_y * (1.0 - zoom) + pan_y_px],
        ],
        dtype=np.float32,
    )
    return cv2.warpAffine(
        frame_bgr,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def render_layered_motion_fallback(
    panel_image_path: str,
    duration_sec: float,
    layers: Optional[
        Union[ExtractedLayersResult, Sequence[Union[CanvasLayer, Mapping[str, Any]]]]
    ] = None,
    backdrop_path: Optional[str] = None,
    fps: int = DEFAULT_CANVAS_FPS,
    width: int = DEFAULT_CANVAS_WIDTH,
    height: int = DEFAULT_CANVAS_HEIGHT,
    output_dir: Optional[str] = None,
    run_context: Optional[RunContext] = None,
) -> CanvasRenderResult:
    """Pure Python/NumPy/OpenCV gentle SAM-layer breathing + Ken-Burns zoom fallback.

    Starts at exact panel identity at ``t=0`` (0-jump-cut continuity) and keeps
    every frame smoothly alive when headless Chrome/Playwright is unavailable.
    """
    if not panel_image_path or not os.path.isfile(panel_image_path):
        return CanvasRenderResult(
            status="error",
            backend="python_fallback",
            error=f"Panel image not found: '{panel_image_path}'",
        )
    if float(duration_sec) <= 0.0:
        return CanvasRenderResult(
            status="error",
            backend="python_fallback",
            error=f"duration_sec must be > 0, got {duration_sec}",
        )

    panel_bgr = cv2.imread(panel_image_path)
    if panel_bgr is None:
        return CanvasRenderResult(
            status="error",
            backend="python_fallback",
            error=f"Could not read panel image: '{panel_image_path}'",
        )
    if panel_bgr.shape[1] != width or panel_bgr.shape[0] != height:
        panel_bgr = cv2.resize(panel_bgr, (width, height), interpolation=cv2.INTER_LANCZOS4)

    parsed_layers, eff_backdrop = _normalize_layers_arg(layers, backdrop_path)
    loaded_layers: List[Tuple[CanvasLayer, np.ndarray]] = []
    for layer in parsed_layers:
        if os.path.isfile(layer.path):
            layer_img = cv2.imread(layer.path, cv2.IMREAD_UNCHANGED)
            if layer_img is not None and layer_img.ndim == 3 and layer_img.shape[2] == 4:
                loaded_layers.append((layer, layer_img))

    use_sam_layers = (
        len(loaded_layers) > 0
        and not (len(loaded_layers) == 1 and loaded_layers[0][0].label == "full_panel")
        and eff_backdrop is not None
        and os.path.isfile(eff_backdrop)
    )
    backdrop_bgr = panel_bgr
    if use_sam_layers and eff_backdrop is not None:
        raw_bg = cv2.imread(eff_backdrop)
        if raw_bg is not None:
            backdrop_bgr = (
                cv2.resize(raw_bg, (width, height), interpolation=cv2.INTER_LANCZOS4)
                if (raw_bg.shape[1] != width or raw_bg.shape[0] != height)
                else raw_bg
            )
        else:
            use_sam_layers = False

    target_dir = _resolve_work_dir(work_dir=output_dir, run_context=run_context)
    final_mp4 = os.path.abspath(
        os.path.join(target_dir, f"motion_fallback_{uuid.uuid4().hex[:8]}.mp4")
    )
    total_frames = max(2, int(round(duration_sec * fps)))

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "warning",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-vf",
        "scale=flags=accurate_rnd+full_chroma_int",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-preset",
        "fast",
        "-r",
        str(fps),
        "-an",
        final_mp4,
    ]

    try:
        with tempfile.TemporaryFile() as stderr_tmp:
            with subprocess.Popen(
                ffmpeg_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=stderr_tmp,
            ) as proc:
                for frame_idx in range(total_frames):
                    progress = frame_idx / float(max(1, total_frames - 1))
                    time_sec = frame_idx / float(max(1, fps))
                    # Smooth ease-in guarantees t=0 matches the completed panel pixel-for-pixel
                    ease_in = min(1.0, time_sec / 0.35) if time_sec > 0.0 else 0.0
                    smooth_prog = 0.5 - 0.5 * math.cos(math.pi * progress)

                    if frame_idx == 0:
                        frame = panel_bgr.copy()
                    elif use_sam_layers:
                        frame = backdrop_bgr.copy()
                        for idx, (layer, layer_bgra) in enumerate(loaded_layers):
                            phase = idx * 1.15
                            wave = math.sin(time_sec * 2.2 + phase) * ease_in
                            float_y = -wave * 6.0
                            float_x = math.cos(time_sec * 1.4 + phase) * 2.5 * ease_in
                            scale = 1.0 + 0.014 * wave

                            scaled_w = max(1, int(round(layer.w * scale)))
                            scaled_h = max(1, int(round(layer.h * scale)))
                            if scaled_w != layer_bgra.shape[1] or scaled_h != layer_bgra.shape[0]:
                                resized_layer = cv2.resize(
                                    layer_bgra, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR
                                )
                            else:
                                resized_layer = layer_bgra

                            dest_x = int(round(layer.x + (layer.w - scaled_w) / 2.0 + float_x))
                            dest_y = int(round(layer.y + (layer.h - scaled_h) / 2.0 + float_y))
                            _alpha_blit_layer(frame, resized_layer, dest_x, dest_y)

                        frame = _apply_smooth_ken_burns(
                            frame,
                            zoom=1.0 + 0.025 * smooth_prog,
                            pan_x_px=math.sin(progress * math.pi) * 6.0,
                            pan_y_px=0.0,
                        )
                    else:
                        frame = _apply_smooth_ken_burns(
                            panel_bgr,
                            zoom=1.0 + 0.045 * smooth_prog,
                            pan_x_px=math.sin(progress * math.pi) * 14.0,
                            pan_y_px=-math.sin(progress * math.pi) * 6.0,
                        )

                    if proc.stdin is not None:
                        proc.stdin.write(frame.tobytes())

                if proc.stdin is not None:
                    proc.stdin.flush()
                    proc.stdin.close()
                proc.wait(timeout=60.0)
                if proc.returncode != 0:
                    stderr_tmp.seek(0)
                    stderr_txt = stderr_tmp.read().decode("utf-8", errors="ignore")[-600:]
                    return CanvasRenderResult(
                        status="error",
                        backend="python_fallback",
                        error=f"Fallback FFmpeg encode failed (rc={proc.returncode}): {stderr_txt}",
                    )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        _abort_ffmpeg_process(None, final_mp4)
        return CanvasRenderResult(
            status="error",
            backend="python_fallback",
            error=f"Layered motion fallback failed: {exc}",
        )

    return CanvasRenderResult(
        status="success",
        video_path=os.path.abspath(final_mp4),
        duration_sec=round(total_frames / float(max(1, fps)), 3),
        frame_count=total_frames,
        js_error=None,
        backend="python_fallback",
    )


__all__ = [
    "CanvasLayer",
    "CanvasRenderResult",
    "DEFAULT_CANVAS_FPS",
    "DEFAULT_CANVAS_HEIGHT",
    "DEFAULT_CANVAS_WIDTH",
    "ExtractedLayersResult",
    "MOTION_PRIMITIVES_JS_PATH",
    "detect_browser_executable",
    "extract_sam_rgba_layers",
    "load_motion_primitives_js",
    "render_canvas_animation",
    "render_canvas_animation_async",
    "render_layered_motion_fallback",
]
