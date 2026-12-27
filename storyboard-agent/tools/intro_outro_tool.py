"""Language-Agnostic YouTube Intro (2.5s) & Outro (3.0s) Whiteboard Bumper Tool.

Renders crisp, `$0.00`-cost local H.264 `1280x720 @ 24fps yuv420p` + `44100 Hz`
stereo AAC intro and outro bumpers matched to the story's Color Bible on a pure
`#FFFFFF` dry-erase whiteboard canvas:

- ``generate_intro_bumper(...)``: Animated Color-Bible ink flourish lines, corner
  accents, gentle 4-point sparkles, smooth `#FFFFFF` fade-in/out, warm procedural
  pentatonic chime & marker swoosh (`-18 dB`), and EITHER a 2x-supersampled
  PyMuPDF/HarfBuzz pure-vector `<svg>` story title (100% native Marathi/Hindi
  Devanagari, English, or ANY script — ZERO hardcoded English text!) OR a sleek
  language-agnostic animated pen-nib emblem when ``show_title=False`` / empty.
- ``generate_outro_bumper(...)``: 100% language-agnostic YouTube End-Screen
  whiteboard card (STRICTLY ZERO TEXT in any language!) featuring a hand-drawn
  rounded 16:9 "Next Video" placeholder frame + universal animated vector icons
  (pulsing Play triangle, gently swinging Notification Bell, bobbing Thumbs-Up,
  and Color-Bible sparkles) with smooth `#FFFFFF` fade-in/out and gentle resolving
  harmonic chime fading to silence.
"""

from __future__ import annotations

import html
import logging
import math
import os
import re
import subprocess
import tempfile
import uuid
import wave
from typing import Any, Dict, Mapping, Optional, Tuple

import cv2
import fitz
import numpy as np
from PIL import Image

from core.run_context import RunContext, get_current_run_context
from tools.text_overlay_tool import resolve_font_stack
from . import utils

logger = logging.getLogger(__name__)

DEFAULT_BUMPER_FPS = 24
DEFAULT_BUMPER_WIDTH = 1280
DEFAULT_BUMPER_HEIGHT = 720
DEFAULT_AUDIO_SAMPLE_RATE = 44100
_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def _extract_palette(color_bible: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    """Resolves primary & secondary hex colors from a Color Bible dict or model."""
    p_raw = ""
    s_raw = ""
    if isinstance(color_bible, Mapping):
        p_raw = str(color_bible.get("primary_hex") or "").strip()
        s_raw = str(color_bible.get("secondary_hex") or "").strip()
    elif color_bible is not None:
        p_raw = str(getattr(color_bible, "primary_hex", "") or "").strip()
        s_raw = str(getattr(color_bible, "secondary_hex", "") or "").strip()

    primary = p_raw.upper() if _HEX_RE.match(p_raw) else "#E68A00"
    secondary = s_raw.upper() if _HEX_RE.match(s_raw) else "#C62828"
    return {
        "primary": primary,
        "secondary": secondary,
        "ink": "#111827",
        "muted": "#64748B",
    }


def _hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    red = int(cleaned[0:2], 16)
    green = int(cleaned[2:4], 16)
    blue = int(cleaned[4:6], 16)
    return (blue, green, red)


def _resolve_bumper_output_path(
    prefix: str,
    output_path: Optional[str],
    run_context: Optional[RunContext],
) -> str:
    if output_path:
        abs_out = os.path.abspath(output_path)
        os.makedirs(os.path.dirname(abs_out), exist_ok=True)
        return abs_out
    ctx = run_context or get_current_run_context()
    if ctx is not None:
        ctx.ensure_dirs()
        target_dir = os.path.abspath(str(ctx.work_dir))
    else:
        target_dir = os.path.abspath(utils.get_output_dir())
        os.makedirs(target_dir, exist_ok=True)
    return os.path.abspath(os.path.join(target_dir, f"{prefix}_{uuid.uuid4().hex[:8]}.mp4"))


def _render_svg_to_bgra(
    svg_markup: str,
    width: int,
    height: int,
    supersample: int = 2,
) -> np.ndarray:
    """Renders pure-vector SVG at ``supersample``x via PyMuPDF and returns BGRA ndarray."""
    ss_factor = max(1, min(4, int(supersample)))
    svg_doc = fitz.open(stream=svg_markup.encode("utf-8"), filetype="svg")
    try:
        pix = svg_doc[0].get_pixmap(
            matrix=fitz.Matrix(float(ss_factor), float(ss_factor)), alpha=True
        )
        rgba_img = Image.frombytes("RGBA", (pix.width, pix.height), pix.samples)
    finally:
        svg_doc.close()

    if rgba_img.size != (width, height):
        rgba_img = rgba_img.resize((width, height), Image.Resampling.LANCZOS)
    rgba_arr = np.asarray(rgba_img, dtype=np.uint8)
    return cv2.cvtColor(rgba_arr, cv2.COLOR_RGBA2BGRA)


def _render_title_card_bgra(
    title: str,
    language: str,
    palette: Dict[str, str],
    width: int,
    height: int,
    supersample: int = 2,
) -> np.ndarray:
    """Renders a 2x-supersampled HarfBuzz/PyMuPDF centered title layer (zero hardcoded text)."""
    clean_title = " ".join((title or "").strip().split())
    font_stack = resolve_font_stack(None, language, clean_title)
    char_len = len(clean_title)
    if char_len <= 18:
        font_size = 64
    elif char_len <= 30:
        font_size = 56
    elif char_len <= 48:
        font_size = 46
    else:
        font_size = 36

    ss_factor = max(1, min(4, int(supersample)))
    ss_w = width * ss_factor
    ss_h = height * ss_factor
    render_matrix = fitz.Matrix(float(ss_factor), float(ss_factor))

    # 1. Render pure-vector text via PyMuPDF HarfBuzz HTMLBox onto a transparent canvas
    #    at supersampled resolution so we can measure its EXACT ink bounds for pixel-accurate
    #    horizontal & vertical centering across single-line, multi-line, and Devanagari scripts.
    max_text_w = float(width - 280)
    text_doc = fitz.open()
    try:
        text_page = text_doc.new_page(width=float(width), height=float(height))
        measure_rect = fitz.Rect(
            (float(width) - max_text_w) / 2.0,
            60.0,
            (float(width) + max_text_w) / 2.0,
            float(height) - 60.0,
        )
        snippet = (
            f"<div style='width:100%;text-align:center;font-family:{font_stack};"
            f"font-size:{font_size}px;font-weight:700;color:{palette['ink']};"
            f"line-height:1.30;'>{html.escape(clean_title)}</div>"
        )
        text_page.insert_htmlbox(measure_rect, snippet)
        text_pix = text_page.get_pixmap(matrix=render_matrix, alpha=True)
        text_rgba = np.frombuffer(text_pix.samples, dtype=np.uint8).reshape(
            text_pix.height, text_pix.width, 4
        ).copy()
    finally:
        text_doc.close()

    # 2. Measure exact non-transparent ink bounding box at supersampled resolution
    ink_rows, ink_cols = np.where(text_rgba[:, :, 3] > 16)
    if ink_rows.size > 0 and ink_cols.size > 0:
        y0_ss, y1_ss = int(ink_rows.min()), int(ink_rows.max()) + 1
        x0_ss, x1_ss = int(ink_cols.min()), int(ink_cols.max()) + 1
        ink_w_1x = (x1_ss - x0_ss) / float(ss_factor)
        ink_h_1x = (y1_ss - y0_ss) / float(ss_factor)
        text_crop = text_rgba[y0_ss:y1_ss, x0_ss:x1_ss]
    else:
        ink_w_1x = float(width) * 0.55
        ink_h_1x = float(font_size) * 1.4
        text_crop = None

    # 3. Size rounded whiteboard title card symmetrically around the exact ink bounds
    card_w = int(round(min(width - 180, max(600.0, ink_w_1x + 148.0))))
    card_h = int(round(min(300.0, max(168.0, ink_h_1x + 86.0))))
    card_x = (width - card_w) // 2
    card_y = (height - card_h) // 2
    chrome_svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
        f'<rect x="{card_x + 6}" y="{card_y + 6}" width="{card_w}" height="{card_h}" '
        f'rx="22" fill="#1E293B" fill-opacity="0.08"/>'
        f'<rect x="{card_x}" y="{card_y}" width="{card_w}" height="{card_h}" rx="22" '
        f'fill="#FFFFFF" fill-opacity="0.98" stroke="{palette["ink"]}" stroke-width="4.0"/>'
        f'<rect x="{card_x + 18}" y="{card_y + 22}" width="10" height="{card_h - 44}" '
        f'rx="5" fill="{palette["primary"]}"/>'
        f'<rect x="{card_x + card_w - 28}" y="{card_y + 22}" width="10" height="{card_h - 44}" '
        f'rx="5" fill="{palette["secondary"]}"/>'
        f"</svg>"
    )
    chrome_doc = fitz.open(stream=chrome_svg.encode("utf-8"), filetype="svg")
    try:
        chrome_pix = chrome_doc[0].get_pixmap(matrix=render_matrix, alpha=True)
        chrome_img = Image.frombytes(
            "RGBA", (chrome_pix.width, chrome_pix.height), chrome_pix.samples
        )
    finally:
        chrome_doc.close()

    if chrome_img.size != (ss_w, ss_h):
        chrome_img = chrome_img.resize((ss_w, ss_h), Image.Resampling.LANCZOS)

    # 4. Alpha-composite the cropped supersampled text dead-center inside the card
    if text_crop is not None:
        crop_h, crop_w = text_crop.shape[:2]
        paste_x = max(0, (ss_w - crop_w) // 2)
        paste_y = max(0, (ss_h - crop_h) // 2)
        text_layer = Image.fromarray(text_crop, mode="RGBA")
        chrome_img.alpha_composite(text_layer, dest=(paste_x, paste_y))

    final_rgba = chrome_img.resize((width, height), Image.Resampling.LANCZOS)
    return cv2.cvtColor(np.asarray(final_rgba, dtype=np.uint8), cv2.COLOR_RGBA2BGRA)


def _render_pen_emblem_bgra(
    palette: Dict[str, str],
    width: int,
    height: int,
    supersample: int = 2,
) -> np.ndarray:
    """Renders a 100% language-agnostic minimalist dry-erase pen-nib + starburst emblem."""
    center_x, center_y = width / 2.0, height / 2.0
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
        f'<circle cx="{center_x:.1f}" cy="{center_y:.1f}" r="118" fill="#FFFFFF" '
        f'stroke="{palette["ink"]}" stroke-width="5"/>'
        f'<circle cx="{center_x:.1f}" cy="{center_y:.1f}" r="102" fill="none" '
        f'stroke="{palette["primary"]}" stroke-width="3.5" stroke-dasharray="14 8"/>'
        # Sleek angled fountain/marker nib silhouette (zero text!)
        f'<g transform="translate({center_x:.1f},{center_y:.1f}) rotate(-35)">'
        f'<path d="M 0 -64 L 34 12 L 16 56 L -16 56 L -34 12 Z" '
        f'fill="#FFFFFF" stroke="{palette["ink"]}" stroke-width="5" stroke-linejoin="round"/>'
        f'<line x1="0" y1="-64" x2="0" y2="8" stroke="{palette["ink"]}" stroke-width="4"/>'
        f'<circle cx="0" cy="14" r="9" fill="{palette["secondary"]}" '
        f'stroke="{palette["ink"]}" stroke-width="3"/>'
        f'<rect x="-20" y="56" width="40" height="14" rx="4" '
        f'fill="{palette["primary"]}" stroke="{palette["ink"]}" stroke-width="3.5"/>'
        f"</g></svg>"
    )
    return _render_svg_to_bgra(svg, width=width, height=height, supersample=supersample)


def _render_outro_icon_layers(
    palette: Dict[str, str],
    supersample: int = 2,
) -> Dict[str, np.ndarray]:
    """Pre-renders 2x-supersampled pure-vector universal YouTube icons (strictly ZERO text!)."""
    ink = palette["ink"]
    pri = palette["primary"]
    sec = palette["secondary"]

    # 1. Play Triangle Icon (160x160)
    play_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="160" viewBox="0 0 160 160">'
        f'<circle cx="80" cy="80" r="56" fill="#FFFFFF" stroke="{ink}" stroke-width="5"/>'
        f'<polygon points="68,54 68,106 112,80" fill="{pri}" stroke="{ink}" '
        f'stroke-width="4.5" stroke-linejoin="round"/>'
        "</svg>"
    )
    # 2. Universal Notification Bell Icon (180x180, pivot centered at top)
    bell_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="180" height="180" viewBox="0 0 180 180">'
        f'<circle cx="90" cy="36" r="9" fill="{pri}" stroke="{ink}" stroke-width="4"/>'
        f'<path d="M 90 44 C 60 44 50 68 50 96 L 40 120 L 140 120 L 130 96 '
        f'C 130 68 120 44 90 44 Z" fill="#FFFFFF" stroke="{ink}" stroke-width="5" '
        'stroke-linejoin="round"/>'
        f'<path d="M 74 120 A 16 16 0 0 0 106 120 Z" fill="{sec}" '
        f'stroke="{ink}" stroke-width="4.5"/>'
        f'<path d="M 30 74 Q 20 92 30 110" fill="none" stroke="{pri}" '
        'stroke-width="4.5" stroke-linecap="round"/>'
        f'<path d="M 150 74 Q 160 92 150 110" fill="none" stroke="{pri}" '
        'stroke-width="4.5" stroke-linecap="round"/>'
        "</svg>"
    )
    # 3. Universal Thumbs-Up Icon (160x160)
    thumb_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="160" viewBox="0 0 160 160">'
        f'<rect x="26" y="74" width="28" height="58" rx="7" fill="{sec}" '
        f'stroke="{ink}" stroke-width="4.5"/>'
        f'<path d="M 54 78 L 76 38 C 82 28 96 32 94 46 L 88 70 L 122 70 '
        'C 134 70 138 82 134 92 L 124 122 C 121 129 114 132 106 132 L 54 132 Z" '
        f'fill="#FFFFFF" stroke="{ink}" stroke-width="5" stroke-linejoin="round"/>'
        "</svg>"
    )
    return {
        "play": _render_svg_to_bgra(play_svg, 160, 160, supersample=supersample),
        "bell": _render_svg_to_bgra(bell_svg, 180, 180, supersample=supersample),
        "thumb": _render_svg_to_bgra(thumb_svg, 160, 160, supersample=supersample),
    }


def _alpha_composite_bgra(
    canvas_bgr: np.ndarray,
    overlay_bgra: np.ndarray,
    dest_x: int,
    dest_y: int,
    opacity: float = 1.0,
) -> None:
    """Alpha-blends ``overlay_bgra`` onto ``canvas_bgr`` in-place with bounds clipping."""
    if opacity <= 0.0:
        return
    canvas_h, canvas_w = canvas_bgr.shape[:2]
    ov_h, ov_w = overlay_bgra.shape[:2]

    src_x0 = max(0, -dest_x)
    src_y0 = max(0, -dest_y)
    dst_x0 = max(0, dest_x)
    dst_y0 = max(0, dest_y)
    copy_w = min(ov_w - src_x0, canvas_w - dst_x0)
    copy_h = min(ov_h - src_y0, canvas_h - dst_y0)
    if copy_w <= 0 or copy_h <= 0:
        return

    patch = overlay_bgra[src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w]
    alpha = (patch[:, :, 3:4].astype(np.float32) / 255.0) * float(min(1.0, opacity))
    fg_bgr = patch[:, :, :3].astype(np.float32)
    dst = canvas_bgr[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w].astype(np.float32)
    blended = fg_bgr * alpha + dst * (1.0 - alpha)
    canvas_bgr[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = np.clip(
        np.rint(blended), 0.0, 255.0
    ).astype(np.uint8)


def _rotate_bgra(image_bgra: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 0.05:
        return image_bgra
    height, width = image_bgra.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height * 0.25), angle_deg, 1.0)
    return cv2.warpAffine(
        image_bgra,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255, 0),
    )


def _draw_four_point_sparkle(
    canvas: np.ndarray,
    center_x: int,
    center_y: int,
    radius: float,
    color_bgr: Tuple[int, int, int],
    angle_rad: float = 0.0,
) -> None:
    """Draws a crisp anti-aliased 4-point whiteboard marker sparkle."""
    if radius < 2.0:
        return
    outer = float(radius)
    inner = outer * 0.26
    pts = []
    for idx in range(8):
        theta = angle_rad + idx * (math.pi / 4.0)
        rad = outer if idx % 2 == 0 else inner
        pts.append([int(round(center_x + rad * math.cos(theta))), int(round(center_y + rad * math.sin(theta)))])
    poly = np.ascontiguousarray(pts, dtype=np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(canvas, [poly], color_bgr, lineType=cv2.LINE_AA)


def _draw_progressive_wave_line(
    canvas: np.ndarray,
    start_x: int,
    end_x: int,
    base_y: int,
    progress: float,
    color_bgr: Tuple[int, int, int],
    thickness: int = 5,
    amp: float = 5.0,
) -> None:
    """Draws a graceful hand-drawn whiteboard marker flourish sweeping smoothly across X."""
    clamped = max(0.0, min(1.0, float(progress)))
    if clamped <= 0.01:
        return
    cur_end = int(round(start_x + (end_x - start_x) * clamped))
    num_pts = max(4, (cur_end - start_x) // 6)
    x_coords = np.linspace(start_x, cur_end, num_pts)
    y_coords = base_y + amp * np.sin(
        (x_coords - start_x) / max(1.0, float(end_x - start_x)) * math.pi * 2.0
    )
    pts = np.stack([x_coords, y_coords], axis=1)
    poly = np.ascontiguousarray(np.rint(pts), dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [poly], isClosed=False, color=color_bgr, thickness=thickness, lineType=cv2.LINE_AA)


def _apply_white_fade(
    frame: np.ndarray,
    time_sec: float,
    duration_sec: float,
    fade_in_sec: float,
    fade_out_sec: float,
) -> np.ndarray:
    """Fades smoothly from/to pure #FFFFFF so transitions into/out of whiteboard scenes have 0 cut."""
    alpha = 1.0
    if fade_in_sec > 0.0 and time_sec < fade_in_sec:
        alpha = min(alpha, max(0.0, time_sec / fade_in_sec))
    rem = duration_sec - time_sec
    if fade_out_sec > 0.0 and rem < fade_out_sec:
        alpha = min(alpha, max(0.0, rem / fade_out_sec))
    if alpha >= 0.999:
        return frame
    blended = frame.astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
    return np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)


def _synthesize_bumper_audio_wav(
    wav_path: str,
    duration_sec: float,
    mode: str,
    include_chime: bool,
    chime_volume_db: float,
    sample_rate: int = DEFAULT_AUDIO_SAMPLE_RATE,
) -> None:
    """Synthesizes a warm procedural stereo pentatonic chime + marker swoosh WAV ($0.00)."""
    num_samples = max(1, int(round(duration_sec * sample_rate)))
    left = np.zeros(num_samples, dtype=np.float64)
    right = np.zeros(num_samples, dtype=np.float64)

    if include_chime and duration_sec > 0.2:
        time_axis = np.arange(num_samples, dtype=np.float64) / float(sample_rate)

        if mode == "intro":
            # Soft filtered marker swoosh from 0.05s..0.48s panned left -> right
            rng = np.random.default_rng(42)
            noise = rng.normal(0.0, 1.0, num_samples)
            # Gentle moving-average smooth bandpass proxy for soft dry-erase air
            smooth_a = np.convolve(noise, np.ones(12) / 12.0, mode="same")
            smooth_b = np.convolve(noise, np.ones(36) / 36.0, mode="same")
            band_noise = smooth_a - smooth_b
            swoosh_mask = (time_axis >= 0.05) & (time_axis <= min(0.50, duration_sec * 0.4))
            swoosh_env = np.zeros(num_samples, dtype=np.float64)
            if np.any(swoosh_mask):
                sub_t = time_axis[swoosh_mask]
                norm_s = (sub_t - sub_t[0]) / max(1e-6, sub_t[-1] - sub_t[0])
                swoosh_env[swoosh_mask] = np.sin(math.pi * norm_s) ** 2 * 0.28
                pan_l = np.sqrt(1.0 - norm_s)
                pan_r = np.sqrt(norm_s)
                left[swoosh_mask] += band_noise[swoosh_mask] * swoosh_env[swoosh_mask] * pan_l
                right[swoosh_mask] += band_noise[swoosh_mask] * swoosh_env[swoosh_mask] * pan_r

            # Ascending warm C-major pentatonic harmonic bell arpeggio
            notes = [
                (0.22, 523.25, 0.42, 0.35),  # C5
                (0.46, 587.33, 0.48, 0.45),  # D5
                (0.70, 659.25, 0.56, 0.55),  # E5
                (0.96, 783.99, 0.72, 0.65),  # G5
            ]
        else:
            # Gentle resolving descending-to-tonic chord with warm C4 pad
            notes = [
                (0.20, 783.99, 0.48, 0.62),  # G5
                (0.55, 659.25, 0.52, 0.42),  # E5
                (0.92, 523.25, 0.70, 0.50),  # C5
                (0.92, 261.63, 0.55, 0.50),  # C4 warm root
            ]

        for onset, freq, gain, pan in notes:
            if onset >= duration_sec:
                continue
            dt = time_axis - onset
            active = dt >= 0.0
            t_loc = dt[active]
            attack = np.minimum(1.0, t_loc / 0.018)
            decay = np.exp(-2.8 * t_loc)
            wave_sig = (
                np.sin(2.0 * math.pi * freq * t_loc)
                + 0.28 * np.sin(2.0 * math.pi * (freq * 2.0) * t_loc)
                + 0.09 * np.sin(2.0 * math.pi * (freq * 3.0) * t_loc)
            ) * attack * decay * gain
            left[active] += wave_sig * math.sqrt(max(0.0, 1.0 - pan))
            right[active] += wave_sig * math.sqrt(max(0.0, pan))

        # Smooth tail fade-out to exact 0.0 so audio never clicks at splice boundary
        tail_samples = min(num_samples, int(round(0.45 * sample_rate)))
        if tail_samples > 1:
            tail_ramp = np.linspace(1.0, 0.0, tail_samples) ** 1.6
            left[-tail_samples:] *= tail_ramp
            right[-tail_samples:] *= tail_ramp

        peak = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-9)
        target_amp = min(0.92, 10.0 ** (float(chime_volume_db) / 20.0))
        scale = target_amp / peak
        left = np.tanh(left * scale)
        right = np.tanh(right * scale)

    stereo = np.stack([left, right], axis=1)
    pcm16 = np.clip(np.rint(stereo * 32767.0), -32768, 32767).astype(np.int16)
    with wave.Wave_write(wav_path) as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())


def _encode_frames_with_audio(
    frames: list[np.ndarray],
    wav_path: str,
    output_path: str,
    fps: int,
    width: int,
    height: int,
) -> Optional[str]:
    """Pipes BGR24 frames + stereo WAV directly to FFmpeg H.264/AAC without pipe deadlocks."""
    cmd = [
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
        "-i",
        wav_path,
        "-vf",
        "scale=flags=accurate_rnd+full_chroma_int",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-c:a",
        "aac",
        "-ar",
        str(DEFAULT_AUDIO_SAMPLE_RATE),
        "-ac",
        "2",
        "-b:a",
        "192k",
        "-shortest",
        output_path,
    ]
    with tempfile.TemporaryFile() as stderr_tmp:
        with subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=stderr_tmp,
        ) as proc:
            for frame in frames:
                if proc.stdin is not None:
                    proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            if proc.stdin is not None:
                proc.stdin.flush()
                proc.stdin.close()
            proc.wait(timeout=90.0)
            if proc.returncode != 0:
                stderr_tmp.seek(0)
                err_txt = stderr_tmp.read().decode("utf-8", errors="ignore")[-500:]
                logger.warning("[IntroOutroTool] FFmpeg encode failed (rc=%s): %s", proc.returncode, err_txt)
                return None

    if os.path.isfile(output_path) and os.path.getsize(output_path) > 500:
        return os.path.abspath(output_path)
    return None


def generate_intro_bumper(
    title: str = "",
    language: str = "english",
    color_bible: Optional[Dict[str, str]] = None,
    duration_sec: float = 2.5,
    fps: int = DEFAULT_BUMPER_FPS,
    width: int = DEFAULT_BUMPER_WIDTH,
    height: int = DEFAULT_BUMPER_HEIGHT,
    show_title: bool = True,
    include_chime: bool = True,
    chime_volume_db: float = -18.0,
    output_path: Optional[str] = None,
    run_context: Optional[RunContext] = None,
) -> Optional[str]:
    """Generates a 2.5s whiteboard intro bumper @ 24fps H.264 + 44.1kHz stereo AAC ($0.00).

    Renders Color-Bible ink flourishes, corner brackets, soft sparkles, smooth `#FFFFFF`
    fade-in/out, and either a 2x-supersampled HarfBuzz pure-vector `<svg>` story title
    (any language/script!) or a language-agnostic pen-nib emblem when ``show_title=False``.
    """
    eff_dur = max(0.8, float(duration_sec))
    eff_fps = max(12, int(fps))
    total_frames = max(4, int(round(eff_dur * eff_fps)))
    palette = _extract_palette(color_bible)
    pri_bgr = _hex_to_bgr(palette["primary"])
    sec_bgr = _hex_to_bgr(palette["secondary"])
    ink_bgr = _hex_to_bgr(palette["ink"])

    clean_title = (title or "").strip()
    if show_title and clean_title:
        centerpiece = _render_title_card_bgra(
            title=clean_title,
            language=language,
            palette=palette,
            width=width,
            height=height,
            supersample=2,
        )
    else:
        centerpiece = _render_pen_emblem_bgra(
            palette=palette,
            width=width,
            height=height,
            supersample=2,
        )

    frames: list[np.ndarray] = []
    for frame_idx in range(total_frames):
        time_sec = frame_idx / float(eff_fps)
        progress = frame_idx / float(max(1, total_frames - 1))
        canvas = np.full((height, width, 3), 255, dtype=np.uint8)

        # 1. Animated minimalist whiteboard corner brackets
        corner_prog = min(1.0, time_sec / 0.55)
        arm = int(round(46 * corner_prog))
        margin = 44
        if arm >= 4:
            cv2.line(canvas, (margin, margin), (margin + arm, margin), ink_bgr, 4, cv2.LINE_AA)
            cv2.line(canvas, (margin, margin), (margin, margin + arm), ink_bgr, 4, cv2.LINE_AA)
            cv2.line(canvas, (width - margin, margin), (width - margin - arm, margin), ink_bgr, 4, cv2.LINE_AA)
            cv2.line(canvas, (width - margin, margin), (width - margin, margin + arm), ink_bgr, 4, cv2.LINE_AA)
            cv2.line(canvas, (margin, height - margin), (margin + arm, height - margin), ink_bgr, 4, cv2.LINE_AA)
            cv2.line(canvas, (margin, height - margin), (margin, height - margin - arm), ink_bgr, 4, cv2.LINE_AA)
            cv2.line(
                canvas,
                (width - margin, height - margin),
                (width - margin - arm, height - margin),
                ink_bgr,
                4,
                cv2.LINE_AA,
            )
            cv2.line(
                canvas,
                (width - margin, height - margin),
                (width - margin, height - margin - arm),
                ink_bgr,
                4,
                cv2.LINE_AA,
            )

        # 2. Animated Color-Bible hand-drawn ink flourish lines framing the centerpiece
        line_prog = min(1.0, max(0.0, (time_sec - 0.08) / 0.72))
        ease_line = 1.0 - (1.0 - line_prog) ** 3
        _draw_progressive_wave_line(
            canvas, 220, width - 220, int(height * 0.21), ease_line, pri_bgr, thickness=5, amp=5.0
        )
        _draw_progressive_wave_line(
            canvas, 220, width - 220, int(height * 0.79), ease_line, sec_bgr, thickness=5, amp=-5.0
        )

        # 3. Smooth ease-out rise + opacity reveal of 2x-supersampled title card / pen emblem
        reveal = min(1.0, max(0.0, (time_sec - 0.16) / 0.55))
        ease_reveal = 1.0 - (1.0 - reveal) ** 3
        y_shift = int(round((1.0 - ease_reveal) * 16.0))
        _alpha_composite_bgra(canvas, centerpiece, 0, y_shift, opacity=ease_reveal)

        # 4. Soft pulsing 4-point Color-Bible sparkles around the flourish ends
        spark_env = min(1.0, max(0.0, (time_sec - 0.35) / 0.40))
        if spark_env > 0.05:
            pulse_a = (0.75 + 0.25 * math.sin(time_sec * 6.0)) * spark_env
            pulse_b = (0.75 + 0.25 * math.cos(time_sec * 5.2)) * spark_env
            _draw_four_point_sparkle(canvas, 175, int(height * 0.22), 16.0 * pulse_a, pri_bgr, progress * 1.4)
            _draw_four_point_sparkle(canvas, width - 175, int(height * 0.22), 13.0 * pulse_b, sec_bgr, -progress * 1.2)
            _draw_four_point_sparkle(canvas, 175, int(height * 0.78), 13.0 * pulse_b, sec_bgr, progress * 1.1)
            _draw_four_point_sparkle(canvas, width - 175, int(height * 0.78), 16.0 * pulse_a, pri_bgr, -progress * 1.5)

        # 5. Smooth #FFFFFF fade-in (0.25s) & #FFFFFF fade-out (0.35s)
        frames.append(
            _apply_white_fade(
                canvas, time_sec=time_sec, duration_sec=eff_dur, fade_in_sec=0.25, fade_out_sec=0.35
            )
        )

    final_out = _resolve_bumper_output_path("intro_bumper", output_path, run_context)
    tmp_wav = os.path.join(
        os.path.dirname(final_out), f".intro_audio_{uuid.uuid4().hex[:8]}.wav"
    )
    try:
        _synthesize_bumper_audio_wav(
            wav_path=tmp_wav,
            duration_sec=eff_dur,
            mode="intro",
            include_chime=include_chime,
            chime_volume_db=chime_volume_db,
        )
        return _encode_frames_with_audio(
            frames=frames,
            wav_path=tmp_wav,
            output_path=final_out,
            fps=eff_fps,
            width=width,
            height=height,
        )
    finally:
        if os.path.isfile(tmp_wav):
            try:
                os.remove(tmp_wav)
            except OSError:
                pass


def generate_outro_bumper(
    color_bible: Optional[Dict[str, str]] = None,
    duration_sec: float = 3.0,
    fps: int = DEFAULT_BUMPER_FPS,
    width: int = DEFAULT_BUMPER_WIDTH,
    height: int = DEFAULT_BUMPER_HEIGHT,
    include_chime: bool = True,
    chime_volume_db: float = -18.0,
    output_path: Optional[str] = None,
    run_context: Optional[RunContext] = None,
) -> Optional[str]:
    """Generates a 100% language-agnostic 3.0s YouTube End-Screen whiteboard outro ($0.00).

    Strictly ZERO text in any language: clean hand-drawn rounded 16:9 "Next Video"
    end-screen placeholder frame + animated universal vector icons (pulsing Play
    triangle, gentle swinging Notification Bell, bobbing Thumbs-Up, Color-Bible
    sparkles) on pure `#FFFFFF` @ 24fps H.264 + 44.1kHz stereo AAC.
    """
    eff_dur = max(1.0, float(duration_sec))
    eff_fps = max(12, int(fps))
    total_frames = max(4, int(round(eff_dur * eff_fps)))
    palette = _extract_palette(color_bible)
    pri_bgr = _hex_to_bgr(palette["primary"])
    sec_bgr = _hex_to_bgr(palette["secondary"])
    ink_bgr = _hex_to_bgr(palette["ink"])

    # Pre-render 2x-supersampled pure-vector rounded 16:9 Next-Video frame (560x315)
    card_x, card_y, card_w, card_h = 110, 175, 560, 315
    frame_svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
        f'<rect x="{card_x + 8}" y="{card_y + 8}" width="{card_w}" height="{card_h}" '
        f'rx="22" fill="#1E293B" fill-opacity="0.09"/>'
        f'<rect x="{card_x}" y="{card_y}" width="{card_w}" height="{card_h}" rx="22" '
        f'fill="#FFFFFF" stroke="{palette["ink"]}" stroke-width="5"/>'
        f'<rect x="{card_x + 14}" y="{card_y + 14}" width="{card_w - 28}" height="{card_h - 28}" '
        f'rx="14" fill="none" stroke="{palette["primary"]}" stroke-width="2.5" stroke-dasharray="12 8"/>'
        # Subtle corner accent pill on top-left of card (zero text!)
        f'<rect x="{card_x + 28}" y="{card_y + 28}" width="54" height="10" rx="5" '
        f'fill="{palette["primary"]}"/>'
        f'<rect x="{card_x + 92}" y="{card_y + 28}" width="22" height="10" rx="5" '
        f'fill="{palette["secondary"]}"/>'
        # Subtle right-side decorative circle holder around the Bell icon
        f'<circle cx="960" cy="245" r="96" fill="#FFFFFF" stroke="{palette["ink"]}" stroke-width="4.5"/>'
        f'<circle cx="960" cy="245" r="82" fill="none" stroke="{palette["secondary"]}" '
        'stroke-width="2.5" stroke-dasharray="10 7"/>'
        "</svg>"
    )
    frame_layer = _render_svg_to_bgra(frame_svg, width=width, height=height, supersample=2)
    icons = _render_outro_icon_layers(palette=palette, supersample=2)

    frames: list[np.ndarray] = []
    for frame_idx in range(total_frames):
        time_sec = frame_idx / float(eff_fps)
        progress = frame_idx / float(max(1, total_frames - 1))
        canvas = np.full((height, width, 3), 255, dtype=np.uint8)

        # 1. Animated top & bottom whiteboard ink framing rules
        rule_prog = min(1.0, time_sec / 0.65)
        ease_rule = 1.0 - (1.0 - rule_prog) ** 3
        _draw_progressive_wave_line(canvas, 96, width - 96, 86, ease_rule, pri_bgr, thickness=4, amp=3.5)
        _draw_progressive_wave_line(
            canvas, 96, width - 96, height - 86, ease_rule, sec_bgr, thickness=4, amp=-3.5
        )

        # 2. Composite crisp hand-drawn 16:9 Next-Video card & bell emblem frame
        card_alpha = min(1.0, time_sec / 0.45)
        _alpha_composite_bgra(canvas, frame_layer, 0, 0, opacity=card_alpha)

        # 3. Pulsing Play Triangle centered inside the 16:9 Next-Video frame
        play_scale = 1.0 + 0.06 * math.sin(time_sec * 4.5)
        play_dim = max(80, int(round(160 * play_scale)))
        play_img = cv2.resize(icons["play"], (play_dim, play_dim), interpolation=cv2.INTER_LINEAR)
        play_cx = card_x + card_w // 2
        play_cy = card_y + card_h // 2
        # Subtle expanding Color-Bible pulse ring around play circle
        ring_r = int(round(62 + 16 * ((time_sec * 0.9) % 1.0)))
        cv2.circle(canvas, (play_cx, play_cy), ring_r, pri_bgr, 2, cv2.LINE_AA)
        _alpha_composite_bgra(
            canvas, play_img, play_cx - play_dim // 2, play_cy - play_dim // 2, opacity=card_alpha
        )

        # 4. Gently swinging Notification Bell in upper-right circle
        bell_angle = math.sin(time_sec * 7.2) * 14.0 * min(1.0, time_sec / 0.5)
        bell_rot = _rotate_bgra(icons["bell"], bell_angle)
        _alpha_composite_bgra(canvas, bell_rot, 960 - 90, 245 - 90, opacity=card_alpha)

        # 5. Gently bobbing Thumbs-Up icon in lower-right
        thumb_bob = int(round(-math.sin(time_sec * 4.0) * 8.0))
        _alpha_composite_bgra(canvas, icons["thumb"], 870 - 80, 468 - 80 + thumb_bob, opacity=card_alpha)

        # 6. Animated selective-color starburst sparkles cluster (right & accents)
        pulse_1 = 0.72 + 0.28 * math.sin(time_sec * 5.8)
        pulse_2 = 0.72 + 0.28 * math.cos(time_sec * 4.6)
        _draw_four_point_sparkle(canvas, 1055, 455, 28.0 * pulse_1, pri_bgr, progress * 2.1)
        _draw_four_point_sparkle(canvas, 1102, 420, 15.0 * pulse_2, sec_bgr, -progress * 1.8)
        _draw_four_point_sparkle(canvas, 1015, 498, 14.0 * pulse_2, ink_bgr, progress * 1.4)
        _draw_four_point_sparkle(canvas, 735, 165, 15.0 * pulse_1, pri_bgr, -progress * 1.6)
        _draw_four_point_sparkle(canvas, 735, 515, 14.0 * pulse_2, sec_bgr, progress * 1.3)

        # 7. Smooth #FFFFFF fade-in (0.35s) & #FFFFFF fade-out (0.45s)
        frames.append(
            _apply_white_fade(
                canvas, time_sec=time_sec, duration_sec=eff_dur, fade_in_sec=0.35, fade_out_sec=0.45
            )
        )

    final_out = _resolve_bumper_output_path("outro_bumper", output_path, run_context)
    tmp_wav = os.path.join(
        os.path.dirname(final_out), f".outro_audio_{uuid.uuid4().hex[:8]}.wav"
    )
    try:
        _synthesize_bumper_audio_wav(
            wav_path=tmp_wav,
            duration_sec=eff_dur,
            mode="outro",
            include_chime=include_chime,
            chime_volume_db=chime_volume_db,
        )
        return _encode_frames_with_audio(
            frames=frames,
            wav_path=tmp_wav,
            output_path=final_out,
            fps=eff_fps,
            width=width,
            height=height,
        )
    finally:
        if os.path.isfile(tmp_wav):
            try:
                os.remove(tmp_wav)
            except OSError:
                pass


__all__ = [
    "DEFAULT_AUDIO_SAMPLE_RATE",
    "DEFAULT_BUMPER_FPS",
    "DEFAULT_BUMPER_HEIGHT",
    "DEFAULT_BUMPER_WIDTH",
    "generate_intro_bumper",
    "generate_outro_bumper",
]
