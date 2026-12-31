"""Pure-Vector SVG Callout Overlay Composer rendered at 1:1 Alpha via PyMuPDF.

Implements the Phase-0 empirically validated zero-hack text strategy:
- Builds clean, valid pure ``<svg>`` callout graphics via ``xml.etree.ElementTree``
  (NO Pillow ``ImageDraw``/``ImageFont`` text-stamping hacks, NO ``vtracer``).
- Renders vector overlays at exact 1:1 pixel resolution with transparent alpha via
  PyMuPDF (``fitz``), using MuPDF's built-in HarfBuzz shaping for complex Indic /
  Devanagari scripts (Marathi/Hindi) alongside ``Noto Sans``, ``Noto Sans Devanagari``,
  and ``Kalam`` font stacks.
- Includes a fast luminance-map whitespace finder to verify or nudge callout boxes
  into pure white empty space without colliding with drawn ink.
- Persists structured ``PanelOverlayMetadata`` JSON alongside the clean source
  panel path so ``TranslationAgent`` can re-render translated vector overlays at $0.00.
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
import subprocess
import textwrap
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import fitz
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, field_validator

from core.config import normalize_language_name
from core.manifest import atomic_write_json
from core.run_context import RunContext, get_current_run_context
from . import utils

logger = logging.getLogger(__name__)

CalloutStyle = Literal["card", "banner", "ribbon", "badge", "caption", "minimal"]

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_INDIC_LANGUAGES = frozenset(
    {
        "hindi",
        "marathi",
        "sanskrit",
        "nepali",
        "bengali",
        "gujarati",
        "tamil",
        "telugu",
        "kannada",
        "malayalam",
        "punjabi",
        "urdu",
        "arabic",
    }
)
_DEVANAGARI_LANGUAGES = frozenset({"hindi", "marathi", "sanskrit", "nepali"})


class TextCallout(BaseModel):
    """Structured callout specification for pure-vector SVG composition."""

    text: str = Field(min_length=1)
    subtitle: Optional[str] = None
    x_pct: Optional[float] = Field(default=None, ge=0.0, le=95.0)
    y_pct: Optional[float] = Field(default=None, ge=0.0, le=95.0)
    max_width_pct: float = Field(default=48.0, ge=12.0, le=94.0)
    style: CalloutStyle = "card"
    color: str = "#C62828"
    text_color: str = "#111827"
    font_family: Optional[str] = None
    language: str = "english"
    font_size: Optional[int] = Field(default=None, ge=12, le=72)
    callout_id: str = Field(default_factory=lambda: f"callout_{uuid.uuid4().hex[:8]}")

    @field_validator("color", "text_color")
    @classmethod
    def _validate_hex_color(cls, value: str) -> str:
        cleaned = (value or "").strip()
        if _HEX_COLOR_RE.match(cleaned):
            return cleaned.upper()
        return "#C62828"

    @field_validator("language")
    @classmethod
    def _normalize_lang(cls, value: str) -> str:
        return normalize_language_name(value, default_language="english")


class WhitespaceBox(BaseModel):
    """Located clean whitespace box on a panel canvas in percentage coordinates."""

    x_pct: float = Field(ge=0.0, le=100.0)
    y_pct: float = Field(ge=0.0, le=100.0)
    w_pct: float = Field(gt=0.0, le=100.0)
    h_pct: float = Field(gt=0.0, le=100.0)
    ink_ratio: float = Field(ge=0.0, le=1.0)
    nudged: bool = False


class PanelOverlayMetadata(BaseModel):
    """Persisted callout metadata enabling $0 translated vector re-rendering."""

    schema_version: str = "1.0"
    source_panel_path: str
    rendered_panel_path: str
    svg_path: str
    canvas_width: int = Field(ge=1)
    canvas_height: int = Field(ge=1)
    language: str = "english"
    callouts: List[TextCallout] = Field(default_factory=list)


class OverlayResult(BaseModel):
    """Output bundle produced by ``apply_text_overlays`` and translation re-renders."""

    output_image_path: str
    svg_path: str
    metadata_path: str
    source_panel_path: str
    language: str
    applied_callouts: List[TextCallout] = Field(default_factory=list)
    whitespace_nudged: bool = False


class OverlayLayerResult(BaseModel):
    """Transparent 1280x720 RGBA vector overlay layer for post-video compositing."""

    rgba_png_path: str
    metadata_path: str
    svg_path: str
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    callout_count: int = Field(ge=0)
    callouts: List[TextCallout] = Field(default_factory=list)
    language: str = "english"
    supersample: int = Field(default=2, ge=1)


# ---------------------------------------------------------------------------
# Script Detection & Font Stack Resolution
# ---------------------------------------------------------------------------


def contains_devanagari(text: str) -> bool:
    """Returns True if ``text`` contains any Unicode Devanagari characters."""
    return any("\u0900" <= char <= "\u097F" for char in (text or ""))


def has_complex_script(text: str, language: str = "english") -> bool:
    """Returns True when text/language benefits from HarfBuzz complex-script shaping."""
    norm_lang = normalize_language_name(language, "english")
    if norm_lang in _INDIC_LANGUAGES:
        return True
    for char in text or "":
        code = ord(char)
        # Devanagari, Bengali, Gurmukhi, Gujarati, Tamil, Telugu, Kannada, Malayalam, Arabic, Thai
        if (0x0900 <= code <= 0x0DFF) or (0x0600 <= code <= 0x06FF) or (0x0E00 <= code <= 0x0E7F):
            return True
    return False


def resolve_font_stack(
    font_family: Optional[str] = None,
    language: str = "english",
    text: str = "",
) -> str:
    """Builds an ordered CSS/SVG font-family stack supporting Latin & Devanagari."""
    norm_lang = normalize_language_name(language, "english")
    is_devanagari = contains_devanagari(text) or norm_lang in _DEVANAGARI_LANGUAGES

    parts: List[str] = []
    if font_family and font_family.strip():
        parts.append(font_family.strip())

    if is_devanagari:
        defaults = [
            "Noto Sans Devanagari",
            "Kalam",
            "Nirmala UI",
            "Noto Sans",
            "sans-serif",
        ]
    else:
        defaults = [
            "Noto Sans",
            "Kalam",
            "Segoe UI",
            "Arial",
            "Helvetica",
            "sans-serif",
        ]

    seen_lower = {p.lower() for p in parts}
    for font_name in defaults:
        if font_name.lower() not in seen_lower:
            parts.append(font_name)
            seen_lower.add(font_name.lower())
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# Luminance-Map Whitespace Finder (Zero Collision with Drawn Ink)
# ---------------------------------------------------------------------------


def _load_luminance_map(image_or_path: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
    """Loads a 2D float32 luminance array [0..255] from a path, PIL Image, or ndarray."""
    if isinstance(image_or_path, (str, Path)):
        with Image.open(image_or_path) as opened:
            rgb = opened.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32)
    elif isinstance(image_or_path, Image.Image):
        arr = np.asarray(image_or_path.convert("RGB"), dtype=np.float32)
    else:
        arr = np.asarray(image_or_path, dtype=np.float32)

    if arr.ndim == 2:
        return arr
    # Standard BT.601 luminance
    return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]


def _integral_sum(
    integral: np.ndarray,
    left_x: int,
    top_y: int,
    right_x: int,
    bottom_y: int,
) -> float:
    return float(
        integral[bottom_y, right_x]
        - integral[top_y, right_x]
        - integral[bottom_y, left_x]
        + integral[top_y, left_x]
    )


def _boxes_overlap(
    a_box: Tuple[float, float, float, float],
    b_box: Tuple[float, float, float, float],
    margin: float = 1.0,
) -> bool:
    box_ax, box_ay, box_aw, box_ah = a_box
    box_bx, box_by, box_bw, box_bh = b_box
    return not (
        box_ax + box_aw + margin <= box_bx
        or box_bx + box_bw + margin <= box_ax
        or box_ay + box_ah + margin <= box_by
        or box_by + box_bh + margin <= box_ay
    )


def find_whitespace_box(
    image_or_path: Union[str, Path, np.ndarray, Image.Image],
    desired_x_pct: Optional[float] = None,
    desired_y_pct: Optional[float] = None,
    width_pct: float = 44.0,
    height_pct: float = 14.0,
    occupied_boxes: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    ink_threshold: float = 235.0,
    max_ink_ratio: float = 0.015,
    margin_pct: float = 2.5,
    max_y_bottom_pct: Optional[float] = None,
) -> WhitespaceBox:
    """Verifies or locates a clean pure-white box without colliding with drawn ink.

    Uses a luminance integral image for fast exact ink-density scoring across the
    canvas. If ``desired_x_pct`` and ``desired_y_pct`` are provided and already clean,
    returns them unchanged; otherwise nudges smoothly to the nearest clean whitespace.
    When ``max_y_bottom_pct`` is specified (e.g., ``22.0`` for top safe zone), strictly
    constrains search to keep callouts inside the upper zone above bottom subtitles.
    """
    lum = _load_luminance_map(image_or_path)
    img_h, img_w = lum.shape[:2]
    ink_mask = (lum < ink_threshold).astype(np.float32)

    integral = np.zeros((img_h + 1, img_w + 1), dtype=np.float64)
    integral[1:, 1:] = np.cumsum(np.cumsum(ink_mask, axis=0), axis=1)

    eff_w_pct = max(12.0, min(94.0, float(width_pct)))
    eff_h_pct = max(6.0, min(40.0, float(height_pct)))
    box_w_px = max(1, int(round((eff_w_pct / 100.0) * img_w)))
    box_h_px = max(1, int(round((eff_h_pct / 100.0) * img_h)))
    occupied = list(occupied_boxes or [])

    def _box_ink_ratio(x_pct: float, y_pct: float) -> float:
        start_x = max(0, min(img_w - box_w_px, int(round((x_pct / 100.0) * img_w))))
        start_y = max(0, min(img_h - box_h_px, int(round((y_pct / 100.0) * img_h))))
        area = float(box_w_px * box_h_px)
        return _integral_sum(
            integral, start_x, start_y, start_x + box_w_px, start_y + box_h_px
        ) / max(1.0, area)

    max_x_pct = max(margin_pct, 100.0 - eff_w_pct - margin_pct)
    if max_y_bottom_pct is not None:
        eff_max_bottom = max(eff_h_pct + margin_pct, min(80.0, float(max_y_bottom_pct)))
        max_y_pct = max(margin_pct, eff_max_bottom - eff_h_pct)
    else:
        max_y_pct = max(margin_pct, 100.0 - eff_h_pct - margin_pct)

    # 1. Check requested coordinates first
    if desired_x_pct is not None and desired_y_pct is not None:
        clamped_x = max(margin_pct, min(max_x_pct, float(desired_x_pct)))
        clamped_y = max(margin_pct, min(max_y_pct, float(desired_y_pct)))
        req_ratio = _box_ink_ratio(clamped_x, clamped_y)
        req_box = (clamped_x, clamped_y, eff_w_pct, eff_h_pct)
        has_overlap = any(_boxes_overlap(req_box, occ) for occ in occupied)
        if req_ratio <= max_ink_ratio and not has_overlap:
            return WhitespaceBox(
                x_pct=round(clamped_x, 2),
                y_pct=round(clamped_y, 2),
                w_pct=round(eff_w_pct, 2),
                h_pct=round(eff_h_pct, 2),
                ink_ratio=round(req_ratio, 5),
                nudged=False,
            )
    else:
        clamped_x = None
        clamped_y = None

    # 2. Search clean grid candidates across the canvas
    step_x = 3.0
    step_y = 3.0
    cand_xs = list(np.arange(margin_pct, max_x_pct + 0.01, step_x)) or [margin_pct]
    cand_ys = list(np.arange(margin_pct, max_y_pct + 0.01, step_y)) or [margin_pct]

    best_score = float("inf")
    best_cand: Tuple[float, float, float] = (margin_pct, margin_pct, 1.0)

    for cand_y in cand_ys:
        for cand_x in cand_xs:
            cand_box = (float(cand_x), float(cand_y), eff_w_pct, eff_h_pct)
            overlap_penalty = 5.0 if any(_boxes_overlap(cand_box, occ) for occ in occupied) else 0.0
            ratio = _box_ink_ratio(float(cand_x), float(cand_y))
            ink_penalty = ratio * 100.0 if ratio > max_ink_ratio else ratio * 5.0

            if clamped_x is not None and clamped_y is not None:
                dist = ((cand_x - clamped_x) ** 2 + (cand_y - clamped_y) ** 2) ** 0.5 / 100.0
                pos_penalty = dist * 0.65
            else:
                # Prefer clean header/top margin zones over dead-center focal artwork
                center_dist_y = abs((cand_y + eff_h_pct / 2.0) - 50.0) / 50.0
                top_bias = (cand_y / 100.0) * 0.25
                pos_penalty = (1.0 - center_dist_y) * 0.20 + top_bias

            score = overlap_penalty + ink_penalty + pos_penalty
            if score < best_score:
                best_score = score
                best_cand = (float(cand_x), float(cand_y), ratio)

    nudged = clamped_x is not None and clamped_y is not None
    return WhitespaceBox(
        x_pct=round(best_cand[0], 2),
        y_pct=round(best_cand[1], 2),
        w_pct=round(eff_w_pct, 2),
        h_pct=round(eff_h_pct, 2),
        ink_ratio=round(best_cand[2], 5),
        nudged=nudged,
    )


# ---------------------------------------------------------------------------
# Pure Vector <svg> Layout & Composition
# ---------------------------------------------------------------------------


def _wrap_text_lines(text: str, max_chars_per_line: int, max_lines: int = 3) -> List[str]:
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return []
    width = max(8, int(max_chars_per_line))
    wrapped = textwrap.wrap(cleaned, width=width, break_long_words=True, break_on_hyphens=False)
    if len(wrapped) <= max_lines:
        return wrapped
    kept = wrapped[:max_lines]
    kept[-1] = kept[-1].rstrip(".") + "..."
    return kept


def _compute_callout_geometry(
    callout: TextCallout,
    width: int,
    height: int,
) -> Dict[str, Any]:
    """Computes pixel box geometry, wrapped lines, and typography metrics."""
    box_w = max(140.0, (callout.max_width_pct / 100.0) * width)
    font_size = callout.font_size
    if font_size is None:
        base_size = 28 if callout.style in ("banner", "card", "ribbon") else 22
        if len(callout.text) > 36:
            base_size = max(18, base_size - 4)
        font_size = base_size

    sub_font_size = max(14, int(round(font_size * 0.68)))
    pad_left = 30.0 if callout.style in ("card", "ribbon") else 20.0
    pad_right = 20.0
    pad_y = 14.0

    usable_w = max(80.0, box_w - pad_left - pad_right)
    # Approximate average glyph advance (slightly wider for Devanagari)
    avg_glyph_w = font_size * (0.64 if contains_devanagari(callout.text) else 0.56)
    max_chars = max(10, int(usable_w / max(8.0, avg_glyph_w)))
    title_lines = _wrap_text_lines(callout.text, max_chars_per_line=max_chars, max_lines=3)

    sub_lines: List[str] = []
    if callout.subtitle:
        sub_glyph_w = sub_font_size * (0.64 if contains_devanagari(callout.subtitle) else 0.54)
        sub_chars = max(12, int(usable_w / max(7.0, sub_glyph_w)))
        sub_lines = _wrap_text_lines(callout.subtitle, max_chars_per_line=sub_chars, max_lines=2)

    title_lh = font_size * 1.28
    sub_lh = sub_font_size * 1.32
    content_h = len(title_lines) * title_lh + (
        (6.0 + len(sub_lines) * sub_lh) if sub_lines else 0.0
    )
    box_h = max(font_size * 2.1, content_h + pad_y * 2.0)

    x_px = ((callout.x_pct if callout.x_pct is not None else 4.0) / 100.0) * width
    y_px = ((callout.y_pct if callout.y_pct is not None else 4.0) / 100.0) * height
    x_px = max(8.0, min(width - box_w - 8.0, x_px))
    y_px = max(8.0, min(height - box_h - 8.0, y_px))

    return {
        "x": x_px,
        "y": y_px,
        "w": box_w,
        "h": box_h,
        "pad_left": pad_left,
        "pad_right": pad_right,
        "pad_y": pad_y,
        "font_size": font_size,
        "sub_font_size": sub_font_size,
        "title_lh": title_lh,
        "sub_lh": sub_lh,
        "title_lines": title_lines,
        "sub_lines": sub_lines,
        "font_stack": resolve_font_stack(
            callout.font_family,
            callout.language,
            f"{callout.text} {callout.subtitle or ''}",
        ),
    }


def _append_callout_chrome(group: ET.Element, callout: TextCallout, geom: Dict[str, Any]) -> None:
    """Appends pure vector whiteboard chrome elements for the chosen style."""
    box_x, box_y, box_w, box_h = geom["x"], geom["y"], geom["w"], geom["h"]
    accent = callout.color
    ink = "#111827"

    if callout.style == "minimal":
        ET.SubElement(
            group,
            "rect",
            {
                "x": f"{box_x:.1f}",
                "y": f"{box_y:.1f}",
                "width": f"{box_w:.1f}",
                "height": f"{box_h:.1f}",
                "rx": "8",
                "fill": "#FFFFFF",
                "fill-opacity": "0.90",
            },
        )
        return

    if callout.style == "badge":
        radius = f"{min(28.0, box_h / 2.0):.1f}"
        ET.SubElement(
            group,
            "rect",
            {
                "x": f"{box_x + 3:.1f}",
                "y": f"{box_y + 3:.1f}",
                "width": f"{box_w:.1f}",
                "height": f"{box_h:.1f}",
                "rx": radius,
                "fill": "#1E293B",
                "fill-opacity": "0.10",
            },
        )
        ET.SubElement(
            group,
            "rect",
            {
                "x": f"{box_x:.1f}",
                "y": f"{box_y:.1f}",
                "width": f"{box_w:.1f}",
                "height": f"{box_h:.1f}",
                "rx": radius,
                "fill": "#FFFFFF",
                "fill-opacity": "0.97",
                "stroke": accent,
                "stroke-width": "3.0",
            },
        )
        return

    if callout.style == "ribbon":
        notch = min(18.0, box_h * 0.28)
        points = (
            f"{box_x:.1f},{box_y:.1f} "
            f"{box_x + box_w:.1f},{box_y:.1f} "
            f"{box_x + box_w - notch:.1f},{box_y + box_h / 2:.1f} "
            f"{box_x + box_w:.1f},{box_y + box_h:.1f} "
            f"{box_x:.1f},{box_y + box_h:.1f}"
        )
        ET.SubElement(
            group,
            "polygon",
            {
                "points": points,
                "fill": "#FFFFFF",
                "fill-opacity": "0.97",
                "stroke": ink,
                "stroke-width": "3.0",
                "stroke-linejoin": "round",
            },
        )
        ET.SubElement(
            group,
            "rect",
            {
                "x": f"{box_x + 8:.1f}",
                "y": f"{box_y + 10:.1f}",
                "width": "8",
                "height": f"{max(18.0, box_h - 20.0):.1f}",
                "rx": "4",
                "fill": accent,
            },
        )
        return

    if callout.style == "banner":
        ET.SubElement(
            group,
            "rect",
            {
                "x": f"{box_x:.1f}",
                "y": f"{box_y:.1f}",
                "width": f"{box_w:.1f}",
                "height": f"{box_h:.1f}",
                "rx": "6",
                "fill": "#FFFFFF",
                "fill-opacity": "0.96",
                "stroke": ink,
                "stroke-width": "2.6",
            },
        )
        ET.SubElement(
            group,
            "rect",
            {
                "x": f"{box_x:.1f}",
                "y": f"{box_y + box_h - 6.0:.1f}",
                "width": f"{box_w:.1f}",
                "height": "6.0",
                "rx": "2",
                "fill": accent,
            },
        )
        return

    if callout.style == "caption":
        ET.SubElement(
            group,
            "rect",
            {
                "x": f"{box_x:.1f}",
                "y": f"{box_y:.1f}",
                "width": f"{box_w:.1f}",
                "height": f"{box_h:.1f}",
                "rx": "8",
                "fill": "#FFFFFF",
                "fill-opacity": "0.95",
                "stroke": "#CBD5E1",
                "stroke-width": "2.0",
            },
        )
        return

    # Default "card" style (Phase-0 winning whiteboard callout card)
    ET.SubElement(
        group,
        "rect",
        {
            "x": f"{box_x + 4:.1f}",
            "y": f"{box_y + 4:.1f}",
            "width": f"{box_w:.1f}",
            "height": f"{box_h:.1f}",
            "rx": "12",
            "fill": "#1E293B",
            "fill-opacity": "0.10",
        },
    )
    ET.SubElement(
        group,
        "rect",
        {
            "x": f"{box_x:.1f}",
            "y": f"{box_y:.1f}",
            "width": f"{box_w:.1f}",
            "height": f"{box_h:.1f}",
            "rx": "12",
            "fill": "#FFFFFF",
            "fill-opacity": "0.97",
            "stroke": ink,
            "stroke-width": "3.0",
        },
    )
    ET.SubElement(
        group,
        "rect",
        {
            "x": f"{box_x + 10:.1f}",
            "y": f"{box_y + 12:.1f}",
            "width": "8",
            "height": f"{max(20.0, box_h - 24.0):.1f}",
            "rx": "4",
            "fill": accent,
        },
    )


def _append_svg_text(group: ET.Element, callout: TextCallout, geom: Dict[str, Any]) -> None:
    text_x = geom["x"] + geom["pad_left"]
    cursor_y = geom["y"] + geom["pad_y"] + geom["font_size"] * 0.92

    title_el = ET.SubElement(
        group,
        "text",
        {
            "x": f"{text_x:.1f}",
            "y": f"{cursor_y:.1f}",
            "font-family": geom["font_stack"],
            "font-size": str(geom["font_size"]),
            "font-weight": "700",
            "fill": callout.text_color,
        },
    )
    for idx, line in enumerate(geom["title_lines"]):
        tspan = ET.SubElement(
            title_el,
            "tspan",
            {
                "x": f"{text_x:.1f}",
                "dy": "0" if idx == 0 else f"{geom['title_lh']:.1f}",
            },
        )
        tspan.text = line

    if geom["sub_lines"]:
        sub_y = (
            geom["y"]
            + geom["pad_y"]
            + len(geom["title_lines"]) * geom["title_lh"]
            + 6.0
            + geom["sub_font_size"] * 0.92
        )
        sub_el = ET.SubElement(
            group,
            "text",
            {
                "x": f"{text_x:.1f}",
                "y": f"{sub_y:.1f}",
                "font-family": geom["font_stack"],
                "font-size": str(geom["sub_font_size"]),
                "font-weight": "500",
                "fill": "#475569",
            },
        )
        for idx, line in enumerate(geom["sub_lines"]):
            tspan = ET.SubElement(
                sub_el,
                "tspan",
                {
                    "x": f"{text_x:.1f}",
                    "dy": "0" if idx == 0 else f"{geom['sub_lh']:.1f}",
                },
            )
            tspan.text = line


def build_callout_svg(
    callouts: Sequence[TextCallout],
    width: int = 1280,
    height: int = 720,
    include_text: bool = True,
) -> str:
    """Constructs a complete, safely escaped pure-vector ``<svg>`` document."""
    svg = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "width": str(width),
            "height": str(height),
            "viewBox": f"0 0 {width} {height}",
        },
    )

    for callout in callouts:
        geom = _compute_callout_geometry(callout, width=width, height=height)
        group = ET.SubElement(
            svg,
            "g",
            {
                "id": callout.callout_id,
                "data-language": callout.language,
                "data-style": callout.style,
            },
        )
        _append_callout_chrome(group, callout, geom)
        if include_text:
            _append_svg_text(group, callout, geom)

    return ET.tostring(svg, encoding="unicode", xml_declaration=True)


def render_svg_overlay_rgba(
    callouts: Sequence[TextCallout],
    width: int = 1280,
    height: int = 720,
    supersample: int = 1,
) -> Tuple[Image.Image, str]:
    """Renders vector callouts at transparent alpha via PyMuPDF (``fitz``).

    - Always produces the full standalone ``<svg>`` markup.
    - Supports ``supersample >= 1`` (e.g. ``2`` renders at ``2560x1440`` and Lanczos
      downsamples to ultra-crisp native ``1280x720`` transparent RGBA!).
    - For Latin text, rasterizes the pure ``<svg>`` directly via ``fitz.open(..., filetype="svg")``.
    - For complex Indic / Devanagari scripts, renders the pure ``<svg>`` vector chrome
      plus HarfBuzz-shaped vector text via ``page.insert_htmlbox`` on the same MuPDF
      vector page so ligatures and Devanagari matras render with 100% typographic fidelity.
    """
    full_svg_str = build_callout_svg(callouts, width=width, height=height, include_text=True)
    if not callouts:
        return Image.new("RGBA", (width, height), (0, 0, 0, 0)), full_svg_str

    ss_factor = max(1, min(4, int(supersample)))
    render_matrix = fitz.Matrix(float(ss_factor), float(ss_factor))
    needs_harfbuzz = any(
        has_complex_script(f"{c.text} {c.subtitle or ''}", c.language) for c in callouts
    )

    if not needs_harfbuzz:
        svg_doc = fitz.open(stream=full_svg_str.encode("utf-8"), filetype="svg")
        try:
            pix = svg_doc[0].get_pixmap(matrix=render_matrix, alpha=True)
            overlay = Image.frombytes("RGBA", (pix.width, pix.height), pix.samples)
        finally:
            svg_doc.close()
    else:
        chrome_svg = build_callout_svg(callouts, width=width, height=height, include_text=False)
        chrome_doc = fitz.open(stream=chrome_svg.encode("utf-8"), filetype="svg")
        chrome_pdf_bytes = chrome_doc.convert_to_pdf()
        chrome_doc.close()

        chrome_pdf = fitz.open(stream=chrome_pdf_bytes, filetype="pdf")
        canvas_doc = fitz.open()
        try:
            page = canvas_doc.new_page(width=float(width), height=float(height))
            page.show_pdf_page(fitz.Rect(0, 0, float(width), float(height)), chrome_pdf, 0)

            for callout in callouts:
                geom = _compute_callout_geometry(callout, width=width, height=height)
                rect = fitz.Rect(
                    geom["x"] + geom["pad_left"],
                    geom["y"] + geom["pad_y"] * 0.7,
                    geom["x"] + geom["w"] - geom["pad_right"],
                    geom["y"] + geom["h"] - geom["pad_y"] * 0.5,
                )
                title_html = html.escape(callout.text)
                sub_html = (
                    f"<div style='margin-top:4px;font-size:{geom['sub_font_size']}px;"
                    f"font-weight:500;color:#475569;line-height:1.25;'>"
                    f"{html.escape(callout.subtitle)}</div>"
                    if callout.subtitle
                    else ""
                )
                snippet = (
                    f"<div style='font-family:{geom['font_stack']};"
                    f"font-size:{geom['font_size']}px;font-weight:700;"
                    f"color:{callout.text_color};line-height:1.25;'>"
                    f"{title_html}{sub_html}</div>"
                )
                page.insert_htmlbox(rect, snippet)

            pix = page.get_pixmap(matrix=render_matrix, alpha=True)
            overlay = Image.frombytes("RGBA", (pix.width, pix.height), pix.samples)
        finally:
            chrome_pdf.close()
            canvas_doc.close()

    if overlay.size != (width, height):
        overlay = overlay.resize((width, height), Image.Resampling.LANCZOS)
    return overlay, full_svg_str


# ---------------------------------------------------------------------------
# Panel Composition & Translation Re-Render Helpers
# ---------------------------------------------------------------------------


def _resolve_overlay_output_dir(
    output_dir: Optional[str],
    run_context: Optional[RunContext],
) -> str:
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        return os.path.abspath(output_dir)
    ctx = run_context or get_current_run_context()
    if ctx is not None:
        ctx.ensure_dirs()
        return os.path.abspath(str(ctx.work_dir))
    fallback = utils.get_output_dir()
    os.makedirs(fallback, exist_ok=True)
    return os.path.abspath(fallback)


def _extract_bible_colors(color_bible: Optional[Any]) -> Tuple[Optional[str], Optional[str]]:
    """Extracts validated ``(primary_hex, secondary_hex)`` from a Color Bible dict or model."""
    if color_bible is None:
        return None, None
    if isinstance(color_bible, Mapping):
        p_raw = str(color_bible.get("primary_hex") or "").strip()
        s_raw = str(color_bible.get("secondary_hex") or "").strip()
    else:
        p_raw = str(getattr(color_bible, "primary_hex", "") or "").strip()
        s_raw = str(getattr(color_bible, "secondary_hex", "") or "").strip()
    primary = p_raw.upper() if _HEX_COLOR_RE.match(p_raw) else None
    secondary = s_raw.upper() if _HEX_COLOR_RE.match(s_raw) else primary
    return primary, secondary


def _normalize_callouts(
    callouts: Sequence[Union[TextCallout, Mapping[str, Any]]],
    default_language: Optional[str] = None,
    color_bible: Optional[Any] = None,
) -> List[TextCallout]:
    primary_hex, secondary_hex = _extract_bible_colors(color_bible)
    normalized: List[TextCallout] = []
    for idx, item in enumerate(callouts):
        bible_accent = primary_hex if idx % 2 == 0 else (secondary_hex or primary_hex)
        if isinstance(item, TextCallout):
            obj = item
            if bible_accent and "color" not in obj.model_fields_set:
                obj = obj.model_copy(update={"color": bible_accent})
        elif isinstance(item, Mapping):
            payload = dict(item)
            if default_language and "language" not in payload:
                payload["language"] = default_language
            if bible_accent and not payload.get("color"):
                payload["color"] = bible_accent
            obj = TextCallout.model_validate(payload)
        else:
            raise TypeError(f"Unsupported callout type: {type(item).__name__}")
        if default_language and obj.language == "english" and default_language != "english":
            obj = obj.model_copy(update={"language": normalize_language_name(default_language)})
        normalized.append(obj)
    return normalized


def save_overlay_metadata(metadata: PanelOverlayMetadata, path: Union[str, Path]) -> Path:
    """Atomically persists ``PanelOverlayMetadata`` JSON for $0 translation re-renders."""
    return atomic_write_json(path, metadata)


def load_overlay_metadata(path: Union[str, Path]) -> PanelOverlayMetadata:
    """Loads and validates persisted ``PanelOverlayMetadata`` from disk."""
    raw = Path(path).read_text(encoding="utf-8")
    return PanelOverlayMetadata.model_validate_json(raw)


def apply_text_overlays(
    panel_image_path: str,
    callouts: Sequence[Union[TextCallout, Mapping[str, Any]]],
    output_dir: Optional[str] = None,
    auto_place_whitespace: bool = True,
    language: Optional[str] = None,
    color_bible: Optional[Dict[str, str]] = None,
    persist_metadata: bool = True,
    run_context: Optional[RunContext] = None,
) -> OverlayResult:
    """Composes pure-vector SVG callouts onto a whiteboard panel at 1:1 alpha.

    Never mutates the original ``panel_image_path``; writes collision-free ``uuid8``
    PNG, SVG, and metadata JSON into ``work_dir`` (or explicit ``output_dir``).
    Threads ``color_bible`` (``primary_hex`` / ``secondary_hex``) into any callouts
    that did not specify an explicit accent hex.
    """
    if not panel_image_path or not os.path.isfile(panel_image_path):
        raise FileNotFoundError(f"Panel image not found: '{panel_image_path}'")

    ctx = run_context or get_current_run_context()
    eff_lang = normalize_language_name(
        language or (ctx.target_language if ctx is not None else "english")
    )
    out_dir = _resolve_overlay_output_dir(output_dir=output_dir, run_context=ctx)
    parsed_callouts = _normalize_callouts(
        callouts, default_language=eff_lang, color_bible=color_bible
    )

    with Image.open(panel_image_path) as opened:
        base_rgba = opened.convert("RGBA")
        width, height = base_rgba.size

    placed_callouts: List[TextCallout] = []
    occupied: List[Tuple[float, float, float, float]] = []
    any_nudged = False

    for callout in parsed_callouts:
        est_geom = _compute_callout_geometry(callout, width=width, height=height)
        est_h_pct = max(8.0, min(38.0, (est_geom["h"] / float(height)) * 100.0))

        if auto_place_whitespace or callout.x_pct is None or callout.y_pct is None:
            ws_box = find_whitespace_box(
                base_rgba,
                desired_x_pct=callout.x_pct,
                desired_y_pct=callout.y_pct,
                width_pct=callout.max_width_pct,
                height_pct=est_h_pct,
                occupied_boxes=occupied,
            )
            placed = callout.model_copy(update={"x_pct": ws_box.x_pct, "y_pct": ws_box.y_pct})
            occupied.append((ws_box.x_pct, ws_box.y_pct, ws_box.w_pct, ws_box.h_pct))
            if ws_box.nudged:
                any_nudged = True
        else:
            placed = callout
            occupied.append((callout.x_pct, callout.y_pct, callout.max_width_pct, est_h_pct))

        placed_callouts.append(placed)

    overlay_rgba, svg_markup = render_svg_overlay_rgba(
        placed_callouts, width=width, height=height
    )
    composited_rgb = Image.alpha_composite(base_rgba, overlay_rgba).convert("RGB")

    token = uuid.uuid4().hex[:8]
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(panel_image_path).stem).strip("_")[:28] or "panel"
    out_png = os.path.abspath(os.path.join(out_dir, f"{stem}_svg_{token}.png"))
    out_svg = os.path.abspath(os.path.join(out_dir, f"{stem}_svg_{token}.svg"))
    out_meta = os.path.abspath(os.path.join(out_dir, f"{stem}_svg_{token}.meta.json"))

    composited_rgb.save(out_png)
    Path(out_svg).write_text(svg_markup, encoding="utf-8")

    meta_obj = PanelOverlayMetadata(
        source_panel_path=os.path.abspath(panel_image_path),
        rendered_panel_path=out_png,
        svg_path=out_svg,
        canvas_width=width,
        canvas_height=height,
        language=eff_lang,
        callouts=placed_callouts,
    )
    if persist_metadata:
        save_overlay_metadata(meta_obj, out_meta)

    return OverlayResult(
        output_image_path=out_png,
        svg_path=out_svg,
        metadata_path=out_meta,
        source_panel_path=os.path.abspath(panel_image_path),
        language=eff_lang,
        applied_callouts=placed_callouts,
        whitespace_nudged=any_nudged,
    )


def rerender_overlays_for_translation(
    metadata_path: Union[str, Path],
    translated_texts: Union[Mapping[str, Union[str, Mapping[str, str]]], Sequence[str]],
    target_language: str,
    output_dir: Optional[str] = None,
    font_family: Optional[str] = None,
    run_context: Optional[RunContext] = None,
) -> OverlayResult:
    """Re-renders persisted vector overlays in ``target_language`` at $0.00 API cost.

    Reuses the clean pre-overlay ``source_panel_path``, original box positions, styles,
    and selective accent colors while swapping in translated callout text and switching
    font stacks (e.g., ``Noto Sans Devanagari`` for Marathi/Hindi).
    """
    meta = load_overlay_metadata(metadata_path)
    norm_lang = normalize_language_name(target_language)

    updated_callouts: List[TextCallout] = []
    for idx, callout in enumerate(meta.callouts):
        new_text = callout.text
        new_sub = callout.subtitle

        if isinstance(translated_texts, Mapping):
            entry = translated_texts.get(callout.callout_id)
            if entry is None:
                entry = translated_texts.get(callout.text)
            if isinstance(entry, Mapping):
                new_text = str(entry.get("text") or new_text)
                if "subtitle" in entry:
                    new_sub = entry.get("subtitle")
            elif isinstance(entry, str) and entry.strip():
                new_text = entry.strip()
        elif isinstance(translated_texts, Sequence) and idx < len(translated_texts):
            candidate = str(translated_texts[idx] or "").strip()
            if candidate:
                new_text = candidate

        updated_callouts.append(
            callout.model_copy(
                update={
                    "text": new_text,
                    "subtitle": new_sub,
                    "language": norm_lang,
                    "font_family": font_family if font_family is not None else None,
                }
            )
        )

    return apply_text_overlays(
        panel_image_path=meta.source_panel_path,
        callouts=updated_callouts,
        output_dir=output_dir,
        auto_place_whitespace=False,  # Preserve exact curated placement from original panel
        language=norm_lang,
        persist_metadata=True,
        run_context=run_context,
    )


def render_callout_overlay_rgba(
    callouts: Sequence[Union[TextCallout, Mapping[str, Any]]],
    panel_image_path: Optional[str] = None,
    width: int = 1280,
    height: int = 720,
    output_png_path: Optional[str] = None,
    color_bible: Optional[Dict[str, str]] = None,
    language: str = "english",
    safe_top_zone_pct: float = 22.0,
    supersample: int = 2,
    run_context: Optional[RunContext] = None,
) -> Optional[OverlayLayerResult]:
    """Renders 2x-supersampled pure-vector ``<svg>`` callouts into a transparent RGBA PNG.

    Designed for Priority-1 post-Omni native ``1280x720`` video compositing:
    - Uses ``panel_image_path`` (when provided) ONLY to locate clean open ``#FFFFFF``
      whitespace inside the top safe zone (``y <= safe_top_zone_pct``, strictly
      avoiding bottom subtitles ``y > 82%``) — NEVER modifies or bakes onto panel pixels!
    - Renders via PyMuPDF (``fitz``) + HarfBuzz at ``supersample`` resolution (default
      ``2x`` = ``2560x1440`` downsampled Lanczos -> razor-sharp native ``1280x720`` RGBA
      PNG with exact ``alpha == 0`` outside callout chrome).
    """
    if not callouts:
        return None

    ctx = run_context or get_current_run_context()
    eff_lang = normalize_language_name(
        language or (ctx.target_language if ctx is not None else "english")
    )
    parsed_callouts = _normalize_callouts(
        callouts, default_language=eff_lang, color_bible=color_bible
    )
    if not parsed_callouts:
        return None

    eff_w = int(width)
    eff_h = int(height)
    panel_rgba: Optional[Image.Image] = None
    abs_panel_path = ""
    if panel_image_path and os.path.isfile(panel_image_path):
        abs_panel_path = os.path.abspath(panel_image_path)
        with Image.open(abs_panel_path) as opened:
            panel_rgba = opened.convert("RGBA")
            if panel_rgba.size != (eff_w, eff_h):
                panel_rgba = panel_rgba.resize((eff_w, eff_h), Image.Resampling.LANCZOS)

    eff_safe_top = max(12.0, min(40.0, float(safe_top_zone_pct)))
    placed_callouts: List[TextCallout] = []
    occupied: List[Tuple[float, float, float, float]] = []

    for callout in parsed_callouts:
        est_geom = _compute_callout_geometry(callout, width=eff_w, height=eff_h)
        est_h_pct = max(8.0, min(eff_safe_top - 2.0, (est_geom["h"] / float(eff_h)) * 100.0))
        max_top_y_pct = max(2.0, min(18.0, eff_safe_top - est_h_pct))

        desired_y = (
            min(max_top_y_pct, float(callout.y_pct))
            if callout.y_pct is not None
            else None
        )

        if panel_rgba is not None:
            ws_box = find_whitespace_box(
                panel_rgba,
                desired_x_pct=callout.x_pct,
                desired_y_pct=desired_y,
                width_pct=callout.max_width_pct,
                height_pct=est_h_pct,
                occupied_boxes=occupied,
                max_y_bottom_pct=eff_safe_top,
            )
            clamped_y = round(max(2.0, min(max_top_y_pct, ws_box.y_pct)), 2)
            placed = callout.model_copy(update={"x_pct": ws_box.x_pct, "y_pct": clamped_y})
            occupied.append((ws_box.x_pct, clamped_y, ws_box.w_pct, est_h_pct))
        else:
            fallback_x = float(callout.x_pct) if callout.x_pct is not None else 4.0
            fallback_y = desired_y if desired_y is not None else 3.0
            fallback_y = round(max(2.0, min(max_top_y_pct, fallback_y)), 2)
            placed = callout.model_copy(update={"x_pct": fallback_x, "y_pct": fallback_y})
            occupied.append((fallback_x, fallback_y, callout.max_width_pct, est_h_pct))

        placed_callouts.append(placed)

    ss_factor = max(1, min(4, int(supersample)))
    overlay_rgba, svg_markup = render_svg_overlay_rgba(
        placed_callouts, width=eff_w, height=eff_h, supersample=ss_factor
    )

    if output_png_path:
        out_png = os.path.abspath(output_png_path)
        os.makedirs(os.path.dirname(out_png), exist_ok=True)
        base_stem = str(Path(out_png).with_suffix(""))
    else:
        out_dir = _resolve_overlay_output_dir(output_dir=None, run_context=ctx)
        token = uuid.uuid4().hex[:8]
        out_png = os.path.abspath(os.path.join(out_dir, f"overlay_rgba_{token}.png"))
        base_stem = str(Path(out_png).with_suffix(""))

    out_svg = os.path.abspath(f"{base_stem}.svg")
    out_meta = os.path.abspath(f"{base_stem}.meta.json")

    overlay_rgba.save(out_png, format="PNG")
    Path(out_svg).write_text(svg_markup, encoding="utf-8")

    meta_obj = PanelOverlayMetadata(
        source_panel_path=abs_panel_path,
        rendered_panel_path=out_png,
        svg_path=out_svg,
        canvas_width=eff_w,
        canvas_height=eff_h,
        language=eff_lang,
        callouts=placed_callouts,
    )
    save_overlay_metadata(meta_obj, out_meta)

    return OverlayLayerResult(
        rgba_png_path=out_png,
        metadata_path=out_meta,
        svg_path=out_svg,
        width=eff_w,
        height=eff_h,
        callout_count=len(placed_callouts),
        callouts=placed_callouts,
        language=eff_lang,
        supersample=ss_factor,
    )


def text_overlay_tool_fn(
    panel_image_path: str,
    callouts: Sequence[Union[TextCallout, Mapping[str, Any]]],
    output_dir: Optional[str] = None,
    auto_place_whitespace: bool = True,
    language: Optional[str] = None,
    color_bible: Optional[Dict[str, str]] = None,
    run_context: Optional[RunContext] = None,
) -> OverlayResult:
    """Clean tool entrypoint composing pure-vector SVG callouts onto a panel."""
    return apply_text_overlays(
        panel_image_path=panel_image_path,
        callouts=callouts,
        output_dir=output_dir,
        auto_place_whitespace=auto_place_whitespace,
        language=language,
        color_bible=color_bible,
        persist_metadata=True,
        run_context=run_context,
    )


def load_overlay_metadata_dict(path: Union[str, Path]) -> Dict[str, Any]:
    """Convenience helper returning persisted overlay metadata as a plain dictionary."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# RV7 Deferred Timed SVG Overlays (Clean Master + Swappable Multilingual SVGs)
# ---------------------------------------------------------------------------

_POSITION_BOXES: Dict[str, Tuple[float, float, float]] = {
    "top_left": (3.5, 3.5, 46.0),
    "top_right": (50.5, 3.5, 46.0),
    "top_center": (25.0, 3.5, 50.0),
    "top": (25.0, 3.5, 50.0),
    "bottom_left": (3.5, 62.0, 46.0),
    "bottom_right": (50.5, 62.0, 46.0),
    "center": (26.0, 38.0, 48.0),
}


def save_svg_overlays_manifest(
    overlays: Sequence[Mapping[str, Any]],
    path: Union[str, Path],
) -> Path:
    """Atomically save timed SVG overlay descriptors to ``svg_overlays.json``."""
    payload = {
        "schema_version": "1.0",
        "overlays": [dict(item) for item in overlays if isinstance(item, Mapping)],
    }
    return atomic_write_json(path, payload)


def load_svg_overlays_manifest(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load timed SVG overlay descriptors from ``svg_overlays.json`` (returns ``[]`` if missing)."""
    manifest_path = Path(path)
    if not manifest_path.is_file():
        return []
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed reading SVG overlays manifest %s: %s", manifest_path, exc)
        return []

    items = raw.get("overlays", []) if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return []
    return [dict(item) for item in items if isinstance(item, dict)]


def _strip_svg_namespace(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _parse_svg_number(val: Optional[str], default: float) -> float:
    if not val:
        return default
    match = re.search(r"-?\d+(?:\.\d+)?", str(val))
    return float(match.group(0)) if match else default


def _rasterize_standalone_svg_rgba(
    svg_text: str,
    width: int = 1280,
    height: int = 720,
    language: str = "english",
    supersample: int = 2,
) -> Image.Image:
    """Rasterize any standalone ``<svg>`` string to RGBA, using HarfBuzz for Indic/Devanagari."""
    ss_factor = max(1, min(4, int(supersample)))
    render_matrix = fitz.Matrix(float(ss_factor), float(ss_factor))

    if not has_complex_script(svg_text, language):
        svg_doc = fitz.open(stream=svg_text.encode("utf-8"), filetype="svg")
        try:
            pix = svg_doc[0].get_pixmap(matrix=render_matrix, alpha=True)
            overlay = Image.frombytes("RGBA", (pix.width, pix.height), pix.samples)
        finally:
            svg_doc.close()
        if overlay.size != (width, height):
            overlay = overlay.resize((width, height), Image.Resampling.LANCZOS)
        return overlay

    # Complex script (Devanagari/Hindi/Marathi/etc.): render pure vector chrome via MuPDF
    # and shape every <text> element cleanly with MuPDF HarfBuzz ``insert_htmlbox``.
    root = ET.fromstring(svg_text)
    svg_w = _parse_svg_number(root.attrib.get("width"), float(width))
    svg_h = _parse_svg_number(root.attrib.get("height"), float(height))
    text_entries: List[Dict[str, Any]] = []

    for parent in root.iter():
        to_remove: List[ET.Element] = []
        for child in list(parent):
            if _strip_svg_namespace(child.tag) == "text":
                lines = [
                    "".join(sub.itertext()).strip()
                    for sub in child
                    if _strip_svg_namespace(sub.tag) == "tspan" and "".join(sub.itertext()).strip()
                ]
                if not lines:
                    whole = "".join(child.itertext()).strip()
                    if whole:
                        lines = [whole]
                if lines:
                    text_entries.append(
                        {
                            "x": _parse_svg_number(child.attrib.get("x"), 40.0),
                            "y": _parse_svg_number(child.attrib.get("y"), 60.0),
                            "font_size": _parse_svg_number(child.attrib.get("font-size"), 26.0),
                            "font_weight": child.attrib.get("font-weight", "700"),
                            "fill": child.attrib.get("fill", "#111827"),
                            "font_family": child.attrib.get("font-family")
                            or resolve_font_stack(None, language, " ".join(lines)),
                            "lines": lines,
                        }
                    )
                to_remove.append(child)
        for rem in to_remove:
            parent.remove(rem)

    chrome_svg = ET.tostring(root, encoding="unicode", xml_declaration=True)
    chrome_doc = fitz.open(stream=chrome_svg.encode("utf-8"), filetype="svg")
    chrome_pdf_bytes = chrome_doc.convert_to_pdf()
    chrome_doc.close()

    chrome_pdf = fitz.open(stream=chrome_pdf_bytes, filetype="pdf")
    canvas_doc = fitz.open()
    try:
        page = canvas_doc.new_page(width=svg_w, height=svg_h)
        page.show_pdf_page(fitz.Rect(0, 0, svg_w, svg_h), chrome_pdf, 0)
        for item in text_entries:
            fsz = float(item["font_size"])
            top_y = max(0.0, float(item["y"]) - fsz * 0.95)
            box_h = max(fsz * 1.8 * len(item["lines"]) + 20.0, 64.0)
            rect = fitz.Rect(
                max(0.0, float(item["x"])),
                top_y,
                max(float(item["x"]) + 120.0, svg_w - 24.0),
                min(svg_h, top_y + box_h),
            )
            body_html = "<br/>".join(html.escape(line) for line in item["lines"])
            snippet = (
                f"<div style='font-family:{item['font_family']};"
                f"font-size:{fsz:.1f}px;font-weight:{item['font_weight']};"
                f"color:{item['fill']};line-height:1.25;'>{body_html}</div>"
            )
            page.insert_htmlbox(rect, snippet)
        pix = page.get_pixmap(matrix=render_matrix, alpha=True)
        overlay = Image.frombytes("RGBA", (pix.width, pix.height), pix.samples)
    finally:
        chrome_pdf.close()
        canvas_doc.close()

    if overlay.size != (width, height):
        overlay = overlay.resize((width, height), Image.Resampling.LANCZOS)
    return overlay


def render_svg_callout_to_png(
    svg_path: Optional[Union[str, Path]] = None,
    output_png_path: Optional[Union[str, Path]] = None,
    *,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    accent_hex: Optional[str] = None,
    position: Optional[str] = None,
    style: CalloutStyle = "card",
    language: Optional[str] = None,
    width: int = 1280,
    height: int = 720,
    supersample: int = 2,
) -> str:
    """Render an existing ``.svg`` OR structured ``(title, subtitle, accent_hex, position)`` to RGBA PNG.

    Handles Latin and Devanagari/Indic Unicode cleanly via PyMuPDF + HarfBuzz at
    ``supersample`` resolution (default 2x -> native 1280x720 RGBA).
    """
    eff_w = max(16, int(width))
    eff_h = max(16, int(height))
    svg_file = Path(svg_path) if svg_path else None

    if output_png_path:
        out_png = Path(output_png_path)
    elif svg_file is not None:
        out_png = svg_file.with_suffix(".png")
    else:
        out_png = Path(utils.unique_artifact_path(prefix="svg_callout", ext="png", use_work_dir=True))
    out_png.parent.mkdir(parents=True, exist_ok=True)

    # Path 1: Existing .svg file on disk
    if svg_file is not None and svg_file.is_file() and svg_file.stat().st_size > 0:
        svg_text = svg_file.read_text(encoding="utf-8")
        inferred_lang = normalize_language_name(
            language or ("hindi" if contains_devanagari(svg_text) else "english")
        )
        overlay = _rasterize_standalone_svg_rgba(
            svg_text=svg_text,
            width=eff_w,
            height=eff_h,
            language=inferred_lang,
            supersample=supersample,
        )
        overlay.save(str(out_png), format="PNG")
        return os.path.abspath(str(out_png))

    # Path 2: Generate pure-vector <svg> from structured (title, subtitle, accent_hex, position)
    clean_title = (title or "").strip()
    if not clean_title:
        raise ValueError("render_svg_callout_to_png requires an existing svg_path or non-empty title.")

    clean_sub = (subtitle or "").strip() or None
    pos_key = (position or "top_left").strip().lower().replace("-", "_").replace(" ", "_")
    x_pct, y_pct, max_w_pct = _POSITION_BOXES.get(pos_key, _POSITION_BOXES["top_left"])
    inferred_lang = normalize_language_name(
        language or ("hindi" if contains_devanagari(f"{clean_title} {clean_sub or ''}") else "english")
    )
    callout = TextCallout(
        text=clean_title,
        subtitle=clean_sub,
        x_pct=x_pct,
        y_pct=y_pct,
        max_width_pct=max_w_pct,
        style=style,
        color=(accent_hex or "#C62828"),
        language=inferred_lang,
    )
    overlay, svg_markup = render_svg_overlay_rgba(
        [callout], width=eff_w, height=eff_h, supersample=supersample
    )
    overlay.save(str(out_png), format="PNG")
    target_svg = svg_file if svg_file is not None else out_png.with_suffix(".svg")
    target_svg.parent.mkdir(parents=True, exist_ok=True)
    target_svg.write_text(svg_markup, encoding="utf-8")
    return os.path.abspath(str(out_png))


def _probe_video_geometry(video_path: str) -> Tuple[int, int, float]:
    """Probe ``(width, height, fps)`` of ``video_path`` via ``ffprobe`` (fallback 1280x720@24)."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate",
        "-of",
        "json",
        video_path,
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        streams = json.loads(proc.stdout).get("streams") or []
        if streams:
            stream = streams[0]
            vid_w = int(stream.get("width") or 1280)
            vid_h = int(stream.get("height") or 720)
            rate_raw = str(stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "24/1")
            if "/" in rate_raw:
                num_s, den_s = rate_raw.split("/", 1)
                fps_val = float(num_s) / max(1.0, float(den_s))
            else:
                fps_val = float(rate_raw)
            if fps_val <= 0.0 or fps_val > 120.0:
                fps_val = 24.0
            return vid_w, vid_h, fps_val
    except (OSError, ValueError, KeyError, json.JSONDecodeError, subprocess.CalledProcessError):
        pass
    return 1280, 720, 24.0


def _resolve_timed_overlay_png(
    entry: Mapping[str, Any],
    default_dir: Path,
    width: int,
    height: int,
    idx: int,
) -> Optional[str]:
    """Resolve or auto-render the RGBA PNG for a timed overlay entry (returns ``None`` if empty)."""
    raw_png = str(entry.get("png_path") or "").strip()
    if raw_png and os.path.isfile(raw_png) and os.path.getsize(raw_png) > 0:
        return os.path.abspath(raw_png)

    raw_svg = str(entry.get("svg_path") or "").strip()
    title = str(entry.get("title") or entry.get("text") or "").strip()
    subtitle = str(entry.get("subtitle") or "").strip() or None
    accent_hex = str(entry.get("accent_hex") or entry.get("color") or "").strip() or None
    position = str(entry.get("position") or "top_left").strip()
    language = str(entry.get("language") or "").strip() or None
    style_raw = str(entry.get("style") or "card").strip().lower()
    style_val: CalloutStyle = (
        style_raw if style_raw in ("card", "banner", "ribbon", "badge", "caption", "minimal") else "card"
    )

    if raw_svg and os.path.isfile(raw_svg) and os.path.getsize(raw_svg) > 0:
        target_png = Path(raw_png) if raw_png else Path(raw_svg).with_suffix(".png")
        return render_svg_callout_to_png(
            svg_path=raw_svg,
            output_png_path=target_png,
            language=language,
            width=width,
            height=height,
        )

    if title:
        if raw_png:
            target_png = Path(raw_png)
        elif raw_svg:
            target_png = Path(raw_svg).with_suffix(".png")
        else:
            overlay_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(entry.get("overlay_id") or f"ov_{idx + 1}")).strip("_")
            target_png = default_dir / f"{overlay_id or f'ov_{idx + 1}'}.png"
        return render_svg_callout_to_png(
            svg_path=raw_svg or None,
            output_png_path=target_png,
            title=title,
            subtitle=subtitle,
            accent_hex=accent_hex,
            position=position,
            style=style_val,
            language=language,
            width=width,
            height=height,
        )

    return None


def composite_timed_svg_overlays(
    video_path: str,
    overlays: List[Dict[str, Any]],
    output_path: Optional[str] = None,
    fade_sec: float = 0.25,
) -> Optional[str]:
    """Composite multiple timed RGBA SVG callout overlays onto ``video_path`` in ONE FFmpeg pass.

    Each overlay dict supports: ``overlay_id``, ``panel_id``, ``scene_number``,
    ``subscene_number``, ``start_sec``, ``end_sec``, ``title``, ``subtitle``,
    ``accent_hex``, ``position``, ``svg_path``, ``png_path``.
    - Missing/non-existent ``png_path`` entries are auto-rendered from ``svg_path``
      or ``(title, subtitle, accent_hex, position)`` via ``render_svg_callout_to_png``.
    - Empty or invalid entries (e.g. ``end_sec <= start_sec`` or missing visuals)
      are skipped gracefully; if no valid overlays remain, returns ``video_path``.
    - Composites all overlays in a single FFmpeg ``filter_complex`` with
      ``enable='between(t,{start},{end})'`` and optional smooth alpha fade,
      preserving audio losslessly (``-c:a copy``) and ``yuv420p``.
    """
    vid_str = str(video_path or "").strip()
    if not vid_str or not os.path.isfile(vid_str):
        logger.error("composite_timed_svg_overlays: video not found at %s", vid_str)
        return None

    if not overlays:
        return vid_str

    video_dur = utils.get_video_duration(vid_str)
    vid_w, vid_h, vid_fps = _probe_video_geometry(vid_str)
    has_audio = utils.has_audio_stream(vid_str)

    if output_path is not None and str(output_path).strip():
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_out = os.path.abspath(str(target))
    else:
        resolved_out = utils.unique_artifact_path(prefix="timed_svg", ext="mp4", use_work_dir=True)

    out_parent = Path(os.path.dirname(resolved_out))
    valid_items: List[Tuple[str, float, float]] = []

    for idx, entry in enumerate(overlays):
        if not isinstance(entry, Mapping):
            continue
        try:
            start_s = float(entry.get("start_sec", 0.0))
            end_s = float(entry.get("end_sec", 0.0))
        except (TypeError, ValueError):
            continue

        start_s = max(0.0, start_s)
        if video_dur > 0.0:
            if start_s >= video_dur:
                continue
            end_s = min(video_dur, end_s)
        if end_s <= start_s + 1e-3:
            continue

        try:
            png_path = _resolve_timed_overlay_png(entry, out_parent, vid_w, vid_h, idx)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning("Skipping invalid overlay index %d: %s", idx, exc)
            continue

        if png_path and os.path.isfile(png_path):
            valid_items.append((png_path, start_s, end_s))

    if not valid_items:
        return vid_str

    same_path = os.path.abspath(vid_str) == resolved_out
    render_path = (
        utils.unique_artifact_path(prefix="timed_svg_tmp", ext="mp4", output_dir=str(out_parent))
        if same_path
        else resolved_out
    )

    eff_fade_req = max(0.0, float(fade_sec or 0.0))
    cmd: List[str] = ["ffmpeg", "-nostdin", "-y", "-i", vid_str]
    filter_parts: List[str] = []
    cur_label = "0:v"

    for idx, (png_path, start_s, end_s) in enumerate(valid_items):
        dur_s = max(0.04, end_s - start_s)
        inp_idx = idx + 1
        cmd.extend(
            [
                "-loop",
                "1",
                "-framerate",
                f"{vid_fps:.3f}",
                "-t",
                f"{dur_s + 0.15:.4f}",
                "-i",
                png_path,
            ]
        )

        ov_steps: List[str] = [f"scale={vid_w}:{vid_h}:flags=lanczos", "format=rgba"]
        if eff_fade_req > 0.01:
            local_fade = min(eff_fade_req, dur_s * 0.42)
            out_start = max(0.0, dur_s - local_fade)
            ov_steps.append(f"fade=t=in:st=0:d={local_fade:.4f}:alpha=1")
            ov_steps.append(f"fade=t=out:st={out_start:.4f}:d={local_fade:.4f}:alpha=1")
        ov_steps.append(f"setpts=PTS+{start_s:.4f}/TB")

        ov_label = f"ov{idx}"
        next_label = f"v{idx + 1}"
        filter_parts.append(f"[{inp_idx}:v]{','.join(ov_steps)}[{ov_label}]")
        filter_parts.append(
            f"[{cur_label}][{ov_label}]overlay=0:0:"
            f"enable='between(t,{start_s:.4f},{end_s:.4f})':"
            f"eof_action=pass:format=auto[{next_label}]"
        )
        cur_label = next_label

    filter_parts.append(f"[{cur_label}]format=yuv420p[outv]")

    cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[outv]"])
    if has_audio:
        cmd.extend(["-map", "0:a:0", "-c:a", "copy"])
    else:
        cmd.append("-an")

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            render_path,
        ]
    )

    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.error(
            "composite_timed_svg_overlays FFmpeg failed: %s",
            getattr(exc, "stderr", str(exc)),
        )
        if same_path and os.path.exists(render_path):
            try:
                os.remove(render_path)
            except OSError:
                pass
        return None

    if same_path:
        os.replace(render_path, resolved_out)

    if os.path.exists(resolved_out) and os.path.getsize(resolved_out) > 0:
        logger.info("Composited %d timed SVG overlays onto video: %s", len(valid_items), resolved_out)
        return resolved_out
    return None


__all__ = [
    "CalloutStyle",
    "OverlayLayerResult",
    "OverlayResult",
    "PanelOverlayMetadata",
    "TextCallout",
    "WhitespaceBox",
    "apply_text_overlays",
    "build_callout_svg",
    "composite_timed_svg_overlays",
    "contains_devanagari",
    "find_whitespace_box",
    "has_complex_script",
    "load_overlay_metadata",
    "load_overlay_metadata_dict",
    "load_svg_overlays_manifest",
    "render_callout_overlay_rgba",
    "render_svg_callout_to_png",
    "render_svg_overlay_rgba",
    "rerender_overlays_for_translation",
    "resolve_font_stack",
    "save_overlay_metadata",
    "save_svg_overlays_manifest",
    "text_overlay_tool_fn",
]
