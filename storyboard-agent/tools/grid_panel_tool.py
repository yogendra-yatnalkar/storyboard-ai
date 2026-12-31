"""Storyboard Grid Generation, Border-Stripped CV Slicing & Vision Grid QA.

Restores the crisp whiteboard + selective-color prompt DNA (pure #FFFFFF
dry-erase background, bold black marker outlines, flat minimalist strokes,
1-2 vibrant selective-color focal accents per panel, ZERO hands/arms/markers,
ZERO cross-hatching/shading, ZERO panel numbers).

Key v2 upgrades:
- Supports both ``3x2`` (6 panels, default) and ``2x2`` (4 native 16:9 panels)
  layouts via ``StoryboardConfig`` or explicit ``layout`` override.
- Border-stripped CV slicer using ``cv2.threshold(gray, 200)`` + ``RETR_EXTERNAL``
  with inward >=1.5% / >=8px frame crop and clean gutter/geometric fallback.
- Completely removes the old destructive top-left 12%x15% corner eraser.
- Outputs collision-free ``uuid8`` 16:9 panels (default 1280x720) inside active
  ``RunContext.work_dir`` via Lanczos4 + gentle unsharp mask.
- Includes ``evaluate_grid_quality(...)`` powered by ``gemini-4-helium`` (medium)
  to verify panel count, absence of hands/artifacts, and flag panels needing
  vector SVG callout enhancement.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import uuid
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from google.genai import types
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from core.config import StoryboardConfig
from core.cost_engine import RunCostLedger, get_current_ledger
from core.model_registry import ModelCapabilityRegistry, get_model_registry
from core.run_context import RunContext, get_current_config, get_current_run_context
from cost_tracker import tracker
from . import utils
from .image_gen_tool import generate_image

logger = logging.getLogger(__name__)

DEFAULT_SELECTIVE_COLORS: Tuple[str, str] = (
    "crimson red (#C62828)",
    "warm gold (#D4A017)",
)

LAYOUT_PRESETS: Dict[str, Tuple[int, int]] = {
    "2x2": (2, 2),  # 2 columns x 2 rows = 4 full-bleed native 16:9 panels (RV2 default)
    "3x3": (3, 3),  # 3 columns x 3 rows = 9 full-bleed native 16:9 panels
    "3x2": (2, 3),  # 3 columns x 2 rows = 6 panels (compact/legacy)
}

_POSITION_LABELS: Dict[Tuple[int, int], Tuple[str, ...]] = {
    (2, 2): (
        "top-left",
        "top-right",
        "bottom-left",
        "bottom-right",
    ),
    (3, 3): (
        "top-left",
        "top-center",
        "top-right",
        "middle-left",
        "center",
        "middle-right",
        "bottom-left",
        "bottom-center",
        "bottom-right",
    ),
    (2, 3): (
        "top-left",
        "top-center",
        "top-right",
        "bottom-left",
        "bottom-center",
        "bottom-right",
    ),
}


class PanelQualityAssessment(BaseModel):
    """Per-panel Vision QA findings from ``evaluate_grid_quality``."""

    panel_number: int = Field(ge=1)
    has_hands_or_tools: bool = False
    has_artifacts: bool = False
    has_panel_number: bool = False
    has_unwanted_raster_text: bool = False
    detected_text: str = ""
    text_quality_score: int = Field(default=10, ge=0, le=10)
    needs_svg_overlay: bool = False
    recommended_callout_text: Optional[str] = None
    recommended_subtitle: Optional[str] = None
    whitespace_box_pct: Optional[Dict[str, float]] = None
    suggested_callout: Optional[Dict[str, Any]] = None
    notes: str = ""


class GridQualityReport(BaseModel):
    """Structured Vision QA report returned by ``evaluate_grid_quality``."""

    passed: bool = True
    expected_panel_count: int = Field(ge=1)
    detected_panel_count: int = Field(ge=0)
    has_hands_or_tools: bool = False
    has_panel_numbers: bool = False
    has_unwanted_raster_text: bool = False
    has_grid_artifacts: bool = False
    overall_score: int = Field(default=10, ge=0, le=10)
    issues: List[str] = Field(default_factory=list)
    panels_needing_svg_overlay: List[int] = Field(default_factory=list)
    panel_assessments: List[PanelQualityAssessment] = Field(default_factory=list)
    model_id: str = "gemini-4-helium"
    error: Optional[str] = None


def resolve_grid_layout(
    layout: Optional[str] = None,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    config: Optional[StoryboardConfig] = None,
) -> Tuple[int, int]:
    """Resolves ``(rows, cols)`` supporting ``2x2`` (RV2 default), ``3x3``, and ``3x2``."""
    if layout is not None:
        key = layout.strip().lower().replace(" ", "")
        if key in LAYOUT_PRESETS:
            return LAYOUT_PRESETS[key]
        match = re.fullmatch(r"(\d+)x(\d+)", key)
        if match:
            # Layout strings follow WxH convention ("3x2" = 3 cols x 2 rows)
            parsed_cols, parsed_rows = int(match.group(1)), int(match.group(2))
            if parsed_rows >= 1 and parsed_cols >= 1:
                return (parsed_rows, parsed_cols)
        raise ValueError(
            f"Unsupported grid layout '{layout}'. Expected '2x2', '3x3', '3x2', or '<cols>x<rows>'."
        )

    if rows is not None and cols is not None:
        if rows < 1 or cols < 1:
            raise ValueError(f"Grid rows and cols must be >= 1, got ({rows}, {cols}).")
        return (int(rows), int(cols))

    cfg = config or get_current_config()
    cfg_layout = getattr(cfg.image_gen, "grid_layout", None)
    cfg_rows = int(getattr(cfg.image_gen, "grid_rows", 2))
    cfg_cols = int(getattr(cfg.image_gen, "grid_cols", 2))

    if rows is None and cols is None and isinstance(cfg_layout, str):
        layout_key = cfg_layout.strip().lower().replace(" ", "")
        if layout_key in LAYOUT_PRESETS:
            preset_r, preset_c = LAYOUT_PRESETS[layout_key]
            # Honor explicit grid_rows/grid_cols overrides if they form another known layout
            if (cfg_rows, cfg_cols) == (preset_r, preset_c):
                return (preset_r, preset_c)
            if (cfg_rows, cfg_cols) in LAYOUT_PRESETS.values():
                return (cfg_rows, cfg_cols)
            return (preset_r, preset_c)

    eff_rows = int(rows) if rows is not None else cfg_rows
    eff_cols = int(cols) if cols is not None else cfg_cols
    return (max(1, eff_rows), max(1, eff_cols))


def _panel_position_label(idx: int, rows: int, cols: int) -> str:
    preset = _POSITION_LABELS.get((rows, cols))
    if preset and idx < len(preset):
        return preset[idx]
    row_idx = idx // cols + 1
    col_idx = idx % cols + 1
    return f"row {row_idx}, col {col_idx}"


def _extract_scene_description(scene_plan: Any) -> str:
    """Extracts a rich scene summary from description, visual_setup, or title/synopsis."""
    if isinstance(scene_plan, Mapping):
        direct = str(
            scene_plan.get("description") or scene_plan.get("visual_setup") or ""
        ).strip()
        if direct:
            return direct
        title_val = str(scene_plan.get("title") or "").strip()
        synopsis_val = str(scene_plan.get("synopsis") or "").strip()
    else:
        direct = str(
            getattr(scene_plan, "description", "")
            or getattr(scene_plan, "visual_setup", "")
            or ""
        ).strip()
        if direct:
            return direct
        title_val = str(getattr(scene_plan, "title", "") or "").strip()
        synopsis_val = str(getattr(scene_plan, "synopsis", "") or "").strip()

    if title_val and synopsis_val:
        return f"{title_val}: {synopsis_val}"
    return title_val or synopsis_val


def _extract_panel_entries(
    scene_plan: Any,
    panel_count: int,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Normalizes a ``ScenePlan``, ``PlannedScene``, dict (``panels`` or ``subscenes``), or list."""
    scene_desc = ""
    raw_panels: List[Any] = []

    if isinstance(scene_plan, Mapping):
        scene_desc = _extract_scene_description(scene_plan)
        raw_panels = list(scene_plan.get("panels") or scene_plan.get("subscenes") or [])
    elif isinstance(scene_plan, (list, tuple)):
        raw_panels = list(scene_plan)
    else:
        scene_desc = _extract_scene_description(scene_plan)
        raw_panels = list(
            getattr(scene_plan, "panels", None)
            or getattr(scene_plan, "subscenes", None)
            or []
        )

    normalized: List[Dict[str, Any]] = []
    for idx in range(panel_count):
        if idx < len(raw_panels):
            item = raw_panels[idx]
            if isinstance(item, str):
                normalized.append({"panel_number": idx + 1, "visual_description": item})
            elif isinstance(item, Mapping):
                normalized.append(
                    {
                        "panel_number": idx + 1,
                        "visual_description": str(
                            item.get("visual_description")
                            or item.get("description")
                            or item.get("narration")
                            or f"Sequential whiteboard story beat {idx + 1}"
                        ),
                        "selective_color_focus": item.get("selective_color_focus"),
                        "text_banner": item.get("text_banner") or item.get("text_overlay"),
                    }
                )
            else:
                normalized.append(
                    {
                        "panel_number": idx + 1,
                        "visual_description": str(
                            getattr(item, "visual_description", "")
                            or getattr(item, "description", "")
                            or getattr(item, "narration", "")
                            or f"Sequential whiteboard story beat {idx + 1}"
                        ),
                        "selective_color_focus": getattr(item, "selective_color_focus", None),
                        "text_banner": getattr(item, "text_banner", None)
                        or getattr(item, "text_overlay", None),
                    }
                )
        else:
            fallback_ctx = f" for {scene_desc[:60]}" if scene_desc else ""
            normalized.append(
                {
                    "panel_number": idx + 1,
                    "visual_description": f"Sequential action progression beat {idx + 1}{fallback_ctx}",
                    "selective_color_focus": None,
                    "text_banner": None,
                }
            )
    return scene_desc, normalized


def _normalize_color_bible(
    color_bible: Optional[Any],
) -> Optional[Dict[str, str]]:
    """Normalizes a Color Bible dict or model into clean primary/secondary hex + name fields."""
    if color_bible is None:
        return None
    raw: Dict[str, Any]
    if isinstance(color_bible, Mapping):
        raw = dict(color_bible)
    elif hasattr(color_bible, "model_dump"):
        raw = color_bible.model_dump()
    else:
        raw = {
            "primary_hex": getattr(color_bible, "primary_hex", None),
            "primary_name": getattr(color_bible, "primary_name", None),
            "secondary_hex": getattr(color_bible, "secondary_hex", None),
            "secondary_name": getattr(color_bible, "secondary_name", None),
        }

    p_hex = str(raw.get("primary_hex") or "").strip().upper()
    s_hex = str(raw.get("secondary_hex") or "").strip().upper()
    if not p_hex and not s_hex:
        return None
    return {
        "primary_hex": p_hex or "#C62828",
        "primary_name": str(raw.get("primary_name") or "primary accent").strip(),
        "secondary_hex": s_hex or p_hex or "#D4A017",
        "secondary_name": str(raw.get("secondary_name") or "secondary accent").strip(),
    }


def _color_bible_to_selective_colors(color_bible: Optional[Any]) -> Optional[Tuple[str, ...]]:
    norm = _normalize_color_bible(color_bible)
    if not norm:
        return None
    primary = f"{norm['primary_name']} ({norm['primary_hex']})"
    secondary = f"{norm['secondary_name']} ({norm['secondary_hex']})"
    if norm["secondary_hex"] == norm["primary_hex"] and norm["secondary_name"] == norm["primary_name"]:
        return (primary,)
    return (primary, secondary)


def build_grid_prompt(
    scene_plan: Any,
    reference_image_paths: Optional[Sequence[str]] = None,
    layout: Optional[str] = None,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    selective_colors: Optional[Sequence[str]] = None,
    color_bible: Optional[Dict[str, str]] = None,
    style_override: Optional[str] = None,
    zero_text_in_image_gen: Optional[bool] = None,
    config: Optional[StoryboardConfig] = None,
) -> str:
    """Constructs the whiteboard + selective-color storyboard grid prompt.

    Preserves the Phase-0 9.8/10 prompt DNA: pure #FFFFFF dry-erase background,
    bold black marker outlines, flat minimalist strokes, 1-2 vibrant selective-color
    focal elements per panel (pinned to ``color_bible`` hexes when provided), ZERO
    hands/arms/markers/pens, ZERO cross-hatching or heavy shading, and ZERO panel numbers.
    When ``zero_text_in_image_gen=True`` (Priority-1 default), enforces strictly
    zero raster text/banners inside artwork and reserves a clean top 22% #FFFFFF
    margin for post-Omni 2x-supersampled native 1280x720 vector ``<svg>`` callouts.
    """
    eff_cfg = config or get_current_config()
    eff_zero_text = (
        bool(zero_text_in_image_gen)
        if zero_text_in_image_gen is not None
        else bool(getattr(eff_cfg.image_gen, "zero_text_in_image_gen", True))
    )
    eff_rows, eff_cols = resolve_grid_layout(
        layout=layout, rows=rows, cols=cols, config=eff_cfg
    )
    panel_count = eff_rows * eff_cols
    layout_tag = f"{eff_cols}x{eff_rows}"

    bible_colors = _color_bible_to_selective_colors(color_bible)
    if selective_colors:
        colors = tuple(selective_colors)
    elif bible_colors:
        colors = bible_colors
    else:
        colors = DEFAULT_SELECTIVE_COLORS
    color_phrase = " and ".join(colors[:2])

    _, panels = _extract_panel_entries(scene_plan, panel_count=panel_count)

    panel_lines: List[str] = []
    for idx, panel in enumerate(panels):
        pos = _panel_position_label(idx, eff_rows, eff_cols)
        desc = panel["visual_description"].strip()
        extra_parts: List[str] = []
        if panel.get("selective_color_focus"):
            extra_parts.append(f"Selective color focal accent: {panel['selective_color_focus']}.")
        if not eff_zero_text and panel.get("text_banner"):
            extra_parts.append(
                f'Include a clean hand-drawn whiteboard title banner reading "{panel["text_banner"]}".'
            )
        suffix = f" {' '.join(extra_parts)}" if extra_parts else ""
        panel_lines.append(f"- {pos.title()} (Cell {idx + 1}): {desc}{suffix}")

    ref_section = ""
    if reference_image_paths:
        ref_section = (
            "CHARACTER & SUBJECT CONSISTENCY: Use the attached reference image(s) for facial "
            "features, historical attire, architecture, and iconic silhouettes consistently "
            f"across all {panel_count} panels, rendered strictly in the whiteboard marker style.\n\n"
        )

    extra_style = f"{style_override.strip()}\n" if style_override else ""
    native_hint = (
        "Each cell is a FULL-BLEED 16:9 widescreen landscape frame — compose wide horizontal "
        "scenes filling edge-to-edge across the entire width of every 16:9 cell with ZERO "
        "cramped square vignettes and ZERO empty left/right vertical side margins. "
        if eff_rows == eff_cols
        else ""
    )

    if eff_zero_text:
        text_policy_line = (
            "- ZERO-TEXT NEGATIVE DIRECTIVE (CRITICAL): STRICTLY ZERO TEXT, ZERO WORDS, "
            "ZERO LETTERS, ZERO BANNERS, ZERO SIGNS, ZERO LABELS, ZERO CAPTIONS, ZERO NUMBERS "
            "anywhere inside the artwork! Pure visual whiteboard illustration ONLY, keeping "
            "the top 22% safe margin clean #FFFFFF for crisp post-video vector callouts."
        )
    else:
        text_policy_line = (
            "- Include stylized whiteboard title banners ONLY when explicitly requested in a cell; "
            "otherwise leave clean breathing room."
        )

    return (
        f"Create a master {layout_tag} whiteboard storyboard grid ({eff_cols} columns x "
        f"{eff_rows} rows = exactly {panel_count} rectangular panels) separated by clean, wide "
        f"pure-white gutters (#FFFFFF) on a pure white canvas. {native_hint}"
        "Strictly DO NOT draw panel index numbers like '1', '1.', 'P1', 'P2', or 'Panel 1' "
        "anywhere inside or outside the panels.\n\n"
        f"{ref_section}"
        "WHITEBOARD + SELECTIVE-COLOR ART STYLE (CRITICAL):\n"
        "- Pure #FFFFFF dry-erase whiteboard background — zero gray washes, zero parchment tint.\n"
        "- Crisp, bold black dry-erase marker outlines with flat, minimalist hand-drawn strokes.\n"
        f"- SELECTIVE COLOR RULE: Keep the drawing primarily black ink on pure white, applying "
        f"1-2 vibrant flat selective-color focal accents per panel ({color_phrase}) to draw the "
        "viewer's eye to the key subject or action.\n"
        "- STRICT NEGATIVE RULES: ZERO human hands, ZERO human arms, ZERO markers, ZERO pens, "
        "ZERO pencils or drawing tools. ZERO cross-hatching, ZERO gradients, ZERO heavy shading, "
        "ZERO muddy watercolor fills, and ZERO photorealistic textures.\n"
        f"{extra_style}\n"
        "COMPOSITION & NEGATIVE SPACE:\n"
        "- Maintain generous pure-white negative space and clear silhouette separation around "
        "every character and focal object so scenes read cleanly and animate smoothly.\n"
        f"{text_policy_line}\n\n"
        f"THE {panel_count} SEQUENTIAL PANELS:\n"
        + "\n".join(panel_lines)
    )


DEFAULT_REFERENCE_MAX_DIM = 1024


def _load_and_normalize_reference_png_bytes(
    image_path: str,
    max_dim: int = DEFAULT_REFERENCE_MAX_DIM,
) -> Optional[bytes]:
    """Opens any reference image via Pillow and emits clean RGB PNG bytes on #FFFFFF.

    Handles ``.webp``, ``RGBA``, ``LA``, palette (``P``), ``CMYK``, grayscale,
    EXIF-rotated, and oversized images safely. Corrupt, empty, or unreadable
    files are logged and skipped (returning ``None``) so Nano Banana never crashes.
    """
    if not image_path or not os.path.isfile(image_path):
        logger.warning(
            "[GridPanelTool] Reference image not found; skipping: '%s'", image_path
        )
        return None

    eff_max_dim = max(16, int(max_dim))
    try:
        with Image.open(image_path) as raw_img:
            img = ImageOps.exif_transpose(raw_img)
            img.load()

            if img.mode == "P":
                img = img.convert("RGBA" if "transparency" in img.info else "RGB")

            has_alpha = img.mode in ("RGBA", "LA", "PA") or (
                img.mode == "RGB" and "transparency" in img.info
            )
            if has_alpha:
                rgba = img.convert("RGBA")
                white_bg = Image.new("RGB", rgba.size, (255, 255, 255))
                white_bg.paste(rgba, mask=rgba.split()[3])
                rgb_img = white_bg
            elif img.mode != "RGB":
                rgb_img = img.convert("RGB")
            else:
                rgb_img = img.copy()

            width, height = rgb_img.size
            if width <= 0 or height <= 0:
                logger.warning(
                    "[GridPanelTool] Reference image has empty dimensions (%dx%d): '%s'",
                    width,
                    height,
                    image_path,
                )
                return None

            longest_edge = max(width, height)
            if longest_edge > eff_max_dim:
                scale = eff_max_dim / float(longest_edge)
                new_w = max(1, int(round(width * scale)))
                new_h = max(1, int(round(height * scale)))
                rgb_img = rgb_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

            buf = io.BytesIO()
            rgb_img.save(buf, format="PNG")
            return buf.getvalue()
    except (OSError, ValueError, SyntaxError, UnidentifiedImageError, MemoryError) as exc:
        logger.warning(
            "[GridPanelTool] Skipping unreadable/corrupt reference image '%s': %s",
            image_path,
            exc,
        )
        return None


def _prepare_reference_image_part(
    path: str,
    max_dim: int = DEFAULT_REFERENCE_MAX_DIM,
) -> Optional[types.Part]:
    """Converts any valid reference image into a clean RGB ``image/png`` GenAI ``Part``."""
    png_bytes = _load_and_normalize_reference_png_bytes(path, max_dim=max_dim)
    if not png_bytes:
        return None
    return types.Part.from_bytes(data=png_bytes, mime_type="image/png")


def normalize_reference_image_to_png(
    image_path: str,
    output_dir: Optional[str] = None,
    max_dim: int = DEFAULT_REFERENCE_MAX_DIM,
    run_context: Optional[RunContext] = None,
) -> Optional[str]:
    """Normalizes any WebP/RGBA/LA/P/CMYK reference image into a clean RGB PNG file.

    Transparency is composited onto pure ``#FFFFFF``, dimensions are capped
    proportionally to ``<= max_dim``, and corrupt/unreadable files return ``None``
    cleanly without raising.
    """
    png_bytes = _load_and_normalize_reference_png_bytes(image_path, max_dim=max_dim)
    if not png_bytes:
        return None
    target_dir = _resolve_slice_output_dir(output_dir=output_dir, run_context=run_context)
    out_path = os.path.abspath(
        os.path.join(target_dir, f"ref_norm_{uuid.uuid4().hex[:8]}.png")
    )
    with open(out_path, "wb") as handle:
        handle.write(png_bytes)
    return out_path


def _normalize_reference_paths_for_grid(
    reference_image_paths: Optional[Sequence[str]],
    output_dir: Optional[str],
    run_context: Optional[RunContext],
    max_dim: int = DEFAULT_REFERENCE_MAX_DIM,
) -> List[str]:
    """Normalizes grid reference paths via ``_prepare_reference_image_part`` to clean RGB PNGs."""
    if not reference_image_paths:
        return []
    target_dir = _resolve_slice_output_dir(output_dir=output_dir, run_context=run_context)
    normalized_paths: List[str] = []
    for ref_path in reference_image_paths:
        if not ref_path:
            continue
        part = _prepare_reference_image_part(ref_path, max_dim=max_dim)
        if part is None:
            continue
        inline_data = getattr(part, "inline_data", None)
        png_bytes = getattr(inline_data, "data", None) if inline_data is not None else None
        if not png_bytes:
            continue
        out_path = os.path.abspath(
            os.path.join(target_dir, f"ref_norm_{uuid.uuid4().hex[:8]}.png")
        )
        with open(out_path, "wb") as handle:
            handle.write(bytes(png_bytes))
        normalized_paths.append(out_path)
    return normalized_paths


def generate_storyboard_grid(
    scene_plan: Any,
    reference_image_paths: Optional[Sequence[str]] = None,
    layout: Optional[str] = None,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    selective_colors: Optional[Sequence[str]] = None,
    color_bible: Optional[Dict[str, str]] = None,
    style_override: Optional[str] = None,
    output_dir: Optional[str] = None,
    image_size: Optional[str] = None,
    client: Any = None,
    config: Optional[StoryboardConfig] = None,
    run_context: Optional[RunContext] = None,
    scene_id: Optional[str] = None,
) -> Optional[str]:
    """Generates a 2x2 (4-panel), 3x3 (9-panel), or 3x2 (6-panel) whiteboard storyboard grid."""
    eff_rows, eff_cols = resolve_grid_layout(
        layout=layout, rows=rows, cols=cols, config=config
    )
    normalized_refs = _normalize_reference_paths_for_grid(
        reference_image_paths=reference_image_paths,
        output_dir=output_dir,
        run_context=run_context,
    )
    effective_refs: Optional[List[str]] = normalized_refs if normalized_refs else None

    grid_prompt = build_grid_prompt(
        scene_plan=scene_plan,
        reference_image_paths=effective_refs,
        rows=eff_rows,
        cols=eff_cols,
        selective_colors=selective_colors,
        color_bible=color_bible,
        style_override=style_override,
        config=config,
    )
    scene_num = (
        scene_plan.get("scene_number") or scene_plan.get("part_number")
        if isinstance(scene_plan, Mapping)
        else (
            getattr(scene_plan, "scene_number", None)
            or getattr(scene_plan, "part_number", None)
        )
    )
    eff_scene_id = scene_id or (f"scene_{scene_num}" if scene_num is not None else None)
    prefix = f"grid_{eff_cols}x{eff_rows}"
    if scene_num is not None:
        prefix = f"scene_{scene_num}_{prefix}"

    logger.info(
        "[GridPanelTool] Generating %dx%d storyboard grid (scene=%s, normalized_refs=%d)...",
        eff_cols,
        eff_rows,
        eff_scene_id or "custom",
        len(normalized_refs),
    )
    result = generate_image(
        prompt=grid_prompt,
        reference_image_paths=effective_refs,
        image_size=image_size,
        output_dir=output_dir,
        filename_prefix=prefix,
        enforce_whiteboard_guard=False,  # Grid prompt already embeds strict whiteboard rules
        client=client,
        config=config,
        run_context=run_context,
        scene_id=eff_scene_id,
        agent_name="grid_panel_tool",
    )
    return result.image_path


def generate_storyboard_grid_2x2(
    scene_plan: Any,
    reference_image_paths: Optional[List[str]] = None,
    color_bible: Optional[Dict[str, str]] = None,
    output_dir: Optional[str] = None,
    client: Any = None,
    config: Optional[StoryboardConfig] = None,
    run_context: Optional[RunContext] = None,
) -> Optional[str]:
    """Generates a full-bleed 2x2 (4 native 16:9 panel) storyboard grid."""
    return generate_storyboard_grid(
        scene_plan=scene_plan,
        reference_image_paths=reference_image_paths,
        layout="2x2",
        color_bible=color_bible,
        output_dir=output_dir,
        client=client,
        config=config,
        run_context=run_context,
    )


def generate_storyboard_grid_3x2(
    scene_plan: Any,
    reference_image_paths: Optional[List[str]] = None,
    color_bible: Optional[Dict[str, str]] = None,
    output_dir: Optional[str] = None,
    client: Any = None,
    config: Optional[StoryboardConfig] = None,
    run_context: Optional[RunContext] = None,
) -> Optional[str]:
    """Backward-compatible 3x2 (6-panel) storyboard grid generator."""
    return generate_storyboard_grid(
        scene_plan=scene_plan,
        reference_image_paths=reference_image_paths,
        layout="3x2",
        color_bible=color_bible,
        output_dir=output_dir,
        client=client,
        config=config,
        run_context=run_context,
    )


# ---------------------------------------------------------------------------
# Border-Stripped Computer Vision Grid Slicer (ZERO Top-Left Corner Eraser!)
# ---------------------------------------------------------------------------


def _find_gutters_1d(ink_profile: np.ndarray, expected_splits: int) -> List[int]:
    """Finds clean whitespace gutter centers along a 1D ink density profile."""
    length = len(ink_profile)
    splits: List[int] = []
    for idx in range(1, expected_splits + 1):
        center = int(length * idx / (expected_splits + 1))
        radius = max(1, int(length * 0.08))
        low_idx = max(0, center - radius)
        high_idx = min(length, center + radius)
        window = ink_profile[low_idx:high_idx]
        if len(window) == 0:
            splits.append(center)
        else:
            splits.append(low_idx + int(np.argmin(window)))
    return splits


def _strip_residual_frame_border(crop: np.ndarray) -> np.ndarray:
    """Safely trims residual thin black frame border rows/cols (<=3% per edge)."""
    height, width = crop.shape[:2]
    if height < 24 or width < 24:
        return crop

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    dark = gray < 200
    top, bottom, left, right = 0, height, 0, width

    max_y = max(2, int(height * 0.03))
    max_x = max(2, int(width * 0.03))

    while top < max_y and float(np.mean(dark[top, :])) > 0.50:
        top += 1
    while bottom > height - max_y and float(np.mean(dark[bottom - 1, :])) > 0.50:
        bottom -= 1
    while left < max_x and float(np.mean(dark[:, left])) > 0.50:
        left += 1
    while right > width - max_x and float(np.mean(dark[:, right - 1])) > 0.50:
        right -= 1

    if bottom - top < 12 or right - left < 12:
        return crop
    return crop[top:bottom, left:right]


def _detect_panel_bounding_boxes(
    img: np.ndarray,
    rows: int = 2,
    cols: int = 3,
) -> Optional[List[Tuple[int, int, int, int]]]:
    """Detects exact ``rows * cols`` rectangular panel frames via external contours.

    Uses ``cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)`` + ``RETR_EXTERNAL``
    and returns boxes ordered row-major (left-to-right, top-to-bottom).
    """
    height, width = img.shape[:2]
    total_area = float(width * height)
    expected_count = rows * cols
    if total_area <= 0 or expected_count <= 0:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = (0.35 / expected_count) * total_area
    max_area = (1.55 / expected_count) * total_area

    candidates: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        rect_x, rect_y, rect_w, rect_h = cv2.boundingRect(cnt)
        area = float(rect_w * rect_h)
        if min_area < area < max_area:
            candidates.append((rect_x, rect_y, rect_w, rect_h))

    if len(candidates) > expected_count:
        # Keep the largest expected_count candidates if stray border noise appeared
        candidates.sort(key=lambda box: box[2] * box[3], reverse=True)
        candidates = candidates[:expected_count]

    if len(candidates) != expected_count:
        return None

    # Sort all boxes by vertical center, then partition into ``rows`` horizontal bands
    candidates.sort(key=lambda box: box[1] + box[3] / 2.0)
    ordered: List[Tuple[int, int, int, int]] = []
    for row_idx in range(rows):
        band = candidates[row_idx * cols : (row_idx + 1) * cols]
        if len(band) != cols:
            return None
        band.sort(key=lambda box: box[0])
        ordered.extend(band)

    # Sanity verify monotonic row Y-centers across bands
    for row_idx in range(rows - 1):
        upper_max_y = max(b[1] + b[3] / 2.0 for b in ordered[row_idx * cols : (row_idx + 1) * cols])
        lower_min_y = min(
            b[1] + b[3] / 2.0 for b in ordered[(row_idx + 1) * cols : (row_idx + 2) * cols]
        )
        if upper_max_y >= lower_min_y:
            return None

    return ordered


def _resolve_slice_output_dir(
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


def lift_near_white_paper_floor(
    img: np.ndarray,
    ramp_start: int = 215,
    white_floor: int = 235,
) -> np.ndarray:
    """Smoothly lifts near-white paper backgrounds (>= ``white_floor``) to pure #FFFFFF.

    Uses the minimum BGR channel per pixel so saturated selective colors (e.g., gold
    #D4A017, crimson #C62828, indigo) and all black ink strokes remain completely
    untouched, while off-white paper tints like #F6F6F2 blend smoothly to (255, 255, 255)
    across ``[ramp_start, white_floor]`` with zero pillarbox seam against #FFFFFF padding.
    """
    if img.size == 0:
        return img
    low = float(max(0, min(254, ramp_start)))
    high = float(max(low + 1.0, min(255, white_floor)))

    img_f = img.astype(np.float32)
    min_channel = np.min(img_f, axis=2) if img_f.ndim == 3 else img_f
    alpha = np.clip((min_channel - low) / (high - low), 0.0, 1.0)
    if img_f.ndim == 3:
        alpha = alpha[:, :, np.newaxis]

    lifted = img_f + alpha * (255.0 - img_f)
    return np.clip(np.rint(lifted), 0.0, 255.0).astype(np.uint8)


def slice_grid_into_panels(
    grid_image_path: str,
    output_dir: Optional[str] = None,
    target_width: Optional[int] = None,
    target_height: Optional[int] = None,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    layout: Optional[str] = None,
    full_bleed: Optional[bool] = None,
    config: Optional[StoryboardConfig] = None,
    run_context: Optional[RunContext] = None,
) -> List[str]:
    """Slices a 2x2, 3x3, or 3x2 storyboard grid into borderless 16:9 panels on pure #FFFFFF.

    - For native 16:9 layouts (``2x2`` = 4 panels, ``3x3`` = 9 panels), defaults to
      ``full_bleed=True``: scales edge-to-edge (scale-to-cover + exact center crop)
      directly onto 100% full-bleed ``1280x720`` landscape with ZERO side margins!
    - For ``3x2`` (6 panels), preserves full vertical framing onto pure ``#FFFFFF``
      with ``lift_near_white_paper_floor`` eliminating any pillarbox seam.
    - Uses ``cv2.threshold(gray, 200)`` + ``RETR_EXTERNAL`` panel box detection with
      >=1.5% / >=8px inward cropping (gutter fallback when unframed), Lanczos4 +
      gentle unsharp mask, and NEVER erases top-left panel artwork.
    """
    if not grid_image_path or not os.path.isfile(grid_image_path):
        logger.error("[GridPanelTool] Grid image not found at '%s'.", grid_image_path)
        return []

    ctx = run_context or get_current_run_context()
    cfg = config or (ctx.config if ctx is not None else get_current_config())
    eff_rows, eff_cols = resolve_grid_layout(
        layout=layout, rows=rows, cols=cols, config=cfg
    )
    eff_full_bleed = (eff_rows == eff_cols) if full_bleed is None else bool(full_bleed)
    eff_width = int(target_width if target_width is not None else cfg.execution.output_width)
    eff_height = int(target_height if target_height is not None else cfg.execution.output_height)
    out_dir = _resolve_slice_output_dir(output_dir=output_dir, run_context=ctx)

    img = cv2.imread(grid_image_path)
    if img is None:
        logger.error("[GridPanelTool] OpenCV could not read image '%s'.", grid_image_path)
        return []

    img_h, img_w = img.shape[:2]
    detected_boxes = _detect_panel_bounding_boxes(img, rows=eff_rows, cols=eff_cols)
    crops: List[np.ndarray] = []

    if detected_boxes:
        logger.info(
            "[GridPanelTool] Adaptive CV detected exact %d panel frames (%dx%d).",
            len(detected_boxes),
            eff_cols,
            eff_rows,
        )
        for box_x, box_y, box_w, box_h in detected_boxes:
            # Crop >=1.5% and >=8px inward inside the black frame to yield borderless panels
            pad_x = max(8, int(round(box_w * 0.015)))
            pad_y = max(8, int(round(box_h * 0.015)))
            pad_x = min(pad_x, max(1, (box_w - 12) // 2))
            pad_y = min(pad_y, max(1, (box_h - 12) // 2))
            raw_crop = img[
                box_y + pad_y : box_y + box_h - pad_y,
                box_x + pad_x : box_x + box_w - pad_x,
            ]
            crops.append(_strip_residual_frame_border(raw_crop))
    else:
        logger.info(
            "[GridPanelTool] Geometric gutter fallback slicing (%dx%d).",
            eff_cols,
            eff_rows,
        )
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ink = (gray < 220).astype(np.float32)
        col_splits = _find_gutters_1d(ink.mean(axis=0), expected_splits=eff_cols - 1)
        row_splits = _find_gutters_1d(ink.mean(axis=1), expected_splits=eff_rows - 1)
        x_edges = [0] + col_splits + [img_w]
        y_edges = [0] + row_splits + [img_h]

        for row_idx in range(eff_rows):
            for col_idx in range(eff_cols):
                row_y0, row_y1 = y_edges[row_idx], y_edges[row_idx + 1]
                col_x0, col_x1 = x_edges[col_idx], x_edges[col_idx + 1]
                cell_w, cell_h = col_x1 - col_x0, row_y1 - row_y0
                inset_x = min(max(8, int(round(cell_w * 0.015))), max(1, (cell_w - 12) // 2))
                inset_y = min(max(8, int(round(cell_h * 0.015))), max(1, (cell_h - 12) // 2))
                raw_crop = img[
                    row_y0 + inset_y : row_y1 - inset_y,
                    col_x0 + inset_x : col_x1 - inset_x,
                ]
                crops.append(_strip_residual_frame_border(raw_crop))

    panel_paths: List[str] = []
    slice_token = uuid.uuid4().hex[:8]

    for panel_idx, crop in enumerate(crops, start=1):
        crop_h, crop_w = crop.shape[:2]
        if crop_h <= 10 or crop_w <= 10:
            logger.warning(
                "[GridPanelTool] Skipping panel %d: crop too small (%dx%d).",
                panel_idx,
                crop_w,
                crop_h,
            )
            continue

        if eff_full_bleed:
            # 100% full-bleed 16:9 widescreen fill (no artificial 95% shrink border!)
            scale = max(eff_width / float(crop_w), eff_height / float(crop_h))
            scaled_w = max(eff_width, int(round(crop_w * scale)))
            scaled_h = max(eff_height, int(round(crop_h * scale)))
            resized_full = cv2.resize(
                crop, (scaled_w, scaled_h), interpolation=cv2.INTER_LANCZOS4
            )
            crop_x0 = (scaled_w - eff_width) // 2
            crop_y0 = (scaled_h - eff_height) // 2
            framed = resized_full[
                crop_y0 : crop_y0 + eff_height, crop_x0 : crop_x0 + eff_width
            ]
            blurred = cv2.GaussianBlur(framed, (0, 0), sigmaX=1.2)
            sharpened = cv2.addWeighted(framed, 1.22, blurred, -0.22, 0)
            canvas = lift_near_white_paper_floor(sharpened)
        else:
            # Aspect-preserving fit onto pure #FFFFFF 16:9 canvas (e.g. 3x2 cells)
            scale = min(eff_width / float(crop_w), eff_height / float(crop_h))
            new_w = max(1, min(eff_width, int(round(crop_w * scale))))
            new_h = max(1, min(eff_height, int(round(crop_h * scale))))

            resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
            blurred = cv2.GaussianBlur(resized, (0, 0), sigmaX=1.2)
            sharpened = cv2.addWeighted(resized, 1.22, blurred, -0.22, 0)
            clean_panel = lift_near_white_paper_floor(sharpened)

            canvas = np.full((eff_height, eff_width, 3), 255, dtype=np.uint8)
            x_offset = (eff_width - new_w) // 2
            y_offset = (eff_height - new_h) // 2
            canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = clean_panel

        panel_filename = f"panel_{slice_token}_{panel_idx}.png"
        panel_path = os.path.abspath(os.path.join(out_dir, panel_filename))
        cv2.imwrite(panel_path, canvas)
        panel_paths.append(panel_path)

    return panel_paths


def slice_2x2_grid_into_panels(
    grid_image_path: str,
    output_dir: Optional[str] = None,
    target_width: Optional[int] = None,
    target_height: Optional[int] = None,
    config: Optional[StoryboardConfig] = None,
    run_context: Optional[RunContext] = None,
) -> List[str]:
    """Slices a 2x2 grid into 4 full-bleed 16:9 widescreen landscape panels."""
    return slice_grid_into_panels(
        grid_image_path=grid_image_path,
        output_dir=output_dir,
        target_width=target_width,
        target_height=target_height,
        rows=2,
        cols=2,
        full_bleed=True,
        config=config,
        run_context=run_context,
    )


def slice_3x2_grid_into_panels(
    grid_image_path: str,
    output_dir: Optional[str] = None,
    target_width: Optional[int] = None,
    target_height: Optional[int] = None,
    config: Optional[StoryboardConfig] = None,
    run_context: Optional[RunContext] = None,
) -> List[str]:
    """Backward-compatible wrapper slicing a 3x2 grid into 6 borderless 16:9 panels."""
    return slice_grid_into_panels(
        grid_image_path=grid_image_path,
        output_dir=output_dir,
        target_width=target_width,
        target_height=target_height,
        rows=2,
        cols=3,
        config=config,
        run_context=run_context,
    )


# ---------------------------------------------------------------------------
# Vision Grid QA Helper (gemini-4-helium, thinking_level="medium")
# ---------------------------------------------------------------------------


def _strip_json_fences(raw_text: str) -> str:
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _detect_image_mime(path: str) -> str:
    low = path.lower()
    if low.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if low.endswith(".webp"):
        return "image/webp"
    return "image/png"


def evaluate_grid_quality(
    grid_image_path: Optional[str] = None,
    panel_image_paths: Optional[Sequence[str]] = None,
    expected_panel_count: Optional[int] = None,
    expected_texts: Optional[Dict[int, str]] = None,
    panel_narrations: Optional[Sequence[str]] = None,
    target_language: str = "english",
    color_bible: Optional[Dict[str, str]] = None,
    proactive_callouts: bool = True,
    client: Any = None,
    config: Optional[StoryboardConfig] = None,
    run_context: Optional[RunContext] = None,
    scene_id: Optional[str] = None,
    agent_name: str = "grid_vision_qa",
) -> GridQualityReport:
    """Evaluates storyboard grid / panel quality via ``gemini-4-helium`` (medium).

    Checks:
    1. Exact panel count matches expected count (4 for 2x2, 6 for 3x2, 9 for 3x3).
    2. Absence of forbidden human hands, arms, markers/pens, panel numbers, or
       frame-bleed artifacts.
    3. Missing/mangled in-image text AND (when ``proactive_callouts=True``)
       proactively suggests 0-1 crisp, tasteful keyword/date/title vector ``<svg>``
       callout in ``target_language`` placed inside open ``#FFFFFF`` whitespace
       styled with ``color_bible`` hex colors.
    """
    ctx = run_context or get_current_run_context()
    cfg = config or (ctx.config if ctx is not None else get_current_config())
    registry: ModelCapabilityRegistry = (
        ctx.model_registry if ctx is not None else get_model_registry()
    )
    ledger: Optional[RunCostLedger] = (
        ctx.ledger if ctx is not None else get_current_ledger()
    )

    eff_expected = expected_panel_count or (
        len(panel_image_paths) if panel_image_paths else cfg.image_gen.panels_per_scene
    )
    qa_model = cfg.models.vision_qa
    qa_thinking = cfg.models.vision_qa_thinking_level
    norm_bible = _normalize_color_bible(color_bible)
    eff_lang = (target_language or (ctx.target_language if ctx is not None else "english")).strip().lower() or "english"

    image_paths: List[Tuple[str, str]] = []
    if grid_image_path and os.path.isfile(grid_image_path):
        image_paths.append(("full_grid", grid_image_path))
    if panel_image_paths:
        for idx, p_path in enumerate(panel_image_paths, start=1):
            if p_path and os.path.isfile(p_path):
                image_paths.append((f"panel_{idx}", p_path))

    if not image_paths:
        return GridQualityReport(
            passed=False,
            expected_panel_count=eff_expected,
            detected_panel_count=0,
            overall_score=0,
            issues=["No readable grid or panel image supplied for Vision QA."],
            model_id=qa_model,
            error="No readable images provided.",
        )

    active_client = client if client is not None else utils.client
    if active_client is None:
        return GridQualityReport(
            passed=False,
            expected_panel_count=eff_expected,
            detected_panel_count=0,
            overall_score=0,
            issues=["GenAI client not configured for Vision QA."],
            model_id=qa_model,
            error="GEMINI_API_KEY / GenAI client not configured.",
        )

    expected_text_hint = ""
    if expected_texts:
        lines = [f"  - Panel {num}: \"{txt}\"" for num, txt in sorted(expected_texts.items())]
        expected_text_hint = "Expected panel titles/banners (if requested):\n" + "\n".join(lines) + "\n\n"

    narration_hint = ""
    if panel_narrations:
        narr_lines = [
            f"  - Panel {idx}: {str(beat).strip()}"
            for idx, beat in enumerate(panel_narrations, start=1)
            if str(beat).strip()
        ]
        if narr_lines:
            narration_hint = (
                f"Spoken narration beats (target language: {eff_lang}):\n"
                + "\n".join(narr_lines)
                + "\n\n"
            )

    bible_hint = ""
    default_accent_hex = "#C62828"
    if norm_bible:
        default_accent_hex = norm_bible["primary_hex"]
        bible_hint = (
            f"Story Color Bible: primary={norm_bible['primary_name']} ({norm_bible['primary_hex']}), "
            f"secondary={norm_bible['secondary_name']} ({norm_bible['secondary_hex']}).\n\n"
        )

    proactive_directive = ""
    eff_zero_text = bool(getattr(cfg.image_gen, "zero_text_in_image_gen", True))
    if proactive_callouts:
        proactive_directive = (
            "5. PROACTIVE VECTOR SVG CALLOUTS (0 or 1 per panel): For each panel that has generous "
            "open #FFFFFF whitespace in the UPPER SAFE ZONE (strictly y_pct <= 18%, avoiding bottom "
            "subtitles at y > 82%!), proactively propose a crisp, high-impact 2-4 word keyword/date/title "
            f"callout in '{eff_lang}' (native script, e.g. Marathi Devanagari if marathi) inside "
            f"'suggested_callout' using accent color '{default_accent_hex}'. Set 'suggested_callout' "
            "to null whenever a panel's upper zone is crowded — never clutter!\n"
        )

    raster_text_rule = (
        "4. UNWANTED RASTER TEXT CHECK (CRITICAL): Panels MUST be 100% pure visual artwork with ZERO "
        "baked/garbled raster text, letters, banners, or signs! Flag any unwanted or garbled raster "
        "text inside a panel with has_unwanted_raster_text=true and add a clear defect note in issues.\n"
        if eff_zero_text
        else (
            "4. Missing, misspelled, blurry, or mangled in-image text that should be fixed or "
            "enhanced with a clean vector SVG callout overlay (provide a clean whitespace_box_pct "
            "{x, y, w, h} in percentages 0-100 where an SVG callout fits without touching ink).\n"
        )
    )

    image_inventory = ", ".join(label for label, _ in image_paths)
    prompt = (
        "You are a strict whiteboard storyboard visual quality inspector.\n"
        f"Attached images ({len(image_paths)}): {image_inventory}.\n"
        f"Expected total panels: {eff_expected}.\n"
        f"Target language for any callout text: {eff_lang}.\n\n"
        f"{expected_text_hint}"
        f"{narration_hint}"
        f"{bible_hint}"
        "Inspect carefully for:\n"
        "1. Exact panel count.\n"
        "2. Any forbidden human hands, arms, markers, pens, or drawing tools.\n"
        "3. Any unwanted panel index numbers ('1', 'P1', 'Panel 1') or dark border bleed.\n"
        f"{raster_text_rule}"
        f"{proactive_directive}\n"
        "Return ONLY valid JSON with exact schema:\n"
        "{\n"
        '  "detected_panel_count": <int>,\n'
        '  "has_hands_or_tools": <bool>,\n'
        '  "has_panel_numbers": <bool>,\n'
        '  "has_unwanted_raster_text": <bool>,\n'
        '  "has_grid_artifacts": <bool>,\n'
        '  "overall_score": <int 1-10>,\n'
        '  "issues": [<string>, ...],\n'
        '  "panels_needing_svg_overlay": [<1-based int>, ...],\n'
        '  "panel_assessments": [\n'
        "    {\n"
        '      "panel_number": <int>,\n'
        '      "has_hands_or_tools": <bool>,\n'
        '      "has_artifacts": <bool>,\n'
        '      "has_panel_number": <bool>,\n'
        '      "has_unwanted_raster_text": <bool>,\n'
        '      "detected_text": "<string>",\n'
        '      "text_quality_score": <int 0-10>,\n'
        '      "needs_svg_overlay": <bool>,\n'
        '      "recommended_callout_text": "<string or null>",\n'
        '      "recommended_subtitle": "<string or null>",\n'
        '      "whitespace_box_pct": {"x": 5, "y": 4, "w": 48, "h": 14},\n'
        '      "suggested_callout": {\n'
        '        "text": "<2-4 word punchy keyword/date/title in target language>",\n'
        '        "subtitle": "<optional short subtitle or null>",\n'
        '        "x_pct": 5.0,\n'
        '        "y_pct": 4.0,\n'
        '        "max_width_pct": 42.0,\n'
        '        "style": "card",\n'
        f'        "color": "{default_accent_hex}",\n'
        f'        "language": "{eff_lang}"\n'
        "      },\n"
        '      "notes": "<string>"\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    contents: List[Any] = [prompt]
    for _, img_path in image_paths:
        with open(img_path, "rb") as handle:
            contents.append(
                types.Part.from_bytes(
                    data=handle.read(),
                    mime_type=_detect_image_mime(img_path),
                )
            )

    gen_config = registry.build_generate_content_config(
        model_id=qa_model,
        thinking_level=qa_thinking,
        response_mime_type="application/json",
        temperature=0.1,
    )

    try:
        response = active_client.models.generate_content(
            model=qa_model,
            contents=contents,
            config=gen_config,
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("[GridPanelTool] Vision QA call failed: %s", exc)
        return GridQualityReport(
            passed=False,
            expected_panel_count=eff_expected,
            detected_panel_count=0,
            overall_score=0,
            issues=[f"Vision QA request failed: {exc}"],
            model_id=qa_model,
            error=str(exc),
        )

    usage_meta = getattr(response, "usage_metadata", None)
    if ledger is not None and usage_meta is not None:
        ledger.record_llm_usage(
            model_id=qa_model,
            usage_metadata=usage_meta,
            agent_name=agent_name,
            scene_id=scene_id,
        )
    elif usage_meta is not None:
        tracker.record_usage_metadata(usage_meta, model_id=qa_model)

    raw_text = _strip_json_fences(getattr(response, "text", "") or "")
    try:
        parsed = json.loads(raw_text)
        if not isinstance(parsed, dict):
            raise ValueError("Vision QA response JSON is not an object.")
    except (json.JSONDecodeError, ValueError) as exc:
        return GridQualityReport(
            passed=False,
            expected_panel_count=eff_expected,
            detected_panel_count=0,
            overall_score=0,
            issues=[f"Invalid Vision QA JSON: {exc}"],
            model_id=qa_model,
            error=str(exc),
        )

    assessments: List[PanelQualityAssessment] = []
    for raw_item in parsed.get("panel_assessments") or []:
        if not isinstance(raw_item, dict):
            continue
        try:
            assessment = PanelQualityAssessment.model_validate(raw_item)
        except Exception:  # pylint: disable=broad-exception-caught
            continue
        norm_sugg = _normalize_suggested_callout(
            assessment.suggested_callout,
            default_accent_hex=default_accent_hex,
            eff_lang=eff_lang,
        )
        assessments.append(assessment.model_copy(update={"suggested_callout": norm_sugg}))

    detected_count = int(parsed.get("detected_panel_count", len(assessments) or eff_expected))
    has_hands = bool(parsed.get("has_hands_or_tools", False)) or any(
        item.has_hands_or_tools for item in assessments
    )
    has_numbers = bool(parsed.get("has_panel_numbers", False)) or any(
        item.has_panel_number for item in assessments
    )
    has_unwanted_text = bool(parsed.get("has_unwanted_raster_text", False)) or any(
        item.has_unwanted_raster_text for item in assessments
    )
    has_artifacts = bool(parsed.get("has_grid_artifacts", False)) or any(
        item.has_artifacts for item in assessments
    )
    overall_score = max(0, min(10, int(parsed.get("overall_score", 8))))
    issues = [str(item) for item in (parsed.get("issues") or []) if item]

    svg_panels_set = {
        int(num)
        for num in (parsed.get("panels_needing_svg_overlay") or [])
        if not isinstance(num, bool) and isinstance(num, (int, float)) and int(num) >= 1
    }
    for item in assessments:
        if item.needs_svg_overlay or (proactive_callouts and item.suggested_callout):
            svg_panels_set.add(item.panel_number)

    if detected_count != eff_expected:
        issues.append(
            f"Panel count mismatch: detected {detected_count}, expected {eff_expected}."
        )
    if has_hands:
        issues.append("Forbidden hands/arms/drawing tools detected in grid.")
    if eff_zero_text and has_unwanted_text:
        issues.append("Unwanted garbled/baked raster text detected inside panel artwork.")

    passed = (
        detected_count == eff_expected
        and not has_hands
        and not has_grid_blocker(has_artifacts, overall_score)
    )

    return GridQualityReport(
        passed=passed,
        expected_panel_count=eff_expected,
        detected_panel_count=detected_count,
        has_hands_or_tools=has_hands,
        has_panel_numbers=has_numbers,
        has_unwanted_raster_text=has_unwanted_text,
        has_grid_artifacts=has_artifacts,
        overall_score=overall_score,
        issues=issues,
        panels_needing_svg_overlay=sorted(svg_panels_set),
        panel_assessments=assessments,
        model_id=qa_model,
    )


def _normalize_suggested_callout(
    raw_callout: Any,
    default_accent_hex: str,
    eff_lang: str,
) -> Optional[Dict[str, Any]]:
    """Normalizes Vision QA ``suggested_callout`` and clamps strictly to upper safe zone."""
    if not isinstance(raw_callout, dict):
        return None
    if not str(raw_callout.get("text") or "").strip():
        return None
    sugg = dict(raw_callout)
    sugg.setdefault("color", default_accent_hex)
    sugg.setdefault("language", eff_lang)
    sugg.setdefault("style", "card")
    raw_y = sugg.get("y_pct")
    if raw_y is None:
        sugg["y_pct"] = 4.0
    else:
        try:
            sugg["y_pct"] = round(max(2.0, min(18.0, float(raw_y))), 2)
        except (TypeError, ValueError):
            sugg["y_pct"] = 4.0
    return sugg


def has_grid_blocker(has_grid_artifacts: bool, overall_score: int) -> bool:
    """Returns True when grid artifacts or low visual score require regeneration."""
    return bool(has_grid_artifacts and overall_score < 6) or overall_score < 5


__all__ = [
    "DEFAULT_REFERENCE_MAX_DIM",
    "DEFAULT_SELECTIVE_COLORS",
    "GridQualityReport",
    "LAYOUT_PRESETS",
    "PanelQualityAssessment",
    "build_grid_prompt",
    "evaluate_grid_quality",
    "generate_storyboard_grid",
    "generate_storyboard_grid_2x2",
    "generate_storyboard_grid_3x2",
    "lift_near_white_paper_floor",
    "normalize_reference_image_to_png",
    "resolve_grid_layout",
    "slice_2x2_grid_into_panels",
    "slice_3x2_grid_into_panels",
    "slice_grid_into_panels",
]
