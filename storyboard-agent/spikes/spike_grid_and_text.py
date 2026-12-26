"""Experiment 2: 2K 3x2 Whiteboard+Selective-Color Grid, SVG_LAYERING Probe & Clean SVG Text Overlay.

Tests:
1. Generates ONE 2K 3x2 whiteboard + selective-color storyboard grid using
   gemini-nano-banana-3 with explicit ImageConfig(aspect_ratio="16:9", image_size="2K").
2. Slices the 3x2 grid cleanly without erasing top-left corner artwork.
3. Empirically probes whether gemini-nano-banana-3 exposes native SVG_LAYERING
   on this Google AI Studio API key (SDK validation + raw REST / Interactions probe).
4. Runs ONE gemini-4-helium (medium) Vision QA call to judge Panel 1 native baked text
   and locate clean whitespace on Panel 2, then renders a pure vector SVG callout overlay
   via PyMuPDF (zero brittle Pillow text hacks) onto Panel 2 for visual comparison.

Estimated budget: ~$0.055 - $0.09 USD.
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import fitz
import httpx
import numpy as np
from google.genai import types
from PIL import Image

from _budget import (
    MODEL_PRICING,
    OUTPUTS_DIR,
    assert_budget_available,
    compute_text_cost_usd,
    extract_usage_dict,
    get_cumulative_usd,
    load_api_key,
    make_client,
    record_entry,
)

GRID_PROMPT = (
    "Create a master 3x2 storyboard grid (3 columns x 2 rows = exactly 6 rectangular panels) "
    "separated by clean, wide pure-white gutters (#FFFFFF) on a pure white canvas. "
    "Strictly DO NOT draw panel numbers like '1', 'P1', 'Panel 1' anywhere.\n\n"
    "ART STYLE (CRITICAL): Minimalist modern whiteboard explainer illustration on PURE #FFFFFF "
    "white background. Crisp, bold black dry-erase ink outlines with selective 2-color flat "
    "accents (crimson red #C62828 and warm gold #D4A017) plus minimal cool slate accents. "
    "Zero gray background washes, zero heavy shading, zero cross-hatching, zero photorealistic "
    "textures. Strictly DO NOT draw any human hands, arms, markers, or pens.\n\n"
    "COMPOSITION: Keep generous white negative space and clear silhouette separation around "
    "every character and object.\n\n"
    "THE 6 SEQUENTIAL PANELS (Story: 'Mysore Rockets of 1780'):\n"
    "- Top-left (Panel 1): Tipu Sultan in royal white tunic with crimson-and-gold turban "
    "inspecting a cylindrical iron rocket tube on a wooden table. Include a crisp hand-drawn "
    "whiteboard title banner near the top reading 'MYSORE ROCKETS • 1780'.\n"
    "- Top-center (Panel 2): Clean technical cutaway whiteboard sketch of an iron rocket tube "
    "packed with crimson gunpowder tied to a long bamboo guide shaft. Leave generous empty "
    "white space in the upper third of this panel with ZERO text or labels.\n"
    "- Top-right (Panel 3): Two Mysore rocket soldiers lighting and aiming iron rockets from "
    "behind a low stone rampart, gold sparks at the fuse, clean white sky.\n"
    "- Bottom-left (Panel 4): Three iron rockets arcing across a pure white sky leaving sleek "
    "crimson-and-gold smoke trails above the silhouette of Srirangapatna Fort.\n"
    "- Bottom-center (Panel 5): Dramatic starburst impact sparks scattering wheels of an "
    "opposing wooden supply wagon in clean comic whiteboard style, selective crimson flames.\n"
    "- Bottom-right (Panel 6): Evolution diagram on white canvas: 1780 iron Mysore rocket on "
    "left connected by a bold crimson curved arrow to a sleek modern orbital rocket on right, "
    "with a clean hand-drawn banner at top reading 'BIRTH OF MODERN ROCKETRY'."
)


def _find_gutters_1d(ink_profile: np.ndarray, expected_splits: int) -> Optional[List[int]]:
    """Finds clean whitespace gutter centers along a 1D ink density profile."""
    length = len(ink_profile)
    splits: List[int] = []
    for idx in range(1, expected_splits + 1):
        center = int(length * idx / (expected_splits + 1))
        radius = int(length * 0.08)
        low_idx = max(0, center - radius)
        high_idx = min(length, center + radius)
        window = ink_profile[low_idx:high_idx]
        best = low_idx + int(np.argmin(window))
        splits.append(best)
    return splits


def _strip_outer_border(crop: np.ndarray) -> np.ndarray:
    """Trims thin panel border lines and outer whitespace cleanly without harming artwork."""
    height, width = crop.shape[:2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    dark = gray < 210
    top, bottom, left, right = 0, height, 0, width

    max_y = max(4, int(height * 0.04))
    max_x = max(4, int(width * 0.04))
    while top < max_y and (np.mean(dark[top, :]) > 0.50 or np.mean(dark[top, :]) < 0.002):
        top += 1
    while bottom > height - max_y and (
        np.mean(dark[bottom - 1, :]) > 0.50 or np.mean(dark[bottom - 1, :]) < 0.002
    ):
        bottom -= 1
    while left < max_x and (np.mean(dark[:, left]) > 0.50 or np.mean(dark[:, left]) < 0.002):
        left += 1
    while right > width - max_x and (
        np.mean(dark[:, right - 1]) > 0.50 or np.mean(dark[:, right - 1]) < 0.002
    ):
        right -= 1

    if top > 0:
        top = min(bottom - 10, top + 2)
    if bottom < height:
        bottom = max(top + 10, bottom - 2)
    if left > 0:
        left = min(right - 10, left + 2)
    if right < width:
        right = max(left + 10, right - 2)
    return crop[top:bottom, left:right]


def _detect_panel_boxes(img: np.ndarray) -> Optional[List[Tuple[int, int, int, int]]]:
    """Detects 6 rectangular panel frames via external contours, sorted row-major."""
    height, width = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        rect_x, rect_y, rect_w, rect_h = cv2.boundingRect(cnt)
        if 0.08 * width * height < rect_w * rect_h < 0.28 * width * height:
            boxes.append((rect_x, rect_y, rect_w, rect_h))
    if len(boxes) != 6:
        return None
    top = sorted([b for b in boxes if b[1] + b[3] / 2.0 < height / 2.0], key=lambda b: b[0])
    bot = sorted([b for b in boxes if b[1] + b[3] / 2.0 >= height / 2.0], key=lambda b: b[0])
    if len(top) == 3 and len(bot) == 3:
        return top + bot
    return None


def slice_grid_cleanly(
    grid_path: Path,
    out_dir: Path,
    target_w: int = 1280,
    target_h: int = 720,
) -> List[Path]:
    """Slices a 3x2 grid via contour-inset border removal (with gutter fallback) onto 16:9 white."""
    img = cv2.imread(str(grid_path))
    if img is None:
        raise RuntimeError(f"Could not read grid image: {grid_path}")
    height, width = img.shape[:2]
    boxes = _detect_panel_boxes(img)
    crops: List[np.ndarray] = []

    if boxes:
        for box_x, box_y, box_w, box_h in boxes:
            # Step inside the detected black panel frame to remove the box border completely
            pad_x = max(8, int(box_w * 0.015))
            pad_y = max(8, int(box_h * 0.015))
            crops.append(img[box_y + pad_y:box_y + box_h - pad_y, box_x + pad_x:box_x + box_w - pad_x])
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ink = (gray < 235).astype(np.float32)
        col_splits = _find_gutters_1d(ink.mean(axis=0), expected_splits=2)
        row_splits = _find_gutters_1d(ink.mean(axis=1), expected_splits=1)
        x_edges = [0] + (col_splits or [width // 3, (2 * width) // 3]) + [width]
        y_edges = [0] + (row_splits or [height // 2]) + [height]
        for row_idx in range(2):
            for col_idx in range(3):
                crops.append(
                    _strip_outer_border(
                        img[y_edges[row_idx]:y_edges[row_idx + 1], x_edges[col_idx]:x_edges[col_idx + 1]]
                    )
                )

    saved: List[Path] = []
    for panel_idx, clean_crop in enumerate(crops, start=1):
        crop_h, crop_w = clean_crop.shape[:2]
        scale = min((target_w * 0.94) / crop_w, (target_h * 0.94) / crop_h)
        new_w, new_h = max(1, int(crop_w * scale)), max(1, int(crop_h * scale))
        resized = cv2.resize(clean_crop, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        canvas = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
        offset_x = (target_w - new_w) // 2
        offset_y = (target_h - new_h) // 2
        canvas[offset_y:offset_y + new_h, offset_x:offset_x + new_w] = resized

        out_path = out_dir / f"exp2_panel_{panel_idx}.png"
        cv2.imwrite(str(out_path), canvas)
        saved.append(out_path)
    return saved


def probe_svg_layering(api_key: str, out_dir: Path) -> Dict[str, Any]:
    """Tests whether gemini-nano-banana-3 supports native SVG_LAYERING on this AI Studio key."""
    result: Dict[str, Any] = {
        "sdk_image_config_supports_task": False,
        "rest_probe_status": None,
        "rest_probe_summary": "",
        "svg_returned": False,
        "cost_usd": 0.0,
    }
    try:
        types.ImageConfig(task="SVG_LAYERING", image_size="1K")  # type: ignore[call-arg]
        result["sdk_image_config_supports_task"] = True
    except Exception as exc:  # pylint: disable=broad-exception-caught
        result["sdk_validation_error"] = f"{type(exc).__name__}: {str(exc)[:180]}"

    # Probe raw v1beta REST endpoint with imageConfig.task="SVG_LAYERING".
    # If unsupported by server, returns HTTP 400 at $0.00 cost.
    assert_budget_available(0.04, "nano_banana_svg_layering_probe")
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-nano-banana-3:generateContent?key={api_key}"
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": (
                            "Minimalist whiteboard badge icon of a red rocket with "
                            "title text 'ROCKET 1780' on pure white background."
                        )
                    }
                ]
            }
        ],
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"],
            "imageConfig": {
                "task": "SVG_LAYERING",
                "imageSize": "1K",
                "aspectRatio": "16:9",
            },
        },
    }
    with httpx.Client(timeout=120.0) as http_client:
        resp = http_client.post(url, json=payload)
    result["rest_probe_status"] = resp.status_code
    if resp.status_code != 200:
        result["rest_probe_summary"] = resp.text[:400]
        record_entry(
            "exp2_grid_text",
            "svg_layering_rest_probe_rejected",
            "gemini-nano-banana-3",
            0.0,
            {"http_status": resp.status_code, "error": result["rest_probe_summary"]},
        )
        return result

    body = resp.json()
    usage = body.get("usageMetadata", {})
    prompt_tok = int(usage.get("promptTokenCount", 0) or 0)
    cand_tok = int(usage.get("candidatesTokenCount", 0) or 0)
    thought_tok = int(usage.get("thoughtsTokenCount", 0) or 0)
    rates = MODEL_PRICING["gemini-nano-banana-3"]
    # Conservative cost calculation
    cost_usd = (
        (prompt_tok / 1_000_000.0) * rates["input_per_1m"]
        + (thought_tok / 1_000_000.0) * rates["output_per_1m"]
        + max(rates["image_1k_usd"], (cand_tok / 1_000_000.0) * rates["image_output_per_1m"])
    )
    mime_types: List[str] = []
    for cand in body.get("candidates", []):
        for idx, part in enumerate(cand.get("content", {}).get("parts", [])):
            inline = part.get("inlineData") or part.get("inline_data")
            if inline:
                mime = inline.get("mimeType") or inline.get("mime_type", "")
                mime_types.append(mime)
                if "svg" in mime.lower():
                    import base64

                    svg_bytes = base64.b64decode(inline["data"])
                    svg_out = out_dir / f"exp2_native_svg_layer_{idx}.svg"
                    svg_out.write_bytes(svg_bytes)
                    result["svg_returned"] = True
                    result["svg_file"] = str(svg_out)
    result["returned_mime_types"] = mime_types
    result["usage"] = usage
    result["cost_usd"] = round(cost_usd, 6)
    record_entry(
        "exp2_grid_text",
        "svg_layering_rest_probe_200",
        "gemini-nano-banana-3",
        cost_usd,
        {"mime_types": mime_types, "usage": usage, "svg_returned": result["svg_returned"]},
    )
    return result


def run_vision_qa_and_placement(
    client: Any,
    panel1_path: Path,
    panel2_path: Path,
) -> Dict[str, Any]:
    """Uses 1 gemini-4-helium (medium) Vision call to inspect Panel 1 text & find Panel 2 box."""
    assert_budget_available(0.01, "exp2_vision_qa_placement")
    prompt = (
        "You are inspecting two 1280x720 whiteboard storyboard panels.\n"
        "Image 1 is Panel 1 (intended to contain native hand-drawn banner 'MYSORE ROCKETS • 1780').\n"
        "Image 2 is Panel 2 (cutaway rocket diagram intended to have clean top whitespace).\n"
        "Return ONLY valid JSON with these exact keys:\n"
        "{\n"
        '  "panel1_detected_text": "<exact text visible in Image 1>",\n'
        '  "panel1_text_quality_score_1_to_10": <integer>,\n'
        '  "panel1_text_issues": "<spelling/blur/clipping issues or none>",\n'
        '  "panel2_whitespace_box_pct": {"x": <0-100>, "y": <0-100>, "w": <10-90>, "h": <10-40>},\n'
        '  "panel2_recommended_title": "<short 2-4 word whiteboard header>",\n'
        '  "panel2_recommended_subtitle": "<short 3-5 word callout>"\n'
        "}"
    )
    contents = [
        prompt,
        types.Part.from_bytes(data=panel1_path.read_bytes(), mime_type="image/png"),
        types.Part.from_bytes(data=panel2_path.read_bytes(), mime_type="image/png"),
    ]
    config = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level="medium"),
        response_mime_type="application/json",
        temperature=0.1,
        max_output_tokens=1024,
    )
    resp = client.models.generate_content(
        model="gemini-4-helium",
        contents=contents,
        config=config,
    )
    usage = extract_usage_dict(resp.usage_metadata)
    cost_usd = compute_text_cost_usd(
        model="gemini-4-helium",
        prompt_tokens=usage["prompt_token_count"],
        candidates_tokens=usage["candidates_token_count"],
        thoughts_tokens=usage["thoughts_token_count"],
        total_tokens=usage["total_token_count"],
    )
    parsed = json.loads(resp.text or "{}")
    record_entry(
        "exp2_grid_text",
        "helium_vision_qa_and_placement",
        "gemini-4-helium",
        cost_usd,
        {"usage": usage, "parsed": parsed},
    )
    return {"parsed": parsed, "usage": usage, "cost_usd": round(cost_usd, 6)}


def compose_clean_svg_overlay(
    panel_path: Path,
    out_png_path: Path,
    out_svg_path: Path,
    title: str,
    subtitle: str,
    box_pct: Dict[str, float],
) -> Tuple[Path, Path]:
    """Renders a crisp pure-vector SVG banner via PyMuPDF and alpha-composites onto the panel."""
    base_img = Image.open(panel_path).convert("RGBA")
    width, height = base_img.size

    # Clamp Vision-proposed whitespace box safely inside canvas
    box_x = max(3.0, min(55.0, float(box_pct.get("x", 6.0)))) / 100.0 * width
    box_y = max(2.5, min(25.0, float(box_pct.get("y", 4.0)))) / 100.0 * height
    box_w = max(36.0, min(88.0, float(box_pct.get("w", 52.0)))) / 100.0 * width
    box_h = max(12.0, min(22.0, float(box_pct.get("h", 15.0)))) / 100.0 * height

    # Build clean vector SVG using ElementTree (safe XML escaping, zero hacks)
    svg = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "width": str(width),
            "height": str(height),
            "viewBox": f"0 0 {width} {height}",
        },
    )
    group = ET.SubElement(svg, "g", {"id": "callout-banner"})

    # Subtle offset marker shadow + clean rounded whiteboard card with bold ink stroke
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
            "fill-opacity": "0.96",
            "stroke": "#111827",
            "stroke-width": "3.2",
        },
    )
    # Selective crimson left accent bar matching whiteboard palette
    ET.SubElement(
        group,
        "rect",
        {
            "x": f"{box_x + 10:.1f}",
            "y": f"{box_y + 12:.1f}",
            "width": "8",
            "height": f"{max(24.0, box_h - 24.0):.1f}",
            "rx": "4",
            "fill": "#C62828",
        },
    )
    # Crisp vector title & subtitle
    title_el = ET.SubElement(
        group,
        "text",
        {
            "x": f"{box_x + 30:.1f}",
            "y": f"{box_y + box_h * 0.48:.1f}",
            "font-family": "Segoe UI, Arial, Helvetica, sans-serif",
            "font-size": "30",
            "font-weight": "700",
            "letter-spacing": "0.8",
            "fill": "#111827",
        },
    )
    title_el.text = title.upper()

    sub_el = ET.SubElement(
        group,
        "text",
        {
            "x": f"{box_x + 30:.1f}",
            "y": f"{box_y + box_h * 0.80:.1f}",
            "font-family": "Segoe UI, Arial, Helvetica, sans-serif",
            "font-size": "19",
            "font-weight": "500",
            "fill": "#475569",
        },
    )
    sub_el.text = subtitle

    svg_bytes = ET.tostring(svg, encoding="utf-8", xml_declaration=True)
    out_svg_path.write_bytes(svg_bytes)

    # Render SVG cleanly at exact 1:1 pixel dimensions with transparent alpha via PyMuPDF
    doc = fitz.open(stream=svg_bytes, filetype="svg")
    page = doc[0]
    pix = page.get_pixmap(matrix=fitz.Matrix(1, 1), alpha=True)
    overlay_img = Image.frombytes("RGBA", (pix.width, pix.height), pix.samples)
    if overlay_img.size != base_img.size:
        overlay_img = overlay_img.resize(base_img.size, Image.Resampling.LANCZOS)

    composited = Image.alpha_composite(base_img, overlay_img).convert("RGB")
    composited.save(out_png_path)
    return out_png_path, out_svg_path


def main() -> None:
    """Runs Experiment 2 end-to-end and logs exact cost and artifact paths."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    api_key = load_api_key()
    client = make_client(timeout_ms=300_000)

    # 1. Generate ONE 2K 3x2 grid using gemini-nano-banana-3
    assert_budget_available(0.06, "exp2_nano_banana_2k_grid")
    config = types.GenerateContentConfig(
        response_modalities=["IMAGE"],
        image_config=types.ImageConfig(aspect_ratio="16:9", image_size="2K"),
    )
    response = client.models.generate_content(
        model="gemini-nano-banana-3",
        contents=GRID_PROMPT,
        config=config,
    )
    usage = extract_usage_dict(response.usage_metadata)
    rates = MODEL_PRICING["gemini-nano-banana-3"]
    # Image tokens billed at $30/1M (2K = 1680 tokens = $0.0504); add prompt + thought tokens.
    img_token_cost = (
        (usage["candidates_token_count"] / 1_000_000.0) * rates["image_output_per_1m"]
        if usage["candidates_token_count"] > 0
        else rates["image_2k_usd"]
    )
    grid_cost_usd = (
        (usage["prompt_token_count"] / 1_000_000.0) * rates["input_per_1m"]
        + (usage["thoughts_token_count"] / 1_000_000.0) * rates["output_per_1m"]
        + max(rates["image_2k_usd"], img_token_cost)
    )

    grid_path = OUTPUTS_DIR / "exp2_grid_2k.png"
    grid_dims: Tuple[int, int] = (0, 0)
    for part in response.parts or []:
        if part.inline_data is not None:
            pil_img = part.as_image()
            pil_img.save(str(grid_path))
            with Image.open(grid_path) as check_img:
                grid_dims = check_img.size
            break
    if not grid_path.exists():
        raise RuntimeError("gemini-nano-banana-3 did not return an inline image.")

    record_entry(
        "exp2_grid_text",
        "nano_banana_3_grid_2k",
        "gemini-nano-banana-3",
        grid_cost_usd,
        {"usage": usage, "grid_dimensions": list(grid_dims), "path": str(grid_path)},
    )

    # 2. Slice into 6 clean 1280x720 panels
    panel_paths = slice_grid_cleanly(grid_path, OUTPUTS_DIR)

    # 3. Probe native SVG_LAYERING on this AI Studio key
    svg_probe = probe_svg_layering(api_key, OUTPUTS_DIR)

    # 4. Run 1 Vision QA call on Panel 1 + Panel 2 and compose crisp SVG overlay onto Panel 2
    qa_result = run_vision_qa_and_placement(client, panel_paths[0], panel_paths[1])
    parsed_qa = qa_result["parsed"]
    overlay_png, overlay_svg = compose_clean_svg_overlay(
        panel_path=panel_paths[1],
        out_png_path=OUTPUTS_DIR / "exp2_panel_2_svg_overlay.png",
        out_svg_path=OUTPUTS_DIR / "exp2_panel_2_overlay.svg",
        title=parsed_qa.get("panel2_recommended_title") or "IRON-CASED MYSORE ROCKET",
        subtitle=parsed_qa.get("panel2_recommended_subtitle") or "Black Powder Tube • Bamboo Guide",
        box_pct=parsed_qa.get("panel2_whitespace_box_pct") or {"x": 6, "y": 4, "w": 55, "h": 15},
    )

    summary = {
        "grid_path": str(grid_path),
        "grid_dimensions": list(grid_dims),
        "grid_usage": usage,
        "grid_cost_usd": round(grid_cost_usd, 6),
        "sliced_panels": [str(p) for p in panel_paths],
        "svg_layering_probe": svg_probe,
        "vision_qa": qa_result,
        "svg_overlay_png": str(overlay_png),
        "svg_overlay_svg": str(overlay_svg),
        "cumulative_usd": get_cumulative_usd(),
    }
    (OUTPUTS_DIR / "exp2_grid_text_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
