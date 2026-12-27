"""Offline unit tests for tools/text_overlay_tool.py ($0.00 spend)."""

from __future__ import annotations

import ast
import inspect
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

from core.config import PricingConfig, StoryboardConfig
from core.pricing_registry import PricingRegistry
from core.run_context import create_run_context, run_context_scope
from tools import text_overlay_tool
from tools.text_overlay_tool import (
    OverlayLayerResult,
    TextCallout,
    apply_text_overlays,
    build_callout_svg,
    find_whitespace_box,
    load_overlay_metadata,
    render_callout_overlay_rgba,
    rerender_overlays_for_translation,
    resolve_font_stack,
    text_overlay_tool_fn,
)


def _make_panel_with_center_ink(
    path: Path,
    width: int = 1280,
    height: int = 720,
    block_top_left: bool = False,
) -> Path:
    """Creates a pure white 1280x720 panel with drawn black ink in center (and optional top-left)."""
    arr = np.full((height, width, 3), 255, dtype=np.uint8)
    # Dark center artwork
    arr[240:640, 340:940] = 20
    if block_top_left:
        # Heavy drawn ink in top-left corner to test whitespace collision avoidance
        arr[10:220, 10:640] = 15
    Image.fromarray(arr, mode="RGB").save(path)
    return path


class TestPureVectorSvgTextOverlay:
    """Verify zero-hack pure vector SVG composition via PyMuPDF (Latin + Devanagari + $0 translation)."""

    def test_no_pillow_text_stamping_or_vtracer_hacks(self) -> None:
        source = inspect.getsource(text_overlay_tool)
        tree = ast.parse(source)
        imported_names: set[str] = set()
        referenced_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_names.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported_names.add(node.module)
                for alias in node.names:
                    imported_names.add(alias.name)
            elif isinstance(node, ast.Name):
                referenced_names.add(node.id)
            elif isinstance(node, ast.Attribute):
                referenced_names.add(node.attr)

        assert "fitz" in imported_names
        assert "ImageDraw" not in imported_names and "ImageDraw" not in referenced_names
        assert "ImageFont" not in imported_names and "ImageFont" not in referenced_names
        assert "vtracer" not in imported_names and "vtracer" not in referenced_names

    def test_whitespace_finder_avoids_ink_and_nudges_colliding_box(self, tmp_path: Path) -> None:
        panel = _make_panel_with_center_ink(tmp_path / "panel_blocked.png", block_top_left=True)

        # Requesting top-left (where ink sits) must nudge cleanly into empty white space
        nudged_box = find_whitespace_box(
            panel,
            desired_x_pct=4.0,
            desired_y_pct=4.0,
            width_pct=36.0,
            height_pct=14.0,
        )
        assert nudged_box.nudged is True
        assert nudged_box.ink_ratio <= 0.015

        # Requesting top-right (pure white empty space) stays put without nudging
        clean_box = find_whitespace_box(
            panel,
            desired_x_pct=55.0,
            desired_y_pct=4.0,
            width_pct=36.0,
            height_pct=14.0,
        )
        assert clean_box.nudged is False
        assert clean_box.ink_ratio == 0.0
        assert clean_box.x_pct == 55.0
        assert clean_box.y_pct == 4.0

    def test_pure_svg_english_rendering_and_xml_escaping(self, tmp_path: Path) -> None:
        pricing = PricingRegistry(
            pricing_config=PricingConfig(auto_fetch_online=False),
            cache_path=tmp_path / "cache.json",
        )
        ctx = create_run_context(
            run_id="run_svg_en",
            output_dir=tmp_path / "run_svg_en",
            config=StoryboardConfig(),
            pricing_registry=pricing,
        )
        panel = _make_panel_with_center_ink(tmp_path / "panel_en.png")

        callouts = [
            TextCallout(
                callout_id="hero_title",
                text="MYSORE ROCKETS & ARTILLERY <1780>",
                subtitle="Iron-Cased Gunpowder Propulsion",
                x_pct=4.0,
                y_pct=3.0,
                max_width_pct=52.0,
                style="card",
                color="#C62828",
                font_family="Kalam",
                language="english",
            )
        ]

        with run_context_scope(ctx):
            result = apply_text_overlays(str(panel), callouts=callouts)

        assert Path(result.output_image_path).is_file()
        assert Path(result.svg_path).is_file()
        assert Path(result.metadata_path).is_file()
        assert Path(result.output_image_path).parent == ctx.work_dir.resolve()

        # Verify valid XML/SVG with escaped entities
        svg_text = Path(result.svg_path).read_text(encoding="utf-8")
        root = ET.fromstring(svg_text)
        assert root.tag.endswith("svg")
        assert root.attrib["width"] == "1280"
        assert root.attrib["height"] == "720"
        assert "&amp;" in svg_text and "&lt;1780&gt;" in svg_text

        # Verify composited image is 1280x720 and actually rendered vector ink inside top banner
        with Image.open(result.output_image_path) as out_img:
            assert out_img.size == (1280, 720)
            out_arr = np.asarray(out_img)
        top_band = out_arr[:180, :760]
        # Must contain both crimson accent pixels and dark charcoal vector text pixels
        crimson_px = int(np.sum((top_band[:, :, 0] > 160) & (top_band[:, :, 1] < 80)))
        dark_text_px = int(np.sum((top_band[:, :, 0] < 80) & (top_band[:, :, 1] < 80)))
        assert crimson_px > 200
        assert dark_text_px > 500

        # Original clean panel must remain completely untouched
        orig_arr = np.asarray(Image.open(panel))
        assert int(np.sum(orig_arr[:180, :760] < 250)) == 0

    def test_unicode_devanagari_marathi_hindi_and_zero_cost_translation_rerender(
        self, tmp_path: Path
    ) -> None:
        panel = _make_panel_with_center_ink(tmp_path / "panel_clean.png")

        # 1. Initial English render with persisted metadata
        en_result = text_overlay_tool_fn(
            str(panel),
            callouts=[
                {
                    "callout_id": "title_1",
                    "text": "MYSORE ROCKETS 1780",
                    "subtitle": "Birth of Iron Rocketry",
                    "x_pct": 5.0,
                    "y_pct": 4.0,
                    "max_width_pct": 54.0,
                    "style": "banner",
                    "color": "#C62828",
                },
                {
                    "callout_id": "badge_1",
                    "text": "2 KM RANGE",
                    "x_pct": 66.0,
                    "y_pct": 4.0,
                    "max_width_pct": 26.0,
                    "style": "badge",
                    "color": "#D4A017",
                },
            ],
            output_dir=str(tmp_path / "out_en"),
            language="english",
        )
        meta = load_overlay_metadata(en_result.metadata_path)
        assert meta.source_panel_path == str(panel.resolve())
        assert len(meta.callouts) == 2

        # 2. Zero-cost TranslationAgent re-render into Marathi (Devanagari)
        mr_result = rerender_overlays_for_translation(
            metadata_path=en_result.metadata_path,
            translated_texts={
                "title_1": {
                    "text": "म्हैसूरचे रॉकेट्स • १७८०",
                    "subtitle": "आधुनिक रॉकेट्रीचा जन्म",
                },
                "badge_1": "२ किमी पल्ला",
            },
            target_language="marathi",
            output_dir=str(tmp_path / "out_mr"),
        )

        assert mr_result.language == "marathi"
        assert mr_result.source_panel_path == str(panel.resolve())
        assert Path(mr_result.output_image_path).is_file()
        assert Path(mr_result.svg_path).is_file()

        mr_svg = Path(mr_result.svg_path).read_text(encoding="utf-8")
        assert "म्हैसूरचे रॉकेट्स" in mr_svg
        assert "Noto Sans Devanagari" in mr_svg
        ET.fromstring(mr_svg)

        # Verify Devanagari pixels actually rendered onto the clean 1280x720 panel
        with Image.open(mr_result.output_image_path) as mr_img:
            assert mr_img.size == (1280, 720)
            mr_arr = np.asarray(mr_img)
        top_band = mr_arr[:180, :1200]
        dark_glyph_px = int(np.sum((top_band[:, :, 0] < 90) & (top_band[:, :, 1] < 90)))
        assert dark_glyph_px > 600

        # 3. Also test Hindi direct rendering & all remaining callout styles
        hi_stack = resolve_font_stack(None, "hindi", "हिंदी इतिहास")
        assert hi_stack.startswith("Noto Sans Devanagari")

        all_styles_svg = build_callout_svg(
            [
                TextCallout(text="Ribbon हिंदी", style="ribbon", x_pct=5, y_pct=5, language="hindi"),
                TextCallout(text="Caption", style="caption", x_pct=5, y_pct=30),
                TextCallout(text="Minimal", style="minimal", x_pct=5, y_pct=55),
            ]
        )
        ET.fromstring(all_styles_svg)

    def test_color_bible_threading_and_proactive_marathi_svg_callout_render(
        self, tmp_path: Path
    ) -> None:
        panel = _make_panel_with_center_ink(tmp_path / "panel_marathi_bible.png")
        bible = {
            "primary_hex": "#E68A00",
            "primary_name": "Saffron Gold",
            "secondary_hex": "#C62828",
            "secondary_name": "Vermilion Crimson",
        }
        proactive_callout = {
            "text": "संत ज्ञानेश्वर • आळंदी",
            "subtitle": "पसायदान",
            "x_pct": 5.0,
            "y_pct": 4.0,
            "max_width_pct": 46.0,
            "style": "card",
        }
        result = apply_text_overlays(
            str(panel),
            callouts=[proactive_callout],
            output_dir=str(tmp_path / "out_bible"),
            language="marathi",
            color_bible=bible,
        )
        assert result.applied_callouts[0].color == "#E68A00"
        assert result.applied_callouts[0].language == "marathi"
        svg_markup = Path(result.svg_path).read_text(encoding="utf-8")
        assert "#E68A00" in svg_markup
        assert "संत ज्ञानेश्वर" in svg_markup
        assert "Noto Sans Devanagari" in svg_markup

        with Image.open(result.output_image_path) as out_img:
            assert out_img.size == (1280, 720)
            arr = np.asarray(out_img)
        top_band = arr[:180, :700]
        # Saffron Gold (#E68A00 -> R=230, G=138, B=0) accent bar + dark Devanagari ink rendered
        saffron_px = int(
            np.sum((top_band[:, :, 0] > 190) & (top_band[:, :, 1] > 100) & (top_band[:, :, 2] < 45))
        )
        dark_px = int(np.sum((top_band[:, :, 0] < 85) & (top_band[:, :, 1] < 85)))
        assert saffron_px > 180
        assert dark_px > 400

    def test_render_callout_overlay_rgba_2x_supersampled_transparent_top_safe_zone(
        self, tmp_path: Path
    ) -> None:
        # Empty callouts returns None cleanly
        assert render_callout_overlay_rgba([]) is None

        panel = _make_panel_with_center_ink(tmp_path / "clean_artwork.png")
        panel_bytes_before = panel.read_bytes()
        bible = {
            "primary_hex": "#E68A00",
            "primary_name": "Saffron Gold",
            "secondary_hex": "#C62828",
            "secondary_name": "Vermilion Crimson",
        }
        callout = {
            "text": "सती अनसूया • तपोवन",
            "subtitle": "अत्रि आश्रम",
            "x_pct": 5.0,
            "y_pct": 88.0,  # Attempted bottom placement MUST be constrained into top 22% safe zone!
            "max_width_pct": 44.0,
            "style": "card",
        }
        out_rgba = tmp_path / "post_omni_overlay.png"
        layer = render_callout_overlay_rgba(
            callouts=[callout],
            panel_image_path=str(panel),
            width=1280,
            height=720,
            output_png_path=str(out_rgba),
            color_bible=bible,
            language="marathi",
            safe_top_zone_pct=22.0,
            supersample=2,
        )
        assert isinstance(layer, OverlayLayerResult)
        assert layer.callout_count == 1
        assert layer.width == 1280 and layer.height == 720
        assert layer.supersample == 2
        assert Path(layer.rgba_png_path).is_file()
        assert Path(layer.metadata_path).is_file()
        assert layer.callouts[0].color == "#E68A00"
        assert layer.callouts[0].y_pct is not None and layer.callouts[0].y_pct <= 18.0

        # Panel artwork MUST remain 100% untouched (never baked onto pre-Omni pixels!)
        assert panel.read_bytes() == panel_bytes_before

        # Inspect transparent RGBA pixels: pure alpha=0 outside top zone, crisp opaque Devanagari + gold inside!
        with Image.open(layer.rgba_png_path) as rgba_img:
            assert rgba_img.mode == "RGBA"
            assert rgba_img.size == (1280, 720)
            arr = np.asarray(rgba_img)

        # Bottom 70% (y >= 220) including bottom subtitle zone (y > 590) MUST be 100% transparent alpha == 0
        assert int(np.max(arr[220:, :, 3])) == 0
        # Top safe zone MUST contain opaque card, Saffron Gold accent bar, and dark Devanagari glyphs
        top_zone = arr[:200, :, :]
        opaque_mask = top_zone[:, :, 3] > 200
        assert int(np.sum(opaque_mask)) > 15_000
        saffron_px = int(
            np.sum(
                opaque_mask
                & (top_zone[:, :, 0] > 190)
                & (top_zone[:, :, 1] > 100)
                & (top_zone[:, :, 2] < 45)
            )
        )
        dark_glyph_px = int(
            np.sum(opaque_mask & (top_zone[:, :, 0] < 85) & (top_zone[:, :, 1] < 85))
        )
        assert saffron_px > 180
        assert dark_glyph_px > 400

        # Also verify English pure-SVG 2x supersampling without panel_image_path
        en_layer = render_callout_overlay_rgba(
            callouts=[TextCallout(text="DATTA AVATAR • 1290 CE", style="banner")],
            panel_image_path=None,
            output_png_path=str(tmp_path / "en_overlay_rgba.png"),
            color_bible=bible,
            language="english",
            supersample=2,
        )
        assert en_layer is not None
        with Image.open(en_layer.rgba_png_path) as en_img:
            assert en_img.mode == "RGBA" and en_img.size == (1280, 720)
            en_arr = np.asarray(en_img)
        assert int(np.max(en_arr[240:, :, 3])) == 0
        assert int(np.sum((en_arr[:180, :, 3] > 200) & (en_arr[:180, :, 0] < 80))) > 400
