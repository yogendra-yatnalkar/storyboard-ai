"""Offline unit tests for tools/canvas_animator.py (real local Chrome Canvas 2D + fallback, $0.00 spend)."""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path
from typing import Any, Tuple

import cv2
import numpy as np
import pytest

from core.config import PricingConfig, StoryboardConfig
from core.pricing_registry import PricingRegistry
from core.run_context import create_run_context, run_context_scope
from tools.canvas_animator import (
    MOTION_PRIMITIVES_JS_PATH,
    detect_browser_executable,
    extract_sam_rgba_layers,
    load_motion_primitives_js,
    render_canvas_animation,
    render_canvas_animation_async,
    render_layered_motion_fallback,
)


def _make_whiteboard_panel(path: Path, width: int = 1280, height: int = 720) -> Path:
    """Draws a crisp 16:9 whiteboard panel with a gold sun dot and black scholar icon."""
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    # Left focal object: gold circle with bold black border
    cv2.circle(img, (320, 360), 110, (23, 160, 212), thickness=-1)
    cv2.circle(img, (320, 360), 110, (18, 18, 18), thickness=6)
    # Right focal object: crimson rocket rectangle with black outline
    cv2.rectangle(img, (760, 220), (1040, 500), (40, 40, 198), thickness=-1)
    cv2.rectangle(img, (760, 220), (1040, 500), (18, 18, 18), thickness=6)
    cv2.imwrite(str(path), img)
    return path


def _encode_mask_b64(mask: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", mask)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _make_sam_json(path: Path, width: int = 1280, height: int = 720) -> Path:
    """Creates SAM 3 masks: 2 overlapping masks on the gold sun (DSU -> 1) + 1 disjoint crimson box."""
    sun_outer = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(sun_outer, (320, 360), 116, 255, thickness=-1)

    sun_inner = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(sun_inner, (320, 360), 90, 255, thickness=-1)

    box_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(box_mask, (754, 214), (1046, 506), 255, thickness=-1)

    payload = {
        "objects": ["gold_sun", "sun_core", "crimson_box"],
        "segmentations": {
            "gold_sun": {"masks_base64": [_encode_mask_b64(sun_outer)]},
            "sun_core": {"masks_base64": [_encode_mask_b64(sun_inner)]},
            "crimson_box": {"masks_base64": [_encode_mask_b64(box_mask)]},
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _ffprobe_json(video_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(video_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    return json.loads(proc.stdout)


def _read_video_first_and_mid_frames(video_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    assert len(frames) >= 4
    return frames[0], frames[len(frames) // 2]


class TestSamRgbaLayerExtraction:
    """Verify SAM 3 DSU RGBA cutout extraction, #FFFFFF backdrop, and single-layer fallback."""

    def test_extract_sam_rgba_layers_with_dsu_merge_and_clean_white_backdrop(
        self, tmp_path: Path
    ) -> None:
        panel = _make_whiteboard_panel(tmp_path / "panel.png")
        seg_json = _make_sam_json(tmp_path / "seg.json")

        extracted = extract_sam_rgba_layers(
            panel_image_path=str(panel),
            segmentation_json_path=str(seg_json),
            work_dir=str(tmp_path / "layers"),
        )
        assert extracted.mode == "sam_layers"
        # 2 overlapping sun masks merge via DSU -> exactly 2 focal object layers!
        assert len(extracted.layers) == 2
        assert Path(extracted.backdrop_path).is_file()

        # Backdrop behind extracted objects must be cleanly filled with #FFFFFF
        backdrop = cv2.imread(extracted.backdrop_path)
        assert backdrop is not None
        assert tuple(int(v) for v in backdrop[360, 320]) == (255, 255, 255)
        assert tuple(int(v) for v in backdrop[360, 900]) == (255, 255, 255)

        inventory = extracted.to_prompt_inventory()
        assert len(inventory) == 2
        for entry in inventory:
            assert set(entry.keys()) == {"id", "label", "x", "y", "w", "h", "path"}
            layer_img = cv2.imread(entry["path"], cv2.IMREAD_UNCHANGED)
            assert layer_img is not None
            assert layer_img.ndim == 3 and layer_img.shape[2] == 4
            assert int(np.max(layer_img[:, :, 3])) == 255

    def test_extract_sam_rgba_layers_absent_seg_returns_single_base_layer(
        self, tmp_path: Path
    ) -> None:
        panel = _make_whiteboard_panel(tmp_path / "panel_nosam.png")
        extracted = extract_sam_rgba_layers(
            panel_image_path=str(panel),
            segmentation_json_path=None,
            work_dir=str(tmp_path / "layers_nosam"),
        )
        assert extracted.mode == "single_layer"
        assert len(extracted.layers) == 1
        assert extracted.layers[0].label == "full_panel"
        assert (extracted.layers[0].x, extracted.layers[0].y) == (0, 0)
        assert (extracted.layers[0].w, extracted.layers[0].h) == (1280, 720)
        assert Path(extracted.layers[0].path).is_file()


class TestCanvasAnimatorPlaywrightAndFallback:
    """Verify real local Chrome Canvas 2D render, motion verification, network sandbox, JS self-heal, fallback."""

    def test_real_chrome_canvas_2d_render_to_mp4_with_verified_frame_motion(
        self, tmp_path: Path
    ) -> None:
        if not detect_browser_executable():
            pytest.skip("No local Chrome/Edge/Chromium binary installed on host.")

        pricing = PricingRegistry(
            pricing_config=PricingConfig(auto_fetch_online=False),
            cache_path=tmp_path / "pricing_cache.json",
        )
        ctx = create_run_context(
            run_id="run_canvas_chrome",
            output_dir=tmp_path / "run_canvas",
            config=StoryboardConfig(),
            pricing_registry=pricing,
        )
        panel = _make_whiteboard_panel(tmp_path / "panel.png")
        seg_json = _make_sam_json(tmp_path / "seg.json")

        with run_context_scope(ctx):
            extracted = extract_sam_rgba_layers(str(panel), str(seg_json))
            # t=0 matches the completed panel pixel-for-pixel; t>0 floats layers & pulses gold halo
            js_code = """
            function renderFrame(ctx, t, duration, assets) {
                const p = duration > 0 ? (t / duration) : 0;
                ctx.fillStyle = '#FFFFFF';
                ctx.fillRect(0, 0, assets.width, assets.height);
                ctx.drawImage(assets.backdrop, 0, 0, assets.width, assets.height);

                for (let i = 0; i < assets.layers.length; i++) {
                    const layer = assets.layers[i];
                    const ease = t === 0 ? 0 : Math.min(1, t / 0.25);
                    const dy = -Math.sin(p * Math.PI * 2 + i) * 18 * ease;
                    const dx = Math.sin(p * Math.PI + i) * 10 * ease;
                    ctx.drawImage(layer.img, layer.x + dx, layer.y + dy, layer.w, layer.h);
                }
                if (t > 0) {
                    ctx.save();
                    ctx.strokeStyle = '#D4A017';
                    ctx.lineWidth = 5;
                    ctx.beginPath();
                    ctx.arc(320, 360, 125 + 14 * Math.sin(p * Math.PI), 0, Math.PI * 2);
                    ctx.stroke();
                    ctx.restore();
                }
            }
            """
            res = render_canvas_animation(
                panel_image_path=str(panel),
                js_render_code=js_code,
                duration_sec=1.0,
                layers=extracted,
            )

        assert res.status == "success", f"Unexpected error: {res.error or res.js_error}"
        assert res.backend == "canvas_2d"
        assert res.js_error is None
        assert res.frame_count == 24
        assert res.video_path is not None and Path(res.video_path).is_file()
        assert Path(res.video_path).parent == ctx.work_dir.resolve()

        # Verify real FFmpeg H.264 1280x720 @ unified 24fps yuv420p silent video via ffprobe
        probe = _ffprobe_json(Path(res.video_path))
        v_streams = [s for s in probe["streams"] if s["codec_type"] == "video"]
        a_streams = [s for s in probe["streams"] if s["codec_type"] == "audio"]
        assert len(v_streams) == 1
        assert len(a_streams) == 0
        assert v_streams[0]["width"] == 1280
        assert v_streams[0]["height"] == 720
        assert v_streams[0]["pix_fmt"] == "yuv420p"
        assert v_streams[0]["r_frame_rate"] == "24/1"

        # Verify REAL non-zero frame-to-frame pixel motion (zero frozen still!)
        first_frame, mid_frame = _read_video_first_and_mid_frames(Path(res.video_path))
        mean_diff = float(np.mean(np.abs(mid_frame.astype(np.float32) - first_frame.astype(np.float32))))
        assert mean_diff > 0.5, f"Expected animated pixel motion, got mean_diff={mean_diff}"

    @pytest.mark.asyncio
    async def test_canvas_renderer_safe_inside_running_asyncio_event_loop_and_blocks_network(
        self, tmp_path: Path
    ) -> None:
        if not detect_browser_executable():
            pytest.skip("No local Chrome/Edge/Chromium binary installed on host.")

        panel = _make_whiteboard_panel(tmp_path / "panel_async.png")
        # Even if JS attempts a fetch() to an external host, page.route aborts it cleanly offline!
        js_code = """
        function renderFrame(ctx, t, duration, assets) {
            if (t === 0) { fetch('https://example.com/blocked.png').catch(() => {}); }
            const offset = Math.round((t / Math.max(duration, 0.01)) * 40);
            ctx.fillStyle = '#C62828';
            ctx.fillRect(100 + offset, 620, 120, 24);
        }
        """
        res = await render_canvas_animation_async(
            panel_image_path=str(panel),
            js_render_code=js_code,
            duration_sec=0.4,
            fps=10,
            output_dir=str(tmp_path / "out_async"),
        )
        assert res.status == "success", f"Async render failed: {res.error or res.js_error}"
        assert res.video_path is not None and Path(res.video_path).is_file()

    def test_js_syntax_and_runtime_errors_return_structured_js_error_for_self_healing(
        self, tmp_path: Path
    ) -> None:
        if not detect_browser_executable():
            pytest.skip("No local Chrome/Edge/Chromium binary installed on host.")

        panel = _make_whiteboard_panel(tmp_path / "panel_err.png")

        syntax_res = render_canvas_animation(
            panel_image_path=str(panel),
            js_render_code="function renderFrame(ctx, t { broken syntax !!!",
            duration_sec=0.5,
            fps=10,
            output_dir=str(tmp_path / "out_syntax"),
        )
        assert syntax_res.status == "js_error"
        assert syntax_res.js_error is not None and len(syntax_res.js_error) > 0
        assert syntax_res.video_path is None

        runtime_res = render_canvas_animation(
            panel_image_path=str(panel),
            js_render_code="function renderFrame(ctx, t) { throw new Error('boom_on_frame'); }",
            duration_sec=0.5,
            fps=10,
            output_dir=str(tmp_path / "out_runtime"),
        )
        assert runtime_res.status == "js_error"
        assert runtime_res.js_error is not None and "boom_on_frame" in runtime_res.js_error
        assert runtime_res.video_path is None

    def test_python_layered_motion_fallback_produces_real_animated_1280x720_mp4(
        self, tmp_path: Path
    ) -> None:
        panel = _make_whiteboard_panel(tmp_path / "panel_fb.png")
        seg_json = _make_sam_json(tmp_path / "seg_fb.json")
        extracted = extract_sam_rgba_layers(
            str(panel), str(seg_json), work_dir=str(tmp_path / "fb_layers")
        )

        # 1. SAM-layered breathing + gentle zoom fallback (default unified 24fps)
        res_sam = render_layered_motion_fallback(
            panel_image_path=str(panel),
            duration_sec=0.8,
            layers=extracted,
            output_dir=str(tmp_path / "fb_out_sam"),
        )
        assert res_sam.status == "success"
        assert res_sam.backend == "python_fallback"
        assert res_sam.video_path is not None and Path(res_sam.video_path).is_file()
        probe = _ffprobe_json(Path(res_sam.video_path))
        v_stream = next(s for s in probe["streams"] if s["codec_type"] == "video")
        assert (v_stream["width"], v_stream["height"]) == (1280, 720)
        assert v_stream["r_frame_rate"] == "24/1"
        first_f, mid_f = _read_video_first_and_mid_frames(Path(res_sam.video_path))
        assert float(np.mean(np.abs(mid_f.astype(np.float32) - first_f.astype(np.float32)))) > 0.3

        # 2. Single-layer Ken-Burns fallback (when SAM is absent)
        res_single = render_layered_motion_fallback(
            panel_image_path=str(panel),
            duration_sec=0.8,
            layers=None,
            fps=25,
            output_dir=str(tmp_path / "fb_out_single"),
        )
        assert res_single.status == "success"
        assert res_single.video_path is not None and Path(res_single.video_path).is_file()
        first_s, mid_s = _read_video_first_and_mid_frames(Path(res_single.video_path))
        assert float(np.mean(np.abs(mid_s.astype(np.float32) - first_s.astype(np.float32)))) > 0.3

    def test_long_100_frame_render_never_deadlocks_windows_ffmpeg_pipe(
        self, tmp_path: Path
    ) -> None:
        """Regression test for #84: streaming 100+ frames (4.0s @ 25fps) must never fill stderr PIPE."""
        panel = _make_whiteboard_panel(tmp_path / "panel_100f.png")

        # 1. Pure-Python fallback 100 frames (4.0s @ 25fps)
        fb_res = render_layered_motion_fallback(
            panel_image_path=str(panel),
            duration_sec=4.0,
            fps=25,
            output_dir=str(tmp_path / "out_100f_fb"),
        )
        assert fb_res.status == "success", f"Fallback 100f failed: {fb_res.error}"
        assert fb_res.frame_count == 100
        assert fb_res.video_path is not None and Path(fb_res.video_path).stat().st_size > 10_000

        # 2. Real Chrome Canvas 2D 100 frames (4.0s @ 25fps)
        if not detect_browser_executable():
            pytest.skip("No local Chrome/Edge/Chromium binary installed on host.")

        js_code = """
        function renderFrame(ctx, t, duration, assets) {
            if (t === 0) return;
            const p = t / duration;
            ctx.save();
            ctx.strokeStyle = '#D4A017';
            ctx.lineWidth = 4;
            ctx.beginPath();
            ctx.arc(320, 360, 120 + 25 * Math.sin(p * Math.PI * 2), 0, Math.PI * 2);
            ctx.stroke();
            ctx.restore();
        }
        """
        c2d_res = render_canvas_animation(
            panel_image_path=str(panel),
            js_render_code=js_code,
            duration_sec=4.0,
            fps=25,
            output_dir=str(tmp_path / "out_100f_c2d"),
            timeout_sec=45.0,
        )
        assert c2d_res.status == "success", f"Canvas 2D 100f failed: {c2d_res.error or c2d_res.js_error}"
        assert c2d_res.frame_count == 100
        assert c2d_res.video_path is not None and Path(c2d_res.video_path).stat().st_size > 10_000
        probe = _ffprobe_json(Path(c2d_res.video_path))
        assert float(probe["format"]["duration"]) == pytest.approx(4.0, abs=0.15)

    def test_motion_primitives_library_source_exposes_all_required_sb_apis(self) -> None:
        """Verify motion_primitives.js exists, is deterministic, and exports every window.SB API."""
        assert Path(MOTION_PRIMITIVES_JS_PATH).is_file()
        src = load_motion_primitives_js()
        assert "Math.random" not in src
        for api_name in (
            "clamp",
            "lerp",
            "easeOutCubic",
            "easeInOutCubic",
            "easeOutBack",
            "spring",
            "pulse",
            "applyCamera",
            "drawLayerFloat",
            "drawLayerSway",
            "drawLayerPulse",
            "drawLayerOrbit",
            "drawSvgPath",
            "drawAnimatedArrow",
            "drawFlowParticles",
            "drawDataChart",
            "drawMarkerHighlight",
            "drawMagneticRings",
            "drawSparkleField",
            "drawFocusHalo",
            "renderWebGLGlow",
        ):
            assert f"{api_name}:" in src, f"Missing SB.{api_name} export in motion_primitives.js"

    def test_real_chrome_sb_motion_primitives_chart_arrow_particles_float_webgl_and_t0_continuity(
        self, tmp_path: Path
    ) -> None:
        """Real offline Chrome render exercising window.SB primitives @ 1280x720 24fps + t=0 continuity."""
        if not detect_browser_executable():
            pytest.skip("No local Chrome/Edge/Chromium binary installed on host.")

        panel = _make_whiteboard_panel(tmp_path / "panel_sb.png")
        seg_json = _make_sam_json(tmp_path / "seg_sb.json")
        extracted = extract_sam_rgba_layers(
            str(panel), str(seg_json), work_dir=str(tmp_path / "sb_layers")
        )

        # 5-arg renderFrame(ctx, t, duration, assets, SB) exercising all RV4 SB.* primitives
        js_code = """
        function renderFrame(ctx, t, duration, assets, SB) {
            if (!SB || typeof SB.drawDataChart !== 'function') {
                throw new Error('window.SB motion primitives toolkit was not injected!');
            }
            const p = duration > 0 ? SB.clamp(t / duration, 0, 1) : 0;

            ctx.fillStyle = '#FFFFFF';
            ctx.fillRect(0, 0, assets.width, assets.height);
            ctx.save();
            SB.applyCamera(ctx, {
                zoom: SB.lerp(1.0, 1.02, SB.easeInOutCubic(p)),
                panX: 0,
                panY: 0,
                focusX: 640,
                focusY: 360,
            });
            ctx.drawImage(assets.backdrop, 0, 0, assets.width, assets.height);

            // SAM RGBA layers stay at exact identity at t = 0, then float & pulse smoothly
            if (assets.layers[0]) {
                SB.drawLayerFloat(ctx, assets.layers[0], t, 14, 1.2);
            }
            if (assets.layers[1]) {
                SB.drawLayerPulse(ctx, assets.layers[1], t, 0.04, '#E68A00');
            }
            if (t > 0) {
                SB.renderWebGLGlow(ctx, 320, 360, 145, t, '#E68A00');
                SB.drawFocusHalo(ctx, 320, 360, 126, t, '#C62828');
                SB.drawMagneticRings(ctx, 320, 360, t, '#E68A00', 165, 3);
                SB.drawMarkerHighlight(ctx, 195, 495, 250, 32, SB.clamp(p * 1.6, 0, 1), '#FDE047');

                const tradeCurve = [
                    [445, 345],
                    [515, 285],
                    [585, 310],
                    [655, 255],
                ];
                SB.drawAnimatedArrow(ctx, tradeCurve, SB.clamp(p * 1.4, 0, 1), '#E68A00', 7);
                SB.drawFlowParticles(ctx, tradeCurve, t, 6, '#C62828', 7);

                SB.drawDataChart(ctx, {
                    type: 'line',
                    title: 'USD / INR Exchange Rate',
                    x: 640,
                    y: 120,
                    w: 580,
                    h: 440,
                    data: [74.1, 75.8, 81.4, 83.2, 85.9],
                    labels: ['2020', '2021', '2022', '2023', '2024'],
                    yPrefix: '$',
                    primaryColor: '#E68A00',
                    secondaryColor: '#C62828',
                    progress: p,
                });
                SB.drawSparkleField(ctx, { x: 80, y: 80, w: 520, h: 520 }, t, 8, '#E68A00');
            }
            ctx.restore();
        }
        """
        res = render_canvas_animation(
            panel_image_path=str(panel),
            js_render_code=js_code,
            duration_sec=1.5,
            layers=extracted,
            fps=24,
            output_dir=str(tmp_path / "sb_out"),
        )
        assert res.status == "success", f"SB Chrome render failed: {res.error or res.js_error}"
        assert res.backend == "canvas_2d"
        assert res.frame_count == 36
        assert res.video_path is not None and Path(res.video_path).is_file()

        probe = _ffprobe_json(Path(res.video_path))
        v_stream = next(s for s in probe["streams"] if s["codec_type"] == "video")
        assert (v_stream["width"], v_stream["height"]) == (1280, 720)
        assert v_stream["r_frame_rate"] == "24/1"
        assert v_stream["pix_fmt"] == "yuv420p"

        # 1. Verify t = 0 continuity against the completed raw panel (zero jump cut!)
        raw_panel_bgr = cv2.imread(str(panel))
        assert raw_panel_bgr is not None
        first_frame, mid_frame = _read_video_first_and_mid_frames(Path(res.video_path))
        t0_diff = float(np.mean(np.abs(first_frame.astype(np.float32) - raw_panel_bgr.astype(np.float32))))
        assert t0_diff < 2.5, f"t=0 frame drifted from completed panel! mean_abs_diff={t0_diff}"

        # 2. Verify rich non-zero animated motion across chart, arrow, particles, float & WebGL glow
        motion_diff = float(np.mean(np.abs(mid_frame.astype(np.float32) - first_frame.astype(np.float32))))
        assert motion_diff > 4.0, f"Expected rich SB.* chart/arrow motion, got mean_diff={motion_diff}"

        # 3. Also verify SB.drawDataChart bar + balance modes & sway/orbit run cleanly without JS errors
        js_extra_modes = """
        function renderFrame(ctx, t, duration, assets, SB) {
            const p = duration > 0 ? SB.clamp(t / duration, 0, 1) : 0;
            if (assets.layers[0]) { SB.drawLayerSway(ctx, assets.layers[0], t, 5, 1.0); }
            if (assets.layers[1]) { SB.drawLayerOrbit(ctx, assets.layers[1], t, 900, 360, 24, 14, 0.8); }
            if (t > 0) {
                SB.drawDataChart(ctx, {
                    type: 'bar', title: 'Policy Rates', x: 80, y: 120, w: 500, h: 420,
                    data: [2.5, 4.0, 5.25, 6.5], labels: ['EU', 'UK', 'US', 'IN'],
                    ySuffix: '%', progress: p,
                });
                SB.drawDataChart(ctx, {
                    type: 'balance', title: 'Supply vs Demand', x: 640, y: 120, w: 540, h: 420,
                    leftValue: 45, rightValue: 72, leftLabel: 'Exports', rightLabel: 'Imports',
                    progress: p,
                });
            }
        }
        """
        extra_res = render_canvas_animation(
            panel_image_path=str(panel),
            js_render_code=js_extra_modes,
            duration_sec=0.5,
            layers=extracted,
            fps=12,
            output_dir=str(tmp_path / "sb_modes_out"),
        )
        assert extra_res.status == "success", f"SB bar/balance modes failed: {extra_res.js_error}"
