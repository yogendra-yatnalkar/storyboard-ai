"""Offline unit tests for tools/draw_animation.py ($0.00 spend)."""

from __future__ import annotations

import base64
import inspect
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.config import PricingConfig, StoryboardConfig
from core.pricing_registry import PricingRegistry
from core.run_context import create_run_context, run_context_scope
from tools import draw_animation
from tools.draw_animation import (
    animate_panel_drawing,
    compute_retimed_draw_params,
    draw_animation_tool_fn,
    merge_overlapping_masks,
)


def _make_sketch_panel(path: Path, width: int = 320, height: int = 180) -> Path:
    """Creates a clean whiteboard sketch panel with two distinct drawn shapes."""
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    # Left shape (rocket silhouette)
    cv2.rectangle(img, (40, 40), (110, 140), (20, 20, 20), thickness=4)
    cv2.line(img, (40, 40), (75, 15), (20, 20, 198), thickness=4)
    cv2.line(img, (110, 40), (75, 15), (20, 20, 198), thickness=4)
    # Right shape (fort silhouette)
    cv2.rectangle(img, (190, 50), (285, 145), (20, 20, 20), thickness=4)
    cv2.circle(img, (238, 95), 22, (23, 160, 212), thickness=4)
    cv2.imwrite(str(path), img)
    return path


def _encode_mask_png_b64(mask: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", mask)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _make_sam_seg_json(path: Path, width: int = 320, height: int = 180) -> Path:
    """Creates a SAM 3 segmentation JSON with 2 overlapping masks + 1 disjoint mask (DSU -> 2 groups)."""
    mask_a = np.zeros((height, width), dtype=np.uint8)
    mask_a[20:145, 30:115] = 255

    # Strongly overlaps mask_a (>50% overlap -> DSU MUST merge into 1 group)
    mask_a_overlap = np.zeros((height, width), dtype=np.uint8)
    mask_a_overlap[35:135, 40:105] = 255

    # Completely disjoint right object -> stays separate 2nd group
    mask_b = np.zeros((height, width), dtype=np.uint8)
    mask_b[45:150, 185:290] = 255

    payload = {
        "objects": ["rocket_body", "rocket_tip", "fortress"],
        "segmentations": {
            "rocket_body": {"masks_base64": [_encode_mask_png_b64(mask_a)]},
            "rocket_tip": {"masks_base64": [_encode_mask_png_b64(mask_a_overlap)]},
            "fortress": {"masks_base64": [_encode_mask_png_b64(mask_b)]},
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class TestDrawAnimationTool:
    """Verify CWD collision fix, DSU mask merging, retiming, and clean single-pass mode."""

    def test_zero_cwd_pollution_and_collision_free_work_dir_outputs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clean_cwd = tmp_path / "isolated_cwd"
        clean_cwd.mkdir()
        monkeypatch.chdir(clean_cwd)

        pricing = PricingRegistry(
            pricing_config=PricingConfig(auto_fetch_online=False),
            cache_path=tmp_path / "cache.json",
        )
        ctx = create_run_context(
            run_id="run_draw_cwd",
            output_dir=tmp_path / "run_out",
            config=StoryboardConfig(),
            pricing_registry=pricing,
        )
        sketch = _make_sketch_panel(tmp_path / "panel_1.png")

        with run_context_scope(ctx):
            out1 = draw_animation_tool_fn(
                image_path=str(sketch),
                segmentation_results_path=None,
                frame_rate=10,
                resize_wd=320,
                resize_ht=180,
                split_len=16,
                object_skip_rate=4,
                end_duration_sec=0.5,
            )
            out2 = draw_animation_tool_fn(
                image_path=str(sketch),
                segmentation_results_path=None,
                frame_rate=10,
                resize_wd=320,
                resize_ht=180,
                split_len=16,
                object_skip_rate=4,
                end_duration_sec=0.5,
            )

        # CRITICAL: CWD must remain 100% empty (zero raw/h264/output mp4 files!)
        assert not list(clean_cwd.iterdir())
        assert out1 != out2
        assert Path(out1).is_file() and Path(out1).parent == ctx.work_dir.resolve()
        assert Path(out2).is_file() and Path(out2).parent == ctx.work_dir.resolve()
        assert Path(out1).stat().st_size > 1000
        # Ensure raw temp files were cleaned up
        assert not list(ctx.work_dir.glob("draw_raw_*.mp4"))

    def test_sam3_dsu_mask_merging_and_single_pass_fallback_no_contour_hacks(
        self, tmp_path: Path
    ) -> None:
        source = inspect.getsource(draw_animation)
        assert "local_contours" not in source

        # Direct DSU unit check
        mask_one = np.zeros((100, 100), dtype=np.uint8)
        mask_one[10:50, 10:50] = 255
        mask_two = np.zeros((100, 100), dtype=np.uint8)
        mask_two[15:45, 15:45] = 255
        mask_three = np.zeros((100, 100), dtype=np.uint8)
        mask_three[60:90, 60:90] = 255
        merged = merge_overlapping_masks([mask_one, mask_two, mask_three], resize_ht=100, resize_wd=100)
        assert len(merged) == 2

        sketch = _make_sketch_panel(tmp_path / "panel_seg.png")
        seg_json = _make_sam_seg_json(tmp_path / "seg.json")

        seg_res = animate_panel_drawing(
            image_path=str(sketch),
            segmentation_results_path=str(seg_json),
            frame_rate=10,
            resize_wd=320,
            resize_ht=180,
            split_len=16,
            object_skip_rate=4,
            bg_object_skip_rate=8,
            end_duration_sec=0.5,
            output_dir=str(tmp_path / "seg_out"),
        )
        assert seg_res.mode == "sam_segmented"
        assert seg_res.merged_group_count == 2
        assert seg_res.video_path is not None and Path(seg_res.video_path).is_file()

        # Missing / disabled segmentation cleanly executes native single-pass mode
        single_res = animate_panel_drawing(
            image_path=str(sketch),
            segmentation_results_path=str(tmp_path / "nonexistent_seg.json"),
            frame_rate=10,
            resize_wd=320,
            resize_ht=180,
            split_len=16,
            object_skip_rate=4,
            end_duration_sec=0.5,
            output_dir=str(tmp_path / "single_out"),
        )
        assert single_res.mode == "single_pass"
        assert single_res.merged_group_count == 0
        assert single_res.video_path is not None and Path(single_res.video_path).is_file()

    def test_target_duration_sec_retiming_for_locked_script_audio(self, tmp_path: Path) -> None:
        sketch = _make_sketch_panel(tmp_path / "panel_retime.png")
        img = cv2.imread(str(sketch))
        assert img is not None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 10
        )

        # Shorter target should increase skip_rate (draw faster) vs longer target
        fast_skip, _, _ = compute_retimed_draw_params(
            img_thresh=thresh,
            resize_ht=180,
            resize_wd=320,
            split_len=8,
            frame_rate=15,
            target_duration_sec=1.5,
        )
        slow_skip, _, _ = compute_retimed_draw_params(
            img_thresh=thresh,
            resize_ht=180,
            resize_wd=320,
            split_len=8,
            frame_rate=15,
            target_duration_sec=6.0,
        )
        assert fast_skip >= slow_skip

        # End-to-end retimed animation hits target duration accurately
        short_res = animate_panel_drawing(
            image_path=str(sketch),
            frame_rate=10,
            resize_wd=320,
            resize_ht=180,
            split_len=8,
            target_duration_sec=2.0,
            output_dir=str(tmp_path / "retime_short"),
        )
        long_res = animate_panel_drawing(
            image_path=str(sketch),
            frame_rate=10,
            resize_wd=320,
            resize_ht=180,
            split_len=8,
            target_duration_sec=4.5,
            output_dir=str(tmp_path / "retime_long"),
        )
        assert short_res.duration_sec == pytest.approx(2.0, abs=0.25)
        assert long_res.duration_sec == pytest.approx(4.5, abs=0.25)
        assert long_res.duration_sec > short_res.duration_sec

    def test_zero_end_duration_writes_two_clean_hand_free_closing_frames(
        self, tmp_path: Path
    ) -> None:
        sketch = _make_sketch_panel(tmp_path / "panel_zero_tail.png")
        orig_img = cv2.imread(str(sketch))
        assert orig_img is not None

        # 1. Fixed skip rate (tile_sweep): end_duration_sec=0 writes exact 2 clean hand-free closing frames
        zero_tail = animate_panel_drawing(
            image_path=str(sketch),
            frame_rate=24,
            resize_wd=320,
            resize_ht=180,
            split_len=16,
            object_skip_rate=4,
            end_duration_sec=0,
            draw_style="tile_sweep",
            output_dir=str(tmp_path / "out_zero_tail"),
        )
        with_tail = animate_panel_drawing(
            image_path=str(sketch),
            frame_rate=24,
            resize_wd=320,
            resize_ht=180,
            split_len=16,
            object_skip_rate=4,
            end_duration_sec=2.0,
            draw_style="tile_sweep",
            output_dir=str(tmp_path / "out_with_tail"),
        )
        assert zero_tail.error is None
        assert zero_tail.video_path is not None and Path(zero_tail.video_path).is_file()
        assert zero_tail.effective_end_duration_sec == pytest.approx(0.083, abs=2e-3)
        # 48 frames (2.0s @ 24fps) minus 2 clean closing frames = exact 46-frame difference!
        assert with_tail.frame_count - zero_tail.frame_count == 46

        # Decode last 2 frames and verify BOTH match orig_img pixel-exact (hand lifted + full color!)
        cap = cv2.VideoCapture(zero_tail.video_path)
        decoded_frames = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                decoded_frames.append(frame)
        finally:
            cap.release()
        assert len(decoded_frames) >= 2
        for closing_frame in decoded_frames[-2:]:
            absdiff = float(
                np.mean(np.abs(closing_frame.astype(np.float32) - orig_img.astype(np.float32)))
            )
            assert absdiff < 1.0, f"Closing frame diverged from orig_img (absdiff={absdiff:.3f})"

        # 2. Combined with target_duration_sec: allocates 100% of budget to drawing + 2 clean closing frames
        gray = cv2.cvtColor(orig_img, cv2.COLOR_BGR2GRAY)
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 10
        )
        _, _, retimed_hold = compute_retimed_draw_params(
            img_thresh=thresh,
            resize_ht=180,
            resize_wd=320,
            split_len=8,
            frame_rate=25,
            target_duration_sec=2.5,
            base_end_duration_sec=0.0,
        )
        assert retimed_hold == 0.0

        retimed_zero = animate_panel_drawing(
            image_path=str(sketch),
            frame_rate=24,
            resize_wd=320,
            resize_ht=180,
            split_len=8,
            end_duration_sec=0,
            target_duration_sec=2.5,
            output_dir=str(tmp_path / "out_retimed_zero"),
        )
        assert retimed_zero.effective_end_duration_sec == pytest.approx(0.083, abs=2e-3)
        assert retimed_zero.video_path is not None and Path(retimed_zero.video_path).is_file()

    def test_ink_stroke_continuous_draw_color_wash_24fps_and_pixel_exact_closing(
        self, tmp_path: Path
    ) -> None:
        # Build panel with bold black outlines + vibrant Saffron Gold (#E68A00 -> BGR 0,138,230) fill
        panel = tmp_path / "ink_and_gold.png"
        canvas = np.full((180, 320, 3), 255, dtype=np.uint8)
        cv2.circle(canvas, (100, 90), 42, (0, 138, 230), thickness=-1)
        cv2.circle(canvas, (100, 90), 42, (18, 18, 18), thickness=5)
        cv2.rectangle(canvas, (190, 45), (285, 135), (18, 18, 18), thickness=5)
        cv2.imwrite(str(panel), canvas)

        # Default RV3 mode: draw_style="ink_stroke" @ unified 24 fps
        res = animate_panel_drawing(
            image_path=str(panel),
            resize_wd=320,
            resize_ht=180,
            end_duration_sec=0.0,
            target_duration_sec=2.0,
            output_dir=str(tmp_path / "out_ink"),
        )
        assert res.error is None
        assert res.draw_style == "ink_stroke"
        assert res.frame_rate == 24
        assert res.duration_sec == pytest.approx(2.0, abs=0.2)
        assert res.video_path is not None and Path(res.video_path).is_file()

        # Verify progressive drawing + pixel-exact hand-free closing frames (< 1.5 absdiff)
        cap = cv2.VideoCapture(res.video_path)
        frames = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
        finally:
            cap.release()
        assert len(frames) >= 40
        early_diff = float(np.mean(np.abs(frames[0].astype(np.float32) - canvas.astype(np.float32))))
        closing_diff = float(np.mean(np.abs(frames[-1].astype(np.float32) - canvas.astype(np.float32))))
        assert early_diff > closing_diff
        assert closing_diff < 1.5, f"Closing frame diverged (absdiff={closing_diff:.3f})"

        # Also verify SAM-segmented ink_stroke mode works end-to-end
        seg_json = _make_sam_seg_json(tmp_path / "seg_ink.json")
        seg_res = animate_panel_drawing(
            image_path=str(panel),
            segmentation_results_path=str(seg_json),
            resize_wd=320,
            resize_ht=180,
            end_duration_sec=0.0,
            target_duration_sec=1.5,
            output_dir=str(tmp_path / "out_ink_sam"),
        )
        assert seg_res.mode == "sam_segmented"
        assert seg_res.draw_style == "ink_stroke"
        assert seg_res.frame_rate == 24
        assert seg_res.video_path is not None and Path(seg_res.video_path).is_file()

    def test_ink_stroke_dense_720p_contours_contiguous_int32_no_polylines_crash(
        self, tmp_path: Path
    ) -> None:
        """Regression test for #126: >45k contour pts (strided downsample) must stay contiguous CV_32S."""
        dense_panel = tmp_path / "dense_720p.png"
        canvas = np.full((720, 1280, 3), 255, dtype=np.uint8)
        # Draw dense grid of 40 horizontal + 60 vertical marker lines (>60,000 contour points!)
        for y_pos in range(20, 700, 16):
            cv2.line(canvas, (20, y_pos), (1260, y_pos), (18, 18, 18), thickness=3)
        for x_pos in range(20, 1260, 22):
            cv2.line(canvas, (x_pos, 20), (x_pos, 700), (18, 18, 18), thickness=3)
        cv2.circle(canvas, (640, 360), 90, (0, 138, 230), thickness=-1)
        cv2.imwrite(str(dense_panel), canvas)

        res = animate_panel_drawing(
            image_path=str(dense_panel),
            resize_wd=1280,
            resize_ht=720,
            end_duration_sec=0.0,
            target_duration_sec=1.5,
            output_dir=str(tmp_path / "out_dense_720p"),
        )
        assert res.error is None
        assert res.draw_style == "ink_stroke"
        assert res.frame_rate == 24
        assert res.video_path is not None and Path(res.video_path).stat().st_size > 10_000
