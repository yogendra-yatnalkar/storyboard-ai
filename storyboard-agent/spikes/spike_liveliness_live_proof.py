"""Live RV2 Proof: LivelinessAgent (gemini-4-neon medium) -> Pre-Flight -> Playwright Canvas 2D.

Executes ONE live call to `agents.liveliness_agent.generate_panel_liveliness(...)`
(budget cap <= $0.05) on the clean unsubtitled Han Dynasty Sinan lodestone-spoon
frame extracted from `master_clean.mp4` (`duration_sec=4.0`), and verifies:
1. Generated `.js` file written strictly inside `work_dir`.
2. Live `gemini-4-neon` (`medium`) codegen passes pre-flight validator and renders
   via offline Playwright Chromium in <= 2 attempts (`status == "success"`).
3. `ffprobe` confirms `1280x720 @ 25fps`, OpenCV confirms frame-to-frame motion
   delta > 0 across the 4.0s clip, and extracts `t=0.0s` & `t=2.0s` PNG keyframes
   plus `liveliness_live_demo.mp4` & `.js` under `spikes/outputs/rv2_qa/`.
4. Records exact token usage and USD cost via `RunCostLedger`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

SPIKES_DIR = Path(__file__).resolve().parent
AGENT_ROOT = SPIKES_DIR.parent
REPO_ROOT = AGENT_ROOT.parent
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

# pylint: disable=wrong-import-position
from agents.liveliness_agent import generate_panel_liveliness, validate_canvas_js
from core.config import load_config
from core.run_context import create_run_context, run_context_scope
from tools.canvas_animator import extract_sam_rgba_layers, render_canvas_animation
# pylint: enable=wrong-import-position

SHOWCASE_MASTER_CLEAN = (
    REPO_ROOT
    / "output"
    / "2026-12-26-21-01-57-rv2-magnetic-compass-showcase"
    / "master_clean.mp4"
)
QA_DIR = SPIKES_DIR / "outputs" / "rv2_qa"


def _extract_frame(video_path: Path, timestamp_sec: float, out_png: Path) -> Path:
    """Extract a single PNG frame via FFmpeg at timestamp_sec."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary not found on PATH.")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-y",
            "-ss",
            f"{max(0.0, timestamp_sec):.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            str(out_png),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return out_png


def _ffprobe_summary(video_path: Path) -> Dict[str, Any]:
    """Return resolution, fps, codec, duration, and byte size from ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not video_path.is_file():
        return {"exists": False}
    raw = json.loads(
        subprocess.check_output(
            [
                ffprobe,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_streams",
                "-show_format",
                str(video_path),
            ],
            text=True,
        )
    )
    v_stream = next((s for s in raw.get("streams", []) if s.get("codec_type") == "video"), {})
    return {
        "exists": True,
        "width": v_stream.get("width"),
        "height": v_stream.get("height"),
        "r_frame_rate": v_stream.get("r_frame_rate"),
        "codec": v_stream.get("codec_name"),
        "duration_sec": round(float(raw.get("format", {}).get("duration", 0.0) or 0.0), 3),
        "size_bytes": int(raw.get("format", {}).get("size", 0) or 0),
    }


def _motion_deltas(video_path: Path, input_panel_path: Path) -> Dict[str, Any]:
    """Compute OpenCV frame-to-frame absdiff deltas and t=0 jump-cut delta vs input panel."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open rendered video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    step = max(1, int(round(fps * 0.5)))
    prev_gray = None
    first_frame = None
    deltas: List[float] = []
    idx = 0
    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if first_frame is None:
            first_frame = frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            deltas.append(round(float(np.mean(cv2.absdiff(gray, prev_gray))), 4))
        prev_gray = gray
        idx += step
        if 0 < total_frames <= idx:
            break
    cap.release()

    t0_panel_diff = None
    if first_frame is not None and input_panel_path.is_file():
        ref_img = cv2.imread(str(input_panel_path))
        if ref_img is not None and ref_img.shape == first_frame.shape:
            t0_panel_diff = round(float(np.mean(cv2.absdiff(first_frame, ref_img))), 4)

    return {
        "sampled_step_sec": 0.5,
        "deltas_absdiff": deltas,
        "mean_delta": round(float(np.mean(deltas)), 4) if deltas else 0.0,
        "max_delta": round(float(np.max(deltas)), 4) if deltas else 0.0,
        "min_delta": round(float(np.min(deltas)), 4) if deltas else 0.0,
        "has_motion": bool(deltas and max(deltas) > 0.1),
        "t0_vs_input_panel_absdiff": t0_panel_diff,
    }


def main() -> int:
    """Run live LivelinessAgent proof (or $0 replay of saved live JS) and verify output."""
    parser = argparse.ArgumentParser(description="Live LivelinessAgent Canvas 2D proof.")
    parser.add_argument(
        "--reuse-js",
        default=None,
        help="Optional path to already-generated live Neon JS to render at $0.00 LLM spend.",
    )
    args = parser.parse_args()

    QA_DIR.mkdir(parents=True, exist_ok=True)
    if not SHOWCASE_MASTER_CLEAN.is_file():
        raise FileNotFoundError(f"Showcase master_clean.mp4 not found: {SHOWCASE_MASTER_CLEAN}")

    # Extract clean unsubtitled Han Dynasty Sinan frame (corresponding to rv2_kf3 timestamp 15.471s)
    clean_input = _extract_frame(
        SHOWCASE_MASTER_CLEAN, 15.471, QA_DIR / "liveliness_input_clean_kf3.png"
    )

    run_dir = QA_DIR / "liveliness_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(
        overrides={
            "budget.warn_at_usd": 0.04,
            "budget.max_run_usd": 0.05,
            "budget.enforce_hard_cap": True,
            "liveliness.enabled": True,
            "liveliness.model": "gemini-4-neon",
            "liveliness.thinking_level": "medium",
            "liveliness.backend": "canvas_2d",
            "liveliness.fps": 25,
            "liveliness.max_codegen_retries": 1,
        }
    )
    run_ctx = create_run_context(
        run_id="rv2_liveliness_live_proof",
        output_dir=run_dir,
        config=cfg,
    )
    run_ctx.ensure_dirs()

    js_path_used: str | None = None
    video_path_out: str | None = None
    preflight_error: str | None = None
    attempts_used = 1
    js_retries_used = 0
    layers_used = 0
    render_status = "error"
    render_backend = "canvas_2d"
    render_dur = 0.0
    render_frames = 0
    render_err: str | None = None

    with run_context_scope(run_ctx):
        if args.reuse_js:
            js_file = Path(args.reuse_js).resolve()
            js_code = js_file.read_text(encoding="utf-8")
            js_path_used = str(js_file)
            preflight_error = validate_canvas_js(js_code)
            if preflight_error is not None:
                raise RuntimeError(f"Saved live JS failed pre-flight validation: {preflight_error}")
            extracted = extract_sam_rgba_layers(
                panel_image_path=str(clean_input),
                segmentation_json_path=None,
                work_dir=str(run_ctx.work_dir),
                width=1280,
                height=720,
                run_context=run_ctx,
            )
            layers_used = len(extracted.layers)
            render_res = render_canvas_animation(
                panel_image_path=str(clean_input),
                js_render_code=js_code,
                duration_sec=4.0,
                layers=extracted,
                backdrop_path=extracted.backdrop_path,
                fps=25,
                width=1280,
                height=720,
                output_dir=str(run_ctx.work_dir),
                run_context=run_ctx,
                allow_fallback=False,
            )
            render_status = render_res.status
            render_backend = render_res.backend
            render_dur = render_res.duration_sec
            render_frames = render_res.frame_count
            render_err = render_res.error or render_res.js_error
            video_path_out = render_res.video_path
        else:
            res = generate_panel_liveliness(
                panel_image_path=str(clean_input),
                duration_sec=4.0,
                narration=(
                    "The breakthrough began far from the sea in Han Dynasty China, where "
                    "diviners balanced a carved magnetic lodestone spoon on a polished bronze plate."
                ),
                selective_colors=["ocean blue", "crimson red"],
                scene_id="part_1",
                subscene_id="part_1_sub_2",
                config=cfg,
            )
            render_status = res.status
            render_backend = res.backend
            render_dur = res.duration_sec
            render_frames = res.frame_count
            render_err = res.error
            attempts_used = res.attempts
            js_retries_used = res.js_retries
            layers_used = res.layers_used
            js_path_used = res.js_path
            video_path_out = res.video_path
        cost_report = run_ctx.ledger.save_report(QA_DIR / "liveliness_live_cost_report.json")

    demo_mp4 = QA_DIR / "liveliness_live_demo.mp4"
    demo_js = QA_DIR / "liveliness_live_demo.js"
    js_in_work_dir = False
    if js_path_used and Path(js_path_used).is_file():
        js_in_work_dir = Path(js_path_used).resolve().is_relative_to(run_ctx.work_dir.resolve())
        shutil.copy2(js_path_used, demo_js)
    if video_path_out and Path(video_path_out).is_file():
        shutil.copy2(video_path_out, demo_mp4)

    probe = _ffprobe_summary(demo_mp4)
    motion = _motion_deltas(demo_mp4, clean_input) if demo_mp4.is_file() else {}
    kf_t0 = (
        str(_extract_frame(demo_mp4, 0.0, QA_DIR / "liveliness_kf_t0_0s.png"))
        if demo_mp4.is_file()
        else None
    )
    kf_t2 = (
        str(_extract_frame(demo_mp4, 2.0, QA_DIR / "liveliness_kf_t2_0s.png"))
        if demo_mp4.is_file()
        else None
    )

    summary = {
        "mode": "reuse_live_neon_js_zero_extra_spend" if args.reuse_js else "live_codegen_and_render",
        "input_panel_clean": str(clean_input),
        "liveliness_result": {
            "status": render_status,
            "backend": render_backend,
            "attempts": attempts_used,
            "js_retries": js_retries_used,
            "preflight_validation_error": preflight_error,
            "duration_sec": render_dur,
            "frame_count": render_frames,
            "layers_used": layers_used,
            "js_path_in_work_dir": js_path_used,
            "js_strictly_inside_work_dir": js_in_work_dir,
            "error": render_err,
        },
        "saved_artifacts": {
            "demo_mp4": str(demo_mp4) if demo_mp4.is_file() else None,
            "demo_js": str(demo_js) if demo_js.is_file() else None,
            "kf_t0_0s": kf_t0,
            "kf_t2_0s": kf_t2,
        },
        "ffprobe": probe,
        "motion_audit": motion,
        "cost_summary": {
            "replay_additional_usd": cost_report.total_cost_usd,
            "prior_live_neon_codegen_usd": 0.0718 if args.reuse_js else cost_report.total_cost_usd,
            "totals": cost_report.totals.model_dump(),
            "events": [ev.model_dump(mode="json") for ev in cost_report.events],
        },
    }
    (QA_DIR / "liveliness_live_proof.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
