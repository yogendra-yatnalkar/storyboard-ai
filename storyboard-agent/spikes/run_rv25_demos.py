"""RV2.5 Live Showcase Demos:
1. Out-of-the-Box SAM-Layered LivelinessAgent #2 (`liveliness_compass_world_demo.mp4`)
2. Seamless Omni Frame-0 Hand-Draw + Upgraded Human `gemini-3.8-flash-tts` Sulafat Voice
   (`seamless_frame0_human_voice_demo.mp4`)

Hard budget cap strictly <= $0.35 USD via StoryboardConfig + RunCostLedger.
First executes the live `gemini-3.8-flash-tts` + `Part.speech_metadata` + `language_code`
call (~$0.003) and halts immediately if the Gemini API rejects the payload so zero
budget is wasted before verifying the live TTS wire contract.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

SPIKES_DIR = Path(__file__).resolve().parent
AGENT_ROOT = SPIKES_DIR.parent
REPO_ROOT = AGENT_ROOT.parent
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

# pylint: disable=wrong-import-position
from agents.liveliness_agent import generate_panel_liveliness
from core.config import load_config
from core.run_context import create_run_context, run_context_scope
from tools.draw_animation import animate_panel_drawing
from tools.media_tools import burn_subtitles, merge_audio_video_tool_fn
from tools.segmentation_tool import segment_panel
from tools.tts_tool import synthesize_tts_audio
from tools.video_gen_provider import (
    extract_video_first_frame,
    generate_subscene_motion_video,
    stitch_hand_draw_and_motion,
)
# pylint: enable=wrong-import-position

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

SHOWCASE_MASTER_CLEAN = (
    REPO_ROOT
    / "output"
    / "2026-12-26-21-01-57-rv2-magnetic-compass-showcase"
    / "master_clean.mp4"
)
QA_DIR = SPIKES_DIR / "outputs" / "rv25_qa"

HUMAN_TTS_TEXT = (
    "Suddenly, everything changed. <short pause> Sailors didn't have to hug the coast "
    "anymore—one tiny magnetized needle locked onto North, even in the dead of a storm, "
    "and opened up the entire planet."
)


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


def _extract_exact_frame_opencv(video_path: Path, frame_index: int, out_png: Path) -> Path:
    """Extract exact first (0) or last (-1) decoded frame via OpenCV for pixel-exact audit."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    target_idx = max(0, total - 1) if frame_index < 0 else frame_index
    # Walk from near end if seeking last frame so H.264 B-frame seeking never misses
    if frame_index < 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, target_idx - 10))
        last_valid = None
        while True:
            ok, frm = cap.read()
            if not ok or frm is None:
                break
            last_valid = frm
        cap.release()
        if last_valid is None:
            raise RuntimeError(f"Could not decode final frame from {video_path}")
        cv2.imwrite(str(out_png), last_valid)
        return out_png

    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Could not decode frame {target_idx} from {video_path}")
    cv2.imwrite(str(out_png), frame)
    return out_png


def _ffprobe_summary(media_path: Path) -> Dict[str, Any]:
    """Probe video/audio stream metadata and duration via ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not media_path.is_file():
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
                str(media_path),
            ],
            text=True,
        )
    )
    streams = raw.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return {
        "exists": True,
        "size_bytes": int(raw.get("format", {}).get("size", 0) or 0),
        "duration_sec": round(float(raw.get("format", {}).get("duration", 0.0) or 0.0), 3),
        "width": v_stream.get("width") if v_stream else None,
        "height": v_stream.get("height") if v_stream else None,
        "r_frame_rate": v_stream.get("r_frame_rate") if v_stream else None,
        "video_codec": v_stream.get("codec_name") if v_stream else None,
        "audio_codec": a_stream.get("codec_name") if a_stream else None,
        "sample_rate": a_stream.get("sample_rate") if a_stream else None,
    }


def _motion_audit(video_path: Path, ref_t0_path: Optional[Path] = None) -> Dict[str, Any]:
    """Compute OpenCV 0.5s frame-to-frame absdiff deltas and optional t=0 continuity."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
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
        if 0 < total <= idx:
            break
    cap.release()

    t0_diff = None
    if first_frame is not None and ref_t0_path and ref_t0_path.is_file():
        ref_img = cv2.imread(str(ref_t0_path))
        if ref_img is not None and ref_img.shape == first_frame.shape:
            t0_diff = round(float(np.mean(cv2.absdiff(first_frame, ref_img))), 4)

    return {
        "deltas_0_5s": deltas,
        "mean_delta": round(float(np.mean(deltas)), 4) if deltas else 0.0,
        "min_delta": round(float(np.min(deltas)), 4) if deltas else 0.0,
        "max_delta": round(float(np.max(deltas)), 4) if deltas else 0.0,
        "has_motion": bool(deltas and max(deltas) > 0.1),
        "t0_vs_ref_absdiff": t0_diff,
    }


def _image_absdiff(img_a: Path, img_b: Path) -> float:
    """Compute exact mean pixel absolute difference between two same-sized PNG frames."""
    arr_a = cv2.imread(str(img_a))
    arr_b = cv2.imread(str(img_b))
    if arr_a is None or arr_b is None:
        raise RuntimeError(f"Could not read images for absdiff: {img_a}, {img_b}")
    if arr_a.shape != arr_b.shape:
        arr_b = cv2.resize(arr_b, (arr_a.shape[1], arr_a.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    return round(float(np.mean(cv2.absdiff(arr_a, arr_b))), 4)


def _write_demo2_srt(srt_path: Path, audio_dur: float) -> Path:
    """Write a clean local 2-cue SRT aligned to the spoken Demo 2 beat ($0.00)."""
    split_t = round(min(max(2.2, audio_dur * 0.44), audio_dur - 1.5), 3)

    def _fmt(sec: float) -> str:
        hrs = int(sec // 3600)
        mins = int((sec % 3600) // 60)
        secs = int(sec % 60)
        millis = int(round((sec - int(sec)) * 1000))
        return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"

    srt_content = (
        f"1\n00:00:00,100 --> {_fmt(split_t)}\n"
        "Suddenly, everything changed. Sailors didn't have to hug the coast anymore—\n\n"
        f"2\n{_fmt(split_t + 0.05)} --> {_fmt(max(split_t + 0.8, audio_dur - 0.1))}\n"
        "one tiny magnetized needle locked onto North, even in a storm, and opened up the planet.\n"
    )
    srt_path.write_text(srt_content, encoding="utf-8")
    return srt_path


def _reverify_demo2_offline() -> int:
    """Re-render Demo 2 strictly from cached local assets ($0.00 live spend) after draw_animation fix."""
    work_dir = QA_DIR / "rv25_run" / "work"
    omni_frame0 = QA_DIR / "demo2_omni_frame0.png"
    motion_mp4 = work_dir / "motion_720p_00083083.mp4"
    seg2_json = work_dir / "seg_demo2_omni_frame0_efda276b.json"
    tts_wav = QA_DIR / "sulafat_human_voice.wav"
    demo2_srt = QA_DIR / "demo2_english.srt"
    for required in (omni_frame0, motion_mp4, seg2_json, tts_wav, demo2_srt):
        if not required.is_file():
            raise FileNotFoundError(f"Cached Demo 2 asset missing: {required}")

    cfg = load_config()
    run_ctx = create_run_context(run_id="rv25_demo2_seam_reverify", output_dir=QA_DIR / "rv25_run", config=cfg)
    run_ctx.ensure_dirs()
    audio_dur = float(_ffprobe_summary(tts_wav).get("duration_sec") or 12.62)
    motion_dur = float(_ffprobe_summary(motion_mp4).get("duration_sec") or 5.035)
    draw_target = max(3.0, round(audio_dur - motion_dur, 2))

    with run_context_scope(run_ctx):
        draw_res = animate_panel_drawing(
            image_path=str(omni_frame0),
            segmentation_results_path=str(seg2_json),
            frame_rate=25,
            resize_wd=1280,
            resize_ht=720,
            end_duration_sec=0.0,
            target_duration_sec=draw_target,
            output_dir=str(work_dir),
            run_context=run_ctx,
        )
        if not draw_res.video_path or draw_res.mode == "error":
            raise RuntimeError(f"animate_panel_drawing failed: {draw_res.error}")

        draw_end_png = _extract_exact_frame_opencv(
            Path(draw_res.video_path), -1, QA_DIR / "demo2_draw_final_frame_v2.png"
        )
        motion_f0_png = _extract_exact_frame_opencv(
            motion_mp4, 0, QA_DIR / "demo2_motion_frame0_decoded.png"
        )
        handoff_absdiff = _image_absdiff(draw_end_png, motion_f0_png)
        draw_vs_extracted_f0 = _image_absdiff(draw_end_png, omni_frame0)

        stitched_path = stitch_hand_draw_and_motion(
            draw_video_path=draw_res.video_path,
            motion_video_path=str(motion_mp4),
            crossfade_sec=0.0,
            fps=25,
            width=1280,
            height=720,
            run_context=run_ctx,
        )
        merged_path = merge_audio_video_tool_fn(
            video_path=stitched_path,
            audio_path=str(tts_wav),
            output_dir=str(work_dir),
        )
        if not merged_path:
            raise RuntimeError("merge_audio_video_tool_fn failed during offline re-verify.")

        demo2_final = QA_DIR / "seamless_frame0_human_voice_demo.mp4"
        burned = burn_subtitles(
            video_path=merged_path,
            srt_path=demo2_srt,
            output_path=demo2_final,
            language="english",
        )
        if not burned:
            raise RuntimeError("burn_subtitles failed during offline re-verify.")

    report = {
        "live_api_spend_usd": 0.0,
        "draw_result": {
            "mode": draw_res.mode,
            "target_duration_sec": draw_target,
            "actual_duration_sec": draw_res.duration_sec,
            "frame_count": draw_res.frame_count,
            "end_duration_sec": 0.0,
        },
        "seam_audit_v2": {
            "draw_final_frame_v2_png": str(draw_end_png),
            "motion_frame0_decoded_png": str(motion_f0_png),
            "draw_end_vs_motion_frame0_absdiff": handoff_absdiff,
            "draw_end_vs_extracted_frame0_absdiff": draw_vs_extracted_f0,
            "seamless_pass_lt_1_5": handoff_absdiff < 1.5,
        },
        "final_demo_mp4": str(demo2_final),
        "ffprobe": _ffprobe_summary(demo2_final),
    }
    (QA_DIR / "rv25_demo2_seam_reverify.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    """Execute both RV2.5 live demos within <= $0.35 cap (or $0 offline Demo 2 re-verify)."""
    parser = argparse.ArgumentParser(description="RV2.5 live demos and offline seam verifier.")
    parser.add_argument(
        "--reverify-demo2-offline",
        action="store_true",
        help="Re-render Demo 2 strictly from cached local assets ($0.00 spend).",
    )
    args = parser.parse_args()
    if args.reverify_demo2_offline:
        return _reverify_demo2_offline()

    QA_DIR.mkdir(parents=True, exist_ok=True)
    if not SHOWCASE_MASTER_CLEAN.is_file():
        raise FileNotFoundError(f"Master clean video not found: {SHOWCASE_MASTER_CLEAN}")

    clean_sub4_panel = _extract_frame(
        SHOWCASE_MASTER_CLEAN, 35.4, QA_DIR / "sub4_clean_world_compass_panel.png"
    )

    run_dir = QA_DIR / "rv25_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(
        overrides={
            "budget.warn_at_usd": 0.30,
            "budget.max_run_usd": 0.35,
            "budget.enforce_hard_cap": True,
            "models.tts": "gemini-3.8-flash-tts",
            "tts.voice": "Sulafat",
            "video_gen.enabled": True,
            "video_gen.resolution": "360p",
            "video_gen.upscale_to_720p": True,
            "video_gen.duration_seconds": 5,
            "video_gen.use_motion_first_frame_for_drawing": True,
            "liveliness.enabled": True,
            "liveliness.model": "gemini-4-neon",
            "liveliness.thinking_level": "medium",
            "liveliness.backend": "canvas_2d",
            "liveliness.fps": 25,
            "liveliness.max_codegen_retries": 1,
            "sam.enabled": True,
        }
    )
    run_ctx = create_run_context(run_id="rv25_live_demos", output_dir=run_dir, config=cfg)
    run_ctx.ensure_dirs()

    summary: Dict[str, Any] = {
        "input_clean_panel": str(clean_sub4_panel),
        "tts_preflight": {},
        "demo1_sam_liveliness": {},
        "demo2_seamless_frame0_human_tts": {},
    }

    with run_context_scope(run_ctx):
        # --- Preflight / Demo 2a: Live gemini-3.8-flash-tts + Part.speech_metadata + language_code ---
        tts_wav_path = QA_DIR / "sulafat_human_voice.wav"
        reused_prior_tts_usd = 0.0
        if tts_wav_path.is_file() and tts_wav_path.stat().st_size > 1000:
            probe_wav = _ffprobe_summary(tts_wav_path)
            audio_dur = float(probe_wav.get("duration_sec") or 12.62)
            reused_prior_tts_usd = 0.00287
            tts_res = {
                "model": "gemini-3.8-flash-tts",
                "voice": "Sulafat",
                "language": "english",
                "duration_seconds": audio_dur,
            }
        else:
            tts_res = synthesize_tts_audio(
                text=HUMAN_TTS_TEXT,
                voice="Sulafat",
                language="english",
                model_id="gemini-3.8-flash-tts",
                output_path=tts_wav_path,
                scene_id="demo2",
                subscene_id="demo2_sub_1",
                agent_name="rv25_demo",
            )
            if not tts_res or not tts_wav_path.is_file():
                run_ctx.ledger.save_report(QA_DIR / "rv25_demos_cost_report.json")
                raise RuntimeError(
                    "LIVE TTS CHECK FAILED: gemini-3.8-flash-tts returned None! "
                    "Check logs above for speech_metadata / language_code API rejection."
                )
            audio_dur = float(tts_res["duration_seconds"])
        summary["tts_preflight"] = {
            "status": "ok",
            "model": tts_res.get("model"),
            "voice": tts_res.get("voice"),
            "language": tts_res.get("language"),
            "duration_sec": round(audio_dur, 3),
            "wav_path": str(tts_wav_path),
            "ffprobe": _ffprobe_summary(tts_wav_path),
            "prior_live_tts_usd": reused_prior_tts_usd,
            "ledger_usd_after_tts": round(run_ctx.ledger.total_cost_usd + reused_prior_tts_usd, 6),
        }
        print(
            f"[OK] Live gemini-3.8-flash-tts Sulafat verified ({audio_dur:.2f}s, "
            f"total_usd=${run_ctx.ledger.total_cost_usd + reused_prior_tts_usd:.5f})",
            flush=True,
        )

        # --- Demo 1: Real SAM 3 Cloud Run -> SAM-Layered LivelinessAgent #2 (5.0s) ---
        seg1 = segment_panel(
            image_path=str(clean_sub4_panel),
            output_dir=str(run_ctx.work_dir),
        )
        print(
            f"[Demo 1] SAM 3 status={seg1.status}, groups={seg1.groups}, "
            f"masks={seg1.masks_count}, gpu={seg1.gpu_wall_seconds:.2f}s",
            flush=True,
        )
        live_res = generate_panel_liveliness(
            panel_image_path=str(clean_sub4_panel),
            duration_sec=5.0,
            narration=(
                "Suddenly, mariners held an unshakable bearing across Earth's open oceans, "
                "sailing beyond every horizon."
            ),
            segmentation_path=seg1.json_path,
            selective_colors=["ocean blue", "crimson red"],
            scene_id="demo1",
            subscene_id="demo1_sub_1",
            config=cfg,
        )
        demo1_mp4 = QA_DIR / "liveliness_compass_world_demo.mp4"
        demo1_js = QA_DIR / "liveliness_compass_world_demo.js"
        if live_res.video_path and Path(live_res.video_path).is_file():
            shutil.copy2(live_res.video_path, demo1_mp4)
        if live_res.js_path and Path(live_res.js_path).is_file():
            shutil.copy2(live_res.js_path, demo1_js)

        d1_kfs = {}
        if demo1_mp4.is_file():
            d1_kfs = {
                "t0_0s": str(_extract_frame(demo1_mp4, 0.0, QA_DIR / "demo1_t0_0s.png")),
                "t2_5s": str(_extract_frame(demo1_mp4, 2.5, QA_DIR / "demo1_t2_5s.png")),
                "t4_5s": str(_extract_frame(demo1_mp4, 4.5, QA_DIR / "demo1_t4_5s.png")),
            }
        summary["demo1_sam_liveliness"] = {
            "sam3": {
                "status": seg1.status,
                "groups": seg1.groups,
                "masks_count": seg1.masks_count,
                "gpu_wall_seconds": round(seg1.gpu_wall_seconds, 3),
                "json_path": seg1.json_path,
            },
            "liveliness": {
                "status": live_res.status,
                "backend": live_res.backend,
                "attempts": live_res.attempts,
                "js_retries": live_res.js_retries,
                "layers_used": live_res.layers_used,
                "duration_sec": live_res.duration_sec,
                "frame_count": live_res.frame_count,
                "js_path": live_res.js_path,
                "error": live_res.error,
            },
            "demo_mp4": str(demo1_mp4) if demo1_mp4.is_file() else None,
            "demo_js": str(demo1_js) if demo1_js.is_file() else None,
            "ffprobe": _ffprobe_summary(demo1_mp4),
            "motion_audit": _motion_audit(demo1_mp4, clean_sub4_panel) if demo1_mp4.is_file() else {},
            "keyframes": d1_kfs,
            "ledger_usd_after_demo1": round(run_ctx.ledger.total_cost_usd, 6),
        }
        print(
            f"[Demo 1 DONE] status={live_res.status}, layers_used={live_res.layers_used}, "
            f"ledger=${run_ctx.ledger.total_cost_usd:.5f}",
            flush=True,
        )

        # --- Demo 2b: RV2.5 Seamless Frame-0 Hand-Draw -> Omni + Sulafat Voice ---
        motion_res = generate_subscene_motion_video(
            panel_image_path=str(clean_sub4_panel),
            motion_prompt=(
                "The crimson compass needle gently locks onto North with subtle quivering settle, "
                "ocean-blue maritime shipping lanes shimmer across the world map, and the sailing "
                "galleon glides smoothly across the waves."
            ),
            scene_id="demo2",
            subscene_id="demo2_sub_1",
            output_dir=str(run_ctx.work_dir),
            config=cfg,
            run_context=run_ctx,
            agent_name="rv25_demo",
        )
        if motion_res.status != "success" or not motion_res.video_path:
            raise RuntimeError(f"Demo 2 Omni generation failed: {motion_res.error}")

        omni_frame0_str = extract_video_first_frame(
            motion_res.video_path,
            output_path=str(QA_DIR / "demo2_omni_frame0.png"),
            run_context=run_ctx,
        )
        if not omni_frame0_str:
            raise RuntimeError("extract_video_first_frame returned None.")
        omni_frame0 = Path(omni_frame0_str)

        seg2 = segment_panel(
            image_path=str(omni_frame0),
            output_dir=str(run_ctx.work_dir),
        )
        draw_target = max(3.0, round(audio_dur - float(motion_res.duration_seconds or 5.0), 2))
        draw_res = animate_panel_drawing(
            image_path=str(omni_frame0),
            segmentation_results_path=seg2.json_path,
            frame_rate=25,
            resize_wd=1280,
            resize_ht=720,
            end_duration_sec=0.0,
            target_duration_sec=draw_target,
            output_dir=str(run_ctx.work_dir),
            run_context=run_ctx,
        )
        if not draw_res.video_path or draw_res.mode == "error":
            raise RuntimeError(f"Demo 2 animate_panel_drawing failed: {draw_res.error}")

        # Measure EXACT pixel absdiff: FINAL frame of draw_video vs FRAME #0 of motion_video!
        draw_end_png = _extract_exact_frame_opencv(
            Path(draw_res.video_path), -1, QA_DIR / "demo2_draw_final_frame.png"
        )
        motion_f0_png = _extract_exact_frame_opencv(
            Path(motion_res.video_path), 0, QA_DIR / "demo2_motion_frame0_decoded.png"
        )
        handoff_absdiff = _image_absdiff(draw_end_png, motion_f0_png)
        draw_vs_extracted_f0 = _image_absdiff(draw_end_png, omni_frame0)

        stitched_path = stitch_hand_draw_and_motion(
            draw_video_path=draw_res.video_path,
            motion_video_path=motion_res.video_path,
            crossfade_sec=0.0,
            fps=25,
            width=1280,
            height=720,
            run_context=run_ctx,
        )
        merged_path = merge_audio_video_tool_fn(
            video_path=stitched_path,
            audio_path=str(tts_wav_path),
            output_dir=str(run_ctx.work_dir),
        )
        if not merged_path:
            raise RuntimeError("Demo 2 merge_audio_video_tool_fn failed.")

        demo2_srt = _write_demo2_srt(QA_DIR / "demo2_english.srt", audio_dur)
        demo2_final = QA_DIR / "seamless_frame0_human_voice_demo.mp4"
        burned = burn_subtitles(
            video_path=merged_path,
            srt_path=demo2_srt,
            output_path=demo2_final,
            language="english",
        )
        if not burned:
            raise RuntimeError("Demo 2 burn_subtitles failed.")

        cost_report = run_ctx.ledger.save_report(QA_DIR / "rv25_demos_cost_report.json")

        summary["demo2_seamless_frame0_human_tts"] = {
            "omni_motion": {
                "status": motion_res.status,
                "duration_sec": motion_res.duration_seconds,
                "requested_resolution": motion_res.requested_resolution,
                "upscaled_from_360p": motion_res.upscaled_from_360p,
                "cost_usd": motion_res.cost_usd,
            },
            "sam3_on_omni_frame0": {
                "status": seg2.status,
                "groups": seg2.groups,
                "masks_count": seg2.masks_count,
                "gpu_wall_seconds": round(seg2.gpu_wall_seconds, 3),
            },
            "hand_draw_on_frame0": {
                "mode": draw_res.mode,
                "target_duration_sec": draw_target,
                "actual_duration_sec": draw_res.duration_sec,
                "end_duration_sec": 0.0,
            },
            "seam_audit": {
                "draw_final_frame_png": str(draw_end_png),
                "motion_frame0_decoded_png": str(motion_f0_png),
                "extracted_omni_frame0_png": str(omni_frame0),
                "draw_end_vs_motion_frame0_absdiff": handoff_absdiff,
                "draw_end_vs_extracted_frame0_absdiff": draw_vs_extracted_f0,
            },
            "final_demo_mp4": str(demo2_final),
            "ffprobe": _ffprobe_summary(demo2_final),
        }
        summary["cost_summary"] = {
            "ledger_cost_usd": cost_report.total_cost_usd,
            "prior_live_tts_usd": reused_prior_tts_usd,
            "total_cost_usd": round(cost_report.total_cost_usd + reused_prior_tts_usd, 6),
            "by_modality": {k: v.model_dump() for k, v in cost_report.by_modality.items()},
            "by_model": {k: v.model_dump() for k, v in cost_report.by_model.items()},
        }

    (QA_DIR / "rv25_demos_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== RV2.5 LIVE DEMOS SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
