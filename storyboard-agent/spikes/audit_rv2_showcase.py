"""Local-Only ($0.00) Technical, Motion-Audit & Visual QA Script for RV2 Showcase.

Inspects a completed Storyboard AI v2 run folder produced by `storyboard-agent/main.py`:
1. Parses `manifest.json`, `cost_report.json`, and `sessions.db` (if present) for exact
   artifact paths, `work/` cleanup status, per-sub-scene durations/calls (`audio_sec`,
   `draw_target_sec`, `motion_sec`, `liveliness_applied`, `video_gen_calls`,
   `av_sync_action`), and exact itemized USD + USD/min.
2. Runs `ffprobe` on `master_clean.mp4` and `master_subtitled_english.mp4`.
3. Runs a local OpenCV motion audit sampling `master_subtitled_english.mp4` every `0.5s`
   (`cv2.absdiff` on BOTH full-frame and upper-85% artwork-only band so subtitle swaps
   cannot mask frozen art!) and computes longest contiguous static stretch (seconds).
4. Extracts 6 PNG keyframes into `storyboard-agent/spikes/outputs/rv2_qa/` covering
   full-bleed 16:9 widescreen framing, burned English subtitles, hand-drawing, Omni
   360p->720p motion, and Canvas 2D liveliness (if triggered).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

SPIKES_DIR = Path(__file__).resolve().parent
AGENT_ROOT = SPIKES_DIR.parent
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

# pylint: disable=wrong-import-position
from core.manifest import load_cost_report, load_manifest
# pylint: enable=wrong-import-position

DEFAULT_QA_DIR = SPIKES_DIR / "outputs" / "rv2_qa"


def _ffprobe_summary(video_path: Path) -> Dict[str, Any]:
    """Return resolution, fps, codecs, duration, and file size via ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not video_path.is_file():
        return {"exists": video_path.is_file(), "error": "missing ffprobe or video"}
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    raw = json.loads(proc.stdout)
    streams = raw.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return {
        "exists": True,
        "path": str(video_path),
        "size_bytes": int(raw.get("format", {}).get("size", 0) or 0),
        "duration_sec": round(float(raw.get("format", {}).get("duration", 0.0) or 0.0), 3),
        "width": v_stream.get("width"),
        "height": v_stream.get("height"),
        "r_frame_rate": v_stream.get("r_frame_rate"),
        "video_codec": v_stream.get("codec_name"),
        "has_audio": a_stream is not None,
        "audio_codec": a_stream.get("codec_name") if a_stream else None,
        "audio_duration_sec": (
            round(float(a_stream.get("duration", 0.0) or 0.0), 3) if a_stream else 0.0
        ),
    }


def _load_session_exec_result(run_dir: Path) -> Dict[str, Any]:
    """Read `executive_production_result` from ADK SQLite `sessions.db` if available."""
    db_path = run_dir / "sessions.db"
    if not db_path.is_file():
        return {}
    try:
        with sqlite3.connect(str(db_path)) as conn:
            cur = conn.cursor()
            tables = [row[0] for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            if "sessions" not in tables:
                return {}
            cols = [row[1] for row in cur.execute("PRAGMA table_info(sessions)")]
            if "state" not in cols:
                return {}
            rows = cur.execute("SELECT state FROM sessions ORDER BY rowid DESC LIMIT 1").fetchall()
            if not rows or not rows[0][0]:
                return {}
            raw_state = rows[0][0]
            state_obj = json.loads(raw_state) if isinstance(raw_state, str) else {}
            return dict(state_obj.get("executive_production_result") or {})
    except Exception:  # pylint: disable=broad-exception-caught
        return {}


def _run_motion_audit(
    video_path: Path,
    sample_interval_sec: float = 0.5,
    static_diff_threshold: float = 0.35,
) -> Dict[str, Any]:
    """Sample frames every 0.5s and measure longest contiguous static stretch via cv2.absdiff."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = total_frames / fps if fps > 0 else 0.0

    step_frames = max(1, int(round(fps * sample_interval_sec)))
    prev_full: Optional[np.ndarray] = None
    prev_art: Optional[np.ndarray] = None

    samples: List[Dict[str, Any]] = []
    frame_idx = 0
    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        timestamp = frame_idx / fps
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        art_crop = gray[: int(gray.shape[0] * 0.84), :]

        if prev_full is not None and prev_art is not None:
            full_diff = float(np.mean(cv2.absdiff(gray, prev_full)))
            art_diff = float(np.mean(cv2.absdiff(art_crop, prev_art)))
            samples.append(
                {
                    "t_sec": round(timestamp, 2),
                    "full_absdiff": round(full_diff, 4),
                    "art_absdiff": round(art_diff, 4),
                    "art_static": art_diff < static_diff_threshold,
                    "full_static": full_diff < static_diff_threshold,
                }
            )
        prev_full = gray
        prev_art = art_crop
        frame_idx += step_frames
        if 0 < total_frames <= frame_idx:
            break
    cap.release()

    def _longest_stretches(flag_key: str) -> Tuple[float, List[Dict[str, Any]]]:
        longest = 0.0
        stretches: List[Dict[str, Any]] = []
        run_start: Optional[float] = None
        run_count = 0
        for item in samples:
            if item[flag_key]:
                if run_start is None:
                    run_start = item["t_sec"] - sample_interval_sec
                run_count += 1
            elif run_start is not None:
                dur = round(run_count * sample_interval_sec, 2)
                longest = max(longest, dur)
                if dur >= 1.5:
                    stretches.append(
                        {"start_sec": round(run_start, 2), "end_sec": item["t_sec"], "duration_sec": dur}
                    )
                run_start = None
                run_count = 0
        if run_start is not None:
            dur = round(run_count * sample_interval_sec, 2)
            longest = max(longest, dur)
            if dur >= 1.5:
                stretches.append(
                    {
                        "start_sec": round(run_start, 2),
                        "end_sec": round(samples[-1]["t_sec"], 2),
                        "duration_sec": dur,
                    }
                )
        return longest, stretches

    longest_art_static, art_stretches = _longest_stretches("art_static")
    longest_full_static, full_stretches = _longest_stretches("full_static")
    active_art_pct = (
        round(100.0 * sum(1 for s in samples if not s["art_static"]) / len(samples), 1)
        if samples
        else 0.0
    )
    return {
        "sample_interval_sec": sample_interval_sec,
        "static_diff_threshold": static_diff_threshold,
        "duration_sec": round(duration_sec, 3),
        "sample_pairs": len(samples),
        "active_artwork_motion_pct": active_art_pct,
        "longest_contiguous_art_static_sec": longest_art_static,
        "longest_contiguous_full_static_sec": longest_full_static,
        "art_static_stretches_ge_1_5s": art_stretches,
        "full_static_stretches_ge_1_5s": full_stretches,
    }


def _extract_frame(video_path: Path, timestamp_sec: float, out_png: Path) -> Optional[str]:
    """Extract a single PNG frame via FFmpeg at timestamp_sec."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not video_path.is_file():
        return None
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
    return str(out_png) if out_png.is_file() else None


def audit_run(run_dir: Path, qa_dir: Path) -> Dict[str, Any]:
    """Run full offline ($0.00) technical, cost, motion, and keyframe QA audit."""
    qa_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(run_dir / "manifest.json")
    cost_report = load_cost_report(run_dir / "cost_report.json")
    exec_result = _load_session_exec_result(run_dir)

    # Index session SubSceneProductionResults and CostEvents by subscene_id
    exec_subs: Dict[str, Dict[str, Any]] = {}
    for scene_item in exec_result.get("scene_results") or []:
        for sub in scene_item.get("subscenes") or []:
            if sub.get("subscene_id"):
                exec_subs[str(sub["subscene_id"])] = sub

    cost_by_sub: Dict[str, Dict[str, Any]] = {}
    for event in cost_report.events:
        if not event.subscene_id:
            continue
        bucket = cost_by_sub.setdefault(
            event.subscene_id,
            {"tts_sec": 0.0, "video_sec": 0.0, "video_calls": 0, "liveliness_llm_calls": 0},
        )
        bucket["tts_sec"] = round(bucket["tts_sec"] + float(event.tts_seconds or 0.0), 3)
        bucket["video_sec"] = round(bucket["video_sec"] + float(event.video_seconds or 0.0), 3)
        if event.modality == "video":
            bucket["video_calls"] += 1
        if "liveliness" in (event.agent_name or "").lower():
            bucket["liveliness_llm_calls"] += 1

    # Build per-sub-scene timeline & durations
    subscene_metrics: List[Dict[str, Any]] = []
    cursor_sec = 0.0
    for scene_entry in manifest.scenes:
        for sub in scene_entry.subscenes:
            sub_id = sub.subscene_id
            exec_sub = exec_subs.get(sub_id, {})
            cost_bucket = cost_by_sub.get(sub_id, {})
            total_sub = round(float(sub.duration_seconds), 3)
            audio_sec = cost_bucket.get("tts_sec", 0.0)
            motion_sec = cost_bucket.get("video_sec", 0.0)
            draw_target = exec_sub.get("draw_target_duration_sec")
            liveliness_applied = bool(exec_sub.get("liveliness_applied", False))
            av_action = exec_sub.get("av_sync_action", "unknown")
            est_draw = round(float(draw_target), 3) if draw_target is not None else None
            est_post_draw_motion = round(max(0.0, total_sub - (est_draw or 0.0)), 3)
            est_liveliness = (
                round(max(0.0, total_sub - (est_draw or 0.0) - motion_sec), 3)
                if liveliness_applied
                else 0.0
            )
            est_static_hold = (
                round(max(0.0, total_sub - (est_draw or 0.0) - motion_sec - est_liveliness), 3)
                if est_draw is not None
                else None
            )
            subscene_metrics.append(
                {
                    "subscene_id": sub_id,
                    "panel_index": sub.panel_index,
                    "start_sec": round(cursor_sec, 3),
                    "end_sec": round(cursor_sec + total_sub, 3),
                    "total_duration_sec": total_sub,
                    "audio_sec": audio_sec,
                    "draw_target_sec": est_draw,
                    "motion_sec": motion_sec,
                    "video_gen_calls": cost_bucket.get(
                        "video_calls", exec_sub.get("motion_video_calls", 0)
                    ),
                    "video_motion_used": sub.video_motion_used,
                    "liveliness_applied": liveliness_applied,
                    "liveliness_llm_calls": cost_bucket.get("liveliness_llm_calls", 0),
                    "est_liveliness_sec": est_liveliness,
                    "est_static_hold_sec": est_static_hold,
                    "av_sync_action": av_action,
                    "post_draw_sec": est_post_draw_motion,
                    "text_overlay_applied": sub.text_overlay_applied,
                }
            )
            cursor_sec += total_sub

    master_clean = run_dir / "master_clean.mp4"
    master_sub = run_dir / "master_subtitled_english.mp4"
    transcript_path = run_dir / "transcript.json"
    srt_path = run_dir / "subtitles_english.srt"

    motion_audit = _run_motion_audit(master_sub)

    # Pick 6 smart keyframes spanning all 4 sub-scenes, hand-draw, Omni motion, subtitles, & liveliness
    target_kf_specs: List[Tuple[str, float, str]] = []
    if len(subscene_metrics) >= 4:
        sub_1 = subscene_metrics[0]
        sub_2 = subscene_metrics[1]
        sub_3 = subscene_metrics[2]
        sub_4 = subscene_metrics[3]
        target_kf_specs = [
            (
                "rv2_kf1_sub1_hand_draw",
                sub_1["start_sec"] + min(2.0, sub_1["total_duration_sec"] * 0.25),
                "sub1 hand-draw",
            ),
            (
                "rv2_kf2_sub1_omni_motion",
                sub_1["end_sec"] - min(2.5, sub_1["total_duration_sec"] * 0.25),
                "sub1 omni motion",
            ),
            (
                "rv2_kf3_sub2_widescreen_sub",
                sub_2["start_sec"] + sub_2["total_duration_sec"] * 0.65,
                "sub2 widescreen+sub",
            ),
            (
                "rv2_kf4_sub3_widescreen_sub",
                sub_3["start_sec"] + sub_3["total_duration_sec"] * 0.65,
                "sub3 widescreen+sub",
            ),
            (
                "rv2_kf5_sub4_draw_or_mid",
                sub_4["start_sec"] + sub_4["total_duration_sec"] * 0.35,
                "sub4 draw/mid",
            ),
            (
                "rv2_kf6_sub4_omni_or_liveliness",
                max(0.5, sub_4["end_sec"] - 1.5),
                "sub4 climax/liveliness",
            ),
        ]
        # If any sub-scene triggered liveliness, ensure kf6 lands inside its liveliness tail
        live_sub = next((m for m in subscene_metrics if m["liveliness_applied"]), None)
        if live_sub is not None:
            target_kf_specs[5] = (
                "rv2_kf6_liveliness_canvas2d",
                max(live_sub["start_sec"] + 0.5, live_sub["end_sec"] - 1.2),
                f"{live_sub['subscene_id']} liveliness Canvas 2D",
            )
    else:
        dur = motion_audit["duration_sec"] or 40.0
        for idx in range(6):
            ts_val = (idx + 0.5) * dur / 6.0
            target_kf_specs.append((f"rv2_kf{idx + 1}", ts_val, f"uniform {idx + 1}/6"))

    keyframes: Dict[str, Any] = {}
    for kf_name, ts_val, desc in target_kf_specs:
        keyframes[kf_name] = {
            "timestamp_sec": round(ts_val, 3),
            "description": desc,
            "path": _extract_frame(master_sub, ts_val, qa_dir / f"{kf_name}.png"),
        }

    report = {
        "run_dir": str(run_dir),
        "run_id": manifest.run_id,
        "status": manifest.status,
        "title": manifest.title,
        "artifacts_verified": {
            "master_clean_mp4": master_clean.is_file(),
            "master_subtitled_english_mp4": master_sub.is_file(),
            "transcript_json": transcript_path.is_file(),
            "subtitles_english_srt": srt_path.is_file(),
            "manifest_json": (run_dir / "manifest.json").is_file(),
            "cost_report_json": (run_dir / "cost_report.json").is_file(),
            "work_dir_cleaned_flag": manifest.work_dir_cleaned,
            "work_dir_exists_on_disk": (run_dir / "work").exists(),
            "root_files": sorted(p.name for p in run_dir.iterdir()),
        },
        "ffprobe": {
            "master_clean": _ffprobe_summary(master_clean),
            "master_subtitled_english": _ffprobe_summary(master_sub),
        },
        "subscenes": subscene_metrics,
        "motion_audit": motion_audit,
        "cost_summary": {
            "total_cost_usd": cost_report.total_cost_usd,
            "video_duration_seconds": cost_report.video_duration_seconds,
            "usd_per_minute": cost_report.usd_per_minute,
            "pricing_metadata": cost_report.pricing_metadata,
            "by_modality": {k: v.model_dump() for k, v in cost_report.by_modality.items()},
            "by_agent": {k: v.model_dump() for k, v in cost_report.by_agent.items()},
            "by_model": {k: v.model_dump() for k, v in cost_report.by_model.items()},
        },
        "keyframes": keyframes,
    }
    out_json = qa_dir / "rv2_showcase_audit.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> int:
    """CLI entrypoint for local $0.00 RV2 showcase audit."""
    parser = argparse.ArgumentParser(description="Audit completed RV2 showcase video locally ($0).")
    parser.add_argument("--run-dir", required=True, help="Path to completed run output folder.")
    parser.add_argument("--qa-dir", default=str(DEFAULT_QA_DIR), help="Directory for QA outputs.")
    args = parser.parse_args()
    audit_run(Path(args.run_dir).resolve(), Path(args.qa_dir).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
