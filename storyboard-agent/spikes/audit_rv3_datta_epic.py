"""Local-Only ($0.00) Technical, Motion-Audit & Visual QA Script for RV3 Datta Epic.

Inspects a completed 6-Part Marathi RV3 run folder produced by ``storyboard-agent/main.py``:
1. Verifies root artifacts (``master_subtitled_marathi.mp4``, ``master_clean.mp4``,
   ``transcript.json``, ``subtitles_marathi.srt``, ``manifest.json``, ``cost_report.json``,
   and ``work/`` cleanup).
2. Runs ``ffprobe`` + FFmpeg ``volumedetect`` on master MP4s.
3. Runs OpenCV ``0.5s`` motion audit across the full ~5-min video (upper-84% artwork band
   + full-frame) reporting ``%`` active artwork motion and longest static stretch.
4. Counts proactive Marathi ``<svg>`` callouts, ``LivelinessAgent`` triggers, SAM 3 calls,
   ``gemini-omni-1.2-flash`` ``360p->720p`` motion calls, Lyria 3.5 BGM, Color Bible, and
   exact itemized ``cost_report.json`` breakdown + USD/min.
5. Extracts 8 keyframes spread across Chapters 1-6 (snapped onto active Marathi words from
   ``transcript.json``) into ``storyboard-agent/spikes/outputs/rv3_datta_qa/``.
"""

from __future__ import annotations

import argparse
import json
import re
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
from core.manifest import load_cost_report, load_manifest, load_transcript
# pylint: enable=wrong-import-position

DEFAULT_QA_DIR = SPIKES_DIR / "outputs" / "rv3_datta_qa"


def _ffprobe_summary(video_path: Path) -> Dict[str, Any]:
    """Return resolution, fps, codecs, sample rate, duration, and file size via ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not video_path.is_file():
        return {"exists": video_path.is_file(), "error": "missing ffprobe or video"}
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
        "sample_rate": a_stream.get("sample_rate") if a_stream else None,
        "channels": a_stream.get("channels") if a_stream else None,
        "audio_duration_sec": (
            round(float(a_stream.get("duration", 0.0) or 0.0), 3) if a_stream else 0.0
        ),
    }


def _volumedetect(video_path: Path) -> Dict[str, Optional[float]]:
    """Measure mean_volume and max_volume (dB) using FFmpeg volumedetect."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not video_path.is_file():
        return {"mean_volume_db": None, "max_volume_db": None}
    proc = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-i",
            str(video_path),
            "-af",
            "volumedetect",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    mean_m = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", proc.stderr)
    max_m = re.search(r"max_volume:\s*([-\d.]+)\s*dB", proc.stderr)
    return {
        "mean_volume_db": float(mean_m.group(1)) if mean_m else None,
        "max_volume_db": float(max_m.group(1)) if max_m else None,
    }


def _load_session_exec_result(run_dir: Path) -> Dict[str, Any]:
    """Read ``executive_production_result`` from ADK SQLite ``sessions.db`` if available."""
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
    """Sample frames every 0.5s and measure active artwork motion % and longest static stretch."""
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
    """Extract a single PNG frame via FFmpeg at ``timestamp_sec``."""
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


def _snap_to_spoken_word(
    target_sec: float,
    words: List[Any],
    window_sec: float = 2.0,
) -> Tuple[float, str]:
    """Snap ``target_sec`` onto the midpoint of the nearest spoken word within ``window_sec``."""
    best_ts = target_sec
    best_word = ""
    best_dist = window_sec + 1.0
    for word in words:
        mid = 0.5 * (float(word.start_sec) + float(word.end_sec))
        dist = abs(mid - target_sec)
        if dist < best_dist and dist <= window_sec:
            best_dist = dist
            best_ts = mid
            best_word = str(word.word)
    return round(best_ts, 3), best_word


def _parse_log_counters(log_path: Optional[Path]) -> Dict[str, int]:
    """Extract exact SAM 3 / ink_stroke / foley / BGM / SVG / liveliness log counts."""
    if log_path is None or not log_path.is_file():
        return {}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    return {
        "sam3_success_lines": len(re.findall(r"SAM 3 segmentation SUCCESS|SAM3.*groups=", text, re.I)),
        "sam3_fallback_lines": len(re.findall(r"SAM 3.*fallback|SAM 3.*failed", text, re.I)),
        "omni_success_lines": len(re.findall(r"Gemini Omni video SUCCESS|upscaled to 720p", text, re.I)),
        "svg_overlay_lines": len(re.findall(r"Text overlay SUCCESS|apply_text_overlays", text, re.I)),
        "liveliness_success_lines": len(re.findall(r"Liveliness.*SUCCESS|Canvas 2D.*SUCCESS", text, re.I)),
        "marker_foley_lines": len(re.findall(r"Marker foley", text, re.I)),
        "lyria_bgm_lines": len(re.findall(r"Lyria BGM generated|BGM mix SUCCESS", text, re.I)),
        "single_pass_tts_lines": len(re.findall(r"Single-pass scene narration|TTS audio generated", text, re.I)),
        "errors_or_tracebacks": len(re.findall(r"Traceback \(most recent call last\)", text)),
    }


def _select_8_chapter_keyframes(
    scene_spans: List[Dict[str, Any]],
    subscene_metrics: List[Dict[str, Any]],
    total_dur: float,
    tx_words: List[Any],
) -> List[Tuple[str, float, str, str]]:
    """Build 8 well-distributed keyframe specs across Chapters 1-6."""
    specs: List[Tuple[str, float, str]] = []
    if len(scene_spans) >= 6:
        ch1, ch2, ch3, ch4, ch5, ch6 = scene_spans[:6]
        ch1_subs = [m for m in subscene_metrics if m["scene_number"] == ch1["scene_number"]]
        svg_sub = next(
            (m for m in subscene_metrics if m["text_overlay_applied"] and m["scene_number"] in (1, 2)),
            None,
        )
        svg_mid_ts = (
            svg_sub["start_sec"] + svg_sub["total_duration_sec"] * 0.65
            if svg_sub is not None
            else ch1["start_sec"] + (ch1["end_sec"] - ch1["start_sec"]) * 0.72
        )
        first_draw_ts = (
            ch1_subs[0]["start_sec"] + min(2.0, ch1_subs[0]["total_duration_sec"] * 0.25)
            if ch1_subs
            else ch1["start_sec"] + 2.0
        )
        ch4_mid = ch4["start_sec"] + (ch4["end_sec"] - ch4["start_sec"]) * 0.30
        ch4_late = ch4["start_sec"] + (ch4["end_sec"] - ch4["start_sec"]) * 0.75
        specs = [
            ("kf1_ch1_ink_draw", first_draw_ts, "Ch1 ink-stroke drawing"),
            ("kf2_ch1_svg_wordpop", svg_mid_ts, "Ch1/2 SVG callout + Marathi word-pop"),
            (
                "kf3_ch2_narada_tridevis",
                ch2["start_sec"] + (ch2["end_sec"] - ch2["start_sec"]) * 0.55,
                "Ch2 Narada & Tridevis",
            ),
            (
                "kf4_ch3_tridevas_test",
                ch3["start_sec"] + (ch3["end_sec"] - ch3["start_sec"]) * 0.55,
                "Ch3 Tridevas guest test",
            ),
            ("kf5_ch4_miracle_start", ch4_mid, "Ch4 Sati Anasuya miracle"),
            ("kf6_ch4_three_babies", ch4_late, "Ch4 three radiant babies"),
            (
                "kf7_ch5_tridevis_forgiveness",
                ch5["start_sec"] + (ch5["end_sec"] - ch5["start_sec"]) * 0.55,
                "Ch5 Tridevis forgiveness",
            ),
            (
                "kf8_ch6_datta_avatar_finale",
                max(0.5, min(ch6["end_sec"] - 4.0, total_dur - 4.0)),
                "Ch6 Shri Dattatreya finale",
            ),
        ]
    else:
        for idx in range(8):
            ts_val = (idx + 0.5) * max(10.0, total_dur) / 8.0
            specs.append((f"kf{idx + 1}_uniform", ts_val, f"Uniform {idx + 1}/8"))

    resolved: List[Tuple[str, float, str, str]] = []
    for idx, (name, raw_ts, desc) in enumerate(specs):
        # Keep kf1 exact for mid-draw ink-stroke capture; snap kf2..kf8 to active spoken words
        if idx == 0:
            ts_val, active_word = round(raw_ts, 3), ""
        else:
            ts_val, active_word = _snap_to_spoken_word(raw_ts, tx_words, window_sec=2.0)
        resolved.append((name, ts_val, desc, active_word))
    return resolved


def audit_run(run_dir: Path, qa_dir: Path, log_path: Optional[Path] = None) -> Dict[str, Any]:
    """Run full offline ($0.00) technical, audio, motion, cost, and 8-keyframe QA audit."""
    qa_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(run_dir / "manifest.json")
    cost_report = load_cost_report(run_dir / "cost_report.json")
    exec_result = _load_session_exec_result(run_dir)

    transcript_path = run_dir / "transcript.json"
    tx_doc = load_transcript(transcript_path) if transcript_path.is_file() else None
    tx_words = list(tx_doc.words) if tx_doc else []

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
            {"video_sec": 0.0, "video_calls": 0, "liveliness_llm_calls": 0},
        )
        bucket["video_sec"] = round(bucket["video_sec"] + float(event.video_seconds or 0.0), 3)
        if event.modality == "video":
            bucket["video_calls"] += 1
        if "liveliness" in (event.agent_name or "").lower():
            bucket["liveliness_llm_calls"] += 1

    subscene_metrics: List[Dict[str, Any]] = []
    scene_spans: List[Dict[str, Any]] = []
    cursor_sec = 0.0
    for scene_entry in manifest.scenes:
        sc_start = cursor_sec
        for sub in scene_entry.subscenes:
            sub_id = sub.subscene_id
            exec_sub = exec_subs.get(sub_id, {})
            cost_bucket = cost_by_sub.get(sub_id, {})
            total_sub = round(float(sub.duration_seconds), 3)
            subscene_metrics.append(
                {
                    "scene_number": scene_entry.scene_number,
                    "subscene_id": sub_id,
                    "start_sec": round(cursor_sec, 3),
                    "end_sec": round(cursor_sec + total_sub, 3),
                    "total_duration_sec": total_sub,
                    "video_motion_used": sub.video_motion_used,
                    "video_gen_calls": cost_bucket.get("video_calls", exec_sub.get("motion_video_calls", 0)),
                    "motion_sec": cost_bucket.get("video_sec", 0.0),
                    "text_overlay_applied": sub.text_overlay_applied,
                    "liveliness_applied": bool(exec_sub.get("liveliness_applied", False)),
                    "liveliness_llm_calls": cost_bucket.get("liveliness_llm_calls", 0),
                    "av_sync_action": exec_sub.get("av_sync_action", "unknown"),
                }
            )
            cursor_sec += total_sub
        scene_spans.append(
            {
                "scene_number": scene_entry.scene_number,
                "scene_id": scene_entry.scene_id,
                "title": getattr(scene_entry, "title", scene_entry.scene_id),
                "start_sec": round(sc_start, 3),
                "end_sec": round(cursor_sec, 3),
                "subscene_count": len(scene_entry.subscenes),
            }
        )

    master_clean = run_dir / "master_clean.mp4"
    master_sub = run_dir / f"master_subtitled_{manifest.target_language}.mp4"
    srt_path = run_dir / f"subtitles_{manifest.target_language}.srt"

    clean_probe = _ffprobe_summary(master_clean)
    sub_probe = _ffprobe_summary(master_sub)
    audio_vol = _volumedetect(master_sub)
    motion_audit = _run_motion_audit(master_sub)

    kf_specs = _select_8_chapter_keyframes(
        scene_spans=scene_spans,
        subscene_metrics=subscene_metrics,
        total_dur=float(sub_probe.get("duration_sec") or motion_audit["duration_sec"]),
        tx_words=tx_words,
    )
    keyframes: Dict[str, Any] = {}
    for kf_name, ts_val, desc, active_word in kf_specs:
        keyframes[kf_name] = {
            "timestamp_sec": ts_val,
            "description": desc,
            "active_word": active_word,
            "path": _extract_frame(master_sub, ts_val, qa_dir / f"{kf_name}.png"),
        }

    omni_events = [e for e in cost_report.events if e.modality == "video"]
    bgm_events = [e for e in cost_report.events if e.modality == "bgm"]
    tts_events = [e for e in cost_report.events if e.modality == "tts"]
    img_events = [e for e in cost_report.events if e.modality == "image"]
    sam_events = [e for e in cost_report.events if "sam" in (e.model_id or "").lower()]
    live_events = [e for e in cost_report.events if "liveliness" in (e.agent_name or "").lower()]

    report: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "run_id": manifest.run_id,
        "status": manifest.status,
        "title": manifest.title,
        "target_language": manifest.target_language,
        "color_bible": manifest.config_snapshot.get("color_bible"),
        "bgm_mood_prompt": manifest.config_snapshot.get("bgm_mood_prompt"),
        "artifacts_verified": {
            "master_clean_mp4": master_clean.is_file(),
            "master_subtitled_marathi_mp4": master_sub.is_file(),
            "transcript_json": transcript_path.is_file(),
            "subtitles_marathi_srt": srt_path.is_file(),
            "manifest_json": (run_dir / "manifest.json").is_file(),
            "cost_report_json": (run_dir / "cost_report.json").is_file(),
            "work_dir_cleaned_flag": manifest.work_dir_cleaned,
            "work_dir_exists_on_disk": (run_dir / "work").exists(),
            "root_files": sorted(p.name for p in run_dir.iterdir()),
        },
        "ffprobe": {
            "master_clean": clean_probe,
            "master_subtitled_marathi": sub_probe,
            "volumedetect": audio_vol,
        },
        "rv3_feature_summary": {
            "total_scenes": len(manifest.scenes),
            "total_subscenes": len(subscene_metrics),
            "proactive_svg_callout_panels": sum(1 for m in subscene_metrics if m["text_overlay_applied"]),
            "video_motion_used_subscenes": sum(1 for m in subscene_metrics if m["video_motion_used"]),
            "omni_video_calls_recorded": len(omni_events),
            "omni_total_video_sec": round(sum(float(e.video_seconds or 0.0) for e in omni_events), 2),
            "liveliness_applied_subscenes": sum(1 for m in subscene_metrics if m["liveliness_applied"]),
            "liveliness_llm_calls": len(live_events),
            "image_grid_calls": len(img_events),
            "tts_calls": len(tts_events),
            "bgm_tracks_generated": len(bgm_events),
            "sam3_cost_events": len(sam_events),
            "transcript_word_count": len(tx_words),
            "log_counters": _parse_log_counters(log_path),
        },
        "scene_spans": scene_spans,
        "motion_audit": motion_audit,
        "cost_summary": {
            "total_cost_usd": cost_report.total_cost_usd,
            "video_duration_seconds": cost_report.video_duration_seconds,
            "usd_per_minute": cost_report.usd_per_minute,
            "by_modality": {k: v.model_dump() for k, v in cost_report.by_modality.items()},
            "by_agent": {k: v.model_dump() for k, v in cost_report.by_agent.items()},
            "by_model": {k: v.model_dump() for k, v in cost_report.by_model.items()},
        },
        "keyframes": keyframes,
    }

    out_json = qa_dir / "rv3_datta_epic_audit.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> int:
    """CLI entrypoint for local $0.00 RV3 Datta epic audit."""
    parser = argparse.ArgumentParser(description="Audit completed RV3 Datta Marathi epic locally ($0).")
    parser.add_argument("--run-dir", required=True, help="Path to completed run output folder.")
    parser.add_argument("--qa-dir", default=str(DEFAULT_QA_DIR), help="Directory for QA outputs.")
    parser.add_argument("--log-path", default=None, help="Optional launcher log file path.")
    args = parser.parse_args()
    audit_run(
        Path(args.run_dir).resolve(),
        Path(args.qa_dir).resolve(),
        Path(args.log_path).resolve() if args.log_path else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
