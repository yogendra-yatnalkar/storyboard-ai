"""Local-Only ($0.00) RV4 Technical, Cost, Motion-Routing & Visual QA Audit Script.

Inspects a completed RV4 run folder produced by ``storyboard-agent/main.py create``:
1. Audits ``cost_report.json`` (grand total, USD/min, ``sam3_group_identifier < $0.03``,
   ``lyria-3.5 == $0.00``, ``gemini-omni-1.2-flash`` count & resolution, ``LivelinessAgent``
   calls/retries).
2. Audits ``manifest.json`` + ``sessions.db`` (``motion_directive_plan`` & per-sub-scene
   tiers: ``omni_hero`` / ``omni_action`` / ``code_animation``) + OpenCV ``0.5s`` motion
   audit across the full master video (active artwork motion %, longest static stretch).
3. Audits ``ffprobe`` (``1280x720@24fps``, A/V duration parity, ``44100 Hz`` stereo AAC)
   and FFmpeg ``volumedetect`` (``mean_volume_db``, ``max_volume_db <= 0.0 dB``).
4. Extracts 8 high-resolution QA frames into ``<run-dir>/qa_frames/`` for visual QA via
   ``read_file(MediaResolution="high")``.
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


def _ffprobe_summary(media_path: Path) -> Dict[str, Any]:
    """Probe resolution, fps, codecs, audio sample rate, and A/V parity via ffprobe."""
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
    v_dur = round(float(v_stream.get("duration", 0.0) or 0.0), 4) if v_stream else 0.0
    a_dur = round(float(a_stream.get("duration", 0.0) or 0.0), 4) if a_stream else 0.0
    return {
        "exists": True,
        "path": str(media_path),
        "size_bytes": int(raw.get("format", {}).get("size", 0) or 0),
        "duration_sec": round(float(raw.get("format", {}).get("duration", 0.0) or 0.0), 4),
        "width": v_stream.get("width") if v_stream else None,
        "height": v_stream.get("height") if v_stream else None,
        "r_frame_rate": v_stream.get("r_frame_rate") if v_stream else None,
        "video_codec": v_stream.get("codec_name") if v_stream else None,
        "pix_fmt": v_stream.get("pix_fmt") if v_stream else None,
        "audio_codec": a_stream.get("codec_name") if a_stream else None,
        "sample_rate": a_stream.get("sample_rate") if a_stream else None,
        "channels": a_stream.get("channels") if a_stream else None,
        "video_duration_sec": v_dur,
        "audio_duration_sec": a_dur,
        "av_parity_diff_sec": round(abs(v_dur - a_dur), 4),
    }


def _volumedetect(video_path: Path) -> Dict[str, Optional[float]]:
    """Measure mean_volume and max_volume (dB) via FFmpeg volumedetect."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not video_path.is_file():
        return {"mean_volume_db": None, "max_volume_db": None}
    proc = subprocess.run(
        [ffmpeg, "-nostdin", "-i", str(video_path), "-af", "volumedetect", "-f", "null", "-"],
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


def _load_session_state(run_dir: Path) -> Dict[str, Any]:
    """Read latest session state JSON from ADK SQLite ``sessions.db`` if present."""
    db_path = run_dir / "sessions.db"
    if not db_path.is_file():
        return {}
    try:
        with sqlite3.connect(str(db_path)) as conn:
            cur = conn.cursor()
            tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            if "sessions" not in tables:
                return {}
            cols = [r[1] for r in cur.execute("PRAGMA table_info(sessions)")]
            if "state" not in cols:
                return {}
            rows = cur.execute("SELECT state FROM sessions ORDER BY rowid DESC LIMIT 1").fetchall()
            if not rows or not rows[0][0]:
                return {}
            raw = rows[0][0]
            return json.loads(raw) if isinstance(raw, str) else {}
    except Exception:  # pylint: disable=broad-exception-caught
        return {}


def _run_motion_audit(
    video_path: Path,
    sample_interval_sec: float = 0.5,
    static_diff_threshold: float = 0.35,
) -> Dict[str, Any]:
    """Sample frames every 0.5s and compute active artwork motion % and static stretches."""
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
                if dur > 1.5:
                    stretches.append(
                        {"start_sec": round(run_start, 2), "end_sec": item["t_sec"], "duration_sec": dur}
                    )
                run_start = None
                run_count = 0
        if run_start is not None:
            dur = round(run_count * sample_interval_sec, 2)
            longest = max(longest, dur)
            if dur > 1.5:
                stretches.append(
                    {
                        "start_sec": round(run_start, 2),
                        "end_sec": round(samples[-1]["t_sec"], 2),
                        "duration_sec": dur,
                    }
                )
        return longest, stretches

    longest_art, art_stretches = _longest_stretches("art_static")
    longest_full, full_stretches = _longest_stretches("full_static")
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
        "longest_contiguous_art_static_sec": longest_art,
        "longest_contiguous_full_static_sec": longest_full,
        "art_static_stretches_gt_1_5s": art_stretches,
        "full_static_stretches_gt_1_5s": full_stretches,
    }


def _extract_frame(video_path: Path, timestamp_sec: float, out_png: Path) -> Tuple[Optional[str], float]:
    """Extract a PNG frame via FFmpeg and compute mean grayscale luminance."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not video_path.is_file():
        return None, 0.0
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
    if not out_png.is_file():
        return None, 0.0
    img = cv2.imread(str(out_png), cv2.IMREAD_GRAYSCALE)
    luma = round(float(np.mean(img)), 2) if img is not None else 0.0
    return str(out_png), luma


def _find_white_fade_peak(video_path: Path, approx_sec: float, window_sec: float = 1.0) -> float:
    """Scan around ``approx_sec`` at 24fps to locate the brightest pure-#FFFFFF fade frame."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return approx_sec
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    f_start = max(0, int((approx_sec - window_sec) * fps))
    f_end = int((approx_sec + window_sec) * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
    best_t = approx_sec
    best_luma = -1.0
    for f_idx in range(f_start, f_end + 1):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        luma = float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
        if luma > best_luma:
            best_luma = luma
            best_t = f_idx / fps
    cap.release()
    return round(best_t, 3)


def _build_subscene_timeline(
    manifest: Any,
    session_state: Dict[str, Any],
    intro_dur: float,
    breath_sec: float,
) -> List[Dict[str, Any]]:
    """Build exact per-sub-scene timeline & motion tier attribution."""
    exec_result = session_state.get("executive_production_result") or {}
    exec_subs: Dict[str, Dict[str, Any]] = {}
    for sc_item in exec_result.get("scene_results") or []:
        for sub in sc_item.get("subscenes") or []:
            if sub.get("subscene_id"):
                exec_subs[str(sub["subscene_id"])] = sub

    plan_decisions: Dict[str, Dict[str, Any]] = {}
    motion_plan = session_state.get("motion_directive_plan") or {}
    for dec in motion_plan.get("decisions") or []:
        sid = dec.get("subscene_id")
        if sid:
            plan_decisions[str(sid)] = dec

    rows: List[Dict[str, Any]] = []
    cursor = intro_dur
    for sc_idx, scene_entry in enumerate(manifest.scenes):
        for sub_idx, sub in enumerate(scene_entry.subscenes):
            sid = sub.subscene_id
            ex = exec_subs.get(sid, {})
            dec = plan_decisions.get(sid, {})
            dur = round(float(sub.duration_seconds), 3)
            rows.append(
                {
                    "scene_number": scene_entry.scene_number,
                    "subscene_id": sid,
                    "start_sec": round(cursor, 3),
                    "end_sec": round(cursor + dur, 3),
                    "duration_sec": dur,
                    "motion_tier": dec.get("motion_tier") or ex.get("motion_tier") or "unknown",
                    "video_resolution": dec.get("video_resolution") or ex.get("video_resolution"),
                    "video_motion_used": sub.video_motion_used,
                    "liveliness_applied": bool(ex.get("liveliness_applied", False)),
                    "text_overlay_applied": sub.text_overlay_applied,
                    "draw_target_sec": ex.get("draw_target_duration_sec"),
                    "av_sync_action": ex.get("av_sync_action", "unknown"),
                }
            )
            cursor += dur
            if sub_idx < len(scene_entry.subscenes) - 1:
                cursor += breath_sec
        if sc_idx < len(manifest.scenes) - 1:
            cursor += 0.65
    return rows


def _extract_phase2_12_keyframes(
    video_path: Path,
    qa_dir: Path,
    sub_rows: List[Dict[str, Any]],
    intro_dur: float,
    outro_dur: float,
    total_dur: float,
) -> Dict[str, Any]:
    """Extract the 12 mandatory RV4 Phase-2 keyframes across all 10 chapters."""
    by_scene: Dict[int, List[Dict[str, Any]]] = {}
    for row in sub_rows:
        by_scene.setdefault(int(row["scene_number"]), []).append(row)

    def _pick_chapter_ts(ch_num: int, prefer_omni: bool = False) -> float:
        subs = by_scene.get(ch_num) or []
        if not subs:
            return round(min(total_dur - outro_dur - 1.0, intro_dur + ch_num * 60.0), 3)
        chosen = None
        if prefer_omni:
            chosen = next(
                (s for s in subs if s.get("motion_tier") in ("omni_hero", "omni_action")),
                None,
            )
        if chosen is None:
            chosen = subs[min(1, len(subs) - 1)]
        ts_val = float(chosen["start_sec"]) + float(chosen["duration_sec"]) * 0.72
        return round(min(total_dur - outro_dur - 0.8, max(intro_dur + 0.5, ts_val)), 3)

    specs = [
        ("kf01_intro", round(intro_dur * 0.52, 3), "2.5s Documentary Title Intro"),
        ("kf02_ch1_hero_omni", _pick_chapter_ts(1, prefer_omni=True), "Ch1 Hero Omni / FX Arena"),
        ("kf03_ch2_bretton_woods", _pick_chapter_ts(2, prefer_omni=True), "Ch2 Bretton Woods & 1971/1991"),
        ("kf04_ch3_interbank_sb", _pick_chapter_ts(3), "Ch3 Global Interbank FX (SB.*)"),
        ("kf05_ch4_supply_demand_sb", _pick_chapter_ts(4), "Ch4 Supply & Demand Mechanics (SB.*)"),
        ("kf06_ch5_inflation_ppp_sb", _pick_chapter_ts(5), "Ch5 Inflation & PPP (SB.*)"),
        ("kf07_ch6_fed_rbi_flows_sb", _pick_chapter_ts(6), "Ch6 Fed vs RBI & Capital Flows (SB.*)"),
        ("kf08_ch7_rbi_reserves", _pick_chapter_ts(7, prefer_omni=True), "Ch7 RBI Forex Reserves"),
        ("kf09_ch8_oil_dxy_shock", _pick_chapter_ts(8, prefer_omni=True), "Ch8 Global Shocks, Oil & DXY"),
        ("kf10_ch9_swift_end_to_end", _pick_chapter_ts(9), "Ch9 SWIFT / Nostro-Vostro Lifecycle"),
        ("kf11_ch10_winners_losers", _pick_chapter_ts(10), "Ch10 Winners, Losers & Takeaway"),
        ("kf12_outro", round(max(1.0, total_dur - outro_dur * 0.48), 3), "3.0s Language-Agnostic Outro"),
    ]
    frames: Dict[str, Any] = {}
    for name, ts_val, desc in specs:
        out_path, luma = _extract_frame(video_path, ts_val, qa_dir / f"{name}.png")
        frames[name] = {
            "timestamp_sec": ts_val,
            "description": desc,
            "mean_luma": luma,
            "path": out_path,
        }
    return frames


def _extract_phase1_keyframes(
    video_path: Path,
    qa_dir: Path,
    sub_rows: List[Dict[str, Any]],
    intro_dur: float,
    outro_dur: float,
    total_dur: float,
) -> Dict[str, Any]:
    """Extract the 8 mandatory RV4 Phase-1 keyframes."""
    if len(sub_rows) >= 4:
        sub1, sub2, sub3, sub4 = sub_rows[:4]
        fade_ts = _find_white_fade_peak(video_path, sub1["end_sec"] + 0.15, window_sec=1.2)
        specs = [
            ("kf1_intro", round(intro_dur * 0.52, 3), "2.5s Intro bumper"),
            ("kf2_sub1_draw", round(sub1["start_sec"] + 2.0, 3), "Sub-scene 1 mid ink_stroke draw"),
            (
                "kf3_sub1_omni_720p",
                round(max(sub1["start_sec"] + 3.0, sub1["end_sec"] - 2.2), 3),
                "Sub-scene 1 720p Omni hero",
            ),
            (
                "kf4_sub2_sb_anim",
                round(sub2["start_sec"] + sub2["duration_sec"] * 0.68, 3),
                "Sub-scene 2 SB.* code animation",
            ),
            (
                "kf5_sub3_sb_anim",
                round(sub3["start_sec"] + sub3["duration_sec"] * 0.68, 3),
                "Sub-scene 3 SB.* code animation",
            ),
            (
                "kf6_sub4_sb_anim_svg",
                round(sub4["start_sec"] + sub4["duration_sec"] * 0.68, 3),
                "Sub-scene 4 SB.* + post-video SVG",
            ),
            ("kf7_fadewhite_breath", fade_ts, "Sub1->Sub2 pure #FFFFFF fadewhite breath"),
            ("kf8_outro", round(max(1.0, total_dur - outro_dur * 0.48), 3), "3.0s Language-Agnostic Outro"),
        ]
    else:
        specs = [
            (f"kf{idx + 1}", round((idx + 0.5) * max(10.0, total_dur) / 8.0, 3), f"Uniform {idx + 1}/8")
            for idx in range(8)
        ]

    frames: Dict[str, Any] = {}
    for name, ts_val, desc in specs:
        out_path, luma = _extract_frame(video_path, ts_val, qa_dir / f"{name}.png")
        frames[name] = {
            "timestamp_sec": ts_val,
            "description": desc,
            "mean_luma": luma,
            "path": out_path,
        }
    return frames


def audit_rv4_run(run_dir: Path, qa_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Execute complete $0.00 RV4 audit on ``run_dir``."""
    out_qa_dir = qa_dir or (run_dir / "qa_frames")
    out_qa_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(run_dir / "manifest.json")
    cost_report = load_cost_report(run_dir / "cost_report.json")
    session_state = _load_session_state(run_dir)
    tx_path = run_dir / "transcript.json"
    tx_doc = load_transcript(tx_path) if tx_path.is_file() else None

    target_lang = manifest.target_language or "english"
    master_clean = run_dir / "master_clean.mp4"
    master_sub = run_dir / f"master_subtitled_{target_lang}.mp4"
    srt_path = run_dir / f"subtitles_{target_lang}.srt"

    clean_probe = _ffprobe_summary(master_clean)
    sub_probe = _ffprobe_summary(master_sub)
    vol_info = _volumedetect(master_sub)
    motion_audit = _run_motion_audit(master_sub)

    intro_dur = float(getattr(manifest, "intro_duration_sec", 2.5) or 2.5)
    outro_dur = float(getattr(manifest, "outro_duration_sec", 3.0) or 3.0)
    breath_sec = float(
        (manifest.config_snapshot.get("execution") or {}).get("subscene_breath_sec", 0.35)
    )
    sub_rows = _build_subscene_timeline(manifest, session_state, intro_dur, breath_sec)

    total_dur = float(sub_probe.get("duration_sec") or motion_audit["duration_sec"])
    if len(manifest.scenes) >= 8:
        keyframes = _extract_phase2_12_keyframes(
            master_sub, out_qa_dir, sub_rows, intro_dur, outro_dur, total_dur
        )
    else:
        keyframes = _extract_phase1_keyframes(
            master_sub, out_qa_dir, sub_rows, intro_dur, outro_dur, total_dur
        )

    by_agent = {k: v.model_dump() for k, v in cost_report.by_agent.items()}
    by_model = {k: v.model_dump() for k, v in cost_report.by_model.items()}
    by_modality = {k: v.model_dump() for k, v in cost_report.by_modality.items()}

    sam_id_cost = float((by_agent.get("sam3_group_identifier") or {}).get("cost_usd", 0.0))
    sam_gpu_info = by_model.get("cloud-run-sam3-l4") or {}
    lyria_cost = float((by_model.get("lyria-3.5") or {}).get("cost_usd", 0.0))
    omni_events = [e for e in cost_report.events if e.modality == "video"]
    live_events = [e for e in cost_report.events if "liveliness" in (e.agent_name or "").lower()]
    tier_counts = {
        "omni_hero": sum(1 for r in sub_rows if r.get("motion_tier") == "omni_hero"),
        "omni_action": sum(1 for r in sub_rows if r.get("motion_tier") == "omni_action"),
        "code_animation": sum(1 for r in sub_rows if r.get("motion_tier") == "code_animation"),
    }

    report: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "run_id": manifest.run_id,
        "status": manifest.status,
        "title": manifest.title,
        "target_language": target_lang,
        "intro_duration_sec": intro_dur,
        "outro_duration_sec": outro_dur,
        "artifacts_verified": {
            "master_clean_mp4": master_clean.is_file(),
            "master_subtitled_mp4": master_sub.is_file(),
            "transcript_json": tx_path.is_file(),
            "subtitles_srt": srt_path.is_file(),
            "manifest_json": (run_dir / "manifest.json").is_file(),
            "cost_report_json": (run_dir / "cost_report.json").is_file(),
            "work_dir_cleaned_flag": manifest.work_dir_cleaned,
            "work_dir_exists_on_disk": (run_dir / "work").exists(),
            "transcript_word_count": len(tx_doc.words) if tx_doc else 0,
        },
        "rv4_gate_checks": {
            "total_cost_usd": round(float(cost_report.total_cost_usd), 6),
            "under_1_50_cap": float(cost_report.total_cost_usd) <= 1.50,
            "under_5_00_cap": float(cost_report.total_cost_usd) <= 5.00,
            "duration_10_to_15_min": 600.0 <= total_dur <= 900.0,
            "sam3_group_identifier_usd": round(sam_id_cost, 6),
            "sam3_group_identifier_under_0_03": sam_id_cost < 0.03,
            "sam3_gpu_calls": int(sam_gpu_info.get("event_count", 0) or 0),
            "sam3_gpu_seconds": round(float(sam_gpu_info.get("sam3_gpu_seconds", 0.0) or 0.0), 2),
            "lyria_usd": round(lyria_cost, 6),
            "lyria_zero_calls": lyria_cost == 0.0 and "lyria-3.5" not in by_model,
            "motion_tier_counts": tier_counts,
            "omni_video_calls": len(omni_events),
            "omni_resolutions": [
                (e.metadata or {}).get("resolution") for e in omni_events
            ],
            "liveliness_llm_calls": len(live_events),
            "liveliness_models": sorted({e.model_id for e in live_events}),
            "av_parity_under_0_15s": float(sub_probe.get("av_parity_diff_sec", 9.0)) < 0.15,
            "zero_audio_clipping": (
                vol_info["max_volume_db"] is not None and vol_info["max_volume_db"] <= 0.0
            ),
        },
        "ffprobe": {
            "master_clean": clean_probe,
            "master_subtitled": sub_probe,
            "volumedetect": vol_info,
        },
        "motion_directive_plan": session_state.get("motion_directive_plan"),
        "subscenes": sub_rows,
        "motion_audit": motion_audit,
        "cost_summary": {
            "total_cost_usd": cost_report.total_cost_usd,
            "video_duration_seconds": cost_report.video_duration_seconds,
            "usd_per_minute": cost_report.usd_per_minute,
            "by_modality": by_modality,
            "by_agent": by_agent,
            "by_model": by_model,
        },
        "keyframes": keyframes,
    }

    report_path = out_qa_dir / "rv4_audit_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint for local $0.00 RV4 run audit."""
    parser = argparse.ArgumentParser(description="Audit completed RV4 run locally ($0).")
    parser.add_argument("--run-dir", required=True, help="Path to completed RV4 run folder.")
    parser.add_argument("--qa-dir", default=None, help="Output folder for QA frames & JSON.")
    args = parser.parse_args(argv)
    audit_rv4_run(
        Path(args.run_dir).resolve(),
        Path(args.qa_dir).resolve() if args.qa_dir else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
