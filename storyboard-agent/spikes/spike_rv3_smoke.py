"""Stage-A RV3 Live Smoke Check (hard cap <= $0.20 USD, zero edits outside spikes/).

Verifies every new live RV3 capability end-to-end before launching the 5-min Marathi epic:
1. Live `lyria-3.5` BGM via `tools.bgm_tool.generate_bgm_track(...)` (~$0.08).
2. Live single-pass Marathi Scene TTS (`gemini-3.8-flash-tts`, `Sulafat`, `mr-IN`,
   `Part.speech_metadata`) + mastering + `gemini-transcribe-1` word-timestamp alignment
   via `tools.tts_tool.synthesize_scene_narration_and_align` (~$0.005).
3. Local ($0.00) end-to-end RV3 composition:
   - Marathi pure-vector `<svg>` callout (`सती अनसूया • तपोवन`, `#E68A00`)
   - Continuous `draw_style="ink_stroke"` @ 24 fps
   - Merge with Beat 1 mastered Marathi narration + Marker Foley (`-24 dB`) +
     live Lyria BGM (`-22 dB` ducked) + Marathi Word-Pop ASS subtitles (`#E68A00`, `shaping=complex`)
   - Saves `spikes/outputs/rv3_qa/rv3_marathi_smoke.mp4` + 3 QA keyframes for visual inspection.

Pass `--reuse-live-audio` to complete Step 3 at strictly `$0.00` extra spend using
the already-cached live Lyria 3.5 BGM, Beat 1 Marathi WAV, and Marathi SVG panel.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

SPIKES_DIR = Path(__file__).resolve().parent
AGENT_ROOT = SPIKES_DIR.parent
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

# pylint: disable=wrong-import-position
from core.config import load_config
from core.manifest import TranscriptDocument, TranscriptWord
from core.run_context import RunContext, create_run_context, run_context_scope
from tools.bgm_tool import generate_bgm_track, mix_bgm_with_narration
from tools.draw_animation import animate_panel_drawing
from tools.media_tools import (
    burn_subtitles,
    merge_audio_video_tool_fn,
    mix_marker_foley,
)
from tools.text_overlay_tool import TextCallout, apply_text_overlays
from tools.tts_tool import synthesize_scene_narration_and_align
# pylint: enable=wrong-import-position

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

QA_DIR = SPIKES_DIR / "outputs" / "rv3_qa"
BASE_PANEL = SPIKES_DIR / "outputs" / "rv25_qa" / "demo2_motion_frame0_decoded.png"
STEP2_TX_CACHE = QA_DIR / "rv3_smoke_step2_transcript.json"

# Exact verified prior live Stage-A spend from Run 1 (#126):
# $0.08000 (lyria-3.5 BGM) + $0.00508 (Marathi gemini-3.8-flash-tts + gemini-transcribe-1)
PRIOR_LIVE_STAGE_A_USD = 0.08508

BGM_PROMPT = (
    "Serene Indian classical bansuri bamboo flute and gentle warm tanpura drone, "
    "peaceful sacred devotional atmosphere, calm slow tempo, instrumental only, no vocals"
)
MARATHI_BEATS = [
    (
        "प्राचीन काळी अत्रि ऋषी आणि सती अनसूया एका शांत तपोवनात राहत होते. "
        "<short pause> त्यांच्या पातिव्रत्याची कीर्ती त्रैलोक्यात पसरली होती."
    ),
    "एके दिवशी ब्रह्मा, विष्णू आणि महेश यांनी स्वतः अनसूयेची परीक्षा घ्यायचे ठरवले.",
]
MARATHI_VOCAB = ["अत्रि", "अनसूया", "त्रैलोक्यात", "ब्रह्मा", "विष्णू", "महेश"]


def _ffprobe_summary(media_path: Path) -> Dict[str, Any]:
    """Probe media streams, codec, fps, sample rate, duration, and size via ffprobe."""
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
        "path": str(media_path),
        "size_bytes": int(raw.get("format", {}).get("size", 0) or 0),
        "duration_sec": round(float(raw.get("format", {}).get("duration", 0.0) or 0.0), 3),
        "width": v_stream.get("width") if v_stream else None,
        "height": v_stream.get("height") if v_stream else None,
        "r_frame_rate": v_stream.get("r_frame_rate") if v_stream else None,
        "video_codec": v_stream.get("codec_name") if v_stream else None,
        "audio_codec": a_stream.get("codec_name") if a_stream else None,
        "sample_rate": a_stream.get("sample_rate") if a_stream else None,
        "channels": a_stream.get("channels") if a_stream else None,
    }


def _extract_frame(video_path: Path, timestamp_sec: float, out_png: Path) -> str:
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
    return str(out_png)


def _find_latest(directory: Path, pattern: str) -> Path:
    """Return the newest file matching ``pattern`` inside ``directory``."""
    matches = sorted(
        directory.glob(pattern),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not matches:
        raise FileNotFoundError(f"No cached file matching '{pattern}' in {directory}")
    return matches[0]


def _build_beat1_transcript_offline(run_id: str, duration_sec: float) -> TranscriptDocument:
    """Construct proportional Beat-1 Devanagari word timings at $0.00 when reusing cached WAV."""
    clauses = [part.strip() for part in MARATHI_BEATS[0].split("<short pause>") if part.strip()]
    pause_sec = 0.65 if len(clauses) > 1 else 0.0
    clause_tokens: List[List[str]] = [clause.split() for clause in clauses]
    all_tokens = [tok for group in clause_tokens for tok in group]
    total_weight = sum(max(2, len(tok)) for tok in all_tokens) or 1
    usable_dur = max(0.5, duration_sec - 0.35 - pause_sec * max(0, len(clauses) - 1))

    words: List[TranscriptWord] = []
    cursor = 0.20
    for c_idx, group in enumerate(clause_tokens):
        for tok in group:
            w_dur = usable_dur * (max(2, len(tok)) / total_weight)
            start_s = round(cursor, 3)
            end_s = round(min(duration_sec, cursor + max(0.12, w_dur)), 3)
            words.append(TranscriptWord(word=tok, start_sec=start_s, end_sec=end_s))
            cursor = end_s
        if c_idx + 1 < len(clause_tokens):
            cursor = min(duration_sec, cursor + pause_sec)

    return TranscriptDocument(
        run_id=run_id,
        language="marathi",
        duration_seconds=round(duration_sec, 3),
        full_text=" ".join(all_tokens),
        words=words,
    )


def _acquire_live_assets(
    run_ctx: RunContext,
    reuse_live_audio: bool,
) -> Tuple[str, str, str, TranscriptDocument, Dict[str, Any], Dict[str, Any]]:
    """Either run Steps 1-2 live or load the already-cached live Stage-A artifacts ($0.00)."""
    if reuse_live_audio:
        bgm_saved = QA_DIR / "lyria_bansuri_bgm.mp3"
        overlay_saved = QA_DIR / "smoke_panel_with_marathi_svg.png"
        if not bgm_saved.is_file():
            raise FileNotFoundError(f"Cached Lyria BGM missing: {bgm_saved}")
        if not overlay_saved.is_file():
            raise FileNotFoundError(f"Cached Marathi SVG panel missing: {overlay_saved}")

        beat1_wav_path = _find_latest(run_ctx.work_dir, "scene_smoke_1_tts_beat1_*.wav")
        scene_wav_path = _find_latest(run_ctx.work_dir, "scene_smoke_1_tts_mastered_*.wav")
        beat1_probe = _ffprobe_summary(beat1_wav_path)
        beat1_dur = float(beat1_probe.get("duration_sec") or 11.28)

        if STEP2_TX_CACHE.is_file():
            cached_tx = TranscriptDocument.model_validate_json(
                STEP2_TX_CACHE.read_text(encoding="utf-8")
            )
            beat1_words = [w for w in cached_tx.words if w.start_sec < beat1_dur]
            beat1_tx = TranscriptDocument(
                run_id=run_ctx.run_id,
                language="marathi",
                duration_seconds=beat1_dur,
                full_text=" ".join(w.word for w in beat1_words) or cached_tx.full_text,
                words=beat1_words,
            )
            tx_source = "cached_live_transcribe_json"
        else:
            beat1_tx = _build_beat1_transcript_offline(run_ctx.run_id, beat1_dur)
            tx_source = "cached_live_wav_offline_word_schedule"

        step1_info = {
            "status": "ok_reused_live_cache",
            "saved_path": str(bgm_saved),
            "ffprobe": _ffprobe_summary(bgm_saved),
            "extra_spend_usd": 0.0,
        }
        step2_info = {
            "status": "ok_reused_live_cache",
            "scene_mastered_wav": str(scene_wav_path),
            "scene_audio_ffprobe": _ffprobe_summary(scene_wav_path),
            "beat1_wav": str(beat1_wav_path),
            "beat1_ffprobe": beat1_probe,
            "transcript_source": tx_source,
            "beat1_word_count": len(beat1_tx.words),
            "extra_spend_usd": 0.0,
        }
        return (
            str(bgm_saved),
            str(beat1_wav_path),
            str(overlay_saved),
            beat1_tx,
            step1_info,
            step2_info,
        )

    # --- Live Step 1: lyria-3.5 BGM (~$0.08) ---
    bgm_path_str = generate_bgm_track(
        prompt=BGM_PROMPT,
        mood="serene sacred devotional",
        output_dir=run_ctx.work_dir,
        force_enable=True,
        agent_name="rv3_smoke",
        scene_id="smoke_1",
    )
    if not bgm_path_str or not Path(bgm_path_str).is_file():
        run_ctx.ledger.save_report(QA_DIR / "rv3_smoke_cost_report.json")
        raise RuntimeError(
            "STEP 1 FAILED: tools.bgm_tool.generate_bgm_track returned None for lyria-3.5!"
        )
    bgm_saved = QA_DIR / f"lyria_bansuri_bgm{Path(bgm_path_str).suffix}"
    shutil.copy2(bgm_path_str, bgm_saved)
    bgm_probe = _ffprobe_summary(bgm_saved)
    step1_info = {
        "status": "ok",
        "work_path": bgm_path_str,
        "saved_path": str(bgm_saved),
        "ffprobe": bgm_probe,
        "ledger_usd_after_bgm": round(run_ctx.ledger.total_cost_usd, 6),
    }

    # --- Live Step 2: Marathi Scene TTS + Transcribe Word Alignment (~$0.005) ---
    scene_narr = synthesize_scene_narration_and_align(
        beats=MARATHI_BEATS,
        language="marathi",
        voice="Sulafat",
        custom_vocabulary=MARATHI_VOCAB,
        output_dir=run_ctx.work_dir,
        scene_id="smoke_1",
        enable_mastering=True,
        agent_name="rv3_smoke",
    )
    if scene_narr is None or not scene_narr.beat_audio_paths:
        run_ctx.ledger.save_report(QA_DIR / "rv3_smoke_cost_report.json")
        raise RuntimeError(
            "STEP 2 FAILED: synthesize_scene_narration_and_align returned None/empty!"
        )

    tx_doc = scene_narr.transcript
    if tx_doc is not None:
        STEP2_TX_CACHE.write_text(tx_doc.model_dump_json(indent=2), encoding="utf-8")
    tx_words = list(tx_doc.words) if tx_doc else []
    beat1_start, beat1_end = scene_narr.beat_timings[0]
    beat1_words = [
        w.model_copy(
            update={
                "start_sec": max(0.0, round(w.start_sec - beat1_start, 4)),
                "end_sec": max(0.05, round(w.end_sec - beat1_start, 4)),
            }
        )
        for w in tx_words
        if w.start_sec < beat1_end
    ]
    beat1_tx = TranscriptDocument(
        run_id=run_ctx.run_id,
        language="marathi",
        duration_seconds=max(0.1, beat1_end - beat1_start),
        full_text=" ".join(w.word for w in beat1_words) or MARATHI_BEATS[0],
        words=beat1_words,
    )
    step2_info = {
        "status": "ok",
        "model_id": scene_narr.model_id,
        "voice": scene_narr.voice,
        "language": scene_narr.language,
        "mastered": scene_narr.mastered,
        "total_duration_sec": round(scene_narr.total_duration_sec, 3),
        "beat_timings": [list(pair) for pair in scene_narr.beat_timings],
        "beat_audio_paths": scene_narr.beat_audio_paths,
        "scene_audio_ffprobe": _ffprobe_summary(Path(scene_narr.scene_audio_path)),
        "transcript_full_text": tx_doc.full_text if tx_doc else "",
        "transcript_word_count": len(tx_words),
        "ledger_usd_after_tts_tx": round(run_ctx.ledger.total_cost_usd, 6),
    }

    # --- Step 3a: Marathi SVG Callout Overlay ($0.00) ---
    overlay_res = apply_text_overlays(
        panel_image_path=str(BASE_PANEL),
        callouts=[
            TextCallout(
                text="सती अनसूया • तपोवन",
                style="banner",
                color="#E68A00",
                language="marathi",
                x_pct=24.0,
                y_pct=4.0,
                max_width_pct=52.0,
            )
        ],
        output_dir=str(run_ctx.work_dir),
        auto_place_whitespace=True,
        language="marathi",
        run_context=run_ctx,
    )
    overlay_saved = QA_DIR / "smoke_panel_with_marathi_svg.png"
    shutil.copy2(overlay_res.output_image_path, overlay_saved)

    return (
        bgm_path_str,
        scene_narr.beat_audio_paths[0],
        str(overlay_saved),
        beat1_tx,
        step1_info,
        step2_info,
    )


def _run_step3_composition(
    run_ctx: RunContext,
    bgm_path: str,
    beat1_wav: str,
    svg_panel_path: str,
    beat1_tx: TranscriptDocument,
) -> Dict[str, Any]:
    """Run local ($0.00) ink_stroke + foley + ducked Lyria BGM + Marathi Word-Pop ASS."""
    draw_res = animate_panel_drawing(
        image_path=svg_panel_path,
        segmentation_results_path=None,
        frame_rate=24,
        resize_wd=1280,
        resize_ht=720,
        draw_style="ink_stroke",
        target_duration_sec=5.0,
        end_duration_sec=0.0,
        output_dir=str(run_ctx.work_dir),
        run_context=run_ctx,
    )
    if not draw_res.video_path or draw_res.mode == "error":
        raise RuntimeError(f"Step 3 ink_stroke draw failed: {draw_res.error}")

    merged_mp4 = merge_audio_video_tool_fn(
        video_path=draw_res.video_path,
        audio_path=beat1_wav,
        output_dir=str(run_ctx.work_dir),
    )
    if not merged_mp4:
        raise RuntimeError("Step 3 merge_audio_video_tool_fn failed.")

    foley_mp4 = mix_marker_foley(
        video_path=merged_mp4,
        draw_windows=[(0.0, float(draw_res.duration_sec))],
        volume_db=-24.0,
    )
    if not foley_mp4:
        raise RuntimeError("Step 3 mix_marker_foley failed.")

    bgm_mixed_mp4 = mix_bgm_with_narration(
        video_path=foley_mp4,
        bgm_path=bgm_path,
        ducking_db=-22.0,
    )
    if not bgm_mixed_mp4:
        raise RuntimeError("Step 3 mix_bgm_with_narration failed.")

    final_smoke_mp4 = QA_DIR / "rv3_marathi_smoke.mp4"
    subtitled = burn_subtitles(
        video_path=bgm_mixed_mp4,
        srt_path=None,
        output_path=final_smoke_mp4,
        language="marathi",
        transcript_doc=beat1_tx,
        accent_hex="#E68A00",
        word_pop=True,
    )
    if not subtitled or not final_smoke_mp4.is_file():
        raise RuntimeError("Step 3 burn_subtitles (Marathi word-pop ASS) failed.")

    final_probe = _ffprobe_summary(final_smoke_mp4)
    final_dur = float(final_probe.get("duration_sec") or 11.28)
    draw_dur = float(draw_res.duration_sec or 5.0)

    # Pick keyframe 2 cleanly on an active Marathi word AFTER drawing finishes.
    late_words = [w for w in beat1_tx.words if w.start_sec >= draw_dur + 0.35]
    if late_words:
        chosen = late_words[min(2, len(late_words) - 1)]
        kf2_ts = round((chosen.start_sec + chosen.end_sec) * 0.5, 3)
        kf2_word = chosen.word
    else:
        kf2_ts = min(draw_dur + 0.5, max(0.5, final_dur - 0.5))
        kf2_word = ""

    kf1_ts = round(min(2.2, draw_dur * 0.44), 3)
    kf3_ts = round(max(0.2, final_dur - 0.15), 3)

    kf1 = _extract_frame(final_smoke_mp4, kf1_ts, QA_DIR / "smoke_ink_stroke_mid.png")
    kf2 = _extract_frame(final_smoke_mp4, kf2_ts, QA_DIR / "smoke_marathi_svg_and_wordpop.png")
    kf3 = _extract_frame(final_smoke_mp4, kf3_ts, QA_DIR / "smoke_closing_frame.png")

    return {
        "svg_panel_path": svg_panel_path,
        "draw_style": draw_res.draw_style,
        "draw_mode": draw_res.mode,
        "draw_fps": draw_res.frame_rate,
        "draw_duration_sec": draw_res.duration_sec,
        "draw_ffprobe": _ffprobe_summary(Path(draw_res.video_path)),
        "beat1_word_count": len(beat1_tx.words),
        "final_mp4": str(final_smoke_mp4),
        "ffprobe": final_probe,
        "keyframes": {
            "smoke_ink_stroke_mid": {"path": kf1, "timestamp_sec": kf1_ts},
            "smoke_marathi_svg_and_wordpop": {
                "path": kf2,
                "timestamp_sec": kf2_ts,
                "active_word": kf2_word,
            },
            "smoke_closing_frame": {"path": kf3, "timestamp_sec": kf3_ts},
        },
    }


def main(argv: List[str] | None = None) -> int:
    """Execute Stage-A RV3 live smoke check strictly within <= $0.20 cap."""
    parser = argparse.ArgumentParser(description="Stage-A RV3 Live Smoke Check.")
    parser.add_argument(
        "--reuse-live-audio",
        action="store_true",
        help="Reuse already-cached live Lyria BGM, Marathi Beat 1 WAV, and SVG panel ($0.00).",
    )
    args = parser.parse_args(argv)

    QA_DIR.mkdir(parents=True, exist_ok=True)
    if not BASE_PANEL.is_file():
        raise FileNotFoundError(f"Base panel not found: {BASE_PANEL}")

    run_dir = QA_DIR / "rv3_smoke_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(
        overrides={
            "budget.warn_at_usd": 0.16,
            "budget.max_run_usd": 0.20,
            "budget.enforce_hard_cap": True,
            "bgm.enabled": True,
            "bgm.duck_volume_db": -22.0,
            "models.tts": "gemini-3.8-flash-tts",
            "tts.voice": "Sulafat",
            "execution.fps": 24,
        }
    )
    run_ctx = create_run_context(
        run_id="rv3_stage_a_smoke",
        output_dir=run_dir,
        config=cfg,
        explicit_target_language="marathi",
    )
    run_ctx.ensure_dirs()

    with run_context_scope(run_ctx):
        bgm_path, beat1_wav, svg_panel, beat1_tx, step1_info, step2_info = _acquire_live_assets(
            run_ctx=run_ctx,
            reuse_live_audio=args.reuse_live_audio,
        )
        step3_info = _run_step3_composition(
            run_ctx=run_ctx,
            bgm_path=bgm_path,
            beat1_wav=beat1_wav,
            svg_panel_path=svg_panel,
            beat1_tx=beat1_tx,
        )
        cost_report = run_ctx.ledger.save_report(QA_DIR / "rv3_smoke_cost_report.json")

    run_spend = round(float(cost_report.total_cost_usd), 6)
    prior_spend = PRIOR_LIVE_STAGE_A_USD if args.reuse_live_audio else 0.0
    summary: Dict[str, Any] = {
        "reuse_live_audio": args.reuse_live_audio,
        "base_panel": str(BASE_PANEL),
        "step1_lyria_bgm": step1_info,
        "step2_marathi_tts_transcribe": step2_info,
        "step3_local_composition": step3_info,
        "cost_summary": {
            "this_run_cost_usd": run_spend,
            "prior_live_stage_a_usd": prior_spend,
            "cumulative_stage_a_usd": round(prior_spend + run_spend, 6),
            "budget_cap_usd": 0.20,
            "by_modality": {k: v.model_dump() for k, v in cost_report.by_modality.items()},
            "by_model": {k: v.model_dump() for k, v in cost_report.by_model.items()},
        },
    }

    (QA_DIR / "rv3_smoke_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== STAGE-A RV3 LIVE SMOKE SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
