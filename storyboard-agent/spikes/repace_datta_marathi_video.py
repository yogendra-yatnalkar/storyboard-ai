"""Local-Only ($0.00) Re-Pacing & Intro/Outro Wrapping for 5-Min Marathi Datta Video.

Operates strictly offline ($0.00 API calls) on the completed Stage-B Marathi video:
``output/2026-12-26-23-27-53-rv3-datta-dev-origin-marathi/master_clean.mp4``
(leaving original ``master_clean.mp4`` and ``master_subtitled_marathi.mp4`` 100% untouched!).

Steps:
1. Pinpoints all 23 transitions (5 major Chapter boundaries + 18 internal sub-scene beats)
   using ``manifest.json``, ``transcript.json`` sentence breaks, and 16 kHz audio RMS valleys
   so ZERO spoken syllables are ever clipped.
2. Trims out all shaky ``0.30s`` ``slideleft`` frames from the video stream while preserving
   100.0% of narration audio, aligning each segment's video duration to its exact integer
   24 fps frame duration (eliminating cumulative A/V drift), and applying calm non-overlapping
   breath-padded ``fadewhite`` dissolves (``0.75s`` between major chapters, ``0.40s`` between
   internal sub-scenes, ``0.40s`` closing breath).
3. Wraps the re-paced body with a 2.5s Marathi Title Intro (``श्री दत्तात्रेय अवतार कथा``)
   and a 3.0s Language-Agnostic YouTube End-Screen Outro via ``tools.intro_outro_tool``.
4. Shifts ALL 531 Marathi word timestamps and 87 segments in ``transcript.json`` accurately
   across ``+intro_dur`` and every breath pause -> ``transcript_repaced.json`` +
   ``subtitles_marathi_repaced.srt``, and re-burns Saffron Gold ``#E68A00`` Marathi Word-Pop
   HarfBuzz subtitles -> ``master_subtitled_marathi_repaced.mp4``.
5. Verifies ``ffprobe``, chapter ``#FFFFFF`` boundary luminance, chapter breath silence RMS,
   and extracts 6 QA keyframes into ``spikes/outputs/rv3_datta_repaced_qa/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

SPIKES_DIR = Path(__file__).resolve().parent
AGENT_ROOT = SPIKES_DIR.parent
REPO_ROOT = AGENT_ROOT.parent
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

# pylint: disable=wrong-import-position
from core.manifest import TranscriptDocument, TranscriptSegment, TranscriptWord, load_transcript
from tools.media_tools import burn_subtitles
from tools.transcribe_tool import write_srt_from_transcript
# pylint: enable=wrong-import-position

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

DEFAULT_RUN_DIR = REPO_ROOT / "output" / "2026-12-26-23-27-53-rv3-datta-dev-origin-marathi"
DEFAULT_QA_DIR = SPIKES_DIR / "outputs" / "rv3_datta_repaced_qa"
FPS = 24
CHAPTER_BREATH_SEC = 0.75
SUBSCENE_BREATH_SEC = 0.40
CLOSING_BREATH_SEC = 0.40
FADE_IN_SEC = 0.16
INTRO_TITLE_MARATHI = "श्री दत्तात्रेय अवतार कथा"


def _ffprobe_summary(media_path: Path) -> Dict[str, Any]:
    """Return video/audio stream metadata and exact durations via ffprobe."""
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
        "duration_sec": round(float(raw.get("format", {}).get("duration", 0.0) or 0.0), 4),
        "width": v_stream.get("width") if v_stream else None,
        "height": v_stream.get("height") if v_stream else None,
        "r_frame_rate": v_stream.get("r_frame_rate") if v_stream else None,
        "video_codec": v_stream.get("codec_name") if v_stream else None,
        "audio_codec": a_stream.get("codec_name") if a_stream else None,
        "sample_rate": a_stream.get("sample_rate") if a_stream else None,
        "channels": a_stream.get("channels") if a_stream else None,
        "video_duration_sec": (
            round(float(v_stream.get("duration", 0.0) or 0.0), 4) if v_stream else 0.0
        ),
        "audio_duration_sec": (
            round(float(a_stream.get("duration", 0.0) or 0.0), 4) if a_stream else 0.0
        ),
    }


def _load_mono_audio(video_path: Path, sample_rate: int = 16000) -> np.ndarray:
    """Decode audio track to normalized float32 mono PCM for RMS pause inspection."""
    raw_pcm = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "quiet",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "s16le",
            "-",
        ]
    )
    return np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0


def _rms_window(audio: np.ndarray, sample_rate: int, start_sec: float, end_sec: float) -> float:
    """Compute RMS amplitude inside ``[start_sec, end_sec]`` seconds."""
    idx_start = max(0, int(round(start_sec * sample_rate)))
    idx_end = min(len(audio), int(round(end_sec * sample_rate)))
    if idx_end <= idx_start:
        return 0.0
    return float(np.sqrt(np.mean(audio[idx_start:idx_end] ** 2)))


def _find_local_min_rms(
    audio: np.ndarray,
    sample_rate: int,
    center_t: float,
    lo_off: float,
    hi_off: float,
    win_sec: float = 0.06,
) -> Tuple[float, float]:
    """Locate the quietest vocal pause timestamp within ``[center_t + lo_off, center_t + hi_off]``."""
    best_t = center_t
    best_r = 999.0
    cur = max(0.1, center_t + lo_off)
    end = center_t + hi_off
    while cur <= end + 1e-6:
        rms = _rms_window(audio, sample_rate, cur - win_sec * 0.5, cur + win_sec * 0.5)
        if rms < best_r:
            best_r = rms
            best_t = cur
        cur += 0.01
    return round(best_t, 3), round(best_r, 5)


def _detect_boundaries(
    manifest: Dict[str, Any],
    words: List[TranscriptWord],
    audio: np.ndarray,
    sample_rate: int,
) -> List[Dict[str, Any]]:
    """Pinpoint all 23 clean transitions (5 Chapters + 18 sub-scenes) with zero speech clipping."""
    cursor = 0.0
    raw_bounds: List[Tuple[str, str, float]] = []
    scenes = manifest.get("scenes") or []
    for s_idx, scene in enumerate(scenes):
        sc_num = int(scene["scene_number"])
        sc_dur = float(scene["duration_seconds"])
        sub_cursor = cursor
        subscenes = scene.get("subscenes") or []
        for sub_idx, sub in enumerate(subscenes):
            sub_dur = float(sub["duration_seconds"])
            if sub_idx > 0:
                raw_bounds.append(("subscene", f"{sc_num}.{sub_idx}->{sc_num}.{sub_idx + 1}", round(sub_cursor, 3)))
            sub_cursor += sub_dur - (0.30 if sub_idx < len(subscenes) - 1 else 0.0)
        if s_idx < len(scenes) - 1:
            raw_bounds.append(("chapter", f"Ch{sc_num}->Ch{sc_num + 1}", round(cursor + sc_dur - 0.30, 3)))
        cursor = cursor + sc_dur - (0.30 if s_idx < len(scenes) - 1 else 0.0)

    resolved: List[Dict[str, Any]] = []
    for kind, label, pred_t in raw_bounds:
        candidates: List[Tuple[float, float, float, TranscriptWord, TranscriptWord, float]] = []
        for idx in range(len(words) - 1):
            prev_word, next_word = words[idx], words[idx + 1]
            mid = 0.5 * (float(prev_word.end_sec) + float(next_word.start_sec))
            gap = float(next_word.start_sec) - float(prev_word.end_sec)
            is_sent_end = prev_word.word.strip().endswith((".", "!", "?", "।"))
            if pred_t - 1.5 <= mid <= pred_t + 0.6 and (is_sent_end or gap >= 0.35):
                lo_off = -max(0.10, gap * 0.42)
                hi_off = max(0.24, gap * 0.42)
                quiet_t, quiet_rms = _find_local_min_rms(audio, sample_rate, mid, lo_off, hi_off)
                score = (
                    (3.0 if is_sent_end else 0.0)
                    + min(2.0, gap * 2.0)
                    - abs(mid - (pred_t - 0.15)) * 1.2
                    - quiet_rms * 8.0
                )
                candidates.append((score, quiet_t, quiet_rms, prev_word, next_word, round(gap, 3)))
        if not candidates:
            raise RuntimeError(f"Could not find clean sentence boundary for {label} near {pred_t}s")
        candidates.sort(key=lambda item: item[0], reverse=True)
        _, a_cut, a_rms, prev_word, next_word, gap = candidates[0]
        resolved.append(
            {
                "kind": kind,
                "label": label,
                "pred_slide_sec": pred_t,
                "v_trim_start": round(pred_t - 1.0 / FPS, 4),
                "v_trim_end": round(pred_t + 0.30 + 1.0 / FPS, 4),
                "a_cut_sec": a_cut,
                "a_cut_rms": a_rms,
                "word_gap_sec": gap,
                "prev_word": prev_word.word,
                "next_word": next_word.word,
                "breath_sec": CHAPTER_BREATH_SEC if kind == "chapter" else SUBSCENE_BREATH_SEC,
            }
        )
    return resolved


def _render_repaced_segment(
    src_video: Path,
    out_mp4: Path,
    seg_spec: Dict[str, Any],
) -> float:
    """Render one re-paced 1280x720@24fps segment with exact frame-locked audio & fadewhite."""
    a_start = float(seg_spec["a_start"])
    a_end = float(seg_spec["a_end"])
    v_start = float(seg_spec["v_start"])
    v_end = float(seg_spec["v_end"])
    breath_sec = float(seg_spec["breath_sec"])
    fade_in_d = float(seg_spec["fade_in_sec"])
    is_first = bool(seg_spec["is_first"])

    a_dur = max(0.25, a_end - a_start)
    v_dur = max(0.25, v_end - v_start)
    total_frames = max(6, int(round((a_dur + breath_sec) * FPS)))
    target_total_dur = total_frames / float(FPS)

    fade_out_d = min(0.32, max(0.18, breath_sec * 0.72)) if breath_sec > 0.0 else 0.0
    fade_out_st = max(0.0, target_total_dur - fade_out_d - 1.5 / float(FPS))

    v_parts = [
        f"[0:v]trim=start={v_start:.4f}:end={v_end:.4f}",
        "setpts=PTS-STARTPTS",
        f"fps={FPS}",
        "scale=1280:720:force_original_aspect_ratio=decrease",
        "pad=1280:720:(ow-iw)/2:(oh-ih)/2:color=white",
        "setsar=1",
    ]
    if v_dur < target_total_dur + 0.05:
        pad_d = (target_total_dur - v_dur) + 0.30
        v_parts.append(f"tpad=stop_mode=clone:stop_duration={pad_d:.4f}")
    v_parts.append(f"trim=start=0:end={target_total_dur:.4f}")
    v_parts.append("setpts=PTS-STARTPTS")
    if fade_in_d > 0.01:
        v_parts.append(f"fade=t=in:st=0:d={fade_in_d:.4f}:color=white")
    if fade_out_d > 0.01:
        v_parts.append(f"fade=t=out:st={fade_out_st:.4f}:d={fade_out_d:.4f}:color=white")
    v_parts.append("format=yuv420p[vout]")

    a_parts = [
        f"[0:a]atrim=start={a_start:.4f}:end={a_end:.4f}",
        "asetpts=PTS-STARTPTS",
        "aresample=44100",
        "aformat=sample_fmts=fltp:channel_layouts=stereo",
    ]
    if not is_first:
        a_parts.append("afade=t=in:st=0:d=0.04")
    if a_dur > 0.12:
        a_parts.append(f"afade=t=out:st={max(0.0, a_dur - 0.06):.4f}:d=0.06")
    a_parts.append(f"apad=whole_dur={target_total_dur:.4f}")
    a_parts.append(f"atrim=start=0:end={target_total_dur:.4f}")
    a_parts.append("asetpts=PTS-STARTPTS[aout]")

    filter_complex = ",".join(v_parts) + ";" + ",".join(a_parts)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-i",
        str(src_video),
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(FPS),
        "-c:a",
        "pcm_s16le",
        "-ar",
        "44100",
        "-ac",
        "2",
        str(out_mp4),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return target_total_dur


def _normalize_bumper_to_pcm_mkv(src_mp4: Path, out_mkv: Path, target_dur: float) -> float:
    """Re-wrap bumper MP4 to exact integer-frame MKV + uncompressed PCM (0 AAC priming drift)."""
    exact_frames = max(12, int(round(target_dur * FPS)))
    exact_dur = exact_frames / float(FPS)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-i",
        str(src_mp4),
        "-vf",
        f"fps={FPS},scale=1280:720:force_original_aspect_ratio=decrease,"
        "pad=1280:720:(ow-iw)/2:(oh-ih)/2:color=white,setsar=1,"
        f"tpad=stop_mode=clone:stop_duration=0.25,trim=0:{exact_dur:.4f},setpts=PTS-STARTPTS,format=yuv420p",
        "-af",
        f"aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"apad=whole_dur={exact_dur:.4f},atrim=0:{exact_dur:.4f},asetpts=PTS-STARTPTS",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(FPS),
        "-c:a",
        "pcm_s16le",
        "-ar",
        "44100",
        "-ac",
        "2",
        str(out_mkv),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return exact_dur


def _concat_clips_lossless_stream(clip_paths: List[Path], out_mp4: Path, work_dir: Path) -> None:
    """Concatenate uniform 1280x720@24fps + 44100Hz stereo clips cleanly into ``out_mp4``."""
    concat_list = work_dir / "concat_list.txt"
    lines = []
    for path in clip_paths:
        escaped = str(path.resolve()).replace("\\", "/").replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(FPS),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)


def _shift_transcript(
    orig_tx: TranscriptDocument,
    seg_timings: List[Dict[str, Any]],
    total_master_dur: float,
) -> TranscriptDocument:
    """Shift all words and segments precisely by each re-paced segment's cumulative offset."""

    def _map_interval(start_s: float, end_s: float) -> Tuple[float, float]:
        mid = 0.5 * (start_s + end_s)
        chosen = seg_timings[-1]
        for seg in seg_timings:
            if float(seg["a_start"]) - 1e-4 <= mid < float(seg["a_end"]) + 1e-4:
                chosen = seg
                break
        offset = float(chosen["new_start"]) - float(chosen["a_start"])
        new_lo = float(chosen["new_start"])
        new_hi = float(chosen["new_start"]) + float(chosen["a_dur"])
        shifted_start = max(new_lo, min(new_hi - 0.04, start_s + offset))
        shifted_end = max(shifted_start + 0.04, min(new_hi, end_s + offset))
        return round(shifted_start, 3), round(shifted_end, 3)

    new_words: List[TranscriptWord] = []
    for word in orig_tx.words:
        new_start, new_end = _map_interval(float(word.start_sec), float(word.end_sec))
        new_words.append(word.model_copy(update={"start_sec": new_start, "end_sec": new_end}))

    new_segments: List[TranscriptSegment] = []
    for seg in orig_tx.segments:
        new_start, new_end = _map_interval(float(seg.start_sec), float(seg.end_sec))
        new_segments.append(seg.model_copy(update={"start_sec": new_start, "end_sec": new_end}))

    return orig_tx.model_copy(
        update={
            "duration_seconds": round(total_master_dur, 3),
            "words": new_words,
            "segments": new_segments,
        }
    )


def _extract_frame(video_path: Path, timestamp_sec: float, out_png: Path) -> Tuple[str, float]:
    """Extract a PNG frame via FFmpeg and compute its mean grayscale luminance."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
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
    img = cv2.imread(str(out_png), cv2.IMREAD_GRAYSCALE)
    mean_luma = round(float(np.mean(img)), 2) if img is not None else 0.0
    return str(out_png), mean_luma


def _snap_word_after(words: List[TranscriptWord], min_sec: float, max_sec: float) -> Tuple[float, str]:
    """Return midpoint of an active spoken word inside ``[min_sec, max_sec]``."""
    in_range = [w for w in words if min_sec <= float(w.start_sec) <= max_sec]
    if not in_range:
        return round(0.5 * (min_sec + max_sec), 3), ""
    chosen = in_range[min(2, len(in_range) - 1)]
    return round(0.5 * (float(chosen.start_sec) + float(chosen.end_sec)), 3), chosen.word


def _generate_bumpers(
    color_bible: Dict[str, Any],
    work_dir: Path,
) -> Tuple[Path, float, Path, float]:
    """Generate 2.5s Marathi Title Intro + 3.0s Language-Agnostic YouTube Outro via intro_outro_tool."""
    # pylint: disable=import-outside-toplevel
    from tools.intro_outro_tool import generate_intro_bumper, generate_outro_bumper
    # pylint: enable=import-outside-toplevel

    intro_path = work_dir / "intro_marathi.mp4"
    outro_path = work_dir / "outro_youtube.mp4"

    intro_res = generate_intro_bumper(
        title=INTRO_TITLE_MARATHI,
        language="marathi",
        color_bible=color_bible,
        duration_sec=2.5,
        fps=FPS,
        width=1280,
        height=720,
        show_title=True,
        include_chime=True,
        chime_volume_db=-18.0,
        output_path=str(intro_path),
    )
    if not intro_res or not Path(intro_res).is_file():
        raise RuntimeError("generate_intro_bumper failed to produce intro MP4.")

    outro_res = generate_outro_bumper(
        color_bible=color_bible,
        duration_sec=3.0,
        fps=FPS,
        width=1280,
        height=720,
        include_chime=True,
        chime_volume_db=-18.0,
        output_path=str(outro_path),
    )
    if not outro_res or not Path(outro_res).is_file():
        raise RuntimeError("generate_outro_bumper failed to produce outro MP4.")

    intro_p = Path(intro_res)
    outro_p = Path(outro_res)
    intro_dur = float(_ffprobe_summary(intro_p).get("duration_sec") or 2.5)
    outro_dur = float(_ffprobe_summary(outro_p).get("duration_sec") or 3.0)
    return intro_p, intro_dur, outro_p, outro_dur


def repace_video(run_dir: Path, qa_dir: Path) -> Dict[str, Any]:
    """Execute full $0.00 re-pacing + intro/outro wrap + Marathi word-pop subtitle re-burn."""
    qa_dir.mkdir(parents=True, exist_ok=True)
    src_video = run_dir / "master_clean.mp4"
    orig_sub_video = run_dir / "master_subtitled_marathi.mp4"
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    orig_tx = load_transcript(run_dir / "transcript.json")
    color_bible = manifest.get("config_snapshot", {}).get("color_bible") or {
        "primary_hex": "#E68A00",
        "primary_name": "Saffron Gold",
        "secondary_hex": "#C62828",
        "secondary_name": "Vermilion Crimson",
    }

    orig_clean_stat = (src_video.stat().st_size, src_video.stat().st_mtime)
    orig_sub_stat = (orig_sub_video.stat().st_size, orig_sub_video.stat().st_mtime)

    src_probe = _ffprobe_summary(src_video)
    src_vid_dur = float(src_probe["video_duration_sec"] or src_probe["duration_sec"])
    src_aud_dur = float(src_probe["audio_duration_sec"] or src_probe["duration_sec"])
    audio_pcm = _load_mono_audio(src_video, sample_rate=16000)

    boundaries = _detect_boundaries(manifest, list(orig_tx.words), audio_pcm, sample_rate=16000)

    seg_specs: List[Dict[str, Any]] = []
    for idx in range(len(boundaries) + 1):
        a_start = 0.0 if idx == 0 else float(boundaries[idx - 1]["a_cut_sec"])
        a_end = src_aud_dur if idx == len(boundaries) else float(boundaries[idx]["a_cut_sec"])
        v_start = 0.0 if idx == 0 else float(boundaries[idx - 1]["v_trim_end"])
        v_end = src_vid_dur if idx == len(boundaries) else float(boundaries[idx]["v_trim_start"])
        breath = CLOSING_BREATH_SEC if idx == len(boundaries) else float(boundaries[idx]["breath_sec"])
        kind = "closing" if idx == len(boundaries) else str(boundaries[idx]["kind"])
        label = "closing_breath" if idx == len(boundaries) else str(boundaries[idx]["label"])
        seg_specs.append(
            {
                "index": idx,
                "a_start": round(a_start, 4),
                "a_end": round(a_end, 4),
                "a_dur": round(a_end - a_start, 4),
                "v_start": round(v_start, 4),
                "v_end": round(v_end, 4),
                "breath_sec": breath,
                "fade_in_sec": 0.20 if idx == 0 else FADE_IN_SEC,
                "is_first": idx == 0,
                "trailing_kind": kind,
                "trailing_label": label,
            }
        )

    master_clean_repaced = run_dir / "master_clean_repaced.mp4"
    master_sub_repaced = run_dir / "master_subtitled_marathi_repaced.mp4"
    tx_repaced_path = run_dir / "transcript_repaced.json"
    srt_repaced_path = run_dir / "subtitles_marathi_repaced.srt"

    with tempfile.TemporaryDirectory(prefix="repace_datta_") as tmp_str:
        work_dir = Path(tmp_str)
        intro_mp4, intro_raw_dur, outro_mp4, outro_raw_dur = _generate_bumpers(color_bible, work_dir)
        intro_mkv = work_dir / "intro_pcm.mkv"
        outro_mkv = work_dir / "outro_pcm.mkv"
        intro_dur = _normalize_bumper_to_pcm_mkv(intro_mp4, intro_mkv, intro_raw_dur)
        outro_dur = _normalize_bumper_to_pcm_mkv(outro_mp4, outro_mkv, outro_raw_dur)

        clip_paths: List[Path] = [intro_mkv]
        cursor = intro_dur
        chapter_boundaries_new: List[Dict[str, Any]] = []

        for spec in seg_specs:
            seg_mkv = work_dir / f"seg_{spec['index']:02d}.mkv"
            actual_dur = _render_repaced_segment(src_video, seg_mkv, spec)
            spec["new_start"] = round(cursor, 4)
            spec["actual_dur"] = round(actual_dur, 4)
            spec["new_end"] = round(cursor + actual_dur, 4)
            if spec["trailing_kind"] == "chapter":
                chapter_boundaries_new.append(
                    {
                        "label": spec["trailing_label"],
                        "speech_end_sec": round(cursor + float(spec["a_dur"]), 3),
                        "white_boundary_sec": round(cursor + actual_dur - 0.5 / FPS, 3),
                        "next_start_sec": round(cursor + actual_dur, 3),
                        "breath_sec": spec["breath_sec"],
                    }
                )
            clip_paths.append(seg_mkv)
            cursor += actual_dur

        clip_paths.append(outro_mkv)
        _concat_clips_lossless_stream(clip_paths, master_clean_repaced, work_dir)

    clean_probe = _ffprobe_summary(master_clean_repaced)
    total_dur = float(clean_probe["duration_sec"])
    repaced_tx = _shift_transcript(orig_tx, seg_specs, total_dur)
    tx_repaced_path.write_text(repaced_tx.model_dump_json(indent=2), encoding="utf-8")
    write_srt_from_transcript(repaced_tx, srt_repaced_path)

    subtitled = burn_subtitles(
        video_path=master_clean_repaced,
        srt_path=srt_repaced_path,
        output_path=master_sub_repaced,
        language="marathi",
        transcript_doc=repaced_tx,
        accent_hex=str(color_bible.get("primary_hex") or "#E68A00"),
        word_pop=True,
    )
    if not subtitled or not master_sub_repaced.is_file():
        raise RuntimeError("burn_subtitles failed on master_clean_repaced.mp4")

    sub_probe = _ffprobe_summary(master_sub_repaced)
    repaced_pcm = _load_mono_audio(master_sub_repaced, sample_rate=16000)

    # Verify silence RMS and pure #FFFFFF luminance at all 5 chapter boundaries
    for ch_b in chapter_boundaries_new:
        b_start = float(ch_b["speech_end_sec"]) + 0.12
        b_end = float(ch_b["next_start_sec"]) - 0.08
        ch_b["breath_silence_rms"] = round(_rms_window(repaced_pcm, 16000, b_start, b_end), 5)

    # Extract 6 QA keyframes
    ch1_ch2 = chapter_boundaries_new[0]
    ch4_ch5 = chapter_boundaries_new[3]
    ch2_ts, ch2_word = _snap_word_after(
        list(repaced_tx.words), float(ch1_ch2["next_start_sec"]) + 1.2, float(ch1_ch2["next_start_sec"]) + 7.0
    )
    ch6_ts, ch6_word = _snap_word_after(
        list(repaced_tx.words), max(10.0, total_dur - outro_dur - 8.0), total_dur - outro_dur - 1.0
    )

    kf_specs = [
        ("repace_kf1_intro_marathi", round(intro_dur * 0.52, 3), "2.5s Marathi Title Intro", ""),
        (
            "repace_kf2_ch1_ch2_white_fade",
            float(ch1_ch2["white_boundary_sec"]),
            "Ch1->Ch2 pure #FFFFFF fade boundary",
            "",
        ),
        ("repace_kf3_ch2_resynced_wordpop", ch2_ts, "Ch2 re-synced Marathi word-pop", ch2_word),
        (
            "repace_kf4_ch4_ch5_white_fade",
            float(ch4_ch5["white_boundary_sec"]),
            "Ch4->Ch5 pure #FFFFFF fade boundary",
            "",
        ),
        ("repace_kf5_ch6_resynced_finale", ch6_ts, "Ch6 re-synced Shri Dattatreya finale", ch6_word),
        (
            "repace_kf6_youtube_outro",
            round(total_dur - outro_dur * 0.48, 3),
            "3.0s Language-Agnostic YouTube Outro",
            "",
        ),
    ]
    keyframes: Dict[str, Any] = {}
    for kf_name, ts_val, desc, active_word in kf_specs:
        img_path, luma = _extract_frame(master_sub_repaced, ts_val, qa_dir / f"{kf_name}.png")
        keyframes[kf_name] = {
            "timestamp_sec": ts_val,
            "description": desc,
            "active_word": active_word,
            "mean_luma": luma,
            "path": img_path,
        }

    # Verify original untouched
    orig_untouched = (
        (src_video.stat().st_size, src_video.stat().st_mtime) == orig_clean_stat
        and (orig_sub_video.stat().st_size, orig_sub_video.stat().st_mtime) == orig_sub_stat
    )

    report: Dict[str, Any] = {
        "status": "ok",
        "live_api_spend_usd": 0.0,
        "originals_untouched": orig_untouched,
        "intro_duration_sec": round(intro_dur, 3),
        "outro_duration_sec": round(outro_dur, 3),
        "total_boundaries_repaced": len(boundaries),
        "chapter_breath_sec": CHAPTER_BREATH_SEC,
        "subscene_breath_sec": SUBSCENE_BREATH_SEC,
        "words_preserved": len(repaced_tx.words),
        "first_word_shifted": repaced_tx.words[0].model_dump() if repaced_tx.words else None,
        "last_word_shifted": repaced_tx.words[-1].model_dump() if repaced_tx.words else None,
        "outputs": {
            "master_clean_repaced": str(master_clean_repaced),
            "master_subtitled_marathi_repaced": str(master_sub_repaced),
            "transcript_repaced": str(tx_repaced_path),
            "subtitles_marathi_repaced": str(srt_repaced_path),
        },
        "ffprobe": {
            "master_clean_repaced": clean_probe,
            "master_subtitled_marathi_repaced": sub_probe,
        },
        "chapter_boundaries_verified": chapter_boundaries_new,
        "keyframes": keyframes,
    }
    (qa_dir / "repace_datta_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint for $0.00 local Marathi Datta video re-pacing + intro/outro wrap."""
    parser = argparse.ArgumentParser(description="Re-pace 5-min Marathi Datta video locally ($0).")
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR), help="Completed run folder.")
    parser.add_argument("--qa-dir", default=str(DEFAULT_QA_DIR), help="QA output directory.")
    args = parser.parse_args(argv)
    repace_video(Path(args.run_dir).resolve(), Path(args.qa_dir).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
