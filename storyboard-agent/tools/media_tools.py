"""Media Processing, Studio Audio Mastering, Marker Foley, Word-Pop Subtitles & Assembly Tools.

Provides:
- ``create_whiteboard_animation_tool_fn``: whiteboard hand-drawing wrapper (unified 24 fps).
- ``master_narration_audio``: studio broadcast voice mastering chain (high-pass EQ,
  warmth/presence EQ, dynamic compression, and EBU R128 ``-16 LUFS`` loudness).
- ``synthesize_marker_foley_wav`` & ``mix_marker_foley``: pure-NumPy procedural
  dry-erase marker scribble strictly gated to active hand-drawing intervals
  (instant zero-energy silence when the hand lifts).
- ``merge_audio_video_tool_fn``: collision-free ``work/`` AV merge with ``tpad``
  hold or ``apad`` silence padding.
- ``concatenate_scene_videos_tool_fn``: normalized ``1280x720 @ 24fps yuv420p
  setsar=1`` FFmpeg concat + smooth whiteboard pan transitions (``slideleft`` /
  ``smoothleft`` via ``xfade`` + ``acrossfade``), also normalizing single-part
  masters cleanly to exact ``output_filename``.
- ``select_subtitle_font``, ``convert_srt_to_ass``, ``hex_to_ass_bgr``,
  ``convert_transcript_to_word_pop_ass`` & ``burn_subtitles``: HarfBuzz complex
  shaping (``-vf "ass='...':shaping=complex"``) with whole-word Color-Bible
  active-word pop highlighting (100% Devanagari grapheme-cluster safe) that
  NEVER deletes ``.srt`` or ``transcript.json``.
- ``transcribe_and_subtitle_tool_fn``: single-pass ``gemini-transcribe-1`` +
  ``burn_subtitles`` backward-compatible workflow.
- ``compute_clamped_atempo``, ``align_translated_audio_segment``,
  ``concat_audio_segments`` & ``mux_audio_onto_video``: clean helpers for
  ``TranslationAgent`` dubbing onto ``master_clean.mp4``.
- ``generate_video_veo_tool_fn``: backward-compatible legacy Veo wrapper.
"""

from __future__ import annotations

import colorsys
import logging
import os
import re
import shutil
import subprocess
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from google.genai import types

from core.config import normalize_language_name
from core.cost_engine import get_current_ledger
from core.manifest import TranscriptDocument, TranscriptWord
from core.run_context import get_current_config
from cost_tracker import tracker
from . import utils
from .draw_animation import draw_animation_tool_fn
from .transcribe_tool import transcribe_audio

logger = logging.getLogger(__name__)

# Unified RV3 pipeline frame rate.
DEFAULT_FPS = 24

# Studio broadcast narration mastering filter chain (EQ + compressor + EBU R128 -16 LUFS).
BROADCAST_MASTERING_AF = (
    "highpass=f=75,"
    "equalizer=f=220:t=q:w=1.2:g=2.5,"
    "equalizer=f=3200:t=q:w=1.5:g=1.5,"
    "acompressor=threshold=-18dB:ratio=2.5:attack=15:release=180,"
    "loudnorm=I=-16:TP=-1.5:LRA=11"
)

# Strict safe bounds for translated narration time-stretching (avoids chipmunk/slurred speech).
ATEMPO_STRICT_MIN = 0.92
ATEMPO_STRICT_MAX = 1.12

# Non-overlapping fade-through-color transitions (breath-padded, zero audio overlap).
_NON_OVERLAPPING_FADE_TRANSITIONS = frozenset({"fadewhite", "fade"})

# Legacy overlapping FFmpeg xfade whiteboard pan transitions.
_VALID_XFADE_TRANSITIONS = frozenset(
    {
        "slideleft",
        "slideright",
        "smoothleft",
        "smoothright",
        "wipeleft",
        "wiperight",
        "dissolve",
    }
)

# Unicode / Indic script-safe subtitle font preference lists (Noto primary -> OS fallbacks).
_LANGUAGE_FONT_PREFERENCES: Dict[str, Tuple[str, ...]] = {
    "hindi": ("Noto Sans Devanagari", "Nirmala UI", "Mangal", "Kohinoor Devanagari", "DejaVu Sans"),
    "marathi": ("Noto Sans Devanagari", "Nirmala UI", "Mangal", "Kohinoor Devanagari", "DejaVu Sans"),
    "sanskrit": ("Noto Sans Devanagari", "Nirmala UI", "Mangal", "DejaVu Sans"),
    "nepali": ("Noto Sans Devanagari", "Nirmala UI", "Mangal", "DejaVu Sans"),
    "konkani": ("Noto Sans Devanagari", "Nirmala UI", "Mangal", "DejaVu Sans"),
    "tamil": ("Noto Sans Tamil", "Nirmala UI", "Latha", "DejaVu Sans"),
    "telugu": ("Noto Sans Telugu", "Nirmala UI", "Gautami", "DejaVu Sans"),
    "bengali": ("Noto Sans Bengali", "Nirmala UI", "Vrinda", "DejaVu Sans"),
    "gujarati": ("Noto Sans Gujarati", "Nirmala UI", "Shruti", "DejaVu Sans"),
    "kannada": ("Noto Sans Kannada", "Nirmala UI", "Tunga", "DejaVu Sans"),
    "malayalam": ("Noto Sans Malayalam", "Nirmala UI", "Kartika", "DejaVu Sans"),
    "punjabi": ("Noto Sans Gurmukhi", "Nirmala UI", "Raavi", "DejaVu Sans"),
    "urdu": ("Noto Sans Arabic", "Segoe UI", "Arial", "DejaVu Sans"),
    "arabic": ("Noto Sans Arabic", "Segoe UI", "Arial", "DejaVu Sans"),
    "japanese": ("Noto Sans CJK JP", "Yu Gothic", "Meiryo", "Noto Sans"),
    "korean": ("Noto Sans CJK KR", "Malgun Gothic", "Noto Sans"),
    "chinese": ("Noto Sans CJK SC", "Microsoft YaHei", "SimHei", "Noto Sans"),
}
_DEFAULT_LATIN_FONTS: Tuple[str, ...] = ("Noto Sans", "DejaVu Sans", "Segoe UI", "Arial")

_SRT_TIME_RE = re.compile(
    r"^\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)
_HEX_COLOR_RE = re.compile(r"^#?([0-9a-fA-F]{6}|[0-9a-fA-F]{3})$")
_WORD_POP_TERMINAL_PUNCT = (".", "!", "?", "।")


def _seconds_to_ass_time(seconds: float) -> str:
    """Convert non-negative seconds directly into ASS ``H:MM:SS.cc`` timestamp."""
    total_cs = max(0, int(round(max(0.0, float(seconds)) * 100.0)))
    total_secs, centis = divmod(total_cs, 100)
    total_mins, secs = divmod(total_secs, 60)
    hrs, mins = divmod(total_mins, 60)
    return f"{hrs}:{mins:02d}:{secs:02d}.{centis:02d}"


def srt_time_to_ass_time(hours: int, minutes: int, seconds: int, millis: int) -> str:
    """Convert SRT ``(h, m, s, ms)`` components to ASS ``H:MM:SS.cc`` format safely."""
    total_cs = max(0, int(round(((hours * 3600 + minutes * 60 + seconds) * 1000 + millis) / 10.0)))
    total_secs, centis = divmod(total_cs, 100)
    total_mins, secs = divmod(total_secs, 60)
    hrs, mins = divmod(total_mins, 60)
    return f"{hrs}:{mins:02d}:{secs:02d}.{centis:02d}"


def _srgb_perceived_luminance(red: float, green: float, blue: float) -> float:
    """Return sRGB perceived luminance in ``[0.0, 1.0]``."""
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _ensure_dark_bg_readable_hex(
    hex_color: Optional[str],
    min_luminance: float = 0.42,
    default_hex: str = "#E68A00",
) -> str:
    """Ensure ``hex_color`` has crisp WCAG-AAA readability on a black subtitle box.

    - Already-bright colors (e.g. ``#F59E0B``, ``#E68A00``) whose perceived
      luminance is ``>= min_luminance`` are returned unchanged.
    - Dark saturated colors (e.g. Sovereign Cobalt ``#1D4ED8``, dark crimson
      ``#8B0000``) have their HLS lightness lifted cleanly while preserving hue
      so active word-pop highlights stay vibrant and legible (> 7:1 on black).
    """
    raw = (hex_color or "").strip()
    match = _HEX_COLOR_RE.match(raw)
    if match is None:
        match = _HEX_COLOR_RE.match((default_hex or "#E68A00").strip())
    hex_digits = match.group(1) if match is not None else "E68A00"
    if len(hex_digits) == 3:
        hex_digits = "".join(ch * 2 for ch in hex_digits)

    red = int(hex_digits[0:2], 16) / 255.0
    green = int(hex_digits[2:4], 16) / 255.0
    blue = int(hex_digits[4:6], 16) / 255.0
    if _srgb_perceived_luminance(red, green, blue) >= min_luminance:
        return f"#{hex_digits.upper()}"

    hue, lightness, sat = colorsys.rgb_to_hls(red, green, blue)
    adj_sat = min(0.95, max(sat, 0.80)) if sat > 0.05 else sat
    target_lum = max(min_luminance, 0.60)
    low_l, high_l = lightness, 0.96
    for _ in range(24):
        mid_l = 0.5 * (low_l + high_l)
        cand_r, cand_g, cand_b = colorsys.hls_to_rgb(hue, mid_l, adj_sat)
        if _srgb_perceived_luminance(cand_r, cand_g, cand_b) < target_lum:
            low_l = mid_l
        else:
            high_l = mid_l

    out_r, out_g, out_b = colorsys.hls_to_rgb(hue, high_l, adj_sat)
    return (
        f"#{int(round(out_r * 255)):02X}"
        f"{int(round(out_g * 255)):02X}"
        f"{int(round(out_b * 255)):02X}"
    )


ensure_dark_bg_readable_hex = _ensure_dark_bg_readable_hex


def hex_to_ass_bgr(hex_color: Optional[str], default_hex: str = "#E68A00") -> str:
    """Convert CSS RGB hex (e.g. ``'#E68A00'``) into ASS BGR color ``'&H00008AE6&'``."""
    raw = (hex_color or "").strip()
    match = _HEX_COLOR_RE.match(raw)
    if match is None:
        match = _HEX_COLOR_RE.match((default_hex or "#E68A00").strip())
    hex_digits = match.group(1) if match is not None else "E68A00"
    if len(hex_digits) == 3:
        hex_digits = "".join(ch * 2 for ch in hex_digits)
    red = hex_digits[0:2].upper()
    green = hex_digits[2:4].upper()
    blue = hex_digits[4:6].upper()
    return f"&H00{blue}{green}{red}&"


def _escape_ass_dialogue_text(lines: Sequence[str]) -> str:
    """Escape SRT/transcript cue lines into ASS dialogue text preserving multi-line breaks."""
    escaped_lines: List[str] = []
    for line in lines:
        cleaned = line.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")
        escaped_lines.append(cleaned)
    return r"\N".join(escaped_lines)


def _build_ass_header(font_name: str, font_size: int = 18, margin_v: int = 24) -> str:
    """Return standard ``384x288`` ASS v4+ header with high-contrast box styling."""
    safe_font = (font_name or "Noto Sans").replace(",", " ").strip()
    return (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 384\n"
        "PlayResY: 288\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{safe_font},{int(font_size)},&H00FFFFFF,&H000000FF,&H00000000,"
        f"&H80000000,0,0,0,0,100,100,0,0,3,1,0,2,12,12,{int(margin_v)},1\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )


def convert_srt_to_ass(
    srt_path: Union[str, Path],
    ass_path: Union[str, Path],
    font_name: str = "Noto Sans",
    font_size: int = 18,
    margin_v: int = 24,
) -> str:
    """Convert a UTF-8 ``.srt`` file into an ASS v4+ script for HarfBuzz complex shaping."""
    src = Path(srt_path)
    if not src.is_file():
        raise FileNotFoundError(f"SRT file not found: {src}")

    raw_bytes = src.read_bytes()
    raw_srt = re.sub(r"\r+\n", "\n", raw_bytes.decode("utf-8-sig")).replace("\r", "\n")
    blocks = re.split(r"\n[ \t]*\n+", raw_srt.strip())

    dialogues: List[str] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue

        time_idx = -1
        match = None
        for idx, line in enumerate(lines[:2]):
            candidate = _SRT_TIME_RE.match(line)
            if candidate is not None:
                time_idx = idx
                match = candidate
                break
        if match is None or time_idx + 1 >= len(lines):
            continue

        start_ms = int(match.group(4).ljust(3, "0")[:3])
        end_ms = int(match.group(8).ljust(3, "0")[:3])
        start_ass = srt_time_to_ass_time(
            int(match.group(1)), int(match.group(2)), int(match.group(3)), start_ms
        )
        end_ass = srt_time_to_ass_time(
            int(match.group(5)), int(match.group(6)), int(match.group(7)), end_ms
        )
        text_payload = _escape_ass_dialogue_text(lines[time_idx + 1 :])
        if text_payload:
            dialogues.append(f"Dialogue: 0,{start_ass},{end_ass},Default,,0,0,0,,{text_payload}")

    header = _build_ass_header(font_name=font_name, font_size=font_size, margin_v=margin_v)
    ass_content = header + ("\n".join(dialogues) + "\n" if dialogues else "")

    target = Path(ass_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(ass_content, encoding="utf-8")
    return os.path.abspath(str(target))


def _chunk_words_for_pop(
    words: Sequence[TranscriptWord],
    words_per_chunk: int = 4,
    pause_threshold_sec: float = 0.65,
) -> List[List[TranscriptWord]]:
    """Group ``TranscriptWord`` items into crisp 3-5 whole-word rhythmic chunks."""
    eff_target = max(2, min(7, int(words_per_chunk or 4)))
    chunks: List[List[TranscriptWord]] = []
    bucket: List[TranscriptWord] = []

    for word in words:
        token = (word.word or "").strip()
        if not token:
            continue
        if bucket:
            prev = bucket[-1]
            pause_gap = float(word.start_sec) - float(prev.end_sec)
            speaker_changed = bool(word.speaker and prev.speaker and word.speaker != prev.speaker)
            if speaker_changed or pause_gap >= pause_threshold_sec or len(bucket) >= eff_target:
                chunks.append(bucket)
                bucket = []
        bucket.append(word)
        if token.endswith(_WORD_POP_TERMINAL_PUNCT):
            chunks.append(bucket)
            bucket = []

    if bucket:
        # Merge a trailing 1-word orphan into previous chunk if it stays <= 5 words and nearby.
        if (
            len(bucket) == 1
            and chunks
            and len(chunks[-1]) < 5
            and not chunks[-1][-1].word.strip().endswith(_WORD_POP_TERMINAL_PUNCT)
            and (float(bucket[0].start_sec) - float(chunks[-1][-1].end_sec)) < pause_threshold_sec
        ):
            chunks[-1].extend(bucket)
        else:
            chunks.append(bucket)

    return chunks


def convert_transcript_to_word_pop_ass(
    transcript_doc: TranscriptDocument,
    ass_path: Union[str, Path],
    font_name: Optional[str] = None,
    accent_hex: str = "#E68A00",
    language: str = "english",
    words_per_chunk: int = 4,
    font_size: int = 18,
    margin_v: int = 24,
) -> str:
    """Convert ``TranscriptDocument`` into whole-word highlighted word-pop ASS subtitles.

    CRITICAL INVARIANT (Indic / Devanagari HarfBuzz Safety):
    ASS color/bold override tags strictly wrap **complete whitespace-delimited words**
    (``{\\1c&H00BBGGRR&\\b1}WORD{\\1c&H00FFFFFF&\\b0}``) and NEVER split inside a
    word or Devanagari grapheme cluster, guaranteeing 100% intact OpenType ligatures
    and short-i matras under ``-vf "ass='...':shaping=complex"``.
    """
    eff_lang = normalize_language_name(language or transcript_doc.language, default_language="english")
    eff_font = font_name or select_subtitle_font(eff_lang)
    readable_accent = _ensure_dark_bg_readable_hex(accent_hex, default_hex="#E68A00")
    ass_accent = hex_to_ass_bgr(readable_accent, default_hex="#E68A00")

    dialogues: List[str] = []
    if transcript_doc.words:
        chunks = _chunk_words_for_pop(transcript_doc.words, words_per_chunk=words_per_chunk)
        for chunk in chunks:
            escaped_words = [_escape_ass_dialogue_text([w.word.strip()]) for w in chunk]
            for active_idx, active_word in enumerate(chunk):
                start_s = max(0.0, float(active_word.start_sec))
                raw_end = max(start_s + 0.08, float(active_word.end_sec))
                if active_idx + 1 < len(chunk):
                    next_start = max(start_s + 0.05, float(chunk[active_idx + 1].start_sec))
                    # Bridge micro-gaps inside the chunk seamlessly so the box never flickers.
                    end_s = next_start if (next_start - raw_end) <= 0.35 else raw_end
                else:
                    end_s = raw_end

                styled_tokens: List[str] = []
                for idx, tok in enumerate(escaped_words):
                    if idx == active_idx:
                        styled_tokens.append(f"{{\\1c{ass_accent}\\b1}}{tok}{{\\1c&H00FFFFFF&\\b0}}")
                    else:
                        styled_tokens.append(tok)

                line_text = " ".join(styled_tokens)
                dialogues.append(
                    f"Dialogue: 0,{_seconds_to_ass_time(start_s)},{_seconds_to_ass_time(end_s)},"
                    f"Default,,0,0,0,,{line_text}"
                )
    elif transcript_doc.segments:
        for seg in transcript_doc.segments:
            seg_text = (seg.text or "").strip()
            if not seg_text:
                continue
            start_s = max(0.0, float(seg.start_sec))
            end_s = max(start_s + 0.1, float(seg.end_sec))
            escaped = _escape_ass_dialogue_text([seg_text])
            dialogues.append(
                f"Dialogue: 0,{_seconds_to_ass_time(start_s)},{_seconds_to_ass_time(end_s)},"
                f"Default,,0,0,0,,{escaped}"
            )

    header = _build_ass_header(font_name=eff_font, font_size=font_size, margin_v=margin_v)
    ass_content = header + ("\n".join(dialogues) + "\n" if dialogues else "")

    target = Path(ass_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(ass_content, encoding="utf-8")
    return os.path.abspath(str(target))


def select_subtitle_font(
    language: str = "english",
    available_fonts: Optional[Sequence[str]] = None,
) -> str:
    """Choose a Unicode/Indic-safe subtitle font for ``language``."""
    canonical = normalize_language_name(language, default_language="english")
    preferences = _LANGUAGE_FONT_PREFERENCES.get(canonical, _DEFAULT_LATIN_FONTS)

    if available_fonts is not None:
        available_lower = {f.strip().lower(): f.strip() for f in available_fonts if f and f.strip()}
        for candidate in preferences:
            if candidate.lower() in available_lower:
                return available_lower[candidate.lower()]

    return preferences[0]


def _escape_ffmpeg_filter_path(file_path: Union[str, Path]) -> str:
    """Escape a filesystem path for FFmpeg ``ass='...'`` filter syntax (Windows + POSIX)."""
    normalized = os.path.abspath(str(file_path)).replace("\\", "/")
    normalized = normalized.replace(":", "\\:")
    normalized = normalized.replace("'", "\\'")
    return normalized


# ---------------------------------------------------------------------------
# Studio Broadcast Audio Mastering & Procedural Dry-Erase Marker Foley
# ---------------------------------------------------------------------------


def master_narration_audio(
    input_wav: Union[str, Path],
    output_wav: Optional[Union[str, Path]] = None,
) -> Optional[str]:
    """Apply broadcast-grade voice mastering (EQ, compressor, ``-16 LUFS`` loudnorm).

    Runs FFmpeg chain:
    ``highpass=f=75,equalizer=f=220:t=q:w=1.2:g=2.5,equalizer=f=3200:t=q:w=1.5:g=1.5,``
    ``acompressor=threshold=-18dB:ratio=2.5:attack=15:release=180,loudnorm=I=-16:TP=-1.5:LRA=11``.
    """
    src_str = str(input_wav)
    if not os.path.isfile(src_str):
        logger.error("Audio mastering error: file not found at %s", src_str)
        return None

    if output_wav is not None:
        target = Path(output_wav)
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_out = os.path.abspath(str(target))
    else:
        resolved_out = utils.unique_artifact_path(
            prefix="mastered_narr",
            ext="wav",
            use_work_dir=True,
        )

    same_path = os.path.abspath(src_str) == resolved_out
    render_path = (
        utils.unique_artifact_path(
            prefix="master_tmp",
            ext="wav",
            output_dir=os.path.dirname(resolved_out),
        )
        if same_path
        else resolved_out
    )

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-i",
        src_str,
        "-vn",
        "-af",
        BROADCAST_MASTERING_AF,
        "-ar",
        "44100",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        render_path,
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.error("Broadcast voice mastering failed: %s", getattr(exc, "stderr", str(exc)))
        if same_path and os.path.exists(render_path):
            try:
                os.remove(render_path)
            except OSError:
                pass
        return None

    if same_path:
        os.replace(render_path, resolved_out)

    if os.path.exists(resolved_out) and os.path.getsize(resolved_out) > 0:
        logger.info("Broadcast voice mastering SUCCESS: %s", resolved_out)
        return resolved_out
    return None


def _bandpass_marker_segment(num_samples: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a soft felt-tip dry-erase marker scribble texture via pure-NumPy FFT bandpass."""
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float64)

    noise = rng.standard_normal(num_samples)
    spectrum = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(num_samples, d=1.0 / float(sample_rate))

    # Smooth raised-cosine bandpass (~900 Hz - 3,600 Hz) for warm felt-tip whiteboard scratch.
    low_cut, low_pass, high_pass, high_cut = 750.0, 1200.0, 3200.0, 4400.0
    mask = np.zeros_like(freqs, dtype=np.float64)
    in_pass = (freqs >= low_pass) & (freqs <= high_pass)
    mask[in_pass] = 1.0

    low_ramp = (freqs >= low_cut) & (freqs < low_pass)
    if np.any(low_ramp):
        phase = (freqs[low_ramp] - low_cut) / (low_pass - low_cut)
        mask[low_ramp] = 0.5 * (1.0 - np.cos(np.pi * phase))

    high_ramp = (freqs > high_pass) & (freqs <= high_cut)
    if np.any(high_ramp):
        phase = (freqs[high_ramp] - high_pass) / (high_cut - high_pass)
        mask[high_ramp] = 0.5 * (1.0 + np.cos(np.pi * phase))

    filtered = np.fft.irfft(spectrum * mask, n=num_samples)

    # Organic pen-stroke cadence modulation (simulates gentle whiteboard strokes + micro-lifts).
    times = np.arange(num_samples, dtype=np.float64) / float(sample_rate)
    stroke_env = (
        0.55
        + 0.28 * np.sin(2.0 * np.pi * 4.3 * times + rng.uniform(0.0, 2.0 * np.pi))
        + 0.17 * np.sin(2.0 * np.pi * 7.1 * times + rng.uniform(0.0, 2.0 * np.pi))
    )
    stroke_env = np.clip(stroke_env, 0.15, 1.0)
    shaped = filtered * stroke_env

    # Soft 25ms cosine edge fades prevent clicks at draw-window boundaries.
    fade_len = min(int(round(0.025 * sample_rate)), num_samples // 2)
    if fade_len > 1:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_len)))
        shaped[:fade_len] *= ramp
        shaped[-fade_len:] *= ramp[::-1]

    peak = float(np.max(np.abs(shaped)))
    if peak > 1e-9:
        shaped = shaped / peak
    return shaped


def synthesize_marker_foley_wav(
    draw_windows: Sequence[Tuple[float, float]],
    total_duration_sec: float,
    output_wav: Optional[Union[str, Path]] = None,
    volume_db: float = -24.0,
    sample_rate: int = 44100,
    seed: int = 42,
) -> str:
    """Synthesize pure-NumPy dry-erase marker scribble strictly gated to ``draw_windows``.

    Outside every ``(start_sec, end_sec)`` drawing window, output samples are
    strictly ``0.0`` (instant silence the moment the drawing hand lifts).
    """
    dur = max(0.05, float(total_duration_sec))
    sr = max(8000, int(sample_rate))
    total_samples = max(1, int(round(dur * sr)))
    signal = np.zeros(total_samples, dtype=np.float64)

    clamped_db = min(0.0, max(-60.0, float(volume_db)))
    gain = float(10.0 ** (clamped_db / 20.0))

    for idx, window in enumerate(draw_windows):
        if len(window) < 2:
            continue
        start_s = max(0.0, min(dur, float(window[0])))
        end_s = max(0.0, min(dur, float(window[1])))
        if end_s <= start_s:
            continue
        start_i = int(round(start_s * sr))
        end_i = min(total_samples, int(round(end_s * sr)))
        seg_len = end_i - start_i
        if seg_len <= 0:
            continue
        rng = np.random.default_rng(seed + idx * 97)
        segment = _bandpass_marker_segment(seg_len, sr, rng)
        signal[start_i:end_i] = np.clip(signal[start_i:end_i] + segment * gain, -0.98, 0.98)

    if output_wav is not None:
        target = Path(output_wav)
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_out = os.path.abspath(str(target))
    else:
        resolved_out = utils.unique_artifact_path(
            prefix="marker_foley",
            ext="wav",
            use_work_dir=True,
        )

    pcm_int16 = np.clip(np.round(signal * 32767.0), -32768, 32767).astype("<i2")
    with wave.Wave_write(resolved_out) as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sr)
        wav_file.writeframes(pcm_int16.tobytes())

    return resolved_out


def mix_marker_foley(
    video_path: Union[str, Path],
    draw_windows: Sequence[Tuple[float, float]],
    output_path: Optional[Union[str, Path]] = None,
    volume_db: Optional[float] = None,
) -> Optional[str]:
    """Overlay procedural dry-erase marker Foley onto ``video_path`` during ``draw_windows``."""
    vid_str = str(video_path)
    if not os.path.isfile(vid_str):
        logger.error("Marker foley mix error: video not found at %s", vid_str)
        return None

    valid_windows = [
        (float(w[0]), float(w[1])) for w in draw_windows if len(w) >= 2 and float(w[1]) > float(w[0])
    ]

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_out = os.path.abspath(str(target))
    else:
        resolved_out = utils.unique_artifact_path(prefix="foley_mixed", ext="mp4", use_work_dir=True)

    if not valid_windows:
        if os.path.abspath(vid_str) != resolved_out:
            shutil.copy2(vid_str, resolved_out)
        return resolved_out

    cfg = get_current_config()
    eff_db = (
        float(volume_db)
        if volume_db is not None
        else float(getattr(getattr(cfg, "audio", None), "marker_foley_volume_db", -24.0))
    )
    video_dur = utils.get_video_duration(vid_str)
    if video_dur <= 0.0:
        video_dur = max(w[1] for w in valid_windows)

    out_parent = os.path.dirname(resolved_out)
    same_path = os.path.abspath(vid_str) == resolved_out
    render_path = (
        utils.unique_artifact_path(prefix="foley_tmp", ext="mp4", output_dir=out_parent)
        if same_path
        else resolved_out
    )
    foley_wav = utils.unique_artifact_path(prefix="foley_track_tmp", ext="wav", output_dir=out_parent)

    try:
        synthesize_marker_foley_wav(
            draw_windows=valid_windows,
            total_duration_sec=video_dur,
            output_wav=foley_wav,
            volume_db=eff_db,
        )
        has_audio = utils.has_audio_stream(vid_str)
        if has_audio:
            filter_complex = (
                "[0:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo[narr];"
                "[1:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo[foley];"
                "[narr][foley]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]"
            )
            cmd = [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-i",
                vid_str,
                "-i",
                foley_wav,
                "-filter_complex",
                filter_complex,
                "-map",
                "0:v:0",
                "-map",
                "[aout]",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                render_path,
            ]
        else:
            cmd = [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-i",
                vid_str,
                "-i",
                foley_wav,
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                render_path,
            ]
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.error("Marker foley mix failed: %s", getattr(exc, "stderr", str(exc)))
        if same_path and os.path.exists(render_path):
            try:
                os.remove(render_path)
            except OSError:
                pass
        return None
    finally:
        if os.path.exists(foley_wav):
            try:
                os.remove(foley_wav)
            except OSError:
                pass

    if same_path:
        os.replace(render_path, resolved_out)

    return resolved_out if os.path.exists(resolved_out) and os.path.getsize(resolved_out) > 0 else None


# ---------------------------------------------------------------------------
# Whiteboard Animation, AV Merge, Subtitles & Concatenation
# ---------------------------------------------------------------------------


def create_whiteboard_animation_tool_fn(
    image_path: str,
    segmentation_results_path: Optional[str] = None,
    frame_rate: int = DEFAULT_FPS,
    **kwargs: Any,
) -> Optional[str]:
    """Generate a whiteboard hand-drawing animation video from an image (default 24 fps)."""
    if not image_path or not os.path.exists(image_path):
        logger.error("Whiteboard animation error: image not found at %s", image_path)
        return None

    try:
        video_path = draw_animation_tool_fn(
            image_path=image_path,
            segmentation_results_path=segmentation_results_path,
            frame_rate=frame_rate,
            **kwargs,
        )
        if video_path and not str(video_path).startswith("Error") and os.path.exists(video_path):
            logger.info("Whiteboard animation SUCCESS: %s", video_path)
            return os.path.abspath(video_path)
        logger.warning("Whiteboard animation failed: %s", video_path)
        return None
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.error("Exception during whiteboard animation: %s", exc)
        return None


def merge_audio_video_tool_fn(
    video_path: Union[str, Path],
    audio_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
) -> Optional[str]:
    """Merge video and narration audio into a collision-free MP4 in ``work/``.

    - If ``audio > video``: freezes the last video frame via ``tpad=stop_mode=clone``.
    - If ``video >= audio``: preserves the full video without cropping and pads
      trailing audio silence via ``apad``.
    """
    vid_str = str(video_path)
    aud_str = str(audio_path)
    if not os.path.isfile(vid_str) or not os.path.isfile(aud_str):
        logger.error("Merge Error: file missing (video=%s, audio=%s)", vid_str, aud_str)
        return None

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_out = os.path.abspath(str(target))
    else:
        resolved_out = utils.unique_artifact_path(
            prefix="merged",
            ext="mp4",
            output_dir=output_dir,
            use_work_dir=(output_dir is None),
        )

    video_dur = utils.get_video_duration(vid_str)
    audio_dur = utils.get_audio_duration(aud_str)
    logger.info("Merging AV: video=%.2fs, audio=%.2fs -> %s", video_dur, audio_dur, resolved_out)

    cmd: List[str] = ["ffmpeg", "-nostdin", "-y", "-i", vid_str, "-i", aud_str]

    if audio_dur > video_dur + 0.02:
        pad_seconds = audio_dur - video_dur
        filter_complex = f"[0:v]tpad=stop_mode=clone:stop_duration={pad_seconds:.3f},format=yuv420p[v]"
        cmd.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                "[v]",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                resolved_out,
            ]
        )
    else:
        pad_seconds = max(0.0, video_dur - audio_dur)
        cmd.extend(
            [
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-af",
                f"apad=pad_dur={pad_seconds:.3f}",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                resolved_out,
            ]
        )

    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.error("Merge AV Error: %s", getattr(exc, "stderr", str(exc)))
        return None

    if os.path.exists(resolved_out) and os.path.getsize(resolved_out) > 0:
        logger.info("Merge AV SUCCESS: %s", resolved_out)
        return resolved_out
    return None


def burn_subtitles(
    video_path: Union[str, Path],
    srt_path: Optional[Union[str, Path]] = None,
    output_path: Optional[Union[str, Path]] = None,
    language: str = "english",
    font_name: Optional[str] = None,
    font_size: int = 18,
    margin_v: int = 24,
    transcript_doc: Optional[TranscriptDocument] = None,
    accent_hex: Optional[str] = None,
    word_pop: Optional[bool] = None,
    words_per_chunk: Optional[int] = None,
) -> Optional[str]:
    """Burn UTF-8 subtitles onto ``video_path`` via HarfBuzz ``ass='...':shaping=complex``.

    When ``transcript_doc`` is supplied and word-pop subtitles are enabled
    (``word_pop=True`` or ``cfg.subtitles.word_pop_enabled``), generates crisp
    3-5 whole-word rhythmic ASS lines with active-word Color-Bible highlighting
    (``accent_hex``). Otherwise converts ``srt_path`` to ASS cleanly. Always
    deletes temporary ``.ass`` in ``finally`` and NEVER deletes ``.srt`` or
    ``transcript.json``.
    """
    vid_str = str(video_path)
    if not os.path.isfile(vid_str):
        logger.error("Subtitle burn error: video not found at %s", vid_str)
        return None

    cfg = get_current_config()
    sub_cfg = getattr(cfg, "subtitles", None)
    cfg_word_pop = bool(getattr(sub_cfg, "word_pop_enabled", True))
    cfg_chunk = int(getattr(sub_cfg, "words_per_chunk", 4))

    use_word_pop = (
        (word_pop if word_pop is not None else cfg_word_pop)
        and transcript_doc is not None
        and bool(transcript_doc.words or transcript_doc.segments)
    )

    srt_str = str(srt_path) if srt_path is not None else ""
    if not use_word_pop and (not srt_str or not os.path.isfile(srt_str)):
        logger.error("Subtitle burn error: SRT file not found at %s", srt_str)
        return None

    canonical_lang = normalize_language_name(language, default_language="english")
    eff_font = font_name or select_subtitle_font(canonical_lang)

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_out = os.path.abspath(str(target))
    else:
        out_dir = utils.ensure_dir(utils.get_output_dir())
        resolved_out = os.path.abspath(os.path.join(out_dir, f"master_subtitled_{canonical_lang}.mp4"))

    out_parent = os.path.dirname(resolved_out)
    same_path = os.path.abspath(vid_str) == resolved_out
    render_path = (
        utils.unique_artifact_path(
            prefix="sub_tmp",
            ext="mp4",
            output_dir=out_parent,
        )
        if same_path
        else resolved_out
    )

    temp_ass_path = utils.unique_artifact_path(
        prefix="sub_tmp",
        ext="ass",
        output_dir=out_parent,
    )

    try:
        if use_word_pop and transcript_doc is not None:
            convert_transcript_to_word_pop_ass(
                transcript_doc=transcript_doc,
                ass_path=temp_ass_path,
                font_name=eff_font,
                accent_hex=accent_hex or "#E68A00",
                language=canonical_lang,
                words_per_chunk=words_per_chunk if words_per_chunk is not None else cfg_chunk,
                font_size=font_size,
                margin_v=margin_v,
            )
        else:
            convert_srt_to_ass(
                srt_path=srt_str,
                ass_path=temp_ass_path,
                font_name=eff_font,
                font_size=font_size,
                margin_v=margin_v,
            )

        escaped_ass = _escape_ffmpeg_filter_path(temp_ass_path)
        sub_filter = f"ass='{escaped_ass}':shaping=complex"

        cmd = [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-i",
            vid_str,
            "-vf",
            sub_filter,
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            render_path,
        ]
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.error("Subtitle burning failed (%s): %s", eff_font, getattr(exc, "stderr", str(exc)))
        if same_path and os.path.exists(render_path):
            try:
                os.remove(render_path)
            except OSError:
                pass
        return None
    finally:
        if os.path.exists(temp_ass_path):
            try:
                os.remove(temp_ass_path)
            except OSError:
                pass

    if same_path:
        os.replace(render_path, resolved_out)

    if os.path.exists(resolved_out) and os.path.getsize(resolved_out) > 0:
        logger.info(
            "Subtitle burn SUCCESS (font=%s, lang=%s, word_pop=%s, shaping=complex): %s",
            eff_font,
            canonical_lang,
            use_word_pop,
            resolved_out,
        )
        return resolved_out
    return None


def transcribe_and_subtitle_tool_fn(
    video_path: Union[str, Path],
    audio_path: Union[str, Path],
    language: str = "english",
    custom_vocabulary: Optional[Sequence[str]] = None,
    output_path: Optional[Union[str, Path]] = None,
    transcript_path: Optional[Union[str, Path]] = None,
    srt_path: Optional[Union[str, Path]] = None,
    accent_hex: Optional[str] = None,
    word_pop: Optional[bool] = None,
    genai_client: Optional[Any] = None,
) -> Optional[str]:
    """Transcribe ``audio_path`` with ``gemini-transcribe-1`` and burn subtitles onto ``video_path``.

    Persists ``transcript.json`` and ``subtitles_{lang}.srt`` permanently (never deleted).
    """
    vid_str = str(video_path)
    aud_str = str(audio_path)
    if not os.path.isfile(vid_str) or not os.path.isfile(aud_str):
        return vid_str

    canonical_lang = normalize_language_name(language, default_language="english")
    out_dir = Path(utils.ensure_dir(utils.get_output_dir()))
    eff_tx_path = Path(transcript_path) if transcript_path is not None else (out_dir / "transcript.json")
    eff_srt_path = Path(srt_path) if srt_path is not None else (out_dir / f"subtitles_{canonical_lang}.srt")

    try:
        doc = transcribe_audio(
            audio_path=aud_str,
            language=canonical_lang,
            custom_vocabulary=custom_vocabulary,
            output_dir=out_dir,
            transcript_path=eff_tx_path,
            srt_path=eff_srt_path,
            save_files=True,
            word_timestamp=True,
            mode="VERBATIM",
            genai_client=genai_client,
        )
        burned = burn_subtitles(
            video_path=vid_str,
            srt_path=eff_srt_path,
            output_path=output_path or (out_dir / f"master_subtitled_{canonical_lang}.mp4"),
            language=canonical_lang,
            transcript_doc=doc,
            accent_hex=accent_hex,
            word_pop=word_pop,
        )
        return burned or os.path.abspath(vid_str)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("Subtitle generation failed (%s); returning clean video.", exc)
        return os.path.abspath(vid_str)


def concatenate_scene_videos_tool_fn(
    scene_video_paths: List[str],
    output_filename: str = "master_clean.mp4",
    output_dir: Optional[Union[str, Path]] = None,
    width: int = 1280,
    height: int = 720,
    fps: int = DEFAULT_FPS,
    transition: Optional[str] = None,
    transition_sec: Optional[float] = None,
    breath_sec: Optional[float] = None,
) -> Optional[str]:
    """Normalize and concatenate 1 or more scene videos into ``output_filename``.

    - Unified default ``1280x720 @ 24fps yuv420p setsar=1`` with exact ``settb=1/{fps}``.
    - Fixes the v1 1-part master bug: even when ``len(valid_paths) == 1``, normalizes
      and saves to the exact ``output_filename`` path.
    - Default cinema-grade non-overlapping ``fadewhite`` (or ``fade``) transition:
      pads each clip ``i < N-1`` with a calm breathing pause (``breath_sec`` video
      frame hold + matching audio silence via ``apad``), dissolves cleanly through
      pure ``#FFFFFF`` (or black for ``fade``), and concatenates sequentially with
      **ZERO audio overlap** and predictable additive duration
      ``sum(dur_i) + (N - 1) * breath_sec``.
    - Preserves ``slideleft`` / ``smoothleft`` (optionally breath-padded when
      ``breath_sec > 0`` so speech is never clipped) and ``none`` modes.
    """
    valid_paths = [os.path.abspath(p) for p in scene_video_paths if p and os.path.isfile(p)]
    if not valid_paths:
        logger.error("Concat error: no valid scene videos provided.")
        return None

    cfg = get_current_config()
    eff_transition = (
        transition
        if transition is not None
        else str(getattr(cfg.execution, "scene_transition", "fadewhite") or "fadewhite")
    ).strip().lower()
    eff_trans_sec = max(
        0.0,
        float(
            transition_sec
            if transition_sec is not None
            else getattr(cfg.execution, "scene_transition_sec", 0.45)
        ),
    )
    eff_breath_sec = max(
        0.0,
        float(
            breath_sec
            if breath_sec is not None
            else getattr(cfg.execution, "subscene_breath_sec", 0.35)
        ),
    )

    target_dir = utils.ensure_dir(output_dir if output_dir is not None else utils.get_output_dir())
    if os.path.isabs(output_filename):
        final_output = os.path.abspath(output_filename)
        utils.ensure_dir(os.path.dirname(final_output))
    else:
        final_output = os.path.abspath(os.path.join(target_dir, output_filename))

    needs_temp = any(os.path.abspath(p) == final_output for p in valid_paths)
    render_output = (
        utils.unique_artifact_path(
            prefix="concat_tmp",
            ext="mp4",
            output_dir=os.path.dirname(final_output),
        )
        if needs_temp
        else final_output
    )

    audio_flags = [utils.has_audio_stream(p) for p in valid_paths]
    any_audio = any(audio_flags)

    cmd: List[str] = ["ffmpeg", "-nostdin", "-y"]
    for path in valid_paths:
        cmd.extend(["-i", path])

    filter_parts: List[str] = []
    v_norm = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=white,"
        f"fps={fps},settb=1/{fps},setsar=1,format=yuv420p"
    )

    use_fade_breath = len(valid_paths) >= 2 and eff_transition in _NON_OVERLAPPING_FADE_TRANSITIONS
    use_xfade = (
        len(valid_paths) >= 2
        and eff_transition in _VALID_XFADE_TRANSITIONS
        and eff_trans_sec > 0.04
    )

    video_durs: List[float] = []
    audio_durs: List[float] = []
    if use_fade_breath or use_xfade or (len(valid_paths) >= 2 and any_audio and not all(audio_flags)):
        video_durs = [max(0.1, utils.get_video_duration(p)) for p in valid_paths]
        audio_durs = [
            utils.get_audio_duration(p) if has_a else 0.0
            for p, has_a in zip(valid_paths, audio_flags)
        ]

    if use_xfade and any(d < 0.25 for d in video_durs):
        use_xfade = False

    if len(valid_paths) == 1:
        filter_parts.append(f"[0:v]{v_norm}[outv]")
        if any_audio:
            filter_parts.append(
                "[0:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo[outa]"
            )
    elif use_fade_breath:
        fade_color = "white" if eff_transition == "fadewhite" else "black"
        num_clips = len(valid_paths)
        for idx in range(num_clips):
            v_dur = video_durs[idx]
            a_dur = audio_durs[idx]
            base_dur = max(v_dur, a_dur)
            pad_tail = eff_breath_sec if idx < num_clips - 1 else 0.0
            target_dur = base_dur + pad_tail

            v_steps: List[str] = [v_norm]
            v_pad_needed = max(0.0, target_dur - v_dur)
            if v_pad_needed > 0.005:
                v_steps.append(f"tpad=stop_mode=clone:stop_duration={v_pad_needed:.4f}")
            v_steps.append(f"trim=0:{target_dur:.4f}")
            v_steps.append("setpts=PTS-STARTPTS")

            if idx > 0 and eff_trans_sec > 0.0:
                fade_in_d = min(eff_trans_sec * 0.30, 0.18, base_dur * 0.40)
                if fade_in_d >= 0.04:
                    v_steps.append(f"fade=t=in:st=0:d={fade_in_d:.3f}:color={fade_color}")

            if idx < num_clips - 1 and eff_trans_sec > 0.0:
                fade_out_d = min(eff_trans_sec * 0.70, eff_breath_sec + 0.10, target_dur * 0.45)
                if fade_out_d >= 0.04:
                    # Shift start by ~1.5 frames so the final frame hits 100% pure fade_color.
                    fade_out_st = max(0.0, target_dur - fade_out_d - (1.5 / float(max(1, fps))))
                    v_steps.append(
                        f"fade=t=out:st={fade_out_st:.4f}:d={fade_out_d:.3f}:color={fade_color}"
                    )

            filter_parts.append(f"[{idx}:v]{','.join(v_steps)}[v{idx}]")

            if any_audio:
                if audio_flags[idx]:
                    a_steps = [
                        "aresample=44100",
                        "aformat=sample_fmts=fltp:channel_layouts=stereo",
                    ]
                    if target_dur > a_dur + 0.005:
                        a_steps.append(f"apad=whole_dur={target_dur:.4f}")
                    a_steps.append(f"atrim=0:{target_dur:.4f}")
                    a_steps.append("asetpts=PTS-STARTPTS")
                    if idx < num_clips - 1 and pad_tail >= 0.04:
                        # Subtle 0.03s click-free ramp strictly inside trailing silence padding.
                        a_steps.append(f"afade=t=out:st={max(0.0, target_dur - 0.030):.4f}:d=0.030")
                    filter_parts.append(f"[{idx}:a]{','.join(a_steps)}[a{idx}]")
                else:
                    filter_parts.append(
                        f"anullsrc=channel_layout=stereo:sample_rate=44100,"
                        f"atrim=0:{target_dur:.4f},asetpts=PTS-STARTPTS[a{idx}]"
                    )

        if any_audio:
            concat_inputs = "".join(f"[v{i}][a{i}]" for i in range(num_clips))
            filter_parts.append(f"{concat_inputs}concat=n={num_clips}:v=1:a=1[outv][outa]")
        else:
            concat_inputs = "".join(f"[v{i}]" for i in range(num_clips))
            filter_parts.append(f"{concat_inputs}concat=n={num_clips}:v=1:a=0[outv]")
    else:
        num_clips = len(valid_paths)
        slide_breath = max(0.0, float(breath_sec)) if (use_xfade and breath_sec is not None) else 0.0
        eff_clip_durs: List[float] = []

        for idx, clip_path in enumerate(valid_paths):
            v_dur = video_durs[idx] if idx < len(video_durs) else max(0.1, utils.get_video_duration(clip_path))
            a_dur = audio_durs[idx] if idx < len(audio_durs) else 0.0
            pad_tail = slide_breath if (use_xfade and idx < num_clips - 1) else 0.0
            target_dur = max(v_dur, a_dur) + pad_tail
            eff_clip_durs.append(target_dur)

            if pad_tail > 0.005:
                v_pad_needed = max(0.0, target_dur - v_dur)
                filter_parts.append(
                    f"[{idx}:v]{v_norm},tpad=stop_mode=clone:stop_duration={v_pad_needed:.4f},"
                    f"trim=0:{target_dur:.4f},setpts=PTS-STARTPTS[v{idx}]"
                )
            else:
                filter_parts.append(f"[{idx}:v]{v_norm}[v{idx}]")

            if any_audio:
                if audio_flags[idx]:
                    if pad_tail > 0.005:
                        filter_parts.append(
                            f"[{idx}:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                            f"apad=whole_dur={target_dur:.4f},atrim=0:{target_dur:.4f},asetpts=PTS-STARTPTS[a{idx}]"
                        )
                    else:
                        filter_parts.append(
                            f"[{idx}:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo[a{idx}]"
                        )
                else:
                    filter_parts.append(
                        f"anullsrc=channel_layout=stereo:sample_rate=44100,atrim=0:{target_dur:.4f},"
                        f"asetpts=PTS-STARTPTS[a{idx}]"
                    )

        if use_xfade:
            cum_dur = eff_clip_durs[0]
            prev_v = "v0"
            prev_a = "a0"
            for idx in range(1, num_clips):
                next_v = f"v{idx}"
                next_a = f"a{idx}"
                step_d = min(eff_trans_sec, cum_dur * 0.45, eff_clip_durs[idx] * 0.45)
                step_d = max(0.05, step_d)
                offset = max(0.0, cum_dur - step_d)
                out_v = "outv" if idx == num_clips - 1 else f"xv{idx}"
                filter_parts.append(
                    f"[{prev_v}][{next_v}]xfade=transition={eff_transition}:"
                    f"duration={step_d:.3f}:offset={offset:.3f}[{out_v}]"
                )
                prev_v = out_v
                if any_audio:
                    out_a = "outa" if idx == num_clips - 1 else f"xa{idx}"
                    filter_parts.append(
                        f"[{prev_a}][{next_a}]acrossfade=d={step_d:.3f}:c1=tri:c2=tri[{out_a}]"
                    )
                    prev_a = out_a
                cum_dur = cum_dur + eff_clip_durs[idx] - step_d
        else:
            if any_audio:
                concat_inputs = "".join(f"[v{i}][a{i}]" for i in range(num_clips))
                filter_parts.append(f"{concat_inputs}concat=n={num_clips}:v=1:a=1[outv][outa]")
            else:
                concat_inputs = "".join(f"[v{i}]" for i in range(num_clips))
                filter_parts.append(f"{concat_inputs}concat=n={num_clips}:v=1:a=0[outv]")

    if any_audio:
        cmd.extend(
            [
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                "[outv]",
                "-map",
                "[outa]",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-r",
                str(fps),
                render_output,
            ]
        )
    else:
        cmd.extend(
            [
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                "[outv]",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(fps),
                render_output,
            ]
        )

    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.error("Concatenation failed: %s", getattr(exc, "stderr", str(exc)))
        if needs_temp and os.path.exists(render_output):
            try:
                os.remove(render_output)
            except OSError:
                pass
        return None

    if needs_temp:
        os.replace(render_output, final_output)

    if os.path.exists(final_output) and os.path.getsize(final_output) > 0:
        eff_mode = eff_transition if (use_fade_breath or use_xfade) else "none"
        logger.info(
            "Video assembly SUCCESS (%d clip(s), %dx%d@%dfps, transition=%s, breath=%.2fs): %s",
            len(valid_paths),
            width,
            height,
            fps,
            eff_mode,
            eff_breath_sec if use_fade_breath else 0.0,
            final_output,
        )
        return final_output
    return None


def compute_clamped_atempo(
    source_duration_sec: float,
    target_duration_sec: float,
    min_tempo: float = ATEMPO_STRICT_MIN,
    max_tempo: float = ATEMPO_STRICT_MAX,
) -> Tuple[float, float]:
    """Compute ``(clamped_atempo, silence_pad_sec)`` strictly bounded to ``[0.92, 1.12]``."""
    eff_min = max(ATEMPO_STRICT_MIN, float(min_tempo))
    eff_max = min(ATEMPO_STRICT_MAX, float(max_tempo))
    if eff_min > eff_max:
        eff_min, eff_max = ATEMPO_STRICT_MIN, ATEMPO_STRICT_MAX

    src_dur = float(source_duration_sec)
    tgt_dur = float(target_duration_sec)
    if src_dur <= 0.0 or tgt_dur <= 0.0:
        return 1.0, max(0.0, tgt_dur - max(0.0, src_dur))

    raw_ratio = src_dur / tgt_dur
    clamped = max(eff_min, min(eff_max, raw_ratio))
    scaled_dur = src_dur / clamped
    pad_silence = max(0.0, tgt_dur - scaled_dur)
    return round(clamped, 6), round(pad_silence, 6)


def align_translated_audio_segment(
    audio_path: Union[str, Path],
    target_duration_sec: float,
    output_path: Optional[Union[str, Path]] = None,
    min_tempo: float = ATEMPO_STRICT_MIN,
    max_tempo: float = ATEMPO_STRICT_MAX,
) -> Optional[str]:
    """Align translated narration segment to ``target_duration_sec`` gently."""
    src_str = str(audio_path)
    if not os.path.isfile(src_str):
        logger.error("Audio alignment error: file not found at %s", src_str)
        return None

    tgt_dur = float(target_duration_sec)
    if tgt_dur <= 0.0:
        raise ValueError(f"target_duration_sec must be > 0, got {tgt_dur}")

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_out = os.path.abspath(str(target))
    else:
        resolved_out = utils.unique_artifact_path(
            prefix="aligned_trans",
            ext="wav",
            use_work_dir=True,
        )

    same_path = os.path.abspath(src_str) == resolved_out
    render_path = (
        utils.unique_artifact_path(
            prefix="aligned_tmp",
            ext=Path(resolved_out).suffix.lstrip(".") or "wav",
            output_dir=os.path.dirname(resolved_out),
        )
        if same_path
        else resolved_out
    )

    src_dur = utils.get_audio_duration(src_str)
    clamped_tempo, pad_silence = compute_clamped_atempo(
        source_duration_sec=src_dur,
        target_duration_sec=tgt_dur,
        min_tempo=min_tempo,
        max_tempo=max_tempo,
    )

    filter_steps: List[str] = []
    if abs(clamped_tempo - 1.0) > 0.005:
        filter_steps.append(f"atempo={clamped_tempo:.6f}")
    if pad_silence > 0.01:
        filter_steps.append(f"apad=pad_dur={pad_silence:.3f}")

    ext = Path(resolved_out).suffix.lower()
    codec_args = ["-c:a", "pcm_s16le"] if ext == ".wav" else ["-c:a", "aac", "-b:a", "192k"]

    cmd: List[str] = ["ffmpeg", "-nostdin", "-y", "-i", src_str, "-vn"]
    if filter_steps:
        cmd.extend(["-af", ",".join(filter_steps)])
    cmd.extend(codec_args + [render_path])

    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.error("Translated audio alignment failed: %s", getattr(exc, "stderr", str(exc)))
        if same_path and os.path.exists(render_path):
            try:
                os.remove(render_path)
            except OSError:
                pass
        return None

    if same_path:
        os.replace(render_path, resolved_out)

    if os.path.exists(resolved_out) and os.path.getsize(resolved_out) > 0:
        logger.info(
            "Aligned translated audio (%.2fs -> %.2fs, atempo=%.3f, pad=%.2fs): %s",
            src_dur,
            utils.get_audio_duration(resolved_out),
            clamped_tempo,
            pad_silence,
            resolved_out,
        )
        return resolved_out
    return None


def concat_audio_segments(
    audio_paths: Sequence[Union[str, Path]],
    output_path: Optional[Union[str, Path]] = None,
) -> Optional[str]:
    """Concatenate ordered audio segments cleanly into a single WAV/audio track."""
    valid_paths = [os.path.abspath(str(p)) for p in audio_paths if p and os.path.isfile(str(p))]
    if not valid_paths:
        logger.error("Audio concat error: no valid audio paths provided.")
        return None

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_out = os.path.abspath(str(target))
    else:
        resolved_out = utils.unique_artifact_path(prefix="concat_audio", ext="wav", use_work_dir=True)

    cmd: List[str] = ["ffmpeg", "-nostdin", "-y"]
    for path in valid_paths:
        cmd.extend(["-i", path])

    filter_parts = [
        f"[{idx}:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo[a{idx}]"
        for idx in range(len(valid_paths))
    ]
    concat_in = "".join(f"[a{idx}]" for idx in range(len(valid_paths)))
    filter_parts.append(f"{concat_in}concat=n={len(valid_paths)}:v=0:a=1[aout]")

    ext = Path(resolved_out).suffix.lower()
    codec_args = ["-c:a", "pcm_s16le"] if ext == ".wav" else ["-c:a", "aac", "-b:a", "192k"]
    cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[aout]"] + codec_args + [resolved_out])

    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.error("Audio segment concat failed: %s", getattr(exc, "stderr", str(exc)))
        return None

    return resolved_out if os.path.exists(resolved_out) and os.path.getsize(resolved_out) > 0 else None


def mux_audio_onto_video(
    clean_video_path: Union[str, Path],
    audio_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
) -> Optional[str]:
    """Replace any existing audio on ``clean_video_path`` with ``audio_path``."""
    vid_str = str(clean_video_path)
    aud_str = str(audio_path)
    if not os.path.isfile(vid_str) or not os.path.isfile(aud_str):
        logger.error("Mux error: missing input (video=%s, audio=%s)", vid_str, aud_str)
        return None

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_out = os.path.abspath(str(target))
    else:
        resolved_out = utils.unique_artifact_path(prefix="muxed", ext="mp4", use_work_dir=True)

    same_path = os.path.abspath(vid_str) == resolved_out
    render_path = (
        utils.unique_artifact_path(
            prefix="mux_tmp",
            ext="mp4",
            output_dir=os.path.dirname(resolved_out),
        )
        if same_path
        else resolved_out
    )

    video_dur = utils.get_video_duration(vid_str)
    audio_dur = utils.get_audio_duration(aud_str)

    cmd: List[str] = ["ffmpeg", "-nostdin", "-y", "-i", vid_str, "-i", aud_str]
    if audio_dur > video_dur + 0.05:
        pad_sec = audio_dur - video_dur
        cmd.extend(
            [
                "-filter_complex",
                f"[0:v]tpad=stop_mode=clone:stop_duration={pad_sec:.3f},format=yuv420p[v]",
                "-map",
                "[v]",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                render_path,
            ]
        )
    elif video_dur > audio_dur + 0.05:
        pad_sec = video_dur - audio_dur
        cmd.extend(
            [
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-af",
                f"apad=pad_dur={pad_sec:.3f}",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                render_path,
            ]
        )
    else:
        cmd.extend(
            [
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                render_path,
            ]
        )

    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.error("Mux audio onto video failed: %s", getattr(exc, "stderr", str(exc)))
        if same_path and os.path.exists(render_path):
            try:
                os.remove(render_path)
            except OSError:
                pass
        return None

    if same_path:
        os.replace(render_path, resolved_out)

    return resolved_out if os.path.exists(resolved_out) and os.path.getsize(resolved_out) > 0 else None


def generate_video_veo_tool_fn(
    image_path: str,
    prompt: str,
    genai_client: Optional[Any] = None,
) -> Optional[str]:
    """Backward-compatible Veo video wrapper with post-success cost tracking (unified 24 fps)."""
    if tracker.is_budget_exceeded():
        logger.warning("Veo generation aborted: hard budget cap exceeded.")
        return None

    active_client = genai_client or utils.get_genai_client()
    if active_client is None or not image_path or not os.path.isfile(image_path):
        return None

    cfg = get_current_config()
    eff_model = cfg.models.video_gen
    eff_res = cfg.video_gen.resolution

    try:
        enhanced_prompt = (
            f"Whiteboard animation video showing: {prompt}. "
            "Clean whiteboard animation with white background and hand-drawn line drawings. "
            "DO NOT draw any hands, markers, or pens. Draw only the artwork."
        )
        with open(image_path, "rb") as fp:
            img_bytes = fp.read()

        mime_type = "image/jpeg" if image_path.lower().endswith((".jpg", ".jpeg")) else "image/png"
        operation = active_client.models.generate_videos(
            model=eff_model,
            prompt=enhanced_prompt,
            image=types.Image(image_bytes=img_bytes, mime_type=mime_type),
            config=types.GenerateVideosConfig(
                aspect_ratio="16:9",
                duration_seconds=cfg.video_gen.duration_seconds,
                resolution=eff_res,
            ),
        )
        while not operation.done:
            time.sleep(10)
            operation = active_client.operations.get(operation)

        if operation.error or not operation.response or not operation.response.generated_videos:
            return None

        video_file = operation.response.generated_videos[0].video
        if getattr(video_file, "video_bytes", None):
            video_bytes = video_file.video_bytes
        else:
            file_ref = getattr(video_file, "name", getattr(video_file, "uri", video_file))
            video_bytes = active_client.files.download(file=file_ref)

        raw_path = utils.unique_artifact_path(prefix="veo_raw", ext="mp4", use_work_dir=True)
        with open(raw_path, "wb") as fp:
            fp.write(video_bytes)

        silent_output = utils.unique_artifact_path(prefix="veo_720p", ext="mp4", use_work_dir=True)
        norm_cmd = [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-i",
            raw_path,
            "-an",
            "-vf",
            (
                "scale=1280:720:force_original_aspect_ratio=decrease,"
                f"pad=1280:720:(ow-iw)/2:(oh-ih)/2:color=white,fps={DEFAULT_FPS},setsar=1,format=yuv420p"
            ),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            silent_output,
        ]
        subprocess.run(norm_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        final_path = os.path.abspath(silent_output) if os.path.exists(silent_output) else os.path.abspath(raw_path)

        dur = utils.get_video_duration(final_path) or float(cfg.video_gen.duration_seconds)
        ledger = get_current_ledger()
        if ledger is not None:
            ledger.record_video_generation(
                model_id=eff_model,
                duration_seconds=dur,
                resolution=eff_res,
                succeeded=True,
            )
        else:
            tracker.record_video(count=1, duration_seconds=dur, model_id=eff_model, resolution=eff_res)
        return final_path
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.error("Veo generation exception: %s", exc)
        return None


def composite_svg_overlay_on_video(
    video_path: Union[str, Path],
    overlay_rgba_png: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    fade_in_start_sec: float = 0.0,
    fade_in_dur_sec: float = 0.35,
    fade_out_dur_sec: float = 0.20,
    fps: int = DEFAULT_FPS,
) -> Optional[str]:
    """Composite a native transparent RGBA SVG callout PNG onto ``video_path``.

    Keeps artwork 100% text-free through 360p Omni video diffusion and applies
    razor-sharp native ``1280x720`` vector typography *post-video* with smooth
    alpha fade-in/fade-out at unified ``24 fps yuv420p``, preserving any audio
    stream losslessly (``-c:a copy``).
    """
    vid_str = str(video_path)
    ov_str = str(overlay_rgba_png)
    if not os.path.isfile(vid_str):
        logger.error("SVG overlay composite error: video not found at %s", vid_str)
        return None
    if not os.path.isfile(ov_str):
        logger.error("SVG overlay composite error: overlay PNG not found at %s", ov_str)
        return None

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_out = os.path.abspath(str(target))
    else:
        resolved_out = utils.unique_artifact_path(
            prefix="svg_comp",
            ext="mp4",
            use_work_dir=True,
        )

    out_parent = os.path.dirname(resolved_out)
    same_path = os.path.abspath(vid_str) == resolved_out
    render_path = (
        utils.unique_artifact_path(prefix="svg_comp_tmp", ext="mp4", output_dir=out_parent)
        if same_path
        else resolved_out
    )

    video_dur = utils.get_video_duration(vid_str)
    has_audio = utils.has_audio_stream(vid_str)
    eff_fps = max(1, int(fps or DEFAULT_FPS))

    start_s = max(0.0, float(fade_in_start_sec or 0.0))
    if video_dur > 0.0:
        start_s = min(start_s, max(0.0, video_dur - 0.10))
    in_dur = max(0.0, float(fade_in_dur_sec or 0.0))
    out_dur = max(0.0, float(fade_out_dur_sec or 0.0))

    ov_steps: List[str] = ["format=rgba"]
    if in_dur > 0.01:
        ov_steps.append(f"fade=t=in:st={start_s:.4f}:d={in_dur:.4f}:alpha=1")
    elif start_s > 0.01:
        ov_steps.append(f"fade=t=in:st={start_s:.4f}:d=0.0400:alpha=1")

    if out_dur > 0.01 and video_dur > (start_s + in_dur + 0.05):
        eff_out_dur = min(out_dur, max(0.04, video_dur - (start_s + in_dur)))
        out_start = max(start_s + in_dur, video_dur - eff_out_dur)
        ov_steps.append(f"fade=t=out:st={out_start:.4f}:d={eff_out_dur:.4f}:alpha=1")

    filter_complex = (
        "[1:v][0:v]scale2ref=flags=lanczos[ov_sz][base_v];"
        f"[ov_sz]{','.join(ov_steps)}[ov_fade];"
        "[base_v][ov_fade]overlay=0:0:shortest=1:format=auto,format=yuv420p[outv]"
    )

    ov_input_args: List[str] = ["-loop", "1", "-framerate", str(eff_fps)]
    if video_dur > 0.0:
        ov_input_args.extend(["-t", f"{video_dur + 0.25:.4f}"])
    ov_input_args.extend(["-i", ov_str])

    cmd: List[str] = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-i",
        vid_str,
        *ov_input_args,
        "-filter_complex",
        filter_complex,
        "-map",
        "[outv]",
    ]
    if has_audio:
        cmd.extend(["-map", "0:a:0", "-c:a", "copy"])
    else:
        cmd.append("-an")

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(eff_fps),
            render_path,
        ]
    )

    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.error("SVG overlay composite failed: %s", getattr(exc, "stderr", str(exc)))
        if same_path and os.path.exists(render_path):
            try:
                os.remove(render_path)
            except OSError:
                pass
        return None

    if same_path:
        os.replace(render_path, resolved_out)

    if os.path.exists(resolved_out) and os.path.getsize(resolved_out) > 0:
        logger.info(
            "SVG overlay composite SUCCESS (@%dfps, fade_in=%.2fs+%.2fs): %s",
            eff_fps,
            start_s,
            in_dur,
            resolved_out,
        )
        return resolved_out
    return None


__all__ = [
    "ATEMPO_STRICT_MAX",
    "ATEMPO_STRICT_MIN",
    "BROADCAST_MASTERING_AF",
    "DEFAULT_FPS",
    "align_translated_audio_segment",
    "burn_subtitles",
    "composite_svg_overlay_on_video",
    "compute_clamped_atempo",
    "concat_audio_segments",
    "concatenate_scene_videos_tool_fn",
    "convert_srt_to_ass",
    "convert_transcript_to_word_pop_ass",
    "create_whiteboard_animation_tool_fn",
    "ensure_dark_bg_readable_hex",
    "generate_video_veo_tool_fn",
    "hex_to_ass_bgr",
    "master_narration_audio",
    "merge_audio_video_tool_fn",
    "mix_marker_foley",
    "mux_audio_onto_video",
    "select_subtitle_font",
    "srt_time_to_ass_time",
    "synthesize_marker_foley_wav",
    "transcribe_and_subtitle_tool_fn",
]
