"""Offline unit tests for narration_refiner, media_tools, and story_planner_tool.

100% offline ($0.00 API spend): GenAI LLM calls are mocked while FFmpeg media
assembly, subtitle burning, atempo alignment, and audio muxing execute on tiny
synthetic fixtures inside ``tmp_path``.
"""

from __future__ import annotations

import json
import math
import struct
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import fitz
import numpy as np
import pytest

from core.config import PricingConfig, StoryboardConfig
from core.manifest import TranscriptDocument, TranscriptWord
from core.pricing_registry import PricingRegistry
from core.run_context import create_run_context, run_context_scope
from state import RunConfig
from tools import media_tools, narration_refiner, story_planner_tool, utils


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_wav(path: Path, duration_sec: float = 2.0, sample_rate: int = 24000, freq_hz: float = 440.0) -> Path:
    num_frames = int(round(duration_sec * sample_rate))
    with wave.Wave_write(str(path)) as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        buf = bytearray()
        for i in range(num_frames):
            sample = int(10000 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
            buf.extend(struct.pack("<h", sample))
        wav_file.writeframes(bytes(buf))
    return path


def _make_video(
    out_path: Path,
    duration_sec: float = 1.5,
    width: int = 640,
    height: int = 360,
    fps: int = 15,
    with_audio: bool = True,
    color: str = "white",
    audio_freq_hz: int = 440,
) -> Path:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s={width}x{height}:r={fps}:d={duration_sec:.2f}",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency={audio_freq_hz}:duration={duration_sec:.2f}"])
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out_path)])
    else:
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_path)])
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return out_path


def _extract_frame_mean_luma(video_path: Path, timestamp_sec: float) -> float:
    """Decode one video frame at ``timestamp_sec`` as grayscale via FFmpeg and return mean luma."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-ss",
        f"{timestamp_sec:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    pixels = np.frombuffer(proc.stdout, dtype=np.uint8)
    assert pixels.size > 0
    return float(np.mean(pixels))


def _decode_mono_pcm(media_path: Path, sample_rate: int = 44100) -> np.ndarray:
    """Decode media audio track into int16 mono PCM samples via FFmpeg."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-i",
        str(media_path),
        "-vn",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-f",
        "s16le",
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return np.frombuffer(proc.stdout, dtype="<i2")


def _probe_video_stream(path: Path) -> Dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,pix_fmt,avg_frame_rate,sample_aspect_ratio",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    data = json.loads(res.stdout)
    return data["streams"][0]


def _make_offline_ctx(tmp_path: Path):
    cfg = StoryboardConfig(
        gemini_api_key="test-offline-key",
        pricing=PricingConfig(auto_fetch_online=False),
    )
    pricing_reg = PricingRegistry(pricing_config=cfg.pricing, auto_fetch_online=False)
    return create_run_context(
        run_id="test_media_planner",
        output_dir=tmp_path / "run_out",
        config=cfg,
        pricing_registry=pricing_reg,
    )


class _FakeLLMClient:
    def __init__(self, responses: List[Any]) -> None:
        self._responses = list(responses)
        self.calls: List[Dict[str, Any]] = []
        self.models = SimpleNamespace(generate_content=self._generate_content)

    def _generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if len(self._responses) > 1:
            return self._responses.pop(0)
        return self._responses[0]


# ---------------------------------------------------------------------------
# 1. tools/narration_refiner.py Tests
# ---------------------------------------------------------------------------


def test_narration_refiner_calibrated_wpm_by_language() -> None:
    assert narration_refiner.get_calibrated_wpm("english") == 115
    assert narration_refiner.get_calibrated_wpm("hindi") == 120
    assert narration_refiner.get_calibrated_wpm("marathi") == 120
    # Ensure legacy 140 WPM overshoot bug is fixed: 60s video (~61.5s target) -> ~118 words, not ~143
    min_w, target_w, max_w = narration_refiner.compute_target_word_bounds(60.0, language="english")
    assert 110 <= target_w <= 125
    assert min_w < target_w < max_w


def test_narration_refiner_hard_lock_bypasses_llm_completely(tmp_path: Path) -> None:
    original = "  Exact autobiographical quote, 1947 — do not alter one comma!  "

    class _BoomClient:
        def __init__(self) -> None:
            self.models = SimpleNamespace(generate_content=self._boom)

        def _boom(self, **kwargs: Any) -> Any:
            raise AssertionError(f"LLM MUST NOT be called when script_editable=False: {kwargs}")

    boom = _BoomClient()
    ctx = _make_offline_ctx(tmp_path)

    with run_context_scope(ctx):
        res_locked = narration_refiner.refine_narration_tool_fn(
            original_narration=original,
            video_duration=12.0,
            language="english",
            script_editable=False,
            genai_client=boom,
        )
        res_plan_locked = narration_refiner.refine_narration_tool_fn(
            original_narration=original,
            video_duration=12.0,
            global_plan={"mode": "verbatim"},
            script_editable=True,
            genai_client=boom,
        )
        filler_locked = narration_refiner.generate_filler_narration(
            current_beat=original,
            prev_beat="Earlier.",
            next_beat="Later.",
            target_add_seconds=5.0,
            language="english",
            script_editable=False,
            genai_client=boom,
        )

    assert res_locked == original
    assert res_plan_locked == original
    assert filler_locked == original
    assert ctx.ledger.total_cost_usd == 0.0


def test_narration_refiner_and_filler_use_helium_medium_when_editable(tmp_path: Path) -> None:
    fake_client = _FakeLLMClient(
        [
            SimpleNamespace(
                text='"Refined warm historical narration calibrated cleanly for the scene."',
                usage_metadata=SimpleNamespace(
                    prompt_token_count=200,
                    candidates_token_count=40,
                    thoughts_token_count=60,
                ),
            ),
            SimpleNamespace(
                text="Expanded cohesive beat adding vivid context without spoiling what follows.",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=180,
                    candidates_token_count=55,
                    thoughts_token_count=50,
                ),
            ),
        ]
    )
    ctx = _make_offline_ctx(tmp_path)

    with run_context_scope(ctx):
        refined = narration_refiner.refine_narration_tool_fn(
            original_narration="Tipu launched rockets at Pollilur.",
            video_duration=10.0,
            language="english",
            script_editable=True,
            genai_client=fake_client,
        )
        expanded = narration_refiner.generate_filler_narration(
            current_beat="Tipu launched rockets at Pollilur.",
            prev_beat="In 1780, Mysore prepared for battle.",
            next_beat="The British column broke formation.",
            target_add_seconds=4.0,
            language="english",
            script_editable=True,
            genai_client=fake_client,
        )

    assert refined == "Refined warm historical narration calibrated cleanly for the scene."
    assert expanded == "Expanded cohesive beat adding vivid context without spoiling what follows."
    assert len(fake_client.calls) == 2
    for call in fake_client.calls:
        assert call["model"] == "gemini-4-helium"
        thinking_cfg = call["config"].thinking_config
        assert thinking_cfg is not None
        assert str(thinking_cfg.thinking_level).lower().endswith("medium")
        prompt_text = call["contents"][0] if isinstance(call["contents"], list) else call["contents"]
        assert "contractions" in prompt_text.lower()
        assert "<short pause>" in prompt_text
        assert "<breath>" in prompt_text

    # Verify spoken word counter excludes Gemini 3.8 angle-bracket cues
    assert narration_refiner.count_spoken_words("They didn't stop <short pause> they kept going <breath> fast.") == 7

    report = ctx.ledger.build_cost_report()
    assert report.by_modality["llm"].event_count == 2
    assert report.total_cost_usd > 0.0


# ---------------------------------------------------------------------------
# 2. tools/media_tools.py Tests
# ---------------------------------------------------------------------------


def test_concatenate_single_part_master_bug_fixed_and_normalized(tmp_path: Path) -> None:
    """Single-clip concat MUST normalize to 1280x720@24fps yuv420p and save to exact output_filename."""
    ctx = _make_offline_ctx(tmp_path)
    raw_clip = _make_video(tmp_path / "part1_raw.mp4", duration_sec=1.5, width=640, height=360, fps=15, with_audio=True)

    with run_context_scope(ctx):
        master_path = media_tools.concatenate_scene_videos_tool_fn(
            [str(raw_clip)],
            output_filename="master_clean.mp4",
        )

    assert master_path is not None
    expected = (ctx.output_dir / "master_clean.mp4").resolve()
    assert Path(master_path) == expected
    assert expected.is_file()
    assert expected != raw_clip.resolve()

    stream = _probe_video_stream(expected)
    assert stream["width"] == 1280
    assert stream["height"] == 720
    assert stream["pix_fmt"] == "yuv420p"
    assert stream["avg_frame_rate"] == "24/1"
    assert stream.get("sample_aspect_ratio", "1:1") == "1:1"
    assert utils.has_audio_stream(expected) is True


def test_concatenate_multi_part_mixed_audio_and_silent_clips(tmp_path: Path) -> None:
    clip1 = _make_video(tmp_path / "c1.mp4", duration_sec=1.2, width=640, height=360, fps=20, with_audio=True)
    clip2 = _make_video(tmp_path / "c2.mp4", duration_sec=1.2, width=800, height=600, fps=30, with_audio=False)

    out_path = media_tools.concatenate_scene_videos_tool_fn(
        [str(clip1), str(clip2)],
        output_filename="master_clean.mp4",
        output_dir=tmp_path / "out",
        transition="none",
    )

    assert out_path is not None
    assert Path(out_path).name == "master_clean.mp4"
    stream = _probe_video_stream(Path(out_path))
    assert (stream["width"], stream["height"]) == (1280, 720)
    assert stream["avg_frame_rate"] == "24/1"
    assert utils.has_audio_stream(out_path) is True
    assert utils.get_video_duration(out_path) >= 2.25


def test_concatenate_slideleft_xfade_and_acrossfade_unified_24fps(tmp_path: Path) -> None:
    """Smooth 0.30s slideleft xfade + acrossfade handles 3 mixed-fps clips (incl. silent clip)."""
    clip_1 = _make_video(tmp_path / "s1.mp4", duration_sec=1.5, width=640, height=360, fps=15, with_audio=True)
    clip_2 = _make_video(tmp_path / "s2.mp4", duration_sec=1.5, width=800, height=600, fps=30, with_audio=False)
    clip_3 = _make_video(tmp_path / "s3.mp4", duration_sec=1.5, width=1280, height=720, fps=24, with_audio=True)

    out_path = media_tools.concatenate_scene_videos_tool_fn(
        [str(clip_1), str(clip_2), str(clip_3)],
        output_filename="master_slideleft.mp4",
        output_dir=tmp_path / "out_xfade",
        transition="slideleft",
        transition_sec=0.30,
    )

    assert out_path is not None
    stream = _probe_video_stream(Path(out_path))
    assert (stream["width"], stream["height"]) == (1280, 720)
    assert stream["avg_frame_rate"] == "24/1"
    assert stream["pix_fmt"] == "yuv420p"
    assert utils.has_audio_stream(out_path) is True
    # 3 x 1.5s minus 2 x 0.30s transitions = ~3.90s
    dur = utils.get_video_duration(out_path)
    assert 3.65 <= dur <= 4.15


def test_concatenate_fadewhite_breath_pause_zero_audio_overlap_and_white_boundary(tmp_path: Path) -> None:
    """Default fadewhite + breath_sec=0.35 has zero audio overlap, exact additive duration, and #FFFFFF boundary."""
    clip_a = _make_video(
        tmp_path / "tone_440.mp4",
        duration_sec=1.4,
        width=640,
        height=360,
        fps=24,
        with_audio=True,
        color="0x102050",
        audio_freq_hz=440,
    )
    clip_b = _make_video(
        tmp_path / "tone_880.mp4",
        duration_sec=1.4,
        width=640,
        height=360,
        fps=24,
        with_audio=True,
        color="0x104020",
        audio_freq_hz=880,
    )

    out_path = media_tools.concatenate_scene_videos_tool_fn(
        [str(clip_a), str(clip_b)],
        output_filename="master_fadewhite.mp4",
        output_dir=tmp_path / "out_fw",
        transition="fadewhite",
        transition_sec=0.45,
        breath_sec=0.35,
    )

    assert out_path is not None
    out_file = Path(out_path)
    stream = _probe_video_stream(out_file)
    assert (stream["width"], stream["height"]) == (1280, 720)
    assert stream["avg_frame_rate"] == "24/1"
    assert stream["pix_fmt"] == "yuv420p"
    assert utils.has_audio_stream(out_file) is True

    # Exact additive timeline: 1.40s + 0.35s breath + 1.40s = 3.15s
    total_dur = utils.get_video_duration(out_file)
    assert abs(total_dur - 3.15) < 0.15

    # Pure #FFFFFF clean whiteboard frame right at the transition boundary (t = 1.75s)
    boundary_luma = _extract_frame_mean_luma(out_file, timestamp_sec=1.75)
    assert boundary_luma >= 250.0, f"Expected pure #FFFFFF boundary frame, got mean_luma={boundary_luma:.2f}"
    # Mid-clip frames remain rich dark blue / dark green (not washed out)
    assert _extract_frame_mean_luma(out_file, timestamp_sec=0.60) < 80.0
    assert _extract_frame_mean_luma(out_file, timestamp_sec=2.50) < 80.0

    # Audio audit: strong signal in Clip A & Clip B, strict silence gap during breath [1.50s..1.68s]
    sr = 44100
    pcm = _decode_mono_pcm(out_file, sample_rate=sr)
    rms_a = float(np.sqrt(np.mean(pcm[int(0.25 * sr) : int(1.15 * sr)].astype(np.float64) ** 2)))
    rms_b = float(np.sqrt(np.mean(pcm[int(2.00 * sr) : int(2.90 * sr)].astype(np.float64) ** 2)))
    gap_peak = int(np.max(np.abs(pcm[int(1.50 * sr) : int(1.68 * sr)])))
    assert rms_a > 2000.0
    assert rms_b > 2000.0
    assert gap_peak < 150, f"Expected strict silence gap between clips (zero audio overlap), got peak={gap_peak}"


def test_concatenate_fade_black_scene_breath_and_padded_slideleft(tmp_path: Path) -> None:
    """Verify chapter scene_breath_sec=0.65 fade-to-black AND breath-padded slideleft protection."""
    clip_a = _make_video(
        tmp_path / "ch1.mp4",
        duration_sec=1.4,
        width=640,
        height=360,
        fps=24,
        with_audio=True,
        color="white",
        audio_freq_hz=440,
    )
    clip_b = _make_video(
        tmp_path / "ch2.mp4",
        duration_sec=1.4,
        width=640,
        height=360,
        fps=24,
        with_audio=True,
        color="white",
        audio_freq_hz=880,
    )

    # 1. Chapter-level fade (black) with 0.65s breath pause -> ~3.45s additive duration + black boundary
    fade_out = media_tools.concatenate_scene_videos_tool_fn(
        [str(clip_a), str(clip_b)],
        output_filename="master_fade_black.mp4",
        output_dir=tmp_path / "out_fade",
        transition="fade",
        transition_sec=0.45,
        breath_sec=0.65,
    )
    assert fade_out is not None
    fade_file = Path(fade_out)
    base_a = max(utils.get_video_duration(clip_a), utils.get_audio_duration(clip_a))
    base_b = max(utils.get_video_duration(clip_b), utils.get_audio_duration(clip_b))
    assert abs(utils.get_video_duration(fade_file) - (base_a + 0.65 + base_b)) < 0.15
    assert _extract_frame_mean_luma(fade_file, timestamp_sec=base_a + 0.65 - 0.02) <= 25.0

    sr = 44100
    pcm = _decode_mono_pcm(fade_file, sample_rate=sr)
    gap_peak = int(np.max(np.abs(pcm[int(1.52 * sr) : int(1.96 * sr)])))
    assert gap_peak < 150

    # 2. Legacy slideleft with explicit breath_sec=0.35 pads Clip A before xfade (zero speech truncation!)
    slide_padded = media_tools.concatenate_scene_videos_tool_fn(
        [str(clip_a), str(clip_b)],
        output_filename="master_slide_padded.mp4",
        output_dir=tmp_path / "out_slide_pad",
        transition="slideleft",
        transition_sec=0.30,
        breath_sec=0.35,
    )
    assert slide_padded is not None
    # 1.40 + 0.35 breath + 1.40 - 0.30 xfade = 2.85s (full speech preserved!)
    assert abs(utils.get_video_duration(slide_padded) - 2.85) < 0.18


def test_master_narration_audio_real_ffmpeg_broadcast_chain(tmp_path: Path) -> None:
    raw_wav = _write_wav(tmp_path / "raw_voice.wav", duration_sec=1.8, sample_rate=24000, freq_hz=300.0)
    mastered = media_tools.master_narration_audio(raw_wav, output_wav=tmp_path / "mastered_voice.wav")

    assert mastered is not None
    assert Path(mastered).is_file()
    assert abs(utils.get_audio_duration(mastered) - 1.8) < 0.15
    with wave.Wave_read(mastered) as wav_file:
        assert wav_file.getframerate() == 44100
        assert wav_file.getnchannels() == 1
        samples = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype="<i2")
    assert float(np.max(np.abs(samples))) > 500.0


def test_procedural_marker_foley_strict_window_gating_and_mix(tmp_path: Path) -> None:
    """Marker foley MUST have strict zero energy outside draw windows and mix cleanly onto video."""
    foley_wav = media_tools.synthesize_marker_foley_wav(
        draw_windows=[(0.5, 1.5), (2.5, 3.0)],
        total_duration_sec=3.5,
        output_wav=tmp_path / "foley.wav",
        volume_db=-24.0,
        sample_rate=44100,
    )
    assert Path(foley_wav).is_file()
    with wave.Wave_read(foley_wav) as wav_file:
        sr = wav_file.getframerate()
        pcm = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype="<i2")

    # Strict instant silence outside every draw window (0.0..0.48, 1.52..2.48, 3.02..3.50)
    assert int(np.max(np.abs(pcm[: int(0.48 * sr)]))) == 0
    assert int(np.max(np.abs(pcm[int(1.52 * sr) : int(2.48 * sr)]))) == 0
    assert int(np.max(np.abs(pcm[int(3.02 * sr) :]))) == 0

    # Active soft marker scribble strictly inside draw windows, gently scaled (~-24 dB)
    win1_peak = int(np.max(np.abs(pcm[int(0.60 * sr) : int(1.40 * sr)])))
    win2_peak = int(np.max(np.abs(pcm[int(2.60 * sr) : int(2.90 * sr)])))
    assert 200 < win1_peak < 4000
    assert 200 < win2_peak < 4000

    # Real FFmpeg mix onto narrated video + empty-window passthrough
    vid = _make_video(tmp_path / "narr.mp4", duration_sec=2.0, width=320, height=180, fps=24, with_audio=True)
    mixed = media_tools.mix_marker_foley(
        vid,
        draw_windows=[(0.2, 1.2)],
        output_path=tmp_path / "narr_with_foley.mp4",
        volume_db=-24.0,
    )
    assert mixed is not None and Path(mixed).is_file()
    assert utils.has_audio_stream(mixed) is True
    assert abs(utils.get_video_duration(mixed) - 2.0) < 0.2

    passthrough = media_tools.mix_marker_foley(vid, draw_windows=[], output_path=tmp_path / "no_foley.mp4")
    assert passthrough is not None and Path(passthrough).is_file()


def test_word_pop_ass_marathi_devanagari_whole_word_safety_and_burn(tmp_path: Path) -> None:
    """Marathi word-pop ASS highlights whole words in Color-Bible hex and never splits Devanagari clusters."""
    assert media_tools.hex_to_ass_bgr("#E68A00") == "&H00008AE6&"
    assert media_tools.hex_to_ass_bgr("#C62828") == "&H002828C6&"

    marathi_words = [
        TranscriptWord(word="संत", start_sec=0.05, end_sec=0.30),
        TranscriptWord(word="तुकाराम", start_sec=0.31, end_sec=0.65),
        TranscriptWord(word="महाराजांनी", start_sec=0.66, end_sec=1.05),
        TranscriptWord(word="विठ्ठलाच्या", start_sec=1.06, end_sec=1.45),
        TranscriptWord(word="पंढरपूरच्या", start_sec=1.50, end_sec=1.90),
        TranscriptWord(word="भक्तीचा", start_sec=1.92, end_sec=2.25),
        TranscriptWord(word="मार्ग", start_sec=2.26, end_sec=2.55),
        TranscriptWord(word="दाखवला.", start_sec=2.56, end_sec=2.95),
    ]
    tx_doc = TranscriptDocument(
        run_id="rv3_marathi_pop",
        language="marathi",
        duration_seconds=3.0,
        full_text=" ".join(w.word for w in marathi_words),
        words=marathi_words,
    )

    ass_out = tmp_path / "marathi_pop.ass"
    written = media_tools.convert_transcript_to_word_pop_ass(
        transcript_doc=tx_doc,
        ass_path=ass_out,
        accent_hex="#E68A00",
        language="marathi",
        words_per_chunk=4,
    )
    ass_text = Path(written).read_text(encoding="utf-8")
    assert "Style: Default,Noto Sans Devanagari,18" in ass_text

    dialogue_lines = [ln for ln in ass_text.splitlines() if ln.startswith("Dialogue:")]
    assert len(dialogue_lines) == 8
    # Every Marathi word must be highlighted as an intact whole token (never split inside a grapheme cluster!)
    for word_obj in marathi_words:
        expected_pop = f"{{\\1c&H00008AE6&\\b1}}{word_obj.word}{{\\1c&H00FFFFFF&\\b0}}"
        assert any(expected_pop in ln for ln in dialogue_lines), f"Missing intact whole-word pop: {word_obj.word}"

    # Real FFmpeg burn with word_pop=True + ass='...':shaping=complex
    vid = _make_video(tmp_path / "marathi_clean.mp4", duration_sec=3.0, width=320, height=180, fps=24, with_audio=True)
    burned = media_tools.burn_subtitles(
        video_path=vid,
        output_path=tmp_path / "marathi_word_pop.mp4",
        language="marathi",
        transcript_doc=tx_doc,
        accent_hex="#E68A00",
        word_pop=True,
        words_per_chunk=4,
    )
    assert burned is not None and Path(burned).is_file()
    assert Path(burned).stat().st_size > 0
    assert not list(tmp_path.glob("sub_tmp_*.ass"))


def test_ensure_dark_bg_readable_hex_lifts_dark_accents_and_preserves_bright(tmp_path: Path) -> None:
    """Dark accents (#1D4ED8, #8B0000) auto-lift to crisp readable luminance; bright #F59E0B stays intact."""
    def _lum(hex_val: str) -> float:
        raw = hex_val.lstrip("#")
        return (
            0.2126 * (int(raw[0:2], 16) / 255.0)
            + 0.7152 * (int(raw[2:4], 16) / 255.0)
            + 0.0722 * (int(raw[4:6], 16) / 255.0)
        )

    lifted_cobalt = media_tools.ensure_dark_bg_readable_hex("#1D4ED8")
    lifted_crimson = media_tools.ensure_dark_bg_readable_hex("#8B0000")
    kept_amber = media_tools.ensure_dark_bg_readable_hex("#F59E0B")
    kept_saffron = media_tools.ensure_dark_bg_readable_hex("#E68A00")

    assert lifted_cobalt != "#1D4ED8"
    assert _lum(lifted_cobalt) >= 0.55
    # Hue stays blue-dominant (B > R)
    assert int(lifted_cobalt[5:7], 16) > int(lifted_cobalt[1:3], 16)

    assert lifted_crimson != "#8B0000"
    assert _lum(lifted_crimson) >= 0.55
    # Hue stays red-dominant (R > B)
    assert int(lifted_crimson[1:3], 16) > int(lifted_crimson[5:7], 16)

    assert kept_amber == "#F59E0B"
    assert kept_saffron == "#E68A00"

    # End-to-end verification inside convert_transcript_to_word_pop_ass: dark cobalt lifts automatically
    doc = TranscriptDocument(
        run_id="cobalt_contrast",
        language="english",
        duration_seconds=1.5,
        full_text="Rates move currencies.",
        words=[
            TranscriptWord(word="Rates", start_sec=0.05, end_sec=0.45),
            TranscriptWord(word="move", start_sec=0.46, end_sec=0.85),
            TranscriptWord(word="currencies.", start_sec=0.86, end_sec=1.40),
        ],
    )
    ass_path = tmp_path / "cobalt_word_pop.ass"
    media_tools.convert_transcript_to_word_pop_ass(doc, ass_path, accent_hex="#1D4ED8", language="english")
    ass_text = ass_path.read_text(encoding="utf-8")
    assert media_tools.hex_to_ass_bgr(lifted_cobalt) in ass_text
    assert media_tools.hex_to_ass_bgr("#1D4ED8") not in ass_text


def _extract_frame_gray_array(
    video_path: Path,
    timestamp_sec: float,
    width: int = 1280,
    height: int = 720,
) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-ss",
        f"{timestamp_sec:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return np.frombuffer(proc.stdout, dtype=np.uint8).reshape(height, width)


def test_composite_svg_overlay_on_video_real_ffmpeg_alpha_fade_and_audio_preservation(tmp_path: Path) -> None:
    """Composite a 1280x720 Marathi Devanagari RGBA PNG post-video with smooth alpha fade & lossless audio."""
    vid = _make_video(
        tmp_path / "post_omni_clean.mp4",
        duration_sec=2.5,
        width=1280,
        height=720,
        fps=24,
        with_audio=True,
        color="white",
        audio_freq_hz=440,
    )
    svg_markup = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720">'
        '<rect x="44" y="24" width="480" height="84" rx="14" '
        'fill="#FFFDF8" stroke="#E68A00" stroke-width="5"/>'
        '<rect x="44" y="24" width="14" height="84" rx="4" fill="#E68A00"/>'
        '<text x="78" y="78" font-family="Noto Sans Devanagari, Nirmala UI, sans-serif" '
        'font-size="34" font-weight="700" fill="#111827">श्री दत्तात्रेय • चित्रकूट</text>'
        "</svg>"
    )
    overlay_png = tmp_path / "marathi_callout_rgba.png"
    svg_doc = fitz.open(stream=svg_markup.encode("utf-8"), filetype="svg")
    try:
        svg_doc[0].get_pixmap(alpha=True).save(str(overlay_png))
    finally:
        svg_doc.close()

    comp_out = tmp_path / "post_omni_with_svg.mp4"
    result = media_tools.composite_svg_overlay_on_video(
        video_path=vid,
        overlay_rgba_png=overlay_png,
        output_path=comp_out,
        fade_in_start_sec=0.60,
        fade_in_dur_sec=0.35,
        fade_out_dur_sec=0.20,
        fps=24,
    )

    assert result is not None
    out_file = Path(result)
    assert out_file == comp_out.resolve() and out_file.is_file()

    stream = _probe_video_stream(out_file)
    assert (stream["width"], stream["height"]) == (1280, 720)
    assert stream["avg_frame_rate"] == "24/1"
    assert stream["pix_fmt"] == "yuv420p"
    assert utils.has_audio_stream(out_file) is True
    assert abs(utils.get_video_duration(out_file) - 2.5) < 0.15

    # Audio preserved intact (non-zero RMS)
    pcm = _decode_mono_pcm(out_file, sample_rate=44100)
    rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))
    assert rms > 2000.0

    # t=0.10s pre-fade: top 22% safe zone is 100% pure clean #FFFFFF
    frame_pre = _extract_frame_gray_array(out_file, timestamp_sec=0.10)
    assert float(frame_pre[:160, :].mean()) >= 253.0
    assert int(frame_pre[:160, :].min()) >= 250

    # t=1.30s post-fade: crisp dark Marathi text + card in top 22%, bottom untouched #FFFFFF
    frame_mid = _extract_frame_gray_array(out_file, timestamp_sec=1.30)
    assert float(frame_mid[:160, :].mean()) < 252.0
    assert int(frame_mid[:160, :].min()) < 100
    assert float(frame_mid[200:, :].mean()) >= 253.0

    # t=2.45s fade-out: alpha dissolves smoothly back toward #FFFFFF
    frame_end = _extract_frame_gray_array(out_file, timestamp_sec=2.45)
    assert float(frame_end[:160, :].mean()) > float(frame_mid[:160, :].mean())

    # Silent video path also succeeds cleanly without adding an audio track
    silent_vid = _make_video(
        tmp_path / "silent_clean.mp4",
        duration_sec=1.5,
        width=1280,
        height=720,
        fps=24,
        with_audio=False,
        color="white",
    )
    silent_comp = media_tools.composite_svg_overlay_on_video(
        video_path=silent_vid,
        overlay_rgba_png=overlay_png,
        output_path=tmp_path / "silent_with_svg.mp4",
        fade_in_start_sec=0.0,
        fade_in_dur_sec=0.25,
        fade_out_dur_sec=0.15,
        fps=24,
    )
    assert silent_comp is not None and Path(silent_comp).is_file()
    assert utils.has_audio_stream(silent_comp) is False
    silent_stream = _probe_video_stream(Path(silent_comp))
    assert (silent_stream["width"], silent_stream["height"]) == (1280, 720)
    assert silent_stream["avg_frame_rate"] == "24/1"
    assert silent_stream["pix_fmt"] == "yuv420p"


def test_merge_audio_video_tpad_and_apad_in_work_dir(tmp_path: Path) -> None:
    ctx = _make_offline_ctx(tmp_path)
    vid = _make_video(tmp_path / "silent.mp4", duration_sec=1.5, with_audio=False)
    longer_audio = _write_wav(tmp_path / "long.wav", duration_sec=2.6)
    shorter_audio = _write_wav(tmp_path / "short.wav", duration_sec=0.8)

    with run_context_scope(ctx):
        merged_hold = media_tools.merge_audio_video_tool_fn(vid, longer_audio)
        merged_pad = media_tools.merge_audio_video_tool_fn(vid, shorter_audio)

    assert merged_hold is not None and merged_pad is not None
    assert merged_hold != merged_pad
    assert Path(merged_hold).parent == ctx.work_dir.resolve()
    assert Path(merged_pad).parent == ctx.work_dir.resolve()
    # Audio > video: video frozen to match longer audio
    assert utils.get_video_duration(merged_hold) >= 2.45
    # Video > audio: full video preserved without cropping
    assert utils.get_video_duration(merged_pad) >= 1.4


def test_subtitle_font_selection_and_burn_preserves_srt_and_transcript(tmp_path: Path) -> None:
    assert media_tools.select_subtitle_font("hindi") == "Noto Sans Devanagari"
    assert media_tools.select_subtitle_font("marathi") == "Noto Sans Devanagari"
    assert media_tools.select_subtitle_font("english") == "Noto Sans"
    assert media_tools.select_subtitle_font("hindi", available_fonts=["Arial", "Nirmala UI"]) == "Nirmala UI"
    assert media_tools.select_subtitle_font("english", available_fonts=["DejaVu Sans", "Arial"]) == "DejaVu Sans"

    vid = _make_video(tmp_path / "clean.mp4", duration_sec=1.8, width=320, height=180, fps=25, with_audio=True)
    srt_hi = tmp_path / "subtitles_hindi.srt"
    srt_hi.write_text(
        "1\n00:00:00,000 --> 00:00:01,500\n"
        "खाली स्थान के चिह्न के बिना 15 और 105 में भ्रम हो जाता था — "
        "प्राचीन भारत के आर्यभट और ब्रह्मगुप्त ने इसे हल किया।\n\n",
        encoding="utf-8",
    )
    tx_json = tmp_path / "transcript.json"
    tx_json.write_text('{"run_id": "keep-me"}\n', encoding="utf-8")

    burned = media_tools.burn_subtitles(
        video_path=vid,
        srt_path=srt_hi,
        output_path=tmp_path / "master_subtitled_hindi.mp4",
        language="hindi",
    )

    assert burned is not None
    assert Path(burned).is_file()
    assert Path(burned).stat().st_size > 0
    # MUST NEVER delete .srt or transcript.json, and MUST clean up temp .ass files!
    assert srt_hi.is_file()
    assert tx_json.is_file()
    assert not list(tmp_path.glob("*.ass"))


def test_convert_srt_to_ass_and_burn_uses_complex_shaping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify UTF-8 SRT->ASS dialogue conversion, ``ass=...:shaping=complex``, and temp .ass cleanup."""
    srt_file = tmp_path / "hindi_conjuncts.srt"
    srt_file.write_bytes(
        (
            "\ufeff1\r\n"
            "00:00:00,500 --> 00:00:01,999\r\n"
            "खाली स्थान के चिह्न के बिना\r\n"
            "आर्यभट और ब्रह्मगुप्त ने शून्य हल किया।\r\n\r\n"
            "2\r\n"
            "00:00:02,100 --> 00:00:05,250\r\n"
            "नालंदा से भिन्नमाल तक गणित का प्रसार हुआ।\r\n"
        ).encode("utf-8")
    )
    ass_out = tmp_path / "converted.ass"
    written_ass = media_tools.convert_srt_to_ass(
        srt_path=srt_file,
        ass_path=ass_out,
        font_name="Noto Sans Devanagari",
        font_size=18,
        margin_v=24,
    )
    ass_text = Path(written_ass).read_text(encoding="utf-8")
    assert "[Script Info]" in ass_text
    assert "ScriptType: v4.00+" in ass_text
    assert "Style: Default,Noto Sans Devanagari,18,&H00FFFFFF,&H000000FF,&H00000000,&H80000000" in ass_text
    assert (
        r"Dialogue: 0,0:00:00.50,0:00:02.00,Default,,0,0,0,,"
        r"खाली स्थान के चिह्न के बिना\Nआर्यभट और ब्रह्मगुप्त ने शून्य हल किया।"
    ) in ass_text
    assert (
        "Dialogue: 0,0:00:02.10,0:00:05.25,Default,,0,0,0,,"
        "नालंदा से भिन्नमाल तक गणित का प्रसार हुआ।"
    ) in ass_text

    # Intercept subprocess.run in burn_subtitles to assert exact -vf ass='...':shaping=complex
    dummy_vid = tmp_path / "dummy.mp4"
    dummy_vid.write_bytes(b"fake-mp4-bytes")
    out_vid = tmp_path / "burned_hindi.mp4"
    captured: Dict[str, Any] = {}

    def _fake_ffmpeg(cmd: List[str], **_kwargs: Any) -> SimpleNamespace:
        captured["cmd"] = list(cmd)
        vf_arg = cmd[cmd.index("-vf") + 1]
        captured["vf"] = vf_arg
        # Verify temp .ass exists during FFmpeg invocation with UTF-8 Devanagari content
        ass_candidates = list(tmp_path.glob("sub_tmp_*.ass"))
        assert len(ass_candidates) == 1
        captured["temp_ass_path"] = ass_candidates[0]
        captured["temp_ass_text"] = ass_candidates[0].read_text(encoding="utf-8")
        out_vid.write_bytes(b"fake-burned-mp4")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(media_tools.subprocess, "run", _fake_ffmpeg)
    result = media_tools.burn_subtitles(
        video_path=dummy_vid,
        srt_path=srt_file,
        output_path=out_vid,
        language="hindi",
    )

    assert result == str(out_vid.resolve())
    assert captured["vf"].startswith("ass='")
    assert captured["vf"].endswith("':shaping=complex")
    assert "subtitles=" not in captured["vf"]
    assert "Noto Sans Devanagari" in captured["temp_ass_text"]
    assert "आर्यभट और ब्रह्मगुप्त ने शून्य हल किया।" in captured["temp_ass_text"]
    # Temp .ass deleted in finally, original .srt preserved!
    assert not captured["temp_ass_path"].exists()
    assert srt_file.is_file()


def test_compute_clamped_atempo_and_align_and_mux(tmp_path: Path) -> None:
    # Extreme slow source (0.5 ratio) clamps strictly to 0.92 + silence padding
    tempo_low, pad_low = media_tools.compute_clamped_atempo(source_duration_sec=2.0, target_duration_sec=4.0)
    assert tempo_low == pytest.approx(0.92)
    assert pad_low == pytest.approx(4.0 - (2.0 / 0.92), abs=1e-4)

    # Extreme fast source (2.0 ratio) clamps strictly to 1.12 with 0 pad
    tempo_high, pad_high = media_tools.compute_clamped_atempo(source_duration_sec=6.0, target_duration_sec=3.0)
    assert tempo_high == pytest.approx(1.12)
    assert pad_high == 0.0

    # Even if caller passes looser bounds, strict [0.92, 1.12] bounds hold
    tempo_guard, _ = media_tools.compute_clamped_atempo(1.0, 5.0, min_tempo=0.5, max_tempo=2.0)
    assert 0.92 <= tempo_guard <= 1.12

    # Real FFmpeg audio alignment & mux onto master_clean.mp4
    src_audio = _write_wav(tmp_path / "hi_seg.wav", duration_sec=1.5)
    aligned = media_tools.align_translated_audio_segment(
        audio_path=src_audio,
        target_duration_sec=2.2,
        output_path=tmp_path / "hi_aligned.wav",
    )
    assert aligned is not None
    assert abs(utils.get_audio_duration(aligned) - 2.2) < 0.15

    # Concatenate two audio segments
    seg2 = _write_wav(tmp_path / "hi_seg2.wav", duration_sec=0.8)
    joined = media_tools.concat_audio_segments([aligned, seg2], output_path=tmp_path / "hi_full.wav")
    assert joined is not None
    assert abs(utils.get_audio_duration(joined) - 3.0) < 0.2

    # Mux translated audio onto clean video
    clean_vid = _make_video(tmp_path / "master_clean.mp4", duration_sec=2.0, with_audio=True)
    dubbed = media_tools.mux_audio_onto_video(clean_vid, joined, output_path=tmp_path / "dubbed.mp4")
    assert dubbed is not None
    assert utils.has_audio_stream(dubbed) is True
    assert utils.get_video_duration(dubbed) >= 2.85


# ---------------------------------------------------------------------------
# 3. tools/story_planner_tool.py Tests
# ---------------------------------------------------------------------------


def test_verbatim_planner_removes_5part_and_10scene_cap_with_100pct_fidelity(tmp_path: Path) -> None:
    """A long autobiography MUST exceed 5 parts and 10 scenes with 0 words dropped or altered."""
    sentences = [
        f"Chapter {i} recounts how our village built stone canals, planted orchards, "
        f"and taught every child to read under lantern light in year {1900 + i}."
        for i in range(1, 37)
    ]
    autobiography = " ".join(sentences)
    assert len(autobiography.split()) > 700

    # Mock LLM deliberately returning incomplete/hallucinated beats to verify reconciliation!
    hallucinated_response = SimpleNamespace(
        text=json.dumps(
            [
                {
                    "scene_number": 1,
                    "description": "Village canal",
                    "visual_setup": "Whiteboard grid",
                    "search_queries": ["Village canal"],
                    "panels": [
                        {
                            "panel_number": p_idx,
                            "narration_beat": f"HALLUCINATED WRONG TEXT {p_idx}",
                            "visual_description": f"P{p_idx}",
                        }
                        for p_idx in range(1, 7)
                    ],
                }
            ]
        ),
        usage_metadata=SimpleNamespace(prompt_token_count=300, candidates_token_count=120),
    )
    fake_client = _FakeLLMClient([hallucinated_response])
    ctx = _make_offline_ctx(tmp_path)
    run_cfg = RunConfig(verbatim_mode=True, max_scenes=None, language="english")

    with run_context_scope(ctx):
        global_plan, scene_plans = story_planner_tool.story_planner_tool_fn(
            user_input=autobiography,
            run_config=run_cfg,
            words_per_scene=55,
            genai_client=fake_client,
        )

    # Strictly NO 5-part or 10-scene artificial cap!
    assert len(scene_plans) > 10
    assert global_plan["total_scenes"] == len(scene_plans)
    assert global_plan["script_editable"] is False
    assert global_plan["mode"] == "verbatim"

    # 100.0% EXACT word fidelity across ALL scenes AND across ALL 6*N panels!
    scene_texts = [sp.narration for sp in scene_plans]
    panel_beats = [p.narration_beat for sp in scene_plans for p in sp.panels]
    assert story_planner_tool.verify_verbatim_fidelity(autobiography, scene_texts) is True
    assert story_planner_tool.verify_verbatim_fidelity(autobiography, panel_beats) is True
    assert "HALLUCINATED" not in " ".join(panel_beats)


def test_reconcile_verbatim_beats_handles_drops_additions_and_short_text() -> None:
    source = "One small step for man, one giant leap for mankind."
    reconciled = story_planner_tool.reconcile_verbatim_beats(
        source_text=source,
        proposed_beats=["One small step", "DROPPED EVERYTHING ELSE"],
        target_panels=6,
    )
    assert len(reconciled) == 6
    assert story_planner_tool.verify_verbatim_fidelity(source, reconciled) is True

    # Fewer words than panels
    short_src = "Victory at dawn."
    short_beats = story_planner_tool.reconcile_verbatim_beats(short_src, [], target_panels=6)
    assert len(short_beats) == 6
    assert story_planner_tool.verify_verbatim_fidelity(short_src, short_beats) is True

    # Assertion raises explicitly on any mismatch
    with pytest.raises(ValueError, match="Verbatim fidelity"):
        story_planner_tool.assert_verbatim_fidelity(source, ["One small step for man"])


def test_transcribe_and_subtitle_tool_preserves_transcript_and_srt(tmp_path: Path) -> None:
    ctx = _make_offline_ctx(tmp_path)
    vid = _make_video(tmp_path / "master_clean.mp4", duration_sec=2.0, width=320, height=180, fps=25, with_audio=True)
    aud = _write_wav(tmp_path / "narr.wav", duration_sec=2.0)

    words = [
        SimpleNamespace(word="Mysore", start_offset="0.050s", end_offset="0.500s"),
        SimpleNamespace(word="rockets", start_offset="0.520s", end_offset="1.100s"),
        SimpleNamespace(word="soared.", start_offset="1.120s", end_offset="1.800s"),
    ]
    fake_part = SimpleNamespace(audio_transcription=SimpleNamespace(words=words), text=None)
    fake_client = _FakeLLMClient(
        [
            SimpleNamespace(
                candidates=[SimpleNamespace(content=SimpleNamespace(parts=[fake_part]))],
                usage_metadata=SimpleNamespace(prompt_token_count=60, candidates_token_count=10),
            )
        ]
    )

    with run_context_scope(ctx):
        out_vid = media_tools.transcribe_and_subtitle_tool_fn(
            video_path=vid,
            audio_path=aud,
            language="english",
            custom_vocabulary=["Mysore"],
            genai_client=fake_client,
        )

    assert out_vid is not None
    assert Path(out_vid).is_file()
    assert (ctx.output_dir / "transcript.json").is_file()
    assert (ctx.output_dir / "subtitles_english.srt").is_file()


def test_creative_planner_uses_helium_and_records_cost(tmp_path: Path) -> None:
    creative_json = {
        "global_plan": {
            "title": "Mysore Rockets",
            "tone": "dramatic",
            "narrative_persona": "Historian",
            "total_scenes": 1,
        },
        "scenes": [
            {
                "scene_number": 1,
                "narration": "Iron-cased rockets transformed warfare in 1780.",
                "description": "Battle of Pollilur",
                "visual_setup": "3x2 whiteboard grid",
                "search_queries": ["Tipu Sultan", "Mysore rocket"],
                "panels": [
                    {
                        "panel_number": idx,
                        "narration_beat": f"Beat {idx} of Mysore rockets.",
                        "visual_description": f"Whiteboard panel {idx}",
                    }
                    for idx in range(1, 7)
                ],
            }
        ],
    }
    fake_client = _FakeLLMClient(
        [
            SimpleNamespace(
                text=json.dumps(creative_json),
                usage_metadata=SimpleNamespace(prompt_token_count=150, candidates_token_count=200),
            )
        ]
    )
    ctx = _make_offline_ctx(tmp_path)
    run_cfg = RunConfig(verbatim_mode=False, max_scenes=1, language="english")

    with run_context_scope(ctx):
        g_plan, s_plans = story_planner_tool.story_planner_tool_fn(
            user_input="History of Mysore Rockets",
            run_config=run_cfg,
            genai_client=fake_client,
        )

    assert g_plan["title"] == "Mysore Rockets"
    assert len(s_plans) == 1
    assert len(s_plans[0].panels) == 6
    assert fake_client.calls[0]["model"] == "gemini-4-helium"
    assert ctx.ledger.total_cost_usd > 0.0
