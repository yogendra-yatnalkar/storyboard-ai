"""Offline unit tests for procedural Studio SFX Library and broadcast sound-design mixer.

100% offline ($0.00 live API spend): validates deterministic synthesis of all 6
persistent studio WAVs + ``library.json``, zero clipping (``max_abs < 0.95``),
seamless loop continuity on ``ambient_focus_pad.wav`` & ``marker_scribble.wav``,
and real FFmpeg ``mix_studio_sound_design`` over a 24fps video clip preserving
speech loudness and valid stereo AAC output.
"""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

from tools import music_primitives, sfx_library_tool, utils


def _read_wav_float(wav_path: Path) -> tuple[np.ndarray, int]:
    with wave.Wave_read(str(wav_path)) as wav_file:
        sr = wav_file.getframerate()
        raw = wav_file.readframes(wav_file.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32767.0, sr


def _make_24fps_clip(out_path: Path, duration_sec: float = 3.0, with_audio: bool = True) -> Path:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=white:s=1280x720:r=24:d={duration_sec:.2f}",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_sec:.2f}"])
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-ac",
                "2",
                "-ar",
                "44100",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                str(out_path),
            ]
        )
    else:
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_path)])
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return out_path


def _probe_audio_stream(video_path: Path) -> Dict[str, object]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name,sample_rate,channels",
        "-of",
        "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    return json.loads(res.stdout)["streams"][0]


def _decode_mono_rms(media_path: Path) -> float:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-i",
        str(media_path),
        "-vn",
        "-ar",
        "44100",
        "-ac",
        "1",
        "-f",
        "s16le",
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    samples = np.frombuffer(proc.stdout, dtype="<i2").astype(np.float64) / 32767.0
    return float(np.sqrt(np.mean(samples**2)))


def test_ensure_sfx_library_deterministic_all_6_wavs_zero_clipping(tmp_path: Path) -> None:
    """All 6 studio WAVs + library.json generate deterministically with zero clipping."""
    dir_a = tmp_path / "lib_a"
    dir_b = tmp_path / "lib_b"

    manifest_a = sfx_library_tool.ensure_sfx_library(dir_a)
    manifest_b = sfx_library_tool.ensure_sfx_library(dir_b)

    assert (dir_a / "library.json").is_file()
    expected_durations = {
        "marker_scribble": 4.0,
        "whiteboard_wipe_whoosh": 0.40,
        "callout_pop_chime": 0.22,
        "chapter_swell_chime": 0.80,
        "emphasis_tick": 0.12,
        "ambient_focus_pad": 30.0,
    }
    assets = {item["id"]: item for item in manifest_a["assets"]}
    assert set(assets.keys()) == set(expected_durations.keys())
    assert len(manifest_b["assets"]) == 6

    for asset_id, exp_dur in expected_durations.items():
        path_a = Path(sfx_library_tool.get_sfx_path(asset_id, dir_a))
        path_b = Path(sfx_library_tool.get_sfx_path(f"{asset_id}.wav", dir_b))
        assert path_a.is_file() and path_b.is_file()
        # Deterministic seed: byte-for-byte identical across runs
        assert path_a.read_bytes() == path_b.read_bytes()

        samples, sr = _read_wav_float(path_a)
        assert sr == 44100
        assert abs((len(samples) / float(sr)) - exp_dur) < 0.02
        max_abs = float(np.max(np.abs(samples)))
        assert 0.20 < max_abs < 0.95, f"{asset_id} peak {max_abs:.3f} outside safe non-clipping band"

    # Unknown asset name raises KeyError cleanly
    with pytest.raises(KeyError):
        sfx_library_tool.get_sfx_path("nonexistent_sfx", dir_a)


def test_ambient_focus_pad_and_marker_scribble_seamless_loop(tmp_path: Path) -> None:
    """Seamless-loopable assets wrap smoothly from sample N-1 to sample 0 with zero click."""
    lib_dir = tmp_path / "sfx_loop"
    sfx_library_tool.ensure_sfx_library(lib_dir)

    for loop_id in ("ambient_focus_pad", "marker_scribble"):
        wav_path = Path(sfx_library_tool.get_sfx_path(loop_id, lib_dir))
        samples, _ = _read_wav_float(wav_path)
        wrap_jump = abs(float(samples[-1]) - float(samples[0]))
        typical_step = float(np.percentile(np.abs(np.diff(samples)), 99))
        # Boundary wrap step stays within normal waveform step range (zero loop click)
        assert wrap_jump <= max(0.05, typical_step * 2.5), (
            f"{loop_id} loop seam jump {wrap_jump:.4f} exceeded threshold (p99={typical_step:.4f})"
        )


def test_mix_studio_sound_design_real_ffmpeg_24fps_preserves_speech_and_aac_stereo(tmp_path: Path) -> None:
    """Real FFmpeg studio sound-design mix preserves speech loudness, 24fps video, and stereo AAC."""
    lib_dir = tmp_path / "sfx_mix_lib"
    sfx_library_tool.ensure_sfx_library(lib_dir)

    narr_clip = _make_24fps_clip(tmp_path / "story_24fps.mp4", duration_sec=3.2, with_audio=True)
    orig_rms = _decode_mono_rms(narr_clip)
    out_mp4 = tmp_path / "story_studio_mixed.mp4"

    mixed = sfx_library_tool.mix_studio_sound_design(
        video_path=narr_clip,
        draw_windows=[(0.15, 1.30), (1.80, 2.50)],
        transition_times=[1.55],
        callout_times=[1.10, 2.35],
        chapter_times=[0.05],
        emphasis_times=[2.00],
        enable_ambient_bed=True,
        enable_marker_foley=True,
        enable_whoosh=True,
        enable_callout_pop=True,
        enable_chapter_swell=True,
        output_path=out_mp4,
        library_dir=lib_dir,
    )

    assert mixed is not None
    out_file = Path(mixed)
    assert out_file == out_mp4.resolve() and out_file.is_file()
    assert abs(utils.get_video_duration(out_file) - 3.2) < 0.20

    audio_stream = _probe_audio_stream(out_file)
    assert audio_stream["codec_name"] == "aac"
    assert int(audio_stream["sample_rate"]) == 44100
    assert int(audio_stream["channels"]) == 2

    # Speech loudness preserved cleanly (not crushed by amix normalization!)
    mixed_rms = _decode_mono_rms(out_file)
    assert abs(mixed_rms - orig_rms) / max(1e-6, orig_rms) < 0.15

    # No lingering temp WAV files
    assert not list(tmp_path.glob("*_tmp_*.wav"))

    # Silent video path also produces valid stereo AAC sound design
    silent_clip = _make_24fps_clip(tmp_path / "silent_24fps.mp4", duration_sec=2.0, with_audio=False)
    silent_out = sfx_library_tool.mix_studio_sound_design(
        video_path=silent_clip,
        draw_windows=[(0.2, 1.0)],
        callout_times=[0.9],
        enable_ambient_bed=True,
        output_path=tmp_path / "silent_studio_mixed.mp4",
        library_dir=lib_dir,
    )
    assert silent_out is not None and Path(silent_out).is_file()
    assert utils.has_audio_stream(silent_out) is True
    silent_audio = _probe_audio_stream(Path(silent_out))
    assert silent_audio["codec_name"] == "aac" and int(silent_audio["channels"]) == 2


def test_mix_studio_sound_design_with_procedural_music_bed_ducking(tmp_path: Path) -> None:
    """RV6 music_bed_path ducks stereo code-composed music smoothly under speech while keeping SFX active."""
    lib_dir = tmp_path / "sfx_music_lib"
    sfx_library_tool.ensure_sfx_library(lib_dir)

    # Render a real $0.00 stereo procedural music track shorter than video to also test seamless looping
    score = music_primitives.build_default_documentary_score(
        chapter_moods=["playful_anecdote", "warm_uplifting"],
        duration_sec=2.0,
        title="Test Bed",
    )
    music_wav = tmp_path / "procedural_bed.wav"
    music_res = music_primitives.render_musical_score(score, duration_sec=2.0, output_path=str(music_wav))
    assert music_res["cost_usd"] == 0.0 and music_wav.is_file()

    narr_clip = _make_24fps_clip(tmp_path / "story_music_24fps.mp4", duration_sec=3.5, with_audio=True)
    orig_rms = _decode_mono_rms(narr_clip)
    out_mp4 = tmp_path / "story_with_music_bed.mp4"

    mixed = sfx_library_tool.mix_studio_sound_design(
        video_path=narr_clip,
        draw_windows=[(0.2, 1.1)],
        transition_times=[1.6],
        callout_times=[1.0],
        chapter_times=[0.05],
        output_path=out_mp4,
        library_dir=lib_dir,
        music_bed_path=music_wav,
        music_bed_volume_db=-22.0,
    )

    assert mixed is not None
    out_file = Path(mixed)
    assert out_file == out_mp4.resolve() and out_file.is_file()
    assert abs(utils.get_video_duration(out_file) - 3.5) < 0.20

    audio_stream = _probe_audio_stream(out_file)
    assert audio_stream["codec_name"] == "aac"
    assert int(audio_stream["sample_rate"]) == 44100
    assert int(audio_stream["channels"]) == 2

    # Speech stays clear and uncrushed while ducked stereo music bed sits underneath
    mixed_rms = _decode_mono_rms(out_file)
    assert abs(mixed_rms - orig_rms) / max(1e-6, orig_rms) < 0.18
    assert not list(tmp_path.glob("*_tmp_*.wav"))

    # Silent video + music_bed_path produces audible stereo music bed even if ambient bed is disabled
    silent_clip = _make_24fps_clip(tmp_path / "silent_music_24fps.mp4", duration_sec=2.5, with_audio=False)
    silent_mixed = sfx_library_tool.mix_studio_sound_design(
        video_path=silent_clip,
        enable_ambient_bed=False,
        output_path=tmp_path / "silent_music_out.mp4",
        library_dir=lib_dir,
        music_bed_path=music_wav,
        music_bed_volume_db=-18.0,
    )
    assert silent_mixed is not None and Path(silent_mixed).is_file()
    assert _decode_mono_rms(Path(silent_mixed)) > 0.005
