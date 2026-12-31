"""Offline unit tests for Pure-NumPy Organic Studio Music Toolkit (tools.music_primitives).

100% offline ($0.00 live API spend): verifies every acoustic/lo-fi DSP primitive
(Karplus-Strong plucked strings, warm Rhodes/felt piano chords, upright bass /
cello pad, soft brushed percussion, stereo warm hall reverb & mastering),
all 5 MOOD_PRESETS, multi-section chapter-reactive score rendering, exact stereo
44.1 kHz WAV output, zero clipping (peak <= -1.5 dBFS / max_abs < 0.86),
byte-for-byte determinism, and BGM library persistence.
"""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest

from tools import music_primitives


def _read_stereo_wav(wav_path: Path) -> Tuple[np.ndarray, int, int]:
    with wave.Wave_read(str(wav_path)) as wav_file:
        sr = wav_file.getframerate()
        channels = wav_file.getnchannels()
        raw = wav_file.readframes(wav_file.getnframes())
    data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32767.0
    if channels > 1:
        data = data.reshape(-1, channels)
    return data, sr, channels


def test_music_theory_helpers_notes_and_chords() -> None:
    assert music_primitives.note_to_freq("A4") == pytest.approx(440.0, abs=1e-4)
    assert music_primitives.note_to_freq("C4") == pytest.approx(261.6256, abs=1e-2)
    assert music_primitives.note_to_freq(220.0) == pytest.approx(220.0)

    cmaj7 = music_primitives.chord_to_freqs("Cmaj7", base_octave=3)
    assert len(cmaj7) == 4
    assert cmaj7[0] == pytest.approx(130.8128, abs=0.1)
    assert cmaj7[-1] > cmaj7[0]

    custom = music_primitives.chord_to_freqs(["C4", "E4", "G4"])
    assert len(custom) == 3
    assert custom[0] == pytest.approx(261.6256, abs=0.1)

    with pytest.raises(ValueError):
        music_primitives.note_to_midi("NOT_A_NOTE")


def test_individual_dsp_instruments_organic_non_clipping_stereo() -> None:
    sr = music_primitives.MUSIC_SAMPLE_RATE

    # 1. Karplus-Strong plucked acoustic guitar, harp, pizzicato
    for inst in ("acoustic_guitar", "harp", "pizzicato"):
        pluck = music_primitives.synth_plucked_string("A3", duration_sec=0.8, sample_rate=sr, instrument=inst)
        assert pluck.shape == (int(round(0.8 * sr)), 2)
        peak = float(np.max(np.abs(pluck)))
        assert 0.15 < peak < 0.90
        # Physical string naturally decays: tail energy strictly lower than attack half
        first_rms = float(np.sqrt(np.mean(pluck[: sr // 4] ** 2)))
        tail_rms = float(np.sqrt(np.mean(pluck[-sr // 4 :] ** 2)))
        assert tail_rms < first_rms

    # Verify Karplus-Strong exact concert pitch tuning via FFT peak on A3 = 220 Hz
    a3_pluck = music_primitives.synth_plucked_string(220.0, duration_sec=1.0, sample_rate=sr, instrument="harp")
    mono_a3 = a3_pluck.mean(axis=1)
    freqs = np.fft.rfftfreq(len(mono_a3), d=1.0 / sr)
    mag = np.abs(np.fft.rfft(mono_a3))
    band_mask = (freqs >= 180.0) & (freqs <= 260.0)
    peak_hz = float(freqs[band_mask][int(np.argmax(mag[band_mask]))])
    assert abs(peak_hz - 220.0) <= 3.0

    # 2. Warm Rhodes / felt piano chord with genuine stereo width (L != R)
    rhodes = music_primitives.synth_rhodes_chord("Cmaj7", duration_sec=1.2, sample_rate=sr)
    assert rhodes.shape == (int(round(1.2 * sr)), 2)
    assert 0.15 < float(np.max(np.abs(rhodes))) < 0.90
    assert float(np.max(np.abs(rhodes[:, 0] - rhodes[:, 1]))) > 0.01

    # 3. Warm upright bass & cello pad
    for style in ("cello_pad", "upright_bass"):
        bass = music_primitives.synth_warm_bass_pad("C2", duration_sec=1.0, sample_rate=sr, style=style)
        assert bass.shape == (sr, 2)
        assert 0.15 < float(np.max(np.abs(bass))) < 0.90

    # 4. Soft lo-fi percussion kinds
    for kind in ("brush_shaker", "soft_kick", "rim_tap"):
        perc = music_primitives.synth_soft_percussion(kind=kind, duration_sec=0.15, sample_rate=sr)
        assert perc.shape == (int(round(0.15 * sr)), 2)
        assert 0.05 < float(np.max(np.abs(perc))) < 0.85

    # 5. Warm stereo hall reverb & mastering ceiling <= -1.5 dBFS
    mastered = music_primitives.apply_warm_reverb_and_master(
        rhodes,
        sample_rate=sr,
        reverb_mix=0.28,
        lowpass_hz=6200.0,
        peak_dbfs=-1.5,
        fade_in_sec=0.15,
        fade_out_sec=0.25,
    )
    assert mastered.shape == rhodes.shape
    max_allowed = float(10.0 ** (-1.5 / 20.0)) + 1e-4
    assert float(np.max(np.abs(mastered))) <= max_allowed
    # Fade-in and fade-out start and end smoothly near zero
    assert float(np.max(np.abs(mastered[:10]))) < 1e-2
    assert float(np.max(np.abs(mastered[-10:]))) < 1e-2


def test_mood_presets_and_build_default_documentary_score() -> None:
    expected_moods = {
        "playful_anecdote",
        "curious_explainer",
        "dramatic_tension",
        "warm_uplifting",
        "rhythmic_poem",
    }
    assert set(music_primitives.MOOD_PRESETS.keys()) == expected_moods

    # Alias normalization works cleanly
    assert music_primitives.resolve_mood_preset_name("funny") == "playful_anecdote"
    assert music_primitives.resolve_mood_preset_name("suspense") == "dramatic_tension"
    assert music_primitives.resolve_mood_preset_name("rhyme") == "rhythmic_poem"
    assert music_primitives.resolve_mood_preset_name("unknown_vibe") == "curious_explainer"

    score = music_primitives.build_default_documentary_score(
        chapter_moods=["playful_anecdote", "curious_explainer", "dramatic_tension", "warm_uplifting"],
        duration_sec=24.0,
        title="How Currencies Work",
    )
    assert score["title"] == "How Currencies Work"
    assert score["duration_sec"] == pytest.approx(24.0)
    assert len(score["sections"]) == 4
    assert score["sections"][0]["start_sec"] == 0.0
    assert score["sections"][-1]["end_sec"] == pytest.approx(24.0)
    assert [s["mood"] for s in score["sections"]] == [
        "playful_anecdote",
        "curious_explainer",
        "dramatic_tension",
        "warm_uplifting",
    ]


def test_render_musical_score_deterministic_crossfaded_and_library_saved(tmp_path: Path) -> None:
    score_spec = music_primitives.build_default_documentary_score(
        chapter_moods=["playful_anecdote", "dramatic_tension", "rhythmic_poem", "warm_uplifting"],
        duration_sec=8.0,
        title="Cafe Forex Story",
    )
    out_a = tmp_path / "score_a.wav"
    out_b = tmp_path / "score_b.wav"
    lib_dir = tmp_path / "bgm_library"

    res_a = music_primitives.render_musical_score(
        score_spec=score_spec,
        duration_sec=8.0,
        output_path=str(out_a),
        save_to_library_dir=str(lib_dir),
    )
    res_b = music_primitives.render_musical_score(
        score_spec=score_spec,
        duration_sec=8.0,
        output_path=str(out_b),
        save_to_library_dir=None,
    )

    # Exact returned schema & $0.00 cost
    assert res_a["audio_path"] == str(out_a.resolve())
    assert res_a["sample_rate"] == 44100
    assert res_a["channels"] == 2
    assert res_a["sections_rendered"] == 4
    assert res_a["cost_usd"] == 0.0
    assert abs(res_a["duration_sec"] - 8.0) < 0.02
    assert 0.30 < res_a["max_abs"] <= float(10.0 ** (-1.5 / 20.0)) + 0.01
    assert -26.0 < res_a["rms_db"] < -6.0

    # Deterministic byte-for-byte reproduction
    assert res_b["library_path"] is None
    assert res_b["cost_usd"] == 0.0
    assert out_a.read_bytes() == out_b.read_bytes()

    # Valid stereo 44.1 kHz 16-bit WAV with real harmonic content and stereo width
    stereo, sr, channels = _read_stereo_wav(out_a)
    assert sr == 44100 and channels == 2
    assert stereo.shape == (int(round(8.0 * 44100)), 2)
    assert float(np.max(np.abs(stereo))) < 0.90
    assert float(np.max(np.abs(stereo[:, 0] - stereo[:, 1]))) > 0.01
    assert math.isfinite(float(np.mean(stereo)))

    # Library persistence created reusable track + library.json
    assert res_a["library_path"] is not None
    lib_wav = Path(res_a["library_path"])
    assert lib_wav.is_file() and lib_wav.parent == lib_dir.resolve()
    manifest_path = lib_dir / "library.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["cost_usd"] == 0.0
    assert len(manifest["tracks"]) == 1
    assert manifest["tracks"][0]["filename"] == lib_wav.name


def test_render_musical_score_minimal_custom_spec_shorthand(tmp_path: Path) -> None:
    """Agents can pass a minimal custom score_spec dict with custom chords and melody_notes."""
    out_wav = tmp_path / "custom_short.wav"
    res = music_primitives.render_musical_score(
        score_spec={
            "title": "Custom LoFi",
            "mood": "curious_explainer",
            "bpm": 92,
            "chords": ["Am7", "Fmaj7"],
            "melody_notes": [(0.0, "E5", 1.0, 0.7), (2.0, "C5", 1.0, 0.7)],
        },
        duration_sec=3.0,
        output_path=str(out_wav),
    )
    assert out_wav.is_file()
    assert res["sections_rendered"] == 1
    assert res["cost_usd"] == 0.0
    assert abs(res["duration_sec"] - 3.0) < 0.02
    assert res["max_abs"] < 0.90
