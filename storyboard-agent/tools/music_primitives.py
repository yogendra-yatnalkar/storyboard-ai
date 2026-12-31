"""Pure-NumPy Organic Studio Music Toolkit ($0.00 cost, zero external audio deps).

Synthesizes warm, genuinely musical acoustic / lo-fi documentary soundtracks
purely in NumPy + Python stdlib (no harsh 8-bit square beeps, zero paid API
calls, 100% deterministic):

Instruments & Mastering Primitives:
1. ``synth_plucked_string`` — Karplus-Strong physical waveguide acoustic guitar,
   harp, and pizzicato strings with warm wooden body resonance and exact tuning.
2. ``synth_rhodes_chord`` — Warm felt piano / Fender Rhodes electric piano
   chords with soft hammer transient, bell overtone, and gentle stereo chorus.
3. ``synth_warm_bass_pad`` — Filtered warm upright bass / cello harmonic pad
   with natural delayed vibrato and mono-safe low end.
4. ``synth_soft_percussion`` — Lo-fi brushed shaker, muted pulse kick, and
   warm woody rim tap percussion.
5. ``apply_warm_reverb_and_master`` — Stereo hall impulse-response reverb,
   warm vocal-friendly low-pass rolloff, soft-knee limiter (peak <= -1.5 dBFS,
   zero clipping), and smooth fade-in / fade-out.

High-Level Composition & Rendering API:
- ``MOOD_PRESETS``: ``playful_anecdote``, ``curious_explainer``,
  ``dramatic_tension``, ``warm_uplifting``, ``rhythmic_poem``.
- ``build_default_documentary_score(chapter_moods, duration_sec, title="documentary")``
- ``render_musical_score(score_spec, duration_sec, output_path, save_to_library_dir=None)``
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from core.config import resolve_project_path
from core.manifest import atomic_write_json

logger = logging.getLogger(__name__)

MUSIC_SAMPLE_RATE = 44100
DEFAULT_BGM_LIBRARY_REL = "assets/bgm_library"

# ---------------------------------------------------------------------------
# Music Theory Helpers (Note Names, Chords, Frequencies)
# ---------------------------------------------------------------------------

_NOTE_SEMITONES: Dict[str, int] = {
    "C": 0,
    "C#": 1,
    "DB": 1,
    "D": 2,
    "D#": 3,
    "EB": 3,
    "E": 4,
    "FB": 4,
    "E#": 5,
    "F": 5,
    "F#": 6,
    "GB": 6,
    "G": 7,
    "G#": 8,
    "AB": 8,
    "A": 9,
    "A#": 10,
    "BB": 10,
    "B": 11,
    "CB": 11,
}

_CHORD_INTERVALS: Dict[str, Tuple[int, ...]] = {
    "": (0, 4, 7),
    "maj": (0, 4, 7),
    "m": (0, 3, 7),
    "min": (0, 3, 7),
    "maj7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "min7": (0, 3, 7, 10),
    "7": (0, 4, 7, 10),
    "6": (0, 4, 7, 9),
    "m6": (0, 3, 7, 9),
    "add9": (0, 4, 7, 14),
    "madd9": (0, 3, 7, 14),
    "maj9": (0, 4, 7, 11, 14),
    "m9": (0, 3, 7, 10, 14),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "7sus4": (0, 5, 7, 10),
    "dim": (0, 3, 6),
    "dim7": (0, 3, 6, 9),
}

_NOTE_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d)$")
_CHORD_RE = re.compile(r"^([A-Ga-g])([#b]?)(.*)$")


def midi_to_freq(midi_note: float) -> float:
    """Convert a MIDI note number (e.g. 69 -> A4 = 440.0 Hz) to frequency in Hz."""
    return float(440.0 * (2.0 ** ((float(midi_note) - 69.0) / 12.0)))


def note_to_midi(note: Union[str, int, float]) -> float:
    """Convert a note name (e.g. ``'C4'``, ``'Eb3'``, ``'F#5'``) or MIDI number to MIDI float."""
    if isinstance(note, (int, float)):
        return float(note)
    cleaned = str(note).strip()
    match = _NOTE_RE.match(cleaned)
    if not match:
        raise ValueError(f"Unrecognized note name: {note!r}")
    letter, accidental, octave_str = match.groups()
    key = (letter + accidental).upper()
    semitone = _NOTE_SEMITONES[key]
    octave = int(octave_str)
    return float((octave + 1) * 12 + semitone)


def note_to_freq(note: Union[str, int, float]) -> float:
    """Convert a note name (``'C4'``) or raw frequency (>20 Hz) / MIDI note to Hz."""
    if isinstance(note, (int, float)):
        val = float(note)
        return val if val > 20.0 else midi_to_freq(val)
    cleaned = str(note).strip()
    try:
        numeric = float(cleaned)
        return numeric if numeric > 20.0 else midi_to_freq(numeric)
    except ValueError:
        return midi_to_freq(note_to_midi(cleaned))


def chord_to_freqs(
    chord: Union[str, Sequence[Union[str, int, float]]],
    base_octave: int = 3,
) -> List[float]:
    """Resolve a chord symbol (e.g. ``'Cmaj7'``, ``'Dm9'``) or explicit note list to Hz."""
    if not isinstance(chord, str):
        return [note_to_freq(item) for item in chord]

    cleaned = chord.strip()
    if not cleaned:
        return [midi_to_freq(60), midi_to_freq(64), midi_to_freq(67)]

    match = _CHORD_RE.match(cleaned)
    if not match:
        return [midi_to_freq(60), midi_to_freq(64), midi_to_freq(67)]

    letter, accidental, quality_raw = match.groups()
    root_key = (letter + accidental).upper()
    root_semi = _NOTE_SEMITONES.get(root_key, 0)
    quality = quality_raw.strip().lower()
    intervals = _CHORD_INTERVALS.get(quality, _CHORD_INTERVALS[""])

    root_midi = (base_octave + 1) * 12 + root_semi
    # Keep chord voicings centered warmly between C3 (48) and E5 (76).
    if root_midi > 60:
        root_midi -= 12
    return [midi_to_freq(root_midi + iv) for iv in intervals]


def _chord_root_freq(
    chord: Union[str, Sequence[Union[str, int, float]]],
    bass_octave: int = 2,
) -> float:
    """Return a warm bass root frequency (around 65–135 Hz) for ``chord``."""
    freqs = chord_to_freqs(chord, base_octave=bass_octave)
    if not freqs:
        return 65.41
    root = freqs[0]
    while root > 138.0:
        root *= 0.5
    while root < 55.0:
        root *= 2.0
    return root


# ---------------------------------------------------------------------------
# Internal DSP Helpers
# ---------------------------------------------------------------------------


def _ensure_stereo(signal: np.ndarray) -> np.ndarray:
    """Normalize a 1D mono or 2D stereo array to float64 shape ``(N, 2)``."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim == 1:
        return np.column_stack((arr, arr))
    if arr.ndim == 2 and arr.shape[1] == 1:
        return np.column_stack((arr[:, 0], arr[:, 0]))
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr[:, :2].copy()
    raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")


def _pan_mono_to_stereo(mono: np.ndarray, pan: float = 0.0) -> np.ndarray:
    """Equal-power stereo pan of a mono signal (``pan`` in ``[-1.0, 1.0]``)."""
    clamped = max(-1.0, min(1.0, float(pan)))
    angle = (clamped + 1.0) * (math.pi * 0.25)
    left = mono * math.cos(angle)
    right = mono * math.sin(angle)
    return np.column_stack((left, right))


def _fft_lowpass_1d(signal: np.ndarray, sample_rate: int, cutoff_hz: float, rolloff_hz: float = 1200.0) -> np.ndarray:
    """Zero-phase smooth cosine low-pass filter on a 1D array."""
    n = len(signal)
    if n <= 1:
        return signal.copy()
    spec = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
    start_f = max(40.0, float(cutoff_hz) - float(rolloff_hz) * 0.5)
    end_f = max(start_f + 40.0, float(cutoff_hz) + float(rolloff_hz) * 0.5)

    mask = np.ones_like(freqs, dtype=np.float64)
    mask[freqs >= end_f] = 0.0
    trans = (freqs > start_f) & (freqs < end_f)
    if np.any(trans):
        phase = (freqs[trans] - start_f) / (end_f - start_f)
        mask[trans] = 0.5 * (1.0 + np.cos(np.pi * phase))
    return np.fft.irfft(spec * mask, n=n)


def _fft_bandpass_1d(
    signal: np.ndarray,
    sample_rate: int,
    low_cut: float,
    low_pass: float,
    high_pass: float,
    high_cut: float,
) -> np.ndarray:
    """Smooth raised-cosine frequency-domain bandpass filter."""
    n = len(signal)
    if n <= 1:
        return signal.copy()
    spec = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
    mask = np.zeros_like(freqs, dtype=np.float64)
    mask[(freqs >= low_pass) & (freqs <= high_pass)] = 1.0

    low_ramp = (freqs >= low_cut) & (freqs < low_pass)
    if np.any(low_ramp):
        phase = (freqs[low_ramp] - low_cut) / max(1e-6, low_pass - low_cut)
        mask[low_ramp] = 0.5 * (1.0 - np.cos(np.pi * phase))

    high_ramp = (freqs > high_pass) & (freqs <= high_cut)
    if np.any(high_ramp):
        phase = (freqs[high_ramp] - high_pass) / max(1e-6, high_cut - high_pass)
        mask[high_ramp] = 0.5 * (1.0 + np.cos(np.pi * phase))

    return np.fft.irfft(spec * mask, n=n)


def _add_stereo_at(bus: np.ndarray, clip: np.ndarray, start_sample: int, gain: float = 1.0) -> None:
    """Mix a stereo ``(M, 2)`` clip into ``bus`` ``(N, 2)`` at ``start_sample`` safely."""
    total_n = bus.shape[0]
    clip_n = clip.shape[0]
    if total_n <= 0 or clip_n <= 0 or gain == 0.0:
        return
    src_start = 0
    dst_start = int(start_sample)
    if dst_start < 0:
        src_start = -dst_start
        dst_start = 0
    if dst_start >= total_n or src_start >= clip_n:
        return
    copy_len = min(total_n - dst_start, clip_n - src_start)
    if copy_len > 0:
        bus[dst_start : dst_start + copy_len, :] += clip[src_start : src_start + copy_len, :] * float(gain)


def _stable_seed(key: str, base_seed: int = 2026) -> int:
    digest = hashlib.sha256(f"{base_seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


# ---------------------------------------------------------------------------
# 1. Karplus-Strong Plucked Acoustic Guitar / Harp / Pizzicato String
# ---------------------------------------------------------------------------


def synth_plucked_string(
    freq_hz: Union[float, str],
    duration_sec: float,
    sample_rate: int = MUSIC_SAMPLE_RATE,
    velocity: float = 0.78,
    damping: float = 0.9945,
    brightness: float = 0.52,
    instrument: str = "acoustic_guitar",
    pan: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """Synthesize a warm plucked acoustic guitar / harp / pizzicato note via Karplus-Strong.

    Uses exact block-vectorized waveguide propagation with warm wooden excitation,
    fractional pitch resampling for exact concert tuning, and natural body resonance.
    Returns stereo float64 array of shape ``(N, 2)``.
    """
    resolved_hz = max(45.0, min(3500.0, note_to_freq(freq_hz)))
    num_samples = max(1, int(round(max(0.02, float(duration_sec)) * sample_rate)))

    # Tune physical parameters per acoustic instrument flavor.
    inst_key = (instrument or "acoustic_guitar").strip().lower()
    if inst_key == "harp":
        eff_damp = min(0.9982, max(0.988, damping + 0.0022))
        eff_bright = min(0.66, max(0.42, brightness + 0.05))
        body_cut = 4600.0
        decay_tau = max(0.45, duration_sec * 0.85)
    elif inst_key == "pizzicato":
        eff_damp = min(0.992, max(0.975, damping - 0.007))
        eff_bright = min(0.55, max(0.35, brightness - 0.07))
        body_cut = 2800.0
        decay_tau = max(0.18, min(0.42, duration_sec * 0.55))
    else:  # acoustic_guitar (nylon / warm folk guitar)
        eff_damp = min(0.9975, max(0.985, damping))
        eff_bright = min(0.62, max(0.38, brightness))
        body_cut = 3800.0
        decay_tau = max(0.38, duration_sec * 0.72)

    exact_period = float(sample_rate) / resolved_hz
    delay_len = max(8, int(round(exact_period)))
    # Compensate pitch ratio via subtle smooth resampling after waveguide generation.
    pitch_ratio = float(delay_len) / exact_period
    gen_samples = max(delay_len * 2, int(math.ceil(num_samples * pitch_ratio)) + delay_len)

    rng = np.random.default_rng(int(seed))
    # Warm plucked excitation: DC-removed noise smoothed slightly + warm fundamental seed.
    raw_exc = rng.uniform(-1.0, 1.0, delay_len)
    raw_exc -= float(np.mean(raw_exc))
    if delay_len >= 6:
        kernel = np.array([0.15, 0.22, 0.26, 0.22, 0.15], dtype=np.float64)
        raw_exc = np.convolve(np.pad(raw_exc, 2, mode="wrap"), kernel, mode="valid")
    # Pick-position comb adds realistic acoustic guitar overtone warmth.
    pick_offset = max(1, int(round(delay_len * 0.22)))
    exc = raw_exc - 0.35 * np.roll(raw_exc, pick_offset)
    exc += 0.28 * np.sin(2.0 * np.pi * np.arange(delay_len, dtype=np.float64) / float(delay_len))

    # Block-vectorized Karplus-Strong waveguide propagation (exact sample-level equivalence).
    n_blocks = (gen_samples + delay_len - 1) // delay_len
    blocks = np.empty((n_blocks, delay_len), dtype=np.float64)
    blocks[0] = exc
    prev = exc
    prev_last = float(exc[-1])
    w_curr = float(eff_bright)
    w_prev = 1.0 - w_curr
    for block_idx in range(1, n_blocks):
        shifted = np.empty_like(prev)
        shifted[0] = prev_last
        shifted[1:] = prev[:-1]
        nxt = eff_damp * (w_curr * prev + w_prev * shifted)
        blocks[block_idx] = nxt
        prev_last = float(prev[-1])
        prev = nxt

    wave_out = blocks.reshape(-1)[:gen_samples]

    # Exact concert-pitch resampling to target length.
    if abs(pitch_ratio - 1.0) > 1e-4:
        src_pos = np.arange(num_samples, dtype=np.float64) * pitch_ratio
        src_pos = np.clip(src_pos, 0.0, float(gen_samples - 1))
        wave_out = np.interp(src_pos, np.arange(gen_samples, dtype=np.float64), wave_out)
    else:
        wave_out = wave_out[:num_samples]

    # Gentle wooden body low-pass & warm acoustic envelope.
    wave_out = _fft_lowpass_1d(wave_out, sample_rate=sample_rate, cutoff_hz=body_cut, rolloff_hz=1400.0)
    times = np.arange(num_samples, dtype=np.float64) / float(sample_rate)
    attack_s = 0.004 if inst_key != "harp" else 0.007
    env = (1.0 - np.exp(-times / attack_s)) * np.exp(-times / decay_tau)

    release_n = min(num_samples // 3, max(1, int(round(0.045 * sample_rate))))
    if release_n > 1:
        env[-release_n:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, release_n)))

    shaped = wave_out * env
    peak = float(np.max(np.abs(shaped)))
    if peak > 1e-9:
        shaped = shaped * (max(0.05, min(1.0, float(velocity))) * 0.72 / peak)

    return _pan_mono_to_stereo(shaped, pan=pan)


# ---------------------------------------------------------------------------
# 2. Warm Felt Piano / Rhodes Electric Piano Chords
# ---------------------------------------------------------------------------


def synth_rhodes_chord(
    chord: Union[str, Sequence[Union[str, int, float]]],
    duration_sec: float,
    sample_rate: int = MUSIC_SAMPLE_RATE,
    velocity: float = 0.75,
    base_octave: int = 3,
    spread_sec: float = 0.028,
    stereo_width: float = 0.45,
    warmth: float = 0.85,
    seed: int = 101,
) -> np.ndarray:
    """Synthesize a lush warm felt piano / Fender Rhodes chord in stereo ``(N, 2)``.

    Features soft felt-hammer attack, glassy Rhodes tine harmonic decay, gentle
    human note roll (``spread_sec``), and lush stereo chorus / autopan shimmer.
    """
    freqs = chord_to_freqs(chord, base_octave=base_octave)
    if not freqs:
        return np.zeros((max(1, int(round(duration_sec * sample_rate))), 2), dtype=np.float64)

    num_samples = max(1, int(round(max(0.05, float(duration_sec)) * sample_rate)))
    times = np.arange(num_samples, dtype=np.float64) / float(sample_rate)
    stereo = np.zeros((num_samples, 2), dtype=np.float64)
    rng = np.random.default_rng(int(seed))

    n_notes = len(freqs)
    vel_clamped = max(0.05, min(1.0, float(velocity)))
    norm_scale = vel_clamped / math.sqrt(float(n_notes))
    decay_tau = max(0.65, float(duration_sec) * 0.78)

    for idx, base_freq in enumerate(freqs):
        onset = idx * max(0.0, float(spread_sec))
        dt = np.maximum(0.0, times - onset)
        active = (times >= onset).astype(np.float64)

        # Soft felt hammer + smooth sustain decay.
        attack_env = 1.0 - np.exp(-dt / 0.014)
        body_env = np.exp(-dt / decay_tau)
        overtone_env = np.exp(-dt / max(0.18, decay_tau * 0.34))
        tine_env = np.exp(-dt / 0.095)

        # Subtle stereo detune (±0.45 Hz) gives Rhodes warm analog chorus width.
        detune = 0.35 + 0.12 * (idx % 3)
        phase_offset = float(rng.uniform(0.0, 2.0 * math.pi))

        # Subtle FM tine sparkle on initial hammer contact (zero harsh buzz).
        fm_mod = (0.18 * (1.15 - 0.35 * warmth)) * tine_env * np.sin(2.0 * np.pi * (3.0 * base_freq) * dt)

        left_tone = (
            1.00 * np.sin(2.0 * np.pi * (base_freq - detune * 0.5) * dt + phase_offset + fm_mod) * body_env
            + 0.24 * np.sin(2.0 * np.pi * (2.0 * base_freq) * dt + phase_offset) * overtone_env
            + 0.07 * np.sin(2.0 * np.pi * (3.0 * base_freq) * dt) * tine_env
        )
        right_tone = (
            1.00 * np.sin(2.0 * np.pi * (base_freq + detune * 0.5) * dt + phase_offset + 0.25 + fm_mod) * body_env
            + 0.24 * np.sin(2.0 * np.pi * (2.0 * base_freq) * dt + phase_offset + 0.25) * overtone_env
            + 0.07 * np.sin(2.0 * np.pi * (3.0 * base_freq) * dt + 0.15) * tine_env
        )

        # Soft felt mallet thump in first 18ms.
        thump = 0.07 * np.sin(2.0 * np.pi * (base_freq * 0.5) * dt) * np.exp(-dt / 0.014)

        note_env = active * attack_env
        note_pan = 0.0 if n_notes == 1 else ((idx / float(n_notes - 1)) * 2.0 - 1.0) * min(0.7, stereo_width)
        pan_l = math.cos((note_pan + 1.0) * math.pi * 0.25)
        pan_r = math.sin((note_pan + 1.0) * math.pi * 0.25)

        stereo[:, 0] += (left_tone + thump) * note_env * pan_l * norm_scale
        stereo[:, 1] += (right_tone + thump) * note_env * pan_r * norm_scale

    # Gentle warm Rhodes tremolo breathing across stereo field.
    trem_l = 0.92 + 0.08 * np.sin(2.0 * np.pi * 1.15 * times)
    trem_r = 0.92 + 0.08 * np.sin(2.0 * np.pi * 1.15 * times + math.pi * 0.65)
    stereo[:, 0] *= trem_l
    stereo[:, 1] *= trem_r

    # Smooth release tail to prevent any end click.
    rel_n = min(num_samples // 3, max(1, int(round(0.08 * sample_rate))))
    if rel_n > 1:
        fade_out = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, rel_n)))
        stereo[-rel_n:, 0] *= fade_out
        stereo[-rel_n:, 1] *= fade_out

    # Keep harmonic ceiling warm and mellow.
    cutoff = 2400.0 + (1.0 - max(0.0, min(1.0, warmth))) * 2200.0
    stereo[:, 0] = _fft_lowpass_1d(stereo[:, 0], sample_rate=sample_rate, cutoff_hz=cutoff, rolloff_hz=1200.0)
    stereo[:, 1] = _fft_lowpass_1d(stereo[:, 1], sample_rate=sample_rate, cutoff_hz=cutoff, rolloff_hz=1200.0)

    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-9:
        stereo *= vel_clamped * 0.68 / peak
    return stereo


# ---------------------------------------------------------------------------
# 3. Warm Upright Bass / Cello Harmonic Pad
# ---------------------------------------------------------------------------


def synth_warm_bass_pad(
    freq_hz: Union[float, str],
    duration_sec: float,
    sample_rate: int = MUSIC_SAMPLE_RATE,
    velocity: float = 0.72,
    style: str = "cello_pad",
    vibrato_hz: float = 4.2,
    vibrato_depth_cents: float = 9.0,
) -> np.ndarray:
    """Synthesize a warm upright bass or bowed cello pad in stereo ``(N, 2)``.

    Uses band-limited triangle/sine harmonic synthesis (zero harsh buzzing) with
    delayed lyrical vibrato and mono-centered low-end foundation.
    """
    resolved_hz = max(40.0, min(520.0, note_to_freq(freq_hz)))
    num_samples = max(1, int(round(max(0.05, float(duration_sec)) * sample_rate)))
    times = np.arange(num_samples, dtype=np.float64) / float(sample_rate)

    style_key = (style or "cello_pad").strip().lower()
    if style_key == "upright_bass":
        attack_s = 0.018
        decay_tau = max(0.35, min(1.4, float(duration_sec) * 0.72))
        vib_ratio = 0.0
        harmonics = ((1, 1.00), (2, 0.36), (3, 0.10), (4, 0.03))
        cutoff_hz = 750.0
    else:  # cello_pad
        attack_s = min(0.35, float(duration_sec) * 0.25)
        decay_tau = max(1.8, float(duration_sec) * 1.45)
        vib_ratio = (2.0 ** (float(vibrato_depth_cents) / 1200.0)) - 1.0
        harmonics = ((1, 1.00), (2, 0.42), (3, 0.18), (4, 0.07), (5, 0.03))
        cutoff_hz = 1350.0

    # Expressive vibrato swells in gently after 0.22s.
    vib_env = 1.0 - np.exp(-np.maximum(0.0, times - 0.12) / 0.30)
    inst_freq = resolved_hz * (1.0 + vib_ratio * vib_env * np.sin(2.0 * np.pi * float(vibrato_hz) * times))
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / float(sample_rate)

    body = np.zeros(num_samples, dtype=np.float64)
    upper_warmth = np.zeros(num_samples, dtype=np.float64)
    for mult, amp in harmonics:
        partial = amp * np.sin(mult * phase)
        if mult == 1:
            body += partial
        else:
            upper_warmth += partial

    # Add gentle fifth halo on cello pad for warm orchestral width.
    if style_key != "upright_bass":
        upper_warmth += 0.14 * np.sin(1.5 * phase + 0.4)

    env = (1.0 - np.exp(-times / max(0.005, attack_s))) * np.exp(-times / decay_tau)
    rel_n = min(num_samples // 3, max(1, int(round(0.12 * sample_rate))))
    if rel_n > 1:
        env[-rel_n:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, rel_n)))

    # Keep fundamental dead-center mono; widen upper cello harmonics gently.
    stereo_mod = 0.08 * np.sin(2.0 * np.pi * 0.45 * times)
    left = (body + upper_warmth * (1.0 + stereo_mod)) * env
    right = (body + upper_warmth * (1.0 - stereo_mod)) * env

    left = _fft_lowpass_1d(left, sample_rate=sample_rate, cutoff_hz=cutoff_hz, rolloff_hz=500.0)
    right = _fft_lowpass_1d(right, sample_rate=sample_rate, cutoff_hz=cutoff_hz, rolloff_hz=500.0)
    stereo = np.column_stack((left, right))

    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-9:
        stereo *= max(0.05, min(1.0, float(velocity))) * 0.65 / peak
    return stereo


# ---------------------------------------------------------------------------
# 4. Soft Lo-Fi Brushed Shaker & Muted Pulse Percussion
# ---------------------------------------------------------------------------


def synth_soft_percussion(
    kind: str = "brush_shaker",
    duration_sec: float = 0.14,
    sample_rate: int = MUSIC_SAMPLE_RATE,
    velocity: float = 0.65,
    pan: float = 0.0,
    seed: int = 303,
) -> np.ndarray:
    """Synthesize warm lo-fi brushed percussion in stereo ``(N, 2)``.

    Supported ``kind`` values:
    - ``"brush_shaker"``: silky band-passed acoustic shaker brush
    - ``"soft_kick"`` / ``"muted_pulse"``: warm rounded lo-fi heartbeat kick
    - ``"rim_tap"``: organic acoustic wooden stick/rim click
    """
    perc_key = (kind or "brush_shaker").strip().lower()
    num_samples = max(1, int(round(max(0.02, float(duration_sec)) * sample_rate)))
    times = np.arange(num_samples, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(int(seed))

    if perc_key in ("soft_kick", "muted_pulse", "kick"):
        # Smooth pitch-swept warm muted pulse (110 Hz -> 48 Hz).
        freq_curve = 48.0 + 62.0 * np.exp(-times / 0.026)
        phase = 2.0 * np.pi * np.cumsum(freq_curve) / float(sample_rate)
        env = (1.0 - np.exp(-times / 0.004)) * np.exp(-times / 0.075)
        raw = np.sin(phase) * env
        mallet = 0.16 * _fft_bandpass_1d(rng.standard_normal(num_samples), sample_rate, 90.0, 140.0, 320.0, 500.0)
        mono = _fft_lowpass_1d(raw + mallet * np.exp(-times / 0.012), sample_rate, cutoff_hz=260.0, rolloff_hz=140.0)
    elif perc_key in ("rim_tap", "wood_tap", "rim"):
        wood_body = (
            np.sin(2.0 * np.pi * 680.0 * times) * np.exp(-times / 0.018)
            + 0.45 * np.sin(2.0 * np.pi * 1420.0 * times) * np.exp(-times / 0.010)
        )
        click_noise = _fft_bandpass_1d(
            rng.standard_normal(num_samples), sample_rate, 900.0, 1400.0, 3200.0, 4200.0
        ) * np.exp(-times / 0.006)
        mono = wood_body + 0.35 * click_noise
    else:  # brush_shaker (default)
        noise = rng.standard_normal(num_samples)
        silk = _fft_bandpass_1d(noise, sample_rate, 2200.0, 3200.0, 6200.0, 7800.0)
        norm_t = times / max(1e-6, float(duration_sec))
        brush_env = np.sin(np.pi * np.clip(norm_t, 0.0, 1.0)) ** 1.6 * np.exp(-times / max(0.03, duration_sec * 0.6))
        mono = silk * brush_env

    rel_n = min(num_samples // 3, max(1, int(round(0.008 * sample_rate))))
    if rel_n > 1:
        mono[-rel_n:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, rel_n)))

    peak = float(np.max(np.abs(mono)))
    if peak > 1e-9:
        mono = mono * (max(0.05, min(1.0, float(velocity))) * 0.58 / peak)
    return _pan_mono_to_stereo(mono, pan=pan)


# ---------------------------------------------------------------------------
# 5. Stereo Warm Hall Reverb & Soft Low-Pass Mastering
# ---------------------------------------------------------------------------


def _build_warm_hall_ir(
    sample_rate: int = MUSIC_SAMPLE_RATE,
    rt60_sec: float = 1.15,
    seed: int = 909,
) -> np.ndarray:
    """Create a smooth, non-metallic stereo warm acoustic hall impulse response ``(M, 2)``."""
    ir_len = max(128, int(round(rt60_sec * sample_rate)))
    times = np.arange(ir_len, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(int(seed))

    decay_tau = max(0.15, rt60_sec / 6.9)
    # Build two decorrelated diffuse velvet tails (fast high decay, lush low-mid tail).
    hall_ir = np.zeros((ir_len, 2), dtype=np.float64)
    for chan in range(2):
        raw_tail = rng.standard_normal(ir_len)
        warm_tail = _fft_bandpass_1d(raw_tail, sample_rate, 90.0, 180.0, 2600.0, 4200.0) * np.exp(-times / decay_tau)
        air_tail = _fft_bandpass_1d(
            rng.standard_normal(ir_len), sample_rate, 1600.0, 2200.0, 4200.0, 5600.0
        ) * np.exp(-times / (decay_tau * 0.48))
        channel_ir = 0.80 * warm_tail + 0.20 * air_tail
        # Smooth early pre-delay ramp (14ms).
        predelay_n = min(ir_len // 4, int(round(0.014 * sample_rate)))
        if predelay_n > 1:
            channel_ir[:predelay_n] *= np.linspace(0.0, 1.0, predelay_n) ** 2
        # Add tasteful wooden early reflections.
        taps = ((0.019, 0.28), (0.031, 0.22), (0.047, 0.17), (0.068, 0.12)) if chan == 0 else (
            (0.023, 0.27),
            (0.037, 0.21),
            (0.053, 0.16),
            (0.074, 0.11),
        )
        for delay_s, amp in taps:
            tap_i = int(round(delay_s * sample_rate))
            if 0 <= tap_i < ir_len:
                channel_ir[tap_i] += amp
        hall_ir[:, chan] = channel_ir

    # Normalize IR energy so wet mix stays level-matched to dry input.
    energy = float(np.sqrt(np.mean(np.sum(hall_ir**2, axis=0))))
    if energy > 1e-9:
        hall_ir /= energy
    return hall_ir


def apply_warm_reverb_and_master(
    audio: np.ndarray,
    sample_rate: int = MUSIC_SAMPLE_RATE,
    reverb_mix: float = 0.26,
    lowpass_hz: float = 6400.0,
    peak_dbfs: float = -1.5,
    fade_in_sec: float = 0.8,
    fade_out_sec: float = 1.5,
    seed: int = 909,
) -> np.ndarray:
    """Apply stereo warm hall reverb, vocal-safe low-pass warmth, and <= -1.5 dBFS mastering.

    Guarantees:
    - Stereo float64 output ``(N, 2)`` matching input length.
    - Smooth sub-bass cleanup (32 Hz HPF) + warm upper rolloff (``lowpass_hz``).
    - Soft-knee saturation + peak ceiling ``<= min(-1.5, peak_dbfs) dBFS`` (zero clipping).
    - Smooth raised-cosine fade-in & fade-out.
    """
    dry = _ensure_stereo(audio)
    num_samples = dry.shape[0]
    if num_samples == 0:
        return dry

    wet_mix = max(0.0, min(0.75, float(reverb_mix)))
    if wet_mix > 1e-4 and num_samples >= 64:
        rt60_val = min(1.20, max(0.35, num_samples / sample_rate))
        hall_ir = _build_warm_hall_ir(sample_rate=sample_rate, rt60_sec=rt60_val, seed=seed)
        conv_len = 1 << int(math.ceil(math.log2(num_samples + hall_ir.shape[0] - 1)))
        wet = np.zeros_like(dry)
        for chan in range(2):
            sig_fft = np.fft.rfft(dry[:, chan], n=conv_len)
            ir_fft = np.fft.rfft(hall_ir[:, chan], n=conv_len)
            wet[:, chan] = np.fft.irfft(sig_fft * ir_fft, n=conv_len)[:num_samples]
        blended = (1.0 - wet_mix * 0.45) * dry + wet_mix * wet
    else:
        blended = dry.copy()

    # Sub-rumble cleanup (>32 Hz) + warm analog low-pass mastering shelf.
    eff_lpf = max(1800.0, min(16000.0, float(lowpass_hz)))
    for chan in range(2):
        blended[:, chan] = _fft_bandpass_1d(
            blended[:, chan],
            sample_rate=sample_rate,
            low_cut=24.0,
            low_pass=42.0,
            high_pass=eff_lpf * 0.80,
            high_cut=eff_lpf * 1.18,
        )

    # Gentle soft-knee warm mastering limiter before ceiling scaling.
    peak_raw = float(np.max(np.abs(blended)))
    if peak_raw > 1e-9:
        normalized = blended / peak_raw
        softened = np.tanh(normalized * 1.18) / math.tanh(1.18)
        target_dbfs = min(-1.5, float(peak_dbfs))
        target_peak = float(10.0 ** (target_dbfs / 20.0))
        mastered = softened * target_peak
    else:
        mastered = blended

    # Smooth raised-cosine fade-in and fade-out.
    fade_in_n = min(num_samples // 3, max(0, int(round(max(0.0, float(fade_in_sec)) * sample_rate))))
    fade_out_n = min(num_samples // 2, max(0, int(round(max(0.0, float(fade_out_sec)) * sample_rate))))
    if fade_in_n > 1:
        ramp_in = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_in_n)))
        mastered[:fade_in_n, 0] *= ramp_in
        mastered[:fade_in_n, 1] *= ramp_in
    if fade_out_n > 1:
        ramp_out = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fade_out_n)))
        mastered[-fade_out_n:, 0] *= ramp_out
        mastered[-fade_out_n:, 1] *= ramp_out

    return np.clip(mastered, -0.94, 0.94)


# ---------------------------------------------------------------------------
# Mood Presets & High-Level Documentary Score Builder
# ---------------------------------------------------------------------------

MOOD_PRESETS: Dict[str, Dict[str, Any]] = {
    "playful_anecdote": {
        "description": "Warm upbeat acoustic cafe guitar & Rhodes groove for humorous, relatable stories.",
        "bpm": 104.0,
        "key": "G major",
        "chords": ["Gmaj7", "Em7", "Cmaj7", "D6"],
        "melody_scale": ["G4", "A4", "B4", "D5", "E5", "G5"],
        "melody_pattern": [(0.0, 2, 0.75), (1.0, 3, 0.75), (1.5, 4, 0.5), (2.5, 3, 0.75), (3.0, 2, 0.75)],
        "plucked_instrument": "acoustic_guitar",
        "bass_style": "upright_bass",
        "instruments": {
            "plucked_string": True,
            "rhodes": True,
            "bass_pad": True,
            "percussion": True,
        },
        "percussion_style": "cafe_groove",
        "energy": 0.74,
        "reverb_mix": 0.24,
        "lowpass_hz": 6800.0,
    },
    "curious_explainer": {
        "description": "Clean modern documentary lo-fi felt piano, plucked harp, and soft pulse.",
        "bpm": 96.0,
        "key": "C major",
        "chords": ["Cmaj7", "Am7", "Fmaj7", "G6"],
        "melody_scale": ["C4", "D4", "E4", "G4", "A4", "C5", "D5"],
        "melody_pattern": [(0.0, 2, 1.0), (1.5, 3, 0.75), (2.0, 4, 1.0), (3.25, 3, 0.75)],
        "plucked_instrument": "acoustic_guitar",
        "bass_style": "cello_pad",
        "instruments": {
            "plucked_string": True,
            "rhodes": True,
            "bass_pad": True,
            "percussion": True,
        },
        "percussion_style": "soft_pulse",
        "energy": 0.64,
        "reverb_mix": 0.28,
        "lowpass_hz": 6200.0,
    },
    "dramatic_tension": {
        "description": "Thoughtful minor-key cello pad, resonant sparse plucks, and muted heartbeat pulse.",
        "bpm": 86.0,
        "key": "D minor",
        "chords": ["Dm9", "Bbmaj7", "Gm7", "A7sus4"],
        "melody_scale": ["D4", "E4", "F4", "A4", "Bb4", "C5"],
        "melody_pattern": [(0.0, 0, 1.5), (2.0, 3, 1.0), (3.0, 2, 1.0)],
        "plucked_instrument": "harp",
        "bass_style": "cello_pad",
        "instruments": {
            "plucked_string": True,
            "rhodes": True,
            "bass_pad": True,
            "percussion": True,
        },
        "percussion_style": "heartbeat",
        "energy": 0.56,
        "reverb_mix": 0.34,
        "lowpass_hz": 5400.0,
    },
    "warm_uplifting": {
        "description": "Inspiring lush stereo Rhodes, soaring plucked arpeggio, and warm cello swell.",
        "bpm": 98.0,
        "key": "F major",
        "chords": ["Fmaj7", "Cmaj7", "Dm7", "Bbmaj7"],
        "melody_scale": ["F4", "G4", "A4", "C5", "D5", "F5"],
        "melody_pattern": [(0.0, 2, 1.0), (1.0, 3, 0.75), (2.0, 4, 1.0), (3.0, 5, 1.0)],
        "plucked_instrument": "harp",
        "bass_style": "cello_pad",
        "instruments": {
            "plucked_string": True,
            "rhodes": True,
            "bass_pad": True,
            "percussion": True,
        },
        "percussion_style": "airy_brush",
        "energy": 0.78,
        "reverb_mix": 0.30,
        "lowpass_hz": 6800.0,
    },
    "rhythmic_poem": {
        "description": "Lyrical playful storytelling rhythm with pizzicato/harp motif and light rim/brush pocket.",
        "bpm": 108.0,
        "key": "Eb major",
        "chords": ["Ebmaj7", "Cm7", "Abmaj7", "Bb6"],
        "melody_scale": ["Eb4", "F4", "G4", "Bb4", "C5", "Eb5"],
        "melody_pattern": [(0.0, 2, 0.65), (0.75, 3, 0.5), (1.5, 4, 0.75), (2.5, 3, 0.65), (3.25, 2, 0.75)],
        "plucked_instrument": "pizzicato",
        "bass_style": "upright_bass",
        "instruments": {
            "plucked_string": True,
            "rhodes": True,
            "bass_pad": True,
            "percussion": True,
        },
        "percussion_style": "poetic_groove",
        "energy": 0.72,
        "reverb_mix": 0.25,
        "lowpass_hz": 6500.0,
    },
}

_MOOD_ALIASES: Dict[str, str] = {
    "playful": "playful_anecdote",
    "anecdote": "playful_anecdote",
    "humorous": "playful_anecdote",
    "comedy": "playful_anecdote",
    "funny": "playful_anecdote",
    "curious": "curious_explainer",
    "explainer": "curious_explainer",
    "documentary": "curious_explainer",
    "educational": "curious_explainer",
    "calm": "curious_explainer",
    "tension": "dramatic_tension",
    "dramatic": "dramatic_tension",
    "suspense": "dramatic_tension",
    "serious": "dramatic_tension",
    "mystery": "dramatic_tension",
    "uplifting": "warm_uplifting",
    "inspiring": "warm_uplifting",
    "warm": "warm_uplifting",
    "triumph": "warm_uplifting",
    "hopeful": "warm_uplifting",
    "poem": "rhythmic_poem",
    "rhyme": "rhythmic_poem",
    "rhythmic": "rhythmic_poem",
    "whimsical": "rhythmic_poem",
    "lyrical": "rhythmic_poem",
}


def resolve_mood_preset_name(mood: Optional[str]) -> str:
    """Normalize any mood label or alias onto one of the 5 canonical ``MOOD_PRESETS``."""
    raw = (mood or "").strip().lower().replace("-", "_").replace(" ", "_")
    if raw in MOOD_PRESETS:
        return raw
    if raw in _MOOD_ALIASES:
        return _MOOD_ALIASES[raw]
    for token, canonical in _MOOD_ALIASES.items():
        if token in raw:
            return canonical
    return "curious_explainer"


def build_default_documentary_score(
    chapter_moods: Sequence[str],
    duration_sec: float,
    title: str = "documentary",
) -> Dict[str, Any]:
    """Build a chapter-reactive, JSON-serializable musical score spec across ``chapter_moods``.

    Evenly spans ``duration_sec`` across the supplied chapter moods with smooth
    crossfades and distinct harmonic progressions, BPMs, and organic acoustic
    arrangements per section.
    """
    total_dur = max(1.0, float(duration_sec))
    raw_moods = [m for m in (chapter_moods or []) if str(m).strip()]
    resolved_moods = [resolve_mood_preset_name(str(m)) for m in raw_moods] or ["curious_explainer"]

    n_sections = len(resolved_moods)
    sec_len = total_dur / float(n_sections)
    sections: List[Dict[str, Any]] = []

    for idx, mood_name in enumerate(resolved_moods):
        preset = MOOD_PRESETS[mood_name]
        start_s = round(idx * sec_len, 4)
        end_s = round(total_dur if idx == n_sections - 1 else (idx + 1) * sec_len, 4)
        sections.append(
            {
                "name": f"chapter_{idx + 1}_{mood_name}",
                "mood": mood_name,
                "start_sec": start_s,
                "end_sec": end_s,
                "bpm": float(preset["bpm"]),
                "key": preset["key"],
                "chords": list(preset["chords"]),
                "melody_scale": list(preset["melody_scale"]),
                "melody_pattern": [list(item) for item in preset["melody_pattern"]],
                "plucked_instrument": preset["plucked_instrument"],
                "bass_style": preset["bass_style"],
                "instruments": dict(preset["instruments"]),
                "percussion_style": preset["percussion_style"],
                "energy": float(preset["energy"]),
                "seed_offset": idx * 137,
            }
        )

    first_preset = MOOD_PRESETS[resolved_moods[0]]
    return {
        "schema_version": "1.0",
        "title": (title or "documentary").strip() or "documentary",
        "duration_sec": round(total_dur, 4),
        "sample_rate": MUSIC_SAMPLE_RATE,
        "crossfade_sec": min(1.6, max(0.25, sec_len * 0.20)),
        "reverb_mix": float(first_preset["reverb_mix"]),
        "lowpass_hz": float(first_preset["lowpass_hz"]),
        "peak_dbfs": -1.5,
        "fade_in_sec": min(0.85, total_dur * 0.12),
        "fade_out_sec": min(1.60, total_dur * 0.18),
        "seed": 2026,
        "sections": sections,
    }


# ---------------------------------------------------------------------------
# Section Arranger & Stereo Score Renderer
# ---------------------------------------------------------------------------


def _render_section_stereo(
    section: Dict[str, Any],
    duration_sec: float,
    sample_rate: int,
    base_seed: int,
) -> np.ndarray:
    """Render one musical mood section into a warm unmastered stereo buffer ``(N, 2)``."""
    mood_name = resolve_mood_preset_name(section.get("mood"))
    preset = MOOD_PRESETS[mood_name]

    bpm = max(55.0, min(160.0, float(section.get("bpm", preset["bpm"]))))
    chords = list(section.get("chords") or preset["chords"])
    if not chords:
        chords = list(preset["chords"])

    instruments = dict(preset["instruments"])
    if isinstance(section.get("instruments"), dict):
        instruments.update(section["instruments"])

    energy = max(0.20, min(1.0, float(section.get("energy", preset["energy"]))))
    plucked_inst = str(section.get("plucked_instrument", preset["plucked_instrument"]))
    bass_style = str(section.get("bass_style", preset["bass_style"]))
    perc_style = str(section.get("percussion_style", preset["percussion_style"]))
    melody_scale = list(section.get("melody_scale") or preset["melody_scale"])
    melody_pattern = list(section.get("melody_pattern") or preset["melody_pattern"])
    sec_seed = int(base_seed) + int(section.get("seed_offset", 0))

    num_samples = max(1, int(round(max(0.1, float(duration_sec)) * sample_rate)))
    bus = np.zeros((num_samples, 2), dtype=np.float64)

    beat_sec = 60.0 / bpm
    bar_sec = beat_sec * 4.0
    n_bars = max(1, int(math.ceil(duration_sec / bar_sec)))

    for bar_idx in range(n_bars):
        bar_start_sec = bar_idx * bar_sec
        if bar_start_sec >= duration_sec:
            break
        chord_sym = chords[bar_idx % len(chords)]
        chord_freqs = chord_to_freqs(chord_sym, base_octave=3)
        bar_start_samp = int(round(bar_start_sec * sample_rate))

        # 1. Warm Rhodes / felt piano harmonic cushion on beat 1 (and gentle echo on beat 3 for higher energy).
        if instruments.get("rhodes", True):
            rhodes_clip = synth_rhodes_chord(
                chord_sym,
                duration_sec=bar_sec * 1.08,
                sample_rate=sample_rate,
                velocity=0.68 * energy,
                base_octave=3,
                spread_sec=0.026,
                stereo_width=0.45,
                seed=sec_seed + bar_idx * 17 + 1,
            )
            _add_stereo_at(bus, rhodes_clip, bar_start_samp, gain=0.48)

        # 2. Warm upright bass / cello pad grounding the harmony.
        if instruments.get("bass_pad", True):
            root_hz = _chord_root_freq(chord_sym, bass_octave=2)
            if bass_style == "upright_bass":
                fifth_hz = root_hz * 1.5
                bass_hits = (
                    (0.0, root_hz, beat_sec * 1.8),
                    (2.0, fifth_hz, beat_sec * 1.2),
                    (3.0, root_hz, beat_sec * 0.9),
                )
                for beat_off, b_freq, b_dur in bass_hits:
                    onset_i = int(round((bar_start_sec + beat_off * beat_sec) * sample_rate))
                    if onset_i < num_samples:
                        bass_clip = synth_warm_bass_pad(
                            b_freq,
                            duration_sec=b_dur,
                            sample_rate=sample_rate,
                            velocity=0.72 * energy,
                            style="upright_bass",
                        )
                        _add_stereo_at(bus, bass_clip, onset_i, gain=0.42)
            else:
                pad_clip = synth_warm_bass_pad(
                    root_hz,
                    duration_sec=bar_sec * 1.12,
                    sample_rate=sample_rate,
                    velocity=0.68 * energy,
                    style="cello_pad",
                )
                _add_stereo_at(bus, pad_clip, bar_start_samp, gain=0.40)

        # 3. Karplus-Strong plucked acoustic guitar / harp / pizzicato arpeggio + gentle melodic motif.
        if instruments.get("plucked_string", True) and chord_freqs:
            # Gentle fingerpicked chord arpeggio across the bar.
            arp_beats = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
            for step_i, beat_off in enumerate(arp_beats):
                onset_sec = bar_start_sec + beat_off * beat_sec
                if onset_sec >= duration_sec:
                    break
                note_freq = chord_freqs[step_i % len(chord_freqs)]
                if step_i in (3, 7):
                    note_freq *= 2.0  # Gentle upper-octave sparkle
                accent = 0.85 if step_i % 2 == 0 else 0.58
                pluck_clip = synth_plucked_string(
                    freq_hz=note_freq,
                    duration_sec=min(1.6, beat_sec * 2.2),
                    sample_rate=sample_rate,
                    velocity=accent * energy,
                    instrument=plucked_inst,
                    pan=-0.26 if step_i % 2 == 0 else 0.24,
                    seed=sec_seed + bar_idx * 31 + step_i,
                )
                _add_stereo_at(bus, pluck_clip, int(round(onset_sec * sample_rate)), gain=0.30)

            # Warm memorable top melody motif every bar (subtle alternating transposition on even/odd bars).
            if melody_scale and melody_pattern:
                bar_shift = 0 if (bar_idx % 2 == 0) else 1
                for m_idx, item in enumerate(melody_pattern):
                    if len(item) < 2:
                        continue
                    beat_off = float(item[0])
                    scale_idx = int(item[1])
                    dur_beats = float(item[2]) if len(item) >= 3 else 0.75
                    onset_sec = bar_start_sec + beat_off * beat_sec
                    if onset_sec >= duration_sec:
                        break
                    mel_note = melody_scale[(scale_idx + bar_shift) % len(melody_scale)]
                    mel_clip = synth_plucked_string(
                        freq_hz=mel_note,
                        duration_sec=max(0.25, dur_beats * beat_sec * 1.45),
                        sample_rate=sample_rate,
                        velocity=0.76 * energy,
                        instrument="harp" if plucked_inst == "pizzicato" else plucked_inst,
                        pan=0.18 if (m_idx % 2 == 0) else -0.14,
                        seed=sec_seed + bar_idx * 53 + m_idx + 500,
                    )
                    _add_stereo_at(bus, mel_clip, int(round(onset_sec * sample_rate)), gain=0.28)

        # 4. Optional custom melody_notes list: [(beat_offset_in_bar, note, dur_beats, vel), ...]
        custom_notes = section.get("melody_notes")
        if isinstance(custom_notes, list) and custom_notes:
            for c_idx, c_item in enumerate(custom_notes):
                if isinstance(c_item, (list, tuple)) and len(c_item) >= 2:
                    c_beat = float(c_item[0])
                    c_note = c_item[1]
                    c_dur = float(c_item[2]) if len(c_item) >= 3 else 1.0
                    c_vel = float(c_item[3]) if len(c_item) >= 4 else 0.72
                elif isinstance(c_item, dict):
                    c_beat = float(c_item.get("beat", c_idx * 0.5))
                    c_note = c_item.get("note", "C5")
                    c_dur = float(c_item.get("duration_beats", 1.0))
                    c_vel = float(c_item.get("velocity", 0.72))
                else:
                    c_beat = c_idx * 0.5
                    c_note = c_item
                    c_dur = 0.75
                    c_vel = 0.70
                onset_sec = bar_start_sec + (c_beat % 4.0) * beat_sec
                if onset_sec >= duration_sec:
                    break
                custom_clip = synth_plucked_string(
                    freq_hz=c_note,
                    duration_sec=max(0.20, c_dur * beat_sec * 1.3),
                    sample_rate=sample_rate,
                    velocity=c_vel * energy,
                    instrument=plucked_inst,
                    pan=0.10,
                    seed=sec_seed + bar_idx * 71 + c_idx + 900,
                )
                _add_stereo_at(bus, custom_clip, int(round(onset_sec * sample_rate)), gain=0.32)

        # 5. Soft lo-fi brushed shaker & muted pulse percussion.
        if instruments.get("percussion", True):
            _render_bar_percussion(
                bus=bus,
                bar_start_sec=bar_start_sec,
                beat_sec=beat_sec,
                duration_sec=duration_sec,
                sample_rate=sample_rate,
                perc_style=perc_style,
                energy=energy,
                seed=sec_seed + bar_idx * 41,
            )

    return bus


def _render_bar_percussion(
    bus: np.ndarray,
    bar_start_sec: float,
    beat_sec: float,
    duration_sec: float,
    sample_rate: int,
    perc_style: str,
    energy: float,
    seed: int,
) -> None:
    """Layer soft, non-intrusive lo-fi percussion hits across one 4-beat bar."""
    if perc_style == "heartbeat":
        kick_beats = (0.0, 2.5)
        shaker_beats = (1.0, 3.0)
        rim_beats: Tuple[float, ...] = ()
    elif perc_style == "cafe_groove":
        kick_beats = (0.0, 2.0, 2.5)
        shaker_beats = (0.5, 1.0, 1.5, 2.5, 3.0, 3.5)
        rim_beats = (1.0, 3.0)
    elif perc_style == "poetic_groove":
        kick_beats = (0.0, 1.5, 3.0)
        shaker_beats = (0.5, 1.5, 2.5, 3.5)
        rim_beats = (1.0, 2.0, 3.0)
    elif perc_style == "airy_brush":
        kick_beats = (0.0, 2.0)
        shaker_beats = (0.5, 1.5, 2.5, 3.5)
        rim_beats = (3.0,)
    else:  # soft_pulse
        kick_beats = (0.0, 2.0)
        shaker_beats = (0.5, 1.5, 2.5, 3.5)
        rim_beats = (1.0, 3.0)

    for idx, beat_off in enumerate(kick_beats):
        onset_s = bar_start_sec + beat_off * beat_sec
        if onset_s < duration_sec:
            clip = synth_soft_percussion(
                "soft_kick", 0.16, sample_rate, velocity=0.68 * energy, pan=0.0, seed=seed + idx
            )
            _add_stereo_at(bus, clip, int(round(onset_s * sample_rate)), gain=0.34)

    for idx, beat_off in enumerate(shaker_beats):
        onset_s = bar_start_sec + beat_off * beat_sec
        if onset_s < duration_sec:
            vel = (0.55 if idx % 2 == 0 else 0.36) * energy
            pan = 0.22 if idx % 2 == 0 else -0.18
            clip = synth_soft_percussion(
                "brush_shaker", 0.11, sample_rate, velocity=vel, pan=pan, seed=seed + 100 + idx
            )
            _add_stereo_at(bus, clip, int(round(onset_s * sample_rate)), gain=0.16)

    for idx, beat_off in enumerate(rim_beats):
        onset_s = bar_start_sec + beat_off * beat_sec
        if onset_s < duration_sec:
            clip = synth_soft_percussion(
                "rim_tap", 0.08, sample_rate, velocity=0.45 * energy, pan=-0.15, seed=seed + 200 + idx
            )
            _add_stereo_at(bus, clip, int(round(onset_s * sample_rate)), gain=0.14)


def _write_stereo_wav(path: Path, stereo: np.ndarray, sample_rate: int = MUSIC_SAMPLE_RATE) -> None:
    """Write float64 stereo ``(N, 2)`` audio in ``[-1, 1]`` to 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(_ensure_stereo(stereo), -0.94, 0.94)
    pcm = np.clip(np.round(clipped * 32767.0), -32768, 32767).astype("<i2")
    with wave.Wave_write(str(path)) as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(pcm.tobytes())


def _slugify_title(title: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (title or "soundtrack").strip().lower()).strip("_")
    return slug[:48] or "soundtrack"


def _persist_to_music_library(
    rendered_wav: Path,
    library_dir: Union[str, Path],
    title: str,
    moods: List[str],
    duration_sec: float,
    sample_rate: int,
    rms_db: float,
    max_abs: float,
) -> str:
    """Save a copy of the rendered musical score into ``assets/bgm_library`` and update ``library.json``."""
    lib_path = resolve_project_path(library_dir)
    lib_path.mkdir(parents=True, exist_ok=True)

    mood_tag = "_".join(moods[:2]) if moods else "curious_explainer"
    slug = _slugify_title(f"{title}_{mood_tag}_{int(round(duration_sec))}s")
    target_wav = lib_path / f"{slug}.wav"
    if rendered_wav.resolve() != target_wav.resolve():
        shutil.copy2(rendered_wav, target_wav)

    manifest_path = lib_path / "library.json"
    existing_tracks: List[Dict[str, Any]] = []
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("tracks"), list):
                existing_tracks = [
                    t for t in loaded["tracks"] if isinstance(t, dict) and t.get("filename") != target_wav.name
                ]
        except (OSError, json.JSONDecodeError):
            existing_tracks = []

    existing_tracks.append(
        {
            "id": slug,
            "title": title,
            "filename": target_wav.name,
            "moods": moods,
            "duration_sec": round(duration_sec, 4),
            "sample_rate": int(sample_rate),
            "channels": 2,
            "rms_db": round(rms_db, 2),
            "max_abs": round(max_abs, 6),
            "cost_usd": 0.0,
            "size_bytes": target_wav.stat().st_size,
        }
    )
    manifest = {
        "schema_version": "1.0",
        "library_dir": str(lib_path),
        "sample_rate": int(sample_rate),
        "channels": 2,
        "bit_depth": 16,
        "cost_usd": 0.0,
        "tracks": existing_tracks,
    }
    atomic_write_json(manifest_path, manifest)
    return os.path.abspath(str(target_wav))


def render_musical_score(
    score_spec: Dict[str, Any],
    duration_sec: float,
    output_path: Union[str, Path],
    save_to_library_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Render a complete chapter-reactive stereo 44.1 kHz 16-bit WAV soundtrack ($0.00).

    Crossfades smoothly between chapter mood sections in ``score_spec["sections"]``,
    applies stereo warm hall reverb and soft low-pass mastering (peak <= -1.5 dBFS,
    zero clipping), optionally saves a reusable copy into ``save_to_library_dir``,
    and returns structured audio metrics with ``cost_usd: 0.0``.
    """
    spec = dict(score_spec) if isinstance(score_spec, dict) else {}
    total_dur = max(0.5, float(duration_sec if duration_sec and duration_sec > 0 else spec.get("duration_sec", 10.0)))
    sample_rate = int(spec.get("sample_rate", MUSIC_SAMPLE_RATE))
    title = str(spec.get("title", "documentary") or "documentary").strip()
    base_seed = int(spec.get("seed", _stable_seed(title)))

    raw_sections = spec.get("sections")
    if not isinstance(raw_sections, list) or not raw_sections:
        fallback_moods = spec.get("chapter_moods") or ([spec["mood"]] if spec.get("mood") else ["curious_explainer"])
        built = build_default_documentary_score(fallback_moods, duration_sec=total_dur, title=title)
        raw_sections = built["sections"]
        # Preserve explicit top-level overrides (chords, bpm, instruments, energy) on single-section shorthand.
        override_keys = (
            "bpm",
            "chords",
            "instruments",
            "energy",
            "plucked_instrument",
            "bass_style",
            "melody_notes",
        )
        for override_key in override_keys:
            if override_key in spec and len(raw_sections) == 1:
                raw_sections[0][override_key] = spec[override_key]

    n_sections = len(raw_sections)
    total_samples = max(1, int(round(total_dur * sample_rate)))
    timeline = np.zeros((total_samples, 2), dtype=np.float64)

    # Normalize section spans cleanly across [0, total_dur].
    default_span = total_dur / float(n_sections)
    normalized_sections: List[Tuple[Dict[str, Any], float, float]] = []
    for idx, sec in enumerate(raw_sections):
        sec_dict = dict(sec) if isinstance(sec, dict) else {"mood": str(sec)}
        start_s = float(sec_dict.get("start_sec", idx * default_span))
        end_s = float(sec_dict.get("end_sec", total_dur if idx == n_sections - 1 else (idx + 1) * default_span))
        start_s = max(0.0, min(total_dur, start_s))
        end_s = max(start_s + 0.1, min(total_dur, end_s)) if idx < n_sections - 1 else total_dur
        if end_s <= start_s:
            start_s = idx * default_span
            end_s = total_dur if idx == n_sections - 1 else (idx + 1) * default_span
        normalized_sections.append((sec_dict, start_s, end_s))

    # Scale proportionally if explicit section bounds don't reach total_dur.
    spec_end = normalized_sections[-1][2]
    if spec_end > 0.0 and abs(spec_end - total_dur) > 0.25:
        scale_ratio = total_dur / spec_end
        normalized_sections = [
            (s_dict, st * scale_ratio, total_dur if i == n_sections - 1 else en * scale_ratio)
            for i, (s_dict, st, en) in enumerate(normalized_sections)
        ]

    requested_xfade = float(spec.get("crossfade_sec", 1.25))
    moods_rendered: List[str] = []

    for idx, (sec_dict, start_s, end_s) in enumerate(normalized_sections):
        moods_rendered.append(resolve_mood_preset_name(sec_dict.get("mood")))
        span_s = max(0.1, end_s - start_s)
        xfade_in = min(requested_xfade, span_s * 0.35) if idx > 0 else 0.0
        xfade_out = min(requested_xfade, span_s * 0.35) if idx < n_sections - 1 else 0.0

        render_start = max(0.0, start_s - xfade_in * 0.5)
        render_end = min(total_dur, end_s + xfade_out * 0.5)
        render_dur = max(0.1, render_end - render_start)

        sec_audio = _render_section_stereo(
            section=sec_dict,
            duration_sec=render_dur,
            sample_rate=sample_rate,
            base_seed=base_seed + idx * 1009,
        )

        # Equal-power raised-cosine crossfade curves at section boundaries.
        sec_n = sec_audio.shape[0]
        if xfade_in > 0.0:
            fi_n = min(sec_n // 2, max(1, int(round(xfade_in * sample_rate))))
            ramp = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, fi_n))
            sec_audio[:fi_n, 0] *= ramp
            sec_audio[:fi_n, 1] *= ramp
        if xfade_out > 0.0:
            fo_n = min(sec_n // 2, max(1, int(round(xfade_out * sample_rate))))
            ramp = np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, fo_n))
            sec_audio[-fo_n:, 0] *= ramp
            sec_audio[-fo_n:, 1] *= ramp

        _add_stereo_at(timeline, sec_audio, int(round(render_start * sample_rate)), gain=1.0)

    mastered = apply_warm_reverb_and_master(
        timeline,
        sample_rate=sample_rate,
        reverb_mix=float(spec.get("reverb_mix", 0.27)),
        lowpass_hz=float(spec.get("lowpass_hz", 6400.0)),
        peak_dbfs=float(spec.get("peak_dbfs", -1.5)),
        fade_in_sec=float(spec.get("fade_in_sec", min(0.85, total_dur * 0.12))),
        fade_out_sec=float(spec.get("fade_out_sec", min(1.50, total_dur * 0.18))),
        seed=base_seed + 909,
    )

    out_file = Path(output_path)
    _write_stereo_wav(out_file, mastered, sample_rate=sample_rate)

    max_abs = float(np.max(np.abs(mastered))) if mastered.size else 0.0
    rms = float(np.sqrt(np.mean(mastered**2))) if mastered.size else 0.0
    rms_db = float(20.0 * math.log10(max(1e-9, rms)))
    actual_dur = float(mastered.shape[0]) / float(sample_rate)

    library_path: Optional[str] = None
    if save_to_library_dir:
        library_path = _persist_to_music_library(
            rendered_wav=out_file,
            library_dir=save_to_library_dir,
            title=title,
            moods=moods_rendered,
            duration_sec=actual_dur,
            sample_rate=sample_rate,
            rms_db=rms_db,
            max_abs=max_abs,
        )

    logger.info(
        "Rendered procedural music score '%s' (%.2fs, %d sections, peak=%.3f, rms=%.1f dBFS, $0.00): %s",
        title,
        actual_dur,
        n_sections,
        max_abs,
        rms_db,
        out_file,
    )
    return {
        "audio_path": os.path.abspath(str(out_file)),
        "duration_sec": round(actual_dur, 4),
        "sample_rate": sample_rate,
        "channels": 2,
        "max_abs": round(max_abs, 6),
        "rms_db": round(rms_db, 2),
        "sections_rendered": n_sections,
        "library_path": library_path,
        "cost_usd": 0.0,
    }


__all__ = [
    "DEFAULT_BGM_LIBRARY_REL",
    "MOOD_PRESETS",
    "MUSIC_SAMPLE_RATE",
    "apply_warm_reverb_and_master",
    "build_default_documentary_score",
    "chord_to_freqs",
    "midi_to_freq",
    "note_to_freq",
    "note_to_midi",
    "render_musical_score",
    "resolve_mood_preset_name",
    "synth_plucked_string",
    "synth_rhodes_chord",
    "synth_soft_percussion",
    "synth_warm_bass_pad",
]
