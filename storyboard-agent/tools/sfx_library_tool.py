"""Procedural Studio Sound Effects (SFX) Library & Broadcast Sound-Design Mixer.

Zero-cost ($0.00), deterministic pure-NumPy studio sound effects library stored
persistently under ``assets/sfx_library/``:
- ``marker_scribble.wav`` (4.0s seamless-loopable felt-tip dry-erase marker texture)
- ``whiteboard_wipe_whoosh.wav`` (0.40s airy band-swept transition whoosh)
- ``callout_pop_chime.wav`` (0.22s crisp warm marimba/sine plink for SVG callouts)
- ``chapter_swell_chime.wav`` (0.80s serene major-pentatonic chapter swell)
- ``emphasis_tick.wav`` (0.12s subtle crisp data/coin tick)
- ``ambient_focus_pad.wav`` (30.0s seamless-looping warm documentary ambient pad)

Exposes:
- ``ensure_sfx_library(library_dir=None, force_regenerate=False) -> Dict[str, Any]``
- ``get_sfx_path(name, library_dir=None) -> str``
- ``load_sfx_library_manifest(library_dir=None) -> Dict[str, Any]``
- ``mix_studio_sound_design(...) -> Optional[str]``
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from core.config import resolve_project_path
from core.manifest import atomic_write_json
from core.run_context import get_current_config
from . import utils

logger = logging.getLogger(__name__)

SFX_SAMPLE_RATE = 44100
DEFAULT_SFX_LIBRARY_REL = "assets/sfx_library"

# Studio gain staging defaults (dB relative to full-scale, tuned to sit warmly under voice).
DEFAULT_MARKER_DB = -24.0
DEFAULT_WHOOSH_DB = -22.0
DEFAULT_CALLOUT_POP_DB = -20.0
DEFAULT_CHAPTER_SWELL_DB = -18.0
DEFAULT_EMPHASIS_TICK_DB = -21.0
DEFAULT_AMBIENT_BED_DB = -28.0
DEFAULT_MUSIC_BED_DB = -22.0


# ---------------------------------------------------------------------------
# Pure-NumPy Deterministic Studio DSP Synthesizers (Zero Clipping, $0.00)
# ---------------------------------------------------------------------------


def _write_mono_wav(path: Path, samples: np.ndarray, sample_rate: int = SFX_SAMPLE_RATE) -> None:
    """Write float64 ``[-1, 1]`` mono samples safely to 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -0.94, 0.94)
    pcm = np.clip(np.round(clipped * 32767.0), -32768, 32767).astype("<i2")
    with wave.Wave_write(str(path)) as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(pcm.tobytes())


def _write_stereo_wav(path: Path, samples: np.ndarray, sample_rate: int = SFX_SAMPLE_RATE) -> None:
    """Write float64 ``[-1, 1]`` stereo ``(N, 2)`` samples safely to 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -0.94, 0.94)
    pcm = np.clip(np.round(clipped * 32767.0), -32768, 32767).astype("<i2")
    with wave.Wave_write(str(path)) as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(pcm.tobytes())


def _read_mono_wav_float(path: Union[str, Path]) -> Tuple[np.ndarray, int]:
    """Read a mono 16-bit PCM WAV into float64 ``[-1, 1]``."""
    with wave.Wave_read(str(path)) as wav_file:
        sr = wav_file.getframerate()
        n_frames = wav_file.getnframes()
        n_channels = wav_file.getnchannels()
        raw = wav_file.readframes(n_frames)
    data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32767.0
    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data, sr


def _raised_cosine_bandpass_fft(
    noise: np.ndarray,
    sample_rate: int,
    low_cut: float,
    low_pass: float,
    high_pass: float,
    high_cut: float,
    pink_tilt: bool = False,
) -> np.ndarray:
    """Apply a smooth zero-ringing frequency-domain bandpass filter (circularly periodic)."""
    num_samples = len(noise)
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float64)

    spectrum = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(num_samples, d=1.0 / float(sample_rate))
    mask = np.zeros_like(freqs, dtype=np.float64)

    in_pass = (freqs >= low_pass) & (freqs <= high_pass)
    mask[in_pass] = 1.0

    low_ramp = (freqs >= low_cut) & (freqs < low_pass)
    if np.any(low_ramp):
        phase = (freqs[low_ramp] - low_cut) / max(1e-6, low_pass - low_cut)
        mask[low_ramp] = 0.5 * (1.0 - np.cos(np.pi * phase))

    high_ramp = (freqs > high_pass) & (freqs <= high_cut)
    if np.any(high_ramp):
        phase = (freqs[high_ramp] - high_pass) / max(1e-6, high_cut - high_pass)
        mask[high_ramp] = 0.5 * (1.0 + np.cos(np.pi * phase))

    if pink_tilt:
        mask *= 1.0 / np.sqrt(np.maximum(freqs, 20.0))

    return np.fft.irfft(spectrum * mask, n=num_samples)


def _normalize_peak(signal: np.ndarray, target_peak: float = 0.78) -> np.ndarray:
    peak = float(np.max(np.abs(signal))) if signal.size else 0.0
    if peak <= 1e-9:
        return signal
    return signal * (float(target_peak) / peak)


def _synth_marker_scribble(sample_rate: int = SFX_SAMPLE_RATE, duration_sec: float = 4.0) -> np.ndarray:
    """Synthesize a seamless-loopable 4.0s dry-erase felt-tip marker scribble texture."""
    n = int(round(duration_sec * sample_rate))
    rng = np.random.default_rng(1001)
    noise = rng.standard_normal(n)

    warm_body = _raised_cosine_bandpass_fft(noise, sample_rate, 650.0, 950.0, 1850.0, 2400.0)
    felt_grain = _raised_cosine_bandpass_fft(
        rng.standard_normal(n), sample_rate, 1700.0, 2200.0, 3400.0, 4400.0
    )
    blended = 0.62 * _normalize_peak(warm_body, 1.0) + 0.38 * _normalize_peak(felt_grain, 1.0)

    # Exact integer cycles across duration_sec guarantee seamless periodic wrap.
    times = np.arange(n, dtype=np.float64) / float(sample_rate)
    cadence = (
        0.56
        + 0.24 * np.sin(2.0 * np.pi * (16.0 / duration_sec) * times)
        + 0.14 * np.sin(2.0 * np.pi * (28.0 / duration_sec) * times + 0.8)
        + 0.06 * np.sin(2.0 * np.pi * (44.0 / duration_sec) * times + 1.9)
    )
    cadence = np.clip(cadence, 0.18, 1.0)
    return _normalize_peak(blended * cadence, target_peak=0.78)


def _synth_whiteboard_wipe_whoosh(sample_rate: int = SFX_SAMPLE_RATE, duration_sec: float = 0.40) -> np.ndarray:
    """Synthesize a 0.40s airy band-swept whiteboard transition whoosh."""
    n = int(round(duration_sec * sample_rate))
    times = np.arange(n, dtype=np.float64) / float(sample_rate)
    norm_t = times / max(1e-6, duration_sec)
    rng = np.random.default_rng(1002)

    low_air = _raised_cosine_bandpass_fft(
        rng.standard_normal(n), sample_rate, 180.0, 320.0, 720.0, 1100.0, pink_tilt=True
    )
    mid_sweep = _raised_cosine_bandpass_fft(
        rng.standard_normal(n), sample_rate, 650.0, 950.0, 1900.0, 2600.0, pink_tilt=True
    )
    high_silk = _raised_cosine_bandpass_fft(
        rng.standard_normal(n), sample_rate, 1700.0, 2200.0, 3800.0, 5000.0, pink_tilt=True
    )

    env_low = np.exp(-0.5 * ((norm_t - 0.34) / 0.18) ** 2)
    env_mid = np.exp(-0.5 * ((norm_t - 0.50) / 0.17) ** 2)
    env_high = np.exp(-0.5 * ((norm_t - 0.64) / 0.16) ** 2)

    layered = (
        0.55 * _normalize_peak(low_air, 1.0) * env_low
        + 0.70 * _normalize_peak(mid_sweep, 1.0) * env_mid
        + 0.40 * _normalize_peak(high_silk, 1.0) * env_high
    )
    master_env = np.sin(np.pi * norm_t) ** 1.4
    return _normalize_peak(layered * master_env, target_peak=0.76)


def _synth_callout_pop_chime(sample_rate: int = SFX_SAMPLE_RATE, duration_sec: float = 0.22) -> np.ndarray:
    """Synthesize a 0.22s crisp warm marimba/sine plink for SVG callout reveals."""
    n = int(round(duration_sec * sample_rate))
    times = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Subtle woody upward-settling pitch contour + warm fundamental/fifth/octave.
    phase_fund = 2.0 * np.pi * (1046.50 * times - (18.0 / 85.0) * np.exp(-85.0 * times))
    fund = np.sin(phase_fund) * np.exp(-times / 0.055)
    warm_fifth = 0.32 * np.sin(2.0 * np.pi * 783.99 * times) * np.exp(-times / 0.065)
    overtone = 0.26 * np.sin(2.0 * np.pi * 2093.00 * times) * np.exp(-times / 0.024)
    mallet_tap = 0.14 * np.sin(2.0 * np.pi * 3135.96 * times) * np.exp(-times / 0.009)

    raw = fund + warm_fifth + overtone + mallet_tap

    attack_len = max(1, int(round(0.004 * sample_rate)))
    release_len = max(1, int(round(0.018 * sample_rate)))
    env = np.ones(n, dtype=np.float64)
    env[:attack_len] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, attack_len)))
    env[-release_len:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, release_len)))
    return _normalize_peak(raw * env, target_peak=0.76)


def _synth_chapter_swell_chime(sample_rate: int = SFX_SAMPLE_RATE, duration_sec: float = 0.80) -> np.ndarray:
    """Synthesize a 0.80s serene major-pentatonic harmonic swell for chapter transitions."""
    n = int(round(duration_sec * sample_rate))
    times = np.arange(n, dtype=np.float64) / float(sample_rate)
    signal = np.zeros(n, dtype=np.float64)

    # Warm C-major pentatonic arpeggio notes: (freq_hz, onset_sec, gain, decay_tau)
    notes = (
        (261.63, 0.00, 0.48, 0.36),
        (392.00, 0.045, 0.42, 0.34),
        (523.25, 0.095, 0.38, 0.32),
        (659.25, 0.145, 0.34, 0.28),
        (783.99, 0.195, 0.26, 0.24),
    )
    for freq, onset, gain, tau in notes:
        active = times >= onset
        dt = np.maximum(0.0, times - onset)
        attack = 1.0 - np.exp(-dt / 0.035)
        decay = np.exp(-dt / tau)
        tone = np.sin(2.0 * np.pi * freq * dt) + 0.18 * np.sin(2.0 * np.pi * (2.0 * freq) * dt) * np.exp(-dt / 0.10)
        signal += np.where(active, gain * tone * attack * decay, 0.0)

    tail_len = max(1, int(round(0.10 * sample_rate)))
    fade_out = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, tail_len)))
    signal[-tail_len:] *= fade_out
    return _normalize_peak(signal, target_peak=0.78)


def _synth_emphasis_tick(sample_rate: int = SFX_SAMPLE_RATE, duration_sec: float = 0.12) -> np.ndarray:
    """Synthesize a 0.12s crisp subtle data/coin emphasis tick."""
    n = int(round(duration_sec * sample_rate))
    times = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(1005)

    body = np.sin(2.0 * np.pi * 1760.0 * times) * np.exp(-times / 0.022)
    shimmer = 0.42 * np.sin(2.0 * np.pi * 2637.02 * times) * np.exp(-times / 0.015)
    click = 0.20 * _raised_cosine_bandpass_fft(
        rng.standard_normal(n), sample_rate, 2200.0, 2800.0, 5000.0, 6200.0
    ) * np.exp(-times / 0.004)
    raw = body + shimmer + click

    attack_len = max(1, int(round(0.002 * sample_rate)))
    release_len = max(1, int(round(0.012 * sample_rate)))
    env = np.ones(n, dtype=np.float64)
    env[:attack_len] = np.linspace(0.0, 1.0, attack_len)
    env[-release_len:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, release_len)))
    return _normalize_peak(raw * env, target_peak=0.72)


def _synth_ambient_focus_pad(sample_rate: int = SFX_SAMPLE_RATE, duration_sec: float = 30.0) -> np.ndarray:
    """Synthesize a 30.0s seamless-looping warm documentary ambient pad ($0.00).

    Combines mathematically periodic integer-cycle harmonic fifth drone tones
    with circularly periodic low-passed pink-noise room air so sample ``N-1``
    wraps cleanly into sample ``0`` with zero click or seam.
    """
    n = int(round(duration_sec * sample_rate))
    times = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(1006)

    def _quantize_periodic_hz(freq_hz: float) -> float:
        cycles = max(1, int(round(freq_hz * duration_sec)))
        return float(cycles) / float(duration_sec)

    # Warm open C-G-D-E harmonic bed quantized to exact integer cycles over 30.0s.
    f_root = _quantize_periodic_hz(130.81)
    f_fifth = _quantize_periodic_hz(196.00)
    f_octave = _quantize_periodic_hz(261.63)
    f_ninth = _quantize_periodic_hz(293.66)

    # Slow breathing LFOs (exact 2 and 3 cycles per 30.0s -> seamless loop!).
    lfo_slow = 0.80 + 0.20 * np.sin(2.0 * np.pi * (2.0 / duration_sec) * times)
    lfo_shimmer = 0.72 + 0.28 * np.sin(2.0 * np.pi * (3.0 / duration_sec) * times + 1.1)

    drone = (
        0.52 * np.sin(2.0 * np.pi * f_root * times) * lfo_slow
        + 0.34 * np.sin(2.0 * np.pi * f_fifth * times + 0.4) * lfo_slow
        + 0.16 * np.sin(2.0 * np.pi * f_octave * times + 0.9) * lfo_shimmer
        + 0.10 * np.sin(2.0 * np.pi * f_ninth * times + 1.7) * lfo_shimmer
    )
    drone = _normalize_peak(drone, target_peak=1.0)

    # Circularly periodic low-passed pink-noise room air (85 Hz - 460 Hz).
    room_air = _raised_cosine_bandpass_fft(
        rng.standard_normal(n), sample_rate, 65.0, 110.0, 380.0, 560.0, pink_tilt=True
    )
    room_air = _normalize_peak(room_air, target_peak=1.0)

    combined = 0.70 * drone + 0.30 * room_air
    return _normalize_peak(combined, target_peak=0.72)


_SFX_CATALOG_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "marker_scribble",
        "filename": "marker_scribble.wav",
        "title": "Dry-Erase Marker Scribble",
        "category": "foley",
        "description": "Soft band-passed dry-erase felt-tip marker strokes with natural whiteboard grain.",
        "duration_sec": 4.0,
        "default_volume_db": DEFAULT_MARKER_DB,
        "loopable": True,
        "synthesizer": _synth_marker_scribble,
    },
    {
        "id": "whiteboard_wipe_whoosh",
        "filename": "whiteboard_wipe_whoosh.wav",
        "title": "Whiteboard Wipe Whoosh",
        "category": "transition",
        "description": "0.40s airy band-swept transition whoosh for whiteboard scene/panel wipes.",
        "duration_sec": 0.40,
        "default_volume_db": DEFAULT_WHOOSH_DB,
        "loopable": False,
        "synthesizer": _synth_whiteboard_wipe_whoosh,
    },
    {
        "id": "callout_pop_chime",
        "filename": "callout_pop_chime.wav",
        "title": "Callout Pop Chime",
        "category": "ui_accent",
        "description": "0.22s crisp warm marimba/sine plink for post-video SVG callout reveals.",
        "duration_sec": 0.22,
        "default_volume_db": DEFAULT_CALLOUT_POP_DB,
        "loopable": False,
        "synthesizer": _synth_callout_pop_chime,
    },
    {
        "id": "chapter_swell_chime",
        "filename": "chapter_swell_chime.wav",
        "title": "Chapter Swell Chime",
        "category": "chapter",
        "description": "0.80s serene major-pentatonic harmonic swell for chapter transitions.",
        "duration_sec": 0.80,
        "default_volume_db": DEFAULT_CHAPTER_SWELL_DB,
        "loopable": False,
        "synthesizer": _synth_chapter_swell_chime,
    },
    {
        "id": "emphasis_tick",
        "filename": "emphasis_tick.wav",
        "title": "Data Emphasis Tick",
        "category": "ui_accent",
        "description": "0.12s crisp subtle data/coin tick for charts and numerical highlights.",
        "duration_sec": 0.12,
        "default_volume_db": DEFAULT_EMPHASIS_TICK_DB,
        "loopable": False,
        "synthesizer": _synth_emphasis_tick,
    },
    {
        "id": "ambient_focus_pad",
        "filename": "ambient_focus_pad.wav",
        "title": "Documentary Ambient Focus Pad",
        "category": "ambient_bed",
        "description": "30.0s seamless-looping warm documentary ambient pad (low-passed room air + fifth drone).",
        "duration_sec": 30.0,
        "default_volume_db": DEFAULT_AMBIENT_BED_DB,
        "loopable": True,
        "synthesizer": _synth_ambient_focus_pad,
    },
)

_SFX_BY_NAME: Dict[str, Dict[str, Any]] = {}
for _spec in _SFX_CATALOG_SPECS:
    _SFX_BY_NAME[_spec["id"]] = _spec
    _SFX_BY_NAME[_spec["filename"]] = _spec


# ---------------------------------------------------------------------------
# Library Management Helpers
# ---------------------------------------------------------------------------


def resolve_sfx_library_dir(
    library_dir: Optional[Union[str, Path]] = None,
    config: Optional[Any] = None,
) -> Path:
    """Resolve the persistent ``assets/sfx_library`` directory path."""
    if library_dir is not None:
        return resolve_project_path(library_dir)
    cfg = config if config is not None else get_current_config()
    cfg_rel = getattr(getattr(cfg, "audio", None), "sfx_library_dir", DEFAULT_SFX_LIBRARY_REL)
    return resolve_project_path(cfg_rel or DEFAULT_SFX_LIBRARY_REL)


def ensure_sfx_library(
    library_dir: Optional[Union[str, Path]] = None,
    force_regenerate: bool = False,
) -> Dict[str, Any]:
    """Ensure all 6 procedural studio WAVs and ``library.json`` exist on disk ($0.00).

    Returns the parsed ``library.json`` manifest dictionary.
    """
    target_dir = resolve_sfx_library_dir(library_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = target_dir / "library.json"

    assets_entries: List[Dict[str, Any]] = []
    any_generated = False

    for spec in _SFX_CATALOG_SPECS:
        wav_path = target_dir / spec["filename"]
        if force_regenerate or not wav_path.is_file() or wav_path.stat().st_size == 0:
            synth_fn: Callable[..., np.ndarray] = spec["synthesizer"]
            samples = synth_fn(sample_rate=SFX_SAMPLE_RATE, duration_sec=spec["duration_sec"])
            _write_mono_wav(wav_path, samples, sample_rate=SFX_SAMPLE_RATE)
            any_generated = True

        actual_dur = round(utils.get_audio_duration(wav_path) or float(spec["duration_sec"]), 4)
        assets_entries.append(
            {
                "id": spec["id"],
                "filename": spec["filename"],
                "title": spec["title"],
                "category": spec["category"],
                "description": spec["description"],
                "duration_sec": actual_dur,
                "default_volume_db": float(spec["default_volume_db"]),
                "loopable": bool(spec["loopable"]),
                "sample_rate": SFX_SAMPLE_RATE,
                "size_bytes": wav_path.stat().st_size,
            }
        )

    manifest: Dict[str, Any] = {
        "schema_version": "1.0",
        "library_dir": str(target_dir),
        "sample_rate": SFX_SAMPLE_RATE,
        "channels": 1,
        "bit_depth": 16,
        "cost_usd": 0.0,
        "assets": assets_entries,
    }
    if any_generated or force_regenerate or not manifest_path.is_file():
        atomic_write_json(manifest_path, manifest)

    return manifest


def load_sfx_library_manifest(library_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load ``library.json`` (auto-generating the library first if absent)."""
    target_dir = resolve_sfx_library_dir(library_dir)
    manifest_path = target_dir / "library.json"
    if not manifest_path.is_file():
        return ensure_sfx_library(target_dir)
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("assets"):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return ensure_sfx_library(target_dir, force_regenerate=True)


def get_sfx_path(
    name: str,
    library_dir: Optional[Union[str, Path]] = None,
) -> str:
    """Return the absolute path to a named SFX WAV (auto-generating if missing).

    Accepts either asset ID (e.g. ``"callout_pop_chime"``) or filename
    (e.g. ``"callout_pop_chime.wav"``).
    """
    key = (name or "").strip()
    spec = _SFX_BY_NAME.get(key)
    if spec is None:
        stem = key[:-4] if key.lower().endswith(".wav") else key
        spec = _SFX_BY_NAME.get(stem)
    if spec is None:
        valid_ids = ", ".join(s["id"] for s in _SFX_CATALOG_SPECS)
        raise KeyError(f"Unknown SFX asset '{name}'. Available assets: {valid_ids}")

    target_dir = resolve_sfx_library_dir(library_dir)
    wav_path = target_dir / spec["filename"]
    if not wav_path.is_file() or wav_path.stat().st_size == 0:
        ensure_sfx_library(target_dir)
    return os.path.abspath(str(wav_path))


# ---------------------------------------------------------------------------
# Studio Sound Design Mixing Engine (NumPy Bus + FFmpeg Sidechain Ducking)
# ---------------------------------------------------------------------------


def _db_to_gain(volume_db: float) -> float:
    clamped = min(0.0, max(-60.0, float(volume_db)))
    return float(10.0 ** (clamped / 20.0))


def _overlay_oneshot(
    bus: np.ndarray,
    clip: np.ndarray,
    start_sec: float,
    sample_rate: int,
    gain: float,
) -> None:
    """Add a one-shot SFX clip onto ``bus`` at ``start_sec`` safely without out-of-bounds."""
    total_n = len(bus)
    clip_n = len(clip)
    if total_n == 0 or clip_n == 0 or gain <= 0.0:
        return

    start_i = int(round(float(start_sec) * sample_rate))
    src_start = 0
    if start_i < 0:
        src_start = -start_i
        start_i = 0
    if start_i >= total_n or src_start >= clip_n:
        return

    copy_len = min(total_n - start_i, clip_n - src_start)
    if copy_len > 0:
        bus[start_i : start_i + copy_len] += clip[src_start : src_start + copy_len] * gain


def _overlay_tiled_window(
    bus: np.ndarray,
    loop_clip: np.ndarray,
    start_sec: float,
    end_sec: float,
    sample_rate: int,
    gain: float,
) -> None:
    """Tile a loopable foley texture strictly inside ``[start_sec, end_sec]`` with soft edges."""
    total_n = len(bus)
    clip_n = len(loop_clip)
    if total_n == 0 or clip_n == 0 or end_sec <= start_sec or gain <= 0.0:
        return

    start_i = max(0, min(total_n, int(round(start_sec * sample_rate))))
    end_i = max(0, min(total_n, int(round(end_sec * sample_rate))))
    seg_len = end_i - start_i
    if seg_len <= 0:
        return

    reps = (seg_len + clip_n - 1) // clip_n
    tiled = np.tile(loop_clip, reps)[:seg_len].copy()

    fade_len = min(int(round(0.025 * sample_rate)), seg_len // 2)
    if fade_len > 1:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_len)))
        tiled[:fade_len] *= ramp
        tiled[-fade_len:] *= ramp[::-1]

    bus[start_i:end_i] += tiled * gain


def _build_tiled_ambient_wav(
    ambient_src_wav: str,
    total_duration_sec: float,
    output_wav: Path,
    volume_db: float,
) -> str:
    """Tile seamless-loopable ``ambient_focus_pad.wav`` cleanly to ``total_duration_sec``."""
    pad_samples, sr = _read_mono_wav_float(ambient_src_wav)
    total_n = max(1, int(round(max(0.1, total_duration_sec) * sr)))
    reps = (total_n + len(pad_samples) - 1) // max(1, len(pad_samples))
    tiled = np.tile(pad_samples, reps)[:total_n] * _db_to_gain(volume_db)

    fade_in_n = min(int(round(0.50 * sr)), total_n // 3)
    fade_out_n = min(int(round(1.20 * sr)), total_n // 2)
    if fade_in_n > 1:
        tiled[:fade_in_n] *= 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_in_n)))
    if fade_out_n > 1:
        tiled[-fade_out_n:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fade_out_n)))

    _write_mono_wav(output_wav, tiled, sample_rate=sr)
    return os.path.abspath(str(output_wav))


def _decode_stereo_float_44k(audio_path: Union[str, Path]) -> np.ndarray:
    """Decode any audio file (WAV/MP3/M4A) to stereo 44.1 kHz float64 ``(N, 2)``."""
    src_str = str(audio_path)
    if src_str.lower().endswith(".wav"):
        try:
            with wave.Wave_read(src_str) as wav_file:
                sr = wav_file.getframerate()
                n_ch = wav_file.getnchannels()
                sampwidth = wav_file.getsampwidth()
                n_frames = wav_file.getnframes()
                if sr == SFX_SAMPLE_RATE and sampwidth == 2 and n_frames > 0:
                    raw = wav_file.readframes(n_frames)
                    arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32767.0
                    if n_ch == 1:
                        return np.column_stack((arr, arr))
                    if n_ch >= 2:
                        return arr.reshape(-1, n_ch)[:, :2].copy()
        except (OSError, wave.Error):
            pass

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-i",
        src_str,
        "-vn",
        "-ar",
        str(SFX_SAMPLE_RATE),
        "-ac",
        "2",
        "-f",
        "s16le",
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    arr = np.frombuffer(proc.stdout, dtype="<i2").astype(np.float64) / 32767.0
    if arr.size < 2:
        return np.zeros((1, 2), dtype=np.float64)
    return arr.reshape(-1, 2).copy()


def _build_prepared_music_bed_wav(
    music_src_path: Union[str, Path],
    total_duration_sec: float,
    output_wav: Path,
    volume_db: float,
) -> str:
    """Loop/trim a stereo music bed cleanly to ``total_duration_sec`` with crossfaded seams."""
    stereo = _decode_stereo_float_44k(music_src_path)
    total_n = max(1, int(round(max(0.1, total_duration_sec) * SFX_SAMPLE_RATE)))
    src_n = stereo.shape[0]

    if src_n >= total_n:
        prepared = stereo[:total_n, :].copy()
    else:
        # Smoothly crossfade wrap seams when looping a shorter music track.
        xfade_n = min(int(round(0.40 * SFX_SAMPLE_RATE)), src_n // 4)
        step_n = max(1, src_n - xfade_n)
        prepared = np.zeros((total_n, 2), dtype=np.float64)
        cursor = 0
        loop_idx = 0
        while cursor < total_n:
            seg = stereo.copy()
            if loop_idx > 0 and xfade_n > 1:
                ramp_in = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, xfade_n))
                seg[:xfade_n, 0] *= ramp_in
                seg[:xfade_n, 1] *= ramp_in
            if cursor + src_n < total_n and xfade_n > 1:
                ramp_out = np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, xfade_n))
                seg[-xfade_n:, 0] *= ramp_out
                seg[-xfade_n:, 1] *= ramp_out
            copy_len = min(src_n, total_n - cursor)
            prepared[cursor : cursor + copy_len, :] += seg[:copy_len, :]
            cursor += step_n
            loop_idx += 1

    prepared *= _db_to_gain(volume_db)

    fade_in_n = min(int(round(0.50 * SFX_SAMPLE_RATE)), total_n // 3)
    fade_out_n = min(int(round(1.20 * SFX_SAMPLE_RATE)), total_n // 2)
    if fade_in_n > 1:
        ramp_in = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_in_n)))
        prepared[:fade_in_n, 0] *= ramp_in
        prepared[:fade_in_n, 1] *= ramp_in
    if fade_out_n > 1:
        ramp_out = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fade_out_n)))
        prepared[-fade_out_n:, 0] *= ramp_out
        prepared[-fade_out_n:, 1] *= ramp_out

    _write_stereo_wav(output_wav, prepared, sample_rate=SFX_SAMPLE_RATE)
    return os.path.abspath(str(output_wav))


def mix_studio_sound_design(
    video_path: Union[str, Path],
    draw_windows: Optional[Sequence[Tuple[float, float]]] = None,
    transition_times: Optional[Sequence[float]] = None,
    callout_times: Optional[Sequence[float]] = None,
    chapter_times: Optional[Sequence[float]] = None,
    emphasis_times: Optional[Sequence[float]] = None,
    enable_ambient_bed: Optional[bool] = None,
    enable_marker_foley: Optional[bool] = None,
    enable_whoosh: Optional[bool] = None,
    enable_callout_pop: Optional[bool] = None,
    enable_chapter_swell: Optional[bool] = None,
    output_path: Optional[Union[str, Path]] = None,
    library_dir: Optional[Union[str, Path]] = None,
    config: Optional[Any] = None,
    music_bed_path: Optional[Union[str, Path]] = None,
    music_bed_volume_db: Optional[float] = None,
) -> Optional[str]:
    """Mix complete procedural studio sound design onto ``video_path`` ($0.00 cost).

    Layers:
    - Dry-erase marker scribble (``-24 dB``) strictly gated to ``draw_windows``.
    - Whiteboard wipe whoosh (``-22 dB``) at ``transition_times``.
    - Warm callout pop chime (``-20 dB``) at ``callout_times``.
    - Serene pentatonic chapter swell (``-18 dB``) at ``chapter_times``.
    - Subtle emphasis tick (``-21 dB``) at optional ``emphasis_times``.
    - **RV6 Musical Bed** (``music_bed_path``, default ``-22 dB``): when provided
      and valid on disk, smoothly loops/trims and ducks the stereo musical score
      under voice narration via FFmpeg ``sidechaincompress`` instead of
      ``ambient_focus_pad.wav`` while keeping all procedural SFX active!
    - Otherwise falls back to seamless-looped ``ambient_focus_pad.wav``
      (``-28 dB``) ducked under speech when ``enable_ambient_bed=True``.

    Preserves video losslessly (``-c:v copy``) and original narration loudness at 0 dB.
    """
    vid_str = str(video_path)
    if not os.path.isfile(vid_str):
        logger.error("Studio sound design error: video not found at %s", vid_str)
        return None

    cfg = config if config is not None else get_current_config()
    audio_cfg = getattr(cfg, "audio", None)
    bgm_cfg = getattr(cfg, "bgm", None)

    resolved_music_bed: Optional[str] = None
    if music_bed_path is not None and str(music_bed_path).strip():
        cand = os.path.abspath(str(music_bed_path))
        if os.path.isfile(cand) and os.path.getsize(cand) > 0:
            resolved_music_bed = cand
        else:
            logger.warning("Studio sound design: music_bed_path not found (%s); falling back to ambient bed.", cand)

    eff_ambient = (
        False
        if resolved_music_bed is not None
        else (
            bool(enable_ambient_bed)
            if enable_ambient_bed is not None
            else bool(getattr(audio_cfg, "enable_ambient_bed", True))
        )
    )
    eff_marker = (
        bool(enable_marker_foley)
        if enable_marker_foley is not None
        else bool(getattr(audio_cfg, "enable_marker_foley", True))
    )
    eff_whoosh = (
        bool(enable_whoosh)
        if enable_whoosh is not None
        else bool(getattr(audio_cfg, "enable_transition_whoosh", True))
    )
    eff_callout = (
        bool(enable_callout_pop)
        if enable_callout_pop is not None
        else bool(getattr(audio_cfg, "enable_callout_pop", True))
    )
    eff_chapter = (
        bool(enable_chapter_swell)
        if enable_chapter_swell is not None
        else bool(getattr(audio_cfg, "enable_chapter_swell", True))
    )

    marker_db = float(getattr(audio_cfg, "marker_foley_volume_db", DEFAULT_MARKER_DB))
    ambient_db = float(getattr(audio_cfg, "ambient_bed_volume_db", DEFAULT_AMBIENT_BED_DB))
    eff_music_db = (
        float(music_bed_volume_db)
        if music_bed_volume_db is not None
        else float(getattr(bgm_cfg, "procedural_music_volume_db", DEFAULT_MUSIC_BED_DB))
    )

    valid_draws = [
        (float(w[0]), float(w[1])) for w in (draw_windows or []) if len(w) >= 2 and float(w[1]) > float(w[0])
    ]
    valid_transitions = [max(0.0, float(t)) for t in (transition_times or [])]
    valid_callouts = [max(0.0, float(t)) for t in (callout_times or [])]
    valid_chapters = [max(0.0, float(t)) for t in (chapter_times or [])]
    valid_emphasis = [max(0.0, float(t)) for t in (emphasis_times or [])]

    has_sfx_events = (
        (eff_marker and bool(valid_draws))
        or (eff_whoosh and bool(valid_transitions))
        or (eff_callout and bool(valid_callouts))
        or (eff_chapter and bool(valid_chapters))
        or bool(valid_emphasis)
    )
    has_bed = (resolved_music_bed is not None) or eff_ambient

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_out = os.path.abspath(str(target))
    else:
        resolved_out = utils.unique_artifact_path(prefix="studio_sfx", ext="mp4", use_work_dir=True)

    if not has_sfx_events and not has_bed:
        if os.path.abspath(vid_str) != resolved_out:
            shutil.copy2(vid_str, resolved_out)
        return resolved_out

    video_dur = utils.get_video_duration(vid_str)
    if video_dur <= 0.0:
        logger.error("Studio sound design error: could not determine duration of %s", vid_str)
        return None

    lib_dir = resolve_sfx_library_dir(library_dir, config=cfg)
    ensure_sfx_library(lib_dir)

    out_parent = os.path.dirname(resolved_out)
    same_path = os.path.abspath(vid_str) == resolved_out
    render_path = (
        utils.unique_artifact_path(prefix="studio_sfx_tmp", ext="mp4", output_dir=out_parent)
        if same_path
        else resolved_out
    )

    temp_files: List[str] = []
    try:
        sfx_bus_path: Optional[str] = None
        if has_sfx_events:
            total_n = max(1, int(round(video_dur * SFX_SAMPLE_RATE)))
            bus = np.zeros(total_n, dtype=np.float64)

            if eff_marker and valid_draws:
                marker_clip, _ = _read_mono_wav_float(get_sfx_path("marker_scribble", lib_dir))
                marker_gain = _db_to_gain(marker_db)
                for win_start, win_end in valid_draws:
                    _overlay_tiled_window(bus, marker_clip, win_start, win_end, SFX_SAMPLE_RATE, marker_gain)

            if eff_whoosh and valid_transitions:
                whoosh_clip, _ = _read_mono_wav_float(get_sfx_path("whiteboard_wipe_whoosh", lib_dir))
                whoosh_gain = _db_to_gain(DEFAULT_WHOOSH_DB)
                for ts in valid_transitions:
                    _overlay_oneshot(bus, whoosh_clip, max(0.0, ts - 0.16), SFX_SAMPLE_RATE, whoosh_gain)

            if eff_callout and valid_callouts:
                pop_clip, _ = _read_mono_wav_float(get_sfx_path("callout_pop_chime", lib_dir))
                pop_gain = _db_to_gain(DEFAULT_CALLOUT_POP_DB)
                for ts in valid_callouts:
                    _overlay_oneshot(bus, pop_clip, ts, SFX_SAMPLE_RATE, pop_gain)

            if eff_chapter and valid_chapters:
                swell_clip, _ = _read_mono_wav_float(get_sfx_path("chapter_swell_chime", lib_dir))
                swell_gain = _db_to_gain(DEFAULT_CHAPTER_SWELL_DB)
                for ts in valid_chapters:
                    _overlay_oneshot(bus, swell_clip, ts, SFX_SAMPLE_RATE, swell_gain)

            if valid_emphasis:
                tick_clip, _ = _read_mono_wav_float(get_sfx_path("emphasis_tick", lib_dir))
                tick_gain = _db_to_gain(DEFAULT_EMPHASIS_TICK_DB)
                for ts in valid_emphasis:
                    _overlay_oneshot(bus, tick_clip, ts, SFX_SAMPLE_RATE, tick_gain)

            # Soft-limit bus cleanly so simultaneous SFX events never clip.
            bus = np.where(np.abs(bus) > 0.85, np.sign(bus) * (0.85 + 0.09 * np.tanh((np.abs(bus) - 0.85) / 0.15)), bus)
            sfx_bus_path = utils.unique_artifact_path(prefix="sfx_bus_tmp", ext="wav", output_dir=out_parent)
            _write_mono_wav(Path(sfx_bus_path), bus, sample_rate=SFX_SAMPLE_RATE)
            temp_files.append(sfx_bus_path)

        ambient_path: Optional[str] = None
        if resolved_music_bed is not None:
            ambient_path = utils.unique_artifact_path(prefix="music_bed_tmp", ext="wav", output_dir=out_parent)
            _build_prepared_music_bed_wav(
                music_src_path=resolved_music_bed,
                total_duration_sec=video_dur,
                output_wav=Path(ambient_path),
                volume_db=eff_music_db,
            )
            temp_files.append(ambient_path)
        elif eff_ambient:
            ambient_path = utils.unique_artifact_path(prefix="ambient_bed_tmp", ext="wav", output_dir=out_parent)
            _build_tiled_ambient_wav(
                ambient_src_wav=get_sfx_path("ambient_focus_pad", lib_dir),
                total_duration_sec=video_dur,
                output_wav=Path(ambient_path),
                volume_db=ambient_db,
            )
            temp_files.append(ambient_path)

        has_narration = utils.has_audio_stream(vid_str)
        cmd: List[str] = ["ffmpeg", "-nostdin", "-y", "-i", vid_str]
        sfx_idx: Optional[int] = None
        amb_idx: Optional[int] = None
        next_idx = 1

        if sfx_bus_path is not None:
            cmd.extend(["-i", sfx_bus_path])
            sfx_idx = next_idx
            next_idx += 1
        if ambient_path is not None:
            cmd.extend(["-i", ambient_path])
            amb_idx = next_idx
            next_idx += 1

        filter_parts: List[str] = []
        mix_labels: List[str] = []

        if has_narration:
            if amb_idx is not None:
                filter_parts.append(
                    "[0:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,asplit=2[narr][sc]"
                )
            else:
                filter_parts.append(
                    "[0:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo[narr]"
                )
            mix_labels.append("[narr]")

        if sfx_idx is not None:
            filter_parts.append(
                f"[{sfx_idx}:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo[sfx]"
            )
            mix_labels.append("[sfx]")

        if amb_idx is not None:
            filter_parts.append(
                f"[{amb_idx}:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo[amb_raw]"
            )
            if has_narration:
                filter_parts.append(
                    "[amb_raw][sc]sidechaincompress=threshold=0.025:ratio=4.5:attack=80:release=450[amb]"
                )
                mix_labels.append("[amb]")
            else:
                mix_labels.append("[amb_raw]")

        if len(mix_labels) == 1:
            out_audio_label = mix_labels[0]
        else:
            duration_mode = "first" if has_narration else "longest"
            filter_parts.append(
                f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:"
                f"duration={duration_mode}:dropout_transition=0:normalize=0[aout]"
            )
            out_audio_label = "[aout]"

        cmd.extend(
            [
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                "0:v:0",
                "-map",
                out_audio_label,
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ]
        )
        if not has_narration:
            cmd.append("-shortest")
        cmd.append(render_path)

        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.error("Studio sound design FFmpeg mix failed: %s", getattr(exc, "stderr", str(exc)))
        if same_path and os.path.exists(render_path):
            try:
                os.remove(render_path)
            except OSError:
                pass
        return None
    finally:
        for tmp in temp_files:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass

    if same_path:
        os.replace(render_path, resolved_out)

    if os.path.exists(resolved_out) and os.path.getsize(resolved_out) > 0:
        logger.info(
            "Studio sound design SUCCESS (draws=%d, wipes=%d, pops=%d, swells=%d, music_bed=%s, ambient=%s): %s",
            len(valid_draws) if eff_marker else 0,
            len(valid_transitions) if eff_whoosh else 0,
            len(valid_callouts) if eff_callout else 0,
            len(valid_chapters) if eff_chapter else 0,
            bool(resolved_music_bed),
            eff_ambient,
            resolved_out,
        )
        return resolved_out
    return None


__all__ = [
    "DEFAULT_AMBIENT_BED_DB",
    "DEFAULT_CALLOUT_POP_DB",
    "DEFAULT_CHAPTER_SWELL_DB",
    "DEFAULT_EMPHASIS_TICK_DB",
    "DEFAULT_MARKER_DB",
    "DEFAULT_MUSIC_BED_DB",
    "DEFAULT_SFX_LIBRARY_REL",
    "DEFAULT_WHOOSH_DB",
    "SFX_SAMPLE_RATE",
    "ensure_sfx_library",
    "get_sfx_path",
    "load_sfx_library_manifest",
    "mix_studio_sound_design",
    "resolve_sfx_library_dir",
]
