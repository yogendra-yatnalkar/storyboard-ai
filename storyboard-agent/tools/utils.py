"""Shared utility helpers for Storyboard AI v2 tools.

Provides:
- Backward-compatible ``client``, ``get_output_dir()``, ``set_output_dir()``,
  ``get_video_duration()``, ``get_audio_duration()``, ``has_audio_stream()``,
  ``ensure_dir()``, and ``save_pcm_to_wav()``.
- Per-run context isolation: ``get_output_dir()`` and ``get_work_dir()``
  delegate to ``core.run_context.get_current_run_context()`` whenever active,
  preventing ``GLOBAL_OUTPUT_DIR`` cross-run concurrency corruption.
- Cached ``get_genai_client(api_version=...)`` supporting ``"v1beta"`` for
  Lyria BGM models alongside default GenAI clients.
- Collision-free ``unique_artifact_path(prefix, ext, output_dir=None)`` using
  8-character UUID hex suffixes.
"""

from __future__ import annotations

import datetime
import logging
import os
import re
import subprocess
import threading
import uuid
import wave
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

from google import genai
from google.genai import types

from core.run_context import get_current_config, get_current_run_context
from config import GEMINI_API_KEY

logger = logging.getLogger(__name__)

# Backward-compatible default GenAI client (no outbound network call on init).
client: Optional[genai.Client] = (
    genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
)

# Thread-safe client cache keyed by (api_key, api_version, timeout_ms).
_CLIENT_CACHE_LOCK = threading.RLock()
_CLIENT_CACHE: Dict[Tuple[str, Optional[str], Optional[int]], genai.Client] = {}

# Legacy global output directory fallback (used ONLY when no RunContext is active).
GLOBAL_OUTPUT_DIR: Optional[str] = None


def ensure_dir(path: Union[str, Path]) -> str:
    """Create ``path`` (including parents) if missing and return its string path."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return str(target)


def set_output_dir(path: Union[str, Path]) -> None:
    """Set the legacy fallback directory used when no ``RunContext`` is active."""
    global GLOBAL_OUTPUT_DIR  # pylint: disable=global-statement
    resolved = str(path) if path else None
    GLOBAL_OUTPUT_DIR = resolved
    if resolved:
        ensure_dir(resolved)


def get_output_dir() -> str:
    """Return the active run's output directory, falling back to legacy global/default."""
    ctx = get_current_run_context()
    if ctx is not None:
        return str(ctx.output_dir)
    return GLOBAL_OUTPUT_DIR or "output"


def get_work_dir() -> str:
    """Return the active run's intermediate ``work/`` directory."""
    ctx = get_current_run_context()
    if ctx is not None:
        return str(ctx.work_dir)
    return os.path.join(get_output_dir(), "work")


def unique_artifact_path(
    prefix: str,
    ext: str,
    output_dir: Optional[Union[str, Path]] = None,
    use_work_dir: bool = False,
) -> str:
    """Return a collision-free absolute file path using an 8-hex-char UUID suffix.

    Example: ``<dir>/tts_scene1_a1b2c3d4.wav``.
    """
    clean_prefix = re.sub(r"[^a-zA-Z0-9_-]+", "_", (prefix or "artifact").strip()).strip("_")
    if not clean_prefix:
        clean_prefix = "artifact"
    clean_ext = (ext or "").lstrip(".").strip()
    target_dir = (
        str(output_dir)
        if output_dir is not None
        else (get_work_dir() if use_work_dir else get_output_dir())
    )
    ensure_dir(target_dir)
    suffix = uuid.uuid4().hex[:8]
    filename = f"{clean_prefix}_{suffix}.{clean_ext}" if clean_ext else f"{clean_prefix}_{suffix}"
    return os.path.abspath(os.path.join(target_dir, filename))


def _resolve_api_key(explicit_api_key: Optional[str] = None) -> Optional[str]:
    if explicit_api_key:
        return explicit_api_key
    ctx = get_current_run_context()
    if ctx is not None and ctx.config.gemini_api_key:
        return ctx.config.gemini_api_key
    cfg = get_current_config()
    if cfg.gemini_api_key:
        return cfg.gemini_api_key
    return os.environ.get("GEMINI_API_KEY") or GEMINI_API_KEY


def get_genai_client(
    api_version: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout_ms: Optional[int] = None,
) -> Optional[genai.Client]:
    """Return a cached ``google.genai.Client`` for the requested ``api_version``.

    - When ``api_version``, ``api_key``, and ``timeout_ms`` are all ``None`` and
      module-level ``utils.client`` is set (including monkeypatched mocks in
      legacy tests), returns ``utils.client`` directly.
    - When ``api_version`` (e.g. ``"v1beta"`` for ``lyria-3.5``/``lyria-4``) is
      requested, constructs and caches a dedicated client configured with
      ``types.HttpOptions(api_version=api_version, ...)``.
    """
    if api_version is None and api_key is None and timeout_ms is None and client is not None:
        return client

    eff_key = _resolve_api_key(api_key)
    if not eff_key:
        return None

    norm_version = api_version.strip() if isinstance(api_version, str) and api_version.strip() else None
    cache_key = (eff_key, norm_version, timeout_ms)
    with _CLIENT_CACHE_LOCK:
        cached = _CLIENT_CACHE.get(cache_key)
        if cached is not None:
            return cached

        http_kwargs: Dict[str, object] = {}
        if norm_version is not None:
            http_kwargs["api_version"] = norm_version
        if timeout_ms is not None:
            http_kwargs["timeout"] = timeout_ms

        if http_kwargs:
            new_client = genai.Client(
                api_key=eff_key,
                http_options=types.HttpOptions(**http_kwargs),
            )
        else:
            new_client = genai.Client(api_key=eff_key)

        _CLIENT_CACHE[cache_key] = new_client
        return new_client


def clear_genai_client_cache() -> None:
    """Clear the cached ``genai.Client`` instances (primarily for test isolation)."""
    with _CLIENT_CACHE_LOCK:
        _CLIENT_CACHE.clear()


def slugify_title(title: str, max_len: int = 40) -> str:
    """Convert a title into a clean, readable filename slug separated with hyphens."""
    if not title:
        return "movie"
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", title.strip().lower()).strip("-")
    return slug[:max_len] or "movie"


def init_dated_output_dir(title: str = "storyboard", base_dir: str = "output") -> str:
    """Create and set a readable, dated output directory."""
    now = datetime.datetime.now()
    timestamp_str = now.strftime("%Y-%m-%d-%H-%M-%S")
    clean_title = slugify_title(title)
    dir_name = f"{timestamp_str}-{clean_title}"
    full_path = os.path.abspath(os.path.join(base_dir, dir_name))
    set_output_dir(full_path)
    return full_path


def _save_to_run_folder(content: str, filename: str, mode: str = "w") -> Optional[str]:
    """Save text content to the active output directory."""
    out_dir = ensure_dir(get_output_dir())
    full_path = os.path.join(out_dir, filename)
    try:
        with open(full_path, mode, encoding="utf-8") as fp:
            fp.write(content)
        return full_path
    except OSError as exc:
        logger.warning("Error saving to %s: %s", filename, exc)
    return None


def save_pcm_to_wav(
    filename: Union[str, Path],
    pcm: bytes,
    channels: int = 1,
    rate: int = 24000,
    sample_width: int = 2,
) -> bool:
    """Save raw PCM audio bytes to a ``.wav`` file."""
    try:
        target = Path(filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        with wave.Wave_write(str(target)) as wav_file:
            wav_file.setnchannels(channels)
            wav_file.setsampwidth(sample_width)
            wav_file.setframerate(rate)
            wav_file.writeframes(pcm)
        return True
    except (OSError, wave.Error) as exc:
        logger.warning("Error saving wave file %s: %s", filename, exc)
        return False


def has_audio_stream(file_path: Union[str, Path]) -> bool:
    """Check whether a media file contains an audio stream via ``ffprobe``."""
    path_str = str(file_path)
    if not path_str or not os.path.exists(path_str):
        return False
    try:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            path_str,
        ]
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        return bool(res.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def get_audio_duration(audio_path: Union[str, Path]) -> float:
    """Return duration of an audio file/stream in seconds, or ``0.0`` if unavailable."""
    path_str = str(audio_path)
    if not path_str or not os.path.exists(path_str):
        return 0.0
    try:
        with wave.Wave_read(path_str) as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate()
            if rate > 0:
                return float(frames) / float(rate)
    except (OSError, wave.Error, EOFError):
        pass

    if not has_audio_stream(path_str):
        return 0.0

    try:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            path_str,
        ]
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        val = res.stdout.strip()
        if val and val != "N/A":
            return float(val)
        return get_video_duration(path_str)
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0.0


def get_video_duration(video_path: Union[str, Path]) -> float:
    """Return media container duration in seconds via ``ffprobe``."""
    path_str = str(video_path)
    if not path_str or not os.path.exists(path_str):
        return 0.0
    try:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            path_str,
        ]
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        val = res.stdout.strip()
        if val and val != "N/A":
            return float(val)
        return 0.0
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        logger.warning("Failed to get duration for %s: %s", path_str, exc)
        return 0.0


__all__ = [
    "GLOBAL_OUTPUT_DIR",
    "clear_genai_client_cache",
    "client",
    "ensure_dir",
    "get_audio_duration",
    "get_genai_client",
    "get_output_dir",
    "get_video_duration",
    "get_work_dir",
    "has_audio_stream",
    "init_dated_output_dir",
    "save_pcm_to_wav",
    "set_output_dir",
    "slugify_title",
    "unique_artifact_path",
]
