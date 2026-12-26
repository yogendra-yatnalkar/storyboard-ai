"""Optional Lyria Background Music (BGM) Generation & Narration Ducking Tool.

Features:
- Supports ``lyria-3.5`` (default, $0.08/track) and ``lyria-4`` ($0.10/req) using
  ``utils.get_genai_client(api_version="v1beta")`` per Phase-0 verification (#9).
- Strictly config-gated by ``cfg.bgm.enabled`` (OFF by default).
- Extracts audio bytes cleanly from ``part.inline_data.data`` OR Interactions API
  audio outputs, saving a collision-free track in ``work/``.
- Records cost via ``RunCostLedger.record_bgm(...)`` strictly AFTER verifying a
  valid audio track was generated and saved (blocked/failed calls incur $0.00).
- Mixes looped BGM under narration using FFmpeg ``-stream_loop -1`` and
  ``sidechaincompress`` narration ducking.
"""

from __future__ import annotations

import base64
import logging
import os
import subprocess
from pathlib import Path
from typing import Any, Optional, Tuple, Union

from core.cost_engine import get_current_ledger
from core.model_registry import get_model_registry
from core.run_context import get_current_config, get_current_run_context
from . import utils

logger = logging.getLogger(__name__)

_MIME_TO_EXT = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/ogg": "ogg",
    "audio/flac": "flac",
    "audio/mp4": "m4a",
}


def _mime_to_extension(mime_type: Optional[str]) -> str:
    if not mime_type:
        return "mp3"
    cleaned = mime_type.split(";")[0].strip().lower()
    if cleaned in _MIME_TO_EXT:
        return _MIME_TO_EXT[cleaned]
    if "wav" in cleaned:
        return "wav"
    if "ogg" in cleaned:
        return "ogg"
    if "flac" in cleaned:
        return "flac"
    return "mp3"


def _decode_bytes(payload: Any) -> Optional[bytes]:
    if not payload:
        return None
    if isinstance(payload, (bytes, bytearray)):
        return bytes(payload)
    if isinstance(payload, str):
        try:
            return base64.b64decode(payload)
        except (ValueError, TypeError):
            return None
    return None


def extract_lyria_audio_payload(response: Any) -> Tuple[Optional[bytes], str]:
    """Extract ``(audio_bytes, mime_type)`` from GenerateContent or Interactions responses."""
    # Path 1: GenerateContent response (resp.parts or resp.candidates[0].content.parts)
    parts = list(getattr(response, "parts", None) or [])
    if not parts:
        candidates = getattr(response, "candidates", None) or []
        if candidates and getattr(candidates[0], "content", None):
            parts = list(getattr(candidates[0].content, "parts", None) or [])

    for part in parts:
        inline_data = getattr(part, "inline_data", None)
        if inline_data is not None:
            raw = _decode_bytes(getattr(inline_data, "data", None))
            if raw:
                mime = getattr(inline_data, "mime_type", None) or (
                    "audio/wav" if raw.startswith(b"RIFF") else "audio/mpeg"
                )
                return raw, str(mime)

    # Path 2: Interactions API response (resp.outputs with audio item)
    outputs = getattr(response, "outputs", None) or []
    for item in outputs:
        if isinstance(item, dict):
            item_type = str(item.get("type", "")).lower()
            raw_val = item.get("data") or item.get("audio") or item.get("bytes")
            mime = item.get("mime_type") or item.get("mimeType")
        else:
            item_type = str(getattr(item, "type", "")).lower()
            raw_val = (
                getattr(item, "data", None)
                or getattr(item, "audio", None)
                or getattr(item, "bytes", None)
            )
            mime = getattr(item, "mime_type", None) or getattr(item, "mimeType", None)

        if raw_val and (not item_type or "audio" in item_type or "media" in item_type):
            raw = _decode_bytes(raw_val)
            if raw:
                eff_mime = mime or ("audio/wav" if raw.startswith(b"RIFF") else "audio/mpeg")
                return raw, str(eff_mime)

    return None, "audio/mpeg"


def generate_bgm_track(
    prompt: str,
    mood: Optional[str] = None,
    model_id: Optional[str] = None,
    output_dir: Optional[Union[str, Path]] = None,
    prefix: str = "bgm_lyria",
    force_enable: bool = False,
    use_interactions: bool = False,
    agent_name: Optional[str] = None,
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
    genai_client: Optional[Any] = None,
) -> Optional[str]:
    """Generate an instrumental Lyria BGM track when ``cfg.bgm.enabled`` is True.

    Returns the absolute path to the saved track in ``work/``, or ``None`` if
    BGM is disabled, blocked, or generation fails (recording $0.00 on failure).
    """
    cfg = get_current_config()
    ctx = get_current_run_context()
    if not cfg.bgm.enabled and not force_enable:
        logger.debug("Lyria BGM disabled in config (bgm.enabled=False); skipping.")
        return None

    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        logger.warning("Empty BGM prompt provided; skipping Lyria generation.")
        return None

    eff_model = (model_id or cfg.models.bgm or "lyria-3.5").strip()
    registry = ctx.model_registry if ctx is not None else get_model_registry()
    api_version = registry.get_api_version(eff_model) or "v1beta"

    active_client = genai_client or utils.get_genai_client(api_version=api_version)
    if active_client is None:
        logger.error("GEMINI_API_KEY not configured; cannot generate Lyria BGM.")
        return None

    clean_mood = (mood or "").strip()
    low_prompt = clean_prompt.lower()
    has_no_vocals = ("no vocal" in low_prompt) or ("instrumental" in low_prompt)
    prefix_instr = "" if has_no_vocals else "Instrumental background music only (strictly no vocals or singing). "
    mood_clause = f"Mood: {clean_mood}. " if clean_mood else ""
    full_prompt = f"{prefix_instr}{mood_clause}{clean_prompt}"

    try:
        if use_interactions:
            response = active_client.interactions.create(
                model=eff_model,
                input=full_prompt,
                response_format={"type": "audio"},
            )
        else:
            response = active_client.models.generate_content(
                model=eff_model,
                contents=full_prompt,
            )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.error("Lyria BGM generation failed (%s): %s", eff_model, exc)
        return None

    audio_bytes, mime_type = extract_lyria_audio_payload(response)
    if not audio_bytes:
        logger.warning("Lyria response (%s) returned no audio payload; skipping cost.", eff_model)
        return None

    ext = _mime_to_extension(mime_type)
    out_path = utils.unique_artifact_path(
        prefix=prefix,
        ext=ext,
        output_dir=output_dir,
        use_work_dir=(output_dir is None),
    )

    with open(out_path, "wb") as fp:
        fp.write(audio_bytes)

    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        logger.error("Lyria BGM file write produced an empty file at %s.", out_path)
        return None

    # Record cost strictly AFTER verifying non-empty audio output on disk.
    ledger = get_current_ledger()
    if ledger is not None:
        ledger.record_bgm(
            model_id=eff_model,
            tracks=1,
            succeeded=True,
            agent_name=agent_name,
            scene_id=scene_id,
            subscene_id=subscene_id,
            metadata={
                "api_version": api_version,
                "mime_type": mime_type,
                "bytes": len(audio_bytes),
                "output_path": out_path,
            },
        )

    logger.info("Lyria BGM generated (%s | %s | %d bytes): %s", eff_model, mime_type, len(audio_bytes), out_path)
    return os.path.abspath(out_path)


# Alias for tool naming consistency across storyboard-agent/tools
generate_bgm_tool_fn = generate_bgm_track


def mix_bgm_with_narration(
    video_path: Union[str, Path],
    bgm_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    ducking_db: Optional[float] = None,
    fade_out_sec: float = 2.0,
) -> Optional[str]:
    """Loop BGM cleanly under video narration using FFmpeg ``sidechaincompress`` ducking.

    - Uses ``-stream_loop -1`` so short BGM tracks loop seamlessly over long videos.
    - When ``ducking_db`` is ``None``, automatically uses ``cfg.bgm.duck_volume_db``
      (default ``-22.0 dB``).
    - When ``video_path`` has narration audio, ducks BGM by ``ducking_db`` base gain
      plus narration-triggered ``sidechaincompress`` so speech always stays crisp.
    - When ``video_path`` is silent, mixes the trimmed, attenuated BGM cleanly.
    """
    vid_str = str(video_path)
    bgm_str = str(bgm_path)
    if not os.path.isfile(vid_str):
        logger.error("BGM mix error: video not found at %s", vid_str)
        return None
    if not os.path.isfile(bgm_str):
        logger.error("BGM mix error: BGM track not found at %s", bgm_str)
        return None

    cfg = get_current_config()
    eff_ducking_db = (
        float(ducking_db)
        if ducking_db is not None
        else float(getattr(cfg.bgm, "duck_volume_db", -22.0))
    )

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_out = os.path.abspath(str(target))
    else:
        resolved_out = utils.unique_artifact_path(prefix="bgm_mixed", ext="mp4", use_work_dir=True)

    # Guard against FFmpeg in-place overwrite when output_path == video_path
    same_path = os.path.abspath(vid_str) == resolved_out
    render_path = (
        utils.unique_artifact_path(
            prefix="bgm_mix_tmp",
            ext="mp4",
            output_dir=os.path.dirname(resolved_out),
        )
        if same_path
        else resolved_out
    )

    video_dur = utils.get_video_duration(vid_str)
    has_narration = utils.has_audio_stream(vid_str)
    clamped_db = min(0.0, max(-60.0, eff_ducking_db))

    # Step 1: Loop BGM seamlessly to exact video duration using single-input
    # `-stream_loop -1` (immune to FFmpeg 6.0 multi-input stream_loop exit hangs
    # and avoids in-memory `aloop` RAM buffering on long tracks).
    looped_bgm = utils.unique_artifact_path(
        prefix="bgm_looped_tmp",
        ext="wav",
        output_dir=os.path.dirname(resolved_out),
    )
    loop_cmd = ["ffmpeg", "-nostdin", "-y", "-stream_loop", "-1", "-i", bgm_str]
    if video_dur > 0.0:
        loop_cmd.extend(["-t", f"{video_dur:.3f}"])
    loop_cmd.extend(["-vn", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", looped_bgm])

    bgm_chain_parts = [
        "[1:a]aresample=44100",
        "aformat=sample_fmts=fltp:channel_layouts=stereo",
        f"volume={clamped_db:.1f}dB",
    ]
    eff_fade = min(max(0.0, float(fade_out_sec)), max(0.0, video_dur * 0.4))
    if video_dur > 0.5 and eff_fade > 0.1:
        fade_start = max(0.0, video_dur - eff_fade)
        bgm_chain_parts.append(f"afade=t=out:st={fade_start:.3f}:d={eff_fade:.3f}")

    if has_narration:
        filter_complex = (
            "[0:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,asplit=2[narr][sc];"
            f"{','.join(bgm_chain_parts)}[bgm_lvl];"
            "[bgm_lvl][sc]sidechaincompress=threshold=0.02:ratio=6:attack=50:release=400[bgm_duck];"
            "[narr][bgm_duck]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
        )
    else:
        filter_complex = f"{','.join(bgm_chain_parts)}[aout]"

    mix_cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-i",
        vid_str,
        "-i",
        looped_bgm,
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

    try:
        subprocess.run(loop_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        subprocess.run(mix_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        stderr_msg = getattr(exc, "stderr", str(exc))
        logger.error("FFmpeg BGM mix failed: %s", stderr_msg)
        if same_path and os.path.exists(render_path):
            try:
                os.remove(render_path)
            except OSError:
                pass
        return None
    finally:
        if os.path.exists(looped_bgm):
            try:
                os.remove(looped_bgm)
            except OSError:
                pass

    if same_path:
        os.replace(render_path, resolved_out)

    if os.path.exists(resolved_out) and os.path.getsize(resolved_out) > 0:
        logger.info("BGM mix SUCCESS (ducking=%.1fdB): %s", clamped_db, resolved_out)
        return resolved_out
    return None


__all__ = [
    "extract_lyria_audio_payload",
    "generate_bgm_tool_fn",
    "generate_bgm_track",
    "mix_bgm_with_narration",
]
