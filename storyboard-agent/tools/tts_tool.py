"""TTS Audio Generation, Single-Pass Dual-Voice Scene Alignment & Locked Audio Slicing.

Features:
- Defaults to ``gemini-3.8-flash-tts`` with primary voice ``Sulafat`` (``Host``),
  secondary voice ``Puck`` (``CoHost``), and relaxed documentary cadence
  (``speaking_rate=0.88``) via ``StoryboardConfig``.
- Uses official Gemini 3.8 TTS prompting via ``types.Part(text=..., speech_metadata=
  types.SpeechMetadata(speaker=..., style=...))`` and ``types.SpeechConfig(...)``
  — zero legacy ``[voice direction: ...]`` brackets and zero robotic meta-prompts.
- **RV6 Dual-Voice Per-Beat Modulation**: when ``dual_voice_enabled=True`` and
  >= 2 distinct speakers appear in ``beat_speakers``, configures Gemini 3.8
  ``MultiSpeakerVoiceConfig`` (mutually exclusive with ``voice_config``, paired
  cleanly with ``language_code``) and sends separate per-beat ``types.Part``
  entries inside ONE single-pass ``generate_content`` call ($0.00 extra cost!).
  In single-voice mode, still sends per-beat ``types.Part`` with per-beat
  ``SpeechMetadata(style=...)`` so every beat keeps distinct vocal modulation.
- ``synthesize_scene_narration_and_align`` appends ``<short pause>`` after
  beats ``1..N-1``, masters audio (when enabled), runs ``gemini-transcribe-1``
  for exact word timestamps, aligns every beat boundary sequentially, and slices
  exact per-beat WAV files.
- Provides ``slice_user_audio_segment(...)`` for locked user-audio mode
  (``audio_locked=True``), slicing user recordings losslessly with zero re-synthesis.
"""

from __future__ import annotations

import base64
import difflib
import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from google.genai import types
from pydantic import BaseModel, Field

from core.config import normalize_language_name
from core.cost_engine import get_current_ledger
from core.manifest import TranscriptDocument, TranscriptWord
from core.run_context import get_current_config, get_current_run_context
from cost_tracker import tracker
from . import utils
from .transcribe_tool import language_to_bcp47, transcribe_audio

logger = logging.getLogger(__name__)

# Concise, warm human delivery style (avoids over-prompting that causes voice drift).
DEFAULT_STYLE_DIRECTION = (
    "warm, conversational, intrigued human storyteller, natural relaxed pacing"
)

_CUE_TAG_RE = re.compile(r"<[^>]+>")
_NON_WORD_EDGE_RE = re.compile(r"^[\W_]+|[\W_]+$", re.UNICODE)


class SceneNarrationResult(BaseModel):
    """Output of single-pass full-scene TTS synthesis and word-timestamp beat slicing."""

    scene_audio_path: str
    total_duration_sec: float = Field(ge=0.0)
    beat_timings: List[Tuple[float, float]] = Field(default_factory=list)
    beat_audio_paths: List[str] = Field(default_factory=list)
    transcript: Optional[TranscriptDocument] = None
    model_id: str = "gemini-3.8-flash-tts"
    voice: str = "Sulafat"
    secondary_voice: Optional[str] = None
    dual_voice: bool = False
    beat_speakers: List[str] = Field(default_factory=list)
    beat_styles: List[str] = Field(default_factory=list)
    speaking_rate: float = 0.88
    language: str = "english"
    mastered: bool = False


def _extract_audio_bytes(response: Any) -> Optional[bytes]:
    """Extract raw audio bytes from a Gemini TTS ``generate_content`` response."""
    candidates = getattr(response, "candidates", None) or []
    parts = []
    if candidates and getattr(candidates[0], "content", None):
        parts = getattr(candidates[0].content, "parts", None) or []
    elif getattr(response, "parts", None):
        parts = response.parts or []

    for part in parts:
        inline_data = getattr(part, "inline_data", None)
        if inline_data is None:
            continue
        raw = getattr(inline_data, "data", None)
        if not raw:
            continue
        if isinstance(raw, (bytes, bytearray)):
            return bytes(raw)
        if isinstance(raw, str):
            return base64.b64decode(raw)
    return None


def _build_delivery_style(
    style_direction: Optional[str],
    speaking_rate: Optional[float] = None,
) -> str:
    """Resolve concise natural-language delivery style for ``SpeechMetadata.style``."""
    eff_style = (
        style_direction.strip()
        if style_direction and style_direction.strip()
        else DEFAULT_STYLE_DIRECTION
    )
    if speaking_rate is not None and abs(float(speaking_rate) - 1.0) > 0.02:
        rate_val = float(speaking_rate)
        low_style = eff_style.lower()
        if rate_val > 1.0:
            if "brisk" not in low_style and "fast" not in low_style:
                eff_style = f"{eff_style}, slightly brisk pace"
        else:
            if "unhurried" not in low_style and "slower" not in low_style and "slow" not in low_style:
                pace_hint = "calm unhurried slower pace" if rate_val <= 0.90 else "slightly unhurried pace"
                eff_style = f"{eff_style}, {pace_hint}"
    return eff_style


def _normalize_speaker_label(
    raw_speaker: Optional[str],
    primary_speaker: str,
    secondary_speaker: str,
) -> str:
    """Canonicalize a beat speaker label onto configured primary/secondary names when matching."""
    cleaned = (raw_speaker or "").strip()
    if not cleaned:
        return primary_speaker
    compact = re.sub(r"[\s_-]+", "", cleaned).lower()
    prim_compact = re.sub(r"[\s_-]+", "", primary_speaker).lower()
    sec_compact = re.sub(r"[\s_-]+", "", secondary_speaker).lower()
    if compact == prim_compact:
        return primary_speaker
    if compact == sec_compact:
        return secondary_speaker
    return cleaned


def _format_beat_text(beat_text: str, is_last: bool) -> str:
    """Append ``<short pause>`` after non-final beats for crisp turn-boundary alignment."""
    cleaned = (beat_text or "").strip()
    if is_last or not cleaned:
        return cleaned
    if cleaned.lower().endswith("<short pause>"):
        return cleaned
    return f"{cleaned} <short pause>"


def build_tts_content(
    text: str,
    language: str = "english",
    style_direction: Optional[str] = None,
    speaking_rate: Optional[float] = None,
    speaker: Optional[str] = None,
) -> Tuple[List[types.Content], str, str]:
    """Build official Gemini 3.8 TTS ``Content`` using ``Part.speech_metadata``."""
    clean_text = text.strip()
    eff_style = _build_delivery_style(style_direction, speaking_rate=speaking_rate)
    bcp47_lang = language_to_bcp47(language)

    speech_meta_cls = getattr(types, "SpeechMetadata", None)
    if speech_meta_cls is not None:
        meta_kwargs: Dict[str, Any] = {"style": eff_style}
        if speaker and speaker.strip():
            meta_kwargs["speaker"] = speaker.strip()
        part = types.Part(
            text=clean_text,
            speech_metadata=speech_meta_cls(**meta_kwargs),
        )
    else:
        part = types.Part(text=f"Speak with {eff_style}: {clean_text}")

    return [types.Content(role="user", parts=[part])], eff_style, bcp47_lang


def build_scene_tts_request(
    beats: Sequence[str],
    language: str = "english",
    voice: str = "Sulafat",
    secondary_voice: str = "Puck",
    primary_speaker: str = "Host",
    secondary_speaker: str = "CoHost",
    style_direction: Optional[str] = None,
    beat_speakers: Optional[Sequence[Optional[str]]] = None,
    beat_styles: Optional[Sequence[Optional[str]]] = None,
    dual_voice_enabled: bool = True,
    speaking_rate: Optional[float] = None,
) -> Dict[str, Any]:
    """Build single-pass multi-Part ``Content`` and ``SpeechConfig`` for a multi-beat scene.

    - Dual-voice mode activates when ``dual_voice_enabled=True`` AND >= 2 distinct
      speakers appear across non-empty beats, emitting Gemini 3.8
      ``MultiSpeakerVoiceConfig`` (mutually exclusive with ``voice_config``) +
      ``language_code`` + per-beat ``SpeechMetadata(speaker=..., style=...)``.
    - Single-voice mode emits ``VoiceConfig`` + ``language_code`` + per-beat
      ``SpeechMetadata(style=...)`` so every beat still receives its own delivery
      style and speaking-rate pacing.
    """
    bcp47_lang = language_to_bcp47(language)
    speech_meta_cls = getattr(types, "SpeechMetadata", None)

    active_beats: List[Tuple[str, str, str]] = []
    for idx, raw_beat in enumerate(beats):
        clean_beat = (raw_beat or "").strip()
        if not clean_beat:
            continue
        raw_spk = beat_speakers[idx] if (beat_speakers is not None and idx < len(beat_speakers)) else None
        norm_spk = _normalize_speaker_label(raw_spk, primary_speaker, secondary_speaker)
        raw_style = beat_styles[idx] if (beat_styles is not None and idx < len(beat_styles)) else None
        beat_style = _build_delivery_style(
            raw_style if (raw_style and str(raw_style).strip()) else style_direction,
            speaking_rate=speaking_rate,
        )
        active_beats.append((clean_beat, norm_spk, beat_style))

    distinct_speakers: List[str] = []
    for _, spk, _ in active_beats:
        if spk not in distinct_speakers:
            distinct_speakers.append(spk)

    multi_speaker_cls = getattr(types, "MultiSpeakerVoiceConfig", None)
    speaker_voice_cls = getattr(types, "SpeakerVoiceConfig", None)
    use_dual_voice = bool(
        dual_voice_enabled
        and len(distinct_speakers) >= 2
        and multi_speaker_cls is not None
        and speaker_voice_cls is not None
        and speech_meta_cls is not None
    )

    resolved_speakers: List[str] = []
    resolved_styles: List[str] = []
    parts: List[types.Part] = []

    if use_dual_voice:
        # Map exact 2 speakers onto primary/secondary voices (Gemini API requires exactly 2 configs).
        if primary_speaker in distinct_speakers and secondary_speaker in distinct_speakers:
            spk_a, spk_b = primary_speaker, secondary_speaker
        elif primary_speaker in distinct_speakers:
            spk_a = primary_speaker
            spk_b = next(s for s in distinct_speakers if s != primary_speaker)
        elif secondary_speaker in distinct_speakers:
            spk_a = next(s for s in distinct_speakers if s != secondary_speaker)
            spk_b = secondary_speaker
        else:
            spk_a, spk_b = distinct_speakers[0], distinct_speakers[1]

        for idx, (beat_text, spk, beat_style) in enumerate(active_beats):
            assigned_spk = spk_a if spk == spk_a else spk_b
            part_text = _format_beat_text(beat_text, is_last=idx == len(active_beats) - 1)
            parts.append(
                types.Part(
                    text=part_text,
                    speech_metadata=speech_meta_cls(speaker=assigned_spk, style=beat_style),
                )
            )
            resolved_speakers.append(assigned_spk)
            resolved_styles.append(beat_style)

        speech_config = types.SpeechConfig(
            language_code=bcp47_lang,
            multi_speaker_voice_config=multi_speaker_cls(
                speaker_voice_configs=[
                    speaker_voice_cls(
                        speaker=spk_a,
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
                        ),
                    ),
                    speaker_voice_cls(
                        speaker=spk_b,
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=secondary_voice)
                        ),
                    ),
                ]
            ),
        )
        speaker_voice_map = {spk_a: voice, spk_b: secondary_voice}
    else:
        for idx, (beat_text, spk, beat_style) in enumerate(active_beats):
            part_text = _format_beat_text(beat_text, is_last=idx == len(active_beats) - 1)
            if speech_meta_cls is not None:
                parts.append(
                    types.Part(
                        text=part_text,
                        speech_metadata=speech_meta_cls(style=beat_style),
                    )
                )
            else:
                parts.append(types.Part(text=f"Speak with {beat_style}: {part_text}"))
            resolved_speakers.append(spk)
            resolved_styles.append(beat_style)

        speech_config = types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            ),
            language_code=bcp47_lang,
        )
        speaker_voice_map = {primary_speaker: voice}

    return {
        "contents": [types.Content(role="user", parts=parts)],
        "speech_config": speech_config,
        "language_code": bcp47_lang,
        "dual_voice": use_dual_voice,
        "speakers": resolved_speakers,
        "styles": resolved_styles,
        "speaker_voice_map": speaker_voice_map,
    }


def synthesize_tts_audio(
    text: str,
    voice: Optional[str] = None,
    voice_name: Optional[str] = None,
    language: Optional[str] = None,
    style_direction: Optional[str] = None,
    voice_direction: Optional[str] = None,
    model_id: Optional[str] = None,
    output_dir: Optional[Union[str, Path]] = None,
    output_path: Optional[Union[str, Path]] = None,
    speaking_rate: Optional[float] = None,
    prefix: str = "tts_audio",
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
    agent_name: Optional[str] = None,
    genai_client: Optional[Any] = None,
    beats: Optional[Sequence[str]] = None,
    beat_speakers: Optional[Sequence[Optional[str]]] = None,
    beat_styles: Optional[Sequence[Optional[str]]] = None,
    dual_voice_enabled: Optional[bool] = None,
    secondary_voice: Optional[str] = None,
    primary_speaker: Optional[str] = None,
    secondary_speaker: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Synthesize single- or dual-voice speech audio and return structured artifact metadata."""
    active_beats = [b for b in (beats or []) if (b or "").strip()]
    if not active_beats and (not text or not text.strip()):
        logger.warning("Empty narration text provided to TTS.")
        return None

    active_client = genai_client or utils.get_genai_client()
    if active_client is None:
        logger.error("GEMINI_API_KEY not configured; cannot synthesize TTS.")
        return None

    cfg = get_current_config()
    ctx = get_current_run_context()

    eff_model = model_id or cfg.models.tts
    eff_voice = voice or voice_name or cfg.tts.voice
    eff_secondary_voice = secondary_voice or getattr(cfg.tts, "secondary_voice", "Puck")
    eff_primary_speaker = primary_speaker or getattr(cfg.tts, "primary_speaker", "Host")
    eff_secondary_speaker = secondary_speaker or getattr(cfg.tts, "secondary_speaker", "CoHost")
    eff_dual_enabled = (
        bool(dual_voice_enabled)
        if dual_voice_enabled is not None
        else bool(getattr(cfg.tts, "dual_voice_enabled", True))
    )
    eff_lang_raw = (
        language
        if language is not None and str(language).strip()
        else (ctx.target_language if ctx is not None else cfg.language.default_language)
    )
    eff_language = normalize_language_name(eff_lang_raw, cfg.language.default_language)
    eff_direction = style_direction if style_direction is not None else voice_direction
    eff_rate = float(speaking_rate) if speaking_rate is not None else float(cfg.tts.speaking_rate)

    if beats is not None or beat_speakers is not None or beat_styles is not None:
        beat_list = list(beats) if beats is not None else [text]
        req_payload = build_scene_tts_request(
            beats=beat_list,
            language=eff_language,
            voice=eff_voice,
            secondary_voice=eff_secondary_voice,
            primary_speaker=eff_primary_speaker,
            secondary_speaker=eff_secondary_speaker,
            style_direction=eff_direction,
            beat_speakers=beat_speakers,
            beat_styles=beat_styles,
            dual_voice_enabled=eff_dual_enabled,
            speaking_rate=eff_rate,
        )
        contents = req_payload["contents"]
        speech_config = req_payload["speech_config"]
        bcp47_lang = req_payload["language_code"]
        used_dual_voice = bool(req_payload["dual_voice"])
        resolved_speakers = list(req_payload["speakers"])
        resolved_styles = list(req_payload["styles"])
        resolved_style = resolved_styles[0] if resolved_styles else _build_delivery_style(eff_direction, eff_rate)
    else:
        contents, resolved_style, bcp47_lang = build_tts_content(
            text=text,
            language=eff_language,
            style_direction=eff_direction,
            speaking_rate=eff_rate,
        )
        speech_config = types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=eff_voice)
            ),
            language_code=bcp47_lang,
        )
        used_dual_voice = False
        resolved_speakers = [eff_primary_speaker]
        resolved_styles = [resolved_style]

    try:
        response = active_client.models.generate_content(
            model=eff_model,
            contents=contents,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=speech_config,
            ),
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.error("TTS generation error (%s): %s", eff_model, exc)
        return None

    raw_bytes = _extract_audio_bytes(response)
    if not raw_bytes:
        logger.error("TTS error: response contained no inline audio payload.")
        return None

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_path = os.path.abspath(str(target))
    else:
        resolved_path = utils.unique_artifact_path(
            prefix=prefix,
            ext="wav",
            output_dir=output_dir,
            use_work_dir=(output_dir is None),
        )

    if raw_bytes.startswith(b"RIFF"):
        with open(resolved_path, "wb") as fp:
            fp.write(raw_bytes)
    else:
        if not utils.save_pcm_to_wav(resolved_path, raw_bytes):
            return None

    duration_sec = utils.get_audio_duration(resolved_path)
    usage_metadata = getattr(response, "usage_metadata", None)

    ledger = get_current_ledger()
    if ledger is not None:
        batch_mode = ctx.should_use_batch(eff_model) if ctx is not None else cfg.should_use_batch(eff_model)
        ledger.record_tts(
            model_id=eff_model,
            audio_seconds=duration_sec,
            usage_metadata=usage_metadata,
            batch_mode=batch_mode,
            agent_name=agent_name,
            scene_id=scene_id,
            subscene_id=subscene_id,
            metadata={
                "language": eff_language,
                "language_code": bcp47_lang,
                "voice": eff_voice,
                "secondary_voice": eff_secondary_voice if used_dual_voice else None,
                "dual_voice": used_dual_voice,
                "speaking_rate": eff_rate,
                "style": resolved_style,
                "output_path": resolved_path,
            },
        )
    else:
        tracker.record_audio(duration_sec, model_id=eff_model)

    logger.info(
        "TTS audio generated (%s | voice=%s%s | lang=%s [%s] | rate=%.2f | %.2fs): %s",
        eff_model,
        eff_voice,
        f"+{eff_secondary_voice}" if used_dual_voice else "",
        eff_language,
        bcp47_lang,
        eff_rate,
        duration_sec,
        resolved_path,
    )
    return {
        "audio_path": resolved_path,
        "duration_seconds": duration_sec,
        "model_id": eff_model,
        "voice": eff_voice,
        "secondary_voice": eff_secondary_voice if used_dual_voice else None,
        "dual_voice": used_dual_voice,
        "beat_speakers": resolved_speakers,
        "beat_styles": resolved_styles,
        "speaking_rate": eff_rate,
        "language": eff_language,
        "language_code": bcp47_lang,
        "style_direction": resolved_style,
    }


def generate_tts_audio_tool_fn(
    text: str,
    voice_name: Optional[str] = None,
    language: Optional[str] = None,
    voice_direction: Optional[str] = None,
    *,
    voice: Optional[str] = None,
    style_direction: Optional[str] = None,
    model_id: Optional[str] = None,
    output_dir: Optional[Union[str, Path]] = None,
    output_path: Optional[Union[str, Path]] = None,
    speaking_rate: Optional[float] = None,
    prefix: str = "tts_audio",
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
    agent_name: Optional[str] = None,
    genai_client: Optional[Any] = None,
) -> Optional[str]:
    """Generate TTS narration WAV and return its absolute path (or ``None`` on failure)."""
    result = synthesize_tts_audio(
        text=text,
        voice=voice or voice_name,
        language=language,
        style_direction=style_direction if style_direction is not None else voice_direction,
        model_id=model_id,
        output_dir=output_dir,
        output_path=output_path,
        speaking_rate=speaking_rate,
        prefix=prefix,
        scene_id=scene_id,
        subscene_id=subscene_id,
        agent_name=agent_name,
        genai_client=genai_client,
    )
    return result["audio_path"] if result else None


def slice_user_audio_segment(
    master_audio_path: Union[str, Path],
    start_sec: float,
    end_sec: float,
    output_dir: Optional[Union[str, Path]] = None,
    prefix: str = "user_audio_seg",
) -> str:
    """Slice an exact ``[start_sec, end_sec]`` segment from master audio losslessly."""
    src_path = Path(master_audio_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Master user audio not found: {src_path}")

    start_val = float(start_sec)
    end_val = float(end_sec)
    if start_val < 0.0:
        raise ValueError(f"start_sec must be >= 0.0, got {start_val}")
    if end_val <= start_val:
        raise ValueError(f"end_sec ({end_val}) must be strictly greater than start_sec ({start_val})")

    duration = end_val - start_val
    out_path = utils.unique_artifact_path(
        prefix=prefix,
        ext="wav",
        output_dir=output_dir,
        use_work_dir=(output_dir is None),
    )

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-ss",
        f"{start_val:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(src_path),
        "-vn",
        "-c:a",
        "pcm_s16le",
        out_path,
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"FFmpeg failed slicing user audio [{start_val:.3f}s..{end_val:.3f}s]: {exc.stderr}"
        ) from exc

    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        raise RuntimeError(f"FFmpeg produced an empty audio slice at {out_path}")

    return os.path.abspath(out_path)


# ---------------------------------------------------------------------------
# RV3/RV6 Single-Pass Full-Scene TTS -> Word-Timestamp Beat Alignment & Slicing
# ---------------------------------------------------------------------------


def _normalize_match_token(token: str) -> str:
    cleaned = _NON_WORD_EDGE_RE.sub("", (token or "").strip())
    return cleaned.lower()


def _tokenize_beat_for_alignment(beat_text: str) -> List[str]:
    without_tags = _CUE_TAG_RE.sub(" ", beat_text or "")
    tokens = [_normalize_match_token(tok) for tok in without_tags.split()]
    return [tok for tok in tokens if tok]


def _token_similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    return difflib.SequenceMatcher(None, left, right).ratio()


def _proportional_beat_timings(beats: Sequence[str], total_duration_sec: float) -> List[Tuple[float, float]]:
    """Fallback proportional timing split based on spoken word weights across ``total_duration_sec``."""
    count = len(beats)
    if count == 0:
        return []
    total_dur = max(0.1, float(total_duration_sec))
    if count == 1:
        return [(0.0, round(total_dur, 4))]

    weights = [max(1, len(_tokenize_beat_for_alignment(b))) for b in beats]
    weight_sum = float(sum(weights))
    timings: List[Tuple[float, float]] = []
    cursor = 0.0
    for idx, weight in enumerate(weights):
        end_s = total_dur if idx == count - 1 else min(total_dur, cursor + total_dur * (weight / weight_sum))
        end_s = max(cursor + 0.05, end_s)
        timings.append((round(cursor, 4), round(min(total_dur, end_s), 4)))
        cursor = timings[-1][1]
    return timings


def align_beats_to_transcript_words(
    beats: Sequence[str],
    transcript_words: Sequence[TranscriptWord],
    total_duration_sec: float,
) -> List[Tuple[float, float]]:
    """Align sequential scene beats onto exact ``TranscriptWord`` timestamps.

    Combines fuzzy lexical boundary matching (suffix of beat ``b-1`` + prefix
    of beat ``b`` — English & Devanagari Unicode safe) with acoustic pause-gap
    anchoring from the ``<short pause>`` joiner, falling back cleanly to
    proportional spoken-word slicing if word timestamps are unavailable.
    """
    num_beats = len(beats)
    if num_beats == 0:
        return []
    total_dur = max(0.1, float(total_duration_sec))
    if num_beats == 1:
        return [(0.0, round(total_dur, 4))]

    valid_words = [w for w in transcript_words if (w.word or "").strip()]
    if len(valid_words) < num_beats:
        return _proportional_beat_timings(beats, total_dur)

    beat_tokens = [_tokenize_beat_for_alignment(b) for b in beats]
    total_expected = sum(max(1, len(toks)) for toks in beat_tokens)
    tx_norm = [_normalize_match_token(w.word) for w in valid_words]
    tx_len = len(valid_words)

    cut_indices: List[int] = [0]
    cum_expected = 0

    for boundary in range(1, num_beats):
        cum_expected += max(1, len(beat_tokens[boundary - 1]))
        expected_idx = int(round((cum_expected / float(total_expected)) * tx_len))

        min_idx = cut_indices[-1] + 1
        max_idx = tx_len - (num_beats - boundary)
        if min_idx > max_idx:
            return _proportional_beat_timings(beats, total_dur)

        search_radius = max(4, int(round(tx_len * 0.25)))
        win_start = max(min_idx, expected_idx - search_radius)
        win_end = min(max_idx, expected_idx + search_radius)

        prev_suffix = beat_tokens[boundary - 1][-2:]
        next_prefix = beat_tokens[boundary][:2]

        best_idx = max(min_idx, min(expected_idx, max_idx))
        best_score = -1e9

        for cand in range(win_start, win_end + 1):
            lexical_score = 0.0
            for offset, target_tok in enumerate(reversed(prev_suffix), start=1):
                tx_pos = cand - offset
                if tx_pos >= cut_indices[-1]:
                    lexical_score += _token_similarity(target_tok, tx_norm[tx_pos]) * (1.2 if offset == 1 else 0.7)
            for offset, target_tok in enumerate(next_prefix):
                tx_pos = cand + offset
                if tx_pos < tx_len:
                    lexical_score += _token_similarity(target_tok, tx_norm[tx_pos]) * (1.2 if offset == 0 else 0.7)

            # Acoustic pause bonus right before candidate word (boosts <short pause> boundaries).
            gap_sec = max(0.0, float(valid_words[cand].start_sec) - float(valid_words[cand - 1].end_sec))
            pause_bonus = min(0.8, gap_sec * 1.6)

            # Gentle distance penalty keeps repeated words anchored near expected position.
            dist_penalty = abs(cand - expected_idx) / float(max(4, tx_len)) * 0.9

            score = lexical_score + pause_bonus - dist_penalty
            if score > best_score:
                best_score = score
                best_idx = cand

        cut_indices.append(best_idx)

    cut_indices.append(tx_len)

    # Convert word cut indices into continuous gapless [start_sec, end_sec] spans.
    boundary_times: List[float] = [0.0]
    for cut_idx in cut_indices[1:-1]:
        prev_end = float(valid_words[cut_idx - 1].end_sec)
        next_start = float(valid_words[cut_idx].start_sec)
        mid_t = 0.5 * (prev_end + next_start) if next_start >= prev_end else prev_end
        clamped_t = max(boundary_times[-1] + 0.05, min(total_dur - 0.05 * (num_beats - len(boundary_times)), mid_t))
        boundary_times.append(round(clamped_t, 4))
    boundary_times.append(round(total_dur, 4))

    return [(boundary_times[i], boundary_times[i + 1]) for i in range(num_beats)]


def synthesize_scene_narration_and_align(
    beats: Sequence[str],
    language: Optional[str] = None,
    voice: Optional[str] = None,
    style_direction: Optional[str] = None,
    custom_vocabulary: Optional[Sequence[str]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    scene_id: Optional[str] = None,
    model_id: Optional[str] = None,
    enable_mastering: Optional[bool] = None,
    agent_name: Optional[str] = None,
    genai_client: Optional[Any] = None,
    beat_speakers: Optional[Sequence[Optional[str]]] = None,
    beat_styles: Optional[Sequence[Optional[str]]] = None,
    dual_voice_enabled: Optional[bool] = None,
    secondary_voice: Optional[str] = None,
    speaking_rate: Optional[float] = None,
    primary_speaker: Optional[str] = None,
    secondary_speaker: Optional[str] = None,
) -> Optional[SceneNarrationResult]:
    """Synthesize an entire scene in 1 single TTS call, master it, align & slice per-beat WAVs.

    Pipeline:
    1. Emits per-beat ``types.Part(text=..., speech_metadata=SpeechMetadata(...))``
       inside ONE continuous ``generate_content`` call (``MultiSpeakerVoiceConfig``
       when ``dual_voice_enabled=True`` and >= 2 distinct speakers appear, else
       single-voice ``VoiceConfig`` with per-beat vocal style modulation).
    2. Applies ``master_narration_audio`` when ``cfg.audio.enable_mastering`` is True.
    3. Runs single-pass ``transcribe_audio`` (``gemini-transcribe-1``) for exact word
       timestamps, aligns every beat boundary via ``align_beats_to_transcript_words``,
       and slices exact per-beat WAVs via ``slice_user_audio_segment``.
    """
    clean_beats = [(b or "").strip() for b in beats]
    if not clean_beats or not any(clean_beats):
        logger.warning("synthesize_scene_narration_and_align: empty beats list.")
        return None

    cfg = get_current_config()
    eff_mastering = (
        bool(enable_mastering)
        if enable_mastering is not None
        else bool(getattr(getattr(cfg, "audio", None), "enable_mastering", True))
    )

    combined_script = " <short pause> ".join(b for b in clean_beats if b)
    scene_prefix = f"scene_{scene_id}_tts" if scene_id else "scene_tts"

    tts_res = synthesize_tts_audio(
        text=combined_script,
        voice=voice,
        language=language,
        style_direction=style_direction,
        model_id=model_id,
        output_dir=output_dir,
        speaking_rate=speaking_rate,
        prefix=scene_prefix,
        scene_id=scene_id,
        agent_name=agent_name,
        genai_client=genai_client,
        beats=clean_beats,
        beat_speakers=beat_speakers,
        beat_styles=beat_styles,
        dual_voice_enabled=dual_voice_enabled,
        secondary_voice=secondary_voice,
        primary_speaker=primary_speaker,
        secondary_speaker=secondary_speaker,
    )
    if not tts_res:
        return None

    scene_audio_path = tts_res["audio_path"]
    mastered = False
    if eff_mastering:
        from .media_tools import master_narration_audio

        mastered_out = utils.unique_artifact_path(
            prefix=f"{scene_prefix}_mastered",
            ext="wav",
            output_dir=output_dir,
            use_work_dir=(output_dir is None),
        )
        mastered_path = master_narration_audio(scene_audio_path, output_wav=mastered_out)
        if mastered_path:
            scene_audio_path = mastered_path
            mastered = True

    total_duration = utils.get_audio_duration(scene_audio_path)
    if total_duration <= 0.0:
        total_duration = float(tts_res.get("duration_seconds", 0.0) or 0.1)

    transcript_doc: Optional[TranscriptDocument] = None
    try:
        transcript_doc = transcribe_audio(
            audio_path=scene_audio_path,
            language=tts_res["language"],
            custom_vocabulary=custom_vocabulary,
            save_files=False,
            word_timestamp=True,
            mode="VERBATIM",
            agent_name=agent_name or "scene_tts_align",
            scene_id=scene_id,
            genai_client=genai_client,
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning(
            "Scene alignment transcription failed (%s); falling back to proportional beat slicing.",
            exc,
        )

    tx_words = transcript_doc.words if transcript_doc is not None else []
    beat_timings = align_beats_to_transcript_words(
        beats=clean_beats,
        transcript_words=tx_words,
        total_duration_sec=total_duration,
    )

    beat_audio_paths: List[str] = []
    for idx, (start_s, end_s) in enumerate(beat_timings, start=1):
        sliced_path = slice_user_audio_segment(
            master_audio_path=scene_audio_path,
            start_sec=start_s,
            end_sec=end_s,
            output_dir=output_dir,
            prefix=f"{scene_prefix}_beat{idx}",
        )
        beat_audio_paths.append(sliced_path)

    return SceneNarrationResult(
        scene_audio_path=os.path.abspath(scene_audio_path),
        total_duration_sec=round(total_duration, 4),
        beat_timings=beat_timings,
        beat_audio_paths=beat_audio_paths,
        transcript=transcript_doc,
        model_id=tts_res["model_id"],
        voice=tts_res["voice"],
        secondary_voice=tts_res.get("secondary_voice"),
        dual_voice=bool(tts_res.get("dual_voice", False)),
        beat_speakers=list(tts_res.get("beat_speakers") or []),
        beat_styles=list(tts_res.get("beat_styles") or []),
        speaking_rate=float(tts_res.get("speaking_rate", cfg.tts.speaking_rate)),
        language=tts_res["language"],
        mastered=mastered,
    )


__all__ = [
    "DEFAULT_STYLE_DIRECTION",
    "SceneNarrationResult",
    "align_beats_to_transcript_words",
    "build_scene_tts_request",
    "build_tts_content",
    "generate_tts_audio_tool_fn",
    "slice_user_audio_segment",
    "synthesize_scene_narration_and_align",
    "synthesize_tts_audio",
]
