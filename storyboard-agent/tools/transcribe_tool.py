"""Single-pass Audio Transcription Tool powered by ``gemini-transcribe-1``.

Verified contract (Phase-0 spike #9):
- Uses ``generate_content`` with ``types.AudioTranscriptionConfig``:
  ``language_codes=[bcp47]``, ``custom_vocabulary=[...]``, ``word_timestamp=True``,
  and ``mode="VERBATIM"`` (NEVER ``mode="SMART"`` with word timestamps!).
- Extracts word-level timestamps strictly from ``part.audio_transcription.words``
  (parsing protobuf duration strings like ``"3.240s"``), with graceful fallback
  to ``part.audio_transcription`` segment fields or ``response.text``.
- Persists ``core.manifest.TranscriptDocument`` (``transcript.json``) and clean
  UTF-8 ``subtitles_{lang}.srt`` for reuse by ``TranslationAgent`` (zero
  re-transcription calls!).
- Records exact duration + token usage via ``RunCostLedger.record_transcribe(...)``.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from google.genai import types

from core.config import normalize_language_name
from core.cost_engine import get_current_ledger
from core.manifest import (
    TranscriptDocument,
    TranscriptSegment,
    TranscriptWord,
    atomic_write_text,
    save_transcript,
)
from core.run_context import get_current_config, get_current_run_context
from . import utils

logger = logging.getLogger(__name__)

# Threshold above which audio is sent via Files API instead of inline bytes.
_INLINE_AUDIO_MAX_BYTES = 18 * 1024 * 1024

_LANGUAGE_TO_BCP47: Dict[str, str] = {
    "english": "en-US",
    "hindi": "hi-IN",
    "marathi": "mr-IN",
    "tamil": "ta-IN",
    "telugu": "te-IN",
    "bengali": "bn-IN",
    "gujarati": "gu-IN",
    "kannada": "kn-IN",
    "malayalam": "ml-IN",
    "punjabi": "pa-IN",
    "urdu": "ur-PK",
    "spanish": "es-ES",
    "french": "fr-FR",
    "german": "de-DE",
    "portuguese": "pt-BR",
    "japanese": "ja-JP",
    "korean": "ko-KR",
    "chinese": "zh-CN",
    "arabic": "ar-SA",
    "italian": "it-IT",
    "russian": "ru-RU",
}

_EXT_TO_MIME: Dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
    ".mp4": "audio/mp4",
}

_BCP47_TAG_RE = re.compile(r"^([a-zA-Z]{2,3})(?:[-_]([a-zA-Z]{2}|[0-9]{3}))$")
_DURATION_SEC_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*s?\s*$", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")
_TERMINAL_PUNCT = (".", "!", "?", "।")
_CLAUSE_PUNCT = (",", ";", ":", "—", "–")


def language_to_bcp47(language: Optional[str]) -> str:
    """Map a language name or BCP-47 tag cleanly to a canonical BCP-47 locale."""
    raw = (language or "").strip()
    if not raw:
        return "en-US"

    tag_match = _BCP47_TAG_RE.match(raw)
    if tag_match:
        lang_part = tag_match.group(1).lower()
        region_part = tag_match.group(2).upper()
        return f"{lang_part}-{region_part}"

    canonical = normalize_language_name(raw, default_language="english")
    return _LANGUAGE_TO_BCP47.get(canonical, "en-US")


def parse_offset_seconds(offset: Any) -> float:
    """Parse a protobuf duration string (e.g. ``'3.240s'``), float, or Duration object into seconds."""
    if offset is None:
        return 0.0
    if isinstance(offset, (int, float)):
        return max(0.0, float(offset))
    if isinstance(offset, str):
        match = _DURATION_SEC_RE.match(offset)
        if match:
            return max(0.0, float(match.group(1)))
        return 0.0
    # Protobuf Duration-like object with .seconds / .nanos
    secs = getattr(offset, "seconds", None)
    nanos = getattr(offset, "nanos", 0) or 0
    if secs is not None:
        return max(0.0, float(secs) + (float(nanos) / 1_000_000_000.0))
    return 0.0


def format_srt_timestamp(seconds: float) -> str:
    """Format non-negative seconds as SRT timestamp ``HH:MM:SS,mmm`` safely."""
    total_ms = max(0, int(round(float(seconds) * 1000.0)))
    total_secs, millis = divmod(total_ms, 1000)
    total_mins, secs = divmod(total_secs, 60)
    hours, mins = divmod(total_mins, 60)
    return f"{hours:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def _detect_audio_mime(audio_path: Union[str, Path]) -> str:
    ext = Path(audio_path).suffix.lower()
    return _EXT_TO_MIME.get(ext, "audio/wav")


def _read_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_transcription_parts(
    response: Any,
) -> Tuple[List[TranscriptWord], List[TranscriptSegment], str]:
    """Extract words strictly from ``part.audio_transcription.words`` with graceful fallbacks."""
    candidates = getattr(response, "candidates", None) or []
    parts = []
    if candidates and getattr(candidates[0], "content", None):
        parts = getattr(candidates[0].content, "parts", None) or []
    elif getattr(response, "parts", None):
        parts = response.parts or []

    words: List[TranscriptWord] = []
    fallback_segments: List[TranscriptSegment] = []
    text_fragments: List[str] = []

    for part in parts:
        audio_tx = _read_attr_or_key(part, "audio_transcription")
        if audio_tx is not None:
            speaker = _read_attr_or_key(audio_tx, "speaker_label")
            tx_text = (_read_attr_or_key(audio_tx, "text") or "").strip()
            if tx_text:
                text_fragments.append(tx_text)

            raw_words = _read_attr_or_key(audio_tx, "words") or []
            part_words: List[TranscriptWord] = []
            for raw_word in raw_words:
                word_str = str(_read_attr_or_key(raw_word, "word", "") or "").strip()
                if not word_str:
                    continue
                start_s = parse_offset_seconds(_read_attr_or_key(raw_word, "start_offset"))
                end_s = max(start_s, parse_offset_seconds(_read_attr_or_key(raw_word, "end_offset")))
                confidence = _read_attr_or_key(raw_word, "confidence")
                word_speaker = _read_attr_or_key(raw_word, "speaker") or speaker
                word_item = TranscriptWord(
                    word=word_str,
                    start_sec=round(start_s, 4),
                    end_sec=round(end_s, 4),
                    confidence=float(confidence) if confidence is not None else None,
                    speaker=str(word_speaker) if word_speaker else None,
                )
                part_words.append(word_item)

            if part_words:
                words.extend(part_words)
            elif tx_text:
                seg_start = parse_offset_seconds(_read_attr_or_key(audio_tx, "start_offset"))
                seg_end = max(seg_start, parse_offset_seconds(_read_attr_or_key(audio_tx, "end_offset")))
                fallback_segments.append(
                    TranscriptSegment(
                        segment_id=f"seg_{len(fallback_segments) + 1:04d}",
                        text=tx_text,
                        start_sec=round(seg_start, 4),
                        end_sec=round(seg_end, 4),
                        speaker=str(speaker) if speaker else None,
                    )
                )

        part_text = (_read_attr_or_key(part, "text") or "").strip()
        if part_text and audio_tx is None:
            text_fragments.append(part_text)

    if not text_fragments:
        resp_text = (getattr(response, "text", None) or "").strip()
        if resp_text:
            text_fragments.append(resp_text)

    full_text = " ".join(w.word for w in words).strip() if words else " ".join(text_fragments).strip()
    return words, fallback_segments, full_text


def group_words_into_segments(
    words: Sequence[TranscriptWord],
    max_words_per_segment: int = 10,
    max_chars_per_segment: int = 72,
    max_duration_sec: float = 5.5,
    pause_threshold_sec: float = 0.65,
) -> List[TranscriptSegment]:
    """Group word-level timestamps into readable subtitle segments."""
    if not words:
        return []

    segments: List[TranscriptSegment] = []
    bucket: List[TranscriptWord] = []

    def _flush() -> None:
        if not bucket:
            return
        start_s = bucket[0].start_sec
        end_s = max(bucket[-1].end_sec, start_s)
        seg_text = " ".join(w.word for w in bucket).strip()
        speaker = bucket[0].speaker
        segments.append(
            TranscriptSegment(
                segment_id=f"seg_{len(segments) + 1:04d}",
                text=seg_text,
                start_sec=round(start_s, 4),
                end_sec=round(end_s, 4),
                speaker=speaker,
                words=list(bucket),
            )
        )
        bucket.clear()

    for word in words:
        if bucket:
            prev = bucket[-1]
            pause_gap = word.start_sec - prev.end_sec
            speaker_changed = bool(word.speaker and prev.speaker and word.speaker != prev.speaker)
            candidate_chars = sum(len(w.word) for w in bucket) + len(bucket) + len(word.word)
            candidate_dur = max(word.end_sec, bucket[0].start_sec) - bucket[0].start_sec

            if (
                speaker_changed
                or pause_gap >= pause_threshold_sec
                or len(bucket) >= max_words_per_segment
                or candidate_chars > max_chars_per_segment
                or candidate_dur > max_duration_sec
            ):
                _flush()

        bucket.append(word)

        # Break cleanly at sentence boundaries or long clause boundaries
        cur_chars = sum(len(w.word) for w in bucket) + max(0, len(bucket) - 1)
        if word.word.endswith(_TERMINAL_PUNCT):
            _flush()
        elif word.word.endswith(_CLAUSE_PUNCT) and (len(bucket) >= 6 or cur_chars >= 42):
            _flush()

    _flush()
    return segments


def _build_text_fallback_segments(full_text: str, duration_seconds: float) -> List[TranscriptSegment]:
    """Build proportional sentence segments when the response provided only plain text."""
    cleaned = (full_text or "").strip()
    if not cleaned:
        return []

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    if not sentences:
        sentences = [cleaned]

    total_dur = max(0.5, float(duration_seconds or 0.0))
    total_chars = sum(max(1, len(s)) for s in sentences)
    cursor = 0.0
    segments: List[TranscriptSegment] = []

    for idx, sentence in enumerate(sentences, start=1):
        proportion = max(1, len(sentence)) / float(total_chars)
        seg_end = total_dur if idx == len(sentences) else min(total_dur, cursor + total_dur * proportion)
        segments.append(
            TranscriptSegment(
                segment_id=f"seg_{idx:04d}",
                text=sentence,
                start_sec=round(cursor, 4),
                end_sec=round(max(cursor, seg_end), 4),
            )
        )
        cursor = seg_end

    return segments


def segments_to_srt(segments: Sequence[TranscriptSegment]) -> str:
    """Serialize ``TranscriptSegment`` items into standard UTF-8 SubRip (``.srt``) text."""
    blocks: List[str] = []
    cue_idx = 0
    for seg in segments:
        text = (seg.text or "").strip()
        if not text:
            continue
        cue_idx += 1
        start_s = max(0.0, float(seg.start_sec))
        end_s = max(start_s + 0.05, float(seg.end_sec))
        blocks.append(
            f"{cue_idx}\n{format_srt_timestamp(start_s)} --> {format_srt_timestamp(end_s)}\n{text}"
        )
    return ("\n\n".join(blocks) + "\n") if blocks else ""


def write_srt_from_transcript(
    transcript: TranscriptDocument,
    srt_path: Union[str, Path],
) -> str:
    """Write a clean UTF-8 ``.srt`` subtitle file from a ``TranscriptDocument``."""
    segments = transcript.segments
    if not segments and transcript.words:
        segments = group_words_into_segments(transcript.words)
    elif not segments and transcript.full_text:
        segments = _build_text_fallback_segments(transcript.full_text, transcript.duration_seconds)

    srt_content = segments_to_srt(segments)
    written = atomic_write_text(srt_path, srt_content, encoding="utf-8")
    return os.path.abspath(str(written))


def transcribe_audio(
    audio_path: Union[str, Path],
    language: Optional[str] = None,
    custom_vocabulary: Optional[Sequence[str]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    transcript_path: Optional[Union[str, Path]] = None,
    srt_path: Optional[Union[str, Path]] = None,
    run_id: Optional[str] = None,
    model_id: Optional[str] = None,
    save_files: bool = True,
    word_timestamp: bool = True,
    mode: str = "VERBATIM",
    agent_name: Optional[str] = None,
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
    genai_client: Optional[Any] = None,
) -> TranscriptDocument:
    """Single-pass transcription via ``gemini-transcribe-1`` with native word timestamps.

    Persists ``transcript.json`` and ``subtitles_{lang}.srt`` when ``save_files=True``
    and records duration + token usage via ``RunCostLedger.record_transcribe(...)``.
    """
    src_path = Path(audio_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Audio file not found for transcription: {src_path}")

    eff_mode = (mode or "VERBATIM").strip().upper()
    if word_timestamp and eff_mode == "SMART":
        raise ValueError(
            "AudioTranscriptionConfig mode='SMART' is incompatible with word_timestamp=True; "
            "use mode='VERBATIM'."
        )

    active_client = genai_client or utils.get_genai_client()
    if active_client is None:
        raise RuntimeError("GEMINI_API_KEY not configured; cannot run gemini-transcribe-1.")

    cfg = get_current_config()
    ctx = get_current_run_context()

    eff_model = model_id or cfg.models.transcribe
    eff_run_id = run_id or (ctx.run_id if ctx is not None else "standalone")
    raw_lang = (
        language
        if language is not None and str(language).strip()
        else (ctx.target_language if ctx is not None else cfg.language.default_language)
    )
    canonical_lang = normalize_language_name(raw_lang, cfg.language.default_language)
    bcp47 = language_to_bcp47(raw_lang)

    clean_vocab = [str(term).strip() for term in (custom_vocabulary or []) if str(term).strip()]
    tx_kwargs: Dict[str, Any] = {
        "language_codes": [bcp47],
        "word_timestamp": bool(word_timestamp),
        "mode": eff_mode,
    }
    if clean_vocab:
        tx_kwargs["custom_vocabulary"] = clean_vocab

    gen_config = types.GenerateContentConfig(
        audio_transcription_config=types.AudioTranscriptionConfig(**tx_kwargs)
    )

    audio_duration = utils.get_audio_duration(src_path)
    file_size = src_path.stat().st_size
    uploaded_file: Any = None
    try:
        if file_size <= _INLINE_AUDIO_MAX_BYTES:
            contents: List[Any] = [
                types.Part.from_bytes(
                    data=src_path.read_bytes(),
                    mime_type=_detect_audio_mime(src_path),
                )
            ]
        else:
            uploaded_file = active_client.files.upload(file=str(src_path))
            contents = [uploaded_file]

        response = active_client.models.generate_content(
            model=eff_model,
            contents=contents,
            config=gen_config,
        )
    finally:
        if uploaded_file is not None:
            try:
                active_client.files.delete(name=uploaded_file.name)
            except Exception:  # pylint: disable=broad-exception-caught
                pass

    words, fallback_segments, full_text = _extract_transcription_parts(response)
    if words:
        segments = group_words_into_segments(words)
        inferred_dur = max(audio_duration, words[-1].end_sec)
    elif fallback_segments:
        segments = fallback_segments
        inferred_dur = max(audio_duration, max(seg.end_sec for seg in fallback_segments))
    else:
        inferred_dur = audio_duration
        segments = _build_text_fallback_segments(full_text, inferred_dur)

    doc = TranscriptDocument(
        run_id=eff_run_id,
        language=canonical_lang,
        source_audio_path=os.path.abspath(str(src_path)),
        model_id=eff_model,
        duration_seconds=round(max(0.0, inferred_dur), 4),
        full_text=full_text,
        words=words,
        segments=segments,
        custom_vocabulary=clean_vocab,
    )

    ledger = get_current_ledger()
    if ledger is not None:
        ledger.record_transcribe(
            model_id=eff_model,
            audio_seconds=doc.duration_seconds,
            usage_metadata=getattr(response, "usage_metadata", None),
            agent_name=agent_name,
            scene_id=scene_id,
            subscene_id=subscene_id,
            metadata={
                "language": canonical_lang,
                "bcp47": bcp47,
                "word_count": len(doc.words),
                "segment_count": len(doc.segments),
            },
        )

    if save_files:
        target_dir = Path(output_dir) if output_dir is not None else Path(utils.get_output_dir())
        target_dir.mkdir(parents=True, exist_ok=True)
        resolved_tx_path = Path(transcript_path) if transcript_path is not None else (target_dir / "transcript.json")
        resolved_srt_path = (
            Path(srt_path) if srt_path is not None else (target_dir / f"subtitles_{canonical_lang}.srt")
        )
        save_transcript(doc, resolved_tx_path)
        write_srt_from_transcript(doc, resolved_srt_path)

    logger.info(
        "Transcribed %s via %s (%s): %d words, %d segments, %.2fs",
        src_path.name,
        eff_model,
        bcp47,
        len(doc.words),
        len(doc.segments),
        doc.duration_seconds,
    )
    return doc


def transcribe_audio_tool_fn(
    audio_path: Union[str, Path],
    language: Optional[str] = None,
    custom_vocabulary: Optional[Sequence[str]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    transcript_path: Optional[Union[str, Path]] = None,
    srt_path: Optional[Union[str, Path]] = None,
    run_id: Optional[str] = None,
    model_id: Optional[str] = None,
    agent_name: Optional[str] = None,
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
    genai_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Tool wrapper returning ``TranscriptDocument`` alongside persisted artifact paths."""
    cfg = get_current_config()
    ctx = get_current_run_context()
    raw_lang = (
        language
        if language is not None and str(language).strip()
        else (ctx.target_language if ctx is not None else cfg.language.default_language)
    )
    canonical_lang = normalize_language_name(raw_lang, cfg.language.default_language)
    target_dir = Path(output_dir) if output_dir is not None else Path(utils.get_output_dir())
    resolved_tx_path = Path(transcript_path) if transcript_path is not None else (target_dir / "transcript.json")
    resolved_srt_path = (
        Path(srt_path) if srt_path is not None else (target_dir / f"subtitles_{canonical_lang}.srt")
    )

    doc = transcribe_audio(
        audio_path=audio_path,
        language=raw_lang,
        custom_vocabulary=custom_vocabulary,
        output_dir=target_dir,
        transcript_path=resolved_tx_path,
        srt_path=resolved_srt_path,
        run_id=run_id,
        model_id=model_id,
        save_files=True,
        word_timestamp=True,
        mode="VERBATIM",
        agent_name=agent_name,
        scene_id=scene_id,
        subscene_id=subscene_id,
        genai_client=genai_client,
    )
    return {
        "transcript": doc,
        "transcript_path": os.path.abspath(str(resolved_tx_path)),
        "srt_path": os.path.abspath(str(resolved_srt_path)),
        "language": doc.language,
        "duration_seconds": doc.duration_seconds,
        "word_count": len(doc.words),
        "segment_count": len(doc.segments),
    }


__all__ = [
    "format_srt_timestamp",
    "group_words_into_segments",
    "language_to_bcp47",
    "parse_offset_seconds",
    "segments_to_srt",
    "transcribe_audio",
    "transcribe_audio_tool_fn",
    "write_srt_from_transcript",
]
