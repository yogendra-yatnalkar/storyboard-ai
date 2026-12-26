"""
Multimodal Input Ingestion Service for Storyboard AI v2.

Handles all 6 supported input modalities cleanly:
1. Text / topic only (creative storytelling, ``script_editable=True``)
2. Verbatim script / news article / autobiography (``script_editable=False``)
3. User-provided audio (``audio_locked=True``, ffmpeg ``loudnorm``, beat-segmented)
4. User-provided audio + instructions (``audio_locked=True`` + prompt guidance)
5. Existing video (translation mode vs. reference keyframes mode)
6. Mixed local asset folder (safe bounded traversal + multi-asset cataloging)

Document Policy:
- PDF files are attached NATIVELY as ``application/pdf`` Parts (or Gemini Files
  API URIs when larger than the inline limit). PDFs are NEVER lossily
  text-scraped for general reading.
- PyMuPDF (``fitz``) is used ONLY to extract embedded raster images (for visual
  references in Nano Banana) or exact verbatim text when ``script_editable=False``.
- ``python-docx`` is used cleanly for ``.docx`` files (not natively accepted as
  a raw MIME type by Gemini API).
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
import subprocess
import uuid
import wave
import zipfile
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image
from pydantic import BaseModel, Field

from google.genai import types

from core.config import resolve_target_language
from tools.local_assets_tool import (
    AUDIO_EXTENSIONS,
    DOC_EXTENSIONS,
    DOCX_EXTENSIONS,
    IMAGE_EXTENSIONS,
    PDF_EXTENSIONS,
    VIDEO_EXTENSIONS,
    extract_folder_paths_from_text,
    scan_local_assets_fn,
)

logger = logging.getLogger(__name__)

INLINE_PDF_MAX_BYTES = 20 * 1024 * 1024  # 20 MB inline Part threshold
DEFAULT_MIN_EMBEDDED_IMAGE_DIM = 200
LOUDNORM_FILTER = "loudnorm=I=-16:TP=-1.5:LRA=11"

_VERBATIM_PATTERNS = re.compile(
    r"\b(?:verbatim|word[- ]for[- ]word|do\s+not\s+edit|don't\s+edit|"
    r"exact\s+(?:script|text|wording|narration)|keep\s+(?:exact|original)\s+"
    r"(?:script|text|wording)|news\s+(?:article|report|story)|autobiography|memoir)\b",
    re.IGNORECASE,
)

_VIDEO_TRANSLATE_PATTERNS = re.compile(
    r"\b(?:translate|translation|dub|dubbing|subtitle|subtitles|caption|captions|localize)\b",
    re.IGNORECASE,
)


class InputModality(str, Enum):
    """Supported Storyboard AI v2 input modalities."""

    TEXT_TOPIC = "text_topic"
    VERBATIM_SCRIPT = "verbatim_script"
    USER_AUDIO = "user_audio"
    AUDIO_PLUS_INSTRUCTIONS = "audio_plus_instructions"
    EXISTING_VIDEO = "existing_video"
    MIXED_LOCAL_FOLDER = "mixed_local_folder"


class VideoIntent(str, Enum):
    """How an input video should be consumed by downstream agents."""

    TRANSLATE = "translate"
    REFERENCE_KEYFRAMES = "reference_keyframes"


class AudioBeat(BaseModel):
    """A single timed narration beat derived from user-provided audio."""

    index: int
    start_sec: float
    end_sec: float
    text: str
    words: List[Dict[str, Any]] = Field(default_factory=list)


class IngestedAudio(BaseModel):
    """Normalized and optionally beat-segmented user audio asset."""

    original_path: str
    normalized_path: str
    duration_sec: float = 0.0
    loudnorm_applied: bool = False
    beats: List[AudioBeat] = Field(default_factory=list)
    transcript_text: str = ""
    needs_transcription: bool = False


class IngestedVideo(BaseModel):
    """Metadata and extracted derivatives for an existing video input."""

    source_path: str
    intent: VideoIntent
    duration_sec: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    has_audio: bool = False
    extracted_audio_path: Optional[str] = None
    keyframe_paths: List[str] = Field(default_factory=list)


class NativeDocumentAttachment(BaseModel):
    """Native multimodal document reference (e.g., PDF passed directly to Gemini)."""

    path: str
    filename: str
    mime_type: str = "application/pdf"
    size_bytes: int = 0
    page_count: Optional[int] = None
    extracted_image_paths: List[str] = Field(default_factory=list)
    verbatim_text: Optional[str] = None
    file_uri: Optional[str] = None

    def to_genai_part(
        self,
        client: Any = None,
        inline_max_bytes: int = INLINE_PDF_MAX_BYTES,
    ) -> Any:
        """Converts this native document into a Gemini SDK Part or uploaded File URI.

        PDFs smaller than ``inline_max_bytes`` are returned as inline
        ``types.Part.from_bytes(data=..., mime_type="application/pdf")``.
        Larger PDFs are uploaded via ``client.files.upload`` so Gemini reads
        text, tables, layout, and visuals natively without lossy scraping.
        """
        if self.file_uri:
            return types.Part.from_uri(file_uri=self.file_uri, mime_type=self.mime_type)

        if not os.path.isfile(self.path):
            raise FileNotFoundError(f"Native document not found: {self.path}")

        size = os.path.getsize(self.path)
        if size <= inline_max_bytes:
            with open(self.path, "rb") as handle:
                raw_bytes = handle.read()
            return types.Part.from_bytes(data=raw_bytes, mime_type=self.mime_type)

        if client is not None and hasattr(client, "files"):
            uploaded = client.files.upload(
                file=self.path,
                config={"mime_type": self.mime_type},
            )
            uri = getattr(uploaded, "uri", None)
            if uri:
                self.file_uri = uri
                return types.Part.from_uri(file_uri=uri, mime_type=self.mime_type)
            return uploaded

        raise ValueError(
            f"Native document '{self.filename}' ({size} bytes) exceeds inline limit "
            f"({inline_max_bytes} bytes) and requires a Gemini client for Files API upload."
        )


class ParsedDocument(BaseModel):
    """Text document parsed cleanly from .docx, .txt, .md, or .json."""

    path: str
    filename: str
    extension: str
    text: str
    char_count: int
    extracted_image_paths: List[str] = Field(default_factory=list)


class IngestionRequest(BaseModel):
    """Unified input specification passed to InputIngestionService."""

    user_prompt: str = ""
    file_paths: List[str] = Field(default_factory=list)
    folder_paths: List[str] = Field(default_factory=list)
    script_editable: Optional[bool] = None
    audio_locked: Optional[bool] = None
    video_intent: Optional[VideoIntent] = None
    explicit_language: Optional[str] = None
    work_dir: Optional[str] = None
    extract_pdf_images: bool = True
    max_keyframes: int = 6
    max_folder_depth: int = 3
    max_folder_files: int = 200


class IngestionResult(BaseModel):
    """Normalized output payload consumed by StoryArchitect and production agents."""

    modality: InputModality
    target_language: str = "english"
    script_editable: bool = True
    audio_locked: bool = False
    user_prompt: str = ""
    verbatim_text: Optional[str] = None
    audio: Optional[IngestedAudio] = None
    video: Optional[IngestedVideo] = None
    native_documents: List[NativeDocumentAttachment] = Field(default_factory=list)
    parsed_documents: List[ParsedDocument] = Field(default_factory=list)
    visual_references: List[str] = Field(default_factory=list)
    folder_inventories: List[Dict[str, Any]] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)

    def build_gemini_contents(
        self,
        instruction: Optional[str] = None,
        client: Any = None,
    ) -> List[Any]:
        """Builds multimodal Gemini ``contents`` with native PDF Parts intact."""
        parts: List[Any] = []
        if instruction:
            parts.append(instruction)
        if self.user_prompt:
            parts.append(f"User Request:\n{self.user_prompt}")
        if self.verbatim_text:
            parts.append(f"Verbatim Script (DO NOT EDIT):\n{self.verbatim_text}")
        for doc in self.parsed_documents:
            parts.append(f"Document ({doc.filename}):\n{doc.text}")
        for native_doc in self.native_documents:
            parts.append(native_doc.to_genai_part(client=client))
        return parts


# ---------------------------------------------------------------------------
# Language & Intent Detection Helpers
# ---------------------------------------------------------------------------

def detect_target_language(
    text: str,
    explicit_language: Optional[str] = None,
    default: str = "english",
) -> str:
    """Detects an explicitly requested output language via ``core.config.resolve_target_language``.

    Delegates directly to the shared ``core.config`` implementation so ISO codes
    (e.g. ``mr``/``hi``), non-ASCII Indic/global scripts (e.g. Devanagari), and
    false-positive guards stay unified across the entire codebase.
    """
    return resolve_target_language(
        user_instruction=text,
        explicit_target=explicit_language,
        default_language=default,
    )


def detect_verbatim_intent(text: str) -> bool:
    """Returns True if prompt text requests strict verbatim script preservation."""
    if not text:
        return False
    return bool(_VERBATIM_PATTERNS.search(text))


def detect_video_intent(
    user_prompt: str,
    target_language: str,
    explicit_intent: Optional[VideoIntent] = None,
) -> VideoIntent:
    """Determines whether an existing video is meant for translation or keyframes."""
    if explicit_intent is not None:
        return explicit_intent
    if target_language != "english" or _VIDEO_TRANSLATE_PATTERNS.search(user_prompt or ""):
        return VideoIntent.TRANSLATE
    return VideoIntent.REFERENCE_KEYFRAMES


# ---------------------------------------------------------------------------
# Media & Document Helpers
# ---------------------------------------------------------------------------

def _safe_stem(file_path: str, max_len: int = 32) -> str:
    stem = os.path.splitext(os.path.basename(file_path))[0]
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_")
    return (cleaned or "asset")[:max_len]


def _resolve_work_dir(explicit_work_dir: Optional[str]) -> str:
    if explicit_work_dir:
        os.makedirs(explicit_work_dir, exist_ok=True)
        return os.path.abspath(explicit_work_dir)
    try:
        from core.run_context import get_current_run_context

        ctx = get_current_run_context()
        if ctx is not None:
            ctx.ensure_dirs()
            return os.path.abspath(str(ctx.work_dir))
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    fallback = os.path.abspath(os.path.join("output", "ingestion_work"))
    os.makedirs(fallback, exist_ok=True)
    return fallback


def measure_audio_duration(audio_path: str) -> float:
    """Measures audio duration in seconds via wave header or ffprobe."""
    if not os.path.isfile(audio_path):
        return 0.0
    try:
        with wave.open(audio_path, "rb") as wav_file:
            rate = wav_file.getframerate()
            if rate > 0:
                return float(wav_file.getnframes()) / float(rate)
    except Exception:  # pylint: disable=broad-exception-caught
        pass

    try:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            audio_path,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=15)
        raw = proc.stdout.strip()
        return float(raw) if raw and raw != "N/A" else 0.0
    except Exception:  # pylint: disable=broad-exception-caught
        return 0.0


def normalize_audio_loudnorm(audio_path: str, work_dir: str) -> Tuple[str, bool]:
    """Loudness-normalizes a user audio track via ffmpeg ``loudnorm``.

    Writes to a collision-free WAV file inside ``work_dir`` so the original
    user audio file is never mutated on disk.
    """
    os.makedirs(work_dir, exist_ok=True)
    out_name = f"norm_audio_{_safe_stem(audio_path)}_{uuid.uuid4().hex[:8]}.wav"
    out_path = os.path.abspath(os.path.join(work_dir, out_name))

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        audio_path,
        "-af",
        LOUDNORM_FILTER,
        "-ar",
        "24000",
        "-ac",
        "1",
        out_path,
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120)
        if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
            return out_path, True
    except (subprocess.SubprocessError, OSError) as exc:
        logger.warning("ffmpeg loudnorm failed for %s (%s); keeping original audio.", audio_path, exc)

    return os.path.abspath(audio_path), False


def _parse_timestamp_sec(value: Any, default: float = 0.0) -> float:
    """Parses numeric seconds or protobuf duration strings (e.g. ``'3.240s'``)."""
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text.endswith("s"):
        text = text[:-1].strip()
    try:
        return float(text)
    except ValueError:
        return default


def _word_start_end(item: Dict[str, Any], fallback: float = 0.0) -> Tuple[float, float]:
    """Reads start/end seconds from either float keys or gemini-transcribe-1 offset keys."""
    raw_start = item.get("start") if "start" in item else item.get("start_offset")
    start_sec = _parse_timestamp_sec(raw_start, default=fallback)
    raw_end = item.get("end") if "end" in item else item.get("end_offset")
    end_sec = _parse_timestamp_sec(raw_end, default=start_sec)
    return start_sec, end_sec


def _flush_word_beat(
    beats: List[AudioBeat],
    current_words: List[Dict[str, Any]],
) -> None:
    if not current_words:
        return
    start_sec, _ = _word_start_end(current_words[0], fallback=0.0)
    _, end_sec = _word_start_end(current_words[-1], fallback=start_sec)
    text = " ".join(str(w.get("word", "")).strip() for w in current_words).strip()
    if text:
        beats.append(
            AudioBeat(
                index=len(beats) + 1,
                start_sec=round(start_sec, 3),
                end_sec=round(end_sec, 3),
                text=text,
                words=list(current_words),
            )
        )


def segment_transcript_into_beats(
    transcript_data: Dict[str, Any],
    duration_sec: float = 0.0,
    target_beat_sec: float = 10.0,
    max_beat_sec: float = 16.0,
) -> Tuple[List[AudioBeat], str]:
    """Groups transcription output into clean timed beats for storyboard sync.

    Supports three transcript shapes:
    1. Word-level timestamps (``words`` list with ``word``, ``start``, ``end``)
    2. Segment-level timestamps (``segments`` list with ``text``, ``start``, ``end``)
    3. Plain ``text`` fallback distributed proportionally over ``duration_sec``
    """
    words = transcript_data.get("words") or []
    segments = transcript_data.get("segments") or []
    full_text = str(transcript_data.get("text") or "").strip()

    beats: List[AudioBeat] = []

    if words:
        current: List[Dict[str, Any]] = []
        for idx, item in enumerate(words):
            word_str = str(item.get("word", "")).strip()
            if not word_str:
                continue
            current.append(item)
            beat_start, _ = _word_start_end(current[0], fallback=0.0)
            _, word_end = _word_start_end(item, fallback=beat_start)
            elapsed = word_end - beat_start

            next_gap = 0.0
            if idx + 1 < len(words):
                next_start, _ = _word_start_end(words[idx + 1], fallback=word_end)
                next_gap = max(0.0, next_start - word_end)

            ends_sentence = word_str.endswith((".", "?", "!", "।"))
            should_split = (
                elapsed >= max_beat_sec
                or (elapsed >= target_beat_sec and (ends_sentence or next_gap >= 0.5))
            )
            if should_split:
                _flush_word_beat(beats, current)
                current = []

        _flush_word_beat(beats, current)
        if not full_text:
            full_text = " ".join(b.text for b in beats)
        return beats, full_text

    if segments:
        for seg in segments:
            seg_text = str(seg.get("text", "")).strip()
            if not seg_text:
                continue
            beats.append(
                AudioBeat(
                    index=len(beats) + 1,
                    start_sec=round(float(seg.get("start", 0.0)), 3),
                    end_sec=round(float(seg.get("end", 0.0)), 3),
                    text=seg_text,
                )
            )
        if not full_text:
            full_text = " ".join(b.text for b in beats)
        return beats, full_text

    if full_text:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", full_text) if s.strip()]
        if not sentences:
            sentences = [full_text]
        total_chars = max(1, sum(len(s) for s in sentences))
        cursor = 0.0
        for sentence in sentences:
            share = (len(sentence) / total_chars) * duration_sec if duration_sec > 0 else target_beat_sec
            end_sec = cursor + share
            beats.append(
                AudioBeat(
                    index=len(beats) + 1,
                    start_sec=round(cursor, 3),
                    end_sec=round(end_sec, 3),
                    text=sentence,
                )
            )
            cursor = end_sec

    return beats, full_text


def probe_video_metadata(video_path: str) -> Dict[str, Any]:
    """Inspects video duration, dimensions, fps, and audio presence via ffprobe."""
    meta: Dict[str, Any] = {
        "duration_sec": 0.0,
        "width": 0,
        "height": 0,
        "fps": 0.0,
        "has_audio": False,
    }
    if not os.path.isfile(video_path):
        return meta

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        video_path,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=20)
        payload = json.loads(proc.stdout)
    except (subprocess.SubprocessError, OSError, json.JSONDecodeError) as exc:
        logger.warning("ffprobe failed for %s: %s", video_path, exc)
        return meta

    fmt = payload.get("format") or {}
    if fmt.get("duration") not in (None, "N/A"):
        try:
            meta["duration_sec"] = float(fmt["duration"])
        except (TypeError, ValueError):
            pass

    for stream in payload.get("streams") or []:
        codec_type = stream.get("codec_type")
        if codec_type == "audio":
            meta["has_audio"] = True
        elif codec_type == "video" and meta["width"] == 0:
            meta["width"] = int(stream.get("width") or 0)
            meta["height"] = int(stream.get("height") or 0)
            fps_str = str(stream.get("r_frame_rate") or "0/1")
            if "/" in fps_str:
                num_s, den_s = fps_str.split("/", 1)
                try:
                    num_v, den_v = float(num_s), float(den_s)
                    if den_v > 0:
                        meta["fps"] = round(num_v / den_v, 3)
                except ValueError:
                    pass
    return meta


def extract_video_audio_track(video_path: str, work_dir: str) -> Optional[str]:
    """Extracts a clean mono 24kHz WAV audio track from an existing video."""
    os.makedirs(work_dir, exist_ok=True)
    out_name = f"video_audio_{_safe_stem(video_path)}_{uuid.uuid4().hex[:8]}.wav"
    out_path = os.path.abspath(os.path.join(work_dir, out_name))
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        video_path,
        "-vn",
        "-ar",
        "24000",
        "-ac",
        "1",
        out_path,
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120)
        if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
            return out_path
    except (subprocess.SubprocessError, OSError) as exc:
        logger.warning("Failed extracting audio from video %s: %s", video_path, exc)
    return None


def extract_video_keyframes(
    video_path: str,
    work_dir: str,
    duration_sec: float,
    max_keyframes: int = 6,
) -> List[str]:
    """Extracts evenly spaced PNG reference keyframes from an existing video."""
    os.makedirs(work_dir, exist_ok=True)
    count = max(1, int(max_keyframes))
    stem = _safe_stem(video_path)
    run_tag = uuid.uuid4().hex[:8]

    if duration_sec <= 0.5:
        timestamps = [0.0]
    elif count == 1:
        timestamps = [duration_sec * 0.5]
    else:
        start_t = duration_sec * 0.05
        end_t = duration_sec * 0.95
        step = (end_t - start_t) / float(count - 1)
        timestamps = [round(start_t + i * step, 3) for i in range(count)]

    extracted: List[str] = []
    for idx, ts in enumerate(timestamps, start=1):
        out_name = f"keyframe_{stem}_{run_tag}_{idx:02d}.png"
        out_path = os.path.abspath(os.path.join(work_dir, out_name))
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{ts:.3f}",
            "-i",
            video_path,
            "-frames:v",
            "1",
            out_path,
        ]
        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
            if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
                extracted.append(out_path)
        except (subprocess.SubprocessError, OSError) as exc:
            logger.warning("Keyframe extraction failed at %.2fs for %s: %s", ts, video_path, exc)

    return extracted


def extract_pdf_embedded_images(
    pdf_path: str,
    work_dir: str,
    min_dim: int = DEFAULT_MIN_EMBEDDED_IMAGE_DIM,
    max_images: int = 12,
) -> Tuple[Optional[int], List[str]]:
    """Uses PyMuPDF strictly to extract embedded raster images for visual refs.

    Never performs general lossy text scraping. Filters out tiny icons smaller
    than ``min_dim`` pixels on either side.
    """
    try:
        import fitz  # pylint: disable=import-outside-toplevel
    except ImportError:
        logger.warning("PyMuPDF (fitz) unavailable; skipping embedded PDF image extraction.")
        return None, []

    os.makedirs(work_dir, exist_ok=True)
    stem = _safe_stem(pdf_path)
    extracted: List[str] = []
    seen_xrefs: set[int] = set()
    page_count: Optional[int] = None

    try:
        with fitz.open(pdf_path) as doc:
            page_count = len(doc)
            for page_idx, page in enumerate(doc, start=1):
                for img_info in page.get_images(full=True):
                    if len(extracted) >= max_images:
                        return page_count, extracted
                    xref = img_info[0]
                    if xref in seen_xrefs:
                        continue
                    seen_xrefs.add(xref)
                    base_img = doc.extract_image(xref)
                    width = int(base_img.get("width") or 0)
                    height = int(base_img.get("height") or 0)
                    raw_bytes = base_img.get("image") or b""
                    if width < min_dim or height < min_dim or not raw_bytes:
                        continue
                    ext = str(base_img.get("ext") or "png").lower()
                    if ext == "jpeg":
                        ext = "jpg"
                    out_name = f"pdf_img_{stem}_p{page_idx}_{uuid.uuid4().hex[:8]}.{ext}"
                    out_path = os.path.abspath(os.path.join(work_dir, out_name))
                    with open(out_path, "wb") as handle:
                        handle.write(raw_bytes)
                    extracted.append(out_path)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("PyMuPDF embedded image extraction failed for %s: %s", pdf_path, exc)

    return page_count, extracted


def extract_pdf_verbatim_text(pdf_path: str) -> str:
    """Extracts exact text from a PDF ONLY for strict verbatim mode (script_editable=False)."""
    try:
        import fitz  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
        raise RuntimeError("PyMuPDF (fitz) is required for verbatim PDF text slicing.") from exc

    with fitz.open(pdf_path) as doc:
        pages_text = [page.get_text("text").strip() for page in doc]
    return "\n\n".join(text for text in pages_text if text)


def extract_docx_document(
    docx_path: str,
    work_dir: str,
    extract_images: bool = True,
    min_dim: int = DEFAULT_MIN_EMBEDDED_IMAGE_DIM,
) -> ParsedDocument:
    """Parses a .docx file cleanly using python-docx and extracts valid embedded media."""
    try:
        import docx  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
        raise RuntimeError("python-docx is required to ingest .docx files.") from exc

    document = docx.Document(docx_path)
    blocks: List[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            blocks.append(text)

    for table in document.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                blocks.append(" | ".join(row_cells))

    full_text = "\n".join(blocks)
    extracted_images: List[str] = []

    if extract_images:
        os.makedirs(work_dir, exist_ok=True)
        stem = _safe_stem(docx_path)
        try:
            with zipfile.ZipFile(docx_path, "r") as archive:
                for member in sorted(archive.namelist()):
                    if not member.startswith("word/media/"):
                        continue
                    ext = os.path.splitext(member)[1].lower()
                    if ext not in IMAGE_EXTENSIONS:
                        continue
                    raw = archive.read(member)
                    try:
                        with Image.open(io.BytesIO(raw)) as pil_img:
                            width, height = pil_img.size
                    except Exception:  # pylint: disable=broad-exception-caught
                        continue
                    if width < min_dim or height < min_dim:
                        continue
                    out_name = f"docx_img_{stem}_{uuid.uuid4().hex[:8]}{ext}"
                    out_path = os.path.abspath(os.path.join(work_dir, out_name))
                    with open(out_path, "wb") as handle:
                        handle.write(raw)
                    extracted_images.append(out_path)
        except (zipfile.BadZipFile, OSError) as exc:
            logger.warning("Could not inspect embedded media in %s: %s", docx_path, exc)

    return ParsedDocument(
        path=os.path.abspath(docx_path),
        filename=os.path.basename(docx_path),
        extension=".docx",
        text=full_text,
        char_count=len(full_text),
        extracted_image_paths=extracted_images,
    )


# ---------------------------------------------------------------------------
# Main Ingestion Service
# ---------------------------------------------------------------------------

class InputIngestionService:
    """Orchestrates multimodal ingestion across all 6 Storyboard AI v2 modalities."""

    def __init__(self, default_work_dir: Optional[str] = None) -> None:
        self.default_work_dir = default_work_dir

    def ingest(
        self,
        request: IngestionRequest,
        transcribe_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
    ) -> IngestionResult:
        """Ingests text, scripts, audio, video, documents, and local folders cleanly."""
        work_dir = _resolve_work_dir(request.work_dir or self.default_work_dir)
        target_language = detect_target_language(
            request.user_prompt,
            explicit_language=request.explicit_language,
        )
        warnings: List[str] = []

        # 1. Resolve folders (explicit + paths referenced in prompt)
        all_folders: List[str] = []
        seen_folders: set[str] = set()
        for candidate in list(request.folder_paths) + extract_folder_paths_from_text(request.user_prompt):
            if candidate and os.path.isdir(candidate):
                abs_folder = os.path.abspath(candidate)
                key = os.path.normcase(abs_folder)
                if key not in seen_folders:
                    seen_folders.add(key)
                    all_folders.append(abs_folder)

        folder_inventories: List[Dict[str, Any]] = []
        collected_files: List[str] = []
        seen_files: set[str] = set()

        def _register_file(path_str: str) -> None:
            if not path_str:
                return
            abs_p = os.path.abspath(path_str)
            if not os.path.isfile(abs_p):
                warnings.append(f"Input file not found: {path_str}")
                return
            key = os.path.normcase(abs_p)
            if key not in seen_files:
                seen_files.add(key)
                collected_files.append(abs_p)

        for file_path in request.file_paths:
            if os.path.isdir(file_path):
                abs_dir = os.path.abspath(file_path)
                key = os.path.normcase(abs_dir)
                if key not in seen_folders:
                    seen_folders.add(key)
                    all_folders.append(abs_dir)
            else:
                _register_file(file_path)

        for folder in all_folders:
            inventory = scan_local_assets_fn(
                folder,
                max_depth=request.max_folder_depth,
                max_files=request.max_folder_files,
            )
            folder_inventories.append(inventory)
            if inventory.get("status") != "SUCCESS":
                warnings.append(str(inventory.get("error", f"Failed scanning {folder}")))
                continue
            for bucket_key in ("images", "documents", "audio_files", "video_files"):
                for item in inventory.get(bucket_key, []):
                    _register_file(item["path"])

        # 2. Categorize discovered files
        categorized = self._categorize_files(collected_files)
        has_audio = bool(categorized["audio"])
        has_video = bool(categorized["video"])

        # 3. Resolve locks (audio_locked & script_editable)
        audio_locked = (
            request.audio_locked if request.audio_locked is not None else has_audio
        )
        if request.script_editable is not None:
            script_editable = request.script_editable
        elif audio_locked or detect_verbatim_intent(request.user_prompt):
            script_editable = False
        else:
            script_editable = True

        # 4. Ingest documents & images
        visual_refs: List[str] = list(categorized["images"])
        native_docs = self._ingest_pdfs(
            categorized["pdfs"],
            work_dir=work_dir,
            extract_images=request.extract_pdf_images,
            extract_verbatim=not script_editable,
            visual_refs=visual_refs,
            warnings=warnings,
        )
        parsed_docs = self._ingest_parsed_docs(
            categorized["docx"],
            categorized["text"],
            work_dir=work_dir,
            extract_images=request.extract_pdf_images,
            visual_refs=visual_refs,
            warnings=warnings,
        )

        # 5. Ingest user audio (if provided)
        ingested_audio = None
        if has_audio:
            ingested_audio = self._ingest_audio(
                categorized["audio"][0],
                work_dir=work_dir,
                transcribe_fn=transcribe_fn,
                warnings=warnings,
            )

        # 6. Ingest existing video (if provided)
        ingested_video = None
        if has_video:
            ingested_video = self._ingest_video(
                categorized["video"][0],
                user_prompt=request.user_prompt,
                target_language=target_language,
                explicit_intent=request.video_intent,
                work_dir=work_dir,
                max_keyframes=request.max_keyframes,
                visual_refs=visual_refs,
            )

        # 7. Resolve verbatim text payload when script_editable is False
        verbatim_text = self._assemble_verbatim_text(
            script_editable=script_editable,
            user_prompt=request.user_prompt,
            parsed_docs=parsed_docs,
            native_docs=native_docs,
            ingested_audio=ingested_audio,
        )

        # 8. Classify modality cleanly
        modality = self._classify_modality(
            has_folders=bool(all_folders),
            has_audio=has_audio,
            has_video=has_video,
            has_prompt=bool(request.user_prompt and request.user_prompt.strip()),
            script_editable=script_editable,
            has_multiple_asset_types=(
                sum(
                    bool(categorized[k])
                    for k in ("images", "pdfs", "docx", "text", "audio", "video")
                )
                >= 2
            ),
        )

        return IngestionResult(
            modality=modality,
            target_language=target_language,
            script_editable=script_editable,
            audio_locked=audio_locked,
            user_prompt=request.user_prompt,
            verbatim_text=verbatim_text,
            audio=ingested_audio,
            video=ingested_video,
            native_documents=native_docs,
            parsed_documents=parsed_docs,
            visual_references=self._dedupe_paths(visual_refs),
            folder_inventories=folder_inventories,
            warnings=warnings,
        )

    @staticmethod
    def _categorize_files(file_paths: List[str]) -> Dict[str, List[str]]:
        buckets: Dict[str, List[str]] = {
            "images": [],
            "pdfs": [],
            "docx": [],
            "text": [],
            "audio": [],
            "video": [],
        }
        for path in file_paths:
            ext = os.path.splitext(path)[1].lower()
            if ext in IMAGE_EXTENSIONS:
                buckets["images"].append(path)
            elif ext in PDF_EXTENSIONS:
                buckets["pdfs"].append(path)
            elif ext in DOCX_EXTENSIONS:
                buckets["docx"].append(path)
            elif ext in DOC_EXTENSIONS:
                buckets["text"].append(path)
            elif ext in AUDIO_EXTENSIONS:
                buckets["audio"].append(path)
            elif ext in VIDEO_EXTENSIONS:
                buckets["video"].append(path)
        return buckets

    @staticmethod
    def _ingest_pdfs(
        pdf_paths: List[str],
        work_dir: str,
        extract_images: bool,
        extract_verbatim: bool,
        visual_refs: List[str],
        warnings: List[str],
    ) -> List[NativeDocumentAttachment]:
        attachments: List[NativeDocumentAttachment] = []
        for pdf_path in pdf_paths:
            page_count: Optional[int] = None
            extracted_imgs: List[str] = []
            if extract_images:
                page_count, extracted_imgs = extract_pdf_embedded_images(pdf_path, work_dir)
                visual_refs.extend(extracted_imgs)

            verbatim_text: Optional[str] = None
            if extract_verbatim:
                try:
                    verbatim_text = extract_pdf_verbatim_text(pdf_path)
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    warnings.append(f"Verbatim PDF slicing failed for {pdf_path}: {exc}")

            attachments.append(
                NativeDocumentAttachment(
                    path=pdf_path,
                    filename=os.path.basename(pdf_path),
                    mime_type="application/pdf",
                    size_bytes=os.path.getsize(pdf_path),
                    page_count=page_count,
                    extracted_image_paths=extracted_imgs,
                    verbatim_text=verbatim_text,
                )
            )
        return attachments

    @staticmethod
    def _ingest_parsed_docs(
        docx_paths: List[str],
        text_paths: List[str],
        work_dir: str,
        extract_images: bool,
        visual_refs: List[str],
        warnings: List[str],
    ) -> List[ParsedDocument]:
        docs: List[ParsedDocument] = []
        for docx_path in docx_paths:
            try:
                parsed = extract_docx_document(
                    docx_path,
                    work_dir=work_dir,
                    extract_images=extract_images,
                )
                docs.append(parsed)
                visual_refs.extend(parsed.extracted_image_paths)
            except Exception as exc:  # pylint: disable=broad-exception-caught
                warnings.append(f"Failed parsing DOCX '{docx_path}': {exc}")

        for text_path in text_paths:
            try:
                with open(text_path, "r", encoding="utf-8", errors="replace") as handle:
                    content = handle.read()
                docs.append(
                    ParsedDocument(
                        path=text_path,
                        filename=os.path.basename(text_path),
                        extension=os.path.splitext(text_path)[1].lower(),
                        text=content,
                        char_count=len(content),
                    )
                )
            except OSError as exc:
                warnings.append(f"Failed reading text document '{text_path}': {exc}")
        return docs

    @staticmethod
    def _ingest_audio(
        audio_path: str,
        work_dir: str,
        transcribe_fn: Optional[Callable[[str], Dict[str, Any]]],
        warnings: List[str],
    ) -> IngestedAudio:
        normalized_path, loudnorm_ok = normalize_audio_loudnorm(audio_path, work_dir)
        duration = measure_audio_duration(normalized_path) or measure_audio_duration(audio_path)

        beats: List[AudioBeat] = []
        transcript_text = ""
        needs_transcription = transcribe_fn is None

        if transcribe_fn is not None:
            try:
                transcript_data = transcribe_fn(normalized_path) or {}
                beats, transcript_text = segment_transcript_into_beats(
                    transcript_data,
                    duration_sec=duration,
                )
            except Exception as exc:  # pylint: disable=broad-exception-caught
                warnings.append(f"Audio transcription callback failed: {exc}")
                needs_transcription = True

        return IngestedAudio(
            original_path=os.path.abspath(audio_path),
            normalized_path=normalized_path,
            duration_sec=round(duration, 3),
            loudnorm_applied=loudnorm_ok,
            beats=beats,
            transcript_text=transcript_text,
            needs_transcription=needs_transcription,
        )

    @staticmethod
    def _ingest_video(
        video_path: str,
        user_prompt: str,
        target_language: str,
        explicit_intent: Optional[VideoIntent],
        work_dir: str,
        max_keyframes: int,
        visual_refs: List[str],
    ) -> IngestedVideo:
        meta = probe_video_metadata(video_path)
        intent = detect_video_intent(user_prompt, target_language, explicit_intent)

        extracted_audio: Optional[str] = None
        keyframes: List[str] = []

        if intent == VideoIntent.TRANSLATE:
            if meta["has_audio"]:
                extracted_audio = extract_video_audio_track(video_path, work_dir)
        else:
            keyframes = extract_video_keyframes(
                video_path,
                work_dir=work_dir,
                duration_sec=meta["duration_sec"],
                max_keyframes=max_keyframes,
            )
            visual_refs.extend(keyframes)

        return IngestedVideo(
            source_path=os.path.abspath(video_path),
            intent=intent,
            duration_sec=round(float(meta["duration_sec"]), 3),
            width=int(meta["width"]),
            height=int(meta["height"]),
            fps=float(meta["fps"]),
            has_audio=bool(meta["has_audio"]),
            extracted_audio_path=extracted_audio,
            keyframe_paths=keyframes,
        )

    @staticmethod
    def _assemble_verbatim_text(
        script_editable: bool,
        user_prompt: str,
        parsed_docs: List[ParsedDocument],
        native_docs: List[NativeDocumentAttachment],
        ingested_audio: Optional[IngestedAudio],
    ) -> Optional[str]:
        if script_editable:
            return None
        if ingested_audio and ingested_audio.transcript_text:
            return ingested_audio.transcript_text
        if parsed_docs:
            return "\n\n".join(doc.text for doc in parsed_docs if doc.text)
        pdf_verbatim = [doc.verbatim_text for doc in native_docs if doc.verbatim_text]
        if pdf_verbatim:
            return "\n\n".join(pdf_verbatim)
        return user_prompt.strip() or None

    @staticmethod
    def _classify_modality(
        has_folders: bool,
        has_audio: bool,
        has_video: bool,
        has_prompt: bool,
        script_editable: bool,
        has_multiple_asset_types: bool,
    ) -> InputModality:
        if has_folders or has_multiple_asset_types:
            return InputModality.MIXED_LOCAL_FOLDER
        if has_audio:
            return (
                InputModality.AUDIO_PLUS_INSTRUCTIONS
                if has_prompt
                else InputModality.USER_AUDIO
            )
        if has_video:
            return InputModality.EXISTING_VIDEO
        if not script_editable:
            return InputModality.VERBATIM_SCRIPT
        return InputModality.TEXT_TOPIC

    @staticmethod
    def _dedupe_paths(paths: List[str]) -> List[str]:
        seen: set[str] = set()
        result: List[str] = []
        for path in paths:
            abs_p = os.path.abspath(path)
            key = os.path.normcase(abs_p)
            if key not in seen:
                seen.add(key)
                result.append(abs_p)
        return result
