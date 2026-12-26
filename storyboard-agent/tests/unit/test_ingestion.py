"""Offline unit tests for multimodal InputIngestionService and local_assets_tool.

Covers all 6 input modalities, native PDF attachment policy (no lossy text
scraping for general reading, surgical PyMuPDF image extraction & verbatim
slicing), python-docx parsing, ffmpeg loudnorm audio normalization + beat
segmentation, video translation vs reference keyframe modes, safe bounded folder
traversal, and dynamic target language detection.

ZERO live API calls ($0.00 spend).
"""
from __future__ import annotations

import io
import json
import os
import struct
import subprocess
import wave
from pathlib import Path
from typing import Any, Dict, List, cast
from unittest.mock import MagicMock, patch

import docx
import fitz
import pytest
from PIL import Image

from core.ingestion import (
    IngestionRequest,
    InputIngestionService,
    InputModality,
    VideoIntent,
    detect_target_language,
    segment_transcript_into_beats,
)
from tools.local_assets_tool import (
    extract_folder_paths_from_text,
    load_local_asset_fn,
    scan_local_assets_fn,
)


def _create_png_bytes(width: int, height: int, color: tuple[int, int, int] = (40, 110, 200)) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _create_wav_file(path: Path, duration_sec: float = 1.5, sample_rate: int = 16000) -> Path:
    n_frames = int(duration_sec * sample_rate)
    wav_writer = cast(wave.Wave_write, wave.open(str(path), "wb"))
    with wav_writer:
        wav_writer.setnchannels(1)
        wav_writer.setsampwidth(2)
        wav_writer.setframerate(sample_rate)
        wav_writer.writeframes(struct.pack("<" + "h" * n_frames, *([0] * n_frames)))
    return path


def _create_pdf_with_images(path: Path) -> Path:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 72), "Exact Historical Chronicle of Srirangapatna 1799.", fontsize=14)
    # Valid embedded visual reference (320x240 >= 200px)
    large_png = _create_png_bytes(320, 240, (200, 90, 40))
    page.insert_image(fitz.Rect(72, 120, 392, 360), stream=large_png)
    # Tiny decorative icon (64x64 < 200px) — should be skipped!
    tiny_png = _create_png_bytes(64, 64, (10, 10, 10))
    page.insert_image(fitz.Rect(72, 400, 136, 464), stream=tiny_png)
    doc.save(str(path))
    doc.close()
    return path


def _create_docx_with_table_and_image(path: Path, tmp_path: Path) -> Path:
    document = docx.Document()
    document.add_paragraph("Opening scene: Monsoon clouds gather over Mysore.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Year"
    table.cell(0, 1).text = "Event"
    table.cell(1, 0).text = "1799"
    table.cell(1, 1).text = "Siege of Srirangapatna"

    img_path = tmp_path / "embedded_docx_photo.png"
    img_path.write_bytes(_create_png_bytes(260, 220, (30, 150, 80)))
    document.add_picture(str(img_path))
    document.save(str(path))
    return path


# ---------------------------------------------------------------------------
# 1. Dynamic Target Language Helper Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("", "english"),
        ("Tell the dramatic story of Tipu Sultan", "english"),
        ("Tell the story of the French Revolution", "english"),
        ("The defeat of the Spanish Armada in 1588", "english"),
        ("Biography of a German physicist in the 1920s", "english"),
        ("The English East India Company and Mysore", "english"),
        ("Documentary on the war in French Indochina", "english"),
        ("Einstein's letter to German scientists in 1939", "english"),
        ("Tell the story of the French Revolution in Hindi", "hindi"),
        ("Create a storyboard about Shivaji Maharaj in Marathi", "marathi"),
        ("Explain quantum entanglement in Spanish please", "spanish"),
        ("Translate this video into Tamil", "tamil"),
        ("Dub this documentary to Japanese", "japanese"),
        ("Language: Telugu", "telugu"),
        ("Generate a Bengali narration about Rabindranath Tagore", "bengali"),
        ("Hindi mein banao ek kahani", "hindi"),
        ("Produce a French version of this history clip", "french"),
        ("मराठी भाषेत कथा सांगा", "marathi"),
        ("हिंदी में कहानी बनाइए", "hindi"),
    ],
)
def test_detect_target_language_behavioral_cases(prompt: str, expected: str) -> None:
    assert detect_target_language(prompt) == expected


def test_detect_target_language_explicit_override_and_iso_codes() -> None:
    assert detect_target_language("Tell a story in Hindi", explicit_language="Marathi") == "marathi"
    assert detect_target_language("Anything", explicit_language="Español") == "spanish"
    assert detect_target_language("Anything", explicit_language="mr") == "marathi"
    assert detect_target_language("Anything", explicit_language="hi") == "hindi"
    assert detect_target_language("Anything", explicit_language="hinglish") == "hindi"


# ---------------------------------------------------------------------------
# 2. Modalities 1 & 2: Text/Topic & Verbatim Script
# ---------------------------------------------------------------------------

def test_ingest_modality_1_text_topic(tmp_path: Path) -> None:
    service = InputIngestionService(default_work_dir=str(tmp_path / "work"))
    res = service.ingest(
        IngestionRequest(user_prompt="Create a 2-scene whiteboard story on the Rocketry of Mysore")
    )

    assert res.modality == InputModality.TEXT_TOPIC
    assert res.script_editable is True
    assert res.audio_locked is False
    assert res.target_language == "english"
    assert res.verbatim_text is None


def test_ingest_modality_2_verbatim_script_preserves_exact_text(tmp_path: Path) -> None:
    exact_script = (
        "On May 4, 1799, at precisely 1:30 PM, the storming columns crossed the Kaveri river.\n"
        "Every single word of this historical dispatch must remain completely unchanged."
    )
    script_file = tmp_path / "news_dispatch.txt"
    script_file.write_text(exact_script, encoding="utf-8")

    service = InputIngestionService(default_work_dir=str(tmp_path / "work"))
    res = service.ingest(
        IngestionRequest(
            user_prompt="Keep this news article verbatim word-for-word.",
            file_paths=[str(script_file)],
        )
    )

    assert res.modality == InputModality.VERBATIM_SCRIPT
    assert res.script_editable is False
    assert res.audio_locked is False
    assert res.verbatim_text == exact_script


# ---------------------------------------------------------------------------
# 3. Modalities 3 & 4: User Audio & Audio + Instructions
# ---------------------------------------------------------------------------

def test_ingest_modality_3_user_audio_loudnorm_and_beats(tmp_path: Path) -> None:
    raw_wav = _create_wav_file(tmp_path / "narrator.wav", duration_sec=14.0)
    work_dir = tmp_path / "work"

    def fake_subprocess_run(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess:
        if cmd and cmd[0] == "ffmpeg":
            # Verify loudnorm filter is requested and produce output wav
            assert "-af" in cmd
            af_val = cmd[cmd.index("-af") + 1]
            assert "loudnorm" in af_val
            out_wav = Path(cmd[-1])
            _create_wav_file(out_wav, duration_sec=14.0)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="14.0\n", stderr="")

    def fake_transcribe(audio_path: str) -> Dict[str, Any]:
        assert os.path.isfile(audio_path)
        return {
            "words": [
                {"word": "In", "start": 0.0, "end": 0.4},
                {"word": "the", "start": 0.4, "end": 0.7},
                {"word": "beginning,", "start": 0.7, "end": 1.5},
                {"word": "iron", "start": 1.5, "end": 2.2},
                {"word": "rockets", "start": 2.2, "end": 3.5},
                {"word": "lit", "start": 3.5, "end": 6.5},
                {"word": "the", "start": 6.5, "end": 8.0},
                {"word": "sky.", "start": 8.0, "end": 10.6},
                {"word": "Then", "start": 11.4, "end": 12.0},
                {"word": "peace", "start": 12.0, "end": 13.0},
                {"word": "returned.", "start": 13.0, "end": 14.0},
            ]
        }

    service = InputIngestionService(default_work_dir=str(work_dir))
    with patch("core.ingestion.subprocess.run", side_effect=fake_subprocess_run):
        res = service.ingest(
            IngestionRequest(file_paths=[str(raw_wav)]),
            transcribe_fn=fake_transcribe,
        )

    assert res.modality == InputModality.USER_AUDIO
    assert res.audio_locked is True
    assert res.script_editable is False
    assert res.audio is not None
    assert res.audio.loudnorm_applied is True
    assert res.audio.original_path != res.audio.normalized_path
    assert os.path.isfile(res.audio.normalized_path)
    assert res.audio.needs_transcription is False
    assert len(res.audio.beats) == 2
    assert res.audio.beats[0].text == "In the beginning, iron rockets lit the sky."
    assert res.audio.beats[1].text == "Then peace returned."
    assert res.verbatim_text == res.audio.transcript_text


def test_ingest_modality_4_audio_plus_instructions_without_transcribe_callback(tmp_path: Path) -> None:
    raw_wav = _create_wav_file(tmp_path / "voiceover.wav", duration_sec=6.0)
    work_dir = tmp_path / "work"

    with patch("core.ingestion.subprocess.run", side_effect=OSError("ffmpeg missing")):
        res = InputIngestionService(default_work_dir=str(work_dir)).ingest(
            IngestionRequest(
                user_prompt="Keep bright selective-color whiteboard art and make subtitles in Marathi",
                file_paths=[str(raw_wav)],
            )
        )

    assert res.modality == InputModality.AUDIO_PLUS_INSTRUCTIONS
    assert res.audio_locked is True
    assert res.script_editable is False
    assert res.target_language == "marathi"
    assert res.audio is not None
    # Graceful fallback to original audio when ffmpeg fails
    assert res.audio.loudnorm_applied is False
    assert res.audio.normalized_path == os.path.abspath(str(raw_wav))
    assert res.audio.needs_transcription is True


def test_segment_transcript_into_beats_handles_segments_and_plain_text() -> None:
    beats_seg, text_seg = segment_transcript_into_beats(
        {
            "segments": [
                {"start": 0.0, "end": 5.0, "text": "Beat one."},
                {"start": 5.0, "end": 10.5, "text": "Beat two."},
            ]
        }
    )
    assert len(beats_seg) == 2
    assert text_seg == "Beat one. Beat two."

    beats_plain, text_plain = segment_transcript_into_beats(
        {"text": "First sentence. Second sentence."},
        duration_sec=10.0,
    )
    assert len(beats_plain) == 2
    assert beats_plain[0].start_sec == 0.0
    assert beats_plain[-1].end_sec == pytest.approx(10.0, abs=0.05)
    assert text_plain == "First sentence. Second sentence."

    # gemini-transcribe-1 protobuf string offset format ("3.240s")
    beats_t1, text_t1 = segment_transcript_into_beats(
        {
            "words": [
                {"word": "Aurangzeb", "start_offset": "0.100s", "end_offset": "0.850s"},
                {"word": "1707.", "start_offset": "0.900s", "end_offset": "1.600s"},
            ]
        }
    )
    assert len(beats_t1) == 1
    assert beats_t1[0].start_sec == 0.1
    assert beats_t1[0].end_sec == 1.6
    assert text_t1 == "Aurangzeb 1707."


# ---------------------------------------------------------------------------
# 4. Modality 5: Existing Video (Translation vs Reference Keyframes)
# ---------------------------------------------------------------------------

def test_ingest_modality_5_video_translation_mode(tmp_path: Path) -> None:
    fake_video = tmp_path / "history_clip.mp4"
    fake_video.write_bytes(b"fake-mp4-container")
    work_dir = tmp_path / "work"

    ffprobe_json = json.dumps(
        {
            "format": {"duration": "42.5"},
            "streams": [
                {"codec_type": "video", "width": 1280, "height": 720, "r_frame_rate": "25/1"},
                {"codec_type": "audio"},
            ],
        }
    )

    def fake_run(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess:
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 0, stdout=ffprobe_json, stderr="")
        if cmd[0] == "ffmpeg":
            out_wav = Path(cmd[-1])
            _create_wav_file(out_wav, duration_sec=2.0)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    with patch("core.ingestion.subprocess.run", side_effect=fake_run):
        res = InputIngestionService(default_work_dir=str(work_dir)).ingest(
            IngestionRequest(
                user_prompt="Translate and dub this video into Hindi",
                file_paths=[str(fake_video)],
            )
        )

    assert res.modality == InputModality.EXISTING_VIDEO
    assert res.target_language == "hindi"
    assert res.video is not None
    assert res.video.intent == VideoIntent.TRANSLATE
    assert res.video.width == 1280
    assert res.video.height == 720
    assert res.video.fps == 25.0
    assert res.video.has_audio is True
    assert res.video.extracted_audio_path is not None
    assert os.path.isfile(res.video.extracted_audio_path)
    assert res.video.keyframe_paths == []


def test_ingest_modality_5_video_reference_keyframes_mode(tmp_path: Path) -> None:
    fake_video = tmp_path / "style_ref.mp4"
    fake_video.write_bytes(b"fake-mp4-container")
    work_dir = tmp_path / "work"

    ffprobe_json = json.dumps(
        {
            "format": {"duration": "30.0"},
            "streams": [
                {"codec_type": "video", "width": 1920, "height": 1080, "r_frame_rate": "30000/1001"},
            ],
        }
    )

    def fake_run(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess:
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 0, stdout=ffprobe_json, stderr="")
        if cmd[0] == "ffmpeg":
            Path(cmd[-1]).write_bytes(_create_png_bytes(320, 180))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    with patch("core.ingestion.subprocess.run", side_effect=fake_run):
        res = InputIngestionService(default_work_dir=str(work_dir)).ingest(
            IngestionRequest(
                user_prompt="Use the visual framing of this video as style inspiration",
                file_paths=[str(fake_video)],
                max_keyframes=4,
            )
        )

    assert res.modality == InputModality.EXISTING_VIDEO
    assert res.video is not None
    assert res.video.intent == VideoIntent.REFERENCE_KEYFRAMES
    assert len(res.video.keyframe_paths) == 4
    assert res.video.extracted_audio_path is None
    for keyframe in res.video.keyframe_paths:
        assert keyframe in res.visual_references


# ---------------------------------------------------------------------------
# 5. Native Multimodal PDF & python-docx Policy Tests
# ---------------------------------------------------------------------------

def test_pdf_attached_natively_without_lossy_scraping_and_extracts_large_images_only(
    tmp_path: Path,
) -> None:
    pdf_path = _create_pdf_with_images(tmp_path / "brief.pdf")
    work_dir = tmp_path / "work"

    res = InputIngestionService(default_work_dir=str(work_dir)).ingest(
        IngestionRequest(
            user_prompt="Build a 2-scene documentary from this PDF brief",
            file_paths=[str(pdf_path)],
        )
    )

    assert len(res.native_documents) == 1
    pdf_att = res.native_documents[0]
    assert pdf_att.mime_type == "application/pdf"
    assert pdf_att.page_count == 1
    # CRITICAL: general reading MUST NOT lossily text-scrape the PDF
    assert pdf_att.verbatim_text is None
    assert res.parsed_documents == []

    # PyMuPDF extracted ONLY the >=200px image (skipped the 64x64 tiny icon)
    assert len(pdf_att.extracted_image_paths) == 1
    assert pdf_att.extracted_image_paths[0] in res.visual_references

    # Native Gemini Part contains exact PDF bytes + application/pdf MIME
    genai_part = pdf_att.to_genai_part()
    assert genai_part.inline_data is not None
    assert genai_part.inline_data.mime_type == "application/pdf"
    assert genai_part.inline_data.data == pdf_path.read_bytes()

    # Large PDF (> inline limit) routes through client.files.upload
    mock_client = MagicMock()
    mock_client.files.upload.return_value = MagicMock(uri="https://generativelanguage.googleapis.com/v1beta/files/abc")
    uri_part = pdf_att.to_genai_part(client=mock_client, inline_max_bytes=10)
    mock_client.files.upload.assert_called_once()
    assert uri_part.file_data is not None
    assert uri_part.file_data.file_uri.endswith("/files/abc")
    assert uri_part.file_data.mime_type == "application/pdf"

    # build_gemini_contents preserves native PDF Part
    contents = res.build_gemini_contents(instruction="Plan the storyboard")
    assert len(contents) == 3  # instruction + prompt + native PDF part


def test_pdf_verbatim_mode_slices_exact_text_while_keeping_native_attachment(tmp_path: Path) -> None:
    pdf_path = _create_pdf_with_images(tmp_path / "verbatim.pdf")
    res = InputIngestionService(default_work_dir=str(tmp_path / "work")).ingest(
        IngestionRequest(
            user_prompt="Keep this PDF verbatim, do not edit any sentence.",
            file_paths=[str(pdf_path)],
            script_editable=False,
        )
    )

    assert res.script_editable is False
    assert len(res.native_documents) == 1
    assert res.native_documents[0].verbatim_text is not None
    assert "Srirangapatna 1799" in res.native_documents[0].verbatim_text
    assert res.verbatim_text is not None
    assert "Srirangapatna 1799" in (res.verbatim_text or "")


def test_docx_clean_parsing_paragraphs_tables_and_embedded_images(tmp_path: Path) -> None:
    docx_path = _create_docx_with_table_and_image(tmp_path / "story_brief.docx", tmp_path)
    res = InputIngestionService(default_work_dir=str(tmp_path / "work")).ingest(
        IngestionRequest(
            user_prompt="Turn this Word document into a storyboard",
            file_paths=[str(docx_path)],
        )
    )

    assert len(res.parsed_documents) == 1
    doc_item = res.parsed_documents[0]
    assert doc_item.extension == ".docx"
    assert "Monsoon clouds gather over Mysore" in doc_item.text
    assert "1799 | Siege of Srirangapatna" in doc_item.text
    assert len(doc_item.extracted_image_paths) == 1
    assert doc_item.extracted_image_paths[0] in res.visual_references


# ---------------------------------------------------------------------------
# 6. Modality 6: Mixed Local Asset Folder & Safe Bounded Traversal
# ---------------------------------------------------------------------------

def test_mixed_local_folder_bounded_traversal_and_auto_detection(tmp_path: Path) -> None:
    assets_dir = tmp_path / "my assets"
    assets_dir.mkdir()
    (assets_dir / "hero.png").write_bytes(_create_png_bytes(300, 300))
    (assets_dir / "notes.md").write_text("# Story Notes\nKeep colors crisp.", encoding="utf-8")
    _create_pdf_with_images(assets_dir / "source.pdf")

    # Ignored .git directory must be skipped
    git_dir = assets_dir / ".git"
    git_dir.mkdir()
    (git_dir / "secret.txt").write_text("should never be scanned", encoding="utf-8")

    # Deeply nested file beyond max_depth=1 must be pruned
    deep_dir = assets_dir / "lvl1" / "lvl2" / "lvl3"
    deep_dir.mkdir(parents=True)
    (deep_dir / "too_deep.txt").write_text("pruned", encoding="utf-8")

    # Extract quoted folder with spaces from prompt
    prompt = f'Create a documentary using assets from "{assets_dir}"'
    extracted = extract_folder_paths_from_text(prompt)
    assert extracted == [os.path.abspath(str(assets_dir))]

    scan = scan_local_assets_fn(str(assets_dir), max_depth=1, max_files=20)
    assert scan["status"] == "SUCCESS"
    assert scan["image_count"] == 1
    assert scan["pdf_count"] == 1
    assert scan["document_count"] == 2  # notes.md + source.pdf
    doc_names = [d["filename"] for d in scan["documents"]]
    assert "secret.txt" not in doc_names
    assert "too_deep.txt" not in doc_names

    # load_local_asset_fn keeps PDF native (no lossy text scraping)
    pdf_info = load_local_asset_fn(str(assets_dir / "source.pdf"))
    assert pdf_info["status"] == "SUCCESS"
    assert pdf_info["native_multimodal"] is True
    assert pdf_info["mime_type"] == "application/pdf"
    assert "content_snippet" not in pdf_info

    # End-to-end mixed folder ingestion
    res = InputIngestionService(default_work_dir=str(tmp_path / "work")).ingest(
        IngestionRequest(user_prompt=prompt, max_folder_depth=1)
    )
    assert res.modality == InputModality.MIXED_LOCAL_FOLDER
    assert len(res.native_documents) == 1
    assert len(res.parsed_documents) == 1
    assert len(res.visual_references) == 2  # hero.png + extracted PDF large image


def test_scan_local_assets_max_files_truncation(tmp_path: Path) -> None:
    folder = tmp_path / "many"
    folder.mkdir()
    for idx in range(6):
        (folder / f"note_{idx}.txt").write_text(f"Note {idx}", encoding="utf-8")

    scan = scan_local_assets_fn(str(folder), max_depth=2, max_files=3)
    assert scan["status"] == "SUCCESS"
    assert scan["truncated"] is True
    assert scan["total_count"] == 3
