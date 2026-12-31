"""Offline unit tests for tools.utils, tools.tts_tool, tools.transcribe_tool, and tools.bgm_tool.

100% offline ($0.00 API spend): all GenAI SDK calls are mocked while FFmpeg / WAV
operations run against tiny synthetic media fixtures inside ``tmp_path``.
"""

from __future__ import annotations

import base64
import io
import math
import struct
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from core.config import PricingConfig, StoryboardConfig
from core.manifest import TranscriptWord, load_transcript
from core.pricing_registry import PricingRegistry
from core.run_context import create_run_context, run_context_scope
from tools import bgm_tool, transcribe_tool, tts_tool, utils


# ---------------------------------------------------------------------------
# Synthetic Audio / Video Fixture Helpers (100% offline, zero external files)
# ---------------------------------------------------------------------------


def _make_wav_bytes(duration_sec: float = 1.5, sample_rate: int = 24000, freq_hz: float = 440.0) -> bytes:
    """Create a valid in-memory RIFF WAV byte payload."""
    num_frames = int(round(duration_sec * sample_rate))
    buf = io.BytesIO()
    with wave.Wave_write(buf) as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        samples = bytearray()
        for i in range(num_frames):
            val = int(12000 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
            samples.extend(struct.pack("<h", val))
        wav_file.writeframes(bytes(samples))
    return buf.getvalue()


def _make_pcm_bytes(duration_sec: float = 1.0, sample_rate: int = 24000) -> bytes:
    num_frames = int(round(duration_sec * sample_rate))
    return b"\x00\x00" * num_frames


def _make_synthetic_video(
    out_path: Path,
    duration_sec: float = 2.0,
    with_audio: bool = True,
    width: int = 320,
    height: int = 180,
) -> Path:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=white:s={width}x{height}:r=25:d={duration_sec:.2f}",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_sec:.2f}"])
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out_path)])
    else:
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_path)])
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return out_path


def _make_offline_ctx(tmp_path: Path, overrides: Optional[Dict[str, Any]] = None, target_lang: Optional[str] = None):
    cfg = StoryboardConfig(
        gemini_api_key="test-offline-key",
        pricing=PricingConfig(auto_fetch_online=False),
    )
    if overrides:
        cfg = cfg.with_overrides(overrides)
    pricing_reg = PricingRegistry(pricing_config=cfg.pricing, auto_fetch_online=False)
    return create_run_context(
        run_id="test_audio_run",
        output_dir=tmp_path / "run_out",
        config=cfg,
        explicit_target_language=target_lang,
        pricing_registry=pricing_reg,
    )


class _RecordingModelsAPI:
    def __init__(
        self,
        response: Any = None,
        error: Optional[Exception] = None,
        responses: Optional[List[Any]] = None,
    ) -> None:
        self.calls: List[Dict[str, Any]] = []
        self._response = response
        self._responses = list(responses) if responses is not None else None
        self._error = error

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        if self._responses is not None:
            if len(self._responses) > 1:
                return self._responses.pop(0)
            return self._responses[0]
        return self._response


class _RecordingInteractionsAPI:
    def __init__(self, response: Any = None, error: Optional[Exception] = None) -> None:
        self.calls: List[Dict[str, Any]] = []
        self._response = response
        self._error = error

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._response


class _FakeGenAIClient:
    def __init__(
        self,
        response: Any = None,
        error: Optional[Exception] = None,
        interactions_response: Any = None,
        responses: Optional[List[Any]] = None,
    ) -> None:
        self.models = _RecordingModelsAPI(response=response, error=error, responses=responses)
        self.interactions = _RecordingInteractionsAPI(response=interactions_response, error=error)
        self.uploaded_files: List[str] = []
        self.deleted_files: List[str] = []
        self.files = SimpleNamespace(
            upload=self._upload,
            delete=self._delete,
        )

    def _upload(self, file: str) -> Any:
        self.uploaded_files.append(file)
        return SimpleNamespace(name="files/fake_audio_1")

    def _delete(self, name: str) -> None:
        self.deleted_files.append(name)


# ---------------------------------------------------------------------------
# 1. tools/utils.py Tests
# ---------------------------------------------------------------------------


def test_utils_delegates_output_and_work_dir_to_run_context(tmp_path: Path) -> None:
    """Concurrent/scoped RunContext overrides legacy GLOBAL_OUTPUT_DIR cleanly."""
    legacy_dir = tmp_path / "legacy_global"
    utils.set_output_dir(str(legacy_dir))
    assert utils.get_output_dir() == str(legacy_dir)

    ctx_a = _make_offline_ctx(tmp_path / "a")
    ctx_b = _make_offline_ctx(tmp_path / "b")

    with run_context_scope(ctx_a):
        assert Path(utils.get_output_dir()) == ctx_a.output_dir
        assert Path(utils.get_work_dir()) == ctx_a.work_dir
        with run_context_scope(ctx_b):
            assert Path(utils.get_output_dir()) == ctx_b.output_dir
            assert Path(utils.get_work_dir()) == ctx_b.work_dir
        assert Path(utils.get_output_dir()) == ctx_a.output_dir

    # Restored cleanly outside RunContext
    assert utils.get_output_dir() == str(legacy_dir)
    utils.set_output_dir("")


def test_utils_unique_artifact_path_collision_free_and_ensure_dir(tmp_path: Path) -> None:
    nested = tmp_path / "deep" / "nested" / "dir"
    created = utils.ensure_dir(nested)
    assert Path(created).is_dir()

    paths = [utils.unique_artifact_path("tts_scene1", ".wav", output_dir=nested) for _ in range(20)]
    assert len(set(paths)) == 20
    for artifact_path in paths:
        assert Path(artifact_path).parent == nested.resolve()
        assert Path(artifact_path).name.startswith("tts_scene1_")
        assert artifact_path.endswith(".wav")


def test_utils_get_genai_client_caches_per_api_version(monkeypatch: pytest.MonkeyPatch) -> None:
    utils.clear_genai_client_cache()
    created_calls: List[Dict[str, Any]] = []

    class _DummyClient:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            created_calls.append(kwargs)

    monkeypatch.setattr(utils.genai, "Client", _DummyClient)
    monkeypatch.setattr(utils, "client", None)

    c_default_1 = utils.get_genai_client(api_key="key-1")
    c_default_2 = utils.get_genai_client(api_key="key-1")
    c_v1beta_1 = utils.get_genai_client(api_version="v1beta", api_key="key-1")
    c_v1beta_2 = utils.get_genai_client(api_version="v1beta", api_key="key-1")

    assert c_default_1 is c_default_2
    assert c_v1beta_1 is c_v1beta_2
    assert c_default_1 is not c_v1beta_1
    assert len(created_calls) == 2
    assert c_v1beta_1.kwargs["http_options"].api_version == "v1beta"
    utils.clear_genai_client_cache()


# ---------------------------------------------------------------------------
# 2. tools/tts_tool.py Tests
# ---------------------------------------------------------------------------


def test_tts_default_model_language_voice_direction_and_cost_ledger(tmp_path: Path) -> None:
    wav_bytes = _make_wav_bytes(duration_sec=2.0)
    fake_resp = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[SimpleNamespace(inline_data=SimpleNamespace(data=wav_bytes, mime_type="audio/wav"))]
                )
            )
        ],
        usage_metadata=SimpleNamespace(prompt_token_count=48, candidates_token_count=50),
    )
    fake_client = _FakeGenAIClient(response=fake_resp)
    ctx = _make_offline_ctx(tmp_path)
    narration = "भारत के इतिहास में <short pause> यह एक निर्णायक क्षण था।"

    with run_context_scope(ctx):
        out_path = tts_tool.generate_tts_audio_tool_fn(
            text=narration,
            voice_name="Kore",
            language="hindi",
            voice_direction="warm storytelling pace with dramatic pauses",
            genai_client=fake_client,
        )

    assert out_path is not None
    assert Path(out_path).is_file()
    assert Path(out_path).parent == ctx.work_dir.resolve()
    assert abs(utils.get_audio_duration(out_path) - 2.0) < 0.05

    # Verify default gemini-3.8-flash-tts + official Part.speech_metadata + SpeechConfig.language_code
    assert len(fake_client.models.calls) == 1
    call = fake_client.models.calls[0]
    assert call["model"] == "gemini-3.8-flash-tts"
    contents = call["contents"]
    assert isinstance(contents, list) and len(contents) == 1
    part = contents[0].parts[0]
    assert part.text == narration
    assert "[voice direction:" not in part.text
    assert "<short pause>" in part.text
    assert part.speech_metadata is not None
    assert part.speech_metadata.style.startswith("warm storytelling pace with dramatic pauses")
    assert "unhurried" in part.speech_metadata.style
    speech_cfg = call["config"].speech_config
    assert speech_cfg.language_code == "hi-IN"
    assert speech_cfg.voice_config.prebuilt_voice_config.voice_name == "Kore"

    # Verify RunCostLedger recorded TTS tokens + exact duration
    report = ctx.ledger.build_cost_report()
    assert "tts" in report.by_modality
    assert report.by_modality["tts"].prompt_tokens == 48
    assert abs(report.by_modality["tts"].tts_seconds - 2.0) < 0.05
    assert report.total_cost_usd > 0.0


def test_tts_default_sulafat_style_metadata_and_lite_override_pcm_fallback(tmp_path: Path) -> None:
    # Verify DEFAULT_STYLE_DIRECTION stays concise/warm with zero robotic over-prompting
    low_default = tts_tool.DEFAULT_STYLE_DIRECTION.lower()
    assert "avoid" not in low_default
    assert "monotone" not in low_default
    assert "consistent clear volume" not in low_default
    assert "warm" in low_default and "conversational" in low_default

    pcm_bytes = _make_pcm_bytes(duration_sec=1.25, sample_rate=24000)
    fake_resp = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[SimpleNamespace(inline_data=SimpleNamespace(data=pcm_bytes, mime_type="audio/pcm"))]
                )
            )
        ],
        usage_metadata=SimpleNamespace(prompt_token_count=20, candidates_token_count=0),
    )
    fake_client = _FakeGenAIClient(response=fake_resp)
    ctx = _make_offline_ctx(tmp_path, overrides={"models.tts": "gemini-3.8-flash-lite-tts"})
    marathi_text = "मराठी कथा <breath> सुरू होते."

    with run_context_scope(ctx):
        res = tts_tool.synthesize_tts_audio(
            text=marathi_text,
            language="marathi",
            genai_client=fake_client,
        )

    assert res is not None
    assert res["model_id"] == "gemini-3.8-flash-lite-tts"
    assert res["voice"] == "Sulafat"
    assert res["language"] == "marathi"
    assert res["language_code"] == "mr-IN"
    assert res["speaking_rate"] == pytest.approx(0.88)
    assert res["style_direction"].startswith(tts_tool.DEFAULT_STYLE_DIRECTION)
    assert "unhurried" in res["style_direction"]
    assert abs(res["duration_seconds"] - 1.25) < 0.05

    call = fake_client.models.calls[0]
    assert call["model"] == "gemini-3.8-flash-lite-tts"
    part = call["contents"][0].parts[0]
    assert part.text == marathi_text
    assert "<breath>" in part.text
    assert "[voice direction:" not in part.text
    assert part.speech_metadata is not None
    assert part.speech_metadata.style == res["style_direction"]
    assert call["config"].speech_config.language_code == "mr-IN"
    assert call["config"].speech_config.voice_config.prebuilt_voice_config.voice_name == "Sulafat"


def test_slice_user_audio_segment_locked_mode(tmp_path: Path) -> None:
    master_wav = tmp_path / "user_recording.wav"
    master_wav.write_bytes(_make_wav_bytes(duration_sec=4.0))

    seg_path = tts_tool.slice_user_audio_segment(
        master_audio_path=str(master_wav),
        start_sec=1.0,
        end_sec=2.5,
        output_dir=tmp_path / "slices",
    )
    assert Path(seg_path).is_file()
    assert abs(utils.get_audio_duration(seg_path) - 1.5) < 0.1

    with pytest.raises(ValueError):
        tts_tool.slice_user_audio_segment(str(master_wav), start_sec=2.0, end_sec=1.0)
    with pytest.raises(FileNotFoundError):
        tts_tool.slice_user_audio_segment(str(tmp_path / "missing.wav"), start_sec=0.0, end_sec=1.0)


def test_synthesize_scene_narration_and_align_single_pass_with_mastering(tmp_path: Path) -> None:
    """Single-pass scene TTS joins beats with <short pause>, masters audio, aligns words & slices WAVs."""
    beats = [
        "संत तुकाराम पंढरपूरच्या वाटेवर निघाले.",
        "हातात टाळ आणि मुखी विठ्ठलाचे नाव होते.",
        "भक्तीच्या सुरांनी सारा परिसर दुमदुमला.",
        "त्यांचा अभंग आजही मनाला शांती देतो.",
    ]
    wav_4_8s = _make_wav_bytes(duration_sec=4.8, sample_rate=24000, freq_hz=330.0)
    tts_resp = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[SimpleNamespace(inline_data=SimpleNamespace(data=wav_4_8s, mime_type="audio/wav"))]
                )
            )
        ],
        usage_metadata=SimpleNamespace(prompt_token_count=90, candidates_token_count=120),
    )

    # Exact word timestamps matching the 4 Marathi beats with natural ~0.25s <short pause> gaps
    word_timeline = [
        # Beat 1 (0.05..1.05)
        ("संत", 0.05, 0.25), ("तुकाराम", 0.26, 0.50), ("पंढरपूरच्या", 0.52, 0.78),
        ("वाटेवर", 0.79, 0.92), ("निघाले.", 0.93, 1.05),
        # Beat 2 (1.30..2.30)
        ("हातात", 1.30, 1.45), ("टाळ", 1.46, 1.60), ("आणि", 1.61, 1.72),
        ("मुखी", 1.73, 1.88), ("विठ्ठलाचे", 1.89, 2.08), ("नाव", 2.09, 2.18), ("होते.", 2.19, 2.30),
        # Beat 3 (2.55..3.50)
        ("भक्तीच्या", 2.55, 2.78), ("सुरांनी", 2.80, 3.00), ("सारा", 3.02, 3.16),
        ("परिसर", 3.18, 3.34), ("दुमदुमला.", 3.35, 3.50),
        # Beat 4 (3.75..4.70)
        ("त्यांचा", 3.75, 3.92), ("अभंग", 3.94, 4.10), ("आजही", 4.12, 4.28),
        ("मनाला", 4.30, 4.44), ("शांती", 4.45, 4.58), ("देतो.", 4.59, 4.70),
    ]
    tx_words = [
        SimpleNamespace(word=w, start_offset=f"{st:.3f}s", end_offset=f"{en:.3f}s")
        for w, st, en in word_timeline
    ]
    tx_resp = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[SimpleNamespace(audio_transcription=SimpleNamespace(words=tx_words), text=None)]
                )
            )
        ],
        usage_metadata=SimpleNamespace(prompt_token_count=130, candidates_token_count=45),
    )

    fake_client = _FakeGenAIClient(responses=[tts_resp, tx_resp])
    ctx = _make_offline_ctx(tmp_path)

    with run_context_scope(ctx):
        res = tts_tool.synthesize_scene_narration_and_align(
            beats=beats,
            language="marathi",
            voice="Sulafat",
            custom_vocabulary=["तुकाराम", "पंढरपूरच्या", "विठ्ठलाचे"],
            scene_id="s1",
            genai_client=fake_client,
        )

    assert res is not None
    assert res.mastered is True
    assert Path(res.scene_audio_path).is_file()
    assert abs(res.total_duration_sec - 4.8) < 0.25

    # Strictly 1 TTS call + 1 transcribe call
    assert len(fake_client.models.calls) == 2
    tts_call = fake_client.models.calls[0]
    tx_call = fake_client.models.calls[1]
    assert tts_call["model"] == "gemini-3.8-flash-tts"
    assert "<short pause>" in tts_call["contents"][0].parts[0].text
    assert tts_call["config"].speech_config.language_code == "mr-IN"
    assert tx_call["model"] == "gemini-transcribe-1"
    assert tx_call["config"].audio_transcription_config.language_codes == ["mr-IN"]

    # 4 continuous gapless beat timings aligned right onto the pause midpoints (~1.175, ~2.425, ~3.625)
    assert len(res.beat_timings) == 4
    assert len(res.beat_audio_paths) == 4
    assert res.beat_timings[0][0] == 0.0
    assert abs(res.beat_timings[0][1] - 1.175) < 0.12
    assert abs(res.beat_timings[1][1] - 2.425) < 0.12
    assert abs(res.beat_timings[2][1] - 3.625) < 0.12
    assert res.beat_timings[-1][1] == pytest.approx(res.total_duration_sec, abs=1e-3)
    for (start_s, end_s), wav_path in zip(res.beat_timings, res.beat_audio_paths):
        assert Path(wav_path).is_file()
        assert abs(utils.get_audio_duration(wav_path) - (end_s - start_s)) < 0.12

    # Verify proportional fallback works cleanly when transcript words are absent
    fallback_timings = tts_tool.align_beats_to_transcript_words(beats, [], total_duration_sec=8.0)
    assert len(fallback_timings) == 4
    assert fallback_timings[0][0] == 0.0
    assert fallback_timings[-1][1] == pytest.approx(8.0)

    # Verify empty-word alignment preserves monotonicity even with sparse words
    sparse = [TranscriptWord(word="संत", start_sec=0.1, end_sec=0.5)]
    sparse_timings = tts_tool.align_beats_to_transcript_words(beats, sparse, total_duration_sec=4.0)
    assert len(sparse_timings) == 4
    assert sparse_timings[-1][1] == pytest.approx(4.0)


def test_synthesize_scene_dual_voice_multi_speaker_and_single_voice_per_beat_modulation(tmp_path: Path) -> None:
    """RV6 dual-voice sends MultiSpeakerVoiceConfig + per-beat SpeechMetadata(speaker, style) in 1 TTS call."""
    beats = [
        "Ever wonder why your coffee costs more in Tokyo than at home?",
        "Wait, is someone secretly flipping a giant price switch?",
        "Not quite! Picture a huge busy marketplace trading currencies like fruit.",
        "Coins go up, coins slide down, every trade spins money round!",
    ]
    speakers = ["Host", "CoHost", "Host", "CoHost"]
    styles = [
        "warm, playful, unhurried cafe storyteller",
        "curious, slightly baffled everyday friend",
        "calm, slow, crystal-clear reassuring teacher",
        "cheerful, rhythmic, playful poetic rhyme",
    ]
    wav_4s = _make_wav_bytes(duration_sec=4.0, sample_rate=24000, freq_hz=350.0)
    tts_resp = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[SimpleNamespace(inline_data=SimpleNamespace(data=wav_4s, mime_type="audio/wav"))]
                )
            )
        ],
        usage_metadata=SimpleNamespace(prompt_token_count=80, candidates_token_count=100),
    )
    tx_resp = SimpleNamespace(
        candidates=[
            SimpleNamespace(content=SimpleNamespace(parts=[SimpleNamespace(audio_transcription=None, text="")]))
        ],
        usage_metadata=SimpleNamespace(prompt_token_count=50, candidates_token_count=10),
    )

    fake_client = _FakeGenAIClient(responses=[tts_resp, tx_resp])
    ctx = _make_offline_ctx(tmp_path)

    with run_context_scope(ctx):
        res = tts_tool.synthesize_scene_narration_and_align(
            beats=beats,
            beat_speakers=speakers,
            beat_styles=styles,
            dual_voice_enabled=True,
            voice="Sulafat",
            secondary_voice="Puck",
            speaking_rate=0.88,
            language="english",
            scene_id="s1_dual",
            enable_mastering=False,
            genai_client=fake_client,
        )

    assert res is not None
    assert res.dual_voice is True
    assert res.voice == "Sulafat"
    assert res.secondary_voice == "Puck"
    assert res.beat_speakers == speakers
    assert res.speaking_rate == pytest.approx(0.88)
    assert len(res.beat_audio_paths) == 4

    # Verify exact Gemini 3.8 MultiSpeakerVoiceConfig contract (NO voice_config alongside multi_speaker_voice_config!)
    tts_call = fake_client.models.calls[0]
    speech_cfg = tts_call["config"].speech_config
    assert speech_cfg.language_code == "en-US"
    assert speech_cfg.voice_config is None
    assert speech_cfg.multi_speaker_voice_config is not None
    spk_cfgs = speech_cfg.multi_speaker_voice_config.speaker_voice_configs
    assert len(spk_cfgs) == 2
    assert spk_cfgs[0].speaker == "Host"
    assert spk_cfgs[0].voice_config.prebuilt_voice_config.voice_name == "Sulafat"
    assert spk_cfgs[1].speaker == "CoHost"
    assert spk_cfgs[1].voice_config.prebuilt_voice_config.voice_name == "Puck"

    # Verify 4 separate per-beat Parts with SpeechMetadata(speaker, style) and <short pause> on beats 1..3
    parts = tts_call["contents"][0].parts
    assert len(parts) == 4
    for idx, part in enumerate(parts):
        assert part.speech_metadata is not None
        assert part.speech_metadata.speaker == speakers[idx]
        assert part.speech_metadata.style.startswith(styles[idx])
        if idx < 3:
            assert part.text.endswith("<short pause>")
        else:
            assert not part.text.endswith("<short pause>")

    # Single-voice mode (dual_voice_enabled=False): still sends 4 per-beat modulated Parts with VoiceConfig!
    fake_single = _FakeGenAIClient(responses=[tts_resp, tx_resp])
    with run_context_scope(ctx):
        res_single = tts_tool.synthesize_scene_narration_and_align(
            beats=beats,
            beat_speakers=speakers,
            beat_styles=styles,
            dual_voice_enabled=False,
            voice="Sulafat",
            speaking_rate=0.88,
            language="english",
            scene_id="s1_single",
            enable_mastering=False,
            genai_client=fake_single,
        )

    assert res_single is not None
    assert res_single.dual_voice is False
    assert res_single.secondary_voice is None
    single_call = fake_single.models.calls[0]
    single_cfg = single_call["config"].speech_config
    assert single_cfg.multi_speaker_voice_config is None
    assert single_cfg.voice_config.prebuilt_voice_config.voice_name == "Sulafat"
    single_parts = single_call["contents"][0].parts
    assert len(single_parts) == 4
    for idx, part in enumerate(single_parts):
        assert part.speech_metadata is not None
        assert part.speech_metadata.speaker is None
        assert part.speech_metadata.style.startswith(styles[idx])


# ---------------------------------------------------------------------------
# 3. tools/transcribe_tool.py Tests
# ---------------------------------------------------------------------------


def test_transcribe_bcp47_offsets_and_srt_formatting() -> None:
    assert transcribe_tool.language_to_bcp47("english") == "en-US"
    assert transcribe_tool.language_to_bcp47("hindi") == "hi-IN"
    assert transcribe_tool.language_to_bcp47("marathi") == "mr-IN"
    assert transcribe_tool.language_to_bcp47("en-IN") == "en-IN"
    assert transcribe_tool.language_to_bcp47("hi_in") == "hi-IN"

    assert transcribe_tool.parse_offset_seconds("3.240s") == pytest.approx(3.24)
    assert transcribe_tool.parse_offset_seconds("0s") == 0.0
    assert transcribe_tool.parse_offset_seconds(2.5) == 2.5
    assert transcribe_tool.parse_offset_seconds(SimpleNamespace(seconds=4, nanos=500_000_000)) == pytest.approx(4.5)

    assert transcribe_tool.format_srt_timestamp(0.0) == "00:00:00,000"
    assert transcribe_tool.format_srt_timestamp(3.24) == "00:00:03,240"
    assert transcribe_tool.format_srt_timestamp(1.9999) == "00:00:02,000"


def test_transcribe_1_reads_audio_transcription_words_and_persists_artifacts(tmp_path: Path) -> None:
    sample_wav = tmp_path / "narration.wav"
    sample_wav.write_bytes(_make_wav_bytes(duration_sec=3.5))

    word_objs = [
        SimpleNamespace(word="March", start_offset="0.100s", end_offset="0.450s"),
        SimpleNamespace(word="1707.", start_offset="0.460s", end_offset="1.100s"),
        SimpleNamespace(word="Emperor", start_offset="1.300s", end_offset="1.800s"),
        SimpleNamespace(word="Aurangzeb", start_offset="1.820s", end_offset="2.450s"),
        SimpleNamespace(word="passes", start_offset="2.480s", end_offset="2.900s"),
        SimpleNamespace(word="away.", start_offset="2.920s", end_offset="3.350s"),
    ]
    fake_part = SimpleNamespace(
        audio_transcription=SimpleNamespace(words=word_objs, text="ignored when words present"),
        text=None,
    )
    fake_resp = SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=[fake_part]))],
        text="SHOULD_NOT_PREFER_RAW_TEXT",
        usage_metadata=SimpleNamespace(prompt_token_count=126, candidates_token_count=18),
    )
    fake_client = _FakeGenAIClient(response=fake_resp)
    ctx = _make_offline_ctx(tmp_path)

    with run_context_scope(ctx):
        res = transcribe_tool.transcribe_audio_tool_fn(
            audio_path=sample_wav,
            language="english",
            custom_vocabulary=["Aurangzeb", "1707", "Mughal"],
            genai_client=fake_client,
        )

    # Verify exact gemini-transcribe-1 API contract from #9
    assert len(fake_client.models.calls) == 1
    call = fake_client.models.calls[0]
    assert call["model"] == "gemini-transcribe-1"
    tx_cfg = call["config"].audio_transcription_config
    assert tx_cfg.language_codes == ["en-US"]
    assert tx_cfg.custom_vocabulary == ["Aurangzeb", "1707", "Mughal"]
    assert tx_cfg.word_timestamp is True
    assert str(tx_cfg.mode).endswith("VERBATIM")

    # Verify parsed TranscriptDocument & saved artifacts
    doc = res["transcript"]
    assert len(doc.words) == 6
    assert doc.words[0].word == "March"
    assert doc.words[0].start_sec == pytest.approx(0.1)
    assert doc.words[3].word == "Aurangzeb"
    assert doc.words[3].end_sec == pytest.approx(2.45)
    assert len(doc.segments) == 2
    assert doc.segments[0].text == "March 1707."
    assert doc.segments[1].text == "Emperor Aurangzeb passes away."

    tx_path = Path(res["transcript_path"])
    srt_path = Path(res["srt_path"])
    assert tx_path.name == "transcript.json"
    assert srt_path.name == "subtitles_english.srt"
    assert tx_path.is_file()
    assert srt_path.is_file()

    reloaded = load_transcript(tx_path)
    assert reloaded.full_text == "March 1707. Emperor Aurangzeb passes away."
    srt_text = srt_path.read_text(encoding="utf-8")
    assert "00:00:00,100 --> 00:00:01,100" in srt_text
    assert "Emperor Aurangzeb passes away." in srt_text

    # Verify RunCostLedger recorded transcription tokens + duration
    report = ctx.ledger.build_cost_report()
    assert "transcribe" in report.by_modality
    assert report.by_modality["transcribe"].prompt_tokens == 126
    assert report.by_modality["transcribe"].output_tokens == 18
    assert report.by_modality["transcribe"].transcribe_seconds >= 3.35
    assert report.total_cost_usd > 0.0


def test_transcribe_rejects_smart_mode_with_word_timestamps(tmp_path: Path) -> None:
    sample_wav = tmp_path / "tiny.wav"
    sample_wav.write_bytes(_make_wav_bytes(duration_sec=1.0))
    fake_client = _FakeGenAIClient(response=SimpleNamespace(candidates=[], text=""))

    with pytest.raises(ValueError, match="SMART"):
        transcribe_tool.transcribe_audio(
            audio_path=sample_wav,
            language="english",
            word_timestamp=True,
            mode="SMART",
            genai_client=fake_client,
        )


def test_transcribe_graceful_text_fallback_for_hindi(tmp_path: Path) -> None:
    sample_wav = tmp_path / "hindi.wav"
    sample_wav.write_bytes(_make_wav_bytes(duration_sec=4.0))
    fake_resp = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[SimpleNamespace(audio_transcription=None, text="नमस्ते दुनिया। यह एक परीक्षण है।")]
                )
            )
        ],
        text="नमस्ते दुनिया। यह एक परीक्षण है।",
        usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=20),
    )
    fake_client = _FakeGenAIClient(response=fake_resp)
    ctx = _make_offline_ctx(tmp_path)

    with run_context_scope(ctx):
        doc = transcribe_tool.transcribe_audio(
            audio_path=sample_wav,
            language="hindi",
            genai_client=fake_client,
        )

    assert doc.language == "hindi"
    assert len(doc.segments) == 2
    assert (ctx.output_dir / "subtitles_hindi.srt").is_file()
    srt_content = (ctx.output_dir / "subtitles_hindi.srt").read_text(encoding="utf-8")
    assert "नमस्ते दुनिया।" in srt_content


# ---------------------------------------------------------------------------
# 4. tools/bgm_tool.py Tests
# ---------------------------------------------------------------------------


def test_bgm_disabled_config_makes_zero_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = _make_offline_ctx(tmp_path, overrides={"bgm.enabled": False})
    called = False

    def _fail_if_called(**kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError(f"Should not request GenAI client when bgm.enabled=False: {kwargs}")

    monkeypatch.setattr(utils, "get_genai_client", _fail_if_called)

    with run_context_scope(ctx):
        res = bgm_tool.generate_bgm_track("calm acoustic guitar")

    assert res is None
    assert called is False
    assert ctx.ledger.total_cost_usd == 0.0


def test_bgm_rv4_default_disabled_and_devotional_opt_in_minus_22db_ducking(tmp_path: Path) -> None:
    """RV4 defaults bgm.enabled=False (replaced by $0.00 ambient pad) and duck_volume_db=-22.0 when opted in."""
    default_ctx = _make_offline_ctx(tmp_path / "default_off")
    assert default_ctx.config.bgm.enabled is False
    assert default_ctx.config.bgm.duck_volume_db == pytest.approx(-22.0)

    ctx = _make_offline_ctx(tmp_path, overrides={"bgm.enabled": True})
    assert ctx.config.bgm.enabled is True
    assert ctx.config.bgm.duck_volume_db == pytest.approx(-22.0)

    wav_bytes = _make_wav_bytes(duration_sec=1.0, sample_rate=44100, freq_hz=220.0)
    fake_resp = SimpleNamespace(
        parts=[SimpleNamespace(inline_data=SimpleNamespace(data=wav_bytes, mime_type="audio/wav"))],
    )
    fake_client = _FakeGenAIClient(response=fake_resp)

    with run_context_scope(ctx):
        track = bgm_tool.generate_bgm_track(
            "Soft Indian classical bansuri flute and warm tanpura drone, instrumental",
            mood="serene devotional",
            genai_client=fake_client,
        )
        assert track is not None and Path(track).is_file()
        sent_prompt = fake_client.models.calls[0]["contents"]
        assert "serene devotional" in sent_prompt
        assert "bansuri flute" in sent_prompt

        vid = _make_synthetic_video(tmp_path / "narr_rv3.mp4", duration_sec=2.2, with_audio=True)
        mixed = bgm_tool.mix_bgm_with_narration(vid, track, output_path=tmp_path / "rv3_bgm_mix.mp4")

    assert mixed is not None
    assert Path(mixed).is_file()
    assert utils.has_audio_stream(mixed) is True
    assert abs(utils.get_video_duration(mixed) - 2.2) < 0.25


def test_bgm_lyria_v1beta_inline_and_interactions_and_cost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wav_bytes = _make_wav_bytes(duration_sec=1.5)
    requested_versions: List[Optional[str]] = []

    fake_resp_35 = SimpleNamespace(
        parts=[SimpleNamespace(inline_data=SimpleNamespace(data=wav_bytes, mime_type="audio/wav"))],
    )
    fake_client_35 = _FakeGenAIClient(response=fake_resp_35)

    def _fake_get_client(api_version: Optional[str] = None, **kwargs: Any) -> Any:
        del kwargs
        requested_versions.append(api_version)
        return fake_client_35

    monkeypatch.setattr(utils, "get_genai_client", _fake_get_client)
    ctx = _make_offline_ctx(tmp_path, overrides={"bgm.enabled": True, "models.bgm": "lyria-3.5"})

    with run_context_scope(ctx):
        track_35 = bgm_tool.generate_bgm_track("Warm acoustic documentary guitar", mood="inspiring")

    assert track_35 is not None
    assert Path(track_35).is_file()
    assert Path(track_35).parent == ctx.work_dir.resolve()
    assert requested_versions == ["v1beta"]
    assert fake_client_35.models.calls[0]["model"] == "lyria-3.5"

    # Also test lyria-4 ($0.10) via Interactions audio output payload
    b64_wav = base64.b64encode(wav_bytes).decode("ascii")
    fake_inter_resp = SimpleNamespace(
        outputs=[{"type": "audio", "data": b64_wav, "mime_type": "audio/wav"}]
    )
    fake_client_4 = _FakeGenAIClient(interactions_response=fake_inter_resp)

    with run_context_scope(ctx):
        track_4 = bgm_tool.generate_bgm_track(
            "Gentle orchestral strings",
            model_id="lyria-4",
            use_interactions=True,
            genai_client=fake_client_4,
        )

    assert track_4 is not None
    assert Path(track_4).is_file()
    assert fake_client_4.interactions.calls[0]["model"] == "lyria-4"

    # Exact post-success pricing: lyria-3.5 ($0.08) + lyria-4 ($0.10) = $0.18
    report = ctx.ledger.build_cost_report()
    assert report.by_modality["bgm"].bgm_tracks == 2
    assert report.total_cost_usd == pytest.approx(0.18, abs=1e-6)


def test_bgm_failed_or_empty_response_incurs_zero_cost(tmp_path: Path) -> None:
    empty_client = _FakeGenAIClient(response=SimpleNamespace(parts=[]))
    err_client = _FakeGenAIClient(error=RuntimeError("safety filter blocked song"))
    ctx = _make_offline_ctx(tmp_path, overrides={"bgm.enabled": True})

    with run_context_scope(ctx):
        assert bgm_tool.generate_bgm_track("blocked prompt", genai_client=empty_client) is None
        assert bgm_tool.generate_bgm_track("error prompt", genai_client=err_client) is None

    assert ctx.ledger.total_cost_usd == 0.0
    assert len(ctx.ledger.events) == 0


def test_mix_bgm_with_narration_real_ffmpeg_loop_and_sidechaincompress(tmp_path: Path) -> None:
    vid = _make_synthetic_video(tmp_path / "narrated.mp4", duration_sec=3.0, with_audio=True)
    short_bgm = tmp_path / "short_bgm.wav"
    short_bgm.write_bytes(_make_wav_bytes(duration_sec=1.0, sample_rate=44100, freq_hz=220.0))
    mixed_out = tmp_path / "mixed.mp4"

    result = bgm_tool.mix_bgm_with_narration(
        video_path=vid,
        bgm_path=short_bgm,
        output_path=mixed_out,
        ducking_db=-18.0,
    )

    assert result is not None
    assert Path(result) == mixed_out.resolve()
    assert mixed_out.is_file()
    assert utils.has_audio_stream(mixed_out) is True
    assert abs(utils.get_video_duration(mixed_out) - 3.0) < 0.25


def test_mix_bgm_with_silent_video(tmp_path: Path) -> None:
    silent_vid = _make_synthetic_video(tmp_path / "silent.mp4", duration_sec=2.0, with_audio=False)
    short_bgm = tmp_path / "bgm.wav"
    short_bgm.write_bytes(_make_wav_bytes(duration_sec=1.0, sample_rate=44100, freq_hz=260.0))
    out_mp4 = tmp_path / "silent_with_bgm.mp4"

    result = bgm_tool.mix_bgm_with_narration(silent_vid, short_bgm, output_path=out_mp4, ducking_db=-20.0)
    assert result is not None
    assert out_mp4.is_file()
    assert utils.has_audio_stream(out_mp4) is True
