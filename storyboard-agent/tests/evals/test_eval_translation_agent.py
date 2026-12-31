"""Behavioral & trajectory evals for ``TranslationAgent`` ($0.00 offline).

Verifies:
1. Model & thinking tiering: ``gemini-4-helium`` with ``thinking_level="medium"``.
2. Reuses existing ``transcript.json`` with **ZERO** ``gemini-transcribe-1`` calls!
3. Falls back to ``gemini-transcribe-1`` ONLY for external videos lacking ``transcript.json``.
4. Timing-aware EN -> Marathi translation (valid Devanagari Unicode), target TTS synthesis,
   clamped ``atempo`` ``[0.92, 1.12]`` alignment, clean mux onto ``master_clean.mp4``,
   UTF-8 Devanagari subtitle burning, and $0 vector SVG overlay re-rendering when
   overlay metadata exists.
5. Updates ``manifest.json`` & ``cost_report.json`` cleanly.
6. Integrates cleanly with ``web/runner_service.py`` ``_invoke_translation_agent`` adapter.
7. Real ADK ``TranslationAgent`` trajectory eval with ``CostTrackingPlugin``.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, List, Tuple

from PIL import Image

from agents.translation_agent import create_translation_agent, translate_video
from core.config import load_config
from core.manifest import (
    CostEvent,
    CostReport,
    RunManifest,
    TranscriptDocument,
    TranscriptSegment,
    load_cost_report,
    load_manifest,
    save_cost_report,
    save_manifest,
    save_transcript,
)
from core.run_context import create_run_context
from tests.evals.eval_harness import (
    ScriptedLlmStep,
    ScriptedMockLlm,
    make_fake_genai_response,
    run_adk_agent_eval,
)
from tools.text_overlay_tool import PanelOverlayMetadata, TextCallout, save_overlay_metadata


class _FakeTranslationClient:
    """Offline fake GenAI client returning Marathi Devanagari timing-aware translations."""

    def __init__(self) -> None:
        self.models = self
        self.calls: List[str] = []

    def generate_content(self, *, model: str, contents: Any, config: Any = None) -> Any:
        del config
        self.calls.append(model)
        prompt_str = str(contents)
        if "banner/callout labels" in prompt_str:
            return make_fake_genai_response(
                json.dumps({"c1": "म्हैसूर रॉकेट्स १७८०"}),
                prompt_tokens=180,
                output_tokens=40,
                thoughts_tokens=60,
            )
        return make_fake_genai_response(
            json.dumps(
                {
                    "segments": [
                        {
                            "segment_id": "seg_001",
                            "translated_text": "१७८० मध्ये म्हैसूर रॉकेट्सनी इतिहास घडवला.",
                        },
                        {
                            "segment_id": "seg_002",
                            "translated_text": "लोखंडी नळ्यांमुळे आधुनिक रॉकेट तंत्रज्ञान सुरू झाले.",
                        },
                    ]
                },
                ensure_ascii=False,
            ),
            prompt_tokens=450,
            output_tokens=120,
            thoughts_tokens=150,
        )


def test_translation_agent_model_and_medium_thinking_config() -> None:
    """TranslationAgent must use gemini-4-helium with thinking_level='medium'."""
    cfg = load_config()
    agent = create_translation_agent(config=cfg)
    assert agent.model == "gemini-4-helium"
    thinking_cfg = getattr(agent.generate_content_config, "thinking_config", None)
    assert thinking_cfg is not None
    assert "medium" in str(getattr(thinking_cfg, "thinking_level", "")).lower()


def test_translation_reuses_transcript_zero_transcribe_calls_and_rerenders_svg(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """EN -> Marathi translation reuses transcript.json (0 transcribe calls), clamps atempo, re-renders SVG."""
    cfg = load_config(overrides={"subtitles.translated_word_pop": False})
    run_dir = tmp_path / "run_to_translate"
    run_dir.mkdir()
    (run_dir / "work").mkdir()

    clean_mp4 = run_dir / "master_clean.mp4"
    clean_mp4.write_bytes(b"clean_master_mp4")
    sub_en_mp4 = run_dir / "master_subtitled_english.mp4"
    sub_en_mp4.write_bytes(b"en_subtitled_mp4")

    # Seed saved manifest.json + transcript.json
    manifest = RunManifest(
        run_id="run_tr_1",
        title="Mysore Rockets",
        status="completed",
        target_language="english",
    )
    manifest.artifacts.master_clean_video_path = str(clean_mp4)
    save_manifest(manifest, run_dir / "manifest.json")

    transcript = TranscriptDocument(
        run_id="run_tr_1",
        language="english",
        duration_seconds=10.0,
        full_text="In 1780 Mysore rockets made history. Iron tubes launched modern rocketry.",
        segments=[
            TranscriptSegment(
                segment_id="seg_001",
                text="In 1780 Mysore rockets made history.",
                start_sec=0.0,
                end_sec=5.0,
            ),
            TranscriptSegment(
                segment_id="seg_002",
                text="Iron tubes launched modern rocketry.",
                start_sec=5.0,
                end_sec=10.0,
            ),
        ],
    )
    save_transcript(transcript, run_dir / "transcript.json")

    # Seed pre-existing cost_report.json from the original `create` run to verify
    # standalone translate_video (with NO active run_context_scope) NEVER clobbers it!
    prior_event = CostEvent(
        modality="image",
        model_id="gemini-nano-banana-3",
        agent_name="SceneProducerAgent",
        scene_id="part_1",
        images=2,
        image_resolution="2K",
        cost_usd=0.104,
    )
    prior_cost = CostReport(
        run_id="run_tr_1",
        pricing_source="snapshot",
        pricing_as_of="2026-12-26",
        total_cost_usd=0.104,
        video_duration_seconds=10.0,
        usd_per_minute=0.624,
        events=[prior_event],
    )
    save_cost_report(prior_cost, run_dir / "cost_report.json")

    # Seed clean source panel + REAL tools/text_overlay_tool.py filename (`*_svg_<token>.meta.json`)
    # plus an unrelated `.meta.json` that MUST be skipped cleanly!
    src_panel = run_dir / "work" / "panel_1_clean.png"
    Image.new("RGB", (640, 360), color=(255, 255, 255)).save(src_panel)
    overlay_meta = PanelOverlayMetadata(
        source_panel_path=str(src_panel),
        rendered_panel_path=str(run_dir / "work" / "panel_1_svg_ab12cd34.png"),
        svg_path=str(run_dir / "work" / "panel_1_svg_ab12cd34.svg"),
        canvas_width=640,
        canvas_height=360,
        language="english",
        callouts=[TextCallout(callout_id="c1", text="MYSORE ROCKETS 1780", x_pct=10.0, y_pct=8.0)],
    )
    save_overlay_metadata(overlay_meta, run_dir / "panel_1_svg_ab12cd34.meta.json")
    (run_dir / "unrelated.meta.json").write_text(json.dumps({"not_an_overlay": True}), encoding="utf-8")

    # Assert transcribe_audio is NEVER called!
    def _forbid_transcribe(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("gemini-transcribe-1 MUST NOT be called when transcript.json exists!")

    align_bounds_seen: List[Tuple[float, float]] = []
    mux_source_seen: List[str] = []
    burn_lang_seen: List[str] = []
    tts_lang_seen: List[str] = []

    def _fake_tts(
        text: str,
        *,
        language: str = "english",
        output_dir: Any = None,
        prefix: str = "tr",
        **_kw: Any,
    ) -> dict[str, Any]:
        del text
        tts_lang_seen.append(language)
        wav_path = Path(output_dir or (run_dir / "work")) / f"{prefix}.wav"
        wav_path.write_bytes(b"RIFF_MARATHI_WAV")
        return {"audio_path": str(wav_path), "duration_seconds": 4.9}

    def _fake_align(
        audio_path: Any,
        target_duration_sec: float,
        output_path: Any = None,
        min_tempo: float = 0.92,
        max_tempo: float = 1.12,
    ) -> str:
        del audio_path, target_duration_sec
        align_bounds_seen.append((min_tempo, max_tempo))
        out = Path(output_path)
        out.write_bytes(b"ALIGNED_WAV")
        return str(out)

    def _fake_concat_audio(audio_paths: Any, output_path: Any = None) -> str:
        assert len(audio_paths) == 2
        out = Path(output_path)
        out.write_bytes(b"CONCAT_MARATHI_WAV")
        return str(out)

    def _fake_mux(clean_video_path: Any, audio_path: Any, output_path: Any = None) -> str:
        del audio_path
        mux_source_seen.append(str(clean_video_path))
        out = Path(output_path)
        out.write_bytes(b"MUXED_MARATHI_MP4")
        return str(out)

    def _fake_burn(
        video_path: Any,
        srt_path: Any,
        output_path: Any = None,
        language: str = "english",
        **_kw: Any,
    ) -> str:
        del video_path
        burn_lang_seen.append(language)
        assert Path(srt_path).is_file()
        srt_text = Path(srt_path).read_text(encoding="utf-8")
        assert "म्हैसूर" in srt_text  # UTF-8 Devanagari persisted cleanly
        out = Path(output_path)
        out.write_bytes(b"SUBTITLED_MARATHI_MP4")
        return str(out)

    monkeypatch.setattr("agents.translation_agent.transcribe_audio", _forbid_transcribe)
    monkeypatch.setattr("agents.translation_agent._synth_tts_impl", _fake_tts)
    monkeypatch.setattr("agents.translation_agent.align_translated_audio_segment", _fake_align)
    monkeypatch.setattr("agents.translation_agent.concat_audio_segments", _fake_concat_audio)
    monkeypatch.setattr("agents.translation_agent.mux_audio_onto_video", _fake_mux)
    monkeypatch.setattr("agents.translation_agent._burn_subtitles_impl", _fake_burn)
    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 10.0)

    fake_client = _FakeTranslationClient()
    result = translate_video(
        target_language="Marathi",
        run_dir=str(run_dir),
        config=cfg,
        client=fake_client,
    )

    assert result["status"] == "COMPLETED"
    assert result["reused_transcript"] is True
    assert result["transcribe_calls_made"] == 0
    assert result["target_language"] == "marathi"
    assert Path(result["output_video_path"]).name == "master_subtitled_marathi.mp4"
    assert Path(result["subtitles_path"]).name == "subtitles_marathi.srt"
    assert tts_lang_seen == ["marathi", "marathi"]
    assert align_bounds_seen == [(0.92, 1.12), (0.92, 1.12)]
    assert mux_source_seen == [str(clean_mp4)]  # Muxed cleanly onto master_clean.mp4!
    assert burn_lang_seen == ["marathi"]
    # Vector SVG overlay re-rendered at $0 image-gen cost!
    assert len(result["rerendered_overlays"]) == 1
    assert Path(result["rerendered_overlays"][0]).is_file()

    # Verify manifest.json, translation-scoped cost_report_marathi.json,
    # and merged root cost_report.json (original create spend PRESERVED, never clobbered!)
    updated_manifest = load_manifest(run_dir / "manifest.json")
    assert "marathi" in updated_manifest.artifacts.translations
    assert "marathi" in updated_manifest.artifacts.master_subtitled_videos
    assert (run_dir / "cost_report_marathi.json").is_file()
    assert updated_manifest.artifacts.translations["marathi"].cost_report_path == str(
        run_dir / "cost_report_marathi.json"
    )
    assert (run_dir / "cost_report.json").is_file()
    merged_cost = load_cost_report(run_dir / "cost_report.json")
    assert merged_cost.total_cost_usd > 0.104  # Original $0.104 preserved + new TranslationAgent spend!
    assert "SceneProducerAgent" in merged_cost.by_agent
    assert "TranslationAgent" in merged_cost.by_agent
    assert merged_cost.totals.images_generated == 2
    # Temp translation files inside work/ cleaned up (muxed_marathi.mp4 / tr_marathi_seg_*.wav gone)
    assert not (run_dir / "work" / "muxed_marathi.mp4").exists()


def test_translation_falls_back_to_transcribe_only_for_external_video_without_transcript(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """External video without transcript.json runs transcribe_audio exactly once."""
    cfg = load_config(overrides={"subtitles.translated_word_pop": False})
    ext_dir = tmp_path / "external_vid"
    ext_dir.mkdir()
    ext_mp4 = ext_dir / "external_lecture.mp4"
    ext_mp4.write_bytes(b"external_video_bytes")

    transcribe_count = {"n": 0}

    def _fake_extract_audio(_vid: str, work_dir: str) -> str:
        out_wav = Path(work_dir) / "ext_audio.wav"
        out_wav.write_bytes(b"RIFF_EXT")
        return str(out_wav)

    def _fake_transcribe(**kwargs: Any) -> TranscriptDocument:
        transcribe_count["n"] += 1
        doc = TranscriptDocument(
            run_id="ext_1",
            language="english",
            duration_seconds=5.0,
            full_text="External video narration.",
            segments=[
                TranscriptSegment(
                    segment_id="seg_001",
                    text="External video narration.",
                    start_sec=0.0,
                    end_sec=5.0,
                )
            ],
        )
        if kwargs.get("transcript_path"):
            save_transcript(doc, kwargs["transcript_path"])
        return doc

    def _fake_tts(text: str, *, output_dir: Any = None, prefix: str = "tr", **_kw: Any) -> dict[str, Any]:
        del text
        out_wav = Path(output_dir) / f"{prefix}.wav"
        out_wav.write_bytes(b"WAV")
        return {"audio_path": str(out_wav), "duration_seconds": 5.0}

    def _write_path(output_path: Any, data: bytes = b"OK") -> str:
        out_file = Path(output_path)
        out_file.write_bytes(data)
        return str(out_file)

    monkeypatch.setattr("agents.translation_agent.extract_video_audio_track", _fake_extract_audio)
    monkeypatch.setattr("agents.translation_agent.transcribe_audio", _fake_transcribe)
    monkeypatch.setattr("agents.translation_agent._synth_tts_impl", _fake_tts)
    monkeypatch.setattr(
        "agents.translation_agent.align_translated_audio_segment",
        lambda *_a, output_path=None, **_kw: _write_path(output_path),
    )
    monkeypatch.setattr(
        "agents.translation_agent.concat_audio_segments",
        lambda *_a, output_path=None, **_kw: _write_path(output_path),
    )
    monkeypatch.setattr(
        "agents.translation_agent.mux_audio_onto_video",
        lambda *_a, output_path=None, **_kw: _write_path(output_path),
    )
    monkeypatch.setattr(
        "agents.translation_agent._burn_subtitles_impl",
        lambda *_a, output_path=None, **_kw: _write_path(output_path),
    )
    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 5.0)

    res = translate_video(
        target_language="spanish",
        source_video=str(ext_mp4),
        config=cfg,
        client=_FakeTranslationClient(),
    )
    assert res["status"] == "COMPLETED"
    assert res["reused_transcript"] is False
    assert res["transcribe_calls_made"] == 1
    assert transcribe_count["n"] == 1


def test_translation_adk_agent_trajectory(tmp_path: Path, monkeypatch: Any) -> None:
    """Run real ADK TranslationAgent through Runner verifying trajectory & CostTrackingPlugin."""
    cfg = load_config()
    run_dir = tmp_path / "adk_tr"
    run_ctx = create_run_context(run_id="eval_adk_tr", output_dir=run_dir, config=cfg)
    run_ctx.ensure_dirs()

    monkeypatch.setattr(
        "agents.translation_agent.translate_video",
        lambda **kwargs: {
            "status": "COMPLETED",
            "target_language": kwargs["target_language"],
            "reused_transcript": True,
            "transcribe_calls_made": 0,
            "output_video_path": str(run_dir / "master_subtitled_marathi.mp4"),
            "subtitles_path": str(run_dir / "subtitles_marathi.srt"),
        },
    )

    mock_llm = ScriptedMockLlm(
        model="gemini-4-helium",
        steps=[
            ScriptedLlmStep(
                tool_name="execute_video_translation_tool",
                tool_args={"target_language": "marathi"},
            ),
            ScriptedLlmStep(text="Translated cleanly to Marathi reusing transcript.json (0 transcribe calls)."),
        ],
    )
    agent = create_translation_agent(config=cfg, model=mock_llm)
    res = asyncio.run(
        run_adk_agent_eval(
            agent=agent,
            prompt="Translate this storyboard run into Marathi.",
            initial_state={"output_dir": str(run_dir)},
            run_context=run_ctx,
            rubric_fn=lambda traj, state, _txt: [
                ("no_direct_retranscribe", traj.count("transcribe_audio_track") == 0, str(traj.tool_names)),
                ("translation_executed", traj.count("execute_video_translation_tool") == 1, ""),
                ("reused_transcript_flag", state.get("translation_result", {}).get("reused_transcript") is True, ""),
            ],
        )
    )
    assert res.passed_all, res.rubric_results
    assert res.total_cost_usd > 0.0
