"""Full mocked end-to-end integration tests for Storyboard AI v2 ($0.00 live spend).

Runs strictly offline under ``tests/conftest.py`` network/GenAI blocker!
Exercises:
1. Real ADK 2.11 ``App`` + ``DatabaseSessionService(sqlite+aiosqlite)`` +
   ``CostTrackingPlugin`` + ``DirectorWorkflow``.
2. Multi-turn lifecycle:
   - Turn 1 (``create``): Intake -> StoryArchitect (``gemini-4-neon xhigh``) ->
     upfront cost estimate -> pauses at ``RequestInput`` HITL gate.
   - Turn 2 (HITL **revise**): Mutates ``ProductionPlan`` JSON (scene title &
     selective colors) -> re-pauses at ``RequestInput``.
   - Turn 3 (HITL **approve**): ExecutiveProducer schedules scenes -> SceneProducer
     + AVSync produce ``part_N_clean.mp4`` -> Master Assembly creates
     ``master_clean.mp4`` -> single-pass ``gemini-transcribe-1`` creates
     ``transcript.json`` + ``subtitles_english.srt`` -> burns
     ``master_subtitled_english.mp4`` -> saves ``manifest.json`` &
     ``cost_report.json`` -> safely cleans ``work/``!
3. ``translate`` EN -> Marathi reusing ``transcript.json`` (**asserts 0 additional
   ``gemini-transcribe-1`` calls**!), producing ``master_subtitled_marathi.mp4`` +
   ``subtitles_marathi.srt`` and updating ``manifest.json`` & ``cost_report.json``.
4. Real ``CostTrackingPlugin`` + ``RunCostLedger`` itemized assertions across
   agents, scenes, images, TTS, transcription, LLM thoughts tokens, and USD/min.
5. CLI ``main.py`` subcommands (``create``, ``translate``, ``resume``, ``pricing-refresh``)
   plus ``web/runner_service.py`` ``_invoke_translation_agent`` adapter compatibility!
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

from PIL import Image

import main as cli_main
from agents.director_agent import create_director_runner
from agents.translation_agent import translate_video
from core.config import load_config
from core.cost_engine import get_current_ledger
from core.manifest import (
    TranscriptDocument,
    TranscriptSegment,
    TranscriptWord,
    load_cost_report,
    load_manifest,
    load_transcript,
    save_transcript,
)
from core.run_context import create_run_context, run_context_scope
from google.genai import types
from tests.evals.eval_harness import make_fake_genai_response
from tools.grid_panel_tool import GridQualityReport
from tools.video_gen_provider import VideoGenResult


def _write_png(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (320, 180), color=(255, 255, 255)).save(path)
    return str(path)


def _write_bytes(path: Path, data: bytes = b"mock_media_payload") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)


class _E2EFakeGenaiClient:
    """Deterministic offline GenAI client simulating Neon xhigh + Helium medium responses."""

    def __init__(self) -> None:
        self.models = self
        self.calls: List[str] = []

    def generate_content(self, *, model: str, contents: Any, config: Any = None) -> Any:
        del config
        self.calls.append(model)
        prompt_str = str(contents)

        if "translating narration segments" in prompt_str.lower():
            return make_fake_genai_response(
                json.dumps(
                    {
                        "segments": [
                        {
                            "segment_id": "seg_001",
                            "translated_text": "१७८० मध्ये म्हैसूर रॉकेट्सनी युद्धाचा इतिहास बदलला.",
                        },
                        {
                            "segment_id": "seg_002",
                            "translated_text": "त्यांच्या लोखंडी नळ्यांनी आधुनिक अवकाश युगाची पायाभरणी केली.",
                        },
                        ]
                    },
                    ensure_ascii=False,
                ),
                prompt_tokens=400,
                output_tokens=110,
                thoughts_tokens=160,
            )

        if "revising an existing productionplan" in prompt_str.lower():
            return make_fake_genai_response(
                json.dumps(
                    {
                        "title": "Mysore Rockets 1780 (Cobalt Revised)",
                        "target_language": "english",
                        "clarifying_questions": [],
                        "scenes": [
                            {
                                "part_number": 1,
                                "title": "Battle of Pollilur (Revised)",
                                "synopsis": "Revised opening with cobalt blue selective accents.",
                                "execution_group": 1,
                                "use_prev_scene_ref": False,
                                "music_mood": "playful_anecdote",
                                "selective_colors": ["cobalt blue", "warm gold"],
                                "search_queries": ["Tipu Sultan portrait"],
                                "subscenes": [
                                    {
                                        "subscene_number": 1,
                                        "speaker": "Host",
                                        "voice_style": "warm playful cafe storyteller",
                                        "narration": "Scene 1 beat 1 epic opening hook narration.",
                                        "visual_description": (
                                            "Epic dramatic explosion rocket launch opening over battlefield 1.1."
                                        ),
                                        "is_motion_candidate": True,
                                    },
                                    {
                                        "subscene_number": 2,
                                        "speaker": "CoHost",
                                        "voice_style": "curious everyday friend",
                                        "narration": "Scene 1 beat 2 range comparison bar chart.",
                                        "visual_description": "Rocket range comparison bar chart and timeline 1.2.",
                                    },
                                    {
                                        "subscene_number": 3,
                                        "speaker": "Host",
                                        "voice_style": "calm reassuring teacher",
                                        "narration": "Scene 1 beat 3 iron tube blueprint.",
                                        "visual_description": "Whiteboard cobalt iron tube blueprint 1.3.",
                                    },
                                    {
                                        "subscene_number": 4,
                                        "speaker": "CoHost",
                                        "voice_style": "cheerful rhythmic rhyme",
                                        "narration": "Scene 1 beat 4 quiet whiteboard diagram.",
                                        "visual_description": "Quiet whiteboard rocket diagram 1.4.",
                                    },
                                ],
                            },
                            {
                                "part_number": 2,
                                "title": "Global Legacy of Rocketry",
                                "synopsis": "From Mysore to modern rocketry.",
                                "execution_group": 2,
                                "use_prev_scene_ref": True,
                                "selective_colors": ["cobalt blue", "crimson red"],
                                "search_queries": ["Srirangapatna Fort"],
                                "subscenes": [
                                    {
                                        "subscene_number": 1,
                                        "narration": "Scene 2 beat 1 legacy map.",
                                        "visual_description": "World map tracing rocketry spread 2.1.",
                                    },
                                    {
                                        "subscene_number": 2,
                                        "narration": "Scene 2 beat 2 engineering table.",
                                        "visual_description": "Engineering formula and blueprint 2.2.",
                                    },
                                    {
                                        "subscene_number": 3,
                                        "narration": "Scene 2 beat 3 archive study.",
                                        "visual_description": "Quiet museum notebook sketch 2.3.",
                                    },
                                    {
                                        "subscene_number": 4,
                                        "narration": "Scene 2 beat 4 radiant finale space launch.",
                                        "visual_description": (
                                            "Radiant finale cosmic rocket launch soaring into galaxy 2.4."
                                        ),
                                        "is_motion_candidate": True,
                                    },
                                ],
                            },
                        ],
                    }
                ),
                prompt_tokens=1100,
                output_tokens=550,
                thoughts_tokens=620,
            )

        if "storyarchitectagent" in prompt_str.lower():
            return make_fake_genai_response(
                json.dumps(
                    {
                        "title": "Mysore Rockets 1780",
                        "clarifying_questions": [
                            {"id": "palette", "question": "Prefer crimson or cobalt selective ink?"}
                        ],
                        "scenes": [
                            {
                                "part_number": 1,
                                "title": "Battle of Pollilur",
                                "synopsis": "Iron-cased rockets debut.",
                                "execution_group": 1,
                                "use_prev_scene_ref": False,
                                "selective_colors": ["crimson red", "warm gold"],
                                "search_queries": ["Tipu Sultan portrait"],
                                "subscenes": [
                                    {
                                        "subscene_number": i,
                                        "narration": f"Scene 1 beat {i} narration.",
                                        "visual_description": f"Whiteboard rocket sketch 1.{i}.",
                                    }
                                    for i in range(1, 5)
                                ],
                            },
                            {
                                "part_number": 2,
                                "title": "Legacy of Rocketry",
                                "synopsis": "Global impact.",
                                "execution_group": 2,
                                "use_prev_scene_ref": True,
                                "selective_colors": ["crimson red", "warm gold"],
                                "search_queries": ["Srirangapatna Fort"],
                                "subscenes": [
                                    {
                                        "subscene_number": i,
                                        "narration": f"Scene 2 beat {i} narration.",
                                        "visual_description": f"Whiteboard blueprint 2.{i}.",
                                    }
                                    for i in range(1, 5)
                                ],
                            },
                        ],
                    }
                ),
                prompt_tokens=950,
                output_tokens=520,
                thoughts_tokens=710,
            )

        # Default: Google Search grounding response
        return make_fake_genai_response(
            "In 1780, Hyder Ali and Tipu Sultan deployed iron-cased Mysore rockets at the Battle of Pollilur.",
            prompt_tokens=180,
            output_tokens=90,
            thoughts_tokens=110,
            grounding_queries=["Mysore Rockets 1780 Pollilur"],
        )


def test_e2e_create_hitl_revise_approve_cleanup_and_translate_marathi(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Full mocked E2E: create -> HITL revise -> approve -> produce -> cleanup -> translate EN->Marathi."""
    cfg = load_config(overrides={"execution.cleanup_work_dir": True})
    run_dir = tmp_path / "e2e_mysore_run"
    run_ctx = create_run_context(
        run_id="e2e_mysore_001",
        output_dir=run_dir,
        config=cfg,
        user_instruction="Create a 2-part whiteboard video about the Mysore Rockets of 1780.",
    )
    run_ctx.ensure_dirs()

    fake_client = _E2EFakeGenaiClient()
    transcribe_calls = {"count": 0}
    single_pass_tts_calls = {"count": 0}
    single_pass_tts_kwargs: List[Dict[str, Any]] = []
    foley_calls = {"count": 0}
    scene_sfx_calls: List[Dict[str, Any]] = []
    master_sfx_calls: List[Dict[str, Any]] = []
    proc_music_calls: List[Dict[str, Any]] = []
    bgm_calls = {"count": 0}
    bgm_ducks: List[float] = []
    burn_word_pop_args: List[Dict[str, Any]] = []
    concat_calls_seen: List[Dict[str, Any]] = []
    intro_outro_calls: List[str] = []
    draw_styles_seen: List[str] = []
    draw_fps_seen: List[int] = []
    motion_calls = {"count": 0}
    motion_resolutions_seen: List[str] = []
    frame0_extracts = {"count": 0}
    draw_end_durations: List[float] = []
    stitch_crossfades: List[float] = []
    liveliness_calls = {"count": 0}
    liveliness_primary_flags: List[bool] = []

    monkeypatch.setattr("tools.utils.get_genai_client", lambda **_kw: fake_client)

    def _fake_select_refs(**kwargs: Any) -> Dict[str, Any]:
        ref_p = _write_png(run_ctx.work_dir / f"ref_{len(kwargs.get('search_queries') or [])}.png")
        ledger = get_current_ledger()
        if ledger is not None:
            ledger.record_free_search(count=1, provider="ddgs:bing", agent_name="SceneProducerAgent")
        return {"selected_paths": [ref_p], "count": 1, "details": []}

    def _fake_gen_grid(**kwargs: Any) -> str:
        sid = kwargs.get("scene_id") or "part_1"
        passed_plan = kwargs.get("scene_plan") or {}
        assert "panels" in passed_plan and len(passed_plan["panels"]) == 4
        ledger = get_current_ledger()
        if ledger is not None:
            ledger.record_image_generation(
                model_id="gemini-nano-banana-3",
                count=1,
                resolution="2K",
                agent_name="SceneProducerAgent",
                scene_id=sid,
            )
        return _write_png(run_ctx.work_dir / f"grid_{sid}.png")

    def _fake_slice_grid(grid_image_path: str, **_kw: Any) -> List[str]:
        stem = Path(grid_image_path).stem
        return [_write_png(run_ctx.work_dir / f"{stem}_p{i}.png") for i in range(1, 5)]

    def _fake_eval_grid(**_kw: Any) -> GridQualityReport:
        return GridQualityReport(passed=True, expected_panel_count=4, detected_panel_count=4, overall_score=9)

    def _fake_segment(image_path: str, **_kw: Any) -> Any:
        seg = Path(image_path).with_suffix(".seg.json")
        seg.write_text("{}", encoding="utf-8")
        ledger = get_current_ledger()
        if ledger is not None:
            ledger.record_sam3_gpu(gpu_seconds=1.2, calls=1, agent_name="SceneProducerAgent")
        return SimpleNamespace(status="SUCCESS", json_path=str(seg), groups=["rocket", "smoke"])

    def _fake_animate(
        image_path: str,
        *,
        frame_rate: int = 24,
        draw_style: str = "",
        end_duration_sec: float = 1.0,
        **_kw: Any,
    ) -> Any:
        draw_end_durations.append(float(end_duration_sec))
        draw_styles_seen.append(str(draw_style))
        draw_fps_seen.append(int(frame_rate))
        vid = _write_bytes(Path(image_path).with_suffix(".draw.mp4"), b"draw_video_data")
        return SimpleNamespace(video_path=vid, duration_sec=5.5, mode="sam_segmented", error=None)

    def _fake_single_pass_scene_tts(beats: Any, *, scene_id: str = "", **kwargs: Any) -> Any:
        from tools.tts_tool import SceneNarrationResult

        single_pass_tts_calls["count"] += 1
        single_pass_tts_kwargs.append({"scene_id": scene_id, **kwargs})
        scene_wav = _write_bytes(run_ctx.work_dir / f"scene_{scene_id}_full.wav", b"RIFF_SCENE")
        beat_wavs = [
            _write_bytes(run_ctx.work_dir / f"scene_{scene_id}_b{i}.wav", b"RIFF_BEAT")
            for i in range(1, len(beats) + 1)
        ]
        ledger = get_current_ledger()
        if ledger is not None:
            ledger.record_tts(
                model_id=cfg.models.tts,
                audio_seconds=54.0,
                input_text_tokens=120,
                agent_name="SceneProducerAgent",
                scene_id=scene_id,
            )
        return SceneNarrationResult(
            scene_audio_path=scene_wav,
            total_duration_sec=54.0,
            beat_timings=[(i * 13.5, (i + 1) * 13.5) for i in range(len(beats))],
            beat_audio_paths=beat_wavs,
            language="english",
            mastered=True,
        )

    def _fake_foley(video_path: str, draw_windows: Any, output_path: Any = None, **_kw: Any) -> str:
        assert len(draw_windows) == 4
        foley_calls["count"] += 1
        return str(output_path or video_path)

    def _fake_scene_studio_sfx(video_path: str, **kwargs: Any) -> str:
        scene_sfx_calls.append({"video_path": video_path, **kwargs})
        return str(kwargs.get("output_path") or video_path)

    def _fake_proc_music(scenes: Any, duration_sec: float, output_path: Any = None, **kwargs: Any) -> Any:
        from agents.music_composer import MusicCompositionResult

        wav_path = _write_bytes(
            Path(output_path or (run_ctx.work_dir / "proc_music.wav")),
            b"RIFF_PROC_MUSIC",
        )
        proc_music_calls.append({"scenes": len(scenes), "duration_sec": duration_sec, **kwargs})
        return MusicCompositionResult(
            status="success",
            audio_path=wav_path,
            duration_sec=duration_sec,
            sections_rendered=max(1, len(scenes)),
            cost_usd=0.0,
        )

    def _fake_master_studio_sfx(video_path: str, **kwargs: Any) -> str:
        master_sfx_calls.append({"video_path": video_path, **kwargs})
        return str(kwargs.get("output_path") or video_path)

    def _fake_bgm_gen(**_kw: Any) -> str:
        bgm_calls["count"] += 1
        ledger = get_current_ledger()
        if ledger is not None:
            ledger.record_bgm(model_id=cfg.models.bgm, tracks=1, agent_name="DirectorWorkflow")
        return _write_bytes(run_ctx.work_dir / "lyria_bgm.wav", b"RIFF_BGM")

    def _fake_bgm_mix(
        video_path: str,
        _bgm: str = "",
        *,
        output_path: Any = None,
        ducking_db: float = -22.0,
        **_kw: Any,
    ) -> str:
        del video_path, _bgm
        bgm_ducks.append(float(ducking_db))
        return _write_bytes(Path(output_path), b"master_clean_bgm_mixed")

    def _fake_extract_frame0(video_path: str, **_kw: Any) -> str:
        frame0_extracts["count"] += 1
        return _write_png(run_ctx.work_dir / f"omni_frame0_{Path(video_path).stem}.png")

    def _fake_motion(
        *_a: Any,
        subscene_id: str = "",
        resolution: str = "360p",
        **_kw: Any,
    ) -> VideoGenResult:
        motion_calls["count"] += 1
        motion_resolutions_seen.append(str(resolution))
        run_ctx.record_video_call_success(subscene_id)
        vid = _write_bytes(run_ctx.work_dir / f"omni_{subscene_id}.mp4", b"omni_video_data")
        omni_model = cfg.models.video_gen
        ledger = get_current_ledger()
        if ledger is not None:
            ledger.record_video_generation(
                model_id=omni_model,
                duration_seconds=5.0,
                resolution=str(resolution),
                agent_name="SceneProducerAgent",
                subscene_id=subscene_id,
            )
        return VideoGenResult(
            status="success",
            video_path=vid,
            model_id=omni_model,
            requested_resolution=str(resolution),
            output_resolution="720p",
            upscaled_from_360p=(str(resolution) == "360p"),
            duration_seconds=5.0,
            subscene_id=subscene_id,
        )

    def _fake_stitch(
        draw_video_path: str = "",
        motion_video_path: str = "",
        *,
        crossfade_sec: float = 0.0,
        **_kw: Any,
    ) -> str:
        del draw_video_path
        stitch_crossfades.append(float(crossfade_sec))
        return _write_bytes(
            Path(motion_video_path).with_name("stitched_" + Path(motion_video_path).name),
            b"stitched_mp4",
        )

    def _fake_liveliness(**kwargs: Any) -> Any:
        from agents.liveliness_agent import LivelinessResult

        liveliness_calls["count"] += 1
        liveliness_primary_flags.append(bool(kwargs.get("is_primary_code_animator", False)))
        sub_id = kwargs.get("subscene_id") or f"sub_{liveliness_calls['count']}"
        vid = _write_bytes(run_ctx.work_dir / f"live_{sub_id}.mp4", b"liveliness_canvas_mp4")
        return LivelinessResult(
            status="success",
            video_path=vid,
            duration_sec=float(kwargs.get("duration_sec", 3.0)),
            frame_count=75,
            backend="canvas_2d",
            attempts=1,
        )

    def _fake_tts(
        text: str,
        *,
        language: str = "english",
        output_dir: Any = None,
        prefix: str = "tts",
        subscene_id: str = "",
        **_kw: Any,
    ) -> Dict[str, Any]:
        del text
        out_dir = Path(output_dir or run_ctx.work_dir)
        wav = _write_bytes(out_dir / f"{prefix}_{language}_{subscene_id}.wav", b"RIFF_TTS_WAV")
        ledger = get_current_ledger()
        if ledger is not None:
            ledger.record_tts(
                model_id=cfg.models.tts,
                audio_seconds=13.5,
                input_text_tokens=30,
                agent_name="SceneProducerAgent" if language == "english" else "TranslationAgent",
            )
        return {"audio_path": wav, "duration_seconds": 13.5}

    def _fake_merge(video_path: Any, audio_path: Any, output_path: Any = None, output_dir: Any = None) -> str:
        del audio_path
        target = (
            Path(output_path)
            if output_path
            else Path(output_dir or run_ctx.work_dir) / f"merged_{Path(video_path).stem}.mp4"
        )
        return _write_bytes(target, b"merged_subscene_mp4")

    def _fake_concat(
        scene_video_paths: List[str],
        output_filename: str = "master_clean.mp4",
        output_dir: Any = None,
        **kwargs: Any,
    ) -> str:
        assert len(scene_video_paths) >= 1
        concat_calls_seen.append(
            {
                "output_filename": output_filename,
                "transition": kwargs.get("transition"),
                "transition_sec": kwargs.get("transition_sec"),
                "breath_sec": kwargs.get("breath_sec"),
                "fps": kwargs.get("fps"),
            }
        )
        target = Path(output_dir or run_dir) / output_filename
        return _write_bytes(target, b"concatenated_mp4_payload")

    def _fake_extract_audio(_vid: str, work_dir: str) -> str:
        return _write_bytes(Path(work_dir) / "master_audio.wav", b"RIFF_MASTER_AUDIO")

    def _fake_transcribe_tool_fn(**kwargs: Any) -> Dict[str, Any]:
        transcribe_calls["count"] += 1
        t_path = Path(kwargs.get("transcript_path") or (run_dir / "transcript.json"))
        s_path = Path(kwargs.get("srt_path") or (run_dir / "subtitles_english.srt"))
        doc = TranscriptDocument(
            run_id=run_ctx.run_id,
            language="english",
            duration_seconds=52.0,
            full_text="In 1780 Mysore rockets changed battle history. Their iron tubes inspired modern rocketry.",
            words=[
                TranscriptWord(word="Mysore", start_sec=0.5, end_sec=1.0),
                TranscriptWord(word="rockets", start_sec=1.0, end_sec=1.5),
            ],
            segments=[
                TranscriptSegment(
                    segment_id="seg_001",
                    text="In 1780 Mysore rockets changed battle history.",
                    start_sec=0.0,
                    end_sec=26.0,
                ),
                TranscriptSegment(
                    segment_id="seg_002",
                    text="Their iron tubes inspired modern rocketry.",
                    start_sec=26.0,
                    end_sec=52.0,
                ),
            ],
        )
        save_transcript(doc, t_path)
        s_path.write_text(
            "1\n00:00:00,000 --> 00:00:26,000\nIn 1780 Mysore rockets changed battle history.\n",
            encoding="utf-8",
        )
        ledger = get_current_ledger()
        if ledger is not None:
            ledger.record_transcribe(
                model_id="gemini-transcribe-1",
                audio_seconds=52.0,
                agent_name="DirectorWorkflow",
            )
        return {
            "transcript_path": str(t_path),
            "srt_path": str(s_path),
            "language": "english",
            "duration_seconds": 52.0,
            "word_count": 2,
            "segment_count": 2,
        }

    def _fake_intro_bumper(*_a: Any, output_path: Any = None, **_kw: Any) -> str:
        intro_outro_calls.append("intro")
        assert transcribe_calls["count"] == 1  # Story body transcribed BEFORE intro bumper!
        return _write_bytes(Path(output_path or (run_ctx.work_dir / "intro.mp4")), b"intro_bumper")

    def _fake_outro_bumper(*_a: Any, output_path: Any = None, **_kw: Any) -> str:
        intro_outro_calls.append("outro")
        return _write_bytes(Path(output_path or (run_ctx.work_dir / "outro.mp4")), b"outro_bumper")

    def _fake_burn(
        video_path: Any,
        srt_path: Any,
        output_path: Any = None,
        language: str = "english",
        transcript_doc: Any = None,
        accent_hex: Any = None,
        word_pop: Any = None,
        **_kw: Any,
    ) -> str:
        del video_path
        assert Path(srt_path).is_file()
        first_word_s = (
            transcript_doc.words[0].start_sec
            if (transcript_doc and transcript_doc.words)
            else None
        )
        first_seg_s = (
            transcript_doc.segments[0].start_sec
            if (transcript_doc and transcript_doc.segments)
            else None
        )
        burn_word_pop_args.append(
            {
                "language": language,
                "has_transcript_doc": transcript_doc is not None,
                "first_word_start": first_word_s,
                "first_seg_start": first_seg_s,
                "accent_hex": accent_hex,
                "word_pop": word_pop,
            }
        )
        target = Path(output_path or (run_dir / f"master_subtitled_{language}.mp4"))
        return _write_bytes(target, f"subtitled_{language}_mp4".encode("utf-8"))

    monkeypatch.setattr("agents.scene_producer._select_refs_impl", _fake_select_refs)
    monkeypatch.setattr("agents.scene_producer._gen_grid_impl", _fake_gen_grid)
    monkeypatch.setattr("agents.scene_producer._slice_grid_impl", _fake_slice_grid)
    monkeypatch.setattr("agents.scene_producer._eval_grid_impl", _fake_eval_grid)
    monkeypatch.setattr("agents.scene_producer.segment_panel", _fake_segment)
    monkeypatch.setattr("agents.scene_producer.animate_panel_drawing", _fake_animate)
    monkeypatch.setattr("agents.scene_producer.generate_subscene_motion_video", _fake_motion)
    monkeypatch.setattr("agents.scene_producer.extract_video_first_frame", _fake_extract_frame0)
    monkeypatch.setattr("agents.scene_producer.stitch_hand_draw_and_motion", _fake_stitch)
    monkeypatch.setattr("agents.scene_producer.synthesize_scene_narration_and_align", _fake_single_pass_scene_tts)
    monkeypatch.setattr("agents.scene_producer._synth_tts_impl", _fake_tts)
    monkeypatch.setattr("agents.scene_producer.concatenate_scene_videos_tool_fn", _fake_concat)
    monkeypatch.setattr("agents.scene_producer.mix_marker_foley", _fake_foley)
    monkeypatch.setattr("agents.scene_producer.mix_studio_sound_design", _fake_scene_studio_sfx)
    monkeypatch.setattr(
        "agents.av_sync_agent.extract_video_final_frame",
        lambda *_a, **_kw: _write_png(run_ctx.work_dir / "handoff.png"),
    )
    monkeypatch.setattr("agents.av_sync_agent.generate_panel_liveliness", _fake_liveliness)
    monkeypatch.setattr("agents.av_sync_agent.concatenate_scene_videos_tool_fn", _fake_concat)
    monkeypatch.setattr("agents.av_sync_agent.merge_audio_video_tool_fn", _fake_merge)
    monkeypatch.setattr("agents.av_sync_agent._synth_tts_impl", _fake_tts)
    monkeypatch.setattr("agents.director_agent.concatenate_scene_videos_tool_fn", _fake_concat)
    monkeypatch.setattr("agents.director_agent.generate_bgm_track", _fake_bgm_gen)
    monkeypatch.setattr("agents.director_agent.mix_bgm_with_narration", _fake_bgm_mix)
    monkeypatch.setattr("agents.director_agent.compose_procedural_soundtrack_for_plan", _fake_proc_music)
    monkeypatch.setattr("agents.director_agent.mix_studio_sound_design", _fake_master_studio_sfx)
    monkeypatch.setattr("agents.director_agent.generate_intro_bumper", _fake_intro_bumper)
    monkeypatch.setattr("agents.director_agent.generate_outro_bumper", _fake_outro_bumper)
    monkeypatch.setattr("agents.director_agent.extract_video_audio_track", _fake_extract_audio)
    monkeypatch.setattr("agents.director_agent.transcribe_audio_tool_fn", _fake_transcribe_tool_fn)
    monkeypatch.setattr("agents.director_agent.burn_subtitles", _fake_burn)
    monkeypatch.setattr(
        "tools.utils.get_video_duration",
        lambda path: (
            2.5
            if "intro" in str(path)
            else (3.0 if "outro" in str(path) else (57.5 if "master" in str(path) else 10.5))
        ),
    )
    monkeypatch.setattr("tools.utils.get_audio_duration", lambda _p: 13.5)

    # Execute full 3-turn ADK Workflow through REAL App + DatabaseSessionService(sqlite+aiosqlite) + CostTrackingPlugin
    async def _run_full_workflow() -> Dict[str, Any]:
        with run_context_scope(run_ctx):
            app, runner, session_service = create_director_runner(
                run_context=run_ctx,
                db_path=run_dir / "sessions.db",
                in_memory=False,
            )
            assert app.context_cache_config is not None
            assert app.resumability_config is not None
            assert len(app.plugins) == 1

            try:
                sess = await session_service.create_session(
                    app_name="storyboard_agent",
                    user_id="e2e_user",
                    state={
                        "run_id": run_ctx.run_id,
                        "story_topic": "Create a 2-part whiteboard video about the Mysore Rockets of 1780.",
                        "requested_parts": 2,
                        "output_dir": str(run_dir),
                        "work_dir": str(run_ctx.work_dir),
                    },
                )

                # Turn 1: Plan & pause at HITL gate
                t1_paused = False
                async for event in runner.run_async(
                    session_id=sess.id,
                    user_id="e2e_user",
                    new_message=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text="Create a 2-part video on Mysore Rockets 1780.")],
                    ),
                ):
                    if event.content and event.content.parts:
                        for part in event.content.parts:
                            if getattr(part, "function_call", None) and "request_input" in part.function_call.name:
                                t1_paused = True
                assert t1_paused is True

                sess_t1 = await session_service.get_session(
                    app_name="storyboard_agent", user_id="e2e_user", session_id=sess.id
                )
                assert sess_t1.state["production_plan"]["revision_number"] == 0
                assert float(sess_t1.state["estimated_cost_report"]["estimated_total_usd"]) > 0.0

                # Turn 2: HITL Revise (mutates plan JSON -> cobalt blue + revised title, re-pauses!)
                t2_paused = False
                async for event in runner.run_async(
                    session_id=sess.id,
                    user_id="e2e_user",
                    new_message=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text="Revise scene 1 to use cobalt blue selective accents.")],
                    ),
                ):
                    if event.content and event.content.parts:
                        for part in event.content.parts:
                            if getattr(part, "function_call", None) and "request_input" in part.function_call.name:
                                t2_paused = True
                assert t2_paused is True

                sess_t2 = await session_service.get_session(
                    app_name="storyboard_agent", user_id="e2e_user", session_id=sess.id
                )
                assert sess_t2.state["production_plan"]["revision_number"] == 1
                assert "cobalt blue" in sess_t2.state["storyboard_script"][0]["selective_colors"]
                # Regression (#44 fix #4): manifest.json planned_scenes updated IMMEDIATELY after Turn-2 revision!
                rev_manifest = load_manifest(run_dir / "manifest.json")
                planned_after_rev = rev_manifest.config_snapshot.get("planned_scenes") or []
                assert len(planned_after_rev) == 2
                assert "cobalt blue" in planned_after_rev[0]["selective_colors"]
                assert "Revised" in planned_after_rev[0]["title"]
                # Regression (#44 fix #2): grounding was attributed to story_architect, NEVER 'unknown'!
                turn2_cost = load_cost_report(run_dir / "cost_report.json")
                assert "unknown" not in turn2_cost.by_agent
                assert "story_architect" in turn2_cost.by_agent

                # Turn 3: HITL Approve -> Execute -> Master Assembly -> Single-pass Transcribe -> Cleanup
                async for _ in runner.run_async(
                    session_id=sess.id,
                    user_id="e2e_user",
                    new_message=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text="Approved! Go ahead and render.")],
                    ),
                ):
                    pass

                sess_t3 = await session_service.get_session(
                    app_name="storyboard_agent", user_id="e2e_user", session_id=sess.id
                )
                return dict(sess_t3.state)
            finally:
                await session_service.close()

    final_state = asyncio.run(_run_full_workflow())

    # Verify all persistent run artifacts exist and work/ was safely cleaned!
    assert (run_dir / "master_clean.mp4").is_file()
    assert (run_dir / "master_subtitled_english.mp4").is_file()
    assert (run_dir / "subtitles_english.srt").is_file()
    assert (run_dir / "transcript.json").is_file()
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "cost_report.json").is_file()
    assert (run_dir / "sessions.db").is_file()
    assert not (run_dir / "work").exists(), "work/ directory must be safely purged after verified assembly!"
    assert transcribe_calls["count"] == 1
    assert single_pass_tts_calls["count"] == 2  # RV3/RV6: 1 continuous dual-voice TTS pass per scene
    assert single_pass_tts_kwargs[0]["beat_speakers"] == ["Host", "CoHost", "Host", "CoHost"]
    assert single_pass_tts_kwargs[0]["dual_voice_enabled"] is True
    assert single_pass_tts_kwargs[0]["speaking_rate"] == 0.88
    assert foley_calls["count"] == 0  # RV4+: superseded by unified mix_studio_sound_design
    assert len(scene_sfx_calls) == 2  # RV4+: studio procedural SFX bus per scene (NO ambient bed yet)
    assert all(
        len(call["draw_windows"]) == 4
        and len(call["transition_times"]) == 3
        and call["enable_ambient_bed"] is False
        for call in scene_sfx_calls
    )
    assert len(proc_music_calls) == 1  # RV6: $0.00 code-composed chapter-reactive soundtrack!
    assert len(master_sfx_calls) == 1  # RV6: ducked procedural soundtrack + chapter swell on master!
    assert master_sfx_calls[0]["enable_ambient_bed"] is True
    assert master_sfx_calls[0]["enable_chapter_swell"] is True
    assert master_sfx_calls[0]["music_bed_path"] is not None
    assert master_sfx_calls[0]["music_bed_volume_db"] == -22.0
    assert len(master_sfx_calls[0]["chapter_times"]) == 1
    assert draw_styles_seen == ["ink_stroke"] * 8  # RV3 continuous ink-stroke drawing
    assert draw_fps_seen == [24] * 8  # RV3 unified 24 fps
    assert bgm_calls["count"] == 0  # RV4/RV6 default: Lyria BGM OFF ($0.00 procedural soundtrack!)
    assert not bgm_ducks
    # Transition polish (#146): calm non-overlapping fadewhite with 0.35s sub-scene & 0.65s chapter pauses
    part_concats = [c for c in concat_calls_seen if c["output_filename"].startswith("part_")]
    master_concats = [c for c in concat_calls_seen if c["output_filename"] == "master_clean.mp4"]
    live_concats = [c for c in concat_calls_seen if c["output_filename"].startswith("liveliness_")]
    assert len(part_concats) == 2
    assert all(
        c["transition"] == "fadewhite" and c["transition_sec"] == 0.45 and c["breath_sec"] == 0.35
        for c in part_concats
    )
    assert len(master_concats) == 2  # Body assembly (fadewhite 0.65s) + bumper wrap (transition='none', 0.0)
    assert master_concats[0]["transition"] == "fadewhite"
    assert master_concats[0]["transition_sec"] == 0.45
    assert master_concats[0]["breath_sec"] == 0.65
    assert master_concats[1]["transition"] == "none"
    assert master_concats[1]["breath_sec"] == 0.0
    assert intro_outro_calls == ["intro", "outro"]
    assert len(live_concats) == 8
    assert all(c["transition"] == "none" and c["breath_sec"] == 0.0 for c in live_concats)
    # Verify +2.5s intro timestamp shift persisted to transcript.json & passed to burn_subtitles!
    assert burn_word_pop_args[0]["has_transcript_doc"] is True
    assert burn_word_pop_args[0]["first_word_start"] == 3.0  # 0.5 + 2.5
    assert burn_word_pop_args[0]["first_seg_start"] == 2.5  # 0.0 + 2.5
    assert burn_word_pop_args[0]["word_pop"] is True
    assert str(burn_word_pop_args[0]["accent_hex"]).startswith("#")
    shifted_tx = load_transcript(run_dir / "transcript.json")
    assert shifted_tx.segments[0].start_sec == 2.5
    assert shifted_tx.words[0].start_sec == 3.0
    created_manifest = load_manifest(run_dir / "manifest.json")
    assert created_manifest.config_snapshot.get("intro_duration_sec") == 2.5
    assert created_manifest.config_snapshot.get("outro_duration_sec") == 3.0
    # RV6 Hook-First Ultra-Lean Motion: 1/8 Opening Hook Omni Hero 720p (part_1_sub_1) + 7/8 primary SB.*!
    assert motion_calls["count"] == 1
    assert motion_resolutions_seen == ["720p"]
    assert frame0_extracts["count"] == 1  # RV2.5 pixel-exact Frame #0 on the Opening Hook Hero clip
    assert draw_end_durations.count(0.0) == 1
    assert draw_end_durations.count(1.0) == 7
    assert stitch_crossfades == [0.0]
    assert liveliness_calls["count"] == 8  # 7 primary code_animation + 1 post-Omni continuation
    assert liveliness_primary_flags.count(True) == 7
    assert liveliness_primary_flags.count(False) == 1
    motion_plan_state = final_state.get("motion_directive_plan") or {}
    assert motion_plan_state.get("hero_count") == 1
    assert motion_plan_state.get("code_count") == 7
    assert final_state["final_movie_path"] == str(run_dir / "master_subtitled_english.mp4")

    # Verify itemized cost_report.json ledger
    cost_report = load_cost_report(run_dir / "cost_report.json")
    assert cost_report.total_cost_usd > 0.0
    assert cost_report.usd_per_minute is not None and cost_report.usd_per_minute > 0.0
    assert cost_report.totals.images_generated == 2
    assert cost_report.totals.thoughts_tokens > 0
    assert cost_report.totals.transcribe_seconds == 52.0
    assert "StoryArchitectAgent" in cost_report.by_agent
    assert "SceneProducerAgent" in cost_report.by_agent
    assert "part_1" in cost_report.by_scene
    assert "part_2" in cost_report.by_scene

    # Step 2: Translate EN -> Marathi reusing transcript.json (ZERO re-transcription!)
    monkeypatch.setattr("agents.translation_agent._synth_tts_impl", _fake_tts)
    monkeypatch.setattr(
        "agents.translation_agent.align_translated_audio_segment",
        lambda *_a, output_path=None, **_kw: _write_bytes(Path(output_path), b"ALIGNED"),
    )
    monkeypatch.setattr(
        "agents.translation_agent.concat_audio_segments",
        lambda *_a, output_path=None, **_kw: _write_bytes(Path(output_path), b"MARATHI_AUDIO"),
    )
    monkeypatch.setattr(
        "agents.translation_agent.mux_audio_onto_video",
        lambda *_a, output_path=None, **_kw: _write_bytes(Path(output_path), b"MARATHI_MUX"),
    )
    monkeypatch.setattr("agents.translation_agent._burn_subtitles_impl", _fake_burn)
    monkeypatch.setattr(
        "agents.translation_agent.transcribe_audio",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Must NOT re-transcribe during translation!")),
    )

    with run_context_scope(run_ctx):
        tr_res = translate_video(
            target_language="marathi",
            run_dir=str(run_dir),
            word_pop=False,
            config=cfg,
            client=fake_client,
        )

    assert tr_res["status"] == "COMPLETED"
    assert tr_res["reused_transcript"] is True
    assert tr_res["transcribe_calls_made"] == 0
    assert transcribe_calls["count"] == 1  # Still exactly 1 from create; 0 during translate!
    assert (run_dir / "master_subtitled_marathi.mp4").is_file()
    assert (run_dir / "subtitles_marathi.srt").is_file()
    assert "म्हैसूर" in (run_dir / "subtitles_marathi.srt").read_text(encoding="utf-8")

    updated_manifest = load_manifest(run_dir / "manifest.json")
    assert updated_manifest.work_dir_cleaned is True
    assert "english" in updated_manifest.artifacts.master_subtitled_videos
    assert "marathi" in updated_manifest.artifacts.master_subtitled_videos
    assert "marathi" in updated_manifest.artifacts.translations

    final_cost = load_cost_report(run_dir / "cost_report.json")
    assert "TranslationAgent" in final_cost.by_agent
    assert final_cost.total_cost_usd > cost_report.total_cost_usd


def test_cli_subcommands_pricing_refresh_and_parser(tmp_path: Path, monkeypatch: Any) -> None:
    """Smoke-test main.py CLI parser and offline pricing-refresh subcommand."""
    parser = cli_main.build_cli_parser()

    c_args = parser.parse_args(
        ["create", "Mysore Rockets", "--parts", "2", "--language", "marathi", "--auto-approve"]
    )
    assert c_args.command == "create"
    assert c_args.parts == 2
    assert c_args.language == "marathi"
    assert c_args.auto_approve is True

    t_args = parser.parse_args(
        ["translate", "--run-dir", str(tmp_path), "--target-language", "hindi"]
    )
    assert t_args.command == "translate"
    assert t_args.target_language == "hindi"

    r_args = parser.parse_args(["resume", "--run-dir", str(tmp_path)])
    assert r_args.command == "resume"

    p_args = parser.parse_args(["pricing-refresh", "--as-of", "2026-12-26"])
    assert p_args.command == "pricing-refresh"

    # Offline pricing-refresh degrades gracefully (no outbound calls!) and resolves all v2 models
    monkeypatch.setattr(
        "core.pricing_registry.PricingRegistry.refresh_from_online",
        lambda _self, force=False: False,
    )
    summary = cli_main.handle_pricing_refresh_command(p_args)
    assert "gemini-4-neon" in summary["models"]
    assert "gemini-4-helium" in summary["models"]
    assert "gemini-nano-banana-3" in summary["models"]
    assert "lyria-3.5" in summary["models"]


def test_web_studio_adapter_binds_cleanly_to_director_and_translation_agent(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Verify web/runner_service.py binds directly to v2 director_agent and translation_agent."""
    import sys

    project_root = str(Path(__file__).resolve().parents[3])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from web.runner_service import RunnerService

    out_base = tmp_path / "web_out"
    out_base.mkdir()
    svc = RunnerService(output_base_dir=str(out_base))
    run = svc.create_run(topic="Web Adapter Integration Check")
    director_wf = svc._build_director_agent(run)  # pylint: disable=protected-access
    assert director_wf.name == "director_workflow"

    # Seed clean master + transcript.json and verify RunnerService.execute_translation calls our translation_agent
    run_folder = Path(run.output_dir)
    (run_folder / "master_clean.mp4").write_bytes(b"clean_mp4")
    save_transcript(
        TranscriptDocument(
            run_id=run.run_id,
            language="english",
            duration_seconds=4.0,
            full_text="Hello world.",
            segments=[TranscriptSegment(segment_id="seg_001", text="Hello world.", start_sec=0.0, end_sec=4.0)],
        ),
        run_folder / "transcript.json",
    )

    # Verify real agents.translation_agent.translate_video signature matches web/runner_service.py adapter!
    import inspect

    real_params = set(inspect.signature(translate_video).parameters.keys())
    expected_web_params = {
        "source_video",
        "video_path",
        "source_folder",
        "run_dir",
        "output_dir",
        "target_language",
        "transcript_path",
        "voice_name",
        "burn_subtitles",
    }
    assert expected_web_params.issubset(real_params)

    def _fake_translate(
        *,
        target_language: str,
        source_video: str = "",
        transcript_path: str = "",
        **_kw: Any,
    ) -> Dict[str, Any]:
        assert source_video.endswith("master_clean.mp4")
        assert transcript_path.endswith("transcript.json")
        return {
            "status": "COMPLETED",
            "output_video_path": str(
                run_folder / f"master_subtitled_{target_language.lower()}.mp4"
            ),
            "subtitles_path": str(run_folder / f"subtitles_{target_language.lower()}.srt"),
            "reused_transcript": True,
        }

    monkeypatch.setattr("agents.translation_agent.translate_video", _fake_translate)

    job = svc.create_translation_job(run_id=run.run_id, target_language="Marathi")
    assert job.reused_transcript is True
    job_result = asyncio.run(svc.execute_translation(job))
    assert job_result["status"] == "COMPLETED", job_result
    assert job_result["reused_transcript"] is True
    assert job_result["output_video_url"].endswith("master_subtitled_marathi.mp4")


def test_cli_resume_hydrates_unstarted_scenes_and_runs_master_assembly(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Regression test: `main.py resume` skips completed Scene 1, runs unstarted Scene 2 with
    preserved metadata from `config_snapshot['planned_scenes']`, and completes master assembly!
    """
    from core.manifest import RunManifest, SceneManifestEntry, SubSceneManifestEntry, save_manifest

    run_dir = tmp_path / "interrupted_run"
    work_dir = run_dir / "work"
    work_dir.mkdir(parents=True)

    # Scene 1 already completed on disk; Scene 2 was NEVER started (only in planned_scenes)
    part1_mp4 = _write_bytes(work_dir / "part_1_clean.mp4", b"part1_clean")
    part1_last_panel = _write_png(work_dir / "part_1_panel_4.png")

    planned_scenes = [
        {
            "part_number": 1,
            "scene_id": "part_1",
            "title": "Scene 1 Done",
            "synopsis": "Completed before crash",
            "execution_group": 1,
            "use_prev_scene_ref": False,
            "selective_colors": ["crimson red"],
            "search_queries": ["Tipu Sultan"],
            "subscenes": [{"subscene_number": 1, "narration": "S1", "visual_description": "V1"}],
        },
        {
            "part_number": 2,
            "scene_id": "part_2",
            "title": "Scene 2 Unstarted",
            "synopsis": "Must run on resume with preserved metadata",
            "execution_group": 2,
            "use_prev_scene_ref": True,
            "selective_colors": ["cobalt blue", "warm gold"],
            "search_queries": ["Srirangapatna Fort"],
            "subscenes": [{"subscene_number": 1, "narration": "S2", "visual_description": "V2"}],
        },
    ]

    manifest = RunManifest(
        run_id="resume_test_01",
        title="Interrupted Mysore Story",
        status="producing",
        target_language="english",
        config_snapshot={"planned_scenes": planned_scenes},
        total_scenes=2,
        scenes=[
            SceneManifestEntry(
                scene_id="part_1",
                scene_number=1,
                status="completed",
                scene_video_path=part1_mp4,
                duration_seconds=10.0,
                subscenes=[
                    SubSceneManifestEntry(
                        subscene_id="part_1_sub_1",
                        panel_index=1,
                        narration_beat="S1",
                        panel_image_path=part1_last_panel,
                        duration_seconds=10.0,
                    )
                ],
            )
        ],
    )
    save_manifest(manifest, run_dir / "manifest.json")

    dispatched_scenes: List[Dict[str, Any]] = []
    seen_prev_refs: List[Any] = []

    def _fake_produce_scene(scene_plan: Dict[str, Any], *, prev_scene_ref: Any = None, **_kw: Any) -> Any:
        from agents.scene_producer import SceneProductionResult

        dispatched_scenes.append(scene_plan)
        seen_prev_refs.append(prev_scene_ref)
        p_num = int(scene_plan["part_number"])
        out_v = _write_bytes(work_dir / f"part_{p_num}_clean.mp4", b"part2_clean")
        return SceneProductionResult(
            part_number=p_num,
            scene_id=f"part_{p_num}",
            status="completed",
            part_clean_video_path=out_v,
            duration_seconds=12.0,
        )

    def _fake_concat(
        scene_video_paths: List[str],
        output_filename: str = "master_clean.mp4",
        output_dir: Any = None,
        **_kw: Any,
    ) -> str:
        # 2 clips for story body (part_1 + part_2), 3 clips for intro + master_clean + outro wrap!
        assert len(scene_video_paths) in (2, 3)
        return _write_bytes(Path(output_dir or run_dir) / output_filename, b"resumed_master_clean")

    def _fake_extract_audio(_vid: str, wdir: str) -> str:
        return _write_bytes(Path(wdir) / "resumed_master_audio.wav", b"RIFF_AUDIO")

    def _fake_transcribe(**kwargs: Any) -> Dict[str, Any]:
        t_path = Path(kwargs["transcript_path"])
        s_path = Path(kwargs["srt_path"])
        save_transcript(
            TranscriptDocument(
                run_id="resume_test_01",
                language="english",
                duration_seconds=22.0,
                full_text="Resumed narration.",
                segments=[
                    TranscriptSegment(
                        segment_id="seg_001",
                        text="Resumed narration.",
                        start_sec=0.0,
                        end_sec=22.0,
                    )
                ],
            ),
            t_path,
        )
        s_path.write_text("1\n00:00:00,000 --> 00:00:22,000\nResumed narration.\n", encoding="utf-8")
        return {"transcript_path": str(t_path), "srt_path": str(s_path)}

    def _fake_burn(*_a: Any, output_path: Any = None, **_kw: Any) -> str:
        return _write_bytes(Path(output_path), b"resumed_subtitled_mp4")

    monkeypatch.setattr("agents.executive_producer.produce_scene", _fake_produce_scene)
    monkeypatch.setattr("agents.director_agent.concatenate_scene_videos_tool_fn", _fake_concat)
    monkeypatch.setattr("agents.director_agent.generate_bgm_track", lambda **_kw: None)
    monkeypatch.setattr(
        "agents.director_agent.compose_procedural_soundtrack_for_plan",
        lambda *_a, **_kw: SimpleNamespace(status="skipped", audio_path=None),
    )
    monkeypatch.setattr(
        "agents.director_agent.mix_studio_sound_design",
        lambda video_path, output_path=None, **_kw: str(output_path or video_path),
    )
    monkeypatch.setattr(
        "agents.director_agent.generate_intro_bumper",
        lambda *_a, output_path=None, **_kw: _write_bytes(Path(output_path), b"resume_intro"),
    )
    monkeypatch.setattr(
        "agents.director_agent.generate_outro_bumper",
        lambda *_a, output_path=None, **_kw: _write_bytes(Path(output_path), b"resume_outro"),
    )
    monkeypatch.setattr("agents.director_agent.extract_video_audio_track", _fake_extract_audio)
    monkeypatch.setattr("agents.director_agent.transcribe_audio_tool_fn", _fake_transcribe)
    monkeypatch.setattr("agents.director_agent.burn_subtitles", _fake_burn)
    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 22.0)

    parser = cli_main.build_cli_parser()
    r_args = parser.parse_args(["resume", "--run-dir", str(run_dir)])
    res = cli_main.handle_resume_command(r_args)

    assert res["skipped_resumed_scenes"] == [1]
    assert len(dispatched_scenes) == 1
    assert dispatched_scenes[0]["part_number"] == 2
    assert dispatched_scenes[0]["selective_colors"] == ["cobalt blue", "warm gold"]
    assert dispatched_scenes[0]["search_queries"] == ["Srirangapatna Fort"]
    assert seen_prev_refs == [part1_last_panel]
    assert res["assembly"]["status"] == "SUCCESS"
    assert (run_dir / "master_clean.mp4").is_file()
    assert (run_dir / "master_subtitled_english.mp4").is_file()
    assert (run_dir / "transcript.json").is_file()
    assert (run_dir / "cost_report.json").is_file()
    assert not (run_dir / "work").exists(), "work/ should be safely cleaned after resumed master assembly!"
    final_manifest = load_manifest(run_dir / "manifest.json")
    assert final_manifest.status == "completed"
    assert final_manifest.work_dir_cleaned is True


def test_rv5_executive_recovery_pass_recovers_failed_scene_with_skip_web_refs(
    tmp_path: Path,
) -> None:
    """RV5 resilience (#222): ExecutiveProducerAgent runs 1 automatic sequential recovery pass
    with `skip_web_refs=True` on failed scenes and checkpoints the recovered scene to manifest.json.
    """
    from agents.executive_producer import execute_production_plan
    from agents.scene_producer import SceneProductionResult

    cfg = load_config(overrides={"execution.parallel_batch_size": 2})
    run_dir = tmp_path / "rv5_exec_recovery"
    run_ctx = create_run_context(run_id="rv5_rec_01", output_dir=run_dir, config=cfg)
    run_ctx.ensure_dirs()

    scenes = [
        {
            "part_number": idx,
            "scene_id": f"part_{idx}",
            "title": f"Chapter {idx}",
            "synopsis": f"Synopsis {idx}",
            "execution_group": 1 if idx <= 2 else 2,
            "use_prev_scene_ref": False,
            "subscenes": [
                {"subscene_number": 1, "narration": f"Ch {idx} beat 1", "visual_description": f"V {idx}"}
            ],
        }
        for idx in range(1, 4)
    ]

    attempts_seen: List[tuple[int, bool]] = []

    def _flaky_runner(
        scene_plan: Dict[str, Any],
        *,
        skip_web_refs: bool = False,
        **_kw: Any,
    ) -> SceneProductionResult:
        p_num = int(scene_plan["part_number"])
        attempts_seen.append((p_num, bool(skip_web_refs)))
        if p_num == 2 and not skip_web_refs:
            return SceneProductionResult(
                part_number=2,
                scene_id="part_2",
                status="failed",
                error="Simulated transient web-ref grid failure",
            )
        out_vid = Path(_write_bytes(run_dir / "work" / f"part_{p_num}_clean.mp4", b"clean_part"))
        return SceneProductionResult(
            part_number=p_num,
            scene_id=f"part_{p_num}",
            status="completed",
            part_clean_video_path=str(out_vid),
            duration_seconds=12.0,
        )

    with run_context_scope(run_ctx):
        exec_res = execute_production_plan(
            scenes=scenes,
            output_dir=str(run_dir),
            config=cfg,
            scene_runner=_flaky_runner,
        )

    assert exec_res.status == "completed"
    assert exec_res.missing_scene_numbers == []
    assert len(exec_res.completed_part_videos) == 3
    # Scene 2 failed once (skip_web_refs=False), then recovered sequentially with skip_web_refs=True!
    assert (2, False) in attempts_seen
    assert (2, True) in attempts_seen
    manifest = load_manifest(run_dir / "manifest.json")
    assert len(manifest.scenes) == 3
    assert all(sc.status == "completed" for sc in manifest.scenes)


def test_rv5_director_refuses_silent_partial_assembly_preserves_work_and_emits_resume_cmd(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """RV5 No Silent Incomplete Story (#222):
    When planned_scenes (3) > completed parts (2) and allow_partial_assembly=False:
    - Refuses to assemble an incomplete movie (no master_clean.mp4 written).
    - Preserves work/ intact (work_dir_cleaned=False).
    - Persists manifest.json with status='incomplete' + missing scene IDs + recovery command.
    - Passing allow_partial_assembly=True explicitly allows assembly when requested.
    """
    from agents.director_agent import assemble_master_movie
    from core.manifest import RunManifest, SceneManifestEntry, save_manifest

    cfg = load_config(overrides={"execution.cleanup_work_dir": True})
    run_dir = tmp_path / "rv5_incomplete_story"
    work_dir = run_dir / "work"
    work_dir.mkdir(parents=True)
    part1 = _write_bytes(work_dir / "part_1_clean.mp4", b"part1")
    part3 = _write_bytes(work_dir / "part_3_clean.mp4", b"part3")

    planned_scenes = [
        {"part_number": 1, "scene_id": "part_1", "title": "Ch 1", "subscenes": []},
        {"part_number": 2, "scene_id": "part_2", "title": "Ch 2 Missing", "subscenes": []},
        {"part_number": 3, "scene_id": "part_3", "title": "Ch 3", "subscenes": []},
    ]
    seed_manifest = RunManifest(
        run_id="rv5_inc_01",
        title="Three Chapter Documentary",
        status="producing",
        target_language="english",
        total_scenes=3,
        config_snapshot={"planned_scenes": planned_scenes},
        scenes=[
            SceneManifestEntry(scene_id="part_1", scene_number=1, status="completed", scene_video_path=part1),
            SceneManifestEntry(scene_id="part_2", scene_number=2, status="failed", scene_video_path=None),
            SceneManifestEntry(scene_id="part_3", scene_number=3, status="completed", scene_video_path=part3),
        ],
    )
    save_manifest(seed_manifest, run_dir / "manifest.json")

    run_ctx = create_run_context(run_id="rv5_inc_01", output_dir=run_dir, config=cfg)

    with run_context_scope(run_ctx):
        inc_res = assemble_master_movie(
            out_dir=run_dir,
            completed_part_videos=[part1, part3],
            target_language="english",
            topic="Three Chapter Documentary",
            run_id="rv5_inc_01",
            allow_partial_assembly=False,
            config=cfg,
        )

    assert inc_res["status"] == "incomplete"
    assert inc_res["planned_scene_count"] == 3
    assert inc_res["completed_scene_count"] == 2
    assert inc_res["missing_scene_numbers"] == [2]
    assert inc_res["missing_scene_ids"] == ["part_2"]
    assert inc_res["work_dir_cleaned"] is False
    assert "main.py resume --run-dir" in inc_res["recovery_command"]
    assert not (run_dir / "master_clean.mp4").exists(), "Must NOT silently create incomplete master_clean.mp4!"
    assert work_dir.exists(), "Must preserve work/ when refusing incomplete assembly!"
    assert (work_dir / "part_1_clean.mp4").is_file()

    persisted_manifest = load_manifest(run_dir / "manifest.json")
    assert persisted_manifest.status == "incomplete"
    assert persisted_manifest.work_dir_cleaned is False
    assert persisted_manifest.config_snapshot.get("missing_scene_ids") == ["part_2"]

    # Explicit opt-in allow_partial_assembly=True proceeds cleanly
    monkeypatch.setattr(
        "agents.director_agent.concatenate_scene_videos_tool_fn",
        lambda *_a, output_filename="master_clean.mp4", output_dir=None, **_kw: _write_bytes(
            Path(output_dir or run_dir) / output_filename, b"partial_master"
        ),
    )
    monkeypatch.setattr(
        "agents.director_agent.compose_procedural_soundtrack_for_plan",
        lambda *_a, **_kw: SimpleNamespace(status="skipped", audio_path=None),
    )
    monkeypatch.setattr(
        "agents.director_agent.mix_studio_sound_design",
        lambda video_path, output_path=None, **_kw: str(output_path or video_path),
    )
    monkeypatch.setattr(
        "agents.director_agent.generate_intro_bumper",
        lambda *_a, output_path=None, **_kw: _write_bytes(Path(output_path), b"intro"),
    )
    monkeypatch.setattr(
        "agents.director_agent.generate_outro_bumper",
        lambda *_a, output_path=None, **_kw: _write_bytes(Path(output_path), b"outro"),
    )
    monkeypatch.setattr(
        "agents.director_agent.extract_video_audio_track",
        lambda _v, wd: _write_bytes(Path(wd) / "a.wav", b"RIFF"),
    )
    monkeypatch.setattr(
        "agents.director_agent.transcribe_audio_tool_fn",
        lambda **kw: (
            save_transcript(
                TranscriptDocument(run_id="rv5_inc_01", language="english", duration_seconds=20.0),
                Path(kw["transcript_path"]),
            ),
            Path(kw["srt_path"]).write_text("1\n00:00:00,000 --> 00:00:10,000\nHi\n", encoding="utf-8"),
            {"transcript_path": kw["transcript_path"], "srt_path": kw["srt_path"]},
        )[2],
    )
    monkeypatch.setattr(
        "agents.director_agent.burn_subtitles",
        lambda *_a, output_path=None, **_kw: _write_bytes(Path(output_path), b"sub_mp4"),
    )
    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 20.0)

    with run_context_scope(run_ctx):
        ok_res = assemble_master_movie(
            out_dir=run_dir,
            completed_part_videos=[part1, part3],
            target_language="english",
            topic="Three Chapter Documentary",
            run_id="rv5_inc_01",
            allow_partial_assembly=True,
            config=cfg,
        )

    assert ok_res["status"] == "SUCCESS"
    assert (run_dir / "master_clean.mp4").is_file()
