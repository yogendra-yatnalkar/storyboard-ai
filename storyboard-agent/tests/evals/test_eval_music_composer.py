"""Behavioral & trajectory evals for ``MusicComposerAgent`` (RV6, $0.00 offline).

Verifies:
1. Model & thinking tiering: ``gemini-4-neon`` with ``thinking_level="medium"``.
2. Mood normalization & per-chapter mood extraction across all 5 ``MOOD_PRESETS``
   (``playful_anecdote``, ``curious_explainer``, ``dramatic_tension``,
   ``warm_uplifting``, ``rhythmic_poem``).
3. Zero-LLM deterministic soundtrack rendering via real ``tools.music_primitives``:
   - Produces a real stereo 44.1 kHz 16-bit WAV at ``$0.00`` cost (0 LLM calls, 0 Lyria!).
   - Clean headroom (``max_abs < 0.99``, zero clipping), audible musical RMS, and
     persistent library save inside ``save_to_library_dir``.
4. Optional Neon LLM score composer path (records ``MusicComposerAgent`` usage) and
   clean fallback to deterministic score when LLM returns invalid JSON.
5. Real ADK ``MusicComposerAgent`` trajectory eval through ``Runner`` + ``CostTrackingPlugin``
   plus shared ``tools.adk_tools.compose_procedural_music`` facade.
"""

from __future__ import annotations

import asyncio
import json
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

from agents.music_composer import (
    compose_procedural_soundtrack_for_plan,
    create_music_composer_agent,
    extract_chapter_moods,
    normalize_music_mood,
)
from core.config import load_config
from core.run_context import create_run_context, run_context_scope
from tests.evals.eval_harness import (
    ScriptedLlmStep,
    ScriptedMockLlm,
    make_fake_genai_response,
    run_adk_agent_eval,
)
from tools.adk_tools import compose_procedural_music


class _FakeNeonScoreClient:
    """Offline Neon client returning scripted score_spec JSON."""

    def __init__(self, responses: List[str]) -> None:
        self._responses = list(responses)
        self.calls: List[dict[str, Any]] = []
        self.models = self

    def generate_content(self, *, model: str, contents: Any, config: Any = None) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        raw = self._responses.pop(0) if self._responses else "{}"
        return make_fake_genai_response(raw, prompt_tokens=240, output_tokens=110, thoughts_tokens=95)


def test_music_composer_agent_model_and_medium_thinking_config() -> None:
    """MusicComposerAgent must use gemini-4-neon with thinking_level='medium'."""
    cfg = load_config()
    assert cfg.bgm.enabled is False
    assert cfg.bgm.procedural_music_enabled is True
    assert cfg.bgm.procedural_music_volume_db == -22.0

    agent = create_music_composer_agent(config=cfg)
    assert agent.model == "gemini-4-neon"
    thinking_cfg = getattr(agent.generate_content_config, "thinking_config", None)
    assert thinking_cfg is not None
    assert "medium" in str(getattr(thinking_cfg, "thinking_level", "")).lower()


def test_music_composer_mood_normalization_and_chapter_extraction() -> None:
    """Extract chapter moods cleanly across explicit presets, poem devices, and title cues."""
    assert normalize_music_mood("playful_anecdote") == "playful_anecdote"
    assert normalize_music_mood("Playful Anecdote") == "playful_anecdote"
    assert normalize_music_mood(None, fallback_text="A sudden oil crisis storm") == "dramatic_tension"
    assert normalize_music_mood(None, fallback_text="Warm uplifting finale legacy") == "warm_uplifting"
    assert normalize_music_mood(None, fallback_text="Catchy rhyming verse") == "rhythmic_poem"

    scenes = [
        {"part_number": 1, "title": "Sunny Cafe Hook", "music_mood": "playful_anecdote", "subscenes": []},
        {"part_number": 2, "title": "Financial Storm Crisis", "subscenes": []},
        {
            "part_number": 3,
            "title": "The Golden Rule",
            "subscenes": [{"subscene_number": 1, "story_device": "poem"}],
        },
        {"part_number": 4, "title": "Looking Ahead", "subscenes": []},
    ]
    assert extract_chapter_moods(scenes) == [
        "playful_anecdote",
        "dramatic_tension",
        "rhythmic_poem",
        "warm_uplifting",
    ]


def test_music_composer_deterministic_real_wav_render_zero_cost_and_library_save(tmp_path: Path) -> None:
    """Render a real stereo 44.1 kHz studio WAV via pure-NumPy music_primitives at $0.00 cost."""
    cfg = load_config()
    run_ctx = create_run_context(run_id="eval_music_det", output_dir=tmp_path / "m_run", config=cfg)
    run_ctx.ensure_dirs()
    lib_dir = tmp_path / "bgm_library"

    scenes = [
        {"part_number": 1, "title": "Cafe Hook", "music_mood": "playful_anecdote", "subscenes": []},
        {"part_number": 2, "title": "How It Works", "music_mood": "curious_explainer", "subscenes": []},
        {"part_number": 3, "title": "Warm Finale", "music_mood": "warm_uplifting", "subscenes": []},
    ]
    out_wav = run_ctx.work_dir / "doc_soundtrack.wav"

    with run_context_scope(run_ctx):
        res = compose_procedural_soundtrack_for_plan(
            scenes=scenes,
            duration_sec=6.0,
            output_path=str(out_wav),
            title="How Money Moves",
            save_to_library=True,
            save_to_library_dir=str(lib_dir),
            use_llm=False,
            config=cfg,
        )

    assert res.status == "success", res
    assert res.used_llm is False
    assert res.cost_usd == 0.0
    assert res.sections_rendered >= 3
    assert res.sample_rate == 44100
    assert res.channels == 2
    assert res.max_abs < 0.99
    assert res.rms_db > -50.0
    assert res.audio_path and Path(res.audio_path).is_file()
    assert res.library_path and Path(res.library_path).is_file()
    assert run_ctx.ledger.total_cost_usd == 0.0  # Strictly $0.00!

    with wave.open(res.audio_path, "rb") as wav_in:
        assert wav_in.getnchannels() == 2
        assert wav_in.getframerate() == 44100
        assert wav_in.getsampwidth() == 2
        dur = wav_in.getnframes() / float(wav_in.getframerate())
        assert abs(dur - 6.0) < 0.25


def test_music_composer_optional_llm_path_and_invalid_json_fallback(tmp_path: Path) -> None:
    """Verify optional Neon score authoring records ledger usage and falls back safely on bad JSON."""
    cfg = load_config()
    run_ctx = create_run_context(run_id="eval_music_llm", output_dir=tmp_path / "m_llm", config=cfg)
    run_ctx.ensure_dirs()
    scenes = [{"part_number": 1, "title": "Opening", "music_mood": "playful_anecdote"}]

    good_score = json.dumps(
        {
            "title": "Neon Custom Score",
            "bpm": 96,
            "sections": [
                {"mood": "playful_anecdote", "duration_sec": 2.0, "bpm": 96},
                {"mood": "warm_uplifting", "duration_sec": 2.0, "bpm": 90},
            ],
        }
    )
    client_ok = _FakeNeonScoreClient([good_score])
    with run_context_scope(run_ctx):
        res_ok = compose_procedural_soundtrack_for_plan(
            scenes=scenes,
            duration_sec=4.0,
            output_path=str(run_ctx.work_dir / "custom.wav"),
            save_to_library=False,
            use_llm=True,
            config=cfg,
            client=client_ok,
        )
    assert res_ok.status == "success"
    assert res_ok.used_llm is True
    assert client_ok.calls[0]["model"] == "gemini-4-neon"
    assert "MusicComposerAgent" in run_ctx.ledger.build_cost_report().by_agent

    # Broken JSON falls back cleanly to deterministic score without crashing
    client_bad = _FakeNeonScoreClient(["NOT VALID JSON {{"])
    with run_context_scope(run_ctx):
        res_fb = compose_procedural_soundtrack_for_plan(
            scenes=scenes,
            duration_sec=3.0,
            output_path=str(run_ctx.work_dir / "fallback.wav"),
            save_to_library=False,
            use_llm=True,
            config=cfg,
            client=client_bad,
        )
    assert res_fb.status == "success"
    assert res_fb.used_llm is False
    assert res_fb.audio_path and Path(res_fb.audio_path).is_file()


def test_music_composer_adk_agent_trajectory_and_shared_tool_facade(tmp_path: Path) -> None:
    """Run real ADK MusicComposerAgent through Runner AND verify tools.adk_tools facade."""
    cfg = load_config()
    run_ctx = create_run_context(run_id="eval_adk_music", output_dir=tmp_path / "adk_music", config=cfg)
    run_ctx.ensure_dirs()
    out_wav = run_ctx.work_dir / "adk_score.wav"

    mock_llm = ScriptedMockLlm(
        model="gemini-4-neon",
        steps=[
            ScriptedLlmStep(
                tool_name="compose_soundtrack_tool",
                tool_args={
                    "duration_sec": 3.0,
                    "output_path": str(out_wav),
                    "save_to_library": False,
                },
                thoughts_tokens=110,
            ),
            ScriptedLlmStep(text="Composed chapter-reactive $0.00 studio soundtrack."),
        ],
    )
    agent = create_music_composer_agent(config=cfg, model=mock_llm)

    res = asyncio.run(
        run_adk_agent_eval(
            agent=agent,
            prompt="Compose a 3-second studio soundtrack for this storyboard.",
            initial_state={
                "story_topic": "Cafe Finance",
                "storyboard_script": [
                    {"part_number": 1, "title": "Hook", "music_mood": "playful_anecdote"},
                    {"part_number": 2, "title": "Outro", "music_mood": "warm_uplifting"},
                ],
            },
            run_context=run_ctx,
            rubric_fn=lambda traj, state, _txt: [
                ("tool_called", traj.count("compose_soundtrack_tool") == 1, str(traj.tool_names)),
                (
                    "wav_saved_in_state",
                    bool(state.get("procedural_music_path"))
                    and Path(state["procedural_music_path"]).is_file(),
                    str(state.get("procedural_music_path")),
                ),
            ],
        )
    )
    assert res.passed_all, res.rubric_results

    # Verify shared tools.adk_tools.compose_procedural_music facade
    fake_ctx = SimpleNamespace(agent_name="DirectorAgent", state={"story_topic": "Facade Test"})
    facade_wav = run_ctx.work_dir / "facade_score.wav"
    with run_context_scope(run_ctx):
        facade_res = json.loads(
            compose_procedural_music(
                fake_ctx,
                duration_sec=2.5,
                chapter_moods_json='["playful_anecdote", "rhythmic_poem"]',
                output_path=str(facade_wav),
                save_to_library=False,
            )
        )
    assert facade_res["status"] == "success"
    assert facade_res["cost_usd"] == 0.0
    assert Path(facade_res["audio_path"]).is_file()
    assert fake_ctx.state["procedural_music_path"] == str(facade_wav)
