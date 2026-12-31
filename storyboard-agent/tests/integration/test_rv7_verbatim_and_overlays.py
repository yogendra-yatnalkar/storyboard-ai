"""RV7 offline integration tests ($0.00 live spend):

1. Verbatim autobiography / monologue mode (``script_editable=False`` + ``audio_locked=True``):
   preserves 100.0% verbatim words, zero TTS / zero filler edits, and triggers adaptive
   ``retime_drawing`` on locked audio when visuals overshoot audio.
2. Deep causality & duration sizing contracts (``parse_requested_duration_minutes``,
   ``compute_target_scene_count``, "Close Every 'Why Not?' Causal Loop" prompt rules,
   and strict HITL gate in ``plugins/storyboard-studio/`` v1.2.0).
3. Deferred SVG overlays (``image_gen.defer_svg_to_master=True``): keeps ``part_N_clean.mp4``
   and ``master_clean.mp4`` 100% callout-free, persists ``overlays/<lang>/`` + ``svg_overlays.json``
   with intro-shifted global timing, composites timed SVGs onto ``master_subtitled_<lang>.mp4``,
   and swaps translated Devanagari SVGs + ``subtitles.translated_word_pop`` (with graceful
   fallback) during ``TranslationAgent.translate_video``.
4. ``BACKLOG-05`` reusable BGM library selection wired into ``director_agent.assemble_master_movie``.
"""

from __future__ import annotations

import json
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

from PIL import Image

from agents.av_sync_agent import sync_subscene_av
from agents.director_agent import assemble_master_movie
from agents.scene_producer import produce_scene
from agents.story_architect import (
    STORY_ARCHITECT_INSTRUCTION,
    build_story_architect_plan,
    compute_target_scene_count,
    parse_requested_duration_minutes,
    revise_production_plan,
)
from agents.translation_agent import translate_video
from core.config import load_config
from core.ingestion import AudioBeat, IngestedAudio, IngestionResult, InputModality
from core.manifest import (
    TranscriptDocument,
    TranscriptSegment,
    TranscriptWord,
    load_manifest,
    save_transcript,
)
from core.run_context import create_run_context, run_context_scope
from tests.evals.eval_harness import make_fake_genai_response
from tools.bgm_tool import BgmSelectionResult
from tools.grid_panel_tool import GridQualityReport, PanelQualityAssessment
from tools.story_planner_tool import verify_verbatim_fidelity
from tools.text_overlay_tool import OverlayLayerResult, load_svg_overlays_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PLUGIN_DIR = PROJECT_ROOT / "plugins" / "storyboard-studio"


def _write_png(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (1280, 720), color=(255, 255, 255)).save(path)
    return str(path)


def _write_bytes(path: Path, data: bytes = b"mock_media") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)


def _write_wav(path: Path, duration_sec: float = 3.0) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    rate = 16000
    frames = int(rate * duration_sec)
    writer = wave.Wave_write(str(path))
    try:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(b"\x00\x00" * frames)
    finally:
        writer.close()
    return str(path)


class _CapturingClient:
    """Offline fake GenAI client capturing prompts & returning scripted responses."""

    def __init__(self, responses: List[Any]) -> None:
        self._responses = list(responses)
        self.calls: List[Dict[str, Any]] = []
        self.models = self

    def generate_content(self, *, model: str, contents: Any, config: Any = None) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self._responses:
            return self._responses.pop(0)
        return make_fake_genai_response("{}")


# ---------------------------------------------------------------------------
# 1. Verbatim Autobiography / Monologue + Locked Audio Adaptive Draw Timing
# ---------------------------------------------------------------------------


def test_rv7_verbatim_autobiography_and_audio_locked_adaptive_draw_timing(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Verbatim + audio_locked preserves 100% exact words, skips TTS/filler, and retimes drawing."""
    cfg = load_config(
        overrides={
            "video_gen.enabled": False,
            "audio.enable_sfx_library": False,
            "audio.enable_marker_foley": False,
        }
    )
    run_dir = tmp_path / "verbatim_autobiography"
    run_ctx = create_run_context(run_id="rv7_verbatim_01", output_dir=run_dir, config=cfg)
    run_ctx.ensure_dirs()

    master_wav = _write_wav(tmp_path / "grandpa_monologue.wav", duration_sec=6.2)
    beat_one = "On July fourteenth nineteen fifty two my grandfather walked six miles to the river pier."
    beat_two = "He carried only a brass compass and a folded monsoon map wrapped in cotton cloth."
    verbatim_full = f"{beat_one} {beat_two}"

    audio_ing = IngestionResult(
        modality=InputModality.USER_AUDIO,
        target_language="english",
        script_editable=False,
        audio_locked=True,
        verbatim_text=verbatim_full,
        user_prompt="Animate my grandfather's exact spoken autobiography without changing a word.",
        audio=IngestedAudio(
            original_path=master_wav,
            normalized_path=master_wav,
            duration_sec=6.2,
            beats=[
                AudioBeat(index=1, start_sec=0.0, end_sec=3.1, text=beat_one),
                AudioBeat(index=2, start_sec=3.1, end_sec=6.2, text=beat_two),
            ],
        ),
    )

    with run_context_scope(run_ctx):
        plan = build_story_architect_plan(
            user_prompt=audio_ing.user_prompt,
            ingestion_result=audio_ing,
            config=cfg,
            client=None,
        )
        assert plan.script_editable is False
        assert plan.audio_locked is True
        beats_plan = [sub.narration for sc in plan.scenes for sub in sc.subscenes]
        assert verify_verbatim_fidelity(verbatim_full, beats_plan) is True

        # Even after a HITL revision requesting visual styling changes, exact words stay locked!
        revised = revise_production_plan(
            plan,
            feedback="Use warm emerald green accents for the monsoon river scene.",
            config=cfg,
            client=None,
        )
        assert revised.script_editable is False
        assert revised.audio_locked is True
        beats_revised = [sub.narration for sc in revised.scenes for sub in sc.subscenes]
        assert verify_verbatim_fidelity(verbatim_full, beats_revised) is True

    # Now exercise SceneProducer + REAL AVSyncAgent under script_editable=False, audio_locked=True
    # where initial visual draw (7.5s) overshoots locked user audio slice (3.1s) -> MUST retime_drawing!
    retime_targets: List[float] = []
    sliced_ranges: List[tuple[float, float]] = []

    def _forbid_tts(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("TTS MUST NOT run when audio_locked=True!")

    def _forbid_filler(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Filler narration MUST NOT run when script_editable=False or audio_locked=True!")

    def _fake_slice_user_audio(
        master_audio_path: str,
        start_sec: float,
        end_sec: float,
        output_dir: Any = None,
    ) -> str:
        assert master_audio_path == master_wav
        sliced_ranges.append((float(start_sec), float(end_sec)))
        return _write_wav(
            Path(output_dir or run_ctx.work_dir) / f"slice_{int(start_sec * 10)}.wav",
            duration_sec=max(0.5, end_sec - start_sec),
        )

    def _fake_draw_scene(image_path: str, *, target_duration_sec: float = 5.0, **_kw: Any) -> Any:
        vid = _write_bytes(Path(image_path).with_suffix(".draw.mp4"), b"initial_long_draw")
        # Initial hand draw returns 7.5s visual clip (> 3.1s locked audio + 2.0s max silence pad)
        return SimpleNamespace(
            video_path=vid,
            duration_sec=max(7.5, float(target_duration_sec)),
            mode="sam_segmented",
            error=None,
        )

    def _fake_draw_retime(image_path: str, *, target_duration_sec: float = 3.1, **_kw: Any) -> Any:
        retime_targets.append(float(target_duration_sec))
        vid = _write_bytes(Path(image_path).with_name(f"retimed_{Path(image_path).stem}.mp4"), b"retimed_draw")
        return SimpleNamespace(
            video_path=vid,
            duration_sec=float(target_duration_sec),
            mode="sam_segmented",
            error=None,
        )

    def _fake_merge(video_path: Any, audio_path: Any, output_dir: Any = None, **_kw: Any) -> str:
        del audio_path
        return _write_bytes(Path(output_dir or run_ctx.work_dir) / f"merged_{Path(video_path).name}", b"merged")

    def _fake_concat(scene_video_paths: List[str], output_filename: str, output_dir: Any = None, **_kw: Any) -> str:
        assert len(scene_video_paths) == 2
        return _write_bytes(Path(output_dir or run_ctx.work_dir) / output_filename, b"part_1_clean")

    monkeypatch.setattr(
        "agents.scene_producer._select_refs_impl",
        lambda **_kw: {"selected_paths": [], "count": 0, "details": []},
    )
    monkeypatch.setattr(
        "agents.scene_producer._gen_grid_impl",
        lambda **_kw: _write_png(run_ctx.work_dir / "verb_grid.png"),
    )
    monkeypatch.setattr(
        "agents.scene_producer._slice_grid_impl",
        lambda **_kw: [_write_png(run_ctx.work_dir / f"verb_p{i}.png") for i in range(1, 3)],
    )
    monkeypatch.setattr(
        "agents.scene_producer._eval_grid_impl",
        lambda **_kw: GridQualityReport(passed=True, expected_panel_count=2, detected_panel_count=2, overall_score=9),
    )
    monkeypatch.setattr(
        "agents.scene_producer.segment_panel",
        lambda **_kw: SimpleNamespace(status="SKIPPED", json_path=None, groups=[]),
    )
    monkeypatch.setattr("agents.scene_producer.synthesize_scene_narration_and_align", _forbid_tts)
    monkeypatch.setattr("agents.scene_producer._synth_tts_impl", _forbid_tts)
    monkeypatch.setattr("agents.scene_producer.slice_user_audio_segment", _fake_slice_user_audio)
    monkeypatch.setattr("agents.scene_producer.animate_panel_drawing", _fake_draw_scene)
    monkeypatch.setattr("agents.scene_producer.sync_subscene_av", sync_subscene_av)
    monkeypatch.setattr("agents.scene_producer.concatenate_scene_videos_tool_fn", _fake_concat)
    monkeypatch.setattr("agents.av_sync_agent.generate_filler_narration", _forbid_filler)
    monkeypatch.setattr("agents.av_sync_agent._synth_tts_impl", _forbid_tts)
    monkeypatch.setattr("agents.av_sync_agent.animate_panel_drawing", _fake_draw_retime)
    monkeypatch.setattr("agents.av_sync_agent.merge_audio_video_tool_fn", _fake_merge)
    monkeypatch.setattr(
        "tools.utils.get_video_duration",
        lambda p: 3.1 if "retimed" in str(p) else 7.5,
    )
    monkeypatch.setattr("tools.utils.get_audio_duration", lambda _p: 3.1)

    with run_context_scope(run_ctx):
        scene_res = produce_scene(
            scene_plan=revised.to_legacy_screenplay()[0],
            target_language="english",
            script_editable=False,
            audio_locked=True,
            master_audio_path=master_wav,
            keep_intermediates=True,
            config=cfg,
        )

    assert scene_res.status == "completed"
    assert sliced_ranges == [(0.0, 3.1), (3.1, 6.2)]
    assert [sub.av_sync_action for sub in scene_res.subscenes] == ["retime_drawing", "retime_drawing"]
    assert retime_targets == [3.1, 3.1]
    assert [sub.narration for sub in scene_res.subscenes] == [beat_one, beat_two]
    assert verify_verbatim_fidelity(verbatim_full, [sub.narration for sub in scene_res.subscenes]) is True


# ---------------------------------------------------------------------------
# 2. Deep Causality, Target Duration Sizing & Plugin v1.2.0 Strict HITL Contracts
# ---------------------------------------------------------------------------


def test_rv7_story_architect_duration_sizing_why_not_causality_and_plugin_v1_2_0(
    tmp_path: Path,
) -> None:
    """Verify duration auto-sizing (±15% @ 112 WPM), Close Every 'Why Not?' rule, and plugin v1.2.0."""
    assert parse_requested_duration_minutes("Create a detailed 10-minute video on FX regimes") == 10.0
    assert parse_requested_duration_minutes("Make a 3-min explainer on UPI") == 3.0
    assert parse_requested_duration_minutes("Make a 90-second teaser") == 1.5
    assert parse_requested_duration_minutes("Explain compound interest") is None

    scenes_10m, panels_10m = compute_target_scene_count(10.0, panels_per_scene=4, target_wpm=112)
    est_runtime_min = panels_10m * 29 / 112.0
    assert 8.5 <= est_runtime_min <= 11.5, f"Expected ±15% of 10m, got {est_runtime_min:.2f}m"
    assert 9 <= scenes_10m <= 11

    cfg = load_config()
    run_ctx = create_run_context(run_id="rv7_prompt_01", output_dir=tmp_path / "run_p", config=cfg)
    run_ctx.ensure_dirs()

    # Offline deterministic fallback honors requested 10-minute duration automatically
    with run_context_scope(run_ctx):
        det_10m = build_story_architect_plan(
            user_prompt="Create a detailed 10-minute video comparing Fixed Peg vs Free Float vs Managed Float.",
            config=cfg,
            client=None,
        )
    assert len(det_10m.scenes) == scenes_10m

    # LLM prompt carries BOTH target duration sizing AND "Close Every 'Why Not?' Causal Loop"
    cap_client = _CapturingClient(
        [
            make_fake_genai_response(
                json.dumps(
                    {
                        "title": "Currency Regimes Explained",
                        "scenes": [
                            {
                                "part_number": 1,
                                "title": "Peg vs Float",
                                "synopsis": "Explains trade-offs cleanly.",
                                "subscenes": [
                                    {
                                        "subscene_number": i,
                                        "narration": f"Beat {i}",
                                        "visual_description": f"Sketch {i}",
                                    }
                                    for i in range(1, 5)
                                ],
                            }
                        ],
                    }
                )
            )
        ]
    )
    with run_context_scope(run_ctx):
        build_story_architect_plan(
            user_prompt="Create a detailed 10-minute video comparing UAE fixed peg vs Japan free float vs India.",
            config=cfg,
            client=cap_client,
        )

    prompt_sent = "\n".join(str(item) for item in cap_client.calls[0]["contents"])
    assert "TARGET DURATION & DEPTH SIZING" in prompt_sent
    assert "112 WPM" in prompt_sent
    assert "±15%" in prompt_sent
    assert "CLOSE EVERY 'WHY NOT?' CAUSAL LOOP" in prompt_sent
    assert "UAE/HKD" in prompt_sent
    assert "JPY/USD" in prompt_sent

    assert "TARGET DURATION & DEPTH SIZING" in STORY_ARCHITECT_INSTRUCTION
    assert "CLOSE EVERY 'WHY NOT?' CAUSAL LOOP" in STORY_ARCHITECT_INSTRUCTION
    assert "skip plan confirmation" in STORY_ARCHITECT_INSTRUCTION

    # Verify plugins/storyboard-studio v1.2.0 contracts
    plugin_json = json.loads((PLUGIN_DIR / "plugin.json").read_text(encoding="utf-8"))
    assert plugin_json["version"] == "1.2.0"

    rules_md = (PLUGIN_DIR / "rules" / "AGENTS.md").read_text(encoding="utf-8")
    assert "defer_svg_to_master=true" in rules_md
    assert "--auto-approve" in rules_md
    assert "skip plan confirmation" in rules_md

    director_md = (PLUGIN_DIR / "skills" / "storyboard-director" / "SKILL.md").read_text(encoding="utf-8")
    assert "112 WPM" in director_md
    assert 'Close Every "Why Not?" Causal Loop' in director_md
    assert "--auto-approve" in director_md
    assert "skip plan confirmation" in director_md
    assert "svg_overlays.json" in director_md

    translator_md = (PLUGIN_DIR / "skills" / "storyboard-translator" / "SKILL.md").read_text(encoding="utf-8")
    assert "translated_overlays" in translator_md
    assert "translated_word_pop" in translator_md
    assert "svg_overlays.json" in translator_md


# ---------------------------------------------------------------------------
# 3. Deferred SVG Overlays -> Clean Master -> Swapped Hindi SVGs + Word-Pop
# ---------------------------------------------------------------------------


def test_rv7_deferred_svg_clean_master_and_translated_hindi_swaps_with_word_pop(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Deferred SVG flow keeps master_clean.mp4 callout-free, composites onto subtitled English,
    and swaps Hindi Devanagari SVGs + translated word-pop subtitles (with graceful fallback!).
    """
    cfg = load_config(
        overrides={
            "video_gen.enabled": False,
            "tts.single_pass_scene_narration": False,
            "audio.enable_sfx_library": False,
            "audio.enable_marker_foley": False,
            "bgm.procedural_music_enabled": False,
            "execution.cleanup_work_dir": True,
        }
    )
    assert cfg.image_gen.defer_svg_to_master is True
    assert cfg.subtitles.translated_word_pop is True

    run_dir = tmp_path / "rv7_deferred_svg_run"
    run_ctx = create_run_context(run_id="rv7_svg_01", output_dir=run_dir, config=cfg)
    run_ctx.ensure_dirs()

    # Phase A: SceneProducer with defer_svg_to_master=True MUST NOT composite onto sub_video!
    inline_comp_calls = {"n": 0}

    def _forbid_inline_composite(*_a: Any, **_kw: Any) -> str:
        inline_comp_calls["n"] += 1
        raise AssertionError("composite_svg_overlay_on_video must NOT run when defer_svg_to_master=True!")

    def _fake_render_rgba(callouts: Any, **_kw: Any) -> OverlayLayerResult:
        rgba = _write_png(run_ctx.work_dir / "ov_src.png")
        svg = run_ctx.work_dir / "ov_src.svg"
        svg.write_text("<svg xmlns='http://www.w3.org/2000/svg' width='1280' height='720'/>", encoding="utf-8")
        meta = run_ctx.work_dir / "ov_src.meta.json"
        meta.write_text("{}", encoding="utf-8")
        return OverlayLayerResult(
            rgba_png_path=rgba,
            metadata_path=str(meta),
            svg_path=str(svg),
            width=1280,
            height=720,
            callout_count=len(callouts),
            callouts=list(callouts),
            language="english",
            supersample=2,
        )

    def _fake_tts(text: str, *, subscene_id: str = "", **_kw: Any) -> Dict[str, Any]:
        del text
        return {"audio_path": _write_wav(run_ctx.work_dir / f"tts_{subscene_id}.wav", 6.0), "duration_seconds": 6.0}

    def _fake_draw(image_path: str, **_kw: Any) -> Any:
        return SimpleNamespace(
            video_path=_write_bytes(Path(image_path).with_suffix(".draw.mp4"), b"draw"),
            duration_sec=5.0,
            mode="sam_segmented",
            error=None,
        )

    def _fake_sync(visual_video_path: str = "", audio_path: str = "", narration: str = "", **_kw: Any) -> Any:
        from agents.av_sync_agent import AVSyncDecision

        return AVSyncDecision(
            action="pass_tpad",
            audio_duration_sec=6.0,
            visual_duration_sec=5.0,
            delta_sec=1.0,
            merged_video_path=visual_video_path,
            final_audio_path=audio_path,
            final_narration=narration,
        )

    def _fake_concat(scene_video_paths: List[str], output_filename: str, output_dir: Any = None, **_kw: Any) -> str:
        assert len(scene_video_paths) >= 1
        return _write_bytes(Path(output_dir or run_ctx.work_dir) / output_filename, b"clean_mp4_no_svg")

    monkeypatch.setattr(
        "agents.scene_producer._select_refs_impl",
        lambda **_kw: {"selected_paths": [], "count": 0, "details": []},
    )
    monkeypatch.setattr(
        "agents.scene_producer._gen_grid_impl",
        lambda **_kw: _write_png(run_ctx.work_dir / "g1.png"),
    )
    monkeypatch.setattr(
        "agents.scene_producer._slice_grid_impl",
        lambda **_kw: [_write_png(run_ctx.work_dir / "p1.png"), _write_png(run_ctx.work_dir / "p2.png")],
    )
    monkeypatch.setattr(
        "agents.scene_producer._eval_grid_impl",
        lambda **_kw: GridQualityReport(
            passed=True,
            expected_panel_count=2,
            detected_panel_count=2,
            overall_score=9,
            panel_assessments=[
                PanelQualityAssessment(panel_number=1, text_quality_score=10, needs_svg_overlay=False),
                PanelQualityAssessment(panel_number=2, text_quality_score=10, needs_svg_overlay=False),
            ],
        ),
    )
    monkeypatch.setattr(
        "agents.scene_producer.segment_panel",
        lambda **_kw: SimpleNamespace(status="SKIPPED", json_path=None, groups=[]),
    )
    monkeypatch.setattr("agents.scene_producer._synth_tts_impl", _fake_tts)
    monkeypatch.setattr("agents.scene_producer.animate_panel_drawing", _fake_draw)
    monkeypatch.setattr("agents.scene_producer.sync_subscene_av", _fake_sync)
    monkeypatch.setattr("agents.scene_producer.render_callout_overlay_rgba", _fake_render_rgba)
    monkeypatch.setattr("agents.scene_producer.composite_svg_overlay_on_video", _forbid_inline_composite)
    monkeypatch.setattr("agents.scene_producer.concatenate_scene_videos_tool_fn", _fake_concat)
    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 6.0)
    monkeypatch.setattr("tools.utils.get_audio_duration", lambda _p: 6.0)

    scene_plan = {
        "part_number": 1,
        "scene_id": "part_1",
        "title": "FX Spread",
        "color_bible": {"primary_hex": "#047857", "secondary_hex": "#D97706"},
        "subscenes": [
            {
                "subscene_number": 1,
                "narration": "One dollar equals ninety four rupees today.",
                "visual_description": "Chai stall smartphone alert",
                "text_callout": {"text": "1 USD = 94 INR", "subtitle": "FX Market Rate", "color": "#047857"},
            },
            {
                "subscene_number": 2,
                "narration": "Global trade moves every single second.",
                "visual_description": "Global harbor arrows",
            },
        ],
    }

    with run_context_scope(run_ctx):
        sc_res = produce_scene(scene_plan=scene_plan, target_language="english", config=cfg)

    assert sc_res.status == "completed"
    assert inline_comp_calls["n"] == 0
    assert sc_res.subscenes[0].svg_overlay_applied is True
    assert sc_res.subscenes[0].svg_overlay_stage == "deferred_master"
    assert len(sc_res.deferred_svg_overlays) == 1
    assert (run_dir / "svg_overlays.json").is_file()
    assert (run_dir / "overlays" / "english" / "ov_part_1_sub_1.png").is_file()
    assert (run_dir / "overlays" / "english" / "ov_part_1_sub_1.svg").is_file()

    # Phase B: Director Master Assembly resolves +2.5s intro timing & composites onto temp copy (NOT master_clean!)
    director_comp_calls: List[Dict[str, Any]] = []
    director_burn_inputs: List[str] = []

    def _fake_director_composite(video_path: str, overlays: List[Dict[str, Any]], output_path: Any = None, **_kw: Any):
        director_comp_calls.append({"video_path": video_path, "overlays": list(overlays), "output_path": output_path})
        return _write_bytes(Path(output_path), b"master_with_en_svg")

    def _fake_director_transcribe(**kwargs: Any) -> Dict[str, Any]:
        t_path = Path(kwargs["transcript_path"])
        s_path = Path(kwargs["srt_path"])
        doc = TranscriptDocument(
            run_id=run_ctx.run_id,
            language="english",
            duration_seconds=12.0,
            full_text="One dollar equals ninety four rupees today. Global trade moves every single second.",
            words=[TranscriptWord(word="One", start_sec=0.2, end_sec=0.5)],
            segments=[
                TranscriptSegment(
                    segment_id="seg_001",
                    text="One dollar equals ninety four rupees today.",
                    start_sec=0.0,
                    end_sec=6.0,
                ),
                TranscriptSegment(
                    segment_id="seg_002",
                    text="Global trade moves every single second.",
                    start_sec=6.0,
                    end_sec=12.0,
                ),
            ],
        )
        save_transcript(doc, t_path)
        s_path.write_text("1\n00:00:00,000 --> 00:00:06,000\nOne dollar equals ninety four rupees.\n", encoding="utf-8")
        return {"transcript_path": str(t_path), "srt_path": str(s_path)}

    def _fake_director_burn(video_path: Any, output_path: Any = None, **_kw: Any) -> str:
        director_burn_inputs.append(str(video_path))
        return _write_bytes(Path(output_path), b"master_subtitled_en_with_svg")

    monkeypatch.setattr("agents.director_agent.concatenate_scene_videos_tool_fn", _fake_concat)
    monkeypatch.setattr(
        "agents.director_agent.extract_video_audio_track",
        lambda _v, w: _write_wav(Path(w) / "body.wav", 12.0),
    )
    monkeypatch.setattr("agents.director_agent.transcribe_audio_tool_fn", _fake_director_transcribe)
    monkeypatch.setattr(
        "agents.director_agent.generate_intro_bumper",
        lambda *_a, output_path=None, **_kw: _write_bytes(Path(output_path), b"intro"),
    )
    monkeypatch.setattr(
        "agents.director_agent.generate_outro_bumper",
        lambda *_a, output_path=None, **_kw: _write_bytes(Path(output_path), b"outro"),
    )
    monkeypatch.setattr("agents.director_agent.composite_timed_svg_overlays", _fake_director_composite)
    monkeypatch.setattr("agents.director_agent.burn_subtitles", _fake_director_burn)
    monkeypatch.setattr(
        "tools.utils.get_video_duration",
        lambda p: 2.5 if "intro" in str(p) else (3.0 if "outro" in str(p) else 12.0),
    )

    with run_context_scope(run_ctx):
        asm = assemble_master_movie(
            out_dir=run_dir,
            completed_part_videos=[sc_res.part_clean_video_path],
            target_language="english",
            topic="USD to INR",
            color_bible={"primary_hex": "#047857", "secondary_hex": "#D97706"},
            config=cfg,
        )

    assert asm["status"] == "SUCCESS"
    assert asm["deferred_svg_applied"] is True
    assert len(director_comp_calls) == 1
    assert director_comp_calls[0]["video_path"] == str(run_dir / "master_clean.mp4")
    # Global timing shifted cleanly by +2.5s intro!
    saved_ovs = load_svg_overlays_manifest(run_dir / "svg_overlays.json")
    assert saved_ovs[0]["timing_resolved"] is True
    assert saved_ovs[0]["start_sec"] == round(2.5 + 4.65, 3)  # intro(2.5) + fade_start(5.0 - 0.35)
    # burn_subtitles received temp SVG-composited copy while master_clean.mp4 remained callout-free!
    assert director_burn_inputs[0] != str(run_dir / "master_clean.mp4")
    assert (run_dir / "master_clean.mp4").read_bytes() == b"clean_mp4_no_svg"
    en_manifest = load_manifest(run_dir / "manifest.json")
    assert en_manifest.artifacts.svg_overlays_path == str(run_dir / "svg_overlays.json")

    # Phase C: TranslationAgent EN -> Hindi swaps Hindi Devanagari SVGs onto callout-free master_clean.mp4
    # AND runs 1 target-audio transcribe pass for translated_word_pop=True!
    hindi_client = _CapturingClient(
        [
            make_fake_genai_response(
                json.dumps(
                    {
                        "segments": [
                            {"segment_id": "seg_001", "translated_text": "आज एक डॉलर चौरानवे रुपये का है।"},
                            {"segment_id": "seg_002", "translated_text": "वैश्विक व्यापार हर सेकंड चलता है।"},
                        ]
                    },
                    ensure_ascii=False,
                )
            ),
            make_fake_genai_response(
                json.dumps(
                    {
                        "ov_part_1_sub_1__title": "१ डॉलर = ९४ रुपये",
                        "ov_part_1_sub_1__subtitle": "विदेशी मुद्रा दर",
                    },
                    ensure_ascii=False,
                )
            ),
        ]
    )

    tr_comp_calls: List[Dict[str, Any]] = []
    tr_burn_calls: List[Dict[str, Any]] = []
    tr_align_audio_calls: List[str] = []

    def _fake_tr_tts(text: str, *, output_dir: Any = None, prefix: str = "tr", **_kw: Any) -> Dict[str, Any]:
        del text
        return {"audio_path": _write_wav(Path(output_dir) / f"{prefix}.wav", 5.8), "duration_seconds": 5.8}

    def _fake_tr_composite(video_path: str, overlays: List[Dict[str, Any]], output_path: Any = None, **_kw: Any):
        tr_comp_calls.append({"video_path": video_path, "overlays": list(overlays)})
        return _write_bytes(Path(output_path), b"hindi_mux_with_devanagari_svg")

    def _fake_tr_word_pop_transcribe(audio_path: Any, *, language: str = "hindi", **_kw: Any) -> TranscriptDocument:
        tr_align_audio_calls.append(f"{language}:{Path(audio_path).name}")
        return TranscriptDocument(
            run_id="rv7_svg_01",
            language=language,
            duration_seconds=12.0,
            full_text="आज एक डॉलर चौरानवे रुपये का है।",
            words=[
                TranscriptWord(word="आज", start_sec=2.5, end_sec=3.0),
                TranscriptWord(word="एक", start_sec=3.0, end_sec=3.4),
                TranscriptWord(word="डॉलर", start_sec=3.4, end_sec=4.0),
            ],
            segments=[
                TranscriptSegment(
                    segment_id="seg_001",
                    text="आज एक डॉलर चौरानवे रुपये का है।",
                    start_sec=2.5,
                    end_sec=8.5,
                )
            ],
        )

    def _fake_tr_burn(video_path: Any, srt_path: Any, output_path: Any = None, **kwargs: Any) -> str:
        tr_burn_calls.append({"video_path": str(video_path), "srt_path": str(srt_path), **kwargs})
        return _write_bytes(Path(output_path), b"master_subtitled_hindi_wordpop")

    monkeypatch.setattr("agents.translation_agent._synth_tts_impl", _fake_tr_tts)
    monkeypatch.setattr(
        "agents.translation_agent.align_translated_audio_segment",
        lambda *_a, output_path=None, **_kw: _write_bytes(Path(output_path), b"ALIGNED"),
    )
    monkeypatch.setattr(
        "agents.translation_agent.concat_audio_segments",
        lambda *_a, output_path=None, **_kw: _write_wav(Path(output_path), 12.0),
    )
    monkeypatch.setattr(
        "agents.translation_agent.mux_audio_onto_video",
        lambda *_a, output_path=None, **_kw: _write_bytes(Path(output_path), b"HINDI_MUX_CLEAN"),
    )
    monkeypatch.setattr("agents.translation_agent.composite_timed_svg_overlays", _fake_tr_composite)
    monkeypatch.setattr("agents.translation_agent.transcribe_audio", _fake_tr_word_pop_transcribe)
    monkeypatch.setattr("agents.translation_agent._burn_subtitles_impl", _fake_tr_burn)
    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 17.5)

    tr_res = translate_video(
        target_language="hindi",
        run_dir=str(run_dir),
        config=cfg,
        client=hindi_client,
    )

    assert tr_res["status"] == "COMPLETED"
    assert tr_res["reused_transcript"] is True
    assert tr_res["transcribe_calls_made"] == 0  # Zero source re-transcription!
    assert tr_res["translated_svg_overlays_count"] == 1
    assert tr_res["word_pop_applied"] is True
    # Real PyMuPDF + HarfBuzz Devanagari RGBA PNG + SVG rendered in overlays/hindi/!
    hindi_ov_png = run_dir / "overlays" / "hindi" / "ov_part_1_sub_1.png"
    hindi_ov_svg = run_dir / "overlays" / "hindi" / "ov_part_1_sub_1.svg"
    assert hindi_ov_png.is_file() and hindi_ov_png.stat().st_size > 100
    assert hindi_ov_svg.is_file() and "१ डॉलर = ९४ रुपये" in hindi_ov_svg.read_text(encoding="utf-8")
    assert len(tr_comp_calls) == 1
    assert tr_comp_calls[0]["overlays"][0]["title"] == "१ डॉलर = ९४ रुपये"
    assert tr_align_audio_calls == ["hindi:translated_audio_hindi.wav"]
    assert tr_burn_calls[0]["word_pop"] is True
    assert tr_burn_calls[0]["accent_hex"] == "#047857"
    assert tr_burn_calls[0]["transcript_doc"] is not None
    assert tr_burn_calls[0]["video_path"] != str(run_dir / "master_clean.mp4")

    # Phase D: Graceful word-pop fallback if transcribe_audio fails -> still completes with proportional cues!
    monkeypatch.setattr(
        "agents.translation_agent.transcribe_audio",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("Simulated transcribe timeout")),
    )
    tr_burn_calls.clear()
    fallback_client = _CapturingClient(
        [
            make_fake_genai_response(
                json.dumps(
                    {
                        "segments": [
                            {"segment_id": "seg_001", "translated_text": "आज एक डॉलर चौरानवे रुपये का है।"},
                            {"segment_id": "seg_002", "translated_text": "वैश्विक व्यापार हर सेकंड चलता है।"},
                        ]
                    },
                    ensure_ascii=False,
                )
            ),
            make_fake_genai_response(json.dumps({"ov_part_1_sub_1__title": "१ डॉलर = ९४ रुपये"}, ensure_ascii=False)),
        ]
    )
    tr_fb = translate_video(
        target_language="marathi",
        run_dir=str(run_dir),
        config=cfg,
        client=fallback_client,
    )
    assert tr_fb["status"] == "COMPLETED"
    assert tr_fb["word_pop_applied"] is False
    assert tr_burn_calls[0]["word_pop"] is False
    assert tr_burn_calls[0]["transcript_doc"] is None


# ---------------------------------------------------------------------------
# 4. BACKLOG-05 Reusable BGM Library Wiring in Director Master Assembly
# ---------------------------------------------------------------------------


def test_rv7_director_wires_select_or_generate_bgm_backlog05_library_reuse(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """When bgm.enabled=True, director_agent.assemble_master_movie uses select_or_generate_bgm."""
    cfg = load_config(
        overrides={
            "bgm.enabled": True,
            "bgm.library_mode": "reuse_or_generate",
            "bgm.procedural_music_enabled": False,
            "audio.enable_sfx_library": False,
            "intro_outro.enabled": False,
            "execution.cleanup_work_dir": False,
        }
    )
    run_dir = tmp_path / "rv7_bgm_reuse"
    run_ctx = create_run_context(run_id="rv7_bgm_01", output_dir=run_dir, config=cfg)
    run_ctx.ensure_dirs()

    part1 = _write_bytes(run_ctx.work_dir / "part_1_clean.mp4", b"part_1_video")
    lib_track = _write_wav(tmp_path / "library_documentary.wav", 4.0)
    bgm_select_calls: List[Dict[str, Any]] = []
    bgm_mix_calls: List[str] = []

    def _fake_select_bgm(**kwargs: Any) -> BgmSelectionResult:
        bgm_select_calls.append(dict(kwargs))
        return BgmSelectionResult(
            audio_path=lib_track,
            source="library_reused",
            track_id="trk_doc_001",
            reasoning="Matched warm documentary library track at $0.00",
            duration_sec=4.0,
        )

    def _fake_mix_bgm(video_path: Any, bgm_path: Any, output_path: Any = None, **_kw: Any) -> str:
        del video_path
        bgm_mix_calls.append(str(bgm_path))
        return _write_bytes(Path(output_path), b"master_with_reused_bgm")

    monkeypatch.setattr(
        "agents.director_agent.concatenate_scene_videos_tool_fn",
        lambda *_a, output_filename="master_clean.mp4", output_dir=None, **_kw: _write_bytes(
            Path(output_dir or run_dir) / output_filename, b"master_clean"
        ),
    )
    monkeypatch.setattr("agents.director_agent.select_or_generate_bgm", _fake_select_bgm)
    monkeypatch.setattr("agents.director_agent.mix_bgm_with_narration", _fake_mix_bgm)
    monkeypatch.setattr("agents.director_agent.extract_video_audio_track", lambda *_a, **_kw: None)
    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 10.0)

    with run_context_scope(run_ctx):
        res = assemble_master_movie(
            out_dir=run_dir,
            completed_part_videos=[part1],
            target_language="english",
            topic="Warm documentary history",
            bgm_mood_prompt="Warm acoustic documentary strings",
            config=cfg,
        )

    assert res["status"] == "SUCCESS"
    assert res["bgm_applied"] is True
    assert res["bgm_source"] == "library_reused"
    assert res["bgm_track_id"] == "trk_doc_001"
    assert len(bgm_select_calls) == 1
    assert bgm_select_calls[0]["library_mode"] == "reuse_or_generate"
    assert bgm_mix_calls == [lib_track]
