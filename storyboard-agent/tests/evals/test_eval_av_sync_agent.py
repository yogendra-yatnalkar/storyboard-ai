"""Behavioral & trajectory evals for ``AVSyncAgent`` ($0.00 offline).

Verifies all 4 synchronization policies cleanly:
1. Model & thinking tiering: ``gemini-4-helium`` with ``thinking_level="medium"``.
2. Short hold (``audio - visual <= max_static_hold_sec``): passes cleanly via ``tpad`` merge.
3. Long audio (``audio - visual > max_static_hold_sec``): triggers **Dynamic Visual Expansion**
   (splits long narration at sentence/clause boundaries, generates extra whiteboard panel(s) —
   individually for 1-2 panels and batched into a ``2x2``/``3x2`` grid when ``>= 3`` panels
   are needed — hand-draws, concatenates, and merges while keeping script & audio 100% UNTOUCHED!).
4. Long visual (``visual - audio > max_silence_pad_sec``) with ``script_editable=True`` and
   ``audio_locked=False``: generates cohesive filler narration in dynamic target language,
   re-synthesizes TTS, and merges.
5. Long visual with ``script_editable=False`` OR ``audio_locked=True``: ZERO filler LLM calls,
   ZERO script/audio edits — retimes ``animate_panel_drawing(target_duration_sec=audio_dur)``!
6. Real ADK ``AVSyncAgent`` trajectory eval with ``CostTrackingPlugin``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

from PIL import Image

from agents.av_sync_agent import (
    create_av_sync_agent,
    split_narration_into_expansion_beats,
    sync_subscene_av,
)
from core.config import load_config
from core.run_context import create_run_context, run_context_scope
from tests.evals.eval_harness import ScriptedLlmStep, ScriptedMockLlm, run_adk_agent_eval


def _touch_file(path: Path, data: bytes = b"mock_bytes") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)


def _write_png(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (320, 180), color=(255, 255, 255)).save(path)
    return str(path)


def test_av_sync_model_and_medium_thinking_config() -> None:
    """AVSyncAgent must use gemini-4-helium with thinking_level='medium'."""
    cfg = load_config()
    agent = create_av_sync_agent(config=cfg)
    assert agent.model == "gemini-4-helium"
    thinking_cfg = getattr(agent.generate_content_config, "thinking_config", None)
    assert thinking_cfg is not None
    assert "medium" in str(getattr(thinking_cfg, "thinking_level", "")).lower()


def test_av_sync_short_hold_passes_tpad(tmp_path: Path, monkeypatch: Any) -> None:
    """audio - visual <= cfg.liveliness.max_static_hold_sec (1.5s) passes via merge_audio_video_tool_fn."""
    cfg = load_config()
    run_ctx = create_run_context(run_id="eval_av_pass", output_dir=tmp_path / "run_pass", config=cfg)
    run_ctx.ensure_dirs()

    vid = _touch_file(run_ctx.work_dir / "draw.mp4")
    aud = _touch_file(run_ctx.work_dir / "tts.wav")
    merged = _touch_file(run_ctx.work_dir / "merged.mp4")

    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 8.0)
    monkeypatch.setattr("tools.utils.get_audio_duration", lambda _p: 9.2)  # +1.2s <= 1.5s
    monkeypatch.setattr("agents.av_sync_agent.merge_audio_video_tool_fn", lambda **_kw: merged)

    with run_context_scope(run_ctx):
        dec = sync_subscene_av(vid, aud, "Original narration.", config=cfg)

    assert dec.action == "pass_tpad"
    assert dec.extra_panels_generated == 0
    assert dec.liveliness_applied is False
    assert dec.filler_added is False
    assert dec.final_narration == "Original narration."
    assert dec.merged_video_path == merged


def test_av_sync_triggers_liveliness_canvas_and_omni_zero_jump_cut_handoff(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """RV2 Zero-Freeze Engine:
    - 1.5s < delta <= 12.0s triggers LivelinessAgent Canvas 2D continuation and stitches cleanly.
    - Direct panel (motion_applied=False): passes panel_image_path + segmentation_path.
    - Post-Omni (motion_applied=True): extracts exact final video frame for t=0 base image and
      passes segmentation_path=None (zero jump cut!).
    """
    from agents.liveliness_agent import LivelinessResult

    cfg = load_config()
    run_ctx = create_run_context(run_id="eval_av_live", output_dir=tmp_path / "run_live", config=cfg)
    run_ctx.ensure_dirs()

    base_panel = _write_png(run_ctx.work_dir / "panel_1.png")
    seg_json = _touch_file(run_ctx.work_dir / "panel_1.seg.json", b"{}")
    handoff_png = _write_png(run_ctx.work_dir / "omni_final_frame.png")
    vid = _touch_file(run_ctx.work_dir / "visual.mp4")
    aud = _touch_file(run_ctx.work_dir / "audio.wav")
    live_mp4 = _touch_file(run_ctx.work_dir / "liveliness.mp4")
    stitched_mp4 = _touch_file(run_ctx.work_dir / "stitched.mp4")
    merged_mp4 = _touch_file(run_ctx.work_dir / "merged.mp4")

    liveliness_calls: List[dict[str, Any]] = []
    extract_calls: List[str] = []
    concat_transitions: List[Any] = []

    def _fake_extract_final(video_path: str, work_dir: str = "", **_kw: Any) -> str:
        del work_dir
        extract_calls.append(video_path)
        return handoff_png

    def _fake_liveliness(**kwargs: Any) -> LivelinessResult:
        liveliness_calls.append(kwargs)
        return LivelinessResult(
            status="success",
            video_path=live_mp4,
            duration_sec=float(kwargs["duration_sec"]),
            frame_count=96,
            backend="canvas_2d",
            attempts=1,
        )

    def _fake_concat(*_a: Any, transition: Any = None, breath_sec: Any = None, **_kw: Any) -> str:
        concat_transitions.append((transition, breath_sec))
        return stitched_mp4

    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 6.0)
    monkeypatch.setattr("tools.utils.get_audio_duration", lambda _p: 10.0)  # +4.0s in (1.5, 12.0]
    monkeypatch.setattr("agents.av_sync_agent.extract_video_final_frame", _fake_extract_final)
    monkeypatch.setattr("agents.av_sync_agent.generate_panel_liveliness", _fake_liveliness)
    monkeypatch.setattr("agents.av_sync_agent.concatenate_scene_videos_tool_fn", _fake_concat)
    monkeypatch.setattr("agents.av_sync_agent.merge_audio_video_tool_fn", lambda **_kw: merged_mp4)

    color_bible = {"primary_hex": "#E68A00", "secondary_hex": "#C62828"}

    # Case A: Direct panel (motion_applied=False) -> keeps panel_image_path + SAM segmentation_path
    with run_context_scope(run_ctx):
        dec_direct = sync_subscene_av(
            vid,
            aud,
            "Direct panel narration.",
            panel_image_path=base_panel,
            segmentation_path=seg_json,
            motion_applied=False,
            color_bible=color_bible,
            config=cfg,
        )

    assert dec_direct.action == "liveliness_canvas"
    assert dec_direct.liveliness_applied is True
    assert dec_direct.liveliness_backend == "canvas_2d"
    assert dec_direct.liveliness_duration_sec == 4.0
    assert not extract_calls
    assert liveliness_calls[0]["panel_image_path"] == base_panel
    assert liveliness_calls[0]["segmentation_path"] == seg_json
    assert liveliness_calls[0]["color_bible"] == color_bible
    assert concat_transitions == [("none", 0.0)]

    # Case B: Post-Omni (motion_applied=True) -> extracts final video frame & clears SAM segmentation_path!
    with run_context_scope(run_ctx):
        dec_omni = sync_subscene_av(
            vid,
            aud,
            "Post-Omni continuation narration.",
            panel_image_path=base_panel,
            segmentation_path=seg_json,
            motion_applied=True,
            config=cfg,
        )

    assert dec_omni.action == "liveliness_canvas"
    assert dec_omni.liveliness_applied is True
    assert extract_calls == [vid]
    assert liveliness_calls[1]["panel_image_path"] == handoff_png
    assert liveliness_calls[1]["segmentation_path"] is None


def test_av_sync_dynamic_visual_expansion_batches_grid_when_3_plus_panels_needed(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """audio - visual >> max_static_hold_sec triggers Dynamic Visual Expansion with 2x2 grid batching."""
    cfg = load_config()
    run_ctx = create_run_context(run_id="eval_av_exp", output_dir=tmp_path / "run_exp", config=cfg)
    run_ctx.ensure_dirs()

    base_panel = _write_png(run_ctx.work_dir / "base_panel.png")
    vid = _touch_file(run_ctx.work_dir / "base_draw.mp4")
    aud = _touch_file(run_ctx.work_dir / "long_audio.wav")
    merged = _touch_file(run_ctx.work_dir / "expanded_merged.mp4")

    long_narration = (
        "The iron-cased Mysore rockets arched high above the Pollilur battlefield. "
        "British artillery wagons exploded in a sudden cloud of crimson smoke. "
        "Cavalry formations broke as fresh rocket volleys lit the morning horizon. "
        "Military engineers in Europe later studied these captured iron tubes to build the Congreve rocket."
    )

    grid_layouts_called: List[str] = []
    drawn_extra_count = {"n": 0}

    def _fake_gen_grid(**kwargs: Any) -> str:
        grid_layouts_called.append(str(kwargs.get("layout")))
        return _write_png(run_ctx.work_dir / "expansion_grid_2x2.png")

    def _fake_slice_grid(**_kwargs: Any) -> List[str]:
        return [_write_png(run_ctx.work_dir / f"exp_p_{i}.png") for i in range(1, 5)]

    def _fake_segment(**_kwargs: Any) -> Any:
        return SimpleNamespace(status="SKIPPED", json_path=None, groups=[])

    def _fake_animate(image_path: str, **_kwargs: Any) -> Any:
        drawn_extra_count["n"] += 1
        out_v = _touch_file(Path(image_path).with_suffix(".draw.mp4"))
        return SimpleNamespace(video_path=out_v, duration_sec=6.0, mode="single_pass")

    def _fake_concat(scene_video_paths: List[str], output_filename: str, output_dir: Any = None, **_kw: Any) -> str:
        # Base visual + 4 extra hand-drawn panels = 5 clips
        assert len(scene_video_paths) == 5
        return _touch_file(Path(output_dir or run_ctx.work_dir) / output_filename)

    # audio=30s vs visual=6s -> deficit=24s -> ceil(24/6)=4 extra panels -> batches into 2x2 grid!
    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 6.0)
    monkeypatch.setattr("tools.utils.get_audio_duration", lambda _p: 30.0)
    monkeypatch.setattr("agents.av_sync_agent._gen_grid_impl", _fake_gen_grid)
    monkeypatch.setattr("agents.av_sync_agent._slice_grid_impl", _fake_slice_grid)
    monkeypatch.setattr("agents.av_sync_agent.segment_panel", _fake_segment)
    monkeypatch.setattr("agents.av_sync_agent.animate_panel_drawing", _fake_animate)
    monkeypatch.setattr("agents.av_sync_agent.concatenate_scene_videos_tool_fn", _fake_concat)
    monkeypatch.setattr("agents.av_sync_agent.merge_audio_video_tool_fn", lambda **_kw: merged)

    # Also test clause/sentence splitter helper directly
    beats = split_narration_into_expansion_beats(long_narration, target_segments=4)
    assert len(beats) == 4
    assert " ".join(beats).split() == long_narration.split()

    with run_context_scope(run_ctx):
        dec = sync_subscene_av(
            vid,
            aud,
            long_narration,
            panel_image_path=base_panel,
            script_editable=False,  # Even when locked, visual expansion leaves script & audio untouched!
            audio_locked=True,
            config=cfg,
        )

    assert dec.action == "expand_visuals"
    assert dec.grid_batched is True
    assert dec.grid_layout_used == "2x2"
    assert grid_layouts_called == ["2x2"]
    assert dec.extra_panels_generated == 4
    assert drawn_extra_count["n"] == 4
    assert dec.final_narration == long_narration  # 100% untouched!
    assert dec.final_audio_path == aud  # 100% untouched!


def test_av_sync_filler_when_editable_vs_retime_when_locked(tmp_path: Path, monkeypatch: Any) -> None:
    """visual - audio > max_silence_pad_sec -> filler ONLY when editable; retime when locked."""
    cfg = load_config()
    run_ctx = create_run_context(run_id="eval_av_longvis", output_dir=tmp_path / "run_lv", config=cfg)
    run_ctx.ensure_dirs()

    panel = _write_png(run_ctx.work_dir / "panel.png")
    vid = _touch_file(run_ctx.work_dir / "long_draw.mp4")
    aud = _touch_file(run_ctx.work_dir / "short_audio.wav")
    new_tts = _touch_file(run_ctx.work_dir / "filler_tts.wav")
    retimed_vid = _touch_file(run_ctx.work_dir / "retimed_draw.mp4")
    merged = _touch_file(run_ctx.work_dir / "merged_lv.mp4")

    filler_calls: List[str] = []
    retime_targets: List[float] = []

    def _fake_filler(current_beat: str, **kwargs: Any) -> str:
        filler_calls.append(kwargs.get("language", ""))
        return current_beat + " The horizon glowed with quiet anticipation."

    def _fake_tts(text: str, **kwargs: Any) -> dict[str, Any]:
        del text
        assert kwargs.get("language") == "hindi"
        return {"audio_path": new_tts, "duration_seconds": 11.0}

    def _fake_animate(**kwargs: Any) -> Any:
        retime_targets.append(float(kwargs.get("target_duration_sec") or 0.0))
        return SimpleNamespace(video_path=retimed_vid, duration_sec=4.5, mode="single_pass")

    # visual=12.0s vs audio=4.5s -> excess visual = 7.5s > 2.0s
    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 12.0)
    monkeypatch.setattr("tools.utils.get_audio_duration", lambda _p: 4.5)
    monkeypatch.setattr("agents.av_sync_agent.generate_filler_narration", _fake_filler)
    monkeypatch.setattr("agents.av_sync_agent._synth_tts_impl", _fake_tts)
    monkeypatch.setattr("agents.av_sync_agent.animate_panel_drawing", _fake_animate)
    monkeypatch.setattr("agents.av_sync_agent.merge_audio_video_tool_fn", lambda **_kw: merged)

    # Case A: script_editable=True, audio_locked=False -> cohesive filler narration generated!
    with run_context_scope(run_ctx):
        dec_edit = sync_subscene_av(
            vid,
            aud,
            "Short beat.",
            panel_image_path=panel,
            script_editable=True,
            audio_locked=False,
            language="hindi",
            config=cfg,
        )
    assert dec_edit.action == "add_filler_narration"
    assert dec_edit.filler_added is True
    assert dec_edit.final_audio_path == new_tts
    assert "anticipation" in dec_edit.final_narration
    assert filler_calls == ["hindi"]
    assert not retime_targets

    # Case B: script_editable=False (verbatim lock) -> ZERO filler calls, retimes drawing!
    filler_calls.clear()
    with run_context_scope(run_ctx):
        dec_verb = sync_subscene_av(
            vid,
            aud,
            "Exact verbatim line.",
            panel_image_path=panel,
            script_editable=False,
            audio_locked=False,
            config=cfg,
        )
    assert dec_verb.action == "retime_drawing"
    assert dec_verb.filler_added is False
    assert dec_verb.final_narration == "Exact verbatim line."
    assert dec_verb.final_audio_path == aud
    assert not filler_calls
    assert retime_targets == [4.5]

    # Case C: audio_locked=True -> ZERO filler calls, retimes drawing!
    retime_targets.clear()
    with run_context_scope(run_ctx):
        dec_aud = sync_subscene_av(
            vid,
            aud,
            "User recorded speech.",
            panel_image_path=panel,
            script_editable=True,
            audio_locked=True,
            config=cfg,
        )
    assert dec_aud.action == "retime_drawing"
    assert not filler_calls
    assert retime_targets == [4.5]
    assert dec_aud.final_audio_path == aud


def test_av_sync_adk_agent_trajectory(tmp_path: Path, monkeypatch: Any) -> None:
    """Run real ADK AVSyncAgent through Runner verifying trajectory & CostTrackingPlugin."""
    cfg = load_config()
    run_ctx = create_run_context(run_id="eval_adk_av", output_dir=tmp_path / "adk_av", config=cfg)
    run_ctx.ensure_dirs()

    vid = _touch_file(run_ctx.work_dir / "v.mp4")
    aud = _touch_file(run_ctx.work_dir / "a.wav")
    merged = _touch_file(run_ctx.work_dir / "m.mp4")

    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 7.0)
    monkeypatch.setattr("tools.utils.get_audio_duration", lambda _p: 8.0)  # +1.0s <= 1.5s
    monkeypatch.setattr("agents.av_sync_agent.merge_audio_video_tool_fn", lambda **_kw: merged)

    mock_llm = ScriptedMockLlm(
        model="gemini-4-helium",
        steps=[
            ScriptedLlmStep(
                tool_name="resolve_av_sync_tool",
                tool_args={
                    "visual_video_path": vid,
                    "audio_path": aud,
                    "narration": "Test narration beat.",
                    "scene_number": 1,
                    "subscene_number": 1,
                },
            ),
            ScriptedLlmStep(text="Sub-scene 1.1 synchronized via tpad."),
        ],
    )
    agent = create_av_sync_agent(config=cfg, model=mock_llm)
    res = asyncio.run(
        run_adk_agent_eval(
            agent=agent,
            prompt="Align sub-scene 1.1 visual and audio.",
            run_context=run_ctx,
            rubric_fn=lambda traj, state, _txt: [
                ("resolve_av_sync_called", traj.count("resolve_av_sync_tool") == 1, str(traj.tool_names)),
                ("sync_decision_in_state", state.get("part_1_sub_1_sync", {}).get("action") == "pass_tpad", ""),
            ],
        )
    )
    assert res.passed_all, res.rubric_results
    assert res.total_cost_usd > 0.0


def test_av_sync_short_circuits_visual_expansion_immediately_on_budget_cap(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Regression (#44 fix #3): Dynamic Visual Expansion must short-circuit immediately on
    BudgetExceededError or budget-capped abort instead of looping repeated image-gen retries!
    """
    from core.cost_engine import BudgetExceededError

    cfg = load_config(
        overrides={
            "budget.warn_at_usd": 0.01,
            "budget.max_run_usd": 0.02,
            "budget.enforce_hard_cap": True,
        }
    )
    run_ctx = create_run_context(run_id="eval_av_bcap", output_dir=tmp_path / "run_bcap", config=cfg)
    run_ctx.ensure_dirs()

    vid = _touch_file(run_ctx.work_dir / "base.mp4")
    aud = _touch_file(run_ctx.work_dir / "long_audio.wav")
    merged = _touch_file(run_ctx.work_dir / "fallback_merged.mp4")

    grid_attempts = {"n": 0}
    img_attempts = {"n": 0}

    def _budget_abort_grid(**_kwargs: Any) -> Any:
        grid_attempts["n"] += 1
        raise BudgetExceededError("Hard cap reached")

    def _budget_abort_img(**_kwargs: Any) -> Any:
        img_attempts["n"] += 1
        return SimpleNamespace(image_path=None, error="Budget guardrail exceeded")

    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 5.0)
    monkeypatch.setattr("tools.utils.get_audio_duration", lambda _p: 28.0)  # Needs 4 panels (grid path)
    monkeypatch.setattr("agents.av_sync_agent._gen_grid_impl", _budget_abort_grid)
    monkeypatch.setattr("agents.av_sync_agent.generate_image", _budget_abort_img)
    monkeypatch.setattr("agents.av_sync_agent.merge_audio_video_tool_fn", lambda **_kw: merged)

    # Case 1: Grid call raises BudgetExceededError -> short-circuits immediately (0 individual image calls!)
    with run_context_scope(run_ctx):
        dec1 = sync_subscene_av(vid, aud, "Sentence one. Sentence two. Sentence three. Sentence four.", config=cfg)
    assert dec1.action == "pass_tpad"
    assert dec1.extra_panels_generated == 0
    assert grid_attempts["n"] == 1
    assert img_attempts["n"] == 0

    # Case 2: Already over hard cap BEFORE sync_subscene_av -> 0 grid calls & 0 individual image calls!
    run_ctx.ledger.record_image_generation(
        model_id="gemini-nano-banana-3",
        count=1,
        resolution="2K",
        agent_name="SceneProducerAgent",
    )
    grid_attempts["n"] = 0
    img_attempts["n"] = 0
    with run_context_scope(run_ctx):
        dec2 = sync_subscene_av(vid, aud, "Sentence one. Sentence two. Sentence three. Sentence four.", config=cfg)
    assert dec2.action == "pass_tpad"
    assert grid_attempts["n"] == 0
    assert img_attempts["n"] == 0

    # Case 3: 2-panel individual path returns budget error on panel 1 -> aborts immediately (1 attempt, NOT 2!)
    cfg_soft = load_config(overrides={"liveliness.enabled": False})
    run_ctx_soft = create_run_context(
        run_id="eval_av_bsoft", output_dir=tmp_path / "run_bsoft", config=cfg_soft
    )
    run_ctx_soft.ensure_dirs()
    monkeypatch.setattr("tools.utils.get_audio_duration", lambda _p: 15.0)  # Needs 2 panels
    with run_context_scope(run_ctx_soft):
        dec3 = sync_subscene_av(vid, aud, "Sentence one. Sentence two. Sentence three.", config=cfg_soft)
    assert dec3.action == "pass_tpad"
    assert img_attempts["n"] == 1
