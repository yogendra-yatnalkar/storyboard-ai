"""Behavioral & trajectory evals for ``SceneProducerAgent`` ($0.00 offline).

Verifies:
1. Model & thinking tiering: ``gemini-4-helium`` with ``thinking_level="medium"``.
2. Visual references strictly capped at ``<= max_references`` (2-3).
3. 2K whiteboard grid generation + ``evaluate_grid_quality`` Vision QA self-healing
   retry loop (retries when QA flags hands/panel numbers, succeeds on retry <= max_grid_retries).
4. Pure vector SVG text overlays applied ONLY on panels flagged by Vision QA
   (not blindly stamped onto clean panels!).
5. Hand-drawing ALWAYS executes FIRST (``segment_panel`` -> ``animate_panel_drawing``)
   before any optional motion video call.
6. Hard ``<= 1`` motion video call per sub-scene enforcement.
7. Dynamic target language propagation to TTS (e.g. Marathi, NOT hardcoded English)
   and locked user audio slicing when ``audio_locked=True``.
8. Intermediate work file purge when ``keep_intermediates=False`` (while preserving
   ``part_N_clean.mp4`` and ``last_panel_path``).
9. Real ADK ``SceneProducerAgent`` trajectory eval with ``CostTrackingPlugin``.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

from PIL import Image

from agents.av_sync_agent import AVSyncDecision
from agents.scene_producer import create_scene_producer_agent, produce_scene
from agents.story_architect import ProductionPlan
from core.config import load_config
from core.run_context import create_run_context, run_context_scope
from tests.evals.eval_harness import ScriptedLlmStep, ScriptedMockLlm, run_adk_agent_eval
from tools.adk_tools import normalize_scene_plan_for_grid
from tools.grid_panel_tool import GridQualityReport, PanelQualityAssessment, build_grid_prompt
from tools.text_overlay_tool import OverlayResult
from tools.video_gen_provider import VideoGenResult


def _write_png(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (320, 180), color=(255, 255, 255)).save(path)
    return str(path)


def test_scene_producer_model_and_medium_thinking_config() -> None:
    """SceneProducerAgent must use gemini-4-helium with thinking_level='medium'."""
    cfg = load_config()
    agent = create_scene_producer_agent(config=cfg)
    assert agent.model == "gemini-4-helium"
    thinking_cfg = getattr(agent.generate_content_config, "thinking_config", None)
    assert thinking_cfg is not None
    assert "medium" in str(getattr(thinking_cfg, "thinking_level", "")).lower()


def test_scene_producer_qa_retry_selective_svg_hand_draw_first_motion_cap_and_cleanup(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Comprehensive behavioral rubric check for SceneProducerAgent.produce_scene."""
    cfg = load_config(
        overrides={
            "reference_search.max_references": 3,
            "video_gen.enabled": True,
            "video_gen.scope": "none",
            "video_gen.max_calls_per_subscene": 1,
            "tts.single_pass_scene_narration": False,
            "audio.enable_marker_foley": False,
            "audio.enable_sfx_library": False,
            "image_gen.svg_overlay_stage": "pre_video",
            "image_gen.zero_text_in_image_gen": False,
        }
    )
    run_dir = tmp_path / "scene_run"
    run_ctx = create_run_context(
        run_id="eval_scene_1",
        output_dir=run_dir,
        config=cfg,
        explicit_target_language="marathi",
    )
    run_ctx.ensure_dirs()

    call_log: List[tuple[str, Any]] = []
    grid_attempt = {"n": 0}
    tts_languages_seen: List[str] = []
    svg_panels_seen: List[str] = []
    motion_calls_per_sub: Dict[str, int] = {}

    def _fake_select_refs(**kwargs: Any) -> Dict[str, Any]:
        # Matches real tools.reference_evaluator.select_scene_references contract ("selected_paths")
        refs = [_write_png(run_dir / "work" / f"ref_{i}.png") for i in range(1, 6)]
        assert kwargs["max_references"] <= 3
        chosen = refs[: kwargs["max_references"]]
        return {
            "selected_paths": chosen,
            "count": len(chosen),
            "max_references": kwargs["max_references"],
            "sources": {"web": chosen},
            "details": [],
        }

    def _fake_gen_grid(**kwargs: Any) -> str:
        grid_attempt["n"] += 1
        # Verify normalized grid scene_plan carries real "panels" key for tools.grid_panel_tool
        passed_plan = kwargs.get("scene_plan") or {}
        assert "panels" in passed_plan and len(passed_plan["panels"]) == 4
        call_log.append(
            (
                "generate_grid",
                {"attempt": grid_attempt["n"], "refs": len(kwargs.get("reference_image_paths") or [])},
            )
        )
        return _write_png(run_dir / "work" / f"grid_try_{grid_attempt['n']}.png")

    def _fake_slice_grid(**_kwargs: Any) -> List[str]:
        return [_write_png(run_dir / "work" / f"panel_{grid_attempt['n']}_{i}.png") for i in range(1, 5)]

    def _fake_eval_grid(**_kwargs: Any) -> GridQualityReport:
        if grid_attempt["n"] == 1:
            # First attempt fails Vision QA (detected hand & panel number -> triggers retry!)
            return GridQualityReport(
                passed=False,
                expected_panel_count=4,
                detected_panel_count=4,
                has_hands_or_tools=True,
                has_panel_numbers=True,
                overall_score=4,
                issues=["Visible marker hand in panel 2", "Panel number '1' drawn in corner"],
            )
        # Second attempt passes; ONLY panel 1 needs SVG overlay for mangled banner text!
        return GridQualityReport(
            passed=True,
            expected_panel_count=4,
            detected_panel_count=4,
            overall_score=9,
            panels_needing_svg_overlay=[1],
            panel_assessments=[
                PanelQualityAssessment(
                    panel_number=1,
                    text_quality_score=4,
                    needs_svg_overlay=True,
                    recommended_callout_text="म्हैसूर रॉकेट्स १७८०",
                    whitespace_box_pct={"x_pct": 10.0, "y_pct": 8.0, "w_pct": 50.0, "h_pct": 14.0},
                ),
                PanelQualityAssessment(panel_number=2, text_quality_score=10, needs_svg_overlay=False),
                PanelQualityAssessment(panel_number=3, text_quality_score=10, needs_svg_overlay=False),
                PanelQualityAssessment(panel_number=4, text_quality_score=10, needs_svg_overlay=False),
            ],
        )

    def _fake_apply_overlays(panel_image_path: str, callouts: Any, **kwargs: Any) -> OverlayResult:
        svg_panels_seen.append(panel_image_path)
        assert kwargs.get("language") == "marathi"
        out_img = _write_png(Path(panel_image_path).with_name("panel_1_overlay.png"))
        meta_p = Path(panel_image_path).with_name("panel_1_overlay_meta.json")
        meta_p.write_text(json.dumps({"callouts": [{"text": callouts[0].text}]}), encoding="utf-8")
        return OverlayResult(
            output_image_path=out_img,
            svg_path=str(meta_p.with_suffix(".svg")),
            metadata_path=str(meta_p),
            source_panel_path=panel_image_path,
            language="marathi",
            applied_callouts=list(callouts),
        )

    def _fake_segment_panel(image_path: str, **_kwargs: Any) -> Any:
        call_log.append(("segment", image_path))
        seg_p = Path(image_path).with_suffix(".seg.json")
        seg_p.write_text("{}", encoding="utf-8")
        return SimpleNamespace(status="SUCCESS", json_path=str(seg_p), groups=["rocket", "fort"])

    def _fake_animate(image_path: str, **kwargs: Any) -> Any:
        call_log.append(
            (
                "hand_draw",
                image_path,
                kwargs.get("target_duration_sec"),
                kwargs.get("end_duration_sec"),
            )
        )
        vid = Path(image_path).with_suffix(".draw.mp4")
        vid.write_bytes(b"draw_mp4")
        # Matches real tools.draw_animation.DrawAnimationResult.mode == "sam_segmented"
        return SimpleNamespace(video_path=str(vid), duration_sec=6.0, mode="sam_segmented", error=None)

    def _fake_motion(panel_image_path: str, motion_prompt: str, *, subscene_id: str, **_kwargs: Any) -> VideoGenResult:
        del panel_image_path, motion_prompt
        call_log.append(("motion_video", subscene_id))
        motion_calls_per_sub[subscene_id] = motion_calls_per_sub.get(subscene_id, 0) + 1
        run_ctx.record_video_call_success(subscene_id)
        motion_vid = run_dir / "work" / f"motion_{subscene_id}.mp4"
        motion_vid.write_bytes(b"motion_mp4")
        # Matches real tools.video_gen_provider.VideoGenResult lowercase status == "success"
        return VideoGenResult(
            status="success",
            video_path=str(motion_vid),
            model_id="gemini-omni-1.2-flash",
            requested_resolution="360p",
            output_resolution="720p",
            upscaled_from_360p=True,
            duration_seconds=5.0,
            subscene_id=subscene_id,
        )

    def _fake_extract_frame0(video_path: str, **_kwargs: Any) -> str:
        frame0 = _write_png(run_dir / "work" / f"frame0_{Path(video_path).stem}.png")
        call_log.append(("extract_frame0", frame0))
        return frame0

    def _fake_stitch(
        draw_video_path: str,
        motion_video_path: str,
        *,
        crossfade_sec: float = 0.0,
        **_kwargs: Any,
    ) -> str:
        call_log.append(("stitch", draw_video_path, motion_video_path, float(crossfade_sec)))
        stitched = Path(motion_video_path).with_name("stitched_" + Path(motion_video_path).name)
        stitched.write_bytes(b"stitched_mp4")
        return str(stitched)

    def _fake_tts(text: str, *, language: str = "english", subscene_id: str = "", **_kwargs: Any) -> Dict[str, Any]:
        del text
        call_log.append(("tts", subscene_id))
        tts_languages_seen.append(language)
        wav = run_dir / "work" / f"tts_{subscene_id}.wav"
        wav.write_bytes(b"RIFFWAVE")
        return {"audio_path": str(wav), "duration_seconds": 6.5}

    def _fake_sync(
        visual_video_path: str,
        audio_path: str,
        narration: str,
        *,
        subscene_id: str = "",
        **_kw: Any,
    ) -> AVSyncDecision:
        del visual_video_path
        merged = run_dir / "work" / f"merged_{subscene_id}.mp4"
        merged.write_bytes(b"merged_mp4")
        return AVSyncDecision(
            action="pass_tpad",
            audio_duration_sec=6.5,
            visual_duration_sec=6.0,
            delta_sec=0.5,
            merged_video_path=str(merged),
            final_audio_path=audio_path,
            final_narration=narration,
        )

    def _fake_concat(scene_video_paths: List[str], output_filename: str, output_dir: Any = None, **_kw: Any) -> str:
        assert len(scene_video_paths) == 4
        out = Path(output_dir or (run_dir / "work")) / output_filename
        out.write_bytes(b"part_clean_mp4_bytes")
        return str(out)

    monkeypatch.setattr("agents.scene_producer._select_refs_impl", _fake_select_refs)
    monkeypatch.setattr("agents.scene_producer._gen_grid_impl", _fake_gen_grid)
    monkeypatch.setattr("agents.scene_producer._slice_grid_impl", _fake_slice_grid)
    monkeypatch.setattr("agents.scene_producer._eval_grid_impl", _fake_eval_grid)
    monkeypatch.setattr("agents.scene_producer.apply_text_overlays", _fake_apply_overlays)
    monkeypatch.setattr("agents.scene_producer.segment_panel", _fake_segment_panel)
    monkeypatch.setattr("agents.scene_producer.animate_panel_drawing", _fake_animate)
    monkeypatch.setattr("agents.scene_producer.generate_subscene_motion_video", _fake_motion)
    monkeypatch.setattr("agents.scene_producer.extract_video_first_frame", _fake_extract_frame0)
    monkeypatch.setattr("agents.scene_producer.stitch_hand_draw_and_motion", _fake_stitch)
    monkeypatch.setattr("agents.scene_producer._synth_tts_impl", _fake_tts)
    monkeypatch.setattr("agents.scene_producer.sync_subscene_av", _fake_sync)
    monkeypatch.setattr("agents.scene_producer.concatenate_scene_videos_tool_fn", _fake_concat)
    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 26.0)

    scene_plan = {
        "part_number": 1,
        "scene_id": "part_1",
        "title": "Pollilur",
        "synopsis": "Rocket launch.",
        "search_queries": ["Tipu Sultan", "Mysore Rocket", "Srirangapatna", "Extra Query"],
        "selective_colors": ["crimson red", "warm gold"],
        "subscenes": [
            {
                "subscene_number": i,
                "narration": f"मराठी वाक्य {i}",
                "visual_description": f"Panel {i}",
                "text_callout": {"text": "म्हैसूर रॉकेट्स १७८०"} if i == 1 else None,
                "is_motion_candidate": i == 4,  # Only panel 4 requests motion!
                "motion_prompt": "Rocket trails rise cleanly" if i == 4 else "",
            }
            for i in range(1, 5)
        ],
    }

    with run_context_scope(run_ctx):
        res = produce_scene(
            scene_plan=scene_plan,
            target_language="marathi",
            max_grid_retries=2,
            keep_intermediates=False,
            config=cfg,
        )

    assert res.status == "completed"
    assert len(res.references_used) == 3  # Real selected_paths preserved & strictly capped at 3!
    assert res.grid_attempts == 2  # Failed QA on attempt 1, self-healed on attempt 2!
    assert res.grid_qa_passed is True
    # Pure vector SVG applied ONLY to panel 1 (flagged by Vision QA), NOT panels 2-4
    assert len(svg_panels_seen) == 1
    assert res.subscenes[0].svg_overlay_applied is True
    assert all(not sub.svg_overlay_applied for sub in res.subscenes[1:])
    # Audio-First Pacing + RV2.5 Frame #0 Seamless Handoff:
    # TTS runs FIRST; panel 4 computes Omni -> Frame #0 -> SAM/hand-draw(0s tail) -> stitch([draw, motion], 0.0)!
    tts_indices = [i for i, entry in enumerate(call_log) if entry[0] == "tts"]
    draw_entries = [(i, entry) for i, entry in enumerate(call_log) if entry[0] == "hand_draw"]
    motion_indices = [i for i, entry in enumerate(call_log) if entry[0] == "motion_video"]
    frame0_indices = [i for i, entry in enumerate(call_log) if entry[0] == "extract_frame0"]
    stitch_entries = [entry for entry in call_log if entry[0] == "stitch"]
    assert len(tts_indices) == 4
    assert len(draw_entries) == 4
    assert all(t_idx < d_idx for t_idx, (d_idx, _) in zip(tts_indices, draw_entries))
    assert len(motion_indices) == 1
    assert len(frame0_indices) == 1
    assert motion_indices[0] < frame0_indices[0] < draw_entries[3][0]
    # Panel 4 drew exact Omni Frame #0 with end_duration_sec=0.0; panels 1-3 kept end_duration_sec=1.0
    assert "frame0_" in str(draw_entries[3][1][1])
    assert draw_entries[3][1][3] == 0.0
    assert all(entry[3] == 1.0 for _, entry in draw_entries[:3])
    # Stitch playback order is STILL [hand_draw, motion] with crossfade_sec=0.0!
    assert len(stitch_entries) == 1
    assert stitch_entries[0][1].endswith(".draw.mp4")
    assert "motion_part_1_sub_4.mp4" in stitch_entries[0][2]
    assert stitch_entries[0][3] == 0.0
    # Audio-first pacing computes draw_target_sec in [4.0, 7.5]
    draw_targets = [entry[2] for _, entry in draw_entries]
    assert all(target is not None and 4.0 <= float(target) <= 7.5 for target in draw_targets)
    assert res.subscenes[3].motion_video_applied is True
    assert res.subscenes[3].used_motion_first_frame is True
    # Hard <= 1 motion video call per sub-scene
    assert motion_calls_per_sub == {"part_1_sub_4": 1}
    # Dynamic language propagated to ALL TTS calls
    assert tts_languages_seen == ["marathi", "marathi", "marathi", "marathi"]
    # Intermediate work files purged while part_1_clean.mp4 & last_panel preserved
    assert res.purged_intermediates > 0
    assert res.part_clean_video_path and Path(res.part_clean_video_path).is_file()
    assert res.last_panel_path and Path(res.last_panel_path).is_file()


def test_scene_producer_adk_agent_trajectory(tmp_path: Path, monkeypatch: Any) -> None:
    """Run real ADK SceneProducerAgent through Runner verifying shared tool trajectory."""
    cfg = load_config()
    run_dir = tmp_path / "adk_scene"
    run_ctx = create_run_context(run_id="eval_adk_scene", output_dir=run_dir, config=cfg)
    run_ctx.ensure_dirs()

    grid_png = _write_png(run_dir / "work" / "g1.png")
    panel_one = _write_png(run_dir / "work" / "p1.png")
    draw_mp4 = run_dir / "work" / "d1.mp4"
    draw_mp4.write_bytes(b"draw")
    tts_wav = run_dir / "work" / "t1.wav"
    tts_wav.write_bytes(b"wav")
    merged_mp4 = run_dir / "work" / "m1.mp4"
    merged_mp4.write_bytes(b"merged")

    monkeypatch.setattr(
        "tools.adk_tools._select_scene_references_impl",
        lambda **_kw: {"selected_paths": [panel_one], "count": 1, "details": []},
    )
    monkeypatch.setattr("tools.adk_tools._generate_storyboard_grid_impl", lambda **_kw: grid_png)
    monkeypatch.setattr("tools.adk_tools._slice_grid_into_panels_impl", lambda **_kw: [panel_one])
    monkeypatch.setattr(
        "tools.adk_tools._evaluate_grid_quality_impl",
        lambda **_kw: GridQualityReport(passed=True, expected_panel_count=1, detected_panel_count=1, overall_score=9),
    )
    monkeypatch.setattr(
        "tools.adk_tools.segment_panel",
        lambda **_kw: SimpleNamespace(
            status="SKIPPED", json_path=None, groups=[], masks_count=0, gpu_wall_seconds=0.0
        ),
    )
    monkeypatch.setattr(
        "tools.adk_tools.animate_panel_drawing",
        lambda **_kw: SimpleNamespace(
            video_path=str(draw_mp4), duration_sec=5.0, mode="sam_segmented", error=None
        ),
    )
    monkeypatch.setattr(
        "tools.adk_tools._synthesize_tts_audio_impl",
        lambda **_kw: {
            "audio_path": str(tts_wav),
            "duration_seconds": 5.0,
            "voice": "Aoede",
            "model_id": cfg.models.tts,
        },
    )
    monkeypatch.setattr("tools.adk_tools.merge_audio_video_tool_fn", lambda **_kw: str(merged_mp4))
    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 5.0)

    scene_plan_str = json.dumps(
        {"part_number": 1, "subscenes": [{"subscene_number": 1, "visual_description": "Fort"}]}
    )
    mock_llm = ScriptedMockLlm(
        model="gemini-4-helium",
        steps=[
            ScriptedLlmStep(
                tool_name="select_scene_references",
                tool_args={"scene_number": 1, "search_queries_json": '["Tipu Sultan"]'},
            ),
            ScriptedLlmStep(
                tool_name="generate_storyboard_grid",
                tool_args={"scene_number": 1, "scene_plan_json": scene_plan_str},
            ),
            ScriptedLlmStep(tool_name="slice_grid_panels", tool_args={"scene_number": 1}),
            ScriptedLlmStep(
                tool_name="evaluate_grid_quality",
                tool_args={"scene_number": 1, "expected_panel_count": 1},
            ),
            ScriptedLlmStep(
                tool_name="segment_panel_sam3",
                tool_args={"panel_image_path": panel_one, "scene_number": 1, "subscene_number": 1},
            ),
            ScriptedLlmStep(
                tool_name="animate_whiteboard_drawing",
                tool_args={"panel_image_path": panel_one, "scene_number": 1, "subscene_number": 1},
            ),
            ScriptedLlmStep(
                tool_name="synthesize_tts_audio",
                tool_args={"text": "Narration", "scene_number": 1, "subscene_number": 1},
            ),
            ScriptedLlmStep(
                tool_name="merge_av_clip",
                tool_args={
                    "video_path": str(draw_mp4),
                    "audio_path": str(tts_wav),
                    "scene_number": 1,
                    "subscene_number": 1,
                },
            ),
            ScriptedLlmStep(text="Scene 1 produced cleanly."),
        ],
    )
    agent = create_scene_producer_agent(config=cfg, model=mock_llm, include_sub_agents=False)

    res = asyncio.run(
        run_adk_agent_eval(
            agent=agent,
            prompt="Produce Scene 1.",
            run_context=run_ctx,
            rubric_fn=lambda traj, _state, _txt: [
                (
                    "refs_before_grid",
                    traj.first_index("select_scene_references")
                    < traj.first_index("generate_storyboard_grid"),
                    "",
                ),
                (
                    "qa_after_slice",
                    traj.first_index("slice_grid_panels")
                    < traj.first_index("evaluate_grid_quality"),
                    "",
                ),
                ("hand_draw_ran", traj.count("animate_whiteboard_drawing") == 1, ""),
                ("no_svg_when_clean", traj.count("apply_vector_text_overlay") == 0, ""),
                ("no_motion_when_disabled", traj.count("generate_motion_video_once") == 0, ""),
            ],
        )
    )
    assert res.passed_all, res.rubric_results
    # Verify real selected_paths stored into session state and sam_segmented reported properly
    assert res.final_state.get("part_1_references") == [panel_one]


def test_real_grid_prompt_preserves_planned_visual_descriptions_and_banners() -> None:
    """Regression test invoking real tools.grid_panel_tool.build_grid_prompt on ProductionPlan."""
    plan = ProductionPlan(
        title="Mysore Rockets",
        topic="Mysore Rockets 1780",
        scenes=[
            {
                "part_number": 1,
                "title": "Pollilur",
                "synopsis": "Iron rockets at dawn",
                "selective_colors": ["crimson red", "warm gold"],
                "subscenes": [
                    {
                        "subscene_number": i,
                        "narration": f"Beat {i}",
                        "visual_description": f"UNIQUE_VISUAL_DESCRIPTION_{i}",
                        "text_callout": {"text": "MYSORE 1780"} if i == 1 else None,
                    }
                    for i in range(1, 7)
                ],
            }
        ],
    )
    legacy_scene = plan.to_legacy_screenplay()[0]
    normalized = normalize_scene_plan_for_grid(legacy_scene)
    # Default zero_text_in_image_gen=True: preserves visual descriptions, forbids raster text in Nano Banana!
    prompt_zero_text = build_grid_prompt(
        normalized, layout="3x2", selective_colors=legacy_scene["selective_colors"]
    )
    for idx in range(1, 7):
        assert f"UNIQUE_VISUAL_DESCRIPTION_{idx}" in prompt_zero_text
    assert "MYSORE 1780" not in prompt_zero_text
    assert "ZERO TEXT" in prompt_zero_text.upper()
    assert "Sequential action progression beat" not in prompt_zero_text

    # Legacy zero_text_in_image_gen=False: includes planned text_banner when explicitly requested
    prompt_legacy = build_grid_prompt(
        normalized,
        layout="3x2",
        selective_colors=legacy_scene["selective_colors"],
        zero_text_in_image_gen=False,
    )
    assert "MYSORE 1780" in prompt_legacy


def test_scene_producer_rv2_all_panels_scope_audio_first_and_motion_handoff(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """RV2.5 default (2x2 full-bleed, video_gen.enabled=True, scope='all_panels', Frame #0 handoff):
    - Audio-first runs before Omni & hand-drawing with target_duration_sec accounting for 5s Omni motion.
    - Computes 1x Omni FIRST -> extracts Frame #0 -> SAM 3 + draw_animation(end_duration_sec=0) on Frame #0
      -> stitches [hand_draw, motion] with crossfade_sec=0.0 (hand-drawing STILL plays FIRST!).
    - Passes motion_applied=True to sync_subscene_av for 0-jump-cut LivelinessAgent handoff.
    """
    cfg = load_config(
        overrides={
            "video_gen.scope": "all_panels",
            "tts.single_pass_scene_narration": False,
            "audio.enable_marker_foley": False,
            "audio.enable_sfx_library": False,
        }
    )
    assert cfg.image_gen.grid_layout == "2x2"
    assert cfg.video_gen.enabled is True
    assert cfg.video_gen.scope == "all_panels"
    assert cfg.video_gen.use_motion_first_frame_for_drawing is True

    run_dir = tmp_path / "rv2_all_panels"
    run_ctx = create_run_context(run_id="eval_rv2_all", output_dir=run_dir, config=cfg)
    run_ctx.ensure_dirs()

    events: List[tuple[str, str]] = []
    draw_targets: List[float] = []
    draw_end_durations: List[float] = []
    drawn_images: List[str] = []
    segmented_images: List[str] = []
    stitch_calls: List[tuple[str, str, float]] = []
    sync_motion_flags: List[bool] = []
    motion_counts: Dict[str, int] = {}

    monkeypatch.setattr(
        "agents.scene_producer._select_refs_impl",
        lambda **_kw: {"selected_paths": [], "count": 0, "details": []},
    )
    monkeypatch.setattr(
        "agents.scene_producer._gen_grid_impl",
        lambda **kw: _write_png(run_dir / "work" / f"grid_{kw.get('layout')}.png"),
    )
    monkeypatch.setattr(
        "agents.scene_producer._slice_grid_impl",
        lambda **_kw: [_write_png(run_dir / "work" / f"p_{idx}.png") for idx in range(1, 5)],
    )
    monkeypatch.setattr(
        "agents.scene_producer._eval_grid_impl",
        lambda **_kw: GridQualityReport(passed=True, expected_panel_count=4, detected_panel_count=4, overall_score=9),
    )

    def _fake_segment(image_path: str, **_kw: Any) -> Any:
        events.append(("segment", Path(image_path).stem))
        segmented_images.append(image_path)
        return SimpleNamespace(status="SKIPPED", json_path=None, groups=[])

    def _fake_tts(text: str, *, subscene_id: str = "", **_kw: Any) -> Dict[str, Any]:
        del text
        events.append(("tts", subscene_id))
        wav = run_dir / "work" / f"tts_{subscene_id}.wav"
        wav.write_bytes(b"RIFF")
        return {"audio_path": str(wav), "duration_seconds": 11.0}

    def _fake_draw(
        image_path: str,
        *,
        target_duration_sec: float = 6.0,
        end_duration_sec: float = 1.0,
        **_kw: Any,
    ) -> Any:
        events.append(("draw", Path(image_path).stem))
        drawn_images.append(image_path)
        draw_targets.append(float(target_duration_sec))
        draw_end_durations.append(float(end_duration_sec))
        vid = Path(image_path).with_suffix(".draw.mp4")
        vid.write_bytes(b"draw")
        return SimpleNamespace(video_path=str(vid), duration_sec=float(target_duration_sec), mode="single_pass")

    def _fake_motion(*_a: Any, subscene_id: str = "", **_kw: Any) -> VideoGenResult:
        events.append(("motion", subscene_id))
        motion_counts[subscene_id] = motion_counts.get(subscene_id, 0) + 1
        run_ctx.record_video_call_success(subscene_id)
        vid = run_dir / "work" / f"omni_{subscene_id}.mp4"
        vid.write_bytes(b"omni")
        return VideoGenResult(
            status="success",
            video_path=str(vid),
            model_id="gemini-omni-1.2-flash",
            requested_resolution="360p",
            output_resolution="720p",
            upscaled_from_360p=True,
            duration_seconds=5.0,
            subscene_id=subscene_id,
        )

    def _fake_extract_frame0(video_path: str, **_kw: Any) -> str:
        frame0 = _write_png(run_dir / "work" / f"omni_frame0_{Path(video_path).stem}.png")
        events.append(("extract_frame0", Path(frame0).stem))
        return frame0

    def _fake_stitch(
        draw_video_path: str = "",
        motion_video_path: str = "",
        *,
        crossfade_sec: float = 0.0,
        **_kw: Any,
    ) -> str:
        events.append(("stitch", Path(motion_video_path).stem))
        stitch_calls.append((draw_video_path, motion_video_path, float(crossfade_sec)))
        stitched_path = Path(motion_video_path).with_name("st_" + Path(motion_video_path).name)
        stitched_path.write_bytes(b"stitched")
        return str(stitched_path)

    def _fake_sync(
        visual_video_path: str = "",
        audio_path: str = "",
        narration: str = "",
        *,
        subscene_id: str = "",
        motion_applied: bool = False,
        **_kw: Any,
    ) -> AVSyncDecision:
        del visual_video_path
        sync_motion_flags.append(bool(motion_applied))
        out = run_dir / "work" / f"sync_{subscene_id}.mp4"
        out.write_bytes(b"synced")
        return AVSyncDecision(
            action="pass_tpad",
            audio_duration_sec=11.0,
            visual_duration_sec=11.0,
            delta_sec=0.0,
            merged_video_path=str(out),
            final_audio_path=audio_path,
            final_narration=narration,
        )

    def _fake_concat(
        scene_video_paths: List[str],
        output_filename: str,
        output_dir: Any = None,
        **_kw: Any,
    ) -> str:
        del scene_video_paths
        out = Path(output_dir or (run_dir / "work")) / output_filename
        out.write_bytes(b"part_clean")
        return str(out)

    monkeypatch.setattr("agents.scene_producer.segment_panel", _fake_segment)
    monkeypatch.setattr("agents.scene_producer._synth_tts_impl", _fake_tts)
    monkeypatch.setattr("agents.scene_producer.animate_panel_drawing", _fake_draw)
    monkeypatch.setattr("agents.scene_producer.generate_subscene_motion_video", _fake_motion)
    monkeypatch.setattr("agents.scene_producer.extract_video_first_frame", _fake_extract_frame0)
    monkeypatch.setattr("agents.scene_producer.stitch_hand_draw_and_motion", _fake_stitch)
    monkeypatch.setattr("agents.scene_producer.sync_subscene_av", _fake_sync)
    monkeypatch.setattr("agents.scene_producer.concatenate_scene_videos_tool_fn", _fake_concat)
    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 44.0)

    scene_plan = {
        "part_number": 1,
        "scene_id": "part_1",
        "title": "All Panels Motion",
        "subscenes": [
            {"subscene_number": i, "narration": f"Beat {i}", "visual_description": f"Visual {i}"}
            for i in range(1, 5)
        ],
    }
    with run_context_scope(run_ctx):
        res = produce_scene(scene_plan=scene_plan, config=cfg, keep_intermediates=True)

    assert res.status == "completed"
    # Every sub-scene gets exactly 1 Omni call under scope="all_panels"
    assert motion_counts == {f"part_1_sub_{i}": 1 for i in range(1, 5)}
    assert all(sub.motion_video_applied for sub in res.subscenes)
    assert all(sub.used_motion_first_frame for sub in res.subscenes)
    # Audio-first pacing: 11.0s audio - 5.0s Omni = 6.0s target hand-draw duration, end_duration_sec=0.0!
    assert draw_targets == [6.0, 6.0, 6.0, 6.0]
    assert draw_end_durations == [0.0, 0.0, 0.0, 0.0]
    # Both SAM 3 and draw_animation ran directly on omni_frame0_*.png!
    assert all("omni_frame0_" in p for p in segmented_images)
    assert all("omni_frame0_" in p for p in drawn_images)
    # Playback order strictly [draw_video, motion_video] with crossfade_sec=0.0!
    assert len(stitch_calls) == 4
    for draw_vid, motion_vid, xfade in stitch_calls:
        assert draw_vid.endswith(".draw.mp4")
        assert "omni_part_1_sub_" in motion_vid
        assert xfade == 0.0
    # Every sub-scene passed motion_applied=True to sync_subscene_av for 0-jump-cut handoff
    assert sync_motion_flags == [True, True, True, True]
    # Per-subscene RV2.5 execution order strictly: tts -> motion -> extract_frame0 -> segment -> draw -> stitch
    for idx in range(4):
        chunk = [ev[0] for ev in events[idx * 6 : (idx + 1) * 6]]
        assert chunk == ["tts", "motion", "extract_frame0", "segment", "draw", "stitch"]


def test_scene_producer_omni_error_falls_back_gracefully_to_panel_drawing(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """When Omni returns status='error' in Frame #0 mode, fall back cleanly to drawing panel directly."""
    cfg = load_config(
        overrides={
            "video_gen.scope": "all_panels",
            "tts.single_pass_scene_narration": False,
            "audio.enable_marker_foley": False,
            "audio.enable_sfx_library": False,
        }
    )
    run_dir = tmp_path / "rv2_omni_fallback"
    run_ctx = create_run_context(run_id="eval_rv2_fb", output_dir=run_dir, config=cfg)
    run_ctx.ensure_dirs()

    panel_one = _write_png(run_dir / "work" / "p_1.png")
    drawn_sources: List[str] = []
    drawn_end_durs: List[float] = []
    frame0_called = {"n": 0}

    monkeypatch.setattr(
        "agents.scene_producer._select_refs_impl",
        lambda **_kw: {"selected_paths": [], "count": 0, "details": []},
    )
    monkeypatch.setattr("agents.scene_producer._gen_grid_impl", lambda **_kw: panel_one)
    monkeypatch.setattr("agents.scene_producer._slice_grid_impl", lambda **_kw: [panel_one])
    monkeypatch.setattr(
        "agents.scene_producer._eval_grid_impl",
        lambda **_kw: GridQualityReport(passed=True, expected_panel_count=1, detected_panel_count=1, overall_score=9),
    )
    monkeypatch.setattr(
        "agents.scene_producer.segment_panel",
        lambda **_kw: SimpleNamespace(status="SKIPPED", json_path=None, groups=[]),
    )
    monkeypatch.setattr(
        "agents.scene_producer._synth_tts_impl",
        lambda **_kw: {"audio_path": str(run_dir / "work" / "tts.wav"), "duration_seconds": 7.0},
    )
    (run_dir / "work" / "tts.wav").write_bytes(b"RIFF")

    monkeypatch.setattr(
        "agents.scene_producer.generate_subscene_motion_video",
        lambda *_a, subscene_id="", **_kw: VideoGenResult(
            status="error",
            video_path=None,
            model_id="gemini-omni-1.2-flash",
            subscene_id=subscene_id,
            error="Simulated API error",
        ),
    )

    def _fail_if_called(*_a: Any, **_kw: Any) -> str:
        frame0_called["n"] += 1
        return panel_one

    def _fake_draw(image_path: str, *, end_duration_sec: float = 1.0, **_kw: Any) -> Any:
        drawn_sources.append(image_path)
        drawn_end_durs.append(float(end_duration_sec))
        vid = run_dir / "work" / "fallback.draw.mp4"
        vid.write_bytes(b"draw")
        return SimpleNamespace(video_path=str(vid), duration_sec=7.0, mode="single_pass")

    def _fake_sync(
        visual_video_path: str = "",
        audio_path: str = "",
        narration: str = "",
        *,
        motion_applied: bool = False,
        **_kw: Any,
    ) -> AVSyncDecision:
        assert motion_applied is False
        return AVSyncDecision(
            action="pass_tpad",
            audio_duration_sec=7.0,
            visual_duration_sec=7.0,
            delta_sec=0.0,
            merged_video_path=visual_video_path,
            final_audio_path=audio_path,
            final_narration=narration,
        )

    def _fake_concat(
        scene_video_paths: List[str],
        output_filename: str,
        output_dir: Any = None,
        **_kw: Any,
    ) -> str:
        del scene_video_paths
        out = Path(output_dir or (run_dir / "work")) / output_filename
        out.write_bytes(b"clean")
        return str(out)

    monkeypatch.setattr("agents.scene_producer.extract_video_first_frame", _fail_if_called)
    monkeypatch.setattr("agents.scene_producer.animate_panel_drawing", _fake_draw)
    monkeypatch.setattr("agents.scene_producer.sync_subscene_av", _fake_sync)
    monkeypatch.setattr("agents.scene_producer.concatenate_scene_videos_tool_fn", _fake_concat)
    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 7.0)

    scene_plan = {
        "part_number": 1,
        "scene_id": "part_1",
        "title": "Fallback Scene",
        "subscenes": [{"subscene_number": 1, "narration": "Fallback beat.", "visual_description": "Sketch"}],
    }
    with run_context_scope(run_ctx):
        res = produce_scene(scene_plan=scene_plan, config=cfg, keep_intermediates=True)

    assert res.status == "completed"
    assert frame0_called["n"] == 0
    assert drawn_sources == [panel_one]
    assert drawn_end_durs == [1.0]
    assert res.subscenes[0].motion_video_applied is False
    assert res.subscenes[0].used_motion_first_frame is False


def test_scene_producer_rv3_single_pass_tts_proactive_svg_ink_stroke_color_bible_foley_slideleft(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """RV3 comprehensive eval covering ALL scene-level upgrades under real defaults:
    - Single-pass full-scene TTS (1 call for all 4 beats; 0 per-beat TTS calls).
    - Color Bible (#E68A00 + #C62828) threaded to grid gen, Vision QA, SVG overlays, and AVSync/Liveliness.
    - Proactive Vision QA <svg> whitespace callout in Marathi Devanagari stamped BEFORE Omni/draw.
    - Continuous ink_stroke drawing at unified 24 fps + fadewhite (0.45s, 0.35s breath) + marker Foley.
    """
    from tools.text_overlay_tool import OverlayLayerResult
    from tools.tts_tool import SceneNarrationResult

    cfg = load_config(
        overrides={
            "video_gen.scope": "all_panels",
            "audio.enable_sfx_library": False,
            "image_gen.defer_svg_to_master": False,
        }
    )
    assert cfg.execution.fps == 24
    assert cfg.draw.style == "ink_stroke"
    assert cfg.tts.single_pass_scene_narration is True
    assert cfg.audio.enable_marker_foley is True
    assert cfg.execution.scene_transition == "fadewhite"
    assert cfg.execution.scene_transition_sec == 0.45
    assert cfg.execution.subscene_breath_sec == 0.35
    assert cfg.image_gen.proactive_svg_callouts is True
    assert cfg.image_gen.zero_text_in_image_gen is True
    assert cfg.image_gen.svg_overlay_stage == "post_video"

    run_dir = tmp_path / "rv3_scene"
    run_ctx = create_run_context(
        run_id="eval_rv3_scene",
        output_dir=run_dir,
        config=cfg,
        explicit_target_language="marathi",
    )
    run_ctx.ensure_dirs()

    color_bible = {
        "primary_hex": "#E68A00",
        "primary_name": "Saffron Gold",
        "secondary_hex": "#C62828",
        "secondary_name": "Vermilion Crimson",
    }

    captured: Dict[str, Any] = {
        "single_pass_calls": 0,
        "per_beat_tts_calls": 0,
        "pre_video_overlay_calls": 0,
        "post_video_rgba_calls": [],
        "post_video_composite_calls": [],
        "omni_input_panels": [],
        "draw_styles": [],
        "draw_fps": [],
        "foley_windows": [],
        "foley_db": None,
        "concat_kwargs": {},
        "color_bibles_seen": {},
        "event_order": [],
    }

    monkeypatch.setattr(
        "agents.scene_producer._select_refs_impl",
        lambda **_kw: {"selected_paths": [], "count": 0, "details": []},
    )

    def _fake_grid(**kwargs: Any) -> str:
        captured["color_bibles_seen"]["grid"] = kwargs.get("color_bible")
        return _write_png(run_dir / "work" / "rv3_grid.png")

    def _fake_slice(**_kw: Any) -> List[str]:
        return [_write_png(run_dir / "work" / f"rv3_p{idx}.png") for idx in range(1, 5)]

    def _fake_eval(**kwargs: Any) -> GridQualityReport:
        captured["color_bibles_seen"]["qa"] = kwargs.get("color_bible")
        assert kwargs.get("proactive_callouts") is True
        assert kwargs.get("target_language") == "marathi"
        assert len(kwargs.get("panel_narrations") or []) == 4
        return GridQualityReport(
            passed=True,
            expected_panel_count=4,
            detected_panel_count=4,
            overall_score=9,
            panel_assessments=[
                PanelQualityAssessment(panel_number=1, text_quality_score=10, needs_svg_overlay=False),
                PanelQualityAssessment(
                    panel_number=2,
                    text_quality_score=10,
                    needs_svg_overlay=False,
                    suggested_callout={
                        "text": "संत तुकाराम",
                        "style": "badge",
                        "color": "#E68A00",
                        "x_pct": 12.0,
                        "y_pct": 10.0,
                    },
                ),
                PanelQualityAssessment(panel_number=3, text_quality_score=10, needs_svg_overlay=False),
                PanelQualityAssessment(panel_number=4, text_quality_score=10, needs_svg_overlay=False),
            ],
        )

    def _fail_pre_video_overlay(*_a: Any, **_kw: Any) -> OverlayResult:
        captured["pre_video_overlay_calls"] += 1
        raise AssertionError("Pre-video apply_text_overlays must NOT run when svg_overlay_stage='post_video'!")

    def _fake_render_rgba(callouts: Any, *, panel_image_path: str = "", **kwargs: Any) -> OverlayLayerResult:
        captured["event_order"].append("render_rgba")
        captured["color_bibles_seen"]["svg"] = kwargs.get("color_bible")
        captured["post_video_rgba_calls"].append(
            {
                "panel": panel_image_path,
                "text": callouts[0].text,
                "color": callouts[0].color,
                "supersample": kwargs.get("supersample"),
                "safe_top_zone_pct": kwargs.get("safe_top_zone_pct"),
            }
        )
        rgba_png = _write_png(run_dir / "work" / "overlay_p2_rgba.png")
        meta_json = run_dir / "work" / "overlay_p2.meta.json"
        meta_json.write_text("{}", encoding="utf-8")
        return OverlayLayerResult(
            rgba_png_path=rgba_png,
            metadata_path=str(meta_json),
            svg_path=str(run_dir / "work" / "overlay_p2.svg"),
            width=1280,
            height=720,
            callout_count=len(callouts),
            callouts=list(callouts),
            language="marathi",
            supersample=2,
        )

    def _fake_composite_svg(
        video_path: str,
        overlay_rgba_png: str,
        *,
        fade_in_start_sec: float = 0.0,
        fade_in_dur_sec: float = 0.35,
        fps: int = 24,
        **_kw: Any,
    ) -> str:
        captured["event_order"].append("composite_svg")
        captured["post_video_composite_calls"].append(
            {
                "video_path": video_path,
                "overlay_rgba_png": overlay_rgba_png,
                "fade_in_start_sec": fade_in_start_sec,
                "fade_in_dur_sec": fade_in_dur_sec,
                "fps": fps,
            }
        )
        out = Path(video_path).with_name("comp_" + Path(video_path).name)
        out.write_bytes(b"composited_720p")
        return str(out)

    def _fake_single_pass_tts(beats: Any, **kwargs: Any) -> SceneNarrationResult:
        captured["single_pass_calls"] += 1
        assert len(beats) == 4
        assert kwargs.get("language") == "marathi"
        assert kwargs.get("enable_mastering") is True
        scene_wav = run_dir / "work" / "scene_full.wav"
        scene_wav.write_bytes(b"RIFF")
        beat_paths = []
        for idx in range(1, 5):
            beat_wav = run_dir / "work" / f"beat_{idx}.wav"
            beat_wav.write_bytes(b"RIFF")
            beat_paths.append(str(beat_wav))
        return SceneNarrationResult(
            scene_audio_path=str(scene_wav),
            total_duration_sec=44.0,
            beat_timings=[(0.0, 11.0), (11.0, 22.0), (22.0, 33.0), (33.0, 44.0)],
            beat_audio_paths=beat_paths,
            language="marathi",
            mastered=True,
        )

    def _fail_per_beat_tts(**_kw: Any) -> Dict[str, Any]:
        captured["per_beat_tts_calls"] += 1
        raise AssertionError("Per-beat TTS must NOT be called when single-pass scene TTS succeeds!")

    def _fake_motion(*_a: Any, panel_image_path: str = "", subscene_id: str = "", **_kw: Any) -> VideoGenResult:
        captured["event_order"].append(f"omni_{subscene_id}")
        captured["omni_input_panels"].append(panel_image_path)
        run_ctx.record_video_call_success(subscene_id)
        vid = run_dir / "work" / f"omni_{subscene_id}.mp4"
        vid.write_bytes(b"omni")
        return VideoGenResult(
            status="success",
            video_path=str(vid),
            model_id="gemini-omni-1.2-flash",
            duration_seconds=5.0,
            subscene_id=subscene_id,
        )

    def _fake_frame0(video_path: str, **_kw: Any) -> str:
        return _write_png(run_dir / "work" / f"f0_{Path(video_path).stem}.png")

    def _fake_draw(image_path: str, *, frame_rate: int = 24, draw_style: str = "", **_kw: Any) -> Any:
        captured["draw_styles"].append(draw_style)
        captured["draw_fps"].append(frame_rate)
        vid = Path(image_path).with_suffix(".draw.mp4")
        vid.write_bytes(b"draw")
        return SimpleNamespace(video_path=str(vid), duration_sec=6.0, mode="single_pass")

    def _fake_stitch(_draw: str = "", motion_video_path: str = "", **_kw: Any) -> str:
        del _draw
        out = Path(motion_video_path).with_name("st_" + Path(motion_video_path).name)
        out.write_bytes(b"stitched")
        return str(out)

    def _fake_sync(
        visual_video_path: str = "",
        audio_path: str = "",
        narration: str = "",
        *,
        color_bible: Any = None,
        subscene_id: str = "",
        **_kw: Any,
    ) -> AVSyncDecision:
        del visual_video_path
        captured["color_bibles_seen"]["sync"] = color_bible
        out = run_dir / "work" / f"sync_{subscene_id}.mp4"
        out.write_bytes(b"synced")
        return AVSyncDecision(
            action="pass_tpad",
            audio_duration_sec=11.0,
            visual_duration_sec=11.0,
            delta_sec=0.0,
            merged_video_path=str(out),
            final_audio_path=audio_path,
            final_narration=narration,
        )

    def _fake_concat(
        scene_video_paths: List[str],
        output_filename: str,
        output_dir: Any = None,
        **kwargs: Any,
    ) -> str:
        del scene_video_paths
        captured["concat_kwargs"] = dict(kwargs)
        out = Path(output_dir or (run_dir / "work")) / output_filename
        out.write_bytes(b"part_clean")
        return str(out)

    def _fake_foley(video_path: str, draw_windows: Any, output_path: Any = None, volume_db: Any = None) -> str:
        captured["foley_windows"] = list(draw_windows)
        captured["foley_db"] = volume_db
        return str(output_path or video_path)

    monkeypatch.setattr("agents.scene_producer._gen_grid_impl", _fake_grid)
    monkeypatch.setattr("agents.scene_producer._slice_grid_impl", _fake_slice)
    monkeypatch.setattr("agents.scene_producer._eval_grid_impl", _fake_eval)
    monkeypatch.setattr("agents.scene_producer.apply_text_overlays", _fail_pre_video_overlay)
    monkeypatch.setattr("agents.scene_producer.render_callout_overlay_rgba", _fake_render_rgba)
    monkeypatch.setattr("agents.scene_producer.composite_svg_overlay_on_video", _fake_composite_svg)
    monkeypatch.setattr("agents.scene_producer.synthesize_scene_narration_and_align", _fake_single_pass_tts)
    monkeypatch.setattr("agents.scene_producer._synth_tts_impl", _fail_per_beat_tts)
    monkeypatch.setattr("agents.scene_producer.generate_subscene_motion_video", _fake_motion)
    monkeypatch.setattr("agents.scene_producer.extract_video_first_frame", _fake_frame0)
    monkeypatch.setattr(
        "agents.scene_producer.segment_panel",
        lambda **_kw: SimpleNamespace(status="SKIPPED", json_path=None, groups=[]),
    )
    monkeypatch.setattr("agents.scene_producer.animate_panel_drawing", _fake_draw)
    monkeypatch.setattr("agents.scene_producer.stitch_hand_draw_and_motion", _fake_stitch)
    monkeypatch.setattr("agents.scene_producer.sync_subscene_av", _fake_sync)
    monkeypatch.setattr("agents.scene_producer.concatenate_scene_videos_tool_fn", _fake_concat)
    monkeypatch.setattr("agents.scene_producer.mix_marker_foley", _fake_foley)
    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 11.0)
    monkeypatch.setattr("tools.utils.get_audio_duration", lambda _p: 11.0)

    scene_plan = {
        "part_number": 1,
        "scene_id": "part_1",
        "title": "देहूची भक्ती",
        "color_bible": color_bible,
        "subscenes": [
            {"subscene_number": i, "narration": f"मराठी अभंग {i}.", "visual_description": f"English sketch {i}"}
            for i in range(1, 5)
        ],
    }

    with run_context_scope(run_ctx):
        res = produce_scene(scene_plan=scene_plan, target_language="marathi", config=cfg, keep_intermediates=True)

    assert res.status == "completed"
    assert res.single_pass_tts_used is True
    assert captured["single_pass_calls"] == 1
    assert captured["per_beat_tts_calls"] == 0
    assert captured["draw_styles"] == ["ink_stroke"] * 4
    assert captured["draw_fps"] == [24] * 4
    assert captured["concat_kwargs"]["fps"] == 24
    assert captured["concat_kwargs"]["transition"] == "fadewhite"
    assert captured["concat_kwargs"]["transition_sec"] == 0.45
    assert captured["concat_kwargs"]["breath_sec"] == 0.35
    assert captured["color_bibles_seen"]["grid"] == color_bible
    assert captured["color_bibles_seen"]["qa"] == color_bible
    assert captured["color_bibles_seen"]["svg"] == color_bible
    assert captured["color_bibles_seen"]["sync"] == color_bible
    # Priority-1 Post-Video Native 720p SVG Compositing:
    # ZERO pre-video overlays; Omni got clean raw text-free panels; panel 2 composited AFTER Omni & draw!
    assert captured["pre_video_overlay_calls"] == 0
    assert all("rv3_p" in Path(p).name for p in captured["omni_input_panels"])
    assert len(captured["post_video_rgba_calls"]) == 1
    assert captured["post_video_rgba_calls"][0]["text"] == "संत तुकाराम"
    assert captured["post_video_rgba_calls"][0]["color"] == "#E68A00"
    assert captured["post_video_rgba_calls"][0]["supersample"] == 2
    assert captured["post_video_rgba_calls"][0]["safe_top_zone_pct"] == 22.0
    assert len(captured["post_video_composite_calls"]) == 1
    assert captured["post_video_composite_calls"][0]["fade_in_start_sec"] == 5.65
    assert captured["post_video_composite_calls"][0]["fade_in_dur_sec"] == 0.35
    assert captured["post_video_composite_calls"][0]["fps"] == 24
    # Strictly ordered AFTER omni_part_1_sub_2!
    assert (
        captured["event_order"].index("omni_part_1_sub_2")
        < captured["event_order"].index("render_rgba")
        < captured["event_order"].index("composite_svg")
    )
    assert res.subscenes[1].svg_overlay_applied is True
    assert res.subscenes[1].svg_overlay_stage == "post_video"
    # Marker foley applied with 4 additive draw windows accounting for +0.35s calm breath pauses!
    assert res.marker_foley_applied is True
    assert len(captured["foley_windows"]) == 4
    assert captured["foley_windows"][0] == (0.0, 6.0)
    assert captured["foley_windows"][1] == (11.35, 17.35)
    assert captured["foley_windows"][2] == (22.7, 28.7)
    assert captured["foley_windows"][3] == (34.05, 40.05)
    assert captured["foley_db"] == -24.0


def test_scene_producer_rv4_agent_selective_hero_720p_code_animation_and_studio_sfx(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """RV4/RV6 default config eval:
    - scope='agent_selective' + max_omni_ratio=0.12 + guarantee_opening_hook_omni=True guarantees
      Panel 1 (opening hook) gets omni_hero (720p) while Panels 2-4 (incl. exchange-rate chart)
      route to primary SB.* code_animation.
    - Dual-voice per-beat beat_speakers, beat_styles, dual_voice_enabled=True, speaking_rate=0.88
      flow cleanly to synthesize_scene_narration_and_align.
    - audio.enable_sfx_library=True calls mix_studio_sound_design with draw_windows,
      transition_times, callout_times, enable_ambient_bed=False, enable_chapter_swell=False.
    """
    from tools.text_overlay_tool import OverlayLayerResult
    from tools.tts_tool import SceneNarrationResult

    cfg = load_config()
    assert cfg.video_gen.scope == "agent_selective"
    assert cfg.video_gen.hero_resolution == "720p"
    assert cfg.video_gen.max_omni_ratio == 0.12
    assert cfg.video_gen.guarantee_opening_hook_omni is True
    assert cfg.tts.dual_voice_enabled is True
    assert cfg.tts.speaking_rate == 0.88
    assert cfg.audio.enable_sfx_library is True
    assert cfg.bgm.enabled is False
    assert cfg.bgm.procedural_music_enabled is True

    run_dir = tmp_path / "rv4_scene"
    run_ctx = create_run_context(run_id="eval_rv4_scene", output_dir=run_dir, config=cfg)
    run_ctx.ensure_dirs()

    omni_calls: List[Dict[str, Any]] = []
    sync_calls: List[Dict[str, Any]] = []
    sfx_calls: List[Dict[str, Any]] = []
    tts_kwargs_seen: List[Dict[str, Any]] = []

    monkeypatch.setattr(
        "agents.scene_producer._select_refs_impl",
        lambda **_kw: {"selected_paths": [], "count": 0, "details": []},
    )
    monkeypatch.setattr(
        "agents.scene_producer._gen_grid_impl",
        lambda **_kw: _write_png(run_dir / "work" / "rv4_grid.png"),
    )
    monkeypatch.setattr(
        "agents.scene_producer._slice_grid_impl",
        lambda **_kw: [_write_png(run_dir / "work" / f"rv4_p{idx}.png") for idx in range(1, 5)],
    )
    monkeypatch.setattr(
        "agents.scene_producer._eval_grid_impl",
        lambda **_kw: GridQualityReport(
            passed=True,
            expected_panel_count=4,
            detected_panel_count=4,
            overall_score=9,
            panel_assessments=[
                PanelQualityAssessment(panel_number=1, text_quality_score=10, needs_svg_overlay=False),
                PanelQualityAssessment(
                    panel_number=2,
                    text_quality_score=10,
                    needs_svg_overlay=False,
                    suggested_callout={"text": "1 USD = ₹84", "style": "badge", "color": "#E68A00"},
                ),
                PanelQualityAssessment(panel_number=3, text_quality_score=10, needs_svg_overlay=False),
                PanelQualityAssessment(panel_number=4, text_quality_score=10, needs_svg_overlay=False),
            ],
        ),
    )

    def _fake_single_pass_tts(beats: Any, **kwargs: Any) -> SceneNarrationResult:
        del beats
        tts_kwargs_seen.append(dict(kwargs))
        scene_wav = run_dir / "work" / "rv4_scene.wav"
        scene_wav.write_bytes(b"RIFF")
        beat_wavs = []
        for idx in range(1, 5):
            beat_wav = run_dir / "work" / f"rv4_b{idx}.wav"
            beat_wav.write_bytes(b"RIFF")
            beat_wavs.append(str(beat_wav))
        return SceneNarrationResult(
            scene_audio_path=str(scene_wav),
            total_duration_sec=44.0,
            beat_timings=[(0.0, 11.0), (11.0, 22.0), (22.0, 33.0), (33.0, 44.0)],
            beat_audio_paths=beat_wavs,
            language="english",
            mastered=True,
        )

    def _fake_motion(*_a: Any, subscene_id: str = "", resolution: str = "360p", **_kw: Any) -> VideoGenResult:
        omni_calls.append({"subscene_id": subscene_id, "resolution": resolution})
        run_ctx.record_video_call_success(subscene_id)
        vid = run_dir / "work" / f"omni_{subscene_id}.mp4"
        vid.write_bytes(b"omni_720p")
        return VideoGenResult(
            status="success",
            video_path=str(vid),
            model_id="gemini-omni-1.2-flash",
            requested_resolution=resolution,
            output_resolution="720p",
            upscaled_from_360p=(resolution == "360p"),
            duration_seconds=5.0,
            subscene_id=subscene_id,
        )

    def _fake_draw(image_path: str, *, target_duration_sec: float = 5.5, **_kw: Any) -> Any:
        vid = Path(image_path).with_suffix(".draw.mp4")
        vid.write_bytes(b"draw")
        return SimpleNamespace(video_path=str(vid), duration_sec=float(target_duration_sec), mode="sam_segmented")

    def _fake_sync(
        visual_video_path: str = "",
        audio_path: str = "",
        narration: str = "",
        *,
        subscene_id: str = "",
        motion_applied: bool = False,
        is_primary_code_animator: bool = False,
        visual_description: str = "",
        **_kw: Any,
    ) -> AVSyncDecision:
        del visual_video_path
        sync_calls.append(
            {
                "subscene_id": subscene_id,
                "motion_applied": motion_applied,
                "is_primary_code_animator": is_primary_code_animator,
                "visual_description": visual_description,
            }
        )
        out = run_dir / "work" / f"sync_{subscene_id}.mp4"
        out.write_bytes(b"synced")
        return AVSyncDecision(
            action="liveliness_canvas",
            audio_duration_sec=11.0,
            visual_duration_sec=11.0,
            delta_sec=0.0,
            merged_video_path=str(out),
            final_audio_path=audio_path,
            final_narration=narration,
            liveliness_applied=True,
        )

    def _fake_render_rgba(callouts: Any, **_kw: Any) -> OverlayLayerResult:
        rgba = _write_png(run_dir / "work" / "rv4_ov.png")
        meta = run_dir / "work" / "rv4_ov.json"
        meta.write_text("{}", encoding="utf-8")
        return OverlayLayerResult(
            rgba_png_path=rgba,
            metadata_path=str(meta),
            svg_path=str(run_dir / "work" / "rv4_ov.svg"),
            width=1280,
            height=720,
            callout_count=len(callouts),
            callouts=list(callouts),
            language="english",
            supersample=2,
        )

    def _fake_composite(video_path: str, overlay_rgba_png: str = "", **_kw: Any) -> str:
        del overlay_rgba_png
        out = Path(video_path).with_name("comp_" + Path(video_path).name)
        out.write_bytes(b"comp")
        return str(out)

    def _fake_concat(
        scene_video_paths: List[str],
        output_filename: str,
        output_dir: Any = None,
        **_kw: Any,
    ) -> str:
        del scene_video_paths
        out = Path(output_dir or (run_dir / "work")) / output_filename
        out.write_bytes(b"part_clean")
        return str(out)

    def _fake_studio_sfx(video_path: str, **kwargs: Any) -> str:
        sfx_calls.append({"video_path": video_path, **kwargs})
        return str(kwargs.get("output_path") or video_path)

    monkeypatch.setattr("agents.scene_producer.synthesize_scene_narration_and_align", _fake_single_pass_tts)
    monkeypatch.setattr("agents.scene_producer.generate_subscene_motion_video", _fake_motion)
    monkeypatch.setattr(
        "agents.scene_producer.extract_video_first_frame",
        lambda vp, **_kw: _write_png(run_dir / "work" / f"f0_{Path(vp).stem}.png"),
    )
    monkeypatch.setattr(
        "agents.scene_producer.segment_panel",
        lambda **_kw: SimpleNamespace(status="SUCCESS", json_path=str(run_dir / "work" / "s.json"), groups=["a"]),
    )
    def _fake_stitch(_draw: str = "", motion_video_path: str = "", **_kw: Any) -> str:
        del _draw
        out = Path(motion_video_path).with_name("st_" + Path(motion_video_path).name)
        out.write_bytes(b"stitched")
        return str(out)

    monkeypatch.setattr("agents.scene_producer.animate_panel_drawing", _fake_draw)
    monkeypatch.setattr("agents.scene_producer.stitch_hand_draw_and_motion", _fake_stitch)
    monkeypatch.setattr("agents.scene_producer.sync_subscene_av", _fake_sync)
    monkeypatch.setattr("agents.scene_producer.render_callout_overlay_rgba", _fake_render_rgba)
    monkeypatch.setattr("agents.scene_producer.composite_svg_overlay_on_video", _fake_composite)
    monkeypatch.setattr("agents.scene_producer.concatenate_scene_videos_tool_fn", _fake_concat)
    monkeypatch.setattr("agents.scene_producer.mix_studio_sound_design", _fake_studio_sfx)
    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 11.0)
    monkeypatch.setattr("tools.utils.get_audio_duration", lambda _p: 11.0)

    scene_plan = {
        "part_number": 1,
        "scene_id": "part_1",
        "title": "Rupee vs Dollar",
        "subscenes": [
            {
                "subscene_number": 1,
                "speaker": "Host",
                "voice_style": "warm playful cafe storyteller",
                "narration": "Picture grabbing a sunny cafe coffee abroad and blinking at your phone alert.",
                "visual_description": "Epic dramatic bustling cafe & trading floor opening with gesturing friends",
                "is_motion_candidate": True,
            },
            {
                "subscene_number": 2,
                "speaker": "CoHost",
                "voice_style": "curious friend asking ELI5 question",
                "narration": "Look at the exchange rate line chart from 1990 to 2026.",
                "visual_description": "USD vs INR exchange rate line chart with timeline",
                "is_motion_candidate": True,  # Chart MUST stay code_animation!
            },
            {
                "subscene_number": 3,
                "speaker": "Host",
                "voice_style": "calm slow reassuring teacher",
                "narration": "Inflation shifts the balance scale steadily over time.",
                "visual_description": "Clean balance scale infographic comparing purchasing power",
            },
            {
                "subscene_number": 4,
                "speaker": "CoHost",
                "voice_style": "cheerful rhythmic poetic rhyme",
                "narration": "More buyers rush in and the numbers climb tall.",
                "visual_description": "Clean whiteboard takeaway desk and notebook sketch",
            },
        ],
    }

    with run_context_scope(run_ctx):
        res = produce_scene(scene_plan=scene_plan, config=cfg, keep_intermediates=True)

    assert res.status == "completed"
    # RV6 Dual-Voice & per-beat modulation forwarded cleanly to single-pass TTS!
    assert len(tts_kwargs_seen) == 1
    assert tts_kwargs_seen[0]["beat_speakers"] == ["Host", "CoHost", "Host", "CoHost"]
    assert tts_kwargs_seen[0]["dual_voice_enabled"] is True
    assert tts_kwargs_seen[0]["secondary_voice"] == "Puck"
    assert tts_kwargs_seen[0]["speaking_rate"] == 0.88
    assert "playful" in tts_kwargs_seen[0]["beat_styles"][0]

    # RV6 Hook-First: Panel 1 gets guaranteed 1x Omni Hero (720p); Panels 2-4 = code_animation!
    assert omni_calls == [{"subscene_id": "part_1_sub_1", "resolution": "720p"}]
    assert [sub.motion_tier for sub in res.subscenes] == [
        "omni_hero",
        "code_animation",
        "code_animation",
        "code_animation",
    ]
    assert [sub.motion_resolution for sub in res.subscenes] == ["720p", None, None, None]
    assert [sc["is_primary_code_animator"] for sc in sync_calls] == [False, True, True, True]

    # Studio Sound Design SFX bus mixed draw_windows (4), transition_times (3), callout_times (1), NO ambient bed!
    assert res.studio_sfx_applied is True
    assert len(sfx_calls) == 1
    assert len(sfx_calls[0]["draw_windows"]) == 4
    assert len(sfx_calls[0]["transition_times"]) == 3
    assert len(sfx_calls[0]["callout_times"]) == 1
    assert sfx_calls[0]["enable_ambient_bed"] is False
    assert sfx_calls[0]["enable_chapter_swell"] is False
    assert sfx_calls[0]["enable_marker_foley"] is True
    assert sfx_calls[0]["enable_whoosh"] is True
    assert sfx_calls[0]["enable_callout_pop"] is True


def test_scene_producer_rv5_auto_drops_web_refs_on_grid_failure_and_supports_skip_web_refs(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """RV5 resilience (#222):
    1. When Attempt 1 fails to generate a valid grid with external web references,
       Attempt 2 automatically drops external refs (`reference_image_paths=None`),
       succeeds cleanly, and sets `references_dropped_on_retry=True`.
    2. `produce_scene(..., skip_web_refs=True)` skips external web ref search cleanly.
    """
    cfg = load_config(
        overrides={
            "video_gen.enabled": False,
            "tts.single_pass_scene_narration": False,
            "audio.enable_marker_foley": False,
            "audio.enable_sfx_library": False,
        }
    )
    run_dir = tmp_path / "rv5_ref_drop"
    run_ctx = create_run_context(run_id="eval_rv5_ref_drop", output_dir=run_dir, config=cfg)
    run_ctx.ensure_dirs()

    select_refs_calls = {"count": 0}
    gen_ref_counts: List[int] = []

    def _fake_select_refs(**_kw: Any) -> Dict[str, Any]:
        select_refs_calls["count"] += 1
        bad_refs = [_write_png(run_dir / "work" / f"web_ref_{idx}.png") for idx in range(1, 3)]
        return {"selected_paths": bad_refs, "count": len(bad_refs), "details": []}

    def _fake_gen_grid(**kwargs: Any) -> Any:
        refs_in = list(kwargs.get("reference_image_paths") or [])
        gen_ref_counts.append(len(refs_in))
        if refs_in:
            # Simulate Nano Banana 3 rejecting corrupt/unsupported web reference on Attempt 1
            raise ValueError("Unsupported external web reference format")
        return _write_png(run_dir / "work" / "rv5_clean_grid.png")

    def _fake_slice(**_kw: Any) -> List[str]:
        return [_write_png(run_dir / "work" / f"rv5_panel_{idx}.png") for idx in range(1, 5)]

    def _fake_eval(**_kw: Any) -> GridQualityReport:
        return GridQualityReport(passed=True, expected_panel_count=4, detected_panel_count=4, overall_score=9)

    def _fake_tts(text: str, *, subscene_id: str = "", **_kw: Any) -> Dict[str, Any]:
        del text
        wav = run_dir / "work" / f"tts_{subscene_id}.wav"
        wav.write_bytes(b"RIFF")
        return {"audio_path": str(wav), "duration_seconds": 6.0}

    def _fake_draw(image_path: str, **_kw: Any) -> Any:
        vid = Path(image_path).with_suffix(".draw.mp4")
        vid.write_bytes(b"draw")
        return SimpleNamespace(video_path=str(vid), duration_sec=6.0, mode="single_pass")

    def _fake_sync(
        visual_video_path: str = "",
        audio_path: str = "",
        narration: str = "",
        **_kw: Any,
    ) -> AVSyncDecision:
        return AVSyncDecision(
            action="pass_tpad",
            audio_duration_sec=6.0,
            visual_duration_sec=6.0,
            delta_sec=0.0,
            merged_video_path=visual_video_path,
            final_audio_path=audio_path,
            final_narration=narration,
        )

    def _fake_concat(
        scene_video_paths: List[str],
        output_filename: str,
        output_dir: Any = None,
        **_kw: Any,
    ) -> str:
        del scene_video_paths
        out = Path(output_dir or (run_dir / "work")) / output_filename
        out.write_bytes(b"part_clean")
        return str(out)

    monkeypatch.setattr("agents.scene_producer._select_refs_impl", _fake_select_refs)
    monkeypatch.setattr("agents.scene_producer._gen_grid_impl", _fake_gen_grid)
    monkeypatch.setattr("agents.scene_producer._slice_grid_impl", _fake_slice)
    monkeypatch.setattr("agents.scene_producer._eval_grid_impl", _fake_eval)
    monkeypatch.setattr(
        "agents.scene_producer.segment_panel",
        lambda **_kw: SimpleNamespace(status="SKIPPED", json_path=None, groups=[]),
    )
    monkeypatch.setattr("agents.scene_producer._synth_tts_impl", _fake_tts)
    monkeypatch.setattr("agents.scene_producer.animate_panel_drawing", _fake_draw)
    monkeypatch.setattr("agents.scene_producer.sync_subscene_av", _fake_sync)
    monkeypatch.setattr("agents.scene_producer.concatenate_scene_videos_tool_fn", _fake_concat)
    monkeypatch.setattr("tools.utils.get_video_duration", lambda _p: 24.0)
    monkeypatch.setattr("tools.utils.get_audio_duration", lambda _p: 6.0)

    scene_plan = {
        "part_number": 2,
        "scene_id": "part_2",
        "title": "Bretton Woods",
        "search_queries": ["Bretton Woods 1944"],
        "subscenes": [
            {"subscene_number": i, "narration": f"Beat {i}.", "visual_description": f"Sketch {i}"}
            for i in range(1, 5)
        ],
    }

    # Case 1: Ref-backed Attempt 1 fails -> Attempt 2 drops refs automatically & succeeds!
    with run_context_scope(run_ctx):
        res_retry = produce_scene(scene_plan=scene_plan, config=cfg, keep_intermediates=True)

    assert res_retry.status == "completed"
    assert res_retry.grid_attempts == 2
    assert res_retry.references_dropped_on_retry is True
    assert res_retry.references_used == []
    assert gen_ref_counts == [2, 0]
    assert select_refs_calls["count"] == 1

    # Case 2: skip_web_refs=True skips web ref selection completely and passes 0 refs on Attempt 1!
    gen_ref_counts.clear()
    with run_context_scope(run_ctx):
        res_skip = produce_scene(
            scene_plan=scene_plan,
            skip_web_refs=True,
            config=cfg,
            keep_intermediates=True,
        )

    assert res_skip.status == "completed"
    assert res_skip.grid_attempts == 1
    assert res_skip.references_dropped_on_retry is False
    assert res_skip.references_used == []
    assert gen_ref_counts == [0]
    assert select_refs_calls["count"] == 1  # Still 1; not called again when skip_web_refs=True!
