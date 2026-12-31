"""Behavioral & trajectory evals for ``MotionDirectorAgent`` (RV6 Hook-First Ultra-Lean, $0.00 offline).

Verifies:
1. Model & thinking tiering: ``gemini-4-helium`` with ``thinking_level="medium"``.
2. Data / visual clarity rule: charts, graphs, exchange-rate curves, diagrams, maps,
   timelines, and balance scales ALWAYS route strictly to ``code_animation`` (never
   360p diffusion!), even when marked ``is_motion_candidate=True``.
3. RV6 ``agent_selective`` Hook-First Ultra-Lean defaults:
   - ``max_omni_ratio == 0.12``, ``max_hero_clips_per_video == 2``,
     ``max_action_clips_per_video == 2``, ``guarantee_opening_hook_omni == True``.
   - HARD OPENING-HOOK GUARANTEE: Scene 1's opening action hook (preferring
     ``part_1_sub_1`` if non-diagram, else Scene 1's highest-kinetic non-diagram panel)
     ALWAYS receives the #1 ``omni_hero`` (``720p``) slot — even on 1-scene 4-panel videos!
   - On 40-panel 10-chapter documentaries: strictly ``<= 12%`` Omni (``<= 2`` Hero +
     ``<= 2`` Action) and ``>= 88%`` Neon ``code_animation``.
   - ``annotate_scenes_with_motion_plan`` populates ``motion_tier``/``motion_resolution``
     without mutating original scene dicts.
4. Budget-aware downshifting: low remaining budget cleanly downshifts ``720p`` Hero ->
   ``360p`` Action -> ``code_animation`` with ``budget_downshifted=True``.
5. Legacy scopes (``all_panels``, ``climax``, ``last_panel``, ``random_50``, ``none``),
   ``video_gen.enabled=False``, and standalone ``select_scene_motion_decisions``.
6. Real ADK ``MotionDirectorAgent`` trajectory eval through ``Runner`` + ``CostTrackingPlugin``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List

from agents.motion_director import (
    annotate_scenes_with_motion_plan,
    create_motion_director_agent,
    plan_video_motion_tiers,
    select_scene_motion_decisions,
)
from core.config import load_config
from core.run_context import create_run_context, run_context_scope
from tests.evals.eval_harness import ScriptedLlmStep, ScriptedMockLlm, run_adk_agent_eval


def _build_documentary_scenes() -> List[Dict[str, Any]]:
    """Build a realistic 3-scene x 4-panel (12 subscenes) documentary plan."""
    return [
        {
            "part_number": 1,
            "scene_id": "part_1",
            "title": "The Currency Mystery",
            "subscenes": [
                {
                    "subscene_number": 1,
                    "narration": "Why did the Rupee shift against the Dollar over decades?",
                    "visual_description": "Dramatic sunrise over bustling Mumbai financial skyline",
                    "is_motion_candidate": True,
                },
                {
                    "subscene_number": 2,
                    "narration": "Look at the historical exchange rate line graph from 1947 to 2026.",
                    "visual_description": "USD to INR exchange rate line chart with labeled axes and timeline",
                    "is_motion_candidate": True,  # MUST still route to code_animation!
                },
                {
                    "subscene_number": 3,
                    "narration": "A simple balance scale explains purchasing power parity.",
                    "visual_description": "Clean infographic balance scale comparing goods and percentage ratio",
                },
                {
                    "subscene_number": 4,
                    "narration": "Cargo ships sail across oceans carrying global trade.",
                    "visual_description": "Cargo ships sailing through ocean waves at a busy harbor",
                },
            ],
        },
        {
            "part_number": 2,
            "scene_id": "part_2",
            "title": "Trade & Inflation Mechanics",
            "subscenes": [
                {
                    "subscene_number": 1,
                    "narration": "Supply and demand curves determine daily currency prices.",
                    "visual_description": "Supply and demand diagram with arrow flow and bar chart",
                },
                {
                    "subscene_number": 2,
                    "narration": "World trade route map links exporters and importers.",
                    "visual_description": "World map showing global trade routes and GDP statistics",
                    "is_motion_candidate": True,  # Map/diagram MUST still route to code_animation!
                },
                {
                    "subscene_number": 3,
                    "narration": "Workers walk through a lively spice market at dawn.",
                    "visual_description": "Merchants walking and pouring grain in a bustling market",
                },
                {
                    "subscene_number": 4,
                    "narration": "A sudden oil shock hits like a financial storm.",
                    "visual_description": "Epic climax lightning storm crashing over oil rigs and ocean waves",
                    "is_motion_candidate": True,
                },
            ],
        },
        {
            "part_number": 3,
            "scene_id": "part_3",
            "title": "Modern Resilience",
            "subscenes": [
                {
                    "subscene_number": 1,
                    "narration": "Central bank reserves step 1 through step 3 breakdown.",
                    "visual_description": "Three-step flowchart diagram showing central bank reserves formula",
                },
                {
                    "subscene_number": 2,
                    "narration": "Engineers sketch digital payment networks on paper.",
                    "visual_description": "Clean whiteboard sketch of a quiet desk and notebook",
                },
                {
                    "subscene_number": 3,
                    "narration": "Freight trains and steam rise across industrial valleys.",
                    "visual_description": "Steam train traveling along winding mountain river flowing",
                },
                {
                    "subscene_number": 4,
                    "narration": "A triumphant finale as satellites launch into the cosmic horizon.",
                    "visual_description": "Radiant finale rocket launch soaring into starry galaxy",
                    "is_motion_candidate": True,
                },
            ],
        },
    ]


def test_motion_director_agent_model_and_medium_thinking_config() -> None:
    """MotionDirectorAgent must run on gemini-4-helium with thinking_level='medium'."""
    cfg = load_config()
    agent = create_motion_director_agent(config=cfg)
    assert agent.model == "gemini-4-helium"
    thinking_cfg = getattr(agent.generate_content_config, "thinking_config", None)
    assert thinking_cfg is not None
    assert "medium" in str(getattr(thinking_cfg, "thinking_level", "")).lower()


def test_motion_director_routes_charts_diagrams_maps_strictly_to_code_animation() -> None:
    """Charts, exchange-rate graphs, maps, formulas, and timelines NEVER route to Omni."""
    cfg = load_config()
    chart_scene = [
        {
            "part_number": 1,
            "scene_id": "part_1",
            "title": "Pure Data Chapter",
            "subscenes": [
                {
                    "subscene_number": 1,
                    "narration": "GDP growth bar chart across four quarters.",
                    "visual_description": "Bar chart comparing quarterly GDP statistics",
                    "is_motion_candidate": True,
                },
                {
                    "subscene_number": 2,
                    "narration": "World map tracing maritime trade routes.",
                    "visual_description": "World map with route arrows",
                    "is_motion_candidate": True,
                },
                {
                    "subscene_number": 3,
                    "narration": "Inflation interest rate formula breakdown.",
                    "visual_description": "Equation and flowchart diagram of interest rate curve",
                    "is_motion_candidate": True,
                },
                {
                    "subscene_number": 4,
                    "narration": "Historical timeline ledger from 1950 to 2025.",
                    "visual_description": "Timeline comparison table and balance scale",
                    "is_motion_candidate": True,
                },
            ],
        }
    ]
    plan = plan_video_motion_tiers(chart_scene, config=cfg)
    assert plan.total_subscenes == 4
    assert plan.hero_count == 0
    assert plan.action_count == 0
    assert plan.code_count == 4
    assert plan.omni_ratio == 0.0
    assert plan.estimated_video_cost_usd == 0.0
    assert all(dec.tier == "code_animation" for dec in plan.decisions)
    assert all(dec.resolution is None for dec in plan.decisions)
    assert all(dec.is_data_or_diagram is True for dec in plan.decisions)


def test_motion_director_enforces_rv4_caps_ratio_hero_720p_action_360p_and_code() -> None:
    """RV6 default agent_selective caps Omni ratio <= 12%, guarantees Scene 1 Opening Hook Hero 720p."""
    cfg = load_config()
    assert cfg.video_gen.scope == "agent_selective"
    assert cfg.video_gen.hero_resolution == "720p"
    assert cfg.video_gen.action_resolution == "360p"
    assert cfg.video_gen.max_omni_ratio == 0.12
    assert cfg.video_gen.max_hero_clips_per_video == 2
    assert cfg.video_gen.max_action_clips_per_video == 2
    assert cfg.video_gen.guarantee_opening_hook_omni is True

    scenes = _build_documentary_scenes()
    plan = plan_video_motion_tiers(scenes, config=cfg)

    assert plan.scope == "agent_selective"
    assert plan.total_subscenes == 12
    # 12 * 0.12 = 1 Omni clip -> Scene 1 Panel 1 opening hook guaranteed omni_hero (720p)!
    assert (plan.hero_count + plan.action_count) == 1
    assert plan.omni_ratio <= 0.12
    assert plan.hero_count == 1
    assert plan.code_count == 11

    by_id = plan.by_subscene_id()
    # Charts/maps/diagrams stayed strictly code_animation even when marked is_motion_candidate=True!
    for data_id in ("part_1_sub_2", "part_1_sub_3", "part_2_sub_1", "part_2_sub_2", "part_3_sub_1"):
        assert by_id[data_id].tier == "code_animation"
        assert by_id[data_id].resolution is None
        assert by_id[data_id].is_data_or_diagram is True

    # HARD OPENING-HOOK GUARANTEE: Scene 1 Panel 1 ALWAYS gets slot #1 omni_hero (720p)!
    assert by_id["part_1_sub_1"].tier == "omni_hero"
    assert by_id["part_1_sub_1"].resolution == "720p"
    assert "Opening Hook" in by_id["part_1_sub_1"].reason

    for dec in plan.decisions:
        if dec.tier == "omni_hero":
            assert dec.resolution == "720p"
            assert dec.estimated_cost_usd > 0.0
        elif dec.tier == "omni_action":
            assert dec.resolution == "360p"
            assert dec.estimated_cost_usd > 0.0
        else:
            assert dec.resolution is None
            assert dec.estimated_cost_usd == 0.0

    # Verify annotate_scenes_with_motion_plan copies cleanly without mutating originals
    annotated = annotate_scenes_with_motion_plan(scenes, plan)
    assert "motion_tier" not in scenes[0]["subscenes"][0]
    assert annotated[0]["subscenes"][0]["motion_tier"] == "omni_hero"
    assert annotated[0]["subscenes"][0]["motion_resolution"] == "720p"
    assert annotated[0]["subscenes"][1]["motion_tier"] == "code_animation"
    assert annotated[0]["subscenes"][1]["motion_resolution"] is None


def test_motion_director_rv6_hook_first_guarantee_and_ultra_lean_12pct_cap() -> None:
    """RV6 Hook-First Ultra-Lean guarantees:
    1. 10-chapter / 40-panel documentary: Part 1 Sub 1 gets #1 omni_hero (720p),
       total Omni <= 4 (<= 2 Hero + <= 2 Action), omni_ratio <= 0.12, >= 88% code_animation!
    2. Short 1-scene 4-panel video (where int(4 * 0.12) == 0): STILL guarantees 1x omni_hero (720p)
       on Scene 1's opening hook (falling back to Scene 1's highest-kinetic non-diagram panel if
       panel 1.1 is a chart/diagram)!
    """
    cfg = load_config()
    ten_chapters = []
    for ch_idx in range(1, 11):
        ten_chapters.append(
            {
                "part_number": ch_idx,
                "scene_id": f"part_{ch_idx}",
                "title": f"Chapter {ch_idx}",
                "subscenes": [
                    {
                        "subscene_number": 1,
                        "narration": f"Chapter {ch_idx} vibrant street opening.",
                        "visual_description": (
                            "Bustling sunlit cafe terrace with gesturing friends and swirling steam"
                            if ch_idx == 1
                            else f"Merchants walking through bustling market {ch_idx}"
                        ),
                        "is_motion_candidate": ch_idx in (1, 5),
                    },
                    {
                        "subscene_number": 2,
                        "narration": f"Chapter {ch_idx} chart.",
                        "visual_description": f"Bar chart and flow diagram for chapter {ch_idx}",
                    },
                    {
                        "subscene_number": 3,
                        "narration": f"Chapter {ch_idx} explainer.",
                        "visual_description": f"Clean whiteboard sketch for chapter {ch_idx}",
                    },
                    {
                        "subscene_number": 4,
                        "narration": f"Chapter {ch_idx} climax.",
                        "visual_description": (
                            f"Epic dramatic lightning storm over sailing ships in chapter {ch_idx}"
                            if ch_idx in (4, 8, 10)
                            else f"Quiet whiteboard summary {ch_idx}"
                        ),
                        "is_motion_candidate": ch_idx in (4, 8, 10),
                    },
                ],
            }
        )

    plan_40 = plan_video_motion_tiers(ten_chapters, config=cfg)
    by_id_40 = plan_40.by_subscene_id()
    assert plan_40.total_subscenes == 40
    assert by_id_40["part_1_sub_1"].tier == "omni_hero"
    assert by_id_40["part_1_sub_1"].resolution == "720p"
    assert plan_40.hero_count <= 2
    assert plan_40.action_count <= 2
    assert (plan_40.hero_count + plan_40.action_count) <= 4
    assert plan_40.omni_ratio <= 0.12
    assert plan_40.code_count >= 36  # >= 90% Neon code_animation!

    # Short 1-scene video where Panel 1.1 is a chart -> Scene 1 highest-kinetic non-diagram gets Hero!
    short_scene_chart_first = [
        {
            "part_number": 1,
            "scene_id": "part_1",
            "title": "Short Explainer",
            "subscenes": [
                {
                    "subscene_number": 1,
                    "narration": "Quick bar chart overview.",
                    "visual_description": "Bar chart showing prices",
                },
                {
                    "subscene_number": 2,
                    "narration": "Dramatic rocket launch into orbit.",
                    "visual_description": "Epic rocket launch soaring through storm clouds",
                    "is_motion_candidate": True,
                },
                {
                    "subscene_number": 3,
                    "narration": "Clean notebook diagram.",
                    "visual_description": "Flow diagram of steps",
                },
                {
                    "subscene_number": 4,
                    "narration": "Simple whiteboard takeaway.",
                    "visual_description": "Quiet whiteboard desk sketch",
                },
            ],
        }
    ]
    plan_short = plan_video_motion_tiers(short_scene_chart_first, config=cfg)
    by_id_short = plan_short.by_subscene_id()
    assert plan_short.hero_count == 1
    assert by_id_short["part_1_sub_1"].tier == "code_animation"
    assert by_id_short["part_1_sub_2"].tier == "omni_hero"
    assert by_id_short["part_1_sub_2"].resolution == "720p"


def test_motion_director_budget_downshift_from_hero_720p_to_action_360p_and_code() -> None:
    """Tight remaining budget must downshift 720p Hero -> 360p Action -> code_animation."""
    cfg = load_config()
    scenes = _build_documentary_scenes()

    # $0.20 cannot afford a 5s 720p Hero (~$0.375), so it downshifts cleanly to 1x 360p Action (~$0.125)!
    tight_plan = plan_video_motion_tiers(scenes, config=cfg, budget_remaining_usd=0.20)
    assert tight_plan.budget_downshifted is True
    assert tight_plan.hero_count == 0
    assert tight_plan.action_count == 1
    assert tight_plan.code_count == 11
    assert tight_plan.estimated_video_cost_usd <= 0.20

    # $0.00 remaining budget forces 100% zero-cost code_animation!
    zero_plan = plan_video_motion_tiers(scenes, config=cfg, budget_remaining_usd=0.0)
    assert zero_plan.budget_downshifted is True
    assert zero_plan.hero_count == 0
    assert zero_plan.action_count == 0
    assert zero_plan.code_count == 12
    assert zero_plan.estimated_video_cost_usd == 0.0


def test_motion_director_handles_legacy_scopes_and_disabled_video_gen() -> None:
    """Verify legacy scopes (all_panels, climax, last_panel, random_50), disabled flag, & single-scene helper."""
    scenes = _build_documentary_scenes()[:1]  # 1 scene x 4 panels

    # Disabled video_gen -> 100% code_animation
    cfg_off = load_config(overrides={"video_gen.enabled": False})
    plan_off = plan_video_motion_tiers(scenes, config=cfg_off)
    assert plan_off.code_count == 4 and plan_off.omni_ratio == 0.0

    # all_panels -> all 4 get omni_action (360p)
    cfg_all = load_config(overrides={"video_gen.scope": "all_panels"})
    plan_all = plan_video_motion_tiers(scenes, config=cfg_all)
    assert plan_all.action_count == 4 and plan_all.omni_ratio == 1.0

    # last_panel -> only panel 4 gets omni_action
    cfg_last = load_config(overrides={"video_gen.scope": "last_panel"})
    plan_last = plan_video_motion_tiers(scenes, config=cfg_last)
    assert plan_last.action_count == 1
    assert plan_last.by_subscene_id()["part_1_sub_4"].tier == "omni_action"

    # random_50 -> alternating panels + candidates
    cfg_50 = load_config(overrides={"video_gen.scope": "random_50"})
    plan_50 = plan_video_motion_tiers(scenes, config=cfg_50)
    assert plan_50.action_count >= 2

    # Standalone single-scene helper respects agent_selective (1/4 = 25%)
    standalone = select_scene_motion_decisions(scenes[0], config=load_config())
    assert len(standalone) == 4
    assert standalone["part_1_sub_2"].tier == "code_animation"
    assert sum(1 for d in standalone.values() if d.tier != "code_animation") <= 1


def test_motion_director_phase1_trading_floor_hero_not_blocked_by_background_bars() -> None:
    """RV4 Phase-1 regression (#200 Defect #1):
    Exact Phase-1 Panel 1 trading floor + central bank marble facade with human traders
    reacting (mentioning 'bars'/'spike curves' on background screens & 'currency'/'interest
    rates' in narration) MUST route to omni_hero (720p), while Panels 2-4 (capital-flow
    schematic, supply-and-demand diagram, split-panel comparison) route to code_animation!
    """
    cfg = load_config()
    phase1_scene = [
        {
            "part_number": 1,
            "scene_id": "part_1",
            "title": "From Rate Hike to Exchange Rate",
            "subscenes": [
                {
                    "subscene_number": 1,
                    "narration": (
                        "Every single day, $9.6 trillion races across global currency markets. "
                        "So when a central bank hikes interest rates, traders don't hesitate. "
                        "Floors erupt in seconds, sending that nation's currency surging."
                    ),
                    "visual_description": (
                        "Full-bleed 16:9 hand-drawn whiteboard illustration on a pure #FFFFFF canvas. "
                        "A dramatic wide landscape merges a grand neoclassical central bank marble facade "
                        "with tall fluted columns on the left directly into a bustling global currency "
                        "trading floor on the right. Expressive human traders lean forward at curved "
                        "multi-monitor desks, raising hands and turning in startled reaction as vivid "
                        "Sovereign Cobalt upward spike curves and Treasury Gold vertical bar bursts "
                        "and glowing chart screens surge dynamically across monitors. Completely "
                        "text-free artwork with zero letters, numbers, ticker lines, or currency symbols."
                    ),
                    "is_motion_candidate": True,
                    "motion_prompt": (
                        "Slow cinematic push-in across the central bank marble columns and bustling "
                        "currency trading floor as expressive traders gesture excitedly and bars surge."
                    ),
                },
                {
                    "subscene_number": 2,
                    "narration": (
                        "Higher rates mean bonds pay better returns, so global investors rush cash in."
                    ),
                    "visual_description": (
                        "Full-bleed 16:9 clean schematic whiteboard illustration on a pure #FFFFFF canvas. "
                        "A stylized dial gauge beside rising stepped bar columns sends sweeping directional "
                        "flow streams carrying coins across a curved globe grid toward a yield tower."
                    ),
                    "is_motion_candidate": False,
                },
                {
                    "subscene_number": 3,
                    "narration": (
                        "When currency demand surges past supply, that currency's value shoots up."
                    ),
                    "visual_description": (
                        "Full-bleed 16:9 whiteboard diagram showing intersecting supply-and-demand "
                        "market curves on minimalist axes beside a hand-drawn balance scale tipping up."
                    ),
                    "is_motion_candidate": False,
                },
                {
                    "subscene_number": 4,
                    "narration": (
                        "Local borrowers feel steeper loans while exporters face pricier goods abroad."
                    ),
                    "visual_description": (
                        "Full-bleed 16:9 split-panel whiteboard comparison divided cleanly down the "
                        "center: borrowers beside a house on the left, cargo ship pushing against an "
                        "opposing current arrow on the right."
                    ),
                    "is_motion_candidate": False,
                },
            ],
        }
    ]

    plan = plan_video_motion_tiers(phase1_scene, config=cfg)
    by_id = plan.by_subscene_id()

    # Exact Phase-1 target split: 1x omni_hero (720p) on Panel 1 + 3x code_animation on Panels 2-4!
    assert plan.hero_count == 1
    assert plan.action_count == 0
    assert plan.code_count == 3
    assert plan.omni_ratio == 0.25

    assert by_id["part_1_sub_1"].tier == "omni_hero"
    assert by_id["part_1_sub_1"].resolution == "720p"
    assert by_id["part_1_sub_1"].is_data_or_diagram is False

    for panel_id in ("part_1_sub_2", "part_1_sub_3", "part_1_sub_4"):
        assert by_id[panel_id].tier == "code_animation"
        assert by_id[panel_id].resolution is None
        assert by_id[panel_id].is_data_or_diagram is True


def test_motion_director_adk_agent_trajectory_and_state_annotation(tmp_path: Path) -> None:
    """Run real ADK MotionDirectorAgent through Runner + CostTrackingPlugin."""
    cfg = load_config()
    run_ctx = create_run_context(run_id="eval_motion_dir", output_dir=tmp_path / "md_run", config=cfg)
    run_ctx.ensure_dirs()

    mock_llm = ScriptedMockLlm(
        model="gemini-4-helium",
        steps=[
            ScriptedLlmStep(
                tool_name="plan_motion_tiers_tool",
                tool_args={},
                thoughts_tokens=150,
            ),
            ScriptedLlmStep(
                text="Allocated selective Omni Hero (720p) clips and routed charts/diagrams to SB.* code_animation."
            ),
        ],
    )
    agent = create_motion_director_agent(config=cfg, model=mock_llm)

    with run_context_scope(run_ctx):
        res = asyncio.run(
            run_adk_agent_eval(
                agent=agent,
                prompt="Plan optimal RV4 selective motion tiers across all scenes.",
                initial_state={"storyboard_script": _build_documentary_scenes()},
                run_context=run_ctx,
                rubric_fn=lambda traj, state, _txt: [
                    (
                        "plan_tool_called",
                        traj.count("plan_motion_tiers_tool") == 1,
                        str(traj.tool_names),
                    ),
                    (
                        "motion_plan_in_state",
                        isinstance(state.get("motion_directive_plan"), dict)
                        and state["motion_directive_plan"]["omni_ratio"] <= 0.25,
                        str(state.get("motion_directive_plan")),
                    ),
                    (
                        "scenes_annotated",
                        state["storyboard_script"][0]["subscenes"][1].get("motion_tier")
                        == "code_animation",
                        str(state["storyboard_script"][0]["subscenes"][1]),
                    ),
                ],
            )
        )
    assert res.passed_all, res.rubric_results
    assert res.total_cost_usd > 0.0
    cost_report = run_ctx.ledger.build_cost_report()
    assert "MotionDirectorAgent" in cost_report.by_agent
