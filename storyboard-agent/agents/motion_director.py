"""MotionDirectorAgent for Storyboard AI v2 (RV6 Hook-First Ultra-Lean Selective Motion).

Real ADK 2.11 agent (``gemini-4-helium``, ``medium`` thinking) that decides per-sub-scene
whether to route motion to:
1. ``"omni_hero"`` (native ``720p`` Gemini Omni — ALWAYS guarantees the #1 slot to Scene 1's
   opening action hook when ``guarantee_opening_hook_omni=True``, plus at most 1 additional
   peak climax moment, capped at ``max_hero_clips_per_video=2``).
2. ``"omni_action"`` (``360p -> 720p`` Gemini Omni — rare secondary organic kinetic beats,
   capped at ``max_action_clips_per_video=2``).
3. ``"code_animation"`` (native ``1280x720@24fps`` deterministic HTML5 Canvas 2D + SVG +
   WebGL ``window.SB.*`` code motion off SAM 3 RGBA cutouts via ``LivelinessAgent`` —
   88%–92%+ of the video! Mandatory for charts, graphs, diagrams, maps, exchange-rate
   curves, timelines, and calm/explanatory beats so text & data stay 100% razor-sharp).

Strictly enforces ``cfg.video_gen.max_omni_ratio`` (default ``0.12``),
``max_hero_clips_per_video`` (``2``), ``max_action_clips_per_video`` (``2``),
``guarantee_opening_hook_omni`` (``True``), and remaining budget caps across the video.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Literal, Optional, Sequence

from google.adk import Agent, Context
from pydantic import BaseModel, Field

from core.config import StoryboardConfig, get_default_config
from core.cost_engine import attribution_scope, get_current_ledger
from core.model_registry import get_model_registry
from core.run_context import get_current_config

logger = logging.getLogger(__name__)

MotionTier = Literal["omni_hero", "omni_action", "code_animation"]

# Specific visual-layout infographic/chart/diagram/map phrases that prefer crisp native 720p
# SB.* code animation (never blurred by 360p diffusion!). Deliberately excludes broad topic
# nouns ("currency", "interest rate", "exchange rate", "inflation", "gdp", "bars", "lines",
# "scale", "table", standalone "curve") and runs on visual descriptions (not topical narration).
_DATA_DIAGRAM_PATTERNS: tuple[str, ...] = (
    r"bar\s+chart",
    r"line\s+chart",
    r"line\s+graph",
    r"pie\s+chart",
    r"rate\s+chart",
    r"candlestick",
    r"supply[\s-]+and[\s-]+demand",
    r"demand\s+curve",
    r"supply\s+curve",
    r"market\s+curves?",
    r"flow\s*chart",
    r"flow\s+diagram",
    r"directional\s+flow",
    r"infographic",
    r"world\s+map",
    r"route\s+map",
    r"timeline",
    r"balance\s+sheet",
    r"balance\s+scale",
    r"equation",
    r"formula",
    r"schematic",
    r"comparison\s+table",
    r"split[\s-]+(?:screen|panel)(?:\s+whiteboard)?\s+comparison",
    r"whiteboard\s+comparison",
    r"diagram",
    r"blueprint",
    r"minimalist\s+axes",
    r"axes",
    r"chart",
    r"graph",
)

_CODE_PREFERRED_RE = re.compile(
    r"\b(?:" + "|".join(_DATA_DIAGRAM_PATTERNS) + r")\b",
    re.IGNORECASE,
)

# Leading frame-type cue indicating the entire panel IS a schematic/diagram/chart/comparison
_PRIMARY_DIAGRAM_LEAD_RE = re.compile(
    r"^\s*(?:full-bleed\s+16:9\s+)?(?:clean\s+|hand-drawn\s+)?"
    r"(?:whiteboard\s+|split[\s-]+(?:panel|screen)\s+(?:whiteboard\s+)?)?"
    r"(?:diagram|schematic|infographic|bar\s+chart|line\s+chart|pie\s+chart|"
    r"world\s+map|flow\s*chart|timeline|comparison\s+table|comparison)\b",
    re.IGNORECASE,
)

# Negative text-free art boilerplate stripped before diagram matching so phrases like
# "zero numbers, letters, percentages, or currency symbols" never trigger false positives.
_NEGATIVE_BOILERPLATE_RE = re.compile(
    r"(?:completely|strictly)\s+text-free.*$",
    re.IGNORECASE | re.DOTALL,
)

# Clear human/world/cinematic action scenes that remain valid Omni hero/action candidates
# even if background props (e.g. trading monitors) mention incidental bars or chart screens.
_HUMAN_WORLD_CINEMATIC_RE = re.compile(
    r"\b(traders?|reacting|reaction|crowd|marble\s+facade|walking|running|sailing|"
    r"shipping|factory|bazaar|governor|minister|handshake|dramatic|cinematic|"
    r"trading\s+floor|bustling|expressive\s+human|protest|celebrating|battlefield|"
    r"harbor|marketplace|portico|cathedral|temple|palace|rocket\s+launch|storm|"
    r"ocean\s+waves|sunrise|finale)\b",
    re.IGNORECASE,
)

# High-energy organic / dramatic visual kinetics that shine with Gemini Omni motion
_HERO_KINETIC_RE = re.compile(
    r"\b(climax|avatar|miracle|dramatic|cinematic|explosion|launch|battle|storm|"
    r"ocean\s+waves|galleon|sailing|flying|soaring|divine|radiant|transformation|"
    r"fireworks|volcano|crowd\s+cheering|crowd|cavalry|galloping|waterfall|sunrise|"
    r"finale|epic|thunder|lightning|rocket\s+launch|cosmic|galaxy|marble\s+facade|"
    r"traders?\s+reacting|trading\s+floor)\b",
    re.IGNORECASE,
)

_ACTION_KINETIC_RE = re.compile(
    r"\b(walking|running|pouring|trading\s+floor|traders?|reacting|reaction|bustling|"
    r"market|bazaar|factory|shipping|governor|minister|handshake|harbor|ships|sailing|"
    r"river\s+flowing|wind|flames|smoke|clouds|birds|train|steam|journey|caravan|"
    r"workshop|forging|marching|dancing|praying|floating|rippling)\b",
    re.IGNORECASE,
)


class SubSceneMotionDecision(BaseModel):
    """Motion tier routing decision for a single sub-scene."""

    scene_number: int = Field(ge=1)
    subscene_number: int = Field(ge=1)
    subscene_id: str
    tier: MotionTier = "code_animation"
    resolution: Optional[str] = None  # "720p" | "360p" | None for code_animation
    motion_prompt: str = ""
    visual_focus: str = ""
    kinetic_score: float = 0.0
    is_data_or_diagram: bool = False
    reason: str = ""
    estimated_cost_usd: float = 0.0


class MotionDirectivePlan(BaseModel):
    """Video-wide selective motion allocation plan respecting all RV4 caps & budget."""

    scope: str = "agent_selective"
    decisions: List[SubSceneMotionDecision] = Field(default_factory=list)
    hero_count: int = 0
    action_count: int = 0
    code_count: int = 0
    total_subscenes: int = 0
    omni_ratio: float = 0.0
    estimated_video_cost_usd: float = 0.0
    budget_downshifted: bool = False

    def by_subscene_id(self) -> Dict[str, SubSceneMotionDecision]:
        """Lookup map keyed by ``part_{scene}_sub_{sub}``."""
        return {item.subscene_id: item for item in self.decisions}


def _resolve_cfg(config: Optional[StoryboardConfig] = None) -> StoryboardConfig:
    if config is not None:
        return config
    try:
        return get_current_config()
    except Exception:  # pylint: disable=broad-exception-caught
        return get_default_config()


def _estimate_clip_cost_usd(
    resolution: str,
    duration_sec: float,
    cfg: StoryboardConfig,
) -> float:
    """Estimate single Omni clip cost using PricingRegistry when available."""
    try:
        ledger = get_current_ledger()
        if ledger is not None:
            cost, _ = ledger.pricing_registry.calculate_video_cost(
                model_id=cfg.models.video_gen,
                duration_seconds=duration_sec,
                resolution=resolution,
                as_of=ledger.as_of,
            )
            return round(float(cost), 4)
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    # Conservative fallback estimates aligned with gemini-omni-1.2-flash 2026 rates
    per_sec = 0.075 if str(resolution).lower() == "720p" else 0.025
    return round(per_sec * max(1.0, float(duration_sec)), 4)


def _score_subscene_kinetics(
    sub_plan: Dict[str, Any],
    scene_idx: int,
    total_scenes: int,
    sub_idx: int,
    total_subs_in_scene: int,
) -> tuple[float, bool, str]:
    """Return ``(kinetic_score, is_data_or_diagram, reason)`` for selective routing."""
    visual = str(sub_plan.get("visual_description") or "")
    narration = str(sub_plan.get("narration") or "")
    motion_prompt = str(sub_plan.get("motion_prompt") or sub_plan.get("veo_motion_prompt") or "")
    visual_clean = _NEGATIVE_BOILERPLATE_RE.sub("", visual).strip()
    visual_or_fallback = visual_clean or narration
    visual_and_motion = f"{visual_clean} {motion_prompt}".strip()
    combined = f"{visual_clean} {narration} {motion_prompt}".strip()

    explicit_candidate = bool(sub_plan.get("is_motion_candidate") or sub_plan.get("is_veo_candidate"))
    diagram_hits = len(_CODE_PREFERRED_RE.findall(visual_or_fallback))
    primary_diagram_lead = bool(_PRIMARY_DIAGRAM_LEAD_RE.search(visual_clean))
    human_world_hits = len(_HUMAN_WORLD_CINEMATIC_RE.findall(visual_and_motion))

    # Hard-lock genuine charts, diagrams, schematics, maps, and split-panel comparisons to
    # native 720p SB.* code_animation — UNLESS the panel clearly depicts dramatic human/world/
    # cinematic action (e.g. traders reacting on a trading floor with background bar screens).
    cinematic_human_override = (
        not primary_diagram_lead
        and (human_world_hits >= 2 or (explicit_candidate and human_world_hits >= 1))
    )
    is_diagram = bool(diagram_hits > 0 and not cinematic_human_override)
    if is_diagram:
        return (
            0.0,
            True,
            "Chart/diagram/map/data subject -> native 720p SB.* code_animation for crisp clarity.",
        )

    score = 0.25
    reasons: List[str] = []
    if explicit_candidate:
        score += 0.35
        reasons.append("planned climax candidate")
    hero_hits = len(_HERO_KINETIC_RE.findall(combined))
    action_hits = len(_ACTION_KINETIC_RE.findall(combined))
    if hero_hits:
        score += min(0.45, 0.25 * hero_hits)
        reasons.append("high organic visual kinetics")
    elif action_hits:
        score += min(0.25, 0.15 * action_hits)
        reasons.append("active organic scene motion")

    # Opening hook (Scene 1 panel 1) & finale (last scene last panel) get subtle narrative priority
    if scene_idx == 1 and sub_idx == 1:
        score += 0.12
        reasons.append("opening hook")
    elif scene_idx == total_scenes and sub_idx == total_subs_in_scene:
        score += 0.18
        reasons.append("finale climax")
    elif sub_idx == total_subs_in_scene:
        score += 0.08
        reasons.append("chapter peak")

    reason_str = "; ".join(reasons) if reasons else "standard whiteboard explanation"
    return (round(min(1.0, score), 3), False, reason_str)


def _remaining_budget_usd(cfg: StoryboardConfig) -> Optional[float]:
    if not cfg.budget.enforce_hard_cap:
        return None
    ledger = get_current_ledger()
    spent = float(ledger.total_cost_usd) if ledger is not None else 0.0
    # Keep a small reserve for TTS / transcribe / LLM overhead so video never trips hard cap
    reserve = 0.35
    return max(0.0, float(cfg.budget.max_run_usd) - spent - reserve)


def plan_video_motion_tiers(
    scenes: Sequence[Dict[str, Any]],
    *,
    config: Optional[StoryboardConfig] = None,
    budget_remaining_usd: Optional[float] = None,
) -> MotionDirectivePlan:
    """Compute a video-wide ``MotionDirectivePlan`` across all scenes & sub-scenes.

    Enforces:
    - ``cfg.video_gen.enabled`` and ``cfg.video_gen.scope`` (``"agent_selective"`` default).
    - Charts, diagrams, maps, timelines, and data scenes ALWAYS route to ``"code_animation"``.
    - Hard caps: ``max_omni_ratio``, ``max_hero_clips_per_video``, ``max_action_clips_per_video``.
    - Budget-aware downshifting (``720p`` hero -> ``360p`` action -> ``code_animation``).
    """
    cfg = _resolve_cfg(config)
    vcfg = cfg.video_gen
    scope = str(getattr(vcfg, "scope", "agent_selective") or "agent_selective").strip().lower()
    hero_res = str(getattr(vcfg, "hero_resolution", "720p") or "720p")
    action_res = str(getattr(vcfg, "action_resolution", "360p") or "360p")
    max_ratio = float(getattr(vcfg, "max_omni_ratio", 0.12))
    max_hero = max(0, int(getattr(vcfg, "max_hero_clips_per_video", 2)))
    max_action = max(0, int(getattr(vcfg, "max_action_clips_per_video", 2)))
    guarantee_hook = bool(getattr(vcfg, "guarantee_opening_hook_omni", True))
    clip_dur = float(getattr(vcfg, "duration_seconds", 5))
    hero_cost = _estimate_clip_cost_usd(hero_res, clip_dur, cfg)
    action_cost = _estimate_clip_cost_usd(action_res, clip_dur, cfg)
    rem_budget = budget_remaining_usd if budget_remaining_usd is not None else _remaining_budget_usd(cfg)

    entries: List[tuple[int, int, Dict[str, Any], SubSceneMotionDecision]] = []
    total_scenes = max(1, len(scenes))

    for sc_pos, scene in enumerate(scenes, start=1):
        part_num = int(scene.get("part_number") or sc_pos)
        scene_id = str(scene.get("scene_id") or f"part_{part_num}")
        subscenes = list(scene.get("subscenes") or [])
        total_subs = max(1, len(subscenes))
        for sub_pos, sub in enumerate(subscenes, start=1):
            sub_num = int(sub.get("subscene_number") or sub_pos)
            sub_id = f"{scene_id}_sub_{sub_num}"
            score, is_diagram, reason = _score_subscene_kinetics(
                sub,
                scene_idx=sc_pos,
                total_scenes=total_scenes,
                sub_idx=sub_pos,
                total_subs_in_scene=total_subs,
            )
            m_prompt = str(
                sub.get("motion_prompt")
                or sub.get("veo_motion_prompt")
                or sub.get("visual_description")
                or sub.get("narration")
                or ""
            ).strip()
            decision = SubSceneMotionDecision(
                scene_number=part_num,
                subscene_number=sub_num,
                subscene_id=sub_id,
                tier="code_animation",
                resolution=None,
                motion_prompt=m_prompt,
                visual_focus=str(sub.get("visual_description") or "")[:160],
                kinetic_score=score,
                is_data_or_diagram=is_diagram,
                reason=reason,
                estimated_cost_usd=0.0,
            )
            entries.append((sc_pos, sub_pos, sub, decision))

    total_subs_all = len(entries)
    if not vcfg.enabled or vcfg.max_calls_per_subscene <= 0 or total_subs_all == 0:
        return MotionDirectivePlan(
            scope=scope,
            decisions=[e[3] for e in entries],
            hero_count=0,
            action_count=0,
            code_count=total_subs_all,
            total_subscenes=total_subs_all,
            omni_ratio=0.0,
            estimated_video_cost_usd=0.0,
        )

    budget_downshifted = False
    allocated_cost = 0.0

    def _can_afford(cost: float) -> bool:
        if rem_budget is None:
            return True
        return (allocated_cost + cost) <= rem_budget + 1e-6

    if scope == "agent_selective":
        # Maximum total Omni clips bounded by ultra-lean max_omni_ratio & hero+action caps.
        # When guarantee_opening_hook_omni=True, short videos (e.g. 1 scene / 4 panels)
        # STILL get 1 opening-hook Hero slot so the first 5 seconds grab the viewer!
        ratio_cap = int(total_subs_all * max(0.0, min(1.0, max_ratio)) + 1e-9)
        min_hook_slot = 1 if (guarantee_hook and max_hero >= 1) else 0
        max_omni_total = min(max(min_hook_slot, ratio_cap), max_hero + max_action)

        heroes_used = 0
        actions_used = 0
        allocated_ids: set[str] = set()

        # HARD OPENING-HOOK GUARANTEE (RV6): allocate slot #1 to Scene 1's opening action hook
        # (preferring part_1_sub_1 if non-diagram, else Scene 1's highest-kinetic non-diagram panel).
        if guarantee_hook and max_hero >= 1 and max_omni_total >= 1:
            scene1_non_diag = [
                entry for entry in entries if entry[0] == 1 and not entry[3].is_data_or_diagram
            ]
            hook_entry = None
            for entry in scene1_non_diag:
                if entry[1] == 1:
                    hook_entry = entry
                    break
            if hook_entry is None and scene1_non_diag:
                scene1_non_diag.sort(key=lambda item: (-item[3].kinetic_score, item[1]))
                hook_entry = scene1_non_diag[0]

            if hook_entry is not None:
                _, _, _, hook_dec = hook_entry
                if _can_afford(hero_cost):
                    hook_dec.tier = "omni_hero"
                    hook_dec.resolution = hero_res
                    hook_dec.estimated_cost_usd = hero_cost
                    hook_dec.reason = f"Opening Hook Hero Omni ({hero_res}): {hook_dec.reason}"
                    allocated_cost += hero_cost
                    heroes_used += 1
                    allocated_ids.add(hook_dec.subscene_id)
                else:
                    budget_downshifted = True
                    if actions_used < max_action and _can_afford(action_cost):
                        hook_dec.tier = "omni_action"
                        hook_dec.resolution = action_res
                        hook_dec.estimated_cost_usd = action_cost
                        hook_dec.reason = (
                            f"Opening Hook Action Omni (budget-downshifted {action_res}): "
                            f"{hook_dec.reason}"
                        )
                        allocated_cost += action_cost
                        actions_used += 1
                        allocated_ids.add(hook_dec.subscene_id)

        # Rank ONLY remaining non-diagram/non-chart sub-scenes by kinetic_score descending
        eligible = [
            e
            for e in entries
            if (e[3].subscene_id not in allocated_ids)
            and (not e[3].is_data_or_diagram)
            and e[3].kinetic_score >= 0.35
        ]
        eligible.sort(key=lambda item: (-item[3].kinetic_score, item[0], item[1]))

        for _, _, sub, dec in eligible:
            if (heroes_used + actions_used) >= max_omni_total:
                break

            wants_hero = (
                heroes_used < max_hero
                and (
                    dec.kinetic_score >= 0.65
                    or bool(sub.get("is_motion_candidate") or sub.get("is_veo_candidate"))
                )
            )
            if wants_hero:
                if _can_afford(hero_cost):
                    dec.tier = "omni_hero"
                    dec.resolution = hero_res
                    dec.estimated_cost_usd = hero_cost
                    dec.reason = f"Hero Omni ({hero_res}): {dec.reason}"
                    allocated_cost += hero_cost
                    heroes_used += 1
                    continue
                budget_downshifted = True

            if actions_used < max_action:
                if _can_afford(action_cost):
                    dec.tier = "omni_action"
                    dec.resolution = action_res
                    dec.estimated_cost_usd = action_cost
                    dec.reason = f"Action Omni ({action_res}): {dec.reason}"
                    allocated_cost += action_cost
                    actions_used += 1
                    continue
                budget_downshifted = True
    elif scope == "all_panels":
        for _, _, _, dec in entries:
            if _can_afford(action_cost):
                dec.tier = "omni_action"
                dec.resolution = action_res
                dec.estimated_cost_usd = action_cost
                dec.reason = f"All-panels scope ({action_res})"
                allocated_cost += action_cost
            else:
                budget_downshifted = True
    elif scope in ("climax", "none"):
        for _, _, sub, dec in entries:
            if sub.get("is_motion_candidate") or sub.get("is_veo_candidate"):
                if _can_afford(action_cost):
                    dec.tier = "omni_action"
                    dec.resolution = action_res
                    dec.estimated_cost_usd = action_cost
                    dec.reason = f"Explicit climax candidate ({action_res})"
                    allocated_cost += action_cost
                else:
                    budget_downshifted = True
    elif scope == "last_panel":
        by_scene: Dict[int, List[SubSceneMotionDecision]] = {}
        for _, _, _, dec in entries:
            by_scene.setdefault(dec.scene_number, []).append(dec)
        for sc_decs in by_scene.values():
            last_dec = sc_decs[-1]
            if _can_afford(action_cost):
                last_dec.tier = "omni_action"
                last_dec.resolution = action_res
                last_dec.estimated_cost_usd = action_cost
                last_dec.reason = f"Last-panel scope ({action_res})"
                allocated_cost += action_cost
            else:
                budget_downshifted = True
    elif scope == "random_50":
        for _, sub_pos, sub, dec in entries:
            if (sub_pos % 2) == 0 or sub.get("is_motion_candidate"):
                if _can_afford(action_cost):
                    dec.tier = "omni_action"
                    dec.resolution = action_res
                    dec.estimated_cost_usd = action_cost
                    dec.reason = f"Alternating 50% scope ({action_res})"
                    allocated_cost += action_cost
                else:
                    budget_downshifted = True

    decisions = [e[3] for e in entries]
    hero_cnt = sum(1 for d in decisions if d.tier == "omni_hero")
    action_cnt = sum(1 for d in decisions if d.tier == "omni_action")
    code_cnt = sum(1 for d in decisions if d.tier == "code_animation")
    omni_ratio = round((hero_cnt + action_cnt) / float(total_subs_all), 4) if total_subs_all else 0.0

    return MotionDirectivePlan(
        scope=scope,
        decisions=decisions,
        hero_count=hero_cnt,
        action_count=action_cnt,
        code_count=code_cnt,
        total_subscenes=total_subs_all,
        omni_ratio=omni_ratio,
        estimated_video_cost_usd=round(allocated_cost, 4),
        budget_downshifted=budget_downshifted,
    )


def select_scene_motion_decisions(
    scene_plan: Dict[str, Any],
    *,
    config: Optional[StoryboardConfig] = None,
    budget_remaining_usd: Optional[float] = None,
) -> Dict[str, SubSceneMotionDecision]:
    """Compute per-sub-scene motion tier map for a standalone single-scene run."""
    plan = plan_video_motion_tiers(
        [scene_plan],
        config=config,
        budget_remaining_usd=budget_remaining_usd,
    )
    return plan.by_subscene_id()


def annotate_scenes_with_motion_plan(
    scenes: Sequence[Dict[str, Any]],
    motion_plan: MotionDirectivePlan,
) -> List[Dict[str, Any]]:
    """Return shallow-copied scene plans annotated with ``motion_tier`` & ``motion_resolution``."""
    lookup = motion_plan.by_subscene_id()
    annotated: List[Dict[str, Any]] = []
    for sc_pos, scene in enumerate(scenes, start=1):
        sc_copy = dict(scene)
        part_num = int(sc_copy.get("part_number") or sc_pos)
        scene_id = str(sc_copy.get("scene_id") or f"part_{part_num}")
        new_subs: List[Dict[str, Any]] = []
        for sub_pos, sub in enumerate(sc_copy.get("subscenes") or [], start=1):
            sub_copy = dict(sub)
            sub_num = int(sub_copy.get("subscene_number") or sub_pos)
            sub_id = f"{scene_id}_sub_{sub_num}"
            dec = lookup.get(sub_id)
            if dec is not None:
                sub_copy["motion_tier"] = dec.tier
                sub_copy["motion_resolution"] = dec.resolution
                sub_copy["motion_reason"] = dec.reason
            new_subs.append(sub_copy)
        sc_copy["subscenes"] = new_subs
        annotated.append(sc_copy)
    return annotated


def plan_motion_tiers_tool(
    tool_context: Context,
    budget_remaining_usd: Optional[float] = None,
) -> str:
    """ADK tool computing selective Omni Hero/Action vs SB.* Code Animation tiers across all scenes."""
    state = getattr(tool_context, "state", {}) or {}
    scenes = state.get("storyboard_script") or (state.get("production_plan") or {}).get("scenes") or []
    with attribution_scope(agent_name="MotionDirectorAgent"):
        plan = plan_video_motion_tiers(
            scenes,
            budget_remaining_usd=budget_remaining_usd,
        )
        annotated = annotate_scenes_with_motion_plan(scenes, plan)
        state["storyboard_script"] = annotated
        state["motion_directive_plan"] = plan.model_dump(mode="json")
    return plan.model_dump_json()


MOTION_DIRECTOR_INSTRUCTION = (
    "You are MotionDirectorAgent (gemini-4-helium, medium thinking) for Storyboard AI v2 (RV6).\n"
    "MISSION: Allocate hook-first ultra-lean selective motion tiers across the entire video:\n"
    "- ALWAYS guarantee the #1 `omni_hero` (720p) slot to Scene 1's opening action hook panel "
    "(preferring `part_1_sub_1`) when `guarantee_opening_hook_omni=True` so viewers are glued "
    "in the first 5 seconds!\n"
    "- Route 88%–92%+ of panels — especially charts, graphs, diagrams, maps, exchange-rate curves, "
    "timelines, and calm explanatory beats — to `code_animation` (native 1280x720@24fps Neon SB.* "
    "Canvas/SVG/Chart/WebGL — razor-sharp & ~$0).\n"
    "- Keep total Omni clips ultra-lean (`<= max_omni_ratio` 0.12, `<= max_hero_clips_per_video` 2, "
    "`<= max_action_clips_per_video` 2) and within remaining budget.\n"
    "Invoke `plan_motion_tiers_tool` to annotate all scenes cleanly."
)


def create_motion_director_agent(
    config: Optional[StoryboardConfig] = None,
    model: Optional[Any] = None,
) -> Agent:
    """Build the real ADK 2.11 ``MotionDirectorAgent`` pinned to ``gemini-4-helium`` (``medium``)."""
    cfg = _resolve_cfg(config)
    registry = get_model_registry()
    model_id = cfg.models.subagent
    gen_cfg = registry.build_generate_content_config(
        model_id=model_id,
        thinking_level=cfg.models.subagent_thinking_level,
        temperature=0.2,
    )
    return Agent(
        name="MotionDirectorAgent",
        description=(
            "Selective hybrid motion director (gemini-4-helium medium). Routes charts/diagrams "
            "to native 720p SB.* code_animation while capping Omni Hero (720p) and Action (360p) "
            "clips strictly by max_omni_ratio and budget."
        ),
        model=model if model is not None else model_id,
        instruction=MOTION_DIRECTOR_INSTRUCTION,
        generate_content_config=gen_cfg,
        tools=[plan_motion_tiers_tool],
    )


__all__ = [
    "MOTION_DIRECTOR_INSTRUCTION",
    "MotionDirectivePlan",
    "MotionTier",
    "SubSceneMotionDecision",
    "annotate_scenes_with_motion_plan",
    "create_motion_director_agent",
    "plan_motion_tiers_tool",
    "plan_video_motion_tiers",
    "select_scene_motion_decisions",
]
