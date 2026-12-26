"""Dual-Engine Story Planner Tool for Storyboard AI v2.

Supports:
1. Creative Mode (Default): Documentary/dramatic narrative planning, tone, and
   6-panel 3x2 grid scene breakdowns.
2. Verbatim Mode (Autobiographies / Verbatim Scripts / News): Chunks source text
   word-for-word with **NO artificial 5-part or 10-scene cap** and **100.0% exact
   word fidelity** verified mathematically across every scene and every panel beat.
"""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.cost_engine import get_current_ledger
from core.model_registry import get_model_registry
from core.run_context import get_current_config, get_current_run_context
from cost_tracker import tracker
from state import PanelPlan, RunConfig, ScenePlan
from . import utils

logger = logging.getLogger(__name__)

# Natural pacing targets for uncapped verbatim chunking (~90 words / 6-panel scene ~ 45-50s @ 115 WPM).
DEFAULT_VERBATIM_WORDS_PER_SCENE = 90
_VISUAL_PLAN_BATCH_SIZE = 8
_CLAUSE_END_PUNCT = (".", "!", "?", "।", ";", ":", "—", "–", ",")


def _split_into_sentences(text: str) -> List[str]:
    """Split text into sentences across Latin and Indic punctuation without dropping any words."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    raw_sentences = re.split(r"(?<=[.!?।])\s+", cleaned)
    sentences = [s.strip() for s in raw_sentences if s.strip()]
    return sentences if sentences else [cleaned]


def verify_verbatim_fidelity(source_text: str, segments: Sequence[str]) -> bool:
    """Return True iff joining ``segments`` reproduces ``source_text`` word-for-word."""
    expected = (source_text or "").strip().split()
    actual = " ".join(s.strip() for s in segments if s and s.strip()).split()
    return actual == expected


def assert_verbatim_fidelity(source_text: str, segments: Sequence[str], context: str = "verbatim") -> None:
    """Raise ``ValueError`` if even a single word is dropped, added, reordered, or altered."""
    expected = (source_text or "").strip().split()
    actual = " ".join(s.strip() for s in segments if s and s.strip()).split()
    if actual == expected:
        return

    mismatch_idx = next(
        (i for i, (a_w, e_w) in enumerate(zip(actual, expected)) if a_w != e_w),
        min(len(actual), len(expected)),
    )
    raise ValueError(
        f"Verbatim fidelity check failed ({context}): expected {len(expected)} words, "
        f"got {len(actual)} words; first difference at word index {mismatch_idx} "
        f"(expected={expected[mismatch_idx:mismatch_idx + 3]}, "
        f"actual={actual[mismatch_idx:mismatch_idx + 3]})."
    )


def partition_words_into_beats(
    source_text: str,
    target_panels: int = 6,
    weights: Optional[List[float]] = None,
) -> List[str]:
    """Partition verbatim source text into ``target_panels`` beats along clause boundaries.

    Mathematically guarantees 100.0% exact original word preservation in strict order
    with zero additions, omissions, or alterations.
    """
    if target_panels <= 0:
        raise ValueError(f"target_panels must be >= 1, got {target_panels}")

    words = (source_text or "").strip().split()
    total_words = len(words)
    if total_words == 0:
        return [""] * target_panels

    if total_words <= target_panels:
        beats = list(words) + [""] * (target_panels - total_words)
        assert_verbatim_fidelity(source_text, beats, context="partition_short")
        return beats[:target_panels]

    if not weights or len(weights) != target_panels:
        eff_weights = [1.0] * target_panels
    else:
        eff_weights = [float(w) if float(w) > 0.0 else 1.0 for w in weights]

    total_weight = sum(eff_weights)
    target_counts = [max(1, int(round((w / total_weight) * total_words))) for w in eff_weights]

    # Adjust counts safely so every panel keeps >= 1 word and sum == total_words.
    diff = total_words - sum(target_counts)
    while diff > 0:
        target_counts[-1] += 1
        diff -= 1
    while diff < 0:
        # Trim from the largest panel count > 1 to avoid <= 0 counts.
        largest_idx = max(range(target_panels), key=lambda idx: target_counts[idx])
        if target_counts[largest_idx] <= 1:
            break
        target_counts[largest_idx] -= 1
        diff += 1

    clause_ends = {
        idx
        for idx, word in enumerate(words)
        if any(word.endswith(punct) for punct in _CLAUSE_END_PUNCT)
    }

    beats: List[str] = []
    curr_idx = 0
    for panel_idx in range(target_panels):
        if panel_idx == target_panels - 1:
            beats.append(" ".join(words[curr_idx:]))
            break

        target_len = target_counts[panel_idx]
        ideal_end = curr_idx + target_len - 1

        max_allowed_end = total_words - (target_panels - panel_idx)
        min_allowed_end = curr_idx
        best_end = max(min_allowed_end, min(ideal_end, max_allowed_end))
        min_dist = 999

        for cand in clause_ends:
            if min_allowed_end <= cand <= max_allowed_end:
                dist = abs(cand - ideal_end)
                if dist < min_dist and dist <= 3:
                    min_dist = dist
                    best_end = cand

        beat_slice = words[curr_idx : best_end + 1]
        beats.append(" ".join(beat_slice))
        curr_idx = best_end + 1

    if not verify_verbatim_fidelity(source_text, beats):
        # Deterministic direct slice guarantees 100.0% word integrity.
        beats = []
        w_idx = 0
        for panel_idx in range(target_panels):
            if panel_idx == target_panels - 1:
                beats.append(" ".join(words[w_idx:]))
                break
            w_count = target_counts[panel_idx]
            beats.append(" ".join(words[w_idx : w_idx + w_count]))
            w_idx += w_count

    assert_verbatim_fidelity(source_text, beats, context="partition_words_into_beats")
    return beats


def reconcile_verbatim_beats(
    source_text: str,
    proposed_beats: List[str],
    target_panels: int = 6,
) -> List[str]:
    """Reconcile LLM-proposed beats against ``source_text`` enforcing 100.0% exact word match.

    Uses the LLM's proportional beat lengths as pacing weights while sourcing every
    word strictly from ``source_text``, then asserts zero words dropped or altered.
    """
    if not proposed_beats:
        reconciled = partition_words_into_beats(source_text, target_panels=target_panels)
        assert_verbatim_fidelity(source_text, reconciled, context="reconcile_empty")
        return reconciled

    # Fast path: if LLM already matched 100.0% of words verbatim with exact panel count.
    if len(proposed_beats) == target_panels and verify_verbatim_fidelity(source_text, proposed_beats):
        return [b.strip() for b in proposed_beats]

    beat_word_lens = [len(b.split()) for b in proposed_beats if b and b.strip()]
    while len(beat_word_lens) < target_panels:
        beat_word_lens.append(1)
    beat_word_lens = beat_word_lens[:target_panels]

    weights = [float(length) if length > 0 else 1.0 for length in beat_word_lens]
    reconciled = partition_words_into_beats(
        source_text,
        target_panels=target_panels,
        weights=weights,
    )
    assert_verbatim_fidelity(source_text, reconciled, context="reconcile_verbatim_beats")
    return reconciled


def _chunk_verbatim_text(
    text: str,
    target_scenes: Optional[int] = None,
    words_per_scene: int = DEFAULT_VERBATIM_WORDS_PER_SCENE,
) -> List[str]:
    """Chunk verbatim text into scenes with NO artificial 5-part or 10-scene cap.

    Preserves 100.0% of original words in exact order with zero omissions or edits.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return []

    sentences = _split_into_sentences(cleaned)
    total_sentences = len(sentences)
    total_words = len(cleaned.split())

    # Uncapped natural chunking when user did not explicitly specify target_scenes.
    if target_scenes is None or target_scenes <= 0:
        if total_words <= words_per_scene:
            # Keep short texts split naturally (~2 sentences/scene) without artificial caps.
            natural_scenes = max(1, (total_sentences + 1) // 2) if total_sentences > 2 else 1
        else:
            natural_scenes = max(1, int(math.ceil(total_words / float(max(12, words_per_scene)))))
        eff_target_scenes = min(natural_scenes, total_sentences)
    else:
        eff_target_scenes = min(int(target_scenes), total_sentences)

    # Edge case: single huge run-on sentence with no punctuation > words_per_scene
    if total_sentences == 1 and (target_scenes is None or target_scenes <= 0) and total_words > words_per_scene * 1.5:
        n_word_chunks = max(1, int(math.ceil(total_words / float(max(12, words_per_scene)))))
        chunks = [c for c in partition_words_into_beats(cleaned, target_panels=n_word_chunks) if c.strip()]
        assert_verbatim_fidelity(cleaned, chunks, context="chunk_verbatim_long_sentence")
        return chunks

    if eff_target_scenes <= 1:
        assert_verbatim_fidelity(cleaned, [cleaned], context="chunk_verbatim_single")
        return [cleaned]

    # Balance scenes by word weight along sentence boundaries so long/short sentences pace evenly.
    sent_word_counts = [len(s.split()) for s in sentences]
    target_words_each = total_words / float(eff_target_scenes)

    chunks: List[str] = []
    cur_sentences: List[str] = []
    cur_words = 0

    for idx, (sentence, w_cnt) in enumerate(zip(sentences, sent_word_counts)):
        remaining_sentences = total_sentences - idx
        remaining_scenes = eff_target_scenes - len(chunks)

        if cur_sentences and remaining_scenes > 1:
            # Flush if we must reserve sentences for remaining scenes OR adding overshoots target.
            must_flush = remaining_sentences <= remaining_scenes - 1
            overshoots = (cur_words + w_cnt) > target_words_each * 1.15 and cur_words >= target_words_each * 0.6
            if must_flush or overshoots:
                chunks.append(" ".join(cur_sentences))
                cur_sentences = []
                cur_words = 0

        cur_sentences.append(sentence)
        cur_words += w_cnt

        # If remaining sentences exactly equal remaining scenes after this one, flush now.
        if len(chunks) < eff_target_scenes - 1:
            rem_after = total_sentences - (idx + 1)
            rem_scenes_after = eff_target_scenes - (len(chunks) + 1)
            if rem_after == rem_scenes_after:
                chunks.append(" ".join(cur_sentences))
                cur_sentences = []
                cur_words = 0

    if cur_sentences:
        chunks.append(" ".join(cur_sentences))

    assert_verbatim_fidelity(cleaned, chunks, context="chunk_verbatim_text")
    return chunks


def _record_planner_usage(model_id: str, response: Any, mode_label: str) -> None:
    usage = getattr(response, "usage_metadata", None)
    ledger = get_current_ledger()
    if ledger is not None:
        ledger.record_llm_usage(
            model_id=model_id,
            usage_metadata=usage,
            agent_name=f"story_planner_{mode_label}",
        )
    elif usage is not None:
        tracker.record_usage_metadata(usage, model_id=model_id)


def _generate_visual_plan_batch(
    chunks_payload: List[Dict[str, Any]],
    run_config: RunConfig,
    active_client: Any,
    model_id: str,
    thinking_level: str,
) -> Dict[int, Dict[str, Any]]:
    """Request visual descriptions & beat weights for one batch of verbatim scenes."""
    if active_client is None or not chunks_payload:
        return {}

    ctx = get_current_run_context()
    registry = ctx.model_registry if ctx is not None else get_model_registry()

    veo_field = ""
    if run_config.enable_veo and run_config.veo_direction:
        veo_field = (
            '\n          "veo_prompt": '
            '"Optional 5s action prompt for climax panel (only if scene has >=35 words)",'
        )

    prompt = (
        "You are the Visual Director for a 6-panel whiteboard comic storyboard video.\n"
        "The narration script is STRICTLY LOCKED and MUST NOT BE ALTERED.\n\n"
        f"Here are the locked scene narration chunks:\n{json.dumps(chunks_payload, indent=2, ensure_ascii=False)}\n\n"
        "For each scene:\n"
        "1. Divide the exact narration chunk into 6 sequential beats along natural clause boundaries "
        "(preserving 100% of original words in strict order without omitting or rephrasing any word).\n"
        "2. 'search_queries': Up to 2 clean canonical names of historical figures, places, or entities.\n"
        "3. 'panels': 6 panels (panel_number 1..6) with 'narration_beat' and 'visual_description' "
        f"(crisp black ink outlines, tasteful selective color accents, pure white background).{veo_field}\n\n"
        "Output strictly valid JSON list of scene objects with keys: "
        "scene_number, description, visual_setup, search_queries, panels."
    )

    try:
        gen_cfg = registry.build_generate_content_config(
            model_id=model_id,
            thinking_level=thinking_level,
            response_mime_type="application/json",
        )
        response = active_client.models.generate_content(
            model=model_id,
            contents=prompt,
            config=gen_cfg,
        )
        _record_planner_usage(model_id, response, "verbatim")
        raw_text = (getattr(response, "text", "") or "").strip()
        visuals_list = json.loads(raw_text) if raw_text else []
        if isinstance(visuals_list, dict):
            visuals_list = visuals_list.get("scenes", [])
        return {
            int(item["scene_number"]): item
            for item in visuals_list
            if isinstance(item, dict) and "scene_number" in item
        }
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("Failed to generate visual plan batch for verbatim chunks (%s); using defaults.", exc)
        return {}


def plan_verbatim_storyboard(
    source_text: str,
    run_config: RunConfig,
    words_per_scene: int = DEFAULT_VERBATIM_WORDS_PER_SCENE,
    genai_client: Optional[Any] = None,
) -> Tuple[Dict[str, Any], List[ScenePlan]]:
    """Verbatim Mode: locks narration word-for-word with NO artificial 5-part cap.

    Decomposes every scene into 6 sequential verbatim beats (3x2 grid) and verifies
    100.0% exact word fidelity across all scenes and all panel beats.
    """
    logger.info("Story Planner: running in STRICT VERBATIM MODE (uncapped).")
    chunks = _chunk_verbatim_text(
        source_text,
        target_scenes=run_config.max_scenes,
        words_per_scene=words_per_scene,
    )
    total_scenes = len(chunks)
    logger.info("Story Planner: chunked source text into %d verbatim scenes.", total_scenes)

    global_plan: Dict[str, Any] = {
        "title": "Verbatim Storyboard Presentation",
        "mode": "verbatim",
        "script_editable": False,
        "tone": "authentic",
        "narrative_persona": "Original Text Narrator",
        "visual_style": "6-Panel Whiteboard Animation Grid (3x2)",
        "pacing": "steady",
        "total_scenes": total_scenes,
        "language": run_config.language,
    }

    chunks_payload: List[Dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        word_count = len(chunk.split())
        can_veo = run_config.enable_veo and (word_count >= 35)
        chunks_payload.append(
            {
                "scene_number": idx + 1,
                "exact_narration": chunk,
                "word_count": word_count,
                "enable_veo": can_veo,
            }
        )

    cfg = get_current_config()
    eff_model = cfg.models.subagent or "gemini-4-helium"
    eff_thinking = cfg.models.subagent_thinking_level or "medium"
    active_client = genai_client or utils.get_genai_client()

    # Batch LLM visual planning cleanly so very long autobiographies (20+ scenes) never truncate JSON.
    visuals_by_scene: Dict[int, Dict[str, Any]] = {}
    for start in range(0, len(chunks_payload), _VISUAL_PLAN_BATCH_SIZE):
        batch = chunks_payload[start : start + _VISUAL_PLAN_BATCH_SIZE]
        visuals_by_scene.update(
            _generate_visual_plan_batch(
                chunks_payload=batch,
                run_config=run_config,
                active_client=active_client,
                model_id=eff_model,
                thinking_level=eff_thinking,
            )
        )

    panels_per_scene = max(1, int(getattr(run_config, "panels_per_scene", 6) or 6))
    scene_plans: List[ScenePlan] = []
    for idx, chunk in enumerate(chunks):
        s_num = idx + 1
        vis = visuals_by_scene.get(s_num, {})
        raw_panels = vis.get("panels", [])

        panels: List[PanelPlan] = []
        for raw_p in raw_panels[:panels_per_scene]:
            panels.append(
                PanelPlan(
                    panel_number=raw_p.get("panel_number", len(panels) + 1),
                    narration_beat=raw_p.get("narration_beat", ""),
                    visual_description=raw_p.get(
                        "visual_description", "Clean minimalist whiteboard line art outline"
                    ),
                    veo_prompt=raw_p.get("veo_prompt"),
                )
            )
        while len(panels) < panels_per_scene:
            p_num = len(panels) + 1
            panels.append(
                PanelPlan(
                    panel_number=p_num,
                    narration_beat="",
                    visual_description=f"Minimalist whiteboard drawing beat {p_num}",
                )
            )

        proposed_beats = [p.narration_beat for p in panels]
        reconciled_beats = reconcile_verbatim_beats(
            source_text=chunk,
            proposed_beats=proposed_beats,
            target_panels=panels_per_scene,
        )
        for beat_idx, rec_beat in enumerate(reconciled_beats):
            panels[beat_idx].narration_beat = rec_beat

        chunk_words = len(chunk.split())
        for panel in panels:
            if chunk_words < 35 or not run_config.enable_veo or len(panel.narration_beat.split()) < 12:
                panel.veo_prompt = None

        search_q_list = vis.get("search_queries", [])
        if not search_q_list and vis.get("search_query"):
            search_q_list = [vis.get("search_query")]

        scene_plans.append(
            ScenePlan(
                scene_number=s_num,
                narration=chunk,
                description=vis.get("description", f"Visual illustration for scene {s_num}"),
                visual_setup=vis.get(
                    "visual_setup", "Clear 3x2 whiteboard storyboard grid, pure white background."
                ),
                search_queries=search_q_list[:2],
                panels=panels,
                veo_prompt=panels[-1].veo_prompt if panels else None,
            )
        )

    # End-to-end 100.0% verbatim word fidelity verification across every scene AND every panel.
    assert_verbatim_fidelity(
        source_text,
        [sp.narration for sp in scene_plans],
        context="plan_verbatim_storyboard.scenes",
    )
    assert_verbatim_fidelity(
        source_text,
        [panel.narration_beat for sp in scene_plans for panel in sp.panels],
        context="plan_verbatim_storyboard.panels",
    )

    return global_plan, scene_plans


def plan_creative_storyboard(
    user_instruction: str,
    research_material: Optional[str],
    run_config: RunConfig,
    genai_client: Optional[Any] = None,
) -> Tuple[Dict[str, Any], List[ScenePlan]]:
    """Creative Mode (Default): generates an original documentary storyboard plan."""
    logger.info("Story Planner: running in CREATIVE MODE (6-Beat 3x2 Grid).")

    cfg = get_current_config()
    ctx = get_current_run_context()
    registry = ctx.model_registry if ctx is not None else get_model_registry()
    eff_model = cfg.models.subagent or "gemini-4-helium"
    eff_thinking = cfg.models.subagent_thinking_level or "medium"
    active_client = genai_client or utils.get_genai_client()

    veo_field = ""
    if run_config.enable_veo and run_config.veo_direction:
        veo_field = '\n          "veo_prompt": "Descriptive 5s action prompt for optional motion video",'

    scenes_limit_str = (
        f"Plan strictly {run_config.max_scenes} scenes."
        if run_config.max_scenes
        else "Plan an appropriate number of scenes (typically 2 to 4 scenes)."
    )

    prompt = (
        "You are an expert Film Director and Documentary Screenwriter.\n"
        f'User Topic / Instructions:\n"{user_instruction}"\n\n'
        f'Source / Research Material:\n"{research_material or "None provided. Use verified factual knowledge."}"\n\n'
        "Directives:\n"
        f"1. {scenes_limit_str}\n"
        f"2. Language: Narration and panel beats MUST be written in {run_config.language}.\n"
        "3. Structure: Each scene is a 3x2 storyboard grid with EXACTLY 6 sequential panels (1-6).\n"
        "4. Generic Search Queries: 'search_queries' MUST be up to 2 canonical entity names.\n"
        f"5. Each panel needs panel_number, narration_beat, visual_description.{veo_field}\n\n"
        "Output strictly valid JSON object with keys 'global_plan' and 'scenes'."
    )

    global_plan: Dict[str, Any]
    raw_scenes: List[Dict[str, Any]]
    try:
        if active_client is None:
            raise RuntimeError("No GenAI client available.")
        gen_cfg = registry.build_generate_content_config(
            model_id=eff_model,
            thinking_level=eff_thinking,
            response_mime_type="application/json",
        )
        response = active_client.models.generate_content(
            model=eff_model,
            contents=prompt,
            config=gen_cfg,
        )
        _record_planner_usage(eff_model, response, "creative")
        data = json.loads((getattr(response, "text", "") or "{}").strip())
        global_plan = data.get("global_plan", {})
        raw_scenes = data.get("scenes", [])
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("Creative storyboard planning fallback (%s).", exc)
        global_plan = {"title": "Storyboard", "total_scenes": 1, "language": run_config.language}
        raw_scenes = [
            {
                "scene_number": 1,
                "narration": user_instruction,
                "description": user_instruction,
                "visual_setup": "3x2 Whiteboard grid.",
                "search_queries": [],
                "panels": [
                    {
                        "panel_number": i,
                        "narration_beat": f"Beat {i} for {user_instruction[:40]}",
                        "visual_description": f"Panel {i} clean line art outline",
                    }
                    for i in range(1, 7)
                ],
            }
        ]

    panels_per_scene = max(1, int(getattr(run_config, "panels_per_scene", 6) or 6))
    scene_plans: List[ScenePlan] = []
    for scene_data in raw_scenes:
        s_num = scene_data.get("scene_number", len(scene_plans) + 1)
        raw_panels = scene_data.get("panels", [])

        panels: List[PanelPlan] = []
        for raw_p in raw_panels[:panels_per_scene]:
            panels.append(
                PanelPlan(
                    panel_number=raw_p.get("panel_number", len(panels) + 1),
                    narration_beat=raw_p.get("narration_beat", ""),
                    visual_description=raw_p.get("visual_description", "Clean minimalist line art"),
                    veo_prompt=raw_p.get("veo_prompt"),
                )
            )
        while len(panels) < panels_per_scene:
            p_num = len(panels) + 1
            panels.append(
                PanelPlan(
                    panel_number=p_num,
                    narration_beat="",
                    visual_description=f"Action beat {p_num}",
                )
            )

        search_q = scene_data.get("search_queries", [])
        if not search_q and scene_data.get("search_query"):
            search_q = [scene_data.get("search_query")]

        scene_plans.append(
            ScenePlan(
                scene_number=s_num,
                narration=scene_data.get(
                    "narration", " ".join(p.narration_beat for p in panels if p.narration_beat)
                ),
                description=scene_data.get("description", ""),
                visual_setup=scene_data.get("visual_setup", "3x2 Whiteboard storyboard grid"),
                search_queries=search_q[:2],
                panels=panels,
                text_overlay=scene_data.get("text_overlay"),
                key_information=scene_data.get("key_information"),
                emotional_beat=scene_data.get("emotional_beat"),
                veo_prompt=panels[-1].veo_prompt if panels else None,
            )
        )

    return global_plan, scene_plans


def story_planner_tool_fn(
    user_input: str,
    research_material: Optional[str] = None,
    run_config: Optional[RunConfig] = None,
    words_per_scene: int = DEFAULT_VERBATIM_WORDS_PER_SCENE,
    genai_client: Optional[Any] = None,
) -> Tuple[Dict[str, Any], List[ScenePlan]]:
    """Unified entry point for Creative and Verbatim story planning."""
    eff_config = run_config if run_config is not None else RunConfig()
    if eff_config.verbatim_mode:
        return plan_verbatim_storyboard(
            user_input,
            eff_config,
            words_per_scene=words_per_scene,
            genai_client=genai_client,
        )
    return plan_creative_storyboard(
        user_input,
        research_material,
        eff_config,
        genai_client=genai_client,
    )


__all__ = [
    "DEFAULT_VERBATIM_WORDS_PER_SCENE",
    "assert_verbatim_fidelity",
    "partition_words_into_beats",
    "plan_creative_storyboard",
    "plan_verbatim_storyboard",
    "reconcile_verbatim_beats",
    "story_planner_tool_fn",
    "verify_verbatim_fidelity",
]
