"""Narration Refinement & Cohesive Filler Generation Tool for Storyboard AI v2.

Features:
- Powered by ``gemini-4-helium`` (``thinking_level="medium"``) via
  ``ModelCapabilityRegistry``.
- Calibrated spoken words-per-minute (WPM) by language (``english: 115``,
  ``hindi: 120``, ``marathi: 120``, fixing the legacy 140 WPM overshoot bug!).
- HARD LOCK GUARD: When ``script_editable=False`` (autobiography, verbatim
  script, news, or locked user audio), both ``refine_narration_tool_fn`` and
  ``generate_filler_narration`` IMMEDIATELY return the original text untouched
  with zero LLM calls.
- ``generate_filler_narration`` weaves cohesive contextual expansion ONLY when
  ``visual > audio`` AND ``script_editable=True``.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, Optional, Tuple

from google.genai import types

from core.config import normalize_language_name
from core.cost_engine import get_current_ledger
from core.model_registry import get_model_registry
from core.run_context import get_current_config, get_current_run_context
from cost_tracker import tracker
from . import utils

logger = logging.getLogger(__name__)

# Calibrated natural documentary narrator speaking rates (words per minute).
LANGUAGE_TARGET_WPM: Dict[str, int] = {
    "english": 115,
    "hindi": 120,
    "marathi": 120,
    "tamil": 115,
    "telugu": 115,
    "bengali": 120,
    "gujarati": 120,
    "kannada": 115,
    "malayalam": 115,
    "punjabi": 120,
    "urdu": 120,
    "spanish": 125,
    "french": 120,
    "german": 110,
    "portuguese": 120,
    "italian": 125,
    "japanese": 115,
    "korean": 115,
    "chinese": 115,
    "arabic": 115,
    "russian": 115,
}
DEFAULT_TARGET_WPM = 115

_SPEECH_CUE_TAG_RE = re.compile(r"<[^>]+>")


def count_spoken_words(text: str) -> int:
    """Count spoken words ignoring Gemini 3.8 angle-bracket cues like ``<short pause>``."""
    stripped = _SPEECH_CUE_TAG_RE.sub(" ", text or "")
    return len(stripped.split())


def get_calibrated_wpm(language: Optional[str] = "english", default_wpm: Optional[int] = None) -> int:
    """Return calibrated documentary speaking WPM for ``language``."""
    canonical = normalize_language_name(language, default_language="english")
    if canonical in LANGUAGE_TARGET_WPM:
        return LANGUAGE_TARGET_WPM[canonical]
    if default_wpm is not None and default_wpm > 0:
        return int(default_wpm)
    return DEFAULT_TARGET_WPM


def compute_target_word_bounds(
    video_duration: float,
    language: str = "english",
    hold_pad_seconds: float = 1.5,
) -> Tuple[int, int, int]:
    """Compute ``(min_words, target_words, max_words)`` for ``video_duration``."""
    wpm = get_calibrated_wpm(language)
    target_audio_duration = max(0.5, float(video_duration) + max(0.0, float(hold_pad_seconds)))
    target_words = max(6, int(round((target_audio_duration / 60.0) * wpm)))
    min_words = max(5, int(target_words * 0.85))
    max_words = max(min_words + 2, int(round(target_words * 1.15)))
    return min_words, target_words, max_words


def _is_script_locked(script_editable: bool, global_plan: Optional[Dict[str, Any]]) -> bool:
    if not script_editable:
        return True
    if global_plan:
        if global_plan.get("script_editable") is False:
            return True
        if str(global_plan.get("mode", "")).strip().lower() == "verbatim":
            return True
    return False


def _record_refiner_usage(
    model_id: str,
    response: Any,
    agent_name: Optional[str],
    scene_id: Optional[str],
    subscene_id: Optional[str],
) -> None:
    usage = getattr(response, "usage_metadata", None)
    ledger = get_current_ledger()
    if ledger is not None:
        ledger.record_llm_usage(
            model_id=model_id,
            usage_metadata=usage,
            agent_name=agent_name or "narration_refiner",
            scene_id=scene_id,
            subscene_id=subscene_id,
        )
    elif usage is not None:
        tracker.record_usage_metadata(usage, model_id=model_id)


def _strip_wrapping_quotes(text: str) -> str:
    cleaned = text.strip()
    if len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"':
        return cleaned[1:-1].strip()
    return cleaned


def refine_narration_tool_fn(
    original_narration: str,
    image_path: Optional[str] = None,
    video_duration: Optional[float] = None,
    global_plan: Optional[Dict[str, Any]] = None,
    language: str = "english",
    vocal_cadence: Optional[str] = None,
    scene_context: Optional[str] = None,
    script_editable: bool = True,
    model_id: Optional[str] = None,
    thinking_level: Optional[str] = None,
    genai_client: Optional[Any] = None,
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
    agent_name: Optional[str] = None,
) -> str:
    """Calibrate spoken narration pacing to match video length using ``gemini-4-helium``.

    HARD LOCK GUARD: Immediately returns ``original_narration`` byte-for-byte
    untouched whenever ``script_editable=False`` (zero LLM calls).
    """
    if _is_script_locked(script_editable, global_plan):
        logger.debug("Narration refiner bypassed: script_editable=False hard lock active.")
        return original_narration

    if not original_narration or not original_narration.strip():
        return original_narration

    if not video_duration or video_duration <= 0:
        return original_narration

    active_client = genai_client or utils.get_genai_client()
    if active_client is None:
        return original_narration

    cfg = get_current_config()
    ctx = get_current_run_context()
    registry = ctx.model_registry if ctx is not None else get_model_registry()

    eff_model = model_id or cfg.models.subagent or "gemini-4-helium"
    eff_thinking = thinking_level or cfg.models.subagent_thinking_level or "medium"
    canonical_lang = normalize_language_name(language, cfg.language.default_language)
    wpm = get_calibrated_wpm(canonical_lang)
    min_words, target_words, max_words = compute_target_word_bounds(
        video_duration=video_duration,
        language=canonical_lang,
    )

    original_words = count_spoken_words(original_narration)

    if min_words <= original_words <= max_words:
        duration_guidance = (
            f"PACING CONSTRAINT (calibrated at {wpm} WPM for {canonical_lang}):\n"
            f"- Video animation duration is {video_duration:.1f} seconds.\n"
            f"- Current narration is {original_words} spoken words (within ideal {min_words}-{max_words} words).\n"
            f"- Polish phrasing into effortless spoken-first storytelling without lengthening or shortening."
        )
    elif original_words < min_words:
        duration_guidance = (
            f"PACING CONSTRAINT (calibrated at {wpm} WPM for {canonical_lang}):\n"
            f"- Video animation duration is {video_duration:.1f} seconds.\n"
            f"- Current narration is too short ({original_words} spoken words). Expand storytelling details "
            f"to approximately {min_words}-{max_words} spoken words (target ~{target_words}) so narration "
            f"covers the drawing and finishes 1-2 seconds after completion on the held frame."
        )
    else:
        duration_guidance = (
            f"PACING CONSTRAINT (calibrated at {wpm} WPM for {canonical_lang}):\n"
            f"- Video animation duration is {video_duration:.1f} seconds.\n"
            f"- Current narration is {original_words} spoken words. Tighten cleanly to approximately "
            f"{min_words}-{max_words} spoken words (target ~{target_words}) while preserving every fact and name."
        )

    persona = (
        global_plan.get("narrative_persona", "Professional Storyteller")
        if global_plan
        else "Professional Storyteller"
    )
    tone = global_plan.get("tone", "dramatic") if global_plan else "dramatic"
    effective_context = scene_context or (global_plan.get("scene_context", "") if global_plan else "")
    scene_context_block = f'\nSCENE CONTEXT & BACKGROUND:\n"{effective_context}"\n' if effective_context else ""
    cadence_block = f'\nVOCAL CADENCE & PACING DIRECTIVE:\n"{vocal_cadence}"\n' if vocal_cadence else ""

    prompt = (
        f"You are an expert Documentary Script Writer and Narration Enhancer working as a {persona}.\n\n"
        f'DIRECTOR\'S ORIGINAL BEAT SCRIPT (PRESERVE ALL FACTS, NAMES, AND CORE MEANING):\n'
        f'"{original_narration}"\n'
        f"{scene_context_block}"
        f"{cadence_block}"
        f"Tone: {tone}\n"
        f"Language: {canonical_lang}\n"
        f"{duration_guidance}\n\n"
        "ABSOLUTE RULES:\n"
        "1. PRESERVE ALL INFORMATION: Keep every fact, name, number, and historical detail intact.\n"
        "2. DO NOT DESCRIBE THE DRAWING: Never say 'the drawing shows' or 'on the whiteboard'.\n"
        "3. SPOKEN-FIRST STORYTELLING: Write for a real human voice, never stiff textbook prose. "
        "Use natural conversational contractions (e.g., didn't, couldn't, that's, it's in English, "
        "or natural colloquial phrasing in other languages) and varied sentence lengths so the rhythm breathes.\n"
        "4. SUBTLE AUDIO CUES: You may include occasional natural Gemini 3.8 cues like "
        "'<short pause>' or '<breath>' at genuine dramatic turns (at most 1-2 per beat, never forced).\n"
        f"5. TARGET WORD COUNT: Aim strictly for {min_words} to {max_words} spoken words "
        "(excluding '<short pause>'/'<breath>' cue tags).\n"
        f"6. OUTPUT: Return ONLY the refined narration text in {canonical_lang}. No markdown or explanations.\n"
    )

    contents: list[Any] = [prompt]
    if image_path and os.path.exists(image_path):
        try:
            with open(image_path, "rb") as fp:
                img_bytes = fp.read()
            mime_type = "image/jpeg" if image_path.lower().endswith((".jpg", ".jpeg")) else "image/png"
            contents.append(types.Part.from_bytes(data=img_bytes, mime_type=mime_type))
        except OSError:
            pass

    try:
        gen_cfg = registry.build_generate_content_config(
            model_id=eff_model,
            thinking_level=eff_thinking,
        )
        response = active_client.models.generate_content(
            model=eff_model,
            contents=contents,
            config=gen_cfg,
        )
        _record_refiner_usage(eff_model, response, agent_name, scene_id, subscene_id)
        refined = _strip_wrapping_quotes(getattr(response, "text", "") or "")
        if not refined:
            return original_narration
        logger.info(
            "Narration Refiner (%s @ %d WPM): %d -> %d words for %.1fs video.",
            canonical_lang,
            wpm,
            original_words,
            len(refined.split()),
            video_duration,
        )
        return refined
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("Narration refinement failed (%s); returning original narration.", exc)
        return original_narration


def generate_filler_narration(
    current_beat: str,
    prev_beat: str = "",
    next_beat: str = "",
    target_add_seconds: float = 3.0,
    language: str = "english",
    script_editable: bool = True,
    global_plan: Optional[Dict[str, Any]] = None,
    scene_context: Optional[str] = None,
    model_id: Optional[str] = None,
    thinking_level: Optional[str] = None,
    genai_client: Optional[Any] = None,
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
    agent_name: Optional[str] = None,
) -> str:
    """Expand ``current_beat`` with cohesive narration when ``visual > audio``.

    HARD LOCK GUARD: Immediately returns ``current_beat`` completely untouched
    whenever ``script_editable=False`` (zero LLM calls).
    """
    if _is_script_locked(script_editable, global_plan):
        logger.debug("Filler narration bypassed: script_editable=False hard lock active.")
        return current_beat

    if not current_beat or not current_beat.strip():
        return current_beat

    add_secs = float(target_add_seconds or 0.0)
    if add_secs <= 0.0:
        return current_beat

    active_client = genai_client or utils.get_genai_client()
    if active_client is None:
        return current_beat

    cfg = get_current_config()
    ctx = get_current_run_context()
    registry = ctx.model_registry if ctx is not None else get_model_registry()

    eff_model = model_id or cfg.models.subagent or "gemini-4-helium"
    eff_thinking = thinking_level or cfg.models.subagent_thinking_level or "medium"
    canonical_lang = normalize_language_name(language, cfg.language.default_language)
    wpm = get_calibrated_wpm(canonical_lang)

    cur_words = count_spoken_words(current_beat)
    add_words = max(4, int(round((add_secs / 60.0) * wpm)))
    target_total_words = cur_words + add_words
    min_total = max(cur_words + 2, int(target_total_words * 0.90))
    max_total = int(round(target_total_words * 1.12))

    tone = global_plan.get("tone", "dramatic") if global_plan else "dramatic"
    context_line = f'Scene context: "{scene_context}"\n' if scene_context else ""

    prompt = (
        "You are an expert Documentary Script Writer seamlessly enriching a narration beat "
        "because the visual sequence lasts longer than the spoken audio.\n\n"
        f'PREVIOUS BEAT (for narrative continuity — do NOT repeat):\n"{prev_beat or "(start of scene)"}"\n\n'
        f'CURRENT BEAT (PRESERVE EVERY FACT AND NAME, EXPAND COHESIVELY):\n"{current_beat}"\n\n'
        f'NEXT BEAT (do NOT spoil or duplicate upcoming points):\n"{next_beat or "(end of scene)"}"\n\n'
        f"{context_line}"
        f"Language: {canonical_lang}\n"
        f"Tone: {tone}\n"
        f"Calibration: {wpm} WPM — add approximately {add_words} spoken words (~{add_secs:.1f}s) "
        f"so the expanded beat totals {min_total}-{max_total} spoken words.\n\n"
        "RULES:\n"
        "1. Keep every original fact, name, and date from CURRENT BEAT.\n"
        "2. Write spoken-first human storytelling with conversational contractions, varied sentence rhythm, "
        "and vivid connective tissue (never stiff textbook prose or filler clichés).\n"
        "3. You may place at most one natural '<short pause>' or '<breath>' cue where it aids human cadence.\n"
        "4. Never refer to drawings, panels, or whiteboards.\n"
        f"5. Return ONLY the expanded beat text in {canonical_lang}. No quotes, labels, or markdown.\n"
    )

    try:
        gen_cfg = registry.build_generate_content_config(
            model_id=eff_model,
            thinking_level=eff_thinking,
        )
        response = active_client.models.generate_content(
            model=eff_model,
            contents=prompt,
            config=gen_cfg,
        )
        _record_refiner_usage(eff_model, response, agent_name or "av_sync_filler", scene_id, subscene_id)
        expanded = _strip_wrapping_quotes(getattr(response, "text", "") or "")
        if not expanded:
            return current_beat
        logger.info(
            "Filler Narration (%s @ %d WPM): +%d target words (+%.1fs), %d -> %d words.",
            canonical_lang,
            wpm,
            add_words,
            add_secs,
            cur_words,
            len(expanded.split()),
        )
        return expanded
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("Filler narration generation failed (%s); keeping original beat.", exc)
        return current_beat


__all__ = [
    "DEFAULT_TARGET_WPM",
    "LANGUAGE_TARGET_WPM",
    "compute_target_word_bounds",
    "count_spoken_words",
    "generate_filler_narration",
    "get_calibrated_wpm",
    "refine_narration_tool_fn",
]
