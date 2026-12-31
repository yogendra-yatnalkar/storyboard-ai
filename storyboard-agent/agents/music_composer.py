"""MusicComposerAgent for Storyboard AI v2 (RV6 Code-Composed Studio Soundtracks, $0.00).

Real ADK 2.11 agent (``gemini-4-neon``, ``medium`` thinking, configurable) paired with a
zero-LLM deterministic soundtrack composer (``compose_procedural_soundtrack_for_plan``)
powered by ``tools.music_primitives`` (pure-NumPy acoustic/lo-fi DSP instruments:
Karplus-Strong plucked acoustic guitar/harp, warm felt/Rhodes chords, upright bass/cello pad,
soft brushed percussion, and warm stereo hall reverb).

Key invariants:
- Strictly ``$0.00`` media spend (replaces Lyria BGM by default when
  ``cfg.bgm.procedural_music_enabled=True`` and ``cfg.bgm.enabled=False``).
- Zero-LLM deterministic default avoids extra LLM token spend during automated pipeline
  runs while allowing optional Neon-authored custom musical scores when ``use_llm=True``.
- Automatically maps each chapter's ``music_mood`` (or inferred story atmosphere) across
  the 5 ``MOOD_PRESETS`` (``playful_anecdote``, ``curious_explainer``,
  ``dramatic_tension``, ``warm_uplifting``, ``rhythmic_poem``) with seamless crossfades.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from google.adk import Agent, Context
from pydantic import BaseModel, Field

from core.config import StoryboardConfig, get_default_config
from core.cost_engine import attribution_scope, get_current_ledger
from core.model_registry import get_model_registry
from core.run_context import get_current_config, get_current_run_context
from tools import utils
from tools.music_primitives import (
    MOOD_PRESETS,
    build_default_documentary_score,
    render_musical_score,
)

logger = logging.getLogger(__name__)

_VALID_MOODS = (
    "playful_anecdote",
    "curious_explainer",
    "dramatic_tension",
    "warm_uplifting",
    "rhythmic_poem",
)

_MOOD_KEYWORDS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("rhythmic_poem", re.compile(r"\b(poem|rhyme|rhythmic|verse|ballad|sing|song)\b", re.I)),
    ("playful_anecdote", re.compile(r"\b(playful|funny|humor|cafe|anecdote|coffee|hook|banter|quiz)\b", re.I)),
    ("dramatic_tension", re.compile(r"\b(crisis|shock|storm|war|battle|crash|tension|drama|panic|conflict)\b", re.I)),
    ("warm_uplifting", re.compile(r"\b(finale|takeaway|hope|future|uplift|victory|legacy|sunrise|warm|heart)\b", re.I)),
)


class MusicCompositionResult(BaseModel):
    """Structured outcome returned by ``MusicComposerAgent``."""

    status: str  # "success" | "skipped" | "error"
    audio_path: Optional[str] = None
    library_path: Optional[str] = None
    duration_sec: float = 0.0
    sample_rate: int = 44100
    channels: int = 2
    max_abs: float = 0.0
    rms_db: float = -60.0
    sections_rendered: int = 0
    chapter_moods: List[str] = Field(default_factory=list)
    score_spec: Dict[str, Any] = Field(default_factory=dict)
    used_llm: bool = False
    cost_usd: float = 0.0
    error: Optional[str] = None


def _resolve_cfg(config: Optional[StoryboardConfig] = None) -> StoryboardConfig:
    if config is not None:
        return config
    try:
        return get_current_config()
    except Exception:  # pylint: disable=broad-exception-caught
        return get_default_config()


def normalize_music_mood(raw_mood: Optional[str], fallback_text: str = "") -> str:
    """Resolve a mood string or scene description cleanly into a valid ``MOOD_PRESETS`` key."""
    candidate = str(raw_mood or "").strip().lower().replace("-", "_").replace(" ", "_")
    if candidate in MOOD_PRESETS or candidate in _VALID_MOODS:
        return candidate
    combined = f"{raw_mood or ''} {fallback_text or ''}".strip()
    for preset_name, pattern in _MOOD_KEYWORDS:
        if pattern.search(combined):
            return preset_name
    return "curious_explainer"


def extract_chapter_moods(
    scenes: Sequence[Dict[str, Any]],
    *,
    default_mood_hint: str = "",
) -> List[str]:
    """Derive one canonical ``MOOD_PRESETS`` entry per chapter from planned scenes."""
    if not scenes:
        return [normalize_music_mood(default_mood_hint)]
    moods: List[str] = []
    for idx, scene in enumerate(scenes):
        if not isinstance(scene, dict):
            moods.append("curious_explainer")
            continue
        explicit = scene.get("music_mood")
        subscenes = scene.get("subscenes") or []
        has_poem = any(
            isinstance(sub, dict) and str(sub.get("story_device") or "").lower() == "poem"
            for sub in subscenes
        )
        if explicit:
            moods.append(normalize_music_mood(str(explicit)))
        elif has_poem:
            moods.append("rhythmic_poem")
        else:
            scene_text = (
                f"{scene.get('title') or ''} {scene.get('synopsis') or ''} {default_mood_hint}"
            )
            inferred = normalize_music_mood(None, fallback_text=scene_text)
            if idx == 0 and inferred == "curious_explainer":
                inferred = "playful_anecdote"
            elif idx == len(scenes) - 1 and len(scenes) > 1 and inferred == "curious_explainer":
                inferred = "warm_uplifting"
            moods.append(inferred)
    return moods


def _extract_json_dict(raw_text: str) -> Optional[Dict[str, Any]]:
    text = (raw_text or "").strip()
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _compose_score_with_llm(
    chapter_moods: Sequence[str],
    duration_sec: float,
    title: str,
    cfg: StoryboardConfig,
    client: Any,
) -> Optional[Dict[str, Any]]:
    """Optionally ask ``gemini-4-neon`` (``medium``) to author a custom ``score_spec`` JSON."""
    if client is None:
        return None
    ledger = get_current_ledger()
    if ledger is not None and ledger.is_hard_cap_exceeded():
        return None

    model_id = cfg.models.director
    registry = get_model_registry()
    gen_cfg = registry.build_generate_content_config(
        model_id=model_id,
        thinking_level="medium",
        response_mime_type="application/json",
        temperature=0.45,
    )
    prompt = (
        "You are MusicComposerAgent (gemini-4-neon, medium thinking) for Storyboard AI v2.\n"
        f"Compose a warm, organic, purely instrumental documentary score JSON for '{title}'.\n"
        f"TOTAL DURATION: {duration_sec:.2f} seconds.\n"
        f"CHAPTER MOOD ARC: {json.dumps(list(chapter_moods))}\n"
        f"ALLOWED MOOD PRESETS: {json.dumps(sorted(MOOD_PRESETS.keys()))}\n"
        "Return STRICTLY valid JSON: "
        '{"title": "...", "bpm": 92, "sections": [{"mood": "...", "duration_sec": 20.0, '
        '"bpm": 92, "instruments": ["rhodes", "plucked", "bass", "percussion"]}]}.\n'
        "Keep instrumentation gentle and non-distracting under human speech."
    )
    try:
        with attribution_scope(agent_name="MusicComposerAgent"):
            resp = client.models.generate_content(
                model=model_id,
                contents=prompt,
                config=gen_cfg,
            )
        if ledger is not None and resp is not None:
            ledger.record_llm_usage(
                model_id=model_id,
                usage_metadata=getattr(resp, "usage_metadata", None),
                agent_name="MusicComposerAgent",
                metadata={"action": "compose_procedural_score"},
            )
        parsed = _extract_json_dict(getattr(resp, "text", "") or "")
        if parsed and isinstance(parsed.get("sections"), list) and parsed["sections"]:
            return parsed
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("[MusicComposerAgent] LLM score authoring fell back cleanly: %s", exc)
    return None


def compose_procedural_soundtrack_for_plan(
    scenes: Sequence[Dict[str, Any]],
    duration_sec: float,
    output_path: Optional[str] = None,
    *,
    title: str = "documentary",
    default_mood_hint: str = "",
    save_to_library: bool = True,
    save_to_library_dir: Optional[str] = None,
    use_llm: bool = False,
    config: Optional[StoryboardConfig] = None,
    client: Any = None,
) -> MusicCompositionResult:
    """Compose and render a chapter-reactive ``$0.00`` studio WAV soundtrack via ``music_primitives``.

    Zero-LLM deterministic by default (``use_llm=False``) so pipeline runs incur ``$0.00``
    media spend and ``$0.00`` LLM spend; falls back seamlessly to deterministic composition
    even if ``use_llm=True`` encounters an error or invalid JSON.
    """
    cfg = _resolve_cfg(config)
    eff_duration = max(1.0, float(duration_sec))
    chapter_moods = extract_chapter_moods(scenes, default_mood_hint=default_mood_hint)

    run_ctx = get_current_run_context()
    work_dir = str(run_ctx.work_dir) if run_ctx is not None else utils.get_work_dir()
    os.makedirs(work_dir, exist_ok=True)
    target_path = str(
        Path(output_path) if output_path else Path(work_dir) / "procedural_soundtrack.wav"
    )

    eff_library_dir: Optional[str] = None
    if save_to_library:
        eff_library_dir = save_to_library_dir or str(
            getattr(cfg.bgm, "music_library_dir", "assets/bgm_library") or "assets/bgm_library"
        )

    used_llm = False
    score_spec: Optional[Dict[str, Any]] = None
    if use_llm:
        eff_client = client if client is not None else utils.get_genai_client()
        score_spec = _compose_score_with_llm(
            chapter_moods=chapter_moods,
            duration_sec=eff_duration,
            title=title,
            cfg=cfg,
            client=eff_client,
        )
        used_llm = score_spec is not None

    if score_spec is None:
        score_spec = build_default_documentary_score(
            chapter_moods=chapter_moods,
            duration_sec=eff_duration,
            title=title,
        )

    try:
        rendered = render_musical_score(
            score_spec=score_spec,
            duration_sec=eff_duration,
            output_path=target_path,
            save_to_library_dir=eff_library_dir,
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("[MusicComposerAgent] Procedural soundtrack render failed: %s", exc)
        return MusicCompositionResult(
            status="error",
            duration_sec=eff_duration,
            chapter_moods=chapter_moods,
            score_spec=score_spec,
            used_llm=used_llm,
            cost_usd=0.0,
            error=str(exc),
        )

    return MusicCompositionResult(
        status="success" if rendered.get("audio_path") else "error",
        audio_path=rendered.get("audio_path"),
        library_path=rendered.get("library_path"),
        duration_sec=float(rendered.get("duration_sec", eff_duration)),
        sample_rate=int(rendered.get("sample_rate", 44100)),
        channels=int(rendered.get("channels", 2)),
        max_abs=float(rendered.get("max_abs", 0.0)),
        rms_db=float(rendered.get("rms_db", -60.0)),
        sections_rendered=int(rendered.get("sections_rendered", len(chapter_moods))),
        chapter_moods=chapter_moods,
        score_spec=score_spec,
        used_llm=used_llm,
        cost_usd=0.0,
    )


def compose_soundtrack_tool(
    tool_context: Context,
    duration_sec: float,
    output_path: str = "",
    save_to_library: bool = True,
    use_llm: bool = False,
) -> str:
    """ADK tool composing and rendering a chapter-reactive ``$0.00`` procedural WAV soundtrack."""
    state = getattr(tool_context, "state", {}) or {}
    scenes = state.get("storyboard_script") or (state.get("production_plan") or {}).get("scenes") or []
    title = str(
        (state.get("production_plan") or {}).get("title")
        or state.get("story_topic")
        or "documentary"
    )
    mood_hint = str(state.get("bgm_mood_prompt") or "")

    with attribution_scope(agent_name="MusicComposerAgent"):
        res = compose_procedural_soundtrack_for_plan(
            scenes=scenes,
            duration_sec=float(duration_sec),
            output_path=output_path.strip() or None,
            title=title,
            default_mood_hint=mood_hint,
            save_to_library=save_to_library,
            use_llm=use_llm,
        )
    if res.audio_path:
        state["procedural_music_path"] = res.audio_path
        state["music_score_spec"] = res.score_spec
    return res.model_dump_json()


MUSIC_COMPOSER_INSTRUCTION = (
    "You are MusicComposerAgent (gemini-4-neon, medium thinking) for Storyboard AI v2 (RV6).\n"
    "MISSION: Compose warm, organic, strictly $0.00 procedural studio soundtracks tailored to "
    "each chapter's emotional arc (`playful_anecdote`, `curious_explainer`, `dramatic_tension`, "
    "`warm_uplifting`, `rhythmic_poem`) using `tools.music_primitives` (Karplus-Strong acoustic "
    "plucks, felt Rhodes chords, warm upright bass pad, soft brushed percussion, hall reverb).\n"
    "Invoke `compose_soundtrack_tool` to render the stereo 44.1 kHz WAV ready for ducked mixing."
)


def create_music_composer_agent(
    config: Optional[StoryboardConfig] = None,
    model: Optional[Any] = None,
) -> Agent:
    """Build the real ADK 2.11 ``MusicComposerAgent`` pinned to ``gemini-4-neon`` (``medium``)."""
    cfg = _resolve_cfg(config)
    registry = get_model_registry()
    model_id = cfg.models.director
    gen_cfg = registry.build_generate_content_config(
        model_id=model_id,
        thinking_level="medium",
        temperature=0.4,
    )
    return Agent(
        name="MusicComposerAgent",
        description=(
            "Code-composed studio soundtrack agent (gemini-4-neon medium with zero-LLM "
            "deterministic fallback). Renders $0.00 chapter-reactive acoustic/lo-fi WAV scores."
        ),
        model=model if model is not None else model_id,
        instruction=MUSIC_COMPOSER_INSTRUCTION,
        generate_content_config=gen_cfg,
        tools=[compose_soundtrack_tool],
    )


__all__ = [
    "MUSIC_COMPOSER_INSTRUCTION",
    "MusicCompositionResult",
    "compose_procedural_soundtrack_for_plan",
    "compose_soundtrack_tool",
    "create_music_composer_agent",
    "extract_chapter_moods",
    "normalize_music_mood",
]
