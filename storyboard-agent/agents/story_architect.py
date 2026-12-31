"""StoryArchitectAgent for Storyboard AI v2.

Runs on ``gemini-4-neon`` with ``thinking_level="xhigh"`` via ``ModelCapabilityRegistry``.
Responsibilities:
1. Inspects native PDFs (``NativeDocumentAttachment.to_genai_part()``) and local
   ``AssetManifest`` / folder inventories FIRST before ever touching web search.
2. Never blindly searches the web for private/personal/local subjects (e.g. a
   user's grandfather folder -> emits targeted clarifying questions instead of
   running web search).
3. Resolves target language dynamically from user instructions at runtime
   (default ``english``; NEVER hardcoded from config).
4. Enforces strict locks: verbatim scripts / news / autobiographies lock
   ``script_editable=False`` (100.0% exact word fidelity), and user-provided
   audio locks ``audio_locked=True``.
5. Produces a rich structured ``ProductionPlan`` JSON (clarifying questions,
   local vs. web asset plan, scenes/sub-scenes, selective colors, optional
   agent-decided ``text_callout``, ``use_prev_scene_ref``, ``execution_group``,
   and upfront itemized cost estimate).
6. Implements REAL multi-turn HITL revision (``revise_production_plan``) that
   genuinely mutates the plan JSON on user feedback and clarifying answers while
   honoring verbatim/audio locks.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Sequence

from google.adk import Agent, Context
from pydantic import BaseModel, Field

from core.config import StoryboardConfig, get_default_config, resolve_target_language
from core.cost_engine import attribution_scope, get_current_ledger
from core.ingestion import (
    IngestionRequest,
    IngestionResult,
    InputIngestionService,
    InputModality,
)
from core.model_registry import get_model_registry
from core.run_context import get_current_config, get_current_run_context
from tools import utils
from tools.adk_tools import (
    estimate_plan_cost,
    estimate_plan_cost_dict,
    fetch_url_context,
    google_search_grounding,
    ingest_inputs,
    inspect_local_asset,
)
from tools.story_planner_tool import (
    assert_verbatim_fidelity,
    partition_words_into_beats,
)

logger = logging.getLogger(__name__)

_PERSONAL_SUBJECT_RE = re.compile(
    r"\b(?:my|our)\s+(?:grandfather|grandpa|grandmother|grandma|dad|father|mom|mother|"
    r"family|sister|brother|uncle|aunt|son|daughter|wife|husband|partner|friend|wedding|"
    r"home|childhood|pet|dog|cat|startup|team|company|ancestors?|village|house)\b",
    re.IGNORECASE,
)

_PERSONAL_QUERY_TERMS = (
    "my ",
    "our ",
    "grandfather",
    "grandpa",
    "grandmother",
    "grandma",
    "family photo",
    "family album",
    "personal photo",
)

_STOP_WORDS = frozenset(
    {
        "the",
        "and",
        "part",
        "chapter",
        "there",
        "then",
        "when",
        "after",
        "before",
        "their",
        "these",
        "those",
        "with",
        "from",
        "into",
        "that",
        "this",
        "about",
        "story",
        "video",
        "storyboard",
    }
)


# ---------------------------------------------------------------------------
# ProductionPlan Pydantic Schemas
# ---------------------------------------------------------------------------


class ClarifyingQuestion(BaseModel):
    """Structured question surfaced to the user at the HITL review gate."""

    id: str
    question: str
    default: str = ""
    options: List[str] = Field(default_factory=list)
    reason: str = ""


class AssetPlanItem(BaseModel):
    """Entry describing a local asset or planned web reference query."""

    source: str  # "local" | "web"
    name: str
    path_or_query: str
    modality: str = "image"
    scene_numbers: List[int] = Field(default_factory=list)
    notes: str = ""


class TextCalloutSpec(BaseModel):
    """Optional agent-decided panel typography callout (NEVER mandated on every panel)."""

    text: str
    subtitle: Optional[str] = None
    style: str = "card"
    color: str = "#C62828"
    placement_hint: str = "top"


class SubScenePlan(BaseModel):
    """Single panel beat inside a 3x2 or 2x2 storyboard scene."""

    subscene_number: int = Field(ge=1)
    narration: str
    visual_description: str
    speaker: str = "Host"
    voice_style: str = ""
    speaking_pace: str = "normal"
    story_device: str = "explainer"
    text_callout: Optional[TextCalloutSpec] = None
    is_motion_candidate: bool = False
    motion_prompt: str = ""
    audio_start_sec: Optional[float] = None
    audio_end_sec: Optional[float] = None
    voice_direction: str = ""
    vocal_cadence: str = ""

    def to_legacy_dict(self) -> Dict[str, Any]:
        """Convert to backward-compatible subscene dict consumed by Web Studio UI."""
        return {
            "subscene_number": self.subscene_number,
            "narration": self.narration,
            "visual_description": self.visual_description,
            "speaker": self.speaker,
            "voice_style": self.voice_style,
            "speaking_pace": self.speaking_pace,
            "story_device": self.story_device,
            "is_veo_candidate": self.is_motion_candidate,
            "is_motion_candidate": self.is_motion_candidate,
            "veo_motion_prompt": self.motion_prompt,
            "motion_prompt": self.motion_prompt,
            "text_callout": self.text_callout.model_dump() if self.text_callout else None,
            "audio_start_sec": self.audio_start_sec,
            "audio_end_sec": self.audio_end_sec,
            "voice_direction": self.voice_direction,
            "vocal_cadence": self.vocal_cadence,
        }


class ScenePlanItem(BaseModel):
    """One storyboard scene (typically rendered as a 2x2 or 3x2 2K grid)."""

    part_number: int = Field(ge=1)
    scene_id: str = ""
    title: str
    synopsis: str = ""
    execution_group: int = Field(default=1, ge=1)
    use_prev_scene_ref: bool = False
    music_mood: str = "curious_explainer"
    selective_colors: List[str] = Field(default_factory=lambda: ["crimson red", "warm gold"])
    search_queries: List[str] = Field(default_factory=list)
    local_asset_refs: List[str] = Field(default_factory=list)
    visual_style: str = ""
    visual_cues: str = ""
    voice_direction: str = ""
    vocal_cadence: str = ""
    subscenes: List[SubScenePlan] = Field(default_factory=list)

    def model_post_init(self, __context: Any) -> None:  # pylint: disable=arguments-differ
        if not self.scene_id:
            self.scene_id = f"part_{self.part_number}"

    def to_legacy_dict(self) -> Dict[str, Any]:
        """Convert to backward-compatible Part dict consumed by Web Studio UI."""
        return {
            "part_number": self.part_number,
            "scene_id": self.scene_id,
            "title": self.title,
            "synopsis": self.synopsis,
            "execution_group": self.execution_group,
            "use_prev_scene_ref": self.use_prev_scene_ref,
            "music_mood": self.music_mood,
            "selective_colors": list(self.selective_colors),
            "search_queries": list(self.search_queries),
            "local_asset_refs": list(self.local_asset_refs),
            "visual_style": self.visual_style,
            "visual_cues": self.visual_cues,
            "voice_direction": self.voice_direction,
            "vocal_cadence": self.vocal_cadence,
            "subscenes": [s.to_legacy_dict() for s in self.subscenes],
        }


class ColorBible(BaseModel):
    """Explicit 2-hex selective-color bible threaded across Nano Banana, SVG, Canvas 2D, and ASS."""

    primary_hex: str = "#C62828"
    primary_name: str = "Vermilion Crimson"
    secondary_hex: str = "#D4A017"
    secondary_name: str = "Warm Gold"


class ProductionPlan(BaseModel):
    """Complete pre-HITL and post-revision Storyboard AI v2 Production Plan."""

    title: str
    topic: str
    target_language: str = "english"
    script_editable: bool = True
    audio_locked: bool = False
    modality: str = InputModality.TEXT_TOPIC.value
    color_bible: ColorBible = Field(default_factory=ColorBible)
    bgm_mood_prompt: str = ""
    clarifying_questions: List[ClarifyingQuestion] = Field(default_factory=list)
    local_assets: List[AssetPlanItem] = Field(default_factory=list)
    web_references: List[AssetPlanItem] = Field(default_factory=list)
    native_document_paths: List[str] = Field(default_factory=list)
    master_audio_path: Optional[str] = None
    estimated_cost_usd: float = 0.0
    cost_breakdown: Dict[str, Any] = Field(default_factory=dict)
    scenes: List[ScenePlanItem] = Field(default_factory=list)
    revision_number: int = 0
    revision_notes: List[str] = Field(default_factory=list)

    def to_legacy_screenplay(self) -> List[Dict[str, Any]]:
        """Serialize scenes into the legacy ``storyboard_script`` list structure."""
        cb_dict = self.color_bible.model_dump(mode="json")
        out: List[Dict[str, Any]] = []
        for scene in self.scenes:
            sc_dict = scene.to_legacy_dict()
            sc_dict["color_bible"] = cb_dict
            out.append(sc_dict)
        return out

    def to_asset_plan_dict(self) -> Dict[str, Any]:
        """Serialize Local vs. Web Asset Plan summary for HITL review."""
        return {
            "local_assets": [item.model_dump() for item in self.local_assets],
            "web_references": [item.model_dump() for item in self.web_references],
            "local_count": len(self.local_assets),
            "web_count": len(self.web_references),
            "native_documents": list(self.native_document_paths),
        }


# ---------------------------------------------------------------------------
# Local-First & Privacy Policy Guards
# ---------------------------------------------------------------------------


def is_personal_or_local_subject(
    user_prompt: str,
    ingestion: Optional[IngestionResult] = None,
) -> bool:
    """Return True when the prompt refers to a private/personal/local subject.

    When True, StoryArchitect MUST inspect local assets first and ask clarifying
    questions instead of blindly searching the public web for personal photos.
    """
    prompt = (user_prompt or "").strip()
    if _PERSONAL_SUBJECT_RE.search(prompt):
        return True
    if ingestion is not None:
        has_local_assets = bool(
            ingestion.folder_inventories
            or ingestion.visual_references
            or ingestion.native_documents
            or ingestion.parsed_documents
        )
        if has_local_assets and any(
            kw in prompt.lower()
            for kw in ("folder", "photos", "pictures", "album", "our ", "my ", "family", "memoir")
        ):
            return True
    return False


_DURATION_MINUTES_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:-\s*)?(?:minutes?|mins?)\b",
    re.IGNORECASE,
)
_DURATION_SECONDS_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:-\s*)?(?:seconds?|secs?)\b",
    re.IGNORECASE,
)


def parse_requested_duration_minutes(user_prompt: str) -> Optional[float]:
    """Parse an explicit requested video duration (in minutes) from ``user_prompt``."""
    text = (user_prompt or "").strip()
    if not text:
        return None
    min_match = _DURATION_MINUTES_RE.search(text)
    if min_match:
        val = float(min_match.group(1))
        if val > 0.0:
            return round(val, 2)
    sec_match = _DURATION_SECONDS_RE.search(text)
    if sec_match:
        val_sec = float(sec_match.group(1))
        if val_sec >= 15.0:
            return round(val_sec / 60.0, 2)
    return None


def compute_target_scene_count(
    duration_minutes: float,
    *,
    panels_per_scene: int = 4,
    target_wpm: int = 112,
    words_per_panel: int = 29,
) -> tuple[int, int]:
    """Auto-size ``(scenes, total_panels)`` within ±15% at calm ``112 WPM``."""
    eff_panels = max(1, int(panels_per_scene))
    eff_wpm = max(60, int(target_wpm))
    eff_words = max(12, int(words_per_panel))
    sec_per_panel = (eff_words / float(eff_wpm)) * 60.0  # ~15.5s/panel at 112 WPM
    sec_per_scene = max(10.0, sec_per_panel * eff_panels)  # ~62s per 2x2 chapter
    raw_scenes = max(1, int(round((max(0.25, float(duration_minutes)) * 60.0) / sec_per_scene)))
    clamped_scenes = min(20, raw_scenes)
    return clamped_scenes, clamped_scenes * eff_panels


def _filter_blind_personal_queries(
    queries: Sequence[str],
    *,
    is_personal: bool,
) -> List[str]:
    cleaned: List[str] = []
    for raw in queries:
        query_str = str(raw).strip()
        if not query_str:
            continue
        low = query_str.lower()
        if is_personal and any(term in low for term in _PERSONAL_QUERY_TERMS):
            continue
        if query_str not in cleaned:
            cleaned.append(query_str)
    return cleaned


_DEVOTIONAL_HINT_RE = re.compile(
    r"\b(devotional|bhakti|krishna|vitthal|vithoba|pandharpur|ganesh|ganesha|ganpati|shiva|"
    r"mahadev|rama|ramayana|mahabharata|hanuman|gita|sant|tukaram|dnyaneshwar|abhang|"
    r"temple|diwali|shivaji|sai\s+baba|gurudev|ashram|vedic|upanishad)\b",
    re.IGNORECASE,
)
_MARITIME_SCI_HINT_RE = re.compile(
    r"\b(ocean|sea|compass|ship|voyage|sail|maritime|physics|quantum|space|orbit|cosmos)\b",
    re.IGNORECASE,
)


def default_color_bible_for_story(topic: str, target_language: str) -> ColorBible:
    """Derive a cohesive 2-hex Color Bible tailored to story subject & language."""
    low_lang = (target_language or "english").strip().lower()
    if low_lang in ("marathi", "hindi", "sanskrit", "gujarati") or _DEVOTIONAL_HINT_RE.search(topic or ""):
        return ColorBible(
            primary_hex="#E68A00",
            primary_name="Saffron Gold",
            secondary_hex="#C62828",
            secondary_name="Vermilion Crimson",
        )
    if _MARITIME_SCI_HINT_RE.search(topic or ""):
        return ColorBible(
            primary_hex="#1D4ED8",
            primary_name="Ocean Cobalt",
            secondary_hex="#C62828",
            secondary_name="Compass Crimson",
        )
    return ColorBible(
        primary_hex="#C62828",
        primary_name="Vermilion Crimson",
        secondary_hex="#D4A017",
        secondary_name="Warm Gold",
    )


def default_bgm_mood_prompt(topic: str, target_language: str) -> str:
    """Derive an evocative, non-intrusive instrumental BGM prompt tailored to the story."""
    low_lang = (target_language or "english").strip().lower()
    if _DEVOTIONAL_HINT_RE.search(topic or "") or low_lang in ("marathi", "hindi", "sanskrit"):
        return (
            "Soft serene Indian classical bansuri bamboo flute and gentle warm tanpura drone, "
            "devotional contemplative mood, slow tempo, strictly instrumental no vocals"
        )
    return (
        f"Gentle warm cinematic documentary strings and subtle acoustic plucking for {topic[:80]}, "
        "curious inspiring mood, strictly instrumental no vocals"
    )


def _parse_color_bible(raw: Any, *, fallback: ColorBible) -> ColorBible:
    if isinstance(raw, ColorBible):
        return raw
    if isinstance(raw, dict):
        p_hex = str(raw.get("primary_hex") or fallback.primary_hex).strip()
        s_hex = str(raw.get("secondary_hex") or fallback.secondary_hex).strip()
        if not p_hex.startswith("#"):
            p_hex = fallback.primary_hex
        if not s_hex.startswith("#"):
            s_hex = fallback.secondary_hex
        return ColorBible(
            primary_hex=p_hex,
            primary_name=str(raw.get("primary_name") or fallback.primary_name).strip(),
            secondary_hex=s_hex,
            secondary_name=str(raw.get("secondary_name") or fallback.secondary_name).strip(),
        )
    return fallback


def _extract_json_payload(raw_text: str) -> Any:
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty JSON response from StoryArchitect model.")
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    return json.loads(text)


def _resolve_effective_config(config: Optional[StoryboardConfig] = None) -> StoryboardConfig:
    if config is not None:
        return config
    try:
        return get_current_config()
    except Exception:  # pylint: disable=broad-exception-caught
        return get_default_config()


def _extract_entities_from_text(text: str, limit: int = 2) -> List[str]:
    words_cap = re.findall(r"\b[A-Z][a-zA-Z0-9]{3,}\b", text or "")
    entities: List[str] = []
    for word in words_cap:
        if word.lower() in _STOP_WORDS:
            continue
        if word not in entities:
            entities.append(word)
            if len(entities) >= limit:
                break
    return entities


def _record_story_architect_llm_usage(resp: Any, model_id: str, action: str) -> None:
    ledger = get_current_ledger()
    if ledger is None or resp is None:
        return
    grounding_meta = None
    candidates = getattr(resp, "candidates", None) or []
    if candidates:
        grounding_meta = getattr(candidates[0], "grounding_metadata", None)
    ledger.record_llm_usage(
        model_id=model_id,
        usage_metadata=getattr(resp, "usage_metadata", None),
        grounding_metadata=grounding_meta,
        agent_name="StoryArchitectAgent",
        metadata={"action": action},
    )


# ---------------------------------------------------------------------------
# Plan Construction Helpers (Local-First, Native PDF, Verbatim & Audio Locks)
# ---------------------------------------------------------------------------


def _build_local_asset_items(ingestion: IngestionResult) -> List[AssetPlanItem]:
    items: List[AssetPlanItem] = []
    seen: set[str] = set()
    for img_path in ingestion.visual_references:
        norm = os.path.abspath(img_path)
        if norm not in seen:
            seen.add(norm)
            items.append(
                AssetPlanItem(
                    source="local",
                    name=os.path.basename(norm),
                    path_or_query=norm,
                    modality="image",
                    notes="Local visual reference image",
                )
            )
    for pdf_doc in ingestion.native_documents:
        norm = os.path.abspath(pdf_doc.path)
        if norm not in seen:
            seen.add(norm)
            items.append(
                AssetPlanItem(
                    source="local",
                    name=pdf_doc.filename,
                    path_or_query=norm,
                    modality="pdf_native",
                    notes="Attached natively as application/pdf multimodal Part",
                )
            )
    for parsed_doc in ingestion.parsed_documents:
        norm = os.path.abspath(parsed_doc.path)
        if norm not in seen:
            seen.add(norm)
            items.append(
                AssetPlanItem(
                    source="local",
                    name=parsed_doc.filename,
                    path_or_query=norm,
                    modality="document",
                    notes=f"Parsed {parsed_doc.extension} document ({parsed_doc.char_count} chars)",
                )
            )
    if ingestion.audio is not None:
        norm = os.path.abspath(ingestion.audio.normalized_path)
        items.append(
            AssetPlanItem(
                source="local",
                name=os.path.basename(norm),
                path_or_query=norm,
                modality="audio",
                notes=f"Locked user audio ({ingestion.audio.duration_sec:.1f}s)",
            )
        )
    return items


def _build_default_clarifying_questions(
    ingestion: IngestionResult,
    personal_subject: bool,
) -> List[ClarifyingQuestion]:
    questions: List[ClarifyingQuestion] = []
    if personal_subject:
        if ingestion.visual_references:
            names = ", ".join(os.path.basename(p) for p in ingestion.visual_references[:5])
            questions.append(
                ClarifyingQuestion(
                    id="local_subject_mapping",
                    question=(
                        f"I found {len(ingestion.visual_references)} local photo(s) ({names}). "
                        "Which photos correspond to key people or moments, and should we rely exclusively "
                        "on your local photos without searching the web for personal portraits?"
                    ),
                    default="Use local photos exclusively for personal subjects",
                    options=[
                        "Use local photos exclusively",
                        "Use local photos + generic era backgrounds",
                    ],
                    reason="Personal/local subject detected; avoiding blind web search.",
                )
            )
        else:
            questions.append(
                ClarifyingQuestion(
                    id="missing_personal_assets",
                    question=(
                        "Your request references a personal subject, but no local portrait photos were "
                        "found yet. Would you like to provide a local folder/photos, or should we depict "
                        "the subject as an original stylized whiteboard illustration?"
                    ),
                    default="Stylized whiteboard illustration (no web portrait search)",
                    options=[
                        "I will provide local photos",
                        "Original stylized whiteboard illustration",
                    ],
                    reason="Avoids searching the public web for a private individual.",
                )
            )
    if ingestion.audio_locked and ingestion.audio is not None and not ingestion.audio.beats:
        questions.append(
            ClarifyingQuestion(
                id="audio_visual_style",
                question=(
                    "Your audio track is locked and will not be altered. Do you prefer chronological "
                    "literal illustrations matching each spoken sentence or symbolic whiteboard metaphors?"
                ),
                default="Chronological whiteboard illustrations",
                reason="Audio-locked visual direction confirmation.",
            )
        )
    return questions


def _assemble_multimodal_prompt(
    user_prompt: str,
    ingestion: IngestionResult,
    *,
    num_parts: Optional[int],
    research_notes: str,
    personal_subject: bool,
    cfg: StoryboardConfig,
    client: Any,
) -> List[Any]:
    grid_layout = getattr(cfg.image_gen, "grid_layout", None) or f"{cfg.image_gen.grid_cols}x{cfg.image_gen.grid_rows}"
    panels_per_scene = max(1, int(cfg.image_gen.panels_per_scene))
    target_wpm = int(getattr(cfg.tts, "target_wpm", 112) or 112)
    requested_dur_min = parse_requested_duration_minutes(user_prompt)
    if num_parts and num_parts > 0:
        parts_directive = f"Divide the narrative into exactly {num_parts} chronological scenes."
    elif requested_dur_min is not None:
        sized_scenes, sized_panels = compute_target_scene_count(
            requested_dur_min,
            panels_per_scene=panels_per_scene,
            target_wpm=target_wpm,
        )
        parts_directive = (
            f"TARGET DURATION & DEPTH SIZING ({requested_dur_min:g}-minute request): Auto-size "
            f"the narrative to {sized_scenes} chronological scenes ({sized_panels} panels) so "
            f"spoken runtime lands within ±15% of {requested_dur_min:g} minutes at calm "
            f"{target_wpm} WPM (~24-34 words/panel, ~15s/panel)."
        )
    else:
        parts_directive = (
            "TARGET DURATION & DEPTH SIZING: Dynamically determine the optimal number of "
            "chronological scenes (typically 2-4 scenes; if the user specifies a target length "
            f"such as 'detailed 10-minute video', auto-size chapters/panels within ±15% at calm "
            f"{target_wpm} WPM)."
        )
    personal_rule = (
        "CRITICAL LOCAL-FIRST PRIVACY RULE: This request involves a personal/local subject. "
        "Do NOT put personal names/relatives into search_queries. Reference local files in local_asset_refs "
        "and emit a clarifying question if mapping or photos are ambiguous."
        if personal_subject
        else (
            "For public/historical entities not covered by local assets, include up to 2 "
            "concise search_queries per scene."
        )
    )
    dual_voice_on = bool(getattr(cfg.tts, "dual_voice_enabled", True)) and ingestion.script_editable
    primary_spk = str(getattr(cfg.tts, "primary_speaker", "Host") or "Host")
    secondary_spk = str(getattr(cfg.tts, "secondary_speaker", "CoHost") or "CoHost")
    dual_voice_rule = (
        f"TWO-VOICE NATURAL DIALOGUE (ACTIVE): Alternate `{primary_spk}` (warm, unhurried cafe "
        f"storyteller) and `{secondary_spk}` (curious everyday friend asking ELI5 questions & "
        "dropping witty observations) naturally across beats! Populate per-beat `speaker`, "
        "`voice_style` (e.g. 'warm playful cafe storyteller', 'curious slightly baffled friend, "
        "relaxed pace', 'calm crystal-clear teacher', 'cheerful rhythmic poetic rhyme'), "
        "`speaking_pace` ('slow'|'normal'|'energetic'), and `story_device` "
        "('hook'|'anecdote'|'eli5_question'|'explainer'|'poem'|'takeaway')."
        if dual_voice_on
        else (
            f"SINGLE-VOICE DELIVERY: Use `speaker: \"{primary_spk}\"` with distinct per-beat "
            "`voice_style` and `speaking_pace` modulation."
        )
    )
    verbatim_rule = (
        "CRITICAL VERBATIM LOCK: script_editable=False. Preserve exact spoken text with zero edits."
        if not ingestion.script_editable
        else (
            "ZERO-JARGON 'CAFE FRIEND' & HUMAN STORYTELLING VARIETY:\n"
            "- NEVER assume the viewer knows technical terms (like 'foreign exchange market', "
            "'bid-ask spread', 'inflation', or 'central bank') — introduce EVERY new concept "
            "with a crisp 1-line everyday analogy first!\n"
            "- Weave in funny relatable anecdotes, natural 2-voice banter, and optional catchy "
            "4-line poems/rhymes (`story_device: 'poem'`) for memorable rules.\n"
            "- Keep narration calm, warm, spoken-first, and digestible at **24-34 conversational "
            "words per panel** (~12-16s spoken TTS at relaxed 0.88x cadence) using natural "
            "contractions and inline `<short pause>`, `<breath>`, `<chuckle>` cues — NEVER "
            "robotic textbook dumps!\n"
            "- CLOSE EVERY 'WHY NOT?' CAUSAL LOOP: Whenever contrasting competing options, "
            "policies, or regimes (e.g., Fixed Peg like UAE/HKD vs. Free Float like JPY/USD vs. "
            "Managed Float), ALWAYS explicitly explain the real-world trade-off AND answer why "
            "a country or actor cannot trivially adopt the alternative!"
        )
    )
    audio_rule = (
        "CRITICAL AUDIO LOCK: audio_locked=True. Align visual descriptions strictly to the locked audio beats."
        if ingestion.audio_locked
        else ""
    )
    non_english_rule = (
        f"CRITICAL LANGUAGE SPLIT RULE ({ingestion.target_language}): Write ALL `narration` beats "
        f"and `text_callout` texts in rich, warm, spoken-first {ingestion.target_language} "
        "(for Marathi/Hindi use authentic Devanagari script — never transliterated Roman text!), "
        "while keeping `visual_description`, `motion_prompt`, and `search_queries` in clear "
        "English for optimal Nano Banana / Omni / SAM 3 / reference image quality!"
        if ingestion.target_language.lower() != "english"
        else ""
    )
    default_cb = default_color_bible_for_story(user_prompt, ingestion.target_language)

    system_prompt = (
        "You are StoryArchitectAgent (gemini-4-neon, xhigh thinking) for Storyboard AI v2.\n"
        f"TARGET LANGUAGE: {ingestion.target_language}\n"
        f"MODALITY: {ingestion.modality.value}\n"
        f"{parts_directive}\n"
        f"{personal_rule}\n"
        f"{dual_voice_rule}\n"
        f"{verbatim_rule}\n"
        f"{audio_rule}\n"
        f"{non_english_rule}\n\n"
        "DESIGN GUIDELINES:\n"
        "- Full-bleed 16:9 widescreen whiteboard style: pure #FFFFFF canvas, crisp black marker ink, "
        "exact 2-color `color_bible` (primary_hex + secondary_hex), edge-to-edge landscape framing.\n"
        "- Choose a cohesive 2-hex `color_bible` matching the story (e.g. Saffron Gold #E68A00 + "
        "Vermilion Crimson #C62828 for Marathi/devotional stories; Ocean Cobalt #1D4ED8 + Compass "
        "Crimson #C62828 for maritime/science stories) and reuse those exact colors across scenes.\n"
        "- ZERO TEXT IN ARTWORK: Nano Banana generates 100% text-free whiteboard illustrations "
        "(NEVER ask for signs, banners, labels, dates, or words inside `visual_description`!). "
        "Keep the top 22% open #FFFFFF safe margin clean.\n"
        "- Decide per sub-scene whether a short `text_callout` (title, key date, or 2-4 word label "
        "in the target language) adds genuine storytelling punch — it will be rendered post-video "
        "at native 720p via 2x-supersampled pure-vector <svg> compositing in the top safe zone "
        "(optional; leave `text_callout: null` for most panels—NEVER force text onto every panel).\n"
        "- Decide `use_prev_scene_ref: true` when a scene requires tight visual continuity with the "
        "prior scene; otherwise set `use_prev_scene_ref: false` and assign shared `execution_group` "
        "integers for parallelizable scenes.\n"
        f"- Assign exactly {panels_per_scene} sub-scenes per scene ({grid_layout} full-bleed 16:9 grid).\n"
        "- MANDATORY GLUED OPENING HOOK: Scene 1 Panel 1 (`part_number: 1, subscene_number: 1`) "
        "MUST be an ultra-kinetic, vivid, action-oriented human/world scene (`is_motion_candidate: true`) "
        "with a compelling `motion_prompt` so the viewer is glued in the first 5 seconds! NEVER start "
        "Panel 1.1 with a static chart or dry textbook definition.\n"
        "- Set a concise, natural per-scene `voice_direction` (e.g. \"warm, curious human "
        "storyteller, unhurried cafe pacing\") AND per-scene `music_mood` from "
        "(`\"playful_anecdote\"`, `\"curious_explainer\"`, `\"dramatic_tension\"`, "
        "`\"warm_uplifting\"`, `\"rhythmic_poem\"`) to drive the $0.00 procedural soundtrack.\n"
        "- Include a brief instrumental `bgm_mood_prompt` matching the story's emotional atmosphere.\n"
        "- Keep Omni AI video ultra-lean: mark Panel 1.1 (`is_motion_candidate: true`) plus at most "
        "1-3 other true organic climax panels across the ENTIRE video (`<= 12%` of total panels); "
        "leave charts, diagrams, and calm beats `is_motion_candidate: false` for crisp Neon Canvas 2D.\n\n"
        f"LOCAL VISUAL REFERENCES AVAILABLE: {json.dumps(ingestion.visual_references)}\n"
        f"RESEARCH NOTES:\n{research_notes or 'None (local-first or self-contained).'}\n\n"
        "Return STRICTLY valid JSON matching this schema:\n"
        "{\n"
        '  "title": "Short movie title",\n'
        '  "color_bible": {\n'
        f'    "primary_hex": "{default_cb.primary_hex}",\n'
        f'    "primary_name": "{default_cb.primary_name}",\n'
        f'    "secondary_hex": "{default_cb.secondary_hex}",\n'
        f'    "secondary_name": "{default_cb.secondary_name}"\n'
        "  },\n"
        '  "bgm_mood_prompt": "Gentle instrumental background score matching the story mood",\n'
        '  "clarifying_questions": [{"id": "q1", "question": "...", "default": "...", "options": []}],\n'
        '  "scenes": [\n'
        "    {\n"
        '      "part_number": 1,\n'
        '      "title": "Scene title",\n'
        '      "synopsis": "Concise summary",\n'
        '      "execution_group": 1,\n'
        '      "use_prev_scene_ref": false,\n'
        '      "music_mood": "playful_anecdote",\n'
        f'      "selective_colors": ["{default_cb.primary_name}", "{default_cb.secondary_name}"],\n'
        '      "search_queries": [],\n'
        '      "local_asset_refs": [],\n'
        '      "visual_cues": "Clear negative space, whiteboard ink",\n'
        '      "voice_direction": "warm, unhurried cafe storyteller, conversational pacing",\n'
        '      "subscenes": [\n'
        "        {\n"
        '          "subscene_number": 1,\n'
        '          "speaker": "Host",\n'
        '          "voice_style": "warm, playful, unhurried cafe storyteller",\n'
        '          "speaking_pace": "normal",\n'
        '          "story_device": "hook",\n'
        '          "narration": "...",\n'
        '          "visual_description": "...",\n'
        '          "text_callout": null,\n'
        '          "is_motion_candidate": true,\n'
        '          "motion_prompt": ""\n'
        "        }\n"
        "      ]\n"
        "    }\n"
        "  ]\n"
        "}\n"
    )

    # Uses IngestionResult.build_gemini_contents so PDFs are passed NATIVELY via to_genai_part()
    contents = ingestion.build_gemini_contents(instruction=system_prompt, client=client)
    if user_prompt and not ingestion.user_prompt:
        contents.append(f"User Request:\n{user_prompt}")
    return contents


def _build_locked_scenes_deterministic(
    user_prompt: str,
    ingestion: IngestionResult,
    num_parts: Optional[int],
    personal_subject: bool,
    panels_per_scene: int = 4,
) -> List[ScenePlanItem]:
    """Deterministic fallback/enforcer for verbatim scripts, locked audio, or offline planning."""
    local_refs = list(ingestion.visual_references[:3])
    eff_panels = max(1, int(panels_per_scene))

    # Locked audio beats take precedence when present
    if ingestion.audio_locked and ingestion.audio is not None and ingestion.audio.beats:
        beats = list(ingestion.audio.beats)
        scene_count = max(1, (len(beats) + eff_panels - 1) // eff_panels)
        scenes: List[ScenePlanItem] = []
        for s_idx in range(scene_count):
            chunk = beats[s_idx * eff_panels : (s_idx + 1) * eff_panels]
            subscenes = [
                SubScenePlan(
                    subscene_number=idx,
                    narration=beat.text,
                    visual_description=(
                        f"Clean whiteboard marker illustration depicting: {beat.text[:140]}"
                    ),
                    text_callout=(
                        TextCalloutSpec(text=f"Chapter {s_idx + 1}", style="banner")
                        if s_idx == 0 and idx == 1
                        else None
                    ),
                    audio_start_sec=beat.start_sec,
                    audio_end_sec=beat.end_sec,
                )
                for idx, beat in enumerate(chunk, start=1)
            ]
            scenes.append(
                ScenePlanItem(
                    part_number=s_idx + 1,
                    title=f"Scene {s_idx + 1}",
                    synopsis=f"Audio-locked storyboard scene {s_idx + 1}",
                    execution_group=1 if s_idx == 0 else s_idx + 1,
                    use_prev_scene_ref=s_idx > 0,
                    local_asset_refs=local_refs,
                    search_queries=[],
                    subscenes=subscenes,
                )
            )
        return scenes

    # Verbatim script partitioning with mathematical 100.0% word fidelity
    if not ingestion.script_editable:
        source_text = (ingestion.verbatim_text or user_prompt or "").strip()
        words = source_text.split()
        total_words = len(words)
        eff_parts = (
            num_parts
            if num_parts and num_parts > 0
            else max(1, (total_words + 89) // 90)
        )
        chunk_size = max(1, total_words // eff_parts)
        scenes = []
        cursor = 0
        all_beats: List[str] = []
        for p_idx in range(1, eff_parts + 1):
            part_words = words[cursor:] if p_idx == eff_parts else words[cursor : cursor + chunk_size]
            cursor += len(part_words)
            part_text = " ".join(part_words)
            beats = partition_words_into_beats(part_text, target_panels=eff_panels)
            all_beats.extend(beats)
            queries = [] if personal_subject else _extract_entities_from_text(part_text, limit=2)
            subscenes = [
                SubScenePlan(
                    subscene_number=s_num,
                    narration=beat,
                    visual_description=f"Whiteboard selective-color panel illustrating: {beat[:120]}",
                    text_callout=None,
                )
                for s_num, beat in enumerate(beats, start=1)
            ]
            scenes.append(
                ScenePlanItem(
                    part_number=p_idx,
                    title=f"Part {p_idx}",
                    synopsis=f"Verbatim section {p_idx}",
                    execution_group=p_idx,
                    use_prev_scene_ref=p_idx > 1,
                    local_asset_refs=local_refs,
                    search_queries=queries,
                    subscenes=subscenes,
                )
            )
        if source_text:
            assert_verbatim_fidelity(source_text, all_beats, context="story_architect_verbatim")
        return scenes

    # Creative default structure (offline / fallback) with RV6 Opening Hook + Dual-Voice Dialogue
    eff_parts = num_parts if num_parts and num_parts > 0 else 2
    topic_label = (user_prompt or "Storyboard Chronicle").strip()[:60]
    queries = [] if personal_subject else _extract_entities_from_text(user_prompt, limit=2)
    scenes = []
    mood_cycle = ("playful_anecdote", "curious_explainer", "dramatic_tension", "warm_uplifting")
    for p_idx in range(1, eff_parts + 1):
        subscenes = []
        for s_num in range(1, eff_panels + 1):
            is_opening_hook = p_idx == 1 and s_num == 1
            is_cohost = (s_num % 2) == 0
            speaker = "CoHost" if is_cohost else "Host"
            voice_style = (
                "warm, playful, unhurried cafe storyteller"
                if is_opening_hook
                else (
                    "curious, relatable everyday friend, relaxed pace"
                    if is_cohost
                    else "calm, slow, crystal-clear reassuring teacher"
                )
            )
            device = "hook" if is_opening_hook else ("eli5_question" if is_cohost else "explainer")
            subscenes.append(
                SubScenePlan(
                    subscene_number=s_num,
                    speaker=speaker,
                    voice_style=voice_style,
                    speaking_pace="normal" if is_opening_hook else "slow",
                    story_device=device,
                    narration=f"{topic_label}: Chapter {p_idx}, beat {s_num} unfolding in vivid detail.",
                    visual_description=(
                        f"Dramatic bustling opening whiteboard scene illustrating {topic_label} in action."
                        if is_opening_hook
                        else (
                            f"Whiteboard ink drawing with selective crimson accents for {topic_label}, "
                            f"chapter {p_idx}, panel {s_num}."
                        )
                    ),
                    text_callout=(
                        TextCalloutSpec(text=topic_label[:36].upper(), style="banner")
                        if is_opening_hook
                        else None
                    ),
                    is_motion_candidate=is_opening_hook,
                    motion_prompt=(
                        f"Sweeping lively whiteboard opening hook motion for {topic_label}"
                        if is_opening_hook
                        else ""
                    ),
                )
            )
        scenes.append(
            ScenePlanItem(
                part_number=p_idx,
                title=f"Chapter {p_idx}: {topic_label[:30]}",
                synopsis=f"Narrative progression for chapter {p_idx}.",
                execution_group=1 if p_idx <= 2 else p_idx,
                use_prev_scene_ref=p_idx > 1,
                music_mood=mood_cycle[(p_idx - 1) % len(mood_cycle)],
                local_asset_refs=local_refs,
                search_queries=[] if personal_subject else queries,
                subscenes=subscenes,
            )
        )
    return scenes


def _enforce_verbatim_onto_scenes(
    scenes: List[ScenePlanItem],
    verbatim_text: str,
) -> List[ScenePlanItem]:
    """Guarantees 100.0% exact word fidelity across all subscenes when script_editable=False."""
    all_narrations = [sub.narration for scene in scenes for sub in scene.subscenes]
    try:
        assert_verbatim_fidelity(verbatim_text, all_narrations, context="story_architect_llm")
        return scenes
    except ValueError:
        total_panels = max(1, sum(len(s.subscenes) for s in scenes))
        exact_beats = partition_words_into_beats(verbatim_text, target_panels=total_panels)
        idx = 0
        for scene in scenes:
            for sub in scene.subscenes:
                if idx < len(exact_beats):
                    sub.narration = exact_beats[idx]
                    idx += 1
                else:
                    sub.narration = ""
        assert_verbatim_fidelity(
            verbatim_text,
            [sub.narration for scene in scenes for sub in scene.subscenes],
            context="story_architect_reconciled",
        )
        return scenes


def _parse_scenes_from_raw(
    raw_scenes: Sequence[Dict[str, Any]],
    *,
    personal_subject: bool,
    local_visual_refs: Sequence[str],
) -> List[ScenePlanItem]:
    parsed: List[ScenePlanItem] = []
    for idx, item in enumerate(raw_scenes, start=1):
        p_num = int(item.get("part_number") or idx)
        raw_subs = item.get("subscenes") or []
        subscenes: List[SubScenePlan] = []
        for s_idx, sub in enumerate(raw_subs, start=1):
            callout_raw = sub.get("text_callout")
            callout = None
            if isinstance(callout_raw, dict) and callout_raw.get("text"):
                callout = TextCalloutSpec.model_validate(callout_raw)
            elif isinstance(callout_raw, str) and callout_raw.strip():
                callout = TextCalloutSpec(text=callout_raw.strip())
            subscenes.append(
                SubScenePlan(
                    subscene_number=int(sub.get("subscene_number") or s_idx),
                    narration=str(sub.get("narration") or "").strip(),
                    visual_description=str(sub.get("visual_description") or "").strip(),
                    speaker=str(sub.get("speaker") or "Host").strip() or "Host",
                    voice_style=str(sub.get("voice_style") or "").strip(),
                    speaking_pace=str(sub.get("speaking_pace") or "normal").strip() or "normal",
                    story_device=str(sub.get("story_device") or "explainer").strip() or "explainer",
                    text_callout=callout,
                    is_motion_candidate=bool(
                        sub.get("is_motion_candidate", sub.get("is_veo_candidate", False))
                    ),
                    motion_prompt=str(
                        sub.get("motion_prompt") or sub.get("veo_motion_prompt") or ""
                    ).strip(),
                    audio_start_sec=sub.get("audio_start_sec"),
                    audio_end_sec=sub.get("audio_end_sec"),
                    voice_direction=str(sub.get("voice_direction") or ""),
                    vocal_cadence=str(sub.get("vocal_cadence") or ""),
                )
            )

        queries = _filter_blind_personal_queries(
            item.get("search_queries") or [],
            is_personal=personal_subject,
        )
        l_refs = [str(p) for p in (item.get("local_asset_refs") or []) if p]
        if not l_refs and personal_subject and local_visual_refs:
            l_refs = list(local_visual_refs[:3])

        parsed.append(
            ScenePlanItem(
                part_number=p_num,
                scene_id=str(item.get("scene_id") or f"part_{p_num}"),
                title=str(item.get("title") or f"Scene {p_num}"),
                synopsis=str(item.get("synopsis") or ""),
                execution_group=max(1, int(item.get("execution_group") or p_num)),
                use_prev_scene_ref=bool(item.get("use_prev_scene_ref", p_num > 1)),
                music_mood=str(item.get("music_mood") or "curious_explainer").strip() or "curious_explainer",
                selective_colors=list(item.get("selective_colors") or ["crimson red", "warm gold"]),
                search_queries=queries,
                local_asset_refs=l_refs,
                visual_style=str(item.get("visual_style") or ""),
                visual_cues=str(item.get("visual_cues") or ""),
                voice_direction=str(item.get("voice_direction") or ""),
                vocal_cadence=str(item.get("vocal_cadence") or ""),
                subscenes=subscenes,
            )
        )
    return parsed


# ---------------------------------------------------------------------------
# Primary Entrypoints: Build & Revise ProductionPlan
# ---------------------------------------------------------------------------


def build_story_architect_plan(
    user_prompt: str,
    *,
    file_paths: Optional[Sequence[str]] = None,
    folder_paths: Optional[Sequence[str]] = None,
    num_parts: Optional[int] = None,
    script_editable: Optional[bool] = None,
    audio_locked: Optional[bool] = None,
    explicit_language: Optional[str] = None,
    research_notes: str = "",
    ingestion_result: Optional[IngestionResult] = None,
    config: Optional[StoryboardConfig] = None,
    client: Any = None,
) -> ProductionPlan:
    """Architect a complete ``ProductionPlan`` using ``gemini-4-neon`` (``xhigh`` thinking).

    Enforces:
    - Local asset & native PDF inspection FIRST.
    - No blind web searches for private/personal subjects.
    - Dynamic runtime target language resolution (default ``english``).
    - Strict ``script_editable=False`` verbatim fidelity and ``audio_locked=True``.
    - Upfront itemized cost estimate before HITL review.
    """
    cfg = _resolve_effective_config(config)
    run_ctx = get_current_run_context()
    work_dir = str(run_ctx.work_dir) if run_ctx is not None else utils.get_work_dir()

    if ingestion_result is None:
        req = IngestionRequest(
            user_prompt=user_prompt,
            file_paths=list(file_paths or []),
            folder_paths=list(folder_paths or []),
            script_editable=script_editable,
            audio_locked=audio_locked,
            explicit_language=explicit_language,
            work_dir=work_dir,
        )
        ingestion_result = InputIngestionService(default_work_dir=work_dir).ingest(req)

    target_language = resolve_target_language(
        user_instruction=user_prompt,
        explicit_target=explicit_language or ingestion_result.target_language,
        default_language=cfg.language.default_language,
    )
    eff_script_editable = (
        ingestion_result.script_editable if script_editable is None else bool(script_editable)
    )
    eff_audio_locked = (
        ingestion_result.audio_locked if audio_locked is None else bool(audio_locked)
    )
    personal_subject = is_personal_or_local_subject(user_prompt, ingestion_result)
    eff_num_parts = num_parts
    if eff_num_parts is None and eff_script_editable and not eff_audio_locked:
        req_dur = parse_requested_duration_minutes(user_prompt)
        if req_dur is not None:
            eff_num_parts, _ = compute_target_scene_count(
                req_dur,
                panels_per_scene=cfg.image_gen.panels_per_scene,
                target_wpm=int(getattr(cfg.tts, "target_wpm", 112) or 112),
            )

    eff_client = client if client is not None else utils.get_genai_client()
    model_id = cfg.models.director
    thinking_level = cfg.models.director_thinking_level
    registry = get_model_registry()

    title = (user_prompt or "Storyboard AI").strip()[:72]
    color_bible = default_color_bible_for_story(user_prompt, target_language)
    bgm_mood_prompt = default_bgm_mood_prompt(user_prompt, target_language)
    questions: List[ClarifyingQuestion] = []
    scenes: List[ScenePlanItem] = []

    if eff_client is not None:
        with attribution_scope(agent_name="StoryArchitectAgent"):
            contents = _assemble_multimodal_prompt(
                user_prompt=user_prompt,
                ingestion=ingestion_result,
                num_parts=num_parts,
                research_notes=research_notes,
                personal_subject=personal_subject,
                cfg=cfg,
                client=eff_client,
            )
            gen_cfg = registry.build_generate_content_config(
                model_id=model_id,
                thinking_level=thinking_level,
                response_mime_type="application/json",
                temperature=0.35,
            )
            try:
                resp = eff_client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=gen_cfg,
                )
                _record_story_architect_llm_usage(resp, model_id=model_id, action="plan")
                payload = _extract_json_payload(getattr(resp, "text", "") or "")
                if isinstance(payload, list):
                    raw_scenes = payload
                elif isinstance(payload, dict):
                    title = str(payload.get("title") or title)
                    if payload.get("color_bible"):
                        color_bible = _parse_color_bible(payload["color_bible"], fallback=color_bible)
                    if payload.get("bgm_mood_prompt"):
                        bgm_mood_prompt = str(payload["bgm_mood_prompt"]).strip()
                    raw_scenes = payload.get("scenes") or payload.get("parts") or []
                    for idx, q_item in enumerate(payload.get("clarifying_questions") or [], start=1):
                        if isinstance(q_item, str) and q_item.strip():
                            questions.append(ClarifyingQuestion(id=f"q_{idx}", question=q_item.strip()))
                        elif isinstance(q_item, dict) and q_item.get("question"):
                            questions.append(
                                ClarifyingQuestion(
                                    id=str(q_item.get("id") or f"q_{idx}"),
                                    question=str(q_item["question"]).strip(),
                                    default=str(q_item.get("default") or ""),
                                    options=list(q_item.get("options") or []),
                                    reason=str(q_item.get("reason") or ""),
                                )
                            )
                else:
                    raw_scenes = []
                if raw_scenes:
                    scenes = _parse_scenes_from_raw(
                        raw_scenes,
                        personal_subject=personal_subject,
                        local_visual_refs=ingestion_result.visual_references,
                    )
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.warning("StoryArchitect LLM planning fell back to deterministic builder: %s", exc)

    if not scenes:
        scenes = _build_locked_scenes_deterministic(
            user_prompt=user_prompt,
            ingestion=ingestion_result,
            num_parts=eff_num_parts,
            personal_subject=personal_subject,
            panels_per_scene=cfg.image_gen.panels_per_scene,
        )

    # Enforce strict verbatim word preservation when script_editable=False
    if not eff_script_editable:
        verbatim_source = (ingestion_result.verbatim_text or user_prompt or "").strip()
        if verbatim_source:
            scenes = _enforce_verbatim_onto_scenes(scenes, verbatim_source)

    # Ensure personal/local subjects always get clarifying questions if model didn't emit any
    if not questions:
        questions = _build_default_clarifying_questions(
            ingestion=ingestion_result,
            personal_subject=personal_subject,
        )

    local_items = _build_local_asset_items(ingestion_result)
    web_items: List[AssetPlanItem] = []
    for scene in scenes:
        for query in scene.search_queries:
            web_items.append(
                AssetPlanItem(
                    source="web",
                    name=query,
                    path_or_query=query,
                    modality="image",
                    scene_numbers=[scene.part_number],
                    notes="Free contact-sheet reference search",
                )
            )

    subscenes_per_scene = max(
        1,
        max((len(s.subscenes) for s in scenes), default=cfg.image_gen.panels_per_scene),
    )
    cost_est = estimate_plan_cost_dict(
        num_scenes=len(scenes),
        subscenes_per_scene=subscenes_per_scene,
        config=cfg,
        video_clip_count=sum(1 for s in scenes for sub in s.subscenes if sub.is_motion_candidate),
    )

    return ProductionPlan(
        title=title,
        topic=user_prompt,
        target_language=target_language,
        script_editable=eff_script_editable,
        audio_locked=eff_audio_locked,
        modality=ingestion_result.modality.value,
        color_bible=color_bible,
        bgm_mood_prompt=bgm_mood_prompt,
        clarifying_questions=questions,
        local_assets=local_items,
        web_references=web_items,
        native_document_paths=[doc.path for doc in ingestion_result.native_documents],
        master_audio_path=(
            ingestion_result.audio.normalized_path if ingestion_result.audio is not None else None
        ),
        estimated_cost_usd=float(cost_est["estimated_total_usd"]),
        cost_breakdown=cost_est,
        scenes=scenes,
        revision_number=0,
        revision_notes=[],
    )


def _apply_deterministic_revision(
    plan: ProductionPlan,
    feedback: str,
    answers: Optional[Dict[str, str]] = None,
) -> ProductionPlan:
    """Applies clean deterministic structural mutations when offline or fallback is needed."""
    updated = plan.model_copy(deep=True)
    low = (feedback or "").lower()

    # Dynamic language change requested during HITL review
    inferred_lang = resolve_target_language(user_instruction=feedback, default_language="")
    if inferred_lang:
        updated.target_language = inferred_lang

    # Selective color update if mentioned in feedback
    color_matches = re.findall(
        r"\b(cobalt blue|royal blue|emerald green|crimson red|amber gold|saffron|teal|indigo|purple|orange)\b",
        low,
    )
    if color_matches:
        for scene in updated.scenes:
            scene.selective_colors = list(dict.fromkeys(color_matches))

    # Apply feedback to scene cues / synopsis and answers to clarifying questions
    note_summary = feedback.strip()
    if answers:
        ans_str = "; ".join(f"{k}={v}" for k, v in answers.items() if str(v).strip())
        if ans_str:
            note_summary = f"{note_summary} | Answers: {ans_str}".strip(" |")

    if updated.scenes and note_summary:
        # Target specific scene if mentioned ("part 2", "scene 2"), otherwise scene 1
        part_match = re.search(r"\b(?:part|scene)\s*(\d+)\b", low)
        target_idx = 0
        if part_match:
            req_num = int(part_match.group(1))
            for idx, scene_item in enumerate(updated.scenes):
                if scene_item.part_number == req_num:
                    target_idx = idx
                    break
        target_scene = updated.scenes[target_idx]
        target_scene.visual_cues = (
            f"{target_scene.visual_cues}; Revision: {note_summary}".strip("; ")
        )
        if not target_scene.title.endswith(")") and "rename" not in low:
            target_scene.synopsis = f"{target_scene.synopsis} [Revised: {note_summary[:120]}]".strip()

    # Clear answered clarifying questions
    if answers:
        answered_ids = {k for k, v in answers.items() if str(v).strip()}
        updated.clarifying_questions = [
            q for q in updated.clarifying_questions if q.id not in answered_ids
        ]

    return updated


def revise_production_plan(
    plan: ProductionPlan | Dict[str, Any],
    feedback: str,
    *,
    answers: Optional[Dict[str, str]] = None,
    config: Optional[StoryboardConfig] = None,
    client: Any = None,
) -> ProductionPlan:
    """REAL multi-turn HITL revision mutating the ``ProductionPlan`` JSON on human feedback.

    Uses ``gemini-4-neon`` (``xhigh`` thinking) to apply nuanced revisions to scenes,
    visual cues, selective colors, queries, callouts, and language while strictly
    preserving ``script_editable=False`` verbatim text and ``audio_locked=True``.
    """
    current = (
        plan if isinstance(plan, ProductionPlan) else ProductionPlan.model_validate(plan)
    )
    original_verbatim = (
        " ".join(sub.narration for sc in current.scenes for sub in sc.subscenes).strip()
        if not current.script_editable
        else ""
    )

    cfg = _resolve_effective_config(config)
    eff_client = client if client is not None else utils.get_genai_client()
    model_id = cfg.models.director
    # Incremental HITL revisions default to "high" thinking (Turn-1 architecture stays "xhigh")
    thinking_level = str(
        getattr(cfg.models, "director_revision_thinking_level", None) or "high"
    )
    registry = get_model_registry()
    personal_subject = is_personal_or_local_subject(current.topic)

    revised: Optional[ProductionPlan] = None
    if eff_client is not None:
        with attribution_scope(agent_name="StoryArchitectAgent"):
            prompt = (
                "You are StoryArchitectAgent revising an existing ProductionPlan JSON based on "
                "Human-in-the-Loop director feedback.\n"
                f"CURRENT PLAN JSON:\n{current.model_dump_json(indent=2)}\n\n"
                f"USER FEEDBACK:\n{feedback}\n\n"
                f"CLARIFYING QUESTION ANSWERS:\n{json.dumps(answers or {}, ensure_ascii=False)}\n\n"
                f"CONSTRAINTS:\n"
                f"- script_editable={current.script_editable} "
                "(if False, NEVER change a single word of any subscene narration!)\n"
                f"- audio_locked={current.audio_locked} "
                "(if True, NEVER change audio_start_sec/audio_end_sec or narration words!)\n"
                "- Remove clarifying questions that have been answered.\n"
                "- Return STRICTLY valid JSON for the updated ProductionPlan.\n"
            )
            gen_cfg = registry.build_generate_content_config(
                model_id=model_id,
                thinking_level=thinking_level,
                response_mime_type="application/json",
                temperature=0.3,
            )
            try:
                resp = eff_client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=gen_cfg,
                )
                _record_story_architect_llm_usage(resp, model_id=model_id, action="revise")
                payload = _extract_json_payload(getattr(resp, "text", "") or "")
                if isinstance(payload, dict) and payload.get("scenes"):
                    parsed_scenes = _parse_scenes_from_raw(
                        payload["scenes"],
                        personal_subject=personal_subject,
                        local_visual_refs=[item.path_or_query for item in current.local_assets],
                    )
                    revised = current.model_copy(deep=True)
                    revised.title = str(payload.get("title") or revised.title)
                    if payload.get("color_bible"):
                        revised.color_bible = _parse_color_bible(
                            payload["color_bible"], fallback=revised.color_bible
                        )
                    if payload.get("bgm_mood_prompt"):
                        revised.bgm_mood_prompt = str(payload["bgm_mood_prompt"]).strip()
                    if payload.get("target_language"):
                        revised.target_language = resolve_target_language(
                            explicit_target=str(payload["target_language"]),
                            default_language=revised.target_language,
                        )
                    revised.scenes = parsed_scenes
                    if "clarifying_questions" in payload:
                        revised.clarifying_questions = [
                            ClarifyingQuestion.model_validate(q)
                            if isinstance(q, dict)
                            else ClarifyingQuestion(id=f"q_{i}", question=str(q))
                            for i, q in enumerate(payload["clarifying_questions"], start=1)
                        ]
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.warning("LLM plan revision fell back to deterministic mutation: %s", exc)

    if revised is None:
        revised = _apply_deterministic_revision(current, feedback=feedback, answers=answers)

    # Re-enforce hard locks after revision
    revised.script_editable = current.script_editable
    revised.audio_locked = current.audio_locked
    if not revised.script_editable and original_verbatim:
        revised.scenes = _enforce_verbatim_onto_scenes(revised.scenes, original_verbatim)

    # Rebuild web reference index and recompute upfront cost estimate
    revised.web_references = [
        AssetPlanItem(
            source="web",
            name=query,
            path_or_query=query,
            modality="image",
            scene_numbers=[scene.part_number],
            notes="Free contact-sheet reference search",
        )
        for scene in revised.scenes
        for query in scene.search_queries
    ]
    revised.revision_number = current.revision_number + 1
    rev_note = feedback.strip() or json.dumps(answers or {}, ensure_ascii=False)
    revised.revision_notes = list(current.revision_notes) + [
        f"Rev #{revised.revision_number}: {rev_note}"
    ]

    subscenes_per_scene = max(1, max((len(s.subscenes) for s in revised.scenes), default=6))
    cost_est = estimate_plan_cost_dict(
        num_scenes=len(revised.scenes),
        subscenes_per_scene=subscenes_per_scene,
        config=cfg,
        video_clip_count=sum(1 for s in revised.scenes for sub in s.subscenes if sub.is_motion_candidate),
    )
    revised.estimated_cost_usd = float(cost_est["estimated_total_usd"])
    revised.cost_breakdown = cost_est
    return revised


def sync_plan_to_state(state: Dict[str, Any], plan: ProductionPlan) -> None:
    """Write ``ProductionPlan`` and backward-compatible keys into ADK session state."""
    state["production_plan"] = plan.model_dump(mode="json")
    state["storyboard_script"] = plan.to_legacy_screenplay()
    state["color_bible"] = plan.color_bible.model_dump(mode="json")
    state["bgm_mood_prompt"] = plan.bgm_mood_prompt
    state["story_topic"] = plan.topic
    state["target_language"] = plan.target_language
    state["script_editable"] = plan.script_editable
    state["audio_locked"] = plan.audio_locked
    state["verbatim_mode"] = not plan.script_editable
    state["clarifying_questions"] = [q.model_dump() for q in plan.clarifying_questions]
    state["asset_plan"] = plan.to_asset_plan_dict()
    state["estimated_cost_report"] = plan.cost_breakdown
    if plan.master_audio_path:
        state["master_audio_path"] = plan.master_audio_path


# ---------------------------------------------------------------------------
# ADK Tool Wrappers & Real ADK 2.11 StoryArchitectAgent Factory
# ---------------------------------------------------------------------------


def save_production_plan_tool(tool_context: Context, plan_json: str) -> str:
    """Validate and save a complete ``ProductionPlan`` JSON into session state for HITL review."""
    try:
        raw = _extract_json_payload(plan_json)
        plan = ProductionPlan.model_validate(raw)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        return json.dumps({"status": "ERROR", "error": f"Invalid ProductionPlan JSON: {exc}"})

    # Enforce personal-subject guard even when called directly by the LLM agent
    personal = is_personal_or_local_subject(plan.topic)
    if personal:
        for scene in plan.scenes:
            scene.search_queries = _filter_blind_personal_queries(
                scene.search_queries, is_personal=True
            )

    if plan.estimated_cost_usd <= 0 and plan.scenes:
        est = estimate_plan_cost_dict(
            num_scenes=len(plan.scenes),
            subscenes_per_scene=max(len(s.subscenes) for s in plan.scenes) or 6,
        )
        plan.estimated_cost_usd = float(est["estimated_total_usd"])
        plan.cost_breakdown = est

    sync_plan_to_state(tool_context.state, plan)
    return json.dumps(
        {
            "status": "SUCCESS",
            "title": plan.title,
            "target_language": plan.target_language,
            "scenes_count": len(plan.scenes),
            "clarifying_questions_count": len(plan.clarifying_questions),
            "estimated_cost_usd": plan.estimated_cost_usd,
        }
    )


def revise_production_plan_tool(
    tool_context: Context,
    feedback: str,
    answers_json: str = "{}",
) -> str:
    """Apply multi-turn HITL user feedback and clarifying answers to the active ProductionPlan."""
    raw_plan = tool_context.state.get("production_plan")
    if not raw_plan:
        return json.dumps({"status": "ERROR", "error": "No production_plan in session state."})
    try:
        answers = json.loads(answers_json) if answers_json.strip() else {}
    except ValueError:
        answers = {}
    revised = revise_production_plan(raw_plan, feedback=feedback, answers=answers)
    sync_plan_to_state(tool_context.state, revised)
    return json.dumps(
        {
            "status": "SUCCESS",
            "revision_number": revised.revision_number,
            "title": revised.title,
            "target_language": revised.target_language,
            "scenes_count": len(revised.scenes),
            "estimated_cost_usd": revised.estimated_cost_usd,
        }
    )


STORY_ARCHITECT_INSTRUCTION = (
    "You are StoryArchitectAgent (gemini-4-neon, xhigh thinking) for Storyboard AI v2 (RV7).\n"
    "WORKFLOW & HUMAN STORYTELLING INVARIANTS:\n"
    "1. ALWAYS call `ingest_inputs` and `inspect_local_asset` FIRST to catalog local folders, "
    "photos, audio tracks, and native PDFs (never lossily scrape PDFs).\n"
    "2. LOCAL-FIRST PRIVACY RULE: If the subject is personal/private/local (e.g. a user's "
    "grandfather, family album, or local folder), NEVER call `google_search_grounding` blindly "
    "for personal identities. Instead, inspect local assets and include clear `clarifying_questions`.\n"
    "3. Only call `google_search_grounding` or `fetch_url_context` for public/historical facts.\n"
    "4. Resolve `target_language` dynamically from user instructions (default `english`).\n"
    "5. Lock `script_editable=False` for verbatim scripts/autobiographies/news and "
    "`audio_locked=True` for user-provided audio.\n"
    "6. TARGET DURATION & DEPTH SIZING: Parse any requested length (e.g. 'detailed 10-minute video') "
    "and auto-size chapters/panels within ±15% at calm 112 WPM (~24-34 words/panel).\n"
    "7. MANDATORY GLUED OPENING HOOK: Scene 1 Panel 1 MUST be an ultra-kinetic, vivid, "
    "action-oriented scene (`is_motion_candidate=True`) with a strong `motion_prompt` so the "
    "viewer is hooked in the first 5 seconds.\n"
    "8. TWO-VOICE CAFE-FRIEND STORYTELLING & DEEP CAUSALITY: When `script_editable=True`, "
    "alternate `Host` and `CoHost` with explicit per-beat `voice_style` & `speaking_pace`; NEVER "
    "use unexplained jargon (explain every new concept with a crisp 1-line everyday analogy first!); "
    "weave relatable anecdotes, banter, and optional catchy 4-line poems/rhymes at calm 24-34 "
    "words/panel with `<short pause>`, `<breath>`, `<chuckle>` cues, and assign per-scene "
    "`music_mood`. CLOSE EVERY 'WHY NOT?' CAUSAL LOOP: whenever contrasting options (e.g., Fixed Peg "
    "like UAE/HKD vs. Free Float like JPY/USD vs. Managed Float), explicitly explain the trade-off "
    "and answer why a country cannot trivially adopt the alternative.\n"
    "9. STRICT HITL GATE: Call `estimate_plan_cost`, persist via `save_production_plan_tool`, "
    "and ALWAYS present the chapter outline, analogies, target duration, and upfront cost estimate "
    "for human approval before paid media (unless `--auto-approve` or explicit 'skip plan confirmation'); "
    "genuinely mutate the plan via `revise_production_plan_tool` on user feedback."
)


def create_story_architect_agent(
    config: Optional[StoryboardConfig] = None,
    model: Optional[Any] = None,
) -> Agent:
    """Build the real ADK 2.11 ``StoryArchitectAgent`` pinned to ``gemini-4-neon`` (``xhigh``)."""
    cfg = _resolve_effective_config(config)
    registry = get_model_registry()
    model_id = cfg.models.director
    gen_cfg = registry.build_generate_content_config(
        model_id=model_id,
        thinking_level=cfg.models.director_thinking_level,
        temperature=0.35,
    )
    return Agent(
        name="StoryArchitectAgent",
        description=(
            "Pre-HITL Story Architect (gemini-4-neon xhigh). Inspects local assets & native PDFs "
            "first, resolves language dynamically, enforces verbatim/audio locks, and handles "
            "multi-turn HITL plan revisions."
        ),
        model=model if model is not None else model_id,
        instruction=STORY_ARCHITECT_INSTRUCTION,
        generate_content_config=gen_cfg,
        tools=[
            ingest_inputs,
            inspect_local_asset,
            google_search_grounding,
            fetch_url_context,
            estimate_plan_cost,
            save_production_plan_tool,
            revise_production_plan_tool,
        ],
    )


__all__ = [
    "AssetPlanItem",
    "ClarifyingQuestion",
    "ColorBible",
    "ProductionPlan",
    "STORY_ARCHITECT_INSTRUCTION",
    "ScenePlanItem",
    "SubScenePlan",
    "TextCalloutSpec",
    "build_story_architect_plan",
    "compute_target_scene_count",
    "create_story_architect_agent",
    "default_bgm_mood_prompt",
    "default_color_bible_for_story",
    "is_personal_or_local_subject",
    "parse_requested_duration_minutes",
    "revise_production_plan",
    "revise_production_plan_tool",
    "save_production_plan_tool",
    "sync_plan_to_state",
]
