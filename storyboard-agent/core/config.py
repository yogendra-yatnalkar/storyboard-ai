"""Central Pydantic configuration system for Storyboard AI v2.

Resolution precedence (lowest to highest):
1. Pydantic field defaults
2. ``config/storyboard.yaml``
3. ``.env`` / environment variables
4. Runtime overrides

Language policy:
- Default language is ALWAYS English.
- Target language is NEVER hardcoded in ``config/storyboard.yaml``; it is
  resolved dynamically from user instructions or explicit runtime inputs.
"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Union

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.model_registry import ModelCapabilityRegistry, get_model_registry

_GRID_LAYOUT_DIMS: Dict[str, tuple[int, int, int]] = {
    "2x2": (2, 2, 4),
    "3x2": (2, 3, 6),
    "3x3": (3, 3, 9),
}

DEFAULT_WHITEBOARD_STYLE = (
    "Clean minimalist whiteboard marker drawing on pure white background, "
    "bold crisp black ink contours with tasteful selective color accents, "
    "zero muddy shading, zero cross-hatching, publication-grade storyboard art."
)


class LanguageConfig(BaseModel):
    """Language defaults. Target language MUST be resolved dynamically at runtime."""

    model_config = ConfigDict(extra="forbid")

    default_language: str = "english"

    @field_validator("default_language")
    @classmethod
    def _normalize_default_language(cls, value: str) -> str:
        cleaned = (value or "english").strip().lower()
        return cleaned or "english"


class ModelsConfig(BaseModel):
    """Model IDs and thinking levels for all Storyboard AI v2 roles."""

    director: str = "gemini-4-neon"
    director_thinking_level: str = "xhigh"
    director_revision_thinking_level: str = "high"
    subagent: str = "gemini-4-helium"
    subagent_thinking_level: str = "medium"
    vision_qa: str = "gemini-4-helium"
    vision_qa_thinking_level: str = "medium"
    reference_selector: str = "gemini-4-helium"
    reference_selector_thinking_level: str = "medium"
    translator: str = "gemini-4-helium"
    translator_thinking_level: str = "medium"
    deep_research: str = "deep-research-preview-04-2026"
    image_gen: str = "gemini-nano-banana-3"
    tts: str = "gemini-3.8-flash-tts"
    transcribe: str = "gemini-transcribe-1"
    video_gen: str = "gemini-omni-1.2-flash"
    bgm: str = "lyria-3.5"


class ImageGenConfig(BaseModel):
    """Storyboard grid image generation settings (default: full-bleed 2x2 16:9)."""

    resolution: Literal["1K", "2K", "4K", "8K"] = "2K"
    thinking_level: Literal["minimal", "low", "medium", "high"] = "minimal"
    aspect_ratio: str = "16:9"
    grid_layout: Literal["2x2", "3x2", "3x3"] = "2x2"
    grid_rows: int = Field(default=2, ge=1, le=4)
    grid_cols: int = Field(default=2, ge=1, le=4)
    panels_per_scene: int = Field(default=4, ge=1, le=16)
    proactive_svg_callouts: bool = True
    zero_text_in_image_gen: bool = True
    svg_overlay_stage: Literal["post_video", "pre_video"] = "post_video"
    defer_svg_to_master: bool = True
    style_preset: str = "whiteboard_selective_color"
    whiteboard_outline_style: str = DEFAULT_WHITEBOARD_STYLE

    @model_validator(mode="after")
    def _sync_grid_dimensions(self) -> "ImageGenConfig":
        rows, cols, panels = _GRID_LAYOUT_DIMS[self.grid_layout]
        if "grid_layout" in self.model_fields_set:
            if "grid_rows" not in self.model_fields_set:
                self.grid_rows = rows
            if "grid_cols" not in self.model_fields_set:
                self.grid_cols = cols
            if "panels_per_scene" not in self.model_fields_set:
                self.panels_per_scene = panels
        return self


class VideoGenConfig(BaseModel):
    """AI motion-video generation settings (selective hybrid default, <=1 call/sub-scene)."""

    enabled: bool = True
    provider: Literal["gemini_omni", "veo"] = "gemini_omni"
    resolution: Literal["360p", "720p"] = "360p"
    hero_resolution: Literal["720p", "360p"] = "720p"
    action_resolution: Literal["360p", "720p"] = "360p"
    upscale_to_720p: bool = True
    max_calls_per_subscene: int = Field(default=1, ge=0, le=1)
    max_omni_ratio: float = Field(default=0.12, ge=0.0, le=1.0)
    max_hero_clips_per_video: int = Field(default=2, ge=0, le=50)
    max_action_clips_per_video: int = Field(default=2, ge=0, le=50)
    guarantee_opening_hook_omni: bool = True
    scope: Literal[
        "agent_selective", "all_panels", "climax", "last_panel", "random_50", "none"
    ] = "agent_selective"
    mode: Literal["after_drawing", "video_only", "drawing_only"] = "after_drawing"
    duration_seconds: int = Field(default=5, ge=1, le=15)
    use_motion_first_frame_for_drawing: bool = True

    @property
    def duration_str(self) -> str:
        """Return duration formatted for ``gemini-omni-1.2-flash`` (e.g. ``"5s"``, ``"8s"``)."""
        return f"{self.duration_seconds}s"

    @property
    def clip_duration_seconds(self) -> float:
        """Backward-compatible float alias for ``duration_seconds``."""
        return float(self.duration_seconds)


class LivelinessConfig(BaseModel):
    """HTML5 Canvas 2D / SAM-layer liveliness animation settings (eliminates frozen holds)."""

    enabled: bool = True
    model: str = "gemini-4-neon"
    thinking_level: Literal["minimal", "low", "medium", "high", "xhigh"] = "medium"
    backend: Literal["canvas_2d", "python_layered"] = "canvas_2d"
    use_motion_primitives_library: bool = True
    max_static_hold_sec: float = Field(default=1.5, ge=0.0, le=10.0)
    fps: int = Field(default=24, ge=12, le=60)
    max_codegen_retries: int = Field(default=2, ge=0, le=5)
    max_canvas_duration_sec: float = Field(default=12.0, gt=0.0, le=30.0)


class BgmConfig(BaseModel):
    """Background music settings: Lyria default OFF, $0.00 procedural musical soundtrack default ON."""

    enabled: bool = False
    duck_volume_db: float = Field(default=-22.0, le=0.0, ge=-60.0)
    library_mode: Literal["reuse_or_generate", "library_only", "always_generate"] = (
        "reuse_or_generate"
    )
    procedural_music_enabled: bool = True
    procedural_music_volume_db: float = Field(default=-22.0, le=0.0, ge=-60.0)
    music_library_dir: str = "assets/bgm_library"


class TtsConfig(BaseModel):
    """Text-to-speech synthesis and dual-voice dialogue settings."""

    dual_voice_enabled: bool = True
    voice: str = "Sulafat"
    secondary_voice: str = "Puck"
    primary_speaker: str = "Host"
    secondary_speaker: str = "CoHost"
    target_wpm: int = Field(default=112, ge=60, le=220)
    speaking_rate: float = Field(default=0.88, ge=0.5, le=2.0)
    single_pass_scene_narration: bool = True


class AudioConfig(BaseModel):
    """Broadcast voice mastering, procedural SFX library, marker Foley, and ambient bed settings."""

    enable_mastering: bool = True
    enable_marker_foley: bool = True
    marker_foley_volume_db: float = Field(default=-24.0, le=0.0, ge=-60.0)
    enable_sfx_library: bool = True
    sfx_library_dir: str = "assets/sfx_library"
    enable_ambient_bed: bool = True
    ambient_bed_volume_db: float = Field(default=-28.0, le=0.0, ge=-60.0)
    enable_transition_whoosh: bool = True
    enable_callout_pop: bool = True
    enable_chapter_swell: bool = True


class DrawConfig(BaseModel):
    """Whiteboard hand-drawing animation style settings."""

    style: Literal["ink_stroke", "tile_sweep"] = "ink_stroke"


class SubtitlesConfig(BaseModel):
    """Dynamic word-pop ASS subtitle settings (HarfBuzz complex shaping safe)."""

    word_pop_enabled: bool = True
    words_per_chunk: int = Field(default=4, ge=1, le=10)
    translated_word_pop: bool = True


class IntroOutroConfig(BaseModel):
    """Language-agnostic YouTube intro and end-screen outro bumper settings."""

    enabled: bool = True
    intro_duration_sec: float = Field(default=2.5, gt=0.0, le=10.0)
    outro_duration_sec: float = Field(default=3.0, gt=0.0, le=15.0)
    show_title_on_intro: bool = True
    include_chime_audio: bool = True
    chime_volume_db: float = Field(default=-18.0, le=0.0, ge=-60.0)


class ReferenceSearchConfig(BaseModel):
    """Free multi-engine reference image search and selection settings."""

    max_references: int = Field(default=3, ge=1, le=3)
    allow_watermarked: bool = True
    contact_sheet_candidates: int = Field(default=8, ge=1, le=16)
    engines: List[str] = Field(
        default_factory=lambda: ["bing", "duckduckgo", "openverse", "og_image", "wikimedia"]
    )


class SamConfig(BaseModel):
    """Client-side Cloud Run SAM 3 segmentation settings."""

    enabled: bool = True
    api_url: str = "https://sam3-app-1040077537378.us-east4.run.app/predict"
    min_groups: int = Field(default=3, ge=1, le=10)
    max_groups: int = Field(default=5, ge=1, le=12)
    upload_max_dim: int = Field(default=768, ge=256, le=2048)
    jpeg_quality: int = Field(default=85, ge=50, le=100)
    token_cache_minutes: int = Field(default=45, ge=1, le=55)
    max_workers: int = Field(default=3, ge=1, le=8)
    timeout_seconds: int = Field(default=60, ge=5, le=300)

    @property
    def max_concurrency(self) -> int:
        """Process-wide Cloud Run concurrency limit alias for ``max_workers``."""
        return self.max_workers


class ExecutionConfig(BaseModel):
    """Pipeline execution, output media, and cleanup settings."""

    batch_api_mode: bool = False
    parallel_batch_size: int = Field(default=2, ge=1, le=16)
    max_parts: int = Field(default=3, ge=1, le=20)
    output_width: int = Field(default=1280, ge=320, le=3840)
    output_height: int = Field(default=720, ge=240, le=2160)
    fps: int = Field(default=24, ge=12, le=60)
    scene_transition: Literal["fadewhite", "fade", "slideleft", "smoothleft", "none"] = "fadewhite"
    scene_transition_sec: float = Field(default=0.45, ge=0.0, le=2.0)
    subscene_breath_sec: float = Field(default=0.35, ge=0.0, le=3.0)
    scene_breath_sec: float = Field(default=0.65, ge=0.0, le=5.0)
    output_dir: str = "output"
    cleanup_work_dir: bool = True
    static_hold_max_seconds: float = Field(default=5.0, ge=0.0, le=30.0)
    research_mode: Literal["none", "web_search", "url_grounding", "deep_research"] = "web_search"


class BudgetConfig(BaseModel):
    """Production budget thresholds (soft warning default, optional max cap)."""

    warn_at_usd: float = Field(default=3.00, gt=0.0)
    max_run_usd: Optional[float] = Field(default=8.00, gt=0.0)
    enforce_hard_cap: bool = False


class PricingConfig(BaseModel):
    """Online pricing refresh, caching, and offline fallback settings."""

    online_url: str = "https://ai.google.dev/gemini-api/docs/pricing"
    snapshot_path: str = "config/pricing_snapshot.json"
    cache_path: str = ".cache/pricing_live_cache.json"
    cache_ttl_hours: float = Field(default=24.0, ge=0.0)
    auto_fetch_online: bool = True
    fetch_timeout_seconds: float = Field(default=10.0, gt=0.0, le=60.0)
    include_grounding_free_tier_allowance: bool = False


class StoryboardConfig(BaseModel):
    """Root validated configuration object for Storyboard AI v2."""

    gemini_api_key: Optional[str] = Field(default=None, repr=False)
    language: LanguageConfig = Field(default_factory=LanguageConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    image_gen: ImageGenConfig = Field(default_factory=ImageGenConfig)
    video_gen: VideoGenConfig = Field(default_factory=VideoGenConfig)
    liveliness: LivelinessConfig = Field(default_factory=LivelinessConfig)
    bgm: BgmConfig = Field(default_factory=BgmConfig)
    tts: TtsConfig = Field(default_factory=TtsConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    draw: DrawConfig = Field(default_factory=DrawConfig)
    subtitles: SubtitlesConfig = Field(default_factory=SubtitlesConfig)
    intro_outro: IntroOutroConfig = Field(default_factory=IntroOutroConfig)
    reference_search: ReferenceSearchConfig = Field(default_factory=ReferenceSearchConfig)
    sam: SamConfig = Field(default_factory=SamConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    pricing: PricingConfig = Field(default_factory=PricingConfig)

    def should_use_batch(
        self,
        model_id: str,
        registry: Optional[ModelCapabilityRegistry] = None,
    ) -> bool:
        """Return True only if Batch API is enabled in config AND supported by ``model_id``."""
        reg = registry or get_model_registry()
        return reg.should_use_batch(model_id, self.execution.batch_api_mode)

    def with_overrides(self, overrides: Mapping[str, Any]) -> "StoryboardConfig":
        """Return a new validated ``StoryboardConfig`` with runtime overrides applied."""
        base = self.model_dump()
        expanded = _expand_dotted_keys(dict(overrides))
        merged = _deep_merge(base, expanded)
        _sync_merged_grid_layout(merged, expanded)
        return StoryboardConfig.model_validate(merged)

    def safe_dump(self) -> Dict[str, Any]:
        """Serialize configuration for manifests/logs with secrets stripped."""
        data = self.model_dump(mode="json")
        data.pop("gemini_api_key", None)
        return data


def find_repo_root(start: Optional[Path] = None) -> Path:
    """Locate the repository root containing ``config/storyboard.yaml`` or ``.git``."""
    origin = (start or Path(__file__).resolve()).resolve()
    candidates = [origin] if origin.is_dir() else [origin.parent]
    candidates.extend(candidates[0].parents)
    for folder in candidates:
        if (folder / "config" / "storyboard.yaml").is_file() or (folder / ".git").exists():
            return folder
    return Path(__file__).resolve().parents[2]


def resolve_project_path(path_value: Union[str, Path], repo_root: Optional[Path] = None) -> Path:
    """Resolve a possibly relative path against the repository root."""
    path_obj = Path(path_value)
    if path_obj.is_absolute():
        return path_obj
    root = repo_root or find_repo_root()
    return (root / path_obj).resolve()


def _parse_bool(value: str) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes", "on")


def _parse_env_scalar(value: str) -> Any:
    low = value.strip().lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("null", "none"):
        return None
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def _deep_merge(base: Dict[str, Any], patch: Mapping[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(base)
    for key, val in patch.items():
        if isinstance(val, Mapping) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = copy.deepcopy(val)
    return result


def _sync_merged_grid_layout(merged: Dict[str, Any], patch: Mapping[str, Any]) -> None:
    """Keep ``grid_rows``, ``grid_cols``, and ``panels_per_scene`` aligned when ``grid_layout`` changes."""
    img_patch = patch.get("image_gen")
    if not isinstance(img_patch, Mapping) or "grid_layout" not in img_patch:
        return
    layout = img_patch["grid_layout"]
    if layout not in _GRID_LAYOUT_DIMS:
        return
    rows, cols, panels = _GRID_LAYOUT_DIMS[layout]
    img_target = merged.setdefault("image_gen", {})
    if "grid_rows" not in img_patch:
        img_target["grid_rows"] = rows
    if "grid_cols" not in img_patch:
        img_target["grid_cols"] = cols
    if "panels_per_scene" not in img_patch:
        img_target["panels_per_scene"] = panels


def _expand_dotted_keys(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert dotted keys like ``video_gen.enabled`` into nested dicts."""
    expanded: Dict[str, Any] = {}
    for key, value in raw.items():
        if "." in key:
            parts = key.split(".")
            cursor = expanded
            for part in parts[:-1]:
                if part not in cursor or not isinstance(cursor[part], dict):
                    cursor[part] = {}
                cursor = cursor[part]
            cursor[parts[-1]] = value
        elif isinstance(value, Mapping):
            expanded[key] = _expand_dotted_keys(value)
        else:
            expanded[key] = value
    return expanded


def _extract_env_overrides(env: Mapping[str, str]) -> Dict[str, Any]:
    """Map supported legacy and v2 environment variables into nested config overrides."""
    patch: Dict[str, Any] = {}

    def _set(path: str, val: Any) -> None:
        parts = path.split(".")
        cur = patch
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = val

    if env.get("GEMINI_API_KEY"):
        patch["gemini_api_key"] = env["GEMINI_API_KEY"]

    # Legacy compatibility env variables
    if "ENABLE_VEO" in env:
        _set("video_gen.enabled", _parse_bool(env["ENABLE_VEO"]))
    if "VEO_SCOPE" in env:
        _set("video_gen.scope", env["VEO_SCOPE"].strip())
    if "VEO_MODE" in env:
        mode = env["VEO_MODE"].strip()
        _set("video_gen.mode", "video_only" if mode == "veo_only" else mode)
    if "ENABLE_SAM" in env:
        _set("sam.enabled", _parse_bool(env["ENABLE_SAM"]))
    if "SAM_API_URL" in env:
        _set("sam.api_url", env["SAM_API_URL"].strip())
    if "PARALLEL_BATCH_SIZE" in env:
        _set("execution.parallel_batch_size", int(env["PARALLEL_BATCH_SIZE"]))
    if "MAX_PARTS" in env:
        _set("execution.max_parts", int(env["MAX_PARTS"]))

    # Explicit v2 flat env variables
    if "STORYBOARD_BATCH_API_MODE" in env:
        _set("execution.batch_api_mode", _parse_bool(env["STORYBOARD_BATCH_API_MODE"]))
    if "STORYBOARD_VIDEO_ENABLED" in env:
        _set("video_gen.enabled", _parse_bool(env["STORYBOARD_VIDEO_ENABLED"]))
    if "STORYBOARD_VIDEO_PROVIDER" in env:
        _set("video_gen.provider", env["STORYBOARD_VIDEO_PROVIDER"].strip())
    if "STORYBOARD_VIDEO_SCOPE" in env:
        _set("video_gen.scope", env["STORYBOARD_VIDEO_SCOPE"].strip())
    if "STORYBOARD_VIDEO_RESOLUTION" in env:
        _set("video_gen.resolution", env["STORYBOARD_VIDEO_RESOLUTION"].strip())
    if "STORYBOARD_VIDEO_UPSCALE_TO_720P" in env:
        _set("video_gen.upscale_to_720p", _parse_bool(env["STORYBOARD_VIDEO_UPSCALE_TO_720P"]))
    if "STORYBOARD_USE_MOTION_FIRST_FRAME" in env:
        _set(
            "video_gen.use_motion_first_frame_for_drawing",
            _parse_bool(env["STORYBOARD_USE_MOTION_FIRST_FRAME"]),
        )
    if "STORYBOARD_GRID_LAYOUT" in env:
        _set("image_gen.grid_layout", env["STORYBOARD_GRID_LAYOUT"].strip())
    if "STORYBOARD_ZERO_TEXT_IN_IMAGE_GEN" in env:
        _set("image_gen.zero_text_in_image_gen", _parse_bool(env["STORYBOARD_ZERO_TEXT_IN_IMAGE_GEN"]))
    if "STORYBOARD_SVG_OVERLAY_STAGE" in env:
        _set("image_gen.svg_overlay_stage", env["STORYBOARD_SVG_OVERLAY_STAGE"].strip())
    if "STORYBOARD_DEFER_SVG_TO_MASTER" in env:
        _set("image_gen.defer_svg_to_master", _parse_bool(env["STORYBOARD_DEFER_SVG_TO_MASTER"]))
    if "STORYBOARD_LIVELINESS_ENABLED" in env:
        _set("liveliness.enabled", _parse_bool(env["STORYBOARD_LIVELINESS_ENABLED"]))
    if "STORYBOARD_LIVELINESS_MODEL" in env:
        _set("liveliness.model", env["STORYBOARD_LIVELINESS_MODEL"].strip())
    if "STORYBOARD_ENABLE_SFX_LIBRARY" in env:
        _set("audio.enable_sfx_library", _parse_bool(env["STORYBOARD_ENABLE_SFX_LIBRARY"]))
    if "STORYBOARD_ENABLE_AMBIENT_BED" in env:
        _set("audio.enable_ambient_bed", _parse_bool(env["STORYBOARD_ENABLE_AMBIENT_BED"]))
    if "STORYBOARD_BGM_ENABLED" in env:
        _set("bgm.enabled", _parse_bool(env["STORYBOARD_BGM_ENABLED"]))
    if "STORYBOARD_BGM_LIBRARY_MODE" in env:
        _set("bgm.library_mode", env["STORYBOARD_BGM_LIBRARY_MODE"].strip())
    if "STORYBOARD_PROCEDURAL_MUSIC" in env:
        _set("bgm.procedural_music_enabled", _parse_bool(env["STORYBOARD_PROCEDURAL_MUSIC"]))
    if "STORYBOARD_DUAL_VOICE" in env:
        _set("tts.dual_voice_enabled", _parse_bool(env["STORYBOARD_DUAL_VOICE"]))
    if "STORYBOARD_TTS_SECONDARY_VOICE" in env:
        _set("tts.secondary_voice", env["STORYBOARD_TTS_SECONDARY_VOICE"].strip())
    if "STORYBOARD_TTS_SPEAKING_RATE" in env:
        _set("tts.speaking_rate", float(env["STORYBOARD_TTS_SPEAKING_RATE"]))
    if "STORYBOARD_GUARANTEE_OPENING_HOOK" in env:
        _set(
            "video_gen.guarantee_opening_hook_omni",
            _parse_bool(env["STORYBOARD_GUARANTEE_OPENING_HOOK"]),
        )
    if "STORYBOARD_DRAW_STYLE" in env:
        _set("draw.style", env["STORYBOARD_DRAW_STYLE"].strip())
    if "STORYBOARD_SCENE_TRANSITION" in env:
        _set("execution.scene_transition", env["STORYBOARD_SCENE_TRANSITION"].strip())
    if "STORYBOARD_WORD_POP_SUBTITLES" in env:
        _set("subtitles.word_pop_enabled", _parse_bool(env["STORYBOARD_WORD_POP_SUBTITLES"]))
    if "STORYBOARD_TRANSLATED_WORD_POP" in env:
        _set("subtitles.translated_word_pop", _parse_bool(env["STORYBOARD_TRANSLATED_WORD_POP"]))
    if "STORYBOARD_INTRO_OUTRO_ENABLED" in env:
        _set("intro_outro.enabled", _parse_bool(env["STORYBOARD_INTRO_OUTRO_ENABLED"]))
    if "STORYBOARD_WARN_AT_USD" in env:
        _set("budget.warn_at_usd", float(env["STORYBOARD_WARN_AT_USD"]))
    if "STORYBOARD_MAX_RUN_USD" in env:
        raw_max = env["STORYBOARD_MAX_RUN_USD"].strip().lower()
        _set("budget.max_run_usd", None if raw_max in ("", "none", "null") else float(raw_max))
    if "STORYBOARD_ENFORCE_HARD_CAP" in env:
        _set("budget.enforce_hard_cap", _parse_bool(env["STORYBOARD_ENFORCE_HARD_CAP"]))

    # Generic nested env overrides: STORYBOARD__SECTION__FIELD=value
    prefix = "STORYBOARD__"
    for key, val in env.items():
        if key.startswith(prefix):
            parts = [p.lower() for p in key[len(prefix) :].split("__") if p]
            if len(parts) >= 2:
                _set(".".join(parts), _parse_env_scalar(val))

    return patch


# Language normalization & dynamic prompt inference
_LANGUAGE_ALIASES: Dict[str, str] = {
    "en": "english",
    "en-us": "english",
    "en-gb": "english",
    "en-in": "english",
    "eng": "english",
    "english": "english",
    "hi": "hindi",
    "hi-in": "hindi",
    "hin": "hindi",
    "hindi": "hindi",
    "hinglish": "hindi",
    "हिंदी": "hindi",
    "हिन्दी": "hindi",
    "mr": "marathi",
    "mr-in": "marathi",
    "mar": "marathi",
    "marathi": "marathi",
    "मराठी": "marathi",
    "ta": "tamil",
    "tamil": "tamil",
    "தமிழ்": "tamil",
    "te": "telugu",
    "telugu": "telugu",
    "తెలుగు": "telugu",
    "bn": "bengali",
    "bengali": "bengali",
    "bangla": "bengali",
    "বাংলা": "bengali",
    "gu": "gujarati",
    "gujarati": "gujarati",
    "ગુજરાતી": "gujarati",
    "kn": "kannada",
    "kannada": "kannada",
    "ಕನ್ನಡ": "kannada",
    "ml": "malayalam",
    "malayalam": "malayalam",
    "മലയാളം": "malayalam",
    "pa": "punjabi",
    "punjabi": "punjabi",
    "ਪੰਜਾਬੀ": "punjabi",
    "ur": "urdu",
    "urdu": "urdu",
    "اردو": "urdu",
    "es": "spanish",
    "spanish": "spanish",
    "español": "spanish",
    "espanol": "spanish",
    "fr": "french",
    "french": "french",
    "français": "french",
    "francais": "french",
    "de": "german",
    "german": "german",
    "deutsch": "german",
    "pt": "portuguese",
    "portuguese": "portuguese",
    "português": "portuguese",
    "ja": "japanese",
    "japanese": "japanese",
    "日本語": "japanese",
    "ko": "korean",
    "korean": "korean",
    "한국어": "korean",
    "zh": "chinese",
    "chinese": "chinese",
    "mandarin": "chinese",
    "中文": "chinese",
    "ar": "arabic",
    "arabic": "arabic",
    "العربية": "arabic",
    "it": "italian",
    "italian": "italian",
    "ru": "russian",
    "russian": "russian",
}

_LATIN_LANGUAGE_NAMES = sorted(
    {name for name in _LANGUAGE_ALIASES if name.isascii() and len(name) >= 4},
    key=len,
    reverse=True,
)
_LANG_GROUP = "|".join(re.escape(name) for name in _LATIN_LANGUAGE_NAMES)
_INSTRUCTION_PATTERNS = (
    # Explicit key-value declaration: "language: Hindi", "target language = Marathi"
    re.compile(
        rf"\b(?:target\s+)?(?:language|lang)\s*(?::|=|\bis\b)\s*(?P<lang>{_LANG_GROUP})\b",
        re.IGNORECASE,
    ),
    # Explicit translation / narration / dubbing verb + preposition
    re.compile(
        rf"\b(?:translate|translated|translating|dub|dubbed|narrate|narrated|narrating|"
        rf"speak|spoken|subtitle|subtitled|voiceover)\b\s+"
        rf"(?:(?:(?:this|that|the)\s+\w+|this|that|it)\s+)?(?:in|into|to)\s+(?P<lang>{_LANG_GROUP})\b",
        re.IGNORECASE,
    ),
    # Media noun directly followed by "in/into <lang>" (e.g. "video in Marathi about ...")
    re.compile(
        rf"\b(?:video|storyboard|movie|clip|story|narration|audio|script|subtitles|"
        rf"version|dub|voiceover|explanation|summary)\s+(?:in|into)\s+(?P<lang>{_LANG_GROUP})\b",
        re.IGNORECASE,
    ),
    # Direct imperative verb immediately followed by "in <lang>" (e.g. "Explain in Hindi ...")
    re.compile(
        rf"\b(?:explain|describe|summarize|tell|write|produce|create|generate)\s+"
        rf"(?:(?:this|it)\s+)?in\s+(?P<lang>{_LANG_GROUP})\b",
        re.IGNORECASE,
    ),
    # Language modifier before media/colloquial cue (e.g. "Spanish narration", "Hindi mein", "Marathi madhe")
    re.compile(
        rf"\b(?P<lang>{_LANG_GROUP})\s+"
        rf"(?:language|version|narration|video|storyboard|audio|subtitles|dub|voiceover|script|"
        rf"mein|me|madhe|madhye)\b",
        re.IGNORECASE,
    ),
    # Trailing clause/sentence directive: "... in Hindi", "... in Marathi please."
    re.compile(
        rf"\bin\s+(?P<lang>{_LANG_GROUP})(?:\s+language)?(?:\s+please)?(?=\s*(?:$|[.,;!?\)\]]))",
        re.IGNORECASE,
    ),
)
_NON_ASCII_SCRIPT_CUES = tuple(
    (token, canonical) for token, canonical in _LANGUAGE_ALIASES.items() if not token.isascii()
)


def normalize_language_name(language: Optional[str], default_language: str = "english") -> str:
    """Normalize a language code or name to a canonical lowercase language identifier."""
    if not language:
        return default_language.strip().lower() or "english"
    key = language.strip().lower()
    if not key:
        return default_language.strip().lower() or "english"
    return _LANGUAGE_ALIASES.get(key, key)


def resolve_target_language(
    user_instruction: str = "",
    explicit_target: Optional[str] = None,
    default_language: str = "english",
) -> str:
    """Dynamically resolve target language from explicit UI/CLI input or prompt text.

    Always defaults to ``default_language`` (English) when no target language is
    specified in the user's instructions.
    """
    fallback = normalize_language_name(default_language, "english")
    if explicit_target and explicit_target.strip():
        return normalize_language_name(explicit_target, fallback)

    text = (user_instruction or "").strip()
    if not text:
        return fallback

    for pattern in _INSTRUCTION_PATTERNS:
        match = pattern.search(text)
        if match:
            return normalize_language_name(match.group("lang"), fallback)

    for token, canonical in _NON_ASCII_SCRIPT_CUES:
        if token in text:
            return canonical

    return fallback


def load_config(
    yaml_path: Optional[Union[str, Path]] = None,
    env_file: Optional[Union[str, Path]] = None,
    env: Optional[Mapping[str, str]] = None,
    overrides: Optional[Mapping[str, Any]] = None,
    load_dotenv_file: bool = True,
) -> StoryboardConfig:
    """Load and validate ``StoryboardConfig`` with strict 4-layer precedence.

    Precedence:
    1. Pydantic defaults
    2. ``config/storyboard.yaml`` (or ``yaml_path`` / ``STORYBOARD_CONFIG_PATH``)
    3. ``.env`` + process environment variables (or explicit ``env`` mapping)
    4. Runtime ``overrides``
    """
    repo_root = find_repo_root()
    effective_env: Dict[str, str] = {}

    if load_dotenv_file:
        dotenv_candidates: List[Path] = []
        if env_file is not None:
            dotenv_candidates.append(Path(env_file))
        else:
            dotenv_candidates.extend(
                [
                    repo_root / ".env",
                    repo_root / "storyboard-agent" / ".env",
                ]
            )
        for candidate in dotenv_candidates:
            if candidate.is_file():
                for key, value in dotenv_values(candidate).items():
                    if value is not None:
                        effective_env[key] = value

    source_env = os.environ if env is None else env
    for key, value in source_env.items():
        effective_env[key] = value

    # Layer 1: Pydantic defaults
    merged: Dict[str, Any] = StoryboardConfig().model_dump()

    # Layer 2: config/storyboard.yaml
    resolved_yaml: Optional[Path] = None
    if yaml_path is not None:
        resolved_yaml = Path(yaml_path)
    elif effective_env.get("STORYBOARD_CONFIG_PATH"):
        resolved_yaml = Path(effective_env["STORYBOARD_CONFIG_PATH"])
    else:
        default_yaml = repo_root / "config" / "storyboard.yaml"
        if default_yaml.is_file():
            resolved_yaml = default_yaml

    if resolved_yaml is not None and resolved_yaml.is_file():
        with resolved_yaml.open("r", encoding="utf-8") as fp:
            yaml_data = yaml.safe_load(fp) or {}
        if not isinstance(yaml_data, dict):
            raise ValueError(f"Expected YAML mapping in {resolved_yaml}, got {type(yaml_data).__name__}")
        merged = _deep_merge(merged, yaml_data)
        _sync_merged_grid_layout(merged, yaml_data)

    # Layer 3: .env + environment variables
    env_patch = _extract_env_overrides(effective_env)
    if env_patch:
        merged = _deep_merge(merged, env_patch)
        _sync_merged_grid_layout(merged, env_patch)

    # Layer 4: Runtime overrides
    if overrides:
        expanded_overrides = _expand_dotted_keys(overrides)
        merged = _deep_merge(merged, expanded_overrides)
        _sync_merged_grid_layout(merged, expanded_overrides)

    return StoryboardConfig.model_validate(merged)


_CACHED_DEFAULT_CONFIG: Optional[StoryboardConfig] = None


def get_default_config(reload: bool = False) -> StoryboardConfig:
    """Return a cached ``StoryboardConfig`` loaded from standard locations."""
    global _CACHED_DEFAULT_CONFIG  # pylint: disable=global-statement
    if _CACHED_DEFAULT_CONFIG is None or reload:
        _CACHED_DEFAULT_CONFIG = load_config()
    return _CACHED_DEFAULT_CONFIG
