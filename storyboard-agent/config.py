"""Backward-compatible thin configuration shim over ``core.config`` & ``core.model_registry``.

All new v2 modules should import directly from ``core.config`` and
``core.model_registry``. Existing tools/agents importing legacy constants from
``config`` continue to work seamlessly while inheriting v2 model defaults and
capability-driven ``ThinkingConfig`` construction.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from google.genai import types

from core.config import (
    StoryboardConfig,
    get_default_config,
    load_config,
    resolve_target_language,
)
from core.model_registry import default_model_registry, get_model_registry
from core.run_context import get_current_config

logger = logging.getLogger(__name__)

storyboard_config: StoryboardConfig = get_default_config()

# Credentials
GEMINI_API_KEY: Optional[str] = storyboard_config.gemini_api_key

# Models (v2 defaults driven by config/storyboard.yaml -> .env)
DIRECTOR_MODEL: str = storyboard_config.models.director
DIRECTOR_THINKING_LEVEL: str = storyboard_config.models.director_thinking_level
DIRECTOR_REVISION_THINKING_LEVEL: str = storyboard_config.models.director_revision_thinking_level
MODEL_NAME: str = storyboard_config.models.subagent
THINKING_LEVEL: str = storyboard_config.models.subagent_thinking_level
DEEP_RESEARCH_MODEL: str = storyboard_config.models.deep_research
IMAGE_GEN_MODEL: str = storyboard_config.models.image_gen
TTS_MODEL: str = storyboard_config.models.tts
DEFAULT_TTS_VOICE: str = storyboard_config.tts.voice
TRANSCRIBE_MODEL: str = storyboard_config.models.transcribe
VIDEO_GEN_MODEL: str = storyboard_config.models.video_gen
BGM_MODEL: str = storyboard_config.models.bgm

# Legacy Video / Veo aliases
VIDEO_PROVIDER: str = storyboard_config.video_gen.provider
VEO_MODEL: str = storyboard_config.models.video_gen
VEO_RESOLUTION: str = storyboard_config.video_gen.resolution
HERO_VIDEO_RESOLUTION: str = storyboard_config.video_gen.hero_resolution
ACTION_VIDEO_RESOLUTION: str = storyboard_config.video_gen.action_resolution
MAX_OMNI_RATIO: float = storyboard_config.video_gen.max_omni_ratio
MAX_HERO_CLIPS_PER_VIDEO: int = storyboard_config.video_gen.max_hero_clips_per_video
MAX_ACTION_CLIPS_PER_VIDEO: int = storyboard_config.video_gen.max_action_clips_per_video
GUARANTEE_OPENING_HOOK_OMNI: bool = storyboard_config.video_gen.guarantee_opening_hook_omni
ENABLE_VEO: bool = storyboard_config.video_gen.enabled
DEFAULT_ENABLE_VEO: bool = ENABLE_VEO
VEO_SCOPE: str = storyboard_config.video_gen.scope
DEFAULT_VEO_SCOPE: str = VEO_SCOPE
VEO_MODE: str = storyboard_config.video_gen.mode
DEFAULT_VEO_MODE: str = VEO_MODE
USE_MOTION_FIRST_FRAME_FOR_DRAWING: bool = storyboard_config.video_gen.use_motion_first_frame_for_drawing

# Liveliness Canvas 2D Animation Defaults
ENABLE_LIVELINESS: bool = storyboard_config.liveliness.enabled
LIVELINESS_MODEL: str = storyboard_config.liveliness.model
LIVELINESS_THINKING_LEVEL: str = storyboard_config.liveliness.thinking_level
LIVELINESS_BACKEND: str = storyboard_config.liveliness.backend
USE_MOTION_PRIMITIVES_LIBRARY: bool = storyboard_config.liveliness.use_motion_primitives_library
LIVELINESS_MAX_STATIC_HOLD_SEC: float = storyboard_config.liveliness.max_static_hold_sec
LIVELINESS_FPS: int = storyboard_config.liveliness.fps

# Grid & Presentation Style
GRID_LAYOUT: str = storyboard_config.image_gen.grid_layout
PANELS_PER_SCENE: int = storyboard_config.image_gen.panels_per_scene
PROACTIVE_SVG_CALLOUTS: bool = storyboard_config.image_gen.proactive_svg_callouts
ZERO_TEXT_IN_IMAGE_GEN: bool = storyboard_config.image_gen.zero_text_in_image_gen
SVG_OVERLAY_STAGE: str = storyboard_config.image_gen.svg_overlay_stage
DEFER_SVG_TO_MASTER: bool = storyboard_config.image_gen.defer_svg_to_master

# RV3/RV6/RV7 Audio, BGM, TTS, Draw, Subtitles & Transition Defaults
ENABLE_BGM: bool = storyboard_config.bgm.enabled
BGM_DUCK_VOLUME_DB: float = storyboard_config.bgm.duck_volume_db
BGM_LIBRARY_MODE: str = storyboard_config.bgm.library_mode
PROCEDURAL_MUSIC_ENABLED: bool = storyboard_config.bgm.procedural_music_enabled
PROCEDURAL_MUSIC_VOLUME_DB: float = storyboard_config.bgm.procedural_music_volume_db
MUSIC_LIBRARY_DIR: str = storyboard_config.bgm.music_library_dir
DUAL_VOICE_ENABLED: bool = storyboard_config.tts.dual_voice_enabled
SECONDARY_TTS_VOICE: str = storyboard_config.tts.secondary_voice
PRIMARY_SPEAKER_NAME: str = storyboard_config.tts.primary_speaker
SECONDARY_SPEAKER_NAME: str = storyboard_config.tts.secondary_speaker
TTS_TARGET_WPM: int = storyboard_config.tts.target_wpm
TTS_SPEAKING_RATE: float = storyboard_config.tts.speaking_rate
SINGLE_PASS_SCENE_NARRATION: bool = storyboard_config.tts.single_pass_scene_narration
ENABLE_AUDIO_MASTERING: bool = storyboard_config.audio.enable_mastering
ENABLE_MARKER_FOLEY: bool = storyboard_config.audio.enable_marker_foley
MARKER_FOLEY_VOLUME_DB: float = storyboard_config.audio.marker_foley_volume_db
ENABLE_SFX_LIBRARY: bool = storyboard_config.audio.enable_sfx_library
SFX_LIBRARY_DIR: str = storyboard_config.audio.sfx_library_dir
ENABLE_AMBIENT_BED: bool = storyboard_config.audio.enable_ambient_bed
AMBIENT_BED_VOLUME_DB: float = storyboard_config.audio.ambient_bed_volume_db
ENABLE_TRANSITION_WHOOSH: bool = storyboard_config.audio.enable_transition_whoosh
ENABLE_CALLOUT_POP: bool = storyboard_config.audio.enable_callout_pop
ENABLE_CHAPTER_SWELL: bool = storyboard_config.audio.enable_chapter_swell
DRAW_STYLE: str = storyboard_config.draw.style
SCENE_TRANSITION: str = storyboard_config.execution.scene_transition
SCENE_TRANSITION_SEC: float = storyboard_config.execution.scene_transition_sec
SUBSCENE_BREATH_SEC: float = storyboard_config.execution.subscene_breath_sec
SCENE_BREATH_SEC: float = storyboard_config.execution.scene_breath_sec
WORD_POP_SUBTITLES: bool = storyboard_config.subtitles.word_pop_enabled
SUBTITLES_WORDS_PER_CHUNK: int = storyboard_config.subtitles.words_per_chunk
TRANSLATED_WORD_POP: bool = storyboard_config.subtitles.translated_word_pop
ENABLE_INTRO_OUTRO: bool = storyboard_config.intro_outro.enabled
INTRO_DURATION_SEC: float = storyboard_config.intro_outro.intro_duration_sec
OUTRO_DURATION_SEC: float = storyboard_config.intro_outro.outro_duration_sec
SHOW_TITLE_ON_INTRO: bool = storyboard_config.intro_outro.show_title_on_intro
INCLUDE_CHIME_AUDIO: bool = storyboard_config.intro_outro.include_chime_audio
CHIME_VOLUME_DB: float = storyboard_config.intro_outro.chime_volume_db

# SAM 3 Segmentation
SAM_API_URL: str = storyboard_config.sam.api_url
ENABLE_SAM: bool = storyboard_config.sam.enabled
DEFAULT_ENABLE_SAM: bool = ENABLE_SAM

# Drawing & Presentation Style
WHITEBOARD_OUTLINE_STYLE: str = storyboard_config.image_gen.whiteboard_outline_style
OUTPUT_WIDTH: int = storyboard_config.execution.output_width
OUTPUT_HEIGHT: int = storyboard_config.execution.output_height
MAX_REFERENCES_PER_SCENE: int = storyboard_config.reference_search.max_references

# Pipeline & Concurrency Defaults
DEFAULT_RESEARCH_MODE: str = storyboard_config.execution.research_mode
DEFAULT_VERBATIM_MODE: bool = False
DEFAULT_LANGUAGE: str = storyboard_config.language.default_language
PARALLEL_BATCH_SIZE: int = storyboard_config.execution.parallel_batch_size
MAX_PARTS: int = storyboard_config.execution.max_parts


def get_config() -> StoryboardConfig:
    """Return active run's ``StoryboardConfig`` if in a run context, else default config."""
    return get_current_config()


def get_generation_config(
    model: str = MODEL_NAME,
    thinking_level: Optional[str] = None,
    **kwargs: Any,
) -> types.GenerateContentConfig:
    """Build a capability-aware ``GenerateContentConfig`` via ``ModelCapabilityRegistry``.

    Replaces the legacy substring check with explicit registry capabilities so
    ``gemini-4-neon`` (``xhigh``) and ``gemini-4-helium`` (``medium``) build valid
    ``ThinkingConfig`` instances while non-thinking models stay clean.
    """
    return default_model_registry.build_generate_content_config(
        model_id=model,
        thinking_level=thinking_level,
        **kwargs,
    )


if not GEMINI_API_KEY:
    logger.debug("GEMINI_API_KEY not found in environment variables.")


__all__ = [
    "ACTION_VIDEO_RESOLUTION",
    "AMBIENT_BED_VOLUME_DB",
    "BGM_DUCK_VOLUME_DB",
    "BGM_LIBRARY_MODE",
    "BGM_MODEL",
    "CHIME_VOLUME_DB",
    "DEEP_RESEARCH_MODEL",
    "DEFAULT_ENABLE_SAM",
    "DEFAULT_ENABLE_VEO",
    "DEFAULT_LANGUAGE",
    "DEFAULT_RESEARCH_MODE",
    "DEFAULT_TTS_VOICE",
    "DEFAULT_VERBATIM_MODE",
    "DEFAULT_VEO_MODE",
    "DEFAULT_VEO_SCOPE",
    "DEFER_SVG_TO_MASTER",
    "DIRECTOR_MODEL",
    "DIRECTOR_REVISION_THINKING_LEVEL",
    "DIRECTOR_THINKING_LEVEL",
    "DRAW_STYLE",
    "DUAL_VOICE_ENABLED",
    "ENABLE_AMBIENT_BED",
    "ENABLE_AUDIO_MASTERING",
    "ENABLE_BGM",
    "ENABLE_CALLOUT_POP",
    "ENABLE_CHAPTER_SWELL",
    "ENABLE_INTRO_OUTRO",
    "ENABLE_LIVELINESS",
    "ENABLE_MARKER_FOLEY",
    "ENABLE_SAM",
    "ENABLE_SFX_LIBRARY",
    "ENABLE_TRANSITION_WHOOSH",
    "ENABLE_VEO",
    "GEMINI_API_KEY",
    "GRID_LAYOUT",
    "GUARANTEE_OPENING_HOOK_OMNI",
    "HERO_VIDEO_RESOLUTION",
    "IMAGE_GEN_MODEL",
    "INCLUDE_CHIME_AUDIO",
    "INTRO_DURATION_SEC",
    "LIVELINESS_BACKEND",
    "LIVELINESS_FPS",
    "LIVELINESS_MAX_STATIC_HOLD_SEC",
    "LIVELINESS_MODEL",
    "LIVELINESS_THINKING_LEVEL",
    "MARKER_FOLEY_VOLUME_DB",
    "MAX_ACTION_CLIPS_PER_VIDEO",
    "MAX_HERO_CLIPS_PER_VIDEO",
    "MAX_OMNI_RATIO",
    "MAX_PARTS",
    "MAX_REFERENCES_PER_SCENE",
    "MODEL_NAME",
    "MUSIC_LIBRARY_DIR",
    "OUTPUT_HEIGHT",
    "OUTPUT_WIDTH",
    "OUTRO_DURATION_SEC",
    "PANELS_PER_SCENE",
    "PARALLEL_BATCH_SIZE",
    "PRIMARY_SPEAKER_NAME",
    "PROACTIVE_SVG_CALLOUTS",
    "PROCEDURAL_MUSIC_ENABLED",
    "PROCEDURAL_MUSIC_VOLUME_DB",
    "SAM_API_URL",
    "SCENE_BREATH_SEC",
    "SCENE_TRANSITION",
    "SCENE_TRANSITION_SEC",
    "SECONDARY_SPEAKER_NAME",
    "SECONDARY_TTS_VOICE",
    "SFX_LIBRARY_DIR",
    "SHOW_TITLE_ON_INTRO",
    "SINGLE_PASS_SCENE_NARRATION",
    "SUBSCENE_BREATH_SEC",
    "SUBTITLES_WORDS_PER_CHUNK",
    "SVG_OVERLAY_STAGE",
    "THINKING_LEVEL",
    "TRANSCRIBE_MODEL",
    "TRANSLATED_WORD_POP",
    "TTS_MODEL",
    "TTS_SPEAKING_RATE",
    "TTS_TARGET_WPM",
    "USE_MOTION_FIRST_FRAME_FOR_DRAWING",
    "USE_MOTION_PRIMITIVES_LIBRARY",
    "VEO_MODE",
    "VEO_MODEL",
    "VEO_RESOLUTION",
    "VEO_SCOPE",
    "VIDEO_GEN_MODEL",
    "VIDEO_PROVIDER",
    "WHITEBOARD_OUTLINE_STYLE",
    "WORD_POP_SUBTITLES",
    "ZERO_TEXT_IN_IMAGE_GEN",
    "StoryboardConfig",
    "default_model_registry",
    "get_config",
    "get_generation_config",
    "get_model_registry",
    "load_config",
    "resolve_target_language",
    "storyboard_config",
]
