"""Behavioral unit tests for central config, model capability registry, manifest, and run context."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest
import yaml
from google.genai import types
from pydantic import ValidationError

from core.config import (
    LanguageConfig,
    StoryboardConfig,
    find_repo_root,
    load_config,
    resolve_target_language,
)
from core.manifest import (
    CostReport,
    RunArtifacts,
    RunManifest,
    SceneManifestEntry,
    SubSceneManifestEntry,
    TranscriptDocument,
    TranscriptSegment,
    TranscriptWord,
    cleanup_work_dir,
    load_cost_report,
    load_manifest,
    load_transcript,
    save_cost_report,
    save_manifest,
    save_transcript,
)
from core.model_registry import ModelCapabilityRegistry
from core.pricing_registry import PricingConfig, PricingRegistry
from core.run_context import VideoCallLimitExceededError, create_run_context

import config as legacy_config


class TestStoryboardConfig:
    """Verify defaults, YAML loading, precedence, language policy, and strict invariants."""

    def test_shipped_yaml_defaults_match_sdd(self) -> None:
        yaml_path = find_repo_root() / "config" / "storyboard.yaml"
        assert yaml_path.is_file()

        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        assert "target_language" not in raw.get("language", {})

        cfg = load_config(yaml_path=yaml_path, env={}, load_dotenv_file=False)
        assert cfg.language.default_language == "english"
        assert cfg.models.director == "gemini-4-neon"
        assert cfg.models.director_thinking_level == "xhigh"
        assert cfg.models.director_revision_thinking_level == "high"
        assert (
            cfg.with_overrides({"models.director_revision_thinking_level": "medium"})
            .models.director_revision_thinking_level
            == "medium"
        )
        assert cfg.sam.max_concurrency == cfg.sam.max_workers == 3
        assert cfg.models.subagent == "gemini-4-helium"
        assert cfg.models.subagent_thinking_level == "medium"
        assert cfg.models.vision_qa == "gemini-4-helium"
        assert cfg.models.reference_selector == "gemini-4-helium"
        assert cfg.models.translator == "gemini-4-helium"
        assert cfg.models.image_gen == "gemini-nano-banana-3"
        assert cfg.image_gen.resolution == "2K"
        assert cfg.image_gen.thinking_level == "minimal"
        assert cfg.image_gen.grid_layout == "2x2"
        assert cfg.image_gen.grid_rows == 2
        assert cfg.image_gen.grid_cols == 2
        assert cfg.image_gen.panels_per_scene == 4
        assert cfg.image_gen.proactive_svg_callouts is True
        assert cfg.image_gen.zero_text_in_image_gen is True
        assert cfg.image_gen.svg_overlay_stage == "post_video"
        assert cfg.image_gen.defer_svg_to_master is True
        assert cfg.models.tts == "gemini-3.8-flash-tts"
        assert cfg.tts.dual_voice_enabled is True
        assert cfg.tts.voice == "Sulafat"
        assert cfg.tts.secondary_voice == "Puck"
        assert cfg.tts.primary_speaker == "Host"
        assert cfg.tts.secondary_speaker == "CoHost"
        assert cfg.tts.target_wpm == 112
        assert cfg.tts.speaking_rate == pytest.approx(0.88)
        assert cfg.tts.single_pass_scene_narration is True
        alt_tts_cfg = cfg.with_overrides(
            {
                "models.tts": "gemini-3.8-flash-lite-tts",
                "tts.voice": "Aoede",
                "tts.secondary_voice": "Fenrir",
                "tts.dual_voice_enabled": False,
                "tts.speaking_rate": 0.95,
            }
        )
        assert alt_tts_cfg.models.tts == "gemini-3.8-flash-lite-tts"
        assert alt_tts_cfg.tts.voice == "Aoede"
        assert alt_tts_cfg.tts.secondary_voice == "Fenrir"
        assert alt_tts_cfg.tts.dual_voice_enabled is False
        assert alt_tts_cfg.tts.speaking_rate == pytest.approx(0.95)
        assert cfg.models.transcribe == "gemini-transcribe-1"
        assert cfg.models.video_gen == "gemini-omni-1.2-flash"
        assert cfg.models.bgm == "lyria-3.5"

        assert cfg.video_gen.enabled is True
        assert cfg.video_gen.provider == "gemini_omni"
        assert cfg.video_gen.scope == "agent_selective"
        assert cfg.with_overrides({"video_gen.scope": "all_panels"}).video_gen.scope == "all_panels"
        assert cfg.with_overrides({"video_gen.scope": "climax"}).video_gen.scope == "climax"
        assert cfg.video_gen.resolution == "360p"
        assert cfg.video_gen.hero_resolution == "720p"
        assert cfg.video_gen.action_resolution == "360p"
        assert cfg.video_gen.upscale_to_720p is True
        assert cfg.video_gen.max_calls_per_subscene == 1
        assert cfg.video_gen.max_omni_ratio == pytest.approx(0.12)
        assert cfg.video_gen.max_hero_clips_per_video == 2
        assert cfg.video_gen.max_action_clips_per_video == 2
        assert cfg.video_gen.guarantee_opening_hook_omni is True
        assert cfg.video_gen.duration_seconds == 5
        assert cfg.video_gen.duration_str == "5s"
        assert cfg.video_gen.use_motion_first_frame_for_drawing is True
        assert (
            cfg.with_overrides({"video_gen.use_motion_first_frame_for_drawing": False})
            .video_gen.use_motion_first_frame_for_drawing
            is False
        )
        assert cfg.with_overrides({"video_gen.duration_seconds": 8}).video_gen.duration_str == "8s"

        assert cfg.liveliness.enabled is True
        assert cfg.liveliness.model == "gemini-4-neon"
        assert cfg.with_overrides({"liveliness.model": "gemini-4-helium"}).liveliness.model == "gemini-4-helium"
        assert cfg.liveliness.thinking_level == "medium"
        assert cfg.liveliness.backend == "canvas_2d"
        assert cfg.liveliness.use_motion_primitives_library is True
        assert cfg.liveliness.max_static_hold_sec == pytest.approx(1.5)
        assert cfg.liveliness.fps == 24
        assert cfg.liveliness.max_codegen_retries == 2
        assert cfg.liveliness.max_canvas_duration_sec == pytest.approx(12.0)

        assert cfg.bgm.enabled is False
        assert cfg.bgm.duck_volume_db == pytest.approx(-22.0)
        assert cfg.bgm.library_mode == "reuse_or_generate"
        assert cfg.bgm.procedural_music_enabled is True
        assert cfg.bgm.procedural_music_volume_db == pytest.approx(-22.0)
        assert cfg.bgm.music_library_dir == "assets/bgm_library"

        assert cfg.audio.enable_mastering is True
        assert cfg.audio.enable_marker_foley is True
        assert cfg.audio.marker_foley_volume_db == pytest.approx(-24.0)
        assert cfg.audio.enable_sfx_library is True
        assert cfg.audio.sfx_library_dir == "assets/sfx_library"
        assert cfg.audio.enable_ambient_bed is True
        assert cfg.audio.ambient_bed_volume_db == pytest.approx(-28.0)
        assert cfg.audio.enable_transition_whoosh is True
        assert cfg.audio.enable_callout_pop is True
        assert cfg.audio.enable_chapter_swell is True

        assert cfg.draw.style == "ink_stroke"

        assert cfg.subtitles.word_pop_enabled is True
        assert cfg.subtitles.words_per_chunk == 4
        assert cfg.subtitles.translated_word_pop is True

        assert cfg.intro_outro.enabled is True
        assert cfg.intro_outro.intro_duration_sec == pytest.approx(2.5)
        assert cfg.intro_outro.outro_duration_sec == pytest.approx(3.0)
        assert cfg.intro_outro.show_title_on_intro is True
        assert cfg.intro_outro.include_chime_audio is True
        assert cfg.intro_outro.chime_volume_db == pytest.approx(-18.0)

        assert cfg.execution.fps == 24
        assert cfg.execution.scene_transition == "fadewhite"
        assert cfg.execution.scene_transition_sec == pytest.approx(0.45)
        assert cfg.execution.subscene_breath_sec == pytest.approx(0.35)
        assert cfg.execution.scene_breath_sec == pytest.approx(0.65)
        assert cfg.reference_search.max_references == 3
        assert cfg.reference_search.allow_watermarked is True
        assert cfg.reference_search.engines[0] == "bing"
        assert cfg.execution.batch_api_mode is False
        assert cfg.budget.warn_at_usd == 3.00
        assert cfg.budget.max_run_usd == 8.00
        assert cfg.budget.enforce_hard_cap is False

    def test_config_forbids_hardcoded_target_language_in_yaml(self, tmp_path: Path) -> None:
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text("language:\n  default_language: english\n  target_language: hindi\n", encoding="utf-8")
        with pytest.raises(ValidationError):
            load_config(yaml_path=bad_yaml, env={}, load_dotenv_file=False)
        with pytest.raises(ValidationError):
            LanguageConfig.model_validate({"default_language": "english", "target_language": "marathi"})

    def test_four_layer_precedence_defaults_yaml_env_overrides(self, tmp_path: Path) -> None:
        yaml_file = tmp_path / "storyboard.yaml"
        yaml_file.write_text(
            yaml.safe_dump(
                {
                    "video_gen": {"enabled": False, "resolution": "360p", "upscale_to_720p": True},
                    "execution": {"batch_api_mode": False, "parallel_batch_size": 3},
                    "budget": {"warn_at_usd": 4.0, "max_run_usd": 10.0},
                }
            ),
            encoding="utf-8",
        )
        dotenv_file = tmp_path / ".env"
        dotenv_file.write_text(
            "GEMINI_API_KEY=from-dotenv\n"
            "STORYBOARD_VIDEO_ENABLED=true\n"
            "STORYBOARD_VIDEO_RESOLUTION=720p\n"
            "STORYBOARD_BATCH_API_MODE=true\n",
            encoding="utf-8",
        )

        # Process env overrides .env; runtime overrides override everything.
        cfg = load_config(
            yaml_path=yaml_file,
            env_file=dotenv_file,
            env={
                "GEMINI_API_KEY": "from-process-env",
                "STORYBOARD__BUDGET__WARN_AT_USD": "5.5",
            },
            overrides={
                "video_gen.resolution": "360p",
                "budget": {"max_run_usd": 12.5},
            },
            load_dotenv_file=True,
        )

        assert cfg.gemini_api_key == "from-process-env"
        assert cfg.execution.parallel_batch_size == 3  # From YAML
        assert cfg.video_gen.enabled is True  # From .env
        assert cfg.execution.batch_api_mode is True  # From .env
        assert cfg.budget.warn_at_usd == 5.5  # From nested process env
        assert cfg.video_gen.resolution == "360p"  # From dotted runtime override
        assert cfg.budget.max_run_usd == 12.5  # From nested runtime override
        assert "gemini_api_key" not in cfg.safe_dump()

        # RV6 flat env overrides
        cfg_rv6_env = load_config(
            yaml_path=yaml_file,
            env={
                "STORYBOARD_DUAL_VOICE": "false",
                "STORYBOARD_TTS_SECONDARY_VOICE": "Aoede",
                "STORYBOARD_TTS_SPEAKING_RATE": "0.92",
                "STORYBOARD_PROCEDURAL_MUSIC": "false",
                "STORYBOARD_GUARANTEE_OPENING_HOOK": "false",
            },
            load_dotenv_file=False,
        )
        assert cfg_rv6_env.tts.dual_voice_enabled is False
        assert cfg_rv6_env.tts.secondary_voice == "Aoede"
        assert cfg_rv6_env.tts.speaking_rate == pytest.approx(0.92)
        assert cfg_rv6_env.bgm.procedural_music_enabled is False
        assert cfg_rv6_env.video_gen.guarantee_opening_hook_omni is False

        # RV7 flat env overrides
        cfg_rv7_env = load_config(
            yaml_path=yaml_file,
            env={
                "STORYBOARD_DEFER_SVG_TO_MASTER": "false",
                "STORYBOARD_TRANSLATED_WORD_POP": "false",
                "STORYBOARD_BGM_LIBRARY_MODE": "library_only",
            },
            load_dotenv_file=False,
        )
        assert cfg_rv7_env.image_gen.defer_svg_to_master is False
        assert cfg_rv7_env.subtitles.translated_word_pop is False
        assert cfg_rv7_env.bgm.library_mode == "library_only"
        with pytest.raises(ValidationError):
            StoryboardConfig.model_validate({"bgm": {"library_mode": "invalid_mode"}})

    def test_hard_invariants_enforced_by_pydantic(self) -> None:
        # max_calls_per_subscene hard ceiling <= 1
        with pytest.raises(ValidationError):
            StoryboardConfig.model_validate({"video_gen": {"max_calls_per_subscene": 2}})

        # video resolution supports only 360p or 720p
        cfg_720 = StoryboardConfig.model_validate({"video_gen": {"resolution": "720p"}})
        assert cfg_720.video_gen.resolution == "720p"
        with pytest.raises(ValidationError):
            StoryboardConfig.model_validate({"video_gen": {"resolution": "1080p"}})

        # reference cap <= 3
        with pytest.raises(ValidationError):
            StoryboardConfig.model_validate({"reference_search": {"max_references": 5}})

        # grid_layout supports 2x2, 3x2, 3x3 and auto-syncs rows/cols/panels_per_scene
        cfg_default = StoryboardConfig()
        assert (cfg_default.image_gen.grid_layout, cfg_default.image_gen.panels_per_scene) == ("2x2", 4)
        cfg_3x2 = cfg_default.with_overrides({"image_gen.grid_layout": "3x2"})
        assert (cfg_3x2.image_gen.grid_rows, cfg_3x2.image_gen.grid_cols, cfg_3x2.image_gen.panels_per_scene) == (
            2,
            3,
            6,
        )
        cfg_3x3 = cfg_default.with_overrides({"image_gen.grid_layout": "3x3"})
        assert (cfg_3x3.image_gen.grid_rows, cfg_3x3.image_gen.grid_cols, cfg_3x3.image_gen.panels_per_scene) == (
            3,
            3,
            9,
        )
        with pytest.raises(ValidationError):
            StoryboardConfig.model_validate({"image_gen": {"grid_layout": "4x4"}})

        # LivelinessConfig validation & overrides
        cfg_live = cfg_default.with_overrides(
            {"liveliness.enabled": False, "liveliness.backend": "python_layered", "liveliness.fps": 30}
        )
        assert cfg_live.liveliness.enabled is False
        assert cfg_live.liveliness.backend == "python_layered"
        assert cfg_live.liveliness.fps == 30
        with pytest.raises(ValidationError):
            StoryboardConfig.model_validate({"liveliness": {"backend": "invalid_backend"}})

        # RV3 AudioConfig, DrawConfig, SubtitlesConfig & ExecutionConfig transitions
        cfg_rv3 = cfg_default.with_overrides(
            {
                "draw.style": "tile_sweep",
                "execution.scene_transition": "fade",
                "execution.scene_transition_sec": 0.50,
                "execution.subscene_breath_sec": 0.40,
                "execution.scene_breath_sec": 0.80,
                "audio.enable_marker_foley": False,
                "audio.marker_foley_volume_db": -28.0,
                "subtitles.word_pop_enabled": False,
                "subtitles.words_per_chunk": 5,
                "image_gen.proactive_svg_callouts": False,
            }
        )
        assert cfg_rv3.draw.style == "tile_sweep"
        assert cfg_rv3.execution.scene_transition == "fade"
        assert cfg_rv3.execution.scene_transition_sec == pytest.approx(0.50)
        assert cfg_rv3.execution.subscene_breath_sec == pytest.approx(0.40)
        assert cfg_rv3.execution.scene_breath_sec == pytest.approx(0.80)
        for allowed_transition in ("smoothleft", "slideleft", "none"):
            override_cfg = cfg_default.with_overrides({"execution.scene_transition": allowed_transition})
            assert override_cfg.execution.scene_transition == allowed_transition
        assert cfg_rv3.audio.enable_marker_foley is False
        assert cfg_rv3.audio.marker_foley_volume_db == pytest.approx(-28.0)
        assert cfg_rv3.subtitles.word_pop_enabled is False
        assert cfg_rv3.subtitles.words_per_chunk == 5
        assert cfg_rv3.image_gen.proactive_svg_callouts is False
        cfg_pre = cfg_default.with_overrides(
            {"image_gen.zero_text_in_image_gen": False, "image_gen.svg_overlay_stage": "pre_video"}
        )
        assert cfg_pre.image_gen.zero_text_in_image_gen is False
        assert cfg_pre.image_gen.svg_overlay_stage == "pre_video"
        with pytest.raises(ValidationError):
            StoryboardConfig.model_validate({"image_gen": {"svg_overlay_stage": "mid_video"}})
        with pytest.raises(ValidationError):
            StoryboardConfig.model_validate({"draw": {"style": "invalid_style"}})
        with pytest.raises(ValidationError):
            StoryboardConfig.model_validate({"execution": {"scene_transition": "wipe_unknown"}})
        with pytest.raises(ValidationError):
            StoryboardConfig.model_validate({"execution": {"subscene_breath_sec": -0.1}})
        with pytest.raises(ValidationError):
            StoryboardConfig.model_validate({"execution": {"scene_breath_sec": -0.5}})
        with pytest.raises(ValidationError):
            StoryboardConfig.model_validate({"subtitles": {"words_per_chunk": 0}})

        # IntroOutroConfig overrides & validation
        cfg_io = cfg_default.with_overrides(
            {
                "intro_outro.enabled": False,
                "intro_outro.intro_duration_sec": 2.0,
                "intro_outro.outro_duration_sec": 4.0,
                "intro_outro.show_title_on_intro": False,
                "intro_outro.include_chime_audio": False,
                "intro_outro.chime_volume_db": -22.0,
            }
        )
        assert cfg_io.intro_outro.enabled is False
        assert cfg_io.intro_outro.intro_duration_sec == pytest.approx(2.0)
        assert cfg_io.intro_outro.outro_duration_sec == pytest.approx(4.0)
        assert cfg_io.intro_outro.show_title_on_intro is False
        assert cfg_io.intro_outro.include_chime_audio is False
        assert cfg_io.intro_outro.chime_volume_db == pytest.approx(-22.0)
        with pytest.raises(ValidationError):
            StoryboardConfig.model_validate({"intro_outro": {"intro_duration_sec": 0.0}})
        with pytest.raises(ValidationError):
            StoryboardConfig.model_validate({"intro_outro": {"chime_volume_db": 5.0}})

        # RV4 VideoGenConfig, LivelinessConfig, and AudioConfig overrides & validation
        cfg_rv4 = cfg_default.with_overrides(
            {
                "video_gen.hero_resolution": "360p",
                "video_gen.action_resolution": "720p",
                "video_gen.max_omni_ratio": 0.4,
                "video_gen.max_hero_clips_per_video": 2,
                "video_gen.max_action_clips_per_video": 3,
                "liveliness.use_motion_primitives_library": False,
                "audio.enable_sfx_library": False,
                "audio.sfx_library_dir": "custom/sfx",
                "audio.enable_ambient_bed": False,
                "audio.ambient_bed_volume_db": -32.0,
                "audio.enable_transition_whoosh": False,
                "audio.enable_callout_pop": False,
                "audio.enable_chapter_swell": False,
            }
        )
        assert cfg_rv4.video_gen.hero_resolution == "360p"
        assert cfg_rv4.video_gen.action_resolution == "720p"
        assert cfg_rv4.video_gen.max_omni_ratio == pytest.approx(0.4)
        assert cfg_rv4.video_gen.max_hero_clips_per_video == 2
        assert cfg_rv4.video_gen.max_action_clips_per_video == 3
        assert cfg_rv4.liveliness.use_motion_primitives_library is False
        assert cfg_rv4.audio.enable_sfx_library is False
        assert cfg_rv4.audio.sfx_library_dir == "custom/sfx"
        assert cfg_rv4.audio.enable_ambient_bed is False
        assert cfg_rv4.audio.ambient_bed_volume_db == pytest.approx(-32.0)
        assert cfg_rv4.audio.enable_transition_whoosh is False
        assert cfg_rv4.audio.enable_callout_pop is False
        assert cfg_rv4.audio.enable_chapter_swell is False
        with pytest.raises(ValidationError):
            StoryboardConfig.model_validate({"video_gen": {"max_omni_ratio": 1.5}})
        with pytest.raises(ValidationError):
            StoryboardConfig.model_validate({"video_gen": {"hero_resolution": "4K"}})
        with pytest.raises(ValidationError):
            StoryboardConfig.model_validate({"audio": {"ambient_bed_volume_db": 5.0}})

    @pytest.mark.parametrize(
        ("instruction", "explicit", "expected"),
        [
            ("Explain how quantum computers work", None, "english"),
            ("History of the Maratha Empire and Raigad Fort", None, "english"),
            ("Documentary on the war in French Indochina", None, "english"),
            ("Einstein's letter to German scientists in 1939", None, "english"),
            ("The French Revolution and European politics", None, "english"),
            ("Explain the war in French Indochina in Hindi", None, "hindi"),
            ("Create a video in Marathi about the war in French Indochina", None, "marathi"),
            ("Create a 2-scene whiteboard story about Newton in Hindi", None, "hindi"),
            ("Tell the story of Chhatrapati Shivaji in Marathi.", None, "marathi"),
            ("Make a Spanish narration about the solar system", None, "spanish"),
            ("Translate to French", None, "french"),
            ("Dub this documentary to Japanese", None, "japanese"),
            ("Translate this video into Marathi", None, "marathi"),
            ("Explain photosynthesis in Hinglish", None, "hindi"),
            ("Hindi mein photosynthesis samjhao", None, "hindi"),
            ("Marathi madhe katha sanga", None, "marathi"),
            ("मराठी भाषेत कथा सांगा", None, "marathi"),
            ("हिंदी में विज्ञान समझाएं", None, "hindi"),
            ("Create an English video", "mr", "marathi"),
            ("Create an English video", "hi", "hindi"),
            ("Create an English video", "hinglish", "hindi"),
            ("Create a Hindi video", "English", "english"),
        ],
    )
    def test_dynamic_target_language_resolution(
        self,
        instruction: str,
        explicit: str | None,
        expected: str,
    ) -> None:
        assert resolve_target_language(instruction, explicit_target=explicit) == expected


class TestModelCapabilityRegistry:
    """Verify thinking levels, API versions, batch gating, caching, and image config."""

    def test_thinking_config_replaces_broken_substring_check(self) -> None:
        reg = ModelCapabilityRegistry()

        # Gemini 4 Neon -> xhigh with zero leaked warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            neon_cfg = reg.build_generate_content_config("gemini-4-neon", thinking_level="xhigh")
        assert len(caught) == 0
        assert neon_cfg.thinking_config is not None
        assert str(neon_cfg.thinking_config.thinking_level.value).lower() == "xhigh"

        # Gemini 4 Helium & alias gemini-helium -> medium
        helium_cfg = reg.build_generate_content_config("gemini-4-helium", thinking_level="medium")
        assert helium_cfg.thinking_config is not None
        assert str(helium_cfg.thinking_config.thinking_level.value).lower() == "medium"
        assert reg.resolve_canonical_id("gemini-4-helium") == "gemini-helium"
        assert reg.supports_thinking("gemini-helium") is True

        # Non-thinking models containing "flash" MUST NOT receive ThinkingConfig!
        for non_thinking in (
            "gemini-omni-1.2-flash",
            "gemini-3.8-flash-lite-tts",
            "gemini-3.8-flash-tts",
            "gemini-transcribe-1",
            "lyria-3.5",
            "lyria-4",
        ):
            assert reg.supports_thinking(non_thinking) is False
            assert reg.build_thinking_config(non_thinking, thinking_level="high") is None
            gen_cfg = reg.build_generate_content_config(non_thinking, thinking_level="medium")
            assert gen_cfg.thinking_config is None

    def test_thinking_level_clamps_gracefully_for_gemini_3(self) -> None:
        reg = ModelCapabilityRegistry()
        thinking_cfg = reg.build_thinking_config("gemini-3.8-flash", thinking_level="xhigh")
        assert thinking_cfg is not None
        assert str(thinking_cfg.thinking_level.value).lower() == "high"

    def test_lyria_sets_v1beta_api_version(self) -> None:
        reg = ModelCapabilityRegistry()
        for model in ("lyria-3.5", "lyria-4", "lyria-5-preview"):
            assert reg.get_api_version(model) == "v1beta"
            http_opts = reg.get_client_http_options(model)
            assert isinstance(http_opts, types.HttpOptions)
            assert http_opts.api_version == "v1beta"

        assert reg.get_api_version("gemini-4-neon") is None
        assert reg.get_client_http_options("gemini-4-neon") is None

    def test_batch_api_config_gating_and_capabilities(self) -> None:
        reg = ModelCapabilityRegistry()
        cfg_off = StoryboardConfig(execution={"batch_api_mode": False})
        cfg_on = StoryboardConfig(execution={"batch_api_mode": True})

        # Off globally -> False everywhere
        assert cfg_off.should_use_batch("gemini-4-neon", reg) is False
        assert cfg_off.should_use_batch("gemini-nano-banana-3", reg) is False

        # On globally -> True ONLY for models with supports_batch=True
        assert cfg_on.should_use_batch("gemini-4-neon", reg) is True
        assert cfg_on.should_use_batch("gemini-4-helium", reg) is True
        assert cfg_on.should_use_batch("gemini-nano-banana-3", reg) is True
        assert cfg_on.should_use_batch("gemini-3.8-flash-lite-tts", reg) is True

        assert cfg_on.should_use_batch("gemini-omni-1.2-flash", reg) is False
        assert cfg_on.should_use_batch("gemini-transcribe-1", reg) is False
        assert cfg_on.should_use_batch("lyria-3.5", reg) is False
        assert cfg_on.should_use_batch("lyria-4", reg) is False

        # Context cache & image config capability flags
        assert reg.supports_context_cache("gemini-3.8-flash") is True
        assert reg.supports_context_cache("gemini-4-neon") is False
        assert reg.get("gemini-4-neon").supports_implicit_cache is True

        assert reg.supports_image_config("gemini-nano-banana-3") is True
        img_cfg = reg.build_generate_content_config(
            "gemini-nano-banana-3",
            image_size="2K",
            aspect_ratio="16:9",
        )
        assert img_cfg.image_config is not None
        assert img_cfg.image_config.image_size == "2K"
        assert img_cfg.image_config.aspect_ratio == "16:9"
        # Phase-0 empirical rule: Nano Banana 3 defaults to minimal thinking to avoid doubling 2K grid cost
        assert img_cfg.thinking_config is not None
        assert str(img_cfg.thinking_config.thinking_level.value).lower() == "minimal"

        # Non-image model ignores image_size cleanly
        llm_cfg = reg.build_generate_content_config("gemini-4-helium", image_size="2K")
        assert llm_cfg.image_config is None

    def test_legacy_config_shim_compatibility(self) -> None:
        assert legacy_config.DIRECTOR_MODEL == "gemini-4-neon"
        assert legacy_config.DIRECTOR_THINKING_LEVEL == "xhigh"
        assert legacy_config.DIRECTOR_REVISION_THINKING_LEVEL == "high"
        assert legacy_config.MODEL_NAME == "gemini-4-helium"
        assert legacy_config.IMAGE_GEN_MODEL == "gemini-nano-banana-3"
        assert legacy_config.GRID_LAYOUT == "2x2"
        assert legacy_config.PANELS_PER_SCENE == 4
        assert legacy_config.ENABLE_VEO is True
        assert legacy_config.VIDEO_PROVIDER == "gemini_omni"
        assert legacy_config.VEO_SCOPE == "agent_selective"
        assert legacy_config.HERO_VIDEO_RESOLUTION == "720p"
        assert legacy_config.ACTION_VIDEO_RESOLUTION == "360p"
        assert legacy_config.MAX_OMNI_RATIO == pytest.approx(0.12)
        assert legacy_config.MAX_HERO_CLIPS_PER_VIDEO == 2
        assert legacy_config.MAX_ACTION_CLIPS_PER_VIDEO == 2
        assert legacy_config.GUARANTEE_OPENING_HOOK_OMNI is True
        assert legacy_config.ENABLE_LIVELINESS is True
        assert legacy_config.LIVELINESS_MODEL == "gemini-4-neon"
        assert legacy_config.LIVELINESS_THINKING_LEVEL == "medium"
        assert legacy_config.USE_MOTION_PRIMITIVES_LIBRARY is True
        assert legacy_config.LIVELINESS_FPS == 24
        assert legacy_config.PROACTIVE_SVG_CALLOUTS is True
        assert legacy_config.ZERO_TEXT_IN_IMAGE_GEN is True
        assert legacy_config.SVG_OVERLAY_STAGE == "post_video"
        assert legacy_config.DEFER_SVG_TO_MASTER is True
        assert legacy_config.ENABLE_BGM is False
        assert legacy_config.BGM_DUCK_VOLUME_DB == pytest.approx(-22.0)
        assert legacy_config.BGM_LIBRARY_MODE == "reuse_or_generate"
        assert legacy_config.PROCEDURAL_MUSIC_ENABLED is True
        assert legacy_config.PROCEDURAL_MUSIC_VOLUME_DB == pytest.approx(-22.0)
        assert legacy_config.MUSIC_LIBRARY_DIR == "assets/bgm_library"
        assert legacy_config.DUAL_VOICE_ENABLED is True
        assert legacy_config.SECONDARY_TTS_VOICE == "Puck"
        assert legacy_config.PRIMARY_SPEAKER_NAME == "Host"
        assert legacy_config.SECONDARY_SPEAKER_NAME == "CoHost"
        assert legacy_config.TTS_TARGET_WPM == 112
        assert legacy_config.TTS_SPEAKING_RATE == pytest.approx(0.88)
        assert legacy_config.SINGLE_PASS_SCENE_NARRATION is True
        assert legacy_config.ENABLE_AUDIO_MASTERING is True
        assert legacy_config.ENABLE_MARKER_FOLEY is True
        assert legacy_config.MARKER_FOLEY_VOLUME_DB == pytest.approx(-24.0)
        assert legacy_config.ENABLE_SFX_LIBRARY is True
        assert legacy_config.SFX_LIBRARY_DIR == "assets/sfx_library"
        assert legacy_config.ENABLE_AMBIENT_BED is True
        assert legacy_config.AMBIENT_BED_VOLUME_DB == pytest.approx(-28.0)
        assert legacy_config.ENABLE_TRANSITION_WHOOSH is True
        assert legacy_config.ENABLE_CALLOUT_POP is True
        assert legacy_config.ENABLE_CHAPTER_SWELL is True
        assert legacy_config.DRAW_STYLE == "ink_stroke"
        assert legacy_config.SCENE_TRANSITION == "fadewhite"
        assert legacy_config.SCENE_TRANSITION_SEC == pytest.approx(0.45)
        assert legacy_config.SUBSCENE_BREATH_SEC == pytest.approx(0.35)
        assert legacy_config.SCENE_BREATH_SEC == pytest.approx(0.65)
        assert legacy_config.WORD_POP_SUBTITLES is True
        assert legacy_config.SUBTITLES_WORDS_PER_CHUNK == 4
        assert legacy_config.TRANSLATED_WORD_POP is True
        assert legacy_config.ENABLE_INTRO_OUTRO is True
        assert legacy_config.INTRO_DURATION_SEC == pytest.approx(2.5)
        assert legacy_config.OUTRO_DURATION_SEC == pytest.approx(3.0)
        assert legacy_config.SHOW_TITLE_ON_INTRO is True
        assert legacy_config.INCLUDE_CHIME_AUDIO is True
        assert legacy_config.CHIME_VOLUME_DB == pytest.approx(-18.0)
        assert legacy_config.TTS_MODEL == "gemini-3.8-flash-tts"
        assert legacy_config.DEFAULT_TTS_VOICE == "Sulafat"
        assert legacy_config.USE_MOTION_FIRST_FRAME_FOR_DRAWING is True
        assert legacy_config.DEFAULT_LANGUAGE == "english"
        assert legacy_config.MAX_REFERENCES_PER_SCENE == 3

        neon_gen = legacy_config.get_generation_config("gemini-4-neon", thinking_level="xhigh")
        assert neon_gen.thinking_config is not None
        omni_gen = legacy_config.get_generation_config("gemini-omni-1.2-flash")
        assert omni_gen.thinking_config is None


class TestManifestAndRunContext:
    """Verify atomic persistence, safe work_dir cleanup, and sub-scene video caps."""

    def test_atomic_save_and_load_round_trip(self, tmp_path: Path) -> None:
        manifest = RunManifest(
            run_id="run_test_001",
            title="Photosynthesis Explained",
            status="completed",
            source_language="english",
            target_language="english",
            scenes=[
                SceneManifestEntry(
                    scene_id="scene_01",
                    scene_number=1,
                    status="completed",
                    narration="Plants convert sunlight into energy.",
                    duration_seconds=32.5,
                    subscenes=[
                        SubSceneManifestEntry(
                            subscene_id="scene_01_sub_01",
                            panel_index=1,
                            narration_beat="Sunlight hits a green leaf.",
                            video_motion_used=False,
                        )
                    ],
                )
            ],
            artifacts=RunArtifacts(
                svg_overlays_path=str(tmp_path / "svg_overlays.json"),
                master_clean_video_path=str(tmp_path / "master_clean.mp4"),
                master_subtitled_videos={"english": str(tmp_path / "master_subtitled_english.mp4")},
                subtitles_srt={"english": str(tmp_path / "subtitles_english.srt")},
            ),
        )
        manifest_path = tmp_path / "manifest.json"
        save_manifest(manifest, manifest_path)
        loaded_manifest = load_manifest(manifest_path)
        assert loaded_manifest.run_id == "run_test_001"
        assert loaded_manifest.scenes[0].subscenes[0].subscene_id == "scene_01_sub_01"

        transcript = TranscriptDocument(
            run_id="run_test_001",
            language="english",
            duration_seconds=32.5,
            full_text="Plants convert sunlight into energy.",
            words=[TranscriptWord(word="Plants", start_sec=0.0, end_sec=0.45, confidence=0.99)],
            segments=[
                TranscriptSegment(
                    segment_id="seg_01",
                    scene_id="scene_01",
                    text="Plants convert sunlight into energy.",
                    start_sec=0.0,
                    end_sec=3.2,
                )
            ],
        )
        transcript_path = tmp_path / "transcript.json"
        save_transcript(transcript, transcript_path)
        loaded_transcript = load_transcript(transcript_path)
        assert loaded_transcript.words[0].word == "Plants"
        assert loaded_transcript.segments[0].scene_id == "scene_01"

        report = CostReport(run_id="run_test_001", total_cost_usd=0.42)
        report_path = tmp_path / "cost_report.json"
        save_cost_report(report, report_path)
        assert load_cost_report(report_path).total_cost_usd == pytest.approx(0.42)

        # No leftover temporary files
        assert not list(tmp_path.glob("*.tmp"))

    def test_cleanup_work_dir_requires_verified_outputs_and_blocks_traversal(self, tmp_path: Path) -> None:
        run_dir = tmp_path / "run_demo"
        work_dir = run_dir / "work"
        (work_dir / "panels").mkdir(parents=True)
        (work_dir / "panels" / "temp_frame.png").write_bytes(b"fake-png-data")

        # Missing verified outputs -> skips cleanup safely!
        skipped = cleanup_work_dir(run_dir)
        assert skipped.cleaned is False
        assert "unverified_outputs" in str(skipped.skipped_reason)
        assert work_dir.exists()

        # Create verified non-empty required artifacts + subtitled master
        for name in (
            "master_clean.mp4",
            "master_subtitled_english.mp4",
            "subtitles_english.srt",
            "manifest.json",
            "transcript.json",
            "cost_report.json",
        ):
            (run_dir / name).write_bytes(b"non-empty-verified-content")

        # Dry run reports counts without deleting
        dry = cleanup_work_dir(run_dir, dry_run=True)
        assert dry.cleaned is False
        assert dry.removed_files == 1
        assert work_dir.exists()

        # Real cleanup deletes work/ and preserves all root artifacts
        result = cleanup_work_dir(run_dir)
        assert result.cleaned is True
        assert result.removed_files == 1
        assert result.freed_bytes > 0
        assert not work_dir.exists()
        assert (run_dir / "master_clean.mp4").is_file()
        assert (run_dir / "transcript.json").is_file()

        # Path traversal & unsafe targets raise ValueError
        with pytest.raises(ValueError):
            cleanup_work_dir(run_dir, work_subdir="../escape")
        with pytest.raises(ValueError):
            cleanup_work_dir(run_dir, work_subdir="")
        with pytest.raises(ValueError):
            cleanup_work_dir(run_dir, work_subdir=str(tmp_path))

    def test_run_context_enforces_video_disabled_and_hard_max_calls_per_subscene(
        self, tmp_path: Path
    ) -> None:
        offline_pricing = PricingRegistry(
            pricing_config=PricingConfig(auto_fetch_online=False),
            cache_path=tmp_path / "cache.json",
        )

        ctx_off = create_run_context(
            run_id="run_video_off",
            output_dir=tmp_path / "off",
            config=StoryboardConfig(),
            overrides={"video_gen.enabled": False},
            pricing_registry=offline_pricing,
        )
        assert ctx_off.can_call_video("scene_01_sub_01") is False
        with pytest.raises(VideoCallLimitExceededError):
            ctx_off.assert_video_call_allowed("scene_01_sub_01")

        # Default RV2 config has video_gen.enabled=True with hard max_calls_per_subscene=1
        ctx_on = create_run_context(
            run_id="run_video_on",
            output_dir=tmp_path / "on",
            config=StoryboardConfig(),
            overrides={"video_gen.resolution": "360p"},
            pricing_registry=offline_pricing,
        )
        assert ctx_on.can_call_video("scene_01_sub_01") is True
        ctx_on.assert_video_call_allowed("scene_01_sub_01")
        assert ctx_on.record_video_call_success("scene_01_sub_01") == 1
        assert ctx_on.can_call_video("scene_01_sub_01") is False
        with pytest.raises(VideoCallLimitExceededError):
            ctx_on.assert_video_call_allowed("scene_01_sub_01")
        # Independent sub-scene is still allowed once
        assert ctx_on.can_call_video("scene_01_sub_02") is True
