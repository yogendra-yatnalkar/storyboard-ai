"""Model capability registry for Storyboard AI v2.

Replaces fragile substring heuristics (such as checking ``"flash" in model``)
with an explicit capability catalog supporting Gemini 4 thinking tiers
(including ``xhigh`` on ``gemini-4-neon`` and ``medium`` on ``gemini-4-helium``),
``v1beta`` client routing for Lyria music models, Batch API gating, context
caching capabilities, and image config capabilities.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, Dict, Literal, Optional, Sequence, Tuple

from google.genai import types
from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

Modality = Literal["llm", "image", "tts", "transcribe", "video", "bgm", "research"]

_THINKING_LEVEL_ORDER: Tuple[str, ...] = ("minimal", "low", "medium", "high", "xhigh")
_KNOWN_SDK_ENUM_LEVELS = frozenset({"minimal", "low", "medium", "high"})


class ModelCapability(BaseModel):
    """Immutable capability descriptor for a Gemini / Google AI Studio model."""

    model_config = ConfigDict(frozen=True)

    model_id: str
    canonical_id: str
    modality: Modality
    supports_thinking: bool = False
    supported_thinking_levels: Tuple[str, ...] = ()
    default_thinking_level: Optional[str] = None
    api_version: Optional[str] = None
    supports_batch: bool = False
    supports_context_cache: bool = False
    supports_implicit_cache: bool = False
    supports_image_config: bool = False
    supports_grounding: bool = False
    supports_native_pdf: bool = False
    context_window_tokens: Optional[int] = None


def _normalize_model_id(model_id: str) -> str:
    cleaned = (model_id or "").strip()
    if cleaned.lower().startswith("models/"):
        cleaned = cleaned[len("models/") :]
    return cleaned.lower()


def _default_capabilities() -> Tuple[Tuple[ModelCapability, Tuple[str, ...]], ...]:
    """Built-in capability catalog for Storyboard AI v2 supported models."""
    gemini4_levels = ("minimal", "low", "medium", "high", "xhigh")
    gemini3_levels = ("minimal", "low", "medium", "high")

    return (
        (
            ModelCapability(
                model_id="gemini-4-carbon",
                canonical_id="gemini-4-carbon",
                modality="llm",
                supports_thinking=True,
                supported_thinking_levels=gemini4_levels,
                default_thinking_level="high",
                supports_batch=True,
                supports_context_cache=False,
                supports_implicit_cache=True,
                supports_image_config=False,
                supports_grounding=True,
                supports_native_pdf=True,
                context_window_tokens=1_000_000,
            ),
            (),
        ),
        (
            ModelCapability(
                model_id="gemini-4-neon",
                canonical_id="gemini-4-neon",
                modality="llm",
                supports_thinking=True,
                supported_thinking_levels=gemini4_levels,
                default_thinking_level="xhigh",
                supports_batch=True,
                supports_context_cache=False,
                supports_implicit_cache=True,
                supports_image_config=False,
                supports_grounding=True,
                supports_native_pdf=True,
                context_window_tokens=1_000_000,
            ),
            ("gemini-neon",),
        ),
        (
            ModelCapability(
                model_id="gemini-4-helium",
                canonical_id="gemini-helium",
                modality="llm",
                supports_thinking=True,
                supported_thinking_levels=gemini4_levels,
                default_thinking_level="medium",
                supports_batch=True,
                supports_context_cache=False,
                supports_implicit_cache=True,
                supports_image_config=False,
                supports_grounding=True,
                supports_native_pdf=True,
                context_window_tokens=1_000_000,
            ),
            ("gemini-helium",),
        ),
        (
            ModelCapability(
                model_id="gemini-4-hydrogen",
                canonical_id="gemini-4-hydrogen",
                modality="llm",
                supports_thinking=True,
                supported_thinking_levels=gemini4_levels,
                default_thinking_level="medium",
                supports_batch=True,
                supports_context_cache=False,
                supports_implicit_cache=True,
                supports_image_config=False,
                supports_grounding=True,
                supports_native_pdf=True,
                context_window_tokens=1_000_000,
            ),
            ("gemini-hydrogen",),
        ),
        (
            ModelCapability(
                model_id="gemini-3.8-flash",
                canonical_id="gemini-3.8-flash",
                modality="llm",
                supports_thinking=True,
                supported_thinking_levels=gemini3_levels,
                default_thinking_level="medium",
                supports_batch=True,
                supports_context_cache=True,
                supports_implicit_cache=True,
                supports_image_config=False,
                supports_grounding=True,
                supports_native_pdf=True,
                context_window_tokens=1_000_000,
            ),
            (),
        ),
        (
            ModelCapability(
                model_id="gemini-3.5-flash-lite",
                canonical_id="gemini-3.5-flash-lite",
                modality="llm",
                supports_thinking=True,
                supported_thinking_levels=gemini3_levels,
                default_thinking_level="low",
                supports_batch=True,
                supports_context_cache=True,
                supports_implicit_cache=True,
                supports_image_config=False,
                supports_grounding=True,
                supports_native_pdf=True,
                context_window_tokens=1_000_000,
            ),
            (),
        ),
        (
            ModelCapability(
                model_id="gemini-nano-banana-3",
                canonical_id="gemini-nano-banana-3",
                modality="image",
                supports_thinking=True,
                supported_thinking_levels=gemini3_levels,
                default_thinking_level="minimal",
                supports_batch=True,
                supports_context_cache=False,
                supports_implicit_cache=False,
                supports_image_config=True,
                supports_grounding=True,
                supports_native_pdf=False,
            ),
            (),
        ),
        (
            ModelCapability(
                model_id="gemini-nano-banana-2.1",
                canonical_id="gemini-nano-banana-2.1",
                modality="image",
                supports_thinking=False,
                supported_thinking_levels=(),
                default_thinking_level=None,
                supports_batch=True,
                supports_context_cache=False,
                supports_image_config=True,
                supports_grounding=True,
            ),
            (),
        ),
        (
            ModelCapability(
                model_id="gemini-3.1-flash-image",
                canonical_id="gemini-3.1-flash-image",
                modality="image",
                supports_thinking=False,
                supported_thinking_levels=(),
                default_thinking_level=None,
                supports_batch=True,
                supports_context_cache=False,
                supports_image_config=True,
                supports_grounding=True,
            ),
            (),
        ),
        (
            ModelCapability(
                model_id="gemini-3-pro-image",
                canonical_id="gemini-3-pro-image",
                modality="image",
                supports_thinking=False,
                supported_thinking_levels=(),
                default_thinking_level=None,
                supports_batch=True,
                supports_context_cache=False,
                supports_image_config=True,
                supports_grounding=True,
            ),
            (),
        ),
        (
            ModelCapability(
                model_id="gemini-3.8-flash-lite-tts",
                canonical_id="gemini-3.8-flash-lite-tts",
                modality="tts",
                supports_thinking=False,
                supported_thinking_levels=(),
                default_thinking_level=None,
                supports_batch=True,
                supports_context_cache=False,
                supports_image_config=False,
            ),
            (),
        ),
        (
            ModelCapability(
                model_id="gemini-3.8-flash-tts",
                canonical_id="gemini-3.8-flash-tts",
                modality="tts",
                supports_thinking=False,
                supported_thinking_levels=(),
                default_thinking_level=None,
                supports_batch=True,
                supports_context_cache=False,
                supports_image_config=False,
            ),
            (),
        ),
        (
            ModelCapability(
                model_id="gemini-transcribe-1",
                canonical_id="gemini-transcribe-1",
                modality="transcribe",
                supports_thinking=False,
                supported_thinking_levels=(),
                default_thinking_level=None,
                supports_batch=False,
                supports_context_cache=False,
                supports_image_config=False,
            ),
            (),
        ),
        (
            ModelCapability(
                model_id="gemini-omni-1.2-flash",
                canonical_id="gemini-omni-1.2-flash",
                modality="video",
                supports_thinking=False,
                supported_thinking_levels=(),
                default_thinking_level=None,
                supports_batch=False,
                supports_context_cache=False,
                supports_image_config=False,
            ),
            (),
        ),
        (
            ModelCapability(
                model_id="veo-3.1-lite-generate-preview",
                canonical_id="veo-3.1-lite-generate-preview",
                modality="video",
                supports_thinking=False,
                supported_thinking_levels=(),
                default_thinking_level=None,
                supports_batch=False,
                supports_context_cache=False,
                supports_image_config=False,
            ),
            (),
        ),
        (
            ModelCapability(
                model_id="lyria-3.5",
                canonical_id="lyria-3.5",
                modality="bgm",
                supports_thinking=False,
                supported_thinking_levels=(),
                default_thinking_level=None,
                api_version="v1beta",
                supports_batch=False,
                supports_context_cache=False,
                supports_image_config=False,
            ),
            (),
        ),
        (
            ModelCapability(
                model_id="lyria-4",
                canonical_id="lyria-4",
                modality="bgm",
                supports_thinking=False,
                supported_thinking_levels=(),
                default_thinking_level=None,
                api_version="v1beta",
                supports_batch=False,
                supports_context_cache=False,
                supports_image_config=False,
            ),
            (),
        ),
        (
            ModelCapability(
                model_id="deep-research-preview-04-2026",
                canonical_id="deep-research-preview-04-2026",
                modality="research",
                supports_thinking=False,
                supported_thinking_levels=(),
                default_thinking_level=None,
                supports_batch=False,
                supports_context_cache=False,
                supports_image_config=False,
                supports_grounding=True,
            ),
            (),
        ),
    )


class ModelCapabilityRegistry:
    """Registry resolving model capabilities, API versions, and SDK configs."""

    def __init__(self) -> None:
        self._capabilities: Dict[str, ModelCapability] = {}
        self._aliases: Dict[str, str] = {}
        for capability, aliases in _default_capabilities():
            self.register(capability, aliases=aliases)

    def register(
        self,
        capability: ModelCapability,
        aliases: Sequence[str] = (),
    ) -> None:
        """Register or override a model capability and optional aliases."""
        key = _normalize_model_id(capability.model_id)
        self._capabilities[key] = capability
        canonical_key = _normalize_model_id(capability.canonical_id)
        if canonical_key and canonical_key != key:
            self._aliases[canonical_key] = key
        for alias in aliases:
            alias_key = _normalize_model_id(alias)
            if alias_key and alias_key != key:
                self._aliases[alias_key] = key

    def _infer_fallback(self, model_id: str) -> ModelCapability:
        """Structured family fallback for newly released / custom model IDs."""
        norm = _normalize_model_id(model_id)

        # Prefix match against registered base models (e.g. gemini-4-neon-001)
        for registered_key in sorted(self._capabilities.keys(), key=len, reverse=True):
            if norm.startswith(f"{registered_key}-") or norm.startswith(f"{registered_key}@"):
                base = self._capabilities[registered_key]
                return base.model_copy(update={"model_id": norm})

        if norm.startswith("lyria-"):
            return ModelCapability(
                model_id=norm,
                canonical_id=norm,
                modality="bgm",
                api_version="v1beta",
                supports_batch=False,
            )
        if norm.startswith("veo-") or "omni" in norm:
            return ModelCapability(
                model_id=norm,
                canonical_id=norm,
                modality="video",
                supports_batch=False,
            )
        if norm.endswith("-tts") or "-tts-" in norm:
            return ModelCapability(
                model_id=norm,
                canonical_id=norm,
                modality="tts",
                supports_batch=True,
            )
        if "transcribe" in norm:
            return ModelCapability(
                model_id=norm,
                canonical_id=norm,
                modality="transcribe",
                supports_batch=False,
            )
        if "nano-banana" in norm or "-image" in norm:
            return ModelCapability(
                model_id=norm,
                canonical_id=norm,
                modality="image",
                supports_batch=True,
                supports_image_config=True,
            )
        if norm.startswith("gemini-4-") or norm.startswith("gemini-5-"):
            return ModelCapability(
                model_id=norm,
                canonical_id=norm,
                modality="llm",
                supports_thinking=True,
                supported_thinking_levels=_THINKING_LEVEL_ORDER,
                default_thinking_level="medium",
                supports_batch=True,
                supports_implicit_cache=True,
                supports_grounding=True,
                supports_native_pdf=True,
            )
        return ModelCapability(
            model_id=norm,
            canonical_id=norm,
            modality="llm",
            supports_thinking=False,
            supports_batch=False,
        )

    def get(self, model_id: str) -> ModelCapability:
        """Return capability descriptor for ``model_id``."""
        norm = _normalize_model_id(model_id)
        if norm in self._capabilities:
            return self._capabilities[norm]
        if norm in self._aliases:
            return self._capabilities[self._aliases[norm]]
        return self._infer_fallback(norm)

    def resolve_canonical_id(self, model_id: str) -> str:
        """Return the canonical pricing/API model ID for ``model_id``."""
        return self.get(model_id).canonical_id

    def supports_thinking(self, model_id: str) -> bool:
        return self.get(model_id).supports_thinking

    def supports_batch(self, model_id: str) -> bool:
        return self.get(model_id).supports_batch

    def supports_context_cache(self, model_id: str) -> bool:
        return self.get(model_id).supports_context_cache

    def supports_image_config(self, model_id: str) -> bool:
        return self.get(model_id).supports_image_config

    def get_api_version(self, model_id: str) -> Optional[str]:
        return self.get(model_id).api_version

    def get_client_http_options(self, model_id: str) -> Optional[types.HttpOptions]:
        """Return ``types.HttpOptions`` when a model requires a specific API version."""
        api_version = self.get_api_version(model_id)
        if not api_version:
            return None
        return types.HttpOptions(api_version=api_version)

    def should_use_batch(self, model_id: str, batch_api_mode: bool) -> bool:
        """Return True only when batch mode is enabled AND the model supports Batch API."""
        return bool(batch_api_mode and self.supports_batch(model_id))

    def _resolve_thinking_level(
        self,
        cap: ModelCapability,
        requested: Optional[str],
    ) -> Optional[str]:
        if not cap.supports_thinking:
            return None
        raw = requested if requested is not None else cap.default_thinking_level
        if not raw:
            return None
        level = str(raw).strip().lower()
        if not level:
            return None
        if not cap.supported_thinking_levels:
            return level
        if level in cap.supported_thinking_levels:
            return level

        # Clamp requested level cleanly to highest supported level without crashing.
        if level in _THINKING_LEVEL_ORDER:
            req_idx = _THINKING_LEVEL_ORDER.index(level)
            supported_ordered = [lv for lv in _THINKING_LEVEL_ORDER if lv in cap.supported_thinking_levels]
            clamped = supported_ordered[min(req_idx, len(supported_ordered) - 1)]
            logger.warning(
                "Thinking level '%s' is not supported by %s; clamping to '%s'.",
                level,
                cap.model_id,
                clamped,
            )
            return clamped

        raise ValueError(
            f"Invalid thinking_level '{requested}' for model '{cap.model_id}'. "
            f"Supported levels: {cap.supported_thinking_levels}"
        )

    def build_thinking_config(
        self,
        model_id: str,
        thinking_level: Optional[str] = None,
        include_thoughts: Optional[bool] = None,
    ) -> Optional[types.ThinkingConfig]:
        """Build a ``google.genai.types.ThinkingConfig`` if the model supports thinking."""
        cap = self.get(model_id)
        resolved = self._resolve_thinking_level(cap, thinking_level)
        if resolved is None:
            return None

        sdk_level = resolved.upper() if resolved in _KNOWN_SDK_ENUM_LEVELS else resolved
        kwargs: Dict[str, Any] = {"thinking_level": sdk_level}
        if include_thoughts is not None:
            kwargs["include_thoughts"] = include_thoughts

        # google-genai 2.31 accepts forward-compatible levels like "xhigh" via
        # dynamic enum member creation while emitting a benign UserWarning.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*is not a valid ThinkingLevel.*",
                category=UserWarning,
            )
            return types.ThinkingConfig(**kwargs)

    def build_generate_content_config(
        self,
        model_id: str,
        thinking_level: Optional[str] = None,
        include_thoughts: Optional[bool] = None,
        image_size: Optional[str] = None,
        aspect_ratio: Optional[str] = None,
        **kwargs: Any,
    ) -> types.GenerateContentConfig:
        """Build a capability-aware ``types.GenerateContentConfig`` for ``model_id``."""
        cap = self.get(model_id)
        cfg_args: Dict[str, Any] = dict(kwargs)

        if "thinking_config" not in cfg_args:
            thinking_cfg = self.build_thinking_config(
                model_id=model_id,
                thinking_level=thinking_level,
                include_thoughts=include_thoughts,
            )
            if thinking_cfg is not None:
                cfg_args["thinking_config"] = thinking_cfg

        if "image_config" not in cfg_args and (image_size is not None or aspect_ratio is not None):
            if cap.supports_image_config:
                img_kwargs: Dict[str, Any] = {}
                if image_size is not None:
                    img_kwargs["image_size"] = image_size
                if aspect_ratio is not None:
                    img_kwargs["aspect_ratio"] = aspect_ratio
                cfg_args["image_config"] = types.ImageConfig(**img_kwargs)
            else:
                logger.warning(
                    "Ignoring image_config parameters for non-image model '%s'.",
                    cap.model_id,
                )

        return types.GenerateContentConfig(**cfg_args)


default_model_registry = ModelCapabilityRegistry()


def get_model_registry() -> ModelCapabilityRegistry:
    """Return the default process-wide read-only model capability registry."""
    return default_model_registry
