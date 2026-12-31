"""Per-run isolated live cost engine and ADK ``CostTrackingPlugin``.

Architecture invariants:
- NO global singleton ledger mutation: every run owns an isolated ``RunCostLedger``
  bound via Python ``contextvars``.
- Captures prompt, output, ``thoughts_token_count``, ``cached_content_token_count``,
  ``tool_use_prompt_token_count``, grounding ``web_search_queries``, images, TTS
  seconds, transcribe seconds, video seconds (post-success only!), Lyria tracks,
  and Cloud Run SAM 3 GPU seconds.
- Outputs itemized ``cost_report.json`` broken down by scene, sub-scene, agent,
  modality, model, total USD, and USD/min.
"""

from __future__ import annotations

import logging
import threading
from contextvars import ContextVar, Token
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types

from core.config import BudgetConfig
from core.manifest import (
    BudgetStatus,
    CostEvent,
    CostReport,
    CostTotals,
    EntityCostSummary,
    save_cost_report,
)
from core.pricing_registry import PricingRegistry, get_pricing_registry

logger = logging.getLogger(__name__)


class BudgetExceededError(RuntimeError):
    """Raised when ``enforce_hard_cap=True`` and cumulative run spend hits ``max_run_usd``."""


# ---------------------------------------------------------------------------
# ContextVar Isolation for Active Ledger & Attribution Tags
# ---------------------------------------------------------------------------

_CURRENT_LEDGER_VAR: ContextVar[Optional["RunCostLedger"]] = ContextVar(
    "storyboard_current_ledger", default=None
)
_CURRENT_SCENE_VAR: ContextVar[Optional[str]] = ContextVar(
    "storyboard_current_scene_id", default=None
)
_CURRENT_SUBSCENE_VAR: ContextVar[Optional[str]] = ContextVar(
    "storyboard_current_subscene_id", default=None
)
_CURRENT_AGENT_VAR: ContextVar[Optional[str]] = ContextVar(
    "storyboard_current_agent_name", default=None
)


def get_current_ledger() -> Optional["RunCostLedger"]:
    """Return the active run-scoped ``RunCostLedger`` for the current async/thread context."""
    return _CURRENT_LEDGER_VAR.get()


def get_current_attribution() -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Return ``(scene_id, subscene_id, agent_name)`` from current ``contextvars``."""
    return (
        _CURRENT_SCENE_VAR.get(),
        _CURRENT_SUBSCENE_VAR.get(),
        _CURRENT_AGENT_VAR.get(),
    )


class AttributionScope:
    """Dual sync/async context manager setting scene/sub-scene/agent cost attribution."""

    def __init__(
        self,
        scene_id: Optional[str] = None,
        subscene_id: Optional[str] = None,
        agent_name: Optional[str] = None,
    ) -> None:
        self._scene_id = scene_id
        self._subscene_id = subscene_id
        self._agent_name = agent_name
        self._tokens: List[Tuple[ContextVar[Optional[str]], Token[Optional[str]]]] = []

    def __enter__(self) -> "AttributionScope":
        self._tokens.clear()
        if self._scene_id is not None:
            self._tokens.append((_CURRENT_SCENE_VAR, _CURRENT_SCENE_VAR.set(self._scene_id)))
        if self._subscene_id is not None:
            self._tokens.append(
                (_CURRENT_SUBSCENE_VAR, _CURRENT_SUBSCENE_VAR.set(self._subscene_id))
            )
        if self._agent_name is not None:
            self._tokens.append((_CURRENT_AGENT_VAR, _CURRENT_AGENT_VAR.set(self._agent_name)))
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback_obj: Any) -> None:
        del exc_type, exc, traceback_obj
        for var, tok in reversed(self._tokens):
            var.reset(tok)
        self._tokens.clear()

    async def __aenter__(self) -> "AttributionScope":
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc: Any, traceback_obj: Any) -> None:
        self.__exit__(exc_type, exc, traceback_obj)


def attribution_scope(
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
    agent_name: Optional[str] = None,
) -> AttributionScope:
    """Enter a scoped cost-attribution context safe under concurrent ``asyncio.gather``."""
    return AttributionScope(
        scene_id=scene_id,
        subscene_id=subscene_id,
        agent_name=agent_name,
    )


# ---------------------------------------------------------------------------
# Metadata Extraction Helpers
# ---------------------------------------------------------------------------


def _read_attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _int_metric(obj: Any, *names: str) -> int:
    for name in names:
        val = _read_attr_or_key(obj, name, None)
        if val is not None:
            return max(0, int(val))
    return 0


def extract_usage_tokens(usage_metadata: Any) -> Dict[str, int]:
    """Extract billable token counters from GenerateContent, REST camelCase, or Interactions usage."""
    if usage_metadata is None:
        return {
            "prompt_tokens": 0,
            "output_tokens": 0,
            "thoughts_tokens": 0,
            "cached_tokens": 0,
            "tool_use_prompt_tokens": 0,
        }
    return {
        "prompt_tokens": _int_metric(
            usage_metadata, "prompt_token_count", "promptTokenCount", "total_input_tokens"
        ),
        "output_tokens": _int_metric(
            usage_metadata, "candidates_token_count", "candidatesTokenCount", "total_output_tokens"
        ),
        "thoughts_tokens": _int_metric(
            usage_metadata, "thoughts_token_count", "thoughtsTokenCount", "total_thought_tokens"
        ),
        "cached_tokens": _int_metric(
            usage_metadata,
            "cached_content_token_count",
            "cachedContentTokenCount",
            "total_cached_tokens",
        ),
        "tool_use_prompt_tokens": _int_metric(
            usage_metadata,
            "tool_use_prompt_token_count",
            "toolUsePromptTokenCount",
            "total_tool_use_tokens",
        ),
    }


def extract_output_modality_tokens(usage_metadata: Any) -> Dict[str, int]:
    """Extract per-modality output token counts from SDK details or Interactions API usage."""
    if usage_metadata is None:
        return {}
    entries = (
        _read_attr_or_key(usage_metadata, "candidates_tokens_details")
        or _read_attr_or_key(usage_metadata, "candidatesTokensDetails")
        or _read_attr_or_key(usage_metadata, "output_tokens_by_modality")
        or _read_attr_or_key(usage_metadata, "outputTokensByModality")
        or []
    )
    modality_counts: Dict[str, int] = {}
    for item in entries:
        raw_mod = _read_attr_or_key(item, "modality", "")
        if hasattr(raw_mod, "value"):
            raw_mod = raw_mod.value
        mod_key = str(raw_mod or "").strip().lower()
        if not mod_key:
            continue
        tok_count = _int_metric(item, "token_count", "tokenCount", "tokens")
        modality_counts[mod_key] = modality_counts.get(mod_key, 0) + tok_count
    return modality_counts


def extract_grounding_query_count(grounding_metadata: Any) -> int:
    """Count billed grounding search queries from ``GroundingMetadata``."""
    if grounding_metadata is None:
        return 0
    web_queries = _read_attr_or_key(grounding_metadata, "web_search_queries") or []
    img_queries = _read_attr_or_key(grounding_metadata, "image_search_queries") or []
    return len(web_queries) + len(img_queries)


# ---------------------------------------------------------------------------
# RunCostLedger
# ---------------------------------------------------------------------------


def _accumulate_entity(target: Dict[str, EntityCostSummary], key: str, event: CostEvent) -> None:
    summary = target.get(key)
    if summary is None:
        summary = EntityCostSummary()
        target[key] = summary
    summary.cost_usd = round(summary.cost_usd + event.cost_usd, 8)
    summary.event_count += 1
    summary.prompt_tokens += event.prompt_tokens
    summary.output_tokens += event.output_tokens
    summary.thoughts_tokens += event.thoughts_tokens
    summary.cached_tokens += event.cached_tokens
    summary.tool_use_prompt_tokens += event.tool_use_prompt_tokens
    summary.grounding_queries += event.grounding_queries
    summary.images += event.images
    summary.tts_seconds = round(summary.tts_seconds + event.tts_seconds, 4)
    summary.transcribe_seconds = round(summary.transcribe_seconds + event.transcribe_seconds, 4)
    summary.video_seconds = round(summary.video_seconds + event.video_seconds, 4)
    summary.bgm_tracks += event.bgm_tracks
    summary.sam3_gpu_seconds = round(summary.sam3_gpu_seconds + event.sam3_gpu_seconds, 4)


class RunCostLedger:
    """Thread-safe, per-run isolated cost accounting ledger."""

    def __init__(
        self,
        run_id: str,
        pricing_registry: Optional[PricingRegistry] = None,
        budget_config: Optional[BudgetConfig] = None,
        as_of: Optional[date] = None,
    ) -> None:
        self.run_id = run_id
        self.pricing_registry = pricing_registry or get_pricing_registry()
        self.budget_config = budget_config or BudgetConfig()
        self.as_of = as_of
        self._lock = threading.RLock()
        self._events: List[CostEvent] = []
        self._total_cost_usd: float = 0.0
        self._soft_warn_emitted: bool = False

    def reset(self) -> None:
        """Clear all recorded events and counters for this ledger instance."""
        with self._lock:
            self._events.clear()
            self._total_cost_usd = 0.0
            self._soft_warn_emitted = False

    def load_events(self, events: List[CostEvent]) -> None:
        """Hydrate prior persisted ``CostEvent`` records into this ledger."""
        with self._lock:
            self._events = list(events)
            self._total_cost_usd = sum(ev.cost_usd for ev in self._events)
            self._soft_warn_emitted = self._total_cost_usd >= self.budget_config.warn_at_usd

    @property
    def total_cost_usd(self) -> float:
        with self._lock:
            return self._total_cost_usd

    @property
    def events(self) -> List[CostEvent]:
        with self._lock:
            return list(self._events)

    def _resolve_tags(
        self,
        agent_name: Optional[str],
        scene_id: Optional[str],
        subscene_id: Optional[str],
    ) -> Tuple[str, Optional[str], Optional[str]]:
        ctx_scene, ctx_subscene, ctx_agent = get_current_attribution()
        eff_agent = agent_name or ctx_agent or "unknown"
        eff_scene = scene_id if scene_id is not None else ctx_scene
        eff_subscene = subscene_id if subscene_id is not None else ctx_subscene
        return eff_agent, eff_scene, eff_subscene

    def _append_event(self, event: CostEvent) -> CostEvent:
        with self._lock:
            self._events.append(event)
            self._total_cost_usd += event.cost_usd
            if (
                not self._soft_warn_emitted
                and self._total_cost_usd >= self.budget_config.warn_at_usd
            ):
                self._soft_warn_emitted = True
                logger.warning(
                    "[CostLedger:%s] Soft budget warning threshold reached: $%.4f >= $%.2f",
                    self.run_id,
                    self._total_cost_usd,
                    self.budget_config.warn_at_usd,
                )
        return event

    def is_soft_warning_triggered(self) -> bool:
        return self.total_cost_usd >= self.budget_config.warn_at_usd

    def is_hard_cap_exceeded(self) -> bool:
        cap = self.budget_config.max_run_usd
        return bool(
            self.budget_config.enforce_hard_cap
            and cap is not None
            and self.total_cost_usd >= cap
        )

    def check_budget(self, raise_on_hard_cap: bool = True) -> BudgetStatus:
        """Evaluate soft warning and optional hard cap; raise only if hard cap enforced."""
        status = BudgetStatus(
            warn_at_usd=self.budget_config.warn_at_usd,
            max_run_usd=self.budget_config.max_run_usd,
            enforce_hard_cap=self.budget_config.enforce_hard_cap,
            warning_triggered=self.is_soft_warning_triggered(),
            hard_cap_exceeded=self.is_hard_cap_exceeded(),
        )
        if raise_on_hard_cap and status.hard_cap_exceeded:
            raise BudgetExceededError(
                f"Run '{self.run_id}' exceeded hard budget cap: "
                f"${self.total_cost_usd:.4f} >= ${self.budget_config.max_run_usd:.2f}"
            )
        return status

    def record_llm_usage(
        self,
        model_id: str,
        usage_metadata: Any = None,
        grounding_metadata: Any = None,
        prompt_tokens: int = 0,
        output_tokens: int = 0,
        thoughts_tokens: int = 0,
        cached_tokens: int = 0,
        tool_use_prompt_tokens: int = 0,
        grounding_queries: int = 0,
        batch_mode: bool = False,
        agent_name: Optional[str] = None,
        scene_id: Optional[str] = None,
        subscene_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CostEvent:
        """Record an LLM call capturing prompt, output, thoughts, cache, tool prompt, and grounding."""
        extracted = extract_usage_tokens(usage_metadata)
        p_tok = prompt_tokens or extracted["prompt_tokens"]
        o_tok = output_tokens or extracted["output_tokens"]
        th_tok = thoughts_tokens or extracted["thoughts_tokens"]
        c_tok = cached_tokens or extracted["cached_tokens"]
        tu_tok = tool_use_prompt_tokens or extracted["tool_use_prompt_tokens"]
        g_queries = grounding_queries or extract_grounding_query_count(grounding_metadata)

        cost_usd, breakdown = self.pricing_registry.calculate_llm_cost(
            model_id=model_id,
            prompt_tokens=p_tok,
            output_tokens=o_tok,
            thoughts_tokens=th_tok,
            cached_tokens=c_tok,
            tool_use_prompt_tokens=tu_tok,
            grounding_queries=g_queries,
            batch=batch_mode,
            as_of=self.as_of,
        )
        eff_agent, eff_scene, eff_subscene = self._resolve_tags(agent_name, scene_id, subscene_id)
        return self._append_event(
            CostEvent(
                modality="llm",
                model_id=model_id,
                agent_name=eff_agent,
                scene_id=eff_scene,
                subscene_id=eff_subscene,
                batch_mode=batch_mode,
                prompt_tokens=p_tok,
                output_tokens=o_tok,
                thoughts_tokens=th_tok,
                cached_tokens=c_tok,
                tool_use_prompt_tokens=tu_tok,
                grounding_queries=g_queries,
                cost_usd=cost_usd,
                breakdown_usd=breakdown,
                metadata=dict(metadata or {}),
            )
        )

    def record_image_generation(
        self,
        model_id: str,
        count: int = 1,
        resolution: str = "2K",
        usage_metadata: Any = None,
        grounding_metadata: Any = None,
        batch_mode: bool = False,
        agent_name: Optional[str] = None,
        scene_id: Optional[str] = None,
        subscene_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CostEvent:
        """Record storyboard/image generation cost without double-billing image output tokens."""
        extracted = extract_usage_tokens(usage_metadata)
        modality_out = extract_output_modality_tokens(usage_metadata)
        if "text" in modality_out:
            output_text_tokens = modality_out["text"]
        elif "image" in modality_out:
            output_text_tokens = max(0, extracted["output_tokens"] - modality_out["image"])
        elif count > 0:
            # Nano Banana places image output tokens (e.g. 1680 for 2K) inside candidates_token_count;
            # when modality details are absent, do not double-bill them as text output alongside per_image_usd.
            output_text_tokens = 0
        else:
            output_text_tokens = extracted["output_tokens"]

        g_queries = extract_grounding_query_count(grounding_metadata)
        cost_usd, breakdown = self.pricing_registry.calculate_image_cost(
            model_id=model_id,
            count=count,
            resolution=resolution,
            prompt_tokens=extracted["prompt_tokens"],
            output_text_tokens=output_text_tokens,
            thoughts_tokens=extracted["thoughts_tokens"],
            grounding_queries=g_queries,
            batch=batch_mode,
            as_of=self.as_of,
        )
        eff_agent, eff_scene, eff_subscene = self._resolve_tags(agent_name, scene_id, subscene_id)
        meta = dict(metadata or {})
        if extracted["output_tokens"] and extracted["output_tokens"] != output_text_tokens:
            meta.setdefault("raw_candidates_tokens", extracted["output_tokens"])
        return self._append_event(
            CostEvent(
                modality="image",
                model_id=model_id,
                agent_name=eff_agent,
                scene_id=eff_scene,
                subscene_id=eff_subscene,
                batch_mode=batch_mode,
                prompt_tokens=extracted["prompt_tokens"],
                output_tokens=output_text_tokens,
                thoughts_tokens=extracted["thoughts_tokens"],
                grounding_queries=g_queries,
                images=max(0, count),
                image_resolution=resolution,
                cost_usd=cost_usd,
                breakdown_usd=breakdown,
                metadata=meta,
            )
        )

    def record_tts(
        self,
        model_id: str,
        audio_seconds: float,
        input_text_tokens: int = 0,
        output_audio_tokens: int = 0,
        usage_metadata: Any = None,
        batch_mode: bool = False,
        agent_name: Optional[str] = None,
        scene_id: Optional[str] = None,
        subscene_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CostEvent:
        """Record TTS narration synthesis cost."""
        extracted = extract_usage_tokens(usage_metadata)
        in_tok = input_text_tokens or extracted["prompt_tokens"]
        out_tok = output_audio_tokens or extracted["output_tokens"]
        secs = max(0.0, float(audio_seconds))
        cost_usd, breakdown = self.pricing_registry.calculate_tts_cost(
            model_id=model_id,
            audio_seconds=secs,
            input_text_tokens=in_tok,
            output_audio_tokens=out_tok,
            batch=batch_mode,
            as_of=self.as_of,
        )
        eff_agent, eff_scene, eff_subscene = self._resolve_tags(agent_name, scene_id, subscene_id)
        return self._append_event(
            CostEvent(
                modality="tts",
                model_id=model_id,
                agent_name=eff_agent,
                scene_id=eff_scene,
                subscene_id=eff_subscene,
                batch_mode=batch_mode,
                prompt_tokens=in_tok,
                output_tokens=out_tok,
                tts_seconds=secs,
                cost_usd=cost_usd,
                breakdown_usd=breakdown,
                metadata=dict(metadata or {}),
            )
        )

    def record_transcribe(
        self,
        model_id: str,
        audio_seconds: float,
        usage_metadata: Any = None,
        agent_name: Optional[str] = None,
        scene_id: Optional[str] = None,
        subscene_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CostEvent:
        """Record ``gemini-transcribe-1`` transcription cost."""
        extracted = extract_usage_tokens(usage_metadata)
        secs = max(0.0, float(audio_seconds))
        cost_usd, breakdown = self.pricing_registry.calculate_transcribe_cost(
            model_id=model_id,
            audio_seconds=secs,
            input_audio_tokens=extracted["prompt_tokens"],
            output_text_tokens=extracted["output_tokens"],
            as_of=self.as_of,
        )
        eff_agent, eff_scene, eff_subscene = self._resolve_tags(agent_name, scene_id, subscene_id)
        return self._append_event(
            CostEvent(
                modality="transcribe",
                model_id=model_id,
                agent_name=eff_agent,
                scene_id=eff_scene,
                subscene_id=eff_subscene,
                prompt_tokens=extracted["prompt_tokens"],
                output_tokens=extracted["output_tokens"],
                transcribe_seconds=secs,
                cost_usd=cost_usd,
                breakdown_usd=breakdown,
                metadata=dict(metadata or {}),
            )
        )

    def record_video_generation(
        self,
        model_id: str,
        duration_seconds: float,
        resolution: str = "360p",
        succeeded: bool = True,
        usage_metadata: Any = None,
        output_video_tokens: int = 0,
        thoughts_tokens: int = 0,
        agent_name: Optional[str] = None,
        scene_id: Optional[str] = None,
        subscene_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[CostEvent]:
        """Record motion video generation cost strictly POST-SUCCESS only.

        Supports both duration/resolution estimates and exact Interactions API token
        usage (``total_input_tokens``, ``output_tokens_by_modality``, ``total_thought_tokens``).
        Failed, aborted, or zero-duration calls return ``None`` and incur $0.00.
        """
        secs = float(duration_seconds)
        if not succeeded or secs <= 0.0:
            return None

        extracted = extract_usage_tokens(usage_metadata)
        modality_out = extract_output_modality_tokens(usage_metadata)
        eff_video_tokens = output_video_tokens or modality_out.get("video", 0)
        eff_thoughts = thoughts_tokens or extracted["thoughts_tokens"]

        if "text" in modality_out:
            eff_text_out = modality_out["text"]
        elif eff_video_tokens > 0:
            eff_text_out = max(0, extracted["output_tokens"] - eff_video_tokens)
        else:
            eff_text_out = 0

        cost_usd, breakdown = self.pricing_registry.calculate_video_cost(
            model_id=model_id,
            duration_seconds=secs,
            resolution=resolution,
            input_tokens=extracted["prompt_tokens"],
            output_video_tokens=eff_video_tokens,
            output_text_tokens=eff_text_out,
            thoughts_tokens=eff_thoughts,
            as_of=self.as_of,
        )
        eff_agent, eff_scene, eff_subscene = self._resolve_tags(agent_name, scene_id, subscene_id)
        return self._append_event(
            CostEvent(
                modality="video",
                model_id=model_id,
                agent_name=eff_agent,
                scene_id=eff_scene,
                subscene_id=eff_subscene,
                prompt_tokens=extracted["prompt_tokens"],
                output_tokens=eff_video_tokens + eff_text_out,
                thoughts_tokens=eff_thoughts,
                video_seconds=secs,
                video_resolution=resolution,
                cost_usd=cost_usd,
                breakdown_usd=breakdown,
                metadata=dict(metadata or {}),
            )
        )

    def record_bgm(
        self,
        model_id: str,
        tracks: int = 1,
        succeeded: bool = True,
        agent_name: Optional[str] = None,
        scene_id: Optional[str] = None,
        subscene_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[CostEvent]:
        """Record Lyria BGM track generation cost (post-success only; blocked songs are unbilled)."""
        if not succeeded or tracks <= 0:
            return None

        cost_usd, breakdown = self.pricing_registry.calculate_bgm_cost(
            model_id=model_id,
            tracks=tracks,
            as_of=self.as_of,
        )
        eff_agent, eff_scene, eff_subscene = self._resolve_tags(agent_name, scene_id, subscene_id)
        return self._append_event(
            CostEvent(
                modality="bgm",
                model_id=model_id,
                agent_name=eff_agent,
                scene_id=eff_scene,
                subscene_id=eff_subscene,
                bgm_tracks=tracks,
                cost_usd=cost_usd,
                breakdown_usd=breakdown,
                metadata=dict(metadata or {}),
            )
        )

    def record_sam3_gpu(
        self,
        gpu_seconds: float,
        calls: int = 1,
        agent_name: Optional[str] = None,
        scene_id: Optional[str] = None,
        subscene_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CostEvent:
        """Record Cloud Run SAM 3 L4 GPU compute time."""
        secs = max(0.0, float(gpu_seconds))
        cost_usd, breakdown = self.pricing_registry.calculate_sam3_gpu_cost(secs)
        eff_agent, eff_scene, eff_subscene = self._resolve_tags(agent_name, scene_id, subscene_id)
        meta = dict(metadata or {})
        meta.setdefault("http_calls", calls)
        return self._append_event(
            CostEvent(
                modality="sam3_gpu",
                model_id="cloud-run-sam3-l4",
                agent_name=eff_agent,
                scene_id=eff_scene,
                subscene_id=eff_subscene,
                sam3_gpu_seconds=secs,
                cost_usd=cost_usd,
                breakdown_usd=breakdown,
                metadata=meta,
            )
        )

    def record_free_search(
        self,
        count: int = 1,
        provider: str = "ddgs",
        agent_name: Optional[str] = None,
        scene_id: Optional[str] = None,
        subscene_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CostEvent:
        """Track free web/image search queries ($0.00 spend) for auditability."""
        eff_agent, eff_scene, eff_subscene = self._resolve_tags(agent_name, scene_id, subscene_id)
        meta = dict(metadata or {})
        meta["free_search_queries"] = max(0, count)
        return self._append_event(
            CostEvent(
                modality="search_free",
                model_id=provider,
                agent_name=eff_agent,
                scene_id=eff_scene,
                subscene_id=eff_subscene,
                cost_usd=0.0,
                breakdown_usd={"search_free": 0.0},
                metadata=meta,
            )
        )

    def build_cost_report(self, video_duration_seconds: Optional[float] = None) -> CostReport:
        """Build an itemized ``CostReport`` grouped by scene, sub-scene, agent, modality, and model."""
        with self._lock:
            events_copy = list(self._events)

        totals = CostTotals()
        by_modality: Dict[str, EntityCostSummary] = {}
        by_agent: Dict[str, EntityCostSummary] = {}
        by_scene: Dict[str, EntityCostSummary] = {}
        by_subscene: Dict[str, EntityCostSummary] = {}
        by_model: Dict[str, EntityCostSummary] = {}
        total_cost = 0.0

        for event in events_copy:
            total_cost += event.cost_usd
            totals.prompt_tokens += event.prompt_tokens
            totals.output_tokens += event.output_tokens
            totals.thoughts_tokens += event.thoughts_tokens
            totals.cached_tokens += event.cached_tokens
            totals.tool_use_prompt_tokens += event.tool_use_prompt_tokens
            totals.grounding_queries += event.grounding_queries
            totals.images_generated += event.images
            totals.tts_seconds = round(totals.tts_seconds + event.tts_seconds, 4)
            totals.transcribe_seconds = round(totals.transcribe_seconds + event.transcribe_seconds, 4)
            totals.video_seconds = round(totals.video_seconds + event.video_seconds, 4)
            totals.bgm_tracks += event.bgm_tracks
            totals.sam3_gpu_seconds = round(totals.sam3_gpu_seconds + event.sam3_gpu_seconds, 4)
            if event.modality == "search_free":
                totals.free_search_queries += int(event.metadata.get("free_search_queries", 1))

            _accumulate_entity(by_modality, event.modality, event)
            _accumulate_entity(by_agent, event.agent_name or "unknown", event)
            _accumulate_entity(by_model, event.model_id, event)
            if event.scene_id:
                _accumulate_entity(by_scene, event.scene_id, event)
            if event.subscene_id:
                _accumulate_entity(by_subscene, event.subscene_id, event)

        totals.total_tokens = (
            totals.prompt_tokens
            + totals.output_tokens
            + totals.thoughts_tokens
            + totals.tool_use_prompt_tokens
        )

        usd_per_min: Optional[float] = None
        if video_duration_seconds is not None and video_duration_seconds > 0:
            usd_per_min = round(total_cost / (video_duration_seconds / 60.0), 6)

        grounding_rate_1k = self.pricing_registry.get_grounding_search_per_1k_usd()
        free_allowance = self.pricing_registry.get_grounding_free_monthly_queries()
        grounding_worst_case_usd = round((totals.grounding_queries / 1000.0) * grounding_rate_1k, 6)
        excess_queries = max(0, totals.grounding_queries - free_allowance)
        grounding_after_free_usd = round((excess_queries / 1000.0) * grounding_rate_1k, 6)
        free_tier_savings = max(0.0, grounding_worst_case_usd - grounding_after_free_usd)
        total_within_free_tier = round(max(0.0, total_cost - free_tier_savings), 6)

        pricing_metadata: Dict[str, Any] = {
            "grounding_search_per_1k_usd": grounding_rate_1k,
            "grounding_free_monthly_queries": free_allowance,
            "grounding_queries_used": totals.grounding_queries,
            "grounding_worst_case_paid_usd": grounding_worst_case_usd,
            "grounding_cost_within_free_tier_usd": grounding_after_free_usd,
            "total_cost_excluding_free_tier_grounding_usd": total_within_free_tier,
            "grounding_allowance_note": (
                f"Gemini 3+/4 Google Search grounding is billed at ${grounding_rate_1k:.2f}/1,000 "
                f"queries after {free_allowance:,} free monthly queries (shared across project). "
                "total_cost_usd reports the conservative worst-case paid rate."
            ),
        }

        eff_date = (self.as_of or date.today()).isoformat()
        return CostReport(
            run_id=self.run_id,
            pricing_source=self.pricing_registry.source,
            pricing_as_of=eff_date,
            total_cost_usd=round(total_cost, 6),
            video_duration_seconds=video_duration_seconds,
            usd_per_minute=usd_per_min,
            totals=totals,
            by_modality=by_modality,
            by_agent=by_agent,
            by_scene=by_scene,
            by_subscene=by_subscene,
            by_model=by_model,
            budget_status=self.check_budget(raise_on_hard_cap=False),
            pricing_metadata=pricing_metadata,
            events=events_copy,
        )

    def save_report(
        self,
        path: Union[str, Path],
        video_duration_seconds: Optional[float] = None,
    ) -> CostReport:
        """Build and atomically save ``cost_report.json`` to ``path``."""
        report = self.build_cost_report(video_duration_seconds=video_duration_seconds)
        save_cost_report(report, path)
        return report

    def format_summary_report(self, video_duration_seconds: Optional[float] = None) -> str:
        """Render a concise human-readable cost expenditure summary."""
        report = self.build_cost_report(video_duration_seconds=video_duration_seconds)
        totals = report.totals
        lines = [
            "--------------------------------------------------",
            f"   STORYBOARD AI COST REPORT (run={report.run_id})",
            "--------------------------------------------------",
            f"Prompt Tokens:        {totals.prompt_tokens:,} (cached: {totals.cached_tokens:,})",
            f"Tool-Use Tokens:      {totals.tool_use_prompt_tokens:,}",
            f"Output Tokens:        {totals.output_tokens:,} (thoughts: {totals.thoughts_tokens:,})",
            f"Total Tokens:         {totals.total_tokens:,}",
            f"Grounding Queries:    {totals.grounding_queries}",
            f"Images Generated:     {totals.images_generated}",
            f"TTS Audio Generated:  {totals.tts_seconds:.1f}s",
            f"Audio Transcribed:    {totals.transcribe_seconds:.1f}s",
            f"Motion Video:         {totals.video_seconds:.1f}s",
            f"BGM Tracks:           {totals.bgm_tracks}",
            f"SAM 3 GPU Compute:    {totals.sam3_gpu_seconds:.2f}s",
            f"Free Ref Searches:    {totals.free_search_queries} ($0.00)",
            "--------------------------------------------------",
            f"TOTAL ESTIMATED COST: ${report.total_cost_usd:.5f} USD",
        ]
        if totals.grounding_queries > 0:
            within_free = report.pricing_metadata.get("total_cost_excluding_free_tier_grounding_usd")
            free_q = report.pricing_metadata.get("grounding_free_monthly_queries", 5000)
            if within_free is not None:
                lines.append(
                    f"  (If within {free_q:,}/mo free grounding tier: ${within_free:.5f} USD)"
                )
        if report.usd_per_minute is not None:
            lines.append(f"COST PER VIDEO MIN:   ${report.usd_per_minute:.4f} USD/min")
        lines.append("--------------------------------------------------")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Google ADK BasePlugin Integration
# ---------------------------------------------------------------------------


class CostTrackingPlugin(BasePlugin):
    """ADK ``BasePlugin`` capturing every LLM invocation into the run-isolated ledger."""

    def __init__(
        self,
        name: str = "storyboard_cost_tracking",
        ledger: Optional[RunCostLedger] = None,
        report_path: Optional[Union[str, Path]] = None,
        report_path_resolver: Optional[Callable[[], Optional[Path]]] = None,
        batch_mode_resolver: Optional[Callable[[str], bool]] = None,
    ) -> None:
        super().__init__(name=name)
        self._explicit_ledger = ledger
        self._report_path = Path(report_path) if report_path is not None else None
        self._report_path_resolver = report_path_resolver
        self._batch_mode_resolver = batch_mode_resolver
        self._pending_models: Dict[Tuple[str, str], str] = {}
        self._lock = threading.Lock()

    def _resolve_ledger(self) -> Optional[RunCostLedger]:
        return self._explicit_ledger or get_current_ledger()

    def _extract_state_tags(self, callback_context: Any) -> Tuple[Optional[str], Optional[str]]:
        state = getattr(callback_context, "state", None)
        if state is None:
            return None, None
        scene_id = state.get("current_scene_id") if hasattr(state, "get") else None
        subscene_id = state.get("current_subscene_id") if hasattr(state, "get") else None
        return scene_id, subscene_id

    async def before_model_callback(
        self,
        *,
        callback_context: Any,
        llm_request: Any,
    ) -> Optional[Any]:
        """Record requested model ID and enforce optional hard budget cap before LLM call."""
        inv_id = str(getattr(callback_context, "invocation_id", "") or "")
        agent_name = str(getattr(callback_context, "agent_name", "unknown") or "unknown")
        req_model = getattr(llm_request, "model", None)
        if req_model:
            with self._lock:
                self._pending_models[(inv_id, agent_name)] = str(req_model)

        ledger = self._resolve_ledger()
        if ledger is not None:
            ledger.check_budget(raise_on_hard_cap=True)
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: Any,
        llm_response: Any,
    ) -> Optional[Any]:
        """Capture exact token usage and grounding queries after each completed LLM response."""
        if llm_response is None or getattr(llm_response, "partial", False):
            return None

        ledger = self._resolve_ledger()
        if ledger is None:
            return None

        inv_id = str(getattr(callback_context, "invocation_id", "") or "")
        agent_name = str(getattr(callback_context, "agent_name", "unknown") or "unknown")
        with self._lock:
            requested_model = self._pending_models.get((inv_id, agent_name))

        model_id = requested_model or getattr(llm_response, "model_version", None) or "unknown"
        usage_metadata = getattr(llm_response, "usage_metadata", None)
        grounding_metadata = getattr(llm_response, "grounding_metadata", None)

        tokens = extract_usage_tokens(usage_metadata)
        g_queries = extract_grounding_query_count(grounding_metadata)
        if not any(tokens.values()) and g_queries == 0:
            return None

        state_scene, state_subscene = self._extract_state_tags(callback_context)
        batch_mode = bool(self._batch_mode_resolver(model_id)) if self._batch_mode_resolver else False

        ledger.record_llm_usage(
            model_id=str(model_id),
            usage_metadata=usage_metadata,
            grounding_metadata=grounding_metadata,
            batch_mode=batch_mode,
            agent_name=agent_name,
            scene_id=state_scene,
            subscene_id=state_subscene,
            metadata={"invocation_id": inv_id} if inv_id else None,
        )
        return None

    async def after_run_callback(self, *, invocation_context: Any) -> None:
        """Persist ``cost_report.json`` atomically when an ADK run completes."""
        ledger = self._resolve_ledger()
        if ledger is None:
            return
        target = self._report_path
        if target is None and self._report_path_resolver is not None:
            target = self._report_path_resolver()
        if target is not None:
            try:
                ledger.save_report(target)
            except OSError as exc:
                logger.warning("Failed to persist cost_report.json to %s: %s", target, exc)

    async def on_model_error_callback(
        self,
        *,
        callback_context: Any,
        llm_request: Any,
        error: Exception,
    ) -> Optional[types.Content]:
        """Do not charge failed LLM calls; clean up pending request tracking."""
        inv_id = str(getattr(callback_context, "invocation_id", "") or "")
        agent_name = str(getattr(callback_context, "agent_name", "unknown") or "unknown")
        with self._lock:
            self._pending_models.pop((inv_id, agent_name), None)
        logger.debug("LLM error in %s (%s): %s", agent_name, getattr(llm_request, "model", "?"), error)
        return None
