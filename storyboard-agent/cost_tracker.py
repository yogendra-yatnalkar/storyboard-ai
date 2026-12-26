"""Backward-compatible thin shim over ``core.cost_engine.RunCostLedger``.

When called inside a ``core.run_context.run_context_scope(ctx)``, every method
transparently delegates to that run's isolated ``RunCostLedger`` (zero cross-run
singleton mutation). Outside a run scope, it uses a fallback instance ledger.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from core.config import BudgetConfig, PricingConfig
from core.cost_engine import RunCostLedger, get_current_ledger
from core.pricing_registry import PricingRegistry
from core.run_context import get_current_config


class CostTracker:
    """Legacy facade delegating to the active context-scoped ``RunCostLedger``."""

    def __init__(self, ledger: Optional[RunCostLedger] = None) -> None:
        self._fallback_ledger = ledger or RunCostLedger(
            run_id="standalone",
            pricing_registry=PricingRegistry(
                pricing_config=PricingConfig(auto_fetch_online=False)
            ),
            budget_config=BudgetConfig(),
        )

    def _ledger(self) -> RunCostLedger:
        return get_current_ledger() or self._fallback_ledger

    @property
    def MAX_TESTING_BUDGET_USD(self) -> float:  # pylint: disable=invalid-name
        cap = self._ledger().budget_config.max_run_usd
        return float(cap) if cap is not None else float("inf")

    @MAX_TESTING_BUDGET_USD.setter
    def MAX_TESTING_BUDGET_USD(self, value: float) -> None:  # pylint: disable=invalid-name
        ledger = self._ledger()
        ledger.budget_config = ledger.budget_config.model_copy(
            update={"max_run_usd": float(value), "enforce_hard_cap": True}
        )

    @property
    def prompt_tokens(self) -> int:
        return self._ledger().build_cost_report().totals.prompt_tokens

    @property
    def candidate_tokens(self) -> int:
        totals = self._ledger().build_cost_report().totals
        return totals.output_tokens + totals.thoughts_tokens

    @property
    def total_tokens(self) -> int:
        return self._ledger().build_cost_report().totals.total_tokens

    @property
    def images_generated(self) -> int:
        return self._ledger().build_cost_report().totals.images_generated

    @property
    def audio_seconds_generated(self) -> float:
        return self._ledger().build_cost_report().totals.tts_seconds

    @property
    def videos_generated(self) -> int:
        return sum(1 for ev in self._ledger().events if ev.modality == "video")

    @property
    def search_queries_count(self) -> int:
        totals = self._ledger().build_cost_report().totals
        return totals.free_search_queries + totals.grounding_queries

    def is_budget_exceeded(self) -> bool:
        """Return True only when an enforced hard budget cap has been reached."""
        return self._ledger().is_hard_cap_exceeded()

    def reset(self) -> None:
        """Reset all recorded events on the active ledger."""
        self._ledger().reset()

    def record_usage_metadata(
        self,
        metadata: Any,
        model_id: Optional[str] = None,
        grounding_metadata: Any = None,
    ) -> None:
        """Record LLM token usage onto the active run ledger."""
        if metadata is None and grounding_metadata is None:
            return
        cfg = get_current_config()
        self._ledger().record_llm_usage(
            model_id=model_id or cfg.models.subagent,
            usage_metadata=metadata,
            grounding_metadata=grounding_metadata,
        )

    def record_image(
        self,
        count: int = 1,
        model_id: Optional[str] = None,
        resolution: Optional[str] = None,
    ) -> None:
        cfg = get_current_config()
        self._ledger().record_image_generation(
            model_id=model_id or cfg.models.image_gen,
            count=count,
            resolution=resolution or cfg.image_gen.resolution,
        )

    def record_audio(self, seconds: float, model_id: Optional[str] = None) -> None:
        cfg = get_current_config()
        self._ledger().record_tts(
            model_id=model_id or cfg.models.tts,
            audio_seconds=max(0.0, float(seconds)),
        )

    def record_video(
        self,
        count: int = 1,
        duration_seconds: Optional[float] = None,
        model_id: Optional[str] = None,
        resolution: Optional[str] = None,
    ) -> None:
        cfg = get_current_config()
        dur = (
            float(duration_seconds)
            if duration_seconds is not None
            else cfg.video_gen.clip_duration_seconds * max(1, count)
        )
        self._ledger().record_video_generation(
            model_id=model_id or cfg.models.video_gen,
            duration_seconds=dur,
            resolution=resolution or cfg.video_gen.resolution,
            succeeded=True,
        )

    def record_search(self, count: int = 1) -> None:
        self._ledger().record_free_search(count=count)

    def get_estimated_cost_usd(self) -> float:
        return self._ledger().total_cost_usd

    def compute_total_cost_usd(self) -> float:
        return self.get_estimated_cost_usd()

    def get_metrics_dict(self) -> Dict[str, Any]:
        report = self._ledger().build_cost_report()
        totals = report.totals
        return {
            "prompt_tokens": totals.prompt_tokens,
            "candidate_tokens": totals.output_tokens + totals.thoughts_tokens,
            "thoughts_tokens": totals.thoughts_tokens,
            "cached_tokens": totals.cached_tokens,
            "tool_use_prompt_tokens": totals.tool_use_prompt_tokens,
            "total_tokens": totals.total_tokens,
            "grounding_queries": totals.grounding_queries,
            "images_generated": totals.images_generated,
            "audio_seconds": round(totals.tts_seconds, 1),
            "transcribe_seconds": round(totals.transcribe_seconds, 1),
            "video_seconds": round(totals.video_seconds, 1),
            "videos_generated": self.videos_generated,
            "bgm_tracks": totals.bgm_tracks,
            "sam3_gpu_seconds": round(totals.sam3_gpu_seconds, 2),
            "search_queries": totals.free_search_queries + totals.grounding_queries,
            "estimated_cost_usd": round(report.total_cost_usd, 4),
            "summary_report": self.get_summary_report(),
            "cost_report": report.model_dump(mode="json"),
        }

    def get_summary_report(self) -> str:
        return self._ledger().format_summary_report()


# Backward-compatible module facade delegating to active contextvar ledger
tracker = CostTracker()

__all__ = ["CostTracker", "tracker"]
