"""Per-run isolated execution context backed by Python ``contextvars``.

Guarantees concurrent runs (e.g. multiple Web Studio jobs or parallel pytest
cases) never mutate shared global state, output directories, or cost ledgers.
"""

from __future__ import annotations

import contextvars
import threading
import uuid
from concurrent.futures import Executor, Future
from contextvars import ContextVar, Token
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, TypeVar, Union

from core.config import (
    StoryboardConfig,
    get_default_config,
    load_config,
    resolve_target_language,
)
from core.cost_engine import (
    CostTrackingPlugin,
    RunCostLedger,
    _CURRENT_LEDGER_VAR,
    attribution_scope,
    get_current_ledger,
)
from core.model_registry import ModelCapabilityRegistry, get_model_registry
from core.pricing_registry import PricingRegistry, get_pricing_registry

T = TypeVar("T")


class VideoCallLimitExceededError(RuntimeError):
    """Raised when a sub-scene attempts more than ``max_calls_per_subscene`` video calls."""


class RunContext:
    """Isolated runtime bundle for a single storyboard creation or translation run."""

    def __init__(
        self,
        run_id: str,
        output_dir: Union[str, Path],
        config: StoryboardConfig,
        ledger: RunCostLedger,
        model_registry: ModelCapabilityRegistry,
        pricing_registry: PricingRegistry,
        target_language: str = "english",
    ) -> None:
        self.run_id = run_id
        self.output_dir = Path(output_dir)
        self.work_dir = self.output_dir / "work"
        self.config = config
        self.ledger = ledger
        self.model_registry = model_registry
        self.pricing_registry = pricing_registry
        self.target_language = target_language
        self._video_lock = threading.Lock()
        self._video_calls_by_subscene: Dict[str, int] = {}

    @property
    def manifest_path(self) -> Path:
        return self.output_dir / "manifest.json"

    @property
    def transcript_path(self) -> Path:
        return self.output_dir / "transcript.json"

    @property
    def cost_report_path(self) -> Path:
        return self.output_dir / "cost_report.json"

    def ensure_dirs(self) -> None:
        """Create run root and ``work/`` directories on demand."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def should_use_batch(self, model_id: str) -> bool:
        """Return True iff Batch API is enabled in this run AND supported by ``model_id``."""
        return self.config.should_use_batch(model_id, registry=self.model_registry)

    def get_video_calls_for_subscene(self, subscene_id: str) -> int:
        with self._video_lock:
            return self._video_calls_by_subscene.get(subscene_id, 0)

    def load_video_call_counts(self, counts: Mapping[str, int]) -> None:
        """Hydrate prior per-sub-scene video call counts across stateless calls."""
        with self._video_lock:
            for sub_id, cnt in counts.items():
                if sub_id:
                    self._video_calls_by_subscene[str(sub_id)] = max(
                        self._video_calls_by_subscene.get(str(sub_id), 0),
                        int(cnt),
                    )

    def can_call_video(self, subscene_id: str) -> bool:
        """Return True iff video generation is enabled and sub-scene is under its call cap."""
        if not self.config.video_gen.enabled:
            return False
        limit = self.config.video_gen.max_calls_per_subscene
        return self.get_video_calls_for_subscene(subscene_id) < limit

    def assert_video_call_allowed(self, subscene_id: str) -> None:
        """Enforce video enablement and hard ``max_calls_per_subscene`` ceiling."""
        if not self.config.video_gen.enabled:
            raise VideoCallLimitExceededError(
                f"Video generation is disabled for run '{self.run_id}'."
            )
        limit = self.config.video_gen.max_calls_per_subscene
        current = self.get_video_calls_for_subscene(subscene_id)
        if current >= limit:
            raise VideoCallLimitExceededError(
                f"Sub-scene '{subscene_id}' already reached max_calls_per_subscene={limit}."
            )

    def record_video_call_success(self, subscene_id: str) -> int:
        """Increment successful video call count for ``subscene_id`` (post-success only)."""
        with self._video_lock:
            limit = self.config.video_gen.max_calls_per_subscene
            current = self._video_calls_by_subscene.get(subscene_id, 0)
            if current >= limit:
                raise VideoCallLimitExceededError(
                    f"Sub-scene '{subscene_id}' exceeded max_calls_per_subscene={limit}."
                )
            updated = current + 1
            self._video_calls_by_subscene[subscene_id] = updated
            return updated

    def create_cost_plugin(self, auto_persist: bool = True) -> CostTrackingPlugin:
        """Build an ADK ``CostTrackingPlugin`` bound directly to this run's isolated ledger."""
        return CostTrackingPlugin(
            ledger=self.ledger,
            report_path=self.cost_report_path if auto_persist else None,
            batch_mode_resolver=self.should_use_batch,
        )


_CURRENT_RUN_CONTEXT_VAR: ContextVar[Optional[RunContext]] = ContextVar(
    "storyboard_current_run_context", default=None
)


def get_current_run_context() -> Optional[RunContext]:
    """Return the active ``RunContext`` for the current task/thread, or ``None``."""
    return _CURRENT_RUN_CONTEXT_VAR.get()


def require_run_context() -> RunContext:
    """Return the active ``RunContext`` or raise ``RuntimeError`` if none is active."""
    ctx = _CURRENT_RUN_CONTEXT_VAR.get()
    if ctx is None:
        raise RuntimeError("No active RunContext. Enter `run_context_scope(ctx)` first.")
    return ctx


def get_current_config() -> StoryboardConfig:
    """Return the active run's ``StoryboardConfig`` or fall back to default config."""
    ctx = _CURRENT_RUN_CONTEXT_VAR.get()
    return ctx.config if ctx is not None else get_default_config()


class RunContextScope:
    """Dual sync/async context manager binding ``RunContext`` and ``RunCostLedger`` via contextvars."""

    def __init__(self, ctx: RunContext) -> None:
        self._ctx = ctx
        self._ctx_token: Optional[Token[Optional[RunContext]]] = None
        self._ledger_token: Optional[Token[Optional[RunCostLedger]]] = None

    def __enter__(self) -> RunContext:
        self._ctx_token = _CURRENT_RUN_CONTEXT_VAR.set(self._ctx)
        self._ledger_token = _CURRENT_LEDGER_VAR.set(self._ctx.ledger)
        return self._ctx

    def __exit__(self, exc_type: Any, exc: Any, traceback_obj: Any) -> None:
        del exc_type, exc, traceback_obj
        if self._ledger_token is not None:
            _CURRENT_LEDGER_VAR.reset(self._ledger_token)
            self._ledger_token = None
        if self._ctx_token is not None:
            _CURRENT_RUN_CONTEXT_VAR.reset(self._ctx_token)
            self._ctx_token = None

    async def __aenter__(self) -> RunContext:
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc: Any, traceback_obj: Any) -> None:
        self.__exit__(exc_type, exc, traceback_obj)


def run_context_scope(ctx: RunContext) -> RunContextScope:
    """Bind ``ctx`` (and its ``RunCostLedger``) for the duration of a sync or async ``with`` block."""
    return RunContextScope(ctx)


def submit_in_current_context(
    executor: Executor,
    func: Callable[..., T],
    *args: Any,
    **kwargs: Any,
) -> Future[T]:
    """Submit ``func`` to a thread pool while propagating active ``contextvars``."""
    copied = contextvars.copy_context()
    return executor.submit(copied.run, func, *args, **kwargs)


def create_run_context(
    run_id: Optional[str] = None,
    output_dir: Optional[Union[str, Path]] = None,
    config: Optional[StoryboardConfig] = None,
    overrides: Optional[Mapping[str, Any]] = None,
    user_instruction: str = "",
    explicit_target_language: Optional[str] = None,
    pricing_registry: Optional[PricingRegistry] = None,
    model_registry: Optional[ModelCapabilityRegistry] = None,
    as_of: Optional[date] = None,
) -> RunContext:
    """Factory creating a fully wired, isolated ``RunContext`` for a pipeline run."""
    eff_run_id = run_id or f"run_{uuid.uuid4().hex[:10]}"
    base_cfg = config if config is not None else load_config()
    eff_cfg = base_cfg.with_overrides(overrides) if overrides else base_cfg

    eff_output_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(eff_cfg.execution.output_dir) / eff_run_id
    )
    eff_model_reg = model_registry or get_model_registry()
    eff_pricing_reg = pricing_registry or get_pricing_registry(pricing_config=eff_cfg.pricing)
    target_lang = resolve_target_language(
        user_instruction=user_instruction,
        explicit_target=explicit_target_language,
        default_language=eff_cfg.language.default_language,
    )
    ledger = RunCostLedger(
        run_id=eff_run_id,
        pricing_registry=eff_pricing_reg,
        budget_config=eff_cfg.budget,
        as_of=as_of,
    )
    return RunContext(
        run_id=eff_run_id,
        output_dir=eff_output_dir,
        config=eff_cfg,
        ledger=ledger,
        model_registry=eff_model_reg,
        pricing_registry=eff_pricing_reg,
        target_language=target_lang,
    )


__all__ = [
    "RunContext",
    "RunContextScope",
    "VideoCallLimitExceededError",
    "attribution_scope",
    "create_run_context",
    "get_current_config",
    "get_current_ledger",
    "get_current_run_context",
    "require_run_context",
    "run_context_scope",
    "submit_in_current_context",
]
