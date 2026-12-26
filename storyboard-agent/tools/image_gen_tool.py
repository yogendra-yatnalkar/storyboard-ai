"""Model-agnostic image generation tool for Storyboard AI v2.

Reads model selection, resolution, aspect ratio, thinking level, reference cap,
and Batch API gating from ``core.config`` and ``core.model_registry``.

Key v2 guarantees:
- Passes explicit ``types.ImageConfig(aspect_ratio=..., image_size=...)`` and
  capability-gated ``ThinkingConfig(thinking_level="minimal")`` for
  ``gemini-nano-banana-3`` so 2K grids stay ~$0.052 instead of ~$0.105.
- Supports config-gated Batch API execution via ``cfg.should_use_batch(model_id)``
  with clean fallback to live ``models.generate_content``.
- Records exact usage metadata (including input/ref tokens and thought tokens,
  with zero double-billing of image output tokens) via ``RunCostLedger``.
- Writes collision-free ``uuid8`` PNG files strictly inside the active
  ``RunContext.work_dir`` (or explicit ``output_dir``) — never ``int(time.time())``.
"""

from __future__ import annotations

import base64
import logging
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

from google.genai import types

from core.config import StoryboardConfig
from core.cost_engine import RunCostLedger, get_current_ledger
from core.model_registry import ModelCapabilityRegistry, get_model_registry
from core.run_context import RunContext, get_current_config, get_current_run_context
from cost_tracker import tracker
from . import utils

logger = logging.getLogger(__name__)

DEFAULT_WHITEBOARD_GUARD = (
    "Ensure the output is in {aspect_ratio} aspect ratio on a pure #FFFFFF white dry-erase "
    "whiteboard background with crisp bold black marker outlines and tasteful selective color "
    "accents as described. CRITICAL: DO NOT draw any human hands, arms, markers, pens, pencils, "
    "or drawing tools anywhere in the image. Draw ONLY the completed artwork."
)

_BATCH_TERMINAL_STATES = frozenset(
    {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
        "JOB_STATE_PARTIALLY_SUCCEEDED",
    }
)


@dataclass
class ImageGenerationResult:
    """Structured result returned by ``generate_image``."""

    image_path: Optional[str]
    model_id: str
    resolution: str
    aspect_ratio: str
    thinking_level: Optional[str] = None
    used_batch: bool = False
    reference_count: int = 0
    usage_metadata: Any = None
    error: Optional[str] = None

    @property
    def succeeded(self) -> bool:
        return bool(self.image_path and self.error is None)


def _detect_mime_type(file_path: str) -> str:
    lower = file_path.lower()
    if lower.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if lower.endswith(".webp"):
        return "image/webp"
    if lower.endswith(".gif"):
        return "image/gif"
    return "image/png"


def _resolve_output_dir(
    output_dir: Optional[str] = None,
    run_context: Optional[RunContext] = None,
) -> str:
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        return os.path.abspath(output_dir)
    ctx = run_context or get_current_run_context()
    if ctx is not None:
        ctx.ensure_dirs()
        return os.path.abspath(str(ctx.work_dir))
    fallback_dir = utils.get_output_dir()
    os.makedirs(fallback_dir, exist_ok=True)
    return os.path.abspath(fallback_dir)


def _collect_valid_references(
    reference_image_paths: Optional[Sequence[str]],
    subject_reference_image_path: Optional[str],
    reference_image_path: Optional[str],
    max_references: int,
) -> List[str]:
    valid_refs: List[str] = []

    def _add(candidate: Optional[str]) -> None:
        if not candidate:
            return
        if os.path.isfile(candidate) and candidate not in valid_refs:
            valid_refs.append(candidate)

    if reference_image_paths:
        for path in reference_image_paths:
            _add(path)
    _add(subject_reference_image_path)
    _add(reference_image_path)
    return valid_refs[: max(0, int(max_references))]


def _build_request_contents(
    full_prompt: str,
    valid_refs: Sequence[str],
) -> Tuple[List[Any], int]:
    contents: List[Any] = [full_prompt]
    attached = 0
    for idx, ref_path in enumerate(valid_refs):
        try:
            with open(ref_path, "rb") as handle:
                img_bytes = handle.read()
            mime_type = _detect_mime_type(ref_path)
            contents.append(types.Part.from_bytes(data=img_bytes, mime_type=mime_type))
            attached += 1
            logger.debug("Attached reference #%d (%s): %s", idx + 1, mime_type, ref_path)
        except OSError as exc:
            logger.warning("Could not read reference image '%s': %s", ref_path, exc)
    return contents, attached


def _state_name(state_obj: Any) -> str:
    if state_obj is None:
        return ""
    if hasattr(state_obj, "name"):
        return str(state_obj.name)
    if hasattr(state_obj, "value"):
        return str(state_obj.value)
    return str(state_obj)


def _extract_grounding_metadata(response: Any) -> Any:
    direct = getattr(response, "grounding_metadata", None)
    if direct is not None:
        return direct
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        g_meta = getattr(cand, "grounding_metadata", None)
        if g_meta is not None:
            return g_meta
    return None


def _extract_response_parts(response: Any) -> List[Any]:
    parts = getattr(response, "parts", None)
    if parts:
        return list(parts)
    candidates = getattr(response, "candidates", None) or []
    collected: List[Any] = []
    for cand in candidates:
        content = getattr(cand, "content", None)
        cand_parts = getattr(content, "parts", None) if content is not None else None
        if cand_parts:
            collected.extend(cand_parts)
    return collected


def _save_first_image_part(
    response: Any,
    output_dir: str,
    filename_prefix: str = "gen_image",
) -> Optional[str]:
    parts = _extract_response_parts(response)
    if not parts:
        return None

    safe_prefix = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in filename_prefix)
    safe_prefix = safe_prefix.strip("_") or "gen_image"
    out_filename = f"{safe_prefix}_{uuid.uuid4().hex[:8]}.png"
    out_path = os.path.abspath(os.path.join(output_dir, out_filename))

    for part in parts:
        inline_data = getattr(part, "inline_data", None)
        if inline_data is None:
            continue

        as_image_fn = getattr(part, "as_image", None)
        if callable(as_image_fn):
            try:
                img_obj = as_image_fn()
                if img_obj is not None and hasattr(img_obj, "save"):
                    img_obj.save(out_path)
                    return out_path
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.debug("part.as_image() fallback to raw inline bytes: %s", exc)

        raw_data = getattr(inline_data, "data", None)
        if raw_data is not None:
            img_bytes = (
                base64.b64decode(raw_data) if isinstance(raw_data, str) else bytes(raw_data)
            )
            with open(out_path, "wb") as handle:
                handle.write(img_bytes)
            return out_path

    return None


def _run_batch_image_request(
    active_client: Any,
    model_id: str,
    contents: List[Any],
    gen_config: types.GenerateContentConfig,
    poll_interval_sec: float = 2.0,
    timeout_sec: float = 300.0,
) -> Optional[Any]:
    """Submits a single inlined image generation request via Batch API and waits for result."""
    batches_api = getattr(active_client, "batches", None)
    if batches_api is None or not callable(getattr(batches_api, "create", None)):
        logger.info("GenAI client does not expose batches API; falling back to live call.")
        return None

    try:
        inlined_req = types.InlinedRequest(
            model=model_id,
            contents=contents,
            config=gen_config,
        )
        job = batches_api.create(
            model=model_id,
            src=[inlined_req],
            config=types.CreateBatchJobConfig(
                display_name=f"storyboard_img_{uuid.uuid4().hex[:8]}"
            ),
        )
        job_name = getattr(job, "name", None)
        deadline = time.monotonic() + max(0.0, float(timeout_sec))

        while _state_name(getattr(job, "state", None)) not in _BATCH_TERMINAL_STATES:
            if time.monotonic() >= deadline or not job_name:
                logger.warning("Batch image job '%s' timed out; falling back to live call.", job_name)
                return None
            if poll_interval_sec > 0:
                time.sleep(poll_interval_sec)
            job = batches_api.get(name=job_name)

        final_state = _state_name(getattr(job, "state", None))
        if final_state != "JOB_STATE_SUCCEEDED":
            logger.warning(
                "Batch image job '%s' ended with state=%s; falling back to live call.",
                job_name,
                final_state,
            )
            return None

        dest = getattr(job, "dest", None)
        inlined_responses = getattr(dest, "inlined_responses", None) if dest is not None else None
        if not inlined_responses:
            logger.warning("Batch image job '%s' returned no inlined_responses.", job_name)
            return None

        first_item = inlined_responses[0]
        if getattr(first_item, "error", None):
            logger.warning("Batch image response error: %s", first_item.error)
            return None
        return getattr(first_item, "response", None)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("Batch API image generation failed (%s); falling back to live call.", exc)
        return None


def _is_budget_blocked(ledger: Optional[RunCostLedger]) -> bool:
    if ledger is not None:
        return ledger.is_hard_cap_exceeded()
    return bool(tracker.is_budget_exceeded())


def _record_image_cost(
    ledger: Optional[RunCostLedger],
    model_id: str,
    resolution: str,
    usage_metadata: Any,
    grounding_metadata: Any,
    batch_mode: bool,
    agent_name: Optional[str],
    scene_id: Optional[str],
    subscene_id: Optional[str],
) -> None:
    """Records image generation cost once into active RunCostLedger or legacy tracker."""
    if ledger is not None:
        ledger.record_image_generation(
            model_id=model_id,
            count=1,
            resolution=resolution,
            usage_metadata=usage_metadata,
            grounding_metadata=grounding_metadata,
            batch_mode=batch_mode,
            agent_name=agent_name or "image_gen_tool",
            scene_id=scene_id,
            subscene_id=subscene_id,
        )
        return
    tracker.record_image(1, model_id=model_id, resolution=resolution)


def generate_image(
    prompt: str,
    reference_image_paths: Optional[Sequence[str]] = None,
    reference_image_path: Optional[str] = None,
    subject_reference_image_path: Optional[str] = None,
    model_id: Optional[str] = None,
    image_size: Optional[str] = None,
    resolution: Optional[str] = None,
    aspect_ratio: Optional[str] = None,
    thinking_level: Optional[str] = None,
    output_dir: Optional[str] = None,
    filename_prefix: str = "gen_image",
    enforce_whiteboard_guard: bool = True,
    client: Any = None,
    config: Optional[StoryboardConfig] = None,
    run_context: Optional[RunContext] = None,
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
    agent_name: Optional[str] = None,
    batch_poll_interval: float = 2.0,
    batch_timeout_seconds: float = 300.0,
) -> ImageGenerationResult:
    """Generates a storyboard image or grid using the configured AI Studio image model.

    Explicitly wires ``ImageConfig`` and capability-gated ``ThinkingConfig`` (defaulting
    to ``minimal`` on ``gemini-nano-banana-3``) via ``ModelCapabilityRegistry``, honors
    ``cfg.should_use_batch(model_id)``, and records exact token + image usage into the
    active ``RunCostLedger``.
    """
    ctx = run_context or get_current_run_context()
    cfg = config or (ctx.config if ctx is not None else get_current_config())
    registry: ModelCapabilityRegistry = (
        ctx.model_registry if ctx is not None else get_model_registry()
    )
    ledger: Optional[RunCostLedger] = (
        ctx.ledger if ctx is not None else get_current_ledger()
    )

    eff_model = (model_id or cfg.models.image_gen).strip()
    cfg_res = (
        getattr(cfg.image_gen, "resolution", None)
        or getattr(cfg.image_gen, "image_size", None)
        or "2K"
    )
    eff_resolution = (image_size or resolution or str(cfg_res)).strip()
    eff_aspect_ratio = (aspect_ratio or cfg.image_gen.aspect_ratio).strip()
    eff_thinking = (
        thinking_level
        if thinking_level is not None
        else getattr(cfg.image_gen, "thinking_level", None)
    )

    if _is_budget_blocked(ledger):
        msg = "Budget hard cap reached; image generation aborted."
        logger.warning("[Budget Guardrail] %s", msg)
        return ImageGenerationResult(
            image_path=None,
            model_id=eff_model,
            resolution=eff_resolution,
            aspect_ratio=eff_aspect_ratio,
            thinking_level=eff_thinking,
            error=msg,
        )

    active_client = client if client is not None else utils.client
    if active_client is None:
        msg = "GEMINI_API_KEY / GenAI client not configured."
        logger.error("Image Gen Error: %s", msg)
        return ImageGenerationResult(
            image_path=None,
            model_id=eff_model,
            resolution=eff_resolution,
            aspect_ratio=eff_aspect_ratio,
            thinking_level=eff_thinking,
            error=msg,
        )

    valid_refs = _collect_valid_references(
        reference_image_paths=reference_image_paths,
        subject_reference_image_path=subject_reference_image_path,
        reference_image_path=reference_image_path,
        max_references=cfg.reference_search.max_references,
    )

    cleaned_prompt = (prompt or "").strip()
    if enforce_whiteboard_guard:
        guard = DEFAULT_WHITEBOARD_GUARD.format(aspect_ratio=eff_aspect_ratio)
        full_prompt = f"{cleaned_prompt}\n\n{guard}" if cleaned_prompt else guard
    else:
        full_prompt = cleaned_prompt

    contents, attached_refs = _build_request_contents(full_prompt, valid_refs)

    # Capability-aware config: injects ThinkingConfig(minimal) on gemini-nano-banana-3
    # and ImageConfig(aspect_ratio="16:9", image_size="2K") on image-config-capable models.
    gen_config = registry.build_generate_content_config(
        model_id=eff_model,
        thinking_level=eff_thinking,
        image_size=eff_resolution,
        aspect_ratio=eff_aspect_ratio,
        response_modalities=["IMAGE"],
    )

    response = None
    used_batch = False
    if cfg.should_use_batch(eff_model, registry=registry):
        batch_resp = _run_batch_image_request(
            active_client=active_client,
            model_id=eff_model,
            contents=contents,
            gen_config=gen_config,
            poll_interval_sec=batch_poll_interval,
            timeout_sec=batch_timeout_seconds,
        )
        if batch_resp is not None and _extract_response_parts(batch_resp):
            response = batch_resp
            used_batch = True

    if response is None:
        try:
            response = active_client.models.generate_content(
                model=eff_model,
                contents=contents,
                config=gen_config,
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            if attached_refs > 0:
                logger.warning(
                    "Image gen with %d reference(s) failed (%s); retrying text-only.",
                    attached_refs,
                    exc,
                )
                try:
                    response = active_client.models.generate_content(
                        model=eff_model,
                        contents=[full_prompt],
                        config=gen_config,
                    )
                    attached_refs = 0
                except Exception as retry_exc:  # pylint: disable=broad-exception-caught
                    return ImageGenerationResult(
                        image_path=None,
                        model_id=eff_model,
                        resolution=eff_resolution,
                        aspect_ratio=eff_aspect_ratio,
                        thinking_level=eff_thinking,
                        used_batch=False,
                        reference_count=0,
                        error=f"Image generation failed on retry: {retry_exc}",
                    )
            else:
                return ImageGenerationResult(
                    image_path=None,
                    model_id=eff_model,
                    resolution=eff_resolution,
                    aspect_ratio=eff_aspect_ratio,
                    thinking_level=eff_thinking,
                    used_batch=False,
                    reference_count=0,
                    error=f"Image generation failed: {exc}",
                )

    out_dir = _resolve_output_dir(output_dir=output_dir, run_context=ctx)
    saved_path = _save_first_image_part(
        response=response,
        output_dir=out_dir,
        filename_prefix=filename_prefix,
    )
    if not saved_path:
        return ImageGenerationResult(
            image_path=None,
            model_id=eff_model,
            resolution=eff_resolution,
            aspect_ratio=eff_aspect_ratio,
            thinking_level=eff_thinking,
            used_batch=used_batch,
            reference_count=attached_refs,
            usage_metadata=getattr(response, "usage_metadata", None),
            error="Empty image response parts received from model.",
        )

    usage_meta = getattr(response, "usage_metadata", None)
    grounding_meta = _extract_grounding_metadata(response)
    _record_image_cost(
        ledger=ledger,
        model_id=eff_model,
        resolution=eff_resolution,
        usage_metadata=usage_meta,
        grounding_metadata=grounding_meta,
        batch_mode=used_batch,
        agent_name=agent_name,
        scene_id=scene_id,
        subscene_id=subscene_id,
    )

    logger.info(
        "Image Gen SUCCESS (%s, %s, batch=%s) -> %s",
        eff_model,
        eff_resolution,
        used_batch,
        saved_path,
    )
    return ImageGenerationResult(
        image_path=saved_path,
        model_id=eff_model,
        resolution=eff_resolution,
        aspect_ratio=eff_aspect_ratio,
        thinking_level=eff_thinking,
        used_batch=used_batch,
        reference_count=attached_refs,
        usage_metadata=usage_meta,
    )


def image_gen_tool_fn(
    prompt: str,
    reference_image_path: Optional[str] = None,
    subject_reference_image_path: Optional[str] = None,
    reference_image_paths: Optional[Sequence[str]] = None,
    *,
    model_id: Optional[str] = None,
    image_size: Optional[str] = None,
    aspect_ratio: Optional[str] = None,
    thinking_level: Optional[str] = None,
    output_dir: Optional[str] = None,
    filename_prefix: str = "gen_image",
    enforce_whiteboard_guard: bool = True,
    client: Any = None,
    config: Optional[StoryboardConfig] = None,
    run_context: Optional[RunContext] = None,
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
) -> Optional[str]:
    """Backward-compatible wrapper returning the saved image path or ``None``."""
    result = generate_image(
        prompt=prompt,
        reference_image_paths=reference_image_paths,
        reference_image_path=reference_image_path,
        subject_reference_image_path=subject_reference_image_path,
        model_id=model_id,
        image_size=image_size,
        aspect_ratio=aspect_ratio,
        thinking_level=thinking_level,
        output_dir=output_dir,
        filename_prefix=filename_prefix,
        enforce_whiteboard_guard=enforce_whiteboard_guard,
        client=client,
        config=config,
        run_context=run_context,
        scene_id=scene_id,
        subscene_id=subscene_id,
    )
    return result.image_path


__all__ = [
    "DEFAULT_WHITEBOARD_GUARD",
    "ImageGenerationResult",
    "generate_image",
    "image_gen_tool_fn",
]
