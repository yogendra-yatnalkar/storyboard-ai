"""
Contact-Sheet Vision Reference Selector & Evaluator.

Uses ONE single ``gemini-4-helium`` (``thinking_level="medium"``) Vision call per
query over a numbered Contact Sheet (#1..#8) to select ``best_index`` and
``fallback_index`` (or return ``best_index=None`` + ``refined_query`` for a smart
non-duplicating retry).

Downloads full-resolution images ONLY for the winner (falling back to
``fallback_index`` on HTTP 403/timeout) and enforces the configurable scene-level
``max_references`` cap (2-3) across local assets, web references, and optional
previous-scene continuity frames.
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import requests
from google.genai import types

from cost_tracker import tracker
from . import utils
from .reference_search import (
    ContactSheetBundle,
    DownloadedReference,
    FetchedThumbnail,
    build_contact_sheet,
    build_reference_contact_sheet,
    download_full_res_candidate,
    download_reference_images,
    download_winner_with_fallback,
    fetch_thumbnails_concurrently,
    search_reference_candidates,
)

__all__ = [
    "ContactSheetSelection",
    "build_contact_sheet",
    "build_reference_contact_sheet",
    "download_reference_images",
    "evaluate_reference_image",
    "fetch_multi_entity_references",
    "reference_evaluator_tool_fn",
    "search_and_download_reference",
    "search_and_select_reference",
    "select_best_from_contact_sheet",
    "select_scene_references",
]

logger = logging.getLogger(__name__)

DEFAULT_VISION_MODEL = "gemini-4-helium"
DEFAULT_VISION_THINKING = "medium"
DEFAULT_MAX_REFERENCES = 3
DEFAULT_MIN_ACCEPT_SCORE = 0.45


@dataclass
class ContactSheetSelection:
    """Structured Vision selection result from a single Contact Sheet call."""

    best_index: Optional[int]
    fallback_index: Optional[int]
    score: float
    use_direct: bool
    reasoning: str
    refined_query: Optional[str] = None


# ---------------------------------------------------------------------------
# Config, Model Registry & Cost Ledger Bridges (Seamless Core v2 Integration)
# ---------------------------------------------------------------------------

def _resolve_reference_selector_model() -> Tuple[str, types.GenerateContentConfig]:
    """Resolves reference selector model + ThinkingConfig from active RunContext/core config."""
    model_name = DEFAULT_VISION_MODEL
    thinking_level = DEFAULT_VISION_THINKING

    try:
        from core.run_context import get_current_config

        cfg = get_current_config()
        models_cfg = getattr(cfg, "models", None)
        if models_cfg is not None:
            model_name = (
                getattr(models_cfg, "reference_selector", None)
                or getattr(models_cfg, "vision_qa", None)
                or getattr(models_cfg, "subagent", None)
                or model_name
            )
            thinking_level = (
                getattr(models_cfg, "reference_selector_thinking_level", None)
                or getattr(models_cfg, "vision_qa_thinking_level", None)
                or getattr(models_cfg, "subagent_thinking_level", None)
                or thinking_level
            )
    except Exception:  # pylint: disable=broad-exception-caught
        pass

    try:
        from core.model_registry import get_model_registry

        gen_cfg = get_model_registry().build_generate_content_config(
            model_id=model_name,
            thinking_level=thinking_level,
            response_mime_type="application/json",
        )
        return model_name, gen_cfg
    except Exception:  # pylint: disable=broad-exception-caught
        pass

    gen_cfg = types.GenerateContentConfig(
        response_mime_type="application/json",
        thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
    )
    return model_name, gen_cfg


def _resolve_max_references(explicit_max: Optional[int]) -> int:
    """Resolves scene reference cap (2-3) from explicit override or active config."""
    if explicit_max is not None:
        return max(1, int(explicit_max))
    try:
        from core.run_context import get_current_config

        cfg = get_current_config()
        ref_cfg = getattr(cfg, "reference_search", None)
        if ref_cfg is not None and getattr(ref_cfg, "max_references", None):
            return max(1, int(ref_cfg.max_references))
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    return DEFAULT_MAX_REFERENCES


def _resolve_output_dir(explicit_dir: Optional[str]) -> str:
    if explicit_dir:
        os.makedirs(explicit_dir, exist_ok=True)
        return os.path.abspath(explicit_dir)
    try:
        from core.run_context import get_current_run_context

        ctx = get_current_run_context()
        if ctx is not None:
            ctx.ensure_dirs()
            return os.path.abspath(str(ctx.work_dir))
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    out_dir = utils.get_output_dir()
    os.makedirs(out_dir, exist_ok=True)
    return os.path.abspath(out_dir)


def _record_usage(usage_metadata: Any, model_name: str, operation: str) -> None:
    """Records token usage (including thoughts) exactly once in active ledger or fallback tracker."""
    if usage_metadata is None:
        return
    try:
        from core.cost_engine import get_current_ledger

        ledger = get_current_ledger()
        if ledger is not None:
            ledger.record_llm_usage(
                model_id=model_name,
                usage_metadata=usage_metadata,
                agent_name=operation,
            )
            return
    except Exception:  # pylint: disable=broad-exception-caught
        pass

    try:
        tracker.record_usage_metadata(usage_metadata, model_id=model_name)
    except Exception:  # pylint: disable=broad-exception-caught
        pass


def _record_free_search(query: str) -> None:
    """Records a free reference search ($0.00) exactly once in active ledger or fallback tracker."""
    try:
        from core.cost_engine import get_current_ledger

        ledger = get_current_ledger()
        if ledger is not None:
            ledger.record_free_search(
                count=1,
                provider="free_ref_cascade",
                agent_name="reference_selector",
                metadata={"query": query},
            )
            return
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    try:
        tracker.record_search(1)
    except Exception:  # pylint: disable=broad-exception-caught
        pass


def _parse_json_response(raw_text: str) -> Dict[str, Any]:
    """Parses JSON from Gemini response text, stripping optional code fences."""
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def _validate_index(value: Any, max_index: int) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        idx = int(value)
    except (TypeError, ValueError):
        return None
    if 1 <= idx <= max_index:
        return idx
    return None


# ---------------------------------------------------------------------------
# Single-Call Contact-Sheet Vision Selection
# ---------------------------------------------------------------------------

def select_best_from_contact_sheet(
    contact_sheet: ContactSheetBundle,
    query: str,
    scene_context: str = "",
    client: Any = None,
) -> ContactSheetSelection:
    """Evaluates all thumbnails on ONE Contact Sheet with a single Vision call.

    Watermarked stock photos are explicitly allowed as likeness references for
    Nano Banana illustration generation.
    """
    active_client = client if client is not None else utils.client
    num_items = len(contact_sheet.items)

    if num_items == 0:
        return ContactSheetSelection(
            best_index=None,
            fallback_index=None,
            score=0.0,
            use_direct=False,
            reasoning="No candidate thumbnails available on contact sheet.",
        )

    if active_client is None:
        return ContactSheetSelection(
            best_index=1,
            fallback_index=2 if num_items >= 2 else None,
            score=0.5,
            use_direct=False,
            reasoning="Gemini client unavailable; selected top-ranked candidate.",
        )

    candidate_lines = [
        (
            f"#{item.index}: title='{item.candidate.title[:70]}', "
            f"dims={item.candidate.width or item.thumb_width}x"
            f"{item.candidate.height or item.thumb_height}, "
            f"engine={item.candidate.engine}"
        )
        for item in contact_sheet.items
    ]
    catalog_text = "\n".join(candidate_lines)

    prompt = (
        "You are an expert visual art director choosing the single best visual likeness "
        "reference image from a numbered Contact Sheet (#1 to #"
        f"{num_items}) for a whiteboard storyboard illustrator.\n\n"
        f"Target Subject / Query: \"{query}\"\n"
        f"Scene Context: \"{scene_context}\"\n\n"
        f"Candidate Metadata:\n{catalog_text}\n\n"
        "IMPORTANT SELECTION RULES:\n"
        "1. These images are used as VISUAL LIKENESS REFERENCES for an AI illustrator "
        "(Nano Banana), NOT shown directly as raw stock photos.\n"
        "2. WATERMARKED STOCK PHOTOS ARE COMPLETELY ACCEPTABLE! Do NOT penalize or reject "
        "a candidate because of Getty/Shutterstock/Alamy watermarks if the subject's face, "
        "costume, architecture, or historical/factual likeness is accurate and clear.\n"
        "3. Reject wrong subjects, unreadable blurry blobs, unrelated charts/text memes, "
        "or generic icons.\n"
        "4. If NONE of the candidates depict the requested subject accurately, set "
        "\"best_index\": null, \"fallback_index\": null, and provide a sharper "
        "\"refined_query\" for a retry search.\n\n"
        "Return strictly valid JSON with keys:\n"
        "{\n"
        "  \"best_index\": int (1..N) or null,\n"
        "  \"fallback_index\": int (1..N, different from best_index) or null,\n"
        "  \"score\": float (0.0 to 1.0),\n"
        "  \"use_direct\": bool (true ONLY if unwatermarked, crisp, and score >= 0.85),\n"
        "  \"reasoning\": \"Concise 1-2 sentence explanation\",\n"
        "  \"refined_query\": string or null (provide if best_index is null or score < 0.45)\n"
        "}"
    )

    model_name, gen_cfg = _resolve_reference_selector_model()
    try:
        response = active_client.models.generate_content(
            model=model_name,
            contents=[
                prompt,
                types.Part.from_bytes(
                    data=contact_sheet.sheet_bytes,
                    mime_type=contact_sheet.sheet_mime_type,
                ),
            ],
            config=gen_cfg,
        )
        _record_usage(getattr(response, "usage_metadata", None), model_name, "reference_selector")
        payload = _parse_json_response(getattr(response, "text", "") or "{}")

        best_idx = _validate_index(payload.get("best_index"), num_items)
        fallback_idx = _validate_index(payload.get("fallback_index"), num_items)
        if fallback_idx == best_idx:
            fallback_idx = None

        raw_score = payload.get("score", 0.0)
        try:
            score = max(0.0, min(1.0, float(raw_score)))
        except (TypeError, ValueError):
            score = 0.0

        refined = payload.get("refined_query")
        refined_str = str(refined).strip() if refined else None

        return ContactSheetSelection(
            best_index=best_idx,
            fallback_index=fallback_idx,
            score=score,
            use_direct=bool(payload.get("use_direct", False)) and score >= 0.85,
            reasoning=str(payload.get("reasoning") or "").strip(),
            refined_query=refined_str or None,
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("Contact-sheet Vision selection failed (%s); falling back to #1.", exc)
        return ContactSheetSelection(
            best_index=1,
            fallback_index=2 if num_items >= 2 else None,
            score=0.5,
            use_direct=False,
            reasoning=f"Vision selection error ({exc}); fell back to candidate #1.",
        )


# ---------------------------------------------------------------------------
# End-to-End Human-Like Reference Search & Smart Retry Pipeline
# ---------------------------------------------------------------------------

def search_and_select_reference(
    query: str,
    scene_context: str = "",
    max_candidates: int = 8,
    max_retries: int = 1,
    min_accept_score: float = DEFAULT_MIN_ACCEPT_SCORE,
    output_dir: Optional[str] = None,
    grounding_urls: Optional[Sequence[str]] = None,
    client: Any = None,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Searches free engines, reviews ONE contact sheet via Vision, downloads winner only.

    Fixes the legacy bug of re-downloading ``idx=0`` twice by tracking ``seen_urls``
    across smart retries when Vision returns ``best_index=None`` + ``refined_query``.
    """
    clean_q = (query or "").strip()
    if not clean_q:
        return {
            "image_path": None,
            "use_direct": False,
            "score": 0.0,
            "reasoning": "Empty reference search query.",
            "best_index": None,
            "fallback_index": None,
            "refined_query": None,
            "query_used": "",
            "source_engine": None,
            "candidates_evaluated": 0,
            "attempts": 0,
        }

    out_dir = _resolve_output_dir(output_dir)
    seen_urls: Set[str] = set()
    current_query = clean_q
    attempts_made = 0

    best_selection: Optional[ContactSheetSelection] = None
    best_thumbnails: List[FetchedThumbnail] = []
    best_query_used = clean_q

    for attempt in range(max_retries + 1):
        attempts_made = attempt + 1
        _record_free_search(current_query)

        candidates = search_reference_candidates(
            current_query,
            max_candidates=max_candidates,
            exclude_urls=seen_urls,
            grounding_urls=grounding_urls if attempt == 0 else None,
            session=session,
        )
        for cand in candidates:
            seen_urls.add(cand.image_url)

        if not candidates:
            logger.info("No new reference candidates for '%s' (attempt %d).", current_query, attempts_made)
            break

        thumbnails = fetch_thumbnails_concurrently(
            candidates,
            max_thumbnails=max_candidates,
            session=session,
        )
        if not thumbnails:
            logger.info("All candidate thumbnails failed validation for '%s'.", current_query)
            continue

        sheet = build_contact_sheet(thumbnails)
        selection = select_best_from_contact_sheet(
            sheet,
            query=current_query,
            scene_context=scene_context,
            client=client,
        )

        # Keep the strongest valid selection across attempts
        if selection.best_index is not None and (
            best_selection is None
            or best_selection.best_index is None
            or selection.score > best_selection.score
        ):
            best_selection = selection
            best_thumbnails = thumbnails
            best_query_used = current_query
        elif best_selection is None:
            best_selection = selection
            best_thumbnails = thumbnails
            best_query_used = current_query

        accepted = (
            selection.best_index is not None and selection.score >= min_accept_score
        )
        if accepted:
            break

        # Smart retry ONLY when Vision returns a fresh refined_query
        if (
            attempt < max_retries
            and selection.refined_query
            and selection.refined_query.strip().lower() != current_query.lower()
        ):
            logger.info(
                "Smart reference retry: '%s' -> '%s' (prev best=%s, score=%.2f)",
                current_query,
                selection.refined_query,
                selection.best_index,
                selection.score,
            )
            current_query = selection.refined_query.strip()
        else:
            break

    if best_selection is None or best_selection.best_index is None:
        return {
            "image_path": None,
            "use_direct": False,
            "score": best_selection.score if best_selection else 0.0,
            "reasoning": (
                best_selection.reasoning
                if best_selection
                else f"No valid reference candidates found for '{clean_q}'."
            ),
            "best_index": None,
            "fallback_index": None,
            "refined_query": best_selection.refined_query if best_selection else None,
            "query_used": best_query_used,
            "source_engine": None,
            "candidates_evaluated": len(best_thumbnails),
            "attempts": attempts_made,
        }

    downloaded: Optional[DownloadedReference] = download_winner_with_fallback(
        best_thumbnails,
        best_index=best_selection.best_index,
        fallback_index=best_selection.fallback_index,
        query=best_query_used,
        output_dir=out_dir,
        session=session,
    )

    if downloaded is None:
        return {
            "image_path": None,
            "use_direct": False,
            "score": best_selection.score,
            "reasoning": (
                f"Winner #{best_selection.best_index} and fallback "
                f"#{best_selection.fallback_index} failed full-res download."
            ),
            "best_index": best_selection.best_index,
            "fallback_index": best_selection.fallback_index,
            "refined_query": best_selection.refined_query,
            "query_used": best_query_used,
            "source_engine": None,
            "candidates_evaluated": len(best_thumbnails),
            "attempts": attempts_made,
        }

    return {
        "image_path": downloaded.image_path,
        "use_direct": best_selection.use_direct,
        "score": best_selection.score,
        "reasoning": best_selection.reasoning,
        "best_index": best_selection.best_index,
        "fallback_index": best_selection.fallback_index,
        "refined_query": best_selection.refined_query,
        "query_used": best_query_used,
        "source_engine": downloaded.candidate.engine,
        "used_fallback": downloaded.used_fallback,
        "width": downloaded.width,
        "height": downloaded.height,
        "candidates_evaluated": len(best_thumbnails),
        "attempts": attempts_made,
    }


# ---------------------------------------------------------------------------
# Scene-Level Reference Budget Cap (2-3 across local + web + prev_scene_ref)
# ---------------------------------------------------------------------------

def select_scene_references(
    search_queries: Optional[Sequence[str]] = None,
    local_asset_paths: Optional[Sequence[str]] = None,
    prev_scene_ref: Optional[str] = None,
    scene_context: str = "",
    max_references: Optional[int] = None,
    output_dir: Optional[str] = None,
    client: Any = None,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Selects and caps total scene references across local + prev_scene + web.

    Enforces ``max_references`` (configurable 2-3, default 3) so Nano Banana
    receives a crisp, non-bloated set of the strongest visual references.
    """
    cap = _resolve_max_references(max_references)
    selected_paths: List[str] = []
    sources: List[str] = []
    details: List[Dict[str, Any]] = []
    seen_norm: Set[str] = set()

    def _add_path(path_str: str, source_tag: str, meta: Optional[Dict[str, Any]] = None) -> bool:
        if len(selected_paths) >= cap:
            return False
        if not path_str or not os.path.isfile(path_str):
            return False
        abs_p = os.path.abspath(path_str)
        norm_key = os.path.normcase(abs_p)
        if norm_key in seen_norm:
            return False
        seen_norm.add(norm_key)
        selected_paths.append(abs_p)
        sources.append(source_tag)
        entry = {"path": abs_p, "source": source_tag}
        if meta:
            entry.update(meta)
        details.append(entry)
        return True

    # 1. Local user assets (highest fidelity grounding)
    for local_path in local_asset_paths or []:
        if len(selected_paths) >= cap:
            break
        _add_path(local_path, "local_asset")

    # 2. Optional previous-scene continuity frame
    if prev_scene_ref and len(selected_paths) < cap:
        _add_path(prev_scene_ref, "prev_scene_ref")

    # 3. Free contact-sheet web references for remaining slots
    for raw_query in search_queries or []:
        if len(selected_paths) >= cap:
            break
        clean_q = (raw_query or "").strip()
        if not clean_q:
            continue
        res = search_and_select_reference(
            query=clean_q,
            scene_context=scene_context,
            output_dir=output_dir,
            client=client,
            session=session,
        )
        img_path = res.get("image_path")
        if img_path:
            _add_path(
                img_path,
                f"web:{res.get('source_engine') or 'search'}",
                meta={
                    "query": res.get("query_used", clean_q),
                    "score": res.get("score", 0.0),
                    "reasoning": res.get("reasoning", ""),
                },
            )

    return {
        "selected_paths": selected_paths,
        "count": len(selected_paths),
        "max_references": cap,
        "sources": sources,
        "details": details,
    }


# ---------------------------------------------------------------------------
# Backward-Compatible Public Wrappers (Preserves Existing Callers)
# ---------------------------------------------------------------------------

def search_and_download_reference(
    query: str,
    max_results: int = 8,
    scene_context: str = "",
    output_dir: Optional[str] = None,
) -> Optional[str]:
    """Searches free engines, picks best via Contact-Sheet Vision, downloads winner."""
    if not query or not query.strip():
        return None

    result = search_and_select_reference(
        query=query,
        scene_context=scene_context,
        max_candidates=max_results,
        output_dir=output_dir,
    )
    if result.get("image_path"):
        return str(result["image_path"])

    # Direct rescue if Vision returned None but client was absent
    if utils.client is None:
        out_dir = _resolve_output_dir(output_dir)
        for cand in search_reference_candidates(query, max_candidates=max_results):
            downloaded = download_full_res_candidate(cand, query=query, output_dir=out_dir)
            if downloaded is not None:
                return downloaded.image_path
    return None


def evaluate_reference_image(
    image_path: str,
    query: str,
    scene_context: str = "",
    client: Any = None,
) -> Dict[str, Any]:
    """Evaluates a single reference image using ``gemini-4-helium`` (medium) Vision.

    Watermarked stock images are acceptable as visual likeness references
    (``use_direct=False``) while unwatermarked crisp images with score >= 0.85
    can be marked ``use_direct=True``.
    """
    default_result: Dict[str, Any] = {
        "image_path": image_path,
        "use_direct": False,
        "score": 0.0,
        "reasoning": "Gemini client unavailable or evaluation skipped.",
    }

    active_client = client if client is not None else utils.client
    if not active_client or not image_path or not os.path.isfile(image_path):
        return default_result

    try:
        with open(image_path, "rb") as handle:
            img_bytes = handle.read()

        lower = image_path.lower()
        mime_type = "image/png"
        if lower.endswith((".jpg", ".jpeg")):
            mime_type = "image/jpeg"
        elif lower.endswith(".webp"):
            mime_type = "image/webp"

        prompt = (
            "You are an expert art director evaluating a candidate reference image "
            "for a documentary whiteboard storyboard.\n"
            f"Subject / Query: \"{query}\"\n"
            f"Scene context: \"{scene_context}\"\n\n"
            "Note: Stock watermarks are ACCEPTABLE when the image is used as a visual "
            "likeness reference for Nano Banana (set use_direct=false, score based on "
            "subject accuracy & clarity). Set use_direct=true ONLY if unwatermarked, "
            "high resolution, and score >= 0.85.\n\n"
            "Output strictly valid JSON:\n"
            "{\n"
            "  \"score\": float (0.0 to 1.0),\n"
            "  \"use_direct\": bool,\n"
            "  \"reasoning\": \"Short 1-2 sentence explanation\"\n"
            "}"
        )
        model_name, gen_cfg = _resolve_reference_selector_model()
        response = active_client.models.generate_content(
            model=model_name,
            contents=[prompt, types.Part.from_bytes(data=img_bytes, mime_type=mime_type)],
            config=gen_cfg,
        )
        _record_usage(getattr(response, "usage_metadata", None), model_name, "reference_evaluator")
        data = _parse_json_response(getattr(response, "text", "") or "{}")
        score = max(0.0, min(1.0, float(data.get("score", 0.0))))
        return {
            "image_path": image_path,
            "score": score,
            "use_direct": bool(data.get("use_direct", False)) and score >= 0.85,
            "reasoning": str(data.get("reasoning") or "").strip(),
        }
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("Single reference evaluation failed (%s).", exc)
        default_result["reasoning"] = str(exc)
        return default_result


def reference_evaluator_tool_fn(
    query: str,
    scene_context: str = "",
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Unified tool: free multi-engine contact-sheet search + Vision selection."""
    return search_and_select_reference(
        query=query,
        scene_context=scene_context,
        output_dir=output_dir,
    )


def fetch_multi_entity_references(
    search_queries: List[str],
    scene_context: str = "",
    max_refs: int = DEFAULT_MAX_REFERENCES,
    local_refs: Optional[List[str]] = None,
    prev_scene_ref: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> List[str]:
    """Selects up to ``max_refs`` (default 3) reference paths across local + web + prev scene."""
    result = select_scene_references(
        search_queries=search_queries,
        local_asset_paths=local_refs,
        prev_scene_ref=prev_scene_ref,
        scene_context=scene_context,
        max_references=max_refs,
        output_dir=output_dir,
    )
    return list(result["selected_paths"])
