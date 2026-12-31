"""
Client-Optimized SAM 3 Segmentation Tool (Zero sam3-hosting/ Changes, Zero OpenCV Hacks).

Optimizations implemented strictly on the client side:
1. Prompts ``gemini-4-helium`` (``thinking_level="minimal"``, ``max_output_tokens=512``,
   ``response_mime_type="application/json"``) Vision for 3 to 5 COARSE,
   non-overlapping semantic drawing groups (eliminating 10+ fragmented
   overlapping requests per panel while keeping grouping LLM cost minimal and
   ensuring thinking tokens never starve JSON output).
2. Resizes panel images in memory to max 768px width and encodes as JPEG q=85
   before POSTing to the existing SAM 3 ``/predict`` endpoint (``draw_animation``
   scales returned masks cleanly back to panel dimensions).
3. Caches Cloud Run Identity Tokens in memory for 45 minutes (eliminating
   repeated ``gcloud`` subprocess calls per panel), refreshing once on 401/403.
4. Uses a pooled ``requests.Session`` + ``ThreadPoolExecutor(max_workers=3)``
   across the 3-5 prompts and records exact Cloud Run GPU wall-clock seconds
   into ``RunCostLedger`` when available.
5. Writes collision-free filenames inside ``work_dir`` (UUID-suffixed, never
   ``int(time.time())``).
6. When ``enable_sam=False`` or the endpoint is unreachable, returns a clean
   disabled/fallback result (``None`` from ``segmentation_tool_fn``) so
   ``draw_animation.py`` runs its clean native single-pass drawing with ZERO
   brittle OpenCV contour hacks.
"""
from __future__ import annotations

import io
import json
import logging
import os
import random
import re
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests
from PIL import Image
from requests.adapters import HTTPAdapter

from google.genai import types

from cost_tracker import tracker
from . import utils

logger = logging.getLogger(__name__)

DEFAULT_VISION_MODEL = "gemini-4-helium"
DEFAULT_VISION_THINKING = "minimal"
DEFAULT_GROUP_MAX_OUTPUT_TOKENS = 512
DEFAULT_MAX_UPLOAD_WIDTH = 768
DEFAULT_JPEG_QUALITY = 85
DEFAULT_TOKEN_CACHE_MINUTES = 45
DEFAULT_TOKEN_TTL_SECONDS = DEFAULT_TOKEN_CACHE_MINUTES * 60  # 45 minutes
DEFAULT_MAX_WORKERS = 3
DEFAULT_MAX_CONCURRENCY = 3
MIN_COARSE_GROUPS = 3
MAX_COARSE_GROUPS = 5
DEFAULT_REQUEST_TIMEOUT = 60.0
DEFAULT_RETRY_BACKOFF_SECONDS = 1.5
DEFAULT_RETRY_JITTER_MAX_SECONDS = 0.35
DEFAULT_MAX_TRANSIENT_RETRIES = 1
RETRYABLE_HTTP_STATUSES = frozenset({429, 500, 503})

_EXCLUDED_GROUP_LABELS = {
    "background",
    "whiteboard",
    "white background",
    "blank background",
    "canvas",
    "entire scene",
    "whole image",
}


@dataclass
class SegmentationResult:
    """Structured outcome returned by ``segment_panel``."""

    status: str  # "success" | "disabled" | "unreachable" | "error"
    json_path: Optional[str] = None
    groups: List[str] = field(default_factory=list)
    masks_count: int = 0
    gpu_wall_seconds: float = 0.0
    upload_size: Optional[Tuple[int, int]] = None
    original_size: Optional[Tuple[int, int]] = None
    token_cache_hit: bool = False
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# 45-Minute Thread-Safe Cloud Run Identity Token Cache
# ---------------------------------------------------------------------------

class CloudRunTokenCache:
    """In-memory Cloud Run Identity Token cache with 45-minute TTL."""

    def __init__(
        self,
        ttl_seconds: float = DEFAULT_TOKEN_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_seconds = float(ttl_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._token: Optional[str] = None
        self._audience: Optional[str] = None
        self._expires_at: float = 0.0

    def get_token(
        self,
        audience: str,
        force_refresh: bool = False,
        fetcher: Optional[Callable[[str], Optional[str]]] = None,
        ttl_seconds: Optional[float] = None,
    ) -> Tuple[Optional[str], bool]:
        """Returns ``(token, cache_hit)``; fetches fresh token only on miss/expiry."""
        with self._lock:
            now = self._clock()
            effective_ttl = (
                float(ttl_seconds) if ttl_seconds is not None else self._ttl_seconds
            )
            if (
                not force_refresh
                and self._token is not None
                and self._audience == audience
                and now < self._expires_at
            ):
                return self._token, True

            fetch_fn = fetcher or _fetch_cloud_run_identity_token
            token = fetch_fn(audience)
            if token:
                self._token = token
                self._audience = audience
                self._expires_at = self._clock() + effective_ttl
            else:
                self._token = None
                self._audience = None
                self._expires_at = 0.0
            return token, False

    def invalidate(self) -> None:
        """Clears cached identity token immediately (e.g., on HTTP 401/403)."""
        with self._lock:
            self._token = None
            self._audience = None
            self._expires_at = 0.0


def _fetch_cloud_run_identity_token(audience: str) -> Optional[str]:
    """Acquires a Cloud Run Identity Token via ADC first, then gcloud CLI fallback."""
    # Step A: Google Application Default Credentials
    try:
        import google.auth  # pylint: disable=import-outside-toplevel
        import google.auth.transport.requests  # pylint: disable=import-outside-toplevel
        from google.oauth2 import id_token  # pylint: disable=import-outside-toplevel

        credentials, _ = google.auth.default()
        auth_req = google.auth.transport.requests.Request()
        credentials.refresh(auth_req)
        token = id_token.fetch_id_token(auth_req, audience)
        if token:
            logger.debug("Fetched Cloud Run ID token via ADC for %s", audience)
            return str(token)
    except Exception:  # pylint: disable=broad-exception-caught
        pass

    # Step B: gcloud CLI fallback (called at most once per 45-minute cache window)
    try:
        cmd = ["gcloud", "auth", "print-identity-token"]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
            shell=(os.name == "nt"),
        )
        token = proc.stdout.strip()
        if token:
            logger.debug("Fetched Cloud Run ID token via gcloud CLI.")
            return token
    except (subprocess.SubprocessError, OSError) as exc:
        logger.debug("gcloud identity token unavailable: %s", exc)

    return None


_DEFAULT_TOKEN_CACHE = CloudRunTokenCache()
_SESSION_LOCK = threading.Lock()
_SHARED_SAM_SESSION: Optional[requests.Session] = None
_SEMAPHORE_LOCK = threading.Lock()
_GLOBAL_SAM_SEMAPHORE: Optional[threading.Semaphore] = None
_GLOBAL_SAM_SEMAPHORE_LIMIT: Optional[int] = None


def get_global_sam_semaphore(max_concurrency: int = DEFAULT_MAX_CONCURRENCY) -> threading.Semaphore:
    """Returns a process-wide semaphore capping simultaneous Cloud Run SAM 3 POSTs."""
    global _GLOBAL_SAM_SEMAPHORE, _GLOBAL_SAM_SEMAPHORE_LIMIT  # pylint: disable=global-statement
    bounded = max(1, int(max_concurrency))
    with _SEMAPHORE_LOCK:
        if _GLOBAL_SAM_SEMAPHORE is None or _GLOBAL_SAM_SEMAPHORE_LIMIT != bounded:
            _GLOBAL_SAM_SEMAPHORE = threading.BoundedSemaphore(bounded)
            _GLOBAL_SAM_SEMAPHORE_LIMIT = bounded
        return _GLOBAL_SAM_SEMAPHORE


def reset_global_sam_semaphore() -> None:
    """Resets the process-wide SAM semaphore (useful in isolated tests)."""
    global _GLOBAL_SAM_SEMAPHORE, _GLOBAL_SAM_SEMAPHORE_LIMIT  # pylint: disable=global-statement
    with _SEMAPHORE_LOCK:
        _GLOBAL_SAM_SEMAPHORE = None
        _GLOBAL_SAM_SEMAPHORE_LIMIT = None


def get_sam_session() -> requests.Session:
    """Returns a pooled requests.Session dedicated to SAM 3 Cloud Run calls."""
    global _SHARED_SAM_SESSION  # pylint: disable=global-statement
    with _SESSION_LOCK:
        if _SHARED_SAM_SESSION is None:
            session = requests.Session()
            adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8)
            session.mount("http://", adapter)
            session.mount("https://", adapter)
            _SHARED_SAM_SESSION = session
        return _SHARED_SAM_SESSION


# ---------------------------------------------------------------------------
# Config, Model Registry & Cost Ledger Bridges
# ---------------------------------------------------------------------------

def _resolve_sam_settings(
    explicit_enable: Optional[bool],
    explicit_url: Optional[str],
    config: Any = None,
) -> Tuple[bool, str, int, int, int, int, int, int, float, int]:
    """Resolves SAM settings including ``max_concurrency``, ``timeout_seconds``, and token TTL."""
    enabled = True
    api_url = ""
    max_width = DEFAULT_MAX_UPLOAD_WIDTH
    jpeg_quality = DEFAULT_JPEG_QUALITY
    max_workers = DEFAULT_MAX_WORKERS
    max_concurrency = DEFAULT_MAX_CONCURRENCY
    min_groups = MIN_COARSE_GROUPS
    max_groups = MAX_COARSE_GROUPS
    timeout_seconds = DEFAULT_REQUEST_TIMEOUT
    token_cache_minutes = DEFAULT_TOKEN_CACHE_MINUTES

    sam_cfg_loaded = False
    try:
        cfg = config
        if cfg is None:
            from core.run_context import get_current_config

            cfg = get_current_config()
        sam_cfg = getattr(cfg, "sam", None)
        if sam_cfg is not None:
            sam_cfg_loaded = True
            enabled = bool(getattr(sam_cfg, "enabled", enabled))
            api_url = str(getattr(sam_cfg, "api_url", "") or "")
            max_width = int(getattr(sam_cfg, "upload_max_dim", max_width))
            jpeg_quality = int(getattr(sam_cfg, "jpeg_quality", jpeg_quality))
            max_workers = int(getattr(sam_cfg, "max_workers", max_workers))
            raw_conc = getattr(sam_cfg, "max_concurrency", None)
            max_concurrency = int(raw_conc) if raw_conc is not None else max_workers
            min_groups = int(getattr(sam_cfg, "min_groups", min_groups))
            max_groups = int(getattr(sam_cfg, "max_groups", max_groups))
            timeout_seconds = float(getattr(sam_cfg, "timeout_seconds", timeout_seconds))
            token_cache_minutes = int(
                getattr(sam_cfg, "token_cache_minutes", token_cache_minutes)
            )
    except Exception:  # pylint: disable=broad-exception-caught
        pass

    if not api_url:
        try:
            import config as legacy_cfg

            api_url = str(getattr(legacy_cfg, "SAM_API_URL", "") or "")
            if explicit_enable is None and not sam_cfg_loaded:
                enabled = bool(getattr(legacy_cfg, "ENABLE_SAM", True))
        except Exception:  # pylint: disable=broad-exception-caught
            pass

    if explicit_enable is not None:
        enabled = bool(explicit_enable)
    if explicit_url is not None:
        api_url = explicit_url.strip()

    return (
        enabled,
        api_url.strip(),
        max_width,
        jpeg_quality,
        max(1, max_workers),
        max(1, max_concurrency),
        max(1, min_groups),
        max(min_groups, max_groups),
        max(1.0, timeout_seconds),
        max(1, token_cache_minutes),
    )


def _resolve_vision_model_and_config() -> Tuple[str, types.GenerateContentConfig]:
    """Resolves ``sam3_group_identifier`` config pinned to minimal thinking & 512 tokens.

    Always pins ``thinking_level="minimal"``, ``max_output_tokens=512``, and
    ``response_mime_type="application/json"`` regardless of higher-tier
    ``vision_qa_thinking_level`` settings so thinking tokens never starve the
    coarse 3-5 group JSON payload while keeping grouping cost under $0.002/panel.
    """
    model_name = DEFAULT_VISION_MODEL

    try:
        from core.run_context import get_current_config

        cfg = get_current_config()
        models_cfg = getattr(cfg, "models", None)
        if models_cfg is not None:
            model_name = (
                getattr(models_cfg, "vision_qa", None)
                or getattr(models_cfg, "subagent", None)
                or model_name
            )
    except Exception:  # pylint: disable=broad-exception-caught
        pass

    try:
        from core.model_registry import get_model_registry

        return model_name, get_model_registry().build_generate_content_config(
            model_id=model_name,
            thinking_level=DEFAULT_VISION_THINKING,
            max_output_tokens=DEFAULT_GROUP_MAX_OUTPUT_TOKENS,
            response_mime_type="application/json",
        )
    except Exception:  # pylint: disable=broad-exception-caught
        pass

    return model_name, types.GenerateContentConfig(
        response_mime_type="application/json",
        max_output_tokens=DEFAULT_GROUP_MAX_OUTPUT_TOKENS,
        thinking_config=types.ThinkingConfig(thinking_level=DEFAULT_VISION_THINKING),
    )


def _resolve_work_dir(explicit_dir: Optional[str]) -> str:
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


def _record_vision_usage(usage_metadata: Any, model_name: str) -> None:
    """Records Vision token usage exactly once in active ledger or fallback tracker."""
    if usage_metadata is None:
        return
    try:
        from core.cost_engine import get_current_ledger

        ledger = get_current_ledger()
        if ledger is not None:
            ledger.record_llm_usage(
                model_id=model_name,
                usage_metadata=usage_metadata,
                agent_name="sam3_group_identifier",
            )
            return
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    try:
        tracker.record_usage_metadata(usage_metadata, model_id=model_name)
    except Exception:  # pylint: disable=broad-exception-caught
        pass


def _record_sam_gpu_seconds(
    gpu_seconds: float,
    prompt_count: int,
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
) -> None:
    """Records exact Cloud Run GPU wall-clock seconds into active RunCostLedger."""
    if gpu_seconds <= 0.0:
        return
    try:
        from core.cost_engine import get_current_ledger

        ledger = get_current_ledger()
        if ledger is not None:
            ledger.record_sam3_gpu(
                gpu_seconds=gpu_seconds,
                calls=prompt_count,
                agent_name="sam3_segmentation",
                scene_id=scene_id,
                subscene_id=subscene_id,
            )
    except Exception:  # pylint: disable=broad-exception-caught
        pass


# ---------------------------------------------------------------------------
# In-Memory 768px JPEG Compression & Coarse Semantic Group Identification
# ---------------------------------------------------------------------------

def prepare_sam_upload_jpeg(
    image_path: str,
    max_width: int = DEFAULT_MAX_UPLOAD_WIDTH,
    quality: int = DEFAULT_JPEG_QUALITY,
) -> Tuple[bytes, Tuple[int, int], Tuple[int, int]]:
    """Resizes panel in memory to <= max_width and encodes as RGB JPEG q=85.

    Returns ``(jpeg_bytes, (upload_w, upload_h), (orig_w, orig_h))``.
    """
    with Image.open(image_path) as opened:
        orig_w, orig_h = opened.size
        if opened.mode in ("RGBA", "LA", "P"):
            rgba = opened.convert("RGBA")
            rgb = Image.new("RGB", rgba.size, (255, 255, 255))
            rgb.paste(rgba, mask=rgba.split()[-1])
        else:
            rgb = opened.convert("RGB")

    if orig_w > max_width:
        scale = float(max_width) / float(orig_w)
        new_w = max_width
        new_h = max(1, int(round(orig_h * scale)))
        resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
    else:
        resized = rgb

    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue(), resized.size, (orig_w, orig_h)


def _normalize_coarse_groups(
    raw_items: Any,
    max_groups: int = MAX_COARSE_GROUPS,
) -> List[str]:
    """Cleans, deduplicates, filters background labels, and caps to <= 5 coarse groups."""
    if isinstance(raw_items, dict):
        raw_items = raw_items.get("groups") or raw_items.get("objects") or []
    if not isinstance(raw_items, list):
        return ["main subject"]

    cleaned: List[str] = []
    seen_lower: set[str] = set()
    for entry in raw_items:
        label = " ".join(str(entry or "").strip().split())
        if not label:
            continue
        low = label.lower()
        if low in _EXCLUDED_GROUP_LABELS or low in seen_lower:
            continue
        seen_lower.add(low)
        cleaned.append(label)
        if len(cleaned) >= max_groups:
            break

    return cleaned or ["main subject"]


def identify_coarse_drawing_groups(
    image_path: str,
    jpeg_bytes: Optional[bytes] = None,
    client: Any = None,
    min_groups: int = MIN_COARSE_GROUPS,
    max_groups: int = MAX_COARSE_GROUPS,
) -> List[str]:
    """Prompts ``gemini-4-helium`` (minimal thinking, 512 max tokens) for 3-5 COARSE drawing groups."""
    active_client = client if client is not None else utils.client
    if active_client is None:
        return ["main subject"]

    if jpeg_bytes is not None:
        payload_bytes = jpeg_bytes
        mime_type = "image/jpeg"
    else:
        with open(image_path, "rb") as handle:
            payload_bytes = handle.read()
        mime_type = "image/jpeg" if image_path.lower().endswith((".jpg", ".jpeg")) else "image/png"

    prompt = (
        "Analyze this whiteboard storyboard panel and identify between "
        f"{min_groups} and {max_groups} COARSE, non-overlapping semantic drawing groups "
        "for sequential hand-drawn animation.\n\n"
        "STRICT RULES:\n"
        f"1. Output strictly between {min_groups} and {max_groups} high-level groups "
        "(or fewer only if the panel genuinely has fewer distinct focal regions). "
        f"NEVER output more than {max_groups} groups!\n"
        "2. Keep each whole character, vehicle, monument, or title banner as ONE coarse group "
        "(e.g. 'warrior riding horse on left', 'central fortress gateway', 'top title scroll').\n"
        "3. NEVER fragment one figure into tiny overlapping pieces like 'turban', 'eyes', "
        "'right hand', 'sword hilt', 'boots'.\n"
        "4. Exclude the blank white background and whiteboard canvas.\n"
        "5. Return ONLY a JSON list of concise string labels."
    )

    model_name, gen_cfg = _resolve_vision_model_and_config()
    try:
        response = active_client.models.generate_content(
            model=model_name,
            contents=[prompt, types.Part.from_bytes(data=payload_bytes, mime_type=mime_type)],
            config=gen_cfg,
        )
        _record_vision_usage(getattr(response, "usage_metadata", None), model_name)
        raw_text = (getattr(response, "text", "") or "").strip()
        if raw_text.startswith("```"):
            raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
            raw_text = re.sub(r"\s*```$", "", raw_text)
        parsed = json.loads(raw_text)
        return _normalize_coarse_groups(parsed, max_groups=max_groups)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("Coarse group identification failed (%s); using default subject.", exc)
        return ["main subject"]


# ---------------------------------------------------------------------------
# Concurrent SAM 3 /predict Client
# ---------------------------------------------------------------------------

def _post_single_sam_prompt(
    session: requests.Session,
    api_url: str,
    jpeg_bytes: bytes,
    prompt_text: str,
    headers: Dict[str, str],
    timeout: float,
    semaphore: Optional[threading.Semaphore] = None,
    max_retries: int = DEFAULT_MAX_TRANSIENT_RETRIES,
    retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Tuple[int, Optional[Dict[str, Any]], Optional[str]]:
    """POSTs a single coarse group prompt to SAM 3 ``/predict`` with bounded concurrency.

    Acquires ``semaphore`` strictly around each in-flight HTTP POST so parallel scenes
    never flood Cloud Run GPU capacity, and performs 1 brief jittered retry (~1.5s) on
    transient ``429``/``500``/``503`` responses (e.g., L4 cold-start warmup).
    """
    last_status = 0
    last_error: Optional[str] = None

    for attempt in range(max(0, max_retries) + 1):
        try:
            if semaphore is not None:
                with semaphore:
                    resp = session.post(
                        api_url,
                        files={"file": ("panel.jpg", jpeg_bytes, "image/jpeg")},
                        data={"prompt": prompt_text},
                        headers=headers,
                        timeout=timeout,
                    )
            else:
                resp = session.post(
                    api_url,
                    files={"file": ("panel.jpg", jpeg_bytes, "image/jpeg")},
                    data={"prompt": prompt_text},
                    headers=headers,
                    timeout=timeout,
                )

            if resp.status_code == 200:
                return 200, resp.json(), None

            last_status = resp.status_code
            last_error = f"HTTP {resp.status_code}"
            if resp.status_code in RETRYABLE_HTTP_STATUSES and attempt < max_retries:
                delay = retry_backoff_seconds + random.uniform(
                    0.0, DEFAULT_RETRY_JITTER_MAX_SECONDS
                )
                logger.info(
                    "SAM 3 transient HTTP %s for '%s' (attempt %d/%d); retrying in %.2fs.",
                    resp.status_code,
                    prompt_text,
                    attempt + 1,
                    max_retries + 1,
                    delay,
                )
                sleep_fn(delay)
                continue
            return last_status, None, last_error
        except requests.RequestException as exc:
            return 0, None, str(exc)

    return last_status, None, last_error


def _safe_stem(file_path: str, max_len: int = 32) -> str:
    stem = os.path.splitext(os.path.basename(file_path))[0]
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_")
    return (cleaned or "panel")[:max_len]


def segment_panel(
    image_path: str,
    output_dir: Optional[str] = None,
    enable_sam: Optional[bool] = None,
    sam_api_url: Optional[str] = None,
    client: Any = None,
    session: Optional[requests.Session] = None,
    token_cache: Optional[CloudRunTokenCache] = None,
    token_fetcher: Optional[Callable[[str], Optional[str]]] = None,
    timeout: Optional[float] = None,
    semaphore: Optional[threading.Semaphore] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    semantic_groups: Optional[Sequence[str]] = None,
    config: Any = None,
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
) -> SegmentationResult:
    """Segments a panel into 3-5 coarse drawing groups via Cloud Run SAM 3.

    When ``semantic_groups`` is provided by the caller (e.g., AGY-native vision),
    skips the ``sam3_group_identifier`` LLM call completely ($0.00 LLM spend).

    Returns ``SegmentationResult(status="disabled" | "unreachable", json_path=None)``
    when SAM is disabled or offline so ``draw_animation`` executes its clean native
    single-pass drawing without any brittle OpenCV contour hack.
    """
    (
        enabled,
        api_url,
        max_width,
        jpeg_quality,
        max_workers,
        max_concurrency,
        min_groups,
        max_groups,
        cfg_timeout_seconds,
        token_cache_minutes,
    ) = _resolve_sam_settings(
        explicit_enable=enable_sam,
        explicit_url=sam_api_url,
        config=config,
    )
    effective_timeout = float(timeout) if timeout is not None else cfg_timeout_seconds
    token_ttl_override = None if token_cache is not None else float(token_cache_minutes * 60)
    active_semaphore = (
        semaphore if semaphore is not None else get_global_sam_semaphore(max_concurrency)
    )

    if not enabled:
        logger.info("SAM 3 disabled in config; draw_animation will run single-pass draw.")
        return SegmentationResult(status="disabled", json_path=None)

    if not api_url:
        logger.info("SAM_API_URL unset; draw_animation will run single-pass draw.")
        return SegmentationResult(status="disabled", json_path=None)

    if not image_path or not os.path.isfile(image_path):
        return SegmentationResult(
            status="error",
            json_path=None,
            error=f"Image not found at '{image_path}'",
        )

    # 1. Resize panel in memory to <= 768px width + JPEG q=85
    try:
        jpeg_bytes, upload_size, orig_size = prepare_sam_upload_jpeg(
            image_path,
            max_width=max_width,
            quality=jpeg_quality,
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        return SegmentationResult(
            status="error",
            json_path=None,
            error=f"Failed preparing upload JPEG: {exc}",
        )

    # 2. Use caller-supplied semantic groups (ZERO LLM calls!) or identify via Vision
    if semantic_groups is not None:
        capped_limit = max(1, min(MAX_COARSE_GROUPS, max_groups))
        groups = _normalize_coarse_groups(list(semantic_groups), max_groups=capped_limit)
    else:
        groups = identify_coarse_drawing_groups(
            image_path,
            jpeg_bytes=jpeg_bytes,
            client=client,
            min_groups=min_groups,
            max_groups=max_groups,
        )

    # 3. Acquire cached Cloud Run Identity Token (honors cfg.sam.token_cache_minutes)
    cache = token_cache or _DEFAULT_TOKEN_CACHE
    audience = api_url.split("/predict")[0]
    token, cache_hit = cache.get_token(
        audience,
        fetcher=token_fetcher,
        ttl_seconds=token_ttl_override,
    )
    headers: Dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    # 4. Concurrent pooled POSTs to existing /predict endpoint
    active_session = session or get_sam_session()
    segmentations: Dict[str, Any] = {}
    auth_retry_groups: List[str] = []
    errors: List[str] = []

    wall_start = time.monotonic()
    worker_count = max(1, min(max_workers, max_concurrency, len(groups)))

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_map = {
            executor.submit(
                _post_single_sam_prompt,
                active_session,
                api_url,
                jpeg_bytes,
                grp,
                dict(headers),
                effective_timeout,
                active_semaphore,
                DEFAULT_MAX_TRANSIENT_RETRIES,
                DEFAULT_RETRY_BACKOFF_SECONDS,
                sleep_fn,
            ): grp
            for grp in groups
        }
        for future in as_completed(future_map):
            grp = future_map[future]
            status_code, seg_data, err = future.result()
            if status_code == 200 and isinstance(seg_data, dict):
                segmentations[grp] = seg_data
            elif status_code in (401, 403):
                auth_retry_groups.append(grp)
            else:
                errors.append(f"{grp}: {err or status_code}")

    # One-time token refresh retry if Cloud Run returned 401/403
    if auth_retry_groups:
        cache.invalidate()
        refreshed_token, _ = cache.get_token(
            audience,
            force_refresh=True,
            fetcher=token_fetcher,
            ttl_seconds=token_ttl_override,
        )
        retry_headers = {"Authorization": f"Bearer {refreshed_token}"} if refreshed_token else {}
        with ThreadPoolExecutor(max_workers=min(worker_count, len(auth_retry_groups))) as executor:
            retry_map = {
                executor.submit(
                    _post_single_sam_prompt,
                    active_session,
                    api_url,
                    jpeg_bytes,
                    grp,
                    dict(retry_headers),
                    effective_timeout,
                    active_semaphore,
                    DEFAULT_MAX_TRANSIENT_RETRIES,
                    DEFAULT_RETRY_BACKOFF_SECONDS,
                    sleep_fn,
                ): grp
                for grp in auth_retry_groups
            }
            for future in as_completed(retry_map):
                grp = retry_map[future]
                status_code, seg_data, err = future.result()
                if status_code == 200 and isinstance(seg_data, dict):
                    segmentations[grp] = seg_data
                else:
                    errors.append(f"{grp}: {err or status_code}")

    gpu_wall_seconds = round(max(0.0, time.monotonic() - wall_start), 4)

    valid_masks_total = sum(
        len(data.get("masks_base64") or [])
        for data in segmentations.values()
        if isinstance(data, dict)
    )

    if not segmentations or valid_masks_total == 0:
        logger.warning(
            "SAM 3 unreachable or returned 0 masks (%s); falling back to single-pass draw.",
            "; ".join(errors[:3]) or "empty masks",
        )
        return SegmentationResult(
            status="unreachable",
            json_path=None,
            groups=groups,
            masks_count=0,
            gpu_wall_seconds=gpu_wall_seconds,
            upload_size=upload_size,
            original_size=orig_size,
            token_cache_hit=cache_hit,
            error="; ".join(errors) if errors else "No masks returned by SAM 3.",
        )

    # Record exact Cloud Run GPU wall-clock seconds only when endpoint actually ran
    _record_sam_gpu_seconds(
        gpu_wall_seconds,
        prompt_count=len(groups),
        scene_id=scene_id,
        subscene_id=subscene_id,
    )

    # Preserve group order in output dictionary
    ordered_segs = {grp: segmentations[grp] for grp in groups if grp in segmentations}
    combined_payload = {
        "image_path": os.path.abspath(image_path),
        "original_size": list(orig_size),
        "upload_size": list(upload_size),
        "objects": list(ordered_segs.keys()),
        "segmentations": ordered_segs,
        "gpu_wall_seconds": gpu_wall_seconds,
    }

    # 5. Collision-free filename inside work_dir
    out_dir = _resolve_work_dir(output_dir)
    out_filename = f"seg_{_safe_stem(image_path)}_{uuid.uuid4().hex[:8]}.json"
    out_path = os.path.abspath(os.path.join(out_dir, out_filename))
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(combined_payload, handle, indent=2)

    logger.info(
        "SAM 3 segmented %d coarse groups (%d masks) in %.2fs -> %s",
        len(ordered_segs),
        valid_masks_total,
        gpu_wall_seconds,
        out_path,
    )
    return SegmentationResult(
        status="success",
        json_path=out_path,
        groups=list(ordered_segs.keys()),
        masks_count=valid_masks_total,
        gpu_wall_seconds=gpu_wall_seconds,
        upload_size=upload_size,
        original_size=orig_size,
        token_cache_hit=cache_hit,
    )


def segment_panel_with_groups(
    image_path: str,
    semantic_groups: Sequence[str],
    output_dir: Optional[str] = None,
    config: Any = None,
    scene_id: Optional[str] = None,
    subscene_id: Optional[str] = None,
    session: Optional[requests.Session] = None,
    token_cache: Optional[CloudRunTokenCache] = None,
    token_fetcher: Optional[Callable[[str], Optional[str]]] = None,
    timeout: Optional[float] = None,
    semaphore: Optional[threading.Semaphore] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    """Runs Cloud Run SAM 3 with caller/AGY-supplied groups (ZERO LLM calls) + RGBA cutouts.

    Caps ``semantic_groups`` strictly to 1..5 non-overlapping labels, POSTs directly
    to the configured Cloud Run SAM 3 ``/predict`` endpoint, extracts DSU-merged RGBA
    cutouts via ``tools.canvas_animator.extract_sam_rgba_layers``, and writes
    ``seg_metadata.json`` inside ``output_dir`` so downstream hand-draw and
    ``window.SB.*`` Canvas 2D animators can consume the layers immediately.
    """
    cleaned_groups = _normalize_coarse_groups(
        list(semantic_groups),
        max_groups=MAX_COARSE_GROUPS,
    )
    out_dir = _resolve_work_dir(output_dir)

    seg_result = segment_panel(
        image_path=image_path,
        output_dir=out_dir,
        config=config,
        semantic_groups=cleaned_groups,
        scene_id=scene_id,
        subscene_id=subscene_id,
        session=session,
        token_cache=token_cache,
        token_fetcher=token_fetcher,
        timeout=timeout,
        semaphore=semaphore,
        sleep_fn=sleep_fn,
    )

    extracted_layers: List[Dict[str, Any]] = []
    backdrop_path: Optional[str] = None
    layers_mode = "single_layer"
    if image_path and os.path.isfile(image_path):
        try:
            from tools.canvas_animator import extract_sam_rgba_layers

            extracted = extract_sam_rgba_layers(
                panel_image_path=image_path,
                segmentation_json_path=seg_result.json_path,
                work_dir=out_dir,
            )
            extracted_layers = [layer.model_dump() for layer in extracted.layers]
            backdrop_path = extracted.backdrop_path
            layers_mode = extracted.mode
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning("RGBA cutout extraction failed for '%s': %s", image_path, exc)

    metadata_path = os.path.abspath(os.path.join(out_dir, "seg_metadata.json"))
    payload: Dict[str, Any] = {
        "status": seg_result.status,
        "image_path": os.path.abspath(image_path) if image_path else "",
        "groups": seg_result.groups or cleaned_groups,
        "segmentation_json_path": seg_result.json_path,
        "seg_metadata_path": metadata_path,
        "backdrop_path": backdrop_path,
        "layers_mode": layers_mode,
        "layers": extracted_layers,
        "masks_count": seg_result.masks_count,
        "gpu_wall_seconds": seg_result.gpu_wall_seconds,
        "upload_size": list(seg_result.upload_size) if seg_result.upload_size else None,
        "original_size": list(seg_result.original_size) if seg_result.original_size else None,
        "token_cache_hit": seg_result.token_cache_hit,
        "scene_id": scene_id,
        "subscene_id": subscene_id,
        "error": seg_result.error,
    }

    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    return payload


def segmentation_tool_fn(
    image_path: str,
    output_dir: Optional[str] = None,
    enable_sam: Optional[bool] = None,
) -> Optional[str]:
    """Backward-compatible wrapper returning segmentation JSON path or None.

    Returns ``None`` when SAM is disabled or unreachable so ``draw_animation``
    executes its clean native single-pass whiteboard drawing.
    """
    result = segment_panel(
        image_path=image_path,
        output_dir=output_dir,
        enable_sam=enable_sam,
    )
    return result.json_path
