"""Date-aware, live-updating pricing registry for Storyboard AI v2.

Features:
1. Ships date-aware Dec 2026 + Jan 1, 2027 pricing via ``config/pricing_snapshot.json``.
2. Fetches and parses live pricing from ``https://ai.google.dev/gemini-api/docs/pricing``.
3. Maintains a 24-hour local JSON cache (``.cache/pricing_live_cache.json``).
4. Automatically refreshes from online when an unknown model ID is requested.
5. Gracefully falls back to cached or snapshot pricing when offline.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import httpx
from pydantic import BaseModel, Field

from core.config import PricingConfig, find_repo_root, resolve_project_path
from core.manifest import atomic_write_json

logger = logging.getLogger(__name__)

CACHE_PARSER_VERSION = "2.1"

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_BACKTICK_MODEL_RE = re.compile(r"`([a-z0-9][a-z0-9._-]+)`")
_TABLE_RE = re.compile(r"<table\b[^>]*>(.*?)</table>", re.IGNORECASE | re.DOTALL)
_ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
_CELL_RE = re.compile(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", re.IGNORECASE | re.DOTALL)
_DOLLAR_RE = re.compile(r"\$([0-9]+(?:\.[0-9]+)?)")
_DATE_THROUGH_2026_RE = re.compile(
    r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:\([^)]*\)\s*)?through\s+December\s+31,\s*2026",
    re.IGNORECASE,
)
_DATE_STARTING_2027_RE = re.compile(
    r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:\([^)]*\)\s*)?starting\s+January\s+1,\s*2027",
    re.IGNORECASE,
)
_PER_IMAGE_RE = re.compile(
    r"\$([0-9]+(?:\.[0-9]+)?)\s+per\s+([0-9.]+K)\s+image",
    re.IGNORECASE,
)
_PER_10S_AUDIO_RE = re.compile(
    r"\$([0-9]+(?:\.[0-9]+)?)\s+per\s+10s\s+audio"
    r"(?:\s+(through\s+December\s+31,\s*2026|starting\s+January\s+1,\s*2027))?",
    re.IGNORECASE,
)
_PER_SONG_RE = re.compile(r"\$([0-9]+(?:\.[0-9]+)?)\s+per\s+song", re.IGNORECASE)
_GROUNDING_1K_RE = re.compile(r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:per|/)\s*1,000", re.IGNORECASE)
_GROUNDING_GEMINI3_PLUS_RE = re.compile(
    r"gemini\s+3\s+and\s+newer.*?\$([0-9]+(?:\.[0-9]+)?)\s*(?:per|/)\s*1,000",
    re.IGNORECASE | re.DOTALL,
)


class TierRate(BaseModel):
    """Resolved per-tier pricing numbers for one model and effective date."""

    input_per_1m_usd: float = 0.0
    output_per_1m_usd: float = 0.0
    cached_input_per_1m_usd: float = 0.0
    tool_use_input_per_1m_usd: Optional[float] = None
    cache_storage_per_1m_hour_usd: float = 0.0
    image_output_per_1m_usd: float = 0.0
    per_image_usd: Dict[str, float] = Field(default_factory=dict)
    per_audio_second_usd: float = 0.0
    video_output_per_1m_usd: float = 0.0
    per_video_second_usd: Dict[str, float] = Field(default_factory=dict)
    per_track_usd: float = 0.0


class ResolvedModelRate(BaseModel):
    """Fully resolved pricing record returned to ``RunCostLedger``."""

    model_id: str
    canonical_id: str
    category: str = "llm"
    as_of: str
    tier: str = "standard"
    supports_batch: bool = False
    audio_tokens_per_second: float = 25.0
    grounding_search_per_1k_usd: float = 14.0
    rates: TierRate = Field(default_factory=TierRate)
    source: str = "snapshot"
    is_estimated: bool = False


def _strip_html(fragment: str) -> str:
    text = _HTML_TAG_RE.sub(" ", fragment)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _parse_table_rows(table_html: str) -> List[List[str]]:
    rows: List[List[str]] = []
    for row_html in _ROW_RE.findall(table_html):
        cells = [_strip_html(cell) for cell in _CELL_RE.findall(row_html)]
        if cells:
            rows.append(cells)
    return rows


def _extract_dated_dollar_pair(cell_text: str) -> Tuple[Optional[float], Optional[float]]:
    m_2026 = _DATE_THROUGH_2026_RE.search(cell_text)
    m_2027 = _DATE_STARTING_2027_RE.search(cell_text)
    if m_2026 and m_2027:
        return float(m_2026.group(1)), float(m_2027.group(1))
    return None, None


def _parse_tier_table(
    rows: List[List[str]],
    section_footnote: str,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Parse one Standard or Batch table into (dec_2026_tier, optional_jan_2027_tier)."""
    dec_tier: Dict[str, Any] = {}
    jan_tier: Dict[str, Any] = {}
    has_date_split = False

    for cells in rows:
        if len(cells) < 2:
            continue
        feature = cells[0].lower()
        paid_cell = cells[-1]
        if not paid_cell or paid_cell.lower().startswith("paid tier"):
            continue

        if "input price" in feature:
            v26, v27 = _extract_dated_dollar_pair(paid_cell)
            if v26 is not None and v27 is not None:
                has_date_split = True
                dec_tier["input_per_1m_usd"] = v26
                jan_tier["input_per_1m_usd"] = v27
            else:
                match = _DOLLAR_RE.search(paid_cell)
                if match:
                    val = float(match.group(1))
                    dec_tier["input_per_1m_usd"] = val
                    jan_tier["input_per_1m_usd"] = val

        elif "output price" in feature:
            v26, v27 = _extract_dated_dollar_pair(paid_cell)
            if v26 is not None and v27 is not None:
                has_date_split = True
                dec_tier["output_per_1m_usd"] = v26
                jan_tier["output_per_1m_usd"] = v27
            else:
                # Image models list text/thinking output first and image output second.
                img_match = re.search(r"\$([0-9]+(?:\.[0-9]+)?)\s*\(images?\)", paid_cell, re.I)
                vid_match = re.search(r"\$([0-9]+(?:\.[0-9]+)?)\s*\(video\)", paid_cell, re.I)
                first_match = _DOLLAR_RE.search(paid_cell)
                if first_match:
                    val = float(first_match.group(1))
                    dec_tier["output_per_1m_usd"] = val
                    jan_tier["output_per_1m_usd"] = val
                if img_match:
                    val = float(img_match.group(1))
                    dec_tier["image_output_per_1m_usd"] = val
                    jan_tier["image_output_per_1m_usd"] = val
                if vid_match:
                    val = float(vid_match.group(1))
                    dec_tier["video_output_per_1m_usd"] = val
                    jan_tier["video_output_per_1m_usd"] = val

            per_img: Dict[str, float] = {}
            for price_s, res_s in _PER_IMAGE_RE.findall(paid_cell):
                per_img[res_s.upper()] = float(price_s)
            if per_img:
                dec_tier["per_image_usd"] = dict(per_img)
                jan_tier["per_image_usd"] = dict(per_img)

            for price_s, period in _PER_10S_AUDIO_RE.findall(paid_cell):
                per_sec = round(float(price_s) / 10.0, 8)
                period_low = (period or "").lower()
                if "december 31, 2026" in period_low:
                    has_date_split = True
                    dec_tier["per_audio_second_usd"] = per_sec
                elif "january 1, 2027" in period_low:
                    has_date_split = True
                    jan_tier["per_audio_second_usd"] = per_sec
                else:
                    dec_tier["per_audio_second_usd"] = per_sec
                    jan_tier["per_audio_second_usd"] = per_sec

        elif "context caching" in feature:
            v26, v27 = _extract_dated_dollar_pair(paid_cell)
            if v26 is not None and v27 is not None:
                has_date_split = True
                dec_tier["cached_input_per_1m_usd"] = v26
                jan_tier["cached_input_per_1m_usd"] = v27
            else:
                match = _DOLLAR_RE.search(paid_cell)
                if match:
                    val = float(match.group(1))
                    dec_tier["cached_input_per_1m_usd"] = val
                    jan_tier["cached_input_per_1m_usd"] = val

        elif "lyria" in feature or "per song" in paid_cell.lower():
            match = _PER_SONG_RE.search(paid_cell)
            if match:
                val = float(match.group(1))
                dec_tier["per_track_usd"] = val
                jan_tier["per_track_usd"] = val

    # Parse footnote helpers (e.g. Omni 360p/720p/1080p/4K rates, Transcribe blended rate)
    if section_footnote:
        fn_low = section_footnote.lower()
        if "tokens per second of 720p video" in fn_low or "360p" in fn_low:
            vid_rates: Dict[str, float] = {}
            m_360 = re.search(r"\$([0-9.]+)/s\s+for\s+360p", section_footnote, re.I)
            m_720 = re.search(r"\$([0-9.]+)\s+per\s+second", section_footnote, re.I)
            m_1080 = re.search(r"\$([0-9.]+)/s\s+for\s+1080p", section_footnote, re.I)
            m_4k = re.search(r"\$([0-9.]+)/s\s+for\s+4K", section_footnote, re.I)
            if m_360:
                vid_rates["360p"] = float(m_360.group(1))
            if m_720:
                vid_rates["720p"] = float(m_720.group(1))
            if m_1080:
                vid_rates["1080p"] = float(m_1080.group(1))
            if m_4k:
                vid_rates["4K"] = float(m_4k.group(1))
            if vid_rates:
                dec_tier["per_video_second_usd"] = dict(vid_rates)
                jan_tier["per_video_second_usd"] = dict(vid_rates)

        if "blended" in fn_low and "per min" in fn_low:
            m_min = re.search(r"\$([0-9.]+)\s+per\s+min", section_footnote, re.I)
            if m_min and "per_audio_second_usd" not in dec_tier:
                per_sec = round(float(m_min.group(1)) / 60.0, 8)
                dec_tier["per_audio_second_usd"] = per_sec
                jan_tier["per_audio_second_usd"] = per_sec

    if has_date_split:
        return dec_tier, jan_tier
    return dec_tier, None


def _infer_category(model_id: str) -> str:
    low = model_id.lower()
    if low.startswith("lyria-"):
        return "bgm"
    if low.startswith("veo-") or "omni" in low:
        return "video"
    if "tts" in low:
        return "tts"
    if "transcribe" in low:
        return "transcribe"
    if "nano-banana" in low or "image" in low:
        return "image"
    return "llm"


def parse_google_pricing_document(document_text: str) -> Dict[str, Any]:
    """Parse ``https://ai.google.dev/gemini-api/docs/pricing`` markdown/HTML into pricing JSON."""
    parsed_models: Dict[str, Any] = {}
    grounding_rate: Optional[float] = None

    sections = re.split(r"\n(?=## )", document_text or "")
    for section in sections:
        header = section.splitlines()[0] if section else ""
        if not header.startswith("## "):
            continue

        if "pricing for tools" in header.lower():
            match = _GROUNDING_GEMINI3_PLUS_RE.search(section) or _GROUNDING_1K_RE.search(section)
            if match:
                grounding_rate = float(match.group(1))
            continue

        intro_slice = section[:600]
        model_ids = [
            mid
            for mid in _BACKTICK_MODEL_RE.findall(intro_slice)
            if mid.startswith(("gemini-", "lyria-", "veo-", "gemma-", "genie-", "deep-research"))
        ]
        if not model_ids:
            continue

        # Locate Standard and optional Batch tables inside the section.
        tables = list(_TABLE_RE.finditer(section))
        if not tables:
            continue

        standard_dec: Optional[Dict[str, Any]] = None
        standard_jan: Optional[Dict[str, Any]] = None
        batch_dec: Optional[Dict[str, Any]] = None
        batch_jan: Optional[Dict[str, Any]] = None

        for idx, match in enumerate(tables):
            before = section[max(0, match.start() - 120) : match.start()].lower()
            after_end = tables[idx + 1].start() if idx + 1 < len(tables) else len(section)
            after_text = section[match.end() : min(after_end, match.end() + 900)]
            rows = _parse_table_rows(match.group(1))
            if not rows:
                continue

            if "batch" in before:
                batch_dec, batch_jan = _parse_tier_table(rows, "")
            elif "flex" in before or "priority" in before:
                continue
            elif standard_dec is None:
                standard_dec, standard_jan = _parse_tier_table(rows, after_text)

        if not standard_dec:
            continue

        if standard_jan is not None:
            schedules: List[Dict[str, Any]] = [
                {
                    "effective_from": "2026-01-01",
                    "effective_until": "2026-12-31",
                    "standard": standard_dec,
                    **({"batch": batch_dec} if batch_dec else {}),
                },
                {
                    "effective_from": "2027-01-01",
                    "effective_until": None,
                    "standard": standard_jan,
                    **({"batch": batch_jan or batch_dec} if (batch_jan or batch_dec) else {}),
                },
            ]
        else:
            schedules = [
                {
                    "effective_from": "2026-01-01",
                    "effective_until": None,
                    "standard": standard_dec,
                    **({"batch": batch_dec} if batch_dec else {}),
                }
            ]

        for mid in dict.fromkeys(model_ids):
            parsed_models[mid] = {
                "category": _infer_category(mid),
                "supports_batch": bool(batch_dec),
                "schedules": schedules,
            }

    payload: Dict[str, Any] = {
        "models": parsed_models,
    }
    if grounding_rate is not None:
        payload["grounding_search_per_1k_usd"] = grounding_rate
    return payload


def _parse_iso_date(value: Optional[str]) -> Optional[date]:
    if not value:
        return None
    return date.fromisoformat(value[:10])


def _select_schedule(schedules: List[Dict[str, Any]], as_of: date) -> Dict[str, Any]:
    """Choose the schedule active on ``as_of``."""
    for sched in schedules:
        start = _parse_iso_date(sched.get("effective_from"))
        end = _parse_iso_date(sched.get("effective_until"))
        if (start is None or as_of >= start) and (end is None or as_of <= end):
            return sched
    return schedules[-1] if schedules else {}


class PricingRegistry:
    """Date-aware pricing catalog with live Google AI Studio refresh & 24h local cache."""

    def __init__(
        self,
        pricing_config: Optional[PricingConfig] = None,
        snapshot_path: Optional[Union[str, Path]] = None,
        cache_path: Optional[Union[str, Path]] = None,
        auto_fetch_online: Optional[bool] = None,
        http_client: Optional[Any] = None,
    ) -> None:
        self._cfg = pricing_config or PricingConfig()
        repo_root = find_repo_root()
        self.snapshot_path = resolve_project_path(
            snapshot_path if snapshot_path is not None else self._cfg.snapshot_path,
            repo_root=repo_root,
        )
        self.cache_path = resolve_project_path(
            cache_path if cache_path is not None else self._cfg.cache_path,
            repo_root=repo_root,
        )
        self.auto_fetch_online = (
            self._cfg.auto_fetch_online if auto_fetch_online is None else auto_fetch_online
        )
        self._http_client = http_client

        self._snapshot: Dict[str, Any] = {}
        self._live_models: Dict[str, Any] = {}
        self._live_grounding_rate: Optional[float] = None
        self._live_fetched_at: Optional[datetime] = None
        self._attempted_live_refresh: bool = False
        self._source: str = "snapshot"

        self._load_snapshot()
        self._load_cache()

        if self.auto_fetch_online and not self.is_cache_fresh():
            self.refresh_from_online(force=False)

    @property
    def source(self) -> str:
        return self._source

    def _load_snapshot(self) -> None:
        if not self.snapshot_path.is_file():
            raise FileNotFoundError(f"Pricing snapshot not found: {self.snapshot_path}")
        self._snapshot = json.loads(self.snapshot_path.read_text(encoding="utf-8"))
        self._source = "snapshot"

    def _load_cache(self) -> None:
        if not self.cache_path.is_file():
            return
        try:
            cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if cached.get("parser_version") != CACHE_PARSER_VERSION:
                logger.info(
                    "Ignoring outdated pricing cache %s (parser_version=%r != %r); using snapshot.",
                    self.cache_path,
                    cached.get("parser_version"),
                    CACHE_PARSER_VERSION,
                )
                return
            fetched_raw = cached.get("fetched_at")
            models = cached.get("models")
            if fetched_raw and isinstance(models, dict) and models:
                self._live_fetched_at = datetime.fromisoformat(fetched_raw)
                self._live_models = models
                if cached.get("grounding_search_per_1k_usd") is not None:
                    self._live_grounding_rate = float(cached["grounding_search_per_1k_usd"])
                self._source = "live_cache"
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("Ignoring corrupt pricing cache %s: %s", self.cache_path, exc)

    def is_cache_fresh(self, now: Optional[datetime] = None) -> bool:
        """Return True if local live pricing cache exists and is younger than ``cache_ttl_hours``."""
        if self._live_fetched_at is None or not self._live_models:
            return False
        current = now or datetime.now(timezone.utc)
        fetched = self._live_fetched_at
        if fetched.tzinfo is None:
            fetched = fetched.replace(tzinfo=timezone.utc)
        age_hours = (current - fetched).total_seconds() / 3600.0
        return age_hours < self._cfg.cache_ttl_hours

    def refresh_from_online(self, force: bool = False) -> bool:
        """Fetch live pricing from ``ai.google.dev`` and update the 24h local cache.

        Gracefully returns ``False`` on any network/parsing failure without raising.
        """
        if not force and self.is_cache_fresh():
            return True

        self._attempted_live_refresh = True
        try:
            if self._http_client is not None:
                resp = self._http_client.get(
                    self._cfg.online_url,
                    follow_redirects=True,
                    timeout=self._cfg.fetch_timeout_seconds,
                )
            else:
                resp = httpx.get(
                    self._cfg.online_url,
                    follow_redirects=True,
                    timeout=self._cfg.fetch_timeout_seconds,
                )
            if resp.status_code != 200 or not resp.text:
                logger.warning(
                    "Online pricing fetch returned status %s; keeping fallback pricing.",
                    getattr(resp, "status_code", "unknown"),
                )
                return False

            parsed = parse_google_pricing_document(resp.text)
            models = parsed.get("models", {})
            if not models:
                logger.warning("Online pricing document parsed 0 models; keeping fallback pricing.")
                return False

            now_utc = datetime.now(timezone.utc)
            self._live_models = models
            if parsed.get("grounding_search_per_1k_usd") is not None:
                self._live_grounding_rate = float(parsed["grounding_search_per_1k_usd"])
            self._live_fetched_at = now_utc
            self._source = "live_online"

            cache_payload = {
                "parser_version": CACHE_PARSER_VERSION,
                "source_url": self._cfg.online_url,
                "fetched_at": now_utc.isoformat(),
                "grounding_search_per_1k_usd": self.get_grounding_search_per_1k_usd(),
                "models": models,
            }
            try:
                atomic_write_json(self.cache_path, cache_payload)
            except OSError as exc:
                logger.warning("Could not persist pricing cache to %s: %s", self.cache_path, exc)
            return True
        except Exception as exc:  # pylint: disable=broad-except
            logger.info("Offline/failed live pricing refresh (%s); using %s.", exc, self._source)
            return False

    def _normalize_id(self, model_id: str) -> str:
        norm = (model_id or "").strip().lower()
        if norm.startswith("models/"):
            norm = norm[len("models/") :]
        aliases = self._snapshot.get("aliases", {})
        return aliases.get(norm, norm)

    def _lookup_entry(self, canonical_id: str) -> Tuple[Optional[Dict[str, Any]], str]:
        if canonical_id in self._live_models:
            return self._live_models[canonical_id], self._source
        snap_models = self._snapshot.get("models", {})
        if canonical_id in snap_models:
            return snap_models[canonical_id], "snapshot"
        return None, "fallback_estimated"

    def get_grounding_search_per_1k_usd(self) -> float:
        if self._live_grounding_rate is not None:
            return self._live_grounding_rate
        return float(self._snapshot.get("grounding_search_per_1k_usd", 14.0))

    def get_grounding_free_monthly_queries(self) -> int:
        return int(self._snapshot.get("grounding_free_monthly_queries", 5000))

    def get_sam3_gpu_per_second_usd(self) -> float:
        infra = self._snapshot.get("infrastructure", {})
        sam3 = infra.get("cloud_run_sam3_l4", {})
        return float(sam3.get("per_second_usd", 0.00034))

    def resolve_rate(
        self,
        model_id: str,
        as_of: Optional[date] = None,
        batch: bool = False,
    ) -> ResolvedModelRate:
        """Resolve effective rate for ``model_id`` on ``as_of`` date (Standard or Batch)."""
        effective_date = as_of or date.today()
        canonical_id = self._normalize_id(model_id)
        entry, entry_source = self._lookup_entry(canonical_id)

        # Auto-refresh once when an unknown model ID is encountered.
        if entry is None and self.auto_fetch_online and not self._attempted_live_refresh:
            if self.refresh_from_online(force=True):
                entry, entry_source = self._lookup_entry(canonical_id)

        if entry is None:
            logger.warning(
                "Unknown model '%s' in pricing registry; using conservative estimated fallback.",
                model_id,
            )
            return ResolvedModelRate(
                model_id=model_id,
                canonical_id=canonical_id,
                category=_infer_category(canonical_id),
                as_of=effective_date.isoformat(),
                tier="standard",
                supports_batch=False,
                grounding_search_per_1k_usd=self.get_grounding_search_per_1k_usd(),
                rates=TierRate(
                    input_per_1m_usd=1.5,
                    output_per_1m_usd=7.5,
                    cached_input_per_1m_usd=0.15,
                ),
                source="fallback_estimated",
                is_estimated=True,
            )

        schedules = entry.get("schedules", [])
        schedule = _select_schedule(schedules, effective_date)
        supports_batch = bool(entry.get("supports_batch", "batch" in schedule))

        tier_name = "batch" if (batch and supports_batch and "batch" in schedule) else "standard"
        raw_tier = schedule.get(tier_name) or schedule.get("standard") or {}

        return ResolvedModelRate(
            model_id=model_id,
            canonical_id=canonical_id,
            category=entry.get("category", _infer_category(canonical_id)),
            as_of=effective_date.isoformat(),
            tier=tier_name,
            supports_batch=supports_batch,
            audio_tokens_per_second=float(entry.get("audio_tokens_per_second", 25.0)),
            grounding_search_per_1k_usd=self.get_grounding_search_per_1k_usd(),
            rates=TierRate.model_validate(raw_tier),
            source=entry_source,
            is_estimated=False,
        )

    def calculate_llm_cost(
        self,
        model_id: str,
        prompt_tokens: int = 0,
        output_tokens: int = 0,
        thoughts_tokens: int = 0,
        cached_tokens: int = 0,
        tool_use_prompt_tokens: int = 0,
        grounding_queries: int = 0,
        batch: bool = False,
        as_of: Optional[date] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """Compute itemized LLM USD cost including thoughts, cache reads, tool prompts, and grounding."""
        resolved = self.resolve_rate(model_id, as_of=as_of, batch=batch)
        rates = resolved.rates

        billable_cached = (
            min(max(0, cached_tokens), max(0, prompt_tokens))
            if prompt_tokens > 0
            else max(0, cached_tokens)
        )
        uncached_prompt = max(0, prompt_tokens - billable_cached)
        tool_rate = (
            rates.tool_use_input_per_1m_usd
            if rates.tool_use_input_per_1m_usd is not None
            else rates.input_per_1m_usd
        )

        input_usd = (uncached_prompt / 1_000_000.0) * rates.input_per_1m_usd
        cached_usd = (billable_cached / 1_000_000.0) * rates.cached_input_per_1m_usd
        tool_use_usd = (max(0, tool_use_prompt_tokens) / 1_000_000.0) * tool_rate
        output_usd = (max(0, output_tokens) / 1_000_000.0) * rates.output_per_1m_usd
        thoughts_usd = (max(0, thoughts_tokens) / 1_000_000.0) * rates.output_per_1m_usd
        grounding_usd = (max(0, grounding_queries) / 1000.0) * resolved.grounding_search_per_1k_usd

        breakdown = {
            "input": round(input_usd, 8),
            "cached_input": round(cached_usd, 8),
            "tool_use_input": round(tool_use_usd, 8),
            "output": round(output_usd, 8),
            "thoughts": round(thoughts_usd, 8),
            "grounding": round(grounding_usd, 8),
        }
        total = input_usd + cached_usd + tool_use_usd + output_usd + thoughts_usd + grounding_usd
        return total, breakdown

    def calculate_image_cost(
        self,
        model_id: str,
        count: int = 1,
        resolution: str = "2K",
        prompt_tokens: int = 0,
        output_text_tokens: int = 0,
        thoughts_tokens: int = 0,
        grounding_queries: int = 0,
        batch: bool = False,
        as_of: Optional[date] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """Compute USD cost for image generation (per-image resolution tier + optional tokens/grounding)."""
        resolved = self.resolve_rate(model_id, as_of=as_of, batch=batch)
        rates = resolved.rates
        res_key = (resolution or "2K").upper()
        unit_price = rates.per_image_usd.get(res_key)
        if unit_price is None and rates.per_image_usd:
            unit_price = rates.per_image_usd.get("2K") or next(iter(rates.per_image_usd.values()))
        unit_price = unit_price or 0.0504

        image_usd = max(0, count) * unit_price
        input_usd = (max(0, prompt_tokens) / 1_000_000.0) * rates.input_per_1m_usd
        output_usd = (max(0, output_text_tokens) / 1_000_000.0) * rates.output_per_1m_usd
        thoughts_usd = (max(0, thoughts_tokens) / 1_000_000.0) * rates.output_per_1m_usd
        grounding_usd = (max(0, grounding_queries) / 1000.0) * resolved.grounding_search_per_1k_usd

        breakdown = {
            "image": round(image_usd, 8),
            "input": round(input_usd, 8),
            "output": round(output_usd, 8),
            "thoughts": round(thoughts_usd, 8),
            "grounding": round(grounding_usd, 8),
        }
        return image_usd + input_usd + output_usd + thoughts_usd + grounding_usd, breakdown

    def calculate_tts_cost(
        self,
        model_id: str,
        audio_seconds: float = 0.0,
        input_text_tokens: int = 0,
        output_audio_tokens: int = 0,
        batch: bool = False,
        as_of: Optional[date] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """Compute date-aware USD cost for TTS audio synthesis."""
        resolved = self.resolve_rate(model_id, as_of=as_of, batch=batch)
        rates = resolved.rates

        input_usd = (max(0, input_text_tokens) / 1_000_000.0) * rates.input_per_1m_usd
        if output_audio_tokens > 0 and rates.output_per_1m_usd > 0:
            audio_usd = (output_audio_tokens / 1_000_000.0) * rates.output_per_1m_usd
        elif rates.per_audio_second_usd > 0:
            audio_usd = max(0.0, audio_seconds) * rates.per_audio_second_usd
        else:
            est_tokens = max(0.0, audio_seconds) * resolved.audio_tokens_per_second
            audio_usd = (est_tokens / 1_000_000.0) * rates.output_per_1m_usd

        breakdown = {"input": round(input_usd, 8), "audio": round(audio_usd, 8)}
        return input_usd + audio_usd, breakdown

    def calculate_transcribe_cost(
        self,
        model_id: str,
        audio_seconds: float = 0.0,
        input_audio_tokens: int = 0,
        output_text_tokens: int = 0,
        as_of: Optional[date] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """Compute USD cost for ``gemini-transcribe-1`` transcription."""
        resolved = self.resolve_rate(model_id, as_of=as_of, batch=False)
        rates = resolved.rates

        if input_audio_tokens > 0 or output_text_tokens > 0:
            input_usd = (max(0, input_audio_tokens) / 1_000_000.0) * rates.input_per_1m_usd
            output_usd = (max(0, output_text_tokens) / 1_000_000.0) * rates.output_per_1m_usd
            breakdown = {"input": round(input_usd, 8), "output": round(output_usd, 8)}
            return input_usd + output_usd, breakdown

        audio_usd = max(0.0, audio_seconds) * rates.per_audio_second_usd
        return audio_usd, {"transcribe": round(audio_usd, 8)}

    def calculate_video_cost(
        self,
        model_id: str,
        duration_seconds: float = 0.0,
        resolution: str = "360p",
        input_tokens: int = 0,
        output_video_tokens: int = 0,
        output_text_tokens: int = 0,
        thoughts_tokens: int = 0,
        as_of: Optional[date] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """Compute USD cost for video generation (Omni 1.2 Flash 360p/720p or Veo)."""
        resolved = self.resolve_rate(model_id, as_of=as_of, batch=False)
        rates = resolved.rates

        input_usd = (max(0, input_tokens) / 1_000_000.0) * rates.input_per_1m_usd
        text_out_usd = (max(0, output_text_tokens) / 1_000_000.0) * rates.output_per_1m_usd
        thoughts_usd = (max(0, thoughts_tokens) / 1_000_000.0) * rates.output_per_1m_usd

        if output_video_tokens > 0 and rates.video_output_per_1m_usd > 0:
            video_usd = (output_video_tokens / 1_000_000.0) * rates.video_output_per_1m_usd
        else:
            res_lookup = {k.lower(): v for k, v in rates.per_video_second_usd.items()}
            unit_sec = res_lookup.get((resolution or "360p").lower())
            if unit_sec is None and res_lookup:
                unit_sec = res_lookup.get("360p") or next(iter(res_lookup.values()))
            video_usd = max(0.0, duration_seconds) * (unit_sec or 0.0)

        breakdown = {
            "input": round(input_usd, 8),
            "output": round(text_out_usd, 8),
            "thoughts": round(thoughts_usd, 8),
            "video": round(video_usd, 8),
        }
        return input_usd + text_out_usd + thoughts_usd + video_usd, breakdown

    def calculate_bgm_cost(
        self,
        model_id: str,
        tracks: int = 1,
        as_of: Optional[date] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """Compute USD cost for Lyria BGM track generation."""
        resolved = self.resolve_rate(model_id, as_of=as_of, batch=False)
        bgm_usd = max(0, tracks) * resolved.rates.per_track_usd
        return bgm_usd, {"bgm": round(bgm_usd, 8)}

    def calculate_sam3_gpu_cost(self, gpu_seconds: float) -> Tuple[float, Dict[str, float]]:
        """Compute USD cost for Cloud Run SAM 3 L4 GPU compute seconds."""
        gpu_usd = max(0.0, gpu_seconds) * self.get_sam3_gpu_per_second_usd()
        return gpu_usd, {"sam3_gpu": round(gpu_usd, 8)}


_DEFAULT_PRICING_REGISTRY: Optional[PricingRegistry] = None


def get_pricing_registry(
    pricing_config: Optional[PricingConfig] = None,
    reload: bool = False,
) -> PricingRegistry:
    """Return a shared ``PricingRegistry`` instance."""
    global _DEFAULT_PRICING_REGISTRY  # pylint: disable=global-statement
    if _DEFAULT_PRICING_REGISTRY is None or reload or pricing_config is not None:
        reg = PricingRegistry(pricing_config=pricing_config)
        if pricing_config is None:
            _DEFAULT_PRICING_REGISTRY = reg
        return reg
    return _DEFAULT_PRICING_REGISTRY
