"""
Free Multi-Engine Reference Image Search & Contact-Sheet Builder.

Implements a zero-API-key, human-like reference image discovery cascade with
per-engine isolation:
1. ``ddgs`` ``bing`` images (with jittered retry)
2. ``ddgs`` ``duckduckgo`` images (with jittered retry, isolated fallback)
3. Openverse REST API (free, no key)
4. Grounded HTML ``og:image`` / ``twitter:image`` extractor
5. Wikipedia / Wikimedia Commons (strictly last resort)

Policy:
- Watermarked stock domains (Getty, Shutterstock, Alamy, iStock, etc.) are
  INTENTIONALLY ALLOWED because candidates are used as visual likeness references
  for Nano Banana illustration generation, not displayed verbatim as final frames.
- Only broken/corrupt payloads, non-image responses, and tiny icons (<200px)
  are filtered out.
"""
from __future__ import annotations

import io
import logging
import os
import random
import re
import threading
import time
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps
from requests.adapters import HTTPAdapter

logger = logging.getLogger(__name__)

MIN_VALID_IMAGE_DIM = 200
MIN_THUMB_FALLBACK_DIM = 64
MIN_IMAGE_BYTES = 128
MAX_HTML_BYTES = 512 * 1024  # 512 KB cap for og:image HTML extraction
OPENVERSE_API_URL = "https://api.openverse.org/v1/images/"
WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"

BROWSER_HEADERS: Dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

API_HEADERS: Dict[str, str] = {
    "User-Agent": "StoryboardAI/2.0 (storyboard-reference-search)",
    "Accept": "application/json",
}

_SESSION_LOCK = threading.Lock()
_SHARED_SESSION: Optional[requests.Session] = None


@dataclass
class ReferenceCandidate:
    """A single candidate reference image discovered by a free search engine."""

    image_url: str
    thumbnail_url: str = ""
    title: str = ""
    source_url: str = ""
    width: int = 0
    height: int = 0
    engine: str = "unknown"


@dataclass
class FetchedThumbnail:
    """A validated thumbnail downloaded concurrently for contact-sheet review."""

    index: int  # 1-indexed matching #1..#N on contact sheet
    candidate: ReferenceCandidate
    image: Image.Image
    thumb_width: int
    thumb_height: int
    raw_bytes: bytes


@dataclass
class ContactSheetBundle:
    """Stitched numbered contact sheet ready for a single Vision selector call."""

    sheet_bytes: bytes
    sheet_mime_type: str
    sheet_width: int
    sheet_height: int
    items: List[FetchedThumbnail] = field(default_factory=list)
    saved_path: Optional[str] = None


@dataclass
class DownloadedReference:
    """A validated full-resolution reference image downloaded to disk."""

    image_path: str
    candidate: ReferenceCandidate
    width: int
    height: int
    used_fallback: bool = False
    used_thumbnail_rescue: bool = False


class _MetaImageParser(HTMLParser):
    """Lightweight HTML parser extracting og:image, twitter:image, and title."""

    def __init__(self) -> None:
        super().__init__()
        self.og_images: List[str] = []
        self.title_chunks: List[str] = []
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag_lower = tag.lower()
        if tag_lower == "title":
            self._in_title = True
            return
        if tag_lower != "meta":
            return
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        prop = attr_map.get("property", "").lower()
        name = attr_map.get("name", "").lower()
        content = attr_map.get("content", "").strip()
        if content and (
            prop in ("og:image", "og:image:secure_url", "og:image:url")
            or name in ("twitter:image", "twitter:image:src")
        ):
            self.og_images.append(content)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_chunks.append(data)

    @property
    def page_title(self) -> str:
        return " ".join("".join(self.title_chunks).split()).strip()


def get_pooled_session() -> requests.Session:
    """Returns a thread-safe module-level pooled requests.Session."""
    global _SHARED_SESSION  # pylint: disable=global-statement
    with _SESSION_LOCK:
        if _SHARED_SESSION is None:
            session = requests.Session()
            adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12)
            session.mount("http://", adapter)
            session.mount("https://", adapter)
            session.headers.update(BROWSER_HEADERS)
            _SHARED_SESSION = session
        return _SHARED_SESSION


def _safe_int(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _normalize_url(url: str) -> str:
    cleaned = (url or "").strip()
    if not cleaned.startswith(("http://", "https://")):
        return ""
    return cleaned


def _slugify_query(query: str, max_len: int = 36) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (query or "").strip()).strip("_")
    return (cleaned or "ref")[:max_len]


def _is_known_tiny_icon(width: int, height: int, min_dim: int = MIN_VALID_IMAGE_DIM) -> bool:
    """Returns True when reported dimensions prove the image is a tiny icon."""
    if width > 0 and height > 0:
        return width < min_dim or height < min_dim
    return False


def _filter_and_dedupe_candidates(
    candidates: Iterable[ReferenceCandidate],
    exclude_urls: Optional[Set[str]] = None,
    max_candidates: int = 8,
) -> List[ReferenceCandidate]:
    """Deduplicates candidates and filters ONLY invalid URLs and tiny <200px icons.

    Watermarked stock domains are explicitly preserved.
    """
    seen: Set[str] = set(exclude_urls or ())
    accepted: List[ReferenceCandidate] = []

    for cand in candidates:
        img_url = _normalize_url(cand.image_url)
        if not img_url:
            continue
        if img_url in seen:
            continue
        if _is_known_tiny_icon(cand.width, cand.height):
            continue

        seen.add(img_url)
        cand.image_url = img_url
        cand.thumbnail_url = _normalize_url(cand.thumbnail_url) or img_url
        accepted.append(cand)
        if len(accepted) >= max_candidates:
            break

    return accepted


# ---------------------------------------------------------------------------
# Tiers 1 & 2: ddgs bing_images -> duckduckgo_images (per-engine isolation)
# ---------------------------------------------------------------------------

def _search_ddgs_backend(
    query: str,
    backend: str,
    max_results: int = 8,
    max_retries: int = 2,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> List[ReferenceCandidate]:
    """Queries a single ddgs image backend with jittered backoff retries."""
    try:
        from ddgs import DDGS  # pylint: disable=import-outside-toplevel
    except ImportError:
        logger.warning("ddgs package unavailable; skipping %s image search.", backend)
        return []

    raw_rows: List[Dict[str, Any]] = []
    for attempt in range(max_retries):
        try:
            with DDGS() as ddgs_client:
                raw_rows = list(
                    ddgs_client.images(
                        query,
                        max_results=max_results,
                        backend=backend,
                    )
                )
            if raw_rows:
                break
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.debug(
                "ddgs backend=%s attempt=%d failed for '%s': %s",
                backend,
                attempt + 1,
                query,
                exc,
            )
        if attempt + 1 < max_retries:
            delay = (0.35 * (2 ** attempt)) + random.uniform(0.05, 0.25)
            sleep_fn(delay)

    candidates: List[ReferenceCandidate] = []
    for row in raw_rows:
        img_url = _normalize_url(str(row.get("image") or ""))
        if not img_url:
            continue
        candidates.append(
            ReferenceCandidate(
                image_url=img_url,
                thumbnail_url=_normalize_url(str(row.get("thumbnail") or "")) or img_url,
                title=str(row.get("title") or "").strip(),
                source_url=_normalize_url(str(row.get("url") or "")),
                width=_safe_int(row.get("width")),
                height=_safe_int(row.get("height")),
                engine=f"ddgs_{backend}",
            )
        )
    return candidates


def search_bing_images(
    query: str,
    max_results: int = 8,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> List[ReferenceCandidate]:
    """Queries Bing Images via ddgs with jittered retry."""
    return _search_ddgs_backend(
        query,
        backend="bing",
        max_results=max_results,
        sleep_fn=sleep_fn,
    )


def search_duckduckgo_images(
    query: str,
    max_results: int = 8,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> List[ReferenceCandidate]:
    """Queries DuckDuckGo Images via ddgs with jittered retry."""
    return _search_ddgs_backend(
        query,
        backend="duckduckgo",
        max_results=max_results,
        sleep_fn=sleep_fn,
    )


def search_ddgs_images(
    query: str,
    max_results: int = 8,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> List[ReferenceCandidate]:
    """Queries Bing Images first, then DuckDuckGo Images as isolated fallback."""
    bing_results = search_bing_images(query, max_results=max_results, sleep_fn=sleep_fn)
    ddg_results = search_duckduckgo_images(query, max_results=max_results, sleep_fn=sleep_fn)
    return bing_results + ddg_results


# ---------------------------------------------------------------------------
# Tier 2: Openverse REST API (free, no key)
# ---------------------------------------------------------------------------

def search_openverse_images(
    query: str,
    max_results: int = 8,
    session: Optional[requests.Session] = None,
    timeout: float = 8.0,
) -> List[ReferenceCandidate]:
    """Queries the free Openverse REST API (no API key required)."""
    sess = session or get_pooled_session()
    try:
        resp = sess.get(
            OPENVERSE_API_URL,
            params={"q": query, "page_size": max(1, min(20, max_results))},
            headers=API_HEADERS,
            timeout=timeout,
        )
        if resp.status_code != 200:
            logger.debug("Openverse returned HTTP %s for '%s'", resp.status_code, query)
            return []
        payload = resp.json()
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.debug("Openverse query failed for '%s': %s", query, exc)
        return []

    candidates: List[ReferenceCandidate] = []
    for item in payload.get("results") or []:
        img_url = _normalize_url(str(item.get("url") or ""))
        if not img_url:
            continue
        thumb_url = _normalize_url(str(item.get("thumbnail") or "")) or img_url
        candidates.append(
            ReferenceCandidate(
                image_url=img_url,
                thumbnail_url=thumb_url,
                title=str(item.get("title") or "").strip(),
                source_url=_normalize_url(str(item.get("foreign_landing_url") or "")),
                width=_safe_int(item.get("width")),
                height=_safe_int(item.get("height")),
                engine="openverse",
            )
        )
    return candidates


# ---------------------------------------------------------------------------
# Tier 3: Grounded og:image Extractor
# ---------------------------------------------------------------------------

def extract_og_images(
    page_urls: Iterable[str],
    session: Optional[requests.Session] = None,
    max_results: int = 6,
    timeout: float = 6.0,
) -> List[ReferenceCandidate]:
    """Extracts og:image / twitter:image metadata from grounded web page URLs."""
    sess = session or get_pooled_session()
    candidates: List[ReferenceCandidate] = []

    for raw_url in page_urls:
        if len(candidates) >= max_results:
            break
        page_url = _normalize_url(raw_url)
        if not page_url:
            continue
        try:
            resp = sess.get(
                page_url,
                headers={"User-Agent": BROWSER_HEADERS["User-Agent"], "Accept": "text/html,*/*"},
                timeout=timeout,
            )
            if resp.status_code != 200:
                continue
            html_bytes = resp.content[:MAX_HTML_BYTES]
            html_text = html_bytes.decode(resp.encoding or "utf-8", errors="ignore")
            parser = _MetaImageParser()
            parser.feed(html_text)
            for meta_img in parser.og_images:
                resolved = _normalize_url(urllib.parse.urljoin(page_url, meta_img))
                if not resolved:
                    continue
                candidates.append(
                    ReferenceCandidate(
                        image_url=resolved,
                        thumbnail_url=resolved,
                        title=parser.page_title or page_url,
                        source_url=page_url,
                        engine="og_image",
                    )
                )
                if len(candidates) >= max_results:
                    break
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.debug("og:image fetch failed for %s: %s", page_url, exc)

    return candidates


def search_grounded_og_images(
    query: str,
    grounding_urls: Optional[Iterable[str]] = None,
    max_results: int = 6,
    session: Optional[requests.Session] = None,
) -> List[ReferenceCandidate]:
    """Finds og:image candidates from explicit grounding URLs or ddgs text hits."""
    urls: List[str] = [u for u in (grounding_urls or []) if _normalize_url(u)]

    if not urls:
        try:
            from ddgs import DDGS  # pylint: disable=import-outside-toplevel

            with DDGS() as ddgs_client:
                text_hits = list(ddgs_client.text(query, max_results=5))
            for hit in text_hits:
                href = _normalize_url(str(hit.get("href") or hit.get("link") or ""))
                if href:
                    urls.append(href)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.debug("ddgs text discovery for og:image failed for '%s': %s", query, exc)

    if not urls:
        return []
    return extract_og_images(urls, session=session, max_results=max_results)


# ---------------------------------------------------------------------------
# Tier 4: Wikimedia Commons / Wikipedia (STRICTLY LAST RESORT)
# ---------------------------------------------------------------------------

def search_wikimedia_commons(
    query: str,
    max_results: int = 6,
    session: Optional[requests.Session] = None,
    timeout: float = 8.0,
) -> List[ReferenceCandidate]:
    """Queries Wikipedia pageimages and Wikimedia Commons strictly as last resort."""
    sess = session or get_pooled_session()
    candidates: List[ReferenceCandidate] = []

    # 1. Wikipedia lead thumbnail
    try:
        resp = sess.get(
            WIKIPEDIA_API_URL,
            params={
                "action": "query",
                "titles": query,
                "prop": "pageimages",
                "format": "json",
                "pithumbsize": 1200,
            },
            headers=API_HEADERS,
            timeout=timeout,
        )
        if resp.status_code == 200:
            pages = (resp.json().get("query") or {}).get("pages") or {}
            for page_info in pages.values():
                thumb = page_info.get("thumbnail") or {}
                src = _normalize_url(str(thumb.get("source") or ""))
                if src:
                    candidates.append(
                        ReferenceCandidate(
                            image_url=src,
                            thumbnail_url=src,
                            title=str(page_info.get("title") or query),
                            width=_safe_int(thumb.get("width")),
                            height=_safe_int(thumb.get("height")),
                            engine="wikimedia",
                        )
                    )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.debug("Wikipedia pageimage lookup failed for '%s': %s", query, exc)

    # 2. Wikimedia Commons generator search
    try:
        resp = sess.get(
            COMMONS_API_URL,
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": query,
                "gsrlimit": max(1, min(10, max_results)),
                "prop": "imageinfo",
                "iiprop": "url|mime|size",
                "format": "json",
            },
            headers=API_HEADERS,
            timeout=timeout,
        )
        if resp.status_code == 200:
            pages = (resp.json().get("query") or {}).get("pages") or {}
            for page_info in pages.values():
                infos = page_info.get("imageinfo") or []
                if not infos:
                    continue
                info = infos[0]
                img_url = _normalize_url(str(info.get("url") or ""))
                mime = str(info.get("mime") or "").lower()
                if not img_url or not (
                    mime in ("image/jpeg", "image/png", "image/webp")
                    or img_url.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
                ):
                    continue
                candidates.append(
                    ReferenceCandidate(
                        image_url=img_url,
                        thumbnail_url=img_url,
                        title=str(page_info.get("title") or query),
                        width=_safe_int(info.get("width")),
                        height=_safe_int(info.get("height")),
                        engine="wikimedia",
                    )
                )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.debug("Wikimedia Commons search failed for '%s': %s", query, exc)

    return candidates[:max_results]


# ---------------------------------------------------------------------------
# Unified Cascade Orchestrator
# ---------------------------------------------------------------------------

def search_reference_candidates(
    query: str,
    max_candidates: int = 8,
    exclude_urls: Optional[Set[str]] = None,
    grounding_urls: Optional[Iterable[str]] = None,
    min_before_fallback: int = 4,
    session: Optional[requests.Session] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> List[ReferenceCandidate]:
    """Runs the free reference search cascade without stripping stock watermarks.

    Per-engine isolated cascade order (calibrated from Phase-0 findings):
    1. ``ddgs`` ``bing`` images
    2. ``ddgs`` ``duckduckgo`` images (if Tier 1 yielded fewer than ``min_before_fallback``)
    3. Openverse REST API (if still fewer than ``min_before_fallback``)
    4. Grounded ``og:image`` extractor (if still fewer than ``min_before_fallback``)
    5. Wikimedia Commons (STRICTLY last resort — only if Tiers 1-4 found < 2)
    """
    clean_q = (query or "").strip()
    if not clean_q:
        return []

    target_cap = max(1, int(max_candidates))
    seen_exclude: Set[str] = set(exclude_urls or ())
    collected: List[ReferenceCandidate] = []

    def _extend(new_items: List[ReferenceCandidate]) -> None:
        fresh = _filter_and_dedupe_candidates(
            new_items,
            exclude_urls=seen_exclude,
            max_candidates=target_cap - len(collected),
        )
        for item in fresh:
            seen_exclude.add(item.image_url)
            collected.append(item)

    # Tier 1: ddgs bing_images (most reliable live on Windows & global subjects)
    _extend(search_bing_images(clean_q, max_results=target_cap, sleep_fn=sleep_fn))

    # Tier 2: ddgs duckduckgo_images (isolated so malformed-header errors never block Bing/Openverse)
    if len(collected) < min_before_fallback:
        _extend(search_duckduckgo_images(clean_q, max_results=target_cap, sleep_fn=sleep_fn))

    # Tier 3: Openverse REST API
    if len(collected) < min_before_fallback:
        _extend(
            search_openverse_images(
                clean_q,
                max_results=target_cap,
                session=session,
            )
        )

    # Tier 4: Grounded og:image extractor
    if len(collected) < min_before_fallback:
        _extend(
            search_grounded_og_images(
                clean_q,
                grounding_urls=grounding_urls,
                max_results=target_cap,
                session=session,
            )
        )

    # Tier 5: Wikimedia Commons STRICTLY last resort
    if len(collected) < 2:
        _extend(
            search_wikimedia_commons(
                clean_q,
                max_results=target_cap,
                session=session,
            )
        )

    return collected[:target_cap]


# ---------------------------------------------------------------------------
# Concurrent Thumbnail Fetching & Numbered Contact Sheet Stitching
# ---------------------------------------------------------------------------

def _decode_valid_image(
    raw_bytes: bytes,
    min_w: int,
    min_h: int,
    require_max_side: int = 0,
) -> Optional[Image.Image]:
    """Decodes image bytes via PIL and rejects corrupt payloads or tiny icons."""
    if not raw_bytes or len(raw_bytes) < MIN_IMAGE_BYTES:
        return None
    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            opened.load()
            width, height = opened.size
            if width < min_w or height < min_h:
                return None
            if require_max_side > 0 and max(width, height) < require_max_side:
                return None
            if opened.mode in ("RGBA", "LA", "P"):
                rgba = opened.convert("RGBA")
                canvas = Image.new("RGB", rgba.size, (255, 255, 255))
                canvas.paste(rgba, mask=rgba.split()[-1])
                return canvas
            return opened.convert("RGB")
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def _fetch_single_thumbnail(
    candidate: ReferenceCandidate,
    session: requests.Session,
    timeout: float,
) -> Optional[Tuple[ReferenceCandidate, Image.Image, bytes]]:
    """Downloads a candidate thumbnail (falling back to image_url if needed)."""
    urls_to_try = [candidate.thumbnail_url]
    if candidate.image_url and candidate.image_url != candidate.thumbnail_url:
        urls_to_try.append(candidate.image_url)

    known_large = (
        candidate.width >= MIN_VALID_IMAGE_DIM and candidate.height >= MIN_VALID_IMAGE_DIM
    )
    min_side = MIN_THUMB_FALLBACK_DIM if known_large else 100
    min_max_side = 0 if known_large else MIN_VALID_IMAGE_DIM

    for url in urls_to_try:
        if not url:
            continue
        try:
            resp = session.get(url, headers=BROWSER_HEADERS, timeout=timeout)
            if resp.status_code != 200:
                continue
            img = _decode_valid_image(
                resp.content,
                min_w=min_side,
                min_h=min_side,
                require_max_side=min_max_side,
            )
            if img is not None:
                return candidate, img, resp.content
        except Exception:  # pylint: disable=broad-exception-caught
            continue
    return None


def fetch_thumbnails_concurrently(
    candidates: List[ReferenceCandidate],
    max_thumbnails: int = 8,
    max_workers: int = 6,
    session: Optional[requests.Session] = None,
    timeout: float = 8.0,
) -> List[FetchedThumbnail]:
    """Downloads top 6-8 candidate thumbnails concurrently preserving rank order."""
    if not candidates:
        return []

    sess = session or get_pooled_session()
    probe_list = candidates[: max(max_thumbnails, 8)]
    worker_count = max(1, min(max_workers, len(probe_list)))
    indexed_results: Dict[int, Tuple[ReferenceCandidate, Image.Image, bytes]] = {}

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_map = {
            executor.submit(_fetch_single_thumbnail, cand, sess, timeout): pos
            for pos, cand in enumerate(probe_list)
        }
        for future in as_completed(future_map):
            pos = future_map[future]
            try:
                outcome = future.result()
            except Exception:  # pylint: disable=broad-exception-caught
                outcome = None
            if outcome is not None:
                indexed_results[pos] = outcome

    fetched: List[FetchedThumbnail] = []
    for pos in sorted(indexed_results):
        cand, pil_img, raw_bytes = indexed_results[pos]
        fetched.append(
            FetchedThumbnail(
                index=len(fetched) + 1,
                candidate=cand,
                image=pil_img,
                thumb_width=pil_img.size[0],
                thumb_height=pil_img.size[1],
                raw_bytes=raw_bytes,
            )
        )
        if len(fetched) >= max_thumbnails:
            break

    return fetched


def build_contact_sheet(
    thumbnails: List[FetchedThumbnail],
    output_path: Optional[str] = None,
    cols: Optional[int] = None,
    cell_width: int = 320,
    cell_height: int = 270,
    image_format: Optional[str] = None,
) -> ContactSheetBundle:
    """Stitches thumbnails into a clean numbered Contact Sheet (#1..#N).

    Each tile displays a clear high-contrast ``#N`` badge in the top bar, an
    aspect-ratio-preserved thumbnail, and reported dimensions + engine + title
    in the footer bar so Vision or AGY ``read_file`` can compare candidates accurately.
    Encodes PNG automatically when ``output_path`` ends with ``.png`` or
    ``image_format="PNG"``; defaults to JPEG otherwise.
    """
    if not thumbnails:
        raise ValueError("Cannot build a contact sheet from an empty thumbnail list.")

    count = len(thumbnails)
    num_cols = cols if cols is not None else (3 if count <= 6 else 4)
    num_cols = max(1, min(num_cols, count))
    num_rows = (count + num_cols - 1) // num_cols

    margin = 14
    header_h = 28
    footer_h = 38
    img_box_h = cell_height - header_h - footer_h

    sheet_w = margin + num_cols * (cell_width + margin)
    sheet_h = margin + num_rows * (cell_height + margin)
    canvas = Image.new("RGB", (sheet_w, sheet_h), (248, 249, 250))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for idx, item in enumerate(thumbnails):
        row = idx // num_cols
        col = idx % num_cols
        left = margin + col * (cell_width + margin)
        top = margin + row * (cell_height + margin)
        right = left + cell_width
        bottom = top + cell_height

        # Card background & border
        draw.rectangle([left, top, right, bottom], fill=(255, 255, 255), outline=(180, 185, 190), width=2)

        # Header bar with high-contrast #N badge + dimensions + engine
        draw.rectangle([left, top, right, top + header_h], fill=(28, 37, 54))
        dims_w = item.candidate.width or item.thumb_width
        dims_h = item.candidate.height or item.thumb_height
        header_label = f"#{item.index}  |  {dims_w}x{dims_h}  [{item.candidate.engine}]"
        draw.text((left + 8, top + 7), header_label, fill=(255, 255, 255), font=font)

        # Aspect-ratio preserved thumbnail centered in image box
        fitted = ImageOps.contain(item.image, (cell_width - 12, img_box_h - 8))
        paste_x = left + (cell_width - fitted.size[0]) // 2
        paste_y = top + header_h + (img_box_h - fitted.size[1]) // 2
        canvas.paste(fitted, (paste_x, paste_y))

        # Footer bar with concise title
        footer_y = top + header_h + img_box_h
        draw.line([(left, footer_y), (right, footer_y)], fill=(220, 224, 228), width=1)
        title_clean = " ".join((item.candidate.title or "Untitled").split())[:46]
        draw.text((left + 8, footer_y + 10), title_clean, fill=(40, 45, 55), font=font)

    use_png = (
        (image_format or "").strip().upper() == "PNG"
        or bool(output_path and output_path.lower().endswith(".png"))
    )
    buf = io.BytesIO()
    if use_png:
        canvas.save(buf, format="PNG", optimize=True)
        mime_type = "image/png"
    else:
        canvas.save(buf, format="JPEG", quality=88, optimize=True)
        mime_type = "image/jpeg"
    sheet_bytes = buf.getvalue()

    saved: Optional[str] = None
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "wb") as handle:
            handle.write(sheet_bytes)
        saved = os.path.abspath(output_path)

    return ContactSheetBundle(
        sheet_bytes=sheet_bytes,
        sheet_mime_type=mime_type,
        sheet_width=sheet_w,
        sheet_height=sheet_h,
        items=list(thumbnails),
        saved_path=saved,
    )


def _record_contact_sheet_free_search(query: str) -> None:
    """Records a $0.00 free search event in active RunCostLedger if present."""
    try:
        from core.cost_engine import get_current_ledger

        ledger = get_current_ledger()
        if ledger is not None:
            ledger.record_free_search(
                count=1,
                provider="free_ref_cascade",
                agent_name="reference_contact_sheet",
                metadata={"query": query},
            )
    except Exception:  # pylint: disable=broad-exception-caught
        pass


def build_reference_contact_sheet(
    query: str,
    output_dir: str,
    max_candidates: int = 8,
    config: Any = None,
    exclude_urls: Optional[Set[str]] = None,
    grounding_urls: Optional[Iterable[str]] = None,
    session: Optional[requests.Session] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    """Builds a numbered 3x3 PNG contact sheet via the $0.00 cascade with ZERO LLM calls.

    Designed for AGY-native workflows (``sb_build_ref_contact_sheet``) where the
    caller inspects ``contact_sheet_path`` natively via ``read_file`` and selects
    candidate URLs directly without spending Vision LLM API tokens.
    """
    clean_q = (query or "").strip()
    if not clean_q:
        return {
            "query": "",
            "contact_sheet_path": None,
            "candidates": [],
            "status": "empty_query",
        }

    eff_max = max(1, min(9, int(max_candidates)))
    if config is not None:
        ref_cfg = getattr(config, "reference_search", None)
        cfg_cands = getattr(ref_cfg, "contact_sheet_candidates", None) if ref_cfg is not None else None
        if cfg_cands and max_candidates == 8:
            eff_max = max(1, min(9, int(cfg_cands)))

    _record_contact_sheet_free_search(clean_q)
    candidates = search_reference_candidates(
        clean_q,
        max_candidates=eff_max,
        exclude_urls=exclude_urls,
        grounding_urls=grounding_urls,
        session=session,
        sleep_fn=sleep_fn,
    )
    if not candidates:
        return {
            "query": clean_q,
            "contact_sheet_path": None,
            "candidates": [],
            "status": "no_candidates",
        }

    thumbnails = fetch_thumbnails_concurrently(
        candidates,
        max_thumbnails=eff_max,
        session=session,
    )
    if not thumbnails:
        return {
            "query": clean_q,
            "contact_sheet_path": None,
            "candidates": [],
            "status": "no_valid_thumbnails",
        }

    os.makedirs(output_dir, exist_ok=True)
    sheet_filename = f"contact_sheet_{_slugify_query(clean_q)}_{uuid.uuid4().hex[:8]}.png"
    sheet_path = os.path.abspath(os.path.join(output_dir, sheet_filename))

    bundle = build_contact_sheet(
        thumbnails,
        output_path=sheet_path,
        cols=3,
        image_format="PNG",
    )

    candidate_records = [
        {
            "index": item.index,
            "url": item.candidate.image_url,
            "thumbnail_url": item.candidate.thumbnail_url,
            "title": item.candidate.title,
            "width": item.candidate.width or item.thumb_width,
            "height": item.candidate.height or item.thumb_height,
            "source": item.candidate.engine,
        }
        for item in bundle.items
    ]
    return {
        "query": clean_q,
        "contact_sheet_path": bundle.saved_path,
        "candidates": candidate_records,
        "status": "success",
    }


# ---------------------------------------------------------------------------
# Full-Res Winner Download (With Automatic WebP/RGBA/CMYK -> RGB PNG Normalization)
# ---------------------------------------------------------------------------

def download_full_res_candidate(
    candidate: ReferenceCandidate,
    query: str,
    output_dir: str,
    session: Optional[requests.Session] = None,
    min_dim: int = MIN_VALID_IMAGE_DIM,
    timeout: float = 12.0,
) -> Optional[DownloadedReference]:
    """Downloads and validates a single full-resolution candidate image to disk.

    Automatically converts any downloaded ``.webp``, RGBA, LA, palette (``P``),
    CMYK, or non-standard image into a clean RGB ``.png`` via Pillow (compositing
    transparency onto pure ``#FFFFFF``) so raw ``.webp`` or non-RGB files never
    enter downstream Nano Banana / OpenCV tools.
    """
    sess = session or get_pooled_session()
    try:
        resp = sess.get(candidate.image_url, headers=BROWSER_HEADERS, timeout=timeout)
        if resp.status_code != 200:
            logger.info(
                "Full-res download returned HTTP %s for %s",
                resp.status_code,
                candidate.image_url,
            )
            return None
        raw_bytes = resp.content
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.info("Full-res download failed for %s: %s", candidate.image_url, exc)
        return None

    img = _decode_valid_image(raw_bytes, min_w=min_dim, min_h=min_dim)
    if img is None:
        return None

    with Image.open(io.BytesIO(raw_bytes)) as probe:
        fmt = (probe.format or "").lower()
        orig_mode = probe.mode

    needs_png_normalization = (
        fmt == "webp"
        or fmt not in ("jpeg", "png")
        or orig_mode not in ("RGB", "L")
    )

    os.makedirs(output_dir, exist_ok=True)
    if needs_png_normalization:
        filename = f"ref_{_slugify_query(query)}_{uuid.uuid4().hex[:8]}.png"
        out_path = os.path.abspath(os.path.join(output_dir, filename))
        img.save(out_path, format="PNG", optimize=True)
    else:
        ext = ".jpg" if fmt == "jpeg" else ".png"
        filename = f"ref_{_slugify_query(query)}_{uuid.uuid4().hex[:8]}{ext}"
        out_path = os.path.abspath(os.path.join(output_dir, filename))
        with open(out_path, "wb") as handle:
            handle.write(raw_bytes)

    return DownloadedReference(
        image_path=out_path,
        candidate=candidate,
        width=img.size[0],
        height=img.size[1],
    )


def download_reference_images(
    urls: Sequence[str],
    output_dir: str,
    query: str = "ref",
    session: Optional[requests.Session] = None,
    min_dim: int = MIN_VALID_IMAGE_DIM,
    max_refs: int = 3,
    timeout: float = 12.0,
) -> List[Dict[str, Any]]:
    """Downloads selected reference URLs and normalizes .webp/RGBA/CMYK -> RGB .png.

    Strictly non-LLM helper for ``sb_download_selected_refs`` and direct callers.
    """
    downloaded_items: List[Dict[str, Any]] = []
    cap = max(1, int(max_refs))
    seen_urls: Set[str] = set()

    for raw_url in urls:
        if len(downloaded_items) >= cap:
            break
        clean_url = _normalize_url(str(raw_url or ""))
        if not clean_url or clean_url in seen_urls:
            continue
        seen_urls.add(clean_url)
        cand = ReferenceCandidate(
            image_url=clean_url,
            thumbnail_url=clean_url,
            title=query,
            engine="selected_url",
        )
        downloaded = download_full_res_candidate(
            cand,
            query=query,
            output_dir=output_dir,
            session=session,
            min_dim=min_dim,
            timeout=timeout,
        )
        if downloaded is not None:
            downloaded_items.append(
                {
                    "url": clean_url,
                    "image_path": downloaded.image_path,
                    "width": downloaded.width,
                    "height": downloaded.height,
                }
            )
    return downloaded_items


def download_winner_with_fallback(
    thumbnails: List[FetchedThumbnail],
    best_index: int,
    fallback_index: Optional[int],
    query: str,
    output_dir: str,
    session: Optional[requests.Session] = None,
) -> Optional[DownloadedReference]:
    """Downloads full-res ONLY for the Vision-selected winner, falling back on error.

    1. Attempts full-res download for ``best_index`` (1-indexed).
    2. On 403/timeout/corrupt/tiny failure, attempts ``fallback_index`` full-res.
    3. If both full-res URLs fail, rescues the winner's already-fetched thumbnail
       ONLY if it meets the ``>= 200px`` quality floor.
    """
    by_index = {item.index: item for item in thumbnails}
    winner_item = by_index.get(best_index)
    if winner_item is None:
        return None

    # 1. Primary winner full-res
    downloaded = download_full_res_candidate(
        winner_item.candidate,
        query=query,
        output_dir=output_dir,
        session=session,
    )
    if downloaded is not None:
        return downloaded

    # 2. Fallback candidate full-res
    if fallback_index is not None and fallback_index != best_index:
        fallback_item = by_index.get(fallback_index)
        if fallback_item is not None:
            fb_downloaded = download_full_res_candidate(
                fallback_item.candidate,
                query=query,
                output_dir=output_dir,
                session=session,
            )
            if fb_downloaded is not None:
                fb_downloaded.used_fallback = True
                return fb_downloaded

    # 3. Winner thumbnail rescue ONLY if already >= 200px on both sides
    if (
        winner_item.thumb_width >= MIN_VALID_IMAGE_DIM
        and winner_item.thumb_height >= MIN_VALID_IMAGE_DIM
    ):
        os.makedirs(output_dir, exist_ok=True)
        filename = f"ref_{_slugify_query(query)}_{uuid.uuid4().hex[:8]}.jpg"
        out_path = os.path.abspath(os.path.join(output_dir, filename))
        winner_item.image.save(out_path, format="JPEG", quality=90)
        return DownloadedReference(
            image_path=out_path,
            candidate=winner_item.candidate,
            width=winner_item.thumb_width,
            height=winner_item.thumb_height,
            used_fallback=True,
            used_thumbnail_rescue=True,
        )

    return None
