"""Offline unit tests for free contact-sheet reference search & Vision evaluator.

Tests:
- Multi-engine cascade: ddgs (duckduckgo + bing with jittered retry) ->
  Openverse -> grounded og:image -> Wikimedia strictly last resort.
- Watermarked stock domains (Shutterstock, Getty, Alamy, iStock) are ALLOWED;
  only corrupt payloads & tiny <200px icons are filtered out.
- Concurrent thumbnail fetch + numbered Contact Sheet (#1..#8).
- ONE single gemini-4-helium (medium) Vision call selecting best_index +
  fallback_index (or best_index=None + refined_query for smart non-duplicate retry).
- Full-res download ONLY for winner (fallback to fallback_index on 403/timeout).
- Scene-level max_references cap (2-3) across local + prev_scene_ref + web.
- Collision-free filenames.

ZERO live API or network calls ($0.00 spend).
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import requests
from PIL import Image

from tools import reference_evaluator, reference_search
from tools.reference_search import (
    ReferenceCandidate,
    build_contact_sheet,
    build_reference_contact_sheet,
    download_reference_images,
    download_winner_with_fallback,
    extract_og_images,
    fetch_thumbnails_concurrently,
    search_ddgs_images,
    search_reference_candidates,
)


def _jpeg_bytes(width: int = 400, height: int = 300, color: tuple[int, int, int] = (90, 140, 210)) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _mock_http_response(
    status_code: int = 200,
    content: bytes = b"",
    json_data: Any = None,
    encoding: str = "utf-8",
) -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.content = content
    resp.encoding = encoding
    if json_data is not None:
        resp.json.return_value = json_data
        if not content:
            resp.content = json.dumps(json_data).encode("utf-8")
    return resp


def _fake_gemini_response(payload: Dict[str, Any]) -> MagicMock:
    resp = MagicMock()
    resp.text = json.dumps(payload)
    resp.usage_metadata = SimpleNamespace(
        prompt_token_count=1200,
        candidates_token_count=140,
        thoughts_token_count=85,
        cached_content_token_count=0,
        tool_use_prompt_token_count=0,
        total_token_count=1425,
    )
    return resp


# ---------------------------------------------------------------------------
# 1. Free Multi-Engine Cascade & Watermarked Stock Allowance
# ---------------------------------------------------------------------------

def test_ddgs_bing_first_with_jittered_retry_and_ddg_isolation() -> None:
    sleep_delays: List[float] = []
    call_log: List[str] = []

    class FakeDDGS:
        def __enter__(self) -> "FakeDDGS":
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def images(self, query: str, max_results: int = 8, backend: str = "auto") -> List[Dict[str, Any]]:
            _ = (query, max_results)
            call_log.append(backend)
            if backend == "duckduckgo":
                raise RuntimeError("RequestError: malformed headers")
            return [
                {
                    "image": "https://media.gettyimages.com/photos/tipu-sultan-portrait.jpg",
                    "thumbnail": "https://thumbs.gettyimages.com/tipu.jpg",
                    "title": "Tipu Sultan Getty Stock Portrait",
                    "width": 1200,
                    "height": 900,
                }
            ]

    with patch("ddgs.DDGS", FakeDDGS):
        cands = search_ddgs_images("Tipu Sultan portrait", max_results=6, sleep_fn=sleep_delays.append)

    # Bing ran FIRST cleanly; DDG failed & retried in isolation without blocking Bing!
    assert call_log[0] == "bing"
    assert call_log.count("bing") == 1
    assert call_log.count("duckduckgo") == 2
    assert len(sleep_delays) == 1
    assert sleep_delays[0] > 0.0
    assert len(cands) == 1
    assert "gettyimages.com" in cands[0].image_url
    assert cands[0].engine == "ddgs_bing"


def test_watermarked_stock_domains_preserved_and_tiny_icons_filtered() -> None:
    ddgs_candidates = [
        ReferenceCandidate(
            image_url="https://www.shutterstock.com/image-photo/tipu-fort-1234.jpg",
            thumbnail_url="https://www.shutterstock.com/thumb/tipu-fort-1234.jpg",
            title="Srirangapatna Fort Shutterstock",
            width=1600,
            height=1066,
            engine="ddgs_duckduckgo",
        ),
        ReferenceCandidate(
            image_url="https://media.gettyimages.com/id/999/portrait.jpg",
            thumbnail_url="https://media.gettyimages.com/id/999/thumb.jpg",
            title="Historical Portrait Getty",
            width=1024,
            height=768,
            engine="ddgs_bing",
        ),
        ReferenceCandidate(
            image_url="https://c8.alamy.com/comp/ABC/palace.jpg",
            thumbnail_url="https://c8.alamy.com/thumb/ABC/palace.jpg",
            title="Palace Alamy Stock",
            width=1300,
            height=900,
            engine="ddgs_duckduckgo",
        ),
        ReferenceCandidate(
            image_url="https://example.com/favicon-64.png",
            thumbnail_url="https://example.com/favicon-64.png",
            title="Tiny site icon",
            width=64,
            height=64,
            engine="ddgs_duckduckgo",
        ),
        ReferenceCandidate(
            image_url="https://www.istockphoto.com/photo/mysore-sword.jpg",
            thumbnail_url="https://www.istockphoto.com/thumb/mysore-sword.jpg",
            title="Mysore Sword iStock",
            width=1100,
            height=800,
            engine="ddgs_bing",
        ),
    ]

    with (
        patch("tools.reference_search.search_bing_images", return_value=ddgs_candidates),
        patch("tools.reference_search.search_duckduckgo_images") as mock_ddg,
        patch("tools.reference_search.search_openverse_images") as mock_openverse,
        patch("tools.reference_search.search_grounded_og_images") as mock_og,
        patch("tools.reference_search.search_wikimedia_commons") as mock_wiki,
    ):
        results = search_reference_candidates("Tipu Sultan", max_candidates=6, min_before_fallback=4)

    urls = [c.image_url for c in results]
    assert len(results) == 4
    assert any("shutterstock.com" in u for u in urls)
    assert any("gettyimages.com" in u for u in urls)
    assert any("alamy.com" in u for u in urls)
    assert any("istockphoto.com" in u for u in urls)
    assert not any("favicon-64.png" in u for u in urls)
    # Bing satisfied min_before_fallback -> DDG, Openverse, og:image, and Wikimedia NOT called!
    mock_ddg.assert_not_called()
    mock_openverse.assert_not_called()
    mock_og.assert_not_called()
    mock_wiki.assert_not_called()


def test_cascade_fallback_order_bing_ddg_openverse_og_and_wikimedia_last_resort() -> None:
    session = MagicMock(spec=requests.Session)
    openverse_payload = {
        "results": [
            {
                "url": "https://cdn.openverse.org/fort_full.jpg",
                "thumbnail": "https://cdn.openverse.org/fort_thumb.jpg",
                "title": "Openverse Fort",
                "width": 1000,
                "height": 700,
            }
        ]
    }
    html_page = (
        '<html><head><title>Srirangapatna Museum</title>'
        '<meta property="og:image" content="/assets/fort_banner.jpg">'
        "</head><body></body></html>"
    ).encode("utf-8")

    def fake_get(url: str, **_kwargs: Any) -> MagicMock:
        if "api.openverse.org" in url:
            return _mock_http_response(200, json_data=openverse_payload)
        if "museum.example.org" in url:
            return _mock_http_response(200, content=html_page)
        return _mock_http_response(404)

    session.get.side_effect = fake_get

    cascade_trace: List[str] = []

    def fake_bing(*_args: Any, **_kwargs: Any) -> List[ReferenceCandidate]:
        cascade_trace.append("bing")
        return []

    def fake_ddg(*_args: Any, **_kwargs: Any) -> List[ReferenceCandidate]:
        cascade_trace.append("duckduckgo")
        return []

    with (
        patch("tools.reference_search.search_bing_images", side_effect=fake_bing),
        patch("tools.reference_search.search_duckduckgo_images", side_effect=fake_ddg),
        patch("tools.reference_search.search_wikimedia_commons") as mock_wiki,
    ):
        cands = search_reference_candidates(
            "Srirangapatna Fort",
            max_candidates=6,
            grounding_urls=["https://museum.example.org/history/fort"],
            min_before_fallback=4,
            session=session,
        )

    assert cascade_trace == ["bing", "duckduckgo"]
    assert len(cands) == 2
    assert cands[0].engine == "openverse"
    assert cands[1].engine == "og_image"
    assert cands[1].image_url == "https://museum.example.org/assets/fort_banner.jpg"
    # Because Openverse + og:image yielded 2 candidates, Wikimedia strictly NOT called!
    mock_wiki.assert_not_called()

    # Now verify Wikimedia IS called strictly as last resort when Tiers 1-4 find 0
    wiki_cand = [
        ReferenceCandidate(
            image_url="https://upload.wikimedia.org/wikipedia/commons/fort.jpg",
            thumbnail_url="https://upload.wikimedia.org/wikipedia/commons/fort.jpg",
            title="Wikimedia Fort",
            width=1200,
            height=800,
            engine="wikimedia",
        )
    ]
    with (
        patch("tools.reference_search.search_bing_images", return_value=[]),
        patch("tools.reference_search.search_duckduckgo_images", return_value=[]),
        patch("tools.reference_search.search_openverse_images", return_value=[]),
        patch("tools.reference_search.search_grounded_og_images", return_value=[]),
        patch("tools.reference_search.search_wikimedia_commons", return_value=wiki_cand) as mock_wiki_last,
    ):
        fallback_cands = search_reference_candidates("Obscure Artifact 1700", max_candidates=6)

    mock_wiki_last.assert_called_once()
    assert len(fallback_cands) == 1
    assert fallback_cands[0].engine == "wikimedia"


def test_extract_og_images_handles_twitter_image_fallback() -> None:
    session = MagicMock(spec=requests.Session)
    html = (
        '<html><head><title>Article</title>'
        '<meta name="twitter:image" content="https://cdn.news.org/lead.jpg">'
        "</head></html>"
    ).encode("utf-8")
    session.get.return_value = _mock_http_response(200, content=html)

    items = extract_og_images(["https://news.org/story"], session=session)
    assert len(items) == 1
    assert items[0].image_url == "https://cdn.news.org/lead.jpg"
    assert items[0].title == "Article"


# ---------------------------------------------------------------------------
# 2. Contact Sheet + Single Vision Call + Winner-Only Download + Fallback
# ---------------------------------------------------------------------------

def test_contact_sheet_single_vision_call_downloads_winner_only(tmp_path: Path) -> None:
    candidates = [
        ReferenceCandidate(
            image_url=f"https://stock.example.com/full_{i}.jpg",
            thumbnail_url=f"https://stock.example.com/thumb_{i}.jpg",
            title=f"Candidate {i} Portrait",
            width=1200,
            height=900,
            engine="ddgs_duckduckgo" if i % 2 else "ddgs_bing",
        )
        for i in range(1, 7)
    ]

    valid_thumb = _jpeg_bytes(280, 210)
    valid_full = _jpeg_bytes(1000, 750)
    requested_urls: List[str] = []

    session = MagicMock(spec=requests.Session)

    def fake_get(url: str, **_kwargs: Any) -> MagicMock:
        requested_urls.append(url)
        if "thumb_" in url:
            return _mock_http_response(200, content=valid_thumb)
        if url.endswith("full_3.jpg"):
            return _mock_http_response(200, content=valid_full)
        return _mock_http_response(404)

    session.get.side_effect = fake_get

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _fake_gemini_response(
        {
            "best_index": 3,
            "fallback_index": 5,
            "score": 0.91,
            "use_direct": False,
            "reasoning": "Candidate #3 shows accurate royal costume and facial likeness.",
            "refined_query": None,
        }
    )

    with patch("tools.reference_evaluator.search_reference_candidates", return_value=candidates):
        result = reference_evaluator.search_and_select_reference(
            query="Tipu Sultan portrait",
            scene_context="Scene 1 royal court",
            output_dir=str(tmp_path),
            client=mock_client,
            session=session,
        )

    # Exactly ONE Vision call using gemini-4-helium (medium) with contact-sheet JPEG
    assert mock_client.models.generate_content.call_count == 1
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-4-helium"
    thinking_cfg = call_kwargs["config"].thinking_config
    assert thinking_cfg is not None
    assert str(thinking_cfg.thinking_level).lower().endswith("medium")

    # Full-res download happened ONLY for winner #3 (NOT #1, #2, #4, #5, #6!)
    full_downloads = [u for u in requested_urls if "/full_" in u]
    assert full_downloads == ["https://stock.example.com/full_3.jpg"]

    assert result["best_index"] == 3
    assert result["fallback_index"] == 5
    assert result["score"] == 0.91
    assert result["used_fallback"] is False
    assert result["image_path"] is not None
    assert os.path.isfile(result["image_path"])


def test_winner_403_falls_back_to_fallback_index_and_filters_corrupt_thumbnails(tmp_path: Path) -> None:
    candidates = [
        ReferenceCandidate(
            image_url="https://cdn.example.com/corrupt.jpg",
            thumbnail_url="https://cdn.example.com/corrupt_t.jpg",
            title="Corrupt HTML",
            width=1000,
            height=800,
            engine="ddgs_duckduckgo",
        ),
        ReferenceCandidate(
            image_url="https://cdn.example.com/blocked_403.jpg",
            thumbnail_url="https://cdn.example.com/ok1_t.jpg",
            title="Blocked Winner",
            width=1000,
            height=800,
            engine="ddgs_duckduckgo",
        ),
        ReferenceCandidate(
            image_url="https://cdn.example.com/fallback_ok.jpg",
            thumbnail_url="https://cdn.example.com/ok2_t.jpg",
            title="Clean Fallback",
            width=1000,
            height=800,
            engine="ddgs_bing",
        ),
    ]

    session = MagicMock(spec=requests.Session)

    def fake_get(url: str, **_kwargs: Any) -> MagicMock:
        if "corrupt" in url:
            return _mock_http_response(200, content=b"<html>404 Not Found</html>")
        if "ok1_t" in url or "ok2_t" in url:
            return _mock_http_response(200, content=_jpeg_bytes(260, 200))
        if "blocked_403" in url:
            return _mock_http_response(403, content=b"Forbidden")
        if "fallback_ok" in url:
            return _mock_http_response(200, content=_jpeg_bytes(800, 600))
        return _mock_http_response(404)

    session.get.side_effect = fake_get

    thumbs = fetch_thumbnails_concurrently(candidates, max_thumbnails=8, session=session)
    # Corrupt HTML thumbnail was filtered out; 2 valid thumbnails remain (#1 and #2)
    assert len(thumbs) == 2
    sheet = build_contact_sheet(thumbs)
    assert sheet.sheet_width > 0 and sheet.sheet_height > 0

    downloaded = download_winner_with_fallback(
        thumbs,
        best_index=1,
        fallback_index=2,
        query="Fort",
        output_dir=str(tmp_path),
        session=session,
    )
    assert downloaded is not None
    assert downloaded.used_fallback is True
    assert downloaded.candidate.image_url == "https://cdn.example.com/fallback_ok.jpg"
    assert os.path.isfile(downloaded.image_path)


# ---------------------------------------------------------------------------
# 3. Smart Retry Fixes Old idx=0 Re-Download Bug
# ---------------------------------------------------------------------------

def test_smart_retry_with_refined_query_excludes_seen_urls(tmp_path: Path) -> None:
    attempt1_cands = [
        ReferenceCandidate(
            image_url="https://example.com/wrong_movie_poster.jpg",
            thumbnail_url="https://example.com/wrong_thumb.jpg",
            title="Wrong Bollywood Poster",
            width=900,
            height=900,
            engine="ddgs_duckduckgo",
        )
    ]
    attempt2_cands = [
        ReferenceCandidate(
            image_url="https://example.com/authentic_miniature.jpg",
            thumbnail_url="https://example.com/authentic_thumb.jpg",
            title="18th Century Mysore Miniature",
            width=1100,
            height=850,
            engine="ddgs_bing",
        )
    ]

    recorded_search_calls: List[tuple[str, set[str]]] = []

    def fake_search(
        query: str,
        max_candidates: int = 8,
        exclude_urls: Any = None,
        **_kwargs: Any,
    ) -> List[ReferenceCandidate]:
        _ = max_candidates
        excluded = set(exclude_urls or ())
        recorded_search_calls.append((query, excluded))
        if len(recorded_search_calls) == 1:
            return attempt1_cands
        # Ensure attempt 1 URL is explicitly excluded on retry!
        assert "https://example.com/wrong_movie_poster.jpg" in excluded
        return [c for c in attempt2_cands if c.image_url not in excluded]

    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_http_response(200, content=_jpeg_bytes(600, 450))

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        _fake_gemini_response(
            {
                "best_index": None,
                "fallback_index": None,
                "score": 0.1,
                "use_direct": False,
                "reasoning": "Only unrelated modern movie poster found.",
                "refined_query": "Tipu Sultan 1790 Mysore miniature painting",
            }
        ),
        _fake_gemini_response(
            {
                "best_index": 1,
                "fallback_index": None,
                "score": 0.88,
                "use_direct": False,
                "reasoning": "Authentic 18th century portrait likeness.",
                "refined_query": None,
            }
        ),
    ]

    with patch("tools.reference_evaluator.search_reference_candidates", side_effect=fake_search):
        res = reference_evaluator.search_and_select_reference(
            query="Tipu Sultan",
            output_dir=str(tmp_path),
            client=mock_client,
            session=session,
        )

    assert len(recorded_search_calls) == 2
    assert recorded_search_calls[0][0] == "Tipu Sultan"
    assert recorded_search_calls[1][0] == "Tipu Sultan 1790 Mysore miniature painting"
    assert res["attempts"] == 2
    assert res["query_used"] == "Tipu Sultan 1790 Mysore miniature painting"
    assert res["image_path"] is not None
    assert os.path.isfile(res["image_path"])


# ---------------------------------------------------------------------------
# 4. Scene-Level max_references Cap (2-3) & Collision-Free Filenames
# ---------------------------------------------------------------------------

def test_select_scene_references_caps_strictly_at_max_references(tmp_path: Path) -> None:
    local1 = tmp_path / "local_char.png"
    local2 = tmp_path / "local_fort.png"
    prev_ref = tmp_path / "prev_scene_panel6.png"
    for ref_path in (local1, local2, prev_ref):
        ref_path.write_bytes(_jpeg_bytes(400, 300))

    web_paths = [tmp_path / "web_1.jpg", tmp_path / "web_2.jpg"]
    for web_path in web_paths:
        web_path.write_bytes(_jpeg_bytes(400, 300))

    web_calls: List[str] = []

    def fake_web_search(query: str, **_kwargs: Any) -> Dict[str, Any]:
        web_calls.append(query)
        idx = len(web_calls) - 1
        return {
            "image_path": str(web_paths[idx]),
            "score": 0.85,
            "source_engine": "ddgs_duckduckgo",
            "query_used": query,
            "reasoning": "Good match",
        }

    with patch("tools.reference_evaluator.search_and_select_reference", side_effect=fake_web_search):
        # Cap = 3: 1 local + 1 prev_scene + 1 web (second web query skipped!)
        res_cap3 = reference_evaluator.select_scene_references(
            search_queries=["Mysore rocket", "Srirangapatna gate"],
            local_asset_paths=[str(local1)],
            prev_scene_ref=str(prev_ref),
            max_references=3,
            output_dir=str(tmp_path),
        )
        assert res_cap3["count"] == 3
        assert len(res_cap3["selected_paths"]) == 3
        assert web_calls == ["Mysore rocket"]

        # Cap = 2: 2 locals -> 0 web calls, prev_scene skipped cleanly!
        web_calls.clear()
        res_cap2 = reference_evaluator.select_scene_references(
            search_queries=["Mysore rocket"],
            local_asset_paths=[str(local1), str(local2)],
            prev_scene_ref=str(prev_ref),
            max_references=2,
            output_dir=str(tmp_path),
        )
        assert res_cap2["count"] == 2
        assert not web_calls


def test_collision_free_downloaded_filenames(tmp_path: Path) -> None:
    cand = ReferenceCandidate(
        image_url="https://cdn.example.com/same_img.jpg",
        thumbnail_url="https://cdn.example.com/same_img.jpg",
        title="Same Image",
        width=800,
        height=600,
        engine="ddgs_bing",
    )
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_http_response(200, content=_jpeg_bytes(800, 600))

    dl1 = reference_search.download_full_res_candidate(
        cand,
        query="Same Subject",
        output_dir=str(tmp_path),
        session=session,
    )
    dl2 = reference_search.download_full_res_candidate(
        cand,
        query="Same Subject",
        output_dir=str(tmp_path),
        session=session,
    )

    assert dl1 is not None and dl2 is not None
    assert dl1.image_path != dl2.image_path
    assert os.path.isfile(dl1.image_path) and os.path.isfile(dl2.image_path)


def test_reference_selector_records_usage_and_free_search_in_run_cost_ledger(tmp_path: Path) -> None:
    from core.config import StoryboardConfig
    from core.pricing_registry import PricingRegistry
    from core.run_context import create_run_context, run_context_scope

    cfg = StoryboardConfig()
    cfg.pricing.auto_fetch_online = False
    pricing = PricingRegistry(
        snapshot_path=Path("config/pricing_snapshot.json"),
        auto_fetch_online=False,
    )
    ctx = create_run_context(
        run_id="ref_ledger_test",
        output_dir=tmp_path / "run_out",
        config=cfg,
        pricing_registry=pricing,
    )

    cand = ReferenceCandidate(
        image_url="https://cdn.example.com/fort_full.jpg",
        thumbnail_url="https://cdn.example.com/fort_thumb.jpg",
        title="Fort",
        width=900,
        height=600,
        engine="ddgs_duckduckgo",
    )
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_http_response(200, content=_jpeg_bytes(600, 450))
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _fake_gemini_response(
        {
            "best_index": 1,
            "fallback_index": None,
            "score": 0.9,
            "use_direct": False,
            "reasoning": "Clear fort reference.",
            "refined_query": None,
        }
    )

    with (
        run_context_scope(ctx),
        patch("tools.reference_evaluator.search_reference_candidates", return_value=[cand]),
    ):
        res = reference_evaluator.search_and_select_reference(
            query="Srirangapatna Fort",
            client=mock_client,
            session=session,
        )

    assert res["image_path"] is not None
    assert Path(res["image_path"]).parent == ctx.work_dir
    report = ctx.ledger.build_cost_report()
    assert report.totals.prompt_tokens == 1200
    assert report.totals.output_tokens == 140
    assert report.totals.thoughts_tokens == 85
    assert report.totals.free_search_queries == 1
    assert report.total_cost_usd > 0.0


# ---------------------------------------------------------------------------
# 5. RV5 Non-LLM Contact Sheet & WebP/RGBA/CMYK -> RGB PNG Normalization
# ---------------------------------------------------------------------------

def test_download_normalizes_webp_rgba_and_cmyk_to_rgb_png(tmp_path: Path) -> None:
    webp_buf = io.BytesIO()
    Image.new("RGB", (420, 320), (30, 120, 210)).save(webp_buf, format="WEBP")
    webp_bytes = webp_buf.getvalue()

    rgba_img = Image.new("RGBA", (360, 280), (0, 0, 0, 0))
    rgba_img.paste((220, 40, 40, 255), (100, 80, 260, 200))
    rgba_buf = io.BytesIO()
    rgba_img.save(rgba_buf, format="PNG")
    rgba_bytes = rgba_buf.getvalue()

    cmyk_buf = io.BytesIO()
    Image.new("CMYK", (400, 300), (0, 180, 200, 0)).save(cmyk_buf, format="JPEG")
    cmyk_bytes = cmyk_buf.getvalue()

    payloads = {
        "https://cdn.example.com/photo.webp": webp_bytes,
        "https://cdn.example.com/transparent.png": rgba_bytes,
        "https://cdn.example.com/print_cmyk.jpg": cmyk_bytes,
    }

    session = MagicMock(spec=requests.Session)
    session.get.side_effect = lambda url, **_kw: _mock_http_response(200, content=payloads[url])

    items = download_reference_images(
        list(payloads.keys()),
        output_dir=str(tmp_path),
        query="Bretton Woods",
        session=session,
        max_refs=3,
    )

    assert len(items) == 3
    for item in items:
        assert item["image_path"].endswith(".png")
        with Image.open(item["image_path"]) as img:
            assert img.format == "PNG"
            assert img.mode == "RGB"
            assert img.size[0] >= 200 and img.size[1] >= 200

    # Verify transparent corner of RGBA image composited cleanly onto pure white #FFFFFF
    with Image.open(items[1]["image_path"]) as norm_rgba:
        assert norm_rgba.getpixel((5, 5)) == (255, 255, 255)


def test_build_reference_contact_sheet_png_zero_llm_calls(tmp_path: Path) -> None:
    from core.config import StoryboardConfig
    from core.pricing_registry import PricingRegistry
    from core.run_context import create_run_context, run_context_scope

    cfg = StoryboardConfig()
    cfg.pricing.auto_fetch_online = False
    pricing = PricingRegistry(
        snapshot_path=Path("config/pricing_snapshot.json"),
        auto_fetch_online=False,
    )
    ctx = create_run_context(
        run_id="ref_sheet_non_llm_test",
        output_dir=tmp_path / "run_out",
        config=cfg,
        pricing_registry=pricing,
    )

    cands = [
        ReferenceCandidate(
            image_url=f"https://cdn.example.com/ref_{idx}.jpg",
            thumbnail_url=f"https://cdn.example.com/thumb_{idx}.jpg",
            title=f"Currency Hall #{idx}",
            width=1024,
            height=768,
            engine="ddgs_bing" if idx % 2 else "openverse",
        )
        for idx in range(1, 7)
    ]

    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_http_response(200, content=_jpeg_bytes(320, 240))
    guard_client = MagicMock()
    guard_client.models.generate_content.side_effect = AssertionError("LLM must NOT be called!")

    with (
        run_context_scope(ctx),
        patch("tools.utils.client", guard_client),
        patch("tools.reference_search.search_reference_candidates", return_value=cands),
    ):
        res = build_reference_contact_sheet(
            query="Bretton Woods 1944 conference",
            output_dir=str(tmp_path / "sheets"),
            max_candidates=6,
            config=cfg,
            session=session,
        )

    assert res["status"] == "success"
    assert res["query"] == "Bretton Woods 1944 conference"
    assert res["contact_sheet_path"] is not None
    assert res["contact_sheet_path"].endswith(".png")
    with Image.open(res["contact_sheet_path"]) as sheet_img:
        assert sheet_img.format == "PNG"
        assert sheet_img.mode == "RGB"
        assert sheet_img.size[0] > 600 and sheet_img.size[1] > 400

    assert len(res["candidates"]) == 6
    first = res["candidates"][0]
    assert first["index"] == 1
    assert first["url"] == "https://cdn.example.com/ref_1.jpg"
    assert first["title"] == "Currency Hall #1"
    assert first["width"] == 1024
    assert first["height"] == 768
    assert first["source"] == "ddgs_bing"

    # Strictly ZERO LLM API calls and $0.00 spend!
    guard_client.models.generate_content.assert_not_called()
    report = ctx.ledger.build_cost_report()
    assert report.total_cost_usd == 0.0
    assert report.totals.prompt_tokens == 0
    assert report.totals.free_search_queries == 1
