"""Behavioral unit tests for date-aware pricing, live cache/fallback, cost ledger, and ADK plugin."""

from __future__ import annotations

import asyncio
import json
import socket
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import requests
from google.adk.plugins.base_plugin import BasePlugin

from conftest import OfflineNetworkBlockedError
from core.config import BudgetConfig, PricingConfig, StoryboardConfig
from core.cost_engine import (
    BudgetExceededError,
    CostTrackingPlugin,
    RunCostLedger,
    attribution_scope,
)
from core.manifest import load_cost_report
from core.pricing_registry import PricingRegistry, parse_google_pricing_document
from core.run_context import (
    create_run_context,
    run_context_scope,
    submit_in_current_context,
)
from cost_tracker import tracker as legacy_tracker

SAMPLE_GOOGLE_PRICING_MD = """
## Gemini Neon {#gemini-4-neon}

*[`gemini-4-neon`](/docs/models/gemini-4-neon)*

Standard
<table>
<tr><th>Feature</th><th>Free Tier</th><th>Paid Tier, per 1M tokens in USD</th></tr>
<tr><td>Input price</td><td>Not available</td><td>$3.00</td></tr>
<tr><td>Output price (including thinking tokens)</td><td>Not available</td><td>$15.00</td></tr>
<tr><td>Context caching price</td><td>Not available</td><td>$0.15</td></tr>
</table>

Batch
<table>
<tr><th>Feature</th><th>Free Tier</th><th>Paid Tier, per 1M tokens in USD</th></tr>
<tr><td>Input price</td><td>Not available</td><td>$1.50</td></tr>
<tr><td>Output price (including thinking tokens)</td><td>Not available</td><td>$7.50</td></tr>
<tr><td>Context caching price</td><td>Not available</td><td>$0.075</td></tr>
</table>

## Gemini 3.8 Flash-Lite TTS {#gemini-3.8-flash-lite-tts}

*[`gemini-3.8-flash-lite-tts`](/docs/models/gemini-3.8-flash-lite-tts)*

Standard
<table>
<tr><th>Feature</th><th>Free Tier</th><th>Paid Tier, per 1M tokens in USD</th></tr>
<tr><td>Input price</td><td>Free</td><td>$0.50 (text) through December 31, 2026. $1.00 (text) starting January 1, 2027.</td></tr>
<tr><td>Output price</td><td>Free</td><td>$6.00 (audio) through December 31, 2026. $12.00 (audio) starting January 1, 2027. Equivalent to $0.0015 per 10s audio through December 31, 2026. Equivalent to $0.003 per 10s audio starting January 1, 2027.</td></tr>
</table>

## Gemini Nano Banana 3 {#gemini-nano-banana-3}

*[`gemini-nano-banana-3`](/docs/models/gemini-nano-banana-3)*

Standard
<table>
<tr><th>Feature</th><th>Free Tier</th><th>Paid Tier, per 1M tokens in USD</th></tr>
<tr><td>Input price</td><td>Not available</td><td>$1.50 (text/image/video)</td></tr>
<tr><td>Output price</td><td>Not available</td><td>$7.50 (text and thinking) $30.00 (images) Equivalent to $0.0336 per 1K image, $0.0504 per 2K image, $0.113 per 4K image, and $0.3402 per 8K image.</td></tr>
</table>

## Gemini 5 Quantum {#gemini-5-quantum}

*[`gemini-5-quantum`](/docs/models/gemini-5-quantum)*

Standard
<table>
<tr><th>Feature</th><th>Free Tier</th><th>Paid Tier, per 1M tokens in USD</th></tr>
<tr><td>Input price</td><td>Not available</td><td>$2.25</td></tr>
<tr><td>Output price (including thinking tokens)</td><td>Not available</td><td>$11.00</td></tr>
<tr><td>Context caching price</td><td>Not available</td><td>$0.11</td></tr>
</table>

## Lyria 3.5 {#lyria-3-5}

*[`lyria-3.5`](/docs/models/lyria-3.5)*

Standard
<table>
<tr><th>Feature</th><th>Free Tier</th><th>Paid Tier, per request in USD</th></tr>
<tr><td>Lyria 3.5 (Full Song)</td><td>Not available</td><td>$0.08 per song</td></tr>
</table>

## Pricing for tools {#pricing-for-tools}

<table>
<tr><td>Google Search</td><td>500 RPD</td><td>Gemini 2.5 models: 1,500 RPD free, then $35 / 1,000 grounded prompts. Gemini 3 and newer models: 5,000 free search requests per month, then $14 per 1,000 requests.</td></tr>
</table>
"""


class _StubHttpClient:
    """In-memory HTTP stub for testing live pricing refresh without touching the network."""

    def __init__(self, status_code: int = 200, text: str = "", error: Exception | None = None) -> None:
        self.status_code = status_code
        self.text = text
        self.error = error
        self.calls = 0

    def get(self, url: str, **kwargs: Any) -> Any:
        del url, kwargs
        self.calls += 1
        if self.error is not None:
            raise self.error
        return SimpleNamespace(status_code=self.status_code, text=self.text)


class TestOfflineNetworkBlocker:
    """Verify conftest.py strictly blocks real outbound network and GenAI calls."""

    def test_outbound_http_sockets_and_genai_are_blocked(self) -> None:
        with pytest.raises(OfflineNetworkBlockedError):
            httpx.get("https://ai.google.dev/gemini-api/docs/pricing")

        with pytest.raises(OfflineNetworkBlockedError):
            requests.get("https://ai.google.dev/gemini-api/docs/pricing", timeout=1)

        with pytest.raises(OfflineNetworkBlockedError):
            with urllib.request.urlopen("https://ai.google.dev/gemini-api/docs/pricing"):
                pass

        with pytest.raises(OfflineNetworkBlockedError):
            socket.create_connection(("8.8.8.8", 443), timeout=1)

        from google.genai._api_client import BaseApiClient  # pylint: disable=protected-access

        with pytest.raises(OfflineNetworkBlockedError):
            BaseApiClient.request(None, "GET", "models", {})  # type: ignore[arg-type]


class TestPricingRegistry:
    """Verify date-aware Dec 2026 / Jan 1 2027 schedules, live parser, 24h cache, and fallback."""

    def test_date_aware_dec_2026_vs_jan_2027_schedules(self, tmp_path: Path) -> None:
        reg = PricingRegistry(
            pricing_config=PricingConfig(auto_fetch_online=False),
            cache_path=tmp_path / "pricing_cache.json",
        )

        # TTS Flash-Lite doubles on Jan 1, 2027
        dec_tts = reg.resolve_rate("gemini-3.8-flash-lite-tts", as_of=date(2026, 12, 26))
        jan_tts = reg.resolve_rate("gemini-3.8-flash-lite-tts", as_of=date(2027, 1, 1))
        assert dec_tts.rates.input_per_1m_usd == pytest.approx(0.50)
        assert dec_tts.rates.output_per_1m_usd == pytest.approx(6.00)
        assert dec_tts.rates.per_audio_second_usd == pytest.approx(0.00015)

        assert jan_tts.rates.input_per_1m_usd == pytest.approx(1.00)
        assert jan_tts.rates.output_per_1m_usd == pytest.approx(12.00)
        assert jan_tts.rates.per_audio_second_usd == pytest.approx(0.00030)

        # Gemini 3.8 Flash doubles on Jan 1, 2027
        dec_flash = reg.resolve_rate("gemini-3.8-flash", as_of=date(2026, 12, 31))
        jan_flash = reg.resolve_rate("gemini-3.8-flash", as_of=date(2027, 1, 1))
        assert dec_flash.rates.input_per_1m_usd == pytest.approx(0.75)
        assert jan_flash.rates.input_per_1m_usd == pytest.approx(1.50)

        # Alias gemini-4-helium -> gemini-helium resolves accurately
        helium = reg.resolve_rate("gemini-4-helium", as_of=date(2026, 12, 26))
        assert helium.canonical_id == "gemini-helium"
        assert helium.rates.input_per_1m_usd == pytest.approx(1.50)
        assert helium.rates.output_per_1m_usd == pytest.approx(7.50)

        # Batch mode gives 50% discount for batch-supported models, stays standard otherwise
        neon_batch = reg.resolve_rate("gemini-4-neon", batch=True)
        assert neon_batch.tier == "batch"
        assert neon_batch.rates.input_per_1m_usd == pytest.approx(1.50)
        assert neon_batch.rates.output_per_1m_usd == pytest.approx(7.50)

        omni_batch = reg.resolve_rate("gemini-omni-1.2-flash", batch=True)
        assert omni_batch.tier == "standard"
        assert omni_batch.rates.per_video_second_usd["360p"] == pytest.approx(0.023172)
        assert omni_batch.rates.per_video_second_usd["720p"] == pytest.approx(0.069504)

    def test_online_parser_extracts_models_dates_images_and_grounding(self) -> None:
        parsed = parse_google_pricing_document(SAMPLE_GOOGLE_PRICING_MD)
        models = parsed["models"]
        assert parsed["grounding_search_per_1k_usd"] == pytest.approx(14.0)
        assert "gemini-4-neon" in models
        assert models["gemini-4-neon"]["supports_batch"] is True
        assert models["gemini-4-neon"]["schedules"][0]["standard"]["input_per_1m_usd"] == pytest.approx(3.0)
        assert models["gemini-4-neon"]["schedules"][0]["batch"]["output_per_1m_usd"] == pytest.approx(7.5)

        tts_schedules = models["gemini-3.8-flash-lite-tts"]["schedules"]
        assert len(tts_schedules) == 2
        assert tts_schedules[0]["effective_until"] == "2026-12-31"
        assert tts_schedules[0]["standard"]["per_audio_second_usd"] == pytest.approx(0.00015)
        assert tts_schedules[1]["effective_from"] == "2027-01-01"
        assert tts_schedules[1]["standard"]["per_audio_second_usd"] == pytest.approx(0.0003)

        nb3 = models["gemini-nano-banana-3"]["schedules"][0]["standard"]
        assert nb3["per_image_usd"]["2K"] == pytest.approx(0.0504)
        assert models["lyria-3.5"]["schedules"][0]["standard"]["per_track_usd"] == pytest.approx(0.08)

    def test_live_cache_24h_ttl_and_auto_refresh_for_unknown_model(self, tmp_path: Path) -> None:
        cache_file = tmp_path / "pricing_live_cache.json"
        stub = _StubHttpClient(status_code=200, text=SAMPLE_GOOGLE_PRICING_MD)

        # First init fetches live and populates cache
        reg1 = PricingRegistry(
            pricing_config=PricingConfig(auto_fetch_online=True, cache_ttl_hours=24.0),
            cache_path=cache_file,
            http_client=stub,
        )
        assert stub.calls == 1
        assert cache_file.is_file()
        assert reg1.source == "live_online"

        # Second init within 24h reads cache with 0 network calls
        stub2 = _StubHttpClient(status_code=200, text=SAMPLE_GOOGLE_PRICING_MD)
        reg2 = PricingRegistry(
            pricing_config=PricingConfig(auto_fetch_online=True, cache_ttl_hours=24.0),
            cache_path=cache_file,
            http_client=stub2,
        )
        assert stub2.calls == 0
        assert reg2.source == "live_cache"
        assert reg2.resolve_rate("gemini-5-quantum").rates.input_per_1m_usd == pytest.approx(2.25)

        # Unknown model triggers automatic live refresh once even when cache is fresh
        cache_without_quantum = json.loads(cache_file.read_text(encoding="utf-8"))
        cache_without_quantum["models"].pop("gemini-5-quantum", None)
        cache_file.write_text(json.dumps(cache_without_quantum), encoding="utf-8")

        stub3 = _StubHttpClient(status_code=200, text=SAMPLE_GOOGLE_PRICING_MD)
        reg3 = PricingRegistry(
            pricing_config=PricingConfig(auto_fetch_online=True, cache_ttl_hours=24.0),
            cache_path=cache_file,
            http_client=stub3,
        )
        assert stub3.calls == 0  # Cache still fresh on startup
        resolved_unknown = reg3.resolve_rate("gemini-5-quantum")
        assert stub3.calls == 1  # Auto-refreshed on unknown model ID!
        assert resolved_unknown.is_estimated is False
        assert resolved_unknown.rates.input_per_1m_usd == pytest.approx(2.25)

        # Expired cache (>24h) refreshes automatically on startup
        stale_data = json.loads(cache_file.read_text(encoding="utf-8"))
        stale_data["fetched_at"] = (datetime.now(timezone.utc) - timedelta(hours=30)).isoformat()
        cache_file.write_text(json.dumps(stale_data), encoding="utf-8")
        stub4 = _StubHttpClient(status_code=200, text=SAMPLE_GOOGLE_PRICING_MD)
        PricingRegistry(
            pricing_config=PricingConfig(auto_fetch_online=True, cache_ttl_hours=24.0),
            cache_path=cache_file,
            http_client=stub4,
        )
        assert stub4.calls == 1

    def test_graceful_offline_fallback_never_raises(self, tmp_path: Path) -> None:
        # Even with auto_fetch_online=True and offline network blocker active, fallback works!
        reg = PricingRegistry(
            pricing_config=PricingConfig(auto_fetch_online=True),
            cache_path=tmp_path / "offline_cache.json",
        )
        assert reg.source == "snapshot"
        rate = reg.resolve_rate("gemini-4-neon")
        assert rate.rates.input_per_1m_usd == pytest.approx(3.00)

        # Also handles HTTP 503 cleanly
        failing_stub = _StubHttpClient(status_code=503, text="Service Unavailable")
        reg2 = PricingRegistry(
            pricing_config=PricingConfig(auto_fetch_online=True),
            cache_path=tmp_path / "offline_cache2.json",
            http_client=failing_stub,
        )
        assert reg2.resolve_rate("lyria-3.5").rates.per_track_usd == pytest.approx(0.08)

    def test_outdated_cache_without_parser_version_is_invalidated(self, tmp_path: Path) -> None:
        stale_cache = tmp_path / "stale_v1_cache.json"
        stale_cache.write_text(
            json.dumps(
                {
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                    "grounding_search_per_1k_usd": 35.0,
                    "models": {"gemini-4-neon": {"schedules": []}},
                }
            ),
            encoding="utf-8",
        )
        reg = PricingRegistry(
            pricing_config=PricingConfig(auto_fetch_online=False),
            cache_path=stale_cache,
        )
        assert reg.source == "snapshot"
        assert reg.get_grounding_search_per_1k_usd() == pytest.approx(14.0)
        assert reg.get_grounding_free_monthly_queries() == 5000


class TestRunCostLedgerAndPlugin:
    """Verify full modality accounting, post-success video billing, isolation, and ADK plugin."""

    def test_full_itemized_accounting_across_all_modalities(self, tmp_path: Path) -> None:
        pricing = PricingRegistry(
            pricing_config=PricingConfig(auto_fetch_online=False),
            cache_path=tmp_path / "cache.json",
        )
        ledger = RunCostLedger(
            run_id="run_itemized",
            pricing_registry=pricing,
            budget_config=BudgetConfig(warn_at_usd=3.0, max_run_usd=8.0, enforce_hard_cap=False),
            as_of=date(2026, 12, 26),
        )

        # 1. LLM call with prompt, cached, tool_use_prompt, output, thoughts, and 2 grounding queries
        usage = SimpleNamespace(
            prompt_token_count=100_000,
            cached_content_token_count=40_000,  # 60k uncached @ $3/1M + 40k cached @ $0.15/1M
            tool_use_prompt_token_count=10_000,  # 10k @ $3/1M
            candidates_token_count=20_000,  # 20k @ $15/1M
            thoughts_token_count=30_000,  # 30k @ $15/1M
        )
        grounding = SimpleNamespace(web_search_queries=["shivaji fort", "raigad architecture"])
        llm_ev = ledger.record_llm_usage(
            model_id="gemini-4-neon",
            usage_metadata=usage,
            grounding_metadata=grounding,
            agent_name="StoryArchitect",
            scene_id="scene_01",
        )
        expected_llm = (
            (60_000 / 1e6) * 3.0
            + (40_000 / 1e6) * 0.15
            + (10_000 / 1e6) * 3.0
            + (20_000 / 1e6) * 15.0
            + (30_000 / 1e6) * 15.0
            + (2 / 1000.0) * 14.0
        )
        assert llm_ev.cost_usd == pytest.approx(expected_llm)

        # 2. Image generation (2K Standard)
        img_ev = ledger.record_image_generation(
            model_id="gemini-nano-banana-3",
            count=2,
            resolution="2K",
            agent_name="SceneProducer",
            scene_id="scene_01",
            subscene_id="scene_01_sub_01",
        )
        assert img_ev.cost_usd == pytest.approx(2 * 0.0504)

        # 3. TTS (Dec 2026 rate: $0.00015/s)
        tts_ev = ledger.record_tts(
            model_id="gemini-3.8-flash-lite-tts",
            audio_seconds=60.0,
            agent_name="SceneProducer",
            scene_id="scene_01",
        )
        assert tts_ev.cost_usd == pytest.approx(60.0 * 0.00015)

        # 4. Transcribe
        tr_ev = ledger.record_transcribe(
            model_id="gemini-transcribe-1",
            audio_seconds=60.0,
            agent_name="AVSyncAgent",
            scene_id="scene_01",
        )
        assert tr_ev.cost_usd == pytest.approx(60.0 * 0.00005333)

        # 5. Video generation — FAILED call must incur $0.00; SUCCEEDED call bills exact 360p rate
        failed_vid = ledger.record_video_generation(
            model_id="gemini-omni-1.2-flash",
            duration_seconds=5.0,
            resolution="360p",
            succeeded=False,
            agent_name="SceneProducer",
            scene_id="scene_01",
            subscene_id="scene_01_sub_02",
        )
        assert failed_vid is None

        ok_vid = ledger.record_video_generation(
            model_id="gemini-omni-1.2-flash",
            duration_seconds=5.0,
            resolution="360p",
            succeeded=True,
            agent_name="SceneProducer",
            scene_id="scene_01",
            subscene_id="scene_01_sub_02",
        )
        assert ok_vid is not None
        assert ok_vid.cost_usd == pytest.approx(5.0 * 0.023172)

        # 6. Lyria BGM (post-success only)
        assert ledger.record_bgm("lyria-3.5", tracks=1, succeeded=False) is None
        bgm_ev = ledger.record_bgm("lyria-3.5", tracks=1, succeeded=True, agent_name="AVSyncAgent")
        assert bgm_ev is not None and bgm_ev.cost_usd == pytest.approx(0.08)

        # 7. SAM 3 Cloud Run GPU seconds + Free Ref Search ($0.00)
        sam_ev = ledger.record_sam3_gpu(
            gpu_seconds=10.0,
            calls=4,
            agent_name="SceneProducer",
            scene_id="scene_01",
            subscene_id="scene_01_sub_01",
        )
        assert sam_ev.cost_usd == pytest.approx(10.0 * 0.00034)
        free_ev = ledger.record_free_search(count=3, provider="ddgs", agent_name="SceneProducer")
        assert free_ev.cost_usd == 0.0

        report = ledger.build_cost_report(video_duration_seconds=120.0)
        expected_total = (
            expected_llm
            + img_ev.cost_usd
            + tts_ev.cost_usd
            + tr_ev.cost_usd
            + ok_vid.cost_usd
            + bgm_ev.cost_usd
            + sam_ev.cost_usd
        )
        assert report.total_cost_usd == pytest.approx(expected_total, abs=1e-5)
        assert report.usd_per_minute == pytest.approx(expected_total / 2.0, abs=1e-5)
        assert report.totals.thoughts_tokens == 30_000
        assert report.totals.cached_tokens == 40_000
        assert report.totals.tool_use_prompt_tokens == 10_000
        assert report.totals.grounding_queries == 2
        assert report.totals.images_generated == 2
        assert report.totals.video_seconds == pytest.approx(5.0)
        assert report.totals.bgm_tracks == 1
        assert report.totals.sam3_gpu_seconds == pytest.approx(10.0)
        assert report.totals.free_search_queries == 3

        assert "scene_01" in report.by_scene
        assert "scene_01_sub_01" in report.by_subscene
        assert "scene_01_sub_02" in report.by_subscene
        assert set(report.by_agent.keys()) == {"StoryArchitect", "SceneProducer", "AVSyncAgent"}
        assert {"llm", "image", "tts", "transcribe", "video", "bgm", "sam3_gpu", "search_free"} <= set(
            report.by_modality.keys()
        )
        # Verify grounding $14/1k + 5,000/mo free-tier allowance metadata in cost_report
        assert report.pricing_metadata["grounding_search_per_1k_usd"] == pytest.approx(14.0)
        assert report.pricing_metadata["grounding_free_monthly_queries"] == 5000
        assert report.pricing_metadata["grounding_queries_used"] == 2
        assert report.pricing_metadata["grounding_worst_case_paid_usd"] == pytest.approx(0.028)
        assert report.pricing_metadata["grounding_cost_within_free_tier_usd"] == 0.0
        assert report.pricing_metadata["total_cost_excluding_free_tier_grounding_usd"] == pytest.approx(
            expected_total - 0.028, abs=1e-5
        )
        summary_text = ledger.format_summary_report(video_duration_seconds=120.0)
        assert "5,000/mo free grounding tier" in summary_text

    def test_nano_banana_3_image_tokens_not_double_billed_and_modality_details(
        self, tmp_path: Path
    ) -> None:
        pricing = PricingRegistry(
            pricing_config=PricingConfig(auto_fetch_online=False),
            cache_path=tmp_path / "cache.json",
        )
        ledger = RunCostLedger(run_id="run_nb3_exact", pricing_registry=pricing)

        # Real Exp 2 SDK usage: candidates_token_count=1680 ARE the 2K image tokens (no details list)
        nb3_usage = SimpleNamespace(
            prompt_token_count=490,
            candidates_token_count=1680,
            thoughts_token_count=2480,
        )
        ev_grid = ledger.record_image_generation(
            model_id="gemini-nano-banana-3",
            count=1,
            resolution="2K",
            usage_metadata=nb3_usage,
        )
        expected_grid = (490 / 1e6) * 1.50 + 0.0504 + (2480 / 1e6) * 7.50
        assert ev_grid.cost_usd == pytest.approx(expected_grid, abs=1e-7)
        assert ev_grid.breakdown_usd["output"] == 0.0
        assert ev_grid.breakdown_usd["image"] == pytest.approx(0.0504)
        assert ev_grid.breakdown_usd["thoughts"] == pytest.approx((2480 / 1e6) * 7.50)

        # Real REST camelCase usage with candidatesTokensDetails: 1520 total - 1120 IMAGE = 400 text tokens
        svg_usage = {
            "promptTokenCount": 26,
            "candidatesTokenCount": 1520,
            "candidatesTokensDetails": [{"modality": "IMAGE", "tokenCount": 1120}],
            "thoughtsTokenCount": 3241,
        }
        ev_svg = ledger.record_image_generation(
            model_id="gemini-nano-banana-3",
            count=1,
            resolution="1K",
            usage_metadata=svg_usage,
        )
        expected_svg = (26 / 1e6) * 1.50 + 0.0336 + (400 / 1e6) * 7.50 + (3241 / 1e6) * 7.50
        assert ev_svg.cost_usd == pytest.approx(expected_svg, abs=1e-7)
        assert ev_svg.output_tokens == 400
        assert ev_svg.thoughts_tokens == 3241

    def test_omni_interactions_api_usage_exact_exp3_cost(self, tmp_path: Path) -> None:
        pricing = PricingRegistry(
            pricing_config=PricingConfig(auto_fetch_online=False),
            cache_path=tmp_path / "cache.json",
        )
        ledger = RunCostLedger(run_id="run_omni_exact", pricing_registry=pricing)

        # Real Exp 3 Interactions API usage from Phase-0 spike -> exact $0.121734
        omni_usage = {
            "input_tokens_by_modality": [
                {"modality": "image", "tokens": 1100},
                {"modality": "text", "tokens": 86},
            ],
            "output_tokens_by_modality": [
                {"modality": "video", "tokens": 9655},
            ],
            "total_cached_tokens": 0,
            "total_input_tokens": 1186,
            "total_output_tokens": 9655,
            "total_thought_tokens": 455,
            "total_tokens": 11296,
            "total_tool_use_tokens": 0,
        }
        ev_video = ledger.record_video_generation(
            model_id="gemini-omni-1.2-flash",
            duration_seconds=5.03,
            resolution="360p",
            succeeded=True,
            usage_metadata=omni_usage,
            agent_name="SceneProducer",
            scene_id="scene_01",
            subscene_id="scene_01_sub_04",
        )
        assert ev_video is not None
        assert ev_video.prompt_tokens == 1186
        assert ev_video.output_tokens == 9655
        assert ev_video.thoughts_tokens == 455
        assert ev_video.cost_usd == pytest.approx(0.121734, abs=1e-6)
        assert ev_video.breakdown_usd["input"] == pytest.approx(0.001779, abs=1e-6)
        assert ev_video.breakdown_usd["video"] == pytest.approx(0.115860, abs=1e-6)
        assert ev_video.breakdown_usd["thoughts"] == pytest.approx(0.004095, abs=1e-6)
        assert ev_video.breakdown_usd["output"] == 0.0

    def test_soft_warning_without_artificial_hard_stop_and_optional_hard_cap(
        self, tmp_path: Path
    ) -> None:
        pricing = PricingRegistry(
            pricing_config=PricingConfig(auto_fetch_online=False),
            cache_path=tmp_path / "cache.json",
        )
        # Default production budget: warn at $3, no hard stop even past $3 or $1
        prod_ledger = RunCostLedger(
            run_id="run_prod",
            pricing_registry=pricing,
            budget_config=BudgetConfig(warn_at_usd=3.00, max_run_usd=8.00, enforce_hard_cap=False),
        )
        prod_ledger.record_llm_usage("gemini-4-neon", output_tokens=250_000)  # $3.75
        status = prod_ledger.check_budget(raise_on_hard_cap=True)
        assert status.warning_triggered is True
        assert status.hard_cap_exceeded is False

        # Hard cap enforced when explicitly enabled
        capped_ledger = RunCostLedger(
            run_id="run_capped",
            pricing_registry=pricing,
            budget_config=BudgetConfig(warn_at_usd=0.50, max_run_usd=1.00, enforce_hard_cap=True),
        )
        capped_ledger.record_llm_usage("gemini-4-neon", output_tokens=100_000)  # $1.50
        with pytest.raises(BudgetExceededError):
            capped_ledger.check_budget(raise_on_hard_cap=True)

    @pytest.mark.asyncio
    async def test_concurrent_runs_have_zero_singleton_crosstalk(self, tmp_path: Path) -> None:
        pricing = PricingRegistry(
            pricing_config=PricingConfig(auto_fetch_online=False),
            cache_path=tmp_path / "cache.json",
        )
        ctx_a = create_run_context(
            run_id="run_alpha",
            output_dir=tmp_path / "alpha",
            config=StoryboardConfig(),
            pricing_registry=pricing,
        )
        ctx_b = create_run_context(
            run_id="run_beta",
            output_dir=tmp_path / "beta",
            config=StoryboardConfig(),
            pricing_registry=pricing,
        )

        async def _run_job(ctx: Any, images: int, scene_tag: str) -> None:
            async with run_context_scope(ctx):
                async with attribution_scope(scene_id=scene_tag, agent_name=f"agent_{scene_tag}"):
                    # Legacy global tracker shim MUST route cleanly to the isolated contextvar ledger!
                    legacy_tracker.record_image(images, resolution="2K")
                    await asyncio.sleep(0.01)
                    # ThreadPoolExecutor helper also inherits active contextvar ledger
                    def _record_in_worker() -> None:
                        from core.cost_engine import get_current_ledger

                        active = get_current_ledger()
                        assert active is ctx.ledger
                        active.record_sam3_gpu(2.0)

                    with ThreadPoolExecutor(max_workers=1) as pool:
                        fut = submit_in_current_context(pool, _record_in_worker)
                        fut.result()

        await asyncio.gather(
            _run_job(ctx_a, 1, "scene_a"),
            _run_job(ctx_b, 4, "scene_b"),
        )

        report_a = ctx_a.ledger.build_cost_report()
        report_b = ctx_b.ledger.build_cost_report()
        assert report_a.totals.images_generated == 1
        assert report_b.totals.images_generated == 4
        assert list(report_a.by_scene.keys()) == ["scene_a"]
        assert list(report_b.by_scene.keys()) == ["scene_b"]
        assert report_a.totals.sam3_gpu_seconds == pytest.approx(2.0)
        assert report_b.totals.sam3_gpu_seconds == pytest.approx(2.0)

    @pytest.mark.asyncio
    async def test_adk_cost_tracking_plugin_lifecycle(self, tmp_path: Path) -> None:
        pricing = PricingRegistry(
            pricing_config=PricingConfig(auto_fetch_online=False),
            cache_path=tmp_path / "cache.json",
        )
        ctx = create_run_context(
            run_id="run_adk_plugin",
            output_dir=tmp_path / "adk_run",
            config=StoryboardConfig(),
            pricing_registry=pricing,
        )
        plugin = ctx.create_cost_plugin(auto_persist=True)
        assert isinstance(plugin, BasePlugin)
        assert isinstance(plugin, CostTrackingPlugin)

        cb_ctx = SimpleNamespace(
            invocation_id="inv_42",
            agent_name="StoryArchitectAgent",
            state={"current_scene_id": "scene_01", "current_subscene_id": "scene_01_sub_01"},
        )
        req = SimpleNamespace(model="gemini-4-neon")

        await plugin.before_model_callback(callback_context=cb_ctx, llm_request=req)

        # Partial streaming chunk must NOT be double-counted
        partial_resp = SimpleNamespace(
            partial=True,
            model_version="gemini-4-neon",
            usage_metadata=SimpleNamespace(prompt_token_count=999_999, candidates_token_count=999_999),
            grounding_metadata=None,
        )
        await plugin.after_model_callback(callback_context=cb_ctx, llm_response=partial_resp)
        assert ctx.ledger.total_cost_usd == 0.0

        # Final response records exact tokens & grounding
        final_resp = SimpleNamespace(
            partial=False,
            model_version="gemini-4-neon-001",
            usage_metadata=SimpleNamespace(
                prompt_token_count=50_000,
                cached_content_token_count=10_000,
                tool_use_prompt_token_count=5_000,
                candidates_token_count=4_000,
                thoughts_token_count=6_000,
            ),
            grounding_metadata=SimpleNamespace(web_search_queries=["whiteboard story"]),
        )
        await plugin.after_model_callback(callback_context=cb_ctx, llm_response=final_resp)

        # Model error must NOT bill anything
        await plugin.on_model_error_callback(
            callback_context=cb_ctx,
            llm_request=req,
            error=RuntimeError("transient error"),
        )

        # End of run persists cost_report.json atomically
        await plugin.after_run_callback(invocation_context=SimpleNamespace())
        assert ctx.cost_report_path.is_file()

        persisted = load_cost_report(ctx.cost_report_path)
        assert persisted.run_id == "run_adk_plugin"
        assert persisted.totals.prompt_tokens == 50_000
        assert persisted.totals.cached_tokens == 10_000
        assert persisted.totals.tool_use_prompt_tokens == 5_000
        assert persisted.totals.output_tokens == 4_000
        assert persisted.totals.thoughts_tokens == 6_000
        assert persisted.totals.grounding_queries == 1
        assert "StoryArchitectAgent" in persisted.by_agent
        assert "scene_01" in persisted.by_scene
        assert "scene_01_sub_01" in persisted.by_subscene

        # Verify hard cap enforcement inside before_model_callback
        ctx.ledger.budget_config = BudgetConfig(
            warn_at_usd=0.01,
            max_run_usd=0.05,
            enforce_hard_cap=True,
        )
        with pytest.raises(BudgetExceededError):
            await plugin.before_model_callback(callback_context=cb_ctx, llm_request=req)
