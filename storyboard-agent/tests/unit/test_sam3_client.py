"""Offline unit tests for Client-Optimized SAM 3 Segmentation Tool.

Verifies:
- gemini-4-helium explicitly capped at thinking_level="minimal", max_output_tokens=512,
  and response_mime_type="application/json" for 3-5 COARSE non-overlapping semantic
  drawing groups (strictly capped <= 5, background terms stripped).
- In-memory panel resize to <= 768px width + JPEG q=85 upload (never upscales).
- 45-minute in-memory Cloud Run Identity Token cache (eliminating repeated
  gcloud subprocess calls across panels + refreshing on expiry or 401/403).
- Pooled requests.Session + ThreadPoolExecutor(max_workers=3) concurrency +
  Cloud Run GPU wall-clock seconds recording into RunCostLedger.
- Collision-free JSON filenames inside work_dir (never int(time.time())).
- Clean disabled / unreachable fallback returning None (ZERO OpenCV contour hacks).

ZERO live API or Cloud Run calls ($0.00 spend).
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import requests
from PIL import Image

from tools.segmentation_tool import (
    CloudRunTokenCache,
    identify_coarse_drawing_groups,
    prepare_sam_upload_jpeg,
    reset_global_sam_semaphore,
    segment_panel,
    segment_panel_with_groups,
    segmentation_tool_fn,
)


def _create_panel_png(path: Path, width: int = 1920, height: int = 1080, mode: str = "RGBA") -> Path:
    img = Image.new(mode, (width, height), (255, 255, 255, 255) if mode == "RGBA" else (255, 255, 255))
    img.save(str(path), format="PNG")
    return path


def _fake_mask_b64(width: int = 128, height: int = 72) -> str:
    mask = Image.new("L", (width, height), 255)
    buf = io.BytesIO()
    mask.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _fake_gemini_groups_response(groups: List[str]) -> MagicMock:
    resp = MagicMock()
    resp.text = json.dumps(groups)
    resp.usage_metadata = SimpleNamespace(
        prompt_token_count=850,
        candidates_token_count=60,
        thoughts_token_count=45,
        cached_content_token_count=0,
        tool_use_prompt_token_count=0,
        total_token_count=955,
    )
    return resp


# ---------------------------------------------------------------------------
# 1. In-Memory Resize <= 768px + JPEG q=85 Upload Preparation
# ---------------------------------------------------------------------------

def test_prepare_sam_upload_jpeg_downscales_wide_rgba_and_preserves_small_panels(tmp_path: Path) -> None:
    wide_panel = _create_panel_png(tmp_path / "panel_1080p.png", width=1920, height=1080, mode="RGBA")
    jpeg_bytes, upload_size, orig_size = prepare_sam_upload_jpeg(str(wide_panel), max_width=768, quality=85)

    assert orig_size == (1920, 1080)
    assert upload_size == (768, 432)
    with Image.open(io.BytesIO(jpeg_bytes)) as decoded:
        assert decoded.format == "JPEG"
        assert decoded.mode == "RGB"
        assert decoded.size == (768, 432)

    # Panel already <= 768px must NOT be upscaled
    small_panel = _create_panel_png(tmp_path / "panel_small.png", width=640, height=360, mode="RGB")
    _, small_upload_size, small_orig_size = prepare_sam_upload_jpeg(str(small_panel), max_width=768, quality=85)
    assert small_orig_size == (640, 360)
    assert small_upload_size == (640, 360)


# ---------------------------------------------------------------------------
# 2. Coarse 3-5 Semantic Drawing Groups via gemini-4-helium (minimal, 512 tok)
# ---------------------------------------------------------------------------

def test_identify_coarse_drawing_groups_uses_helium_minimal_and_caps_at_5(tmp_path: Path) -> None:
    panel = _create_panel_png(tmp_path / "panel.png", width=1280, height=720)
    mock_client = MagicMock()
    # Model tries to return 8 noisy labels + background + duplicate
    mock_client.models.generate_content.return_value = _fake_gemini_groups_response(
        [
            "whiteboard",
            "Left warrior on horseback",
            "left warrior on horseback",
            "Central fortress archway",
            "Right advisor holding scroll",
            "Top banner title",
            "Cannon crew foreground",
            "Extra tiny detail 6",
            "Extra tiny detail 7",
        ]
    )

    groups = identify_coarse_drawing_groups(str(panel), client=mock_client)

    assert len(groups) == 5
    assert "whiteboard" not in [g.lower() for g in groups]
    assert groups == [
        "Left warrior on horseback",
        "Central fortress archway",
        "Right advisor holding scroll",
        "Top banner title",
        "Cannon crew foreground",
    ]

    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-4-helium"
    gen_cfg = call_kwargs["config"]
    assert gen_cfg.response_mime_type == "application/json"
    assert gen_cfg.max_output_tokens == 512
    thinking_cfg = gen_cfg.thinking_config
    assert thinking_cfg is not None
    assert str(thinking_cfg.thinking_level).lower().endswith("minimal")


def test_sam3_group_identifier_passes_minimal_thinking_and_512_max_tokens_to_registry(
    tmp_path: Path,
) -> None:
    """Explicitly verifies thinking_level='minimal' & max_output_tokens=512 reach ModelCapabilityRegistry."""
    from core.model_registry import get_model_registry

    panel = _create_panel_png(tmp_path / "panel_cap.png", width=1280, height=720)
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _fake_gemini_groups_response(
        ["Merchant", "Currency chart", "Gold coin"]
    )

    # Even when active config sets vision_qa_thinking_level="medium", sam3_group_identifier stays "minimal"
    fake_cfg = SimpleNamespace(
        models=SimpleNamespace(
            vision_qa="gemini-4-helium",
            vision_qa_thinking_level="medium",
            subagent="gemini-4-helium",
            subagent_thinking_level="medium",
        )
    )

    registry = get_model_registry()
    with (
        patch("core.run_context.get_current_config", return_value=fake_cfg),
        patch.object(
            registry,
            "build_generate_content_config",
            wraps=registry.build_generate_content_config,
        ) as spy_build_cfg,
    ):
        groups = identify_coarse_drawing_groups(str(panel), client=mock_client)

    assert groups == ["Merchant", "Currency chart", "Gold coin"]
    spy_build_cfg.assert_called_once_with(
        model_id="gemini-4-helium",
        thinking_level="minimal",
        max_output_tokens=512,
        response_mime_type="application/json",
    )
    gen_cfg = mock_client.models.generate_content.call_args.kwargs["config"]
    assert gen_cfg.max_output_tokens == 512
    assert gen_cfg.response_mime_type == "application/json"
    assert str(gen_cfg.thinking_config.thinking_level).lower().endswith("minimal")


# ---------------------------------------------------------------------------
# 3. 45-Minute Cloud Run Identity Token Cache
# ---------------------------------------------------------------------------

def test_cloud_run_token_cache_reuses_for_45_minutes_and_refreshes_on_expiry() -> None:
    now = [1000.0]
    cache = CloudRunTokenCache(ttl_seconds=45 * 60, clock=lambda: now[0])
    fetch_calls: List[str] = []

    def fake_fetcher(audience: str) -> str:
        fetch_calls.append(audience)
        return f"tok_{len(fetch_calls)}"

    aud = "https://sam3-app.run.app"

    tok1, hit1 = cache.get_token(aud, fetcher=fake_fetcher)
    assert tok1 == "tok_1" and hit1 is False

    # 10 minutes later -> cache hit (ZERO subprocess/ADC calls)
    now[0] += 600.0
    tok2, hit2 = cache.get_token(aud, fetcher=fake_fetcher)
    assert tok2 == "tok_1" and hit2 is True

    # 44 minutes total -> still cache hit
    now[0] += 2040.0
    tok3, hit3 = cache.get_token(aud, fetcher=fake_fetcher)
    assert tok3 == "tok_1" and hit3 is True
    assert len(fetch_calls) == 1

    # Past 45 minutes -> automatic refresh!
    now[0] += 120.0
    tok4, hit4 = cache.get_token(aud, fetcher=fake_fetcher)
    assert tok4 == "tok_2" and hit4 is False
    assert len(fetch_calls) == 2


# ---------------------------------------------------------------------------
# 4. Concurrent Pooled POSTs, Collision-Free Output, Token Retry & GPU Ledger
# ---------------------------------------------------------------------------

def test_segment_panel_concurrent_upload_token_reuse_and_collision_free_files(tmp_path: Path) -> None:
    panel = _create_panel_png(tmp_path / "scene1_panel1.png", width=1280, height=720)
    work_dir = tmp_path / "work"

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _fake_gemini_groups_response(
        ["Warrior on horse", "Fortress gate", "Title banner", "Rocket battery"]
    )

    posted_prompts: List[str] = []
    uploaded_payload_sizes: List[tuple[int, int]] = []

    session = MagicMock(spec=requests.Session)

    def fake_post(
        url: str,
        files: Dict[str, Any],
        data: Dict[str, str],
        headers: Dict[str, str],
        timeout: float,
    ) -> MagicMock:
        _ = (url, timeout)
        assert headers.get("Authorization") == "Bearer cached-id-token"
        posted_prompts.append(data["prompt"])
        _, raw_jpeg, mime = files["file"]
        assert mime == "image/jpeg"
        with Image.open(io.BytesIO(raw_jpeg)) as img:
            uploaded_payload_sizes.append(img.size)
        resp = MagicMock(spec=requests.Response)
        resp.status_code = 200
        resp.json.return_value = {
            "boxes": [[10, 10, 200, 200]],
            "scores": [0.95],
            "masks_base64": [_fake_mask_b64()],
        }
        return resp

    session.post.side_effect = fake_post

    now = [500.0]
    cache = CloudRunTokenCache(ttl_seconds=45 * 60, clock=lambda: now[0])
    token_fetcher = MagicMock(return_value="cached-id-token")

    with patch("tools.segmentation_tool._record_sam_gpu_seconds") as mock_gpu_record:
        res1 = segment_panel(
            image_path=str(panel),
            output_dir=str(work_dir),
            enable_sam=True,
            sam_api_url="https://sam3.example.run.app/predict",
            client=mock_client,
            session=session,
            token_cache=cache,
            token_fetcher=token_fetcher,
        )
        res2 = segment_panel(
            image_path=str(panel),
            output_dir=str(work_dir),
            enable_sam=True,
            sam_api_url="https://sam3.example.run.app/predict",
            client=mock_client,
            session=session,
            token_cache=cache,
            token_fetcher=token_fetcher,
        )

    assert res1.status == "success" and res2.status == "success"
    assert res1.json_path is not None and res2.json_path is not None
    # Collision-free filenames inside work_dir!
    assert res1.json_path != res2.json_path
    assert Path(res1.json_path).parent == work_dir
    assert Path(res2.json_path).parent == work_dir
    assert os.path.isfile(res1.json_path) and os.path.isfile(res2.json_path)

    # Token fetched ONLY ONCE across both panels!
    assert token_fetcher.call_count == 1
    assert res1.token_cache_hit is False
    assert res2.token_cache_hit is True

    # Uploaded image was downscaled to 768x432 JPEG
    assert all(sz == (768, 432) for sz in uploaded_payload_sizes)
    assert len(posted_prompts) == 8  # 4 coarse groups x 2 panels
    assert mock_gpu_record.call_count == 2

    # Output JSON matches draw_animation.py schema cleanly
    payload = json.loads(Path(res1.json_path).read_text(encoding="utf-8"))
    assert payload["objects"] == ["Warrior on horse", "Fortress gate", "Title banner", "Rocket battery"]
    assert payload["upload_size"] == [768, 432]
    assert len(payload["segmentations"]["Warrior on horse"]["masks_base64"]) == 1


def test_segment_panel_refreshes_token_once_on_401(tmp_path: Path) -> None:
    panel = _create_panel_png(tmp_path / "p.png", width=1024, height=576)
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _fake_gemini_groups_response(["Main character"])

    tokens = iter(["expired-token", "fresh-token"])
    cache = CloudRunTokenCache(ttl_seconds=2700)
    session = MagicMock(spec=requests.Session)

    def fake_post(_url: str, headers: Dict[str, str], **_kwargs: Any) -> MagicMock:
        resp = MagicMock(spec=requests.Response)
        if headers.get("Authorization") == "Bearer expired-token":
            resp.status_code = 401
            return resp
        resp.status_code = 200
        resp.json.return_value = {"masks_base64": [_fake_mask_b64()]}
        return resp

    session.post.side_effect = fake_post

    res = segment_panel(
        image_path=str(panel),
        output_dir=str(tmp_path / "work"),
        enable_sam=True,
        sam_api_url="https://sam3.example.run.app/predict",
        client=mock_client,
        session=session,
        token_cache=cache,
        token_fetcher=lambda _aud: next(tokens),
    )

    assert res.status == "success"
    assert res.json_path is not None
    assert session.post.call_count == 2


# ---------------------------------------------------------------------------
# 5. Clean Disabled & Unreachable Fallbacks (ZERO OpenCV Contour Hacks!)
# ---------------------------------------------------------------------------

def test_segment_panel_disabled_skips_vision_and_cloud_run_completely(tmp_path: Path) -> None:
    panel = _create_panel_png(tmp_path / "p.png")
    mock_client = MagicMock()
    session = MagicMock(spec=requests.Session)

    res = segment_panel(
        image_path=str(panel),
        output_dir=str(tmp_path / "work"),
        enable_sam=False,
        sam_api_url="https://sam3.example.run.app/predict",
        client=mock_client,
        session=session,
    )

    assert res.status == "disabled"
    assert res.json_path is None
    mock_client.models.generate_content.assert_not_called()
    session.post.assert_not_called()

    # Backward-compatible wrapper returns None for native single-pass draw
    assert segmentation_tool_fn(str(panel), output_dir=str(tmp_path / "work"), enable_sam=False) is None


def test_segment_panel_unreachable_endpoint_returns_clean_none_without_opencv_hack(tmp_path: Path) -> None:
    panel = _create_panel_png(tmp_path / "p.png")
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _fake_gemini_groups_response(
        ["Warrior", "Fortress", "Title"]
    )

    session = MagicMock(spec=requests.Session)
    session.post.side_effect = requests.ConnectionError("Cloud Run endpoint unreachable")

    with patch("tools.segmentation_tool._record_sam_gpu_seconds") as mock_gpu_record:
        res = segment_panel(
            image_path=str(panel),
            output_dir=str(tmp_path / "work"),
            enable_sam=True,
            sam_api_url="https://sam3.example.run.app/predict",
            client=mock_client,
            session=session,
            token_cache=CloudRunTokenCache(),
            token_fetcher=lambda _aud: "tok",
        )

    assert res.status == "unreachable"
    assert res.json_path is None
    assert res.masks_count == 0
    # Must NOT bill GPU seconds when endpoint was unreachable
    mock_gpu_record.assert_not_called()


def test_segment_panel_records_gpu_seconds_and_vision_tokens_in_run_cost_ledger(tmp_path: Path) -> None:
    from core.config import StoryboardConfig
    from core.pricing_registry import PricingRegistry
    from core.run_context import create_run_context, run_context_scope

    panel = _create_panel_png(tmp_path / "panel_ledger.png", width=1280, height=720)
    cfg = StoryboardConfig()
    cfg.pricing.auto_fetch_online = False
    cfg.sam.enabled = True
    cfg.sam.api_url = "https://sam3.example.run.app/predict"
    pricing = PricingRegistry(
        snapshot_path=Path("config/pricing_snapshot.json"),
        auto_fetch_online=False,
    )
    ctx = create_run_context(
        run_id="sam_ledger_test",
        output_dir=tmp_path / "run_out",
        config=cfg,
        pricing_registry=pricing,
    )

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _fake_gemini_groups_response(
        ["Warrior", "Fortress", "Title banner"]
    )
    session = MagicMock(spec=requests.Session)
    ok_resp = MagicMock(spec=requests.Response)
    ok_resp.status_code = 200
    ok_resp.json.return_value = {"masks_base64": [_fake_mask_b64()]}
    session.post.return_value = ok_resp

    # Advance monotonic clock slightly during POST so wall-clock GPU seconds > 0 deterministically
    ticks = iter([10.0, 11.25])
    with (
        run_context_scope(ctx),
        patch("tools.segmentation_tool.time.monotonic", side_effect=lambda: next(ticks, 11.25)),
    ):
        res = segment_panel(
            image_path=str(panel),
            client=mock_client,
            session=session,
            token_cache=CloudRunTokenCache(clock=lambda: 100.0),
            token_fetcher=lambda _aud: "tok",
        )

    assert res.status == "success"
    assert res.json_path is not None
    assert Path(res.json_path).parent == ctx.work_dir
    assert res.gpu_wall_seconds == 1.25

    report = ctx.ledger.build_cost_report()
    assert report.totals.sam3_gpu_seconds == 1.25
    assert report.totals.prompt_tokens == 850
    assert report.totals.thoughts_tokens == 45
    assert "sam3_gpu" in report.by_modality
    assert report.total_cost_usd > 0.0


def test_segment_panel_honors_configured_timeout_and_token_cache_minutes(tmp_path: Path) -> None:
    from core.config import StoryboardConfig
    from core.pricing_registry import PricingRegistry
    from core.run_context import create_run_context, run_context_scope
    from tools import segmentation_tool

    panel = _create_panel_png(tmp_path / "cold_start_panel.png", width=1280, height=720)
    cfg = StoryboardConfig()
    cfg.pricing.auto_fetch_online = False
    cfg.sam.enabled = True
    cfg.sam.api_url = "https://sam3.coldstart.run.app/predict"
    cfg.sam.timeout_seconds = 75
    cfg.sam.token_cache_minutes = 15

    pricing = PricingRegistry(
        snapshot_path=Path("config/pricing_snapshot.json"),
        auto_fetch_online=False,
    )
    ctx = create_run_context(
        run_id="sam_timeout_cfg_test",
        output_dir=tmp_path / "run_out",
        config=cfg,
        pricing_registry=pricing,
    )

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _fake_gemini_groups_response(["Fortress"])

    observed_timeouts: List[float] = []
    session = MagicMock(spec=requests.Session)

    def fake_post(_url: str, timeout: float, **_kwargs: Any) -> MagicMock:
        observed_timeouts.append(timeout)
        resp = MagicMock(spec=requests.Response)
        resp.status_code = 200
        resp.json.return_value = {"masks_base64": [_fake_mask_b64()]}
        return resp

    session.post.side_effect = fake_post

    now = [2000.0]
    fresh_default_cache = CloudRunTokenCache(ttl_seconds=45 * 60, clock=lambda: now[0])
    fetch_count = [0]

    def counting_fetcher(_aud: str) -> str:
        fetch_count[0] += 1
        return f"tok_{fetch_count[0]}"

    with (
        run_context_scope(ctx),
        patch.object(segmentation_tool, "_DEFAULT_TOKEN_CACHE", fresh_default_cache),
    ):
        # First call uses configured timeout=75.0 and caches token for 15 minutes (900s)
        res1 = segment_panel(
            image_path=str(panel),
            client=mock_client,
            session=session,
            token_fetcher=counting_fetcher,
        )
        # 10 minutes later -> still cached under 15-min TTL
        now[0] += 600.0
        res2 = segment_panel(
            image_path=str(panel),
            client=mock_client,
            session=session,
            token_fetcher=counting_fetcher,
        )
        # 6 more minutes later (16 min total > 15-min configured TTL) -> refreshes!
        now[0] += 360.0
        res3 = segment_panel(
            image_path=str(panel),
            client=mock_client,
            session=session,
            token_fetcher=counting_fetcher,
        )

    assert res1.status == "success" and res2.status == "success" and res3.status == "success"
    assert observed_timeouts == [75.0, 75.0, 75.0]
    assert res1.token_cache_hit is False
    assert res2.token_cache_hit is True
    assert res3.token_cache_hit is False
    assert fetch_count[0] == 2


# ---------------------------------------------------------------------------
# 6. Process-Wide Concurrency Semaphore & Transient 429/500/503 Retry Backoff
# ---------------------------------------------------------------------------

def test_process_wide_semaphore_caps_concurrent_posts_across_parallel_scenes(tmp_path: Path) -> None:
    """Two parallel scenes (each 4 prompts) must never exceed process-wide max_concurrency."""
    reset_global_sam_semaphore()
    panel1 = _create_panel_png(tmp_path / "scene1_panel.png", width=1280, height=720)
    panel2 = _create_panel_png(tmp_path / "scene2_panel.png", width=1280, height=720)

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _fake_gemini_groups_response(
        ["Group A", "Group B", "Group C", "Group D"]
    )

    state_lock = threading.Lock()
    in_flight = [0]
    peak_in_flight = [0]
    total_posts = [0]

    session = MagicMock(spec=requests.Session)

    def slow_post(_url: str, **_kwargs: Any) -> MagicMock:
        with state_lock:
            in_flight[0] += 1
            total_posts[0] += 1
            if in_flight[0] > peak_in_flight[0]:
                peak_in_flight[0] = in_flight[0]
        try:
            time.sleep(0.04)
            resp = MagicMock(spec=requests.Response)
            resp.status_code = 200
            resp.json.return_value = {"masks_base64": [_fake_mask_b64()]}
            return resp
        finally:
            with state_lock:
                in_flight[0] -= 1

    session.post.side_effect = slow_post

    fake_cfg = SimpleNamespace(
        sam=SimpleNamespace(
            enabled=True,
            api_url="https://sam3.parallel.run.app/predict",
            upload_max_dim=768,
            jpeg_quality=85,
            max_workers=3,
            max_concurrency=2,
            min_groups=3,
            max_groups=5,
            timeout_seconds=60,
            token_cache_minutes=45,
        ),
        models=SimpleNamespace(
            vision_qa="gemini-4-helium",
            vision_qa_thinking_level="medium",
        ),
    )

    shared_cache = CloudRunTokenCache(ttl_seconds=2700)

    def _run_scene(panel_path: Path, scene_dir: Path) -> Any:
        return segment_panel(
            image_path=str(panel_path),
            output_dir=str(scene_dir),
            client=mock_client,
            session=session,
            token_cache=shared_cache,
            token_fetcher=lambda _aud: "shared-tok",
            sleep_fn=lambda _d: None,
        )

    try:
        with (
            patch("core.run_context.get_current_config", return_value=fake_cfg),
            ThreadPoolExecutor(max_workers=2) as scene_pool,
        ):
            fut1 = scene_pool.submit(_run_scene, panel1, tmp_path / "scene1_work")
            fut2 = scene_pool.submit(_run_scene, panel2, tmp_path / "scene2_work")
            res1 = fut1.result()
            res2 = fut2.result()
    finally:
        reset_global_sam_semaphore()

    assert res1.status == "success" and res2.status == "success"
    assert total_posts[0] == 8  # 2 scenes x 4 prompts
    # Strict cross-thread concurrency cap: NEVER 2x3=6, capped cleanly at max_concurrency=2!
    assert peak_in_flight[0] <= 2
    assert peak_in_flight[0] == 2


def test_transient_503_429_500_jittered_retry_recovers_to_200(tmp_path: Path) -> None:
    """Single jittered backoff retry (~1.5s) recovers transient Cloud Run 503/429/500 responses."""
    panel = _create_panel_png(tmp_path / "warmup_panel.png", width=1280, height=720)
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _fake_gemini_groups_response(
        ["Aryabhata", "Gold zero", "Nalanda arch"]
    )

    attempts_by_prompt: Dict[str, int] = {}
    transient_codes = {"Aryabhata": 503, "Gold zero": 429, "Nalanda arch": 500}
    lock = threading.Lock()
    sleep_delays: List[float] = []

    session = MagicMock(spec=requests.Session)

    def flaky_post(_url: str, data: Dict[str, str], **_kwargs: Any) -> MagicMock:
        prompt = data["prompt"]
        with lock:
            attempts_by_prompt[prompt] = attempts_by_prompt.get(prompt, 0) + 1
            attempt_num = attempts_by_prompt[prompt]
        resp = MagicMock(spec=requests.Response)
        if attempt_num == 1:
            resp.status_code = transient_codes[prompt]
            return resp
        resp.status_code = 200
        resp.json.return_value = {"masks_base64": [_fake_mask_b64()]}
        return resp

    session.post.side_effect = flaky_post

    res = segment_panel(
        image_path=str(panel),
        output_dir=str(tmp_path / "work"),
        enable_sam=True,
        sam_api_url="https://sam3.warmup.run.app/predict",
        client=mock_client,
        session=session,
        token_cache=CloudRunTokenCache(ttl_seconds=2700),
        token_fetcher=lambda _aud: "tok",
        sleep_fn=sleep_delays.append,
    )

    assert res.status == "success"
    assert res.masks_count == 3
    assert session.post.call_count == 6  # 1 initial + 1 retry for each of the 3 prompts
    assert len(sleep_delays) == 3
    assert all(1.5 <= delay <= 1.85 for delay in sleep_delays)


def test_persistent_503_caps_at_single_retry_and_falls_back_cleanly(tmp_path: Path) -> None:
    """Persistent 503 stops after 1 retry and falls back cleanly with $0 GPU billed."""
    panel = _create_panel_png(tmp_path / "down_panel.png", width=1024, height=576)
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _fake_gemini_groups_response(["Subject"])

    sleep_delays: List[float] = []
    session = MagicMock(spec=requests.Session)
    resp_503 = MagicMock(spec=requests.Response)
    resp_503.status_code = 503
    session.post.return_value = resp_503

    with patch("tools.segmentation_tool._record_sam_gpu_seconds") as mock_gpu_record:
        res = segment_panel(
            image_path=str(panel),
            output_dir=str(tmp_path / "work"),
            enable_sam=True,
            sam_api_url="https://sam3.down.run.app/predict",
            client=mock_client,
            session=session,
            token_cache=CloudRunTokenCache(ttl_seconds=2700),
            token_fetcher=lambda _aud: "tok",
            sleep_fn=sleep_delays.append,
        )

    assert res.status == "unreachable"
    assert res.json_path is None
    assert session.post.call_count == 2  # initial attempt + strictly 1 retry
    assert len(sleep_delays) == 1
    assert 1.5 <= sleep_delays[0] <= 1.85
    mock_gpu_record.assert_not_called()


# ---------------------------------------------------------------------------
# 7. RV5 Non-LLM AGY Entrypoint: segment_panel_with_groups
# ---------------------------------------------------------------------------

def _regional_mask_b64(
    box: tuple[int, int, int, int],
    width: int = 128,
    height: int = 72,
) -> str:
    mask = Image.new("L", (width, height), 0)
    mask.paste(255, box)
    buf = io.BytesIO()
    mask.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_segment_panel_with_groups_zero_llm_calls_saves_metadata_and_rgba_cutouts(
    tmp_path: Path,
) -> None:
    """Caller/AGY-supplied semantic_groups run SAM 3 directly with 0 LLM calls + RGBA cutouts."""
    from core.config import StoryboardConfig
    from core.pricing_registry import PricingRegistry
    from core.run_context import create_run_context, run_context_scope

    panel_path = tmp_path / "panel_exchange.png"
    panel_img = Image.new("RGB", (1280, 720), (255, 255, 255))
    panel_img.paste((20, 90, 180), (120, 120, 460, 480))
    panel_img.paste((200, 130, 20), (740, 140, 1120, 520))
    panel_img.save(str(panel_path), format="PNG")

    cfg = StoryboardConfig()
    cfg.pricing.auto_fetch_online = False
    cfg.sam.enabled = True
    cfg.sam.api_url = "https://sam3.agy.run.app/predict"
    pricing = PricingRegistry(
        snapshot_path=Path("config/pricing_snapshot.json"),
        auto_fetch_online=False,
    )
    ctx = create_run_context(
        run_id="sam_groups_non_llm_test",
        output_dir=tmp_path / "run_out",
        config=cfg,
        pricing_registry=pricing,
    )

    masks_by_group = {
        "Central bank pillars": _regional_mask_b64((10, 10, 48, 52)),
        "Currency flow arrows": _regional_mask_b64((72, 12, 114, 56)),
        "Trader desk": _regional_mask_b64((52, 42, 68, 64)),
    }
    posted_groups: List[str] = []
    session = MagicMock(spec=requests.Session)

    def fake_post(_url: str, data: Dict[str, str], **_kwargs: Any) -> MagicMock:
        grp = data["prompt"]
        posted_groups.append(grp)
        resp = MagicMock(spec=requests.Response)
        resp.status_code = 200
        resp.json.return_value = {
            "masks_base64": [masks_by_group.get(grp, _regional_mask_b64((20, 20, 40, 40)))]
        }
        return resp

    session.post.side_effect = fake_post
    guard_client = MagicMock()
    guard_client.models.generate_content.side_effect = AssertionError("LLM must NOT be called!")
    ticks = iter([50.0, 50.85])

    out_dir = tmp_path / "seg_out"
    with (
        run_context_scope(ctx),
        patch("tools.utils.client", guard_client),
        patch(
            "tools.segmentation_tool.identify_coarse_drawing_groups",
            side_effect=AssertionError("sam3_group_identifier LLM must NOT run!"),
        ),
        patch("tools.segmentation_tool.time.monotonic", side_effect=lambda: next(ticks, 50.85)),
    ):
        res = segment_panel_with_groups(
            image_path=str(panel_path),
            semantic_groups=[
                "whiteboard",
                "Central bank pillars",
                "central bank pillars",
                "Currency flow arrows",
                "Trader desk",
                "Group 4",
                "Group 5",
                "Group 6 should be capped",
            ],
            output_dir=str(out_dir),
            config=cfg,
            scene_id="scene_1",
            subscene_id="part_1_sub_1",
            session=session,
            token_cache=CloudRunTokenCache(clock=lambda: 100.0),
            token_fetcher=lambda _aud: "tok-agy",
            sleep_fn=lambda _d: None,
        )

    assert res["status"] == "success"
    assert len(res["groups"]) == 5
    assert "whiteboard" not in [g.lower() for g in res["groups"]]
    assert "Group 6 should be capped" not in res["groups"]
    assert len(posted_groups) == 5

    # seg_metadata.json + RGBA cutouts saved cleanly
    assert os.path.isfile(res["seg_metadata_path"])
    assert os.path.basename(res["seg_metadata_path"]) == "seg_metadata.json"
    saved_meta = json.loads(Path(res["seg_metadata_path"]).read_text(encoding="utf-8"))
    assert saved_meta["status"] == "success"
    assert res["layers_mode"] == "sam_layers"
    assert len(res["layers"]) >= 2
    assert os.path.isfile(res["backdrop_path"])
    for layer in res["layers"]:
        assert os.path.isfile(layer["path"])
        with Image.open(layer["path"]) as cutout:
            assert cutout.mode == "RGBA"

    # Strictly ZERO LLM calls/tokens; GPU seconds recorded with scene attribution!
    guard_client.models.generate_content.assert_not_called()
    report = ctx.ledger.build_cost_report()
    assert report.totals.prompt_tokens == 0
    assert report.totals.output_tokens == 0
    assert report.totals.thoughts_tokens == 0
    assert report.totals.sam3_gpu_seconds == 0.85
    assert "scene_1" in report.by_scene
    assert "part_1_sub_1" in report.by_subscene


def test_segment_panel_with_groups_disabled_produces_single_layer_metadata(tmp_path: Path) -> None:
    from core.config import StoryboardConfig

    panel_path = _create_panel_png(tmp_path / "panel_disabled.png", width=1280, height=720)
    cfg = StoryboardConfig()
    cfg.sam.enabled = False
    session = MagicMock(spec=requests.Session)

    res = segment_panel_with_groups(
        image_path=str(panel_path),
        semantic_groups=["Hero", "Chart"],
        output_dir=str(tmp_path / "seg_disabled"),
        config=cfg,
        session=session,
    )

    assert res["status"] == "disabled"
    assert res["segmentation_json_path"] is None
    assert res["layers_mode"] == "single_layer"
    assert len(res["layers"]) == 1
    assert os.path.isfile(res["seg_metadata_path"])
    assert os.path.isfile(res["layers"][0]["path"])
    session.post.assert_not_called()
