"""Offline unit tests for tools/video_gen_provider.py ($0.00 spend)."""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional

import numpy as np
import pytest
from PIL import Image

from core.config import PricingConfig, StoryboardConfig
from core.pricing_registry import PricingRegistry
from core.run_context import VideoCallLimitExceededError, create_run_context, run_context_scope
from tools.video_gen_provider import (
    WHITEBOARD_360P_TO_720P_VF,
    DisabledVideoGenProvider,
    GeminiOmniVideoGenProvider,
    create_video_gen_provider,
    extract_video_first_frame,
    generate_subscene_motion_video,
    stitch_hand_draw_and_motion,
    upsample_whiteboard_360p_to_720p,
    video_gen_tool_fn,
)


def _make_panel_png(path: Path) -> Path:
    arr = np.full((720, 1280, 3), 255, dtype=np.uint8)
    arr[200:500, 400:880] = (30, 30, 30)
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def _make_sample_mp4(
    path: Path,
    width: int = 640,
    height: int = 360,
    duration_sec: float = 1.0,
    with_audio: bool = True,
    color: str = "white",
) -> Path:
    """Generates a tiny synthetic MP4 locally via FFmpeg (100% offline, fast)."""
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s={width}x{height}:d={duration_sec}:r=24",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_sec}"])
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
    if with_audio:
        cmd.extend(["-c:a", "aac", "-shortest"])
    cmd.append(str(path))
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return path


def _ffprobe_streams(video_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(video_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    return json.loads(res.stdout)


class _FakeInteractionsAPI:
    def __init__(self, responses: List[Any]) -> None:
        self._responses = list(responses)
        self.calls: List[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self._responses:
            raise RuntimeError("No fake interactions remaining")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _make_offline_pricing(tmp_path: Path) -> PricingRegistry:
    return PricingRegistry(
        pricing_config=PricingConfig(auto_fetch_online=False),
        cache_path=tmp_path / "pricing_cache.json",
    )


class TestVideoGenProvider:
    """Verify Disabled default, exact Omni 1.2 Flash contract, 360p/720p, <=1 guard, post-success billing."""

    def test_disabled_provider_incurs_zero_calls_and_zero_cost(self, tmp_path: Path) -> None:
        cfg = StoryboardConfig().with_overrides({"video_gen.enabled": False})
        assert cfg.video_gen.enabled is False

        provider = create_video_gen_provider(config=cfg)
        assert isinstance(provider, DisabledVideoGenProvider)

        panel = _make_panel_png(tmp_path / "panel.png")
        res = provider.generate_motion_video(str(panel), "Subtle motion", subscene_id="sub_1")
        assert res.status == "disabled"
        assert res.video_path is None
        assert res.cost_usd == 0.0
        assert video_gen_tool_fn(str(panel), "Subtle motion", config=cfg) is None

    def test_gemini_omni_360p_exact_contract_upsampler_audio_strip_and_exp3_cost(
        self, tmp_path: Path
    ) -> None:
        pricing = _make_offline_pricing(tmp_path)
        cfg = StoryboardConfig().with_overrides(
            {
                "video_gen.enabled": True,
                "video_gen.resolution": "360p",
                "video_gen.upscale_to_720p": True,
                "video_gen.duration_seconds": 5,
            }
        )
        ctx = create_run_context(
            run_id="run_omni_360p",
            output_dir=tmp_path / "run_omni_360p",
            config=cfg,
            pricing_registry=pricing,
        )

        panel = _make_panel_png(tmp_path / "panel.png")
        raw_360p = _make_sample_mp4(tmp_path / "raw_360p.mp4", 640, 360, duration_sec=1.0, with_audio=True)
        raw_b64 = base64.b64encode(raw_360p.read_bytes()).decode("ascii")

        # Exact Phase-0 Exp 3 Interactions API usage -> $0.121734
        omni_usage = {
            "total_input_tokens": 1186,
            "total_output_tokens": 9655,
            "total_thought_tokens": 455,
            "output_tokens_by_modality": [{"modality": "video", "tokens": 9655}],
        }
        fake_interaction = SimpleNamespace(
            id="inter_abc123",
            status="completed",
            output_video=SimpleNamespace(data=raw_b64, uri=None),
            usage=omni_usage,
        )
        fake_interactions = _FakeInteractionsAPI([fake_interaction])
        fake_client = SimpleNamespace(interactions=fake_interactions)

        with run_context_scope(ctx):
            res = generate_subscene_motion_video(
                panel_image_path=str(panel),
                motion_prompt="Rockets glide across sky",
                scene_id="scene_01",
                subscene_id="scene_01_sub_04",
                client=fake_client,
            )

        assert res.status == "success"
        assert res.upscaled_from_360p is True
        assert res.requested_resolution == "360p"
        assert res.output_resolution == "720p"
        assert res.video_path is not None and Path(res.video_path).is_file()
        assert Path(res.video_path).parent == ctx.work_dir.resolve()

        # Verify exact Phase-0 #9 Interactions API contract
        assert len(fake_interactions.calls) == 1
        call = fake_interactions.calls[0]
        assert call["model"] == "gemini-omni-1.2-flash"
        assert call["input"][0]["type"] == "image"
        assert call["input"][0]["mime_type"] == "image/png"
        assert call["input"][1]["type"] == "text"
        assert call["generation_config"] == {"video_config": {"task": "image_to_video"}}
        assert call["response_format"] == {
            "type": "video",
            "duration": "5s",
            "resolution": "360p",
            "aspect_ratio": "16:9",
            "delivery": "inline",
        }

        # Verify FFmpeg output is 1280x720 @ 25fps yuv420p with native audio stripped!
        probe = _ffprobe_streams(Path(res.video_path))
        v_streams = [s for s in probe["streams"] if s["codec_type"] == "video"]
        a_streams = [s for s in probe["streams"] if s["codec_type"] == "audio"]
        assert len(v_streams) == 1
        assert len(a_streams) == 0
        assert v_streams[0]["width"] == 1280
        assert v_streams[0]["height"] == 720
        assert v_streams[0]["pix_fmt"] == "yuv420p"
        assert v_streams[0]["r_frame_rate"] == "24/1"

        # Verify exact post-success Interactions cost accounting ($0.121734)
        assert res.cost_usd == pytest.approx(0.121734, abs=1e-6)
        report = ctx.ledger.build_cost_report()
        assert report.total_cost_usd == pytest.approx(0.121734, abs=1e-6)
        assert report.totals.thoughts_tokens == 455
        assert "scene_01_sub_04" in report.by_subscene

    def test_720p_mode_configurable_and_uses_720p_response_format(self, tmp_path: Path) -> None:
        pricing = _make_offline_pricing(tmp_path)
        cfg = StoryboardConfig().with_overrides(
            {"video_gen.enabled": True, "video_gen.resolution": "720p", "video_gen.duration_seconds": 8}
        )
        ctx = create_run_context(
            run_id="run_omni_720p",
            output_dir=tmp_path / "run_omni_720p",
            config=cfg,
            pricing_registry=pricing,
        )
        panel = _make_panel_png(tmp_path / "panel_720.png")
        raw_720p = _make_sample_mp4(tmp_path / "raw_720p.mp4", 1280, 720, duration_sec=0.8, with_audio=True)

        fake_interaction = SimpleNamespace(
            id="inter_720",
            status="completed",
            output_video=SimpleNamespace(data=raw_720p.read_bytes(), uri=None),
            usage=None,
        )
        fake_interactions = _FakeInteractionsAPI([fake_interaction])
        provider = create_video_gen_provider(config=cfg, client=SimpleNamespace(interactions=fake_interactions))
        assert isinstance(provider, GeminiOmniVideoGenProvider)

        with run_context_scope(ctx):
            res = provider.generate_motion_video(
                str(panel),
                "Gentle breeze",
                scene_id="scene_02",
                subscene_id="sub_1",
            )

        assert res.status == "success"
        assert res.requested_resolution == "720p"
        assert res.upscaled_from_360p is False
        assert fake_interactions.calls[0]["response_format"]["resolution"] == "720p"
        assert fake_interactions.calls[0]["response_format"]["duration"] == "8s"
        probe = _ffprobe_streams(Path(res.video_path))
        assert all(s["codec_type"] != "audio" for s in probe["streams"])

    def test_hard_max_1_call_per_subscene_guard_and_zero_cost_on_failure(
        self, tmp_path: Path
    ) -> None:
        pricing = _make_offline_pricing(tmp_path)
        cfg = StoryboardConfig().with_overrides({"video_gen.enabled": True})
        ctx = create_run_context(
            run_id="run_guard",
            output_dir=tmp_path / "run_guard",
            config=cfg,
            pricing_registry=pricing,
        )
        panel = _make_panel_png(tmp_path / "panel_guard.png")
        raw_360 = _make_sample_mp4(tmp_path / "raw.mp4", 640, 360, duration_sec=0.6, with_audio=False)
        ok_interaction = SimpleNamespace(
            id="inter_ok",
            status="completed",
            output_video=SimpleNamespace(data=raw_360.read_bytes(), uri=None),
            usage=None,
        )

        # 1st attempt fails -> $0.00 billed and quota NOT consumed; retry succeeds; 2nd post-success raises!
        fake_interactions = _FakeInteractionsAPI([RuntimeError("Transient 503"), ok_interaction])
        provider = GeminiOmniVideoGenProvider(config=cfg, client=SimpleNamespace(interactions=fake_interactions))

        with run_context_scope(ctx):
            failed = provider.generate_motion_video(
                str(panel), "Motion", scene_id="scene_1", subscene_id="sub_1"
            )
            assert failed.status == "error"
            assert failed.cost_usd == 0.0
            assert ctx.ledger.total_cost_usd == 0.0
            assert ctx.get_video_calls_for_subscene("scene_1:sub_1") == 0

            succeeded = provider.generate_motion_video(
                str(panel), "Motion", scene_id="scene_1", subscene_id="sub_1"
            )
            assert succeeded.status == "success"
            assert ctx.get_video_calls_for_subscene("scene_1:sub_1") == 1
            cost_after_first = ctx.ledger.total_cost_usd
            assert cost_after_first > 0.0

            # Hard guard: ANY 2nd attempt on the same sub-scene MUST raise VideoCallLimitExceededError!
            with pytest.raises(VideoCallLimitExceededError):
                provider.generate_motion_video(
                    str(panel), "Second attempt", scene_id="scene_1", subscene_id="sub_1"
                )

            assert len(fake_interactions.calls) == 2  # Never dispatched a 3rd API call!
            assert ctx.ledger.total_cost_usd == pytest.approx(cost_after_first)

    def test_upsampler_filter_chain_and_stitch_hand_draw_and_motion(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Verify exact Phase-0 #9 upsampling filter string is invoked
        captured_cmds: List[List[str]] = []
        real_run = subprocess.run

        def _spy_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(cmd, list) and cmd and cmd[0] == "ffmpeg":
                captured_cmds.append(cmd)
            check_flag = kwargs.pop("check", True)
            return real_run(cmd, *args, check=check_flag, **kwargs)

        raw_360 = _make_sample_mp4(tmp_path / "clip360.mp4", 640, 360, duration_sec=0.8, with_audio=True)
        draw_clip = _make_sample_mp4(tmp_path / "draw.mp4", 1280, 720, duration_sec=1.0, with_audio=False)

        monkeypatch.setattr("tools.video_gen_provider.subprocess.run", _spy_run)
        up_out = upsample_whiteboard_360p_to_720p(str(raw_360), str(tmp_path / "up720.mp4"))
        assert Path(up_out).is_file()
        assert any(WHITEBOARD_360P_TO_720P_VF in " ".join(c) for c in captured_cmds)
        assert any("-an" in c for c in captured_cmds)

        # Stitch hand-drawing clip + motion clip with 0.15s crossfade
        stitched = stitch_hand_draw_and_motion(
            draw_video_path=str(draw_clip),
            motion_video_path=up_out,
            output_path=str(tmp_path / "stitched.mp4"),
            crossfade_sec=0.15,
        )
        assert Path(stitched).is_file()
        probe = _ffprobe_streams(Path(stitched))
        v_stream: Optional[dict[str, Any]] = next(
            (s for s in probe["streams"] if s["codec_type"] == "video"), None
        )
        assert v_stream is not None
        assert v_stream["width"] == 1280
        assert v_stream["height"] == 720
        assert v_stream["pix_fmt"] == "yuv420p"
        dur = float(probe["format"]["duration"])
        # ~1.0s + ~0.8s - 0.15s crossfade ~= 1.65s
        assert 1.35 <= dur <= 1.90

    def test_extract_video_first_frame_and_seamless_zero_crossfade_stitch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pricing = _make_offline_pricing(tmp_path)
        ctx = create_run_context(
            run_id="run_frame0",
            output_dir=tmp_path / "run_frame0",
            config=StoryboardConfig(),
            pricing_registry=pricing,
        )
        motion_clip = _make_sample_mp4(
            tmp_path / "motion.mp4", 1280, 720, duration_sec=0.8, with_audio=False, color="red"
        )
        draw_clip = _make_sample_mp4(
            tmp_path / "draw.mp4", 1280, 720, duration_sec=0.8, with_audio=False, color="white"
        )

        # 1. Missing video returns None cleanly
        assert extract_video_first_frame(str(tmp_path / "missing.mp4")) is None

        # 2. Extract exact Frame #0 into active RunContext.work_dir with uuid8 filename
        with run_context_scope(ctx):
            frame0_a = extract_video_first_frame(str(motion_clip))
            frame0_b = extract_video_first_frame(str(motion_clip))

        assert frame0_a is not None and frame0_b is not None
        assert frame0_a != frame0_b
        assert Path(frame0_a).is_file()
        assert Path(frame0_a).parent == ctx.work_dir.resolve()

        with Image.open(frame0_a) as img:
            assert img.size == (1280, 720)
            arr = np.asarray(img.convert("RGB"))
            # Matches the solid red Frame #0 of motion_clip!
            assert float(np.mean(arr[:, :, 0])) > 200.0
            assert float(np.mean(arr[:, :, 1])) < 40.0

        # 3. Default crossfade_sec=0.0 uses direct normalized concat (zero blur / zero overlap drop)
        captured_cmds: List[List[str]] = []
        real_run = subprocess.run

        def _spy_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(cmd, list) and cmd and cmd[0] == "ffmpeg":
                captured_cmds.append(cmd)
            check_flag = kwargs.pop("check", True)
            return real_run(cmd, *args, check=check_flag, **kwargs)

        monkeypatch.setattr("tools.video_gen_provider.subprocess.run", _spy_run)
        seamless_out = stitch_hand_draw_and_motion(
            draw_video_path=str(draw_clip),
            motion_video_path=str(motion_clip),
            output_path=str(tmp_path / "seamless.mp4"),
        )
        assert Path(seamless_out).is_file()
        assert any("concat=n=2:v=1:a=0" in " ".join(c) for c in captured_cmds)
        assert not any("xfade=" in " ".join(c) for c in captured_cmds)
        probe = _ffprobe_streams(Path(seamless_out))
        assert float(probe["format"]["duration"]) == pytest.approx(1.6, abs=0.2)
