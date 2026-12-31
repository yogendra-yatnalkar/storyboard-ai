"""Offline RV7 unit tests for BACKLOG-05 BGM library selection and timed SVG overlays.

100% offline ($0.00 live API spend):
- Validates ``bgm_tool`` reusable library persistence, deterministic semantic
  matching (``choose_matching_library_track``), and ``select_or_generate_bgm``
  across ``disabled``, ``library_reused`` ($0), ``library_only``, ``always_generate``,
  and ``lyria_generated`` + auto-archive flows, plus ``adk_tools.generate_and_mix_bgm``.
- Validates ``text_overlay_tool`` ``save_svg_overlays_manifest`` /
  ``load_svg_overlays_manifest``, ``render_svg_callout_to_png`` (both Latin and
  Hindi/Devanagari HarfBuzz Unicode), and real FFmpeg ``composite_timed_svg_overlays``
  with pixel-level temporal verification before, during, between, and after overlay windows!
"""

from __future__ import annotations

import io
import json
import math
import struct
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
import pytest

from core.config import PricingConfig, StoryboardConfig
from core.pricing_registry import PricingRegistry
from core.run_context import create_run_context, run_context_scope
from tools import adk_tools, bgm_tool, text_overlay_tool, utils


# ---------------------------------------------------------------------------
# Offline Synthetic Media Helpers ($0.00)
# ---------------------------------------------------------------------------


def _make_wav_bytes(duration_sec: float = 1.2, sample_rate: int = 24000, freq_hz: float = 330.0) -> bytes:
    num_frames = int(round(duration_sec * sample_rate))
    buf = io.BytesIO()
    with wave.Wave_write(buf) as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        samples = bytearray()
        for i in range(num_frames):
            val = int(10000 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
            samples.extend(struct.pack("<h", val))
        wav_file.writeframes(bytes(samples))
    return buf.getvalue()


def _make_white_video(out_path: Path, duration_sec: float = 4.0, with_audio: bool = True) -> Path:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=white:s=1280x720:r=24:d={duration_sec:.2f}",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_sec:.2f}"])
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-shortest",
                str(out_path),
            ]
        )
    else:
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_path)])
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return out_path


def _extract_frame_rgb(video_path: Path, time_sec: float, out_png: Path) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-ss",
        f"{time_sec:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        str(out_png),
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    with Image.open(out_png) as img:
        return np.asarray(img.convert("RGB"), dtype=np.float32)


def _make_offline_ctx(tmp_path: Path, overrides: Optional[Dict[str, Any]] = None):
    cfg = StoryboardConfig(
        gemini_api_key="test-offline-rv7-key",
        pricing=PricingConfig(auto_fetch_online=False),
    )
    if overrides:
        cfg = cfg.with_overrides(overrides)
    pricing_reg = PricingRegistry(pricing_config=cfg.pricing, auto_fetch_online=False)
    return create_run_context(
        run_id="test_rv7_run",
        output_dir=tmp_path / "run_out",
        config=cfg,
        pricing_registry=pricing_reg,
    )


class _FakeLyriaClient:
    def __init__(self, wav_bytes: bytes) -> None:
        self.calls: List[Dict[str, Any]] = []
        self._wav_bytes = wav_bytes
        self.models = SimpleNamespace(generate_content=self._generate_content)

    def _generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=self._wav_bytes, mime_type="audio/wav"))]
        )


# ---------------------------------------------------------------------------
# 1. BACKLOG-05 Reusable BGM Library & Selector Tests
# ---------------------------------------------------------------------------


def test_bgm_library_save_load_and_semantic_matching(tmp_path: Path) -> None:
    lib_dir = tmp_path / "bgm_library"
    assert not bgm_tool.load_bgm_library(str(lib_dir))

    flute_wav = tmp_path / "flute_src.wav"
    flute_wav.write_bytes(_make_wav_bytes(duration_sec=1.5, freq_hz=261.6))
    cafe_wav = tmp_path / "cafe_src.wav"
    cafe_wav.write_bytes(_make_wav_bytes(duration_sec=2.0, freq_hz=329.6))

    saved_flute = bgm_tool.save_track_to_bgm_library(
        audio_path=str(flute_wav),
        title="Serene Devotional Flute",
        mood_prompt="Soft Indian classical bansuri flute and warm tanpura drone",
        tags=["devotional", "bansuri", "flute", "tanpura", "calm"],
        library_dir=str(lib_dir),
        model_id="lyria-3.5",
    )
    saved_cafe = bgm_tool.save_track_to_bgm_library(
        audio_path=str(cafe_wav),
        title="Playful Cafe Acoustic Guitar",
        mood_prompt="Warm upbeat acoustic guitar and felt Rhodes coffeehouse groove",
        tags=["playful", "acoustic", "guitar", "cafe", "rhodes"],
        library_dir=str(lib_dir),
        model_id="lyria-3.5",
    )

    loaded = bgm_tool.load_bgm_library(str(lib_dir))
    assert len(loaded) == 2
    assert {t["track_id"] for t in loaded} == {saved_flute["track_id"], saved_cafe["track_id"]}
    assert abs(saved_flute["duration_sec"] - 1.5) < 0.1

    # Strong semantic match hits the right library track ($0.00)
    match_flute = bgm_tool.choose_matching_library_track(
        "peaceful Indian bansuri flute devotional melody",
        library_dir=str(lib_dir),
        min_score=0.35,
    )
    assert match_flute is not None
    assert match_flute["track_id"] == saved_flute["track_id"]
    assert match_flute["match_score"] >= 0.50

    match_cafe = bgm_tool.choose_matching_library_track(
        "cheerful acoustic guitar coffeehouse storytelling",
        library_dir=str(lib_dir),
        min_score=0.35,
    )
    assert match_cafe is not None
    assert match_cafe["track_id"] == saved_cafe["track_id"]

    # Unrelated genre does NOT falsely match
    no_match = bgm_tool.choose_matching_library_track(
        "aggressive cyberpunk techno rave chase",
        library_dir=str(lib_dir),
        min_score=0.35,
    )
    assert no_match is None


def test_select_or_generate_bgm_modes_and_auto_archive(tmp_path: Path) -> None:
    lib_dir = tmp_path / "bgm_lib"
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    fake_client = _FakeLyriaClient(_make_wav_bytes(duration_sec=1.4))

    # 1. Disabled in config -> zero calls, source="disabled"
    ctx_off = _make_offline_ctx(tmp_path / "off", overrides={"bgm.enabled": False})
    with run_context_scope(ctx_off):
        res_off = bgm_tool.select_or_generate_bgm(
            mood_prompt="warm acoustic documentary guitar",
            output_dir=str(work_dir),
            library_dir=str(lib_dir),
            genai_client=fake_client,
        )
    assert res_off.source == "disabled"
    assert res_off.audio_path is None
    assert len(fake_client.calls) == 0

    # 2. Enabled + empty library + reuse_or_generate -> generates via Lyria and saves to library
    ctx_on = _make_offline_ctx(tmp_path / "on", overrides={"bgm.enabled": True})
    with run_context_scope(ctx_on):
        res_gen = bgm_tool.select_or_generate_bgm(
            mood_prompt="warm acoustic documentary guitar",
            output_dir=str(work_dir),
            library_dir=str(lib_dir),
            library_mode="reuse_or_generate",
            genai_client=fake_client,
        )
        assert res_gen.source == "lyria_generated"
        assert res_gen.audio_path is not None and Path(res_gen.audio_path).is_file()
        assert res_gen.track_id is not None
        assert len(fake_client.calls) == 1
        assert ctx_on.ledger.total_cost_usd == pytest.approx(0.08, abs=1e-6)

        # 3. Subsequent similar request reuses archived library track at $0.00 incremental cost!
        res_reuse = bgm_tool.select_or_generate_bgm(
            mood_prompt="gentle acoustic folk guitar documentary",
            output_dir=str(work_dir),
            library_dir=str(lib_dir),
            library_mode="reuse_or_generate",
            genai_client=fake_client,
        )
        assert res_reuse.source == "library_reused"
        assert res_reuse.track_id == res_gen.track_id
        assert res_reuse.audio_path is not None and Path(res_reuse.audio_path).is_file()
        assert len(fake_client.calls) == 1  # Strictly NO extra Lyria call!
        assert ctx_on.ledger.total_cost_usd == pytest.approx(0.08, abs=1e-6)

        # 4. library_only on unmatched mood -> source="failed", zero extra Lyria call
        res_lib_miss = bgm_tool.select_or_generate_bgm(
            mood_prompt="futuristic cyberpunk synthwave",
            output_dir=str(work_dir),
            library_dir=str(lib_dir),
            library_mode="library_only",
            genai_client=fake_client,
        )
        assert res_lib_miss.source == "failed"
        assert res_lib_miss.audio_path is None
        assert len(fake_client.calls) == 1

        # 5. always_generate bypasses library and calls Lyria again
        res_always = bgm_tool.select_or_generate_bgm(
            mood_prompt="warm acoustic documentary guitar",
            output_dir=str(work_dir),
            library_dir=str(lib_dir),
            library_mode="always_generate",
            genai_client=fake_client,
        )
        assert res_always.source == "lyria_generated"
        assert len(fake_client.calls) == 2


def test_adk_tools_generate_and_mix_bgm_reuses_library_track(tmp_path: Path) -> None:
    lib_dir = tmp_path / "adk_bgm_lib"
    src_wav = tmp_path / "calm_pad.wav"
    src_wav.write_bytes(_make_wav_bytes(duration_sec=1.2))
    saved = bgm_tool.save_track_to_bgm_library(
        audio_path=str(src_wav),
        title="Calm Explainer Piano",
        mood_prompt="calm thoughtful felt piano explainer",
        tags=["calm", "thoughtful", "piano", "explainer"],
        library_dir=str(lib_dir),
    )

    vid = _make_white_video(tmp_path / "clip.mp4", duration_sec=2.0, with_audio=True)
    out_mp4 = tmp_path / "clip_bgm.mp4"
    fake_tool_ctx = SimpleNamespace(state={}, agent_name="DirectorAgent")
    ctx = _make_offline_ctx(tmp_path, overrides={"bgm.enabled": True})

    with run_context_scope(ctx):
        raw_json = adk_tools.generate_and_mix_bgm(
            tool_context=fake_tool_ctx,
            video_path=str(vid),
            prompt="thoughtful calm piano explainer",
            output_path=str(out_mp4),
            library_dir=str(lib_dir),
            library_mode="reuse_or_generate",
        )

    parsed = json.loads(raw_json)
    assert parsed["status"] == "SUCCESS"
    assert parsed["source"] == "library_reused"
    assert parsed["track_id"] == saved["track_id"]
    assert Path(parsed["video_path"]).is_file()
    assert ctx.ledger.total_cost_usd == 0.0


# ---------------------------------------------------------------------------
# 2. RV7 Deferred Timed SVG Overlays & Devanagari Rendering Tests
# ---------------------------------------------------------------------------


def test_svg_overlays_manifest_roundtrip_and_devanagari_png_render(tmp_path: Path) -> None:
    manifest_path = tmp_path / "svg_overlays.json"
    assert not text_overlay_tool.load_svg_overlays_manifest(manifest_path)

    overlays = [
        {
            "overlay_id": "ov_1",
            "panel_id": "part_1_sub_1",
            "scene_number": 1,
            "subscene_number": 1,
            "start_sec": 0.4,
            "end_sec": 1.6,
            "title": "1 USD = ₹94 Today",
            "subtitle": "2010: ₹45 → Now: ₹94",
            "accent_hex": "#047857",
            "position": "top_left",
        },
        {
            "overlay_id": "ov_2",
            "panel_id": "part_1_sub_2",
            "scene_number": 1,
            "subscene_number": 2,
            "start_sec": 2.2,
            "end_sec": 3.5,
            "title": "विदेशी मुद्रा बाज़ार",
            "subtitle": "1 डॉलर = 94 रुपये",
            "accent_hex": "#D97706",
            "position": "top_right",
        },
    ]
    saved_path = text_overlay_tool.save_svg_overlays_manifest(overlays, manifest_path)
    assert saved_path == manifest_path and manifest_path.is_file()
    reloaded = text_overlay_tool.load_svg_overlays_manifest(manifest_path)
    assert len(reloaded) == 2
    assert reloaded[1]["title"] == "विदेशी मुद्रा बाज़ार"

    # Render Devanagari callout from structured fields -> produces both .svg and 1280x720 RGBA .png
    hi_svg = tmp_path / "overlays" / "hindi" / "ov_2.svg"
    hi_png = text_overlay_tool.render_svg_callout_to_png(
        svg_path=hi_svg,
        title="विदेशी मुद्रा बाज़ार",
        subtitle="1 डॉलर = 94 रुपये",
        accent_hex="#D97706",
        position="top_right",
        language="hindi",
    )
    assert Path(hi_png).is_file() and hi_svg.is_file()
    with Image.open(hi_png) as img:
        assert img.mode == "RGBA" and img.size == (1280, 720)
        rgba = np.asarray(img)
        # Top-right card has opaque pixels while bottom subtitle safe zone stays 100% transparent
        assert int(np.sum(rgba[:240, 600:, 3] > 200)) > 5000
        assert int(np.sum(rgba[560:, :, 3] > 10)) == 0

    # Also verify rendering directly from an existing Devanagari .svg file (standalone HarfBuzz path)
    re_rendered_png = tmp_path / "overlays" / "hindi" / "ov_2_from_svg.png"
    out_from_svg = text_overlay_tool.render_svg_callout_to_png(
        svg_path=hi_svg,
        output_png_path=re_rendered_png,
        language="hindi",
    )
    assert Path(out_from_svg).is_file()
    with Image.open(out_from_svg) as img2:
        assert img2.mode == "RGBA" and img2.size == (1280, 720)
        rgba2 = np.asarray(img2)
        assert int(np.sum(rgba2[:240, 600:, 3] > 200)) > 5000


def test_composite_timed_svg_overlays_real_ffmpeg_pixel_timing_and_skip_invalid(tmp_path: Path) -> None:
    """Single-pass FFmpeg timed overlay composites English + Hindi SVGs ONLY in their active time windows."""
    clean_vid = _make_white_video(tmp_path / "master_clean.mp4", duration_sec=4.0, with_audio=True)

    # Empty overlays -> returns original video_path immediately (zero re-encode)
    assert text_overlay_tool.composite_timed_svg_overlays(str(clean_vid), []) == str(clean_vid)

    overlays: List[Dict[str, Any]] = [
        # Invalid entry (end <= start) -> skipped gracefully
        {"overlay_id": "bad_time", "start_sec": 2.0, "end_sec": 1.0, "title": "Skip Me"},
        # Invalid entry (no title, no svg, no png) -> skipped gracefully
        {"overlay_id": "empty_item", "start_sec": 0.2, "end_sec": 0.8},
        # Valid Overlay 1: top-left [0.50s .. 1.60s] auto-rendered from structured title/subtitle
        {
            "overlay_id": "ov_en_1",
            "scene_number": 1,
            "subscene_number": 1,
            "start_sec": 0.50,
            "end_sec": 1.60,
            "title": "1 USD = 94 INR",
            "subtitle": "Exchange Rate Hook",
            "accent_hex": "#047857",
            "position": "top_left",
            "svg_path": str(tmp_path / "ov_en_1.svg"),
        },
        # Valid Overlay 2: top-right [2.30s .. 3.40s] Devanagari Hindi auto-rendered
        {
            "overlay_id": "ov_hi_2",
            "scene_number": 1,
            "subscene_number": 2,
            "start_sec": 2.30,
            "end_sec": 3.40,
            "title": "मुद्रा विनिमय दर",
            "subtitle": "सरल उदाहरण",
            "accent_hex": "#D97706",
            "position": "top_right",
            "svg_path": str(tmp_path / "ov_hi_2.svg"),
        },
    ]

    out_mp4 = tmp_path / "master_with_timed_overlays.mp4"
    result = text_overlay_tool.composite_timed_svg_overlays(
        video_path=str(clean_vid),
        overlays=overlays,
        output_path=str(out_mp4),
        fade_sec=0.15,
    )

    assert result is not None
    out_file = Path(result)
    assert out_file == out_mp4.resolve() and out_file.is_file()
    assert abs(utils.get_video_duration(out_file) - 4.0) < 0.20
    assert utils.has_audio_stream(out_file) is True
    # Sibling PNGs were auto-rendered cleanly
    assert (tmp_path / "ov_en_1.png").is_file()
    assert (tmp_path / "ov_hi_2.png").is_file()

    # Pixel-level temporal verification across all 5 intervals!
    def _ink_fraction(rgb: np.ndarray, region: str) -> float:
        roi = rgb[:240, :640] if region == "top_left" else rgb[:240, 640:]
        return float(np.mean(roi.mean(axis=2) < 220.0))

    f_before = _extract_frame_rgb(out_file, 0.15, tmp_path / "f_before.png")
    f_ov1 = _extract_frame_rgb(out_file, 1.05, tmp_path / "f_ov1.png")
    f_gap = _extract_frame_rgb(out_file, 1.95, tmp_path / "f_gap.png")
    f_ov2 = _extract_frame_rgb(out_file, 2.85, tmp_path / "f_ov2.png")
    f_after = _extract_frame_rgb(out_file, 3.75, tmp_path / "f_after.png")

    # t=0.15s (before Overlay 1): pure clean white everywhere
    assert _ink_fraction(f_before, "top_left") < 0.002
    assert _ink_fraction(f_before, "top_right") < 0.002

    # t=1.05s (during Overlay 1): top-left active, top-right clean
    assert _ink_fraction(f_ov1, "top_left") > 0.015
    assert _ink_fraction(f_ov1, "top_right") < 0.002

    # t=1.95s (gap between Overlay 1 and Overlay 2): both clean again!
    assert _ink_fraction(f_gap, "top_left") < 0.002
    assert _ink_fraction(f_gap, "top_right") < 0.002

    # t=2.85s (during Overlay 2): top-right active, top-left clean!
    assert _ink_fraction(f_ov2, "top_left") < 0.002
    assert _ink_fraction(f_ov2, "top_right") > 0.015

    # t=3.75s (after Overlay 2): both clean again!
    assert _ink_fraction(f_after, "top_left") < 0.002
    assert _ink_fraction(f_after, "top_right") < 0.002
