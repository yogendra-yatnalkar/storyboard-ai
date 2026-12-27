"""Offline unit tests for tools/intro_outro_tool.py (Marathi Devanagari intro + zero-text outro, $0.00)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Tuple

import cv2
import numpy as np
import pytest

from core.config import PricingConfig, StoryboardConfig
from core.pricing_registry import PricingRegistry
from core.run_context import create_run_context, run_context_scope
from tools.intro_outro_tool import generate_intro_bumper, generate_outro_bumper


def _ffprobe_json(video_path: Path) -> dict[str, Any]:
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


def _sample_frames(video_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    assert len(frames) >= 12
    return frames[0], frames[len(frames) // 2], frames[-1]


class TestIntroOutroBumperTool:
    """Verify 2.5s Marathi Devanagari / pen-nib intro and 3.0s language-agnostic YouTube outro."""

    def test_marathi_devanagari_intro_bumper_24fps_stereo_chime_and_motion(
        self, tmp_path: Path
    ) -> None:
        pricing = PricingRegistry(
            pricing_config=PricingConfig(auto_fetch_online=False),
            cache_path=tmp_path / "pricing_cache.json",
        )
        ctx = create_run_context(
            run_id="run_intro_mr",
            output_dir=tmp_path / "run_intro_mr",
            config=StoryboardConfig(),
            pricing_registry=pricing,
        )
        color_bible = {
            "primary_hex": "#E68A00",
            "primary_name": "Saffron Gold",
            "secondary_hex": "#C62828",
            "secondary_name": "Vermilion Crimson",
        }

        with run_context_scope(ctx):
            intro_path = generate_intro_bumper(
                title="श्री दत्तात्रेय अवतार कथा",
                language="marathi",
                color_bible=color_bible,
                duration_sec=2.5,
                show_title=True,
                include_chime=True,
                chime_volume_db=-18.0,
            )

        assert intro_path is not None and Path(intro_path).is_file()
        assert Path(intro_path).parent == ctx.work_dir.resolve()

        probe = _ffprobe_json(Path(intro_path))
        v_stream = next(s for s in probe["streams"] if s["codec_type"] == "video")
        a_stream = next(s for s in probe["streams"] if s["codec_type"] == "audio")
        assert (v_stream["width"], v_stream["height"]) == (1280, 720)
        assert v_stream["r_frame_rate"] == "24/1"
        assert v_stream["pix_fmt"] == "yuv420p"
        assert int(a_stream["sample_rate"]) == 44100
        assert int(a_stream["channels"]) == 2
        assert float(probe["format"]["duration"]) == pytest.approx(2.5, abs=0.15)

        first_f, mid_f, last_f = _sample_frames(Path(intro_path))
        # Pure #FFFFFF fade-in start & fade-out end
        assert float(np.mean(first_f)) > 250.0
        assert float(np.mean(last_f)) > 240.0
        # Real non-zero animation motion + visible Marathi Devanagari title & Saffron Gold flourishes
        assert float(np.mean(np.abs(mid_f.astype(np.float32) - first_f.astype(np.float32)))) > 2.0
        center_box = mid_f[240:480, 260:1020]
        dark_glyphs = int(np.sum((center_box[:, :, 0] < 80) & (center_box[:, :, 2] < 80)))
        assert dark_glyphs > 2000

        # Also test language-agnostic pen-nib emblem mode (show_title=False)
        emblem_path = generate_intro_bumper(
            title="Ignored Title",
            color_bible=color_bible,
            duration_sec=1.2,
            show_title=False,
            include_chime=False,
            output_path=str(tmp_path / "intro_emblem.mp4"),
        )
        assert emblem_path is not None and Path(emblem_path).is_file()
        probe_emb = _ffprobe_json(Path(emblem_path))
        assert float(probe_emb["format"]["duration"]) == pytest.approx(1.2, abs=0.15)

    def test_language_agnostic_youtube_outro_bumper_3s_24fps_stereo_and_motion(
        self, tmp_path: Path
    ) -> None:
        color_bible = {
            "primary_hex": "#E68A00",
            "primary_name": "Saffron Gold",
            "secondary_hex": "#C62828",
            "secondary_name": "Vermilion Crimson",
        }
        outro_path = generate_outro_bumper(
            color_bible=color_bible,
            duration_sec=3.0,
            include_chime=True,
            chime_volume_db=-18.0,
            output_path=str(tmp_path / "youtube_outro.mp4"),
        )
        assert outro_path is not None and Path(outro_path).is_file()

        probe = _ffprobe_json(Path(outro_path))
        v_stream = next(s for s in probe["streams"] if s["codec_type"] == "video")
        a_stream = next(s for s in probe["streams"] if s["codec_type"] == "audio")
        assert (v_stream["width"], v_stream["height"]) == (1280, 720)
        assert v_stream["r_frame_rate"] == "24/1"
        assert v_stream["pix_fmt"] == "yuv420p"
        assert int(a_stream["sample_rate"]) == 44100
        assert int(a_stream["channels"]) == 2
        assert float(probe["format"]["duration"]) == pytest.approx(3.0, abs=0.15)

        first_f, mid_f, last_f = _sample_frames(Path(outro_path))
        assert float(np.mean(first_f)) > 250.0
        assert float(np.mean(last_f)) > 240.0
        # Verify real animation between t=0 and mid-clip AND between adjacent mid frames (bell swing / play pulse)
        assert float(np.mean(np.abs(mid_f.astype(np.float32) - first_f.astype(np.float32)))) > 2.0

        cap = cv2.VideoCapture(outro_path)
        all_frames = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                all_frames.append(frame)
        finally:
            cap.release()
        # Compare t=1.0s vs t=1.5s to confirm continuous icon animation inside active phase
        mid_motion = float(
            np.mean(
                np.abs(
                    all_frames[36].astype(np.float32) - all_frames[24].astype(np.float32)
                )
            )
        )
        assert mid_motion > 0.35, f"Expected active outro icon animation, got {mid_motion}"
