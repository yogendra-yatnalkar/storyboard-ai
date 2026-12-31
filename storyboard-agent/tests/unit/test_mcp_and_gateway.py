"""Offline unit tests for core.media_gateway, mcp_server.py, and tool_cli.py ($0.00 spend).

Covers all 21 strictly non-LLM ``sb_*`` operations:
- FastMCP tool registration (exact 21 tools) + invocation + stdout JSON-RPC isolation
- ``tool_cli.py`` JSON-in / JSON-out CLI + exit codes (0, 2, 3)
- Stateless ``run_dir`` hydration of ``RunCostLedger`` & hard budget cap enforcement
- Verbatim script fidelity lock & MotionDirectivePlan hero/action/ratio caps
- Free reference contact sheet & ``.webp``/RGBA -> RGB PNG normalization (0 LLM)
- ``sb_generate_grid`` automatic ref-drop retry + real ``sb_slice_grid``
- ``sb_sam3_segment`` zero-LLM semantic groups & RGBA layer inventory
- ``sb_generate_omni_motion`` stateless ``<= 1`` call/sub-scene cap + Frame #0 extraction
- ``sb_render_canvas_animation`` pre-flight JS security check + OpenCV motion/preview audit
- ``sb_tts_and_align_scene`` dual-voice per-beat modulation forwarding
- ``sb_render_procedural_music`` $0.00 pure-NumPy organic soundtrack rendering (0 LLM)
- ``sb_assemble_master`` 100% chapter completeness refusal (``status="incomplete"``,
  ``work/`` preserved) AND full happy-path assembly (+intro shift + procedural music + work cleanup)
- Local ``sb_audit_video`` (ffprobe + volumedetect + OpenCV + keyframes)
- Zero-LLM ``sb_translate_video`` (TTS -> FFmpeg mux + HarfBuzz subtitle burn)
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import cv2
import numpy as np
import pytest
from PIL import Image

import mcp_server
import tool_cli
from core import media_gateway as gw
from core.cost_engine import BudgetExceededError
from core.manifest import (
    TranscriptDocument,
    TranscriptSegment,
    TranscriptWord,
    load_manifest,
    load_transcript,
)
from core.run_context import VideoCallLimitExceededError, get_current_run_context
from tools.canvas_animator import CanvasRenderResult
from tools.tts_tool import SceneNarrationResult
from tools.video_gen_provider import VideoGenResult

EXPECTED_21_TOOLS = {
    "sb_init_run",
    "sb_ingest_assets",
    "sb_save_plan",
    "sb_checkpoint_scene",
    "sb_get_cost_report",
    "sb_build_ref_contact_sheet",
    "sb_download_selected_refs",
    "sb_generate_grid",
    "sb_slice_grid",
    "sb_sam3_segment",
    "sb_generate_omni_motion",
    "sb_render_hand_draw",
    "sb_render_canvas_animation",
    "sb_render_and_overlay_svg",
    "sb_tts_and_align_scene",
    "sb_render_procedural_music",
    "sb_stitch_subscene",
    "sb_assemble_scene",
    "sb_assemble_master",
    "sb_audit_video",
    "sb_translate_video",
}


# ---------------------------------------------------------------------------
# Local Synthetic Media Helpers ($0.00, 100% offline)
# ---------------------------------------------------------------------------


def _make_panel_png(
    path: Path,
    width: int = 640,
    height: int = 360,
    color: tuple[int, int, int] = (240, 235, 225),
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), color)
    arr = np.array(img)
    cv2.rectangle(arr, (80, 60), (width - 80, height - 60), (35, 65, 130), 6)
    cv2.circle(arr, (width // 2, height // 2), 60, (210, 95, 30), -1)
    Image.fromarray(arr).save(path, format="PNG")
    return str(path.resolve())


def _make_2x2_grid_png(path: Path, width: int = 1280, height: int = 720) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    colors = [(30, 80, 180), (180, 70, 30), (35, 145, 70), (140, 45, 145)]
    half_w, half_h = width // 2, height // 2
    for idx, bgr in enumerate(colors):
        row_idx, col_idx = divmod(idx, 2)
        x_start, y_start = col_idx * half_w + 40, row_idx * half_h + 40
        cv2.circle(canvas, (x_start + 180, y_start + 120), 65, bgr, -1)
    cv2.imwrite(str(path), canvas)
    return str(path.resolve())


def _make_tone_wav(path: Path, duration_sec: float = 1.2, sample_rate: int = 44100) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = max(1, int(round(duration_sec * sample_rate)))
    time_axis = np.linspace(0.0, duration_sec, n_samples, endpoint=False)
    samples = (0.25 * 32767.0 * np.sin(2.0 * np.pi * 440.0 * time_axis)).astype(np.int16)
    wav_writer: Any = wave.open(str(path), "wb")
    with wav_writer:
        wav_writer.setnchannels(1)
        wav_writer.setsampwidth(2)
        wav_writer.setframerate(sample_rate)
        wav_writer.writeframes(samples.tobytes())
    return str(path.resolve())


def _make_animated_mp4(
    path: Path,
    duration_sec: float = 1.5,
    width: int = 1280,
    height: int = 720,
    fps: int = 24,
    with_audio: bool = True,
) -> str:
    """Create a real moving-ball H.264+AAC MP4 using FFmpeg ($0.00)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={width}x{height}:rate={fps}:duration={duration_sec:.2f}",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={duration_sec:.2f}"])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if with_audio:
        cmd.extend(["-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k", "-shortest"])
    else:
        cmd.append("-an")
    cmd.append(str(path))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
    assert proc.returncode == 0, f"FFmpeg fixture failed: {proc.stderr}"
    return str(path.resolve())


def _sample_two_scene_plan() -> Dict[str, Any]:
    return {
        "title": "How UPI Works",
        "topic": "UPI instant payments in India",
        "target_language": "english",
        "script_editable": False,
        "audio_locked": False,
        "bgm_mood_prompt": "warm minimal documentary plucks",
        "color_bible": {
            "primary_hex": "#E68A00",
            "secondary_hex": "#1B4965",
            "accent_hex": "#D94E4E",
            "ink_hex": "#1E222A",
            "paper_hex": "#FFFFFF",
        },
        "scenes": [
            {
                "scene_number": 1,
                "scene_title": "Tap to Pay",
                "narration": "A customer scans a QR code at a street stall. Payment clears in two seconds.",
                "search_queries": ["Indian street vendor UPI QR stand"],
                "subscenes": [
                    {
                        "panel_number": 1,
                        "narration_beat": "A customer scans a QR code at a street stall.",
                        "visual_description": "Customer holding smartphone near QR stand at chai stall.",
                    },
                    {
                        "panel_number": 2,
                        "narration_beat": "Payment clears in two seconds.",
                        "visual_description": "Green checkmark confirmation glowing on phone screen.",
                    },
                ],
            },
            {
                "scene_number": 2,
                "scene_title": "Bank Routing",
                "narration": "NPCI routes the encrypted packet securely. Both bank ledgers update instantly.",
                "search_queries": ["NPCI digital network diagram"],
                "subscenes": [
                    {
                        "panel_number": 1,
                        "narration_beat": "NPCI routes the encrypted packet securely.",
                        "visual_description": "Encrypted packet moving between two bank icons through central hub.",
                    },
                    {
                        "panel_number": 2,
                        "narration_beat": "Both bank ledgers update instantly.",
                        "visual_description": "Two balanced ledger books lighting up with synchronized checkmarks.",
                    },
                ],
            },
        ],
    }


def _fail_if_llm_called(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guard ensuring zero google.genai.Client LLM instantiations occur."""
    import google.genai as genai_mod

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("Non-LLM gateway tool attempted to instantiate google.genai.Client!")

    monkeypatch.setattr(genai_mod, "Client", _forbid)


# ---------------------------------------------------------------------------
# 1. FastMCP Server Tool Registration & Invocation
# ---------------------------------------------------------------------------


def _unwrap_mcp_result(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, tuple) and len(raw) >= 2 and isinstance(raw[1], dict):
        structured = raw[1]
        return structured["result"] if "result" in structured else structured
    return json.loads(raw[0].text)


def test_fastmcp_registers_exact_21_sb_tools_and_invokes_safely(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """FastMCP must expose the exact 21 ``sb_*`` tools and keep stdout clean for JSON-RPC."""
    assert set(gw.GATEWAY_OPERATIONS.keys()) == EXPECTED_21_TOOLS

    tools = asyncio.run(mcp_server.mcp.list_tools())
    tool_names = {tool.name for tool in tools}
    assert len(tools) == 21
    assert tool_names == EXPECTED_21_TOOLS
    for tool in tools:
        assert isinstance(tool.inputSchema, dict)
        assert tool.inputSchema.get("type") == "object"

    # Invoke sb_init_run & sb_get_cost_report directly through FastMCP
    run_dir = tmp_path / "mcp_run"
    raw_init = asyncio.run(
        mcp_server.mcp.call_tool(
            "sb_init_run",
            {"title": "MCP Smoke Test", "run_dir": str(run_dir)},
        )
    )
    init_payload = _unwrap_mcp_result(raw_init)
    assert init_payload["status"] == "ok"
    assert Path(init_payload["manifest_path"]).is_file()
    assert Path(init_payload["cost_report_path"]).is_file()

    raw_cost = asyncio.run(
        mcp_server.mcp.call_tool("sb_get_cost_report", {"run_dir": str(run_dir)})
    )
    cost_payload = _unwrap_mcp_result(raw_cost)
    assert cost_payload["status"] == "ok"
    assert cost_payload["total_cost_usd"] == 0.0

    # Verify _invoke_safe diverts stray print() statements away from stdout
    def _noisy_op(val: str) -> Dict[str, Any]:
        print("STRAY_STDOUT_MUST_GO_TO_STDERR")
        return {"status": "ok", "val": val}

    res = mcp_server._invoke_safe(_noisy_op, val="clean")  # pylint: disable=protected-access
    captured = capsys.readouterr()
    assert res == {"status": "ok", "val": "clean"}
    assert "STRAY_STDOUT_MUST_GO_TO_STDERR" not in captured.out
    assert "STRAY_STDOUT_MUST_GO_TO_STDERR" in captured.err


# ---------------------------------------------------------------------------
# 2. tool_cli.py JSON-in / JSON-out Mirror & Exit Codes
# ---------------------------------------------------------------------------


def test_tool_cli_list_init_cost_and_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI lists all 21 ops, runs --args-json / --args-file, and maps errors to exit codes."""
    code, listed = tool_cli.run_cli(["list"])
    assert code == 0
    assert set(listed["operations"]) == EXPECTED_21_TOOLS

    run_dir = tmp_path / "cli_run"
    init_code, init_res = tool_cli.run_cli(
        [
            "sb_init_run",
            "--args-json",
            json.dumps({"title": "CLI Test", "run_dir": str(run_dir)}),
        ]
    )
    assert init_code == 0
    assert init_res["status"] == "ok"

    args_file = tmp_path / "cost_args.json"
    args_file.write_text(json.dumps({"run_dir": str(run_dir)}), encoding="utf-8")
    main_exit = tool_cli.main(["sb_get_cost_report", "--args-file", str(args_file)])
    captured = capsys.readouterr()
    assert main_exit == 0
    parsed_stdout = json.loads(captured.out)
    assert parsed_stdout["status"] == "ok"
    assert parsed_stdout["total_cost_usd"] == 0.0

    # Invalid JSON payload -> exit code 2
    bad_code, bad_res = tool_cli.run_cli(["sb_get_cost_report", "--args-json", "{not-json"])
    assert bad_code == 2
    assert bad_res["status"] == "error"

    # Budget / video call cap block -> exit code 3
    def _raise_budget(**kwargs: Any) -> Dict[str, Any]:
        del kwargs
        raise BudgetExceededError("Hard cap reached")

    monkeypatch.setitem(gw.GATEWAY_OPERATIONS, "sb_get_cost_report", _raise_budget)
    cap_code, cap_res = tool_cli.run_cli(["sb_get_cost_report", "--args-file", str(args_file)])
    assert cap_code == 3
    assert cap_res["status"] == "blocked"


# ---------------------------------------------------------------------------
# 3. Stateless Cost Hydration & Hard Budget Cap Enforcement
# ---------------------------------------------------------------------------


def test_stateless_cost_hydration_and_hard_budget_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cumulative USD persists across stateless calls and blocks once max_run_usd is hit."""
    run_dir = tmp_path / "budget_run"
    gw.sb_init_run(
        title="Budget Cap Test",
        run_dir=str(run_dir),
        max_run_usd=0.09,
        enforce_hard_cap=True,
    )

    grid_file = _make_2x2_grid_png(tmp_path / "grid.png")
    call_counter = {"count": 0}

    def _fake_grid(**kwargs: Any) -> str:
        call_counter["count"] += 1
        ctx = kwargs["run_context"]
        ctx.ledger.record_image_generation(
            model_id="gemini-nano-banana-3",
            count=1,
            resolution="2K",
            scene_id=kwargs.get("scene_id"),
            agent_name="agy_media_gateway",
        )
        return grid_file

    import tools.grid_panel_tool as grid_mod

    monkeypatch.setattr(grid_mod, "generate_storyboard_grid", _fake_grid)

    # Call 1: ~$0.0504 (< $0.09) -> succeeds
    first_res = gw.sb_generate_grid(
        run_dir=str(run_dir), scene_plan={"scene_number": 1}, scene_number=1
    )
    assert first_res["status"] == "ok"
    assert first_res["cost_delta_usd"] == pytest.approx(0.0504, rel=1e-2)
    assert first_res["total_cost_usd"] == pytest.approx(0.0504, rel=1e-2)

    # Stateless cost report reflects persisted spend
    cost_mid = gw.sb_get_cost_report(run_dir=str(run_dir))
    assert cost_mid["total_cost_usd"] == pytest.approx(0.0504, rel=1e-2)
    assert cost_mid["remaining_budget_usd"] == pytest.approx(0.0396, rel=1e-2)

    # Call 2: pushes cumulative spend to ~$0.1008 (>= $0.09 cap)
    second_res = gw.sb_generate_grid(
        run_dir=str(run_dir), scene_plan={"scene_number": 2}, scene_number=2
    )
    assert second_res["status"] == "ok"
    assert second_res["total_cost_usd"] == pytest.approx(0.1008, rel=1e-2)
    assert call_counter["count"] == 2

    # Call 3: MUST be blocked BEFORE hitting generate_storyboard_grid!
    with pytest.raises(BudgetExceededError):
        gw.sb_generate_grid(run_dir=str(run_dir), scene_plan={"scene_number": 3}, scene_number=3)
    assert call_counter["count"] == 2

    # Billed TTS and Omni endpoints are also blocked before calling underlying tools
    with pytest.raises(BudgetExceededError):
        gw.sb_tts_and_align_scene(run_dir=str(run_dir), beats=["Blocked line"])
    with pytest.raises(BudgetExceededError):
        gw.sb_generate_omni_motion(
            run_dir=str(run_dir),
            panel_image_path=grid_file,
            motion_prompt="Blocked motion",
            subscene_id="scene_03_sub_01",
        )


# ---------------------------------------------------------------------------
# 4. Ingestion, Verbatim Lock, and Motion Plan Caps
# ---------------------------------------------------------------------------


def test_sb_ingest_and_save_plan_verbatim_lock_and_motion_caps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ingests local script/image ($0), validates verbatim lock, and enforces Omni ceilings."""
    _fail_if_llm_called(monkeypatch)
    run_dir = tmp_path / "plan_run"
    gw.sb_init_run(
        title="Plan Caps",
        run_dir=str(run_dir),
        overrides={"video_gen.enabled": True, "video_gen.max_hero_clips_per_video": 1},
    )

    script_txt = tmp_path / "script.txt"
    verbatim_text = (
        "A customer scans a QR code at a street stall. Payment clears in two seconds. "
        "NPCI routes the encrypted packet securely. Both bank ledgers update instantly."
    )
    script_txt.write_text(verbatim_text, encoding="utf-8")
    local_img = _make_panel_png(tmp_path / "ref_local.png")

    ing = gw.sb_ingest_assets(
        run_dir=str(run_dir),
        user_prompt="Create an explainer strictly following the attached script.",
        file_paths=[str(script_txt), local_img],
        script_editable=False,
    )
    assert ing["status"] == "ok"
    assert ing["script_editable"] is False
    assert local_img in [str(Path(p).resolve()) for p in ing["local_image_paths"]]
    assert ing["word_count"] > 10

    plan = _sample_two_scene_plan()

    # Over-budget motion plan requesting 4 omni_hero clips -> must be capped!
    excessive_motion = {
        "scope": "agent_selective",
        "decisions": [
            {
                "scene_number": 1,
                "panel_number": 1,
                "tier": "omni_hero",
                "resolution": "720p",
                "duration_sec": 4,
                "reason": "hero 1",
                "estimated_cost_usd": 0.28,
            },
            {
                "scene_number": 1,
                "panel_number": 2,
                "tier": "omni_hero",
                "resolution": "720p",
                "duration_sec": 4,
                "reason": "hero 2",
                "estimated_cost_usd": 0.28,
            },
            {
                "scene_number": 2,
                "panel_number": 1,
                "tier": "omni_hero",
                "resolution": "720p",
                "duration_sec": 4,
                "reason": "hero 3",
                "estimated_cost_usd": 0.28,
            },
            {
                "scene_number": 2,
                "panel_number": 2,
                "tier": "omni_hero",
                "resolution": "720p",
                "duration_sec": 4,
                "reason": "hero 4",
                "estimated_cost_usd": 0.28,
            },
        ],
    }

    saved = gw.sb_save_plan(
        run_dir=str(run_dir),
        plan=plan,
        motion_plan=excessive_motion,
        source_verbatim_text=verbatim_text,
    )
    assert saved["status"] == "ok"
    assert saved["total_scenes"] == 2
    assert saved["total_subscenes"] == 4
    assert saved["motion_summary"]["hero_count"] <= 1
    assert saved["motion_summary"]["budget_downshifted"] is True
    assert saved["estimated_breakdown_usd"]["llm_agy_native"] == 0.0

    # Tampered narration against verbatim lock MUST fail
    tampered_plan = _sample_two_scene_plan()
    tampered_plan["scenes"][0]["subscenes"][0]["narration_beat"] = "Completely rewritten narration!"
    with pytest.raises(ValueError):
        gw.sb_save_plan(
            run_dir=str(run_dir),
            plan=tampered_plan,
            source_verbatim_text=verbatim_text,
        )


# ---------------------------------------------------------------------------
# 5. Free Reference Contact Sheet & WebP -> RGB PNG Download (0 LLM)
# ---------------------------------------------------------------------------


def test_sb_ref_contact_sheet_and_download_webp_to_rgb_png_zero_llm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Contact sheet forwards exclude/grounding URLs and download converts .webp -> RGB PNG."""
    _fail_if_llm_called(monkeypatch)
    run_dir = tmp_path / "refs_run"
    gw.sb_init_run(title="Refs Test", run_dir=str(run_dir))

    captured_kwargs: Dict[str, Any] = {}
    sheet_png = _make_panel_png(tmp_path / "contact_sheet.png", width=640, height=480)

    def _fake_sheet(**kwargs: Any) -> Dict[str, Any]:
        captured_kwargs.update(kwargs)
        return {
            "query": kwargs["query"],
            "contact_sheet_path": sheet_png,
            "candidates": [
                {
                    "index": 1,
                    "url": "https://example.org/img1.webp",
                    "title": "Monument",
                    "width": 800,
                    "height": 600,
                    "source": "bing",
                }
            ],
            "status": "success",
        }

    # Create a real RGBA .webp file to verify normalization -> RGB PNG
    webp_path = tmp_path / "downloaded_raw.webp"
    Image.new("RGBA", (600, 400), (20, 120, 220, 180)).save(webp_path, format="WEBP")

    def _fake_download_refs(
        urls: List[str],
        output_dir: str,
        query: str = "ref",
        max_refs: int = 3,
    ) -> List[Dict[str, Any]]:
        del output_dir, query, max_refs
        return [
            {
                "url": urls[0],
                "image_path": str(webp_path),
                "width": 600,
                "height": 400,
            }
        ]

    import tools.reference_search as ref_mod

    monkeypatch.setattr(ref_mod, "build_reference_contact_sheet", _fake_sheet)
    monkeypatch.setattr(ref_mod, "download_reference_images", _fake_download_refs)

    sheet_res = gw.sb_build_ref_contact_sheet(
        run_dir=str(run_dir),
        query="Taj Mahal sketch",
        exclude_urls=["https://bad.example/watermark.jpg"],
        grounding_urls=["https://en.wikipedia.org/wiki/Taj_Mahal"],
    )
    assert sheet_res["status"] == "ok"
    assert sheet_res["candidate_count"] == 1
    assert "https://bad.example/watermark.jpg" in captured_kwargs["exclude_urls"]
    assert captured_kwargs["grounding_urls"] == ["https://en.wikipedia.org/wiki/Taj_Mahal"]

    dl_res = gw.sb_download_selected_refs(
        run_dir=str(run_dir),
        urls=["https://example.org/img1.webp", "https://example.org/missing.png"],
        query="Taj Mahal",
    )
    assert dl_res["status"] == "ok"
    assert dl_res["count"] == 1
    assert dl_res["failed_urls"] == ["https://example.org/missing.png"]
    out_path = dl_res["downloaded_paths"][0]
    assert out_path.lower().endswith(".png")
    with Image.open(out_path) as img:
        assert img.format == "PNG"
        assert img.mode == "RGB"


# ---------------------------------------------------------------------------
# 6. Auto Ref-Drop Grid Retry & Real Grid Slicing
# ---------------------------------------------------------------------------


def test_sb_generate_grid_auto_ref_drop_and_slice_grid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Grid tool retries ref-free when Attempt 1 fails with refs; slice outputs 4 crisp panels."""
    run_dir = tmp_path / "grid_run"
    gw.sb_init_run(title="Grid Retry Test", run_dir=str(run_dir))

    ref_webp = tmp_path / "ref.webp"
    Image.new("RGBA", (300, 300), (200, 40, 40, 200)).save(ref_webp, format="WEBP")
    grid_png = _make_2x2_grid_png(tmp_path / "fake_grid.png")

    seen_refs: List[Any] = []

    def _flaky_grid(**kwargs: Any) -> Any:
        refs = kwargs.get("reference_image_paths")
        seen_refs.append(refs)
        if refs:
            raise RuntimeError("Simulated IMAGE_OTHER rejection with reference")
        return grid_png

    import tools.grid_panel_tool as grid_mod

    monkeypatch.setattr(grid_mod, "generate_storyboard_grid", _flaky_grid)

    res = gw.sb_generate_grid(
        run_dir=str(run_dir),
        scene_plan={"scene_number": 1, "subscenes": []},
        scene_number=1,
        reference_image_paths=[str(ref_webp)],
        retry_drop_refs=True,
    )
    assert res["status"] == "ok"
    assert res["references_dropped_on_retry"] is True
    assert not res["references_used"]
    assert len(seen_refs) == 2
    assert seen_refs[0] is not None and seen_refs[0][0].lower().endswith(".png")
    assert seen_refs[1] is None

    # Real local 2x2 grid slicing ($0.00)
    sliced = gw.sb_slice_grid(run_dir=str(run_dir), grid_image_path=res["grid_image_path"], layout="2x2")
    assert sliced["status"] == "ok"
    assert sliced["panel_count"] == 4
    for panel_path in sliced["panel_paths"]:
        assert os.path.isfile(panel_path)
        with Image.open(panel_path) as p_img:
            assert p_img.size == (1280, 720)


def test_sb_generate_grid_normalizes_subscenes_and_title_synopsis_to_panels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``manifest.json`` ``planned_scenes`` (subscenes + title/synopsis) map cleanly to panels."""
    run_dir = tmp_path / "grid_norm_run"
    gw.sb_init_run(title="Grid Norm", run_dir=str(run_dir))
    grid_png = _make_2x2_grid_png(tmp_path / "norm_grid.png")
    captured_plan: Dict[str, Any] = {}

    import tools.grid_panel_tool as grid_mod

    def _capture_grid(**kwargs: Any) -> str:
        captured_plan.update(kwargs["scene_plan"])
        return grid_png

    monkeypatch.setattr(grid_mod, "generate_storyboard_grid", _capture_grid)

    manifest_scene = {
        "part_number": 2,
        "title": "Bretton Woods to Floating Currencies",
        "synopsis": "Gold standard 1944, 1971 pivot, 1991 reforms, three regimes.",
        "subscenes": [
            {"subscene_number": 1, "visual_description": "Diplomats around gold bullion bars"},
            {"subscene_number": 2, "visual_description": "Golden links parting as banknotes float"},
            {"subscene_number": 3, "visual_description": "Cargo jet carrying bullion crates over bank"},
            {"subscene_number": 4, "visual_description": "Three schematics: padlock, sailboat, bumper rails"},
        ],
    }

    res = gw.sb_generate_grid(
        run_dir=str(run_dir),
        scene_plan=manifest_scene,
        scene_number=2,
        layout="2x2",
    )
    assert res["status"] == "ok"
    assert "Bretton Woods" in captured_plan["description"]
    assert "1991 reforms" in captured_plan["description"]
    assert len(captured_plan["panels"]) == 4
    assert captured_plan["panels"][0]["visual_description"] == "Diplomats around gold bullion bars"
    assert captured_plan["panels"][3]["panel_number"] == 4

    prompt = grid_mod.build_grid_prompt(captured_plan, layout="2x2")
    assert "Diplomats around gold bullion bars" in prompt
    assert "Three schematics: padlock, sailboat, bumper rails" in prompt
    assert "Sequential action progression beat" not in prompt


# ---------------------------------------------------------------------------
# 7. Zero-LLM SAM 3 Segmentation & RGBA Layer Inventory
# ---------------------------------------------------------------------------


def test_sb_sam3_segment_zero_llm_groups_and_layers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Caps AGY semantic groups to <= 5, makes 0 LLM calls, and surfaces masks_count + RGBA layers."""
    _fail_if_llm_called(monkeypatch)
    run_dir = tmp_path / "sam_run"
    gw.sb_init_run(title="SAM Test", run_dir=str(run_dir))

    panel_png = _make_panel_png(tmp_path / "panel.png")
    layer_png = _make_panel_png(tmp_path / "layer1.png", width=200, height=200)
    captured_groups: List[str] = []

    def _fake_sam_with_groups(
        image_path: str,
        semantic_groups: List[str],
        output_dir: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        captured_groups.extend(semantic_groups)
        meta = Path(output_dir) / "seg_metadata.json"
        meta.write_text("{}", encoding="utf-8")
        return {
            "status": "success",
            "image_path": image_path,
            "groups": list(semantic_groups),
            "segmentation_json_path": str(Path(output_dir) / "seg.json"),
            "seg_metadata_path": str(meta),
            "backdrop_path": panel_png,
            "layers_mode": "multi_layer",
            "layers": [
                {
                    "id": "layer_1",
                    "label": semantic_groups[0],
                    "x": 100,
                    "y": 50,
                    "w": 200,
                    "h": 200,
                    "path": layer_png,
                }
            ],
            "masks_count": 3,
            "gpu_wall_seconds": 1.25,
            "error": None,
        }

    import tools.segmentation_tool as seg_mod

    monkeypatch.setattr(seg_mod, "segment_panel_with_groups", _fake_sam_with_groups)

    res = gw.sb_sam3_segment(
        run_dir=str(run_dir),
        image_path=panel_png,
        semantic_groups=["g1", "g2", "g3", "g4", "g5", "g6_overflow"],
        scene_id="scene_01",
        subscene_id="scene_01_sub_01",
    )
    assert res["status"] == "success"
    assert len(captured_groups) == 5
    assert res["masks_count"] == 3
    assert res["masks_found"] == 3
    assert res["layers_mode"] == "multi_layer"
    assert len(res["layers"]) == 1
    assert res["seg_metadata_path"] is not None

    empty_err = gw.sb_sam3_segment(run_dir=str(run_dir), image_path=panel_png, semantic_groups=[])
    assert empty_err["status"] == "error"


# ---------------------------------------------------------------------------
# 8. Stateless Per-Sub-Scene Omni <= 1 Call Cap & Frame #0 Extraction
# ---------------------------------------------------------------------------


def test_sb_generate_omni_motion_enforces_stateless_single_call_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stateless calls enforce hard <= 1 Omni clip per subscene_id and extract Frame #0 PNG."""
    run_dir = tmp_path / "omni_run"
    gw.sb_init_run(
        title="Omni Cap",
        run_dir=str(run_dir),
        overrides={"video_gen.enabled": True},
    )

    panel_png = _make_panel_png(tmp_path / "panel.png")
    fake_clip = _make_animated_mp4(tmp_path / "omni_clip.mp4", duration_sec=1.0, with_audio=False)

    def _fake_omni(**kwargs: Any) -> VideoGenResult:
        ctx = kwargs["run_context"]
        ctx.record_video_call_success(kwargs["subscene_id"])
        ctx.ledger.record_video_generation(
            model_id="gemini-omni-1.2-flash",
            duration_seconds=4.0,
            resolution="360p",
            scene_id=kwargs.get("scene_id"),
            subscene_id=kwargs["subscene_id"],
            agent_name="agy_media_gateway",
        )
        return VideoGenResult(
            status="success",
            video_path=fake_clip,
            duration_seconds=4.0,
            requested_resolution="360p",
            output_resolution="720p",
            model_id="gemini-omni-1.2-flash",
        )

    import tools.video_gen_provider as vgp_mod

    monkeypatch.setattr(vgp_mod, "generate_subscene_motion_video", _fake_omni)

    # First call for scene_01_sub_01 succeeds and extracts real Frame #0 PNG
    first_omni = gw.sb_generate_omni_motion(
        run_dir=str(run_dir),
        panel_image_path=panel_png,
        motion_prompt="Subtle hand gesture.",
        scene_id="scene_01",
        subscene_id="scene_01_sub_01",
    )
    assert first_omni["status"] == "success"
    assert first_omni["first_frame_path"] is not None
    assert os.path.isfile(first_omni["first_frame_path"])
    assert first_omni["cost_delta_usd"] > 0.0

    # Second completely stateless call for SAME subscene_id MUST raise VideoCallLimitExceededError
    with pytest.raises(VideoCallLimitExceededError):
        gw.sb_generate_omni_motion(
            run_dir=str(run_dir),
            panel_image_path=panel_png,
            motion_prompt="Forbidden duplicate call.",
            scene_id="scene_01",
            subscene_id="scene_01_sub_01",
        )


# ---------------------------------------------------------------------------
# 9. Canvas 2D Pre-Flight JS Validation & Preview/Motion Audit
# ---------------------------------------------------------------------------


def test_sb_render_canvas_animation_preflight_and_preview_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rejects unsafe/incomplete JS in <1ms and computes motion delta + mid-clip PNG preview."""
    run_dir = tmp_path / "canvas_run"
    gw.sb_init_run(title="Canvas Test", run_dir=str(run_dir))
    panel_png = _make_panel_png(tmp_path / "panel.png")

    # Pre-flight rejection tests (never touches Playwright/Chrome)
    bad_fetch = gw.sb_render_canvas_animation(
        run_dir=str(run_dir),
        panel_image_path=panel_png,
        js_render_code="function renderFrame(ctx,t,d,a,SB){ fetch('https://evil.example'); }",
        duration_sec=2.0,
    )
    assert bad_fetch["status"] == "js_error"
    assert "fetch()" in str(bad_fetch["js_error"])

    missing_fn = gw.sb_render_canvas_animation(
        run_dir=str(run_dir),
        panel_image_path=panel_png,
        js_render_code="const x = 1;",
        duration_sec=2.0,
    )
    assert missing_fn["status"] == "js_error"
    assert "renderFrame" in str(missing_fn["js_error"])

    # Happy-path with mocked canvas renderer outputting real FFmpeg moving clip
    rendered_mp4 = _make_animated_mp4(tmp_path / "canvas_out.mp4", duration_sec=1.5, with_audio=False)

    def _fake_render_canvas(**kwargs: Any) -> CanvasRenderResult:
        del kwargs
        return CanvasRenderResult(
            status="success",
            video_path=rendered_mp4,
            duration_sec=1.5,
            frame_count=36,
            backend="canvas_2d",
        )

    import tools.canvas_animator as canvas_mod

    monkeypatch.setattr(canvas_mod, "render_canvas_animation", _fake_render_canvas)

    valid_js = "function renderFrame(ctx, t, duration, assets, SB) { ctx.drawImage(assets.panel, 0, 0); }"
    ok_res = gw.sb_render_canvas_animation(
        run_dir=str(run_dir),
        panel_image_path=panel_png,
        js_render_code=valid_js,
        duration_sec=1.5,
        scene_id="scene_01",
        subscene_id="scene_01_sub_01",
    )
    assert ok_res["status"] == "success"
    assert ok_res["js_path"] is not None and os.path.isfile(ok_res["js_path"])
    assert ok_res["preview_frame_path"] is not None and os.path.isfile(ok_res["preview_frame_path"])
    assert ok_res["motion_mean_delta"] > 0.0
    assert ok_res["t0_absdiff"] >= 0.0


# ---------------------------------------------------------------------------
# 10. 100% Chapter Completeness Refusal (No Silent Partial Story)
# ---------------------------------------------------------------------------


def test_sb_assemble_master_refuses_incomplete_chapters_and_preserves_work(
    tmp_path: Path,
) -> None:
    """Missing Scene 2 returns status='incomplete', preserves work/, and refuses partial master."""
    run_dir = tmp_path / "incomplete_run"
    gw.sb_init_run(title="Incomplete Guard", run_dir=str(run_dir))

    plan = _sample_two_scene_plan()
    plan["script_editable"] = True
    gw.sb_save_plan(run_dir=str(run_dir), plan=plan)

    scene1_mp4 = _make_animated_mp4(run_dir / "work" / "part_1.mp4", duration_sec=1.2)
    sentinel = run_dir / "work" / "keep_me_for_resume.txt"
    sentinel.write_text("checkpointed", encoding="utf-8")

    chk = gw.sb_checkpoint_scene(
        run_dir=str(run_dir),
        scene_number=1,
        status="completed",
        scene_video_path=scene1_mp4,
        duration_seconds=1.2,
    )
    assert chk["status"] == "ok"
    assert chk["completed_scenes"] == [1]

    res = gw.sb_assemble_master(run_dir=str(run_dir), allow_partial_assembly=False)
    assert res["status"] == "incomplete"
    assert res["missing_scene_numbers"] == [2]
    assert res["work_dir_cleaned"] is False
    assert sentinel.is_file()
    assert not (run_dir / "master_clean.mp4").exists()

    manifest = load_manifest(run_dir / "manifest.json")
    assert manifest.status == "incomplete"


# ---------------------------------------------------------------------------
# 11. Full Master Assembly (+Intro Shift + Cleanup) + Audit + Translation (0 LLM)
# ---------------------------------------------------------------------------


def test_sb_assemble_master_audit_and_translate_zero_llm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end master assembly (+intro timestamp shift, work cleanup), audit, and Hindi dub."""
    _fail_if_llm_called(monkeypatch)
    run_dir = tmp_path / "full_master_run"
    gw.sb_init_run(
        title="Full Master E2E",
        run_dir=str(run_dir),
        overrides={
            "audio.enable_ambient_bed": False,
            "audio.enable_chapter_swell": False,
            "bgm.music_library_dir": str(tmp_path / "bgm_lib"),
        },
    )

    plan = _sample_two_scene_plan()
    plan["script_editable"] = True
    gw.sb_save_plan(run_dir=str(run_dir), plan=plan)

    scene1_mp4 = _make_animated_mp4(run_dir / "work" / "part_1.mp4", duration_sec=1.2)
    scene2_mp4 = _make_animated_mp4(run_dir / "work" / "part_2.mp4", duration_sec=1.2)
    gw.sb_checkpoint_scene(
        run_dir=str(run_dir), scene_number=1, status="completed", scene_video_path=scene1_mp4, duration_seconds=1.2
    )
    gw.sb_checkpoint_scene(
        run_dir=str(run_dir), scene_number=2, status="completed", scene_video_path=scene2_mp4, duration_seconds=1.2
    )

    intro_mp4 = _make_animated_mp4(run_dir / "work" / "intro_fixture.mp4", duration_sec=1.0)
    outro_mp4 = _make_animated_mp4(run_dir / "work" / "outro_fixture.mp4", duration_sec=1.0)

    def _fake_intro(**kwargs: Any) -> str:
        del kwargs
        return intro_mp4

    def _fake_outro(**kwargs: Any) -> str:
        del kwargs
        return outro_mp4

    captured_transcribe_paths: List[str] = []

    def _fake_transcribe(
        audio_path: str,
        language: str = "english",
        transcript_path: str | None = None,
        srt_path: str | None = None,
        run_id: str | None = None,
        **kwargs: Any,
    ) -> TranscriptDocument:
        del kwargs
        captured_transcribe_paths.append(audio_path)
        assert audio_path.lower().endswith(".wav"), (
            f"sb_assemble_master must pass extracted WAV (not MP4) to transcribe_audio; got {audio_path}"
        )
        assert os.path.isfile(audio_path) and os.path.getsize(audio_path) > 0
        doc = TranscriptDocument(
            run_id=run_id or "run_e2e",
            language=language,
            source_audio_path=audio_path,
            duration_seconds=2.6,
            full_text="Tap to pay. Bank routing works.",
            segments=[
                TranscriptSegment(
                    segment_id="seg_001",
                    text="Tap to pay.",
                    start_sec=0.1,
                    end_sec=1.1,
                    words=[
                        TranscriptWord(word="Tap", start_sec=0.1, end_sec=0.4),
                        TranscriptWord(word="to", start_sec=0.4, end_sec=0.7),
                        TranscriptWord(word="pay.", start_sec=0.7, end_sec=1.1),
                    ],
                ),
                TranscriptSegment(
                    segment_id="seg_002",
                    text="Bank routing works.",
                    start_sec=1.4,
                    end_sec=2.4,
                    words=[
                        TranscriptWord(word="Bank", start_sec=1.4, end_sec=1.7),
                        TranscriptWord(word="routing", start_sec=1.7, end_sec=2.0),
                        TranscriptWord(word="works.", start_sec=2.0, end_sec=2.4),
                    ],
                ),
            ],
        )
        if transcript_path:
            Path(transcript_path).write_text(doc.model_dump_json(indent=2), encoding="utf-8")
        if srt_path:
            Path(srt_path).write_text("1\n00:00:00,100 --> 00:00:01,100\nTap to pay.\n", encoding="utf-8")
        return doc

    import tools.intro_outro_tool as io_mod
    import tools.transcribe_tool as tr_mod
    import tools.tts_tool as tts_mod

    monkeypatch.setattr(io_mod, "generate_intro_bumper", _fake_intro)
    monkeypatch.setattr(io_mod, "generate_outro_bumper", _fake_outro)
    monkeypatch.setattr(tr_mod, "transcribe_audio", _fake_transcribe)

    master_res = gw.sb_assemble_master(
        run_dir=str(run_dir),
        enable_intro_outro=True,
        enable_bgm=False,
        enable_ambient_bed=False,
        cleanup_work=True,
    )
    assert master_res["status"] == "ok"
    assert master_res["procedural_music_path"] is not None
    assert len(captured_transcribe_paths) == 1
    assert captured_transcribe_paths[0].lower().endswith(".wav")
    assert os.path.isfile(master_res["master_clean_path"])
    assert os.path.isfile(master_res["master_subtitled_path"])
    assert master_res["intro_duration_sec"] == pytest.approx(1.0, abs=0.15)
    assert master_res["work_dir_cleaned"] is True
    assert not (run_dir / "work").exists()

    # Verify transcript timestamps shifted by +intro_duration_sec
    shifted_doc = load_transcript(run_dir / "transcript.json")
    assert shifted_doc.segments[0].start_sec >= 1.0

    # Local $0.00 video audit (ffprobe + volumedetect + OpenCV + keyframes)
    audit = gw.sb_audit_video(run_dir=str(run_dir), extract_keyframes=3)
    assert audit["status"] == "ok"
    assert audit["width"] == 1280
    assert audit["height"] == 720
    assert audit["video_duration_sec"] > 3.5
    assert audit["mean_volume_db"] is not None
    assert len(audit["keyframe_paths"]) == 3
    for kf_path in audit["keyframe_paths"]:
        assert os.path.isfile(kf_path)

    # Zero-LLM Hindi translation via AGY-supplied translated_segments + mocked TTS
    def _fake_tts(
        text: str,
        output_dir: str,
        prefix: str = "tr",
        **kwargs: Any,
    ) -> str:
        del text, kwargs
        ctx = get_current_run_context()
        if ctx is not None:
            ctx.ledger.record_tts(
                model_id="gemini-3.8-flash-lite-tts",
                audio_seconds=1.0,
                agent_name="agy_media_gateway",
            )
        return _make_tone_wav(Path(output_dir) / f"{prefix}.wav", duration_sec=1.0)

    monkeypatch.setattr(tts_mod, "generate_tts_audio_tool_fn", _fake_tts)

    tr_res = gw.sb_translate_video(
        run_dir=str(run_dir),
        target_language="hindi",
        translated_segments=[
            {"segment_id": "seg_001", "start_sec": 1.1, "end_sec": 2.1, "text": "क्यूआर स्कैन करें।"},
            {"segment_id": "seg_002", "start_sec": 2.4, "end_sec": 3.4, "text": "भुगतान तुरंत सफल।"},
        ],
    )
    assert tr_res["status"] == "ok"
    assert tr_res["target_language"] == "hindi"
    assert os.path.isfile(tr_res["subtitled_video_path"])
    assert os.path.isfile(tr_res["srt_path"])
    assert tr_res["cost_delta_usd"] > 0.0

    updated_manifest = load_manifest(run_dir / "manifest.json")
    assert "hindi" in updated_manifest.artifacts.translations
    assert "hindi" in updated_manifest.artifacts.master_subtitled_videos


# ---------------------------------------------------------------------------
# 12. Hand-Draw, Post-Video SVG Overlay, Single-Pass TTS, Stitch & Scene Assembly
# ---------------------------------------------------------------------------


def test_sb_hand_draw_svg_overlay_tts_stitch_and_assemble_scene(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercises remaining 5 sb_* tools (hand_draw, svg_overlay, tts, stitch, assemble_scene)."""
    _fail_if_llm_called(monkeypatch)
    run_dir = tmp_path / "scene_pipeline_run"
    gw.sb_init_run(title="Scene Pipeline", run_dir=str(run_dir))

    panel_png = _make_panel_png(tmp_path / "panel.png", width=1280, height=720)
    beat_wav_1 = _make_tone_wav(tmp_path / "beat1.wav", duration_sec=1.2)
    beat_wav_2 = _make_tone_wav(tmp_path / "beat2.wav", duration_sec=1.2)

    # 1. Single-pass scene TTS & beat alignment (mocked TTS API -> $0.00)
    def _fake_scene_tts(**kwargs: Any) -> SceneNarrationResult:
        ctx = get_current_run_context()
        if ctx is not None:
            ctx.ledger.record_tts(
                model_id="gemini-3.8-flash-lite-tts",
                audio_seconds=2.4,
                scene_id=kwargs.get("scene_id"),
                agent_name="agy_media_gateway",
            )
        return SceneNarrationResult(
            scene_audio_path=beat_wav_1,
            total_duration_sec=2.4,
            beat_timings=[(0.0, 1.2), (1.2, 2.4)],
            beat_audio_paths=[beat_wav_1, beat_wav_2],
            voice=kwargs.get("voice") or "Sulafat",
            language=kwargs.get("language") or "english",
            mastered=True,
        )

    import tools.tts_tool as tts_mod

    monkeypatch.setattr(tts_mod, "synthesize_scene_narration_and_align", _fake_scene_tts)

    tts_res = gw.sb_tts_and_align_scene(
        run_dir=str(run_dir),
        beats=["First beat.", "Second beat."],
        scene_id="scene_01",
    )
    assert tts_res["status"] == "ok"
    assert len(tts_res["beat_audio_paths"]) == 2
    assert tts_res["cost_delta_usd"] > 0.0

    # 2. Real local hand-draw rendering ($0.00)
    draw_res = gw.sb_render_hand_draw(
        run_dir=str(run_dir),
        image_path=panel_png,
        target_duration_sec=0.8,
        end_duration_sec=0.0,
        fps=12,
    )
    assert draw_res["status"] == "ok"
    assert draw_res["video_path"] is not None and os.path.isfile(draw_res["video_path"])
    assert draw_res["frame_count"] > 0

    # 3. Real 2x-supersampled transparent RGBA <svg> + post-video 720p FFmpeg composite ($0.00)
    svg_res = gw.sb_render_and_overlay_svg(
        run_dir=str(run_dir),
        video_path=draw_res["video_path"],
        callouts=[{"text": "100% Instant", "style": "badge"}],
        panel_image_path=panel_png,
        fade_in_start_sec=0.1,
    )
    assert svg_res["status"] == "ok"
    assert svg_res["callout_count"] == 1
    assert svg_res["overlay_rgba_png"] is not None and os.path.isfile(svg_res["overlay_rgba_png"])
    assert os.path.isfile(svg_res["video_path"])

    # 4. Real sub-scene stitch (draw -> liveliness + post-video SVG + A/V sync, $0.00)
    live_clip = _make_animated_mp4(tmp_path / "live.mp4", duration_sec=0.6, with_audio=False)
    stitched_1 = gw.sb_stitch_subscene(
        run_dir=str(run_dir),
        audio_path=beat_wav_1,
        draw_video_path=draw_res["video_path"],
        liveliness_video_path=live_clip,
        callouts=[{"text": "Step 1", "style": "card"}],
        panel_image_path=panel_png,
        scene_id="scene_01",
        subscene_id="scene_01_sub_01",
    )
    assert stitched_1["status"] == "ok"
    assert stitched_1["callout_applied"] is True
    assert os.path.isfile(stitched_1["subscene_video_path"])

    stitched_2 = gw.sb_stitch_subscene(
        run_dir=str(run_dir),
        audio_path=beat_wav_2,
        draw_video_path=draw_res["video_path"],
        scene_id="scene_01",
        subscene_id="scene_01_sub_02",
    )
    assert stitched_2["status"] == "ok"

    # 5. Real chapter assembly with fadewhite breath + $0.00 Studio SFX
    assembled = gw.sb_assemble_scene(
        run_dir=str(run_dir),
        scene_number=1,
        subscene_video_paths=[stitched_1["subscene_video_path"], stitched_2["subscene_video_path"]],
        draw_windows=[[0.0, 0.8], [1.6, 2.4]],
        callout_times=[0.8],
        enable_sfx=True,
    )
    assert assembled["status"] == "ok"
    assert assembled["sfx_applied"] is True
    assert os.path.isfile(assembled["scene_video_path"])
    assert assembled["duration_sec"] > 2.0


# ---------------------------------------------------------------------------
# 13. RV6 Dual-Voice TTS Forwarding & Tool #21 sb_render_procedural_music (0 LLM)
# ---------------------------------------------------------------------------


def test_rv6_dual_voice_tts_forwarding_and_procedural_music_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies dual-voice TTS arg forwarding and $0.00 pure-NumPy sb_render_procedural_music."""
    _fail_if_llm_called(monkeypatch)
    run_dir = tmp_path / "rv6_audio_music_run"
    bgm_lib_dir = tmp_path / "bgm_library"

    init_res = gw.sb_init_run(
        title="RV6 Dual Voice & Music",
        run_dir=str(run_dir),
        overrides={"bgm.music_library_dir": str(bgm_lib_dir)},
    )
    assert init_res["config_summary"]["dual_voice_enabled"] is True
    assert init_res["config_summary"]["secondary_voice"] == "Puck"
    assert init_res["config_summary"]["speaking_rate"] == pytest.approx(0.88)
    assert init_res["config_summary"]["procedural_music_enabled"] is True
    assert init_res["config_summary"]["guarantee_opening_hook_omni"] is True
    assert init_res["config_summary"]["max_omni_ratio"] == pytest.approx(0.12)

    # 1. Verify sb_tts_and_align_scene forwards all RV6 dual-voice & modulation args
    beat_wav_1 = _make_tone_wav(tmp_path / "dv1.wav", duration_sec=1.0)
    beat_wav_2 = _make_tone_wav(tmp_path / "dv2.wav", duration_sec=1.0)
    captured_tts_kwargs: Dict[str, Any] = {}

    def _capture_dual_tts(**kwargs: Any) -> SceneNarrationResult:
        captured_tts_kwargs.update(kwargs)
        return SceneNarrationResult(
            scene_audio_path=beat_wav_1,
            total_duration_sec=2.0,
            beat_timings=[(0.0, 1.0), (1.0, 2.0)],
            beat_audio_paths=[beat_wav_1, beat_wav_2],
            voice=kwargs.get("voice") or "Sulafat",
            secondary_voice=kwargs.get("secondary_voice") or "Puck",
            dual_voice=bool(kwargs.get("dual_voice_enabled")),
            beat_speakers=list(kwargs.get("beat_speakers") or []),
            beat_styles=list(kwargs.get("beat_styles") or []),
            speaking_rate=float(kwargs.get("speaking_rate") or 0.88),
            language=kwargs.get("language") or "english",
            mastered=True,
        )

    import tools.tts_tool as tts_mod

    monkeypatch.setattr(tts_mod, "synthesize_scene_narration_and_align", _capture_dual_tts)

    tts_res = gw.sb_tts_and_align_scene(
        run_dir=str(run_dir),
        beats=["Welcome to our cafe chat!", "Wait, how does that work?"],
        scene_id="scene_01",
        beat_speakers=["Host", "CoHost"],
        beat_styles=["warm playful storyteller", "curious everyday friend"],
        dual_voice_enabled=True,
        secondary_voice="Puck",
        speaking_rate=0.86,
    )
    assert tts_res["status"] == "ok"
    assert tts_res["dual_voice"] is True
    assert tts_res["secondary_voice"] == "Puck"
    assert tts_res["speaking_rate"] == pytest.approx(0.86)
    assert captured_tts_kwargs["beat_speakers"] == ["Host", "CoHost"]
    assert captured_tts_kwargs["beat_styles"] == [
        "warm playful storyteller",
        "curious everyday friend",
    ]
    assert captured_tts_kwargs["dual_voice_enabled"] is True
    assert captured_tts_kwargs["secondary_voice"] == "Puck"
    assert captured_tts_kwargs["speaking_rate"] == pytest.approx(0.86)

    # 2. Verify Tool #21 sb_render_procedural_music via FastMCP ($0.00 real pure-NumPy WAV!)
    raw_music = asyncio.run(
        mcp_server.mcp.call_tool(
            "sb_render_procedural_music",
            {
                "run_dir": str(run_dir),
                "score_spec": {
                    "title": "Cafe Explainer Theme",
                    "mood": "playful_anecdote",
                    "bpm": 96,
                    "chords": ["Cmaj7", "Am7", "Fmaj7", "G7"],
                    "instruments": ["acoustic_guitar", "rhodes", "cello_pad", "brush_shaker"],
                    "energy": 0.55,
                },
                "duration_sec": 4.0,
                "output_name": "rv6_theme.wav",
                "save_to_library": True,
            },
        )
    )
    music_res = _unwrap_mcp_result(raw_music)
    assert music_res["status"] == "ok"
    assert music_res["cost_usd"] == 0.0
    assert music_res["sample_rate"] == 44100
    assert music_res["channels"] == 2
    assert music_res["max_abs"] <= 0.99
    assert os.path.isfile(music_res["audio_path"])
    assert music_res["library_path"] is not None
    assert os.path.isfile(music_res["library_path"])
    assert Path(music_res["library_path"]).resolve().parent == bgm_lib_dir.resolve()

    # Manifest persists procedural_music_path for auto-discovery in sb_assemble_master
    loaded_manifest = load_manifest(run_dir / "manifest.json")
    assert loaded_manifest.config_snapshot.get("procedural_music_path") == music_res["audio_path"]
    assert gw.sb_get_cost_report(run_dir=str(run_dir))["total_cost_usd"] == 0.0


# ---------------------------------------------------------------------------
# 14. RV6 Dual-Voice Translation, Music Ducking, Devanagari Chunking & Clean work/
# ---------------------------------------------------------------------------


def test_rv6_sb_translate_video_dual_voice_music_chunking_and_clean_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies dual-voice speaker routing, speaking_rate, ducked music, <=8-word Hindi SRT, & clean work/."""
    _fail_if_llm_called(monkeypatch)
    run_dir = tmp_path / "rv6_hindi_dub_run"
    bgm_lib = tmp_path / "bgm_lib"
    gw.sb_init_run(
        title="RV6 Hindi Dub",
        run_dir=str(run_dir),
        overrides={"bgm.music_library_dir": str(bgm_lib)},
    )

    # Render a real $0.00 procedural soundtrack and save a cleaned master_clean.mp4
    music_res = gw.sb_render_procedural_music(
        run_dir=str(run_dir),
        score_spec={"mood": "playful_anecdote", "bpm": 96},
        duration_sec=5.0,
        save_to_library=True,
    )
    lib_music_wav = music_res["library_path"]
    assert lib_music_wav and os.path.isfile(lib_music_wav)

    master_clean = _make_animated_mp4(run_dir / "master_clean.mp4", duration_sec=5.0)
    manifest = load_manifest(run_dir / "manifest.json")
    manifest.artifacts.master_clean_video_path = master_clean
    manifest.work_dir_cleaned = True
    # Simulate cleaned work/ (only persistent library WAV remains!)
    for leftover in (run_dir / "work").glob("*"):
        leftover.unlink()
    (run_dir / "work").rmdir()
    assert not (run_dir / "work").exists()
    from core.manifest import save_manifest

    save_manifest(manifest, run_dir / "manifest.json")

    tts_calls: List[Dict[str, Any]] = []

    def _fake_dual_tts(
        text: str,
        voice: str | None = None,
        language: str | None = None,
        style_direction: str | None = None,
        speaking_rate: float | None = None,
        output_dir: str | None = None,
        prefix: str = "tr",
        **kwargs: Any,
    ) -> str:
        del kwargs
        tts_calls.append(
            {
                "text": text,
                "voice": voice,
                "language": language,
                "style_direction": style_direction,
                "speaking_rate": speaking_rate,
            }
        )
        return _make_tone_wav(Path(output_dir or tmp_path) / f"{prefix}.wav", duration_sec=1.5)

    import tools.tts_tool as tts_mod

    monkeypatch.setattr(tts_mod, "generate_tts_audio_tool_fn", _fake_dual_tts)

    # Long 22-word Hindi beat with Devanagari danda (।), question mark, and TTS cue tag
    long_hindi_beat = (
        "मुंबई में गरम कटिंग चाय पीते हुए फोन देखो, <short pause> "
        "और अचानक एक डॉलर चौरानवे रुपये का हो गया। आखिर यह नंबर कौन बदलता रहता है?"
    )
    second_hindi_beat = "रुको जरा! <chuckle> विदेशी मुद्रा बाजार असल में होता क्या है?"
    third_hindi_beat = "इसे दुनिया का सबसे बड़ा एयरपोर्ट काउंटर समझो।"

    res = gw.sb_translate_video(
        run_dir=str(run_dir),
        target_language="hindi",
        translated_segments=[
            {
                "segment_id": "ch1_s1",
                "start_sec": 0.2,
                "end_sec": 2.2,
                "text": long_hindi_beat,
                "speaker": "Host",
                "style": "warm playful cafe storyteller",
            },
            {
                "segment_id": "ch1_s2",
                "start_sec": 2.3,
                "end_sec": 3.8,
                "text": second_hindi_beat,
                "speaker": "CoHost",
                "style": "curious everyday friend",
                "speaking_rate": 0.85,
            },
            {
                "segment_id": "ch1_s3",
                "start_sec": 3.9,
                "end_sec": 4.9,
                "text": third_hindi_beat,
                "speaker": "Host",
                "voice": "Aoede",
            },
        ],
        burn_subtitles_flag=True,
        word_pop=False,
    )

    assert res["status"] == "ok"
    assert res["procedural_music_applied"] is True
    assert Path(res["procedural_music_path"]).resolve() == Path(lib_music_wav).resolve()
    assert res["input_segment_count"] == 3
    assert res["segment_count"] >= 4  # long 22-word beat chunked into crisp <=8-word cues!
    assert os.path.isfile(res["subtitled_video_path"])
    assert os.path.isfile(res["audio_path"])
    assert Path(res["audio_path"]).resolve().parent == run_dir.resolve()
    assert not (run_dir / "work").exists()  # cleaned work/ stayed clean!

    # Verify dual-voice routing, explicit voice override, style_direction, and speaking_rate
    assert len(tts_calls) == 3
    assert tts_calls[0]["voice"] == "Sulafat"
    assert tts_calls[0]["style_direction"] == "warm playful cafe storyteller"
    assert tts_calls[0]["speaking_rate"] == pytest.approx(0.88)
    assert tts_calls[1]["voice"] == "Puck"
    assert tts_calls[1]["style_direction"] == "curious everyday friend"
    assert tts_calls[1]["speaking_rate"] == pytest.approx(0.85)
    assert tts_calls[2]["voice"] == "Aoede"

    # Verify every SRT subtitle cue is <= 8 words and contains zero raw <...> TTS cue tags
    srt_text = Path(res["srt_path"]).read_text(encoding="utf-8")
    assert "<short pause>" not in srt_text
    assert "<chuckle>" not in srt_text
    cue_lines = [
        line.strip()
        for line in srt_text.splitlines()
        if line.strip() and not line.strip().isdigit() and "-->" not in line
    ]
    assert len(cue_lines) >= 4
    for cue in cue_lines:
        assert len(cue.split()) <= 8, f"Subtitle cue exceeded 8 words: {cue!r}"


# ---------------------------------------------------------------------------
# 15. RV7 Deferred SVG Overlays, BGM Library Selection & Translated Word-Pop
# ---------------------------------------------------------------------------


def test_rv7_deferred_svg_overlays_bgm_library_and_translated_word_pop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies RV7 deferred overlays/<lang>/, svg_overlays.json timing, BACKLOG-05 BGM, & word-pop."""
    run_dir = tmp_path / "rv7_full_run"
    bgm_lib = tmp_path / "bgm_lib"
    init_res = gw.sb_init_run(
        title="RV7 Overlays & Word Pop",
        run_dir=str(run_dir),
        overrides={
            "bgm.music_library_dir": str(bgm_lib),
            "audio.enable_ambient_bed": False,
            "audio.enable_chapter_swell": False,
        },
    )
    assert init_res["config_summary"]["defer_svg_to_master"] is True
    assert init_res["config_summary"]["translated_word_pop"] is True
    assert init_res["config_summary"]["bgm_library_mode"] == "reuse_or_generate"

    plan = _sample_two_scene_plan()
    plan["script_editable"] = True
    gw.sb_save_plan(run_dir=str(run_dir), plan=plan)

    panel_png = _make_panel_png(tmp_path / "rv7_panel.png", width=1280, height=720)
    scene1_mp4 = _make_animated_mp4(run_dir / "work" / "part_1.mp4", duration_sec=1.6)
    scene2_mp4 = _make_animated_mp4(run_dir / "work" / "part_2.mp4", duration_sec=1.6)

    # 1. Deferred sb_render_and_overlay_svg (default defer_to_master=True) leaves clip untouched
    def_res = gw.sb_render_and_overlay_svg(
        run_dir=str(run_dir),
        video_path=scene1_mp4,
        callouts=[{"text": "Tap to Pay", "subtitle": "2-Second UPI", "style": "card"}],
        panel_image_path=panel_png,
        fade_in_start_sec=0.2,
        scene_number=1,
        subscene_number=1,
    )
    assert def_res["status"] == "ok"
    assert def_res["deferred"] is True
    assert def_res["output_video_path"] == scene1_mp4
    assert os.path.isfile(def_res["overlay_svg_path"])
    assert os.path.isfile(def_res["overlay_rgba_png"])
    assert "overlays" in def_res["overlay_rgba_png"]
    assert os.path.isfile(run_dir / "svg_overlays.json")

    def_res_2 = gw.sb_render_and_overlay_svg(
        run_dir=str(run_dir),
        video_path=scene2_mp4,
        callouts=[{"text": "Instant Receipt", "subtitle": "Zero Delay", "style": "card"}],
        panel_image_path=panel_png,
        fade_in_start_sec=0.1,
        scene_number=2,
        subscene_number=1,
    )
    assert def_res_2["status"] == "ok"
    assert def_res_2["deferred"] is True

    # Legacy defer_to_master=False burns directly into a new clip & is NOT double-composited at master!
    legacy_clip = _make_animated_mp4(run_dir / "work" / "legacy_sub.mp4", duration_sec=1.0)
    burn_res = gw.sb_render_and_overlay_svg(
        run_dir=str(run_dir),
        video_path=legacy_clip,
        callouts=[{"text": "Legacy Burn", "style": "badge"}],
        panel_image_path=panel_png,
        defer_to_master=False,
        scene_number=2,
        subscene_number=2,
    )
    assert burn_res["status"] == "ok"
    assert burn_res["deferred"] is False
    assert burn_res["output_video_path"] != legacy_clip
    assert os.path.isfile(burn_res["output_video_path"])

    # Checkpoint both clean scenes
    gw.sb_checkpoint_scene(
        run_dir=str(run_dir),
        scene_number=1,
        status="completed",
        scene_video_path=scene1_mp4,
        duration_seconds=1.6,
        subscenes=[{"subscene_id": "scene_01_sub_01", "panel_index": 1, "duration_seconds": 1.6}],
    )
    gw.sb_checkpoint_scene(
        run_dir=str(run_dir),
        scene_number=2,
        status="completed",
        scene_video_path=scene2_mp4,
        duration_seconds=1.6,
        subscenes=[{"subscene_id": "scene_02_sub_01", "panel_index": 1, "duration_seconds": 1.6}],
    )

    intro_mp4 = _make_animated_mp4(run_dir / "work" / "intro_rv7.mp4", duration_sec=1.0)
    outro_mp4 = _make_animated_mp4(run_dir / "work" / "outro_rv7.mp4", duration_sec=1.0)
    bgm_wav = _make_tone_wav(bgm_lib / "warm_reused.wav", duration_sec=4.0)

    import tools.bgm_tool as bgm_mod
    import tools.intro_outro_tool as io_mod
    import tools.media_tools as media_mod
    import tools.text_overlay_tool as overlay_mod
    import tools.transcribe_tool as tr_mod
    import tools.tts_tool as tts_mod

    monkeypatch.setattr(io_mod, "generate_intro_bumper", lambda **kwargs: intro_mp4)
    monkeypatch.setattr(io_mod, "generate_outro_bumper", lambda **kwargs: outro_mp4)

    bgm_calls: List[Dict[str, Any]] = []

    def _fake_select_bgm(**kwargs: Any) -> Any:
        bgm_calls.append(dict(kwargs))
        return SimpleNamespace(
            audio_path=bgm_wav,
            source="library_reused",
            track_id="trk_01",
            reasoning="reused",
            duration_sec=4.0,
        )

    monkeypatch.setattr(bgm_mod, "select_or_generate_bgm", _fake_select_bgm, raising=False)
    monkeypatch.setattr(bgm_mod, "mix_bgm_with_narration", lambda video_p, bgm_p, **kw: video_p)

    composite_calls: List[Dict[str, Any]] = []
    real_composite_timed = overlay_mod.composite_timed_svg_overlays

    def _spy_composite_timed(
        video_path: str,
        overlays: List[Dict[str, Any]],
        output_path: str | None = None,
        fade_sec: float = 0.25,
    ) -> str | None:
        composite_calls.append({"video_path": video_path, "overlays": list(overlays)})
        return real_composite_timed(
            video_path=video_path,
            overlays=overlays,
            output_path=output_path,
            fade_sec=fade_sec,
        )

    monkeypatch.setattr(overlay_mod, "composite_timed_svg_overlays", _spy_composite_timed)

    def _fake_transcribe(
        audio_path: str,
        language: str = "english",
        transcript_path: str | None = None,
        srt_path: str | None = None,
        run_id: str | None = None,
        **kwargs: Any,
    ) -> TranscriptDocument:
        del kwargs
        doc = TranscriptDocument(
            run_id=run_id or "rv7",
            language=language,
            source_audio_path=audio_path,
            duration_seconds=3.5,
            full_text="Tap pay fast.",
            words=[
                TranscriptWord(word="Tap", start_sec=0.1, end_sec=0.5),
                TranscriptWord(word="pay", start_sec=0.5, end_sec=0.9),
                TranscriptWord(word="fast.", start_sec=0.9, end_sec=1.3),
            ],
            segments=[
                TranscriptSegment(
                    segment_id="seg_001",
                    text="Tap pay fast.",
                    start_sec=0.1,
                    end_sec=1.3,
                    words=[
                        TranscriptWord(word="Tap", start_sec=0.1, end_sec=0.5),
                        TranscriptWord(word="pay", start_sec=0.5, end_sec=0.9),
                        TranscriptWord(word="fast.", start_sec=0.9, end_sec=1.3),
                    ],
                )
            ],
        )
        if transcript_path:
            Path(transcript_path).write_text(doc.model_dump_json(indent=2), encoding="utf-8")
        if srt_path:
            Path(srt_path).write_text("1\n00:00:00,100 --> 00:00:01,300\nTap pay fast.\n", encoding="utf-8")
        return doc

    monkeypatch.setattr(tr_mod, "transcribe_audio", _fake_transcribe)

    # 2. Master assembly keeps master_clean.mp4 clean, shifts svg_overlays.json +intro_dur, & calls BGM
    master_res = gw.sb_assemble_master(
        run_dir=str(run_dir),
        enable_intro_outro=True,
        enable_bgm=True,
        enable_ambient_bed=False,
        cleanup_work=True,
    )
    assert master_res["status"] == "ok"
    assert len(bgm_calls) == 1
    assert bgm_calls[0]["library_mode"] == "reuse_or_generate"
    assert master_res["bgm_source"] == "library_reused"
    assert master_res["bgm_track_id"] == "trk_01"
    assert master_res["svg_overlays_composited"] == 2
    assert len(composite_calls) == 1
    assert Path(composite_calls[0]["video_path"]).name == "master_clean.mp4"
    assert [ov["overlay_id"] for ov in composite_calls[0]["overlays"]] == ["s01_sub01", "s02_sub01"]

    raw_overlay_manifest = json.loads((run_dir / "svg_overlays.json").read_text(encoding="utf-8"))
    assert raw_overlay_manifest["schema_version"] == "1.0"
    saved_overlays = overlay_mod.load_svg_overlays_manifest(run_dir / "svg_overlays.json")
    assert len(saved_overlays) == 3
    assert saved_overlays[0]["start_sec"] >= 1.0  # shifted by +intro_dur!
    assert saved_overlays[1]["start_sec"] > saved_overlays[0]["start_sec"]
    assert saved_overlays[2]["deferred"] is False

    # 3. Translated video with Hindi translated_overlays + word_pop=True!
    burn_flags_seen: List[bool] = []
    real_burn = media_mod.burn_subtitles

    def _spy_burn(**kwargs: Any) -> Any:
        burn_flags_seen.append(bool(kwargs.get("word_pop")))
        return real_burn(**kwargs)

    monkeypatch.setattr(media_mod, "burn_subtitles", _spy_burn)
    monkeypatch.setattr(
        tts_mod,
        "generate_tts_audio_tool_fn",
        lambda output_dir, prefix="tr", **kw: _make_tone_wav(
            Path(output_dir) / f"{prefix}.wav", duration_sec=1.0
        ),
    )

    tr_ok = gw.sb_translate_video(
        run_dir=str(run_dir),
        target_language="hindi",
        translated_segments=[
            {"segment_id": "s1", "start_sec": 1.1, "end_sec": 2.3, "text": "टैप करें और भुगतान करें।"}
        ],
        translated_overlays=[
            {"overlay_id": "s01_sub01", "title": "तुरंत भुगतान", "subtitle": "2 सेकंड यूपीआई"}
        ],
        word_pop=True,
    )
    assert tr_ok["status"] == "ok"
    assert tr_ok["translated_overlays_applied"] == 1
    assert tr_ok["word_pop_applied"] is True
    assert burn_flags_seen[-1] is True
    assert (run_dir / "overlays" / "hindi" / "s01_sub01.png").is_file()
    assert (run_dir / "overlays" / "hindi" / "s01_sub01.svg").is_file()

    # 4. Graceful fallback when word_pop transcription errors -> proportional cues (word_pop=False)
    def _boom_transcribe(**kwargs: Any) -> Any:
        del kwargs
        raise RuntimeError("Simulated transcribe outage")

    monkeypatch.setattr(tr_mod, "transcribe_audio", _boom_transcribe)
    tr_fb = gw.sb_translate_video(
        run_dir=str(run_dir),
        target_language="marathi",
        translated_segments=[
            {"segment_id": "s1", "start_sec": 1.1, "end_sec": 2.3, "text": "तुरंत पेमेंट यशस्वी झाले।"}
        ],
        word_pop=True,
    )
    assert tr_fb["status"] == "ok"
    assert tr_fb["word_pop_applied"] is False
    assert burn_flags_seen[-1] is False
