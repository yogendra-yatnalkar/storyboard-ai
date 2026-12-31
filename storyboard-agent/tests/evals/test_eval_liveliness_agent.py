"""Behavioral, real Canvas 2D / SB.* render, and trajectory evals for ``LivelinessAgent`` ($0.00 offline).

Verifies:
1. Model & thinking tiering: RV5 default ``gemini-4-neon`` with ``thinking_level="medium"``,
   plus optional override to ``gemini-4-helium``.
2. Fast ``<1ms`` pre-flight static JS validation (``validate_canvas_js``):
   accepts valid ``renderFrame``, rejects missing ``renderFrame`` and forbidden APIs
   (``fetch``, ``XMLHttpRequest``, ``WebSocket``, ``eval``, ``new Function``,
   ``while(true)``, ``for(;;)``, ``importScripts``) BEFORE launching Chrome.
3. Neon JS codegen + REAL offline headless Chrome/Playwright Canvas 2D + ``window.SB.*`` render:
   - Prompt documents the full ``window.SB.*`` toolkit (``SB.drawDataChart``,
     ``SB.drawAnimatedArrow``, ``SB.drawFlowParticles``, ``SB.renderWebGLGlow``).
   - Saves generated JS strictly inside ``work_dir`` (``liveliness_p1_s2_*.js``).
   - Produces a valid non-empty MP4 with real frame-to-frame motion (zero static freeze!).
   - Records ``LivelinessAgent`` token + thoughts usage in ``RunCostLedger``.
4. Primary RV4/RV5 ``code_animation`` mode: real headless Chrome render exercising
   ``SB.drawDataChart``, ``SB.drawAnimatedArrow``, ``SB.drawFlowParticles``,
   ``SB.drawLayerFloat``, and ``SB.renderWebGLGlow`` at ``1280x720@24fps``.
5. Automatic self-healing JS-error retry & hard retry cap fallback.
6. Real ADK ``LivelinessAgent`` trajectory eval + shared ``tools.adk_tools.animate_panel_liveliness``.
"""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import cv2
import numpy as np
from PIL import Image, ImageDraw

from agents.liveliness_agent import (
    build_default_liveliness_js,
    create_liveliness_agent,
    generate_panel_liveliness,
    validate_canvas_js,
)
from core.config import load_config
from core.run_context import create_run_context, run_context_scope
from tests.evals.eval_harness import (
    ScriptedLlmStep,
    ScriptedMockLlm,
    make_fake_genai_response,
    run_adk_agent_eval,
)
from tools.adk_tools import animate_panel_liveliness
from tools.canvas_animator import CanvasRenderResult


def _create_whiteboard_panel(path: Path) -> Path:
    """Create a realistic 1280x720 whiteboard panel with black ink + warm gold accents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (1280, 720), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Sketch an iron rocket body in black ink + warm gold flame accent
    draw.rectangle([420, 210, 560, 480], outline=(20, 20, 20), width=6)
    draw.polygon([(420, 210), (490, 110), (560, 210)], outline=(20, 20, 20), fill=(212, 160, 23))
    draw.ellipse([700, 250, 920, 470], outline=(20, 20, 20), width=5)
    img.save(path)
    return path


def _encode_rect_mask_b64(width: int, height: int, left: int, top: int, right: int, bottom: int) -> str:
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[top:bottom, left:right] = 255
    ok, encoded = cv2.imencode(".png", mask)
    assert ok
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _create_sam_segmentation_json(path: Path) -> Path:
    """Create a real SAM 3 segmentation JSON matching tools.canvas_animator."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "segmentations": {
            "rocket": {
                "masks_base64": [_encode_rect_mask_b64(1280, 720, 410, 100, 570, 490)],
            },
            "target": {
                "masks_base64": [_encode_rect_mask_b64(1280, 720, 690, 240, 930, 480)],
            },
        }
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


class _ScriptedNeonClient:
    """Offline Neon mock capturing prompts/configs and returning scripted JS responses."""

    def __init__(self, responses: List[str]) -> None:
        self._responses = list(responses)
        self.calls: List[dict[str, Any]] = []
        self.models = self

    def generate_content(self, *, model: str, contents: Any, config: Any = None) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        text = self._responses.pop(0) if self._responses else build_default_liveliness_js()
        return make_fake_genai_response(
            text,
            prompt_tokens=320,
            output_tokens=210,
            thoughts_tokens=190,
        )


def test_liveliness_agent_model_and_medium_thinking_config() -> None:
    """RV5 LivelinessAgent defaults to gemini-4-neon ('medium') and honors helium overrides."""
    cfg = load_config()
    assert cfg.liveliness.model == "gemini-4-neon"
    assert cfg.liveliness.use_motion_primitives_library is True
    agent = create_liveliness_agent(config=cfg)
    assert agent.model == "gemini-4-neon"
    thinking_cfg = getattr(agent.generate_content_config, "thinking_config", None)
    assert thinking_cfg is not None
    assert "medium" in str(getattr(thinking_cfg, "thinking_level", "")).lower()

    # Configurable override to gemini-4-helium must still work cleanly
    helium_cfg = load_config(overrides={"liveliness.model": "gemini-4-helium"})
    helium_agent = create_liveliness_agent(config=helium_cfg)
    assert helium_agent.model == "gemini-4-helium"


def test_liveliness_preflight_static_js_validator() -> None:
    """Pre-flight validator must accept valid renderFrame and reject unsafe/broken JS."""
    valid_js = build_default_liveliness_js(selective_colors=["warm gold"])
    assert validate_canvas_js(valid_js) is None

    assert validate_canvas_js("") is not None
    assert validate_canvas_js("function helper() { return 1; }") is not None

    forbidden_snippets = [
        "function renderFrame(ctx,t,d,a) { fetch('https://example.com'); }",
        "function renderFrame(ctx,t,d,a) { new XMLHttpRequest(); }",
        "function renderFrame(ctx,t,d,a) { new WebSocket('ws://localhost'); }",
        "function renderFrame(ctx,t,d,a) { eval('1+1'); }",
        "function renderFrame(ctx,t,d,a) { new Function('return 1')(); }",
        "function renderFrame(ctx,t,d,a) { while (true) {} }",
        "function renderFrame(ctx,t,d,a) { for (;;) {} }",
        "function renderFrame(ctx,t,d,a) { importScripts('x.js'); }",
    ]
    for snippet in forbidden_snippets:
        err = validate_canvas_js(snippet)
        assert err is not None, f"Expected pre-flight rejection for: {snippet}"


def test_liveliness_neon_codegen_real_chrome_canvas_2d_render_and_work_dir_js(tmp_path: Path) -> None:
    """Exercise REAL offline headless Chrome/Playwright Canvas 2D render + work_dir JS + ledger."""
    cfg = load_config()
    run_ctx = create_run_context(run_id="eval_live_real", output_dir=tmp_path / "run_live", config=cfg)
    run_ctx.ensure_dirs()

    panel_path = _create_whiteboard_panel(run_ctx.work_dir / "panel_1_2.png")
    seg_path = _create_sam_segmentation_json(run_ctx.work_dir / "panel_1_2.seg.json")

    color_bible = {
        "primary_hex": "#E68A00",
        "primary_name": "Saffron Gold",
        "secondary_hex": "#C62828",
        "secondary_name": "Vermilion Crimson",
    }
    valid_js = (
        "```javascript\n"
        + build_default_liveliness_js(selective_colors=["warm gold"], color_bible=color_bible)
        + "\n```"
    )
    assert "#E68A00" in valid_js and "#C62828" in valid_js
    fake_neon = _ScriptedNeonClient([valid_js])

    with run_context_scope(run_ctx):
        res = generate_panel_liveliness(
            panel_image_path=str(panel_path),
            duration_sec=1.2,
            narration="The iron rocket glides cleanly above the battlefield.",
            segmentation_path=str(seg_path),
            selective_colors=["warm gold"],
            color_bible=color_bible,
            scene_id="part_1",
            subscene_id="part_1_sub_2",
            config=cfg,
            client=fake_neon,
        )

    assert res.status == "success", res
    assert res.backend == "canvas_2d"
    assert res.attempts == 1
    assert res.js_retries == 0
    assert res.layers_used >= 2
    assert res.frame_count >= 24
    assert cfg.liveliness.fps == 24
    assert "#E68A00" in str(fake_neon.calls[0]["contents"])
    assert "#C62828" in str(fake_neon.calls[0]["contents"])
    assert "24fps" in str(fake_neon.calls[0]["contents"])
    assert "SB.drawDataChart" in str(fake_neon.calls[0]["contents"])
    assert "SB.drawAnimatedArrow" in str(fake_neon.calls[0]["contents"])
    assert "SB.drawFlowParticles" in str(fake_neon.calls[0]["contents"])
    assert "SB.renderWebGLGlow" in str(fake_neon.calls[0]["contents"])
    assert res.video_path and Path(res.video_path).is_file()
    assert Path(res.video_path).stat().st_size > 1000

    # Generated JS must be stored strictly inside work_dir with liveliness_p1_s2_*.js pattern
    assert res.js_path is not None
    js_file = Path(res.js_path)
    assert js_file.is_file()
    assert js_file.parent.resolve() == run_ctx.work_dir.resolve()
    assert js_file.name.startswith("liveliness_p1_s2_") and js_file.name.endswith(".js")

    # Verify RV5 default Neon model + medium thinking was used and recorded in RunCostLedger
    assert len(fake_neon.calls) == 1
    assert fake_neon.calls[0]["model"] == "gemini-4-neon"
    cost_report = run_ctx.ledger.build_cost_report()
    assert "LivelinessAgent" in cost_report.by_agent
    assert cost_report.totals.thoughts_tokens >= 190

    # Verify non-zero visual motion across rendered video frames (NOT a frozen still!)
    cap = cv2.VideoCapture(res.video_path)
    try:
        frames: List[np.ndarray] = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    assert len(frames) >= 20
    diff_score = float(np.mean(np.abs(frames[0].astype(np.float32) - frames[len(frames) // 2].astype(np.float32))))
    assert diff_score > 0.1, f"Expected lively frame motion, got near-static diff={diff_score}"


def test_liveliness_rv4_primary_code_animator_sb_chart_arrow_and_webgl_real_chrome(
    tmp_path: Path,
) -> None:
    """Exercise RV4 primary code_animation mode using real window.SB.* chart/arrow/WebGL primitives."""
    cfg = load_config()
    run_ctx = create_run_context(run_id="eval_live_sb", output_dir=tmp_path / "run_sb", config=cfg)
    run_ctx.ensure_dirs()

    panel_path = _create_whiteboard_panel(run_ctx.work_dir / "chart_panel.png")
    seg_path = _create_sam_segmentation_json(run_ctx.work_dir / "chart_panel.seg.json")

    sb_chart_js = """
function renderFrame(ctx, t, duration, assets, SB) {
  const w = ctx.canvas.width;
  const h = ctx.canvas.height;
  const p = duration > 0 ? Math.min(1, Math.max(0, t / duration)) : 0;
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(0, 0, w, h);

  if (t === 0) {
    if (assets && assets.panel) {
      ctx.drawImage(assets.panel, 0, 0, w, h);
    }
    return;
  }

  ctx.save();
  SB.applyCamera(ctx, t, duration, { zoom: 1.03, panX: 8, panY: -4 });
  if (assets && assets.panel) {
    ctx.drawImage(assets.panel, 0, 0, w, h);
  }
  const layers = (assets && assets.layers) || [];
  if (layers.length > 0) {
    SB.drawLayerFloat(ctx, layers[0], t, { ampY: 6, freq: 1.1, phase: 0.2 });
  }
  SB.drawDataChart(ctx, {
    type: 'line',
    x: 100,
    y: 440,
    width: 340,
    height: 180,
    values: [45, 58, 72, 84],
    labels: ['2000', '2010', '2020', '2026'],
    color: '#E68A00',
    accent: '#C62828',
    progress: p,
  });
  SB.drawAnimatedArrow(ctx, {
    points: [{ x: 470, y: 520 }, { x: 640, y: 460 }, { x: 820, y: 410 }],
    progress: p,
    color: '#C62828',
    lineWidth: 4,
  });
  SB.drawFlowParticles(ctx, {
    points: [{ x: 470, y: 520 }, { x: 640, y: 460 }, { x: 820, y: 410 }],
    t: t,
    count: 5,
    color: '#E68A00',
  });
  SB.renderWebGLGlow(ctx, t, { x: w * 0.65, y: h * 0.4, radius: 160, color: '#E68A00', intensity: 0.35 });
  ctx.restore();
}
""".strip()

    fake_client = _ScriptedNeonClient([sb_chart_js])
    with run_context_scope(run_ctx):
        res = generate_panel_liveliness(
            panel_image_path=str(panel_path),
            duration_sec=1.2,
            narration="Exchange rates climbed steadily across four decades.",
            visual_description="USD to INR exchange rate line chart with animated flow arrows",
            segmentation_path=str(seg_path),
            is_primary_code_animator=True,
            scene_id="part_1",
            subscene_id="part_1_sub_3",
            config=cfg,
            client=fake_client,
        )

    assert res.status == "success", res
    assert res.backend == "canvas_2d"
    assert res.frame_count >= 24
    assert "PRIMARY POST-DRAWING ANIMATOR" in str(fake_client.calls[0]["contents"])
    assert res.video_path and Path(res.video_path).is_file()

    cap = cv2.VideoCapture(res.video_path)
    try:
        frames: List[np.ndarray] = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    assert len(frames) >= 24
    # Verify real motion from t=0 -> mid -> end!
    diff_mid = float(np.mean(np.abs(frames[0].astype(np.float32) - frames[len(frames) // 2].astype(np.float32))))
    diff_end = float(np.mean(np.abs(frames[0].astype(np.float32) - frames[-1].astype(np.float32))))
    assert diff_mid > 0.25 and diff_end > 0.35, f"Expected rich SB.* motion, got mid={diff_mid}, end={diff_end}"


def test_liveliness_self_healing_retry_on_preflight_and_chrome_js_error(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Verify automatic retry on BOTH pre-flight JS rejection AND Chrome runtime js_error."""
    cfg = load_config()
    run_ctx = create_run_context(run_id="eval_live_retry", output_dir=tmp_path / "run_retry", config=cfg)
    run_ctx.ensure_dirs()
    panel_path = _create_whiteboard_panel(run_ctx.work_dir / "panel.png")
    out_mp4 = run_ctx.work_dir / "healed.mp4"
    out_mp4.write_bytes(b"healed_mp4_payload")

    # Case A: Pre-flight rejection on attempt 1 -> Chrome NOT called on attempt 1 -> heals on attempt 2!
    chrome_calls = {"n": 0}

    def _fake_render_ok(**_kwargs: Any) -> CanvasRenderResult:
        chrome_calls["n"] += 1
        return CanvasRenderResult(
            status="success",
            video_path=str(out_mp4),
            duration_sec=3.0,
            frame_count=75,
            backend="canvas_2d",
        )

    monkeypatch.setattr("agents.liveliness_agent.render_canvas_animation", _fake_render_ok)
    neon_preflight = _ScriptedNeonClient(
        [
            "function renderFrame(ctx,t,d,a) { fetch('https://blocked.test'); }",
            build_default_liveliness_js(),
        ]
    )
    with run_context_scope(run_ctx):
        res_a = generate_panel_liveliness(
            panel_image_path=str(panel_path),
            duration_sec=3.0,
            scene_id="part_1",
            subscene_id="part_1_sub_1",
            config=cfg,
            client=neon_preflight,
        )

    assert res_a.status == "success"
    assert res_a.attempts == 2
    assert res_a.js_retries == 1
    assert chrome_calls["n"] == 1  # Pre-flight stopped attempt 1 BEFORE Chrome!
    assert "fetch()" in str(neon_preflight.calls[1]["contents"])

    # Case B: Chrome runtime js_error on attempt 1 -> exact diagnostic fed to Neon -> heals on attempt 2!
    runtime_calls = {"n": 0}

    def _fake_render_fail_then_succeed(**_kwargs: Any) -> CanvasRenderResult:
        runtime_calls["n"] += 1
        if runtime_calls["n"] == 1:
            return CanvasRenderResult(
                status="js_error",
                js_error="ReferenceError: ghostVar is not defined at renderFrame:3",
                backend="canvas_2d",
            )
        return CanvasRenderResult(
            status="success",
            video_path=str(out_mp4),
            duration_sec=3.0,
            frame_count=75,
            backend="canvas_2d",
        )

    monkeypatch.setattr("agents.liveliness_agent.render_canvas_animation", _fake_render_fail_then_succeed)
    neon_runtime = _ScriptedNeonClient(
        [
            "function renderFrame(ctx,t,d,a) { ctx.fillRect(0,0,ghostVar,10); }",
            build_default_liveliness_js(),
        ]
    )
    with run_context_scope(run_ctx):
        res_b = generate_panel_liveliness(
            panel_image_path=str(panel_path),
            duration_sec=3.0,
            scene_id="part_1",
            subscene_id="part_1_sub_2",
            config=cfg,
            client=neon_runtime,
        )

    assert res_b.status == "success"
    assert res_b.attempts == 2
    assert res_b.js_retries == 1
    assert runtime_calls["n"] == 2
    assert "ghostVar is not defined" in str(neon_runtime.calls[1]["contents"])


def test_liveliness_hard_retry_cap_falls_back_cleanly_to_layered_motion(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """When retries reach max_codegen_retries (2), stop cleanly at 3 attempts & use fallback."""
    cfg = load_config(overrides={"liveliness.max_codegen_retries": 2})
    run_ctx = create_run_context(run_id="eval_live_cap", output_dir=tmp_path / "run_cap", config=cfg)
    run_ctx.ensure_dirs()
    panel_path = _create_whiteboard_panel(run_ctx.work_dir / "panel_cap.png")
    fb_mp4 = run_ctx.work_dir / "fallback_motion.mp4"
    fb_mp4.write_bytes(b"fallback_mp4")

    chrome_attempts = {"n": 0}
    fallback_called = {"n": 0}

    def _always_js_error(**_kwargs: Any) -> CanvasRenderResult:
        chrome_attempts["n"] += 1
        return CanvasRenderResult(
            status="js_error",
            js_error="SyntaxError: Unexpected token '}'",
            backend="canvas_2d",
        )

    def _fake_fallback(**_kwargs: Any) -> CanvasRenderResult:
        fallback_called["n"] += 1
        return CanvasRenderResult(
            status="success",
            video_path=str(fb_mp4),
            duration_sec=4.0,
            frame_count=100,
            backend="python_layered",
        )

    monkeypatch.setattr("agents.liveliness_agent.render_canvas_animation", _always_js_error)
    monkeypatch.setattr("agents.liveliness_agent.render_layered_motion_fallback", _fake_fallback)

    neon_always_broken = _ScriptedNeonClient(
        [
            "function renderFrame(ctx,t,d,a) { broken1(); }",
            "function renderFrame(ctx,t,d,a) { broken2(); }",
            "function renderFrame(ctx,t,d,a) { broken3(); }",
            "function renderFrame(ctx,t,d,a) { SHOULD_NEVER_BE_REACHED(); }",
        ]
    )
    with run_context_scope(run_ctx):
        res = generate_panel_liveliness(
            panel_image_path=str(panel_path),
            duration_sec=4.0,
            scene_id="part_2",
            subscene_id="part_2_sub_1",
            config=cfg,
            client=neon_always_broken,
        )

    assert res.status == "fallback"
    assert res.backend == "python_layered"
    assert res.video_path == str(fb_mp4)
    assert res.attempts == 3  # 1 initial + 2 retries = 3 hard cap!
    assert res.js_retries == 2
    assert chrome_attempts["n"] == 3
    assert len(neon_always_broken.calls) == 3
    assert fallback_called["n"] == 1


def test_liveliness_adk_agent_trajectory_and_shared_tool_facade(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Run real ADK LivelinessAgent through Runner AND verify shared adk_tools facade."""
    cfg = load_config()
    run_ctx = create_run_context(run_id="eval_adk_live", output_dir=tmp_path / "adk_live", config=cfg)
    run_ctx.ensure_dirs()
    panel_path = _create_whiteboard_panel(run_ctx.work_dir / "adk_panel.png")
    live_mp4 = run_ctx.work_dir / "adk_liveliness.mp4"
    live_mp4.write_bytes(b"adk_liveliness_mp4")

    monkeypatch.setattr(
        "agents.liveliness_agent.render_canvas_animation",
        lambda **_kw: CanvasRenderResult(
            status="success",
            video_path=str(live_mp4),
            duration_sec=2.5,
            frame_count=62,
            backend="canvas_2d",
        ),
    )
    monkeypatch.setattr(
        "tools.utils.get_genai_client",
        lambda **_kw: _ScriptedNeonClient([build_default_liveliness_js()]),
    )

    mock_llm = ScriptedMockLlm(
        model="gemini-4-neon",
        steps=[
            ScriptedLlmStep(
                tool_name="animate_panel_liveliness_tool",
                tool_args={
                    "panel_image_path": str(panel_path),
                    "duration_sec": 2.5,
                    "narration": "Smooth whiteboard continuation.",
                    "scene_number": 1,
                    "subscene_number": 1,
                },
                thoughts_tokens=140,
            ),
            ScriptedLlmStep(text="Generated zero-jump-cut Canvas 2D liveliness continuation."),
        ],
    )
    agent = create_liveliness_agent(config=cfg, model=mock_llm)
    res = asyncio.run(
        run_adk_agent_eval(
            agent=agent,
            prompt="Animate panel 1.1 for 2.5 seconds after hand-drawing.",
            run_context=run_ctx,
            rubric_fn=lambda traj, state, _txt: [
                ("tool_called", traj.count("animate_panel_liveliness_tool") == 1, str(traj.tool_names)),
                (
                    "state_recorded",
                    state.get("part_1_sub_1_liveliness", {}).get("status") == "success",
                    str(state.get("part_1_sub_1_liveliness")),
                ),
            ],
        )
    )
    assert res.passed_all, res.rubric_results
    assert res.total_cost_usd > 0.0

    # Also verify shared tools.adk_tools.animate_panel_liveliness facade cleanly delegates
    fake_ctx = SimpleNamespace(agent_name="SceneProducerAgent", state={})
    with run_context_scope(run_ctx):
        facade_out = json.loads(
            animate_panel_liveliness(
                fake_ctx,
                panel_image_path=str(panel_path),
                duration_sec=2.5,
                narration="Facade test.",
                scene_number=1,
                subscene_number=3,
            )
        )
    assert facade_out["status"] == "success"
    assert facade_out["video_path"] == str(live_mp4)
    assert fake_ctx.state["part_1_sub_3_liveliness"]["status"] == "success"
