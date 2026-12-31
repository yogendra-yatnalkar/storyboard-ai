"""Offline unit tests for tools/image_gen_tool.py and tools/grid_panel_tool.py ($0.00 spend)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Tuple

import cv2
import numpy as np
import pytest
from PIL import Image

from core.config import BudgetConfig, PricingConfig, StoryboardConfig
from core.pricing_registry import PricingRegistry
from core.run_context import create_run_context, run_context_scope
from state import PanelPlan, ScenePlan
from tools.grid_panel_tool import (
    _prepare_reference_image_part,
    build_grid_prompt,
    evaluate_grid_quality,
    generate_storyboard_grid,
    generate_storyboard_grid_2x2,
    generate_storyboard_grid_3x2,
    lift_near_white_paper_floor,
    normalize_reference_image_to_png,
    resolve_grid_layout,
    slice_2x2_grid_into_panels,
    slice_3x2_grid_into_panels,
    slice_grid_into_panels,
)
from tools.image_gen_tool import generate_image, image_gen_tool_fn


def _make_png_bytes(width: int = 320, height: int = 180, color: Tuple[int, int, int] = (255, 255, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_synthetic_grid(
    path: Path,
    rows: int = 2,
    cols: int = 3,
    width: int = 1800,
    height: int = 1012,
    draw_frames: bool = True,
    mark_top_left_corner: bool = True,
) -> Path:
    """Draws a crisp whiteboard grid with black borders, selective-color subjects, and corner art."""
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    gutter_x = 40
    gutter_y = 40
    cell_w = (width - gutter_x * (cols + 1)) // cols
    cell_h = (height - gutter_y * (rows + 1)) // rows

    for row_idx in range(rows):
        for col_idx in range(cols):
            left_x = gutter_x + col_idx * (cell_w + gutter_x)
            top_y = gutter_y + row_idx * (cell_h + gutter_y)
            right_x = left_x + cell_w
            bottom_y = top_y + cell_h

            if draw_frames:
                cv2.rectangle(canvas, (left_x, top_y), (right_x, bottom_y), (10, 10, 10), thickness=6)

            # Distinct interior selective-color circle in center of panel
            center_x = (left_x + right_x) // 2
            center_y = (top_y + bottom_y) // 2
            cv2.circle(canvas, (center_x, center_y), min(cell_w, cell_h) // 6, (40, 40, 198), thickness=-1)
            cv2.circle(canvas, (center_x, center_y), min(cell_w, cell_h) // 6, (15, 15, 15), thickness=4)

            if mark_top_left_corner:
                # Place deliberate artwork inside the top-left 12%x15% zone (well inside frame inset)
                # Old destructive eraser would wipe this to pure white!
                art_x = left_x + max(18, int(cell_w * 0.06))
                art_y = top_y + max(18, int(cell_h * 0.06))
                cv2.circle(canvas, (art_x, art_y), 10, (20, 20, 20), thickness=-1)

    cv2.imwrite(str(path), canvas)
    return path


class _FakeImagePart:
    def __init__(self, png_bytes: bytes) -> None:
        self.inline_data = SimpleNamespace(data=png_bytes, mime_type="image/png")
        self.text = None

    def as_image(self) -> Image.Image:
        return Image.open(io.BytesIO(self.inline_data.data))


class _FakeModelsAPI:
    def __init__(self, responses: List[Any]) -> None:
        self._responses = list(responses)
        self.calls: List[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self._responses:
            raise RuntimeError("No fake responses remaining")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class _FakeBatchesAPI:
    def __init__(self, states: List[str], response: Any = None, fail_create: bool = False) -> None:
        self._states = list(states)
        self._response = response
        self._fail_create = fail_create
        self.create_calls: List[dict[str, Any]] = []
        self.get_calls: List[str] = []

    def create(self, *, model: str, src: Any, config: Any = None) -> Any:
        self.create_calls.append({"model": model, "src": src, "config": config})
        if self._fail_create:
            raise RuntimeError("Batch quota unavailable")
        first_state = self._states.pop(0) if self._states else "JOB_STATE_SUCCEEDED"
        dest = (
            SimpleNamespace(inlined_responses=[SimpleNamespace(response=self._response, error=None)])
            if first_state == "JOB_STATE_SUCCEEDED"
            else None
        )
        return SimpleNamespace(name="batches/job_123", state=first_state, dest=dest)

    def get(self, *, name: str) -> Any:
        self.get_calls.append(name)
        nxt_state = self._states.pop(0) if self._states else "JOB_STATE_SUCCEEDED"
        dest = (
            SimpleNamespace(inlined_responses=[SimpleNamespace(response=self._response, error=None)])
            if nxt_state == "JOB_STATE_SUCCEEDED"
            else None
        )
        return SimpleNamespace(name=name, state=nxt_state, dest=dest)


def _make_offline_pricing(tmp_path: Path) -> PricingRegistry:
    return PricingRegistry(
        pricing_config=PricingConfig(auto_fetch_online=False),
        cache_path=tmp_path / "pricing_cache.json",
    )


class TestImageGenTool:
    """Verify model-agnostic ImageGen wrapper, minimal thinking, Batch API, cost ledger, uuid8."""

    def test_nano_banana_3_passes_minimal_thinking_image_config_and_exact_ledger_cost(
        self, tmp_path: Path
    ) -> None:
        pricing = _make_offline_pricing(tmp_path)
        ctx = create_run_context(
            run_id="run_img_minimal",
            output_dir=tmp_path / "run_img",
            config=StoryboardConfig(),
            pricing_registry=pricing,
        )

        # Real Phase-0 #9 usage metadata with minimal thoughts (~$0.052)
        usage = SimpleNamespace(
            prompt_token_count=490,
            candidates_token_count=1680,
            thoughts_token_count=120,
        )
        fake_resp = SimpleNamespace(
            parts=[_FakeImagePart(_make_png_bytes())],
            usage_metadata=usage,
            grounding_metadata=None,
        )
        fake_models = _FakeModelsAPI([fake_resp])
        fake_client = SimpleNamespace(models=fake_models)

        # Create 4 reference files to verify max_references=3 cap
        ref_paths = []
        for idx in range(4):
            ref_file = tmp_path / f"ref_{idx}.png"
            ref_file.write_bytes(_make_png_bytes(64, 64))
            ref_paths.append(str(ref_file))

        with run_context_scope(ctx):
            res = generate_image(
                prompt="A crisp whiteboard rocket diagram",
                reference_image_paths=ref_paths,
                client=fake_client,
                scene_id="scene_01",
            )

        assert res.succeeded is True
        assert res.image_path is not None
        assert Path(res.image_path).is_file()
        assert Path(res.image_path).parent == ctx.work_dir.resolve()
        assert res.model_id == "gemini-nano-banana-3"
        assert res.resolution == "2K"
        assert res.aspect_ratio == "16:9"
        assert res.used_batch is False
        assert res.reference_count == 3  # Strictly capped at cfg.reference_search.max_references

        assert len(fake_models.calls) == 1
        call = fake_models.calls[0]
        assert call["model"] == "gemini-nano-banana-3"
        assert len(call["contents"]) == 4  # 1 text prompt + 3 capped ref images
        gen_cfg = call["config"]
        assert gen_cfg.image_config is not None
        assert gen_cfg.image_config.aspect_ratio == "16:9"
        assert gen_cfg.image_config.image_size == "2K"
        assert gen_cfg.thinking_config is not None
        assert str(gen_cfg.thinking_config.thinking_level).upper().endswith("MINIMAL")
        assert gen_cfg.response_modalities == ["IMAGE"]

        # Exact cost without double-billing image output tokens:
        # 490 in @ $1.50/1M + $0.0504 (2K) + 120 thoughts @ $7.50/1M = $0.052035
        report = ctx.ledger.build_cost_report()
        expected = (490 / 1e6) * 1.50 + 0.0504 + (120 / 1e6) * 7.50
        assert report.totals.images_generated == 1
        assert report.totals.thoughts_tokens == 120
        assert report.total_cost_usd == pytest.approx(expected, abs=1e-6)
        assert "scene_01" in report.by_scene

    def test_collision_free_uuid8_filenames_and_backward_compat_fn(self, tmp_path: Path) -> None:
        pricing = _make_offline_pricing(tmp_path)
        ctx = create_run_context(
            run_id="run_uuid",
            output_dir=tmp_path / "run_uuid",
            config=StoryboardConfig(),
            pricing_registry=pricing,
        )
        fake_models = _FakeModelsAPI(
            [
                SimpleNamespace(parts=[_FakeImagePart(_make_png_bytes())], usage_metadata=None),
                SimpleNamespace(parts=[_FakeImagePart(_make_png_bytes())], usage_metadata=None),
            ]
        )
        fake_client = SimpleNamespace(models=fake_models)

        with run_context_scope(ctx):
            path_a = image_gen_tool_fn("First panel", client=fake_client)
            path_b = image_gen_tool_fn("Second panel", client=fake_client)

        assert path_a is not None and path_b is not None
        assert path_a != path_b
        assert Path(path_a).parent == ctx.work_dir.resolve()
        assert Path(path_b).parent == ctx.work_dir.resolve()

    def test_batch_api_gated_by_config_with_clean_live_fallback(self, tmp_path: Path) -> None:
        pricing = _make_offline_pricing(tmp_path)

        # Case 1: batch_api_mode=True + supported model -> executes via client.batches
        batch_cfg = StoryboardConfig().with_overrides({"execution.batch_api_mode": True})
        ctx_batch = create_run_context(
            run_id="run_batch_ok",
            output_dir=tmp_path / "run_batch_ok",
            config=batch_cfg,
            pricing_registry=pricing,
        )
        batch_resp = SimpleNamespace(
            parts=[_FakeImagePart(_make_png_bytes())],
            usage_metadata=SimpleNamespace(prompt_token_count=200, candidates_token_count=1680),
        )
        fake_batches = _FakeBatchesAPI(
            states=["JOB_STATE_RUNNING", "JOB_STATE_SUCCEEDED"],
            response=batch_resp,
        )
        fake_models = _FakeModelsAPI([])
        client_batch = SimpleNamespace(models=fake_models, batches=fake_batches)

        with run_context_scope(ctx_batch):
            res_batch = generate_image(
                prompt="Batch 2K grid",
                client=client_batch,
                batch_poll_interval=0.0,
            )

        assert res_batch.succeeded is True
        assert res_batch.used_batch is True
        assert len(fake_batches.create_calls) == 1
        assert len(fake_batches.get_calls) == 1
        assert len(fake_models.calls) == 0
        # Batch mode gets 50% discount on nano-banana-3 ($0.0252 for 2K)
        assert ctx_batch.ledger.events[0].batch_mode is True
        assert ctx_batch.ledger.total_cost_usd < 0.03

        # Case 2: Batch API fails -> cleanly falls back to live generate_content
        ctx_fb = create_run_context(
            run_id="run_batch_fb",
            output_dir=tmp_path / "run_batch_fb",
            config=batch_cfg,
            pricing_registry=pricing,
        )
        live_resp = SimpleNamespace(parts=[_FakeImagePart(_make_png_bytes())], usage_metadata=None)
        fake_batches_fail = _FakeBatchesAPI(states=[], fail_create=True)
        fake_models_fb = _FakeModelsAPI([live_resp])
        client_fb = SimpleNamespace(models=fake_models_fb, batches=fake_batches_fail)

        with run_context_scope(ctx_fb):
            res_fb = generate_image(prompt="Fallback grid", client=client_fb, batch_poll_interval=0.0)

        assert res_fb.succeeded is True
        assert res_fb.used_batch is False
        assert len(fake_models_fb.calls) == 1
        assert ctx_fb.ledger.events[0].batch_mode is False

    def test_budget_hard_cap_blocks_image_gen_and_reference_retry_fallback(
        self, tmp_path: Path
    ) -> None:
        pricing = _make_offline_pricing(tmp_path)
        capped_cfg = StoryboardConfig(
            budget=BudgetConfig(warn_at_usd=0.01, max_run_usd=0.02, enforce_hard_cap=True)
        )
        ctx = create_run_context(
            run_id="run_capped",
            output_dir=tmp_path / "run_capped",
            config=capped_cfg,
            pricing_registry=pricing,
        )
        ctx.ledger.record_image_generation("gemini-nano-banana-3", count=1, resolution="2K")
        fake_models = _FakeModelsAPI([])
        client = SimpleNamespace(models=fake_models)

        with run_context_scope(ctx):
            aborted = generate_image(prompt="Blocked", client=client)
        assert aborted.succeeded is False
        assert aborted.image_path is None
        assert len(fake_models.calls) == 0

        # Reference error retries text-only cleanly
        ref_img = tmp_path / "portrait.png"
        ref_img.write_bytes(_make_png_bytes(64, 64))
        ok_resp = SimpleNamespace(parts=[_FakeImagePart(_make_png_bytes())], usage_metadata=None)
        retry_models = _FakeModelsAPI([RuntimeError("Ref rejected"), ok_resp])
        ctx_retry = create_run_context(
            run_id="run_retry",
            output_dir=tmp_path / "run_retry",
            config=StoryboardConfig(),
            pricing_registry=pricing,
        )
        with run_context_scope(ctx_retry):
            res_retry = generate_image(
                prompt="Historical scene",
                reference_image_path=str(ref_img),
                client=SimpleNamespace(models=retry_models),
            )
        assert res_retry.succeeded is True
        assert res_retry.reference_count == 0
        assert len(retry_models.calls) == 2


class TestGridPanelTool:
    """Verify whiteboard prompt DNA, 3x2 + 2x2 layouts, border-stripped CV slicer, Vision QA."""

    def test_whiteboard_selective_color_prompt_dna_for_3x2_and_2x2(self) -> None:
        plan = ScenePlan(
            scene_number=1,
            narration="Mysore iron rockets changed warfare in 1780.",
            description="Tipu Sultan rocket arsenal",
            visual_setup="Clean whiteboard history",
            panels=[
                PanelPlan(1, "Beat 1", "Tipu Sultan inspecting an iron rocket tube"),
                PanelPlan(2, "Beat 2", "Cutaway diagram of gunpowder tube"),
                PanelPlan(3, "Beat 3", "Soldiers launching rockets from rampart"),
                PanelPlan(4, "Beat 4", "Rockets arcing over Srirangapatna Fort"),
            ],
        )

        prompt_3x2 = build_grid_prompt(plan, layout="3x2")
        assert "3x2" in prompt_3x2
        assert "exactly 6 rectangular panels" in prompt_3x2
        assert "#FFFFFF" in prompt_3x2
        assert "selective-color" in prompt_3x2.lower()
        assert "ZERO human hands" in prompt_3x2
        assert "ZERO cross-hatching" in prompt_3x2
        assert "'P1'" in prompt_3x2
        assert "top-left" in prompt_3x2.lower()
        assert "bottom-right" in prompt_3x2.lower()

        prompt_2x2 = build_grid_prompt(plan, layout="2x2")
        assert "2x2" in prompt_2x2
        assert "exactly 4 rectangular panels" in prompt_2x2
        assert "FULL-BLEED 16:9 widescreen" in prompt_2x2
        assert resolve_grid_layout("2x2") == (2, 2)
        assert resolve_grid_layout("3x3") == (3, 3)
        assert resolve_grid_layout("3x2") == (2, 3)
        # Default RV2 config resolves directly to full-bleed 2x2 (4 native 16:9 panels)
        assert resolve_grid_layout(config=StoryboardConfig()) == (2, 2)

        prompt_3x3 = build_grid_prompt(plan, layout="3x3")
        assert "3x3" in prompt_3x3
        assert "exactly 9 rectangular panels" in prompt_3x3
        assert "FULL-BLEED 16:9 widescreen" in prompt_3x3
        assert "middle-left" in prompt_3x3.lower()
        assert "center" in prompt_3x3.lower()

    def test_border_stripped_slicer_3x2_and_2x2_preserves_top_left_artwork(
        self, tmp_path: Path
    ) -> None:
        pricing = _make_offline_pricing(tmp_path)
        ctx = create_run_context(
            run_id="run_slice",
            output_dir=tmp_path / "run_slice",
            config=StoryboardConfig(),
            pricing_registry=pricing,
        )

        grid_3x2 = _make_synthetic_grid(
            tmp_path / "grid_3x2.png", rows=2, cols=3, draw_frames=True, mark_top_left_corner=True
        )
        with run_context_scope(ctx):
            panels_6 = slice_3x2_grid_into_panels(str(grid_3x2))

        assert len(panels_6) == 6
        assert len(set(panels_6)) == 6
        for panel_path in panels_6:
            p_file = Path(panel_path)
            assert p_file.is_file()
            assert p_file.parent == ctx.work_dir.resolve()
            img = cv2.imread(panel_path)
            assert img is not None
            assert img.shape[:2] == (720, 1280)

            # Outer border of sliced panel must be pure white (black frame completely stripped)
            assert float(np.mean(img[:4, :, :])) > 250.0
            assert float(np.mean(img[-4:, :, :])) > 250.0
            assert float(np.mean(img[:, :4, :])) > 250.0
            assert float(np.mean(img[:, -4:, :])) > 250.0

            # CRITICAL: Top-left 12%x15% artwork MUST NOT be erased!
            top_left_region = img[: int(720 * 0.20), : int(1280 * 0.20)]
            dark_pixels = int(np.sum(cv2.cvtColor(top_left_region, cv2.COLOR_BGR2GRAY) < 120))
            assert dark_pixels > 20, "Top-left panel artwork was unexpectedly erased!"

        # Test 2x2 native layout via config
        cfg_2x2 = StoryboardConfig().with_overrides(
            {"image_gen.grid_rows": 2, "image_gen.grid_cols": 2, "image_gen.panels_per_scene": 4}
        )
        grid_2x2 = _make_synthetic_grid(
            tmp_path / "grid_2x2.png", rows=2, cols=2, width=1600, height=900, draw_frames=True
        )
        panels_4 = slice_grid_into_panels(
            str(grid_2x2), output_dir=str(tmp_path / "out_2x2"), config=cfg_2x2
        )
        assert len(panels_4) == 4
        for panel_file in panels_4:
            img = cv2.imread(panel_file)
            assert img is not None and img.shape[:2] == (720, 1280)

        # Test geometric gutter fallback when there are no black panel frames
        frameless = _make_synthetic_grid(
            tmp_path / "grid_frameless.png", rows=2, cols=3, draw_frames=False
        )
        panels_fb = slice_3x2_grid_into_panels(str(frameless), output_dir=str(tmp_path / "out_fb"))
        assert len(panels_fb) == 6

    def test_generate_storyboard_grid_wrappers_and_vision_qa_helium_medium(
        self, tmp_path: Path
    ) -> None:
        pricing = _make_offline_pricing(tmp_path)
        ctx = create_run_context(
            run_id="run_qa",
            output_dir=tmp_path / "run_qa",
            config=StoryboardConfig(),
            pricing_registry=pricing,
        )

        grid_img = _make_synthetic_grid(tmp_path / "grid_for_qa.png", rows=2, cols=3)
        grid_bytes = grid_img.read_bytes()

        qa_payload = {
            "detected_panel_count": 6,
            "has_hands_or_tools": False,
            "has_panel_numbers": False,
            "has_grid_artifacts": False,
            "overall_score": 9,
            "issues": [],
            "panels_needing_svg_overlay": [2],
            "panel_assessments": [
                {
                    "panel_number": 1,
                    "has_hands_or_tools": False,
                    "has_artifacts": False,
                    "detected_text": "MYSORE ROCKETS 1780",
                    "text_quality_score": 10,
                    "needs_svg_overlay": False,
                },
                {
                    "panel_number": 2,
                    "has_hands_or_tools": False,
                    "has_artifacts": False,
                    "detected_text": "",
                    "text_quality_score": 0,
                    "needs_svg_overlay": True,
                    "recommended_callout_text": "IRON-CASED ROCKET",
                    "whitespace_box_pct": {"x": 6, "y": 4, "w": 48, "h": 14},
                },
            ],
        }
        fake_models = _FakeModelsAPI(
            [
                SimpleNamespace(
                    parts=[_FakeImagePart(grid_bytes)],
                    usage_metadata=SimpleNamespace(prompt_token_count=300, candidates_token_count=1680),
                ),
                SimpleNamespace(
                    text=json.dumps(qa_payload),
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=1200,
                        candidates_token_count=180,
                        thoughts_token_count=220,
                    ),
                ),
            ]
        )
        fake_client = SimpleNamespace(models=fake_models)

        plan = {"scene_number": 1, "description": "Mysore rockets", "panels": ["P1", "P2"]}
        with run_context_scope(ctx):
            saved_grid = generate_storyboard_grid_3x2(plan, client=fake_client)
            assert saved_grid is not None and Path(saved_grid).is_file()

            qa_report = evaluate_grid_quality(
                grid_image_path=saved_grid,
                expected_panel_count=6,
                expected_texts={1: "MYSORE ROCKETS 1780", 2: "IRON-CASED ROCKET"},
                client=fake_client,
                scene_id="scene_01",
            )

        assert qa_report.passed is True
        assert qa_report.detected_panel_count == 6
        assert qa_report.has_hands_or_tools is False
        assert qa_report.panels_needing_svg_overlay == [2]
        assert qa_report.model_id == "gemini-4-helium"

        # Verify Vision QA called gemini-4-helium with thinking_level=MEDIUM
        qa_call = fake_models.calls[1]
        assert qa_call["model"] == "gemini-4-helium"
        assert str(qa_call["config"].thinking_config.thinking_level).upper().endswith("MEDIUM")

        # Verify both image gen and Vision QA were recorded cleanly in RunCostLedger
        report = ctx.ledger.build_cost_report()
        assert report.totals.images_generated == 1
        assert report.totals.thoughts_tokens == 220

        # Verify 2x2 grid generation helper works directly
        fake_models_2x2 = _FakeModelsAPI(
            [SimpleNamespace(parts=[_FakeImagePart(grid_bytes)], usage_metadata=None)]
        )
        with run_context_scope(ctx):
            grid_2x2_path = generate_storyboard_grid(
                plan, layout="2x2", client=SimpleNamespace(models=fake_models_2x2)
            )
        assert grid_2x2_path is not None and "grid_2x2" in Path(grid_2x2_path).name

    def test_vision_qa_fails_when_hands_or_wrong_panel_count_detected(self, tmp_path: Path) -> None:
        grid_img = _make_synthetic_grid(tmp_path / "bad_grid.png", rows=2, cols=3)
        bad_payload = {
            "detected_panel_count": 5,
            "has_hands_or_tools": True,
            "has_panel_numbers": True,
            "has_grid_artifacts": True,
            "overall_score": 4,
            "issues": ["Visible hand holding marker in panel 3"],
            "panels_needing_svg_overlay": [],
            "panel_assessments": [],
        }
        fake_client = SimpleNamespace(
            models=_FakeModelsAPI([SimpleNamespace(text=json.dumps(bad_payload), usage_metadata=None)])
        )
        qa_report = evaluate_grid_quality(
            grid_image_path=str(grid_img),
            expected_panel_count=6,
            client=fake_client,
        )
        assert qa_report.passed is False
        assert qa_report.has_hands_or_tools is True
        assert qa_report.detected_panel_count == 5
        assert any("Panel count mismatch" in msg for msg in qa_report.issues)

    def test_paper_floor_lift_eliminates_pillarbox_seam_while_preserving_ink_and_gold(
        self, tmp_path: Path
    ) -> None:
        # 1. Direct pixel-level verification of smooth near-white paper-floor lift
        # BGR values: #F6F6F2 -> (242,246,246), #EBEBEB -> (235,235,235),
        # black ink -> (18,18,18), selective gold #D4A017 -> (23,160,212),
        # bright gold highlight #FFD54F -> (79,213,255), crimson #C62828 -> (40,40,198)
        swatch = np.array(
            [
                [
                    [242, 246, 246],  # #F6F6F2 off-white paper -> MUST lift to (255,255,255)
                    [235, 235, 235],  # >=235 threshold -> MUST lift to (255,255,255)
                    [225, 225, 225],  # Mid-ramp smooth blend -> strictly between 225 and 255
                    [18, 18, 18],     # Crisp black ink -> MUST remain exact (18,18,18)
                    [23, 160, 212],   # Selective gold #D4A017 -> MUST remain exact
                    [79, 213, 255],   # Bright gold highlight -> MUST remain exact (no R-clip)
                    [40, 40, 198],    # Selective crimson #C62828 -> MUST remain exact
                ]
            ],
            dtype=np.uint8,
        )
        lifted = lift_near_white_paper_floor(swatch)
        assert tuple(int(v) for v in lifted[0, 0]) == (255, 255, 255)
        assert tuple(int(v) for v in lifted[0, 1]) == (255, 255, 255)
        assert 225 < int(lifted[0, 2, 0]) < 255
        assert tuple(int(v) for v in lifted[0, 3]) == (18, 18, 18)
        assert tuple(int(v) for v in lifted[0, 4]) == (23, 160, 212)
        assert tuple(int(v) for v in lifted[0, 5]) == (79, 213, 255)
        assert tuple(int(v) for v in lifted[0, 6]) == (40, 40, 198)

        # 2. End-to-end slice_grid_into_panels on a 3x2 grid with #F6F6F2 off-white paper panels
        height, width = 1012, 1800
        grid = np.full((height, width, 3), 255, dtype=np.uint8)
        gutter = 40
        cell_w = (width - gutter * 4) // 3
        cell_h = (height - gutter * 3) // 2

        for row_idx in range(2):
            for col_idx in range(3):
                left_x = gutter + col_idx * (cell_w + gutter)
                top_y = gutter + row_idx * (cell_h + gutter)
                right_x = left_x + cell_w
                bottom_y = top_y + cell_h
                # Fill interior with off-white #F6F6F2 paper (BGR = 242, 246, 246)
                grid[top_y:bottom_y, left_x:right_x] = (242, 246, 246)
                # Black panel frame border
                cv2.rectangle(grid, (left_x, top_y), (right_x, bottom_y), (15, 15, 15), thickness=6)
                # Selective gold dot + bold black outline in panel center
                center_x = (left_x + right_x) // 2
                center_y = (top_y + bottom_y) // 2
                cv2.circle(grid, (center_x, center_y), 52, (23, 160, 212), thickness=-1)
                cv2.circle(grid, (center_x, center_y), 52, (15, 15, 15), thickness=6)

        grid_path = tmp_path / "offwhite_grid_3x2.png"
        cv2.imwrite(str(grid_path), grid)

        panels = slice_3x2_grid_into_panels(
            str(grid_path), output_dir=str(tmp_path / "out_seamless")
        )
        assert len(panels) == 6

        for panel_file in panels:
            sliced = cv2.imread(panel_file)
            assert sliced is not None
            assert sliced.shape[:2] == (720, 1280)

            # Verify zero pillarbox seam: BOTH the outer canvas margin AND the inner paper margin
            # inside the pasted panel area are pure #FFFFFF (255, 255, 255)!
            # Check vertical strips spanning x=0..240 (crosses the left pillarbox boundary!)
            left_paper_band = sliced[60:660, 0:240]
            right_paper_band = sliced[60:660, 1040:1280]
            assert int(np.min(left_paper_band)) == 255
            assert int(np.min(right_paper_band)) == 255

            # Verify black ink outline & vibrant selective gold #D4A017 remain crisp in center
            center_patch = sliced[240:480, 500:780]
            black_ink_px = int(
                np.sum(
                    (center_patch[:, :, 0] < 40)
                    & (center_patch[:, :, 1] < 40)
                    & (center_patch[:, :, 2] < 40)
                )
            )
            gold_px = int(
                np.sum(
                    (center_patch[:, :, 0] < 60)
                    & (center_patch[:, :, 1] > 140)
                    & (center_patch[:, :, 2] > 190)
                )
            )
            assert black_ink_px > 500
            assert gold_px > 4000

    def test_full_bleed_2x2_and_3x3_edge_to_edge_16_9_without_side_bars(
        self, tmp_path: Path
    ) -> None:
        """Verifies 2x2 (4 panels) and 3x3 (9 panels) fill 100% edge-to-edge 1280x720."""
        for layout_name, rows, cols, expected_count in (
            ("2x2", 2, 2, 4),
            ("3x3", 3, 3, 9),
        ):
            grid_h, grid_w = 1530, 2720
            grid = np.full((grid_h, grid_w, 3), 255, dtype=np.uint8)
            gutter = 36
            cell_w = (grid_w - gutter * (cols + 1)) // cols
            cell_h = (grid_h - gutter * (rows + 1)) // rows

            for row_idx in range(rows):
                for col_idx in range(cols):
                    left_x = gutter + col_idx * (cell_w + gutter)
                    top_y = gutter + row_idx * (cell_h + gutter)
                    right_x = left_x + cell_w
                    bottom_y = top_y + cell_h
                    # Draw black frame around cell
                    cv2.rectangle(
                        grid, (left_x, top_y), (right_x, bottom_y), (12, 12, 12), thickness=6
                    )
                    # Draw full-width horizontal crimson horizon band spanning edge-to-edge inside cell
                    # (well inside the >=1.5% frame inset so it proves 100% edge-to-edge bleed!)
                    band_y0 = top_y + int(cell_h * 0.45)
                    band_y1 = top_y + int(cell_h * 0.55)
                    inset = max(12, int(cell_w * 0.02))
                    grid[band_y0:band_y1, left_x + inset : right_x - inset] = (40, 40, 198)

            grid_file = tmp_path / f"fullbleed_{layout_name}.png"
            cv2.imwrite(str(grid_file), grid)

            if layout_name == "2x2":
                panels = slice_2x2_grid_into_panels(
                    str(grid_file), output_dir=str(tmp_path / f"out_{layout_name}")
                )
            else:
                panels = slice_grid_into_panels(
                    str(grid_file),
                    layout="3x3",
                    output_dir=str(tmp_path / f"out_{layout_name}"),
                )

            assert len(panels) == expected_count
            for panel_file in panels:
                sliced = cv2.imread(panel_file)
                assert sliced is not None
                assert sliced.shape[:2] == (720, 1280)
                # Edge-to-edge check: crimson band MUST reach x=4 on the far left AND x=1275 on the far right!
                # (Would FAIL if any 95%/96% shrink margin or side whitespace bar existed!)
                mid_row = sliced[360]
                assert int(mid_row[4, 2]) > 170 and int(mid_row[4, 0]) < 80
                assert int(mid_row[1275, 2]) > 170 and int(mid_row[1275, 0]) < 80

        # Also verify generate_storyboard_grid_2x2 helper cleanly routes layout="2x2"
        fake_models = _FakeModelsAPI(
            [SimpleNamespace(parts=[_FakeImagePart(_make_png_bytes(640, 360))], usage_metadata=None)]
        )
        out_2x2 = generate_storyboard_grid_2x2(
            {"scene_number": 2, "description": "Full bleed test", "panels": ["A", "B", "C", "D"]},
            output_dir=str(tmp_path / "gen_2x2"),
            client=SimpleNamespace(models=fake_models),
        )
        assert out_2x2 is not None and "grid_2x2" in Path(out_2x2).name

    def test_color_bible_prompt_and_proactive_marathi_svg_callout_vision_qa(
        self, tmp_path: Path
    ) -> None:
        bible = {
            "primary_hex": "#E68A00",
            "primary_name": "Saffron Gold",
            "secondary_hex": "#C62828",
            "secondary_name": "Vermilion Crimson",
        }
        plan = {
            "scene_number": 1,
            "description": "Sant Dnyaneshwar in Alandi",
            "panels": ["Young saint composing verses by the river", "Villagers listening in awe"],
        }
        prompt = build_grid_prompt(plan, layout="2x2", color_bible=bible)
        assert "Saffron Gold (#E68A00)" in prompt
        assert "Vermilion Crimson (#C62828)" in prompt

        grid_img = _make_synthetic_grid(tmp_path / "marathi_grid_2x2.png", rows=2, cols=2)
        qa_payload = {
            "detected_panel_count": 4,
            "has_hands_or_tools": False,
            "has_panel_numbers": False,
            "has_grid_artifacts": False,
            "overall_score": 9,
            "issues": [],
            "panels_needing_svg_overlay": [],
            "panel_assessments": [
                {
                    "panel_number": 1,
                    "has_hands_or_tools": False,
                    "has_artifacts": False,
                    "detected_text": "",
                    "text_quality_score": 10,
                    "needs_svg_overlay": False,
                    "suggested_callout": {
                        "text": "संत ज्ञानेश्वर • आळंदी",
                        "subtitle": "इ.स. १२९०",
                        "x_pct": 5.0,
                        "y_pct": 4.0,
                        "max_width_pct": 44.0,
                        "style": "card",
                    },
                }
            ],
        }
        fake_models = _FakeModelsAPI(
            [SimpleNamespace(text=json.dumps(qa_payload), usage_metadata=None)]
        )
        qa_report = evaluate_grid_quality(
            grid_image_path=str(grid_img),
            expected_panel_count=4,
            panel_narrations=["आळंदीत संत ज्ञानेश्वरांनी ज्ञानेश्वरी रचली."],
            target_language="marathi",
            color_bible=bible,
            proactive_callouts=True,
            client=SimpleNamespace(models=fake_models),
        )
        assert qa_report.passed is True
        assert 1 in qa_report.panels_needing_svg_overlay
        sugg = qa_report.panel_assessments[0].suggested_callout
        assert sugg is not None
        assert sugg["text"] == "संत ज्ञानेश्वर • आळंदी"
        assert sugg["color"] == "#E68A00"
        assert sugg["language"] == "marathi"
        sent_prompt = fake_models.calls[0]["contents"][0]
        assert "PROACTIVE VECTOR SVG CALLOUTS" in sent_prompt
        assert "#E68A00" in sent_prompt
        assert "marathi" in sent_prompt.lower()

    def test_zero_text_in_image_gen_directive_and_upper_safe_zone_vision_qa(
        self, tmp_path: Path
    ) -> None:
        plan = {
            "scene_number": 1,
            "description": "Sacred forest hermitage",
            "panels": [
                {
                    "visual_description": "Sage Atri and Sati Anasuya by the river",
                    "text_banner": "DO NOT BAKE THIS RASTER TEXT",
                },
                {"visual_description": "Three guests arriving at sunset"},
            ],
        }

        # 1. Default zero_text_in_image_gen=True injects strict ZERO-TEXT directive & strips text_banner
        zero_prompt = build_grid_prompt(plan, layout="2x2")
        assert "STRICTLY ZERO TEXT" in zero_prompt
        assert "top 22% safe margin" in zero_prompt
        assert "DO NOT BAKE THIS RASTER TEXT" not in zero_prompt

        # 2. Explicit zero_text_in_image_gen=False restores optional text_banner
        legacy_prompt = build_grid_prompt(plan, layout="2x2", zero_text_in_image_gen=False)
        assert "DO NOT BAKE THIS RASTER TEXT" in legacy_prompt

        # 3. Vision QA flags unwanted raster text AND clamps suggested_callout strictly to y_pct <= 18%
        grid_img = _make_synthetic_grid(tmp_path / "zero_text_qa.png", rows=2, cols=2)
        qa_payload = {
            "detected_panel_count": 4,
            "has_hands_or_tools": False,
            "has_panel_numbers": False,
            "has_unwanted_raster_text": True,
            "has_grid_artifacts": False,
            "overall_score": 8,
            "issues": [],
            "panels_needing_svg_overlay": [],
            "panel_assessments": [
                {
                    "panel_number": 1,
                    "has_unwanted_raster_text": True,
                    "detected_text": "GARBLED SIGN",
                    "suggested_callout": {
                        "text": "सती अनसूया • तपोवन",
                        "x_pct": 6.0,
                        "y_pct": 85.0,  # Bottom subtitle collision MUST be clamped <= 18.0!
                        "max_width_pct": 44.0,
                        "style": "card",
                    },
                }
            ],
        }
        fake_models = _FakeModelsAPI(
            [SimpleNamespace(text=json.dumps(qa_payload), usage_metadata=None)]
        )
        qa_report = evaluate_grid_quality(
            grid_image_path=str(grid_img),
            expected_panel_count=4,
            target_language="marathi",
            proactive_callouts=True,
            client=SimpleNamespace(models=fake_models),
        )
        assert qa_report.has_unwanted_raster_text is True
        assert any("raster text" in issue.lower() for issue in qa_report.issues)
        sugg = qa_report.panel_assessments[0].suggested_callout
        assert sugg is not None
        assert sugg["y_pct"] <= 18.0

    def test_reference_normalization_webp_rgba_palette_cmyk_oversized_and_corrupt_skip(
        self, tmp_path: Path
    ) -> None:
        """RV5: Verify WebP/RGBA/LA/P/CMYK refs normalize to RGB PNG <=1024px & corrupt files skip cleanly."""
        norm_out = tmp_path / "normalized"

        # 1. Transparent RGBA .webp (with transparent corners + crimson center)
        webp_rgba = Image.new("RGBA", (400, 300), (0, 0, 0, 0))
        for x_pos in range(150, 250):
            for y_pos in range(100, 200):
                webp_rgba.putpixel((x_pos, y_pos), (198, 40, 40, 255))
        webp_path = tmp_path / "bretton_woods_ref.webp"
        webp_rgba.save(webp_path, format="WEBP")

        # 2. RGBA PNG with transparent corner
        rgba_path = tmp_path / "icon_rgba.png"
        rgba_img = Image.new("RGBA", (320, 240), (20, 80, 180, 0))
        rgba_img.paste(Image.new("RGBA", (100, 100), (230, 138, 0, 255)), (110, 70))
        rgba_img.save(rgba_path, format="PNG")

        # 3. LA (grayscale + alpha) & Palette (P) with transparency
        la_path = tmp_path / "sketch_la.png"
        Image.new("LA", (200, 200), (40, 0)).save(la_path, format="PNG")

        pal_path = tmp_path / "diagram_palette.png"
        pal_img = Image.new("P", (180, 180), color=0)
        pal_img.putpalette([0, 0, 0, 230, 138, 0] + [0] * (254 * 3))
        pal_img.save(pal_path, format="PNG", transparency=0)

        # 4. CMYK JPEG (oversized 2048x1024 to test proportional resize <= 1024)
        cmyk_path = tmp_path / "archive_cmyk.jpg"
        Image.new("CMYK", (2048, 1024), (0, 128, 255, 20)).save(cmyk_path, format="JPEG")

        # 5. Corrupt & missing files
        corrupt_path = tmp_path / "broken_ref.webp"
        corrupt_path.write_bytes(b"RIFF\x00\x00\x00\x00WEBPVP8not-valid-bytes!!!")
        missing_path = tmp_path / "does_not_exist.png"

        # Verify normalize_reference_image_to_png on every format
        norm_webp = normalize_reference_image_to_png(str(webp_path), output_dir=str(norm_out))
        assert norm_webp is not None and norm_webp.endswith(".png")
        with Image.open(norm_webp) as out_webp:
            assert out_webp.format == "PNG"
            assert out_webp.mode == "RGB"
            # Transparent corner composited onto pure #FFFFFF
            assert out_webp.getpixel((5, 5)) == (255, 255, 255)
            # Center crimson preserved (allowing minor lossy WebP compression)
            center_r, center_g, center_b = out_webp.getpixel((200, 150))
            assert center_r > 170 and center_g < 70 and center_b < 70

        for src_path in (rgba_path, la_path, pal_path):
            norm_p = normalize_reference_image_to_png(str(src_path), output_dir=str(norm_out))
            assert norm_p is not None and Path(norm_p).is_file()
            with Image.open(norm_p) as out_img:
                assert out_img.format == "PNG"
                assert out_img.mode == "RGB"
                assert out_img.getpixel((2, 2)) == (255, 255, 255)

        norm_cmyk = normalize_reference_image_to_png(
            str(cmyk_path), output_dir=str(norm_out), max_dim=1024
        )
        assert norm_cmyk is not None
        with Image.open(norm_cmyk) as out_cmyk:
            assert out_cmyk.format == "PNG"
            assert out_cmyk.mode == "RGB"
            assert out_cmyk.size == (1024, 512)

        assert normalize_reference_image_to_png(str(corrupt_path), output_dir=str(norm_out)) is None
        assert normalize_reference_image_to_png(str(missing_path), output_dir=str(norm_out)) is None

        # Verify _prepare_reference_image_part emits clean image/png types.Part & skips corrupt
        webp_part = _prepare_reference_image_part(str(webp_path))
        assert webp_part is not None
        assert webp_part.inline_data is not None
        assert webp_part.inline_data.mime_type == "image/png"
        assert bytes(webp_part.inline_data.data).startswith(b"\x89PNG\r\n\x1a\n")
        assert _prepare_reference_image_part(str(corrupt_path)) is None

        # Verify end-to-end generate_storyboard_grid wires _prepare_reference_image_part cleanly
        fake_models = _FakeModelsAPI(
            [
                SimpleNamespace(
                    parts=[_FakeImagePart(_make_png_bytes(640, 360))],
                    usage_metadata=None,
                ),
                SimpleNamespace(
                    parts=[_FakeImagePart(_make_png_bytes(640, 360))],
                    usage_metadata=None,
                ),
            ]
        )
        fake_client = SimpleNamespace(models=fake_models)
        plan = {
            "scene_number": 2,
            "description": "Bretton Woods 1944 conference",
            "panels": ["Delegates at Mount Washington Hotel", "Gold bars backing USD"],
        }

        # Mix of WebP, RGBA, CMYK + corrupt file -> corrupt skipped, all 3 sent as clean RGB PNGs
        out_grid = generate_storyboard_grid(
            scene_plan=plan,
            reference_image_paths=[
                str(webp_path),
                str(corrupt_path),
                str(rgba_path),
                str(cmyk_path),
            ],
            layout="2x2",
            output_dir=str(tmp_path / "grid_out"),
            client=fake_client,
        )
        assert out_grid is not None and Path(out_grid).is_file()
        sent_contents = fake_models.calls[0]["contents"]
        # 1 prompt string + 3 valid normalized PNG parts (corrupt_path cleanly skipped!)
        assert len(sent_contents) == 4
        for ref_part in sent_contents[1:]:
            assert ref_part.inline_data.mime_type == "image/png"
            with Image.open(io.BytesIO(ref_part.inline_data.data)) as decoded_ref:
                assert decoded_ref.format == "PNG"
                assert decoded_ref.mode == "RGB"
                assert max(decoded_ref.size) <= 1024

        # All-corrupt references -> cleanly falls back to ref-free prompt with 0 attached image parts
        out_corrupt_only = generate_storyboard_grid(
            scene_plan=plan,
            reference_image_paths=[str(corrupt_path), str(missing_path)],
            layout="2x2",
            output_dir=str(tmp_path / "grid_out_corrupt"),
            client=fake_client,
        )
        assert out_corrupt_only is not None
        assert len(fake_models.calls[1]["contents"]) == 1
        assert "Use the attached reference image" not in fake_models.calls[1]["contents"][0]

    def test_build_grid_prompt_accepts_planned_scene_subscenes_and_title_synopsis(
        self, tmp_path: Path
    ) -> None:
        """Regression test (#257): manifest PlannedScene dicts using 'subscenes' + 'title'/'synopsis'."""
        planned_scene_dict = {
            "part_number": 3,
            "scene_id": "part_3",
            "title": "Who Decides the Rate Every Millisecond?",
            "synopsis": "Decentralized interbank market makers and bid-ask spreads.",
            "subscenes": [
                {
                    "subscene_number": 1,
                    "visual_description": "Minimalist world map linking New York, London, Mumbai, Singapore",
                },
                {
                    "subscene_number": 2,
                    "visual_description": "Classical bank between lower emerald intake and higher saffron outflow",
                },
                {
                    "subscene_number": 3,
                    "visual_description": "Opposing emerald and saffron order-book depth blocks feeding a central gear",
                },
                {
                    "subscene_number": 4,
                    "visual_description": "Concentric ripple rings from wholesale bank gears to traveler smartphone",
                },
            ],
        }
        prompt = build_grid_prompt(planned_scene_dict, layout="2x2")
        assert "Sequential action progression beat" not in prompt
        assert "Minimalist world map linking New York, London, Mumbai, Singapore" in prompt
        assert "Classical bank between lower emerald intake and higher saffron outflow" in prompt
        assert "Opposing emerald and saffron order-book depth blocks feeding a central gear" in prompt
        assert "Concentric ripple rings from wholesale bank gears to traveler smartphone" in prompt

        # Also verify object-style PlannedScene (with partial subscenes -> uses title: synopsis context)
        partial_obj = SimpleNamespace(
            part_number=4,
            title="Supply, Demand & Current Account",
            synopsis="India dollar inflows vs oil import outflows.",
            subscenes=[
                SimpleNamespace(visual_description="Stylized India map basin with emerald inflow pipe"),
            ],
        )
        partial_prompt = build_grid_prompt(partial_obj, layout="2x2")
        assert "Stylized India map basin with emerald inflow pipe" in partial_prompt
        assert "Supply, Demand & Current Account" in partial_prompt

        # Verify generate_storyboard_grid picks up part_number for filename prefix
        fake_models = _FakeModelsAPI(
            [SimpleNamespace(parts=[_FakeImagePart(_make_png_bytes(640, 360))], usage_metadata=None)]
        )
        out_path = generate_storyboard_grid(
            scene_plan=planned_scene_dict,
            layout="2x2",
            output_dir=str(tmp_path / "out_subscenes"),
            client=SimpleNamespace(models=fake_models),
        )
        assert out_path is not None
        assert "scene_3_grid_2x2" in Path(out_path).name
        assert "Minimalist world map linking New York" in fake_models.calls[0]["contents"][0]
