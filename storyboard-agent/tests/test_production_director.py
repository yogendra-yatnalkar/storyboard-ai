"""
Unit tests for Production Director Agent (Post-HITL).
Tests agent instantiation, registered tools, Vision reference evaluation,
up to 3 references selection, and budget guardrails.
"""
import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

AGENT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if AGENT_ROOT not in sys.path:
    sys.path.insert(0, AGENT_ROOT)

from agents.part_production_agent import (
    create_production_director_agent,
    create_part_production_workflow,
    search_references_node
)
from agents.tools_common import (
    search_and_download_reference_tool,
    evaluate_reference_image_tool,
    generate_part_grid_tool
)
from cost_tracker import tracker


class MockContext:
    def __init__(self, state=None):
        self.state = state if state is not None else {}


class TestProductionDirector(unittest.TestCase):

    def setUp(self):
        tracker.reset()

    def test_production_director_agent_structure(self):
        agent = create_production_director_agent()
        self.assertEqual(agent.name, "production_director_agent")
        self.assertTrue(len(agent.tools) >= 7)

        tool_names = [t.__name__ for t in agent.tools]
        self.assertIn("search_and_download_reference_tool", tool_names)
        self.assertIn("evaluate_reference_image_tool", tool_names)
        self.assertIn("load_local_asset_tool", tool_names)
        self.assertIn("generate_part_grid_tool", tool_names)
        self.assertIn("slice_part_grid_tool", tool_names)
        self.assertIn("produce_subscene_tool", tool_names)
        self.assertIn("concatenate_part_subscenes_tool", tool_names)
        self.assertIn("concatenate_master_movie_tool", tool_names)

    def test_budget_guardrail_prevents_overspend(self):
        # Artificially set expenditure above $1.00
        tracker.prompt_tokens = 10_000_000  # $1.50
        self.assertTrue(tracker.is_budget_exceeded())

        # Test image_gen_tool honors guardrail
        from tools.image_gen_tool import image_gen_tool_fn
        res = image_gen_tool_fn(prompt="A grand battle")
        self.assertIsNone(res)

        # Test veo generation honors guardrail
        from tools.media_tools import generate_video_veo_tool_fn
        res_v = generate_video_veo_tool_fn(image_path="dummy.png", prompt="charge")
        self.assertIsNone(res_v)

    @patch("agents.tools_common.evaluate_reference_image")
    @patch("agents.tools_common.search_and_download_reference")
    def test_vision_evaluation_in_search_references(self, mock_search, mock_eval):
        # Mock successful download and vision evaluation
        mock_search.return_value = os.path.abspath(__file__)
        mock_eval.return_value = {
            "image_path": os.path.abspath(__file__),
            "score": 0.85,
            "use_direct": True,
            "reasoning": "High-res historical portrait"
        }

        ctx = MockContext(state={
            "storyboard_script": [
                {
                    "part_number": 1,
                    "search_queries": ["Alexander the Great", "Ptolemy I"],
                    "local_asset_refs": []
                }
            ],
            "active_part_number": 1
        })

        res_json = search_references_node(ctx)
        data = json.loads(res_json)

        self.assertEqual(data["status"], "SUCCESS")
        self.assertEqual(data["count"], 2)
        self.assertEqual(len(ctx.state["part_1_references"]), 2)
        self.assertTrue(mock_eval.called)

    def test_max_3_references_combined(self):
        # Verify grid tool enforces max 3 references
        ctx = MockContext(state={
            "part_1_references": ["/ref1.png", "/ref2.png", "/ref3.png", "/ref4.png"]
        })

        with patch("agents.tools_common.image_gen_tool_fn") as mock_gen:
            mock_gen.return_value = "/output/grid_1.png"
            with patch("os.path.exists", return_value=True):
                res = generate_part_grid_tool(
                    tool_context=ctx,
                    part_num=1,
                    panels_json=json.dumps([{"visual_description": "Scene 1"}])
                )
                data = json.loads(res)
                self.assertEqual(data["status"], "SUCCESS")
                self.assertTrue(mock_gen.called)
                _, kwargs = mock_gen.call_args
                self.assertLessEqual(len(kwargs["reference_image_paths"]), 3)


if __name__ == "__main__":
    unittest.main()
