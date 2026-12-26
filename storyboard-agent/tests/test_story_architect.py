"""
Unit tests for Story Architect Agent (Pre-HITL).
Tests agent instantiation, registered tools, dynamic entity extraction, and screenplay formatting.
"""
import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

AGENT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if AGENT_ROOT not in sys.path:
    sys.path.insert(0, AGENT_ROOT)

from agents.writer_agent import (
    create_story_architect_agent,
    create_writer_agent,
    chunk_verbatim_story_parts_tool,
    plan_creative_story_parts_tool
)
from agents.director_agent import format_and_review_screenplay_tool


class MockContext:
    def __init__(self, state=None):
        self.state = state if state is not None else {}
        self.user_content = None


class TestStoryArchitect(unittest.TestCase):

    def test_story_architect_agent_structure(self):
        agent = create_story_architect_agent()
        self.assertEqual(agent.name, "story_architect_agent")
        self.assertTrue(len(agent.tools) >= 5)

        tool_names = [t.__name__ for t in agent.tools]
        self.assertIn("google_search_grounding_tool", tool_names)
        self.assertIn("scan_local_assets_tool", tool_names)
        self.assertIn("load_local_asset_tool", tool_names)
        self.assertIn("plan_creative_story_parts_tool", tool_names)
        self.assertIn("chunk_verbatim_story_parts_tool", tool_names)

        # Backwards compatibility factory
        legacy = create_writer_agent()
        self.assertEqual(legacy.name, "story_architect_agent")

    def test_verbatim_dynamic_entities_no_hardcoding(self):
        ctx = MockContext()
        text = "Napoleon Bonaparte advanced through the plains of Austerlitz facing Tsar Alexander in December 1805."
        res = chunk_verbatim_story_parts_tool(ctx, source_text=text, num_parts=1)
        data = json.loads(res)

        self.assertEqual(data["status"], "SUCCESS")
        script = ctx.state.get("storyboard_script", [])
        self.assertEqual(len(script), 1)

        # Critical: Verify 'Mughal Emperor' is NOT hardcoded!
        queries = script[0].get("search_queries", [])
        for q in queries:
            self.assertNotIn("Mughal Emperor", q)
            self.assertNotIn("Deccan Conflict", q)
        # Should contain dynamic entities from text
        self.assertTrue(any("Napoleon" in q or "Bonaparte" in q or "Austerlitz" in q for q in queries))

    def test_screenplay_formatter(self):
        mock_script = [
            {
                "part_number": 1,
                "title": "Austerlitz 1805",
                "synopsis": "The Battle of the Three Emperors",
                "search_queries": ["Napoleon Bonaparte", "Battle of Austerlitz"],
                "local_asset_refs": ["assets/austerlitz_map.png"],
                "subscenes": [
                    {
                        "subscene_number": i,
                        "narration": f"Narrative beat {i} of Austerlitz.",
                        "visual_description": f"Visual description for panel {i}.",
                        "is_veo_candidate": (i == 2),
                        "veo_motion_prompt": "Cavalry charge" if (i == 2) else ""
                    }
                    for i in range(1, 7)
                ]
            }
        ]
        ctx = MockContext(state={"storyboard_script": mock_script, "story_topic": "Battle of Austerlitz"})
        review = format_and_review_screenplay_tool(ctx)

        self.assertIn("Austerlitz 1805", review)
        self.assertIn("Veo 8s Motion Clip", review)
        self.assertIn("Total Parts: 1", review)
        self.assertIn("Local Reference Assets", review)


if __name__ == "__main__":
    unittest.main()
