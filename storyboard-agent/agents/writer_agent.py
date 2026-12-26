"""Backward-compatible thin shim delegating to ``agents.story_architect``."""

from __future__ import annotations

import json
from typing import Optional

from google.adk import Agent, Context

from agents.story_architect import (
    ProductionPlan,
    build_story_architect_plan,
    create_story_architect_agent,
    revise_production_plan,
    sync_plan_to_state,
)


def plan_creative_story_parts_tool(
    tool_context: Context,
    topic: str,
    context_notes: str = "",
    num_parts: Optional[int] = None,
) -> str:
    """Backward-compatible shim delegating creative story planning to ``StoryArchitect``."""
    plan = build_story_architect_plan(
        user_prompt=topic,
        num_parts=num_parts,
        script_editable=True,
        research_notes=context_notes,
    )
    sync_plan_to_state(tool_context.state, plan)
    return json.dumps(
        {
            "status": "SUCCESS",
            "topic": topic,
            "parts_count": len(plan.scenes),
            "target_language": plan.target_language,
            "estimated_cost_usd": plan.estimated_cost_usd,
        }
    )


def chunk_verbatim_story_parts_tool(
    tool_context: Context,
    source_text: str,
    num_parts: Optional[int] = None,
) -> str:
    """Backward-compatible shim delegating verbatim story chunking to ``StoryArchitect``."""
    plan = build_story_architect_plan(
        user_prompt=source_text,
        num_parts=num_parts,
        script_editable=False,
    )
    sync_plan_to_state(tool_context.state, plan)
    return json.dumps(
        {
            "status": "SUCCESS",
            "mode": "verbatim",
            "parts_count": len(plan.scenes),
            "total_words": len(source_text.split()),
        }
    )


def create_writer_agent() -> Agent:
    """Backward-compatible factory alias delegating to ``create_story_architect_agent``."""
    return create_story_architect_agent()


__all__ = [
    "ProductionPlan",
    "chunk_verbatim_story_parts_tool",
    "create_story_architect_agent",
    "create_writer_agent",
    "plan_creative_story_parts_tool",
    "revise_production_plan",
]
