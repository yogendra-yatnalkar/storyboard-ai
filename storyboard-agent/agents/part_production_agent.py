"""Backward-compatible thin shim delegating to ``agents.scene_producer``."""

from __future__ import annotations

import json

from google.adk import Agent, Context, Workflow
from google.adk.workflow import START

from agents.scene_producer import (
    SceneProductionResult,
    create_scene_producer_agent,
    produce_scene,
    produce_scene_tool,
)


def _produce_active_part_node(ctx: Context) -> str:
    part_num = int(ctx.state.get("active_part_number") or 1)
    script = ctx.state.get("storyboard_script") or []
    plan = next((p for p in script if int(p.get("part_number", 0)) == part_num), None)
    if not plan:
        return json.dumps({"status": "FAILED", "error": f"Part {part_num} not found in state."})

    res = produce_scene(
        scene_plan=plan,
        target_language=str(ctx.state.get("target_language") or "english"),
        script_editable=bool(ctx.state.get("script_editable", not ctx.state.get("verbatim_mode", False))),
        audio_locked=bool(ctx.state.get("audio_locked", False)),
        master_audio_path=ctx.state.get("master_audio_path"),
        state=ctx.state,
    )
    if res.part_clean_video_path:
        completed = list(ctx.state.get("completed_part_videos") or [])
        if res.part_clean_video_path not in completed:
            completed.append(res.part_clean_video_path)
        ctx.state["completed_part_videos"] = completed
    return json.dumps(
        {
            "status": "SUCCESS" if res.status == "completed" else "FAILED",
            "part_number": part_num,
            "part_master_path": res.part_clean_video_path,
            "duration_seconds": res.duration_seconds,
        }
    )


def create_part_production_workflow() -> Workflow:
    """Backward-compatible Workflow wrapper delegating to ``agents.scene_producer.produce_scene``."""
    return Workflow(
        name="part_production_workflow",
        description="Backward-compatible SceneProducer Workflow wrapper",
        edges=[(START, _produce_active_part_node)],
    )


def create_production_director_agent() -> Agent:
    """Backward-compatible factory delegating to ``create_scene_producer_agent``."""
    return create_scene_producer_agent()


create_part_production_node = create_part_production_workflow
create_part_production_agent = create_production_director_agent

__all__ = [
    "SceneProductionResult",
    "create_part_production_agent",
    "create_part_production_node",
    "create_part_production_workflow",
    "create_production_director_agent",
    "create_scene_producer_agent",
    "produce_scene",
    "produce_scene_tool",
]
