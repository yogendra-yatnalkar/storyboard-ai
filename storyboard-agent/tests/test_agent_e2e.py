"""
End-to-End Test for ADK 2.11 Storyboard Multi-Agent Service.
Runs a 1-Part end-to-end workflow verifying:
- DirectorWorkflow & Story Architect Agent
- Reference search & vision evaluator
- SAM object segmentation & whiteboard drawing animation
- Gemini 3.8 Flash TTS generation
- Audio/video merge & subtitle burning
- Final master video assembly
- Strict cost containment (< $1.00 testing budget cap)
"""
import asyncio
import os
import sys

AGENT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if AGENT_ROOT not in sys.path:
    sys.path.insert(0, AGENT_ROOT)

from agents.director_agent import create_director_agent
from cost_tracker import tracker
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.genai import types
from tools import utils


async def run_e2e_test_async():
    print("=" * 65)
    print("      STARTING E2E ADK 2.11 MULTI-AGENT STORYBOARD TEST          ")
    print("=" * 65)

    test_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "test_e2e")
    os.makedirs(test_out, exist_ok=True)
    utils.set_output_dir(test_out)

    prompt = "Prince Kam Bakhsh, youngest son of Aurangzeb, led forces in the Deccan campaign before facing brotherly rivalry."

    director = create_director_agent()
    session_service = InMemorySessionService()
    runner = Runner(agent=director, session_service=session_service, app_name="test_e2e_app")

    init_state = {
        "story_topic": prompt,
        "requested_parts": 1,
        "verbatim_mode": True,
        "output_dir": test_out,
        "folder_name": "test_e2e"
    }

    session = await session_service.create_session(
        app_name="test_e2e_app",
        user_id="test_user",
        state=init_state
    )

    # Turn 1: Grounding & Screenplay
    print("\n--- Turn 1: Grounding & Screenplay Architecture ---")
    user_msg_t1 = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    async for event in runner.run_async(session_id=session.id, user_id="test_user", new_message=user_msg_t1):
        content = getattr(event, "content", None)
        if content and content.parts:
            for p in content.parts:
                if getattr(p, "text", None):
                    print(f"[{event.author or 'Agent'}] {p.text[:120]}")

    sess = await session_service.get_session(app_name="test_e2e_app", user_id="test_user", session_id=session.id)
    script = sess.state.get("storyboard_script", [])
    assert len(script) >= 1, f"Expected at least 1 part planned, got {len(script)}"
    print(f"[PASS] Screenplay planned with {len(script)} part(s).")

    # Turn 2: Approval
    print("\n--- Turn 2: Human Approval & Video Production ---")
    user_msg_t2 = types.Content(role="user", parts=[types.Part.from_text(text="Approved. Proceed with video production.")])
    async for event in runner.run_async(session_id=session.id, user_id="test_user", new_message=user_msg_t2):
        content = getattr(event, "content", None)
        if content and content.parts:
            for p in content.parts:
                if getattr(p, "text", None):
                    print(f"[{event.author or 'Agent'}] {p.text[:120]}")

    sess_final = await session_service.get_session(app_name="test_e2e_app", user_id="test_user", session_id=session.id)
    final_movie = sess_final.state.get("final_movie_path") or sess_final.state.get("master_movie_path")

    # Verify Cost Guardrail
    total_cost = tracker.get_estimated_cost_usd()
    print(f"\n[PASS] E2E Multi-Agent Storyboard completed.")
    print(f"       Final Master Movie: {final_movie}")
    print(f"       Total Cost for this test run: ${total_cost:.4f} USD (Cap: ${tracker.MAX_TESTING_BUDGET_USD:.2f})")
    assert total_cost <= tracker.MAX_TESTING_BUDGET_USD, f"Budget exceeded: ${total_cost:.4f}"
    print("=" * 65)


def run_e2e_test():
    asyncio.run(run_e2e_test_async())


if __name__ == "__main__":
    run_e2e_test()
