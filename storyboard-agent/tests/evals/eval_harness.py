"""Reusable deterministic offline ADK 2.11 rubric & trajectory evaluator.

Allows executing real ``google.adk.Agent`` instances through real
``google.adk.Runner`` + ``CostTrackingPlugin`` + ``InMemorySessionService``
with ZERO outbound network calls ($0.00 spend) by supplying a ``ScriptedMockLlm``
subclass of ``google.adk.models.base_llm.BaseLlm``.

Also validates and executes ADK ``EvalSet`` JSON files using
``google.adk.evaluation.eval_set.EvalSet``.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Sequence

from google.adk import Agent, Runner
from google.adk.apps import App
from google.adk.evaluation.eval_set import EvalSet
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import BaseModel, Field, PrivateAttr

from core.run_context import RunContext, run_context_scope


# ---------------------------------------------------------------------------
# Scripted Offline BaseLlm for Real ADK Runner Execution ($0.00 spend)
# ---------------------------------------------------------------------------


class ScriptedLlmStep(BaseModel):
    """One deterministic model turn emitted by ``ScriptedMockLlm``."""

    tool_name: Optional[str] = None
    tool_args: Dict[str, Any] = Field(default_factory=dict)
    text: Optional[str] = None
    prompt_tokens: int = 420
    output_tokens: int = 160
    thoughts_tokens: int = 240
    cached_tokens: int = 0
    grounding_queries: List[str] = Field(default_factory=list)


class ScriptedMockLlm(BaseLlm):
    """Real ADK ``BaseLlm`` subclass replaying scripted tool calls & responses offline."""

    model: str = "gemini-4-helium"
    steps: List[ScriptedLlmStep] = Field(default_factory=list)
    _cursor: int = PrivateAttr(default=0)
    _captured_requests: List[LlmRequest] = PrivateAttr(default_factory=list)

    @property
    def captured_requests(self) -> List[LlmRequest]:
        """Return every ``LlmRequest`` sent to this model by ADK ``Runner``."""
        return list(self._captured_requests)

    def connect(self, llm_request: LlmRequest) -> Any:
        """Live streaming connection is unsupported in offline scripted evals."""
        del llm_request
        raise NotImplementedError("ScriptedMockLlm does not support live bidirectional connect().")

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        del stream
        self._captured_requests.append(llm_request)

        if self._cursor < len(self.steps):
            step = self.steps[self._cursor]
            self._cursor += 1
        else:
            step = ScriptedLlmStep(text="Completed.")

        parts: List[types.Part] = []
        if step.tool_name:
            call_id = f"call_{self._cursor}_{uuid.uuid4().hex[:6]}"
            parts.append(
                types.Part(
                    function_call=types.FunctionCall(
                        id=call_id,
                        name=step.tool_name,
                        args=dict(step.tool_args),
                    )
                )
            )
        if step.text:
            parts.append(types.Part.from_text(text=step.text))

        usage = types.GenerateContentResponseUsageMetadata(
            prompt_token_count=step.prompt_tokens,
            candidates_token_count=step.output_tokens,
            thoughts_token_count=step.thoughts_tokens,
            cached_content_token_count=step.cached_tokens,
            total_token_count=step.prompt_tokens + step.output_tokens + step.thoughts_tokens,
        )
        grounding = (
            types.GroundingMetadata(web_search_queries=list(step.grounding_queries))
            if step.grounding_queries
            else None
        )

        yield LlmResponse(
            model_version=self.model,
            content=types.Content(role="model", parts=parts),
            usage_metadata=usage,
            grounding_metadata=grounding,
            turn_complete=True,
        )


# ---------------------------------------------------------------------------
# Trajectory & Deterministic Rubric Evaluation
# ---------------------------------------------------------------------------


class ToolCallRecord(BaseModel):
    """Recorded ADK tool invocation with its arguments and tool response."""

    author: str
    name: str
    args: Dict[str, Any] = Field(default_factory=dict)
    response: Optional[Any] = None


class AgentTrajectory(BaseModel):
    """Ordered trajectory of tool invocations and texts captured during an ADK run."""

    tool_calls: List[ToolCallRecord] = Field(default_factory=list)
    texts: List[str] = Field(default_factory=list)

    @property
    def tool_names(self) -> List[str]:
        return [call.name for call in self.tool_calls]

    def count(self, tool_name: str) -> int:
        return sum(1 for call in self.tool_calls if call.name == tool_name)

    def first_index(self, tool_name: str) -> int:
        for idx, call in enumerate(self.tool_calls):
            if call.name == tool_name:
                return idx
        return -1

    def assert_called(self, tool_name: str) -> None:
        if self.count(tool_name) == 0:
            raise AssertionError(
                f"Expected tool '{tool_name}' to be called; actual trajectory: {self.tool_names}"
            )

    def assert_not_called(self, tool_name: str) -> None:
        if self.count(tool_name) > 0:
            raise AssertionError(
                f"Expected tool '{tool_name}' NOT to be called; actual trajectory: {self.tool_names}"
            )

    def assert_order(self, first_tool: str, second_tool: str) -> None:
        first_idx = self.first_index(first_tool)
        second_idx = self.first_index(second_tool)
        if first_idx < 0 or second_idx < 0 or first_idx >= second_idx:
            raise AssertionError(
                f"Expected '{first_tool}' before '{second_tool}'; actual trajectory: {self.tool_names}"
            )

    def assert_max_calls(self, tool_name: str, max_count: int) -> None:
        actual = self.count(tool_name)
        if actual > max_count:
            raise AssertionError(
                f"Expected <= {max_count} call(s) to '{tool_name}', got {actual}; trajectory: {self.tool_names}"
            )


class RubricResult(BaseModel):
    """Outcome of a single deterministic rubric check."""

    name: str
    passed: bool
    detail: str = ""


class EvalRunResult(BaseModel):
    """Complete result of an offline ADK agent evaluation run."""

    agent_name: str
    trajectory: AgentTrajectory
    final_text: str = ""
    final_state: Dict[str, Any] = Field(default_factory=dict)
    rubric_results: List[RubricResult] = Field(default_factory=list)
    total_cost_usd: float = 0.0
    cost_report: Optional[Dict[str, Any]] = None

    @property
    def passed_all(self) -> bool:
        return all(r.passed for r in self.rubric_results)

    @property
    def score(self) -> float:
        if not self.rubric_results:
            return 1.0
        return sum(1 for r in self.rubric_results if r.passed) / float(len(self.rubric_results))


def evaluate_rubrics(
    checks: Sequence[tuple[str, bool, str]],
) -> List[RubricResult]:
    """Evaluate a sequence of ``(name, condition, detail)`` deterministic rubrics."""
    return [RubricResult(name=name, passed=bool(cond), detail=detail) for name, cond, detail in checks]


async def run_adk_agent_eval(
    agent: Agent,
    prompt: str,
    *,
    initial_state: Optional[Dict[str, Any]] = None,
    run_context: Optional[RunContext] = None,
    rubric_fn: Optional[Callable[[AgentTrajectory, Dict[str, Any], str], Sequence[tuple[str, bool, str]]]] = None,
    app_name: str = "storyboard_eval",
) -> EvalRunResult:
    """Run a real ADK ``Agent`` offline through ``Runner`` + ``CostTrackingPlugin`` and evaluate rubrics."""
    session_service = InMemorySessionService()
    plugins = [run_context.create_cost_plugin(auto_persist=False)] if run_context is not None else []
    eval_app = App(name=app_name, root_agent=agent, plugins=plugins)
    runner = Runner(
        app=eval_app,
        session_service=session_service,
    )
    session = await session_service.create_session(
        app_name=app_name,
        user_id="eval_user",
        state=dict(initial_state or {}),
    )
    user_msg = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])

    tool_calls: List[ToolCallRecord] = []
    pending_by_id: Dict[str, ToolCallRecord] = {}
    texts: List[str] = []

    async def _execute() -> None:
        async for event in runner.run_async(
            session_id=session.id,
            user_id="eval_user",
            new_message=user_msg,
        ):
            content = getattr(event, "content", None)
            if not content or not getattr(content, "parts", None):
                continue
            author = str(getattr(event, "author", "") or agent.name)
            for part in content.parts:
                func_call = getattr(part, "function_call", None)
                if func_call is not None:
                    rec = ToolCallRecord(
                        author=author,
                        name=str(func_call.name),
                        args=dict(func_call.args or {}),
                    )
                    tool_calls.append(rec)
                    if getattr(func_call, "id", None):
                        pending_by_id[str(func_call.id)] = rec
                func_resp = getattr(part, "function_response", None)
                if func_resp is not None:
                    fr_id = getattr(func_resp, "id", None)
                    resp_payload = getattr(func_resp, "response", None)
                    if fr_id and str(fr_id) in pending_by_id:
                        pending_by_id[str(fr_id)].response = resp_payload
                    elif tool_calls:
                        tool_calls[-1].response = resp_payload
                txt = getattr(part, "text", None)
                if txt:
                    texts.append(str(txt).strip())

    if run_context is not None:
        with run_context_scope(run_context):
            await _execute()
    else:
        await _execute()

    final_session = await session_service.get_session(
        app_name=app_name,
        user_id="eval_user",
        session_id=session.id,
    )
    final_state = dict(final_session.state) if final_session else {}
    trajectory = AgentTrajectory(tool_calls=tool_calls, texts=texts)
    final_text = texts[-1] if texts else ""
    rubrics = evaluate_rubrics(rubric_fn(trajectory, final_state, final_text)) if rubric_fn else []

    cost_report_dict = None
    total_usd = 0.0
    if run_context is not None:
        rep = run_context.ledger.build_cost_report()
        cost_report_dict = rep.model_dump(mode="json")
        total_usd = rep.total_cost_usd

    return EvalRunResult(
        agent_name=agent.name,
        trajectory=trajectory,
        final_text=final_text,
        final_state=final_state,
        rubric_results=rubrics,
        total_cost_usd=total_usd,
        cost_report=cost_report_dict,
    )


# ---------------------------------------------------------------------------
# ADK EvalSet JSON Loader & Trajectory Verifier
# ---------------------------------------------------------------------------


def load_adk_evalset(evalset_path: str | Path) -> EvalSet:
    """Load and validate an ADK 2.11 ``EvalSet`` JSON file via ``EvalSet.model_validate_json``."""
    raw = Path(evalset_path).read_text(encoding="utf-8")
    return EvalSet.model_validate_json(raw)


def verify_case_expected_tools(
    eval_case: Any,
    trajectory: AgentTrajectory,
) -> List[RubricResult]:
    """Compare actual ``AgentTrajectory`` against an ADK ``EvalCase``'s expected ``tool_uses``."""
    expected_tools: List[str] = []
    for inv in eval_case.conversation or []:
        inter = getattr(inv, "intermediate_data", None)
        if inter and getattr(inter, "tool_uses", None):
            for tool_use in inter.tool_uses:
                if getattr(tool_use, "name", None):
                    expected_tools.append(str(tool_use.name))

    checks: List[tuple[str, bool, str]] = []
    actual_names = trajectory.tool_names
    for tool_name in expected_tools:
        checks.append(
            (
                f"expected_tool:{tool_name}",
                tool_name in actual_names,
                f"expected={expected_tools}, actual={actual_names}",
            )
        )
    if expected_tools:
        # Verify relative subsequence order matches expected tool trajectory
        cursor = 0
        in_order = True
        for expected_name in expected_tools:
            found_idx = -1
            for idx in range(cursor, len(actual_names)):
                if actual_names[idx] == expected_name:
                    found_idx = idx
                    break
            if found_idx < 0:
                in_order = False
                break
            cursor = found_idx + 1
        checks.append(
            (
                "expected_tool_order",
                in_order,
                f"expected_subsequence={expected_tools}, actual={actual_names}",
            )
        )
    return evaluate_rubrics(checks)


def make_fake_genai_response(
    text: str,
    *,
    prompt_tokens: int = 600,
    output_tokens: int = 320,
    thoughts_tokens: int = 440,
    grounding_queries: Optional[Sequence[str]] = None,
) -> Any:
    """Create a realistic offline fake ``google.genai`` response object with usage metadata."""
    usage = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=prompt_tokens,
        candidates_token_count=output_tokens,
        thoughts_token_count=thoughts_tokens,
        total_token_count=prompt_tokens + output_tokens + thoughts_tokens,
    )
    candidates = []
    if grounding_queries:
        candidates.append(
            types.Candidate(
                grounding_metadata=types.GroundingMetadata(
                    web_search_queries=list(grounding_queries)
                )
            )
        )

    class _FakeResp:
        def __init__(self) -> None:
            self.text = text
            self.usage_metadata = usage
            self.candidates = candidates

    return _FakeResp()


def parse_json_safely(raw: Any) -> Dict[str, Any]:
    """Decode JSON string or return dict safely."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}
        except ValueError:
            return {}
    return {}


__all__ = [
    "AgentTrajectory",
    "EvalRunResult",
    "RubricResult",
    "ScriptedLlmStep",
    "ScriptedMockLlm",
    "ToolCallRecord",
    "evaluate_rubrics",
    "load_adk_evalset",
    "make_fake_genai_response",
    "parse_json_safely",
    "run_adk_agent_eval",
    "verify_case_expected_tools",
]
