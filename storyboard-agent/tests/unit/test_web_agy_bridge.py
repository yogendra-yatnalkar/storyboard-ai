"""
Offline Unit & FastAPI Integration Tests for `web/agy_bridge.py` and the
Auto-Detected Antigravity (AGY) Harness Selector in `web/server.py` & `web/runner_service.py`.

Zero live network calls, zero live Gemini API calls ($0.00 spend).
"""
import json
import sys
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import AsyncMock

import pytest
import requests
from fastapi.testclient import TestClient

THIS_FILE = Path(__file__).resolve()
AGENT_ROOT = THIS_FILE.parents[2]
PROJECT_ROOT = THIS_FILE.parents[3]

for path_str in (str(AGENT_ROOT), str(PROJECT_ROOT)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

# pylint: disable=wrong-import-position
from web import agy_bridge
from web import server as web_server
from web.runner_service import service
# pylint: enable=wrong-import-position


class _FakeHttpResponse:
    """Minimal deterministic HTTP response stub for offline `requests.post` tests."""

    def __init__(self, status_code: int = 200, payload: Any = None, raw_error: bool = False):
        self.status_code = status_code
        self._payload = payload
        self._raw_error = raw_error

    def json(self) -> Any:
        if self._raw_error:
            raise ValueError("Invalid JSON")
        return self._payload


@pytest.fixture(name="isolated_web_app")
def _isolated_web_app_fixture(tmp_path, monkeypatch):
    """Isolates FastAPI TestClient output directory and in-memory service state."""
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(web_server, "OUTPUT_DIR", str(out_dir))
    monkeypatch.setattr(service, "output_base_dir", str(out_dir))
    monkeypatch.setattr(service, "runs", {})
    monkeypatch.setattr(service, "translations", {})
    monkeypatch.setattr(service, "agy_poll_interval_sec", 0.0)
    monkeypatch.setattr(service, "agy_max_poll_iterations", 10)
    client = TestClient(web_server.app)
    return client, out_dir


# ---------------------------------------------------------------------------
# 1. `detect_agy_harness` — Available vs Unavailable & Zero Secret Leakage
# ---------------------------------------------------------------------------

def test_detect_agy_harness_unavailable_when_env_missing_or_unreachable(tmp_path, monkeypatch):
    fake_csrf = "csrf-TOP-SECRET-TOKEN-99999"
    fake_gemini = "AIzaSy-GEMINI-SECRET-88888"

    # Case 1: Missing env variables -> unavailable immediately without HTTP call
    res_missing = agy_bridge.detect_agy_harness(
        env={"GEMINI_API_KEY": fake_gemini},
        home_dir=tmp_path,
        project_root=tmp_path,
    )
    assert res_missing["available"] is False
    assert res_missing["plugin_installed"] is False
    assert fake_gemini not in json.dumps(res_missing)

    # Case 2: Connection refused / network error -> unavailable & token never leaked
    def _raise_conn_err(*_args, **_kwargs):
        raise requests.ConnectionError(f"refused with {fake_csrf}")

    monkeypatch.setattr(requests, "post", _raise_conn_err)
    res_conn = agy_bridge.detect_agy_harness(
        env={
            "ANTIGRAVITY_LS_ADDRESS": "127.0.0.1:5387",
            "ANTIGRAVITY_CSRF_TOKEN": fake_csrf,
            "GEMINI_API_KEY": fake_gemini,
        },
        home_dir=tmp_path,
        project_root=tmp_path,
    )
    assert res_conn["available"] is False
    serialized_conn = json.dumps(res_conn)
    assert fake_csrf not in serialized_conn
    assert fake_gemini not in serialized_conn

    # Case 3: Non-200 HTTP response -> unavailable
    monkeypatch.setattr(requests, "post", lambda *_a, **_k: _FakeHttpResponse(401, {}))
    res_401 = agy_bridge.detect_agy_harness(
        env={
            "ANTIGRAVITY_LS_ADDRESS": "127.0.0.1:5387",
            "ANTIGRAVITY_CSRF_TOKEN": fake_csrf,
        },
        home_dir=tmp_path,
        project_root=tmp_path,
    )
    assert res_401["available"] is False
    assert "401" in res_401["reason"]
    assert fake_csrf not in json.dumps(res_401)


def test_detect_agy_harness_available_calls_documented_list_conversations_and_checks_plugin(
    tmp_path, monkeypatch
):
    fake_csrf = "csrf-LIVE-TEST-TOKEN-424242"
    fake_gemini = "AIzaSy-DO-NOT-LEAK-77777"
    captured: List[Dict[str, Any]] = []

    # Seed global plugin manifest (never touches config.json)
    plugin_dir = tmp_path / ".gemini" / "config" / "plugins" / "storyboard-studio"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.json").write_text(
        json.dumps({"name": "storyboard-studio", "version": "1.2.0"}),
        encoding="utf-8",
    )

    def _fake_post(url, headers=None, timeout=None, **kwargs):
        captured.append({"url": url, "headers": headers, "json": kwargs.get("json"), "timeout": timeout})
        return _FakeHttpResponse(200, {"conversations": [], "nextPageToken": ""})

    monkeypatch.setattr(requests, "post", _fake_post)

    res = agy_bridge.detect_agy_harness(
        timeout_sec=1.25,
        env={
            "ANTIGRAVITY_LS_ADDRESS": "127.0.0.1:5387",
            "ANTIGRAVITY_CSRF_TOKEN": fake_csrf,
            "ANTIGRAVITY_PROJECT_ID": "proj_storyboard_1",
            "GEMINI_API_KEY": fake_gemini,
        },
        home_dir=tmp_path,
        project_root=tmp_path,
    )

    assert res["available"] is True
    assert res["plugin_installed"] is True
    assert res["global_plugin_installed"] is True
    assert res["plugin_version"] == "1.2.0"
    assert res["has_project_id"] is True

    # Strict zero secret leakage check
    serialized = json.dumps(res)
    assert fake_csrf not in serialized
    assert fake_gemini not in serialized

    # Verify exact documented Connect HTTP+JSON contract
    assert len(captured) == 1
    req = captured[0]
    assert req["url"] == "http://127.0.0.1:5387/product.v1.ConversationService/ListConversations"
    assert req["headers"]["Content-Type"] == "application/json"
    assert req["headers"]["Connect-Protocol-Version"] == "1"
    assert req["headers"]["x-antigravity-csrf-token"] == fake_csrf
    assert req["json"] == {"pageSize": 1}
    assert req["timeout"] == pytest.approx(1.25)
    assert not (tmp_path / ".gemini" / "config" / "config.json").exists()


# ---------------------------------------------------------------------------
# 2. `launch_agy_conversation` & `get_agy_conversation_state` Contracts
# ---------------------------------------------------------------------------

def test_launch_and_poll_agy_conversation_payload_and_redaction(monkeypatch):
    fake_csrf = "csrf-LAUNCH-SECRET-55555"
    captured_calls: List[Dict[str, Any]] = []

    def _fake_post(url, headers=None, timeout=None, **kwargs):
        captured_calls.append({"url": url, "headers": headers, "json": kwargs.get("json"), "timeout": timeout})
        if url.endswith("/CreateConversation"):
            return _FakeHttpResponse(
                200,
                {
                    "conversation": {
                        "id": "conv-abc-123",
                        "metadata": {"tags": ["storyboard-studio", "web-ui"]},
                        "annotations": {"title": "Storyboard Studio: UPI"},
                        "state": {
                            "runState": "RUN_STATE_RUNNING",
                            "summary": "Planning UPI video",
                        },
                    }
                },
            )
        if url.endswith("/GetConversation"):
            return _FakeHttpResponse(
                200,
                {
                    "id": "conv-abc-123",
                    "annotations": {"title": "Storyboard Studio: UPI"},
                    "state": {
                        "runState": "RUN_STATE_IDLE",
                        "summary": "Completed UPI video",
                        "updateTime": "2026-12-31T16:15:00Z",
                    },
                },
            )
        return _FakeHttpResponse(404, {})

    monkeypatch.setattr(requests, "post", _fake_post)

    env = {
        "ANTIGRAVITY_LS_ADDRESS": "localhost:5387",
        "ANTIGRAVITY_CSRF_TOKEN": fake_csrf,
        "ANTIGRAVITY_PROJECT_ID": "proj-xyz-9",
    }

    launched = agy_bridge.launch_agy_conversation(
        topic="How UPI Instant Payments Work",
        output_dir="d:/software-dev/storyboard-ai/output/test-upi",
        input_folder="d:/assets/upi",
        uploaded_files=["d:/output/_uploads/up_1/chart.png"],
        config_overrides={"enable_dual_voice": True, "enable_procedural_music": True},
        env=env,
    )

    assert launched["conversation_id"] == "conv-abc-123"
    assert launched["run_state"] == "RUN_STATE_RUNNING"
    assert launched["conversation_link"] == "conversation://conv-abc-123"
    assert fake_csrf not in json.dumps(launched)

    create_req = captured_calls[0]
    assert create_req["url"] == "http://localhost:5387/product.v1.ConversationService/CreateConversation"
    assert create_req["headers"]["Connect-Protocol-Version"] == "1"
    assert create_req["headers"]["x-antigravity-csrf-token"] == fake_csrf
    body = create_req["json"]
    assert body["projectId"] == "proj-xyz-9"
    assert body["tags"] == ["storyboard-studio", "web-ui"]
    assert isinstance(body["prompt"], list) and len(body["prompt"]) == 1
    prompt_text = body["prompt"][0]["text"]
    assert "How UPI Instant Payments Work" in prompt_text
    assert "d:/assets/upi" in prompt_text
    assert "chart.png" in prompt_text
    assert "STRICT HITL CONFIRMATION" in prompt_text

    polled = agy_bridge.get_agy_conversation_state("conv-abc-123", env=env)
    assert polled["conversation_id"] == "conv-abc-123"
    assert polled["run_state"] == "RUN_STATE_IDLE"
    assert polled["summary"] == "Completed UPI video"
    assert captured_calls[1]["json"] == {"conversationId": "conv-abc-123"}

    # Error redaction: secret token must never leak in AgyBridgeError
    def _boom(*_a, **_k):
        raise requests.Timeout(f"timeout with token={fake_csrf}")

    monkeypatch.setattr(requests, "post", _boom)
    with pytest.raises(agy_bridge.AgyBridgeError) as exc_info:
        agy_bridge.launch_agy_conversation(topic="Test", output_dir="/tmp/x", env=env)
    assert fake_csrf not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 3. FastAPI Endpoints: `/api/harness/status`, `/api/config`, `POST /api/runs`
# ---------------------------------------------------------------------------

def test_api_harness_status_config_and_runs_block_agy_when_unavailable(isolated_web_app, monkeypatch):
    client, out_dir = isolated_web_app
    monkeypatch.setattr(
        service,
        "get_agy_harness_status",
        lambda: {
            "available": False,
            "reason": "Antigravity local server environment is not active.",
            "plugin_installed": True,
            "plugin_version": "1.2.0",
            "has_project_id": False,
        },
    )

    st_res = client.get("/api/harness/status")
    assert st_res.status_code == 200
    st_data = st_res.json()
    assert st_data["default_harness"] == "adk"
    assert st_data["supported_harnesses"] == ["adk", "agy"]
    assert st_data["agy_harness"]["available"] is False

    cfg_res = client.get("/api/config")
    assert cfg_res.status_code == 200
    assert cfg_res.json()["agy_harness"]["available"] is False

    # Requesting harness='agy' when unavailable MUST fail with HTTP 400 and create 0 folders
    before_dirs = list(out_dir.iterdir())
    bad_agy = client.post("/api/runs", json={"topic": "UPI Explainer", "harness": "agy"})
    assert bad_agy.status_code == 400
    assert "unavailable" in bad_agy.json()["detail"].lower()
    assert list(out_dir.iterdir()) == before_dirs

    # Invalid harness value -> HTTP 400
    bad_val = client.post("/api/runs", json={"topic": "UPI Explainer", "harness": "unknown"})
    assert bad_val.status_code == 400


def test_api_runs_launches_agy_harness_tracks_state_and_stops_watcher(isolated_web_app, monkeypatch):
    client, _out_dir = isolated_web_app

    monkeypatch.setattr(
        service,
        "get_agy_harness_status",
        lambda: {
            "available": True,
            "reason": "Antigravity ConversationService reachable.",
            "plugin_installed": True,
            "plugin_version": "1.2.0",
            "has_project_id": True,
        },
    )

    launch_calls: List[Dict[str, Any]] = []

    def _fake_launch(**kwargs):
        launch_calls.append(kwargs)
        return {
            "conversation_id": "conv-live-9876",
            "title": "Storyboard Studio: Solar Power",
            "run_state": "RUN_STATE_RUNNING",
            "summary": "Launching storyboard-director",
            "tags": ["storyboard-studio", "web-ui"],
            "conversation_link": "conversation://conv-live-9876",
        }

    poll_states = iter([
        {
            "conversation_id": "conv-live-9876",
            "title": "Storyboard Studio: Solar Power",
            "run_state": "RUN_STATE_RUNNING",
            "summary": "Drafting chapter plan",
            "update_time": "2026-12-31T16:16:00Z",
            "tags": ["storyboard-studio", "web-ui"],
            "conversation_link": "conversation://conv-live-9876",
        },
        {
            "conversation_id": "conv-live-9876",
            "title": "Storyboard Studio: Solar Power",
            "run_state": "RUN_STATE_IDLE",
            "summary": "Master video ready",
            "update_time": "2026-12-31T16:18:00Z",
            "tags": ["storyboard-studio", "web-ui"],
            "conversation_link": "conversation://conv-live-9876",
        },
    ])

    monkeypatch.setattr(agy_bridge, "launch_agy_conversation", _fake_launch)
    monkeypatch.setattr(agy_bridge, "get_agy_conversation_state", lambda _cid: next(poll_states))

    # Spy on OutputFolderWatcher.stop to verify zero leaked background poll tasks
    stop_calls: List[str] = []
    orig_create_run = service.create_run

    def _wrapped_create_run(*args, **kwargs):
        run = orig_create_run(*args, **kwargs)
        orig_stop = run.watcher.stop

        async def _spied_stop():
            stop_calls.append(run.run_id)
            await orig_stop()

        run.watcher.stop = AsyncMock(side_effect=_spied_stop)
        return run

    monkeypatch.setattr(service, "create_run", _wrapped_create_run)

    res = client.post(
        "/api/runs",
        json={
            "topic": "How Solar Panels Turn Sunlight Into Electricity",
            "harness": "agy",
            "config_overrides": {"enable_dual_voice": True, "enable_procedural_music": True},
        },
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["harness"] == "agy"
    run_id = body["run_id"]

    # Background task finishes synchronously inside TestClient
    details = client.get(f"/api/runs/{run_id}").json()
    assert details["harness"] == "agy"
    assert details["agy_conversation_id"] == "conv-live-9876"
    assert details["agy_conversation_state"] == "RUN_STATE_IDLE"
    assert details["agy_conversation_link"] == "conversation://conv-live-9876"
    assert details["status"] == "COMPLETED"
    assert len(launch_calls) == 1
    assert launch_calls[0]["topic"] == "How Solar Panels Turn Sunlight Into Electricity"
    assert run_id in stop_calls
