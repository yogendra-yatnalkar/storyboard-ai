"""
Offline Unit Test Suite for Storyboard AI Studio v2 Web Server, Runner Service,
Frontend Markup, Dockerfile, and Requirements.

Zero live network or Gemini API calls ($0.00 spend).
Covers:
1. Pure read-only GET /api/history/{folder} (creates ZERO folders/phantom runs, no GLOBAL_OUTPUT_DIR mutation).
2. Strict path-traversal validation across history, cost, translate, and upload endpoints.
3. Per-run output directory isolation & collision freedom (zero GLOBAL_OUTPUT_DIR mutation).
4. Guaranteed watcher.stop() cleanup on Turn 1 HITL pause, Turn 1 error, Turn 2 completion, Turn 2 error, and cancel.
5. Accurate final_total_parts broadcast (never None even when requested_parts is None).
6. Multi-turn HITL revision loop (POST /api/runs/{run_id}/revise with feedback & clarifying answers).
7. Translation endpoint & adapter flow (POST /api/translate, transcript.json reuse, master_clean.mp4 preference).
8. Live/final itemized cost endpoint (GET /api/runs/{run_id}/cost) including core-infra CostReport schema.
9. Multi-file upload (audio, PDF, DOCX, images, video) & config overrides validation.
10. Frontend v2 markup, Dockerfile Noto/DejaVu fonts, and requirements.txt verification.
"""
import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

# Ensure repo & agent paths are importable
THIS_FILE = Path(__file__).resolve()
AGENT_ROOT = THIS_FILE.parents[2]
PROJECT_ROOT = THIS_FILE.parents[3]

for path_str in (str(AGENT_ROOT), str(PROJECT_ROOT)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

# pylint: disable=wrong-import-position
from tools import utils
from web import server as web_server
from web.runner_service import (
    PathTraversalError,
    TranslationJob,
    categorize_output_file,
    load_sfx_library_manifest,
    resolve_safe_output_path,
    resolve_safe_video_path,
    service,
)
# pylint: enable=wrong-import-position


# ---------------------------------------------------------------------------
# Fixtures & Offline Fake ADK Runner
# ---------------------------------------------------------------------------

class _FakeSession:
    def __init__(self, session_id: str, state: Dict[str, Any]):
        self.id = session_id
        self.state = dict(state)


class _FakeSessionService:
    def __init__(self):
        self._sessions: Dict[str, _FakeSession] = {}

    async def create_session(self, _app_name: str = "", _user_id: str = "", **kwargs) -> _FakeSession:
        state = kwargs.get("state", {})
        sid = f"sess_{len(self._sessions) + 1}"
        sess = _FakeSession(sid, state)
        self._sessions[sid] = sess
        return sess

    async def get_session(self, _app_name: str = "", _user_id: str = "", **kwargs) -> _FakeSession:
        session_id = kwargs["session_id"]
        return self._sessions[session_id]


class _FakeRunner:
    """Deterministic offline stand-in for google.adk.Runner."""

    def __init__(
        self,
        session_service: _FakeSessionService,
        *,
        fail_on_turn: Optional[str] = None,
        two_part_script: bool = True,
    ):
        self.session_service = session_service
        self.fail_on_turn = fail_on_turn
        self.two_part_script = two_part_script
        self.messages_received: List[str] = []

    async def run_async(self, session_id: str, user_id: str, new_message: Any):
        sess = await self.session_service.get_session(
            app_name="storyboard_agent",
            user_id=user_id,
            session_id=session_id,
        )
        text = ""
        if getattr(new_message, "parts", None):
            text = " ".join(getattr(p, "text", "") or "" for p in new_message.parts)
        self.messages_received.append(text)

        # Turn 1: Initial Planning -> pauses at HITL gate
        if not sess.state.get("screenplay_presented"):
            if self.fail_on_turn == "turn1":
                raise RuntimeError("Simulated Turn 1 planning failure")

            parts = [
                {
                    "part_number": 1,
                    "title": "Part One: Dawn",
                    "synopsis": "Opening sequence.",
                    "search_queries": ["Historical Portrait A"],
                    "subscenes": [
                        {
                            "subscene_number": idx,
                            "narration": f"Part 1 beat {idx}",
                            "visual_description": f"Visual 1.{idx}",
                            "is_veo_candidate": idx == 1,
                        }
                        for idx in range(1, 7)
                    ],
                }
            ]
            if self.two_part_script:
                parts.append({
                    "part_number": 2,
                    "title": "Part Two: Climax",
                    "synopsis": "Resolution sequence.",
                    "search_queries": ["Historical Fort B"],
                    "subscenes": [
                        {
                            "subscene_number": idx,
                            "narration": f"Part 2 beat {idx}",
                            "visual_description": f"Visual 2.{idx}",
                            "is_veo_candidate": False,
                        }
                        for idx in range(1, 7)
                    ],
                })

            sess.state["screenplay_presented"] = True
            sess.state["storyboard_script"] = parts
            sess.state["clarifying_questions"] = [
                {"id": "tone", "question": "Prefer documentary or dramatic pacing?"},
                {"id": "focus", "question": "Emphasize architecture or biographies?"},
            ]
            yield SimpleNamespace(
                author="StoryArchitect",
                content=SimpleNamespace(
                    parts=[
                        SimpleNamespace(
                            text="Draft plan ready for review.",
                            function_call=SimpleNamespace(
                                name="request_input",
                                args={"message": "Review draft plan and clarify pacing."},
                            ),
                        )
                    ]
                ),
            )
            return

        # Revision turn: not approved yet
        if "REVISION REQUESTED" in text:
            if self.fail_on_turn == "revise":
                raise RuntimeError("Simulated revision failure")
            script = list(sess.state.get("storyboard_script", []))
            if script:
                rev_count = len(sess.state.get("hitl_revision_history", []))
                script[0]["title"] = f"Part One: Dawn (Revised #{rev_count})"
                sess.state["storyboard_script"] = script
            sess.state["approved"] = False
            yield SimpleNamespace(
                author="StoryArchitect",
                content=SimpleNamespace(
                    parts=[
                        SimpleNamespace(
                            text="Applied revision feedback.",
                            function_call=SimpleNamespace(
                                name="request_input",
                                args={"message": "Revised plan ready. Approve or revise further."},
                            ),
                        )
                    ]
                ),
            )
            return

        # Turn 2: Approved -> produce part outputs & final master
        if self.fail_on_turn == "turn2":
            raise RuntimeError("Simulated Turn 2 production failure")

        out_dir = sess.state["output_dir"]
        script = sess.state.get("storyboard_script", [])
        completed_masters: List[str] = []
        for part in script:
            p_num = part["part_number"]
            grid_path = os.path.join(out_dir, f"grid_{p_num}.png")
            Path(grid_path).write_bytes(b"png_grid_bytes")
            sess.state[f"part_{p_num}_grid_image"] = grid_path

            panel_paths = []
            for idx in range(1, 7):
                pan_p = os.path.join(out_dir, f"panel_{p_num}_{idx}.png")
                Path(pan_p).write_bytes(b"png_panel_bytes")
                panel_paths.append(pan_p)
            sess.state[f"part_{p_num}_panel_images"] = panel_paths

            pm_path = os.path.join(out_dir, f"part_{p_num}_master.mp4")
            Path(pm_path).write_bytes(b"mp4_part_master")
            sess.state[f"part_{p_num}_master_video"] = pm_path
            completed_masters.append(pm_path)

        sess.state["completed_part_videos"] = completed_masters
        master_clean = os.path.join(out_dir, "master_clean.mp4")
        master_sub = os.path.join(out_dir, "master_subtitled_english.mp4")
        Path(master_clean).write_bytes(b"mp4_clean_master")
        Path(master_sub).write_bytes(b"mp4_subtitled_master")
        sess.state["final_movie_path"] = master_sub

        yield SimpleNamespace(
            author="ExecutiveProducer",
            content=SimpleNamespace(
                parts=[SimpleNamespace(text="All parts assembled into master movie.", function_call=None)]
            ),
        )


@pytest.fixture(name="isolated_env")
def _isolated_env_fixture(tmp_path, monkeypatch):
    """Isolates OUTPUT_DIR, RunnerService state, and prevents any live calls."""
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(web_server, "OUTPUT_DIR", str(out_dir))
    monkeypatch.setattr(service, "output_base_dir", str(out_dir))
    monkeypatch.setattr(service, "runs", {})
    monkeypatch.setattr(service, "translations", {})
    monkeypatch.setattr(service, "director_agent_factory", None)
    monkeypatch.setattr(service, "translation_executor", None)
    monkeypatch.setattr(utils, "get_video_duration", lambda _p: 42.5)

    client = TestClient(web_server.app)
    return SimpleNamespace(client=client, output_dir=out_dir)


def _seed_history_folder(output_dir: Path, folder_name: str = "2026-12-26-sample-story-abc123") -> Path:
    """Creates a realistic historical run folder with v2 persistence files."""
    folder = output_dir / folder_name
    folder.mkdir(parents=True, exist_ok=True)

    (folder / "manifest.json").write_text(
        json.dumps({
            "run_id": "run_hist_1",
            "title": "Sample Story",
            "language": "english",
            "parts": 2,
        }),
        encoding="utf-8",
    )
    (folder / "cost_report.json").write_text(
        json.dumps({
            "schema_version": "2.0",
            "run_id": "run_hist_1",
            "total_cost_usd": 0.4825,
            "video_duration_seconds": 120.0,
            "usd_per_minute": 0.2413,
            "pricing_source": "pricing_snapshot_2026_12",
            "totals": {"total_tokens": 52000, "images_generated": 2},
            "by_modality": {
                "llm": {"cost_usd": 0.21, "prompt_tokens": 30000, "output_tokens": 22000, "thoughts_tokens": 18000},
                "image": {"cost_usd": 0.10, "images": 2},
                "tts": {"cost_usd": 0.0225, "tts_seconds": 120.0},
                "sam3_gpu": {"cost_usd": 0.15, "sam3_gpu_seconds": 30.0},
            },
            "by_agent": {
                "StoryArchitect": {"cost_usd": 0.12},
                "SceneProducer": {"cost_usd": 0.3625},
            },
            "by_scene": {
                "part_1": {"cost_usd": 0.24},
                "part_2": {"cost_usd": 0.2425},
            },
        }),
        encoding="utf-8",
    )
    (folder / "transcript.json").write_text(
        json.dumps({
            "language": "english",
            "duration_seconds": 120.0,
            "segments": [{"start": 0.0, "end": 4.0, "text": "Hello world."}],
            "words": [{"word": "Hello", "start": 0.0, "end": 0.5}],
        }),
        encoding="utf-8",
    )
    (folder / "master_clean.mp4").write_bytes(b"fake_clean_master")
    (folder / "master_subtitled_english.mp4").write_bytes(b"fake_subtitled_master")
    (folder / "subtitles_english.srt").write_text(
        "1\n00:00:00,000 --> 00:00:04,000\nHello world.\n",
        encoding="utf-8",
    )
    (folder / "grid_1.png").write_bytes(b"fake_grid")
    (folder / "panel_1_1.png").write_bytes(b"fake_panel")
    (folder / "ref_1_Tipu_Sultan_ddgs.jpg").write_bytes(b"fake_ref")
    return folder


# ---------------------------------------------------------------------------
# 1. Pure Read-Only History Loader & Phantom-Run Bug Fix
# ---------------------------------------------------------------------------

def test_history_loader_is_pure_read_only_and_creates_zero_folders(isolated_env, monkeypatch):
    """GET /api/history/{folder} must NOT create temp folders, phantom runs, or mutate GLOBAL_OUTPUT_DIR."""
    folder_name = "2026-12-26-sample-story-abc123"
    _seed_history_folder(isolated_env.output_dir, folder_name)

    sentinel_dir = "/sentinel/global/output/dir"
    monkeypatch.setattr(utils, "GLOBAL_OUTPUT_DIR", sentinel_dir)

    entries_before = sorted(os.listdir(isolated_env.output_dir))
    runs_before = dict(service.runs)

    res = isolated_env.client.get(f"/api/history/{folder_name}")
    assert res.status_code == 200, res.text
    payload = res.json()

    assert sorted(os.listdir(isolated_env.output_dir)) == entries_before
    assert service.runs == runs_before
    assert len(service.runs) == 0
    assert utils.GLOBAL_OUTPUT_DIR == sentinel_dir

    assert payload["folder_name"] == folder_name
    assert payload["manifest"]["title"] == "Sample Story"
    assert payload["cost_report"]["total_usd"] == pytest.approx(0.4825)
    assert payload["has_transcript"] is True
    assert payload["has_clean_master"] is True
    assert "english" in payload["languages_available"]
    categories = {asset["category"] for asset in payload["assets"]}
    expected_cats = {
        "manifest",
        "cost_report",
        "transcript",
        "master_clean",
        "master_movie",
        "grid",
        "panel",
        "reference",
    }
    assert expected_cats.issubset(categories)


def test_history_missing_folder_returns_404_and_creates_zero_folders(isolated_env):
    entries_before = sorted(os.listdir(isolated_env.output_dir))
    res = isolated_env.client.get("/api/history/nonexistent-folder-2026")
    assert res.status_code == 404
    assert sorted(os.listdir(isolated_env.output_dir)) == entries_before
    assert len(service.runs) == 0


# ---------------------------------------------------------------------------
# 2. Strict Path-Traversal Protection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "malicious_segment",
    [
        "..%2Fsecret",
        "..%5Csecret",
        "nested/subdir",
        "valid/..%2F..%2Fetc%2Fpasswd",
        "%2Fetc%2Fpasswd",
        "C:%5CWindows%5CSystem32",
        "_uploads",
        ".hidden_dir",
    ],
)
def test_history_blocks_path_traversal_attacks(isolated_env, malicious_segment):
    """Path traversal, absolute paths, nested paths, and internal dirs must return 400 or 403."""
    entries_before = sorted(os.listdir(isolated_env.output_dir))
    res = isolated_env.client.get(f"/api/history/{malicious_segment}")
    assert res.status_code in (400, 403), f"Expected 400/403 for {malicious_segment}, got {res.status_code}"
    assert sorted(os.listdir(isolated_env.output_dir)) == entries_before


def test_resolve_safe_helpers_reject_traversal_and_escapes(tmp_path):
    base = tmp_path / "output"
    base.mkdir()
    bad_folders = (
        "",
        "..",
        ".",
        "../outside",
        "..\\outside",
        "/etc/passwd",
        "C:\\Windows",
        "a/b",
        "bad\x00name",
        "_uploads",
    )
    for bad in bad_folders:
        with pytest.raises(PathTraversalError):
            resolve_safe_output_path(bad, base_dir=str(base))

    for bad_vid in ("../secret.mp4", "/output/../../secret.mp4", "/etc/passwd", "video.txt", "a\x00.mp4"):
        with pytest.raises(PathTraversalError):
            resolve_safe_video_path(bad_vid, base_dir=str(base))


def test_cost_and_translate_block_path_traversal(isolated_env, tmp_path):
    res_cost = isolated_env.client.get("/api/runs/..%2Fsecret/cost")
    assert res_cost.status_code in (400, 403)

    res_tr_folder = isolated_env.client.post(
        "/api/translate",
        json={"folder_name": "../secret", "target_language": "Hindi"},
    )
    assert res_tr_folder.status_code in (400, 403)

    res_tr_vid = isolated_env.client.post(
        "/api/translate",
        json={"video_path": "../../etc/passwd", "target_language": "Marathi"},
    )
    assert res_tr_vid.status_code in (400, 403)

    # Real .mp4 located OUTSIDE OUTPUT_DIR must be strictly blocked (HTTP 403)
    external_mp4 = tmp_path / "outside.mp4"
    external_mp4.write_bytes(b"ftypmp42_external")
    with pytest.raises(PathTraversalError):
        resolve_safe_video_path(str(external_mp4), base_dir=str(isolated_env.output_dir))

    res_tr_abs_escape = isolated_env.client.post(
        "/api/translate",
        json={"video_path": str(external_mp4), "target_language": "Hindi"},
    )
    assert res_tr_abs_escape.status_code == 403


# ---------------------------------------------------------------------------
# 3. Concurrent Per-Run Isolation (Zero GLOBAL_OUTPUT_DIR Mutation)
# ---------------------------------------------------------------------------

def test_concurrent_runs_use_distinct_dirs_and_never_mutate_global_output_dir(isolated_env, monkeypatch):
    sentinel = "/must/not/be/mutated"
    monkeypatch.setattr(utils, "GLOBAL_OUTPUT_DIR", sentinel)

    run_a = service.create_run(topic="Same Topic", verbatim_mode=False, requested_parts=None)
    run_b = service.create_run(topic="Same Topic", verbatim_mode=False, requested_parts=None)

    assert run_a.output_dir != run_b.output_dir
    assert os.path.isdir(run_a.output_dir)
    assert os.path.isdir(run_b.output_dir)
    assert Path(run_a.output_dir).resolve().parent == isolated_env.output_dir.resolve()
    assert Path(run_b.output_dir).resolve().parent == isolated_env.output_dir.resolve()
    assert utils.GLOBAL_OUTPUT_DIR == sentinel


# ---------------------------------------------------------------------------
# 4. Watcher.stop() Guarantee & Accurate final_total_parts Broadcast
# ---------------------------------------------------------------------------

def _wire_fake_runner(monkeypatch, *, fail_on_turn: Optional[str] = None, two_part_script: bool = True):
    created_runners: List[_FakeRunner] = []

    def _build_runner(run, _agent):
        fake_ss = _FakeSessionService()
        run.session_service = fake_ss
        runner = _FakeRunner(fake_ss, fail_on_turn=fail_on_turn, two_part_script=two_part_script)
        created_runners.append(runner)
        return runner

    monkeypatch.setattr(service, "director_agent_factory", lambda **_kw: object())
    monkeypatch.setattr(service, "_build_runner", _build_runner)
    return created_runners


@pytest.mark.usefixtures("isolated_env")
def test_watcher_stop_called_on_turn1_and_turn2_success_and_accurate_total_parts(monkeypatch):
    """
    Verifies:
    - watcher.stop() is awaited after Turn 1 HITL pause AND after Turn 2 completion (no leaked polling task).
    - part_completed broadcasts accurate final_total_parts (2), NEVER None when requested_parts=None.
    """
    _wire_fake_runner(monkeypatch, two_part_script=True)

    async def _scenario():
        run = service.create_run(topic="Dynamic Parts Story", verbatim_mode=False, requested_parts=None)
        stop_spy = AsyncMock(wraps=run.watcher.stop)
        run.watcher.stop = stop_spy

        events_q: asyncio.Queue = asyncio.Queue()
        run.subscribers.append(events_q)

        await service.start_turn_1(run)
        assert run.status == "AWAITING_APPROVAL"
        assert stop_spy.await_count == 1
        assert run.watcher.is_running is False
        assert run.watcher.has_active_task is False

        await service.approve_and_start_turn_2(run, "Approved. Produce all parts.")
        assert run.status == "COMPLETED"
        assert stop_spy.await_count == 2
        assert run.watcher.is_running is False
        assert run.watcher.has_active_task is False

        part_events = []
        while not events_q.empty():
            event = events_q.get_nowait()
            if event["type"] == "part_completed":
                part_events.append(event["data"])

        assert len(part_events) == 2
        for part_event in part_events:
            assert part_event["total_parts"] == 2
            assert part_event["total_parts"] is not None

    asyncio.run(_scenario())


@pytest.mark.usefixtures("isolated_env")
def test_watcher_stop_called_on_turn1_error_and_turn2_error(monkeypatch):
    """Verifies watcher.stop() is ALWAYS awaited in finally even when Turn 1 or Turn 2 raises."""
    async def _scenario_turn1_err():
        _wire_fake_runner(monkeypatch, fail_on_turn="turn1")
        run = service.create_run(topic="Fail Turn 1")
        stop_spy = AsyncMock(wraps=run.watcher.stop)
        run.watcher.stop = stop_spy

        await service.start_turn_1(run)
        assert run.status == "FAILED"
        assert stop_spy.await_count == 1
        assert run.watcher.is_running is False
        assert run.watcher.has_active_task is False

    async def _scenario_turn2_err():
        _wire_fake_runner(monkeypatch, fail_on_turn="turn2")
        run = service.create_run(topic="Fail Turn 2")
        stop_spy = AsyncMock(wraps=run.watcher.stop)
        run.watcher.stop = stop_spy

        await service.start_turn_1(run)
        assert run.status == "AWAITING_APPROVAL"
        assert stop_spy.await_count == 1

        await service.approve_and_start_turn_2(run, "Approved.")
        assert run.status == "FAILED"
        assert stop_spy.await_count == 2
        assert run.watcher.is_running is False
        assert run.watcher.has_active_task is False

    asyncio.run(_scenario_turn1_err())
    asyncio.run(_scenario_turn2_err())


# ---------------------------------------------------------------------------
# 5. Multi-Turn HITL Revision Endpoint (POST /api/runs/{run_id}/revise)
# ---------------------------------------------------------------------------

def test_multi_turn_hitl_revise_and_approve_flow(isolated_env, monkeypatch):
    """Verifies POST /api/runs/{run_id}/revise forwards feedback & clarifying answers across multiple rounds."""
    runners = _wire_fake_runner(monkeypatch, two_part_script=True)

    create_res = isolated_env.client.post(
        "/api/runs",
        json={"topic": "Fall of Vijayanagara", "verbatim_mode": False},
    )
    assert create_res.status_code == 200
    run_id = create_res.json()["run_id"]

    details = isolated_env.client.get(f"/api/runs/{run_id}").json()
    assert details["status"] == "AWAITING_APPROVAL"
    assert details["revision_round"] == 1
    assert len(details["clarifying_questions"]) == 2
    assert details["asset_plan"]["web_count"] == 2

    bad_rev = isolated_env.client.post(f"/api/runs/{run_id}/revise", json={"feedback": ""})
    assert bad_rev.status_code == 400

    rev1 = isolated_env.client.post(
        f"/api/runs/{run_id}/revise",
        json={
            "feedback": "Make Part 1 more focused on architecture.",
            "answers": {"tone": "documentary", "focus": "architecture"},
        },
    )
    assert rev1.status_code == 200
    assert rev1.json()["revision_round"] == 2

    after_rev1 = isolated_env.client.get(f"/api/runs/{run_id}").json()
    assert after_rev1["status"] == "AWAITING_APPROVAL"
    assert after_rev1["revision_round"] == 2
    assert "Revised #1" in after_rev1["screenplay"][0]["title"]
    assert "architecture" in runners[0].messages_received[-1]
    assert "documentary" in runners[0].messages_received[-1]

    rev2 = isolated_env.client.post(
        f"/api/runs/{run_id}/revise",
        json={"feedback": "Tighten narration in Part 2."},
    )
    assert rev2.status_code == 200
    after_rev2 = isolated_env.client.get(f"/api/runs/{run_id}").json()
    assert after_rev2["status"] == "AWAITING_APPROVAL"
    assert after_rev2["revision_round"] == 3
    assert "Revised #2" in after_rev2["screenplay"][0]["title"]

    app_res = isolated_env.client.post(
        f"/api/runs/{run_id}/approve",
        json={"approval_text": "Approved after two revisions."},
    )
    assert app_res.status_code == 200
    final_state = isolated_env.client.get(f"/api/runs/{run_id}").json()
    assert final_state["status"] == "COMPLETED"
    assert final_state["final_movie_url"] is not None

    rev_after_done = isolated_env.client.post(
        f"/api/runs/{run_id}/revise",
        json={"feedback": "Too late"},
    )
    assert rev_after_done.status_code == 400


# ---------------------------------------------------------------------------
# 6. Translation Endpoint (POST /api/translate & GET /api/translate/{job_id})
# ---------------------------------------------------------------------------

def test_translate_endpoint_reuses_clean_master_and_transcript(isolated_env, monkeypatch):
    """POST /api/translate picks master_clean.mp4 + transcript.json (0 re-transcription) and runs adapter."""
    folder_name = "2026-12-26-sample-story-abc123"
    folder = _seed_history_folder(isolated_env.output_dir, folder_name)

    captured_jobs: List[TranslationJob] = []

    async def _fake_translator(job: TranslationJob) -> Dict[str, Any]:
        captured_jobs.append(job)
        out_vid = folder / f"master_subtitled_{job.target_language.lower()}.mp4"
        out_srt = folder / f"subtitles_{job.target_language.lower()}.srt"
        out_vid.write_bytes(b"marathi_translated_video")
        out_srt.write_text("1\n00:00:00,000 --> 00:00:04,000\nनमस्कार जग\n", encoding="utf-8")
        return {
            "output_video_path": str(out_vid),
            "subtitles_path": str(out_srt),
            "reused_transcript": job.reused_transcript,
            "notes": "Translated with zero re-transcription.",
        }

    monkeypatch.setattr(service, "translation_executor", _fake_translator)

    res = isolated_env.client.post(
        "/api/translate",
        json={"folder_name": folder_name, "target_language": "Marathi", "burn_subtitles": True},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["status"] == "ACCEPTED"
    assert body["reused_transcript"] is True
    assert body["source_video"].endswith("master_clean.mp4")

    job_id = body["job_id"]
    job_res = isolated_env.client.get(f"/api/translate/{job_id}")
    assert job_res.status_code == 200
    job_data = job_res.json()
    assert job_data["status"] == "COMPLETED"
    assert job_data["target_language"] == "Marathi"
    assert job_data["output_video_url"] == f"/output/{folder_name}/master_subtitled_marathi.mp4"
    assert job_data["subtitles_url"] == f"/output/{folder_name}/subtitles_marathi.srt"
    assert len(captured_jobs) == 1


def test_translate_validation_and_video_path_support(isolated_env, monkeypatch):
    folder_name = "2026-12-26-sample-story-abc123"
    folder = _seed_history_folder(isolated_env.output_dir, folder_name)

    monkeypatch.setattr(
        service,
        "translation_executor",
        lambda _job: {"output_video_path": str(folder / "master_subtitled_hindi.mp4")},
    )

    assert isolated_env.client.post("/api/translate", json={"target_language": "Hindi"}).status_code == 400
    assert isolated_env.client.post(
        "/api/translate",
        json={"folder_name": folder_name, "target_language": "   "},
    ).status_code == 400
    assert isolated_env.client.post(
        "/api/translate",
        json={"folder_name": "does-not-exist", "target_language": "Hindi"},
    ).status_code == 404

    res = isolated_env.client.post(
        "/api/translate",
        json={"video_path": f"/output/{folder_name}/master_clean.mp4", "target_language": "Hindi"},
    )
    assert res.status_code == 200
    assert res.json()["reused_transcript"] is True


# ---------------------------------------------------------------------------
# 7. Itemized Cost Breakdown Endpoint (GET /api/runs/{run_id}/cost)
# ---------------------------------------------------------------------------

def test_cost_endpoint_active_run_and_historical_folder(isolated_env):
    folder_name = "2026-12-26-sample-story-abc123"
    _seed_history_folder(isolated_env.output_dir, folder_name)

    hist_res = isolated_env.client.get(f"/api/runs/{folder_name}/cost")
    assert hist_res.status_code == 200
    hist_cost = hist_res.json()
    assert hist_cost["available"] is True
    assert hist_cost["source"] == "cost_report.json"
    assert hist_cost["total_usd"] == pytest.approx(0.4825)
    assert hist_cost["usd_per_minute"] == pytest.approx(0.2413)
    assert "llm" in hist_cost["by_modality"]
    assert "StoryArchitect" in hist_cost["by_agent"]
    assert "part_1" in hist_cost["by_scene"]

    run = service.create_run(topic="Cost Test Run")
    (Path(run.output_dir) / "cost_report.json").write_text(
        json.dumps({
            "run_id": run.run_id,
            "total_cost_usd": 0.75,
            "video_duration_seconds": 90.0,
            "by_modality": {"image": {"cost_usd": 0.10, "images": 2}},
            "by_agent": {"Director": {"cost_usd": 0.65}},
            "by_scene": {"part_1": {"cost_usd": 0.75}},
        }),
        encoding="utf-8",
    )
    active_res = isolated_env.client.get(f"/api/runs/{run.run_id}/cost")
    assert active_res.status_code == 200
    active_cost = active_res.json()
    assert active_cost["total_usd"] == pytest.approx(0.75)
    assert active_cost["usd_per_minute"] == pytest.approx(0.5)

    assert isolated_env.client.get("/api/runs/unknown-run-id/cost").status_code == 404


def test_cost_endpoint_reads_live_core_run_cost_ledger_and_cancel_stops_watcher(isolated_env):
    """Verifies live per-run RunCostLedger wiring and watcher cleanup on POST /cancel."""
    run = service.create_run(topic="Live Ledger & Cancel Test")
    assert run.cost_ledger is not None

    # Record offline billable image + TTS events directly into this run's isolated ledger
    run.cost_ledger.record_image_generation(
        model_id="gemini-nano-banana-3",
        count=1,
        resolution="2K",
        agent_name="SceneProducer",
        scene_id="part_1",
    )
    run.cost_ledger.record_tts(
        model_id="gemini-3.8-flash-lite-tts",
        audio_seconds=30.0,
        agent_name="SceneProducer",
        scene_id="part_1",
    )

    cost_res = isolated_env.client.get(f"/api/runs/{run.run_id}/cost")
    assert cost_res.status_code == 200
    cost_data = cost_res.json()
    assert cost_data["available"] is True
    assert cost_data["source"] == "live_ledger"
    assert cost_data["total_usd"] > 0.0
    assert "image" in cost_data["by_modality"]
    assert "SceneProducer" in cost_data["by_agent"]
    assert "part_1" in cost_data["by_scene"]

    # Verify POST /cancel awaits watcher.stop() and updates status
    stop_spy = AsyncMock(wraps=run.watcher.stop)
    run.watcher.stop = stop_spy
    cancel_res = isolated_env.client.post(f"/api/runs/{run.run_id}/cancel")
    assert cancel_res.status_code == 200
    assert run.status == "CANCELLED"
    assert stop_spy.await_count == 1
    assert run.watcher.is_running is False
    assert run.watcher.has_active_task is False


# ---------------------------------------------------------------------------
# 8. Multi-File Upload & Config Overrides
# ---------------------------------------------------------------------------

def test_multi_file_upload_and_config_overrides(isolated_env, monkeypatch):
    _wire_fake_runner(monkeypatch)

    docx_mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    files = [
        ("files", ("narration.wav", b"RIFF0000WAVE", "audio/wav")),
        ("files", ("brief.pdf", b"%PDF-1.4 mock", "application/pdf")),
        ("files", ("notes.docx", b"PK\x03\x04mock", docx_mime)),
        ("files", ("portrait.png", b"\x89PNG\r\n", "image/png")),
        ("files", ("clip.mp4", b"ftypmp42", "video/mp4")),
    ]
    up_res = isolated_env.client.post("/api/uploads", files=files)
    assert up_res.status_code == 200, up_res.text
    up_data = up_res.json()
    assert len(up_data["files"]) == 5
    modalities = {entry["modality"] for entry in up_data["files"]}
    assert modalities == {"audio", "document", "image", "video"}

    hist_list = isolated_env.client.get("/api/history").json()
    assert all(item["folder_name"] != "_uploads" for item in hist_list)

    bad_up = isolated_env.client.post(
        "/api/uploads",
        files=[("files", ("malware.exe", b"MZ", "application/octet-stream"))],
    )
    assert bad_up.status_code == 400

    # Create run with uploads + RV2 config overrides (grid_layout + liveliness + video_gen)
    run_res = isolated_env.client.post(
        "/api/runs",
        json={
            "topic": "Produce in Hindi using attached brief",
            "upload_session_id": up_data["upload_session_id"],
            "config_overrides": {
                "grid_layout": "2x2",
                "enable_video_gen": True,
                "video_resolution": "360p",
                "enable_liveliness": True,
                "batch_api_mode": True,
                "enable_sam": False,
                "enable_bgm": True,
            },
        },
    )
    assert run_res.status_code == 200
    run_id = run_res.json()["run_id"]
    run_info = isolated_env.client.get(f"/api/runs/{run_id}").json()
    assert len(run_info["uploaded_files"]) == 5
    assert run_info["config_overrides"]["grid_layout"] == "2x2"
    assert run_info["config_overrides"]["enable_liveliness"] is True
    assert run_info["config_overrides"]["video_resolution"] == "360p"
    assert run_info["config_overrides"]["batch_api_mode"] is True
    assert run_info["asset_plan"]["local_count"] == 5

    # Invalid video_resolution rejected
    bad_res = isolated_env.client.post(
        "/api/runs",
        json={
            "topic": "Bad resolution test",
            "config_overrides": {"enable_video_gen": True, "video_resolution": "4K"},
        },
    )
    assert bad_res.status_code == 400

    # Invalid grid_layout rejected
    bad_layout = isolated_env.client.post(
        "/api/runs",
        json={
            "topic": "Bad layout test",
            "config_overrides": {"grid_layout": "4x4"},
        },
    )
    assert bad_layout.status_code == 400


def test_api_config_exposes_rv2_fields_and_categorizer_handles_liveliness_and_2x2_grid(isolated_env):
    """Verifies /api/config exposes RV4 defaults, overrides flow into RunContext, and categorizer handles assets."""
    cfg_res = isolated_env.client.get("/api/config")
    assert cfg_res.status_code == 200
    cfg = cfg_res.json()
    assert cfg["grid_layout"] == "2x2"
    assert cfg["panels_per_scene"] == 4
    assert cfg["enable_video_gen"] is True
    assert cfg["video_gen_provider"] == "gemini_omni"
    assert cfg["video_scope"] == "agent_selective"
    assert cfg["max_omni_ratio"] == pytest.approx(0.12)
    assert cfg["max_hero_clips_per_video"] == 2
    assert cfg["max_action_clips_per_video"] == 2
    assert cfg["guarantee_opening_hook_omni"] is True
    assert cfg["hero_resolution"] == "720p"
    assert cfg["action_resolution"] == "360p"
    assert cfg["video_resolution"] == "360p"
    assert cfg["enable_liveliness"] is True
    assert cfg["liveliness_backend"] == "canvas_2d"
    assert cfg["liveliness_model"] == "gemini-4-neon"
    assert cfg["enable_dual_voice"] is True
    assert cfg["tts_voice"] == "Sulafat"
    assert cfg["tts_secondary_voice"] == "Puck"
    assert cfg["tts_speaking_rate"] == pytest.approx(0.88)
    assert cfg["enable_procedural_music"] is True
    assert cfg["enable_sfx_library"] is True
    assert cfg["enable_ambient_bed"] is True
    assert cfg["enable_intro_outro"] is True
    assert cfg["enable_bgm"] is False

    grid_2x2 = categorize_output_file("grid_2x2_part1.png", "/tmp/grid_2x2_part1.png", 1024, "run_slug")
    assert grid_2x2["category"] == "grid"
    assert grid_2x2["label"] == "2x2 Full-Bleed Grid"

    live_clip = categorize_output_file("liveliness_1_2.mp4", "/tmp/liveliness_1_2.mp4", 4096, "run_slug")
    assert live_clip["category"] == "liveliness"
    assert live_clip["media_type"] == "video"
    assert live_clip["label"] == "Canvas 2D Liveliness Clip"

    # Verify RV4 overrides propagate into RunContext cleanly
    run = service.create_run(
        topic="Nine Panel Selective Check",
        config_overrides={
            "grid_layout": "3x3",
            "video_scope": "all_panels",
            "hero_resolution": "360p",
            "action_resolution": "720p",
            "enable_liveliness": False,
            "enable_dual_voice": False,
            "enable_procedural_music": False,
            "guarantee_opening_hook_omni": False,
            "enable_sfx_library": False,
            "enable_ambient_bed": False,
            "enable_intro_outro": False,
            "enable_bgm": True,
            "max_run_usd": 4.5,
        },
    )
    assert run.run_context is not None
    assert run.run_context.config.image_gen.grid_layout == "3x3"
    assert run.run_context.config.image_gen.panels_per_scene == 9
    assert run.run_context.config.video_gen.scope == "all_panels"
    assert run.run_context.config.video_gen.hero_resolution == "360p"
    assert run.run_context.config.video_gen.action_resolution == "720p"
    assert run.run_context.config.video_gen.guarantee_opening_hook_omni is False
    assert run.run_context.config.liveliness.enabled is False
    assert run.run_context.config.tts.dual_voice_enabled is False
    assert run.run_context.config.bgm.procedural_music_enabled is False
    assert run.run_context.config.audio.enable_sfx_library is False
    assert run.run_context.config.audio.enable_ambient_bed is False
    assert run.run_context.config.intro_outro.enabled is False
    assert run.run_context.config.bgm.enabled is True
    assert run.run_context.config.budget.max_run_usd == pytest.approx(4.5)

    # Verify Code Animation Only (video_scope='none') disables video_gen
    code_only = service.create_run(
        topic="Code Animation Only Check",
        config_overrides={"video_scope": "none"},
    )
    assert code_only.run_context.config.video_gen.enabled is False
    assert code_only.run_context.config.video_gen.scope == "none"

    # Verify 3x3 (9-panel) intermediate output inspection collects all 9 subscenes
    fake_state: Dict[str, Any] = {}
    for idx in range(1, 10):
        sub_p = Path(run.output_dir) / f"sub_1_{idx}.mp4"
        sub_p.write_bytes(b"mp4")
        fake_state[f"part_1_sub_{idx}"] = str(sub_p)
    part_summary = run.check_part_intermediate_outputs(1, fake_state)
    assert part_summary["subscenes_count"] == 9


def test_rv4_override_validation_errors(isolated_env):
    """Invalid video_scope, hero_resolution, action_resolution, or max_run_usd return HTTP 400."""
    bad_payloads = [
        {"video_scope": "bogus_scope"},
        {"hero_resolution": "4k"},
        {"action_resolution": "1080p"},
        {"max_run_usd": -1.0},
        {"max_run_usd": 0.0},
    ]
    for override in bad_payloads:
        res = isolated_env.client.post(
            "/api/runs",
            json={"topic": "Validation Check", "config_overrides": override},
        )
        assert res.status_code == 400, f"Expected 400 for {override}, got {res.status_code}"


def test_scan_folder_endpoint_preview_and_security(isolated_env, tmp_path):
    """POST /api/assets/scan-folder discovers media/docs safely and blocks traversal/system roots."""
    local_dir = tmp_path / "story_assets"
    local_dir.mkdir()
    (local_dir / "hero.png").write_bytes(b"\x89PNG\r\n")
    (local_dir / "brief.pdf").write_bytes(b"%PDF-1.4")
    (local_dir / "notes.md").write_text("# Story Notes", encoding="utf-8")
    (local_dir / "voice.wav").write_bytes(b"RIFF0000WAVE")
    (local_dir / "clip.mp4").write_bytes(b"ftypmp42")

    res = isolated_env.client.post(
        "/api/assets/scan-folder",
        json={"folder_path": str(local_dir)},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["status"] == "SUCCESS"
    assert body["counts"]["images"] == 1
    assert body["counts"]["documents"] == 2
    assert body["counts"]["pdfs"] == 1
    assert body["counts"]["audio"] == 1
    assert body["counts"]["video"] == 1
    assert body["counts"]["total"] == 5

    # Traversal and forbidden OS roots blocked with HTTP 403
    for bad_path in ("../secret", "C:\\Windows\\System32", "/etc", "C:\\", "/"):
        bad_res = isolated_env.client.post("/api/assets/scan-folder", json={"folder_path": bad_path})
        assert bad_res.status_code == 403, f"Expected 403 for {bad_path}, got {bad_res.status_code}"

    # Non-existent safe directory -> 404
    missing_res = isolated_env.client.post(
        "/api/assets/scan-folder",
        json={"folder_path": str(tmp_path / "does_not_exist")},
    )
    assert missing_res.status_code == 404

    # Regular file instead of directory -> 400
    file_res = isolated_env.client.post(
        "/api/assets/scan-folder",
        json={"folder_path": str(local_dir / "hero.png")},
    )
    assert file_res.status_code == 400


def test_sfx_library_endpoint_returns_manifest(isolated_env, tmp_path, monkeypatch):
    """GET /api/sfx-library returns procedural sound library metadata cleanly."""
    sfx_dir = tmp_path / "sfx_library"
    sfx_dir.mkdir()
    (sfx_dir / "library.json").write_text(
        json.dumps({
            "version": "1.0",
            "assets": [
                {"name": "marker_scribble", "filename": "marker_scribble.wav", "duration_sec": 3.0},
                {"name": "whiteboard_wipe_whoosh", "filename": "whiteboard_wipe_whoosh.wav", "duration_sec": 0.4},
                {"name": "ambient_focus_pad", "filename": "ambient_focus_pad.wav", "duration_sec": 30.0},
            ],
        }),
        encoding="utf-8",
    )

    loaded = load_sfx_library_manifest(str(sfx_dir))
    assert loaded["available"] is True
    assert loaded["count"] == 3
    assert loaded["assets"][0]["name"] == "marker_scribble"

    monkeypatch.setattr(web_server, "load_sfx_library_manifest", lambda: loaded)
    res = isolated_env.client.get("/api/sfx-library")
    assert res.status_code == 200
    data = res.json()
    assert data["available"] is True
    assert data["count"] == 3

    # Missing directory gracefully returns available=False
    missing_loaded = load_sfx_library_manifest(str(tmp_path / "no_sfx_here"))
    assert missing_loaded["available"] is False
    assert missing_loaded["count"] == 0


def test_explicit_uploaded_files_subset_does_not_resurrect_removed_files(isolated_env, monkeypatch):
    """When uploaded_files is explicitly provided alongside upload_session_id, removed files stay excluded."""
    _wire_fake_runner(monkeypatch)

    up_res = isolated_env.client.post(
        "/api/uploads",
        files=[
            ("files", ("keep.png", b"\x89PNG\r\nkeep", "image/png")),
            ("files", ("removed.pdf", b"%PDF-1.4 drop", "application/pdf")),
        ],
    )
    assert up_res.status_code == 200
    up_data = up_res.json()
    kept_path = up_data["files"][0]["path"]
    removed_path = up_data["files"][1]["path"]

    # Simulate user removing the second chip in UI while session ID is still sent
    run_res = isolated_env.client.post(
        "/api/runs",
        json={
            "topic": "Subset upload test",
            "upload_session_id": up_data["upload_session_id"],
            "uploaded_files": [kept_path],
        },
    )
    assert run_res.status_code == 200
    run_info = isolated_env.client.get(f"/api/runs/{run_res.json()['run_id']}").json()
    assert run_info["uploaded_files"] == [kept_path]
    assert removed_path not in run_info["uploaded_files"]

    # Explicit empty list with upload_session_id must attach ZERO files
    empty_res = isolated_env.client.post(
        "/api/runs",
        json={
            "topic": "All uploads removed test",
            "upload_session_id": up_data["upload_session_id"],
            "uploaded_files": [],
        },
    )
    assert empty_res.status_code == 200
    empty_info = isolated_env.client.get(f"/api/runs/{empty_res.json()['run_id']}").json()
    assert empty_info["uploaded_files"] == []


# ---------------------------------------------------------------------------
# 9. Frontend Markup, Dockerfile & Requirements Contracts
# ---------------------------------------------------------------------------

def test_frontend_v2_ui_controls_present(isolated_env):
    res = isolated_env.client.get("/")
    assert res.status_code == 200
    html = res.text

    required_ids = [
        'id="hitl-panel"',
        'id="clarifying-questions-section"',
        'id="asset-plan-section"',
        'id="hitl-revision-input"',
        'id="btn-request-revision"',
        'id="btn-approve-screenplay"',
        'id="cost-drawer"',
        'id="btn-open-cost-drawer"',
        'id="tab-translate"',
        'id="translate-run-select"',
        'id="translate-language-input"',
        'id="btn-start-translate"',
        'id="asset-tab-upload"',
        'id="asset-tab-folder"',
        'id="upload-dropzone"',
        'id="btn-scan-folder"',
        'id="folder-scan-preview"',
        'id="sfx-library-badge"',
        'id="override-video-scope"',
        'value="agent_selective" selected',
        'id="override-hero-res"',
        'id="override-grid-layout"',
        'value="2x2" selected',
        'value="3x2"',
        'value="3x3"',
        'id="override-video-gen" checked',
        'id="override-video-res"',
        'id="override-liveliness" checked',
        'id="override-dual-voice" checked',
        'id="override-procedural-music" checked',
        'id="override-sfx-ambient" checked',
        'id="override-intro-outro" checked',
        'id="override-max-budget"',
        'id="override-batch-api"',
        'id="override-sam"',
        'id="override-bgm"',
        'id="live-video-player"',
        'id="live-image-player"',
        'id="parts-production-section"',
    ]
    for marker in required_ids:
        assert marker in html, f"Missing UI element: {marker}"
    assert 'id="override-video-res" class="select-mini" disabled' not in html


def test_dockerfile_includes_indic_and_unicode_fonts():
    dockerfile_text = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    for pkg in (
        "fonts-noto-core",
        "fonts-noto-extra",
        "fonts-dejavu-core",
        "ffmpeg",
        "chromium",
        "PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH=/usr/bin/chromium",
    ):
        assert pkg in dockerfile_text, f"Missing Dockerfile dependency/env: {pkg}"


def test_requirements_txt_includes_v2_and_existing_deps():
    req_lines = {
        line.strip().split("==")[0].split(">=")[0].lower()
        for line in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    expected = {
        "google-genai",
        "google-adk",
        "fastapi",
        "uvicorn",
        "sse-starlette",
        "pydantic",
        "pyyaml",
        "aiosqlite",
        "python-docx",
        "pymupdf",
        "playwright",
        "ddgs",
        "pytest",
        "pytest-asyncio",
        "python-multipart",
    }
    missing = expected - req_lines
    assert not missing, f"Missing packages in requirements.txt: {sorted(missing)}"
