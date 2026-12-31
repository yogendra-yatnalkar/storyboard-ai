"""
Storyboard AI - FastAPI Web Server.
Provides REST and SSE endpoints for the Storyboard Studio web interface,
manages multi-turn HITL planning/revision/production lifecycles, supports multi-file uploads
and local folder ingestion, exposes read-only history & itemized cost reports with strict
path-traversal validation, runs video translation flows, and streams media assets.
"""
import asyncio
import json
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Ensure storyboard-agent and web package roots are importable
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
AGENT_ROOT = os.path.join(PROJECT_ROOT, "storyboard-agent")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
STATIC_DIR = os.path.join(CURRENT_DIR, "static")

if AGENT_ROOT not in sys.path:
    sys.path.insert(0, AGENT_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# pylint: disable=wrong-import-position
from tools.local_assets_tool import scan_local_assets_fn
from web.runner_service import (
    ALLOWED_UPLOAD_EXTENSIONS,
    PathTraversalError,
    VALID_GRID_LAYOUTS,
    VALID_HARNESSES,
    VALID_VIDEO_RESOLUTIONS,
    VALID_VIDEO_SCOPES,
    classify_upload_modality,
    load_sfx_library_manifest,
    resolve_safe_input_folder,
    service,
)
# pylint: enable=wrong-import-position

# Create FastAPI app
app = FastAPI(
    title="Storyboard AI - Studio",
    description="Interactive Multi-Agent Storyboard Production Studio powered by Google ADK & Gemini",
    version="2.0.0",
)

# Enable CORS for flexible local or Cloud Run origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount outputs directory so generated images, audio, and videos can be streamed directly
os.makedirs(OUTPUT_DIR, exist_ok=True)
app.mount("/output", StaticFiles(directory=OUTPUT_DIR), name="output")


# ---------------------------------------------------------------------------
# Request & Response Models
# ---------------------------------------------------------------------------

class ConfigOverrides(BaseModel):
    grid_layout: Optional[str] = Field(
        None,
        description="Storyboard grid layout: '2x2' (Full-Bleed 16:9), '3x2', or '3x3'",
    )
    video_scope: Optional[str] = Field(
        None,
        description="Motion strategy: 'agent_selective', 'all_panels', 'none', 'climax', 'last_panel', 'random_50'",
    )
    enable_video_gen: Optional[bool] = Field(
        None,
        description="Enable post-drawing AI video motion (ON by default)",
    )
    video_resolution: Optional[str] = Field(None, description="Legacy action video resolution: '360p' or '720p'")
    hero_resolution: Optional[str] = Field(None, description="Hero clip resolution: '720p' or '360p'")
    action_resolution: Optional[str] = Field(None, description="Action clip resolution: '360p' or '720p'")
    enable_liveliness: Optional[bool] = Field(
        None,
        description="Enable Code Liveliness (Canvas 2D + SVG + WebGL, ON by default)",
    )
    enable_dual_voice: Optional[bool] = Field(
        None,
        description="Enable Dual-Voice Dialogue (Host + CoHost per-beat modulation, ON by default)",
    )
    enable_procedural_music: Optional[bool] = Field(
        None,
        description="Enable $0.00 Code-Composed Musical Soundtrack (ON by default; Lyria stays OFF)",
    )
    guarantee_opening_hook_omni: Optional[bool] = Field(
        None,
        description="Guarantee Scene 1 opening action hook gets first 720p Omni Hero slot (ON by default)",
    )
    enable_sfx_library: Optional[bool] = Field(None, description="Enable Studio Procedural SFX library ($0.00)")
    enable_ambient_bed: Optional[bool] = Field(None, description="Enable seamless procedural ambient pad ($0.00)")
    enable_intro_outro: Optional[bool] = Field(None, description="Enable branded Intro/Outro cards")
    batch_api_mode: Optional[bool] = Field(None, description="Enable config-gated Gemini Batch API where supported")
    enable_sam: Optional[bool] = Field(None, description="Enable client-optimized SAM 3 segmentation")
    enable_bgm: Optional[bool] = Field(None, description="Enable optional Lyria BGM (OFF by default)")
    max_run_usd: Optional[float] = Field(None, description="Optional max budget guardrail in USD")
    enforce_budget_cap: Optional[bool] = Field(None, description="Hard-stop run when max_run_usd is reached")


class ScanFolderRequest(BaseModel):
    folder_path: str = Field(..., description="Local directory path to inspect safely")
    max_depth: int = Field(3, ge=0, le=5, description="Maximum directory traversal depth")
    max_files: int = Field(200, ge=1, le=500, description="Maximum files inspected")


class CreateRunRequest(BaseModel):
    topic: str = Field("", description="Topic prompt, verbatim script, or instructions")
    verbatim_mode: bool = Field(False, description="Strict verbatim narration mode (script_editable=False)")
    requested_parts: Optional[int] = Field(None, description="Optional number of Parts (auto-decided if None)")
    harness: str = Field(
        "adk",
        description="Execution harness: 'adk' (Standalone ADK) or 'agy' (Antigravity AGY $0 LLM)",
    )
    input_folder: Optional[str] = Field(None, description="Optional local folder path containing mixed assets")
    uploaded_files: Optional[List[str]] = Field(None, description="Optional uploaded file paths from /api/uploads")
    upload_session_id: Optional[str] = Field(None, description="Optional staged upload session ID")
    config_overrides: Optional[ConfigOverrides] = Field(None, description="Optional per-run feature toggles")


class ReviseRunRequest(BaseModel):
    feedback: str = Field("", description="Human revision instructions for Story Architect")
    answers: Optional[Dict[str, str]] = Field(None, description="Answers to clarifying questions at HITL gate")
    screenplay: Optional[list] = Field(None, description="Optional inline screenplay edits alongside feedback")


class ApproveRunRequest(BaseModel):
    approval_text: Optional[str] = Field(
        "Approved. Proceed with video production and assembly.",
        description="Human approval message or notes",
    )
    screenplay: Optional[list] = Field(None, description="Optional director-revised screenplay")


class TranslateRequest(BaseModel):
    run_id: Optional[str] = Field(None, description="Active run ID or historical output folder name")
    folder_name: Optional[str] = Field(None, description="Historical output folder name inside output/")
    video_path: Optional[str] = Field(None, description="Path or /output/... URL to a video file")
    target_language: str = Field(..., description="Target language for dubbing & Unicode subtitles")
    voice_name: Optional[str] = Field(None, description="Optional TTS voice override")
    burn_subtitles: bool = Field(True, description="Whether to burn crisp Unicode subtitles onto translated video")


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------

def _sanitize_upload_filename(filename: str) -> str:
    """Strips directory components and unsafe characters from an uploaded filename."""
    base = os.path.basename((filename or "file").replace("\\", "/"))
    stem, ext = os.path.splitext(base)
    safe_stem = re.sub(r"[^a-zA-Z0-9._\-]+", "_", stem).strip("._") or "upload"
    safe_ext = re.sub(r"[^a-zA-Z0-9.]+", "", ext).lower()
    return f"{safe_stem[:60]}{safe_ext}"


def _resolve_upload_session_files(upload_session_id: str) -> List[str]:
    """Resolves uploaded files strictly inside OUTPUT_DIR/_uploads/<upload_session_id>."""
    if not upload_session_id or not re.fullmatch(r"[a-zA-Z0-9_\-]{4,64}", upload_session_id):
        raise PathTraversalError(f"Invalid upload_session_id: '{upload_session_id}'")
    uploads_root = Path(OUTPUT_DIR).resolve() / "_uploads"
    session_dir = (uploads_root / upload_session_id).resolve()
    try:
        is_inside = session_dir.is_relative_to(uploads_root)
    except AttributeError:
        is_inside = os.path.commonpath([str(uploads_root), str(session_dir)]) == str(uploads_root)
    if not is_inside or session_dir.parent != uploads_root:
        raise PathTraversalError("Upload session path escapes uploads root.")
    if not session_dir.is_dir():
        return []
    return [str(entry) for entry in sorted(session_dir.iterdir()) if entry.is_file()]


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health_check():
    """Health check endpoint for Cloud Run and monitoring."""
    return {
        "status": "healthy",
        "service": "storyboard-ai-studio",
        "version": "2.0.0",
        "output_dir": OUTPUT_DIR,
    }


@app.get("/api/config")
async def get_config():
    """Returns active v2/RV7 pipeline configurations (including AGY harness auto-detection)."""
    return service.get_pipeline_config()


@app.get("/api/harness/status")
async def get_harness_status():
    """Returns live auto-detection status for the local Antigravity (AGY) harness."""
    agy_status = service.get_agy_harness_status()
    return {
        "default_harness": "adk",
        "supported_harnesses": list(VALID_HARNESSES),
        "agy_harness": agy_status,
    }


@app.get("/api/sfx-library")
async def get_sfx_library():
    """Returns available procedural sound design assets from assets/sfx_library/library.json."""
    return load_sfx_library_manifest()


@app.post("/api/assets/scan-folder")
async def scan_local_folder(req: ScanFolderRequest):
    """
    Safely scans a user-specified local folder (localhost mode) and returns an instant preview
    of discovered images, documents (PDF/DOCX/TXT/MD), audio, and video assets.
    """
    try:
        resolved_dir = resolve_safe_input_folder(req.folder_path)
    except PathTraversalError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    if not os.path.exists(resolved_dir):
        raise HTTPException(status_code=404, detail=f"Folder not found: '{req.folder_path}'")
    if not os.path.isdir(resolved_dir):
        raise HTTPException(status_code=400, detail=f"Path is not a directory: '{req.folder_path}'")

    scan_data = scan_local_assets_fn(
        resolved_dir,
        max_depth=req.max_depth,
        max_files=req.max_files,
    )
    if scan_data.get("status") != "SUCCESS":
        raise HTTPException(status_code=400, detail=scan_data.get("error", "Folder scan failed."))

    return {
        "status": "SUCCESS",
        "folder_path": scan_data["folder_path"],
        "counts": {
            "images": scan_data.get("image_count", 0),
            "documents": scan_data.get("document_count", 0),
            "pdfs": scan_data.get("pdf_count", 0),
            "docx": scan_data.get("docx_count", 0),
            "audio": scan_data.get("audio_count", 0),
            "video": scan_data.get("video_count", 0),
            "total": scan_data.get("total_count", 0),
        },
        "images": scan_data.get("images", []),
        "documents": scan_data.get("documents", []),
        "audio_files": scan_data.get("audio_files", []),
        "video_files": scan_data.get("video_files", []),
        "truncated": scan_data.get("truncated", False),
        "skipped_symlinks": scan_data.get("skipped_symlinks", 0),
    }


@app.post("/api/uploads")
async def upload_assets(files: List[UploadFile] = File(...)):
    """
    Multi-file upload endpoint supporting audio, PDF, DOCX, images, and video.
    Stores files safely under output/_uploads/<session_id>/ with sanitized collision-free names.
    """
    if not files:
        raise HTTPException(status_code=400, detail="At least one file must be uploaded.")

    upload_session_id = f"up_{uuid.uuid4().hex[:12]}"
    session_dir = os.path.join(OUTPUT_DIR, "_uploads", upload_session_id)
    os.makedirs(session_dir, exist_ok=True)

    saved_files = []
    for upload_file in files:
        safe_name = _sanitize_upload_filename(upload_file.filename or "upload.bin")
        ext = os.path.splitext(safe_name)[1].lower()
        if ext not in ALLOWED_UPLOAD_EXTENSIONS:
            allowed_str = ", ".join(sorted(ALLOWED_UPLOAD_EXTENSIONS))
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}' for '{upload_file.filename}'. Allowed: {allowed_str}",
            )

        unique_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
        dest_path = os.path.join(session_dir, unique_name)
        content = await upload_file.read()
        with open(dest_path, "wb") as out_f:
            out_f.write(content)

        saved_files.append({
            "original_name": upload_file.filename,
            "saved_name": unique_name,
            "path": dest_path,
            "modality": classify_upload_modality(safe_name),
            "size_bytes": len(content),
        })

    return {
        "status": "SUCCESS",
        "upload_session_id": upload_session_id,
        "upload_dir": session_dir,
        "files": saved_files,
    }


@app.post("/api/runs")
async def create_and_start_run(req: CreateRunRequest, background_tasks: BackgroundTasks):
    """
    Creates a new storyboard run with a unique per-run directory in output/
    and starts Turn 1 (Ingestion, Planning & Grounding -> HITL Review Gate).
    """
    uploaded_paths: List[str] = []
    if req.upload_session_id:
        try:
            session_files = _resolve_upload_session_files(req.upload_session_id)
        except PathTraversalError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if req.uploaded_files is None:
            uploaded_paths.extend(session_files)

    if req.uploaded_files is not None:
        uploads_root = Path(OUTPUT_DIR).resolve() / "_uploads"
        for file_path in req.uploaded_files:
            if not file_path or "\x00" in file_path or ".." in Path(file_path).parts:
                raise HTTPException(status_code=403, detail=f"Unsafe uploaded file path: '{file_path}'")
            resolved = Path(file_path).resolve()
            try:
                in_uploads = resolved.is_relative_to(uploads_root)
            except AttributeError:
                in_uploads = os.path.commonpath([str(uploads_root), str(resolved)]) == str(uploads_root)
            if not in_uploads:
                raise HTTPException(status_code=403, detail=f"Uploaded file path outside uploads dir: '{file_path}'")
            if resolved.is_file() and str(resolved) not in uploaded_paths:
                uploaded_paths.append(str(resolved))

    validated_folder: Optional[str] = None
    if req.input_folder and req.input_folder.strip():
        try:
            validated_folder = resolve_safe_input_folder(req.input_folder)
        except PathTraversalError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not os.path.isdir(validated_folder):
            raise HTTPException(status_code=400, detail=f"Input folder does not exist: '{req.input_folder}'")

    topic_clean = (req.topic or "").strip()
    if not topic_clean and not uploaded_paths and not validated_folder:
        raise HTTPException(status_code=400, detail="Topic, uploaded files, or input_folder must be provided.")

    if not topic_clean:
        topic_clean = (
            f"Storyboard from {os.path.basename(validated_folder)}"
            if validated_folder
            else f"Storyboard from {len(uploaded_paths)} uploaded asset(s)"
        )

    overrides_dict: Dict[str, object] = {}
    if req.config_overrides is not None:
        raw_ov = req.config_overrides.model_dump(exclude_none=True)
        for res_key in ("video_resolution", "hero_resolution", "action_resolution"):
            if res_key in raw_ov and raw_ov[res_key] not in VALID_VIDEO_RESOLUTIONS:
                raise HTTPException(status_code=400, detail=f"{res_key} must be '360p' or '720p'.")
        if "grid_layout" in raw_ov and raw_ov["grid_layout"] not in VALID_GRID_LAYOUTS:
            raise HTTPException(
                status_code=400,
                detail=f"grid_layout must be one of {list(VALID_GRID_LAYOUTS)}.",
            )
        if "video_scope" in raw_ov and raw_ov["video_scope"] not in VALID_VIDEO_SCOPES:
            raise HTTPException(
                status_code=400,
                detail=f"video_scope must be one of {list(VALID_VIDEO_SCOPES)}.",
            )
        if "max_run_usd" in raw_ov:
            budget_val = float(raw_ov["max_run_usd"])
            if budget_val <= 0.0 or budget_val > 500.0:
                raise HTTPException(status_code=400, detail="max_run_usd must be between 0.01 and 500.0.")
        overrides_dict = raw_ov

    harness_val = (req.harness or "adk").strip().lower()
    if harness_val not in VALID_HARNESSES:
        raise HTTPException(
            status_code=400,
            detail=f"harness must be one of {list(VALID_HARNESSES)}.",
        )
    if harness_val == "agy":
        agy_status = service.get_agy_harness_status()
        if not agy_status.get("available"):
            reason = agy_status.get("reason") or "Antigravity local server not detected."
            raise HTTPException(
                status_code=400,
                detail=f"Antigravity (AGY) harness is unavailable: {reason}",
            )

    run = service.create_run(
        topic=topic_clean,
        verbatim_mode=req.verbatim_mode,
        requested_parts=req.requested_parts,
        harness=harness_val,
        input_folder=validated_folder,
        uploaded_files=uploaded_paths,
        config_overrides=overrides_dict,
        output_base_dir=OUTPUT_DIR,
    )

    if harness_val == "agy":
        background_tasks.add_task(service.start_agy_run, run)
    else:
        background_tasks.add_task(service.start_turn_1, run)

    return {
        "status": "ACCEPTED",
        "run_id": run.run_id,
        "harness": run.harness,
        "folder_name": run.folder_name,
        "output_dir": run.output_dir,
        "config_overrides": run.config_overrides,
        "agy_conversation_id": run.agy_conversation_id,
    }


@app.get("/api/runs")
async def list_runs():
    """Lists all in-memory runs from current session."""
    return service.list_runs()


@app.get("/api/runs/{run_id:path}/cost")
async def get_run_cost_breakdown(run_id: str):
    """
    Returns live or final itemized cost_report.json breakdown
    (by scene, agent, modality, total USD, USD/min) for an active run or historical folder.
    """
    try:
        return service.get_run_cost(run_id, output_base_dir=OUTPUT_DIR)
    except PathTraversalError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/runs/{run_id}")
async def get_run_details(run_id: str):
    """Returns complete state, logs, screenplay, asset plan, and generated assets for a run."""
    run = service.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return run.to_dict()


@app.post("/api/runs/{run_id}/revise")
async def revise_run(run_id: str, req: ReviseRunRequest, background_tasks: BackgroundTasks):
    """
    Multi-turn HITL Revision Gate:
    Forwards director feedback and clarifying-question answers to the planning session
    so Story Architect revises the screenplay before approval.
    """
    run = service.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    if run.status != "AWAITING_APPROVAL":
        raise HTTPException(
            status_code=400,
            detail=f"Run '{run_id}' cannot be revised in state '{run.status}'. Must be in 'AWAITING_APPROVAL'.",
        )

    has_feedback = bool(req.feedback and req.feedback.strip())
    has_answers = bool(req.answers and any(str(v).strip() for v in req.answers.values()))
    has_screenplay = bool(req.screenplay and len(req.screenplay) > 0)
    if not (has_feedback or has_answers or has_screenplay):
        raise HTTPException(
            status_code=400,
            detail="Provide revision feedback, clarifying answers, or screenplay edits.",
        )

    background_tasks.add_task(
        service.revise_run,
        run,
        req.feedback,
        req.answers,
        req.screenplay,
    )

    return {
        "status": "ACCEPTED",
        "run_id": run_id,
        "revision_round": run.revision_round + 1,
        "message": "Revision feedback forwarded to Story Architect.",
    }


@app.post("/api/runs/{run_id}/approve")
async def approve_run(run_id: str, req: ApproveRunRequest, background_tasks: BackgroundTasks):
    """
    Human-in-the-Loop Approval Gate:
    Approves the architected screenplay and begins Turn 2 (Part production & master assembly).
    """
    run = service.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    if run.status != "AWAITING_APPROVAL":
        raise HTTPException(
            status_code=400,
            detail=f"Run '{run_id}' cannot be approved in state '{run.status}'. Must be in 'AWAITING_APPROVAL'.",
        )

    background_tasks.add_task(service.approve_and_start_turn_2, run, req.approval_text or "", req.screenplay)

    return {
        "status": "ACCEPTED",
        "run_id": run_id,
        "message": "Screenplay approved. Video production loop initiated.",
    }


@app.post("/api/runs/{run_id}/cancel")
async def cancel_run(run_id: str):
    """Halts execution of an active run and stops its folder watcher."""
    run = service.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    await service.cancel_run(run)
    return {"status": "SUCCESS", "run_id": run_id, "message": "Run cancelled."}


@app.get("/api/runs/{run_id}/stream")
async def stream_run_events(run_id: str, request: Request):
    """
    Server-Sent Events (SSE) stream for real-time logs, new asset alerts,
    HITL review/revision gates, and video completion notifications.
    """
    run = service.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    queue: asyncio.Queue = asyncio.Queue()
    run.subscribers.append(queue)

    async def event_generator():
        initial_msg = {
            "type": "init",
            "data": run.to_dict(),
        }
        yield f"event: {initial_msg['type']}\ndata: {json.dumps(initial_msg['data'])}\n\n"

        for log_entry in run.logs:
            yield f"event: log\ndata: {json.dumps(log_entry)}\n\n"

        if run.parts_status:
            total_parts = run.effective_total_parts
            for p_num, p_data in run.parts_status.items():
                payload = {"part_number": p_num, "total_parts": total_parts, "part_summary": p_data}
                yield f"event: part_completed\ndata: {json.dumps(payload)}\n\n"

        if run.status == "AWAITING_APPROVAL":
            hitl_event = {
                "prompt_message": run.hitl_message,
                "screenplay": run.screenplay,
                "clarifying_questions": run.clarifying_questions,
                "asset_plan": run.asset_plan,
                "revision_round": run.revision_round,
                "topic": run.topic,
                "parts_count": len(run.screenplay),
            }
            yield f"event: hitl_gate\ndata: {json.dumps(hitl_event)}\n\n"

        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"event: {msg['type']}\ndata: {json.dumps(msg['data'])}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            if queue in run.subscribers:
                run.subscribers.remove(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Translation Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/translate")
async def translate_video_endpoint(req: TranslateRequest, background_tasks: BackgroundTasks):
    """
    Initiates a TranslationAgent flow for an existing run/folder or validated video path.
    Reuses `master_clean.mp4` and `transcript.json` automatically (0 re-transcription calls)
    when translating an existing Storyboard AI run.
    """
    if not (req.run_id or req.folder_name or req.video_path):
        raise HTTPException(
            status_code=400,
            detail="Provide at least one of 'run_id', 'folder_name', or 'video_path'.",
        )
    if not req.target_language or not req.target_language.strip():
        raise HTTPException(status_code=400, detail="target_language cannot be empty.")

    try:
        job = service.create_translation_job(
            target_language=req.target_language.strip(),
            run_id=req.run_id,
            folder_name=req.folder_name,
            video_path=req.video_path,
            voice_name=req.voice_name,
            burn_subtitles=req.burn_subtitles,
            output_base_dir=OUTPUT_DIR,
        )
    except PathTraversalError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    background_tasks.add_task(service.execute_translation, job, OUTPUT_DIR)

    return {
        "status": "ACCEPTED",
        "job_id": job.job_id,
        "target_language": job.target_language,
        "source_folder": job.source_folder,
        "source_video": job.source_video,
        "reused_transcript": job.reused_transcript,
    }


@app.get("/api/translate")
async def list_translation_jobs():
    """Lists all translation jobs created in the current server session."""
    return service.list_translations()


@app.get("/api/translate/{job_id}")
async def get_translation_job(job_id: str):
    """Returns status, output URLs, and cost info for a translation job."""
    job = service.get_translation_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Translation job '{job_id}' not found.")
    return job.to_dict()


# ---------------------------------------------------------------------------
# Read-Only History Endpoints (Strict Path-Traversal Protection)
# ---------------------------------------------------------------------------

@app.get("/api/history")
async def list_history():
    """Lists historical output folders in output/ directory (pure read-only)."""
    return service.list_history_folders(output_base_dir=OUTPUT_DIR)


@app.get("/api/history/{folder_name:path}")
async def get_history_folder_details(folder_name: str):
    """
    Pure read-only history loader returning manifest.json, cost_report.json, transcript metadata,
    and categorized media files inside a historical output folder.
    Strictly blocks path traversal ('..', absolute paths, nested paths, escapes).
    """
    try:
        return service.load_history_folder(folder_name, output_base_dir=OUTPUT_DIR)
    except PathTraversalError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# Mount Static Frontend
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")


def main():
    import uvicorn

    port = int(os.getenv("PORT", "8080"))
    host = os.getenv("HOST", "0.0.0.0")
    print(f"Starting Storyboard AI Studio on http://localhost:{port}")
    uvicorn.run("web.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
