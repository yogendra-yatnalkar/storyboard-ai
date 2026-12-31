"""Persistent run schemas, atomic JSON I/O, and safe work-directory cleanup.

Defines the canonical on-disk contracts shared across Wave-1/Wave-2 workers
and the Web Studio backend:
- ``manifest.json`` (``RunManifest``)
- ``transcript.json`` (``TranscriptDocument``)
- ``cost_report.json`` (``CostReport``)
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Union

from pydantic import BaseModel, Field

RunStatus = Literal[
    "created",
    "planning",
    "awaiting_approval",
    "producing",
    "assembling",
    "translating",
    "completed",
    "incomplete",
    "failed",
    "cancelled",
]

CostModality = Literal[
    "llm",
    "image",
    "tts",
    "transcribe",
    "video",
    "bgm",
    "sam3_gpu",
    "grounding",
    "search_free",
    "other",
]


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Transcript Schema (transcript.json)
# ---------------------------------------------------------------------------


class TranscriptWord(BaseModel):
    """Single word-level timestamp returned by ``gemini-transcribe-1``."""

    word: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    confidence: Optional[float] = None
    speaker: Optional[str] = None


class TranscriptSegment(BaseModel):
    """Coarse narration segment aligned to a scene or sub-scene."""

    segment_id: str
    text: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    scene_id: Optional[str] = None
    subscene_id: Optional[str] = None
    speaker: Optional[str] = None
    words: List[TranscriptWord] = Field(default_factory=list)


class TranscriptDocument(BaseModel):
    """Persisted single-pass transcription reusable by ``TranslationAgent``."""

    schema_version: str = "2.0"
    run_id: str
    language: str = "english"
    source_audio_path: Optional[str] = None
    model_id: str = "gemini-transcribe-1"
    duration_seconds: float = Field(default=0.0, ge=0.0)
    full_text: str = ""
    words: List[TranscriptWord] = Field(default_factory=list)
    segments: List[TranscriptSegment] = Field(default_factory=list)
    custom_vocabulary: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)


# ---------------------------------------------------------------------------
# Cost Report Schema (cost_report.json)
# ---------------------------------------------------------------------------


class CostEvent(BaseModel):
    """Single itemized billable (or zero-cost tracked) usage event."""

    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: str = Field(default_factory=utc_now_iso)
    modality: CostModality
    model_id: str
    agent_name: str = "unknown"
    scene_id: Optional[str] = None
    subscene_id: Optional[str] = None
    batch_mode: bool = False
    prompt_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    thoughts_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    tool_use_prompt_tokens: int = Field(default=0, ge=0)
    grounding_queries: int = Field(default=0, ge=0)
    images: int = Field(default=0, ge=0)
    image_resolution: Optional[str] = None
    tts_seconds: float = Field(default=0.0, ge=0.0)
    transcribe_seconds: float = Field(default=0.0, ge=0.0)
    video_seconds: float = Field(default=0.0, ge=0.0)
    video_resolution: Optional[str] = None
    bgm_tracks: int = Field(default=0, ge=0)
    sam3_gpu_seconds: float = Field(default=0.0, ge=0.0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    breakdown_usd: Dict[str, float] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class CostTotals(BaseModel):
    """Aggregate usage counters across all events in a run."""

    prompt_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    cached_tokens: int = 0
    tool_use_prompt_tokens: int = 0
    total_tokens: int = 0
    grounding_queries: int = 0
    images_generated: int = 0
    tts_seconds: float = 0.0
    transcribe_seconds: float = 0.0
    video_seconds: float = 0.0
    bgm_tracks: int = 0
    sam3_gpu_seconds: float = 0.0
    free_search_queries: int = 0


class EntityCostSummary(BaseModel):
    """Aggregated cost summary for an entity (scene, sub-scene, agent, model, or modality)."""

    cost_usd: float = 0.0
    event_count: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    cached_tokens: int = 0
    tool_use_prompt_tokens: int = 0
    grounding_queries: int = 0
    images: int = 0
    tts_seconds: float = 0.0
    transcribe_seconds: float = 0.0
    video_seconds: float = 0.0
    bgm_tracks: int = 0
    sam3_gpu_seconds: float = 0.0


class BudgetStatus(BaseModel):
    """Snapshot of configured budget guardrails against actual spend."""

    warn_at_usd: float = 3.00
    max_run_usd: Optional[float] = 8.00
    enforce_hard_cap: bool = False
    warning_triggered: bool = False
    hard_cap_exceeded: bool = False


class CostReport(BaseModel):
    """Itemized per-run cost report persisted as ``cost_report.json``."""

    schema_version: str = "2.0"
    run_id: str
    generated_at: str = Field(default_factory=utc_now_iso)
    currency: str = "USD"
    pricing_source: str = "snapshot"
    pricing_as_of: str = ""
    total_cost_usd: float = 0.0
    video_duration_seconds: Optional[float] = None
    usd_per_minute: Optional[float] = None
    totals: CostTotals = Field(default_factory=CostTotals)
    by_modality: Dict[str, EntityCostSummary] = Field(default_factory=dict)
    by_agent: Dict[str, EntityCostSummary] = Field(default_factory=dict)
    by_scene: Dict[str, EntityCostSummary] = Field(default_factory=dict)
    by_subscene: Dict[str, EntityCostSummary] = Field(default_factory=dict)
    by_model: Dict[str, EntityCostSummary] = Field(default_factory=dict)
    budget_status: BudgetStatus = Field(default_factory=BudgetStatus)
    pricing_metadata: Dict[str, Any] = Field(default_factory=dict)
    events: List[CostEvent] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Run Manifest Schema (manifest.json)
# ---------------------------------------------------------------------------


class SubSceneManifestEntry(BaseModel):
    """Per-sub-scene production metadata."""

    subscene_id: str
    panel_index: int = Field(ge=1)
    narration_beat: str = ""
    visual_description: str = ""
    panel_image_path: Optional[str] = None
    video_clip_path: Optional[str] = None
    video_motion_used: bool = False
    duration_seconds: float = 0.0
    text_overlay_applied: bool = False


class SceneManifestEntry(BaseModel):
    """Per-scene production metadata."""

    scene_id: str
    scene_number: int = Field(ge=1)
    status: str = "pending"
    narration: str = ""
    audio_path: Optional[str] = None
    grid_image_path: Optional[str] = None
    scene_video_path: Optional[str] = None
    reference_image_paths: List[str] = Field(default_factory=list)
    duration_seconds: float = 0.0
    subscenes: List[SubSceneManifestEntry] = Field(default_factory=list)


class TranslationArtifact(BaseModel):
    """Persisted output paths for a translated video variant."""

    language: str
    subtitles_srt_path: Optional[str] = None
    audio_path: Optional[str] = None
    subtitled_video_path: Optional[str] = None
    cost_report_path: Optional[str] = None
    created_at: str = Field(default_factory=utc_now_iso)


class RunArtifacts(BaseModel):
    """Canonical preserved artifacts stored in the run root directory."""

    manifest_path: Optional[str] = None
    transcript_path: Optional[str] = None
    cost_report_path: Optional[str] = None
    svg_overlays_path: Optional[str] = None
    master_clean_video_path: Optional[str] = None
    master_subtitled_videos: Dict[str, str] = Field(default_factory=dict)
    subtitles_srt: Dict[str, str] = Field(default_factory=dict)
    translations: Dict[str, TranslationArtifact] = Field(default_factory=dict)


class RunManifest(BaseModel):
    """Master run descriptor persisted as ``manifest.json``."""

    schema_version: str = "2.0"
    run_id: str
    title: str = ""
    status: RunStatus = "created"
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    source_language: str = "english"
    target_language: str = "english"
    audio_locked: bool = False
    script_editable: bool = True
    input_modalities: List[str] = Field(default_factory=list)
    input_files: List[str] = Field(default_factory=list)
    models_used: Dict[str, str] = Field(default_factory=dict)
    config_snapshot: Dict[str, Any] = Field(default_factory=dict)
    total_scenes: int = 0
    total_subscenes: int = 0
    duration_seconds: float = 0.0
    scenes: List[SceneManifestEntry] = Field(default_factory=list)
    artifacts: RunArtifacts = Field(default_factory=RunArtifacts)
    work_dir_cleaned: bool = False
    error_message: Optional[str] = None


class CleanupResult(BaseModel):
    """Outcome of a safe ``work/`` stage directory cleanup operation."""

    cleaned: bool
    target_path: str
    removed_files: int = 0
    freed_bytes: int = 0
    skipped_reason: Optional[str] = None


# ---------------------------------------------------------------------------
# Atomic Persistence Helpers
# ---------------------------------------------------------------------------


def atomic_write_text(path: Union[str, Path], content: str, encoding: str = "utf-8") -> Path:
    """Atomically write text to ``path`` using a same-directory temp file + ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with tmp_path.open("w", encoding=encoding, newline="\n") as fp:
            fp.write(content)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return target


def atomic_write_json(path: Union[str, Path], payload: Any, indent: int = 2) -> Path:
    """Atomically write JSON-serializable data or a Pydantic model to ``path``."""
    if isinstance(payload, BaseModel):
        serialized = payload.model_dump_json(indent=indent)
    else:
        serialized = json.dumps(payload, indent=indent, ensure_ascii=False, sort_keys=False)
    return atomic_write_text(path, serialized + "\n")


def save_manifest(manifest: RunManifest, path: Union[str, Path]) -> Path:
    """Atomically save ``RunManifest`` updating ``updated_at``."""
    updated = manifest.model_copy(update={"updated_at": utc_now_iso()})
    return atomic_write_json(path, updated)


def load_manifest(path: Union[str, Path]) -> RunManifest:
    """Load and validate ``RunManifest`` from ``path``."""
    raw = Path(path).read_text(encoding="utf-8")
    return RunManifest.model_validate_json(raw)


def save_transcript(transcript: TranscriptDocument, path: Union[str, Path]) -> Path:
    """Atomically save ``TranscriptDocument`` to ``path``."""
    return atomic_write_json(path, transcript)


def load_transcript(path: Union[str, Path]) -> TranscriptDocument:
    """Load and validate ``TranscriptDocument`` from ``path``."""
    raw = Path(path).read_text(encoding="utf-8")
    return TranscriptDocument.model_validate_json(raw)


def save_cost_report(report: CostReport, path: Union[str, Path]) -> Path:
    """Atomically save ``CostReport`` to ``path``."""
    return atomic_write_json(path, report)


def load_cost_report(path: Union[str, Path]) -> CostReport:
    """Load and validate ``CostReport`` from ``path``."""
    raw = Path(path).read_text(encoding="utf-8")
    return CostReport.model_validate_json(raw)


# ---------------------------------------------------------------------------
# Safe Stage Cleanup Helper
# ---------------------------------------------------------------------------


def _is_strictly_inside(child: Path, parent: Path) -> bool:
    try:
        rel = child.relative_to(parent)
    except ValueError:
        return False
    return str(rel) not in ("", ".")


def cleanup_work_dir(
    run_dir: Union[str, Path],
    work_subdir: str = "work",
    require_verified_outputs: bool = True,
    required_files: Sequence[str] = (
        "master_clean.mp4",
        "manifest.json",
        "transcript.json",
        "cost_report.json",
    ),
    dry_run: bool = False,
) -> CleanupResult:
    """Safely remove intermediate ``work/`` files after verified final assembly.

    Safety invariants:
    - Refuses empty, absolute, or escaping ``work_subdir`` paths (raises ``ValueError``).
    - Never deletes the run root directory or any preserved root artifacts.
    - When ``require_verified_outputs=True``, verifies all ``required_files`` exist
      and are non-empty before removing intermediate files.
    """
    if not work_subdir or Path(work_subdir).is_absolute():
        raise ValueError(f"Unsafe work_subdir '{work_subdir}': must be a non-empty relative path.")

    resolved_run_dir = Path(run_dir).resolve()
    if not resolved_run_dir.is_dir():
        return CleanupResult(
            cleaned=False,
            target_path=str(resolved_run_dir / work_subdir),
            skipped_reason="run_dir_missing",
        )

    candidate = resolved_run_dir / work_subdir
    resolved_target = candidate.resolve()
    if not _is_strictly_inside(resolved_target, resolved_run_dir):
        raise ValueError(
            f"Refusing to clean '{resolved_target}': escapes run directory '{resolved_run_dir}'."
        )

    if not resolved_target.exists():
        return CleanupResult(
            cleaned=False,
            target_path=str(resolved_target),
            skipped_reason="work_dir_absent",
        )

    if not resolved_target.is_dir() or candidate.is_symlink():
        raise ValueError(f"Refusing to clean non-directory or symlink target '{candidate}'.")

    if require_verified_outputs:
        missing: List[str] = []
        for rel_file in required_files:
            artifact = resolved_run_dir / rel_file
            if not artifact.is_file() or artifact.stat().st_size <= 0:
                missing.append(rel_file)
        if missing:
            return CleanupResult(
                cleaned=False,
                target_path=str(resolved_target),
                skipped_reason=f"unverified_outputs:{','.join(missing)}",
            )

    removed_files = 0
    freed_bytes = 0
    for item in resolved_target.rglob("*"):
        if item.is_file() or item.is_symlink():
            removed_files += 1
            try:
                freed_bytes += item.stat().st_size
            except OSError:
                pass

    if dry_run:
        return CleanupResult(
            cleaned=False,
            target_path=str(resolved_target),
            removed_files=removed_files,
            freed_bytes=freed_bytes,
            skipped_reason="dry_run",
        )

    shutil.rmtree(resolved_target)
    return CleanupResult(
        cleaned=True,
        target_path=str(resolved_target),
        removed_files=removed_files,
        freed_bytes=freed_bytes,
    )
