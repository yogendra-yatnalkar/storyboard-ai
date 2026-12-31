"""TranslationAgent for Storyboard AI v2.

Runs on ``gemini-4-helium`` with ``thinking_level="medium"``.
Responsibilities:
1. Reuses existing ``transcript.json`` with **ZERO** ``gemini-transcribe-1`` calls!
   Falls back to ``transcribe_audio`` ONLY for external videos that lack a saved
   ``transcript.json``.
2. Performs timing-aware segment translation via ``gemini-4-helium`` (``medium``)
   respecting original segment durations and script/Unicode conventions (e.g.
   Devanagari for Marathi/Hindi).
3. Synthesizes target-language narration via ``synthesize_tts_audio`` propagating
   dynamic target language.
4. Time-aligns each translated audio segment with clamped ``atempo`` ``[0.92, 1.12]``
   via ``align_translated_audio_segment`` and concatenates into one track.
5. Muxes translated narration onto ``master_clean.mp4`` (never double-burning
   subtitles!) and burns crisp UTF-8 Indic/global subtitles via ``burn_subtitles``.
6. Re-renders translated vector SVG overlays at $0 image-gen cost via
   ``rerender_overlays_for_translation`` whenever overlay metadata exists.
7. Atomically updates ``manifest.json`` and ``cost_report.json``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from google.adk import Agent, Context
from pydantic import BaseModel, Field

from core.config import StoryboardConfig, get_default_config, normalize_language_name
from core.cost_engine import attribution_scope, get_current_ledger
from core.ingestion import extract_video_audio_track
from core.manifest import (
    CostEvent,
    CostReport,
    CostTotals,
    EntityCostSummary,
    TranscriptDocument,
    TranscriptSegment,
    TranslationArtifact,
    load_cost_report,
    load_manifest,
    load_transcript,
    save_cost_report,
    save_manifest,
)
from core.model_registry import get_model_registry
from core.run_context import (
    create_run_context,
    get_current_config,
    get_current_run_context,
    run_context_scope,
)
from tools import utils
from tools.adk_tools import (
    burn_subtitles as burn_subtitles_adk_tool,
    save_manifest_checkpoint,
    synthesize_tts_audio,
    transcribe_audio_track,
)
from tools.media_tools import (
    align_translated_audio_segment,
    burn_subtitles as _burn_subtitles_impl,
    concat_audio_segments,
    mux_audio_onto_video,
)
from tools.text_overlay_tool import (
    composite_timed_svg_overlays,
    load_overlay_metadata,
    load_svg_overlays_manifest,
    render_svg_callout_to_png,
    rerender_overlays_for_translation,
    save_svg_overlays_manifest,
)
from tools.transcribe_tool import transcribe_audio, write_srt_from_transcript
from tools.tts_tool import synthesize_tts_audio as _synth_tts_impl

logger = logging.getLogger(__name__)


class TranslationResult(BaseModel):
    """Structured result returned by ``TranslationAgent`` and ``translate_video``."""

    status: str = "COMPLETED"
    source_video: str
    target_language: str
    reused_transcript: bool = True
    transcribe_calls_made: int = 0
    translated_segments_count: int = 0
    output_video_path: Optional[str] = None
    subtitles_path: Optional[str] = None
    translated_audio_path: Optional[str] = None
    rerendered_overlays: List[str] = Field(default_factory=list)
    translated_svg_overlays_count: int = 0
    word_pop_applied: bool = False
    manifest_path: Optional[str] = None
    cost_report_path: Optional[str] = None
    cost_report: Optional[Dict[str, Any]] = None
    duration_seconds: float = 0.0
    notes: str = ""
    error: Optional[str] = None


def _resolve_cfg(config: Optional[StoryboardConfig] = None) -> StoryboardConfig:
    if config is not None:
        return config
    try:
        return get_current_config()
    except Exception:  # pylint: disable=broad-exception-caught
        return get_default_config()


def _extract_json_array_or_obj(raw_text: str) -> Any:
    text = (raw_text or "").strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    return json.loads(text)


def translate_segments_timing_aware(
    segments: Sequence[TranscriptSegment],
    target_language: str,
    *,
    source_language: str = "english",
    config: Optional[StoryboardConfig] = None,
    client: Any = None,
) -> List[TranscriptSegment]:
    """Translate transcript segments with strict duration/pacing awareness via ``gemini-4-helium``."""
    if not segments:
        return []

    cfg = _resolve_cfg(config)
    eff_lang = normalize_language_name(target_language)
    eff_client = client if client is not None else utils.get_genai_client()
    model_id = cfg.models.translator
    registry = get_model_registry()

    seg_payload = [
        {
            "segment_id": seg.segment_id,
            "start_sec": round(float(seg.start_sec), 3),
            "end_sec": round(float(seg.end_sec), 3),
            "target_duration_sec": round(max(0.5, float(seg.end_sec) - float(seg.start_sec)), 2),
            "text": seg.text,
        }
        for seg in segments
    ]

    translated_map: Dict[str, str] = {}
    if eff_client is not None:
        with attribution_scope(agent_name="TranslationAgent"):
            prompt = (
                f"You are TranslationAgent translating narration segments from {source_language} "
                f"into natural, fluent {eff_lang} (use native Unicode script, e.g. Devanagari for "
                "Marathi/Hindi).\n"
                "CRITICAL TIMING CONSTRAINT: Each translated segment will be spoken via TTS and "
                "time-aligned within [0.92x, 1.12x] of `target_duration_sec`. Keep syllable length "
                "closely matched to `target_duration_sec` while preserving exact meaning, tone, "
                "proper nouns, and dates.\n\n"
                f"INPUT SEGMENTS JSON:\n{json.dumps(seg_payload, ensure_ascii=False, indent=2)}\n\n"
                "Return STRICTLY valid JSON: "
                '{"segments": [{"segment_id": "...", "translated_text": "..."}]}'
            )
            gen_cfg = registry.build_generate_content_config(
                model_id=model_id,
                thinking_level=cfg.models.translator_thinking_level,
                response_mime_type="application/json",
                temperature=0.2,
            )
            try:
                resp = eff_client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=gen_cfg,
                )
                ledger = get_current_ledger()
                if ledger is not None:
                    ledger.record_llm_usage(
                        model_id=model_id,
                        usage_metadata=getattr(resp, "usage_metadata", None),
                        agent_name="TranslationAgent",
                        metadata={
                            "action": "translate_segments",
                            "target_language": eff_lang,
                            "segment_count": len(segments),
                        },
                    )
                parsed = _extract_json_array_or_obj(getattr(resp, "text", "") or "")
                items = parsed.get("segments", []) if isinstance(parsed, dict) else parsed
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict) and item.get("segment_id"):
                            t_text = str(item.get("translated_text") or item.get("text") or "").strip()
                            if t_text:
                                translated_map[str(item["segment_id"])] = t_text
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.warning("Timing-aware translation LLM call failed: %s", exc)

    translated_segments: List[TranscriptSegment] = []
    for seg in segments:
        t_text = translated_map.get(seg.segment_id) or seg.text
        translated_segments.append(
            TranscriptSegment(
                segment_id=seg.segment_id,
                text=t_text,
                start_sec=seg.start_sec,
                end_sec=seg.end_sec,
                scene_id=seg.scene_id,
                subscene_id=seg.subscene_id,
                speaker=seg.speaker,
                words=[],
            )
        )
    return translated_segments


def _translate_overlay_texts(
    callout_texts: Dict[str, str],
    target_language: str,
    *,
    config: StoryboardConfig,
    client: Any,
) -> Dict[str, str]:
    if not callout_texts:
        return {}
    eff_lang = normalize_language_name(target_language)
    eff_client = client if client is not None else utils.get_genai_client()
    if eff_client is None:
        return dict(callout_texts)

    registry = get_model_registry()
    model_id = config.models.translator
    with attribution_scope(agent_name="TranslationAgent"):
        prompt = (
            f"Translate these short storyboard banner/callout labels cleanly into {eff_lang} "
            "(concise native script, matching banner length). Return STRICTLY valid JSON mapping "
            f"the exact same keys to translated strings:\n{json.dumps(callout_texts, ensure_ascii=False)}"
        )
        gen_cfg = registry.build_generate_content_config(
            model_id=model_id,
            thinking_level=config.models.translator_thinking_level,
            response_mime_type="application/json",
            temperature=0.1,
        )
        try:
            resp = eff_client.models.generate_content(
                model=model_id,
                contents=prompt,
                config=gen_cfg,
            )
            ledger = get_current_ledger()
            if ledger is not None:
                ledger.record_llm_usage(
                    model_id=model_id,
                    usage_metadata=getattr(resp, "usage_metadata", None),
                    agent_name="TranslationAgent",
                    metadata={"action": "translate_overlays", "target_language": eff_lang},
                )
            parsed = _extract_json_array_or_obj(getattr(resp, "text", "") or "")
            if isinstance(parsed, dict):
                return {k: str(parsed.get(k) or v) for k, v in callout_texts.items()}
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning("Overlay text translation failed: %s", exc)
    return dict(callout_texts)


def _is_overlay_metadata_file(path: Path) -> bool:
    """Return True if ``path`` looks like a valid ``PanelOverlayMetadata`` JSON file."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return (
            isinstance(raw, dict)
            and bool(raw.get("source_panel_path"))
            and isinstance(raw.get("callouts"), list)
        )
    except (OSError, ValueError, TypeError):
        return False


def _discover_overlay_metadata_paths(
    run_dir: Path,
    explicit_paths: Optional[Sequence[str]] = None,
) -> List[Path]:
    found: List[Path] = []
    seen: set[str] = set()

    def _add_if_overlay(candidate: Path) -> None:
        if not candidate.is_file():
            return
        key = str(candidate.resolve())
        if key in seen:
            return
        if _is_overlay_metadata_file(candidate):
            seen.add(key)
            found.append(candidate)

    for raw_path in explicit_paths or []:
        _add_if_overlay(Path(raw_path))

    # Includes real tools/text_overlay_tool.py naming (`*_svg_<token>.meta.json`) & legacy patterns
    patterns = ("*.meta.json", "*overlay*meta*.json", "overlay_*.json")
    for directory in (run_dir, run_dir / "work"):
        if not directory.is_dir():
            continue
        for pattern in patterns:
            for candidate in sorted(directory.glob(pattern)):
                _add_if_overlay(candidate)
    return found


def _accumulate_cost_summary(
    target: Dict[str, EntityCostSummary],
    key: str,
    event: CostEvent,
) -> None:
    summary = target.get(key)
    if summary is None:
        summary = EntityCostSummary()
        target[key] = summary
    summary.cost_usd = round(summary.cost_usd + event.cost_usd, 8)
    summary.event_count += 1
    summary.prompt_tokens += event.prompt_tokens
    summary.output_tokens += event.output_tokens
    summary.thoughts_tokens += event.thoughts_tokens
    summary.cached_tokens += event.cached_tokens
    summary.tool_use_prompt_tokens += event.tool_use_prompt_tokens
    summary.grounding_queries += event.grounding_queries
    summary.images += event.images
    summary.tts_seconds = round(summary.tts_seconds + event.tts_seconds, 4)
    summary.transcribe_seconds = round(summary.transcribe_seconds + event.transcribe_seconds, 4)
    summary.video_seconds = round(summary.video_seconds + event.video_seconds, 4)
    summary.bgm_tracks += event.bgm_tracks
    summary.sam3_gpu_seconds = round(summary.sam3_gpu_seconds + event.sam3_gpu_seconds, 4)


def _merge_cost_reports(
    existing: CostReport,
    addition: CostReport,
    fallback_duration_sec: Optional[float] = None,
) -> CostReport:
    """Merge new translation ``CostEvent``s into an existing ``CostReport`` without losing history."""
    merged_events: List[CostEvent] = list(existing.events)
    seen_ids = {event.event_id for event in merged_events}
    for event in addition.events:
        if event.event_id not in seen_ids:
            seen_ids.add(event.event_id)
            merged_events.append(event)

    totals = CostTotals()
    by_modality: Dict[str, EntityCostSummary] = {}
    by_agent: Dict[str, EntityCostSummary] = {}
    by_scene: Dict[str, EntityCostSummary] = {}
    by_subscene: Dict[str, EntityCostSummary] = {}
    by_model: Dict[str, EntityCostSummary] = {}
    total_cost = 0.0

    for event in merged_events:
        total_cost += event.cost_usd
        totals.prompt_tokens += event.prompt_tokens
        totals.output_tokens += event.output_tokens
        totals.thoughts_tokens += event.thoughts_tokens
        totals.cached_tokens += event.cached_tokens
        totals.tool_use_prompt_tokens += event.tool_use_prompt_tokens
        totals.grounding_queries += event.grounding_queries
        totals.images_generated += event.images
        totals.tts_seconds = round(totals.tts_seconds + event.tts_seconds, 4)
        totals.transcribe_seconds = round(totals.transcribe_seconds + event.transcribe_seconds, 4)
        totals.video_seconds = round(totals.video_seconds + event.video_seconds, 4)
        totals.bgm_tracks += event.bgm_tracks
        totals.sam3_gpu_seconds = round(totals.sam3_gpu_seconds + event.sam3_gpu_seconds, 4)
        if event.modality == "search_free":
            totals.free_search_queries += int(event.metadata.get("free_search_queries", 1))

        _accumulate_cost_summary(by_modality, event.modality, event)
        _accumulate_cost_summary(by_agent, event.agent_name or "unknown", event)
        _accumulate_cost_summary(by_model, event.model_id, event)
        if event.scene_id:
            _accumulate_cost_summary(by_scene, event.scene_id, event)
        if event.subscene_id:
            _accumulate_cost_summary(by_subscene, event.subscene_id, event)

    totals.total_tokens = (
        totals.prompt_tokens
        + totals.output_tokens
        + totals.thoughts_tokens
        + totals.tool_use_prompt_tokens
    )
    eff_dur = (
        existing.video_duration_seconds
        or addition.video_duration_seconds
        or fallback_duration_sec
    )
    usd_per_min = round(total_cost / (eff_dur / 60.0), 6) if (eff_dur and eff_dur > 0) else None

    return CostReport(
        run_id=existing.run_id or addition.run_id,
        pricing_source=addition.pricing_source or existing.pricing_source,
        pricing_as_of=addition.pricing_as_of or existing.pricing_as_of,
        total_cost_usd=round(total_cost, 6),
        video_duration_seconds=eff_dur,
        usd_per_minute=usd_per_min,
        totals=totals,
        by_modality=by_modality,
        by_agent=by_agent,
        by_scene=by_scene,
        by_subscene=by_subscene,
        by_model=by_model,
        budget_status=addition.budget_status,
        events=merged_events,
    )


def translate_video(
    *,
    target_language: str,
    source_video: Optional[str] = None,
    video_path: Optional[str] = None,
    run_dir: Optional[str] = None,
    source_folder: Optional[str] = None,
    output_dir: Optional[str] = None,
    transcript_path: Optional[str] = None,
    voice_name: Optional[str] = None,
    burn_subtitles_flag: bool = True,
    burn_subtitles: Optional[bool] = None,
    word_pop: Optional[bool] = None,
    translated_overlays: Optional[Sequence[Dict[str, Any]]] = None,
    overlay_metadata_paths: Optional[Sequence[str]] = None,
    config: Optional[StoryboardConfig] = None,
    client: Any = None,
) -> Dict[str, Any]:
    """Translate a storyboard run or external video into ``target_language``.

    Matches ``web/runner_service.py``'s ``_invoke_translation_agent`` signature
    while enforcing zero re-transcription whenever ``transcript.json`` exists.
    """
    eff_burn = burn_subtitles_flag if burn_subtitles is None else bool(burn_subtitles)
    eff_lang = normalize_language_name(target_language)
    cfg = _resolve_cfg(config)

    # Resolve run directory and clean source video (preferring master_clean.mp4)
    base_dir_str = run_dir or source_folder or output_dir
    resolved_video = source_video or video_path
    if base_dir_str and not resolved_video:
        clean_cand = Path(base_dir_str) / "master_clean.mp4"
        if clean_cand.is_file():
            resolved_video = str(clean_cand)
        else:
            mp4s = sorted(Path(base_dir_str).glob("*.mp4"))
            if mp4s:
                resolved_video = str(mp4s[0])

    if not resolved_video or not os.path.isfile(resolved_video):
        return TranslationResult(
            status="FAILED",
            source_video=str(resolved_video or ""),
            target_language=eff_lang,
            reused_transcript=False,
            error=f"Source video not found: '{resolved_video}'",
        ).model_dump(mode="json")

    eff_run_dir = Path(base_dir_str) if base_dir_str else Path(resolved_video).parent
    eff_run_dir.mkdir(parents=True, exist_ok=True)
    clean_master = eff_run_dir / "master_clean.mp4"
    video_for_mux = str(clean_master) if clean_master.is_file() else str(resolved_video)

    # Ensure an isolated RunContext exists if caller did not enter one
    active_ctx = get_current_run_context()
    owned_ctx = None
    if active_ctx is None:
        owned_ctx = create_run_context(
            run_id=f"tr_{eff_run_dir.name}",
            output_dir=eff_run_dir,
            config=cfg,
            explicit_target_language=eff_lang,
        )
        owned_ctx.ensure_dirs()

    def _run_pipeline() -> TranslationResult:
        with attribution_scope(agent_name="TranslationAgent"):
            work_dir = Path(utils.get_work_dir())
            work_dir.mkdir(parents=True, exist_ok=True)

            # Step 1: Reuse transcript.json (ZERO transcribe calls) OR transcribe external video once
            cand_transcript = (
                Path(transcript_path)
                if transcript_path
                else (eff_run_dir / "transcript.json")
            )
            reused_transcript = False
            transcribe_calls = 0
            temp_files_to_clean: List[Path] = []

            if cand_transcript.is_file():
                transcript_doc = load_transcript(cand_transcript)
                reused_transcript = True
                transcribe_calls = 0
            else:
                extracted_audio = extract_video_audio_track(video_for_mux, str(work_dir))
                if not extracted_audio:
                    return TranslationResult(
                        status="FAILED",
                        source_video=video_for_mux,
                        target_language=eff_lang,
                        reused_transcript=False,
                        error="Could not extract audio from external video for transcription.",
                    )
                temp_files_to_clean.append(Path(extracted_audio))
                transcript_doc = transcribe_audio(
                    audio_path=extracted_audio,
                    language=cfg.language.default_language,
                    output_dir=eff_run_dir,
                    transcript_path=eff_run_dir / "transcript.json",
                    save_files=True,
                    agent_name="TranslationAgent",
                    genai_client=client,
                )
                reused_transcript = False
                transcribe_calls = 1

            source_segments = list(transcript_doc.segments)
            if not source_segments and transcript_doc.full_text.strip():
                source_segments = [
                    TranscriptSegment(
                        segment_id="seg_001",
                        text=transcript_doc.full_text.strip(),
                        start_sec=0.0,
                        end_sec=max(1.0, transcript_doc.duration_seconds or utils.get_video_duration(video_for_mux)),
                    )
                ]

            # Step 2: Timing-aware translation via gemini-4-helium (medium)
            translated_segments = translate_segments_timing_aware(
                source_segments,
                target_language=eff_lang,
                source_language=transcript_doc.language,
                config=cfg,
                client=client,
            )

            # Step 3: Synthesize target TTS + clamped [0.92, 1.12] time alignment per segment
            aligned_audio_paths: List[str] = []
            for idx, seg in enumerate(translated_segments, start=1):
                slot_dur = max(0.5, float(seg.end_sec) - float(seg.start_sec))
                tts_res = _synth_tts_impl(
                    text=seg.text,
                    voice=voice_name,
                    language=eff_lang,
                    output_dir=work_dir,
                    prefix=f"tr_{eff_lang}_seg_{idx:03d}",
                    agent_name="TranslationAgent",
                    genai_client=client,
                )
                raw_seg_audio = (tts_res or {}).get("audio_path")
                if not raw_seg_audio or not os.path.isfile(raw_seg_audio):
                    continue
                temp_files_to_clean.append(Path(raw_seg_audio))
                aligned = align_translated_audio_segment(
                    audio_path=raw_seg_audio,
                    target_duration_sec=slot_dur,
                    output_path=work_dir / f"tr_{eff_lang}_aligned_{idx:03d}.wav",
                    min_tempo=0.92,
                    max_tempo=1.12,
                )
                if aligned and os.path.isfile(aligned):
                    aligned_audio_paths.append(aligned)
                    temp_files_to_clean.append(Path(aligned))

            translated_audio_path = str(eff_run_dir / f"translated_audio_{eff_lang}.wav")
            if aligned_audio_paths:
                concat_audio = concat_audio_segments(
                    aligned_audio_paths,
                    output_path=translated_audio_path,
                )
                translated_audio_path = concat_audio or translated_audio_path
            else:
                return TranslationResult(
                    status="FAILED",
                    source_video=video_for_mux,
                    target_language=eff_lang,
                    reused_transcript=reused_transcript,
                    transcribe_calls_made=transcribe_calls,
                    error="No translated TTS segments were synthesized.",
                )

            # Step 4: Mux translated audio onto callout-free master_clean.mp4, swap target SVGs,
            # optionally align word-pop timestamps on translated audio, and burn UTF-8 subtitles!
            muxed_path = str(work_dir / f"muxed_{eff_lang}.mp4")
            mux_out = mux_audio_onto_video(
                clean_video_path=video_for_mux,
                audio_path=translated_audio_path,
                output_path=muxed_path,
            )
            if not mux_out or not os.path.isfile(mux_out):
                return TranslationResult(
                    status="FAILED",
                    source_video=video_for_mux,
                    target_language=eff_lang,
                    reused_transcript=reused_transcript,
                    transcribe_calls_made=transcribe_calls,
                    error="Failed to mux translated audio onto clean video.",
                )

            manifest_path_obj = eff_run_dir / "manifest.json"
            existing_manifest = None
            accent_hex = "#E68A00"
            svg_overlays_manifest_path = eff_run_dir / "svg_overlays.json"
            if manifest_path_obj.is_file():
                try:
                    existing_manifest = load_manifest(manifest_path_obj)
                    color_bible_snap = existing_manifest.config_snapshot.get("color_bible")
                    if isinstance(color_bible_snap, dict) and color_bible_snap.get("primary_hex"):
                        accent_hex = str(color_bible_snap["primary_hex"])
                    if existing_manifest.artifacts.svg_overlays_path:
                        cand_svg = Path(existing_manifest.artifacts.svg_overlays_path)
                        if cand_svg.is_file():
                            svg_overlays_manifest_path = cand_svg
                except Exception:  # pylint: disable=broad-exception-caught
                    existing_manifest = None

            # Step 4a: Swap & composite translated timed vector SVG overlays onto callout-free mux_out
            rerendered_overlays: List[str] = []
            translated_svg_count = 0
            video_for_burn = mux_out
            base_timed_overlays = (
                load_svg_overlays_manifest(svg_overlays_manifest_path)
                if svg_overlays_manifest_path.is_file()
                else []
            )
            if translated_overlays is not None or base_timed_overlays:
                target_ov_dir = eff_run_dir / "overlays" / eff_lang
                target_ov_dir.mkdir(parents=True, exist_ok=True)
                resolved_tr_overlays: List[Dict[str, Any]] = []

                if translated_overlays is not None:
                    base_by_id = {
                        str(item.get("overlay_id") or ""): item for item in base_timed_overlays
                    }
                    for idx_ov, item in enumerate(translated_overlays, start=1):
                        merged_ov = dict(base_by_id.get(str(item.get("overlay_id") or ""), {}))
                        merged_ov.update(dict(item))
                        ov_id = str(merged_ov.get("overlay_id") or f"ov_{idx_ov}")
                        merged_ov["overlay_id"] = ov_id
                        merged_ov["language"] = eff_lang
                        merged_ov["svg_path"] = str(target_ov_dir / f"{ov_id}.svg")
                        merged_ov["png_path"] = str(target_ov_dir / f"{ov_id}.png")
                        resolved_tr_overlays.append(merged_ov)
                else:
                    texts_to_translate: Dict[str, str] = {}
                    for idx_ov, item in enumerate(base_timed_overlays, start=1):
                        ov_id = str(item.get("overlay_id") or f"ov_{idx_ov}")
                        if item.get("title"):
                            texts_to_translate[f"{ov_id}__title"] = str(item["title"])
                        if item.get("subtitle"):
                            texts_to_translate[f"{ov_id}__subtitle"] = str(item["subtitle"])
                    translated_map = _translate_overlay_texts(
                        texts_to_translate,
                        eff_lang,
                        config=cfg,
                        client=client,
                    )
                    for idx_ov, item in enumerate(base_timed_overlays, start=1):
                        ov_id = str(item.get("overlay_id") or f"ov_{idx_ov}")
                        tr_item = dict(item)
                        tr_item["overlay_id"] = ov_id
                        tr_item["language"] = eff_lang
                        if f"{ov_id}__title" in translated_map:
                            tr_item["title"] = translated_map[f"{ov_id}__title"]
                        if f"{ov_id}__subtitle" in translated_map:
                            tr_item["subtitle"] = translated_map[f"{ov_id}__subtitle"]
                        tr_item["svg_path"] = str(target_ov_dir / f"{ov_id}.svg")
                        tr_item["png_path"] = str(target_ov_dir / f"{ov_id}.png")
                        resolved_tr_overlays.append(tr_item)

                rendered_timed_overlays: List[Dict[str, Any]] = []
                for ov_entry in resolved_tr_overlays:
                    if not str(ov_entry.get("title") or "").strip():
                        continue
                    try:
                        png_out = render_svg_callout_to_png(
                            svg_path=ov_entry.get("svg_path"),
                            output_png_path=ov_entry.get("png_path"),
                            title=str(ov_entry.get("title") or ""),
                            subtitle=ov_entry.get("subtitle"),
                            accent_hex=str(ov_entry.get("accent_hex") or accent_hex),
                            position=str(ov_entry.get("position") or "top_left"),
                            style=str(ov_entry.get("style") or "card"),
                            language=eff_lang,
                            width=cfg.execution.output_width,
                            height=cfg.execution.output_height,
                        )
                        ov_entry["png_path"] = png_out
                        rendered_timed_overlays.append(ov_entry)
                        rerendered_overlays.append(png_out)
                    except Exception as exc:  # pylint: disable=broad-exception-caught
                        logger.warning(
                            "Skipping translated SVG render for %s: %s",
                            ov_entry.get("overlay_id"),
                            exc,
                        )

                if rendered_timed_overlays:
                    save_svg_overlays_manifest(
                        rendered_timed_overlays,
                        target_ov_dir / f"svg_overlays_{eff_lang}.json",
                    )
                    comp_tr = composite_timed_svg_overlays(
                        video_path=mux_out,
                        overlays=rendered_timed_overlays,
                        output_path=str(work_dir / f"muxed_svg_{eff_lang}.mp4"),
                    )
                    if comp_tr and os.path.isfile(comp_tr):
                        if comp_tr != mux_out:
                            temp_files_to_clean.append(Path(mux_out))
                            temp_files_to_clean.append(Path(comp_tr))
                        video_for_burn = comp_tr
                        translated_svg_count = len(rendered_timed_overlays)

            # Step 4b: Write SRT + optional target-audio word-pop alignment -> burn UTF-8 subtitles
            translated_doc = TranscriptDocument(
                run_id=transcript_doc.run_id,
                language=eff_lang,
                source_audio_path=translated_audio_path,
                model_id=transcript_doc.model_id,
                duration_seconds=transcript_doc.duration_seconds,
                full_text=" ".join(seg.text for seg in translated_segments),
                segments=translated_segments,
            )
            srt_path = str(eff_run_dir / f"subtitles_{eff_lang}.srt")
            write_srt_from_transcript(translated_doc, srt_path)

            eff_word_pop = (
                bool(getattr(cfg.subtitles, "translated_word_pop", True))
                if word_pop is None
                else bool(word_pop)
            )
            word_pop_doc: Optional[TranscriptDocument] = None
            word_pop_applied = False
            if eff_burn and eff_word_pop:
                try:
                    aligned_tx = transcribe_audio(
                        audio_path=translated_audio_path,
                        language=eff_lang,
                        output_dir=work_dir,
                        save_files=False,
                        agent_name="TranslationAgent",
                        genai_client=client,
                    )
                    if aligned_tx is not None and getattr(aligned_tx, "words", None):
                        word_pop_doc = aligned_tx
                        word_pop_applied = True
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    logger.warning(
                        "Translated word-pop transcription unavailable (%s); using proportional cues.",
                        exc,
                    )

            final_video_path = str(eff_run_dir / f"master_subtitled_{eff_lang}.mp4")
            if eff_burn:
                burned = _burn_subtitles_impl(
                    video_path=video_for_burn,
                    srt_path=srt_path,
                    output_path=final_video_path,
                    language=eff_lang,
                    transcript_doc=word_pop_doc,
                    accent_hex=accent_hex,
                    word_pop=word_pop_applied,
                    words_per_chunk=int(getattr(cfg.subtitles, "words_per_chunk", 4)),
                )
                final_video_path = burned or video_for_burn
                if final_video_path != video_for_burn:
                    temp_files_to_clean.append(Path(video_for_burn))
            else:
                if video_for_burn != final_video_path and os.path.isfile(video_for_burn):
                    shutil.copy2(video_for_burn, final_video_path)
                    temp_files_to_clean.append(Path(video_for_burn))
                else:
                    final_video_path = video_for_burn

            # Step 5: Legacy per-panel PanelOverlayMetadata re-render when metadata exists
            meta_files = _discover_overlay_metadata_paths(eff_run_dir, overlay_metadata_paths)
            for meta_path in meta_files:
                try:
                    meta_obj = load_overlay_metadata(meta_path)
                    source_texts = {c.callout_id: c.text for c in meta_obj.callouts}
                    translated_callouts = _translate_overlay_texts(
                        source_texts,
                        eff_lang,
                        config=cfg,
                        client=client,
                    )
                    ov_res = rerender_overlays_for_translation(
                        metadata_path=meta_path,
                        translated_texts=translated_callouts,
                        target_language=eff_lang,
                        output_dir=str(work_dir),
                    )
                    if ov_res.output_image_path:
                        rerendered_overlays.append(ov_res.output_image_path)
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    logger.warning("Skipping overlay re-render for %s: %s", meta_path, exc)

            # Step 6: Persist translation-scoped cost_report_{lang}.json & safely merge cost_report.json
            dur_sec = utils.get_video_duration(final_video_path) if os.path.isfile(final_video_path) else 0.0
            root_cost_path = eff_run_dir / "cost_report.json"
            tr_cost_path = eff_run_dir / f"cost_report_{eff_lang}.json"
            cost_report_dict: Optional[Dict[str, Any]] = None
            ledger = get_current_ledger()
            if ledger is not None:
                tr_report = ledger.save_report(tr_cost_path, video_duration_seconds=dur_sec or None)
                if root_cost_path.is_file():
                    try:
                        existing_report = load_cost_report(root_cost_path)
                        merged_report = _merge_cost_reports(
                            existing_report,
                            tr_report,
                            fallback_duration_sec=dur_sec or None,
                        )
                        save_cost_report(merged_report, root_cost_path)
                        cost_report_dict = merged_report.model_dump(mode="json")
                    except Exception as exc:  # pylint: disable=broad-exception-caught
                        logger.warning("Could not merge existing cost_report.json (%s); writing fresh.", exc)
                        save_cost_report(tr_report, root_cost_path)
                        cost_report_dict = tr_report.model_dump(mode="json")
                else:
                    save_cost_report(tr_report, root_cost_path)
                    cost_report_dict = tr_report.model_dump(mode="json")

            if manifest_path_obj.is_file():
                manifest = load_manifest(manifest_path_obj)
                manifest.artifacts.master_subtitled_videos[eff_lang] = final_video_path
                manifest.artifacts.subtitles_srt[eff_lang] = srt_path
                manifest.artifacts.translations[eff_lang] = TranslationArtifact(
                    language=eff_lang,
                    subtitles_srt_path=srt_path,
                    audio_path=translated_audio_path,
                    subtitled_video_path=final_video_path,
                    cost_report_path=str(tr_cost_path) if tr_cost_path.is_file() else None,
                )
                save_manifest(manifest, manifest_path_obj)

            # Step 7: Clean translation temp work files when cleanup_work_dir is enabled
            if cfg.execution.cleanup_work_dir and os.path.isfile(final_video_path):
                preserve_abs = {
                    os.path.abspath(p)
                    for p in (
                        [final_video_path, translated_audio_path, srt_path]
                        + rerendered_overlays
                    )
                    if p
                }
                for tmp_file in temp_files_to_clean:
                    if tmp_file.is_file() and os.path.abspath(str(tmp_file)) not in preserve_abs:
                        try:
                            tmp_file.unlink()
                        except OSError:
                            pass
                # Remove work/ directory if it became empty
                if work_dir.is_dir() and not any(work_dir.iterdir()):
                    try:
                        work_dir.rmdir()
                    except OSError:
                        pass

            return TranslationResult(
                status="COMPLETED",
                source_video=video_for_mux,
                target_language=eff_lang,
                reused_transcript=reused_transcript,
                transcribe_calls_made=transcribe_calls,
                translated_segments_count=len(translated_segments),
                output_video_path=final_video_path,
                subtitles_path=srt_path,
                translated_audio_path=translated_audio_path,
                rerendered_overlays=rerendered_overlays,
                translated_svg_overlays_count=translated_svg_count,
                word_pop_applied=word_pop_applied,
                manifest_path=str(manifest_path_obj) if manifest_path_obj.is_file() else None,
                cost_report_path=str(tr_cost_path) if tr_cost_path.is_file() else None,
                cost_report=cost_report_dict,
                duration_seconds=round(float(dur_sec), 3),
                notes=(
                    f"Translated to {eff_lang} ("
                    + (
                        "reused transcript.json — 0 transcribe calls"
                        if reused_transcript
                        else "transcribed external video"
                    )
                    + ")."
                ),
            )

    if owned_ctx is not None:
        with run_context_scope(owned_ctx):
            result = _run_pipeline()
    else:
        result = _run_pipeline()
    return result.model_dump(mode="json")


# Alias matching web/runner_service.py expectations
run_translation = translate_video


def execute_video_translation_tool(
    tool_context: Context,
    target_language: str,
    source_video: str = "",
    transcript_path: str = "",
    voice_name: str = "",
    burn_subtitles_flag: bool = True,
) -> str:
    """ADK tool executing end-to-end video translation reusing ``transcript.json`` when present."""
    state = getattr(tool_context, "state", {}) or {}
    res = translate_video(
        target_language=target_language,
        source_video=source_video.strip() or state.get("source_video"),
        run_dir=state.get("output_dir"),
        transcript_path=transcript_path.strip() or state.get("transcript_path"),
        voice_name=voice_name.strip() or state.get("voice_name"),
        burn_subtitles_flag=burn_subtitles_flag,
        overlay_metadata_paths=state.get("overlay_metadata_paths"),
    )
    if res.get("output_video_path"):
        state["translated_video_path"] = res["output_video_path"]
        state["master_subtitled_path"] = res["output_video_path"]
    if res.get("subtitles_path"):
        state["translated_subtitles_path"] = res["subtitles_path"]
        state["subtitles_path"] = res["subtitles_path"]
    state["translation_result"] = res
    return json.dumps(res, ensure_ascii=False)


TRANSLATION_AGENT_INSTRUCTION = (
    "You are TranslationAgent (gemini-4-helium, medium thinking) for Storyboard AI v2 (RV7).\n"
    "RULES:\n"
    "1. ALWAYS reuse existing `transcript.json` with ZERO source re-transcription calls! Call "
    "`transcribe_audio_track` ONLY for external videos that have no saved `transcript.json`.\n"
    "2. Translate narration segments with timing awareness so speech fits within [0.92x, 1.12x] "
    "atempo bounds, synthesize target TTS, mux onto callout-free `master_clean.mp4`, swap and "
    "composite translated vector SVG overlays from `svg_overlays.json` into `overlays/<lang>/`, "
    "optionally run 1 word-pop alignment pass on `translated_audio_<lang>.wav` when "
    "`subtitles.translated_word_pop=true` (falling back gracefully to proportional cues), burn "
    "UTF-8 Indic/global subtitles, and update `manifest.json` + `cost_report.json`.\n"
    "Invoke `execute_video_translation_tool` to execute the full translation pipeline."
)


def create_translation_agent(
    config: Optional[StoryboardConfig] = None,
    model: Optional[Any] = None,
) -> Agent:
    """Build the real ADK 2.11 ``TranslationAgent`` pinned to ``gemini-4-helium`` (``medium``)."""
    cfg = _resolve_cfg(config)
    registry = get_model_registry()
    model_id = cfg.models.translator
    gen_cfg = registry.build_generate_content_config(
        model_id=model_id,
        thinking_level=cfg.models.translator_thinking_level,
        temperature=0.2,
    )
    return Agent(
        name="TranslationAgent",
        description=(
            "Multilingual video translation agent (gemini-4-helium medium). Reuses saved "
            "transcript.json (0 re-transcription), translates with timing awareness, synthesizes "
            "target TTS with clamped atempo alignment, muxes onto master_clean.mp4, and burns "
            "UTF-8 Unicode subtitles."
        ),
        model=model if model is not None else model_id,
        instruction=TRANSLATION_AGENT_INSTRUCTION,
        generate_content_config=gen_cfg,
        tools=[
            execute_video_translation_tool,
            transcribe_audio_track,
            synthesize_tts_audio,
            burn_subtitles_adk_tool,
            save_manifest_checkpoint,
        ],
    )


__all__ = [
    "TRANSLATION_AGENT_INSTRUCTION",
    "TranslationResult",
    "create_translation_agent",
    "execute_video_translation_tool",
    "run_translation",
    "translate_segments_timing_aware",
    "translate_video",
]
