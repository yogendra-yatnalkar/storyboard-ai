"""Wave-3 RV1 Live End-to-End Runner, Visual QA Extractor & Hindi Translation Verifier.

Exercises the REAL Storyboard AI v2 Google ADK 2.11 multi-agent pipeline:
- Turn 1: StoryArchitectAgent (gemini-4-neon xhigh) plans a 2-scene (12 sub-scene)
  original whiteboard story ("How Ancient India Invented Zero: From Aryabhata at Nalanda
  to Brahmagupta's 628 CE Rules"), persisting manifest.json + upfront cost estimate.
- Turn 1b: REAL multi-turn HITL revision via review_story_node -> revise_production_plan
  mutating Scene 1 (Aryabhata's dot symbol at Nalanda, gold selective color), Scene 2
  (Brahmagupta's 628 CE rules at Bhinmal), and pinning ONLY Scene 2 Sub-scene 6 as
  is_motion_candidate=True (exact 1x Omni 360p->720p climax clip).
- Turn 2: Approval -> ExecutiveProducerAgent -> SceneProducerAgent -> AVSyncAgent
  (free Contact-Sheet refs max_references=2, 2x 2K nano-banana-3 minimal-thinking grids,
  Vision Grid QA, borderless CV slicing, client-optimized SAM 3 + hand-drawing, 1x Omni
  360p->720p upsampled climax motion + crossfade, gemini-3.8-flash-lite-tts, master_clean.mp4,
  single-pass gemini-transcribe-1 -> transcript.json + subtitles_english.srt -> burned
  master_subtitled_english.mp4, and verified work/ cleanup).
- Turn 3: TranslationAgent.translate_video -> Hindi (reuses transcript.json with 0
  gemini-transcribe-1 calls, muxes onto master_clean.mp4, burns Devanagari subtitles into
  master_subtitled_hindi.mp4, preserves/merges cost_report.json + writes cost_report_hindi.json).
- Visual & Audio QA: Runs ffprobe across all 3 master MP4s and extracts 5 targeted PNG
  keyframes into storyboard-agent/spikes/outputs/rv1_qa/ for visual inspection.

Hard Budget Guard: budget.max_run_usd=0.95, budget.enforce_hard_cap=True so cumulative
RV1 spend ($0.3728 Phase-0 + Wave-3) stays strictly < $1.50 USD.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SPIKES_DIR = Path(__file__).resolve().parent
AGENT_ROOT = SPIKES_DIR.parent
REPO_ROOT = AGENT_ROOT.parent
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

# pylint: disable=wrong-import-position
from google.genai import types

from agents.director_agent import create_director_runner
from agents.translation_agent import translate_video
from core.config import load_config
from core.manifest import load_cost_report, load_manifest
from core.run_context import create_run_context, run_context_scope
# pylint: enable=wrong-import-position

PHASE0_SPEND_USD = 0.372765
HARD_WAVE3_CAP_USD = 0.95
HARD_RV1_TOTAL_CAP_USD = 1.50

TOPIC_PROMPT = (
    "How Ancient India Invented Zero: From Aryabhata at Nalanda to Brahmagupta's 628 CE Rules"
)
HITL_REVISION_FEEDBACK = (
    "Revision requested: In Scene 1 emphasize Aryabhata's dot symbol at Nalanda with gold "
    "selective color; keep Scene 2 focused on Brahmagupta's 628 CE rules of zero at Bhinmal. "
    "Mark ONLY Scene 2 Sub-scene 6 (the final climax panel) with is_motion_candidate=true "
    "and set is_motion_candidate=false on all other 11 sub-scenes."
)


def _ffprobe_summary(video_path: Path) -> Dict[str, Any]:
    """Probe streams, duration, resolution, fps, and file size via ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not video_path.is_file():
        return {"exists": video_path.is_file(), "error": "ffprobe or file missing"}
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    raw = json.loads(proc.stdout)
    streams = raw.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return {
        "exists": True,
        "path": str(video_path),
        "size_bytes": int(raw.get("format", {}).get("size", 0) or 0),
        "duration_sec": round(float(raw.get("format", {}).get("duration", 0.0) or 0.0), 3),
        "width": v_stream.get("width"),
        "height": v_stream.get("height"),
        "r_frame_rate": v_stream.get("r_frame_rate"),
        "pix_fmt": v_stream.get("pix_fmt"),
        "video_codec": v_stream.get("codec_name"),
        "has_audio": a_stream is not None,
        "audio_codec": a_stream.get("codec_name") if a_stream else None,
        "audio_duration_sec": (
            round(float(a_stream.get("duration", 0.0) or 0.0), 3) if a_stream else 0.0
        ),
    }


def _parse_srt_midpoint(srt_path: Path, cue_index: int = 1) -> Optional[Tuple[float, str]]:
    """Return (midpoint_sec, subtitle_text) for an active SRT cue."""
    if not srt_path.is_file():
        return None
    content = srt_path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\r?\n\r?\n+", content.strip())
    parsed: List[Tuple[float, str]] = []
    ts_re = re.compile(
        r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
    )
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        match = None
        text_lines: List[str] = []
        for idx, line in enumerate(lines):
            found = ts_re.search(line)
            if found:
                match = found
                text_lines = lines[idx + 1:]
                break
        if match and text_lines:
            start_h, start_m, start_s, start_ms, end_h, end_m, end_s, end_ms = (
                int(group) for group in match.groups()
            )
            start = start_h * 3600 + start_m * 60 + start_s + start_ms / 1000.0
            end = end_h * 3600 + end_m * 60 + end_s + end_ms / 1000.0
            mid = (start + end) / 2.0
            parsed.append((mid, " ".join(text_lines)))
    if not parsed:
        return None
    chosen = parsed[min(cue_index, len(parsed) - 1)]
    return chosen


def _extract_frame(video_path: Path, timestamp_sec: float, out_png: Path) -> Optional[str]:
    """Extract a single PNG frame via ffmpeg at timestamp_sec."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not video_path.is_file():
        return None
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-ss",
        f"{max(0.0, timestamp_sec):.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        str(out_png),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return str(out_png) if out_png.is_file() else None


async def _run_adk_turn(
    runner: Any,
    *,
    session_id: str,
    user_id: str,
    message_text: str,
    turn_label: str,
) -> Tuple[bool, str, List[str]]:
    """Run one ADK turn, printing concise progress and detecting HITL RequestInput pauses."""
    paused = False
    hitl_msg = ""
    texts: List[str] = []
    content = types.Content(role="user", parts=[types.Part.from_text(text=message_text)])
    print(f"\n=== [{turn_label}] Sending: {message_text[:140]} ===", flush=True)
    async for event in runner.run_async(
        session_id=session_id,
        user_id=user_id,
        new_message=content,
    ):
        ev_content = getattr(event, "content", None)
        if not ev_content or not getattr(ev_content, "parts", None):
            continue
        for part in ev_content.parts:
            part_text = getattr(part, "text", None)
            if part_text:
                snippet = str(part_text).strip()
                texts.append(snippet)
                print(f"  [{event.author}]: {snippet[:300]}", flush=True)
            func_call = getattr(part, "function_call", None)
            if func_call is not None and "request_input" in str(getattr(func_call, "name", "")):
                paused = True
                fc_args = getattr(func_call, "args", None)
                if isinstance(fc_args, dict) and fc_args.get("message"):
                    hitl_msg = str(fc_args["message"])
                print(f"  [HITL PAUSE]: {hitl_msg}", flush=True)
    return paused, hitl_msg, texts


def _inspect_motion_flags(script: List[Dict[str, Any]]) -> List[str]:
    """Return list of 'part.sub' identifiers marked as motion candidates."""
    flagged: List[str] = []
    for scene in script or []:
        p_num = scene.get("part_number")
        for sub in scene.get("subscenes") or []:
            if sub.get("is_motion_candidate") or sub.get("is_veo_candidate"):
                flagged.append(f"{p_num}.{sub.get('subscene_number')}")
    return flagged


def _count_transcribe_events(cost_report_path: Path) -> int:
    """Count exact gemini-transcribe-1 events recorded in a CostReport JSON."""
    if not cost_report_path.is_file():
        return -1
    report = load_cost_report(cost_report_path)
    return sum(
        1
        for ev in report.events
        if "transcribe" in (ev.model_id or "").lower() or ev.modality == "transcribe"
    )


async def run_live_e2e() -> Dict[str, Any]:
    """Execute the full Wave-3 live E2E generation, translation, and QA pipeline."""
    overrides: Dict[str, Any] = {
        "budget.warn_at_usd": 0.75,
        "budget.max_run_usd": HARD_WAVE3_CAP_USD,
        "budget.enforce_hard_cap": True,
        "reference_search.max_references": 2,
        "image_gen.resolution": "2K",
        "image_gen.thinking_level": "minimal",
        "video_gen.enabled": True,
        "video_gen.scope": "none",
        "video_gen.resolution": "360p",
        "video_gen.upscale_to_720p": True,
        "video_gen.duration_seconds": 5,
        "video_gen.mode": "after_drawing",
        "bgm.enabled": False,
        "sam.enabled": True,
        "execution.cleanup_work_dir": True,
        "execution.max_parts": 2,
    }
    cfg = load_config(overrides=overrides)
    now_tag = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    out_dir = (REPO_ROOT / cfg.execution.output_dir / f"{now_tag}-rv1-zero-e2e").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    qa_dir = SPIKES_DIR / "outputs" / "rv1_qa"
    qa_dir.mkdir(parents=True, exist_ok=True)

    run_ctx = create_run_context(
        output_dir=out_dir,
        config=cfg,
        user_instruction=TOPIC_PROMPT,
    )
    run_ctx.ensure_dirs()

    summary: Dict[str, Any] = {
        "run_dir": str(out_dir),
        "run_id": run_ctx.run_id,
        "topic": TOPIC_PROMPT,
        "phase0_spend_usd": PHASE0_SPEND_USD,
        "wave3_budget_cap_usd": HARD_WAVE3_CAP_USD,
        "turns": {},
    }

    with run_context_scope(run_ctx):
        _, runner, session_service = create_director_runner(
            run_context=run_ctx,
            in_memory=False,
        )
        user_id = "rv1_spiker"
        init_state: Dict[str, Any] = {
            "run_id": run_ctx.run_id,
            "story_topic": TOPIC_PROMPT,
            "requested_parts": 2,
            "verbatim_mode": False,
            "script_editable": True,
            "audio_locked": False,
            "explicit_language": None,
            "uploaded_files": [],
            "input_folder": None,
            "output_dir": str(run_ctx.output_dir),
            "work_dir": str(run_ctx.work_dir),
            "keep_intermediates": False,
            "auto_approve": False,
        }

        try:
            session = await session_service.create_session(
                app_name="storyboard_agent",
                user_id=user_id,
                state=init_state,
            )

            # --- Turn 1: StoryArchitectAgent (gemini-4-neon xhigh) ---
            paused1, msg1, _ = await _run_adk_turn(
                runner,
                session_id=session.id,
                user_id=user_id,
                message_text=TOPIC_PROMPT,
                turn_label="Turn 1 - StoryArchitect",
            )
            st1 = (
                await session_service.get_session(
                    app_name="storyboard_agent", user_id=user_id, session_id=session.id
                )
            ).state
            plan1 = st1.get("production_plan") or {}
            script1 = st1.get("storyboard_script") or []
            summary["turns"]["turn1"] = {
                "paused_for_hitl": paused1,
                "hitl_message": msg1,
                "target_language": st1.get("target_language"),
                "title": plan1.get("title"),
                "scenes_count": len(script1),
                "subscenes_total": sum(len(s.get("subscenes") or []) for s in script1),
                "estimated_cost_usd": plan1.get("estimated_cost_usd"),
                "scene_titles": [s.get("title") for s in script1],
                "scene_colors": [s.get("selective_colors") for s in script1],
                "motion_candidates_before_revision": _inspect_motion_flags(script1),
                "ledger_usd_after_turn1": round(run_ctx.ledger.total_cost_usd, 6),
            }
            if not paused1:
                raise RuntimeError("Turn 1 did not pause at HITL review gate as expected.")

            # --- Turn 1b: REAL Multi-Turn HITL Revision ---
            paused1b, msg1b, _ = await _run_adk_turn(
                runner,
                session_id=session.id,
                user_id=user_id,
                message_text=HITL_REVISION_FEEDBACK,
                turn_label="Turn 1b - HITL Revision",
            )
            st1b = (
                await session_service.get_session(
                    app_name="storyboard_agent", user_id=user_id, session_id=session.id
                )
            ).state
            plan1b = st1b.get("production_plan") or {}
            script1b = st1b.get("storyboard_script") or []
            motion_after_rev = _inspect_motion_flags(script1b)
            summary["turns"]["turn1b_revision"] = {
                "paused_for_hitl": paused1b,
                "hitl_message": msg1b,
                "revision_number": plan1b.get("revision_number"),
                "scenes_count": len(script1b),
                "subscenes_total": sum(len(s.get("subscenes") or []) for s in script1b),
                "scene_titles": [s.get("title") for s in script1b],
                "scene_synopses": [s.get("synopsis") for s in script1b],
                "scene_colors": [s.get("selective_colors") for s in script1b],
                "motion_candidates_after_revision": motion_after_rev,
                "plan_mutated": plan1b != plan1,
                "ledger_usd_after_turn1b": round(run_ctx.ledger.total_cost_usd, 6),
            }
            if not paused1b:
                raise RuntimeError("Turn 1b revision did not pause again at HITL gate.")
            if len(motion_after_rev) != 1:
                raise RuntimeError(
                    f"Safety stop before Turn 2: expected EXACTLY 1 motion candidate after "
                    f"HITL revision, got {motion_after_rev}. Aborting before rendering to "
                    "protect RV1 budget."
                )

            # --- Turn 2: Approval -> Full Production & Master Assembly ---
            paused2, msg2, _ = await _run_adk_turn(
                runner,
                session_id=session.id,
                user_id=user_id,
                message_text="Approved. Proceed with production.",
                turn_label="Turn 2 - Production & Assembly",
            )
            st2 = (
                await session_service.get_session(
                    app_name="storyboard_agent", user_id=user_id, session_id=session.id
                )
            ).state
            en_cost_path = out_dir / "cost_report.json"
            en_cost_snapshot = (
                json.loads(en_cost_path.read_text(encoding="utf-8"))
                if en_cost_path.is_file()
                else {}
            )
            # Save a backup copy of the pre-translation English cost report for auditability
            if en_cost_snapshot:
                (qa_dir / "cost_report_english_pre_translation.json").write_text(
                    json.dumps(en_cost_snapshot, indent=2), encoding="utf-8"
                )
            work_exists_after_t2 = (out_dir / "work").exists()
            summary["turns"]["turn2_production"] = {
                "paused_again": paused2,
                "hitl_message": msg2,
                "master_clean_path": st2.get("master_clean_path"),
                "final_movie_path": st2.get("final_movie_path"),
                "transcript_path": st2.get("transcript_path"),
                "srt_path": st2.get("srt_path"),
                "manifest_path": st2.get("manifest_path"),
                "cost_report_path": st2.get("cost_report_path"),
                "final_movie_duration": st2.get("final_movie_duration"),
                "work_dir_exists_after_assembly": work_exists_after_t2,
                "english_total_cost_usd": en_cost_snapshot.get("total_cost_usd"),
                "english_usd_per_minute": en_cost_snapshot.get("usd_per_minute"),
                "english_transcribe_events": _count_transcribe_events(en_cost_path),
                "english_video_seconds": en_cost_snapshot.get("totals", {}).get("video_seconds", 0.0),
                "executive_status": (st2.get("executive_production_result") or {}).get("status"),
            }
        finally:
            if hasattr(session_service, "close"):
                close_res = session_service.close()
                if asyncio.iscoroutine(close_res):
                    await close_res

    # --- Turn 3: Hindi Translation (reusing transcript.json -> 0 transcribe calls) ---
    print("\n=== [Turn 3 - Hindi Translation] ===", flush=True)
    tr_cfg = load_config(
        overrides={
            "budget.warn_at_usd": 0.20,
            "budget.max_run_usd": 0.30,
            "budget.enforce_hard_cap": True,
            "execution.cleanup_work_dir": True,
        }
    )
    tr_res = translate_video(
        target_language="hindi",
        run_dir=str(out_dir),
        burn_subtitles_flag=True,
        config=tr_cfg,
    )
    hindi_cost_path = out_dir / "cost_report_hindi.json"
    merged_cost_path = out_dir / "cost_report.json"
    hindi_cost_data = (
        json.loads(hindi_cost_path.read_text(encoding="utf-8"))
        if hindi_cost_path.is_file()
        else {}
    )
    merged_cost_data = (
        json.loads(merged_cost_path.read_text(encoding="utf-8"))
        if merged_cost_path.is_file()
        else {}
    )
    summary["turns"]["turn3_hindi_translation"] = {
        "status": tr_res.get("status"),
        "error": tr_res.get("error"),
        "reused_transcript": tr_res.get("reused_transcript"),
        "transcribe_calls_made": tr_res.get("transcribe_calls_made"),
        "hindi_cost_report_transcribe_events": _count_transcribe_events(hindi_cost_path),
        "translated_segments_count": tr_res.get("translated_segments_count"),
        "output_video_path": tr_res.get("output_video_path"),
        "subtitles_path": tr_res.get("subtitles_path"),
        "hindi_cost_usd": hindi_cost_data.get("total_cost_usd"),
        "merged_cost_report_usd": merged_cost_data.get("total_cost_usd"),
        "work_dir_exists_after_translation": (out_dir / "work").exists(),
    }

    # --- Visual & Audio QA ---
    master_clean = out_dir / "master_clean.mp4"
    master_en = out_dir / "master_subtitled_english.mp4"
    master_hi = out_dir / "master_subtitled_hindi.mp4"
    srt_en = out_dir / "subtitles_english.srt"
    srt_hi = out_dir / "subtitles_hindi.srt"

    probes = {
        "master_clean": _ffprobe_summary(master_clean),
        "master_subtitled_english": _ffprobe_summary(master_en),
        "master_subtitled_hindi": _ffprobe_summary(master_hi),
    }

    manifest_path = out_dir / "manifest.json"
    manifest_obj = load_manifest(manifest_path) if manifest_path.is_file() else None
    manifest_sub_durs: List[Tuple[int, int, float, bool]] = []
    if manifest_obj is not None:
        for scene_entry in manifest_obj.scenes:
            for sub in scene_entry.subscenes:
                manifest_sub_durs.append(
                    (
                        scene_entry.scene_number,
                        sub.panel_index,
                        float(sub.duration_seconds),
                        sub.video_motion_used,
                    )
                )

    total_dur = float(probes["master_clean"].get("duration_sec") or 60.0)
    first_sub_dur = manifest_sub_durs[0][2] if manifest_sub_durs else 8.0

    # Keyframe 1: mid hand-draw in Sub-scene 1 (~1.3s into drawing)
    kf1_ts = min(1.3, max(0.4, first_sub_dur * 0.2))
    # Keyframe 2: completed selective-color panel (near end of Sub-scene 1 after draw finishes)
    kf2_ts = max(first_sub_dur - 0.8, min(first_sub_dur * 0.85, 5.5))
    # Keyframe 3: inside the final 5s Omni 360p->720p climax clip at the end of Part 2 Sub-scene 6
    kf3_ts = max(0.5, total_dur - 2.0)

    # Keyframe 4 & 5: active English and Hindi subtitle timestamps read straight from SRTs
    en_cue = _parse_srt_midpoint(srt_en, cue_index=2) or (min(6.0, total_dur * 0.25), "")
    hi_cue = _parse_srt_midpoint(srt_hi, cue_index=2) or (min(6.0, total_dur * 0.25), "")

    keyframes = {
        "kf1_mid_hand_draw": {
            "timestamp_sec": round(kf1_ts, 3),
            "path": _extract_frame(master_clean, kf1_ts, qa_dir / "kf1_mid_hand_draw.png"),
        },
        "kf2_completed_selective_color": {
            "timestamp_sec": round(kf2_ts, 3),
            "path": _extract_frame(
                master_clean, kf2_ts, qa_dir / "kf2_completed_selective_color.png"
            ),
        },
        "kf3_omni_climax_360p_to_720p": {
            "timestamp_sec": round(kf3_ts, 3),
            "path": _extract_frame(
                master_clean, kf3_ts, qa_dir / "kf3_omni_climax_360p_to_720p.png"
            ),
        },
        "kf4_english_subtitle": {
            "timestamp_sec": round(en_cue[0], 3),
            "expected_cue": en_cue[1],
            "path": _extract_frame(master_en, en_cue[0], qa_dir / "kf4_english_subtitle.png"),
        },
        "kf5_hindi_devanagari_subtitle": {
            "timestamp_sec": round(hi_cue[0], 3),
            "expected_cue": hi_cue[1],
            "path": _extract_frame(
                master_hi, hi_cue[0], qa_dir / "kf5_hindi_devanagari_subtitle.png"
            ),
        },
    }

    wave3_total_usd = float(merged_cost_data.get("total_cost_usd") or 0.0)
    cumulative_rv1_usd = round(PHASE0_SPEND_USD + wave3_total_usd, 6)

    summary["ffprobe"] = probes
    summary["manifest_subscenes"] = manifest_sub_durs
    summary["keyframes"] = keyframes
    summary["root_files"] = sorted(p.name for p in out_dir.iterdir())
    summary["cost_summary"] = {
        "phase0_usd": PHASE0_SPEND_USD,
        "wave3_english_usd": summary["turns"]["turn2_production"].get("english_total_cost_usd"),
        "wave3_hindi_usd": hindi_cost_data.get("total_cost_usd"),
        "wave3_merged_usd": wave3_total_usd,
        "cumulative_rv1_usd": cumulative_rv1_usd,
        "within_1_50_cap": cumulative_rv1_usd <= HARD_RV1_TOTAL_CAP_USD,
        "by_modality": merged_cost_data.get("by_modality", {}),
        "by_agent": merged_cost_data.get("by_agent", {}),
        "by_model": merged_cost_data.get("by_model", {}),
    }

    report_out = qa_dir / "rv1_e2e_summary.json"
    report_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== WAVE-3 RV1 E2E SUMMARY ===")
    print(json.dumps(summary["cost_summary"], indent=2))
    print(f"Full summary saved to: {report_out}")
    return summary


def main() -> int:
    """CLI entrypoint for Wave-3 RV1 live E2E verification."""
    asyncio.run(run_live_e2e())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
