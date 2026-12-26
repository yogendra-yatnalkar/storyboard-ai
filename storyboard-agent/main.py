"""CLI entrypoint for Storyboard AI v2 (Google ADK 2.11 Multi-Agent Pipeline).

Subcommands:
    create           Create a new whiteboard storyboard video (with multi-turn HITL review).
    translate        Translate an existing run or external video (reuses transcript.json).
    resume           Resume an interrupted run from manifest.json & SQLite session checkpoint.
    pricing-refresh  Refresh live Google AI Studio pricing cache and print active rates.

Run with:
    ~/miniconda3/python.exe storyboard-agent/main.py create "Topic..."
    ~/miniconda3/python.exe storyboard-agent/main.py translate --run-dir output/<run> --target-language marathi
    ~/miniconda3/python.exe storyboard-agent/main.py resume --run-dir output/<run>
    ~/miniconda3/python.exe storyboard-agent/main.py pricing-refresh --force
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

# Ensure storyboard-agent root is importable
_AGENT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _AGENT_ROOT not in sys.path:
    sys.path.insert(0, _AGENT_ROOT)

# pylint: disable=wrong-import-position
from google.genai import types

from agents.director_agent import assemble_master_movie, create_director_runner
from agents.executive_producer import execute_production_plan
from agents.translation_agent import translate_video
from core.config import load_config
from core.manifest import load_manifest
from core.pricing_registry import PricingRegistry
from core.run_context import create_run_context, run_context_scope
from tools import utils
# pylint: enable=wrong-import-position


def build_cli_parser() -> argparse.ArgumentParser:
    """Build the clean v2 CLI parser supporting create, translate, resume, and pricing-refresh."""
    parser = argparse.ArgumentParser(
        prog="storyboard-ai",
        description="Storyboard AI v2 — Google ADK 2.11 Multi-Agent Whiteboard Studio CLI",
    )
    sub = parser.add_subparsers(dest="command", help="Available commands")

    # 1. create
    p_create = sub.add_parser("create", help="Create a new whiteboard storyboard video")
    p_create.add_argument("prompt", nargs="?", default="", help="Story topic, instruction, or verbatim script")
    p_create.add_argument(
        "--files",
        nargs="*",
        default=[],
        help="Attached local files (PDF, DOCX, audio, images, video)",
    )
    p_create.add_argument("--folder", default=None, help="Local asset folder path")
    p_create.add_argument("--parts", type=int, default=None, help="Requested number of scenes/parts")
    p_create.add_argument("--verbatim", action="store_true", help="Lock script verbatim (script_editable=False)")
    p_create.add_argument("--audio-locked", action="store_true", help="Lock provided audio track (audio_locked=True)")
    p_create.add_argument("--language", default=None, help="Explicit target language (default inferred or English)")
    p_create.add_argument("--output-dir", default=None, help="Explicit output directory for this run")
    p_create.add_argument("--config", default=None, help="Optional custom YAML config path")
    p_create.add_argument("--video-gen", action="store_true", help="Enable optional short motion video (<=1/sub-scene)")
    p_create.add_argument("--video-res", choices=["360p", "720p"], default=None, help="Motion video resolution")
    p_create.add_argument("--bgm", action="store_true", help="Enable optional Lyria background music")
    p_create.add_argument("--batch", action="store_true", help="Enable Batch API for supported models")
    p_create.add_argument("--no-sam", action="store_true", help="Disable SAM 3 segmentation (single-pass draw)")
    p_create.add_argument("--keep-intermediates", action="store_true", help="Preserve intermediate work/ files")
    p_create.add_argument("--auto-approve", action="store_true", help="Skip interactive HITL approval prompt")
    p_create.add_argument(
        "--in-memory-session",
        action="store_true",
        help="Use InMemorySessionService instead of SQLite",
    )

    # 2. translate
    p_tr = sub.add_parser("translate", help="Translate an existing storyboard run or video")
    p_tr.add_argument(
        "--run-dir",
        default=None,
        help="Existing run folder containing master_clean.mp4 & transcript.json",
    )
    p_tr.add_argument("--video", default=None, help="Explicit source video path")
    p_tr.add_argument("--target-language", required=True, help="Target language (e.g. marathi, hindi, spanish)")
    p_tr.add_argument("--transcript", default=None, help="Optional explicit transcript.json path")
    p_tr.add_argument("--voice", default=None, help="Optional TTS voice override")
    p_tr.add_argument("--no-subtitles", action="store_true", help="Do not burn subtitles onto translated video")
    p_tr.add_argument("--output-dir", default=None, help="Optional output directory")

    # 3. resume
    p_res = sub.add_parser("resume", help="Resume an interrupted storyboard run from manifest.json")
    p_res.add_argument(
        "--run-dir",
        required=True,
        help="Run directory containing manifest.json (and optional sessions.db)",
    )
    p_res.add_argument("--keep-intermediates", action="store_true", help="Keep work/ intermediates after assembly")

    # 4. pricing-refresh
    p_price = sub.add_parser("pricing-refresh", help="Refresh Google AI Studio live pricing cache")
    p_price.add_argument("--force", action="store_true", help="Force refresh even if 24h cache is fresh")
    p_price.add_argument("--as-of", default=None, help="Optional ISO date (YYYY-MM-DD) for displaying schedule rates")

    return parser


def _build_overrides_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    if getattr(args, "video_gen", False):
        overrides["video_gen.enabled"] = True
    if getattr(args, "video_res", None):
        overrides["video_gen.resolution"] = args.video_res
    if getattr(args, "bgm", False):
        overrides["bgm.enabled"] = True
    if getattr(args, "batch", False):
        overrides["execution.batch_api_mode"] = True
    if getattr(args, "no_sam", False):
        overrides["sam.enabled"] = False
    if getattr(args, "keep_intermediates", False):
        overrides["execution.cleanup_work_dir"] = False
    return overrides


def _allocate_run_output_dir(prompt: str, explicit_dir: Optional[str], base_dir: str) -> Path:
    if explicit_dir:
        path = Path(explicit_dir).resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path
    now = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    slug = utils.slugify_title(prompt or "storyboard")
    path = (Path(base_dir) / f"{now}-{slug}").resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


async def _run_turn(
    runner: Any,
    *,
    session_id: str,
    user_id: str,
    message_text: str,
) -> tuple[bool, str]:
    paused_for_hitl = False
    hitl_prompt = "Do you approve this production plan?"
    content = types.Content(role="user", parts=[types.Part.from_text(text=message_text)])

    async for event in runner.run_async(
        session_id=session_id,
        user_id=user_id,
        new_message=content,
    ):
        ev_content = getattr(event, "content", None)
        if not ev_content or not getattr(ev_content, "parts", None):
            continue
        for part in ev_content.parts:
            if getattr(part, "text", None):
                print(f"[{event.author}]: {part.text}")
            func_call = getattr(part, "function_call", None)
            if func_call is not None and "request_input" in str(getattr(func_call, "name", "")):
                paused_for_hitl = True
                fc_args = getattr(func_call, "args", None)
                if isinstance(fc_args, dict) and fc_args.get("message"):
                    hitl_prompt = str(fc_args["message"])
    return paused_for_hitl, hitl_prompt


async def handle_create_command(
    args: argparse.Namespace,
    *,
    input_fn: Callable[[str], str] = input,
) -> Dict[str, Any]:
    """Execute the ``create`` command with full multi-turn HITL review and cost tracking."""
    prompt = (args.prompt or "").strip()
    if not prompt:
        prompt = input_fn("Enter your video topic, prompt, or verbatim script: ").strip()
    if not prompt:
        raise ValueError("Empty prompt provided to 'create'.")

    overrides = _build_overrides_from_args(args)
    cfg = load_config(yaml_path=args.config, overrides=overrides or None)
    out_dir = _allocate_run_output_dir(prompt, args.output_dir, cfg.execution.output_dir)

    run_ctx = create_run_context(
        output_dir=out_dir,
        config=cfg,
        user_instruction=prompt,
        explicit_target_language=args.language,
    )
    run_ctx.ensure_dirs()

    with run_context_scope(run_ctx):
        _, runner, session_service = create_director_runner(
            run_context=run_ctx,
            in_memory=bool(args.in_memory_session),
        )
        user_id = "cli_user"
        init_state: Dict[str, Any] = {
            "run_id": run_ctx.run_id,
            "story_topic": prompt,
            "requested_parts": args.parts,
            "verbatim_mode": bool(args.verbatim),
            "script_editable": not bool(args.verbatim),
            "audio_locked": bool(args.audio_locked),
            "explicit_language": args.language,
            "uploaded_files": list(args.files or []),
            "input_folder": args.folder,
            "output_dir": str(run_ctx.output_dir),
            "work_dir": str(run_ctx.work_dir),
            "keep_intermediates": bool(args.keep_intermediates),
            "auto_approve": bool(args.auto_approve),
        }

        try:
            session = await session_service.create_session(
                app_name="storyboard_agent",
                user_id=user_id,
                state=init_state,
            )
            paused, hitl_msg = await _run_turn(
                runner,
                session_id=session.id,
                user_id=user_id,
                message_text=prompt,
            )

            while paused:
                latest = await session_service.get_session(
                    app_name="storyboard_agent",
                    user_id=user_id,
                    session_id=session.id,
                )
                review_txt = (latest.state or {}).get("review_summary") if latest else ""
                if review_txt:
                    print("\n" + review_txt)
                print(f"\n[HITL Gate]: {hitl_msg}")
                reply = input_fn("Enter [approve/y], [cancel/n], or type revision feedback:\n> ").strip()
                if reply.lower() in ("n", "no", "cancel", "quit", "exit"):
                    print("[Director] Production cancelled by user.")
                    return {"status": "CANCELLED", "output_dir": str(run_ctx.output_dir)}
                if not reply or reply.lower() in ("y", "yes"):
                    reply = "Approved. Proceed with production."
                paused, hitl_msg = await _run_turn(
                    runner,
                    session_id=session.id,
                    user_id=user_id,
                    message_text=reply,
                )

            final_session = await session_service.get_session(
                app_name="storyboard_agent",
                user_id=user_id,
                session_id=session.id,
            )
            final_state = dict(final_session.state) if final_session else {}
            print("\n" + run_ctx.ledger.format_summary_report(final_state.get("final_movie_duration")))
            return {
                "status": "COMPLETED",
                "run_id": run_ctx.run_id,
                "output_dir": str(run_ctx.output_dir),
                "final_movie_path": final_state.get("final_movie_path"),
                "master_clean_path": final_state.get("master_clean_path"),
                "manifest_path": final_state.get("manifest_path"),
                "transcript_path": final_state.get("transcript_path"),
                "cost_report_path": final_state.get("cost_report_path"),
                "total_cost_usd": round(run_ctx.ledger.total_cost_usd, 6),
            }
        finally:
            if hasattr(session_service, "close"):
                res = session_service.close()
                if asyncio.iscoroutine(res):
                    await res


def handle_translate_command(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute the ``translate`` command reusing ``transcript.json`` when present."""
    res = translate_video(
        target_language=args.target_language,
        source_video=args.video,
        run_dir=args.run_dir,
        output_dir=args.output_dir or args.run_dir,
        transcript_path=args.transcript,
        voice_name=args.voice,
        burn_subtitles_flag=not bool(args.no_subtitles),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return res


def handle_resume_command(args: argparse.Namespace) -> Dict[str, Any]:
    """Resume an interrupted run from ``manifest.json``, completing pending scenes + master assembly."""
    run_dir = Path(args.run_dir).resolve()
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest.json not found in '{run_dir}'.")

    manifest = load_manifest(manifest_path)
    cfg = load_config()
    run_ctx = create_run_context(
        run_id=manifest.run_id,
        output_dir=run_dir,
        config=cfg,
        explicit_target_language=manifest.target_language,
    )
    run_ctx.ensure_dirs()

    # Hydrate full planned scenes (including unstarted scenes & scene metadata) from config_snapshot
    planned_scenes = manifest.config_snapshot.get("planned_scenes")
    if isinstance(planned_scenes, list) and planned_scenes:
        scenes_payload = list(planned_scenes)
    else:
        scenes_payload = [
            {
                "part_number": sc.scene_number,
                "scene_id": sc.scene_id,
                "title": f"Scene {sc.scene_number}",
                "synopsis": sc.narration,
                "subscenes": [
                    {
                        "subscene_number": sub.panel_index,
                        "narration": sub.narration_beat,
                        "visual_description": sub.visual_description or sub.narration_beat,
                    }
                    for sub in sc.subscenes
                ],
            }
            for sc in manifest.scenes
        ]

    with run_context_scope(run_ctx):
        exec_res = execute_production_plan(
            scenes=scenes_payload,
            title=manifest.title,
            target_language=manifest.target_language,
            script_editable=manifest.script_editable,
            audio_locked=manifest.audio_locked,
            keep_intermediates=bool(args.keep_intermediates),
            resume_completed_scenes=True,
            output_dir=str(run_dir),
            config=cfg,
        )
        assembly_res: Optional[Dict[str, Any]] = None
        if exec_res.status == "completed" and exec_res.completed_part_videos:
            assembly_res = assemble_master_movie(
                out_dir=run_dir,
                completed_part_videos=exec_res.completed_part_videos,
                target_language=manifest.target_language,
                topic=manifest.title,
                run_id=manifest.run_id,
                keep_intermediates=bool(args.keep_intermediates),
                config=cfg,
            )

    out = exec_res.model_dump(mode="json")
    if assembly_res is not None:
        out["assembly"] = assembly_res
        out["final_movie_path"] = assembly_res.get("final_movie_path")
        out["master_clean_path"] = assembly_res.get("master_clean_path")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


def handle_pricing_refresh_command(args: argparse.Namespace) -> Dict[str, Any]:
    """Refresh live Google AI Studio pricing cache and print resolved rates for key models."""
    cfg = load_config()
    registry = PricingRegistry(pricing_config=cfg.pricing, auto_fetch_online=False)
    refreshed = registry.refresh_from_online(force=bool(args.force))
    as_of_date = datetime.date.fromisoformat(args.as_of) if args.as_of else None

    key_models = [
        cfg.models.director,
        cfg.models.subagent,
        cfg.models.image_gen,
        cfg.models.tts,
        cfg.models.transcribe,
        cfg.models.video_gen,
        cfg.models.bgm,
    ]
    resolved_rates: Dict[str, Any] = {}
    for mid in key_models:
        rate = registry.resolve_rate(mid, as_of=as_of_date)
        resolved_rates[mid] = {
            "canonical_id": rate.canonical_id,
            "source": rate.source,
            "as_of": rate.as_of,
            "input_per_1m_usd": rate.rates.input_per_1m_usd,
            "output_per_1m_usd": rate.rates.output_per_1m_usd,
            "per_image_usd": rate.rates.per_image_usd,
            "per_audio_second_usd": rate.rates.per_audio_second_usd,
            "per_track_usd": rate.rates.per_track_usd,
        }

    summary = {
        "refreshed_online": refreshed,
        "pricing_source": registry.source,
        "cache_path": str(registry.cache_path),
        "cache_fresh": registry.is_cache_fresh(),
        "models": resolved_rates,
    }
    print(json.dumps(summary, indent=2))
    return summary


async def run_storyboard_cli(argv: Optional[Sequence[str]] = None) -> Any:
    """Async entrypoint supporting v2 subcommands or interactive create fallback."""
    parser = build_cli_parser()
    parsed = parser.parse_args(list(argv) if argv is not None else None)
    if parsed.command == "create":
        return await handle_create_command(parsed)
    if parsed.command == "translate":
        return handle_translate_command(parsed)
    if parsed.command == "resume":
        return handle_resume_command(parsed)
    if parsed.command == "pricing-refresh":
        return handle_pricing_refresh_command(parsed)

    # Interactive default when invoked without subcommand
    default_args = parser.parse_args(["create"])
    return await handle_create_command(default_args)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Synchronous CLI entrypoint."""
    asyncio.run(run_storyboard_cli(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
