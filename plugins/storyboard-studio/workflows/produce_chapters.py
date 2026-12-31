"""
Optional Antigravity `run_workflow` template for parallel chapter production.

Decoupled from `storyboard-director/SKILL.md` so the developer/user chooses
orchestration at runtime (direct sequential execution, this `run_workflow`
template, or `/swarm`).

Usage via `run_workflow`:
    ScriptPath: "<repo>/plugins/storyboard-studio/workflows/produce_chapters.py"
    Args: {
        "run_dir": "<abs path to initialized run folder>",
        "chapters": [1, 2, 3, 4],
        "batch_size": 2,
        "image_gen_backend": "api_key",
        "max_seconds": 1800
    }

Pins chapter & liveliness code-authoring agents to `model="inherit"` (Neon)
so `window.SB.*` Canvas 2D / SVG / WebGL2 motion scripts achieve peak quality.
"""
# pylint: disable=undefined-variable

CHAPTER_SCHEMA = {
    "type": "object",
    "properties": {
        "part_number": {"type": "integer"},
        "status": {"type": "string", "enum": ["completed", "failed"]},
        "scene_video_path": {"type": "string"},
        "duration_sec": {"type": "number"},
        "references_dropped_on_retry": {"type": "boolean"},
        "error": {"type": "string"},
    },
    "required": ["part_number", "status"],
}


def _chunk(items, size):
    step = max(1, int(size))
    return [items[idx : idx + step] for idx in range(0, len(items), step)]


def _build_chapter_prompt(run_dir, part_number, image_gen_backend, skip_web_refs=False):
    ref_rule = (
        "Skip external web reference downloads (use visual descriptions + local assets only)."
        if skip_web_refs
        else "Run sb_build_ref_contact_sheet ($0), inspect via read_file, select top 2-3 refs."
    )
    return (
        f"Produce Chapter {part_number} for Storyboard AI Studio run at `{run_dir}`.\n"
        f"1. Read `plugins/storyboard-studio/skills/storyboard-scene-producer/SKILL.md` and "
        f"`plugins/storyboard-studio/skills/storyboard-liveliness-coder/SKILL.md`.\n"
        f"2. Load `{run_dir}/manifest.json` for Chapter {part_number}'s ProductionPlan, "
        f"Color Bible, and MotionDirectivePlan.\n"
        f"3. {ref_rule}\n"
        f"4. Generate 2K 2x2 zero-text grid (`image_gen_backend={image_gen_backend}`, "
        f"auto-dropping external refs on retry if needed), slice borderless 16:9 panels, "
        f"visually inspect via read_file(MediaResolution='high'), design post-video SVG "
        f"callouts, author 3-5 SAM semantic groups, run audio-first TTS + alignment, "
        f"render Omni/hand-draw + bespoke window.SB.* Canvas 2D/SVG/WebGL2 liveliness "
        f"(t===0 pixel-exact, max 1-turn self-repair), stitch subscenes, assemble scene "
        f"with Studio SFX, and checkpoint via sb_checkpoint_scene.\n"
        f"5. Return the final chapter summary JSON via finish."
    )


async def _run_all(scope):
    run_dir = args["run_dir"]
    chapters = list(args.get("chapters", []))
    batch_size = int(args.get("batch_size", 2))
    image_gen_backend = str(args.get("image_gen_backend", "api_key"))

    if not chapters:
        raise ValueError("Args must include non-empty 'chapters' list (e.g. [1, 2, 3, 4]).")

    all_results = []
    batches = _chunk(chapters, batch_size)

    for batch_idx, batch in enumerate(batches, start=1):
        phase(f"Produce Chapters Batch {batch_idx}: {batch}")
        batch_results = await parallel(
            batch,
            lambda part_num: agent(
                _build_chapter_prompt(run_dir, part_num, image_gen_backend, skip_web_refs=False),
                schema=CHAPTER_SCHEMA,
                role=f"Chapter {part_num} Producer (Neon)",
                model="inherit",
            ),
        )
        all_results.extend(batch_results)
        log(f"Batch {batch_idx} finished:", batch_results)

    # Automatic sequential ref-free recovery pass for any failed chapter
    failed = [item["part_number"] for item in all_results if item.get("status") != "completed"]
    if failed:
        phase(f"Ref-Free Recovery Pass: {failed}")
        recovered = await pipeline(
            failed,
            lambda part_num: agent(
                _build_chapter_prompt(run_dir, part_num, image_gen_backend, skip_web_refs=True),
                schema=CHAPTER_SCHEMA,
                role=f"Chapter {part_num} Recovery (Ref-Free)",
                model="inherit",
            ),
        )
        rec_by_part = {item["part_number"]: item for item in recovered}
        all_results = [rec_by_part.get(item["part_number"], item) for item in all_results]
        log("Recovery pass results:", recovered)

    log("Workflow tokens used:", tokens_used(scope))
    return all_results


max_seconds = int(args.get("max_seconds", 2400))
results = await with_budget(_run_all, max_seconds=max_seconds)  # noqa: F704
print({"run_dir": args["run_dir"], "chapters": results})
