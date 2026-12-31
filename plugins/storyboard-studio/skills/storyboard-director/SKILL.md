---
name: storyboard-director
description: >-
  Orchestration-agnostic end-to-end director runbook for producing full-bleed 16:9
  whiteboard documentary and explainer videos in Storyboard AI Studio. Use when the
  user asks to create, plan, revise, resume, or audit a complete storyboard video
  from a topic, script, PDF/DOCX/images, or audio track.
---

# Storyboard Director (End-to-End RV7 Production Loop)

Execute the complete production pipeline using Antigravity natively for all human
storytelling, dual-voice scripting, research, vision QA, hook-first motion routing,
Neon `window.SB.*` animation coding, and `$0.00` musical score composition (`$0.00` LLM
spend), calling `storyboard_studio_tools` MCP endpoints (21 strictly non-LLM `sb_*` tools)
strictly for local media rendering and paid media engines.

Read the detailed schemas on demand:
- Plan & MotionDirective JSON contract: [production_plan_schema.md](./references/production_plan_schema.md)
- Human dual-voice storytelling, zero-jargon analogies & pacing math: [narration_style_guide.md](./references/narration_style_guide.md)

## Workflow Steps

1. **Initialize Run & Safe Credentials**:
   - Never print `GEMINI_API_KEY`. Let `pre_media_guard.py` and `mcp_server.py` verify
     credentials silently from env / `.env`.
   - Call `sb_init_run(title, topic, output_base_dir?, overrides?, max_run_usd?, enforce_hard_cap?)`
     to allocate the dated `run_dir`, ensure `assets/sfx_library/`, and load live pricing & active config.
2. **Ingest Inputs & Inspect Natively (`$0.00`)**:
   - Call `sb_ingest_assets(run_dir, user_prompt, file_paths?, folder_paths?, script_editable?, audio_locked?, explicit_language?)`.
   - For returned local PDFs or images, inspect them natively via `read_file` (never
     lossily text-scrape PDFs). Respect returned `target_language` (default `"english"`),
     `script_editable`, and `audio_locked` flags strictly.
3. **Ground Public Topics (`$0.00`)**:
   - For public historical/scientific/financial topics, use `search_web` natively for
     current facts, numbers, and dates.
   - **Private/Personal Rule**: Never run web search on private people/family/local
     company assets; formulate targeted clarifying questions instead.
4. **Author Human Dual-Voice `ProductionPlan`, Color Bible & Hook-First `MotionDirectivePlan`**:
   - Follow [production_plan_schema.md](./references/production_plan_schema.md) and
     [narration_style_guide.md](./references/narration_style_guide.md):
     - **Glued Action Opening Hook**: Scene 1 (specifically Panel 1.1) MUST be vivid,
       kinetic, and action-oriented (`is_motion_candidate=true`) so the viewer is hooked
       in the first 5 seconds!
     - **Dual-Voice Natural Dialogue (`Host` + `CoHost`)**: When `script_editable=true`,
       alternate `Host` (warm cafe storyteller) and `CoHost` (curious everyday friend
       asking ELI5 questions and dropping witty observations) with explicit per-beat
       `speaker`, `voice_style`, `speaking_pace`, `story_device`, and per-scene
       `music_mood`. Keep beats calm and unhurried (**24–34 words/panel**, `0.88x` pace).
     - **Target Duration & Depth Sizing (`±15%` at Calm `112 WPM`)**: Parse any requested
       video length from the user's prompt (e.g., *"detailed 10-minute video"*, *"3-minute
       explainer"*) and auto-size chapters & panels within **±15%** at calm **`112 WPM`**
       (`~24–34 words/panel` ≈ `14–16s/panel`, `~60–64s` per 4-panel `2x2` chapter — e.g.,
       3 min → 3 chapters / 12 panels; 5 min → 5 chapters / 20 panels; 10 min → 9–10
       chapters / 36–40 panels).
     - **Close Every "Why Not?" Causal Loop**: Whenever contrasting competing options,
       policies, or regimes (e.g., Fixed Peg like UAE/HKD vs. Free Float like JPY/USD vs.
       Managed Float), explicitly explain the real-world trade-off AND answer why a
       country or decision-maker cannot trivially adopt the alternative!
     - **Cafe-Friend Zero-Jargon Rule**: Introduce every technical term with a crisp
       1-line everyday analogy first; weave in relatable funny anecdotes and optional
       catchy 4-line rhymes/poems for memorable rules!
   - Design a cohesive 2-hex `color_bible` (`primary_hex`, `secondary_hex`) that threads
     through grids, post-video `<svg>` callouts, `window.SB.*` animations, and subtitles.
   - Decide per-sub-scene `motion_tier` semantically (**Hook-First Ultra-Lean Omni**):
     - **Hard Opening-Hook Guarantee**: ALWAYS allocate the `#1` `omni_hero` (`720p`)
       slot to **Scene 1's opening action hook panel** (Panel 1.1 whenever kinetic/non-diagram,
       even on short 1-scene videos!) when `guarantee_opening_hook_omni=true`.
     - `code_animation`: primary workhorse (**88%–92%+** of all panels!) — mandatory for
       charts, curves, graphs, maps, timelines, tables, diagrams, and explanatory beats
       (crisp native 720p Neon `window.SB.*`, `$0.00` motion API).
     - `omni_hero` (`720p`): strictly opening hook + 1 peak climax (`<= max_hero_clips_per_video`, default **`2`**).
     - `omni_action` (`360p -> 720p`): selective kinetic organic action (`<= max_action_clips_per_video`, default **`2`**).
     - Enforce ultra-lean `max_omni_ratio` (default **`0.12`**) and user budget cap.
   - Call `sb_save_plan(run_dir, plan, motion_plan?, source_verbatim_text?)` to validate
     schemas, verbatim fidelity (`script_editable=false`), caps, and upfront USD estimate.
5. **Strict Human-in-the-Loop (HITL) Gate**:
   - ALWAYS present the chapter outline, everyday analogies, target duration, Color Bible,
     local vs. web asset plan, clarifying questions, and upfront USD cost estimate for
     human approval BEFORE invoking ANY paid media tool — **UNLESS** the user explicitly
     passes `--auto-approve` or explicitly writes `"skip plan confirmation"`.
   - Iterate cleanly on user feedback/revisions (re-calling `sb_save_plan`) until the
     user explicitly approves.
6. **Produce All Chapters (User-Decided Orchestration)**:
   - Execute each chapter following `storyboard-scene-producer` + `storyboard-liveliness-coder`.
   - Run chapters sequentially directly by default, OR if the user/developer requests
     parallel execution, invoke `run_workflow` with
     `plugins/storyboard-studio/workflows/produce_chapters.py` (batches of 2, `model="inherit"`).
   - Verify every chapter checkpoints cleanly via `sb_checkpoint_scene`.
7. **Compose `$0.00` Chapter-Reactive Musical Soundtrack & Assemble Master (100% Completeness Gate)**:
   - Confirm ALL planned chapters have `status="completed"` in `manifest.json`.
   - If any chapter failed, run a ref-free recovery pass (`skip_web_refs=true`) before
     assembly. **Never** call `sb_assemble_master` with missing chapters unless the user
     explicitly approves `allow_partial_assembly=true`.
   - Follow `storyboard-music-composer` (`SKILL.md`) to design a warm, chapter-reactive
     musical `score_spec` matching each chapter's `music_mood` and render it at **`$0.00`**
     via `sb_render_procedural_music(run_dir, score_spec, duration_sec)` (keep Lyria BGM
     OFF by default!).
   - Call `sb_assemble_master(run_dir, procedural_music_path=...)` to stitch chapters with
     `fadewhite` breaths, `$0.00` sidechain-ducked code-composed musical soundtrack +
     Studio SFX, dynamic SVG intro/outro, final `gemini-transcribe-1` WAV alignment,
     deferred timed `<svg>` callout compositing (from `svg_overlays.json` + `overlays/<lang>/`
     while keeping `master_clean.mp4` 100% callout-free!), WCAG AAA HarfBuzz subtitles,
     and preserved `master_clean.mp4` + `transcript.json` + `svg_overlays.json`.
8. **Mandatory Audit, Visual Keyframe QA & Exact Cost Report**:
   - Call `sb_audit_video(run_dir, video_path)` (`ffprobe`, `volumedetect`, OpenCV motion %,
     and extracted keyframes).
   - Inspect extracted keyframes natively via `read_file(MediaResolution="high")` to verify
     crisp art, zero subtitle collisions, zero frozen holds, and readable post-video SVGs.
   - Call `sb_get_cost_report(run_dir)` and report exact `total_cost_usd`, `usd_per_minute`,
     and modality breakdown from `cost_report.json`.
