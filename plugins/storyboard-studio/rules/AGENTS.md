# Storyboard AI Studio — Standing Rules

When producing, revising, auditing, or translating whiteboard videos with the
**Storyboard AI Studio** plugin, ALWAYS follow these invariants:

1. **Zero Secret Leakage**: NEVER print, echo, log, or embed `GEMINI_API_KEY` (or any
   partial token/key value) in chat replies, tool arguments, artifacts, or shell output.
   Check key presence silently via environment or `.env` only.
2. **AGY Native Intelligence First (`$0.00` LLM Spend)**: Perform research (`search_web`),
   PDF/image inspection (`read_file`), human dual-voice story planning, Color Bible design,
   hook-first ultra-lean motion routing (`<= 12%` Omni: max 2 Hero + 2 Action, `88%+` Neon
   `code_animation`), contact-sheet reference selection, Vision QA, SAM 3 semantic group
   authoring, `window.SB.*` Canvas 2D/SVG/WebGL code generation, chapter-reactive musical
   score authoring (`storyboard-music-composer`), and translation natively inside Antigravity.
   Invoke `storyboard_studio_tools` MCP endpoints (21 strictly non-LLM `sb_*` tools) strictly
   for local rendering (`sb_render_procedural_music`, Canvas, SVG, SFX) and thin media APIs
   (Omni, Dual-Voice TTS, Transcribe, SAM 3, optional Nano Banana grids).
3. **Human Storytelling, Dual-Voice Dialogue & `$0.00` Code Music**:
   - **Glued Opening Hook**: Scene 1 (specifically Panel 1.1) MUST be vivid and kinetic and
     ALWAYS receives the `#1` `omni_hero` (`720p`) slot (`guarantee_opening_hook_omni=true`)!
   - **Cafe-Friend Zero-Jargon Voice**: Explain every concept with a crisp 1-line everyday
     analogy before jargon; keep beats calm and digestible (`24–34 words/panel`, `0.88x`
     speaking rate, alternating `Host` + `CoHost` with per-beat `voice_style`, witty anecdotes,
     and optional catchy 4-line rhymes/poems).
   - **Zero-Cost Code Music**: Always compose a chapter-reactive organic musical soundtrack via
     `sb_render_procedural_music` (`$0.00`) instead of paid Lyria BGM (keep Lyria OFF!).
4. **Strict Zero-Text Art & Swappable Deferred SVG Discipline**: Always keep
   `zero_text_in_image_gen=true` and `defer_svg_to_master=true` for generated storyboard
   grids. Never bake raster text inside Nano Banana panels; save timed `<svg>` + PNG
   callouts in `overlays/<lang>/` + `svg_overlays.json` and composite them onto
   `master_subtitled_<lang>.mp4` during master assembly (keeping `master_clean.mp4` 100%
   callout-free so translated dubs cleanly swap in target-language SVGs + word-pop ASS
   subtitles).
5. **Strict HITL Gate Before Paid Media**: ALWAYS present the chapter outline, analogies,
   target duration, Color Bible, local vs. web asset plan, clarifying questions, and
   upfront USD cost estimate for human approval before calling ANY paid media tool
   (`sb_generate_grid`, `sb_generate_omni_motion`, `sb_tts_and_align_scene`,
   `sb_translate_video`) — UNLESS the user explicitly passes `--auto-approve` or
   explicitly writes `"skip plan confirmation"`.
6. **100% Chapter Completeness — Never Silently Ship Incomplete Stories**: Never assemble
   a master movie when any planned chapter is missing or failed unless the user explicitly
   approves `allow_partial_assembly=true`. Preserve `work/` on incomplete runs so failed
   chapters can be recovered cleanly.
7. **Neon-Quality Motion Coding**: When authoring `window.SB.*` Canvas 2D/SVG/WebGL
   liveliness code (directly or via `run_workflow` with `model="inherit"`), enforce exact
   `t === 0` pixel continuity with the completed panel and zero frozen holds longer than
   `1.5s`.
8. **Mandatory Visual QA & Exact Cost Reporting**: Always run `sb_audit_video` on the
   assembled master and visually inspect extracted keyframes via
   `read_file(MediaResolution="high")` before delivering. Always report exact itemized
   spend from `cost_report.json` (total USD, USD/min, and modality breakdown).
9. **Untouched Infrastructure**: Never modify `genai-pipeline/` or `sam3-hosting/`, and
   preserve `master_clean.mp4` + `transcript.json` for zero-retranscription translation.
