# IMPORTANT TODOs — Tomorrow Morning's Priority Execution Plan

> **Created**: 2026-12-27  
> **Status**: Priority 1 **IN EXECUTION**; Priority 2 moved to [`TODO_BACKLOG.md`](file:///d:/software-dev/storyboard-ai/TODO_BACKLOG.md) as **`BACKLOG-06 [HIGH PRIORITY]`**; Priority 3 queued.  
> **Git Baseline**: `feature/storyboard-agent` @ `a707a5a` (`updated story board agent v1`, 235/235 offline tests passing, 10.00/10 pylint)

---

## Priority 1 — Crisp Native-720p Vector Typography (Zero Text Inside ImageGen + Post-Omni `<svg>` Compositing) — *[IN EXECUTION]*

### Root Cause Diagnosed From the 5-Minute Marathi Video
Text inside the video looked soft/blurry at several points due to **two compounding causes**:
1. **`360p` Omni Diffusion Destroys Pre-Composited Text**: Both Nano Banana baked text and pre-Omni `<svg>` banners (`चित्रकूटचे तपोवन`, `वात्सल्याचा पाळणा`) were fed *into* `gemini-omni-1.2-flash` at `360p` (`640×360`) where small Devanagari glyphs shrink to ~8–12 px tall, blur during video diffusion, and cannot be restored by `360p → 720p` upscaling.
2. **Baked AI Typography Limits Quality & Translation**: Letting Nano Banana draw text directly inside 2×2 panels mixes lettering into raster artwork, risks Indic glyph artifacts, and prevents `$0` text translation later.

### Execution Plan (Clean Separation of Art vs. Typography)
1. **Strict Zero-Text Rule in `tools/grid_panel_tool.py`**:
   - Instruct `gemini-nano-banana-3` explicitly: **STRICTLY ZERO TEXT, ZERO BANNERS, ZERO LABELS, ZERO WORDS, ZERO LETTERS anywhere inside the illustration** — pure visual whiteboard storytelling art ONLY, leaving clean `#FFFFFF` breathing space in the upper safe zone (`y < 22%`) for callouts.
2. **Run Omni Motion & Hand-Drawing on 100% Text-Free Artwork**:
   - Generate Omni (`360p→720p` or `720p`) and trace `ink_stroke` hand-drawing strictly on pure visual panels (zero text ever passes through `360p` diffusion!).
3. **Post-Omni Native `1280×720` Pure-Vector `<svg>` Compositing (`tools/text_overlay_tool.py` + `tools/media_tools.py` + `agents/scene_producer.py`)**:
   - Let `gemini-4-helium` Vision QA inspect the text-free panel and propose 0–1 high-impact callout in the target language (Marathi/Hindi/English) placed in verified `#FFFFFF` top/side whitespace (`y < 22%`, strictly clear of bottom word-pop subtitles at `y > 82%`).
   - Render the pure-vector `<svg>` callout at **full native `1280×720` RGBA** via `PyMuPDF (fitz)` + HarfBuzz (using the Color Bible `#E68A00` / `#C62828` hexes).
   - **Composite the transparent RGBA `<svg>` layer onto the finalized `1280×720` sub-scene video AFTER Omni upsampling** using FFmpeg `overlay` with a clean `0.25s` fade-in right as the drawing completes!
   - **Result**:
     - **100% razor-sharp native 720p vector typography** (English & Devanagari ligatures crystal clear — zero `360p` blur ever!).
     - **100% translatable at `$0.00`** (re-composite translated `<svg>` PNGs onto `master_clean.mp4` during `TranslationAgent` runs!).

---

## Priority 2 — Antigravity (AGY)-Native Harness Mode — *[MOVED TO `TODO_BACKLOG.md` -> `BACKLOG-06 [HIGH PRIORITY]`]*

> Moved to [`TODO_BACKLOG.md`](file:///d:/software-dev/storyboard-ai/TODO_BACKLOG.md) as **`BACKLOG-06 [HIGH PRIORITY]: Antigravity (AGY)-Native Harness Mode (feature/agy-native-director)`** (includes full capability matrix, 53%–97% cost projections, shared-core `tool_cli.py` plan, and `.agents/skills/storyboard-agy-director/SKILL.md` specification).

---

## Priority 3 — Quick Carry-Over Wins From Tonight's Telemetry (20 Minutes Total)

1. **`$2.09` Instant Cost Fix on Standalone ADK Mode (`tools/segmentation_tool.py`)**:
   - Cap `sam3_group_identifier` (`gemini-4-helium`) with `thinking_level="low"`, `max_output_tokens=256`, and `response_mime_type="application/json"`.
   - Eliminates the runaway ~9,600 tokens/panel (`$2.11` across 27 calls) + 5 JSON parse fallbacks, immediately dropping standalone 5-minute full-Omni ADK videos from **`$6.64` (`$1.31/min`) → `~$4.55` (`$0.90/min`)**!
2. **Implement `[BACKLOG-05]` Persistent Reusable BGM Library (`assets/bgm_library/`)**:
   - Wire `assets/bgm_library/library.json` (already seeded with our paid `indian_classical_bansuri_tanpura_devotional.mp3`) + `select_or_generate_bgm(...)` so both Standalone ADK mode and AGY-Native mode reuse matching tracks for `$0.00` and auto-archive every new Lyria generation.
