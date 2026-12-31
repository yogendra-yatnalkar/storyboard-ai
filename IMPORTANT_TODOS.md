# IMPORTANT TODOs — Completed Milestones & Active Tracking

> **Last Updated**: 2026-12-31 (RV7 Sprint Complete)
> **Status**: **ALL Priorities 1–3 and ALL 5 RV7 Enhancements `[DONE]`!** (Remaining future research items tracked cleanly in [`TODO_BACKLOG.md`](TODO_BACKLOG.md).)

---

## Priority 1 — Crisp Native-720p Vector Typography (Zero Text Inside ImageGen + Post-Omni `<svg>` Compositing) — **`[DONE]`** (RV3 / RV4 / RV7)

- **Zero-Text Art Enforced**: `image_gen.zero_text_in_image_gen: true` keeps `2x2` full-bleed `16:9` grids 100% free of raster lettering (`tools/grid_panel_tool.py`).
- **Post-Video Native `1280×720` `<svg>` Rendering**: Pure-vector `PyMuPDF` + HarfBuzz RGBA callouts composited after Omni upsampling (`tools/text_overlay_tool.py`).
- **RV7 Deferred Multilingual Overlays**: `image_gen.defer_svg_to_master: true` keeps `master_clean.mp4` 100% callout-free, persists `svg_overlays.json` + `overlays/<lang>/`, and swaps target-language SVGs cleanly during translation.

---

## Priority 2 — Antigravity (AGY)-Native Harness Mode — **`[DONE]`** (RV5 / RV6 / RV7)

- Shipped official Antigravity plugin bundle **`plugins/storyboard-studio/` (v1.2.0)** with **5 progressive-disclosure skills**, **21 strictly non-LLM Stdio MCP tools** (`storyboard-agent/mcp_server.py` + `tool_cli.py`), `<50ms` `PreToolUse` safety/budget guard (`hooks/pre_media_guard.py`), workspace registration (`.agents/plugins.json`), and global installer (`scripts/install_agy_plugin.py`).
- Verified live on full 8-chapter Humanized USD-to-INR Documentary at **`$1.0178` (`$0.1281/min`, `$0.0000` LLM, `$0.0000` ImageGen, `$0.0000` Lyria)** — **3.15× cheaper/min than RV4**!

---

## Priority 3 — Telemetry Cost Fixes & Reusable BGM Library — **`[DONE]`** (RV4 / RV6 / RV7)

1. **SAM 3 Group Identifier Token Cap (`tools/segmentation_tool.py`) — `[DONE]`**: Capped `gemini-4-helium` to `thinking_level="minimal"`, `max_output_tokens=512`, JSON mode, plus zero-LLM `segment_panel_with_groups` for AGY mode.
2. **`[BACKLOG-05]` Persistent Reusable BGM Library (`assets/bgm_library/`) — `[DONE]`**: Implemented `load_bgm_library`, `save_track_to_bgm_library`, `choose_matching_library_track`, and `select_or_generate_bgm` (`bgm.library_mode: "reuse_or_generate"`) in `tools/bgm_tool.py`, wired across `adk_tools.py`, `director_agent.py`, and `media_gateway.py` — alongside `$0.00` Pure-NumPy organic procedural music (`tools/music_primitives.py`) enabled by default!

---

## RV7 Enhancements (User Feedback — 2026-12-31) — **`[ALL 5 DONE]`**

1. **`[DONE]` Text-Free `master_clean.mp4` + Reusable `svg_overlays.json` for Multilingual On-Screen Callout Translation**:
   - Implemented `composite_timed_svg_overlays`, `save_svg_overlays_manifest`, `load_svg_overlays_manifest` (`tools/text_overlay_tool.py`), `image_gen.defer_svg_to_master: true`, and swappable target-language SVG overlays in `sb_assemble_master`, `sb_translate_video`, `director_agent.py`, and `translation_agent.py`.
2. **`[DONE]` Word-Pop Color Highlighting in Translated Videos (`subtitles.translated_word_pop: true`)**:
   - Runs 1 `gemini-transcribe-1` pass on `translated_audio_<lang>.wav` (with clean fallback to proportional chunked cues) for frame-accurate WCAG AAA color-pop highlighting in Hindi/Marathi/translated dubs.
3. **`[DONE]` Target Duration & Deep-Causality Story Prompting + Strict HITL Gate**:
   - Added auto-duration sizing (±15% at calm `112 WPM`), **"Close Every 'Why Not?' Causal Loop"** trade-off rule, and explicit HITL confirmation gate across `story_architect.py`, `rules/AGENTS.md`, and `skills/storyboard-director/SKILL.md`.
4. **`[DONE]` Web Studio UI → Antigravity (AGY) Auto-Detected Bridge**:
   - Added documented local `ConversationService` bridge (`web/agy_bridge.py`), `GET /api/harness/status`, `POST /api/runs` `harness: "adk" | "agy"`, and auto-detected Web UI Harness Selector (shown ONLY when Antigravity is reachable; hidden cleanly otherwise; verified with offline unit + headless Chrome Playwright E2E tests).
5. **`[DONE]` Verbatim Autobiography / Monologue Mode Verification & Updated Docs/Dependencies**:
   - Added offline integration verification for `script_editable=False` + `audio_locked=True` verbatim preservation and adaptive draw timing (`tests/integration/test_rv7_verbatim_and_overlays.py`), refreshed `requirements.txt`, and rewrote root `README.md` for RV7.
