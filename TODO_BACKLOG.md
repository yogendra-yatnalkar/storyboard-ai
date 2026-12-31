# Storyboard AI v2 — Engineering Backlog

Tracks future R&D enhancements alongside completed backlog milestones. Frozen directories (`sam3-hosting/`, `genai-pipeline/`) remain untouched unless explicitly prioritized.

---

## Completed Backlog Items

### ~~BACKLOG-04~~ **`[DONE — RV6]`**: Multi-Speaker / Dialogue TTS & Character Voice Casting
- **Shipped**: Single-pass `gemini-3.8-flash-tts` dual-voice synthesis (`MultiSpeakerVoiceConfig`: `Host` = `Sulafat`, `CoHost` = `Puck`) with per-beat `SpeechMetadata(speaker, style)` and calm `0.88x` speaking rate across `tools/tts_tool.py`, `agents/story_architect.py`, `agents/scene_producer.py`, `core/media_gateway.py` (`sb_tts_and_align_scene` & `sb_translate_video`), Web Studio UI (`enable_dual_voice`), and `storyboard-studio` skills. Verified live in English + Hindi dubs!

### ~~BACKLOG-05~~ **`[DONE — RV7]`**: Persistent Reusable BGM Library (`assets/bgm_library/`) & Reuse-vs-Generate Decision
- **Shipped**: Added `bgm.library_mode` (`"reuse_or_generate" | "library_only" | "always_generate"`), `BgmSelectionResult`, `load_bgm_library`, `save_track_to_bgm_library`, `choose_matching_library_track`, and `select_or_generate_bgm` in `tools/bgm_tool.py`, wired into `tools/adk_tools.py`, `agents/director_agent.py`, and `core/media_gateway.py` — complementing the `$0.00` pure-NumPy organic music engine (`tools/music_primitives.py`, ON by default).

### ~~BACKLOG-06~~ **`[DONE — RV5/RV6/RV7]`**: Antigravity (AGY)-Native Harness Mode (`storyboard-studio` Plugin)
- **Shipped**: Official Antigravity plugin bundle (`plugins/storyboard-studio/` v1.2.0), 21 strictly non-LLM Stdio FastMCP tools (`storyboard-agent/mcp_server.py`) + JSON CLI mirror (`tool_cli.py`), 5 progressive-disclosure skills, `<50ms` `PreToolUse` safety/budget guard, global installer (`scripts/install_agy_plugin.py`), AND auto-detected Web Studio UI → Antigravity bridge (`web/agy_bridge.py`). Verified live at **`$0.1281/min`** (**3.15× cheaper than RV4**, `$0.0000` LLM spend)!

---

## Remaining Future Research Backlog

### BACKLOG-01: SAM 3 Server-Side `/predict_batch` Endpoint Upgrade
- **Area**: `sam3-hosting/sam3/server.py` (currently frozen)
- **Motivation**: Today each coarse semantic drawing group requires an independent HTTP `/predict` call, recomputing SAM 3's image encoder embeddings on the Cloud Run L4 GPU for every prompt on the same panel.
- **Proposed Upgrade**: Add `POST /predict_batch` accepting one image upload plus a JSON list of text prompts (`prompts: list[str]`), encoding image features once per panel and decoding all masks in a single GPU forward pass.
- **Expected Impact**: ~3x–4x lower SAM 3 Cloud Run GPU latency and ~60–75% reduction in Cloud Run GPU seconds per video.
- **Current Mitigation**: Client-side optimization in `storyboard-agent/tools/segmentation_tool.py` (3–5 coarse semantic groups, 768px JPEG upload, 45-min cached ID token, pooled HTTP session + `ThreadPoolExecutor(3)`).

---

### BACKLOG-02: `gemini-nano-banana-3` Native `SVG_LAYERING` Layer Decomposition
- **Area**: `storyboard-agent/tools/image_gen_tool.py`, `storyboard-agent/tools/draw_animation.py`
- **Motivation**: `gemini-nano-banana-3` supports native layer decomposition and `SVG_LAYERING` outputs that separate foreground characters, props, and backgrounds into clean editable vector/alpha layers.
- **Proposed Upgrade**: Explore generating native layered SVG/alpha bundles per panel so hand-drawing animation can animate layers directly without SAM 3 round-trips.
- **Dependencies**: Empirical stability validation across `2x2` full-bleed `16:9` storyboard grids.

---

### BACKLOG-03: Experimental `vtracer` Full-Panel Raster-to-Vector Pipeline
- **Area**: `storyboard-agent/tools/text_overlay_tool.py`, `storyboard-agent/tools/draw_animation.py`
- **Motivation**: Converting crisp whiteboard panels into clean vector SVG paths via `vtracer` enables resolution-independent zoom/pan (Ken Burns without pixelation) and native stroke-dashoffset animation.
- **Proposed Upgrade**: Benchmark `vtracer` stroke fidelity, color quantization on selective-color whiteboard panels, and Cairo/Resvg rasterization speed on Cloud Run CPU containers.
