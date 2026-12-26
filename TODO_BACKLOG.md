# Storyboard AI v2 — Deferred Engineering Backlog

Items intentionally scoped out of RV1 to protect quality, velocity, and frozen directory invariants (`sam3-hosting/`, `genai-pipeline/`).

---

## BACKLOG-01: SAM 3 Server-Side `/predict_batch` Endpoint Upgrade
- **Area**: `sam3-hosting/sam3/server.py` (frozen in RV1)
- **Motivation**: Today each coarse semantic drawing group requires an independent HTTP `/predict` call, recomputing SAM 3's image encoder embeddings on the Cloud Run L4 GPU for every prompt on the same panel.
- **Proposed Upgrade**: Add `POST /predict_batch` accepting one image upload plus a JSON list of text prompts (`prompts: list[str]`), encoding image features once per panel and decoding all masks in a single GPU forward pass.
- **Expected Impact**: ~3x–4x lower SAM 3 Cloud Run GPU latency and ~60–75% reduction in Cloud Run GPU seconds per video.
- **RV1 Mitigation**: Client-side optimization in `storyboard-agent/tools/segmentation_tool.py` (3–5 coarse semantic groups, 768px JPEG upload, 45-min cached ID token, pooled HTTP session + `ThreadPoolExecutor(3)`).

---

## BACKLOG-02: `gemini-nano-banana-3` Native `SVG_LAYERING` Layer Decomposition
- **Area**: `storyboard-agent/tools/image_gen_tool.py`, `storyboard-agent/tools/draw_animation.py`
- **Motivation**: `gemini-nano-banana-3` supports native layer decomposition and `SVG_LAYERING` outputs that separate foreground characters, props, callout text, and backgrounds into clean editable vector/alpha layers.
- **Proposed Upgrade**: Explore generating native layered SVG/alpha bundles per panel so hand-drawing animation can animate layers directly without SAM 3 round-trips and edit typography non-destructively.
- **Dependencies**: Empirical stability validation across 3x2 16:9 storyboard grids and Indic Unicode font embedding in SVG layers.

---

## BACKLOG-03: Experimental `vtracer` Full-Panel Raster-to-Vector Pipeline
- **Area**: `storyboard-agent/tools/text_overlay_tool.py`, `storyboard-agent/tools/draw_animation.py`
- **Motivation**: Converting crisp whiteboard panels into clean vector SVG paths via `vtracer` enables resolution-independent zoom/pan (Ken Burns without pixelation), crisp SVG `<text>` callouts, and native stroke-dashoffset animation.
- **Proposed Upgrade**: Benchmark `vtracer` stroke fidelity, color quantization on selective-color whiteboard panels, and Cairo/Resvg rasterization speed on Cloud Run CPU containers.

---

## BACKLOG-04: Multi-Speaker / Dialogue TTS & Character Voice Casting
- **Area**: `storyboard-agent/tools/tts_tool.py`, `storyboard-agent/agents/story_architect.py`
- **Motivation**: Documentary stories, dialogues, and dramatic scenes benefit from distinct character voices (narrator + named speakers) rather than a single narration voice.
- **Proposed Upgrade**: Leverage `gemini-3.8-flash-tts` multi-speaker synthesis and speaker-diarized `transcript.json` segments so `StoryArchitectAgent` can cast distinct voice presets per character and preserve speaker tags through `TranslationAgent`.

---

## BACKLOG-05: Persistent Reusable BGM Library (`assets/bgm_library/`) & Agentic Reuse-vs-Generate Decision
- **Area**: `assets/bgm_library/`, `config/storyboard.yaml`, `storyboard-agent/core/config.py`, `storyboard-agent/tools/bgm_tool.py`, `storyboard-agent/tools/adk_tools.py`, `storyboard-agent/agents/director_agent.py`
- **Motivation**: Each new `lyria-3.5` background track costs `$0.08` flat. Preserving every generated BGM track in a tagged local catalog (`assets/bgm_library/library.json`) lets future storyboard runs reuse an existing mood/culture/tempo-matched instrumental at **`$0.00`** instead of regenerating, while automatically archiving any newly synthesized track when a fresh musical mood is genuinely needed.
- **Pre-Seeded Asset Preserved**: `assets/bgm_library/indian_classical_bansuri_tanpura_devotional.mp3` (copied from paid RV3 `lyria-3.5` bansuri flute & tanpura track, `176.33s`).
- **Proposed Design**:
  1. Add `bgm.library_dir: "assets/bgm_library"` and `bgm.library_mode: "reuse_or_generate" | "library_only" | "always_generate"` to `BgmConfig`.
  2. Maintain `assets/bgm_library/library.json` (`version`, `tracks[]` with `id`, `filename`, `title`, `mood_prompt`, `tags[]`, `instruments[]`, `culture`, `tempo`, `duration_sec`, `model_id`, `created_at`).
  3. Add `load_bgm_library`, `save_track_to_bgm_library`, `choose_matching_library_track` (`gemini-4-helium` semantic match with deterministic offline tag-scoring fallback), and `select_or_generate_bgm` returning `BgmSelectionResult(audio_path, source, track_id, reasoning, duration_sec)`.
  4. Wire `select_or_generate_bgm` into `tools/adk_tools.py:generate_and_mix_bgm` and `agents/director_agent.py:assemble_master_movie`, recording `bgm_source` (`library_reused` vs `lyria_generated`) and `bgm_track_id` in `manifest.json`.
