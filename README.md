# Storyboard AI Studio v2 (RV7)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Google ADK 2.11.0](https://img.shields.io/badge/Google%20ADK-2.11.0-orange.svg)](https://github.com/google/adk)
[![Google GenAI SDK](https://img.shields.io/badge/google--genai-2.31.0-green.svg)](https://github.com/googleapis/python-genai)
[![Antigravity Plugin v1.2.0](https://img.shields.io/badge/Antigravity%20Plugin-storyboard--studio%20v1.2.0-10b981.svg)](plugins/storyboard-studio/plugin.json)

A **Dual-Harness Multi-Agent Whiteboard Documentary & Explainer Studio** that transforms any topic, PDF/DOCX brief, photo folder, verbatim script, or audio voiceover into a full-bleed `1280×720 @ 24fps` animated, dual-voice narrated, organically scored, and multilingual subtitled video — running either **Standalone via Google ADK 2.11** or **Natively inside Antigravity (`$0.00` LLM spend)** with one shared media core.

---

## Dual-Harness Architecture (Zero Code Duplication)

```mermaid
flowchart TD
    subgraph SharedCore ["Shared Media & Governance Core (Single Source of Truth)"]
        CORE["storyboard-agent/core/<br/>Config • PricingRegistry • RunCostLedger • Manifest • Ingestion • 21-Tool MediaGateway"]
        TOOLS["storyboard-agent/tools/<br/>2x2 Grid/Slicer • SAM 3 • Ink-Stroke Draw • Omni • Canvas SB.* • Deferred SVG • Dual-Voice TTS • Pure-NumPy Music • Studio SFX • HarfBuzz Word-Pop"]
    end

    subgraph Harness1 ["Harness 1: Standalone ADK (CLI / Web / Cloud Run)"]
        ADK["main.py • agents/ (Director, StoryArchitect, MotionDirector, SceneProducer, LivelinessAgent, MusicComposer, TranslationAgent)"]
    end

    subgraph Harness2 ["Harness 2: Official Antigravity Plugin (storyboard-studio v1.2.0)"]
        AGY["Antigravity Native Intelligence ($0.00 LLM Spend)<br/>5 Progressive Skills • rules/AGENTS.md • PreToolUse Guard • Optional run_workflow"]
        MCP["100% Local On-Demand Stdio FastMCP Server (storyboard-agent/mcp_server.py)<br/>21 Strictly Non-LLM sb_* Tools + tool_cli.py Mirror"]
        AGY --> MCP
    end

    subgraph WebStudio ["Web Studio UI (web/server.py + web/agy_bridge.py)"]
        UI["FastAPI + SSE Live Console • Dual Asset Upload/Folder Scan • HITL Revision Gate • Itemized Cost Drawer • Auto-Detected AGY / ADK Harness Selector"]
    end

    ADK --> CORE
    ADK --> TOOLS
    MCP --> CORE
    MCP --> TOOLS
    UI --> ADK
    UI -. "Local ConversationService (when AGY active)" .-> AGY
```

---

## Key Capabilities (RV7)

1. **Dual-Voice Human Storytelling (`Host` + `CoHost`)**:
   - Single-pass `gemini-3.8-flash-tts` synthesis using `MultiSpeakerVoiceConfig` (`Host` = `Sulafat`, `CoHost` = `Puck`) + per-beat `SpeechMetadata(speaker, style)` at a calm `0.88x` pace (`112 WPM`, `24–34` conversational words/panel).
   - **Zero-Jargon "Cafe Friend" Rule**: Every complex concept starts with a crisp 1-line everyday analogy; closes every *"Why Not?"* causal trade-off loop; mixes funny anecdotes, natural banter, and optional catchy 4-line rhymes.
   - **Strict Verbatim & Audio-Locked Modes**: Preserves user autobiographies/monologues word-for-word (`script_editable=false`) and aligns visuals cleanly to user voiceovers (`audio_locked=true`).
2. **`$0.00` Organic Pure-NumPy Musical Soundtracks & Studio SFX**:
   - Synthesizes genuinely warm stereo `44.1 kHz` acoustic/lo-fi background scores purely in NumPy (`tools/music_primitives.py`) — Karplus-Strong plucked acoustic guitar/harp/pizzicato, warm felt/Rhodes chords, upright bass/cello pads, lo-fi brushed shaker, and warm stereo hall reverb (`<= -1.5 dBFS`, 0 clipping) across 5 calibrated mood presets (`playful_anecdote`, `curious_explainer`, `dramatic_tension`, `warm_uplifting`, `rhythmic_poem`).
   - Automatically sidechain-ducks beneath narration at `-22 dB` alongside `$0.00` procedural Studio SFX (marker Foley, whooshes, callout pops, chapter swells). Optional Lyria BGM (`lyria-3.5`) stays OFF by default and supports reusable `assets/bgm_library/` catalog matching (`BACKLOG-05`).
3. **Hook-First Ultra-Lean Selective Omni (`<= 12%`) + Neon `window.SB.*` Canvas Animations (`88%+`)**:
   - **Hard Opening-Hook Guarantee (`guarantee_opening_hook_omni: true`)**: Scene 1's opening action hook ALWAYS gets the `#1` `720p` `gemini-omni-1.2-flash` hero slot so viewers stay glued in the first 5 seconds.
   - Remaining `88%–92%+` of panels run bespoke deterministic HTML5 Canvas 2D / SVG Path / Data Chart / SAM 3 RGBA-layer / WebGL2 motion scripts (`window.SB.*`, 21 primitives, exact `t === 0` pixel continuity, zero static holds `> 1.5s`).
4. **Swappable Multilingual `<svg>` Overlays & Translated Word-Pop Subtitles**:
   - `image_gen.zero_text_in_image_gen: true` keeps generated artwork 100% text-free (zero `360p` text blur).
   - `image_gen.defer_svg_to_master: true` keeps `master_clean.mp4` 100% callout-free and saves timed `svg_overlays.json` + `overlays/<lang>/` so `sb_translate_video` / `TranslationAgent` can swap in crisp Devanagari/target-language vector `<svg>` callouts AND color-pop HarfBuzz Unicode subtitles (`subtitles.translated_word_pop: true`) in one pass!
5. **Web Studio UI with Live Antigravity Auto-Detection**:
   - Automatically probes the documented local Antigravity `ConversationService` (`GET /api/harness/status`).
   - **Only shows the `Standalone ADK` vs `Antigravity AGY ($0 LLM)` selector when Antigravity is reachable**; stays cleanly hidden in standalone/Cloud Run deployments.
   - Includes drag-and-drop multi-file uploads (images, PDF, DOCX, audio, video), localhost folder scanner, multi-turn HITL plan review/revision, read-only past run inspector, live itemized cost drawer, and one-click multilingual translation.
6. **Zero Silent Incomplete Stories & Exact Itemized Cost Telemetry**:
   - Automatic `.webp`/RGBA/CMYK → RGB `.png` normalization, ref-drop grid retry, failed-chapter sequential recovery, and strict completeness gating (`allow_partial_assembly=false`) preserving `work/` + `main.py resume` on any failure.
   - Live pricing registry + per-run `RunCostLedger` writing `cost_report.json` by scene, agent, and modality, guarded by optional hard USD caps.

---

## Verified Real-Run Cost & Quality Benchmarks

Head-to-head real production runs on *"How Currency Exchange Rates Are Decided (USD to INR)"*:

| Metric | RV4 Standalone ADK | RV5 AGY-Native | **RV6 AGY-Native Humanized (English)** | **RV6 + Hindi Dub (Combined)** |
| :--- | ---: | ---: | ---: | ---: |
| **Chapters Completed** | 9 / 10 (Ch 2 skipped) | 10 / 10 (40 panels) | **8 / 8 (32 panels, 0 JS errors)** | **8 / 8 English + Hindi** |
| **Runtime** | `12m 20s` | `12m 40s` | **`7m 57s`** (`476.9s`) | **`7m 57s` EN + `8m 01s` HI** |
| **Total API Cost** | `$4.9679` | `$2.4329` | **`$1.0178`** | **`$1.1291`** (`+$0.1113` HI dub) |
| **Cost / Minute** | `$0.4029 / min` | `$0.1921 / min` | **`$0.1281 / min`** (**3.15× cheaper!**) | **`$0.0139 / min`** incremental dub |
| **LLM / ImageGen / Lyria** | `~$2.40` / `$0.52` / `$0` | `$0` / `$0.58` / `$0` | **`$0.0000` / `$0.0000` / `$0.0000`** | **`$0.0000` / `$0.0000` / `$0.0000`** |
| **Audio & Motion Audit** | `97.7%` motion | `99.47%` motion | **`99.27%` motion, `0` freezes `>1.5s`, `0.026s` A/V** | **`98.44%` motion, 180 HarfBuzz Devanagari cues** |

---

## Quick Start

### 1. Prerequisites
- **Python 3.10+** (this workspace uses `~/miniconda3/python.exe`)
- **`ffmpeg` & `ffprobe`** on `PATH`
- **Chromium / Chrome** (for offline Playwright Canvas 2D `window.SB.*` rendering)
- **`GEMINI_API_KEY`** in your environment or `.env` file

### 2. Install Dependencies
```powershell
& "$env:USERPROFILE\miniconda3\python.exe" -m pip install -r requirements.txt
```

### 3. Option A — Official Antigravity Plugin (`$0.00` LLM Spend, Recommended)
Workspace discovery works automatically via `.agents/plugins.json`. To install/sync globally across all Antigravity workspaces (with local zero-overhead Stdio MCP — zero remote hosting, zero open ports):

```powershell
& "$env:USERPROFILE\miniconda3\python.exe" scripts/install_agy_plugin.py
& "$env:USERPROFILE\miniconda3\python.exe" scripts/install_agy_plugin.py --check
```

Then ask Antigravity directly:
> *"Create a 3-minute whiteboard explainer video about how UPI instant payments settle in real time."*

### 4. Option B — Interactive Web Studio UI (ADK + Auto-Detected AGY Bridge)
```powershell
& "$env:USERPROFILE\miniconda3\python.exe" run_ui.py
```
Open **http://localhost:8080** in your browser. When launched inside an environment where Antigravity's local server is active (`ANTIGRAVITY_LS_ADDRESS` + `ANTIGRAVITY_CSRF_TOKEN`), the **Execution Harness Selector (`Standalone ADK` vs `Antigravity AGY ($0 LLM)`)** appears automatically.

### 5. Option C — Standalone ADK CLI
```powershell
# Create a new video (interactive HITL confirmation before paid media)
& "$env:USERPROFILE\miniconda3\python.exe" storyboard-agent/main.py create "How UPI Instant Payments Work"

# Resume an interrupted/incomplete run from its checkpoint manifest
& "$env:USERPROFILE\miniconda3\python.exe" storyboard-agent/main.py resume --run-dir output/<run-folder>

# Translate an existing run into Hindi/Marathi (swaps SVGs + word-pop Unicode subtitles)
& "$env:USERPROFILE\miniconda3\python.exe" storyboard-agent/main.py translate --run-dir output/<run-folder> --target-language hindi
```

### 6. Cloud Run Deployment
```bash
gcloud run deploy storyboard-ai-studio \
  --source . \
  --region us-central1 \
  --set-env-vars GEMINI_API_KEY="your-gemini-api-key" \
  --allow-unauthenticated
```
`Dockerfile` pre-installs `ffmpeg`, Chromium (`PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH=/usr/bin/chromium`), and Noto/DejaVu Unicode fonts (`fonts-noto-core`, `fonts-noto-extra`, `fonts-dejavu-core`) for crisp Indic/Devanagari & global subtitle shaping.

---

## Configuration Reference (`config/storyboard.yaml`)

All settings live in `config/storyboard.yaml` with typed Pydantic validation (`storyboard-agent/core/config.py`) and environment-variable overrides:

| Section | Key | RV7 Default | Description |
| :--- | :--- | :--- | :--- |
| `image_gen` | `grid_layout` / `zero_text_in_image_gen` / `defer_svg_to_master` | `"2x2"` / `true` / `true` | Full-bleed `16:9` text-free panels; callouts deferred to `overlays/<lang>/` + `svg_overlays.json` |
| `video_gen` | `max_omni_ratio` / `max_hero_clips_per_video` / `guarantee_opening_hook_omni` | `0.12` / `2` / `true` | Hook-first ultra-lean Omni (`720p` hero + `360p` action); `88%+` routed to Neon `Liveliness` |
| `liveliness` | `model` / `thinking_level` / `max_static_hold_sec` | `"gemini-4-neon"` / `"medium"` / `1.5` | Deterministic `window.SB.*` Canvas 2D / SVG / WebGL2 motion |
| `tts` | `dual_voice_enabled` / `voice` / `secondary_voice` / `speaking_rate` | `true` / `"Sulafat"` / `"Puck"` / `0.88` | Single-pass dual-voice `Host`/`CoHost` dialogue at calm `112 WPM` |
| `bgm` | `enabled` / `procedural_music_enabled` / `library_mode` | `false` / `true` / `"reuse_or_generate"` | `$0.00` pure-NumPy organic music default ON; Lyria OFF by default with reusable catalog |
| `subtitles` | `word_pop_enabled` / `translated_word_pop` | `true` / `true` | WCAG AAA HarfBuzz word-pop highlighting for English & translated dubs |
| `budget` | `warn_at_usd` / `max_run_usd` / `enforce_hard_cap` | `3.00` / `8.00` / `false` | Live spend alerts and optional hard budget cap |

---

## Project Layout

```text
storyboard-ai/
├── config/
│   ├── storyboard.yaml                  # Single source of truth for RV7 defaults
│   └── pricing_snapshot.json            # Offline Gemini/SAM pricing fallback table
├── plugins/storyboard-studio/           # Official Antigravity Plugin (v1.2.0)
│   ├── plugin.json                      # Strict plugin manifest (3 starter prompts)
│   ├── mcp_config.json                  # Local on-demand Stdio MCP config (21 tools)
│   ├── hooks.json + hooks/pre_media_guard.py  # <50ms silent key & budget cap guard
│   ├── rules/AGENTS.md                  # Standing invariants (HITL, zero-text, 100% chapters)
│   ├── workflows/produce_chapters.py    # Optional parallel run_workflow template
│   └── skills/                          # 5 progressive-disclosure skills + references/
│       ├── storyboard-director/
│       ├── storyboard-scene-producer/
│       ├── storyboard-liveliness-coder/
│       ├── storyboard-music-composer/
│       └── storyboard-translator/
├── storyboard-agent/
│   ├── core/                            # Config, Pricing, CostLedger, Manifest, Ingestion, 21-tool MediaGateway
│   ├── agents/                          # ADK 2.11 Director, StoryArchitect, MotionDirector, SceneProducer, Liveliness, MusicComposer, Translator
│   ├── tools/                           # Grid/Slicer, SAM 3, Ink-Stroke Draw, Omni, Canvas SB.*, Deferred SVG, Dual-Voice TTS, Music DSP, SFX
│   ├── mcp_server.py                    # Local Stdio FastMCP server (21 non-LLM sb_* tools)
│   ├── tool_cli.py                      # JSON-in/JSON-out CLI mirror of all 21 tools
│   ├── main.py                          # Standalone ADK CLI (create / resume / translate)
│   └── tests/                           # 100% offline unit, eval & integration suites ($0.00 spend)
├── web/
│   ├── server.py                        # FastAPI REST + SSE studio server
│   ├── runner_service.py                # Per-run ADK & AGY runner orchestration
│   ├── agy_bridge.py                    # Documented local Antigravity ConversationService bridge
│   └── static/                          # Modern Studio UI (index.html, app.js, styles.css)
├── scripts/install_agy_plugin.py        # Global plugin installer & --check verifier
├── Dockerfile                           # Cloud Run container (ffmpeg + Chromium + Noto Indic fonts)
└── requirements.txt                     # Verified RV7 dependencies
```

---

## Testing & Verification (`$0.00` Live Spend)

All automated tests run 100% offline with zero live Gemini API calls:

```powershell
# Full offline unit, eval, and integration suite (incl. headless Chrome Web UI Playwright E2E)
& "$env:USERPROFILE\miniconda3\python.exe" -m pytest storyboard-agent/tests/unit storyboard-agent/tests/evals storyboard-agent/tests/integration -v

# Static quality gate (10.00/10 pylint)
& "$env:USERPROFILE\miniconda3\python.exe" -m pylint --rcfile=.pylintrc web/ storyboard-agent/core/ storyboard-agent/agents/ storyboard-agent/tools/ scripts/install_agy_plugin.py

# Frontend & Motion Primitives JS syntax verification
node --check web/static/app.js
node --check storyboard-agent/tools/motion_primitives.js
```

---

## License

This project is licensed under the Apache License 2.0.
