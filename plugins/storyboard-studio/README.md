# Storyboard AI Studio — Antigravity Plugin

Create full-bleed `16:9` whiteboard documentary and explainer videos directly inside **Antigravity** at a fraction of standalone API cost — keeping all LLM reasoning, web research, Vision QA, contact-sheet reference judging, SAM 3 group prompting, semantic motion routing, `window.SB.*` Canvas 2D/SVG/WebGL coding, and translation **100% native inside Antigravity (`$0.00` LLM spend)**.

---

## Local Zero-Overhead Stdio MCP Lifecycle

The bundled MCP server (`storyboard_studio_tools` → `storyboard-agent/mcp_server.py`) runs **100% locally on your machine** over stdin/stdout pipes:

- **Zero remote hosting, zero open TCP ports, zero always-on daemon.**
- Antigravity spawns `mcp_server.py` automatically only while the plugin is active, and terminates it cleanly on stdin EOF the moment Antigravity exits or the plugin is disabled.
- All 21 `sb_*` tools are **strictly non-LLM** local media/rendering engines (OpenCV, FFmpeg, Playwright Canvas 2D + `window.SB.*`, PyMuPDF SVG, pure-NumPy Studio SFX & organic code-composed musical soundtracks via `sb_render_procedural_music`) plus thin bridges for media APIs Antigravity cannot run natively (`gemini-omni-1.2-flash`, dual-voice `gemini-3.8-flash-tts`, `gemini-transcribe-1`, existing Cloud Run SAM 3, optional `gemini-nano-banana-3` grids, and opt-in `lyria-3.5`).

---

## Included Components

- **5 Progressive-Disclosure Skills** (`skills/`):
  - `storyboard-director`: End-to-end orchestration-agnostic Director, StoryArchitect (human dual-voice `Host`/`CoHost` dialogue, Cafe-Friend zero-jargon analogies, funny anecdotes & optional catchy 4-line rhymes), Color Bible, Hook-First Ultra-Lean MotionDirector (`<= 12%` Omni, Scene 1 opening hook guaranteed `720p` Hero), HITL gate, `$0.00` musical soundtrack integration, 100% completeness assembly, and Visual QA runbook.
  - `storyboard-scene-producer`: Per-chapter execution runbook covering `$0` contact-sheet reference selection, dual-path grid generation (`image-generator` `$0` native OR `sb_generate_grid` with ref-drop retry), high-res Vision QA, post-video 720p SVG callouts, single-pass dual-voice per-beat modulated TTS (`beat_speakers`, `beat_styles`, `speaking_rate=0.88`), Omni/Code motion, and scene assembly.
  - `storyboard-liveliness-coder`: Bespoke `window.SB.*` Canvas 2D / SVG / Chart / SAM-layer / WebGL2 motion coding (`t === 0` identity rule + 1-turn self-repair loop).
  - `storyboard-music-composer`: Zero-API-cost chapter-reactive organic musical score authoring (Karplus-Strong plucked strings, warm felt/Rhodes chords, upright bass/cello pad, soft brushed percussion) rendered via `sb_render_procedural_music` (`$0.00`) — replaces paid Lyria BGM!
  - `storyboard-translator`: Zero-LLM-cost multi-language dubbing & HarfBuzz Unicode subtitling reusing `transcript.json` and `master_clean.mp4`.
- **Standing Rules (`rules/AGENTS.md`)**: Credential safety, zero-text art, HITL before paid media, no silent incomplete stories, mandatory visual keyframe QA, exact `cost_report.json` reporting.
- **Safety & Budget Hook (`hooks.json` + `hooks/pre_media_guard.py`)**: `<50ms` `PreToolUse` check silently confirming `GEMINI_API_KEY` presence and enforcing hard budget caps (`enforce_hard_cap: true`) before paid media calls.
- **Optional Workflow (`workflows/produce_chapters.py`)**: Decoupled `run_workflow` template fanning out chapters in batches of 2 (pinning code-motion authoring to Neon via `model="inherit"`).

---

## Setup & Installation

### 1. Workspace Discovery (Automatic)
This repository ships `.agents/plugins.json`, so opening this workspace in Antigravity automatically discovers `plugins/storyboard-studio`.

### 2. Global Installation (Use from Any Workspace)
Install/sync the plugin into `~/.gemini/config/plugins/storyboard-studio/` with resolved absolute local paths (never modifies `~/.gemini/config/config.json`):

```powershell
& "$env:USERPROFILE\miniconda3\python.exe" scripts/install_agy_plugin.py
& "$env:USERPROFILE\miniconda3\python.exe" scripts/install_agy_plugin.py --check
```

### 3. Credentials
Set `GEMINI_API_KEY` in your workspace `.env` or `~/.env`. The plugin's hook and MCP server verify key presence silently and never print secret values.
