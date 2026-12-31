---
name: storyboard-liveliness-coder
description: >-
  Author deterministic HTML5 Canvas 2D, SVG Path, animated Data Chart, SAM RGBA layer,
  and WebGL2 motion scripts using the offline window.SB Motion Primitives Toolkit. Use
  when animating code_animation sub-scenes or filling post-Omni audio gaps (>1.5s)
  with zero jump cuts and zero static frames.
---

# Storyboard Liveliness Coder (`window.SB.*` Motion Engine)

Write compact (`30–65` lines), strictly deterministic, zero-network JavaScript defining
`function renderFrame(ctx, t, duration, assets, SB)` that brings a completed `1280x720`
whiteboard panel to life for exact `duration` seconds at `24fps`.

Read the exact API signatures before authoring scripts:
- Complete `window.SB.*` toolkit reference: [motion_primitives_api.md](./references/motion_primitives_api.md)

## Non-Negotiable Coding Invariants

1. **Exact `t === 0` Pixel Continuity (Zero Jump Cut!)**:
   - The sandbox already clears the canvas to `#FFFFFF` and draws `assets.panel` before
     invoking `renderFrame`.
   - At `t === 0`, the output MUST match `assets.panel` pixel-for-pixel:
     - Camera zoom = `1.0`, pan = `(0, 0)`.
     - All `SB.drawLayer*` transforms start at exact identity (`ramp = 0` at `t === 0`).
     - Any newly drawn charts, arrows, highlights, or halos fade/grow in smoothly from
       `progress = 0` after `t > 0`.
2. **SAM RGBA Layer Compositing**:
   - When `assets.layers.length > 0`, first draw `assets.backdrop` (clean `#FFFFFF`
     inpainted plate) inside `ctx.save() ... ctx.restore()` after `SB.applyCamera(...)`,
     then draw EVERY layer in `assets.layers` with purposeful motion (`drawLayerFloat`,
     `drawLayerSway`, `drawLayerPulse`, `drawLayerOrbit`) — never omit a layer or it
     will vanish!
   - When `assets.layers.length === 0` (single-layer fallback), keep `assets.panel` as
     the base under gentle `SB.applyCamera` focus zoom/pan + rich `window.SB.*` overlays.
3. **Color Bible & Safe Zones**:
   - Use ONLY the run's `color_bible` hexes (`primary_hex`, `secondary_hex`) plus crisp
     black ink `#111827`.
   - Keep animated charts/arrows inside `y: 120..590` so they stay clear of top SVG
     banners and bottom WCAG AAA subtitles.
4. **Strict Determinism & Offline Safety**:
   - **NEVER** use `Math.random()`, `Date.now()`, `fetch()`, `XMLHttpRequest`,
     `WebSocket`, `eval()`, `new Function()`, or infinite loops.
   - All `SB.*` primitives are 100% deterministic functions of `t` and `duration`.

## Render & 1-Turn Self-Repair Loop

1. Call `sb_render_canvas_animation(run_dir, panel_image_path, js_render_code, duration_sec, segmentation_json_path?, scene_id?, subscene_id?)`.
2. Inspect the returned JSON (`status`, `js_error`, `motion_score`, `preview_frame_path`):
   - **If `status == "js_error"`**: read exact `js_error`, fix the syntax/runtime bug in
     **1 self-repair turn**, and re-call `sb_render_canvas_animation`.
   - **If `status == "success"`**: optionally inspect `preview_frame_path` via
     `read_file` on key chart/diagram sub-scenes to verify crisp legibility and
     non-zero motion (`motion_score > 1.5`).
   - If browser rendering is unavailable on the host, the gateway automatically invokes
     the smooth Python layered fallback so no frame ever freezes.
