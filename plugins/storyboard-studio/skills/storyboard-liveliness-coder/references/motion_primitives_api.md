# `window.SB` Motion Primitives API Reference

Automatically injected into the offline Playwright Canvas 2D sandbox from
`storyboard-agent/tools/motion_primitives.js`.

## Entrypoint Signature

```js
function renderFrame(ctx, t, duration, assets, SB) {
  // ctx: 2D rendering context on 1280x720 canvas
  // t: elapsed seconds in [0, duration]
  // duration: clip duration in seconds
  // assets: { panel, backdrop, width, height, layers: [{id, label, x, y, w, h, img}], byId }
  // SB: frozen window.SB Motion Primitives Toolkit
}
```

---

## 1. Math & Deterministic Easing

| Function | Description |
| :--- | :--- |
| `SB.clamp(value, minVal, maxVal)` | Clamps `value` safely into `[minVal, maxVal]` (defaults `0..1`). |
| `SB.lerp(startVal, endVal, t)` | Linear interpolation `startVal + (endVal - startVal) * t`. |
| `SB.easeOutCubic(t)` | Smooth deceleration ease in `[0, 1]`. |
| `SB.easeInOutCubic(t)` | Smooth S-curve acceleration/deceleration in `[0, 1]`. |
| `SB.easeOutBack(t, overshoot=1.70158)` | Slight springy overshoot ease for playful whiteboard pops. |
| `SB.spring(t, stiffness=14, damping=6)` | Critically/under-damped spring settling smoothly from `0` to `1` (`0` at `t<=0`). |
| `SB.pulse(t, freq=1.25, minVal=0, maxVal=1)` | Smooth cosine wave oscillating between `minVal` and `maxVal` (`minVal` at `t<=0`). |

---

## 2. Cinematic Camera

- **`SB.applyCamera(ctx, { zoom, panX, panY, focusX, focusY })`**
  - Applies smooth camera zoom & pan anchored around `(focusX, focusY)` (defaults to
    canvas center `(640, 360)`). Exact identity when `zoom=1, panX=0, panY=0`.
  - Keep zoom gentle (`1.0` → `1.04–1.08`) so whiteboard line art stays crisp.

---

## 3. SAM 3 RGBA Layer Animators (Exact `t === 0` Identity)

All layer helpers accept a `layer` entry from `assets.layers` (or `assets.byId[id]`) and
ramp smoothly from exact `0` offset at `t === 0` over the first `~0.28s`:

- **`SB.drawLayerFloat(ctx, layer, t, ampY=12, freq=1.1)`**: Gentle floating bob + slight horizontal drift.
- **`SB.drawLayerSway(ctx, layer, t, deg=4.0, freq=0.9)`**: Pendulum sway pivoted near bottom-center (`85%` height) — ideal for people, trees, ships, banners.
- **`SB.drawLayerPulse(ctx, layer, t, scaleAmp=0.05, glowColor=null)`**: Breathing scale pulse + optional soft selective-color radial glow behind the object.
- **`SB.drawLayerOrbit(ctx, layer, t, cx, cy, rx=42, ry=22, speed=1.0)`**: Elliptical orbital motion smoothly ramping from the layer's original position.

---

## 4. Whiteboard Storytelling, Charts, SVG & WebGL2 Primitives

- **`SB.drawSvgPath(ctx, pathData, { x=0, y=0, scale=1, alpha=1, fill=null, stroke='#111827', lineWidth=4 })`**
  - Draws any offline SVG `d` path string via `Path2D` with crisp rounded marker joins.
- **`SB.drawAnimatedArrow(ctx, points, progress, color='#E68A00', width=6)`**
  - Draws a smooth Catmull-Rom curved marker arrow growing progressively along `points`
    (`[[x1,y1], [x2,y2], ...]` or `[{x,y}, ...]`) as `progress` moves `0 → 1`.
- **`SB.drawFlowParticles(ctx, points, t, count=6, color='#E68A00', radius=6)`**
  - Animates deterministic glowing dots/coins/packets gliding continuously along a curve.
- **`SB.drawDataChart(ctx, opts)`**
  - Animated whiteboard chart card on crisp rounded plate (`progress: 0..1`):
    - `type`: `'line'` (default exchange-rate/trend curve), `'bar'` (staggered growing bars), or `'balance'` (animated tilting balance scale!).
    - Common options: `title`, `x`, `y`, `w`, `h`, `progress`, `primaryColor`, `secondaryColor`, `inkColor`, `showCard` (`true`).
    - Line/Bar options: `data` (`[74, 78, 83, 86]` or `[{label, value, color}]`), `labels`, `yPrefix`, `ySuffix`, `minValue`, `maxValue`.
    - Balance options: `leftValue`, `rightValue`, `leftLabel`, `rightLabel`.
- **`SB.drawMarkerHighlight(ctx, x, y, w, h, progress, color='#FDE047')`**
  - Translucent highlighter marker sweep across a region.
- **`SB.drawMagneticRings(ctx, x, y, t, color='#06B6D4', maxRadius=95, ringCount=3)`**
  - Expanding concentric sonar/signal rings radiating from `(x, y)`.
- **`SB.drawSparkleField(ctx, {x, y, w, h}, t, count=10, color='#D4A017')`**
  - Deterministic 4-point twinkling whiteboard star accents inside a bounding box.
- **`SB.drawFocusHalo(ctx, x, y, radius=80, t, color='#C62828')`**
  - Subtle dashed rotating focus ring drawing the viewer's eye to a key subject.
- **`SB.renderWebGLGlow(ctx, x, y, radius=110, t, color='#E68A00')`**
  - Offscreen WebGL2 `#version 300 es` soft shader glow with automatic Canvas 2D radial
    gradient fallback when GPU/WebGL2 is unavailable.

---

## 5. Minimal `t === 0` Safe Example

```js
function renderFrame(ctx, t, duration, assets, SB) {
  var p = SB.clamp(t / Math.max(0.1, duration), 0, 1);
  ctx.save();
  SB.applyCamera(ctx, { zoom: SB.lerp(1.0, 1.05, SB.easeInOutCubic(p)), focusX: 640, focusY: 360 });
  if (assets.layers && assets.layers.length > 0) {
    ctx.drawImage(assets.backdrop, 0, 0, assets.width, assets.height);
    for (var i = 0; i < assets.layers.length; i++) {
      if (i === 0) SB.drawLayerPulse(ctx, assets.layers[i], t, 0.04, '#D4A017');
      else SB.drawLayerFloat(ctx, assets.layers[i], t, 8, 0.9 + i * 0.15);
    }
  }
  SB.drawAnimatedArrow(ctx, [[220, 420], [520, 310], [840, 380]], p * 1.4, '#1B4F72', 6);
  SB.drawFlowParticles(ctx, [[220, 420], [520, 310], [840, 380]], t, 5, '#D4A017', 6);
  ctx.restore();
}
```
