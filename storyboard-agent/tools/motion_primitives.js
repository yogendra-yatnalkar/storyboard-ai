/**
 * Storyboard AI v2 — Deterministic Motion Graphics Primitives Toolkit (`window.SB`).
 *
 * Zero-dependency, strictly offline, deterministic Canvas 2D + SVG Path + WebGL2
 * motion toolkit injected automatically into the Playwright sandbox so
 * `renderFrame(ctx, t, duration, assets, SB)` can produce crisp 1280x720@24fps
 * whiteboard animations with zero external network access and exact `t = 0`
 * continuity from the completed hand-drawn panel.
 */
(function initStoryboardMotionPrimitives(globalScope) {
  'use strict';

  function clamp(value, minVal, maxVal) {
    var lo = typeof minVal === 'number' && !Number.isNaN(minVal) ? minVal : 0;
    var hi = typeof maxVal === 'number' && !Number.isNaN(maxVal) ? maxVal : 1;
    if (lo > hi) {
      var tmp = lo;
      lo = hi;
      hi = tmp;
    }
    var num = Number(value);
    if (Number.isNaN(num)) {
      return lo;
    }
    return Math.min(hi, Math.max(lo, num));
  }

  function lerp(startVal, endVal, t) {
    return startVal + (endVal - startVal) * t;
  }

  function easeOutCubic(t) {
    var u = clamp(t, 0, 1);
    return 1 - Math.pow(1 - u, 3);
  }

  function easeInOutCubic(t) {
    var u = clamp(t, 0, 1);
    return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
  }

  function easeOutBack(t, overshoot) {
    var u = clamp(t, 0, 1);
    var c1 = typeof overshoot === 'number' ? overshoot : 1.70158;
    var c3 = c1 + 1;
    return 1 + c3 * Math.pow(u - 1, 3) + c1 * Math.pow(u - 1, 2);
  }

  function spring(t, stiffness, damping) {
    if (t <= 0 || Number.isNaN(Number(t))) {
      return 0;
    }
    var k = typeof stiffness === 'number' && stiffness > 0 ? stiffness : 14;
    var d = typeof damping === 'number' && damping > 0 ? damping : 6;
    var omega = Math.sqrt(Math.max(0.25, k * k - d * d * 0.25));
    var decay = Math.exp(-d * t);
    var val = 1 - decay * (Math.cos(omega * t) + (d / omega) * Math.sin(omega * t));
    return Math.abs(1 - val) < 1e-4 ? 1 : val;
  }

  function pulse(t, freq, minVal, maxVal) {
    var f = typeof freq === 'number' ? freq : 1.25;
    var lo = typeof minVal === 'number' ? minVal : 0;
    var hi = typeof maxVal === 'number' ? maxVal : 1;
    if (t <= 0) {
      return lo;
    }
    var wave = 0.5 - 0.5 * Math.cos(t * f * Math.PI * 2);
    return lerp(lo, hi, wave);
  }

  // Deterministic seeded hash helper in [0, 1) — strictly reproducible across runs
  function _hash(seed) {
    var s = Math.sin(seed * 12.9898 + 78.233) * 43758.5453123;
    return s - Math.floor(s);
  }

  function _parseColorRgb(color) {
    var str = String(color || '#E68A00').trim();
    if (str[0] === '#') {
      var hex = str.slice(1);
      if (hex.length === 3) {
        hex = hex[0] + hex[0] + hex[1] + hex[1] + hex[2] + hex[2];
      }
      if (hex.length === 6) {
        var r = parseInt(hex.slice(0, 2), 16);
        var g = parseInt(hex.slice(2, 4), 16);
        var b = parseInt(hex.slice(4, 6), 16);
        if (!Number.isNaN(r) && !Number.isNaN(g) && !Number.isNaN(b)) {
          return { r: r, g: g, b: b };
        }
      }
    }
    var match = str.match(/rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/i);
    if (match) {
      return {
        r: clamp(parseInt(match[1], 10), 0, 255),
        g: clamp(parseInt(match[2], 10), 0, 255),
        b: clamp(parseInt(match[3], 10), 0, 255),
      };
    }
    return { r: 230, g: 138, b: 0 };
  }

  function _rgba(color, alpha) {
    var c = _parseColorRgb(color);
    return 'rgba(' + c.r + ',' + c.g + ',' + c.b + ',' + clamp(alpha, 0, 1).toFixed(3) + ')';
  }

  function _normalizePoints(points) {
    if (!Array.isArray(points)) {
      return [];
    }
    var out = [];
    for (var i = 0; i < points.length; i++) {
      var pt = points[i];
      if (Array.isArray(pt) && pt.length >= 2) {
        out.push({ x: Number(pt[0]), y: Number(pt[1]) });
      } else if (pt && typeof pt.x === 'number' && typeof pt.y === 'number') {
        out.push({ x: pt.x, y: pt.y });
      }
    }
    return out;
  }

  // Smooth Catmull-Rom / piecewise curve sampling for whiteboard arrows & flow paths
  function _densifyPolyline(rawPts, stepsPerSeg) {
    var pts = _normalizePoints(rawPts);
    if (pts.length < 2) {
      return pts;
    }
    if (pts.length === 2) {
      var lin = [];
      var n = Math.max(8, stepsPerSeg || 16);
      for (var s = 0; s <= n; s++) {
        var frac = s / n;
        lin.push({
          x: lerp(pts[0].x, pts[1].x, frac),
          y: lerp(pts[0].y, pts[1].y, frac),
        });
      }
      return lin;
    }
    var dense = [];
    var segSteps = Math.max(6, stepsPerSeg || 14);
    for (var i = 0; i < pts.length - 1; i++) {
      var p0 = pts[Math.max(0, i - 1)];
      var p1 = pts[i];
      var p2 = pts[i + 1];
      var p3 = pts[Math.min(pts.length - 1, i + 2)];
      for (var k = 0; k < segSteps; k++) {
        var u = k / segSteps;
        var u2 = u * u;
        var u3 = u2 * u;
        var x =
          0.5 *
          (2 * p1.x +
            (-p0.x + p2.x) * u +
            (2 * p0.x - 5 * p1.x + 4 * p2.x - p3.x) * u2 +
            (-p0.x + 3 * p1.x - 3 * p2.x + p3.x) * u3);
        var y =
          0.5 *
          (2 * p1.y +
            (-p0.y + p2.y) * u +
            (2 * p0.y - 5 * p1.y + 4 * p2.y - p3.y) * u2 +
            (-p0.y + 3 * p1.y - 3 * p2.y + p3.y) * u3);
        dense.push({ x: x, y: y });
      }
    }
    dense.push(pts[pts.length - 1]);
    return dense;
  }

  function _measurePolyline(densePts) {
    var cum = [0];
    var total = 0;
    for (var i = 1; i < densePts.length; i++) {
      var dx = densePts[i].x - densePts[i - 1].x;
      var dy = densePts[i].y - densePts[i - 1].y;
      total += Math.hypot(dx, dy);
      cum.push(total);
    }
    return { cum: cum, total: total };
  }

  function _sampleAlong(densePts, metrics, fraction) {
    if (densePts.length === 0) {
      return { x: 0, y: 0, angle: 0 };
    }
    if (densePts.length === 1 || metrics.total <= 1e-6) {
      return { x: densePts[0].x, y: densePts[0].y, angle: 0 };
    }
    var target = clamp(fraction, 0, 1) * metrics.total;
    var lo = 0;
    var hi = metrics.cum.length - 1;
    while (lo < hi - 1) {
      var mid = (lo + hi) >> 1;
      if (metrics.cum[mid] <= target) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    var segLen = Math.max(1e-6, metrics.cum[hi] - metrics.cum[lo]);
    var localU = clamp((target - metrics.cum[lo]) / segLen, 0, 1);
    var a = densePts[lo];
    var b = densePts[hi];
    return {
      x: lerp(a.x, b.x, localU),
      y: lerp(a.y, b.y, localU),
      angle: Math.atan2(b.y - a.y, b.x - a.x),
    };
  }

  // -------------------------------------------------------------------------
  // Cinematic Camera Transform
  // -------------------------------------------------------------------------
  function applyCamera(ctx, opts) {
    if (!ctx) {
      return;
    }
    var cfg = opts || {};
    var canvasW = ctx.canvas ? ctx.canvas.width : 1280;
    var canvasH = ctx.canvas ? ctx.canvas.height : 720;
    var zoom = typeof cfg.zoom === 'number' && cfg.zoom > 0.05 ? cfg.zoom : 1.0;
    var panX = typeof cfg.panX === 'number' ? cfg.panX : 0;
    var panY = typeof cfg.panY === 'number' ? cfg.panY : 0;
    var focusX = typeof cfg.focusX === 'number' ? cfg.focusX : canvasW * 0.5;
    var focusY = typeof cfg.focusY === 'number' ? cfg.focusY : canvasH * 0.5;
    if (Math.abs(zoom - 1.0) < 1e-5 && Math.abs(panX) < 1e-4 && Math.abs(panY) < 1e-4) {
      return;
    }
    ctx.translate(focusX + panX, focusY + panY);
    ctx.scale(zoom, zoom);
    ctx.translate(-focusX, -focusY);
  }

  // -------------------------------------------------------------------------
  // SAM RGBA Layer Animators (Exact Identity at t = 0!)
  // -------------------------------------------------------------------------
  function _validLayer(layer) {
    return Boolean(layer && layer.img && typeof layer.w === 'number' && typeof layer.h === 'number');
  }

  function drawLayerFloat(ctx, layer, t, ampY, freq) {
    if (!ctx || !_validLayer(layer)) {
      return;
    }
    var amp = typeof ampY === 'number' ? ampY : 12;
    var hz = typeof freq === 'number' ? freq : 1.1;
    var ramp = t <= 0 ? 0 : easeOutCubic(Math.min(1, t / 0.28));
    var dy = -Math.sin(t * hz * Math.PI * 2) * amp * ramp;
    var dx = Math.sin(t * hz * Math.PI) * (amp * 0.22) * ramp;
    ctx.drawImage(layer.img, layer.x + dx, layer.y + dy, layer.w, layer.h);
  }

  function drawLayerSway(ctx, layer, t, deg, freq) {
    if (!ctx || !_validLayer(layer)) {
      return;
    }
    var maxDeg = typeof deg === 'number' ? deg : 4.0;
    var hz = typeof freq === 'number' ? freq : 0.9;
    var ramp = t <= 0 ? 0 : easeOutCubic(Math.min(1, t / 0.28));
    var angleRad = (Math.sin(t * hz * Math.PI * 2) * maxDeg * ramp * Math.PI) / 180;
    var pivotX = layer.x + layer.w * 0.5;
    var pivotY = layer.y + layer.h * 0.85;
    ctx.save();
    ctx.translate(pivotX, pivotY);
    ctx.rotate(angleRad);
    ctx.drawImage(layer.img, layer.x - pivotX, layer.y - pivotY, layer.w, layer.h);
    ctx.restore();
  }

  function drawLayerPulse(ctx, layer, t, scaleAmp, glowColor) {
    if (!ctx || !_validLayer(layer)) {
      return;
    }
    var amp = typeof scaleAmp === 'number' ? scaleAmp : 0.05;
    var ramp = t <= 0 ? 0 : easeOutCubic(Math.min(1, t / 0.28));
    var wave = (0.5 - 0.5 * Math.cos(t * Math.PI * 2.2)) * ramp;
    var scale = 1.0 + amp * wave;
    var cx = layer.x + layer.w * 0.5;
    var cy = layer.y + layer.h * 0.5;

    if (glowColor && wave > 0.01) {
      var glowR = Math.max(layer.w, layer.h) * (0.56 + 0.14 * wave);
      ctx.save();
      var grad = ctx.createRadialGradient(cx, cy, glowR * 0.12, cx, cy, glowR);
      grad.addColorStop(0, _rgba(glowColor, 0.24 * wave));
      grad.addColorStop(0.65, _rgba(glowColor, 0.10 * wave));
      grad.addColorStop(1, _rgba(glowColor, 0.0));
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(cx, cy, glowR, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(scale, scale);
    ctx.drawImage(layer.img, -layer.w * 0.5, -layer.h * 0.5, layer.w, layer.h);
    ctx.restore();
  }

  function drawLayerOrbit(ctx, layer, t, cx, cy, rx, ry, speed) {
    if (!ctx || !_validLayer(layer)) {
      return;
    }
    if (t <= 0) {
      ctx.drawImage(layer.img, layer.x, layer.y, layer.w, layer.h);
      return;
    }
    var baseCx = layer.x + layer.w * 0.5;
    var baseCy = layer.y + layer.h * 0.5;
    var centerX = typeof cx === 'number' ? cx : baseCx;
    var centerY = typeof cy === 'number' ? cy : baseCy;
    var radX = typeof rx === 'number' ? rx : 42;
    var radY = typeof ry === 'number' ? ry : 22;
    var omega = typeof speed === 'number' ? speed : 1.0;
    var ramp = easeOutCubic(Math.min(1, t / 0.35));

    var startAngle = Math.atan2(
      (baseCy - centerY) / Math.max(1, Math.abs(radY)),
      (baseCx - centerX) / Math.max(1, Math.abs(radX))
    );
    var curAngle = startAngle + t * omega * Math.PI * 2;
    var orbitX = centerX + Math.cos(curAngle) * radX;
    var orbitY = centerY + Math.sin(curAngle) * radY;
    var drawCx = lerp(baseCx, orbitX, ramp);
    var drawCy = lerp(baseCy, orbitY, ramp);
    ctx.drawImage(layer.img, drawCx - layer.w * 0.5, drawCy - layer.h * 0.5, layer.w, layer.h);
  }

  // -------------------------------------------------------------------------
  // SVG Path Helper (Offline Path2D)
  // -------------------------------------------------------------------------
  function drawSvgPath(ctx, pathData, opts) {
    if (!ctx || !pathData || typeof Path2D !== 'function') {
      return;
    }
    var cfg = opts || {};
    var x = typeof cfg.x === 'number' ? cfg.x : 0;
    var y = typeof cfg.y === 'number' ? cfg.y : 0;
    var scale = typeof cfg.scale === 'number' ? cfg.scale : 1;
    var alpha = typeof cfg.alpha === 'number' ? clamp(cfg.alpha, 0, 1) : 1;
    if (alpha <= 0.005) {
      return;
    }
    var path = new Path2D(String(pathData));
    ctx.save();
    ctx.globalAlpha *= alpha;
    ctx.translate(x, y);
    ctx.scale(scale, scale);
    if (cfg.fill) {
      ctx.fillStyle = cfg.fill;
      ctx.fill(path);
    }
    if (cfg.stroke !== null) {
      ctx.strokeStyle = cfg.stroke || '#111827';
      ctx.lineWidth = typeof cfg.lineWidth === 'number' ? cfg.lineWidth : 4;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.stroke(path);
    }
    ctx.restore();
  }

  // -------------------------------------------------------------------------
  // Whiteboard Storytelling Primitives
  // -------------------------------------------------------------------------
  function drawAnimatedArrow(ctx, points, progress, color, width) {
    if (!ctx) {
      return;
    }
    var p = easeOutCubic(clamp(progress, 0, 1));
    if (p <= 0.005) {
      return;
    }
    var dense = _densifyPolyline(points, 14);
    if (dense.length < 2) {
      return;
    }
    var metrics = _measurePolyline(dense);
    if (metrics.total < 2) {
      return;
    }
    var strokeColor = color || '#E68A00';
    var lineW = typeof width === 'number' && width > 0 ? width : 6;
    var maxDist = p * metrics.total;
    var tip = _sampleAlong(dense, metrics, p);

    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    // Subtle crisp whiteboard ink outline behind vibrant marker arrow
    function _traceVisibleShaft() {
      ctx.beginPath();
      ctx.moveTo(dense[0].x, dense[0].y);
      for (var i = 1; i < dense.length; i++) {
        if (metrics.cum[i] <= maxDist) {
          ctx.lineTo(dense[i].x, dense[i].y);
        } else {
          ctx.lineTo(tip.x, tip.y);
          break;
        }
      }
    }

    _traceVisibleShaft();
    ctx.strokeStyle = 'rgba(17, 24, 39, 0.22)';
    ctx.lineWidth = lineW + 3.5;
    ctx.stroke();

    _traceVisibleShaft();
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = lineW;
    ctx.stroke();

    // Hand-drawn triangular arrowhead scaling in cleanly at the active tip
    if (p > 0.08) {
      var headScale = easeOutBack(clamp((p - 0.08) / 0.22, 0, 1));
      var headLen = Math.max(14, lineW * 3.1) * headScale;
      var headHalfW = Math.max(9, lineW * 1.95) * headScale;
      ctx.translate(tip.x, tip.y);
      ctx.rotate(tip.angle);
      ctx.beginPath();
      ctx.moveTo(headLen * 0.45, 0);
      ctx.lineTo(-headLen * 0.65, -headHalfW);
      ctx.lineTo(-headLen * 0.42, 0);
      ctx.lineTo(-headLen * 0.65, headHalfW);
      ctx.closePath();
      ctx.fillStyle = strokeColor;
      ctx.fill();
      ctx.strokeStyle = '#111827';
      ctx.lineWidth = Math.max(2, lineW * 0.32);
      ctx.stroke();
    }

    ctx.restore();
  }

  function drawFlowParticles(ctx, points, t, count, color, radius) {
    if (!ctx || t <= 0) {
      return;
    }
    var dense = _densifyPolyline(points, 12);
    if (dense.length < 2) {
      return;
    }
    var metrics = _measurePolyline(dense);
    if (metrics.total < 4) {
      return;
    }
    var n = Math.max(1, Math.min(48, Math.round(typeof count === 'number' ? count : 6)));
    var dotColor = color || '#E68A00';
    var baseR = typeof radius === 'number' && radius > 0 ? radius : 7;
    var globalRamp = easeOutCubic(Math.min(1, t / 0.22));
    var speed = 0.36;

    ctx.save();
    for (var i = 0; i < n; i++) {
      var u = (i / n + t * speed) % 1.0;
      var edgeFade = Math.min(clamp(u / 0.12, 0, 1), clamp((1 - u) / 0.12, 0, 1));
      var alpha = edgeFade * globalRamp;
      if (alpha <= 0.02) {
        continue;
      }
      var pt = _sampleAlong(dense, metrics, u);
      var r = baseR * (0.88 + 0.18 * Math.sin(t * 5.0 + i * 1.7));

      // Soft translucent halo
      ctx.fillStyle = _rgba(dotColor, 0.24 * alpha);
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r * 1.9, 0, Math.PI * 2);
      ctx.fill();

      // Vibrant particle dot + crisp whiteboard marker ring
      ctx.globalAlpha = alpha;
      ctx.fillStyle = dotColor;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#111827';
      ctx.lineWidth = Math.max(1.5, baseR * 0.26);
      ctx.stroke();

      // Subtle white highlight dot
      ctx.fillStyle = 'rgba(255,255,255,0.75)';
      ctx.beginPath();
      ctx.arc(pt.x - r * 0.28, pt.y - r * 0.28, r * 0.28, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = 1.0;
    }
    ctx.restore();
  }

  function _drawRoundedRect(ctx, x, y, w, h, radius) {
    var r = Math.min(radius, w * 0.5, h * 0.5);
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
  }

  function _drawBalanceScaleChart(ctx, cfg, x, y, w, h, prog, primary, secondary, ink) {
    var leftVal = typeof cfg.leftValue === 'number' ? cfg.leftValue : 48;
    var rightVal = typeof cfg.rightValue === 'number' ? cfg.rightValue : 68;
    var maxDiff = Math.max(1, Math.abs(leftVal) + Math.abs(rightVal));
    var targetTilt =
      typeof cfg.tilt === 'number'
        ? clamp(cfg.tilt, -0.35, 0.35)
        : clamp(((rightVal - leftVal) / maxDiff) * 0.45, -0.28, 0.28);
    var curTilt = targetTilt * spring(prog * 1.4, 12, 5.5);

    var cx = x + w * 0.5;
    var baseY = y + h - 42;
    var pivotY = y + h * 0.38;
    var armLen = Math.min(w * 0.34, 210);
    var ropeLen = Math.min(h * 0.28, 110);
    var panW = Math.min(w * 0.22, 132);

    // Base & vertical pillar
    ctx.strokeStyle = ink;
    ctx.lineWidth = 5;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(cx - 72, baseY);
    ctx.lineTo(cx + 72, baseY);
    ctx.moveTo(cx, baseY);
    ctx.lineTo(cx, pivotY);
    ctx.stroke();

    // Fulcrum triangle
    ctx.fillStyle = primary;
    ctx.beginPath();
    ctx.moveTo(cx, pivotY - 12);
    ctx.lineTo(cx - 18, pivotY + 14);
    ctx.lineTo(cx + 18, pivotY + 14);
    ctx.closePath();
    ctx.fill();
    ctx.lineWidth = 3.5;
    ctx.stroke();

    // Tilting beam endpoints
    var lx = cx - Math.cos(curTilt) * armLen;
    var ly = pivotY - Math.sin(curTilt) * armLen;
    var rx = cx + Math.cos(curTilt) * armLen;
    var ry = pivotY + Math.sin(curTilt) * armLen;

    ctx.strokeStyle = ink;
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.moveTo(lx, ly);
    ctx.lineTo(rx, ry);
    ctx.stroke();

    function _drawPan(anchorX, anchorY, panColor, labelText) {
      var panY = anchorY + ropeLen;
      ctx.strokeStyle = ink;
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      ctx.moveTo(anchorX, anchorY);
      ctx.lineTo(anchorX - panW * 0.42, panY);
      ctx.moveTo(anchorX, anchorY);
      ctx.lineTo(anchorX + panW * 0.42, panY);
      ctx.stroke();

      ctx.fillStyle = panColor;
      ctx.beginPath();
      ctx.moveTo(anchorX - panW * 0.5, panY);
      ctx.quadraticCurveTo(anchorX, panY + 34, anchorX + panW * 0.5, panY);
      ctx.closePath();
      ctx.fill();
      ctx.strokeStyle = ink;
      ctx.lineWidth = 3.5;
      ctx.stroke();

      if (labelText) {
        ctx.fillStyle = ink;
        ctx.font = '700 18px "Segoe UI", Arial, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(String(labelText), anchorX, panY + 46);
      }
    }

    _drawPan(lx, ly, primary, cfg.leftLabel || '');
    _drawPan(rx, ry, secondary, cfg.rightLabel || '');
  }

  function drawDataChart(ctx, opts) {
    if (!ctx) {
      return;
    }
    var cfg = opts || {};
    var rawProgress =
      typeof cfg.progress === 'number'
        ? cfg.progress
        : typeof cfg.t === 'number'
          ? cfg.t / Math.max(0.01, typeof cfg.duration === 'number' ? cfg.duration : 1.0)
          : 1.0;
    var prog = clamp(rawProgress, 0, 1);
    if (prog <= 0.005) {
      return;
    }

    var x = typeof cfg.x === 'number' ? cfg.x : 160;
    var y = typeof cfg.y === 'number' ? cfg.y : 145;
    var w = typeof cfg.w === 'number' ? cfg.w : typeof cfg.width === 'number' ? cfg.width : 960;
    var h = typeof cfg.h === 'number' ? cfg.h : typeof cfg.height === 'number' ? cfg.height : 430;
    var primary = cfg.primaryColor || cfg.color || '#E68A00';
    var secondary = cfg.secondaryColor || cfg.accentColor || '#C62828';
    var ink = cfg.inkColor || '#111827';
    var chartType = String(cfg.type || 'line').toLowerCase();
    var showCard = cfg.showCard !== false;

    ctx.save();
    var cardAlpha = easeOutCubic(clamp(prog / 0.18, 0, 1));
    ctx.globalAlpha *= cardAlpha;

    // 1. Crisp whiteboard dry-erase chart card backing
    if (showCard) {
      _drawRoundedRect(ctx, x + 6, y + 6, w, h, 18);
      ctx.fillStyle = 'rgba(15, 23, 42, 0.08)';
      ctx.fill();

      _drawRoundedRect(ctx, x, y, w, h, 18);
      ctx.fillStyle = 'rgba(255, 255, 255, 0.97)';
      ctx.fill();
      ctx.strokeStyle = ink;
      ctx.lineWidth = 3.5;
      ctx.stroke();

      // Top selective-color accent stripe
      _drawRoundedRect(ctx, x + 22, y + 14, Math.min(120, w * 0.22), 6, 3);
      ctx.fillStyle = primary;
      ctx.fill();
    }

    // Optional Title
    var headerPad = cfg.title ? 68 : 34;
    if (cfg.title) {
      ctx.fillStyle = ink;
      ctx.font = '700 24px "Segoe UI", Arial, sans-serif';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(cfg.title), x + 26, y + 42);
    }

    if (chartType === 'balance' || chartType === 'scale' || chartType === 'balance_scale') {
      _drawBalanceScaleChart(
        ctx,
        cfg,
        x + 20,
        y + headerPad - 10,
        w - 40,
        h - headerPad,
        prog,
        primary,
        secondary,
        ink
      );
      ctx.restore();
      return;
    }

    // Parse data points cleanly (supports [74, 78, 83] OR [{label, value, color}])
    var rawData = cfg.data || cfg.values || cfg.points || [72, 75, 79, 83, 86];
    var labels = Array.isArray(cfg.labels) ? cfg.labels : [];
    var items = [];
    for (var i = 0; i < rawData.length; i++) {
      var entry = rawData[i];
      if (typeof entry === 'number') {
        items.push({ value: entry, label: labels[i] !== undefined ? String(labels[i]) : '', color: null });
      } else if (entry && typeof entry.value === 'number') {
        items.push({
          value: entry.value,
          label: entry.label !== undefined ? String(entry.label) : labels[i] || '',
          color: entry.color || null,
        });
      }
    }
    if (items.length === 0) {
      ctx.restore();
      return;
    }

    var padL = 74;
    var padR = 44;
    var padB = 54;
    var plotX = x + padL;
    var plotY = y + headerPad;
    var plotW = Math.max(60, w - padL - padR);
    var plotH = Math.max(60, h - headerPad - padB);

    var minVal = typeof cfg.minValue === 'number' ? cfg.minValue : items[0].value;
    var maxVal = typeof cfg.maxValue === 'number' ? cfg.maxValue : items[0].value;
    for (var j = 0; j < items.length; j++) {
      if (typeof cfg.minValue !== 'number') {
        minVal = Math.min(minVal, items[j].value);
      }
      if (typeof cfg.maxValue !== 'number') {
        maxVal = Math.max(maxVal, items[j].value);
      }
    }
    if (chartType === 'bar' || chartType === 'bars' || chartType === 'column') {
      if (typeof cfg.minValue !== 'number') {
        minVal = Math.min(0, minVal);
      }
    } else if (typeof cfg.minValue !== 'number') {
      var span0 = Math.max(1, maxVal - minVal);
      minVal -= span0 * 0.14;
      maxVal += span0 * 0.14;
    }
    var valSpan = Math.max(1e-4, maxVal - minVal);
    var yPrefix = cfg.yPrefix || '';
    var ySuffix = cfg.ySuffix || cfg.unit || '';

    // 2. Subtle horizontal dashed gridlines + Y ticks
    var gridLines = 4;
    ctx.save();
    ctx.strokeStyle = '#E2E8F0';
    ctx.lineWidth = 1.8;
    ctx.setLineDash([6, 6]);
    ctx.fillStyle = '#475569';
    ctx.font = '600 14px "Segoe UI", Arial, sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (var g = 0; g <= gridLines; g++) {
      var gy = plotY + plotH - (g / gridLines) * plotH;
      var tickVal = minVal + (g / gridLines) * valSpan;
      ctx.beginPath();
      ctx.moveTo(plotX, gy);
      ctx.lineTo(plotX + plotW, gy);
      ctx.stroke();
      var tickTxt = yPrefix + (Math.abs(tickVal) >= 10 ? Math.round(tickVal) : tickVal.toFixed(1)) + ySuffix;
      ctx.fillText(tickTxt, plotX - 10, gy);
    }
    ctx.restore();

    // 3. Hand-drawn L-shaped axes drawing progressively
    var axisProg = easeOutCubic(clamp(prog / 0.25, 0, 1));
    ctx.strokeStyle = ink;
    ctx.lineWidth = 3.5;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(plotX, plotY + plotH);
    ctx.lineTo(plotX, plotY + plotH - plotH * axisProg);
    ctx.moveTo(plotX, plotY + plotH);
    ctx.lineTo(plotX + plotW * axisProg, plotY + plotH);
    ctx.stroke();

    // 4A. Bar Chart Mode
    if (chartType === 'bar' || chartType === 'bars' || chartType === 'column') {
      var slotW = plotW / items.length;
      var barW = Math.min(72, slotW * 0.58);
      for (var b = 0; b < items.length; b++) {
        var staggerStart = 0.12 + (b / Math.max(1, items.length)) * 0.32;
        var barProg = easeOutBack(clamp((prog - staggerStart) / 0.45, 0, 1), 1.15);
        if (barProg <= 0.01) {
          continue;
        }
        var normH = clamp((items[b].value - minVal) / valSpan, 0, 1);
        var drawH = normH * plotH * barProg;
        var bx = plotX + b * slotW + (slotW - barW) * 0.5;
        var by = plotY + plotH - drawH;
        var bColor = items[b].color || (b === items.length - 1 ? secondary : primary);

        _drawRoundedRect(ctx, bx, by, barW, Math.max(2, drawH), 8);
        ctx.fillStyle = bColor;
        ctx.fill();
        ctx.strokeStyle = ink;
        ctx.lineWidth = 2.8;
        ctx.stroke();

        if (items[b].label) {
          ctx.fillStyle = ink;
          ctx.font = '600 15px "Segoe UI", Arial, sans-serif';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'top';
          ctx.fillText(items[b].label, bx + barW * 0.5, plotY + plotH + 10);
        }
        if (barProg > 0.72) {
          ctx.fillStyle = ink;
          ctx.font = '700 15px "Segoe UI", Arial, sans-serif';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'bottom';
          ctx.fillText(yPrefix + items[b].value + ySuffix, bx + barW * 0.5, by - 6);
        }
      }
      ctx.restore();
      return;
    }

    // 4B. Animated Exchange-Rate / Line Curve Mode
    var coords = [];
    for (var c = 0; c < items.length; c++) {
      var cxPt =
        items.length === 1
          ? plotX + plotW * 0.5
          : plotX + (c / (items.length - 1)) * plotW;
      var cyPt = plotY + plotH - clamp((items[c].value - minVal) / valSpan, 0, 1) * plotH;
      coords.push({ x: cxPt, y: cyPt, item: items[c] });
    }

    // X-axis labels
    ctx.fillStyle = '#334155';
    ctx.font = '600 15px "Segoe UI", Arial, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (var lxIdx = 0; lxIdx < coords.length; lxIdx++) {
      if (coords[lxIdx].item.label) {
        ctx.fillText(coords[lxIdx].item.label, coords[lxIdx].x, plotY + plotH + 12);
      }
    }

    var dense = _densifyPolyline(coords, 14);
    var metrics = _measurePolyline(dense);
    var curveProg = easeOutCubic(clamp((prog - 0.10) / 0.80, 0, 1));
    if (curveProg > 0.005 && dense.length >= 2) {
      var maxDist = curveProg * metrics.total;
      var activeTip = _sampleAlong(dense, metrics, curveProg);

      // Soft translucent area wash beneath revealed curve
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(dense[0].x, plotY + plotH);
      ctx.lineTo(dense[0].x, dense[0].y);
      for (var k = 1; k < dense.length; k++) {
        if (metrics.cum[k] <= maxDist) {
          ctx.lineTo(dense[k].x, dense[k].y);
        } else {
          ctx.lineTo(activeTip.x, activeTip.y);
          break;
        }
      }
      ctx.lineTo(activeTip.x, plotY + plotH);
      ctx.closePath();
      var areaGrad = ctx.createLinearGradient(0, plotY, 0, plotY + plotH);
      areaGrad.addColorStop(0, _rgba(primary, 0.24));
      areaGrad.addColorStop(1, _rgba(primary, 0.02));
      ctx.fillStyle = areaGrad;
      ctx.fill();
      ctx.restore();

      // Bold selective-color marker curve
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(dense[0].x, dense[0].y);
      for (var m = 1; m < dense.length; m++) {
        if (metrics.cum[m] <= maxDist) {
          ctx.lineTo(dense[m].x, dense[m].y);
        } else {
          ctx.lineTo(activeTip.x, activeTip.y);
          break;
        }
      }
      ctx.strokeStyle = primary;
      ctx.lineWidth = 5.5;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.stroke();
      ctx.restore();

      // Pop-in data node dots along the revealed curve
      for (var d = 0; d < coords.length; d++) {
        var fracNode = coords.length === 1 ? 0 : d / (coords.length - 1);
        if (curveProg >= fracNode - 0.01) {
          var pop = easeOutBack(clamp((curveProg - fracNode + 0.05) / 0.16, 0, 1));
          var dotR = (d === coords.length - 1 ? 8 : 6) * pop;
          ctx.fillStyle = d === coords.length - 1 ? secondary : '#FFFFFF';
          ctx.beginPath();
          ctx.arc(coords[d].x, coords[d].y, dotR, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = ink;
          ctx.lineWidth = 3;
          ctx.stroke();
        }
      }

      // Live glowing tip + value pill callout
      ctx.fillStyle = _rgba(secondary, 0.22);
      ctx.beginPath();
      ctx.arc(activeTip.x, activeTip.y, 16, 0, Math.PI * 2);
      ctx.fill();

      var lastIdx = Math.min(coords.length - 1, Math.round(curveProg * (coords.length - 1)));
      var badgeVal = yPrefix + coords[lastIdx].item.value + ySuffix;
      ctx.font = '700 16px "Segoe UI", Arial, sans-serif';
      var pillW = Math.max(66, ctx.measureText(badgeVal).width + 24);
      var pillH = 30;
      var pillX = clamp(activeTip.x - pillW * 0.5, plotX + 4, plotX + plotW - pillW - 4);
      var pillY = Math.max(plotY + 4, activeTip.y - 44);
      _drawRoundedRect(ctx, pillX, pillY, pillW, pillH, 10);
      ctx.fillStyle = secondary;
      ctx.fill();
      ctx.strokeStyle = ink;
      ctx.lineWidth = 2.2;
      ctx.stroke();
      ctx.fillStyle = '#FFFFFF';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(badgeVal, pillX + pillW * 0.5, pillY + pillH * 0.5 + 1);
    }

    ctx.restore();
  }

  function drawMarkerHighlight(ctx, x, y, w, h, progress, color) {
    if (!ctx) {
      return;
    }
    var p = easeOutCubic(clamp(progress, 0, 1));
    if (p <= 0.005 || w <= 0 || h <= 0) {
      return;
    }
    var curW = w * p;
    var slant = Math.min(12, h * 0.26);
    ctx.save();
    ctx.fillStyle = _rgba(color || '#FDE047', 0.36);
    ctx.beginPath();
    ctx.moveTo(x + slant, y);
    ctx.lineTo(x + curW + slant, y);
    ctx.lineTo(x + curW, y + h);
    ctx.lineTo(x, y + h);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function drawMagneticRings(ctx, x, y, t, color, maxRadius, ringCount) {
    if (!ctx || t <= 0) {
      return;
    }
    var ringColor = color || '#E68A00';
    var maxR = typeof maxRadius === 'number' && maxRadius > 10 ? maxRadius : 115;
    var count = Math.max(1, Math.min(6, Math.round(typeof ringCount === 'number' ? ringCount : 3)));
    var ramp = easeOutCubic(Math.min(1, t / 0.25));

    ctx.save();
    for (var i = 0; i < count; i++) {
      var phase = (t * 0.65 + i / count) % 1.0;
      var rad = lerp(18, maxR, easeOutCubic(phase));
      var alpha = (1.0 - phase) * (1.0 - phase) * 0.72 * ramp;
      if (alpha <= 0.02) {
        continue;
      }
      ctx.strokeStyle = _rgba(ringColor, alpha);
      ctx.lineWidth = lerp(4.0, 1.5, phase);
      ctx.setLineDash(i % 2 === 0 ? [] : [10, 7]);
      ctx.beginPath();
      ctx.arc(x, y, rad, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  }

  function _drawFourPointStar(ctx, cx, cy, outerR, angleRad, fillColor) {
    if (outerR < 1.5) {
      return;
    }
    var innerR = outerR * 0.26;
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(angleRad);
    ctx.beginPath();
    for (var idx = 0; idx < 8; idx++) {
      var theta = idx * (Math.PI * 0.25);
      var rad = idx % 2 === 0 ? outerR : innerR;
      var px = Math.cos(theta) * rad;
      var py = Math.sin(theta) * rad;
      if (idx === 0) {
        ctx.moveTo(px, py);
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.closePath();
    ctx.fillStyle = fillColor;
    ctx.fill();
    ctx.restore();
  }

  function drawSparkleField(ctx, box, t, count, color) {
    if (!ctx || t <= 0) {
      return;
    }
    var bx = 80;
    var by = 80;
    var bw = 1120;
    var bh = 560;
    if (Array.isArray(box) && box.length >= 4) {
      bx = Number(box[0]);
      by = Number(box[1]);
      bw = Number(box[2]);
      bh = Number(box[3]);
    } else if (box && typeof box === 'object') {
      bx = typeof box.x === 'number' ? box.x : bx;
      by = typeof box.y === 'number' ? box.y : by;
      bw = typeof box.w === 'number' ? box.w : typeof box.width === 'number' ? box.width : bw;
      bh = typeof box.h === 'number' ? box.h : typeof box.height === 'number' ? box.height : bh;
    }
    var n = Math.max(1, Math.min(40, Math.round(typeof count === 'number' ? count : 8)));
    var starColor = color || '#E68A00';
    var ramp = easeOutCubic(Math.min(1, t / 0.30));

    for (var i = 0; i < n; i++) {
      var sx = bx + _hash(i * 19.3 + 1.1) * bw;
      var sy = by + _hash(i * 37.7 + 4.9) * bh;
      var phase = _hash(i * 53.1 + 9.2) * Math.PI * 2;
      var baseSize = 8 + _hash(i * 11.7 + 2.3) * 12;
      var twinkle = (0.35 + 0.65 * (0.5 + 0.5 * Math.sin(t * 4.5 + phase))) * ramp;
      var rot = t * (i % 2 === 0 ? 0.9 : -0.9) + phase;
      _drawFourPointStar(ctx, sx, sy, baseSize * twinkle, rot, _rgba(starColor, 0.88 * twinkle));
    }
  }

  function drawFocusHalo(ctx, x, y, radius, t, color) {
    if (!ctx || t <= 0) {
      return;
    }
    var rad = typeof radius === 'number' && radius > 4 ? radius : 90;
    var haloColor = color || '#E68A00';
    var ramp = easeOutCubic(Math.min(1, t / 0.25));
    var breath = 1.0 + 0.05 * Math.sin(t * 4.2);
    var curR = rad * breath;

    ctx.save();
    var grad = ctx.createRadialGradient(x, y, curR * 0.2, x, y, curR * 1.18);
    grad.addColorStop(0, _rgba(haloColor, 0.20 * ramp));
    grad.addColorStop(0.7, _rgba(haloColor, 0.08 * ramp));
    grad.addColorStop(1, _rgba(haloColor, 0.0));
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(x, y, curR * 1.18, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = _rgba(haloColor, 0.78 * ramp);
    ctx.lineWidth = 3.5;
    ctx.setLineDash([14, 10]);
    ctx.lineDashOffset = -t * 38;
    ctx.beginPath();
    ctx.arc(x, y, curR, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  // -------------------------------------------------------------------------
  // Offscreen WebGL2 Soft Glow Shader (with Automatic Canvas 2D Fallback)
  // -------------------------------------------------------------------------
  var _glState = {
    initialized: false,
    supported: false,
    canvas: null,
    gl: null,
    program: null,
    vao: null,
    uColor: null,
    uTime: null,
    uIntensity: null,
  };

  function _ensureWebGL2Glow() {
    if (_glState.initialized) {
      return _glState.supported;
    }
    _glState.initialized = true;
    try {
      if (typeof document === 'undefined') {
        return false;
      }
      var offCanvas = document.createElement('canvas');
      offCanvas.width = 256;
      offCanvas.height = 256;
      var gl = offCanvas.getContext('webgl2', {
        alpha: true,
        premultipliedAlpha: false,
        antialias: true,
        preserveDrawingBuffer: true,
      });
      if (!gl) {
        return false;
      }

      var vsSrc =
        '#version 300 es\n' +
        'in vec2 a_pos;\n' +
        'out vec2 v_uv;\n' +
        'void main() {\n' +
        '  v_uv = a_pos * 0.5 + 0.5;\n' +
        '  gl_Position = vec4(a_pos, 0.0, 1.0);\n' +
        '}\n';

      var fsSrc =
        '#version 300 es\n' +
        'precision mediump float;\n' +
        'in vec2 v_uv;\n' +
        'uniform vec3 u_color;\n' +
        'uniform float u_time;\n' +
        'uniform float u_intensity;\n' +
        'out vec4 outColor;\n' +
        'void main() {\n' +
        '  vec2 p = (v_uv - 0.5) * 2.0;\n' +
        '  float r = length(p);\n' +
        '  float ang = atan(p.y, p.x);\n' +
        '  float rays = 0.84 + 0.16 * sin(ang * 8.0 + u_time * 2.4) * smoothstep(0.0, 0.5, r);\n' +
        '  float glow = exp(-r * r * 3.4) * smoothstep(1.0, 0.18, r) * rays;\n' +
        '  float alpha = clamp(glow * 0.58 * u_intensity, 0.0, 0.72);\n' +
        '  outColor = vec4(u_color, alpha);\n' +
        '}\n';

      function _compile(type, src) {
        var shader = gl.createShader(type);
        gl.shaderSource(shader, src);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
          gl.deleteShader(shader);
          return null;
        }
        return shader;
      }

      var vs = _compile(gl.VERTEX_SHADER, vsSrc);
      var fs = _compile(gl.FRAGMENT_SHADER, fsSrc);
      if (!vs || !fs) {
        return false;
      }
      var prog = gl.createProgram();
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        return false;
      }

      var vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      var buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(
        gl.ARRAY_BUFFER,
        new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
        gl.STATIC_DRAW
      );
      var loc = gl.getAttribLocation(prog, 'a_pos');
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);

      _glState.canvas = offCanvas;
      _glState.gl = gl;
      _glState.program = prog;
      _glState.vao = vao;
      _glState.uColor = gl.getUniformLocation(prog, 'u_color');
      _glState.uTime = gl.getUniformLocation(prog, 'u_time');
      _glState.uIntensity = gl.getUniformLocation(prog, 'u_intensity');
      _glState.supported = true;
      return true;
    } catch (_err) {
      return false;
    }
  }

  function renderWebGLGlow(ctx, x, y, radius, t, color) {
    if (!ctx || t <= 0) {
      return;
    }
    var rad = typeof radius === 'number' && radius > 4 ? radius : 110;
    var glowColor = color || '#E68A00';
    var ramp = easeOutCubic(Math.min(1, t / 0.25));
    var pulseAmp = (0.82 + 0.18 * Math.sin(t * 3.8)) * ramp;
    var rgb = _parseColorRgb(glowColor);

    if (_ensureWebGL2Glow()) {
      try {
        var gl = _glState.gl;
        gl.viewport(0, 0, 256, 256);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.useProgram(_glState.program);
        gl.uniform3f(_glState.uColor, rgb.r / 255, rgb.g / 255, rgb.b / 255);
        gl.uniform1f(_glState.uTime, t);
        gl.uniform1f(_glState.uIntensity, pulseAmp);
        gl.bindVertexArray(_glState.vao);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        gl.bindVertexArray(null);
        ctx.save();
        ctx.drawImage(_glState.canvas, x - rad, y - rad, rad * 2, rad * 2);
        ctx.restore();
        return;
      } catch (_glErr) {
        // Gracefully fall through to deterministic Canvas 2D radial glow
      }
    }

    // Graceful Canvas 2D radial gradient fallback
    ctx.save();
    var grad = ctx.createRadialGradient(x, y, rad * 0.08, x, y, rad);
    grad.addColorStop(0, _rgba(glowColor, 0.42 * pulseAmp));
    grad.addColorStop(0.55, _rgba(glowColor, 0.18 * pulseAmp));
    grad.addColorStop(1, _rgba(glowColor, 0.0));
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(x, y, rad, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  var SB = {
    version: '1.0.0',
    // Math & Easing
    clamp: clamp,
    lerp: lerp,
    easeOutCubic: easeOutCubic,
    easeInOutCubic: easeInOutCubic,
    easeOutBack: easeOutBack,
    spring: spring,
    pulse: pulse,
    // Camera
    applyCamera: applyCamera,
    // SAM RGBA Layer Animators
    drawLayerFloat: drawLayerFloat,
    drawLayerSway: drawLayerSway,
    drawLayerPulse: drawLayerPulse,
    drawLayerOrbit: drawLayerOrbit,
    // SVG Path + Whiteboard Storytelling Primitives
    drawSvgPath: drawSvgPath,
    drawAnimatedArrow: drawAnimatedArrow,
    drawFlowParticles: drawFlowParticles,
    drawDataChart: drawDataChart,
    drawMarkerHighlight: drawMarkerHighlight,
    drawMagneticRings: drawMagneticRings,
    drawSparkleField: drawSparkleField,
    drawFocusHalo: drawFocusHalo,
    renderWebGLGlow: renderWebGLGlow,
  };

  if (typeof Object.freeze === 'function') {
    Object.freeze(SB);
  }
  globalScope.SB = SB;
})(typeof window !== 'undefined' ? window : globalThis);
