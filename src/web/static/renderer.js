/* Canvas renderer for the Robotaxi simulator.
 *
 * Everything here is pure drawing: the renderer never integrates motion, never
 * resolves contacts and never decides rewards.  It receives the world state from
 * the JAX backend and paints it.  The only local geometry is layout (world ->
 * screen transform) and purely cosmetic wheel rectangles.
 */
(function (global) {
  "use strict";

  function createRenderer(canvas, options) {
    const ctx = canvas.getContext("2d");
    const opts = Object.assign({
      bodyLength: 2.0,
      bodyWidth: 0.9,
      wheelbase: 1.4,
      trackWidth: 0.9,
      wheelLength: 0.32,
      wheelWidth: 0.14,
      lidarMaxRange: 20,
    }, options || {});

    // Dimensions come from the backend (/api/config -> vehicle) so the drawing
    // cannot drift from the physics body.  The defaults above are only a
    // fallback for the very first frame.
    function setGeometry(vehicle) {
      if (!vehicle) return;
      if (vehicle.body_length) opts.bodyLength = vehicle.body_length;
      if (vehicle.body_width) opts.bodyWidth = vehicle.body_width;
      if (vehicle.wheelbase) opts.wheelbase = vehicle.wheelbase;
      if (vehicle.track_width) opts.trackWidth = vehicle.track_width;
      if (vehicle.wheel_radius) {
        opts.wheelLength = Math.max(0.18, 2 * vehicle.wheel_radius);
        opts.wheelWidth = Math.max(0.1, 0.5 * vehicle.wheel_radius);
      }
      view.fitted = false;
    }

    const view = { scale: 25, ox: 0, oy: 0, zoom: 1, panX: 0, panY: 0, fitted: false };
    const display = {
      lidar: true, trail: true, velocity: true, forces: false, grid: true,
      wheels: true, contacts: true,
    };

    // ---------------------------------------------------------------- transforms
    function fit(map) {
      const outline = (map && map.outline) || [[0, 0], [32, 0], [32, 24], [0, 24]];
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      for (const [x, y] of outline) {
        minX = Math.min(minX, x); maxX = Math.max(maxX, x);
        minY = Math.min(minY, y); maxY = Math.max(maxY, y);
      }
      const pad = 26;
      const w = canvas.width - 2 * pad;
      const h = canvas.height - 2 * pad;
      view.scale = Math.min(w / Math.max(maxX - minX, 1e-3), h / Math.max(maxY - minY, 1e-3));
      view.cx = (minX + maxX) / 2;
      view.cy = (minY + maxY) / 2;
      view.zoom = 1;
      view.panX = 0;
      view.panY = 0;
      view.fitted = true;
    }

    function worldToScreen(x, y) {
      const s = view.scale * view.zoom;
      return [
        canvas.width / 2 + (x - view.cx) * s + view.panX,
        canvas.height / 2 - (y - view.cy) * s + view.panY,
      ];
    }

    function screenToWorld(px, py) {
      const s = view.scale * view.zoom;
      return [
        view.cx + (px - canvas.width / 2 - view.panX) / s,
        view.cy - (py - canvas.height / 2 - view.panY) / s,
      ];
    }

    function setDisplay(next) { Object.assign(display, next); }

    function zoomAt(px, py, factor) {
      const before = screenToWorld(px, py);
      view.zoom = Math.max(0.35, Math.min(8, view.zoom * factor));
      const after = screenToWorld(px, py);
      const s = view.scale * view.zoom;
      view.panX += (after[0] - before[0]) * s;
      view.panY -= (after[1] - before[1]) * s;
    }

    function pan(dx, dy) { view.panX += dx; view.panY += dy; }

    // ---------------------------------------------------------------- primitives
    function polygon(points, fill, stroke, lineWidth) {
      if (!points || points.length < 3) return;
      ctx.beginPath();
      points.forEach(([x, y], i) => {
        const [sx, sy] = worldToScreen(x, y);
        if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
      });
      ctx.closePath();
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lineWidth || 2; ctx.stroke(); }
    }

    function circle(cx, cy, r, fill, stroke, lineWidth) {
      const [sx, sy] = worldToScreen(cx, cy);
      const sr = Math.max(r * view.scale * view.zoom, 0.6);
      ctx.beginPath();
      ctx.arc(sx, sy, sr, 0, Math.PI * 2);
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lineWidth || 1.5; ctx.stroke(); }
    }

    function line(x0, y0, x1, y1, stroke, lineWidth, dash) {
      const a = worldToScreen(x0, y0);
      const b = worldToScreen(x1, y1);
      ctx.save();
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lineWidth || 1;
      ctx.stroke();
      ctx.restore();
    }

    function arrow(x0, y0, x1, y1, stroke, lineWidth) {
      line(x0, y0, x1, y1, stroke, lineWidth);
      const a = worldToScreen(x0, y0);
      const b = worldToScreen(x1, y1);
      const ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
      const head = 6;
      ctx.beginPath();
      ctx.moveTo(b[0], b[1]);
      ctx.lineTo(b[0] - head * Math.cos(ang - 0.4), b[1] - head * Math.sin(ang - 0.4));
      ctx.lineTo(b[0] - head * Math.cos(ang + 0.4), b[1] - head * Math.sin(ang + 0.4));
      ctx.closePath();
      ctx.fillStyle = stroke;
      ctx.fill();
    }

    function text(str, x, y, color, size, align) {
      ctx.fillStyle = color || "#d7dee8";
      ctx.font = (size || 11) + "px SF Mono, Menlo, monospace";
      ctx.textAlign = align || "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(str, x, y);
    }

    // ---------------------------------------------------------------- main draw
    function drawGrid(outline) {
      if (!display.grid) return;
      const step = 2;
      const [x0, y1] = screenToWorld(0, 0);
      const [x1, y0] = screenToWorld(canvas.width, canvas.height);
      ctx.save();
      if (outline && outline.length >= 3) {
        ctx.beginPath();
        outline.forEach(([x, y], i) => {
          const [sx, sy] = worldToScreen(x, y);
          if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
        });
        ctx.closePath();
        ctx.clip();
      }
      ctx.strokeStyle = "rgba(120, 145, 175, 0.11)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let x = Math.floor(x0 / step) * step; x <= x1; x += step) {
        const [sx] = worldToScreen(x, 0);
        ctx.moveTo(sx, 0); ctx.lineTo(sx, canvas.height);
      }
      for (let y = Math.floor(y0 / step) * step; y <= y1; y += step) {
        const [, sy] = worldToScreen(0, y);
        ctx.moveTo(0, sy); ctx.lineTo(canvas.width, sy);
      }
      ctx.stroke();
      ctx.restore();
    }

    function drawMap(map) {
      if (!map) return;
      polygon(map.outline, "rgba(28, 39, 51, 0.92)", "#6b8299", 2.5);
      for (const o of map.obstacles || []) {
        circle(o.x, o.y, o.radius, "rgba(255, 107, 107, 0.28)", "#ff6b6b", 1.6);
      }
      const g = map.goal;
      if (g) {
        circle(g.x, g.y, g.radius, "rgba(126, 231, 135, 0.18)", "#7ee787", 2);
        const [gx, gy] = worldToScreen(g.x, g.y);
        text("GOAL", gx, gy - g.radius * view.scale * view.zoom - 6, "#7ee787", 10, "center");
      }
      const s = map.start;
      if (s) {
        const [sx, sy] = worldToScreen(s.x, s.y);
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "rgba(76, 194, 255, 0.75)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(sx, sy, 8, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
        text("START", sx, sy - 13, "rgba(76, 194, 255, 0.85)", 10, "center");
      }
    }

    function drawTrail(trail) {
      if (!display.trail || !trail || trail.length < 2) return;
      ctx.beginPath();
      trail.forEach(([x, y], i) => {
        const [sx, sy] = worldToScreen(x, y);
        if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
      });
      ctx.strokeStyle = "rgba(76, 194, 255, 0.55)";
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    function drawLidar(state) {
      if (!display.lidar || !state.lidar) return;
      const v = state.vehicle;
      const maxRange = state.lidar.max_range || opts.lidarMaxRange;
      const distances = state.lidar.distance || [];
      const directions = state.lidar.directions || [];
      // The backend casts the rays from the vehicle centre (the centre of mass
      // and the collision-body centre), so the overlay starts exactly there.
      // `origin` comes from the payload; the vehicle position is only a
      // fallback for the very first frame.
      const origin = state.lidar.origin;
      const ox = origin ? origin[0] : v.x;
      const oy = origin ? origin[1] : v.y;
      for (let i = 0; i < distances.length; i++) {
        const d = Math.min(distances[i], maxRange);
        const hit = distances[i] < maxRange - 1e-3;
        const [dx, dy] = directions[i] || [Math.cos(v.heading), Math.sin(v.heading)];
        const ex = ox + dx * d;
        const ey = oy + dy * d;
        const near = 1 - d / maxRange;
        const color = hit
          ? "rgba(" + Math.round(120 + 135 * near) + "," + Math.round(220 - 120 * near) + ",120,"
            + (0.10 + 0.42 * near).toFixed(3) + ")"
          : "rgba(76, 194, 255, 0.07)";
        line(ox, oy, ex, ey, color, 1);
        if (hit) {
          const [px, py] = worldToScreen(ex, ey);
          ctx.fillStyle = "rgba(255, 220, 120, 0.85)";
          ctx.fillRect(px - 1.2, py - 1.2, 2.4, 2.4);
        }
      }
    }

    function drawVehicle(state) {
      const v = state.vehicle;
      const [sx, sy] = worldToScreen(v.x, v.y);
      const s = view.scale * view.zoom;
      ctx.save();
      ctx.translate(sx, sy);
      ctx.rotate(-v.heading);
      const L = opts.bodyLength * s;
      const W = opts.bodyWidth * s;

      if (display.wheels) {
        const angles = v.wheel_steering_angles || [0, 0, 0, 0];
        const positions = [
          [opts.wheelbase / 2, opts.trackWidth / 2],
          [opts.wheelbase / 2, -opts.trackWidth / 2],
          [-opts.wheelbase / 2, opts.trackWidth / 2],
          [-opts.wheelbase / 2, -opts.trackWidth / 2],
        ];
        for (let i = 0; i < 4; i++) {
          const [fx, fy] = positions[i];
          ctx.save();
          ctx.translate(fx * s, -fy * s);
          ctx.rotate(-(angles[i] || 0));
          ctx.fillStyle = "#20262e";
          ctx.strokeStyle = "#5d6b7e";
          ctx.lineWidth = 1;
          const wl = opts.wheelLength * s;
          const ww = opts.wheelWidth * s;
          ctx.fillRect(-wl / 2, -ww / 2, wl, ww);
          ctx.strokeRect(-wl / 2, -ww / 2, wl, ww);
          // spin marker: the wheel's own rotation angle, straight from the JAX
          // state (negative wheel_omega in reverse -> spokes turn the other way)
          const rot = (v.wheel_rotation && v.wheel_rotation[i]) || 0;
          // Top view: rotation around the axle moves a tread mark along the
          // tyre, rather than spinning a spoke in the ground plane.
          const treadX = Math.sin(rot) * wl * 0.38;
          ctx.strokeStyle = "#8fa3bd";
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(treadX, -ww / 2);
          ctx.lineTo(treadX, ww / 2);
          ctx.stroke();
          ctx.restore();
        }
      }

      ctx.fillStyle = "rgba(76, 194, 255, 0.28)";
      ctx.strokeStyle = "#4cc2ff";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.roundRect ? ctx.roundRect(-L / 2, -W / 2, L, W, Math.min(6, W / 3))
                    : ctx.rect(-L / 2, -W / 2, L, W);
      ctx.fill();
      ctx.stroke();

      // nose marker
      ctx.beginPath();
      ctx.moveTo(L / 2 - 3, 0);
      ctx.lineTo(L / 2 - 12, -W / 3);
      ctx.lineTo(L / 2 - 12, W / 3);
      ctx.closePath();
      ctx.fillStyle = "#4cc2ff";
      ctx.fill();
      ctx.restore();
    }

    function drawContacts(state) {
      const telemetry = state.telemetry;
      if (!telemetry || !telemetry.contact_points) return;
      const points = telemetry.contact_points;
      const normals = telemetry.contact_normals || [];
      const active = telemetry.contact_active || [];
      for (let i = 0; i < points.length; i++) {
        if (active.length && !active[i]) continue;
        const [wx, wy] = points[i];
        const [px, py] = worldToScreen(wx, wy);
        ctx.fillStyle = "#ff6b6b";
        ctx.beginPath();
        ctx.arc(px, py, 3, 0, Math.PI * 2);
        ctx.fill();
        const n = normals[i];
        if (n) {
          // the normal is the direction the car is pushed; draw it 1 m long
          const length = 1.0;
          const [ex, ey] = worldToScreen(wx + n[0] * length, wy + n[1] * length);
          line(px, py, ex, ey, "rgba(255, 107, 107, 0.9)", 1.5);
        }
      }
    }

    function drawMotion(state) {
      const v = state.vehicle;
      if (display.velocity) {
        const vx = v.v_long * Math.cos(v.heading) - v.v_lat * Math.sin(v.heading);
        const vy = v.v_long * Math.sin(v.heading) + v.v_lat * Math.cos(v.heading);
        arrow(v.x, v.y, v.x + vx * 0.35, v.y + vy * 0.35, "rgba(126, 231, 135, 0.9)", 1.8);
      }
      if (display.forces) {
        const forces = v.wheel_forces || [];
        const positions = [
          [opts.wheelbase / 2, opts.trackWidth / 2],
          [opts.wheelbase / 2, -opts.trackWidth / 2],
          [-opts.wheelbase / 2, opts.trackWidth / 2],
          [-opts.wheelbase / 2, -opts.trackWidth / 2],
        ];
        const cos = Math.cos(v.heading), sin = Math.sin(v.heading);
        for (let i = 0; i < 4; i++) {
          const fx = forces[2 * i], fy = forces[2 * i + 1];
          if (fx === undefined) continue;
          const [bx, by] = positions[i];
          const px = v.x + bx * cos - by * sin;
          const py = v.y + bx * sin + by * cos;
          const scale = 1 / 1200;
          const worldFx = fx * cos - fy * sin;
          const worldFy = fx * sin + fy * cos;
          arrow(px, py, px + worldFx * scale, py + worldFy * scale, "rgba(240, 180, 41, 0.9)", 1.4);
        }
      }
    }

    function drawHud(state) {
      const v = state.vehicle;
      text(state.reward_mode.toUpperCase(), 12, 20, "#4cc2ff", 12);
      text("speed " + v.speed.toFixed(2) + " m/s", 12, 38, "#d7dee8", 12);
      text("t = " + state.sim_time.toFixed(2) + " s   step " + state.time, 12, 56,
           "#8b97a8", 11);
      text("return " + state.episode_return.toFixed(2), 12, 74, "#7ee787", 11);
      const collisions = state.collision_count || 0;
      text("collisions " + collisions, 12, 92, collisions ? "#ff6b6b" : "#8b97a8", 11);
      if (state.done) {
        const label = state.done_reason === 1 ? "GOAL REACHED"
          : state.done_reason === 2 ? "TIME LIMIT" : "EPISODE OVER";
        ctx.fillStyle = "rgba(0,0,0,0.55)";
        ctx.fillRect(0, canvas.height / 2 - 34, canvas.width, 68);
        text(label, canvas.width / 2, canvas.height / 2 - 4,
             state.done_reason === 1 ? "#7ee787" : "#f0b429", 20, "center");
        text("press R or Reset to restart", canvas.width / 2, canvas.height / 2 + 18,
             "#8b97a8", 12, "center");
      }
      if (state.telemetry && state.telemetry.contact_count > 0) {
        ctx.save();
        ctx.strokeStyle = "rgba(255, 107, 107, 0.9)";
        ctx.lineWidth = 2;
        ctx.strokeRect(1, 1, canvas.width - 2, canvas.height - 2);
        ctx.restore();
      }
    }

    function render(state, map) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "#0a0d12";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      if (!view.fitted) fit(map);
      drawGrid(map && map.outline);
      drawMap(map);
      if (state) {
        drawTrail(state.trail);
        drawLidar(state);
        drawMotion(state);
        drawVehicle(state);
        if (display.contacts) drawContacts(state);
        drawHud(state);
      } else {
        text("no state", canvas.width / 2, canvas.height / 2, "#8b97a8", 14, "center");
      }
    }

    return {
      render, fit, setDisplay, setGeometry, display, view, zoomAt, pan,
      screenToWorld, worldToScreen,
      resize(width, height) { canvas.width = width; canvas.height = height; view.fitted = false; },
    };
  }

  /* ---------------------------------------------------------------- mini charts */
  function drawRewardChart(canvas, samples, budget) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0f141b";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(120, 145, 175, 0.25)";
    ctx.beginPath();
    ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2);
    ctx.stroke();
    const n = Math.max(samples.length, 2);
    const maxAbs = Math.max(0.05, ...samples.map(Math.abs), budget || 0);
    ctx.beginPath();
    samples.forEach((value, i) => {
      const x = (i / (n - 1)) * w;
      const y = h / 2 - (value / maxAbs) * (h / 2 - 4);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#4cc2ff";
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }

  function drawObservation(canvas, vector) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0f141b";
    ctx.fillRect(0, 0, w, h);
    if (!vector || !vector.length) return;
    const barW = w / vector.length;
    for (let i = 0; i < vector.length; i++) {
      const value = Math.max(-1, Math.min(1, vector[i]));
      const magnitude = Math.abs(value) * (h / 2 - 4);
      const x = i * barW;
      ctx.fillStyle = i < 32
        ? "rgba(76, 194, 255, " + (0.25 + 0.6 * Math.min(1, Math.abs(value))).toFixed(2) + ")"
        : "rgba(126, 231, 135, 0.85)";
      if (value >= 0) ctx.fillRect(x + 0.5, h / 2 - magnitude, Math.max(barW - 1, 1), magnitude);
      else ctx.fillRect(x + 0.5, h / 2, Math.max(barW - 1, 1), magnitude);
    }
    ctx.strokeStyle = "rgba(120, 145, 175, 0.3)";
    ctx.beginPath();
    ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2);
    ctx.stroke();
  }

  global.RobotaxiRenderer = { createRenderer, drawRewardChart, drawObservation };
})(window);
