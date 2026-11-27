/* Browser client for the Robotaxi simulator.
 *
 * The client never integrates physics: each animation frame it sends the current
 * keyboard state to the JAX backend over a WebSocket and draws the telemetry that
 * comes back.  Pausing simply stops sending frames.
 */
(function () {
  "use strict";

  // Collected so the headless smoke test can report real client-side failures.
  window.__errors = [];
  window.addEventListener("error", (event) => window.__errors.push(
    String((event.error && event.error.stack) || event.message)));
  window.addEventListener("unhandledrejection", (event) => {
    const reason = event.reason;
    window.__errors.push(String((reason && reason.stack) || reason));
  });

  const els = {};
  const named = [
    "conn", "reward-mode", "btn-start", "btn-pause", "btn-step", "btn-reset",
    "time-scale", "level", "seed", "btn-generate", "btn-random", "example",
    "btn-load-example", "btn-save-map", "file-map", "map-info", "opt-lidar",
    "opt-trail", "opt-velocity", "opt-forces", "opt-grid", "opt-wheels", "opt-contacts",
    "telemetry", "chart", "reward-info", "obs", "btn-record", "btn-stop-record",
    "btn-download-record", "record-info", "file-replay", "btn-ppo-l4", "btn-clear-replay", "replay-info", "view", "overlay-msg",
  ];
  for (const id of named) els[id] = document.getElementById(id);

  const renderer = window.RobotaxiRenderer.createRenderer(els.view, {});

  const state = {
    config: null,
    sessionId: null,
    map: null,
    latest: null,
    running: false,
    ws: null,
    inFlight: false,
    busy: false,
    idleWaiters: [],
    manualActive: false,
    manualStopWaiters: [],
    pendingRecording: null,
    keys: { throttle: 0, brake: 0, left: 0, right: 0 },
    rewardSamples: [],
    recording: false,
    replay: null,
    replayIndex: 0,
    playback: null,
    playbackIndex: 0,
    playbackSteps: 0,
    recordingStart: 0,
    recordedFrames: [],
    recordingMeta: {},
    timeScale: 1,
    accumulator: 0,
    lastFrame: 0,
  };

  const STEP_MS = 1000 / 60;

  // ------------------------------------------------------------------ helpers
  function showError(message) {
    window.__errors.push(message);
    els["overlay-msg"].textContent = message;
    els["overlay-msg"].classList.remove("hidden");
    window.setTimeout(() => els["overlay-msg"].classList.add("hidden"), 4000);
  }

  function setConnected(connected) {
    els.conn.textContent = connected ? "connected" : "disconnected";
    els.conn.className = "badge " + (connected ? "badge-on" : "badge-off");
  }

  async function api(path, options) {
    const response = await fetch(path, Object.assign({
      headers: { "Content-Type": "application/json" },
    }, options || {}));
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(payload.detail || (response.status + " " + response.statusText));
    }
    return payload;
  }

  function downloadJson(filename, data) {
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    link.click();
    URL.revokeObjectURL(url);
  }

  function actionFromKeys() {
    const throttle = state.keys.throttle ? 1 : (state.keys.brake ? -1 : 0);
    const steering = (state.keys.left ? 1 : 0) + (state.keys.right ? -1 : 0);
    return { throttle, steering: Math.max(-1, Math.min(1, steering)) };
  }

  // ------------------------------------------------------------------ rendering
  function paint() {
    renderer.render(state.latest, state.map);
  }

  const TELEMETRY_FIELDS = [
    ["speed", (v) => v.speed.toFixed(2) + " m/s"],
    ["v long / lat", (v) => v.v_long.toFixed(2) + " / " + v.v_lat.toFixed(2)],
    ["yaw rate", (v) => v.yaw_rate.toFixed(3) + " rad/s"],
    ["steering", (v) => v.steering_angle.toFixed(3) + " rad"],
    ["heading", (v) => v.heading.toFixed(3) + " rad"],
    ["x / y", (v) => v.x.toFixed(2) + " / " + v.y.toFixed(2)],
  ];

  function updatePanels(payload) {
    const v = payload.vehicle;
    const rows = TELEMETRY_FIELDS.map(([label, format]) =>
      "<dt>" + label + "</dt><dd>" + format(v) + "</dd>");
    rows.push("<dt>goal distance</dt><dd>" +
      (payload.telemetry ? payload.telemetry.goal_distance.toFixed(2) : "–") + " m</dd>");
    rows.push("<dt>collisions</dt><dd class=\"" +
      (payload.collision_count ? "bad" : "good") + "\">" + payload.collision_count + "</dd>");
    rows.push("<dt>wheel ω</dt><dd>" +
      v.wheel_omega.map((w) => w.toFixed(1)).join(" ") + "</dd>");
    rows.push("<dt>slip sat.</dt><dd>" +
      (payload.telemetry ? payload.telemetry.tire_saturation
        .map((s) => s.toFixed(2)).join(" ") : "–") + "</dd>");
    els.telemetry.innerHTML = rows.join("");

    for (const reward of (payload.step_rewards || (payload.reward !== undefined ? [payload.reward] : []))) {
      state.rewardSamples.push(reward);
    }
    if (state.rewardSamples.length > 400) state.rewardSamples.splice(0, state.rewardSamples.length - 400);
    const terms = payload.reward_terms || {};
    const rewardRows = [
      ["step", payload.reward !== undefined ? payload.reward.toFixed(4) : "–"],
      ["total", payload.episode_return.toFixed(3)],
      ["bonus", (terms.goal_bonus || 0).toFixed(2)],
      ["progress", (terms.progress || 0).toFixed(3)],
      ["time", (terms.time || 0).toFixed(4)],
      ["mode", payload.reward_mode],
    ].map(([k, val]) => "<dt>" + k + "</dt><dd>" + val + "</dd>");
    els["reward-info"].innerHTML = rewardRows.join("");
    window.RobotaxiRenderer.drawRewardChart(els.chart, state.rewardSamples, 1);
    window.RobotaxiRenderer.drawObservation(els.obs, payload.observation);
  }

  function applyState(payload) {
    state.latest = payload;
    window.__latest = payload;      // debug/automation hook
    updatePanels(payload);
    paint();
  }

  function applyMap(bundle) {
    if (bundle.map) {
      state.map = bundle.map;
      renderer.fit(bundle.map);
    }
    if (bundle.state) applyState(bundle.state);
    paint();
    updateMapInfo(bundle.map, bundle.validation);
  }

  function updateMapInfo(map, validation) {
    if (!map) { els["map-info"].textContent = "–"; return; }
    const count = (map.obstacles || []).length;
    let text = "seed " + map.seed + " · level " + map.difficulty + " · " +
      map.arena.type + " · " + count + " obstacles";
    if (validation) {
      text += " · " + (validation.ok ? "valid" : "INVALID");
      const metrics = validation.metrics || {};
      if (metrics.detour_factor !== undefined) {
        text += " · detour ×" + metrics.detour_factor.toFixed(2);
      }
      if (!validation.ok) text += ": " + (validation.errors || []).join("; ");
    }
    els["map-info"].textContent = text;
  }

  // ------------------------------------------------------------------ websocket
  function connect() {
    if (state.ws) {
      state.ws.onclose = null;
      state.ws.close();
      state.ws = null;
    }
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(
      protocol + "//" + window.location.host + "/ws/" + state.sessionId);
    ws.onopen = () => setConnected(true);
    ws.onclose = () => {
      setConnected(false); state.running = false; state.inFlight = false; state.manualActive = false;
      state.manualStopWaiters.splice(0).forEach((resolve) => resolve());
      state.pendingRecording = null;
      state.idleWaiters.splice(0).forEach((resolve) => resolve());
    };
    ws.onerror = () => setConnected(false);
    ws.onmessage = (event) => {
      const message = JSON.parse(event.data);
      if (state.inFlight && (message.type === "state" || message.type === "error")) {
        if (message.type === "state" && state.pendingRecording) {
          const pending = state.pendingRecording;
          for (let i = 0; i < (message.state.steps_executed || 0); i++) {
            pending.frames.push({step: pending.frames.length, ...pending.action});
          }
          els["record-info"].textContent = "recording… " + pending.frames.length + " frames";
        }
        state.pendingRecording = null;
        state.inFlight = false;
        state.idleWaiters.splice(0).forEach((resolve) => resolve());
      }
      if (message.type === "manual_stopped") state.manualStopWaiters.splice(0).forEach((resolve) => resolve());
      else if (message.type === "state") {
        applyState(message.state);
        if (state.manualActive && message.state.done) {
          state.manualActive = false; state.running = false;
          els["btn-start"].classList.remove("active");
        }
      }
      else if (message.type === "map") applyMap(message);
      else if (message.type === "error") showError(message.message);
    };
    state.ws = ws;
  }

  function send(message) {
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return false;
    state.ws.send(JSON.stringify(message));
    return true;
  }

  function manualControl(running) {
    return send(Object.assign({type: "manual_control", running, speed: state.timeScale}, actionFromKeys()));
  }

  async function stopManual() {
    if (!state.manualActive) return;
    state.manualActive = false;
    if (!manualControl(false)) return;
    await new Promise((resolve) => state.manualStopWaiters.push(resolve));
  }

  async function exclusive(operation) {
    if (state.busy) return;
    state.busy = true;
    state.running = false;
    state.accumulator = 0;
    els["btn-start"].classList.remove("active");
    try {
      await stopManual();
      if (state.inFlight) await new Promise((resolve) => state.idleWaiters.push(resolve));
      return await operation();
    } finally { state.busy = false; }
  }

  function requestStep(count = 1) {
    if (state.inFlight || state.busy) return false;
    const frame = state.replay && state.replay[state.replayIndex];
    if (state.replay && !frame) return false;
    const action = frame ? {throttle: frame.throttle, steering: frame.steering} : actionFromKeys();
    if (frame) {
      let same = 1;
      while (same < count && state.replayIndex + same < state.replay.length) {
        const next = state.replay[state.replayIndex + same];
        if (next.throttle !== frame.throttle || next.steering !== frame.steering) break;
        same++;
      }
      count = same;
    }
    if (send({ type: "step", throttle: action.throttle, steering: action.steering, count })) {
      if (frame) {
        state.replayIndex += count;
        els["replay-info"].textContent = "replay " + state.replayIndex + " / " + state.replay.length;
      }
      state.inFlight = true;
      if (state.recording) {
        state.pendingRecording = {frames: state.recordedFrames, action};
      }
      return count;
    }
    return 0;
  }

  function loop(timestamp) {
    window.requestAnimationFrame(loop);
    const dt = state.lastFrame ? timestamp - state.lastFrame : 0;
    state.lastFrame = timestamp;
    if (!state.running || !state.latest) return;
    if (state.manualActive) return;
    if (state.playback) {
      state.playbackSteps += dt * state.timeScale / STEP_MS;
      while (state.playbackIndex + 1 < state.playback.length &&
             state.playback[state.playbackIndex + 1].time <= state.playbackSteps) {
        state.playbackIndex++;
        applyState(state.playback[state.playbackIndex]);
      }
      els["replay-info"].textContent = "replay: " + Math.floor(state.playbackSteps) + " / " +
        state.playback[state.playback.length - 1].time + " steps";
      if (state.playbackIndex === state.playback.length - 1) {
        state.running = false;
        els["btn-start"].classList.remove("active");
      }
      return;
    }
    if (state.latest.done || (state.replay && state.replayIndex >= state.replay.length && !state.inFlight)) {
      state.running = false; els["btn-start"].classList.remove("active"); return;
    }
    state.accumulator += dt * state.timeScale;
    const count = Math.min(16, Math.floor(state.accumulator / STEP_MS));
    const sent = count > 0 ? requestStep(count) : 0;
    if (sent) state.accumulator -= sent * STEP_MS;
  }

  // ------------------------------------------------------------------ controls
  async function createSession(options) {
    const body = Object.assign({
      level: Number(els.level.value),
      seed: Number(els.seed.value),
      reward_mode: els["reward-mode"].value,
    }, options || {});
    const bundle = await api("/api/sessions", {
      method: "POST", body: JSON.stringify(body),
    });
    state.sessionId = bundle.session_id;
    state.rewardSamples = [];
    applyMap(bundle);
    connect();
    return bundle;
  }

  async function regenerate() {
    state.playback = null;
    return exclusive(async () => {
      if (!state.sessionId) { await createSession(); return; }
      state.replay = null; state.replayIndex = 0; els["replay-info"].textContent = "manual control";
      const bundle = await api("/api/sessions/" + state.sessionId + "/generate", {
        method: "POST",
        body: JSON.stringify({level: Number(els.level.value), seed: Number(els.seed.value)}),
      });
      state.rewardSamples = [];
      applyMap(bundle);
    });
  }

  async function resetEpisode() {
    if (state.playback) {
      state.running = false;
      state.playbackIndex = 0;
      state.playbackSteps = 0;
      state.rewardSamples = [];
      applyState(state.playback[0]);
      els["btn-start"].classList.remove("active");
      return;
    }
    return exclusive(async () => {
      if (!state.sessionId) return;
      const payload = await api("/api/sessions/" + state.sessionId + "/reset", { method: "POST" });
      state.rewardSamples = [];
      if (state.replay) state.replayIndex = 0;
      applyState(payload);
    });
  }

  async function loadExample(name) {
    state.playback = null;
    return exclusive(async () => {
    state.replay = null; state.replayIndex = 0; els["replay-info"].textContent = "manual control";
    const bundle = await api("/api/maps/examples/" + encodeURIComponent(name));
    await api("/api/sessions/" + state.sessionId + "/map", {
      method: "POST", body: JSON.stringify({ map: bundle.map }),
    });
    els.seed.value = bundle.map.seed;
    els.level.value = String(bundle.map.difficulty);
    const refreshed = await api("/api/sessions/" + state.sessionId);
    state.map = bundle.map;
    renderer.fit(bundle.map);
    state.rewardSamples = [];
    applyState(refreshed);
    updateMapInfo(bundle.map, bundle.validation);
    });
  }

  function bindKeys() {
    const mapping = {
      KeyW: "throttle", ArrowUp: "throttle",
      KeyS: "brake", ArrowDown: "brake",
      KeyA: "left", ArrowLeft: "left",
      KeyD: "right", ArrowRight: "right",
    };
    const clearKeys = () => {
      for (const key of Object.keys(state.keys)) state.keys[key] = 0;
      if (state.manualActive) manualControl(true);
    };
    window.addEventListener("blur", clearKeys);
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        clearKeys(); stopManual(); state.running = false; state.accumulator = 0; state.lastFrame = 0;
        els["btn-start"].classList.remove("active");
      }
    });
    window.addEventListener("keydown", (event) => {
      if (event.target && /input|select|textarea/i.test(event.target.tagName)) return;
      const key = mapping[event.code];
      if (key) { state.keys[key] = 1; if (state.manualActive) manualControl(true); event.preventDefault(); return; }
      if (event.code === "Space") {
        toggleRunning();
        event.preventDefault();
      } else if (event.code === "KeyR") {
        resetEpisode();
        event.preventDefault();
      }
    });
    window.addEventListener("keyup", (event) => {
      const key = mapping[event.code];
      if (key) { state.keys[key] = 0; if (state.manualActive) manualControl(true); event.preventDefault(); }
    });
  }

  async function toggleRunning() {
    if (!state.sessionId || state.busy) return;
    if (state.latest && state.latest.done) await resetEpisode();
    state.running = !state.running;
    if (!state.playback && !state.replay && !state.recording) {
      if (state.running) state.manualActive = manualControl(true);
      else await stopManual();
    }
    els["btn-start"].classList.toggle("active", state.running);
    if (state.running) state.accumulator = 0;
  }

  function bindCanvas() {
    let dragging = false;
    let last = null;
    els.view.addEventListener("wheel", (event) => {
      event.preventDefault();
      const rect = els.view.getBoundingClientRect();
      const px = (event.clientX - rect.left) * (els.view.width / rect.width);
      const py = (event.clientY - rect.top) * (els.view.height / rect.height);
      renderer.zoomAt(px, py, event.deltaY < 0 ? 1.1 : 1 / 1.1);
      paint();
    }, { passive: false });
    els.view.addEventListener("mousedown", (event) => {
      dragging = true; last = [event.clientX, event.clientY];
    });
    window.addEventListener("mouseup", () => { dragging = false; last = null; });
    window.addEventListener("mousemove", (event) => {
      if (!dragging || !last) return;
      const rect = els.view.getBoundingClientRect();
      const sx = els.view.width / rect.width;
      renderer.pan((event.clientX - last[0]) * sx, (event.clientY - last[1]) * sx);
      last = [event.clientX, event.clientY];
      paint();
    });
  }

  async function loadReplay(demo) {
      if (!state.sessionId) throw new Error("session not ready");
      state.playback = null;
        if (demo.format !== "robotaxi-demo" || demo.version !== 1 || !demo.map ||
            !Array.isArray(demo.frames) || !demo.frames.length ||
            !demo.frames.every(f => Number.isFinite(f.throttle) && Number.isFinite(f.steering) &&
              Math.abs(f.throttle) <= 1 && Math.abs(f.steering) <= 1)) {
          throw new Error("expected a self-contained robotaxi-demo with valid actions");
        }
        await exclusive(async () => {
          const mode = (demo.meta && demo.meta.reward_mode) || "stage1";
          if (!state.config.reward_modes.includes(mode)) throw new Error("unknown replay reward mode");
          await api("/api/sessions/" + state.sessionId + "/reward-mode", {
            method: "POST", body: JSON.stringify({ mode }),
          });
          els["reward-mode"].value = mode;
          const bundle = await api("/api/sessions/" + state.sessionId + "/map", {
            method: "POST", body: JSON.stringify({ map: demo.map }),
          });
          state.replay = demo.frames; state.replayIndex = 0; state.recording = false;
          state.rewardSamples = [];
          applyMap(bundle);
          els["replay-info"].textContent = "replay 0 / " + state.replay.length + " — press Start";
        });
  }

  function bindUi() {
    els["file-replay"].onchange = async (event) => {
      const file = event.target.files[0];
      if (!file) return;
      try { await loadReplay(JSON.parse(await file.text())); }
      catch (error) { showError("invalid replay: " + error.message); }
    };
    els["btn-ppo-l4"].onclick = async () => {
      try {
        els["replay-info"].textContent = "Loading replay…";
        const response = await fetch("/static/ppo256-l4-states.json");
        if (!response.ok) throw new Error("replay is not ready (HTTP " + response.status + ")");
        const demo = await response.json();
        if (!demo.map || !Array.isArray(demo.snapshots) || !demo.snapshots.length) throw new Error("invalid replay format");
        await exclusive(async () => {
          state.replay = null;
          state.playback = demo.snapshots;
          state.playbackIndex = 0;
          state.playbackSteps = 0;
          state.rewardSamples = [];
          applyMap({map: demo.map, state: demo.snapshots[0]});
        });
        state.running = true;
        els["btn-start"].classList.add("active");
      } catch (error) { showError("cannot load PPO demo: " + error.message); }
    };
    els["btn-clear-replay"].onclick = () => {
      state.running = false; state.replay = null; state.replayIndex = 0; state.playback = null;
      els["btn-start"].classList.remove("active");
      els["replay-info"].textContent = "manual control";
    };
    els["btn-start"].onclick = () => { if (!state.running) toggleRunning(); };
    els["btn-pause"].onclick = () => { if (state.running) toggleRunning(); };
    els["btn-reset"].onclick = resetEpisode;
    els["btn-step"].onclick = async () => { if (state.latest && state.latest.done) await resetEpisode(); requestStep(); };
    els["btn-generate"].onclick = () => regenerate().catch((e) => showError(e.message));
    els["btn-random"].onclick = () => {
      els.seed.value = String(Math.floor(Math.random() * 100000));
      regenerate().catch((e) => showError(e.message));
    };
    els["btn-load-example"].onclick = () => {
      const name = els.example.value;
      if (name) loadExample(name).catch((e) => showError(e.message));
    };
    els["btn-save-map"].onclick = () => {
      if (!state.map) return;
      downloadJson("map-seed" + state.map.seed + ".json", state.map);
    };
    els["file-map"].onchange = async (event) => {
      const file = event.target.files[0];
      if (!file || !state.sessionId) return;
      try {
        const parsed = JSON.parse(await file.text());
        await exclusive(async () => {
          state.replay = null; state.replayIndex = 0; els["replay-info"].textContent = "manual control";
          const bundle = await api("/api/sessions/" + state.sessionId + "/map", {
            method: "POST", body: JSON.stringify({ map: parsed }),
          });
          state.rewardSamples = [];
          applyMap(bundle);
        });
      } catch (error) {
        showError("invalid map: " + error.message);
      }
    };
    els["reward-mode"].onchange = async () => {
      if (!state.sessionId) return;
      try {
        await exclusive(async () => {
          const payload = await api(
            "/api/sessions/" + state.sessionId + "/reward-mode",
            { method: "POST", body: JSON.stringify({ mode: els["reward-mode"].value }) });
          state.rewardSamples = [];
          applyState(payload.state);
        });
      } catch (error) { showError(error.message); }
    };
    els["time-scale"].onchange = () => {
      state.timeScale = Number(els["time-scale"].value);
      if (state.manualActive) manualControl(true);
    };
    const display = {
      "opt-lidar": "lidar", "opt-trail": "trail", "opt-velocity": "velocity",
      "opt-forces": "forces", "opt-grid": "grid", "opt-wheels": "wheels",
      "opt-contacts": "contacts",
    };
    for (const [id, key] of Object.entries(display)) {
      els[id].onchange = () => {
        renderer.setDisplay({ [key]: els[id].checked });
        paint();
      };
    }

    els["btn-record"].onclick = async () => {
      await stopManual();
      state.recording = true;
      state.recordedFrames = [];
      state.recordingStart = Date.now();
      state.recordingMeta = {
        map_seed: state.map && state.map.seed,
        map_difficulty: state.map && state.map.difficulty,
        reward_mode: els["reward-mode"].value,
        created: new Date().toISOString(),
      };
      els["record-info"].textContent = "recording… 0 frames";
    };
    els["btn-stop-record"].onclick = async () => {
      state.recording = false;
      if (state.inFlight && state.pendingRecording) {
        await new Promise((resolve) => state.idleWaiters.push(resolve));
      }
      const seconds = ((Date.now() - state.recordingStart) / 1000).toFixed(1);
      els["record-info"].textContent = "stopped after " + seconds + " s · " +
        state.recordedFrames.length + " frames";
    };
    els["btn-download-record"].onclick = () => {
      if (!state.recordedFrames.length) { showError("nothing recorded yet"); return; }
      downloadJson("demo-" + Date.now() + ".json", {
        format: "robotaxi-demo",
        version: 1,
        meta: state.recordingMeta,
        map: state.map,          // self-contained: replayable without the session
        dt: 1 / 60,
        frames: state.recordedFrames,
      });
    };
  }

  async function bootstrap() {
    bindKeys();
    bindCanvas();
    bindUi();
    window.addEventListener("resize", () => {
      const rect = els.view.parentElement.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      renderer.resize(Math.round(rect.width * dpr), Math.round(rect.height * dpr));
      if (state.map) renderer.fit(state.map);
      paint();
    });
    window.dispatchEvent(new Event("resize"));

    try {
      state.config = await api("/api/config");
      // the drawing geometry is the physics geometry (no duplicated dimensions)
      renderer.setGeometry(state.config.vehicle);
      els.level.innerHTML = Object.entries(state.config.presets).map(([level, preset]) =>
        "<option value=\"" + level + "\">" + level + " — " + preset.name + "</option>").join("");
      els["reward-mode"].value = state.config.reward_modes.includes("stage1")
        ? "stage1" : state.config.reward_modes[0];
      const examples = await api("/api/maps/examples");
      els.example.innerHTML = "<option value=\"\">—</option>" +
        examples.examples.map((n) => "<option value=\"" + n + "\">" + n + "</option>").join("");
      await createSession();
    } catch (error) {
      showError("startup failed: " + error.message);
    }
    window.requestAnimationFrame(loop);
  }

  bootstrap();
})();
