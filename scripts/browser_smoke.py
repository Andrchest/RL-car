"""Real-browser smoke test for the simulator (headless Firefox via Selenium).

Not part of the pytest suite: it needs a browser and a running server.  Install
``selenium`` (``pip install -r requirements-dev.txt``), start the server, then::

    PYTHONPATH=src python -m uvicorn web.app:app --port 8010 &
    python scripts/browser_smoke.py

It verifies that the page boots, the WebSocket connects, the canvas is actually
painted (pixel statistics), keyboard input moves and turns the car, ``S``
reverses it (negative ``v_long`` and decreasing wheel rotation), the collision
contacts of the oriented box show up in the telemetry and are drawn by the
overlay, the panels update, a level-3 map can be generated from the UI, and demo
recording works.
Screenshots are written to ``reports/screenshots/``.

The Firefox binary is taken from ``FIREFOX_BINARY`` (default: the snap path used
on the development machine) and can be overridden::

    FIREFOX_BINARY=/usr/lib/firefox/firefox python scripts/browser_smoke.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.firefox.options import Options

URL = os.environ.get("SIM_URL", "http://127.0.0.1:8010/")
OUT = Path(__file__).resolve().parents[1] / "reports" / "screenshots"
OUT.mkdir(exist_ok=True)


def canvas_stats(driver, element_id="view"):
    """Count non-background pixels and report the dominant colours."""
    script = """
    const c = document.getElementById(arguments[0]);
    const ctx = c.getContext('2d');
    const data = ctx.getImageData(0, 0, c.width, c.height).data;
    let nonEmpty = 0, blue = 0, green = 0, red = 0;
    for (let i = 0; i < data.length; i += 4) {
      const r = data[i], g = data[i + 1], b = data[i + 2];
      if (r > 12 || g > 14 || b > 20) nonEmpty++;
      if (b > 120 && b > r + 40 && b > g + 20) blue++;
      if (g > 120 && g > r + 40 && g > b + 10) green++;
      if (r > 120 && r > g + 40 && r > b + 40) red++;
    }
    return {width: c.width, height: c.height, nonEmpty: nonEmpty,
            blue: blue, green: green, red: red};
    """
    return driver.execute_script(script, element_id)


def canvas_signature(driver, element_id="view"):
    """Cheap pixel hash of the canvas, used to prove that a redraw happened."""
    script = """
    const c = document.getElementById(arguments[0]);
    const data = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    let h = 0;
    for (let i = 0; i < data.length; i += 4) {
      h = (h * 31 + data[i] * 3 + data[i + 1] * 5 + data[i + 2] * 7) % 2147483647;
    }
    return h;
    """
    return driver.execute_script(script, element_id)


def text_of(driver, element_id):
    return driver.execute_script(
        "return document.getElementById(arguments[0]).textContent;", element_id)


def main() -> int:
    options = Options()
    options.binary_location = os.environ.get(
        "FIREFOX_BINARY", "/snap/firefox/current/usr/lib/firefox/firefox")
    options.add_argument("-headless")
    options.add_argument("--width=1500")
    options.add_argument("--height=950")
    driver = webdriver.Firefox(options=options)
    results = {}
    try:
        driver.set_window_size(1500, 950)
        driver.get(URL)
        time.sleep(4.0)          # let bootstrap() create a session and connect

        results["title"] = driver.title
        results["connected"] = text_of(driver, "conn")
        results["map_info"] = text_of(driver, "map-info")
        results["telemetry_len"] = len(text_of(driver, "telemetry"))
        results["canvas_idle"] = canvas_stats(driver)
        driver.save_screenshot(str(OUT / "browser_idle.png"))

        # telemetry before driving
        before = driver.execute_script(
            "return document.getElementById('telemetry').textContent;")

        # press play, then hold throttle + left steering for 2 seconds
        driver.find_element(By.ID, "btn-start").click()
        before_state = driver.execute_script("return window.__latest;")
        press = "window.dispatchEvent(new KeyboardEvent('keydown', {code: %r}));"
        release = "window.dispatchEvent(new KeyboardEvent('keyup', {code: %r}));"
        driver.execute_script(press % "KeyW")
        time.sleep(1.2)
        driver.execute_script(press % "KeyA")
        time.sleep(1.5)
        driver.execute_script(release % "KeyW")
        driver.execute_script(release % "KeyA")
        after_state = driver.execute_script("return window.__latest;")
        results["drove"] = {
            "speed_before": before_state["vehicle"]["speed"],
            "speed_after": after_state["vehicle"]["speed"],
            "dx": after_state["vehicle"]["x"] - before_state["vehicle"]["x"],
            "dheading": after_state["vehicle"]["heading"] - before_state["vehicle"]["heading"],
            "steps": after_state["time"] - before_state["time"],
            "return": after_state["episode_return"],
        }
        driver.execute_script(
            "window.dispatchEvent(new KeyboardEvent('keyup', {code: 'KeyW'}));"
            "window.dispatchEvent(new KeyboardEvent('keyup', {code: 'KeyA'}));")
        time.sleep(0.8)

        results["telemetry_after"] = driver.execute_script(
            "return document.getElementById('telemetry').textContent;")
        results["changed"] = results["telemetry_after"] != before
        results["canvas_driving"] = canvas_stats(driver)
        results["reward_info"] = text_of(driver, "reward-info")
        results["observation_canvas"] = canvas_stats(driver, "obs")
        results["chart_canvas"] = canvas_stats(driver, "chart")
        driver.save_screenshot(str(OUT / "browser_driving.png"))

        # pause, reset, and check the HUD/episode bookkeeping survives
        driver.find_element(By.ID, "btn-pause").click()
        time.sleep(0.3)
        driver.find_element(By.ID, "btn-reset").click()
        time.sleep(0.8)
        results["after_reset"] = driver.execute_script(
            "return document.getElementById('telemetry').textContent;")

        # --- reverse: S must produce negative v_long and backwards wheel spin --
        driver.find_element(By.ID, "btn-reset").click()
        time.sleep(0.5)
        driver.find_element(By.ID, "btn-start").click()
        rev_before = driver.execute_script("return window.__latest;")
        driver.execute_script(press % "KeyS")
        time.sleep(1.6)
        driver.execute_script(release % "KeyS")
        rev_after = driver.execute_script("return window.__latest;")
        results["reverse"] = {
            "v_long": rev_after["vehicle"]["v_long"],
            "dx": rev_after["vehicle"]["x"] - rev_before["vehicle"]["x"],
            # wheel_omega is the raw spin rate: negative means the wheels turn
            # backwards (wheel_rotation itself is stored modulo 2*pi)
            "wheel_omega": rev_after["vehicle"]["wheel_omega"],
            "steps": rev_after["time"] - rev_before["time"],
        }
        driver.save_screenshot(str(OUT / "browser_reverse.png"))
        driver.find_element(By.ID, "btn-pause").click()
        time.sleep(0.3)

        # console errors?
        results["js_errors"] = driver.execute_script(
            "return (window.__errors || []).slice(0, 5);")
        results["history"] = driver.execute_script("return window.history.length;")

        # generate a hard map from the UI and check obstacles get drawn
        driver.execute_script("document.getElementById('level').value = '3';"
                              "document.getElementById('seed').value = '11';")
        driver.find_element(By.ID, "btn-generate").click()
        time.sleep(3.0)
        results["map_info_level3"] = text_of(driver, "map-info")
        results["canvas_level3"] = canvas_stats(driver)
        driver.save_screenshot(str(OUT / "browser_level3.png"))

        # --- collision contacts: press the box against a wall ---------------------
        driver.find_element(By.ID, "btn-reset").click()
        time.sleep(0.4)
        driver.find_element(By.ID, "btn-start").click()
        driver.execute_script(press % "KeyW")
        driver.execute_script(press % "KeyA")     # leave the straight line to the goal
        time.sleep(2.0)
        driver.execute_script(release % "KeyA")
        contact_state = None
        live_stats = None
        max_contacts = 0
        max_collisions = 0
        for _ in range(40):                       # up to ~20 s of browser time
            time.sleep(0.25)
            sample = driver.execute_script("return window.__latest;")
            sample_tel = (sample or {}).get("telemetry") or {}
            count = sample_tel.get("contact_count", 0)
            max_collisions = max(max_collisions,
                                 int((sample or {}).get("collision_count", 0)))
            if count > max_contacts:
                max_contacts = count
                contact_state = sample
                live_stats = canvas_stats(driver)
                driver.save_screenshot(str(OUT / "browser_contact.png"))
            if (sample or {}).get("done"):
                break
        driver.execute_script(release % "KeyW")
        driver.find_element(By.ID, "btn-pause").click()
        telemetry = ((contact_state or {}).get("telemetry")) or {}
        active = [bool(a) for a in (telemetry.get("contact_active") or [])]

        # the overlay itself is checked deterministically: render a synthetic
        # contact on an offscreen canvas and compare the pixels with the overlay
        # on and off (no animation frames in between)
        overlay = driver.execute_script("""
          const make = () => { const c = document.createElement('canvas');
                               c.width = 320; c.height = 320; return c; };
          const hash = (c) => { const d = c.getContext('2d')
              .getImageData(0, 0, c.width, c.height).data;
              let h = 0;
              for (let i = 0; i < d.length; i += 4) {
                h = (h * 31 + d[i] * 3 + d[i + 1] * 5 + d[i + 2] * 7) % 2147483647; }
              return h; };
          const map = {outline: [[0, 0], [30, 0], [30, 30], [0, 30]],
                       obstacles: [], goal: {x: 20, y: 25, radius: 1},
                       start: {x: 5, y: 5, heading: 0}};
          const state = {vehicle: {x: 15, y: 15, heading: 0, v_long: 1, v_lat: 0,
                                   yaw_rate: 0, speed: 1, wheel_omega: [0, 0, 0, 0],
                                   wheel_rotation: [0, 0, 0, 0],
                                   wheel_steering_angles: [0, 0, 0, 0],
                                   wheel_forces: [[0, 0], [0, 0], [0, 0], [0, 0]]},
                         telemetry: {contact_points: [[16, 15.4], [16, 14.6]],
                                     contact_normals: [[1, 0], [1, 0]],
                                     contact_active: [true, true],
                                     contact_count: 2},
                         trail: [[10, 12], [13, 14]], time: 1, sim_time: 0.01,
                         episode_return: 0, collision_count: 1, done: false,
                         reward_mode: 'stage1', done_reason: 0};
          const c = make();
          const r = window.RobotaxiRenderer.createRenderer(c, {});
          r.setGeometry({body_length: 2.0, body_width: 0.9, wheelbase: 1.4,
                         track_width: 0.9, wheel_radius: 0.28});
          r.fit(map); r.setDisplay({lidar: false, grid: false, trail: false});
          r.render(state, map); const on = hash(c);
          r.setDisplay({contacts: false}); r.render(state, map); const off = hash(c);
          r.setDisplay({contacts: true}); r.render(state, map); const again = hash(c);
          return {on: on, off: off, again: again,
                  changes: on !== off, restores: again === on};
        """)

        results["contacts"] = {
            "max_contact_count": max_contacts,
            "active": sum(active),
            "penetration": telemetry.get("penetration", None),
            "points": len(telemetry.get("contact_points") or []),
            "normals": len(telemetry.get("contact_normals") or []),
            "collisions_total": max(max_collisions,
                                    int((contact_state or {}).get("collision_count", 0))),
            "red_pixels": (live_stats or {}).get("red", 0),
            "overlay_changes_canvas": overlay["changes"],
            "overlay_restores_canvas": overlay["restores"],
        }

        # LiDAR overlay: rays must start at the centre of mass, which is where
        # the backend casts them.  One backwards ray (heading 0 -> -y) with a 3 m
        # hit lands at (15, 12) from the centre; the retired nose-anchored
        # overlay started the same ray at x + body_length / 2 and therefore
        # painted the hit marker at (16, 12).  Rendering a single ray on an
        # offscreen canvas makes that difference a two-pixel assertion.
        lidar = driver.execute_script("""
          const make = () => { const c = document.createElement('canvas');
                               c.width = 320; c.height = 320; return c; };
          const map = {outline: [[0, 0], [30, 0], [30, 30], [0, 30]],
                       obstacles: [], goal: {x: 25, y: 25, radius: 1},
                       start: {x: 15, y: 15, heading: 0}};
          const state = {vehicle: {x: 15, y: 15, heading: 0, v_long: 0, v_lat: 0,
                                   yaw_rate: 0, speed: 0, wheel_omega: [0, 0, 0, 0],
                                   wheel_rotation: [0, 0, 0, 0],
                                   wheel_steering_angles: [0, 0, 0, 0],
                                   wheel_forces: [[0, 0], [0, 0], [0, 0], [0, 0]]},
                         lidar: {origin: [15, 15], distance: [3.0],
                                 directions: [[0, -1]], max_range: 20},
                         trail: [], time: 0, sim_time: 0, episode_return: 0,
                         collision_count: 0, done: false, reward_mode: 'stage1',
                         done_reason: 0};
          const c = make();
          const r = window.RobotaxiRenderer.createRenderer(c, {});
          r.setGeometry({body_length: 2.0, body_width: 0.9, wheelbase: 1.4,
                         track_width: 0.9, wheel_radius: 0.28});
          r.fit(map);
          r.setDisplay({lidar: true, grid: false, trail: false, velocity: false,
                        forces: false, wheels: false, contacts: false});
          r.render(state, map);
          const ctx = c.getContext('2d');
          const at = (x, y) => { const [sx, sy] = r.worldToScreen(x, y);
                                 const d = ctx.getImageData(Math.round(sx), Math.round(sy),
                                                            1, 1).data;
                                 return [d[0], d[1], d[2]]; };
          const hit = at(15, 12);      // CoM + direction * distance
          const old = at(16, 12);      // nose + direction * distance (retired bug)
          const lit = (p) => p[0] > 150 && p[1] > 120;   // amber hit marker
          const dark = (p) => p[0] < 90 && p[1] < 90;

          // visual artefact: the same scene with the real 32-ray layout, drawn
          // into a canvas that Selenium can screenshot on its own
          const probe = document.createElement('canvas');
          probe.id = 'lidar-probe';
          probe.width = 560; probe.height = 480;
          probe.style.cssText = 'position:fixed;left:0;top:0;z-index:9999';
          document.body.appendChild(probe);
          const pr = window.RobotaxiRenderer.createRenderer(probe, {});
          pr.setGeometry({body_length: 2.0, body_width: 0.9, wheelbase: 1.4,
                          track_width: 0.9, wheel_radius: 0.28});
          const CX = 8, CY = 7, CH = 0.6;
          const probeMap = {outline: [[0, 0], [18, 0], [18, 14], [0, 14]],
                            obstacles: [{x: 14, y: 10, radius: 1},
                                        {x: 5, y: 11, radius: 1}],
                            goal: {x: 16, y: 3, radius: 1},
                            start: {x: CX, y: CY, heading: CH}};
          const rays = 32, dist = [], dirs = [];
          for (let i = 0; i < rays; i++) {
            const a = CH + i * 2 * Math.PI / rays;
            const dx = Math.cos(a), dy = Math.sin(a);
            dirs.push([dx, dy]);
            // cheap ray/disc intersection so the probe shows real hit markers
            let best = 20;
            for (const o of probeMap.obstacles) {
              const mx = CX - o.x, my = CY - o.y;
              const b = mx * dx + my * dy;
              const c = mx * mx + my * my - o.radius * o.radius;
              const disc = b * b - c;
              if (disc >= 0) { const t = -b - Math.sqrt(disc);
                               if (t > 0 && t < best) best = t; }
            }
            dist.push(best);
          }
          const probeState = Object.assign({}, state, {
            lidar: {origin: [CX, CY], distance: dist, directions: dirs,
                    max_range: 20},
            vehicle: Object.assign({}, state.vehicle,
                                   {x: CX, y: CY, heading: CH})});
          pr.fit(probeMap);
          pr.setDisplay({lidar: true, grid: false, trail: false, velocity: false,
                         forces: false, wheels: true, contacts: false});
          pr.render(probeState, probeMap);

          // mark the ray origin explicitly so the artefact explains itself
          const pctx = probe.getContext('2d');
          const [ox0, oy0] = pr.worldToScreen(CX, CY);
          pctx.strokeStyle = '#ffffff';
          pctx.lineWidth = 1.2;
          pctx.beginPath();
          pctx.moveTo(ox0 - 6, oy0); pctx.lineTo(ox0 + 6, oy0);
          pctx.moveTo(ox0, oy0 - 6); pctx.lineTo(ox0, oy0 + 6);
          pctx.stroke();
          pctx.fillStyle = '#ffffff';
          pctx.font = '11px monospace';
          pctx.fillText('ray origin = centre of mass', ox0 - 52, oy0 + 34);

          return {hit: hit, old: old,
                  marker_at_com_end: lit(hit), nothing_at_nose_end: dark(old)};
        """)
        try:
            driver.find_element(By.ID, "lidar-probe").screenshot(
                str(OUT / "browser_lidar_origin.png"))
            results["lidar_origin_screenshot"] = "browser_lidar_origin.png"
        except Exception as exc:      # noqa: BLE001 - artefact is best effort
            results["lidar_origin_screenshot"] = f"failed: {exc}"
        driver.execute_script(
            "const p = document.getElementById('lidar-probe');"
            "if (p) p.remove();")

        live = driver.execute_script("""
          const p = window.__latest;
          if (!p || !p.lidar || !p.lidar.origin) return null;
          const h = p.vehicle.heading, half = (p.body && p.body.length || 2.0) / 2;
          return {origin: p.lidar.origin.slice(),
                  com: [p.vehicle.x, p.vehicle.y],
                  nose: [p.vehicle.x + Math.cos(h) * half,
                         p.vehicle.y + Math.sin(h) * half],
                  heading: h};
        """)

        def _dist(a, b):
            return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

        results["lidar"] = {
            "payload_origin": (live or {}).get("origin"),
            "origin_is_com": bool(live) and _dist(live["origin"], live["com"]) < 1e-6,
            "origin_is_not_nose": bool(live) and _dist(live["origin"], live["nose"]) > 0.5,
            "marker_at_com_end": bool(lidar["marker_at_com_end"]),
            "nothing_at_nose_end": bool(lidar["nothing_at_nose_end"]),
            "pixels": {"com_end": lidar["hit"], "nose_end": lidar["old"]},
        }

        # demo recording round-trip in the browser
        driver.find_element(By.ID, "btn-record").click()
        driver.find_element(By.ID, "btn-start").click()
        time.sleep(0.8)
        driver.find_element(By.ID, "btn-pause").click()
        driver.find_element(By.ID, "btn-stop-record").click()
        time.sleep(0.3)
        results["record_info"] = text_of(driver, "record-info")
    finally:
        try:
            png = driver.get_screenshot_as_png()
            (OUT / "browser_final.png").write_bytes(png)
        except Exception:      # noqa: BLE001 - best effort artefact
            pass
        driver.quit()

    print(json.dumps(results, indent=2, ensure_ascii=False))
    reverse = results.get("reverse", {})
    contacts = results.get("contacts", {})
    lidar = results.get("lidar", {})
    ok = (
        results["connected"] == "connected"
        and results["canvas_idle"]["nonEmpty"] > 20000
        and results["canvas_idle"]["blue"] > 200
        and results["canvas_idle"]["green"] > 20
        and results["canvas_driving"]["nonEmpty"] > 20000
        and results["changed"]
        and reverse.get("v_long", 0.0) < -0.5                 # S really reverses
        and reverse.get("dx", 0.0) < -0.2                     # ...and moves back
        and all(w < 0.0 for w in (reverse.get("wheel_omega") or [1.0]))
        and contacts.get("max_contact_count", 0) > 0          # box contacts exist
        and (contacts.get("penetration") or 0.0) <= 1e-3      # and do not overlap
        and contacts.get("overlay_changes_canvas")            # overlay is drawn
        and contacts.get("overlay_restores_canvas")
        and lidar.get("origin_is_com")                        # rays start at the CoM
        and lidar.get("origin_is_not_nose")
        and lidar.get("marker_at_com_end")                    # ...and are drawn there
        and lidar.get("nothing_at_nose_end")                  # not from the nose
        and results.get("js_errors") == []
        and "frames" in results["record_info"]
        and results["canvas_level3"]["red"] > 100
        and "obstacles" in results["map_info_level3"]
    )
    print("\nBROWSER SMOKE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
