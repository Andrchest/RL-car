# Testing

## Running the suite

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pytest                       # full suite
pytest -m "not slow"         # skips the soak/episode/subprocess tests
pytest tests/test_vehicle_dynamics.py -k braking -v
```

`conftest.py` puts `src/` on `sys.path`, so tests import `env.*`/`web.*`/`utils.*`
exactly like the rest of the project. `pytest.ini` registers the `slow` marker.

The suite includes the audited physics and episode-semantics regression tests.
Older recorded demos predate the physics correction and currently fail their
goal-replay checks until re-recorded.

## What the suite covers

| file | tests | covers |
| --- | --- | --- |
| `test_geometry.py` | 19 | polygon area/orientation/simplicity, point-in-polygon on the boundary, segment distances, ray-segment/circle hits, arena outlines |
| `test_maps.py` | 27 | schema round-trip, strict parsing (unknown keys, NaN, bad version), radius conventions, validation rules, A* reachability, walled-off goal detection |
| `test_map_generation.py` | 24 | determinism, 100 maps per level valid, obstacle counts, arena shapes, custom sizes, hard failures, generator statistics |
| `test_vehicle_dynamics.py` | 18 | rest, acceleration, coasting, continuous brake-to-reverse, coasting to a stop after reversing, inertia, friction circle, `mu` sensitivity, 10 000-step soak |
| `test_steering.py` | 10 | Ackermann geometry and limits, actuator rate limit, clipping, NaN sanitising, wheel angle wiring |
| `test_collisions.py` | 12 | head-on, glancing, walls, corners, polygon arenas, simultaneous contacts, recovery from penetration, restitution, no tunnelling at 15 m/s |
| `test_obb_collisions.py` | 24 | box-vs-disc geometry at 0/45 deg, front/rear corner, side, touch-without-overlap, normal when the disc centre is inside the box, two-point wall manifold, arena corner, non-convex arena without phantom contacts, the two box-vs-retired-disc discriminators, impulses (head-on, off-centre, both sides), sliding contact, no energy gain, repeated contacts, collision while reversing |
| `test_reverse.py` | 17 | reverse from rest, forward->reverse->forward continuity, steering while reversing (inverted response), straight reverse, low friction, escaping a dead end and a wall, speed limit (default and configurable), wheel spin sign, NaN-free direction switching, two-dimensional action space |
| `test_observations.py` | 15 | vector size/dtype, LiDAR normalisation and hit distances, goal bearing, rotation, inactive obstacles masked, translation invariance |
| `test_rewards.py` | 18 | both modes, formula values, bonus once, no reward after done, no collision penalty, faster-is-better, term decomposition |
| `test_environment.py` | 17 | API contract, jit/vmap equivalence, no recompilation on map switch, goal/timeout semantics, frozen after done, file loading |
| `test_web_api.py` | 35 | HTTP endpoints, map generation/validation, session lifecycle, WebSocket streaming, error handling, replay of the shipped demo files, LiDAR payload origin/endpoints (the canvas must cast from the centre of mass) |
| `test_scripts.py` | 9 | each CLI script runs end to end as a subprocess and produces the documented artefacts |

Long tests are marked `slow` (`-m "not slow"` still runs the
physics, just not the 10 000-step soak, the 60 s episode, and the subprocess
script tests).

## Property-style checks worth knowing about

These are the tests that would catch a *silent* modelling error, not just a
crash:

* **inactive obstacle masking** — the unused `MapArrays` slots are filled with
  obstacles right next to the car; the observation must be bit-identical.
* **translation invariance** — the same configuration shifted by 100 m must give
  the same 43-float observation, proving the agent never sees absolute
  coordinates.
* **no recompilation on map switch** — `RobotaxiEnv.step._cache_size()` is
  compared before and after stepping a different map.
* **jit vs eager equivalence** — the same action is stepped with and without
  `jax.disable_jit()` and the poses must agree to `1e-5`.
* **collision has no reward** — the reward of every step of a crashing rollout is
  compared against the Stage 1 formula of that step's distance delta.
* **restart safety** — a 15 m/s impact must never put the car on the far side of
  the obstacle, and residual penetration must stay below `1e-3 m`.
* **solver recovery** — the car is *started* inside two overlapping obstacles; the
  solver must push it out and stay finite.
* **box, not disc** — one test drives past an obstacle 1.9 m off the centre line
  (the retired 2 m disc would have hit it, the 0.9 m box does not), the other
  clips an obstacle with a body corner at a centre distance of 2.05 m (beyond the
  old disc's 2.0 m contact range). Together they fail if the engine ever goes
  back to a disc.
* **manifold without fake torque** — a box flush against a wall produces two
  symmetric contacts whose torque cancels exactly.
* **no energy injection** — audited regression tests compare energy immediately
  before and after active contacts, including restitution, friction, and random
  off-centre impacts. The older rollout-wide test alone was insufficient.
* **reverse continuity** — `v_long` may cross zero but never jump across it
  (`max |Delta v| < 0.15 m/s` per step), and the steering response must invert
  when the car moves backwards.
* **browser overlay hash** — the headless browser renders a synthetic contact on
  an offscreen canvas and compares pixel hashes with the contacts overlay on,
  off and on again.

## Headless browser check

The web layer has two levels of verification:

1. `tests/test_web_api.py` — FastAPI `TestClient`, including a real WebSocket
   session (streaming, reset, map swap, reward-mode switch, error handling).
2. a real-browser smoke test with headless Firefox driven by Selenium:

   ```bash
   pip install selenium
   PYTHONPATH=src python -m uvicorn web.app:app --port 8010 &
   python scripts/browser_smoke.py        # FIREFOX_BINARY=... if not a snap
   ```

   It asserts that the page boots, the WebSocket connects, the canvas is painted
   (pixel statistics, not just "no exception"), holding `W`/`A` moves and turns
   the car, `S` reverses it (negative `v_long`, negative `wheel_omega` on all four
   wheels, the car moves backwards), the panels update, `/api/config` builds the
   controls, a level-3 map can be generated from the UI (obstacle pixels appear),
   pressing the box into a wall produces live contacts with `penetration <= 1e-6`,
   the contacts overlay changes the canvas hash and restores it, and the demo
   recording captures frames. Screenshots are written to `reports/screenshots/`.

Result of the last runs on this machine: **PASS** (6 consecutive runs) —
connected, 109–137 steps driven, speed `0 → 3.7–4.5 m/s`, heading
`+0.85–1.34 rad`, `S` reversed the car to `v_long ≈ -2.5 … -3.6 m/s` with
negative `wheel_omega` on all four wheels, a live collision reported
`contact_count = 1` with residual penetration `≤ 1e-6 m`, the contacts overlay
changed and restored the canvas hash, 27–45 recorded frames, zero JavaScript
errors. The exact step counts depend on browser timing.

The LiDAR overlay is checked on pixels, not by eye. One backwards ray with a 3 m
hit is rendered on an offscreen canvas: the amber hit marker must appear at
`origin + direction * distance` measured from the **centre of mass** (pixel
`(220, 192, 109)` in the test scene) and the point one body half-length further
along the ray must stay background (`(26, 37, 48)`) — that second point is
exactly where the retired nose-anchored overlay painted the marker. The live
payload is checked too: `lidar.origin == [vehicle.x, vehicle.y]` and it is at
least 0.5 m away from the nose. The rendered probe scene is saved as
`reports/screenshots/browser_lidar_origin.png`.

`scripts/browser_smoke.py` is shipped with the repository but kept out of
`pytest`, because it needs a browser binary and a running server; it exits with a
non-zero status when any assertion fails, so it can still gate a manual run.

## Manual checks that are not automated

Honest list — these were done by hand and are **not** guarded by tests:

* visual inspection of the rendered frames (arena, obstacles, goal, car,
  tyre-force arrows) — screenshots exist, but no pixel-level regression test
  (the LiDAR ray origin and the contact overlay are the two exceptions: both are
  asserted on pixels by the smoke script);
* responsiveness of the Canvas UI on a real display (the smoke test runs
  headless Firefox at a fixed window size);
* replaying a browser-recorded demo in a *different* browser;
* behaviour at window sizes below ~1100 px (the CSS switches to a stacked
  layout, verified only by resizing in headless Firefox).

## Dependencies used by the tests

`pytest`, `httpx` (FastAPI `TestClient`), `selenium` (browser smoke test only,
not needed for `pytest`). The simulator itself needs only the JAX stack plus
`pygame` for the original renderer, and `fastapi`/`uvicorn` for the web app
(`requirements-web.txt`).
