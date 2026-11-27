# Assignment 1 — Robotaxi: modelling, simulator and report

**Student and signature:** Andrei Polevoi

**Acknowledgement:** This project builds on the course-provided [IAEML assignment repository](https://github.com/InnoRL/IAEML-assignment). No classmate code was used.

**Version note (25 November 2026):** This report was initially written for the environment-only milestone. Historical measurements below were not re-run after subsequent RL and reward changes; they must not be treated as current benchmark results. The project now includes PPO and LSTM policies; see `reports/assignment2.md` for their protocol and evaluation. The signed reflection below was supplied and approved by the author.

[Watch the demonstrations](https://andrchest.github.io/RL-car/) · [Assignment 2](assignment2.md) · [Documentation guide](../docs/README.md)

## 1. What was delivered

Assignment 1 asks for a vehicle model, an observation space, a
reward and a way to drive the simulator. This repository now contains:

| requirement | where | state |
| --- | --- | --- |
| 4-wheel vehicle with individual wheel dynamics, RWD, Ackermann steering | `src/env/vehicle/` | done |
| Tyre forces from slip with a friction circle, inertia, rolling/aero resistance | `src/env/vehicle/tires.py`, `dynamics.py` | done |
| Sub-stepped integration (4 sub-steps at 60 Hz) | `src/env/vehicle/dynamics.py` | done |
| Oriented-box collider (2.0 x 0.9 m) against obstacle discs and polygonal walls, impulse response, no termination | `src/env/vehicle/collisions.py` | done |
| Forward and reverse driving from one signed longitudinal command | `src/env/vehicle/dynamics.py` | done |
| 32-ray LiDAR + goal GPS + ego motion = 43-float observation | `src/env/sensors/` | done |
| Two reward modes (Stage 1 dense, Stage 2 Crazy Taxi), configuration-switchable | `src/env/rewards.py` | done |
| Map JSON schema v1, validator, deterministic 5-level generator | `src/env/maps/` | done |
| Browser simulator (keyboard, telemetry, overlays, map tools, demo recording) | `src/web/` | done |
| CLI tooling and example maps | `scripts/`, `examples/maps/` | done |
| Tests and documentation | `tests/`, `docs/` | done |

At the time of this environment-only milestone RL was outside the scope of this report. The current repository also contains PPO and neural networks; see `reports/assignment2.md`. Moving obstacles, 3D, suspension, transmission and WebGL are not part of the described vehicle model.

## 2. Design decisions

**Extend, do not rewrite.** `RobotaxiEnv` inherits the course `BaseEnv` and keeps
its interface (`init_params` / `reset` / `step` / `get_observation`). The original
`base.py`, `tasks.py`, `main.py` and the Pygame renderer keep working untouched,
so the new work can be compared against the reference implementation.

**The map belongs to the state, the parameters stay static.** `RobotaxiParams` is
a frozen dataclass used as a `jax.jit` static argument; `RobotaxiState` is a
pytree that holds the vehicle, the map arrays and the counters. This removes the
reference implementation's "new map ⇒ full recompile" limitation: switching map arrays
does not require recompiling the step, and `jax.vmap` over a batch of *different* maps works.
A test asserts the step-function cache size does not grow when the map changes.

**Fixed-capacity map arrays.** JAX requires static shapes, so `MapArrays` keeps
64 obstacle slots and 32 arena vertices plus an `active` mask and a vertex count.
Inactive slots are masked out of every consumer; a test fills them with obstacles
next to the car and asserts the observation is bit-identical.

**Physics only in JAX.** The browser sends `{throttle, steering}` and draws the
telemetry it receives. Nothing in JavaScript integrates motion, resolves contacts
or computes rewards — the numbers on screen are produced by the same jitted JAX
code the tests use.

**Two geometry stacks on purpose.** Map generation, validation and A* run in plain
NumPy on the CPU, where readability and debuggability matter more than speed; the
simulation runs in JAX. They meet at a single adapter (`maps/jax_adapter.py`).

**The collision body is the body.** The car collides as an oriented box of
`2.0 x 0.9 m` centred on the centre of mass. Obstacle contacts use the closest
point in the body frame (with a minimum-translation fallback when the obstacle
centre is inside the box), wall contacts use the support corners of the
penetrating face, and impulses use the effective mass
`k = 1/m + (r x n)^2 / I_z` at the real contact point — so an off-centre hit
rotates the car through its lever arm, and a side hit gets no special-case
torque. The same two body numbers drive the renderer and the map validator's
inflation radius, so nothing can silently disagree about the size of the car.

**Collisions are events, not endings.** The episode continues after contact. Reward depends on the configured mode and parameters; the subsequent clean-driving training configuration explicitly penalizes contact. See the current `docs/REWARDS.md` and `reports/assignment2.md`.

**Deterministic everything.** Map generation uses a private
`numpy.random.Generator` seeded from `(seed, difficulty)`; a test asserts the
global NumPy RNG is untouched. JSON round-trips are byte-identical.

## 3. Physics summary

Full details and formulas: `docs/PHYSICS.md`. Parameters of the simulated sedan:
mass 1000 kg, yaw inertia 1200 kg·m², wheelbase 1.4 m, track 0.9 m, wheel radius
0.28 m, `mu = 0.9`, drive torque 420 N·m per rear wheel, brake torque 500 N·m per
wheel, `c_rr = 0.015`, drag factor 0.42, maximum speed 15 m/s forward and
5 m/s in reverse.

Collisions: the body is an oriented box (`2.0 x 0.9 m`) against obstacle discs
and the arena polygon. Obstacle contacts use the closest point in the body frame;
when the obstacle centre is inside the box the normal comes from the minimum
translation face (no division by zero). Wall contacts are edge support corners,
two per face, so a flush side contact is a proper manifold instead of a fake
torque. Impulses use `j_n = -(1 + e_eff) min(v_c.n, 0) / (1/m + (r x n)^2 / I_z)`
with the friction impulse clamped to `mu j_n`, applied in a Jacobi sweep. Resting
contacts use `e_eff = 0` below a 0.5 m/s approach speed.

Longitudinal control is a signed command with a 0.15 m/s hysteresis band: an
opposing command brakes first and becomes traction only near zero speed, so
`+10 m/s` with `-1` brakes to a stop and then reverses. Reverse uses the same
wheel model — negative torque on the rear wheels, negative wheel spin, symmetric
slip — and is bounded by `max_reverse_speed = 5 m/s` (configurable).

One external step is `1/60 s`, executed as 4 sub-steps of `1/240 s`. The tyre
model uses regularised slip denominators (so it is finite at standstill), one
expression for the linear region, saturation and an elliptical friction circle,
and the wheel spin equation is integrated with 8 internal sub-cycles because the
wheel time constant is two orders of magnitude shorter than the body one.

## 4. Measurements

The tables below are historical measurements from CPU JAX, Python 3.12 on Ubuntu. Commands identify the measurement procedure; later physics/reward changes and different hardware can change the values.

### 4.1 Simulation cost

`python scripts/run_simulation.py --level 1 --seed 0`

| quantity | value |
| --- | --- |
| steady-state step (4 sub-steps, 32 rays, 128 collision contacts resolved) | **0.49–0.52 ms** median, 0.54–0.58 ms p95 |
| first step (XLA compilation) | 1.55 s |
| 60 Hz budget utilisation | ≈ 3 % |

### 4.2 Map generation

`python scripts/validate_maps.py --generate 100` (100 seeds per level)

| level | median | p95 | valid maps |
| --- | --- | --- | --- |
| 0 straight | 3.6 ms | 4.6 ms | 100/100 |
| 1 steering | 4.2 ms | 5.0 ms | 100/100 |
| 2 avoidance | 5.9 ms | 9.9 ms | 100/100 |
| 3 detour | 29.5 ms | 117.7 ms | 100/100 |
| 4 complex | 28.6 ms | 78.1 ms | 100/100 |

### 4.3 Scripted baseline (no learning)

`python scripts/benchmark.py --seeds 30` — pure-pursuit tracker on the A* route
(planner clearance 1.2 m, cruise 4 m/s, Stage 1 reward):

| level | maps with route | no route | goal rate on routed maps | mean steps (solved) | mean contact steps |
| --- | --- | --- | --- | --- | --- |
| 0 | 30 | 0 | 100 % | 242 | 0.00 |
| 1 | 30 | 0 | 100 % | 270 | 0.00 |
| 2 | 30 | 0 | 100 % | 338 | 0.00 |
| 3 | 28 | 2 | 100 % | 450 | 13.07 |
| 4 | 12 | 18 | 100 % | 539 | 13.67 |

Maximum residual penetration over all of these runs: **0.0000 m**.

The same scripted controller solved 79 % of level-3 and 87 % of level-4 maps
before the collision body became a box, with 504 and 286 contacts per episode.
The difference is physical, not a "fix": the old proxy was a 2 m wide disc, so the
car caught obstacles that a 0.9 m wide body simply misses. The controller itself
was not changed. Level 4 now reports more "no route" cases because the
reachability hint inflates obstacles by the circumscribed box disc (1.0966 m
instead of 1.0 m).

The displayed goal rate excludes maps with no planned route: it is not the success rate over all 30 sampled maps. For example, the L4 result corresponds to 12/30 sampled maps solved. This scripted planner sees the map; the RL policy does not, so this is a measurement tool rather than a matched policy comparison.

### 4.4 Box contact and reverse measurements

| quantity | measured |
| --- | --- |
| box poking 0.2 m into a wall | 2 contacts, depth 0.200 m each, normal +x |
| box exactly flush with a wall | 0 contacts (no contact without overlap) |
| box pressed against an obstacle | 1 contact, `contact_count = 1`, residual 0, penetration 0.0 |
| car centre when pressed against an obstacle at x = 215 | x = 213.000 (215 - 1.0 half length - 1.0 obstacle radius) |
| passive impact energy ratio, restitution 0 / 0.5 / 1.0 | 1.0000 (never above) |
| reverse from rest | 0 → -5 m/s in 2.03 s, saturates exactly at -5.00 |
| 15 m/s forward with `-1` | zero crossing after 2.35 s, -5 m/s after 4.37 s |
| 20 000 random actions including reverse | no NaN, `Abs(v_long) <= 15`, `Abs(yaw_rate) < 10` |

### 4.5 Test suite

`pytest` → **245 passed in 79 s**. Coverage by area is listed in
`docs/TESTING.md`; the checks that would catch silent modelling errors (inactive
obstacle masking, translation invariance, jit/eager equivalence, no recompilation
on map change, "collision has no reward", no tunnelling at 15 m/s) are all
present.

### 4.6 Browser simulator

Headless Firefox + Selenium (`PYTHONPATH=src python -m uvicorn web.app:app
--port 8010` then `python scripts/browser_smoke.py`): **PASS**.

* page boots, WebSocket connects, `/api/config` builds the controls;
* canvas is painted (pixel statistics, not just "no exception");
* holding `W` then `A` drove the car from rest to 3.7–4.2 m/s and turned it by
  0.85–1.14 rad in 109–127 steps (the range is browser timing, not physics);
* level-3 map generated from the UI: 5 obstacles, `valid`, detour ×1.25, obstacle
  pixels visible;
* demo recording captured 27–45 frames;
* `S` reverses (`v_long ≈ -2.5 … -3.6 m/s`, all four `wheel_omega < 0`) and the
  wall contact reports `contact_count = 1` with residual penetration `≤ 1e-6 m`;
* the LiDAR overlay starts its rays at the centre of mass: the payload origin
  equals `[vehicle.x, vehicle.y]`, and rendering a single backwards ray puts the
  hit marker at `origin + direction * distance` while the old nose-anchored
  position stays background (`reports/screenshots/browser_lidar_origin.png`);
* zero JavaScript errors.

A reproducible demonstration of the current environment and trained policy is available at `../demos/submission-recurrent-level3.mp4`. This is a single replay, not a statistical evaluation. Instructions for generating it from the checkpoint on CPU are in `assignment2.md` and the root README. The selected gallery videos were reviewed before publication. Historical browser screenshots named above are not all bundled in the submission.

## 5. Verification: what is tested and what is not

Tested automatically: physics behaviour (rest, acceleration, coasting,
brake-then-reverse continuity, steering, inertia, friction sensitivity,
10 000-step soak), box collision geometry (disc contacts at 0/45 degrees,
front/rear corners, side, flush touch, normal when the disc centre is inside the
box, two-point wall manifold, arena corner, non-convex arena without phantom
contacts), collision response (head-on, glancing, off-centre yaw on both sides,
sliding contact, restitution, energy never increases, repeated contacts, no
tunnelling at 15 m/s, collision while reversing), reverse driving (from rest,
both direction changes, steering inversion, low friction, escaping a dead end and
a wall, speed limits, wheel spin sign, sensor consistency), observations (size,
normalisation, LiDAR hits, bearing, masking, translation invariance, no leakage
from obstacles beyond the sensor range), both reward modes and all bookkeeping
rules, the environment API (jit, vmap, goal/timeout semantics, frozen-after-done),
all HTTP/WebSocket endpoints, and every CLI script end to end.

Verified manually only (see `docs/TESTING.md`): visual appearance of the frames,
UI responsiveness on a physical display, replaying a demo in another browser,
layout below 1100 px.

The historical environment benchmark did not measure GPU performance, behaviour beyond 60-second episodes, or a learned policy. Subsequent GPU training and policy evaluation are described separately in `assignment2.md`; their results do not retroactively validate the historical measurements above.

After the historical measurements the reward and RL training code changed; see `docs/REWARDS.md` and `assignment2.md`. Earlier benchmark results above are retained as historical evidence, not claims of current performance.

## 6. Known limitations

1. The wheels have no collision shapes: contacts are computed for the body box
   only, so a low kerb that a wheel would climb is invisible to the solver.
2. No load transfer, so `Fz` is constant; trail-braking and body roll are absent.
3. Reverse uses the same drive torque as forward, and there is no gearbox,
   clutch or engine curve; only the speed limit differs (5 vs 15 m/s).
4. Obstacles are static discs (as required); the reference `tasks.py` sampler
   with moving obstacles is not used by `RobotaxiEnv`.
5. The browser client is a thin renderer — no interpolation, so a slow server
   shows up as choppy frames.
6. Sessions live in process memory; a server restart discards them.
7. Level-4 map generation can be expensive because
   it retries until an alternative route exists for the *circumscribed* box disc,
   which is a conservative over-approximation of the car.
8. The tyre model and force limits are simplified; selected historical driving measurements do not characterize every maneuver or friction setting.

## 7. How to reproduce everything in this report

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt -r requirements-web.txt -r requirements-ppo.txt -r requirements-mlflow.txt

pytest                                                     # current test suite
python scripts/benchmark.py --seeds 30                     # baseline table
python scripts/validate_maps.py --generate 100             # map table
python scripts/run_simulation.py --level 1 --seed 0        # per-step cost
python scripts/run_simulation.py --serve --port 8000       # browser simulator
python scripts/browser_smoke.py                            # real-browser check
```

## 8. Reflection

### Author's reflection

My overall goal was to create an agent that could drive in a new, unfamiliar environment using distances to obstacles and the direction to the goal. I therefore wanted a map generator rather than a single hand-made map: a given seed makes a particular environment reproducible, and difficulty levels allow progression from a nearly straight drive to routes among many obstacles.

I decided to start with static circular obstacles. Their geometry is simpler to work with than more complicated shapes, while moving objects would have made the initial problem considerably harder. At the same time, I wanted the challenge to involve not just route planning but also controlling the car itself. I therefore chose a fairly detailed four-wheel model with steering and the possibility of skidding, rather than treating the vehicle as a simple moving point.

I worked on the project with an AI agent. First, I explained the environment and vehicle behaviour I wanted; then we discussed the approach, and the agent implemented it. For verification, another agent independently wrote tests. A web visualisation was also created, and I drove the car in the browser myself to observe its behaviour in different situations.

The combination of the agent's explanations and manual checks in the simulator helped me assess the result. This part felt like a technical problem I could understand: I could specify the behaviour I wanted and then see whether the implementation matched it. I did not notice bugs during my manual checks, and I was generally satisfied with the physics. The speed of the environment and map generation also seemed sufficient for my purposes. At the same time, I understand that my manual inspection and the tests do not prove that the implementation is free of errors in every possible situation.

I liked the result and found this way of working interesting; I will probably continue using agents on similar tasks. As a future extension, I would consider obstacles that move or change size. That would change the problem setup, however, and would require additional agent training and evaluation.
