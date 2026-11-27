# Architecture

The project is one Python package (`src/env`) wrapped by three thin interfaces:
a browser simulator, a set of command line scripts, and the test-suite. **JAX is
the only place where physics happens.** Nothing in JavaScript, in the API layer
or in the scripts integrates motion: they forward actions and read telemetry.

```
                       +---------------------+
   keyboard / demo --> | browser (Canvas)    |
                       +----------+----------+
                                  | WebSocket: {throttle, steering}
                                  v
                       +---------------------+
                       | FastAPI (web.app)   |
                       | sessions.py         |  map JSON, validation, replays
                       +----------+----------+
                                  | RobotaxiEnv.step / reset
                                  v
   +--------------------------------------------------------------+
   | RobotaxiEnv(BaseEnv)                src/env/robotaxi.py       |
   |  params: vehicle, collision, reward, observation, timing      |
   |  state:  vehicle, map, time, counters                         |
   +----+------------------+------------------+-------------------+
        |                  |                  |
        v                  v                  v
  vehicle/             sensors/            rewards.py
  dynamics, tires,     lidar (32 rays),    stage 1 / stage 2
  steering, collisions observations (43)
        |
        v
  maps/ (schema, geometry, validation, generator, jax adapter, serialization)
```

## Module layout

| path | responsibility |
| --- | --- |
| `src/env/base.py` | the original course `BaseEnv` (kept as the parent class) |
| `src/env/tasks.py` | the original ASCII task sampler (kept, unused by the new env) |
| `src/env/robotaxi.py` | `RobotaxiParams`, `RobotaxiState`, `RobotaxiEnv` |
| `src/env/vehicle/params.py` | every physical constant, frozen dataclass |
| `src/env/vehicle/state.py` | `VehicleState` (pose, body velocities, wheel state) |
| `src/env/vehicle/steering.py` | actuator rate limit, Ackermann geometry |
| `src/env/vehicle/tires.py` | wheel positions, contact velocities, slip, tyre forces |
| `src/env/vehicle/dynamics.py` | substepped integrator, wheel spin, resistances |
| `src/env/vehicle/collisions.py` | contact gathering + impulse solver |
| `src/env/sensors/lidar.py` | 32-ray range sensor (circles + arena edges) |
| `src/env/sensors/observations.py` | the 43-float observation and its scales |
| `src/env/rewards.py` | reward modes and episode bookkeeping |
| `src/env/maps/schema.py` | dataclasses + strict JSON parsing |
| `src/env/maps/geometry.py` | NumPy polygon/segment/circle geometry (CPU) |
| `src/env/maps/validation.py` | occupancy grid, A*, `validate_map` |
| `src/env/maps/generator.py` | deterministic five-level map generator |
| `src/env/maps/presets.py` | generator configuration presets |
| `src/env/maps/jax_adapter.py` | fixed-capacity `MapArrays` pytree for JAX |
| `src/env/maps/serialization.py` | JSON dumps/loads/save/load |
| `src/web/app.py` | HTTP + WebSocket API |
| `src/web/sessions.py` | session lifecycle, telemetry serialisation |
| `src/web/static/*` | Canvas frontend (`index.html`, `app.js`, `renderer.js`) |
| `scripts/*` | map generation, validation, headless runs, demos, benchmark |
| `tests/*` | pytest suite |

## Data flow of one step

1. The client sends `{throttle, steering}` (or the script computes it from a
   policy) — the action is clipped to `[-1, 1]` and NaN-sanitised inside JAX.
2. `RobotaxiEnv.step` runs `simulate_step`, which performs `substeps = 4`
   physics sub-steps of `dt / substeps = 1/240 s`:

   steering actuator → Ackermann wheel angles → slip quantities → tyre forces
   (friction circle) → wheel spin → body forces → rolling/aero resistance →
   collision resolution → pose integration.

3. The environment detects goal entry using the minimum distance seen inside
   the substeps, and updates the goal latch, time/step and collision counters.
4. `rewards.compute` uses the actual start/end distances and the same external
   `dt` as physics; a fly-by still triggers the goal bonus.
5. `get_observation` builds the 43-float vector.
6. `_build_info` assembles ~38 telemetry entries (vehicle state, wheel state,
   tyre forces, contacts, LiDAR, reward decomposition, done reason).

## Design decisions

**The map lives in the state, the parameters are static.** `RobotaxiParams` is a
frozen dataclass used as a `jax.jit` *static* argument; `RobotaxiState` is a
pytree holding the vehicle, the map arrays, the counters. Consequences:
switching maps never retriggers compilation, `jax.vmap` over a batch of
different maps works, and a session in the web app can swap maps freely
(`RobotaxiEnv.load_map_into_state`).

**Batched observations.** `Observation.as_vector()` flattens its input and is
intended for one observation. For a vmapped observation use
`jax.vmap(lambda obs: obs.as_vector())(observations)` to obtain `(batch, 43)`;
calling `observations.as_vector()` directly flattens the batch dimension too.

**Fixed capacities in the JAX adapter.** `MapArrays` stores up to 64 obstacle
positions plus an `active` mask and up to 32 arena vertices plus a vertex count.
That keeps shapes static (JAX requirement) while letting the map change at
runtime. Inactive obstacle slots are masked out of the LiDAR, so they cannot
influence the observation (this is asserted by a test).

**Two geometry stacks, on purpose.** Map generation, validation and tooling are
plain NumPy on the CPU (`maps/geometry.py`); the simulation is JAX. They meet at
`jax_adapter.to_arrays`. The duplication is small (distance to segment, ray hit)
and it buys readable, debuggable map tooling without slowing the physics.

**The collision body is an oriented box.** `VehicleParams.body_length x
body_width` (2.0 x 0.9 m) is the single source of truth: `collisions.Box` builds
the body from it, the browser renderer draws it, and `maps.schema.VEHICLE_RADIUS`
(its circumscribed disc) is what the map validator inflates obstacles with. No
module keeps its own copy of the car's size.

**Collisions never end the episode.** The spec asks for collision *response*,
not termination. Contacts are resolved with impulses; the car loses speed and
time (which costs reward), but the episode continues. The web UI flashes a red
frame while contacts are active and draws the contact points and normals of the
box when the "Contacts" overlay is enabled.

**The canvas never re-derives geometry.** Every coordinate it needs comes from
the payload: the body box dimensions, the contact points and normals, and the
LiDAR ray origin (`lidar.origin`, which is `vehicle.position` — the centre of
mass and the point `sensors.lidar.cast` actually uses). The one thing the client
computes is the world → screen transform.

**One signed longitudinal command.** `action[0] > 0` drives forward,
`action[0] < 0` brakes and then reverses; there is no third channel and no
brake action. The action space is unchanged (`[-1, 1]^2`), so nothing downstream
(observation layout, rewards, browser protocol, demos) had to change.

**Nothing is trained.** There is no neural network, no PPO, no optimiser in this
deliverable. The only controllers present are scripted baselines used for
demonstration and measurement (`scripts/run_simulation.py`).

## Interfaces

| interface | entry point | notes |
| --- | --- | --- |
| Python, gym-like | `RobotaxiEnv.init_params/reset/step/get_observation` | jitted, vmap-friendly |
| original course API | `RobotaxiEnv` inherits `BaseEnv` | `get_observation`/`observation_size` kept |
| HTTP/JSON | `uvicorn web.app:app` | maps, sessions, validation |
| WebSocket | `/ws/{session_id}` | one message = one 1/60 s step |
| visualisation | `src/web/static/renderer.js` | pure drawing: geometry (including the LiDAR ray origin) arrives in the payload |
| CLI | `python scripts/<name>.py --help` | generation, validation, runs, demos, benchmark |

## Performance (measured, CPU-only JAX on this machine)

| operation | cost |
| --- | --- |
| `RobotaxiEnv.step`, steady state (4 substeps, 32 rays) | **0.47–0.52 ms** median, 0.53–0.82 ms p95 |
| first `step` call (XLA compile) | ≈ 1.55 s |
| snapshot for the browser (telemetry + JSON) | ≈ 0.5 ms extra per frame |
| generated map (levels 0–2 / 3–4) | 3.6–5.9 ms / 28–30 ms median |

A 60 fps budget is 16.7 ms per step, so the simulation uses ≈ 3 % of it. The
step is jitted once per parameter configuration.

**Size of the deliverable** (measured with `wc -l`): 7 965 lines of Python across
`src/`, `scripts/` and `tests/`, plus 1 181 lines of HTML/CSS/JS for the
simulator frontend, 5 documentation files, 5 example maps and 2 recorded demos.

## Known architectural limits

* The physics is single-threaded on the CPU; GPU would need a CUDA jaxlib build
  (not installed here) and batching for `vmap` to pay off.
* Obstacles are static discs, as required; there is no dynamic obstacle support.
* Sessions live in process memory; restarting the server discards them.
* The browser client is a thin renderer: no prediction, no interpolation, so a
  slow server shows up as choppy frames (honest, but not smooth).
