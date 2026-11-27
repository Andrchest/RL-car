# Maps: format, generator and validation

[Documentation guide](README.md) · [Environment report](../reports/assignment1.md)

Every map in this project is a **self-describing JSON document** (schema version
`1`). The same file is consumed by the JAX environment, by the validation tools,
by the map generator and by the browser simulator, so there is exactly one
definition of "a map".

```
MapSpec = version, seed, difficulty, arena, start, goal, obstacles, meta
```

| field | type | meaning |
| --- | --- | --- |
| `version` | int | schema version, must be `1` |
| `seed` | int | seed the map was generated with (informational) |
| `difficulty` | int | level `0..4`, used by the generator and the UI |
| `arena` | object | closed CCW polygon plus `type`/`width`/`height` |
| `start` | `{x, y, heading}` | initial pose of the vehicle |
| `goal` | `{x, y, radius}` | goal disc, `radius` must be `1.0` |
| `obstacles` | `[{x, y, radius}, ...]` | static discs, `radius` must be `1.0` |
| `meta` | object | free-form: preset name, generator config, validation snapshot |

Geometry conventions (all lengths in metres, angles in radians, CCW positive):

* the arena is a **simple polygon** (no self-intersections), traversed
  counter-clockwise; the interior is always to the left of each edge;
* every obstacle is a **disc of radius 1.0** — the radius is fixed by the
  problem statement (`instructions/stage_1.md`) and the schema rejects anything
  else rather than silently rescaling;
* the goal is a **disc of radius 1.0**; reaching it means the vehicle *centre*
  enters the disc;
* the vehicle collision body is a `2.0 x 0.9` oriented box; map clearance
  checks conservatively use its circumscribed radius.

## Arena variants

`arena.type` selects how the outline is stored; the in-memory `Arena` always
carries the same CCW vertex list, so the physics is identical for all of them.

| `type` | extra fields | notes |
| --- | --- | --- |
| `rectangle` | `width`, `height` | origin at `(0, 0)`, vertices derived |
| `l_shape` | `width`, `height`, `vertices` | notch is cut out of the top-right corner |
| `ellipse` | `width`, `height`, `vertices` | inscribed polygon, 32 vertices by default |
| `polygon` | `vertices` | arbitrary simple CCW polygon, up to 32 vertices |

An arena JSON fragment looks like:

```json
"arena": { "type": "rectangle", "width": 32.0, "height": 24.0 }
```

```json
"arena": {
  "type": "l_shape", "width": 60.0, "height": 60.0,
  "vertices": [[0,0],[60,0],[60,20],[20,20],[20,60],[0,60]]
}
```

## Validation

`env.maps.validation.validate_map()` returns a `ValidationReport`
(`ok`, `errors`, `warnings`, `metrics`). A map is accepted only when **all**
checks pass:

1. schema-level: version, unknown keys, types, non-finite numbers, polygon
   simplicity, at most 64 obstacles / 32 arena vertices, standard radii;
2. arena: positive area, degenerate edges, duplicated vertices;
3. start pose: inside the arena with one vehicle radius of clearance, not
   overlapping an obstacle, not already inside the goal;
4. goal: inside the arena with clearance, not inside an obstacle;
5. obstacles: inside the arena, pairwise non-overlapping, and the generator
   keeps a minimum free gap between obstacle discs (1.0 m on levels 0–2, 0.5 m
   on level 3, 0.15 m on level 4);
6. **disc reachability**: a `(vehicle_radius + clearance)`-inflated occupancy
   grid must contain an 8-connected path from start to goal (A*, no corner
   cutting). The grid is *never* exposed to the agent — it is a validation and
   tooling device only.

The vehicle radius used by every check above is the **disc circumscribing the
collision box** (half the body diagonal,
`0.5 * hypot(2.0, 0.9) = 1.0966 m`), derived from `VehicleParams` so the map
layer cannot drift from the physical body. Inflating by the circumscribed disc is
deliberately conservative: it may reject a map that the oriented box could
physically traverse, which is acceptable for a *reachability hint* (it is not a
planner, see the limitation below).

Metrics reported for every map:

| metric | meaning |
| --- | --- |
| `arena_area`, `arena_bbox`, `arena_vertices` | arena description |
| `obstacle_count` | number of obstacle discs |
| `straight_distance` | straight-line start → goal |
| `straight_blocked` | whether the direct line touches an inflated obstacle |
| `min_start_clearance` | free distance from the start pose to the nearest obstacle/wall |
| `path_length` | length of the A* route on the validation grid |
| `detour_factor` | `path_length / straight_distance` |
| `free_space_fraction` | share of the arena a vehicle disc can occupy |
| `grid_resolution` | cell size used for the reachability test |

Defaults: `vehicle_radius = 1.0966` (circumscribed box), `clearance = 0.1`,
`resolution = 0.35`.

Consequence of the switch from the old 1 m disc: acceptance is slightly stricter
(a 0.0966 m thicker inflation), so for a given seed the generator may now retry a
few more times. Measured after the change: 500/500 generated maps (100 seeds x 5
levels) still validate, the five shipped `examples/maps/*.json` files still
validate unchanged, and generation stays a pure function of `(seed, difficulty)`.
Saved map files are *not* affected — the geometry of a stored map does not depend
on the vehicle size, only the verdict about it does.

## Generator

`env.maps.generator.generate_map(seed, difficulty)` is **deterministic**: the map
is a pure function of `(seed, difficulty, config)`. It uses its own
`numpy.random.Generator`, so the global NumPy RNG state is never touched (this is
asserted by a test).

Algorithm, per attempt:

1. build the arena for the level (level 4 picks the shape from the seed);
2. sample a start pose inside the arena, then a goal at the configured distance
   and (for level 1) at an angle to the start heading;
3. place obstacles — levels 2–3 bias placement onto the start → goal corridor so
   the direct route really is blocked; gap and reachability constraints depend on the level;
4. validate the candidate on the final grid (resolution `0.35`); level 4
   additionally blocks the midpoint of the best route and demands that an
   alternative route still exists;
5. accept or retry, up to `max_attempts`; otherwise raise `MapGenerationError`.

| level | name | obstacles | goal placement | acceptance rule |
| --- | --- | --- | --- | --- |
| 0 | straight | 0 | straight ahead | no obstacles, clear run |
| 1 | steering | 0 | 30°–110° off the start heading | no obstacles, clear run |
| 2 | avoidance | 1–3 | straight ahead | direct route **blocked**, free space ≥ 55 % |
| 3 | detour | 3–8 | straight ahead | direct route blocked, `detour ≥ 1.25` |
| 4 | complex | 8–20 | straight ahead | blocked, `detour ≥ 1.15`, alternative route exists, free space ≥ 25 % |

Historical generation cost and reliability (100 seeds per level, CPU, original environment-stage machine; not remeasured for the final submission):

| level | median | p95 | valid | failures |
| --- | --- | --- | --- | --- |
| 0 | 3.6 ms | 4.6 ms | 100/100 | 0 |
| 1 | 4.2 ms | 5.0 ms | 100/100 | 0 |
| 2 | 5.9 ms | 9.9 ms | 100/100 | 0 |
| 3 | 29.5 ms | 117.7 ms | 100/100 | 0 |
| 4 | 28.6 ms | 78.1 ms | 100/100 | 0 |

Overrides (`GeneratorConfig.with_overrides`) are validated: unknown keys raise
`ValueError`, impossible requests (e.g. a 3 m arena) raise rather than loop.

## Command line

```bash
# write a map JSON
python scripts/generate_map.py --level 3 --seed 7 --out examples/maps/detour.json

# validate a directory (exit code 1 if anything is invalid)
python scripts/validate_maps.py examples/maps/

# validate 100 generated maps per level and print statistics
python scripts/validate_maps.py --generate 100
```

The repository ships five example maps in `examples/maps/`:
`straight.json`, `steering.json`, `avoidance.json`, `detour.json`,
`complex.json`.

## Loading a map in Python

```python
from env.maps.serialization import load_map, save_map, dumps, loads
from env.robotaxi import RobotaxiEnv

spec = load_map("examples/maps/detour.json")
params, state = RobotaxiEnv.init_params(None, spec)
obs, state = RobotaxiEnv.reset(None, params, state)
obs, state, reward, done, info = RobotaxiEnv.step(None, state, [0.5, 0.0], params)
```

Round-trips are byte-deterministic: `dumps(loads(text)) == text`.

## Swapping the map at runtime

The map lives in **`RobotaxiState`**, not in the parameters, so switching maps
does not recompile the jitted step:

```python
new_state = RobotaxiEnv.load_map_into_state(state, other_spec)
```

This is what the browser "Generate" button and `POST /api/sessions/{id}/map` do.
