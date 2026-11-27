# Verification and its limits

[Documentation guide](README.md)

## Run the automated suite

Install all requirements listed in the [root README](../readme.md), then run from the repository root:

```bash
JAX_PLATFORMS=cpu python -m pytest -q
JAX_PLATFORMS=cpu python -m pytest -m "not slow"
JAX_PLATFORMS=cpu python -m pytest tests/test_vehicle_dynamics.py -k braking -v
```

`conftest.py` adds `src/` to the import path. `slow` marks longer soak, episode and subprocess tests; excluding it is a quicker check, not equivalent to the full suite. A fresh clone of the published submission passed the full CPU suite on Python 3.10 during preparation. MLflow emitted a non-failing type-hint warning.

## Coverage by subsystem

| Subsystem | Checks |
| --- | --- |
| Vehicle and steering | Rest, acceleration, coasting, brake/reverse continuity, steering geometry, force limits, finite random-action rollouts |
| Collisions | Box/disc and wall geometry, off-centre impulses, reversing impacts, penetration recovery and selected no-energy-gain cases |
| Maps | Schema, serialization, seeded generation, obstacle masking and A* reachability |
| Observations and environment | 43-value layout, relative bearing, translation invariance, `jit`/`vmap`, map changes, goal/timeout and frozen-after-done behavior |
| Rewards | Legacy formulas, training contact penalties, one-time goal/contact terms and terminal bookkeeping |
| PPO and recurrence | Rollout shapes, boundaries, recurrent memory reset, sequence updates, inference/checkpoint loading, curriculum and validation |
| Web and CLI | HTTP/WebSocket behavior, payloads, replay checks and subprocess tools |

Selected-impact tests do not prove continuous collision detection in all configurations. Finite rollouts do not establish numerical stability for arbitrary run length. Passing PPO tests does not establish learning quality; that requires separate held-out evaluation.

## Browser smoke test

This is separate from pytest and needs Selenium, Firefox and a compatible geckodriver. In one terminal:

```bash
PYTHONPATH=src python -m uvicorn web.app:app --port 8010
```

In another:

```bash
python scripts/browser_smoke.py
```

The script checks connection, Canvas painting, driving/reversing, map tools, live contact telemetry, recording, LiDAR origin and contact-overlay pixel changes. `FIREFOX_BINARY` can select a browser binary. Browser binaries/driver paths are platform-dependent; the preparation machine used a snap Firefox installation. Screenshots are generated under `reports/screenshots/`, not promised as bundled evidence.

Historical environment-stage browser checks passed. They are not a new cross-browser certification of the final gallery. Visual appearance and chosen video episodes were reviewed manually; full gallery toggle behavior, all screen sizes and every browser are not covered by the CPU suite.

## Policy and video checks

The [README reproduction commands](../readme.md#run-the-trained-model-without-mlflow) load the bundled checkpoint without a tracking server. A fresh published clone completed L3 seed 605000 in 368 external steps, reaching the goal with no contact on CPU. The held-out aggregate evaluation is documented [separately](../reports/submission-model-protocol-20261125.md).

Site videos were generated using the Canvas renderer, decoded with ffmpeg and inspected through selected previews and user playback. This does not imply every frame was manually reviewed. Numerical trajectories can differ between CPU replay and batched GPU evaluation.
