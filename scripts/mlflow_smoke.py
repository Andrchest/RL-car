#!/usr/bin/env python3
"""End-to-end check of the MLflow setup used by this project.

What it verifies, in order:

1. the tracking server answers ``/health``;
2. the ``robotaxi`` / ``robotaxi-smoke`` experiments exist;
3. a real ``rollout()`` of the scripted baseline is logged (params, metrics, map artifact);
4. an Equinox policy is logged as a pyfunc model and registered in the model registry;
5. the registered model is loaded back and reproduces its predictions.

Examples
--------
    python scripts/mlflow_smoke.py                   # full check
    python scripts/mlflow_smoke.py --no-register     # skip the model registry part
    MLFLOW_TRACKING_URI=http://100.64.62.13:5000 python scripts/mlflow_smoke.py

Exit code 0 means every step passed; failures name the failing step.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import jax  # noqa: E402
import numpy as np  # noqa: E402

from tracking.mlflow_tracker import (  # noqa: E402
    DEFAULT_EXPERIMENT,
    check_server,
    ensure_experiment,
    tracked_run,
    tracking_uri,
)

# the policy and its `forward` must live in an importable module (see the docstring
# of tracking/example_policy.py) so a reloaded model keeps working
from tracking.example_policy import OBS_SIZE, TinyPolicy, forward  # noqa: E402

SMOKE_EXPERIMENT = "robotaxi-smoke"
REGISTERED_NAME = "robotaxi-smoke-policy"


def step(message: str) -> None:
    print(f"  [ ok ] {message}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--register", default=REGISTERED_NAME,
                        help="registered model name ('' = log without registering)")
    parser.add_argument("--no-register", action="store_const", const="", dest="register")
    args = parser.parse_args()

    print(f"tracking URI: {tracking_uri()}")

    # 1 - server ------------------------------------------------------------ #
    if not check_server():
        print("  [FAIL] tracking server /health is not reachable", file=sys.stderr)
        return 2
    step("server /health")

    # 2 - experiments ------------------------------------------------------- #
    for name in (DEFAULT_EXPERIMENT, SMOKE_EXPERIMENT):
        exp_id = ensure_experiment(name)
        step(f"experiment {name!r} present (id={exp_id})")

    # 3 - a real rollout ---------------------------------------------------- #
    import mlflow
    import mlflow.pyfunc
    from mlflow.tracking import MlflowClient

    from env.maps.generator import generate_map
    from run_simulation import rollout

    spec = generate_map(seed=args.seed, difficulty=args.level)
    summary = rollout(spec, "path", max_steps=args.max_steps, seed=args.seed, verbose=False)
    print(f"  rollout: steps={summary['steps']} goal={summary['goal_reached']} "
          f"return={summary['episode_return']:.2f}")

    client = MlflowClient(tracking_uri=tracking_uri())
    with tracked_run(run_name="smoke-baseline", experiment=SMOKE_EXPERIMENT,
                     tags={"kind": "smoke", "stage": "0"}) as tr:
        tr.log_config({"policy": "path", "level": args.level, "seed": args.seed,
                       "max_steps": args.max_steps,
                       "observation": {"size": OBS_SIZE, "kind": "lidar+gps+ego"}})
        tr.log_episode(summary)
        tr.log_eval([summary], step=1)
        tr.log_map(spec)
        tr.log_text("smoke run written by scripts/mlflow_smoke.py", "notes.txt")
        run_id = tr.run_id
    step(f"run logged ({run_id[:8]}) with params/metrics/artifacts")

    fetched = client.get_run(run_id)
    assert fetched.data.metrics, "no metrics stored on the run"
    artifacts = [a.path for a in client.list_artifacts(run_id)]
    assert any("map" in path for path in artifacts), f"map artifact missing: {artifacts}"
    step(f"{len(fetched.data.metrics)} metrics and artifacts {artifacts} readable back")

    # 4 - model logging (+ registration) ------------------------------------ #
    module = TinyPolicy(jax.random.PRNGKey(0))
    probe = np.zeros((1, OBS_SIZE), dtype=np.float32)
    expected = forward(module, probe)

    with tracked_run(run_name="smoke-model", experiment=SMOKE_EXPERIMENT,
                     tags={"kind": "smoke", "stage": "0"}) as tr:
        result = tr.log_model_equinox(module, forward=forward, example_input=probe,
                                      name="policy", register=args.register or None,
                                      metadata={"obs_size": OBS_SIZE})
        model_run_id = tr.run_id
    step(f"equinox model logged: {result['model_uri']}")
    if result["registered"]:
        step(f"registered as {result['registered']['name']} "
             f"v{result['registered']['version']} "
             f"(alias {result['registered']['alias']!r})")

    # 5 - reload and compare ------------------------------------------------ #
    uri = (f"models:/{args.register}@{result['registered']['alias']}"
           if result["registered"] else result["model_uri"])
    loaded = mlflow.pyfunc.load_model(uri)
    actual = np.asarray(loaded.predict(probe), dtype=np.float64)
    if not np.allclose(actual, expected, atol=1e-5):
        print(f"  [FAIL] reloaded model mismatch: {actual} != {expected}", file=sys.stderr)
        return 3
    step(f"model reloaded from {uri} and predictions match")

    print(f"\nAll checks passed. Model run: {model_run_id}")
    exp_id = ensure_experiment(SMOKE_EXPERIMENT)
    print(f"UI: {tracking_uri()}/#/experiments/{exp_id}/runs/{model_run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
