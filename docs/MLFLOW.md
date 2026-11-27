# Experiment tracking (MLflow)

The project tracks PPO experiments, scripted baselines and evaluation artifacts
using the existing MLflow server and tracker. Do not assume that old smoke or
profile runs represent trained policies.

---

## 1. The server

| item | value |
| --- | --- |
| MLflow version | `3.11.1` (client pinned to the same version) |
| systemd unit | `~/.config/systemd/user/mlflow.service` (user service, enabled) |
| control | `systemctl --user status\|start\|stop\|restart mlflow` |
| bind | `0.0.0.0:5000` |
| UI / API (this machine) | <http://127.0.0.1:5000> |
| UI / API (tailnet) | <http://100.64.62.13:5000> · <http://home-pc.tailca038a.ts.net:5000> |
| backend store | `sqlite:////home/andreipc/mlflow/db.sqlite` |
| artifact store | `file:///home/andreipc/mlflow/artifacts` (served as `mlflow-artifacts:/`) |
| server log | `/home/andreipc/mlflow/server.log` |
| auth | none — the server is reachable only inside the tailnet (Host header whitelist) |
| workers | 1 (SQLite backend, no model-serving workers) |

Run artifacts are uploaded **through** the server (`mlflow-artifacts:/`), so a
client on another machine never needs a shared filesystem.

Health check:

```bash
curl -s http://127.0.0.1:5000/health          # -> 200
```

### Experiments that already exist

| id | name | purpose |
| --- | --- | --- |
| 2 | `robotaxi` | **main experiment** — training / evaluation runs for Stage 2–3 |
| 4 | `robotaxi-baseline` | reference runs of the scripted baselines (`scripts/log_baseline.py`) |
| 3 | `robotaxi-smoke` | output of the setup check only, safe to delete |
| 0, 1 | `Default`, `mcp-smoke-test` | unrelated leftovers, ignore |

Model registry holds `robotaxi-smoke-policy` (a 2-layer linear toy used to prove
the logging path). Use the name `robotaxi-policy` for real models.

---

## 2. What is already wired up in the repo

| path | role |
| --- | --- |
| `src/tracking/mlflow_tracker.py` | the only API a training script needs: run context, config flattening, episode/eval logging, Equinox → pyfunc model logging + registry, git tags |
| `src/tracking/__init__.py` | re-exports (`tracked_run`, `Tracker`, `configure`, `ensure_experiment`, …) |
| `src/tracking/example_policy.py` | 30-line importable Equinox policy + `forward` — copy this shape for real policies |
| `scripts/mlflow_smoke.py` | end-to-end verification of the whole chain (server → run → model → registry → reload) |
| `scripts/log_baseline.py` | writes the scripted baselines into `robotaxi-baseline` as reference runs |
| `requirements-mlflow.txt` | `mlflow==3.11.1`, `cloudpickle` (already installed in `/home/andreipc/IAEML/.venv`) |

Import path: the package lives under `src/`, exactly like `env`. Every script
already does `sys.path.insert(0, <repo>/src)`, so `from tracking.mlflow_tracker
import tracked_run` just works.

---

## 3. Conventions

Follow these so runs from different agents stay comparable.

**Run names** — `<algo>-<scope>-<variant>`, e.g. `ppo-level1-v2`, `sac-alllevels`,
`eval-ppo-level3`. Per-episode evaluation runs may be grouped into the same run
as training with `step` = optimisation step.

**Tags** — `stage` (`2` / `3`), plus anything you want to filter by (`algo`,
`policy`, `kind=train|eval|baseline`). `git.sha`, `git.branch`, `git.dirty`,
`host`, `tracking_uri`, `started_at` are added automatically by `tracked_run`.

**Params** — one flat namespace produced by `flatten_config` under the `cfg`
prefix: nested dicts/dataclasses become dotted keys (`cfg.env.level`). Keep
values small scalars (strings are truncated to 500 chars).

**Metrics** — three groups, all numeric:

| prefix | meaning |
| --- | --- |
| `train/*` | anything per optimisation step/update (`train/return`, `train/loss`, `train/entropy`, …) |
| `episode/level<L>/*` | one rollout, logged with an increasing `step` |
| `eval/*`, `eval/level<L>/*` | aggregates from `Tracker.log_eval` (success rate, means, medians) |

`Tracker.log_episode` maps the keys of a `scripts/run_simulation.rollout()`
summary directly: `episode/level1/episode_return`, `…/goal_reached`,
`…/collisions`, `…/steps`, `…/ms_per_step`, `…/final_goal_distance`,
`…/max_penetration`, `…/max_speed`, `…/mean_speed`, `…/sim_time`, `…/compile_s`.

`Tracker.log_eval` produces `success_rate`, `episodes`, `return_mean`,
`return_median`, `return_std`, `collisions_mean`, `collisions_max`,
`steps_mean`, `ms_per_step_median`, `final_goal_distance_mean`,
`max_penetration_max`. Missing inputs are not logged as zero; older smoke runs
may contain fabricated `max_penetration_max=0` and should not be interpreted as
measurements. `collision_count` is the number of contact-positive external
steps, not a count of unique collisions; see `reports/ppo-contact-semantics.md`.

Supplementary `resources/gpu_device_vram_*` metrics are whole-device values,
while `resources/gpu_process_vram_used_gb` is NVML's current-process value when
available. Peaks prefixed `summary/` are sampled lower bounds, not guaranteed
true instantaneous maxima. `resources/process_rss_peak_os_gb` is the Linux
process high-water RSS. Native MLflow `system/*` metrics remain device/system
wide. JAX preallocation affects reserved device memory; inspect the recorded
`config/runtime-provenance.json` before comparing runs.

**Artifacts** — `map/spec.json` (the `MapSpec` used), `notes.txt`, and whatever
checkpoints you need. Avoid multi-hundred-MB files; the backend is a single
SQLite file plus a local artifact directory.

**Models** — one registered model per policy family (`robotaxi-policy`), one
version per run, alias `current` for the best/current one.
`latest` is a **reserved** alias name in MLflow — do not use it. Registration defaults to no alias; do not move `current` without a separate promotion decision.

---

## 4. Proposed PPO chart layout

The experiment page and individual run pages keep chart layouts in the browser's
local storage, not in the MLflow tracking database. The MLflow MCP can inspect
metric histories but does not configure another browser's chart layout. The
following is the agreed **layout specification**, not a claim that it is already
installed in the UI. No run data needs to be deleted to implement it.

For one run, put the five level metrics of the same kind on one line chart,
when supported. Use physical steps as the primary x-axis. Validation is sparse:
show points and avoid smoothing so that interpolation is not mistaken for
measurements. Use consistent level colors if the UI allows.

| Group | Chart | Metrics | Status |
| --- | --- | --- | --- |
| Quality | Goal rate, L0–L4 | `eval/levelN/success_rate` | Available |
| Quality | Clean goal rate, L0–L4 | `eval/levelN/clean_goal_rate` | New runs; older runs lack joint outcomes |
| Safety | Contact-positive episode fraction, L0–L4 | `eval/levelN/contact_episode_fraction` | Available |
| Safety | Mean contact-positive steps, L0–L4 | `eval/levelN/contact_steps_mean` | Available |
| Driving speed | Mean time to goal, successful episodes only, L0–L4 | `eval/levelN/time_to_goal_seconds_mean` | Available when goals occur |
| Curriculum | Training success EMA, L0–L4 | `curriculum/levelN_train_success_ema` | Available, but controller semantics differ between curricula |
| Curriculum | Probability of new assignment, L0–L4 | `curriculum/levelN_probability` | Available; not the same as physical-step share |
| Curriculum | End-of-rollout occupied slots, L0–L4 | `train/levelN_occupied_slots` | Mixed-slots runs only |

Use separate plots for goal rate, contact fraction and contact steps: they have
different interpretations. A contact step is not necessarily a distinct crash,
and a contact-free episode may time out. Clean goal rate is the fraction of all
validation episodes with both a goal and zero contact steps. It cannot be
recovered from separate goal and contact fractions in older runs.
The driving-time metric includes successful episodes only and must be read
alongside the goal rate.

For comparing runs, use one chart per level with runs as lines, avoiding 25
lines in a single chart. Place quality versus physical steps next to quality
versus elapsed time; comparison should use a common validation protocol and
budget. Time to a quality threshold can be derived from validation history but
is limited by validation frequency. Check the time origin: some older runs did
not include initial map preparation in MLflow run duration.

Keep PPO diagnostics (KL, clipping, entropy, separate policy/value losses,
gradient norms and finite flag), system resources, and map-pool metrics in
secondary sections. The current mixed-slots trainer also logs level-specific
new assignments, completed episodes and physical steps; those are distinct
from assignment probability and occupied slots. Historical runs may not contain
all newer metrics.

---

## 5. Recipes

### 5.1 Minimal run

```python
import sys; sys.path.insert(0, "src")
from tracking.mlflow_tracker import tracked_run

with tracked_run(run_name="debug-1", tags={"stage": "2", "kind": "train"}) as tr:
    tr.log_config({"lr": 3e-4, "env": {"level": 1, "seed": 0}})
    tr.log_metrics({"train/return": 12.5}, step=0)
```

### 5.2 Training loop (Equinox policy, PPO/SAC/…)

```python
import jax, jax.numpy as jnp, optax
from tracking.mlflow_tracker import tracked_run

with tracked_run(run_name="ppo-level1-v1", tags={"stage": "2", "kind": "train"}) as tr:
    tr.log_config({
        "algo": "ppo", "seed": 0, "updates": 500,
        "env": {"level": 1, "reward_mode": "stage1", "max_steps": 3600,
                "obs_size": 43, "dt": 1 / 60},
        "opt": {"lr": 3e-4, "clip": 0.2, "epochs": 4},
    })

    for update in range(500):
        ...                                  # params = optax.apply_updates(...)
        tr.log_metrics({"train/loss": float(loss), "train/return": float(ret),
                        "train/entropy": float(entropy)}, step=update)

        if update % 25 == 0:                 # periodic evaluation on held-out seeds
            summaries = [rollout_with(policy, level=1, seed=100 + i) for i in range(5)]
            tr.log_eval(summaries, step=update, prefix="eval/level1")

    tr.log_model_equinox(policy, forward=policy_forward, example_input=obs_probe,
                         name="policy", register="robotaxi-policy")
```

`policy_forward(module, batch) -> (n, 2)` must accept a NumPy `(n, 43)` array and
return `(n, [throttle, steering])` — that is the pyfunc contract used at load
time by any evaluation script.

**Both the module class and `forward` must be defined in an importable module**
(`src/algorithms/…` or `src/tracking/example_policy.py`), never inside the
script you run. MLflow pickles them *by reference*; definitions living in
`__main__` are pickled by value and fail to reload in another process
(`AttributeError: 'TinyPolicy' object has no attribute 'w'`).
`src/tracking/example_policy.py` is a 30-line template to copy.

### 5.3 Logging an episode of the real environment

```python
from run_simulation import rollout            # scripts/ on sys.path
summary = rollout(spec, "path", max_steps=1800, seed=0, verbose=False)
tr.log_episode(summary, step=step)                       # episode/* metrics
tr.log_map(spec)                                         # map/spec.json artifact
```

For a policy-driven rollout replace `"path"` by your own loop that calls
`RobotaxiEnv.step(...)`; keep the returned dict keys identical to
`rollout()`'s summary so `log_episode` / `log_eval` stay useful.

### 5.4 Load a registered model back

```python
import mlflow.pyfunc
model = mlflow.pyfunc.load_model("models:/robotaxi-policy@current")
action = model.predict(obs[None, :])          # (1, 43) -> (1, 2)
```

This requires the project `src/` on `sys.path` (the pyfunc wrapper class is
pickled by reference, `tracking.mlflow_tracker._EquinoxPyfuncModel`).
`import tracking.mlflow_tracker` also calls `configure()`, which sets the global
MLflow tracking URI — without it a bare `mlflow.pyfunc.load_model` would look for
a local `./mlruns` store and report "Registered Model not found".

Leaves-only reload, without MLflow `predict`:

```python
from tracking.mlflow_tracker import load_equinox_model
policy = load_equinox_model("models:/robotaxi-policy@current", like=template_module)
```

### 5.5 Raw JAX checkpoint (no pyfunc flavour)

```python
tr.log_model_fallback(policy, name="policy")   # -> runs:/<id>/model/policy.eqx
```

Restore with `eqx.tree_deserialise_leaves(path, like=template_module)`.

### 5.6 Comparing runs

UI: experiment `robotaxi` → select runs → *Compare* (charts + parallel
coordinates). Programmatically:

```python
from tracking.mlflow_tracker import client
cl = client()
runs = cl.search_runs(experiment_ids=["2"], filter_string="tags.algo = 'ppo'",
                      order_by=["metrics.`eval/level1/success_rate` DESC"])
for r in runs[:10]:
    print(r.info.run_id, r.data.metrics.get("eval/level1/success_rate"))
```

### 5.7 Turning tracking off

`MLFLOW_DISABLED=1` makes every `Tracker` call a silent no-op (unit tests, CI,
quick experiments). `MLFLOW_TRACKING_URI` overrides the server URL, e.g.
`http://100.64.62.13:5000` from another machine.

---

## 6. How to verify the setup

```bash
cd IAEML-assignment
../.venv/bin/python scripts/mlflow_smoke.py     # server, run, artifacts, model, registry, reload
../.venv/bin/python scripts/log_baseline.py     # refresh the reference baselines
```

The smoke script prints `[ ok ]` per step and exits non-zero on the first
failure, so it is safe to use as a pre-flight check inside a training script.

## 7. Fine print / troubleshooting

* **`403 Invalid Host header`** — MLflow 3.x validates the `Host` header and
  matches it *including the port*. The unit whitelists
  `100.64.62.13:*`, `home-pc:*`, `home-pc.tailca038a.ts.net:*`, `localhost:*`,
  `127.0.0.1:*`. If you access the UI under another name, add it to
  `--allowed-hosts` in `~/.config/systemd/user/mlflow.service` and
  `systemctl --user daemon-reload && systemctl --user restart mlflow`.
* **`TrackerUnavailable`** — the server is down or `MLFLOW_TRACKING_URI` points
  elsewhere. `systemctl --user start mlflow`, then re-run the smoke script.
* **Do not start a second MLflow server** and do not point the client at
  `./mlruns`. One server, one backend (`/home/andreipc/mlflow`).
* **SQLite backend** — concurrent writers are serialised; keep training
  processes writing to one run each, and avoid hundreds of parallel workers.
* **No auth** — the server trusts the tailnet. Never bind it to `0.0.0.0`
  without `--allowed-hosts`, and never expose port 5000 beyond the tailnet.
* **`latest` alias is reserved** by MLflow; `log_model_equinox` defaults to
  `current`.
* **Policy class / `forward` in `__main__`** — see §4.2; models logged from a
  script-defined class cannot be reloaded (and the input-example signature
  inference fails with `Failed to run the predict function`).
* **Model reload needs the repo on `sys.path`** — see §4.4.
* The GPU note `CUDA-enabled jaxlib is not installed. Falling back to cpu.` is
  expected: JAX runs on CPU in `/home/andreipc/IAEML/.venv`.
