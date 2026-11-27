# Experiment tracking with MLflow

[Documentation guide](README.md) · [RL report](../reports/assignment2.md)

MLflow records training configurations, learning curves, checkpoints and evaluation artifacts. **It is not needed to run the submitted checkpoint or watch the videos.** The original experiment database and private server are not included; published evaluation evidence is under `reports/submission-model-evaluation-20261125/`.

## Local setup

Install `requirements-mlflow.txt`. To create your own local tracking server, run the following in a separate terminal from the project root:

```bash
mlflow server --host 127.0.0.1 --port 5000 \
  --backend-store-uri sqlite:///mlflow.db \
  --serve-artifacts --artifacts-destination ./mlartifacts
```

The tracker defaults to `http://127.0.0.1:5000`. Set `MLFLOW_TRACKING_URI` to use a different server. Keep the server local unless authentication and network access controls are configured. To disable tracking for tests or local experiments, set `MLFLOW_DISABLED=1`.

## What to compare

| Question | Metrics / evidence |
| --- | --- |
| Does it reach the goal? | `eval/levelN/success_rate` |
| Does it arrive without contact? | `eval/levelN/clean_goal_rate` |
| How often does contact occur? | `eval/levelN/contact_episode_fraction`, `contact_steps_mean` |
| How quickly do successful trips finish? | `eval/levelN/time_to_goal_seconds_mean` |
| What does the curriculum sample? | `curriculum/levelN_probability`, training EMA and slot occupancy |
| How expensive is training? | Quality versus physical steps **and** elapsed time; rollout/PPO/validation timing |
| Is PPO behaving reasonably? | KL, clipping, entropy, policy/value losses, gradients and finite flags |

Plot each quality measure separately, with consistent level colors and unsmoothed validation points. Compare runs on the same validation maps/protocol and budget. Sparse validation gives a threshold interval, not the exact instant a quality target was reached.

A contact step is not a separate crash. A contact-free timeout is not a clean goal. Assignment probabilities are not occupied-slot or physics-step shares. Time-to-goal includes successes only and must be read beside success rate. Older runs may lack newer joint metrics; do not reconstruct clean success from unrelated goal/contact averages.

## Tracker interface

`src/tracking/mlflow_tracker.py` supplies `tracked_run`, configuration logging, scalar metrics, evaluation summaries and model/artifact logging. Scripts add `src/` to the import path. A minimal example from the repository root:

```python
import sys
sys.path.insert(0, "src")
from tracking.mlflow_tracker import tracked_run

with tracked_run(run_name="example", tags={"kind": "train"}) as tracker:
    tracker.log_config({"learning_rate": 0.0003})
    tracker.log_metrics({"train/loss": 0.1}, step=1)
```

Run metadata includes Git revision and dirty state. Check these and the stored configuration before comparing historical runs. Model classes and prediction functions registered with MLflow must live in importable modules, not only in a script's `__main__`.

The submission uses a self-contained recurrent inference checkpoint rather than requiring the MLflow registry. See [LSTM](LSTM.md) for checkpoint contents and limitations.
