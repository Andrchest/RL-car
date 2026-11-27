# RL-car: teaching a robotaxi to drive

A coursework project for IAEML by **Andrei Polevoi**. It combines a JAX-based vehicle simulator with a reinforcement-learning agent: first the agent learns to reach a destination, then it is fine-tuned to reduce contact with obstacles.

## [▶ Watch the demonstrations](https://andrchest.github.io/RL-car/)

The site shows the first and second training stages on the same map, examples of MLP and LSTM policies, and both clean and contact episodes of the final model. Use **Enable LiDAR** to show the agent's sensor rays and the direction to the goal. These are selected examples, not a statistical comparison.

## Where to read

Start with the two reports below. The [documentation guide](docs/README.md) maps the technical references and explains terminology; reading code is optional.

| What | Where |
| --- | --- |
| Assignment 1: environment, physics, rewards and reflection | [Environment report](reports/assignment1.md) |
| Assignment 2: PPO, experiments, optimizations and reflection | [RL report](reports/assignment2.md) |
| Video cases, models and replay details | [Demonstration notes](demos/README.md) |
| Checkpoint selection and held-out test protocol | [Model evaluation](reports/submission-model-protocol-20261125.md) |
| Detailed design | [Physics](docs/PHYSICS.md), [maps](docs/MAPS.md), [rewards](docs/REWARDS.md), [LSTM](docs/LSTM.md) |

## What the project does

**1. Simulates the driving task.** `RobotaxiEnv` extends the course's `BaseEnv`. It models a four-wheel car with steering, tyre forces, friction and collision response. Maps contain static circular obstacles and are generated from seeds across five difficulty levels. The agent observes 32 LiDAR rays, information about the goal and vehicle motion; its two actions control acceleration and steering.

**2. Trains a PPO agent.** The repository contains both feed-forward MLP and recurrent LSTM policies. The selected policy uses separate LSTM actor and critic networks. Training first focused on reaching the goal; a subsequent fine-tuning stage increased the penalty for contact. Parallel JAX environments, streamed maps and batched validation helped make experiments practical. See the RL report for configurations, comparisons and limitations.

**3. Evaluates the result.** On an unused set of 512 generated maps per level, the selected checkpoint reached the goal with no contact in 489/512 level-4 episodes (**95.51%**). This is a finite-sample estimate, not a guarantee: the approximate 95% Wilson interval is 93.35–96.99%. A contact-positive step is not necessarily a separate collision, and selected videos are not a substitute for evaluation across many maps.

## Run locally

Python 3.10 and 3.12 were tested on Linux. The following installs dependencies for the environment, tests, web simulator and PPO tooling:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt -r requirements-web.txt -r requirements-ppo.txt -r requirements-mlflow.txt
```

JAX's default installation works on CPU. GPU training needs a compatible JAX/CUDA installation. Rendering MP4 files also requires a system `ffmpeg` installation.

### Explore the environment

```bash
python scripts/run_simulation.py --level 1 --seed 0
python scripts/run_simulation.py --serve --port 8000
```

Open <http://127.0.0.1:8000/> for the browser simulator. Use W/S or arrow keys for forward/reverse and A/D or arrow keys to steer; R resets and Space pauses. `python src/main.py` starts the original course `BaseEnv` example, not the new vehicle model.

### Run the trained model without MLflow

The included `submission/robotaxi-recurrent.eqx` contains the selected policy and its observation normalizer. The following records an episode, replays it through the environment and renders a video on CPU:

```bash
JAX_PLATFORMS=cpu python scripts/recurrent_record_demo.py --checkpoint submission/robotaxi-recurrent.eqx --level 3 --seed 605000 --out /tmp/robotaxi-demo.json
JAX_PLATFORMS=cpu python scripts/ppo_replay_precompute.py /tmp/robotaxi-demo.json /tmp/robotaxi-snapshots.json
python scripts/render_replay_video.py /tmp/robotaxi-snapshots.json /tmp/robotaxi-demo.mp4
```

Use new output paths if files already exist. Numerical trajectories can vary across devices and execution paths. The checkpoint is for inference: it does **not** contain optimizer, environment or RNG state for exact training resumption.

### Run tests

```bash
JAX_PLATFORMS=cpu python -m pytest -q
```

The full CPU suite was verified from a fresh clone with Python 3.10. See [testing notes](docs/TESTING.md) for coverage and browser checks.

## Code layout

- `src/env/` — vehicle dynamics, observations, rewards and map generation.
- `src/algorithms/` — PPO, LSTM variants, training, inference and evaluation.
- `src/web/` — browser simulator and Canvas renderer.
- `scripts/` — training, evaluation and replay tools.
- `submission/` — the selected inference checkpoint.
- `demos/` — replay data, videos and gallery; `reports/` — reports and evaluation evidence; `tests/` — automated tests.

The project builds on the [course-provided IAEML repository](https://github.com/InnoRL/IAEML-assignment); no classmate code was used. It was developed with AI-agent assistance, as described in the author's reflections. The model and environment are simplified and are not intended for real-world driving.
