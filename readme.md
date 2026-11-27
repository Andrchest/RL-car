# RL-car: Robotaxi and Reinforcement Learning

A JAX-based 2D vehicle simulator and PPO agent built for the IAEML coursework. The project starts with a four-wheel vehicle model and generated obstacle maps, then trains an agent to reach a destination and fine-tunes it to reduce contacts. This is a simulation experiment, not a safety-certified driving system.

**Author:** Andrei Polevoi

**Course foundation:** [IAEML assignment repository](https://github.com/InnoRL/IAEML-assignment). No classmate code was used. The project was developed with AI-agent assistance; the author's reflections describe that process.

## Start here

- [Assignment 1 report — environment and dynamics](reports/assignment1.md)
- [Assignment 2 report — PPO training and results](reports/assignment2.md)
- [Video demonstrations and explanations](demos/README.md) · [Open the gallery](demos/index.html)
- [Model selection and held-out evaluation](reports/submission-model-protocol-20261125.md)
- [Physics](docs/PHYSICS.md) · [Rewards](docs/REWARDS.md) · [Maps](docs/MAPS.md) · [LSTM](docs/LSTM.md)

The videos show individual selected episodes, not a statistical comparison. In the held-out evaluation, the selected model reached the goal without contact on 489/512 level-4 episodes (95.51%); uncertainty and limitations are described in the report.

## Installation

Python 3.10 and 3.12 were tested on Linux. Create a virtual environment and install the requirements:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt -r requirements-web.txt -r requirements-ppo.txt -r requirements-mlflow.txt
```

JAX's default installation runs on CPU. GPU training requires a compatible JAX/CUDA installation. MP4 generation additionally requires `ffmpeg` installed on the system; optional site-rendered video generation uses Firefox and Selenium.

## Run the environment

```bash
python scripts/run_simulation.py --level 1 --seed 0
python scripts/run_simulation.py --serve --port 8000
```

Open `http://127.0.0.1:8000/` for the browser simulator. Use W/S or the arrow keys for forward/reverse and A/D or the arrows to steer; R resets and Space pauses. The original course example, which uses `BaseEnv` rather than the new vehicle model, is available with `python src/main.py`.

## Reproduce a learned-policy episode

The provided `submission/robotaxi-recurrent.eqx` contains the selected model and observation normalizer; it does not require an MLflow server. On CPU:

```bash
JAX_PLATFORMS=cpu python scripts/recurrent_record_demo.py --checkpoint submission/robotaxi-recurrent.eqx --level 3 --seed 605000 --out /tmp/robotaxi-demo.json
JAX_PLATFORMS=cpu python scripts/ppo_replay_precompute.py /tmp/robotaxi-demo.json /tmp/robotaxi-snapshots.json
python scripts/render_replay_video.py /tmp/robotaxi-snapshots.json /tmp/robotaxi-demo.mp4
```

Use new output paths if these files already exist. The gallery includes site-rendered variants with and without LiDAR. Individual episodes may vary slightly across devices or numerical execution paths. The inference checkpoint does **not** contain the optimizer, environment state or RNG required for exact training resumption.

## Tests

```bash
JAX_PLATFORMS=cpu python -m pytest -q
```

The full CPU suite passed in Python 3.10 and 3.12 during preparation. Browser rendering and video playback should also be checked on the target machine; see `docs/TESTING.md`.

## Project structure

- `src/env/`: environment, vehicle physics, sensors, rewards and map generation.
- `src/algorithms/`: PPO, recurrent policies, training, evaluation and inference.
- `src/web/`: browser simulator and Canvas renderer.
- `scripts/`: training, evaluation, replay and demonstration tools.
- `submission/`: selected inference checkpoint.
- `demos/`: replay data, videos and gallery.
- `reports/`: assignment reports and evaluation evidence.
- `tests/`: environment, PPO and integration tests.

The environment uses static circular obstacles and a simplified vehicle model. A contact-positive step is not necessarily a separate collision. The held-out test is a finite sample from the same map generator; success on all possible maps is not established.
