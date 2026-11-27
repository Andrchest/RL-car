#!/usr/bin/env python3
"""Produce a browser-replayable action recording from an MLflow PPO model.

Example: python scripts/ppo_replay.py --model-uri models:/robotaxi-policy@current
         --level 1 --seed 100000 --out /tmp/ppo-demo.json
Only load trusted MLflow models: the existing pyfunc flavour uses cloudpickle.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import jax.numpy as jnp
import numpy as np
import mlflow.pyfunc
import tracking.mlflow_tracker  # configures the existing tracking server
from env.maps.generator import generate_map
from env.maps.serialization import to_dict
from env.robotaxi import RobotaxiEnv, RobotaxiParams


def record(model, level, seed, max_steps):
    spec = generate_map(seed=seed, difficulty=level)
    params, state = RobotaxiEnv.init_params(None, spec, params=RobotaxiParams())
    frames = []
    while len(frames) < max_steps:
        obs = RobotaxiEnv.get_observation(state, params)[0].as_vector()
        action = np.asarray(model.predict(np.asarray(obs, np.float32)[None, :]), dtype=np.float32)
        if action.shape != (1, 2) or not np.all(np.isfinite(action)) or np.any(np.abs(action) > 1):
            raise ValueError('model must return finite action shape (1, 2) in [-1, 1]')
        done = False
        for _ in range(min(3, max_steps - len(frames))):
            _, state, _, done, _ = RobotaxiEnv.step(None, state, jnp.asarray(action[0]), params)
            frames.append({'step': len(frames), 'throttle': float(action[0, 0]),
                           'steering': float(action[0, 1])})
            if bool(done): break
        if bool(done): break
    return {'format': 'robotaxi-demo', 'version': 1, 'dt': params.dt, 'map': to_dict(spec),
            'meta': {'map_seed': seed, 'map_difficulty': level, 'reward_mode': 'stage1',
                     'policy': 'ppo', 'steps': len(frames), 'goal_reached': bool(state.goal_reached),
                     'episode_return': float(state.episode_return), 'action_repeat': 3}, 'frames': frames}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-uri', required=True)
    p.add_argument('--level', type=int, choices=[0, 1, 2], default=0)
    p.add_argument('--seed', type=int, default=100000)
    p.add_argument('--max-steps', type=int, default=3600)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.max_steps <= 0: p.error('--max-steps must be positive')
    model = mlflow.pyfunc.load_model(args.model_uri)
    demo = record(model, args.level, args.seed, args.max_steps)
    demo['meta']['model_uri'] = args.model_uri
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(demo, indent=1), encoding='utf-8')
    print(f"{args.out}: {len(demo['frames'])} frames; goal={demo['meta']['goal_reached']}")


if __name__ == '__main__': main()
