#!/usr/bin/env python3
"""Record a trusted recurrent checkpoint as a browser-compatible action replay."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import jax
import jax.numpy as jnp
import numpy as np
from algorithms.recurrent_inference import load_recurrent_policy, recurrent_action
from algorithms.checkpoint import read_checkpoint_config
from algorithms.streaming_training import load_stream_policy
from env.maps.generator import generate_map
from env.maps.serialization import to_dict
from env.robotaxi import RobotaxiEnv, RobotaxiParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--level', type=int, choices=range(5), default=0)
    parser.add_argument('--seed', type=int, default=605000)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-steps', type=int, default=3600)
    args = parser.parse_args()
    if args.max_steps <= 0:
        parser.error('--max-steps must be positive')
    config = read_checkpoint_config(args.checkpoint)
    if config.get('format') == 'lstm-stream-policy-v1':
        model, normalizer, config = load_recurrent_policy(args.checkpoint)
        memory = model.initial_state()
        policy = jax.jit(lambda obs, mem: recurrent_action(model, normalizer, obs, mem))
        policy_type = 'recurrent-ppo'
    elif config.get('format') == 'stream-policy-v1':
        model, config = load_stream_policy(args.checkpoint)
        memory = ()
        policy = jax.jit(lambda obs, mem: (model(obs), mem))
        policy_type = 'mlp-ppo'
    else:
        raise ValueError('unsupported checkpoint format')
    spec = generate_map(seed=args.seed, difficulty=args.level)
    params, state = RobotaxiEnv.init_params(None, spec, params=RobotaxiParams())
    frames = []
    done = False
    contacts = 0
    while len(frames) < args.max_steps and not done:
        obs = RobotaxiEnv.get_observation(state, params)[0].as_vector()
        action, memory = policy(obs, memory)
        action_np = np.asarray(action)
        if action_np.shape != (2,) or not np.isfinite(action_np).all():
            raise ValueError('policy returned invalid action')
        for _ in range(min(config.get('ppo', {}).get('action_repeat', 3), args.max_steps - len(frames))):
            _, state, _, done, info = RobotaxiEnv.step(None, state, jnp.asarray(action_np), params)
            frames.append({'step': len(frames), 'throttle': float(action_np[0]), 'steering': float(action_np[1])})
            contacts += int(np.asarray(info['contact_count']) > 0)
            if bool(done):
                break
    demo = {'format': 'robotaxi-demo', 'version': 1, 'dt': params.dt, 'map': to_dict(spec),
            'meta': {'map_seed': args.seed, 'map_difficulty': args.level, 'reward_mode': 'stage1',
                     'policy': policy_type, 'steps': len(frames), 'goal_reached': bool(state.goal_reached),
                     'contact_steps': contacts, 'action_repeat': config.get('ppo', {}).get('action_repeat', 3)},
            'frames': frames}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(demo, f, indent=1)
    print(f'{args.out}: {len(frames)} steps; goal={demo["meta"]["goal_reached"]}; contact_steps={contacts}')


if __name__ == '__main__':
    main()
