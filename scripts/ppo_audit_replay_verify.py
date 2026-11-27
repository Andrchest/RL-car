#!/usr/bin/env python3
"""Re-run recorded audit actions and compare replay result against audit metadata."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import equinox as eqx
import jax
import jax.numpy as jnp
import mlflow
import numpy as np
from env.maps.serialization import from_dict
from env.robotaxi import RobotaxiEnv, RobotaxiParams
from tracking.mlflow_tracker import tracked_run, check_server


def replay(state, actions, params):
    def step(state, action):
        _, out, _, _, _ = RobotaxiEnv.step(None, state, action, params)
        return out, None
    return jax.lax.scan(step, state, actions)[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit-run', required=True)
    args = p.parse_args()
    if not check_server(): raise RuntimeError('MLflow unavailable')
    index = mlflow.artifacts.load_dict(f'runs:/{args.audit_run}/behavior/replay-index.json')['categories']
    params = RobotaxiParams()
    run = eqx.filter_jit(lambda state, actions: replay(state, actions, params))
    rows = []
    with tracked_run(run_name='ppo-behavior-replay-verification',
                     tags={'algorithm': 'ppo', 'kind': 'behavior', 'source_audit_run': args.audit_run}) as tr:
        print('run_id:', tr.run_id, flush=True)
        for category, source in index.items():
            if source is None: continue
            try:
                demo = mlflow.artifacts.load_dict(f'runs:/{args.audit_run}/replays/{category}.json')
            except mlflow.exceptions.MlflowException as exc:
                print('missing replay', category, str(exc), flush=True)
                continue
            _, initial = RobotaxiEnv.init_params(None, from_dict(demo['map']), params=params)
            actions = jnp.asarray([[f['throttle'], f['steering']] for f in demo['frames']], dtype=jnp.float32)
            out = jax.device_get(run(initial, actions))
            row = {'category': category, 'seed': source['seed'], 'level': source['level'],
                   'source_success': demo['meta']['success'], 'replay_success': bool(out.goal_reached),
                   'source_steps': demo['meta']['external_steps'], 'replay_steps': int(out.time),
                   'source_collision_count': demo['meta']['environment_collision_count'],
                   'replay_collision_count': int(out.collision_count),
                   'source_return': demo['meta']['episode_return'], 'replay_return': float(out.episode_return)}
            row['outcome_match'] = row['source_success'] == row['replay_success']
            rows.append(row)
            print(row, flush=True)
        if not rows: raise RuntimeError('no replay artifacts could be verified')
        tr.log_dict({'rows': rows, 'scope': 'headless single-lane action replay, not browser UI'}, 'replay-verification.json')
        tr.log_metrics({'replay/outcome_match_fraction': float(np.mean([r['outcome_match'] for r in rows])),
                        'replay/verified_count': len(rows)})


if __name__ == '__main__': main()
