#!/usr/bin/env python3
"""Isolated, short real-trainer capacity trials; disposable checkpoints only.

Each subprocess uses fullmaps trainer with all five maps, rollout, PPO, logging,
and checkpoints. Validation is not triggered during the short measurement.
The 10-second measurement starts after a warmup update and completes whole
updates. No trained policy is retained for use. A clean GPU is required.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PYTHON = str(ROOT.parent / '.venv/bin/python')
URI = 'http://127.0.0.1:5000'


def gpu_state():
    cmd = ['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory', '--format=csv,noheader,nounits']
    apps = subprocess.check_output(cmd, text=True).strip()
    mem = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,memory.free',
                                   '--format=csv,noheader,nounits'], text=True).strip()
    return apps, mem


def run(width, envs):
    apps, baseline = gpu_state()
    if apps:
        raise RuntimeError(f'GPU not free; refusing to disturb other processes: {apps}')
    print(f'BEFORE width={width} envs={envs} gpu_used_free_MiB={baseline}', flush=True)
    directory = tempfile.mkdtemp(prefix=f'ppo-sweep-{width}-{envs}-')
    command = [PYTHON, str(ROOT / 'scripts/ppo_train.py'), '--kind', 'profile', '--fullmaps',
               '--benchmark-seconds', '10', '--phase-budgets', '30000000', '30000000',
               '30000000', '30000000', '30000000', '--num-envs', str(envs),
               '--rollout-length', '256', '--minibatch-size', str(min(1024, envs * 256)),
               '--train-maps-per-level', '32', '--validation-maps-per-level', '50',
               '--eval-every-steps', '2000000000', '--eval-batch-size', '10', '--seed', '42',
               '--async-mlflow',
               '--hidden-width', str(width), '--behavior-eval', '--checkpoint-dir', directory]
    env = dict(os.environ, JAX_DEFAULT_MATMUL_PRECISION='highest',
               XLA_PYTHON_CLIENT_PREALLOCATE='false', XLA_PYTHON_CLIENT_MEM_FRACTION='.8')
    output = []
    try:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            output.append(line)
            print(line, end='', flush=True)
        rc = process.wait()
        text = ''.join(output)
        match = re.search(r'run_id:\s*([0-9a-f]+)', text)
        if rc:
            if re.search(r'out of memory|resource_exhausted|CUDA_ERROR_OUT_OF_MEMORY|failed to allocate', text, re.I):
                return {'width': width, 'envs': envs, 'status': 'OOM', 'baseline_mib': baseline}
            raise RuntimeError(f'profile subprocess failed (exit {rc})')
        if not match:
            raise RuntimeError('missing MLflow run id')
        run_id = match.group(1)
        url = URI + '/api/2.0/mlflow/runs/get?run_id=' + run_id
        with urllib.request.urlopen(url, timeout=30) as response:
            record = json.load(response)['run']
        values = {m['key']: m['value'] for m in record['data']['metrics']}
        return {'width': width, 'envs': envs, 'status': 'OK', 'run_id': run_id,
                'baseline_mib': baseline, 'seconds': values['perf/benchmark_seconds'],
                'updates': values['perf/benchmark_updates'],
                'steps_per_second': values['perf/benchmark_physics_steps_per_second'],
                'active_steps_per_second': values['perf/benchmark_active_steps_per_second'],
                'flush_seconds': values['perf/benchmark_flush_seconds'],
                'last_compute_seconds': values['perf/rollout_seconds'] + values['perf/optimization_seconds'],
                'gpu_process_peak_gib_sampled': values.get('summary/gpu_process_vram_used_gb_sampled_peak'),
                'gpu_device_peak_gib_sampled': values.get('summary/gpu_device_vram_used_gb_sampled_peak')}
    finally:
        shutil.rmtree(directory, ignore_errors=True)
        apps, memory = gpu_state()
        print(f'AFTER width={width} envs={envs} gpu_used_free_MiB={memory} processes={apps or "none"}', flush=True)


def main():
    print('Async recheck stop rule: stop at OOM, measured rollout+optimization >10 seconds, '
          'or two successive configurations below 85% of best prior throughput. Validation excluded.', flush=True)
    results = []
    for width in (128, 192):
        envs, best, slow = 64, 0., 0
        while True:
            result = run(width, envs)
            results.append(result)
            print('RESULT ' + json.dumps(result), flush=True)
            if result['status'] == 'OOM':
                break
            speed = result['steps_per_second']
            slow = slow + 1 if best and speed < .85 * best else 0
            best = max(best, speed)
            if slow >= 2 or result['last_compute_seconds'] > 10:
                print('STOP width=', width, 'slow=', slow, 'compute_seconds=', result['last_compute_seconds'], flush=True)
                break
            envs *= 2
    print('FINAL_RESULTS ' + json.dumps(results), flush=True)


if __name__ == '__main__':
    main()
