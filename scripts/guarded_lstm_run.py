#!/usr/bin/env python3
"""Launch one LSTM experiment and stop it if resource safety limits are crossed."""
import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def gpu_state():
    result = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total,temperature.gpu',
                             '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10, check=True)
    rows = result.stdout.strip().splitlines()
    if len(rows) != 1:
        raise RuntimeError('guard expects exactly one GPU')
    return tuple(int(x.strip()) for x in rows[0].split(','))


def available_ram_mib():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) // 1024
    raise RuntimeError('MemAvailable missing')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--max-gpu-mib', type=int, default=7000)
    p.add_argument('--min-free-gpu-mib', type=int, default=6000)
    p.add_argument('--min-ram-mib', type=int, default=4096)
    p.add_argument('--max-temp', type=int, default=83)
    p.add_argument('--interval', type=float, default=5)
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command and a.command[0] == '--' else a.command
    if not command or min(a.max_gpu_mib, a.min_free_gpu_mib, a.min_ram_mib, a.max_temp, a.interval) <= 0:
        p.error('positive limits and command required')
    used, total, temp = gpu_state()
    ram = available_ram_mib()
    if total - used < a.min_free_gpu_mib or used >= a.max_gpu_mib or temp >= a.max_temp or ram < a.min_ram_mib:
        raise RuntimeError(f'unsafe preflight: GPU {used}/{total} MiB {temp}C RAM available {ram} MiB')
    print(f'GUARD preflight GPU {used}/{total} MiB {temp}C RAM available {ram} MiB', flush=True)
    child = subprocess.Popen(command, start_new_session=True)
    try:
        while child.poll() is None:
            time.sleep(a.interval)
            try:
                used, total, temp = gpu_state()
                ram = available_ram_mib()
                unsafe = used >= a.max_gpu_mib or temp >= a.max_temp or ram < a.min_ram_mib
                reason = f'GPU {used}/{total} MiB {temp}C RAM available {ram} MiB'
            except Exception as exc:
                unsafe, reason = True, f'monitor failure: {exc}'
            if unsafe:
                print(f'GUARD stopping: {reason}', flush=True)
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                return 2
        return child.returncode
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)


if __name__ == '__main__':
    sys.exit(main())
