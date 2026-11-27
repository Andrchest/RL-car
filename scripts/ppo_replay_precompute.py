#!/usr/bin/env python3
"""Precompute browser snapshots from a recorded action replay (no policy inference)."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from env.maps.serialization import from_dict
from web.sessions import SimSession


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    demo = json.loads(args.source.read_text())
    session = SimSession.create(from_dict(demo['map']), reward_mode=demo['meta']['reward_mode'])
    snapshots = [session.snapshot()]
    frames = demo['frames']
    i = 0
    while i < len(frames):
        frame = frames[i]
        count = 1
        while i + count < len(frames) and count < 3:
            next_frame = frames[i + count]
            if (next_frame['throttle'], next_frame['steering']) != (frame['throttle'], frame['steering']):
                break
            count += 1
        result = session.step(frame['throttle'], frame['steering'], count)
        snapshots.append(result)
        i += result['steps_executed']
        if result['done']:
            break
    args.output.write_text(json.dumps({'map': session.map_payload(), 'meta': demo['meta'],
                                       'snapshots': snapshots}, separators=(',', ':')))
    print(f'steps={i} snapshots={len(snapshots)} done={snapshots[-1]["done"]}', flush=True)


if __name__ == '__main__':
    main()
