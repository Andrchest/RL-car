#!/usr/bin/env python3
"""Render precomputed Robotaxi replay snapshots to MP4 using pygame and ffmpeg."""
import argparse
import json
import math
import os
import subprocess
from pathlib import Path

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
import pygame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshots', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    data = json.loads(args.snapshots.read_text())
    spec, snapshots = data['map'], data['snapshots']
    outline = spec['outline']
    xs, ys = [v[0] for v in outline], [v[1] for v in outline]
    width, height, margin = 960, 720, 40
    scale = min((width - 2 * margin) / (max(xs) - min(xs)), (height - 2 * margin) / (max(ys) - min(ys)))
    def point(x, y):
        return (int(margin + (x - min(xs)) * scale), int(height - margin - (y - min(ys)) * scale))
    pygame.init()
    surface = pygame.Surface((width, height))
    font = pygame.font.Font(None, 26)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}', '-framerate', '20', '-i', '-', '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(args.output)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for snap in snapshots:
            surface.fill((245, 247, 250))
            pygame.draw.polygon(surface, (50, 60, 70), [point(*v) for v in outline], 3)
            for obstacle in spec['obstacles']:
                pygame.draw.circle(surface, (83, 93, 105), point(obstacle['x'], obstacle['y']), max(1, int(obstacle['radius'] * scale)))
            goal = spec['goal']
            pygame.draw.circle(surface, (35, 170, 85), point(goal['x'], goal['y']), max(1, int(goal['radius'] * scale)), 3)
            car = snap['vehicle']
            x, y, theta = car['x'], car['y'], car['heading']
            points = [point(x + a * math.cos(theta) - b * math.sin(theta), y + a * math.sin(theta) + b * math.cos(theta)) for a, b in [(1, .45), (1, -.45), (-1, -.45), (-1, .45)]]
            pygame.draw.polygon(surface, (25, 100, 205), points)
            pygame.draw.line(surface, (255, 255, 255), point(x, y), point(x + .8 * math.cos(theta), y + .8 * math.sin(theta)), 3)
            label = f"time {snap['sim_time']:.2f}s  contacts {snap['collision_count']}  goal {snap['goal_reached']}"
            surface.blit(font.render(label, True, (0, 0, 0)), (15, 10))
            proc.stdin.write(pygame.image.tobytes(surface, 'RGB'))
    finally:
        proc.stdin.close()
        code = proc.wait()
        pygame.quit()
    if code:
        raise RuntimeError(f'ffmpeg exited {code}')
    print(f'{args.output}: {len(snapshots)} frames, final goal={snapshots[-1]["goal_reached"]}')


if __name__ == '__main__':
    main()
