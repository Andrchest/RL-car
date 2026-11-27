#!/usr/bin/env python3
"""Render replay snapshots using the simulator's actual Canvas renderer and Firefox."""
import argparse
import base64
import json
import os
import subprocess
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.firefox.options import Options

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshots', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--sensors', action='store_true', help='show LiDAR and direction to goal')
    p.add_argument('--preview', type=Path, help='save a middle-frame PNG')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    bundle = json.loads(args.snapshots.read_text())
    options = Options()
    options.binary_location = os.environ.get('FIREFOX_BINARY', '/snap/firefox/current/usr/lib/firefox/firefox')
    options.add_argument('-headless')
    driver = webdriver.Firefox(options=options)
    proc = None
    try:
        driver.get('data:text/html,<html><body style="margin:0"><canvas id="view" width="1280" height="720"></canvas></body></html>')
        renderer_source = (ROOT / 'src/web/static/renderer.js').read_text()
        # The replay uses the legacy reward mode, not the policy's training
        # phase; its counter records contact-positive steps, not collisions.
        renderer_source = renderer_source.replace('text(state.reward_mode.toUpperCase(), 12, 20, "#4cc2ff", 12);', 'text("REPLAY", 12, 20, "#4cc2ff", 12);')
        renderer_source = renderer_source.replace('text("return " + state.episode_return.toFixed(2), 12, 74, "#7ee787", 11);', '')
        renderer_source = renderer_source.replace('text("collisions " + collisions, 12, 92,', 'text("contact steps " + collisions, 12, 92,')
        driver.execute_script(renderer_source)
        driver.execute_script('''window.bundle=arguments[0]; window.renderer=window.RobotaxiRenderer.createRenderer(document.getElementById('view'), {}); renderer.fit(bundle.map); renderer.setDisplay({lidar:arguments[1], trail:true, velocity:false, forces:false, grid:true, wheels:true, contacts:true});''', bundle, args.sensors)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'image2pipe', '-framerate', '20', '-vcodec', 'png', '-i', '-', '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(args.output)], stdin=subprocess.PIPE)
        for i in range(len(bundle['snapshots'])):
            png = driver.execute_script('''const s=bundle.snapshots[arguments[0]], c=document.getElementById('view'); renderer.render(s,bundle.map); if(arguments[1]) {const v=renderer.view, k=v.scale*v.zoom, x=c.width/2+(s.vehicle.x-v.cx)*k+v.panX, y=c.height/2-(s.vehicle.y-v.cy)*k+v.panY, dx=bundle.map.goal.x-s.vehicle.x, dy=bundle.map.goal.y-s.vehicle.y, len=Math.hypot(dx,dy); if(len>1e-6) {const ex=x+70*dx/len, ey=y-70*dy/len, a=Math.atan2(ey-y,ex-x), ctx=c.getContext('2d'); ctx.save(); ctx.strokeStyle='#ffe36e';ctx.fillStyle='#ffe36e';ctx.lineWidth=3;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(ex,ey);ctx.stroke();ctx.beginPath();ctx.moveTo(ex,ey);ctx.lineTo(ex-12*Math.cos(a-.5),ey-12*Math.sin(a-.5));ctx.lineTo(ex-12*Math.cos(a+.5),ey-12*Math.sin(a+.5));ctx.closePath();ctx.fill();ctx.restore();}} return c.toDataURL('image/png').split(',')[1];''', i, args.sensors)
            raw = base64.b64decode(png)
            if args.preview and i == len(bundle['snapshots']) // 2:
                args.preview.write_bytes(raw)
            proc.stdin.write(raw)
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError('ffmpeg failed')
        proc = None
    finally:
        if proc is not None:
            proc.kill()
            proc.wait()
        driver.quit()
    print(f'{args.output}: {len(bundle["snapshots"])} frames, sensors={args.sensors}')


if __name__ == '__main__':
    main()
