#!/usr/bin/env python3
"""Measure local simulator WebSocket round-trip time for manual steps."""
import asyncio
import json
import time
import requests
import websockets

BASE = 'http://100.64.62.13:8015'


async def main():
    session = requests.post(BASE + '/api/sessions', json={'level': 0, 'seed': 0}, timeout=30).json()['session_id']
    try:
        async with websockets.connect('ws://100.64.62.13:8015/ws/' + session) as ws:
            await ws.recv()
            for count in (1, 3, 6):
                times = []
                for _ in range(10):
                    start = time.monotonic()
                    await ws.send(json.dumps({'type': 'step', 'throttle': 0.5, 'steering': 0, 'count': count}))
                    result = json.loads(await ws.recv())
                    assert result['type'] == 'state', result
                    times.append((time.monotonic() - start) * 1000)
                print('count', count, 'mean_ms', round(sum(times) / len(times), 1), 'max_ms', round(max(times), 1), flush=True)
    finally:
        requests.delete(BASE + '/api/sessions/' + session, timeout=5)


asyncio.run(main())
