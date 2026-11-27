#!/usr/bin/env python3
"""Load a PPO replay in the existing simulator and verify browser playback."""
import json
import os
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.support.ui import WebDriverWait


def main():
    replay = Path(os.environ.get('PPO_REPLAY', '/tmp/ppo-smoke-browser-replay.json')).resolve()
    if not replay.is_file(): raise FileNotFoundError(replay)
    count = len(json.loads(replay.read_text(encoding='utf-8'))['frames'])
    options = Options()
    options.binary_location = os.environ.get('FIREFOX_BINARY', '/snap/firefox/current/usr/lib/firefox/firefox')
    options.add_argument('-headless')
    options.add_argument('--width=1500')
    options.add_argument('--height=950')
    driver = webdriver.Firefox(options=options)
    try:
        driver.get(os.environ.get('SIM_URL', 'http://127.0.0.1:8012/'))
        wait = WebDriverWait(driver, 45)
        wait.until(lambda d: d.execute_script("return document.getElementById('conn').textContent") == 'connected')
        driver.find_element(By.ID, 'file-replay').send_keys(str(replay))
        wait.until(lambda d: f'replay 0 / {count}' in d.execute_script("return document.getElementById('replay-info').textContent"))
        driver.find_element(By.ID, 'btn-start').click()
        wait.until(lambda d: f'replay {count} / {count}' in d.execute_script("return document.getElementById('replay-info').textContent"))
        wait.until(lambda d: d.execute_script('return window.__latest && window.__latest.time === arguments[0];', count))
        errors = driver.execute_script('return window.__errors')
        if errors: raise AssertionError(errors)
        print(f'PASS: registry replay loaded and advanced {count} frames in browser')
    finally:
        driver.quit()


if __name__ == '__main__': main()
