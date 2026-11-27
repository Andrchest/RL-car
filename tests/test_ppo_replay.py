import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ppo_replay import record


class ConstantModel:
    def predict(self, x):
        assert x.shape == (1, 43)
        return np.array([[.25, -.1]], dtype=np.float32)


def test_record_browser_action_format():
    demo = record(ConstantModel(), level=0, seed=100000, max_steps=4)
    assert demo['format'] == 'robotaxi-demo' and demo['version'] == 1
    assert len(demo['frames']) == 4
    assert all(abs(f['throttle'] - .25) < 1e-6 for f in demo['frames'])
    assert 'map' in demo


def test_reject_invalid_action():
    class Bad:
        def predict(self, x): return [[float('nan'), 0]]
    with pytest.raises(ValueError, match='finite action'):
        record(Bad(), level=0, seed=100000, max_steps=1)
