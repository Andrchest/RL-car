import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ppo_baseline_eval import PController
from run_simulation import pcontroller


@pytest.mark.parametrize('x,y,heading,gx,gy', [(0, 0, 0, 10, 5), (1, -2, 2.8, -8, 3), (0, 0, -2, 0, 0)])
def test_baseline_formula_matches_existing_controller(x, y, heading, gx, gy):
    bearing = np.arctan2(gy-y, gx-x) - heading
    obs = np.zeros(43, np.float32)
    obs[32] = np.hypot(gx-x, gy-y) / 50
    obs[33:35] = np.cos(bearing), np.sin(bearing)
    actual = np.asarray(PController(50.0)(obs))
    expected = pcontroller(SimpleNamespace(x=x, y=y, heading=heading), np.array([gx, gy]))
    np.testing.assert_allclose(actual, expected, atol=1e-6)
