"""Pytest bootstrap: makes ``src/`` importable the same way the original repo does.

The original project imports modules as ``from env.base import BaseEnv`` and
``from utils.utils import rotate_2d`` (i.e. ``src`` is on ``sys.path``).  Tests
reproduce that layout here instead of turning ``src`` into a package, so the
original code keeps working untouched.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
