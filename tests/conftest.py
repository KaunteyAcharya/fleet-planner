"""Put the repository root on sys.path so a bare `pytest` works as well as `python -m pytest`."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
