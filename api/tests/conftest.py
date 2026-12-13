"""Puts the api/ directory on sys.path so tests can import first-level modules (ml, agents, ...)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
