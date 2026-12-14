"""Import paths for the tests: this package, and the sibling lanes and Halo when they are not installed.

Halo is found on ``sys.path`` (the Halo image installs it) or at ``$HALO_ROOT`` (a source checkout). Tests that
need Halo, the real worlds or the real bridge skip when it is missing, so the pure tests run anywhere.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
WORK = PACKAGE_ROOT.parent

for path in (PACKAGE_ROOT, WORK / "worlds", WORK / "bridge", os.environ.get("HALO_ROOT")):
    if path and Path(path).is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))


def has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


HAS_HALO = has_module("halo") and has_module("ray")
needs_halo = pytest.mark.skipif(not HAS_HALO, reason="Halo is not importable (set HALO_ROOT to a checkout)")
