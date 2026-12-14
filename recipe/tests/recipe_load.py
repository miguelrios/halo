"""Load a recipe/ module by path with recipe's judge_rows bound as ``sys.modules["judge_rows"]`` while it imports.

worlds/tools holds a judge_rows too. A worlds test run first in one process leaves that one in sys.modules, and a
recipe module's plain ``import judge_rows`` (run_stage, r4dose, token_mix) would then take it (72 errors in a mixed
worlds/tests + recipe/tests run, the SERVE_KWARGS cause). The key is put back as it was after the import, so a worlds
test run later does not take recipe's either. Only that one key is touched: ``mock.patch.dict(sys.modules)`` would
also drop every module imported inside (C's 4eada3e pattern is fine for run_stage, not for r4dose's halo_env imports).
"""

from __future__ import annotations

import contextlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

RECIPE = Path(__file__).resolve().parents[1]
_ABSENT = object()


def _exec(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def recipe_judge_rows():
    """recipe/judge_rows.py as ``sys.modules["judge_rows"]`` inside; the key as it was (or absent) after."""
    before = sys.modules.get("judge_rows", _ABSENT)
    sys.modules["judge_rows"] = _exec("judge_rows", RECIPE / "judge_rows.py")
    try:
        yield sys.modules["judge_rows"]
    finally:
        if before is _ABSENT:
            sys.modules.pop("judge_rows", None)
        else:
            sys.modules["judge_rows"] = before


def load(name: str, path: Path) -> ModuleType:
    """The module at ``path``, executed under :func:`recipe_judge_rows`."""
    with recipe_judge_rows():
        return _exec(name, path)
