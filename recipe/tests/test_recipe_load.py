"""recipe_load: a recipe module imported after a worlds test in one process takes recipe's judge_rows, and leaves
sys.modules["judge_rows"] as it found it (lead 12-03; the 72 SERVE_KWARGS errors of a mixed worlds/tests +
recipe/tests run)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest import mock

RECIPE = Path(__file__).resolve().parents[1]
WORK = RECIPE.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import recipe_load  # noqa: E402

TOOLS_JUDGE_ROWS = WORK / "worlds" / "tools" / "judge_rows.py"


def tools_judge_rows():
    """worlds/tools/judge_rows.py, the module a worlds test's plain ``import judge_rows`` leaves in sys.modules."""
    spec = importlib.util.spec_from_file_location("judge_rows", TOOLS_JUDGE_ROWS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_stage_takes_recipes_judge_rows_over_the_worlds_one_and_puts_it_back():
    other = tools_judge_rows()
    assert not hasattr(other, "SERVE_KWARGS")  # what made run_stage's import fail
    with mock.patch.dict(sys.modules, {"judge_rows": other}):
        rs = recipe_load.load("run_stage_t", RECIPE / "run_stage.py")
        assert sys.modules["judge_rows"] is other
    assert Path(rs.judge_rows.__file__) == RECIPE / "judge_rows.py"
    assert rs.SERVE_KWARGS == rs.judge_rows.SERVE_KWARGS == {"enable_thinking": False}


def test_with_no_judge_rows_before_none_is_left_after():
    """Run before the worlds tests, recipe's must not stay behind for their plain import to take."""
    with mock.patch.dict(sys.modules):
        sys.modules.pop("judge_rows", None)
        recipe_load.load("run_stage_t", RECIPE / "run_stage.py")
        assert "judge_rows" not in sys.modules


def test_the_key_is_put_back_when_the_import_raises():
    other = tools_judge_rows()
    with mock.patch.dict(sys.modules, {"judge_rows": other}):
        try:
            with recipe_load.recipe_judge_rows() as jr:
                assert sys.modules["judge_rows"] is jr is not other
                raise RuntimeError("import failed")
        except RuntimeError:
            pass
        assert sys.modules["judge_rows"] is other


def test_r4dose_and_its_token_mix_take_recipes_judge_rows_over_the_worlds_one():
    """r4dose imports judge_rows and token_mix (which imports judge_rows again) plainly. Only the judge_rows key is
    swapped by hand here: patch.dict would drop the halo_env modules r4dose imports."""
    other, before = tools_judge_rows(), sys.modules.get("judge_rows")
    sys.modules["judge_rows"] = other
    try:
        dose = recipe_load.load("r4dose_t", RECIPE / "r4dose.py")
        assert sys.modules["judge_rows"] is other
    finally:
        if before is None:
            sys.modules.pop("judge_rows", None)
        else:
            sys.modules["judge_rows"] = before
    assert Path(dose.jr.__file__) == Path(dose.tm.jr.__file__) == RECIPE / "judge_rows.py"
