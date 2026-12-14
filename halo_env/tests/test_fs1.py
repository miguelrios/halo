"""FS-1 (lead R16 READ, 12-02): the uncalled-function check (halo_env.uncalled, which --diag_uncalled runs) flags a
script whose top-level named function is never called while the rest of its top level has no effect. The cases below
are written by hand; the expected flags follow the rule's words. results/fs1 measures the same check on the composed
screen, and its recorded result is reproduced from the harness's code."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

from halo_env import codemode_mode, uncalled, wraprate

WORK = Path(__file__).resolve().parents[2]
FS1 = WORK / "results" / "fs1" / "fs1.py"



@pytest.fixture(scope="module")
def node():
    try:
        return codemode_mode.resolve_node()
    except codemode_mode.CodemodeUnavailable as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="module")
def fs1(node):
    if not FS1.exists():
        pytest.skip("results/fs1 is not in this tree")
    sys.path.insert(0, str(WORK / "halo_env" / "cards" / "eval-q3b"))
    spec = importlib.util.spec_from_file_location("fs1", FS1)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = {
    # declared, never called, nothing else at the top level: the R16 class
    "body_never_called": ("async function body() {\n  const r = await tools.lookup({ id: input.id });\n  return { decision: r.state };\n}\n", True),
    # two uncalled functions, one idle helper: still flagged
    "two_uncalled": ("function fmt(x) { return String(x); }\nasync function main() { await tools.a({}); }\n", True),
    # called: not flagged
    "called": ("async function body() { return await tools.a({}); }\nreturn await body();\n", False),
    # called through a callback: not flagged
    "called_via_map": ("async function one(x) { return tools.a(x); }\nconst out = await Promise.all(input.items.map(one));\nreturn { out };\n", False),
    # an uncalled helper, but the top level calls a tool itself: not flagged
    "top_level_tool_call": ("function unused() { return 1; }\nconst r = await tools.a({});\n", False),
    # an uncalled helper, but the top level returns a value: not flagged
    "top_level_return": ("function unused() { return 1; }\nreturn { decision: \"none\" };\n", False),
    # no functions at all: not flagged
    "plain": ("const r = await tools.a({});\nreturn { r };\n", False),
    # does not parse: not flagged (the check needs a parse)
    "unparsable": ("async function () { await tools.a({}); }\n", False),
}


def test_the_rule_flags_exactly_the_uncalled_function_with_no_top_level_effect(node):
    names = list(CASES)
    sources = [CASES[n][0] for n in names]
    classes = wraprate.classify(sources)
    answers = uncalled.inspect(sources)
    assert [{k: a[k] for k in ("class", "detail")} for a in answers] == classes  # wraprate's class, unchanged
    got = {n: uncalled.flag(c, a) for n, c, a in zip(names, classes, answers)}
    assert got == {n: CASES[n][1] for n in names}
    assert {n: uncalled.check(CASES[n][0]) is not None for n in names} == got
    assert sorted(uncalled.uncalled_names(classes[names.index("two_uncalled")])) == ["fmt", "main"]


def test_the_check_parses_with_wraprates_options():
    host = wraprate.CLASSIFIER.read_text()
    line = next(x for x in host.splitlines() if x.startswith("const OPTIONS = "))
    assert line.replace("const OPTIONS", "export const OPTIONS") in uncalled.CHECKER.read_text()


def test_the_harness_check_reproduces_the_recorded_fs1_result(fs1):
    """fs1.json was written (55d05b0) by results/fs1's own copy of the check; the harness's code gives the same file."""
    recorded = json.loads((FS1.parent / "fs1.json").read_text())
    if not (WORK / (recorded["stem"] + ".trajectories.jsonl")).exists():
        pytest.skip("the composed screen's trajectories are not in this tree")
    here = os.getcwd()
    os.chdir(WORK)  # the stem is relative to the work root
    try:
        result = fs1.run(recorded["stem"])
    finally:
        os.chdir(here)
    assert json.loads(json.dumps(result, sort_keys=True)) == recorded
    s = result["summary"]["final"]
    assert s["all"]["flagged"] == 94 and s["passing_ge1_unseen"] == {"episodes": 771, "flagged": 0}
    assert result["summary"]["main_final_flagged"]["n"] == 31
