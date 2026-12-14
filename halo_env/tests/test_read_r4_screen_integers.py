"""Guard 12's integers on the committed runs (lead 12-02, pinned in the rung-4 draft): read_r4's own screen functions on
P's killscreen compile run (results/bakeoff/Qwen-Qwen3.8-27B/rung3-ks-compile-P, 2541078) and the rung-3 pilot's
(rung3-ks-compile-pilot, 721d26d).

compile_wraps counts FINAL-script wraps: P has 23 wrapped episodes (named_uncalled 8, anonymous_unparsable 7,
async_closure_rejected 8), so a child that removes 12 of them passes and 11 kills. compile_validity: P is 96/120 valid
on the first reply, so a child at 84 passes and 83 kills. The pilot removes 14 of the 23 and wraps 18 others.
Skipped when results/ is not checked out."""

import json
from collections import Counter

import pytest

from halo_env import killscreen
from halo_env import read_r4 as rr

RUNS = killscreen.WORK / "results" / "bakeoff" / "Qwen-Qwen3.8-27B"
P_RUN, PILOT_RUN = RUNS / "rung3-ks-compile-P" / "ks-compile.json", RUNS / "rung3-ks-compile-pilot" / "ks-compile.json"


def _episodes(path):
    if not path.is_file():
        pytest.skip(f"no {path.parent.name} compile run in this tree (results/ is not checked out)")
    return rr.compile_episodes(path, json.loads(path.read_text())["meta"]["serving"]["weights"])


@pytest.fixture(scope="module")
def runs():
    return _episodes(P_RUN), _episodes(PILOT_RUN)


def _child(p, removed, valid):
    """P's own episodes, with the first ``removed`` of P's wrapped ones made ``none`` and the child's first-reply valid
    count brought down to ``valid``."""
    child = {i: dict(e) for i, e in p.items()}
    for i in sorted(i for i in p if p[i]["final"] in rr.WRAP_CLASSES)[:removed]:
        child[i]["final"] = rr.FIXED
    for i in sorted(i for i in p if p[i]["valid"])[: sum(e["valid"] for e in p.values()) - valid]:
        child[i]["valid"] = 0
    return child


def test_ps_wrapped_episodes_are_its_23_final_script_wraps(runs):
    p, _ = runs
    final, first = Counter(e["final"] for e in p.values()), Counter(e["first"] for e in p.values())
    assert len(p) == rr.SCREEN_EPISODES == 120
    assert {c: final[c] for c in rr.WRAP_CLASSES} == {"named_uncalled": 8, "anonymous_unparsable": 7, "async_closure_rejected": 8}
    assert sum(first[c] for c in rr.WRAP_CLASSES) == 31  # the first-reply count is not the screen's denominator
    assert sum(e["valid"] for e in p.values()) == 96


@pytest.mark.parametrize("removed, passes", [(12, True), (11, False)])
def test_removing_12_of_ps_23_wraps_passes_and_11_kills(runs, removed, passes):
    p, _ = runs
    record = rr.screen_decide(p, _child(p, removed, 96))
    assert record["conjuncts"]["compile_wraps"]["pass"] is passes
    assert record["conjuncts"]["compile_wraps"]["why"].startswith(f"removed {removed} of P's 23 wrapped episodes")
    assert record["verdict"] == ("PASS" if passes else "KILL")


@pytest.mark.parametrize("valid, passes", [(84, True), (83, False)])
def test_a_child_valid_on_84_first_replies_passes_and_83_kills(runs, valid, passes):
    p, _ = runs
    record = rr.screen_decide(p, _child(p, 23, valid))
    assert record["conjuncts"]["compile_validity"]["pass"] is passes
    assert record["verdict"] == ("PASS" if passes else "KILL")


def test_the_pilot_removes_14_of_23_wraps_with_18_new_and_kills_on_validity(runs):
    p, pilot = runs
    record = rr.screen_decide(p, pilot)
    assert record["conjuncts"]["compile_wraps"]["pass"] is True
    assert record["conjuncts"]["compile_wraps"]["why"].startswith("removed 14 of P's 23 wrapped episodes")
    assert "new wraps 18 (report only)" in record["conjuncts"]["compile_wraps"]["why"]
    assert record["report"]["new_wraps"] == {"wrapped": 18, "of_p_unwrapped": 97}
    assert record["verdict"] == "KILL" and record["failed"] == ["compile_validity"]
    assert sum(e["valid"] for e in pilot.values()) == 71
    assert (record["flag"]["C"], record["flag"]["P"], record["flag"]["flagged"]) == (27, 23, True)
