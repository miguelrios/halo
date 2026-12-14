"""cards/eval-q3b/failure_classes.py: each flipped unseen run is classed by what the failing side did, infra first."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

CARD = Path(__file__).resolve().parents[1] / "cards" / "eval-q3b" / "failure_classes.py"
NUDGE = "<length nudge>"


def _tool():
    spec = importlib.util.spec_from_file_location("failure_classes", CARD)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Worlds:
    def get(self, fid):
        return SimpleNamespace(questions=["q"] if fid.startswith("judged") else None)


def _side(items):
    """``items``: ``{id: (passes per seed, episode overrides, extra user message or None, run status)}``."""
    eps, traj = {}, {}
    for rid, (passes, over, extra, status) in items.items():
        fid = rid.split("/")[0]
        seeds = [10, 11, 12, 13]
        eps[rid] = {"id": rid, "split": "train", "slice": None, "error": None, "policy": {"calls": 1, "completion_tokens": 100,
                    "wall_s": 1.0}, "compile": {"stage": "ran"}, **over}  # fmt: skip
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "code"}]
        if extra:
            msgs += [{"role": "user", "content": extra}, {"role": "assistant", "content": "code"}]
        runs = [] if eps[rid]["compile"]["stage"] != "ran" else [
            {"seed": s, "role": "unseen", "status": status, "passed": p} for s, p in zip(seeds, passes)]
        traj[rid] = {"messages": msgs, "record": {"family_id": fid, "unseen_seeds": seeds, "runs": runs}}
    return eps, traj


def test_flips_are_classed_by_the_failing_side_infra_first():
    tool = _tool()
    good = ([True] * 4, {}, None, "complete")
    a = _side({"plumb/1": good, "plumb/2": good, "plumb/3": good, "plumb/4": good, "plumb/5": good,
               "plumb/6": ([False] * 4, {}, None, "complete"), "judged/1": good})
    b = _side({"plumb/1": ([False] * 4, {"error": "HTTP 500"}, None, "complete"),
               "plumb/2": ([False] * 4, {}, NUDGE, "complete"),
               "plumb/3": ([False] * 4, {"compile": {"stage": "invalid"}}, None, "complete"),
               "plumb/4": ([True, True, False, False], {}, None, "failed"),
               "plumb/5": ([False] * 4, {}, None, "complete"),
               "plumb/6": good, "judged/1": ([False] * 4, {}, None, "complete")})
    out = tool.breakdown(("A", *a), ("B", *b), Worlds(), "train|plumbing", NUDGE)
    lost = out["flips"]["lost"]
    assert out["items"] == 6 and lost["runs"] == 18 and lost["whole_items"] == 4
    assert {c: v["runs"] for c, v in lost["by_class"].items()} == {
        "episode_error": 4, "truncated": 4, "no_script_ran (stage invalid)": 4, "wrong_answer": 4, "run_status failed": 2}
    assert out["flips"]["gained"]["by_class"] == {"wrong_answer": {"runs": 4, "items": [{"item": "plumb/6", "runs": 4}]}}
    assert out["infra_failures"]["B"] == {"episode_error": 1, "truncated": 1, "empty_reply": 0}
    assert out["per_eval"]["A"]["runs_passed"] == 20 and out["per_eval"]["B"]["runs"] == 24  # never-run seeds count
