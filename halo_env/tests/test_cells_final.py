"""``evalspec.py cells --final`` (lead, 12-02): the final number's cells from the eval files alone, with no spec.json
lookup, refusing any eval not marked ``final_number_set``. The evals here are scripted: a react agent that answers
prose at once, on the real worlds, two items of the final-number set (eval --seed 900); nothing of them is stored."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from test_evalspec import _card

ARGV = ["--base_url", "http://offline.invalid/v1", "--mode", "react", "--react_instances", "unseen", "--engine", "lite",
        "--splits", "dev", "--n", "1", "--max_workers", "8"]  # fmt: skip


class _Prose:
    def create(self, **body):
        return {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Done."}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2}}  # fmt: skip


def _eval(out, *, weights, sampling_seed, seed="900", final=True, n=None, edit=None):
    """Run a scripted final-set eval and write it; returns its stem. ``edit(report)`` changes it before writing."""
    from halo_env import eval as halo_eval, lite_eval

    argv = [*ARGV, "--model", "m", "--seed", seed, "--sampling_seed", str(sampling_seed), "--out", str(out)]
    if n is not None:
        argv[argv.index("--n") + 1] = str(n)
    report = lite_eval.run(halo_eval.parse_args(argv + (["--final_number_set"] if final else [])), client=_Prose())
    report["meta"]["serving"] = {"weights": weights}
    if edit:
        edit(report)
    paths = lite_eval.write_outputs(report, str(out), f"{weights.replace('/', '-')}_ss{sampling_seed}")
    return str(paths["json"])[: -len(".json")]


def _plant_pass(report):
    """The candidate passes every unseen instance of its first item (as a solved react item records it)."""
    ep = report["episodes"][0]
    t = next(t for t in report["_trajectories"] if t.get("id") == ep["id"])
    ep["solved"], ep["compile"] = True, {**(ep.get("compile") or {}), "pass_rate": 1.0}
    for run in t["record"]["runs"]:
        run["passed"] = True


@pytest.fixture
def no_spec(monkeypatch, tmp_path):
    """The card with spec.json pointed at a missing path: --final must not read it."""
    card = _card()
    monkeypatch.setattr(card, "SPEC", tmp_path / "no-spec.json")
    return card


def test_final_cells_come_from_the_files_alone_per_weights_and_seed(tmp_path, capsys, no_spec):
    from halo_env import backends

    card = no_spec
    base = [_eval(tmp_path, weights="org/base@1", sampling_seed=s) for s in (0, 1, 2)]
    cand = [_eval(tmp_path, weights="org/final@2", sampling_seed=s, edit=_plant_pass) for s in (0, 1, 2)]
    assert card.main(["cells", "--final", *base, *cand]) == 0
    out = capsys.readouterr().out
    assert "final number, react executor (reported only), splits dev, eval seed 900: 4 items" in out
    assert "no spec lookup" in out and "NOT COMPARABLE" not in out and "INCOMPLETE" not in out
    meta, _argv, eps, traj = card.load(cand[0])
    with backends.final_number_set():
        want = card.cells(eps, traj, backends.load_worlds("halo_worlds"))
    key = next(k for k in want if want[k]["solved"])  # the planted item's cell
    w = want[key]
    line = next(ln for ln in out.splitlines() if ln.strip().startswith(key + " ") and "org/final@2" in ln)
    assert (f"org/final@2 (ss0, ss1, ss2): unseen {w['unseen']}/{w['unseen_n']} {w['unseen']}/{w['unseen_n']} "
            f"{w['unseen']}/{w['unseen_n']}  solved {w['solved']}/{w['items']}") in line
    assert f"over 3 seeds unseen {3 * w['unseen']}/{3 * w['unseen_n']}, solved {3 * w['solved']}/{3 * w['items']}" in line
    base_line = next(ln for ln in out.splitlines() if ln.strip().startswith(key + " ") and "org/base@1" in ln)
    assert f"unseen 0/{w['unseen_n']} 0/{w['unseen_n']} 0/{w['unseen_n']}" in base_line
    assert "react: solved = every unseen instance passed" in out
    assert not (tmp_path / "no-spec.json").exists()


def test_final_cells_refuse_an_eval_outside_the_final_set(tmp_path, capsys, no_spec):
    """Fail-first: an ordinary eval, a stripped flag and a flag on climb seeds are refused before anything is read."""
    card = no_spec
    good = _eval(tmp_path / "g", weights="org/base@1", sampling_seed=0)
    climb = _eval(tmp_path / "c", weights="org/base@1", sampling_seed=1, seed="400", final=False)
    assert card.main(["cells", "--final", good, climb]) == 2
    assert "REFUSED: not a final-number-set eval" in capsys.readouterr().out

    def mark(report):
        report["meta"]["final_number_set"] = True

    lying = _eval(tmp_path / "l", weights="org/base@1", sampling_seed=2, seed="400", final=False, edit=mark)
    assert card.main(["cells", "--final", lying]) == 2
    assert "REFUSED: marked final_number_set, but seeds" in capsys.readouterr().out
    meta = json.loads(Path(f"{good}.json").read_text())
    meta["meta"].pop("final_number_set")
    Path(f"{good}.json").write_text(json.dumps(meta))
    assert card.main(["cells", "--final", good]) == 2
    with pytest.raises(SystemExit, match="final-number-set evals alone"):
        card.main(["cells", "--final", "--executors", good])


def test_final_cells_refuse_evals_that_differ_but_still_print_errored_counts(tmp_path, capsys, no_spec):
    card = no_spec
    a = _eval(tmp_path, weights="org/base@1", sampling_seed=0)
    other_items = _eval(tmp_path / "n2", weights="org/final@2", sampling_seed=0, n=2)
    assert card.main(["cells", "--final", a, other_items]) == 1
    out = capsys.readouterr().out
    assert "NOT COMPARABLE" in out and "items differ" in out

    def turns(report):
        report["meta"]["max_turns"] = 3

    other_meta = _eval(tmp_path / "t", weights="org/final@2", sampling_seed=0, edit=turns)
    assert card.main(["cells", "--final", a, other_meta]) == 1
    out = capsys.readouterr().out
    assert "NOT COMPARABLE" in out and "meta differs from" in out and ": max_turns" in out
    twice = _eval(tmp_path / "d", weights="org/base@1", sampling_seed=0)
    assert card.main(["cells", "--final", a, twice]) == 1
    assert "a second eval of org/base@1 at sampling seed 0" in capsys.readouterr().out

    def errored(report):
        report["episodes"][0]["solved"] = None

    broken = _eval(tmp_path / "e", weights="org/final@2", sampling_seed=0, edit=errored)
    assert card.main(["cells", "--final", a, broken]) == 1
    out = capsys.readouterr().out
    assert "errored 1, invalid 0" in out and "INCOMPLETE" in out and "org/final@2 (ss0): unseen" in out


def test_plain_cells_reads_no_final_eval(tmp_path, capsys):
    card = _card()
    stem = _eval(tmp_path, weights="org/base@1", sampling_seed=0)
    assert card.main(["cells", stem]) == 2
    out = capsys.readouterr().out
    assert "NOT COMPARABLE: matches no spec eval" in out and "unseen pass" not in out
