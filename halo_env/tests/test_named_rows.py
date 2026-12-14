"""The final table's named rows, on SYNTHETIC fixtures only: two stand-in families, a five-item stand-in
held-out eval, no model, no server, and never a real world sampled at any block (the reserved block 900 included).

Every row is reproduced end to end from its runs' files: published (score, block 0), fresh (score_fresh, block 750)
and reserved (score_final, block 900). The expected numbers are worked by hand from the fixture below.
"""

from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path

import pytest

from halo_env import backends, dataset
from halo_env import eval_command as ec
from halo_env import named_rows as nr

SYS = "the system prompt"
SPLIT = "heldout_family"


class _Sample:
    def __init__(self, seed):
        self.seed = seed

    def expected(self):
        return {"writes": [{"tool": "w"}] if self.seed % 2 == 0 else []}


class _Family:
    """A stand-in family. Its sample() refuses the final-number set outside the guard, as halo_worlds' does."""

    def __init__(self, fid, judged):
        self.id, self.questions = fid, (["q"] if judged else [])

    def sample(self, seed):
        backends.refuse_final(seed)
        return _Sample(seed)


class _Worlds:
    fams = {"J": _Family("J", True), "P": _Family("P", False)}

    def get(self, fid):
        return self.fams[fid]

    def families(self, split):
        return list(self.fams.values()) if split == SPLIT else []


WORLDS = _Worlds()
# The stand-in eval: two items per family and one ambiguity-slice item. J/1 is an ambiguous draw in the main rows.
PLAN = [("J/0", "J", False, None), ("J/1", "J", True, None), ("P/0", "P", False, None), ("P/1", "P", False, None),
        ("S/0", "J", True, "ambiguous")]  # fmt: skip
FIXED = {"n_per_family": 2, "mode": "emit", "format": "js"}
SPEC = {"evals": {n: {"meta_fixed": FIXED, "items": [{"id": i} for i, *_ in PLAN],
                      "system_prompt_sha256": hashlib.sha256(SYS.encode()).hexdigest()} for n in ("heldout_wf", "heldout")}}
# Unseen worlds pass first-k by pass rate (k = pass_rate * 4); the even unseen seeds expect a write.
BASE = {"J/0": 0.5, "J/1": 0.25, "P/0": 1.0, "P/1": 0.5, "S/0": 1.0}
CAND = {0: {"J/0": 1.0, "J/1": 0.75, "P/0": 1.0, "P/1": 0.25, "S/0": 0.0},
        1: {"J/0": 1.0, "J/1": 0.25, "P/0": 1.0, "P/1": 0.25, "S/0": 0.0},
        2: {"J/0": 1.0, "J/1": 0.75, "P/0": 1.0, "P/1": 0.75, "S/0": 0.0}}
# By hand, each world once: base judged 2 + 1, plumbing 4 + 2 = 9 of 16 at every seed. Cand 12, 10, 14. The slice
# (S/0) is in no cell. Deltas +3, +1, +5: mean 3, spread [1, 5].
BASE_HEADLINE, CAND_HEADLINE = 9, (12, 10, 14)


def _ranges(block):
    if block in ec.FINAL_BLOCKS:
        with backends.final_number_set():
            return dataset._eval_block_ranges(block)
    return dataset._eval_block_ranges(block)


def _run(block, sampling_seed, rates, *, final_flag=None):
    prompts, unseen = _ranges(block)
    u0 = unseen.start + (unseen.start % 2)
    eps, traj = {}, {}
    for i, (rid, fid, amb, slice_) in enumerate(PLAN):
        k = round(rates[rid] * 4)
        seeds = [u0 + 4 * i + j for j in range(4)]
        eps[rid] = {"id": rid, "split": SPLIT, "solved": k > 0, "slice": slice_, "compile": {"pass_rate": rates[rid]}}
        traj[rid] = {"id": rid, "split": SPLIT, "messages": [{"content": SYS}, {"content": f"task {i}"}],
                     "record": {"family_id": fid, "prompt_seed": prompts.start + i, "unseen_seeds": seeds, "ambiguous": amb,
                                "runs": [{"seed": s, "passed": j < k} for j, s in enumerate(seeds)]}}  # fmt: skip
    meta = {**FIXED, "seed": block, "model": "m", "sampling_seed": sampling_seed}
    if final_flag is not None:
        meta["final_number_set"] = final_flag
    return {"meta": meta, "eps": eps, "traj": traj}


class _Es:
    """evalspec at its boundary: the runs' files from memory, the real cells and stored_items rules."""

    def __init__(self, runs, real=None):
        real = real or ec._evalspec()
        self.runs, self.real = runs, real
        self.VARIABLE_META, self.SERVING_META = real.VARIABLE_META, real.SERVING_META

    def load(self, stem):
        r = self.runs[Path(stem).name]
        return r["meta"], None, r["eps"], r["traj"]

    def check_eval(self, spec, name, stem, worlds):
        r = self.runs[Path(stem).name]
        return True, f"{name} {Path(stem).name}: ok", (r["meta"], r["eps"], r["traj"])

    @staticmethod
    def serving_check(spec, name, stem, meta):
        return True, "serving matches"

    def stored_items(self, eps, traj, worlds):
        return self.real.stored_items(eps, traj, worlds)

    def cells(self, eps, traj, worlds):
        return self.real.cells(eps, traj, worlds)


@pytest.fixture(autouse=True)
def _stand_in_worlds(monkeypatch):
    monkeypatch.setattr(backends, "load_worlds", lambda name: WORLDS)


def _score(row, weights, rates_by_seed, *, block=None, executor="workflow", final_flag=True):
    name = nr.EVAL_NAMES[executor]
    runs = {ec.run_tag(name, s, block): _run(block or 0, s, rates_by_seed[s],
                                             final_flag=final_flag if row == "reserved" else None) for s in nr.SEEDS}  # fmt: skip
    stems = [Path(t) for t in runs]
    es = _Es(runs)
    if row == "published":
        res = ec.score(SPEC, name, stems, evalspec=es)
    elif row == "fresh":
        res = ec.score_fresh(SPEC, block, stems, evalspec=es, name=name)
    else:
        res = ec.score_final(SPEC, block, stems, evalspec=es, name=name)
    return {"weights": weights, "executor": executor, "sampling_seeds": list(nr.SEEDS), **res}


ROWS = [("published", None), ("fresh", 750), ("reserved", 900)]


@pytest.mark.parametrize("executor", ["workflow", "code"])
@pytest.mark.parametrize(("row", "block"), ROWS)
def test_each_named_row_reproduces_from_its_runs(row, block, executor):
    base = _score(row, "stock", {s: BASE for s in nr.SEEDS}, block=block, executor=executor)
    cand = _score(row, "cw", CAND, block=block, executor=executor)
    assert base["ok"] and cand["ok"], [r["check"] for r in base["runs"] + cand["runs"]]
    ln = nr.line(row, base, cand)
    assert (ln["row"], ln["block"], ln["executor"], ln["worlds"]) == (row, block, executor, 16)
    assert [x["base"]["headline"] for x in ln["seeds"]] == [(BASE_HEADLINE, 16)] * 3
    assert [x["cand"]["headline"] for x in ln["seeds"]] == [(c, 16) for c in CAND_HEADLINE]
    assert (ln["base_mean"], ln["cand_mean"], ln["delta_mean"], ln["delta_spread"]) == (9.0, 12.0, 3.0, [1, 5])
    s0 = ln["seeds"][0]
    # by hand, seed 0. Judged: base J/0 2 + J/1 1, cand 4 + 3. Plumbing: base 4 + 2, cand 4 + 1. Ambiguous (J/1):
    # base 1, cand 3, of 4. Writes (the even unseen worlds of the first k passing): base 1+1+2+1, cand 2+2+2+1 of 8.
    assert (s0["base"]["judged"], s0["cand"]["judged"]) == ((3, 8), (7, 8))
    assert (s0["base"]["plumbing"], s0["cand"]["plumbing"]) == ((6, 8), (5, 8))
    assert (s0["base"]["ambiguous"], s0["cand"]["ambiguous"]) == ((1, 4), (3, 4))
    assert (s0["base"]["unambiguous"], s0["cand"]["unambiguous"]) == ((8, 12), (9, 12))
    assert (s0["base"]["writes"], s0["cand"]["writes"]) == ((5, 8), (7, 8))
    assert s0["delta"]["headline"] == 3
    md = nr.markdown(ln)
    assert "9 / 9 / 9 of 16" in md and "12 / 10 / 14 of 16" in md and "+3.00 [+1, +5]" in md


def test_the_held_out_headline_is_120_judged_plus_180_plumbing_worlds_once():
    """The spec's own held-out cell sizes: the headline counts 300 worlds. The old scorer (fca3573) summed every cell,
    the unambiguous and |writes cells re-counting the same worlds: 986."""
    sizes = ec.load_spec()["evals"]["heldout_wf"]["cell_sizes"]
    cells = {k: {"unseen": v["unseen_n"], "unseen_n": v["unseen_n"]} for k, v in sizes.items()}
    assert ec.headline(cells) == (300, 300)
    assert nr.breakout(cells)["judged"] == (120, 120) and nr.breakout(cells)["plumbing"] == (180, 180)
    assert sum(c["unseen_n"] for c in cells.values()) == 986


def test_a_record_scored_by_the_old_sum_is_refused():
    base = _score("published", "stock", {s: BASE for s in nr.SEEDS})
    cand = _score("published", "cw", CAND)
    old = json.loads(json.dumps(cand))
    for r in old["runs"]:
        r["unseen"], r["unseen_n"] = (sum(c["unseen"] for c in r["cells"].values()), sum(c["unseen_n"] for c in r["cells"].values()))
    with pytest.raises(nr.RowError, match="old scorer"):
        nr.line("published", base, old)


def test_the_reserved_row_is_read_inside_the_guard_and_only_there():
    """Block 900's seeds refuse outside backends.final_number_set(): the fresh reader can't read them; score_final can,
    and only a run whose meta says final_number_set: true, at a block in 900-999."""
    runs = {ec.run_tag("heldout_wf", s, 900): _run(900, s, BASE, final_flag=True) for s in nr.SEEDS}
    stems = [Path(t) for t in runs]
    with pytest.raises(ValueError, match="final-number set"):
        ec.score_fresh(SPEC, 900, stems, evalspec=_Es(runs))
    assert ec.score_final(SPEC, 900, stems, evalspec=_Es(runs))["ok"]
    unflagged = {ec.run_tag("heldout_wf", s, 900): _run(900, s, BASE, final_flag=False) for s in nr.SEEDS}
    res = ec.score_final(SPEC, 900, [Path(t) for t in unflagged], evalspec=_Es(unflagged))
    assert not res["ok"] and all("final_number_set: true" in r["check"] for r in res["runs"])
    fresh = {ec.run_tag("heldout_wf", s, 750): _run(750, s, BASE) for s in nr.SEEDS}
    res = ec.score_final(SPEC, 750, [Path(t) for t in fresh], evalspec=_Es(fresh))
    assert not res["ok"] and all("not a final-number block" in r["check"] for r in res["runs"])
    assert backends._final_open == 0  # the guard closed again


def test_a_line_refuses_records_that_are_not_the_row():
    pub = _score("published", "stock", {s: BASE for s in nr.SEEDS})
    fresh = _score("fresh", "cw", CAND, block=750)
    for row, base, cand, why in (
            ("published", pub, fresh, "block differs"),
            ("fresh", fresh, fresh | {"block": 899}, "not an unspent fresh block"),
            ("reserved", fresh, fresh, "not a final-number block"),
            ("published", pub, pub | {"sampling_seeds": [0, 1]}, "sampling seeds"),
            ("published", pub, pub | {"ok": False}, "not every run passed"),
            ("published", pub, pub | {"executor": "code"}, "not the held-out eval"),
            ("nope", pub, pub, "is not one of")):
        with pytest.raises(nr.RowError, match=why):
            nr.line(row, base, cand)
    fewer = json.loads(json.dumps(pub))
    fewer["runs"][1]["cells"]["all|heldout_family|plumbing"]["unseen_n"] -= 4
    fewer["runs"][1]["unseen_n"] -= 4
    with pytest.raises(nr.RowError, match="not the same items"):
        nr.line("published", pub, fewer)


def test_the_published_row_is_the_commands_default_block_0():
    (cmd,) = nr.commands("published", "Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0")
    a = ec.parse_args(cmd[2:])
    spec = ec.load_spec()
    name = ec.spec_eval(spec, a.eval, a.executor)
    argv = ec.eval_argv(spec, name, base_url="http://x/v1", sampling_seed=0, serving=Path("s.json"), out=Path("o"))
    assert (a.eval, a.executor, a.sampling_seeds, a.fresh_block, name) == ("heldout", "workflow", [0, 1, 2], None, "heldout_wf")
    assert argv[argv.index("--seed") + 1] == "0" and argv[argv.index("--tag") + 1] == "heldout_wf__ss0"
    (code,) = nr.commands("published", "w", executor="code")
    assert ec.parse_args(code[2:]).executor == "code"


def test_the_fresh_and_reserved_commands():
    (fresh,) = nr.commands("fresh", "w", block=750)
    assert fresh[-2:] == ["--fresh_block", "750"] and ec.parse_args(fresh[2:]).fresh_block == 750
    for bad in (899, 699, 900, None):
        with pytest.raises(nr.RowError):
            nr.commands("fresh", "w", block=bad)
    cmds = nr.commands("reserved", "w", block=900, out="o")
    assert len(cmds) == 4
    for s, cmd in zip(nr.SEEDS, cmds):
        assert cmd[:5] == ["env", "PYTHONPATH=halo_env:worlds:bridge", "python", "-m", "halo_env.eval"]
        assert cmd[cmd.index("--seed") + 1] == "900" and cmd[-1] == "--final_number_set"
        assert cmd[cmd.index("--sampling_seed") + 1] == str(s) and cmd[cmd.index("--tag") + 1] == f"heldout_wf_b900__ss{s}"
    assert cmds[3][:4] == ["python", "halo_env/scripts/named_rows.py", "score-final", "--block"]
    assert cmds[3][cmds[3].index("--stems") + 1:][:3] == [f"o/heldout_wf_b900__ss{s}" for s in nr.SEEDS]
    for bad in (899, 1000, None):
        with pytest.raises(nr.RowError):
            nr.commands("reserved", "w", block=bad)


def test_the_reserved_argv_is_eval_commands_own_with_the_set_opened():
    """The real spec: each reserved run is the argv eval_command launches for a fresh block, at block 900, plus the
    final-number flag; workflow runs emit-js, code runs codemode; the runs land where score-final reads them."""
    spec = ec.load_spec()
    for executor, mode in (("workflow", "emit"), ("code", "codemode")):
        name = ec.spec_eval(spec, "heldout", executor)
        assert nr.EVAL_NAMES[executor] == name
        cmds = nr.commands("reserved", "w", executor=executor, block=900, base_url="http://h/v1", out="o", spec=spec)
        stems = cmds[3][cmds[3].index("--stems") + 1:cmds[3].index("--out")]
        for s, cmd, stem in zip(nr.SEEDS, cmds, stems):
            assert cmd[-1] == "--final_number_set"
            got = cmd[5:-1]
            fresh = ec.eval_argv(spec, name, base_url="http://h/v1", sampling_seed=s, serving=Path("o") / "serving.json",
                                 out=Path("o"), block=750)
            diff = [(a, b) for a, b in zip(got, fresh) if a != b]
            assert len(got) == len(fresh) and diff == [("900", "750"), (f"{name}_b900__ss{s}", f"{name}_b750__ss{s}")]
            assert got[got.index("--mode") + 1] == mode and got[got.index("--engine") + 1] == "lite"
            assert str(Path(got[got.index("--out") + 1]) / got[got.index("--tag") + 1]) == stem


def test_printed_commands_paste_into_a_shell_as_built(capsys):
    """The eval argv carries JSON (--chat_template_kwargs {"enable_thinking": false}); a plain join splits it."""
    assert nr.main(["commands", "--row", "reserved", "--weights", "w", "--block", "900", "--out", "o"]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert [shlex.split(x) for x in printed] == nr.commands("reserved", "w", block=900, out="o")


def test_the_cli_table_and_score_final(tmp_path, capsys, monkeypatch):
    base = _score("fresh", "stock", {s: BASE for s in nr.SEEDS}, block=750)
    cand = _score("fresh", "cw", CAND, block=750)
    (tmp_path / "b.json").write_text(json.dumps(base))
    (tmp_path / "c.json").write_text(json.dumps(cand))
    assert nr.main(["table", "--row", "fresh", "--base", str(tmp_path / "b.json"), "--cand", str(tmp_path / "c.json")]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("| fresh (workflow, block 750) | 9 / 9 / 9 of 16 | 12 / 10 / 14 of 16 |")
    assert json.loads(out[1])["delta_mean"] == 3.0
    runs = {ec.run_tag("heldout_wf", s, 900): _run(900, s, BASE, final_flag=True) for s in nr.SEEDS}
    real = ec._evalspec()
    monkeypatch.setattr(ec, "_evalspec", lambda: _Es(runs, real))
    monkeypatch.setattr(ec, "load_spec", lambda path=ec.SPEC: SPEC)
    rc = nr.main(["score-final", "--block", "900", "--weights", "w", "--stems", *runs, "--out", str(tmp_path / "s.json")])
    assert rc == 0
    rec = json.loads((tmp_path / "s.json").read_text())
    assert (rec["block"], rec["final_number_set"], [r["unseen"] for r in rec["runs"]]) == (900, True, [9, 9, 9])
    with pytest.raises(SystemExit):
        nr.main(["score-final", "--block", "899", "--weights", "w", "--stems", "a", "b", "c", "--out", str(tmp_path / "x.json")])
