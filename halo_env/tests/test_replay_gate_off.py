"""``replay --recorded --off_scripts`` (BT-GATE, review 1105a finding 1): after the tau-off gate, a pass that replays
each row's OFF script on the SAME recorded answers, served unchanged. The scripts are the only difference between the
passes, so a script whose OFF script is itself (no gate site) ties exactly, whatever it reads off the posterior; the
old ``--gate_off`` (every answer forced to confidence 1.0, one-hot) moved such a script and is gone. Built on
test_replay_recorded's tau-triage fixture; the fake compiler picks a program by the first ``/* workflow: */`` comment,
so the gated script names its program inside the gate's own conditional and the plain one after it."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from halo_env import fakes, paired, replay

import test_replay_recorded as trr  # noqa: E402  (its helpers and fake judge)

GATED = ('const kind = (r.answers.kind.confidence < 0.5 ? /* workflow: tau-gated */ "unclear" : r.answers.kind.choice);\n'
         "/* workflow: tau-plain */\n")
GATED_OFF = "const kind = (r.answers.kind.choice);\n/* workflow: tau-plain */\n"  # a hand-written OFF table entry (replay only)
POTHER = "/* workflow: tau-pother */\n"  # no gate: decides on P(other) > 0.1


def _tag(inputs, ctx, kind):
    tag = "review" if kind == "unclear" else "damage" if kind == "damage" else "other"
    ctx.effect("add_tag", {"ticket_id": inputs["ticket_id"], "tag": tag})
    return {"damaged": tag == "damage"}


def _gated(inputs, ctx):
    ticket = ctx.effect("get_ticket", {"ticket_id": inputs["ticket_id"]})
    a = ctx.judge("triage", {"message": ticket["body"]}, trr.TRIAGE_Q)["kind"]
    return _tag(inputs, ctx, "unclear" if a["confidence"] < 0.5 else a["choice"])


def _plain(inputs, ctx):
    ticket = ctx.effect("get_ticket", {"ticket_id": inputs["ticket_id"]})
    return _tag(inputs, ctx, ctx.judge("triage", {"message": ticket["body"]}, trr.TRIAGE_Q)["kind"]["choice"])


def _pother(inputs, ctx):
    """review 1105a's witness: the choice is fixed, the tag follows P("other") > 0.1 (the recorded 0.2: review)."""
    ticket = ctx.effect("get_ticket", {"ticket_id": inputs["ticket_id"]})
    a = ctx.judge("triage", {"message": ticket["body"]}, trr.TRIAGE_Q)["kind"]
    return _tag(inputs, ctx, "unclear" if a["probabilities"]["other"] > 0.1 else a["choice"])


@pytest.fixture(autouse=True)
def _programs(monkeypatch):
    for name, program in (("tau-gated", _gated), ("tau-plain", _plain), ("tau-pother", _pother)):
        workflow = copy.deepcopy(fakes.WORKFLOWS["damage-judge"])
        workflow["name"] = name
        monkeypatch.setitem(fakes.WORKFLOWS, name, workflow)
        monkeypatch.setitem(fakes.PROGRAMS, name, program)
    monkeypatch.setattr(fakes, "choice_adapters", trr.choice_adapters, raising=False)


def recorded(tmp_path: Path, script: str, n: int = 2) -> Path:
    """A live replay of ``n`` episodes of ``script`` with the choice judge: the captured generation."""
    lines = [{"meta": {"model": "m", "mode": "emit", "format": "js"}}]
    for i in range(n):
        lines.append({"id": f"{trr.DAMAGE}/{i}", "family_id": trr.DAMAGE, "split": "dev",
                      "record": {"family_id": trr.DAMAGE, "prompt_seed": i, "unseen_seeds": [100 + i, 200 + i], "script": script}})  # fmt: skip
    src = tmp_path / "src" / "emit-js__m__seed0.trajectories.jsonl"
    src.parent.mkdir()
    src.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    replay.main([str(src), *trr.COMMON, "--node_adapters", "halo_env.fakes:choice_adapters", "--out", str(tmp_path / "gen"), "--tag", "gen"])
    return tmp_path / "gen" / "gen.js.trajectories.jsonl"


def off_file(tmp_path: Path, table: dict[str, str]) -> Path:
    f = tmp_path / "off.json"
    f.write_text(json.dumps({"off_scripts": {hashlib.sha256(k.encode()).hexdigest(): v for k, v in table.items()}}))
    return f


def _load(stem: Path) -> tuple[dict, dict, dict]:
    rep = json.loads(Path(f"{stem}.json").read_text())
    lines = [json.loads(x) for x in Path(f"{stem}.trajectories.jsonl").read_text().splitlines()]
    return rep, {e["id"]: e for e in rep["episodes"]}, {x["id"]: x for x in lines[1:]}


def onoff(tmp_path: Path, script: str, off: str) -> tuple[dict, dict]:
    src = recorded(tmp_path, script)
    trr._run(src, tmp_path / "out", "--off_scripts", str(off_file(tmp_path, {script: off})))
    on, off_ = _load(tmp_path / "out" / "r.js.tau-off"), _load(tmp_path / "out" / "r.js.gate-off")
    assert on[0]["meta"]["recorded"]["gate"] == "COMPLETE"
    return {"on": on, "off": off_}, paired.compare(off_[1], off_[2], on[1], on[2], judged=lambda _f: True)["all"]


def _answers(traj: dict) -> list:
    return [c["answers"] for line in traj.values() for r in line["record"]["runs"] for c in r["judge_calls"] if "answers" in c]


def test_a_gate_free_script_ties_exactly_on_and_off(tmp_path):
    """review 1105a: P("other") > 0.1 gave 20/20 vs 0/20 under the forced-confidence pass. With the OFF arm the script
    itself, the arms are the same script on the same answers: 0 better, 0 worse."""
    got, c = onoff(tmp_path, POTHER, POTHER)
    assert (c["items_better"], c["items_worse"], c["gained"], c["lost"]) == (0, 0, 0, 0)
    assert c["runs"] == 4 and c["neither"] == 4  # it does read the posterior: every run tags review and fails
    assert _answers(got["on"][2]) == _answers(got["off"][2])  # the same raw answers, posteriors included


def test_the_off_pass_reverts_only_the_gate_on_the_same_answers(tmp_path):
    got, c = onoff(tmp_path, GATED, GATED_OFF)
    assert _answers(got["on"][2]) == _answers(got["off"][2])
    assert all(a["kind"]["probabilities"] == trr.PROBS and a["kind"]["confidence"] < 0.5 for a in _answers(got["off"][2]))
    # gate on reads the recorded 0.25 as unclear (review: fails every world); off reads the recorded definite choice,
    # damage, which passes the damage worlds (two of the four runs, both of one item): on is worse there, never better
    assert (c["items_better"], c["items_worse"], c["lost"], c["gained"], c["neither"]) == (0, 1, 2, 0, 2)
    meta = got["off"][0]["meta"]
    assert meta["decode"]["gate_off"] is True
    assert meta["decode"]["off_scripts_sha256"] == hashlib.sha256((tmp_path / "off.json").read_bytes()).hexdigest()
    sha = lambda t: hashlib.sha256(t.encode()).hexdigest()  # noqa: E731
    assert {(e["recorded"]["on_script_sha256"], e["recorded"]["off_script_sha256"]) for e in got["off"][0]["episodes"]} == {(sha(GATED), sha(GATED_OFF))}
    assert {replay.stored_script(x["record"]) for x in got["off"][2].values()} == {GATED_OFF}
    assert "gate" not in meta["recorded"]  # the gate-off pass is not a reproduction gate


def test_a_row_without_an_off_script_stops_before_any_run(tmp_path, capsys):
    src = recorded(tmp_path, POTHER)
    with pytest.raises(SystemExit) as e:
        trr._run(src, tmp_path / "out", "--off_scripts", str(off_file(tmp_path, {GATED: GATED_OFF})))
    assert e.value.code == 2 and "no OFF script" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_off_scripts_needs_recorded_and_refuses_tau(tmp_path, capsys):
    src = recorded(tmp_path, POTHER)
    f = str(off_file(tmp_path, {POTHER: POTHER}))
    with pytest.raises(SystemExit):
        replay.main([str(src), *trr.COMMON, "--off_scripts", f, "--out", str(tmp_path / "o"), "--tag", "x"])
    assert "--off_scripts pairs with the tau-off pass" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        trr._run(src, tmp_path / "o2", "--off_scripts", f, "--tau", "0.3")
    assert "--off_scripts pairs with the tau-off pass" in capsys.readouterr().err
    assert not (tmp_path / "o2").exists()
    assert not hasattr(replay, "force_one")  # the forced-confidence OFF arm is gone
