"""``replay --recorded``: a captured generation's judge answers served back by judged_sha256 per seed, with an optional
abstain threshold ``--tau``, on the fake compiler and fake worlds. The recorded input is itself a replay run with a
scripted choice judge, so its hashes are the capture's own."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from halo_env import fakes, judge_capture, replay

DAMAGE = "shop.tag_damage_tickets"
SCRIPT = "/* workflow: tau-triage */\n"
TRIAGE_Q = {"kind": {"type": "choice", "criteria": {"damage": "", "other": "", "unclear": ""}}}
ESCALATE_Q = {"sure": {"type": "noul", "criteria": {"true": "the message is clear"}}}
PROBS = {"damage": 0.5, "other": 0.2, "unclear": 0.3}  # argmax damage; unclear at 0.3


def _triage(inputs, ctx):
    """A judged script whose branch on the abstain option asks a question the native run never asks."""
    ticket = ctx.effect("get_ticket", {"ticket_id": inputs["ticket_id"]})
    kind = ctx.judge("triage", {"message": ticket["body"]}, TRIAGE_Q)["kind"]["choice"]
    if kind == "unclear":
        ctx.judge("escalate", {"message": ticket["body"], "first": kind}, ESCALATE_Q)
    tag = "damage" if kind == "damage" else "other"
    ctx.effect("add_tag", {"ticket_id": inputs["ticket_id"], "tag": tag})
    return {"damaged": tag == "damage"}


def choice_adapters():
    def run_judge(request: dict) -> dict:
        answers = {}
        for qid, q in request["questions"].items():
            if q["type"] == "choice":
                p = dict(PROBS)
                answers[qid] = {"type": "choice", "choice": "damage", "probabilities": p, "confidence": (0.5 - 1 / 3) / (2 / 3)}
            else:
                answers[qid] = {"type": "noul", "noul": 0.9}
        return {"answers": answers, "model": "fake-judge", "calibrated": True, "usage": {"input_tokens": 9, "output_tokens": 1}}

    def run_node(_request: dict) -> dict:
        raise AssertionError("no node in tau-triage")

    return run_node, run_judge


@pytest.fixture(autouse=True)
def _tau_triage(monkeypatch):
    workflow = copy.deepcopy(fakes.WORKFLOWS["damage-judge"])
    workflow["name"] = "tau-triage"
    monkeypatch.setitem(fakes.WORKFLOWS, "tau-triage", workflow)
    monkeypatch.setitem(fakes.PROGRAMS, "tau-triage", _triage)
    monkeypatch.setattr(fakes, "choice_adapters", choice_adapters, raising=False)


COMMON = ["--arms", "js", "--worlds", "halo_env.fakes", "--runner", "halo_env.fakes:FakeCompilingRunner", "--quiet", "--max_workers", "1"]


def _recorded(tmp_path: Path, n: int = 2) -> Path:
    """A live replay of ``n`` tau-triage episodes with the choice judge: the captured generation the tests replay."""
    lines = [{"meta": {"model": "m", "mode": "emit", "format": "js"}}]
    for i in range(n):
        lines.append({"id": f"{DAMAGE}/{i}", "family_id": DAMAGE, "split": "dev",
                      "record": {"family_id": DAMAGE, "prompt_seed": i, "unseen_seeds": [100 + i, 200 + i], "script": SCRIPT}})  # fmt: skip
    src = tmp_path / "src" / "emit-js__m__seed0.trajectories.jsonl"
    src.parent.mkdir()
    src.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    replay.main([str(src), *COMMON, "--node_adapters", "halo_env.fakes:choice_adapters", "--out", str(tmp_path / "gen"), "--tag", "gen"])
    return tmp_path / "gen" / "gen.js.trajectories.jsonl"


def _rewrite(path: Path, edit) -> Path:
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    for line in lines[1:]:
        edit(line)
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return path


def _calls(traj: Path) -> dict[tuple[str, int], list[dict]]:
    out = {}
    for line in [json.loads(x) for x in traj.read_text().splitlines()][1:]:
        for run in line["record"].get("runs") or []:
            out[(line["id"].rsplit("/", 1)[1], run["seed"])] = run["judge_calls"]
    return out


def _run(src: Path, out: Path, *extra: str) -> None:
    replay.main([str(src), *COMMON, "--recorded", "--out", str(out), "--tag", "r", *extra])


def test_tau_off_serves_every_recorded_answer_unchanged_and_passes_the_gate(tmp_path):
    src = _recorded(tmp_path)
    _run(src, tmp_path / "out")
    out = tmp_path / "out" / "r.js.tau-off.trajectories.jsonl"
    before, after = _calls(src), _calls(out)
    assert before and set(before) == set(after)
    for key in before:
        keep = ("judged_sha256", "answers", "calibrated", "model", "usage")
        assert [{k: c.get(k) for k in keep} for c in after[key]] == [{k: c.get(k) for k in keep} for c in before[key]]
        assert json.dumps([c["answers"] for c in after[key]]) == json.dumps([c["answers"] for c in before[key]])
    meta = json.loads((tmp_path / "out" / "r.js.tau-off.json").read_text())["meta"]
    assert meta["decode"] == {"mode": "recorded", "tau": None, "abstain_keys": ["unclear", "ambiguous"]}
    assert meta["recorded"]["gate"] == "COMPLETE" and meta["recorded"]["unresolved_runs"] == 0
    assert meta["recorded"]["two_abstain_questions"] == 0 and meta["recorded"]["unresolved_by_reason"] == {}
    assert meta["recorded"]["summary_episodes"] == 2 and meta["recorded"]["summary_left_out_unresolved"] == 0
    # resolved-only run counts, so nobody reads the summary's pass counts raw: 2 episodes x (2 unseen + 1 target)
    assert {k: v for k, v in meta["recorded"]["resolved"].items() if not k.endswith("_passed")} == {"unseen": 4, "target": 2}
    import hashlib

    assert meta["sources_sha256"] == {src.name: hashlib.sha256(src.read_bytes()).hexdigest()}
    assert not (tmp_path / "out" / "r.js.tau-0.25.json").exists()  # no --tau, no second pass


def test_a_flip_into_a_call_never_recorded_leaves_the_run_unresolved(tmp_path):
    src = _recorded(tmp_path)
    _run(src, tmp_path / "out", "--tau", "0.25")
    rep = json.loads((tmp_path / "out" / "r.js.tau-0.25.json").read_text())
    assert rep["meta"]["decode"]["tau"] == 0.25
    for ep in rep["episodes"]:
        rec = ep["recorded"]
        # Every run flips triage to unclear, then asks escalate, which the native run never asked.
        assert rec["flips"] == 3 and set(rec["unresolved"].values()) == {"first_unrecorded_after_flip"} and len(rec["unresolved"]) == 3
    flipped = [c for calls in _calls(tmp_path / "out" / "r.js.tau-0.25.trajectories.jsonl").values() for c in calls if "answers" in c]
    assert flipped and all(c["answers"]["kind"]["choice"] == "unclear" for c in flipped)
    assert all(c["answers"]["kind"]["probabilities"] == PROBS for c in flipped)  # the vector is the recorded one
    assert all(c["answers"]["kind"]["confidence"] == pytest.approx((0.3 - 1 / 3) / (2 / 3) if 0.3 > 1 / 3 else 0.0) for c in flipped)
    assert rep["meta"]["recorded"]["unresolved_runs"] == 6
    assert rep["meta"]["recorded"]["resolved"] == {}  # every run unresolved: no pass count to read
    assert rep["meta"]["recorded"]["unresolved_by_reason"] == {"first_unrecorded_after_flip": 6}
    # An unresolved run is never a failure in the summary: its episode is left out of it, and counted.
    assert rep["summary"] == {} and rep["meta"]["recorded"]["summary_episodes"] == 0
    assert rep["meta"]["recorded"]["summary_left_out_unresolved"] == 2


def test_tau_above_the_abstain_probability_flips_nothing():
    answer = {"type": "choice", "choice": "damage", "probabilities": dict(PROBS), "confidence": 0.25}
    assert replay.apply_tau(answer, 0.31, ["unclear", "ambiguous"]) is False and answer["choice"] == "damage"
    assert replay.apply_tau(answer, 0.3, ["unclear", "ambiguous"]) is True and answer["choice"] == "unclear"
    assert answer["probabilities"] == PROBS and answer["confidence"] == 0.0  # 0.3 < 1/3: clamped as the bridge does
    other = {"type": "choice", "choice": "a", "probabilities": {"a": 0.4, "ambiguous": 0.6}, "confidence": 0.0}
    assert replay.apply_tau(other, 0.5, ["unclear", "ambiguous"]) is True and other == {
        "type": "choice", "choice": "ambiguous", "probabilities": {"a": 0.4, "ambiguous": 0.6}, "confidence": pytest.approx(0.2)}
    noul = {"type": "noul", "noul": 0.9}
    assert replay.apply_tau(noul, 0.0, ["unclear"]) is False and noul == {"type": "noul", "noul": 0.9}


def test_a_question_offering_two_abstain_keys_is_never_flipped_and_is_counted():
    both = {"type": "choice", "choice": "a", "probabilities": {"a": 0.2, "unclear": 0.4, "ambiguous": 0.4}, "confidence": 0.1}
    assert replay.apply_tau(both, 0.05, ["unclear", "ambiguous"]) is False and both["choice"] == "a"
    two_q = {"kind": {"type": "choice", "criteria": {"a": "", "unclear": "", "ambiguous": ""}}}
    state = {"message": "m"}
    recorded = {"judged_sha256": judge_capture.sha256_of({"state": state, "questions": two_q}), "answers": {"kind": copy.deepcopy(both)}}
    replay._episode.row = {"recorded": {7: [recorded]}, "recorded_outcomes": {}}
    replay._episode.decode = {"tau": 0.05, "abstain_keys": ["unclear", "ambiguous"], "seeds": {}}
    try:
        _, run_judge = replay.recorded_for(fakes.get(DAMAGE), 7)
        assert run_judge({"state": state, "questions": two_q})["answers"] == recorded["answers"]
        summary = replay.recorded_summary(replay._episode.row, replay._episode.decode["seeds"], {"runs": []})
    finally:
        replay._episode.row = replay._episode.decode = None
    assert summary["flips"] == 0 and summary["two_abstain_questions"] == 1


def test_the_lookup_is_by_hash_so_the_same_question_on_another_state_never_hits():
    state = {"message": "the box arrived crushed"}
    recorded = {"judged_sha256": judge_capture.sha256_of({"state": state, "questions": TRIAGE_Q}),
                "answers": {"kind": {"type": "choice", "choice": "damage", "probabilities": dict(PROBS), "confidence": 0.25}}}
    replay._episode.row = {"recorded": {7: [recorded]}}
    replay._episode.decode = {"tau": None, "abstain_keys": ["unclear"], "seeds": {}}
    try:
        run_node, run_judge = replay.recorded_for(fakes.get(DAMAGE), 7)
        assert run_judge({"kind": "judge", "label": "triage", "state": state, "questions": TRIAGE_Q})["answers"] == recorded["answers"]
        with pytest.raises(RuntimeError, match="unrecorded_no_flip"):  # same label and question ids, other state
            run_judge({"kind": "judge", "label": "triage", "state": {"message": "where is my parcel"}, "questions": TRIAGE_Q})
        with pytest.raises(RuntimeError, match="node_call"):
            run_node({"label": "x"})
        book = replay._episode.decode["seeds"][7]
    finally:
        replay._episode.row = replay._episode.decode = None
    assert book["unresolved"] == "unrecorded_no_flip" and book["used"] == {recorded["judged_sha256"]}


def test_rows_with_a_node_call_are_skipped_and_counted(tmp_path, capsys):
    src = _rewrite(_recorded(tmp_path, n=3), lambda line: line["record"].update(compile_facts={"modelCalls": [{"kind": "classify"}, {"kind": "extract"}]})
                   if line["id"].endswith("/1") else None)  # fmt: skip
    _run(src, tmp_path / "out")
    rep = json.loads((tmp_path / "out" / "r.js.tau-off.json").read_text())
    assert rep["meta"]["recorded"]["skipped_node_rows"] == 1 and rep["meta"]["recorded"]["gate"] == "COMPLETE"
    assert sorted(e["id"].rsplit("/", 1)[1] for e in rep["episodes"]) == ["0", "2"]
    assert "skips 1 row" in capsys.readouterr().err


def _drop_a_call(line):
    if line["id"].endswith("/0"):
        line["record"]["runs"][0]["judge_calls"][0]["judged_sha256"] = "0" * 64


def _flip_an_outcome(line):
    if line["id"].endswith("/1"):
        line["record"]["runs"][1]["passed"] = not line["record"]["runs"][1]["passed"]


def _an_extra_recorded_call(line):
    if line["id"].endswith("/0"):  # recorded, never asked again: the replay is not the recorded run
        calls = line["record"]["runs"][0]["judge_calls"]
        calls.append({**copy.deepcopy(calls[0]), "judged_sha256": "f" * 64})


@pytest.mark.parametrize("tamper", [_drop_a_call, _flip_an_outcome, _an_extra_recorded_call],
                         ids=["unrecorded-call", "outcome-differs", "recorded-call-unused"])  # fmt: skip
def test_the_tau_off_gate_is_incomplete_on_any_miss_and_runs_no_tau_pass(tmp_path, tamper):
    src = _rewrite(_recorded(tmp_path), tamper)
    with pytest.raises(SystemExit) as stop:
        _run(src, tmp_path / "out", "--tau", "0.25")
    assert stop.value.code == 2
    meta = json.loads((tmp_path / "out" / "r.js.tau-off.json").read_text())["meta"]
    assert meta["recorded"]["gate"] == "INCOMPLETE"
    assert not (tmp_path / "out" / "r.js.tau-0.25.json").exists()


def test_recorded_takes_the_js_arm_alone_and_tau_needs_recorded(tmp_path):
    src = _recorded(tmp_path)
    with pytest.raises(SystemExit):
        replay.main([str(src), "--worlds", "halo_env.fakes", "--recorded", "--out", str(tmp_path / "o"), "--tag", "x"])
    with pytest.raises(SystemExit):
        replay.main([str(src), *COMMON, "--tau", "0.3", "--out", str(tmp_path / "o"), "--tag", "x"])
    for tau in ("0", "1", "-0.2", "1.5"):  # tau <= 0 would flip every one-hot answer whose abstain p is 0
        with pytest.raises(SystemExit):
            _run(src, tmp_path / f"o{tau}", "--tau", tau)
        assert not (tmp_path / f"o{tau}").exists()


def test_without_recorded_rows_and_the_js_core_are_as_before(tmp_path):
    src = _recorded(tmp_path)
    rows, _ = replay.load_rows([src])
    assert rows and not any(k in r for r in rows for k in ("recorded", "recorded_outcomes", "source_sha256", "node_calls"))
    import argparse

    args = argparse.Namespace(worlds="halo_env.fakes", runner="halo_env.fakes:FakeCompilingRunner", node_adapters="halo_env.fakes:choice_adapters",
                              base_url=None, model=None, node_extra_body=None)  # fmt: skip
    assert replay.build_arm("js", args, 2).adapters_for is None
