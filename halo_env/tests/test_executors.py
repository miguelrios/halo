"""Workflow mode decides, code mode is the comparison arm (HILLCLIMB.md 4ffe494; lead wf-eval): each code-mode spec
eval has a workflow-mode twin on the same items; an eval is named by its items and its executor; a read never crosses
executors; each executor has its own bar, and pair and cells read no non-base eval on an executor until its bar (band
and t) is frozen; code-mode reads are reported only; every pair reports how the episodes went."""
from __future__ import annotations

import json
from unittest import mock

import pytest

from test_evalspec import BASE_WEIGHTS, Q, _card, _copy_eval, needs_results
from test_pair_v2 import CAND_WEIGHTS, _dev_eval, _families, _spec

WF_META = {"mode": "emit", "format": "js", "engine": "lite", "codemode": None}


def _wf_meta(card):
    return {**WF_META, "compiler": card.COMPILER}


def _set_wf_bar(card, *, band=13.0, t=10):
    spec = json.loads(card.SPEC.read_text())
    spec["keep_rule"]["workflow"] = {"noise_band": None if band is None else {"unit": "item", "value": band},
                                     "family_veto": None if t is None else {"t": t}}  # fmt: skip
    card.SPEC.write_text(json.dumps(spec))


def test_the_spec_has_a_workflow_twin_of_every_code_mode_eval():
    card = _card()
    spec = json.loads(card.SPEC.read_text())
    for base, wf in card.WF_NAMES.items():
        a, b = spec["evals"][base], spec["evals"][wf]
        assert b["items_sha256"] == a["items_sha256"] and b["system_prompt_sha256"] == a["system_prompt_sha256"]
        assert b["argv"] == card.workflow_argv(a["argv"]) and b["meta_fixed"]["compiler"] == card.COMPILER
        diff = {k for k in set(a["meta_fixed"]) | set(b["meta_fixed"]) if a["meta_fixed"].get(k) != b["meta_fixed"].get(k)}
        assert diff == {"mode", "format", "codemode", "compiler"}  # sampling, judge, items, prompt version: the same
        assert b["meta_fixed"]["prompt_version"] == "js-v3" and b["meta_fixed"]["temperature"] == 0.6
    assert spec["keep_rule"]["workflow"] == {"noise_band": None, "family_veto": None} or spec["keep_rule"]["workflow"]
    assert spec["modes"]["climb"]["evals"] == ["curated", "dev", "curated_wf", "dev400_wf"]


@pytest.mark.parametrize("name", ["dev400_wf", "curated_wf"])
def test_a_scripted_workflow_mode_run_writes_the_specced_meta_and_items(name):
    """The workflow-mode argv, run offline with a model that never writes a script, gives exactly the spec's
    meta_fixed (compiler pin included) and is named the workflow-mode eval, not its code-mode twin."""
    from halo_env import backends, lite_eval
    from halo_env import eval as halo_eval

    card = _card()
    spec = json.loads(card.SPEC.read_text())
    ev = spec["evals"][name]

    class NoScript:
        def create(self, **_body):
            return {"choices": [{"message": {"role": "assistant", "content": "no script"}, "finish_reason": "stop"}], "usage": {}}

    args = halo_eval.parse_args(["--base_url", "http://offline.invalid/v1", *ev["argv"], "--sampling_seed", "0"])
    with mock.patch.object(halo_eval, "node_adapter_kwargs", lambda a: None):
        new = lite_eval.run(args, client=NoScript())
    meta = new["meta"]
    assert sorted(k for k in set(meta) | set(ev["meta_fixed"]) if k not in card.VARIABLE_META + card.SERVING_META
                  and meta.get(k) != ev["meta_fixed"].get(k)) == []  # fmt: skip
    eps = {r["id"]: r for r in new["episodes"]}
    traj = {t["id"]: t for t in new["_trajectories"]}
    worlds = backends.load_worlds("halo_worlds")
    assert card.which_eval(spec, eps, traj, worlds, meta) == name
    assert card.which_eval(spec, eps, traj, worlds, {**meta, "mode": "codemode"}) == card.base_of(name)
    assert card.which_eval(spec, eps, traj, worlds, {**meta, "format": "json"}) is None  # emit json: neither executor


def _wf_pair(tmp_path, monkeypatch, card, *, cand_dev=lambda f, i: 2, seed=0):
    """Workflow-mode parent and candidate (the baseline's curated runs relabelled, all ties) and dev evals."""
    spec, facts = _spec(tmp_path, monkeypatch, card, t=10)
    wf = _wf_meta(card)
    parent = _copy_eval(tmp_path, "wf_parent", sampling_seed=seed, serving=facts, serving_reported={}, **wf)
    cand = _copy_eval(tmp_path, "wf_cand", sampling_seed=seed, serving={**facts, "weights": CAND_WEIGHTS},
                      serving_reported={}, **wf)  # fmt: skip
    base_dev = _dev_eval(tmp_path, card, spec, "wf_base_dev", sampling_seed=seed, weights=BASE_WEIGHTS,
                         score=lambda f, i: 2, spec_eval="dev400_wf")  # fmt: skip
    cand_dev = _dev_eval(tmp_path, card, spec, "wf_cand_dev", sampling_seed=seed, weights=CAND_WEIGHTS, score=cand_dev,
                         spec_eval="dev400_wf")  # fmt: skip
    return spec, facts, parent, cand, base_dev, cand_dev


@needs_results
def test_pair_and_cells_read_no_workflow_candidate_until_the_workflow_bar_is_frozen(tmp_path, monkeypatch, capsys):
    """The code-mode bar is frozen (t = 10, band 13.71), the workflow-mode one isn't: a workflow-mode candidate is
    refused from its meta alone, in every slot, while workflow-mode base evals stay open (the bar is computed from
    them). With only the band, or only t, it is still refused; with both it is read."""
    card = _card()
    _s, _f, parent, cand, base_dev, cand_dev = _wf_pair(tmp_path, monkeypatch, card)
    _set_wf_bar(card, band=None, t=None)
    real_load = card.load
    monkeypatch.setattr(card, "load", lambda stem: pytest.fail(f"read {stem} before the workflow bar was frozen"))
    for argv in (["pair", parent, cand], ["pair", parent, parent, "--dev", base_dev, cand_dev],
                 ["pair", parent, parent, "--siblings", cand], ["cells", cand]):  # fmt: skip
        assert card.main(argv) == 1
        out = capsys.readouterr().out
        assert "INCOMPLETE: the workflow-mode bar is not frozen: the noise band (band) and the dev family veto t" in out
        assert f"{cand.split('/')[-1]}" in out or f"{cand_dev.split('/')[-1]}" in out
    for band, t in ((13.0, None), (None, 10)):
        _set_wf_bar(card, band=band, t=t)
        assert card.main(["pair", parent, cand]) == 1
        assert "workflow-mode bar is not frozen" in capsys.readouterr().out
    monkeypatch.setattr(card, "load", real_load)
    _set_wf_bar(card, band=None, t=None)
    assert card.main(["pair", parent, parent]) == 0  # base against base: open before the bar
    assert "keep rule v2.1: REVERT (workflow mode; sampling seed 0 pair: the verdict)" in capsys.readouterr().out  # read
    _set_wf_bar(card)
    assert card.main(["pair", parent, cand, "--dev", base_dev, cand_dev]) == 0
    out = capsys.readouterr().out
    assert out.startswith("keep rule v2.1: REVERT (workflow mode; sampling seed 0 pair: the verdict) | train items")
    assert "guardrail dev_family_veto: pass: t = 10" in out
    assert "conduct, curated (workflow mode; A parent, B candidate; reported):\n  A         episodes 120:" in out
    assert "conduct, dev block 400 (workflow mode; reported):" in out
    assert card.main(["cells", cand, cand_dev]) == 0
    assert "comparison arm" not in capsys.readouterr().out


@needs_results
def test_the_workflow_bar_is_its_own(tmp_path, monkeypatch, capsys):
    """The workflow-mode family veto reads keep_rule.workflow's t, not code mode's."""
    card = _card()
    spec = json.loads(card.SPEC.read_text())
    fams = _families(spec)
    _s, _f, parent, cand, base_dev, cand_dev = _wf_pair(
        tmp_path, monkeypatch, card, cand_dev=lambda f, i: 1 if (f == fams[0] and i < 5) else 2)  # fmt: skip
    _set_wf_bar(card, t=5)  # code mode's t is 10: worse by 5 passes there, vetoes here
    assert card.main(["pair", parent, cand, "--dev", base_dev, cand_dev]) == 0
    assert f"guardrail dev_family_veto: FAIL: t = 5: VETO {fams[0]};" in capsys.readouterr().out


@needs_results
def test_a_read_never_crosses_executors(tmp_path, monkeypatch, capsys):
    card = _card()
    spec, facts, parent, cand, base_dev, cand_dev = _wf_pair(tmp_path, monkeypatch, card)
    _set_wf_bar(card)
    code_parent = _copy_eval(tmp_path, "code_parent", sampling_seed=0, serving=facts, serving_reported={})
    code_cand = _copy_eval(tmp_path, "code_cand", sampling_seed=0, serving={**facts, "weights": CAND_WEIGHTS},
                           serving_reported={})  # fmt: skip
    code_dev = _dev_eval(tmp_path, card, spec, "code_dev", sampling_seed=0, weights=CAND_WEIGHTS, score=lambda f, i: 2)
    with pytest.raises(SystemExit, match="NOT COMPARABLE: .*code_parent ran on the code executor, .*wf_cand on the workflow"):
        card.main(["pair", code_parent, cand])
    with pytest.raises(SystemExit, match="NOT COMPARABLE: .*wf_parent ran on the workflow executor"):
        card.main(["pair", parent, code_cand])
    with pytest.raises(SystemExit, match="is the dev eval, not the dev400_wf eval"):
        card.main(["pair", parent, cand, "--dev", base_dev, code_dev])
    with pytest.raises(SystemExit, match="is the curated eval, not the curated_wf eval"):
        card.main(["pair", parent, cand, "--siblings", code_cand])
    capsys.readouterr()


@needs_results
def test_code_mode_reads_are_the_comparison_arm(tmp_path, monkeypatch, capsys):
    card = _card()
    _spec_, facts = _spec(tmp_path, monkeypatch, card, t=10)
    zero = _copy_eval(tmp_path, "zero", sampling_seed=0, serving=facts, serving_reported={})
    assert card.main(["pair", zero, zero]) == 0
    out = capsys.readouterr().out
    assert out.startswith("keep rule v2.1: REPORTED ONLY (code mode: comparison arm, reported only; sampling seed 0 pair; "
                          "the rule reads REVERT)")  # fmt: skip
    assert "conduct, curated (code mode; A parent, B candidate; reported):" in out
    assert card.main(["cells", zero]) == 0
    assert "  code mode: comparison arm, reported only" in capsys.readouterr().out


@needs_results
def test_conduct_counts_refusals_repairs_and_first_reply_passes(tmp_path, monkeypatch, capsys):
    """On the seeded code-mode base (ss0): 3 scripts refused (final stage invalid), 20 unseen runs that failed, each
    split by whether the state changed, and the first reply's passes, as the episodes record them."""
    from halo_env import backends

    card = _card()
    stem = str(card.WORK / "results/bakeoff/Qwen-Qwen3.8-27B/seeded-base/codemode_ss0__Qwen-Qwen3.8-27B__seed0")
    _meta, _argv, eps, traj = card.load(stem)
    c = card.conduct(eps, traj, backends.load_worlds("halo_worlds"))
    main = [rid for rid, ep in eps.items() if not ep.get("slice") and ep.get("solved") is not None]
    assert c["episodes"] == len(main) == 120
    assert c["scripts_refused"] == sum(traj[r]["record"]["final_stage"] in ("unparseable", "invalid") for r in main)
    failed = [x for r in main for x in traj[r]["record"].get("runs") or [] if x["role"] == "unseen" and x["status"] != "complete"]
    assert c["runs_stopped_before_effect"] + c["runs_stopped_after_effect"] == len(failed)
    assert c["runs_stopped_after_effect"] == sum(1 for x in failed if x["effects"]["changed"])
    assert c["repair_turns"] == sum(traj[r]["record"]["repair_turns"] for r in main)
    assert c["first_reply_unseen"] == sum(traj[r]["record"]["first_reply"]["unseen_passed"] for r in main)


def test_band_and_calibrate_veto_take_one_executor_and_write_its_own_bar(tmp_path, monkeypatch, capsys):
    """Workflow-mode base dev evals calibrate keep_rule.workflow's t and leave code mode's alone; a mix of executors
    is refused; the workflow t is then frozen."""
    card = _card()
    spec, _facts = _spec(tmp_path, monkeypatch, card, t=10)
    spec["keep_rule"]["workflow"] = {"noise_band": None, "family_veto": None}  # the spec copy starts uncalibrated
    card.SPEC.write_text(json.dumps(spec))
    fams = _families(spec)

    def at(seed):
        return lambda f, i: 1 if (seed == 1 and f == fams[0] and i < 4) else 2

    wf = [_dev_eval(tmp_path, card, spec, f"wf{s}", sampling_seed=s, weights=BASE_WEIGHTS, score=at(s),
                    spec_eval="dev400_wf") for s in (0, 1, 2)]  # fmt: skip
    code = _dev_eval(tmp_path, card, spec, "code2", sampling_seed=2, weights=BASE_WEIGHTS, score=at(2))
    with pytest.raises(SystemExit, match="must all run on one executor"):
        card.main(["calibrate-veto", wf[0], wf[1], code])
    assert card.main(["calibrate-veto", *wf, "--write"]) == 0
    assert "(workflow mode, keep rule v2.1)" in capsys.readouterr().out
    rule = json.loads(card.SPEC.read_text())["keep_rule"]
    assert rule["family_veto"] == {"t": 10}  # code mode's untouched
    w = rule["workflow"]["family_veto"]
    assert w["t"] == max(w["t_null"], 5) and w["base_pairs_max_worse_minus_better"] == 4
    assert sorted(w["inputs"]) == ["results/eval-q3b/wf0", "results/eval-q3b/wf1", "results/eval-q3b/wf2"]
    with pytest.raises(SystemExit, match="frozen at t"):
        card.main(["calibrate-veto", *wf, "--write"])
