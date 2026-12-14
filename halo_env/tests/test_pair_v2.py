"""evalspec.py pair, band and calibrate-veto under keep rule v2.1 (round-1-decisions.md; HILLCLIMB.md amendment v2.1,
lead 12-02): pair refuses until the dev family veto t is frozen and reads no candidate before; t comes from the base's 3
dev evals at sampling seeds 0, 1, 2 and is never recalibrated (except once, v2 to v2.1); the dev rule reads block 400;
the candidate's files are bound to its weights; only a seed-matched pair is read, and the seed-0 pair decides.

The dev evals here are synthetic: the spec's own block-400 items, their real prompts, and scripted unseen passes."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from test_evalspec import BASE_WEIGHTS, GOLD, H, Q, WORK, _card, _copy_eval, needs_results

from halo_env import paired

CAND_WEIGHTS = "sha256:" + "c" * 64


def _spec(tmp_path, monkeypatch, card, *, t=None):
    """A spec copy with serving pinned to the base weights and the veto at ``t`` (None: not calibrated)."""
    spec = json.loads(card.SPEC.read_text())
    facts = {**spec["serving"]["expected"], "weights": BASE_WEIGHTS}
    spec["serving"]["pinned"] = {"facts": facts, "from": "x", "file_sha256": "y"}
    spec["keep_rule"]["family_veto"] = None if t is None else {"t": t}
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    monkeypatch.setattr(card, "SPEC", path)
    monkeypatch.setattr(card, "rel", lambda stem: "results/eval-q3b/" + Path(stem).name)
    return spec, facts


_PROMPTS = {}


def _prompts(card, spec):
    """``{item id: (system, user)}`` for the dev items, rendered as the eval renders them."""
    if not _PROMPTS:
        from halo_env import backends, dataset
        from halo_env.codemode_mode import CodemodeCore

        meta = spec["evals"]["dev"]["meta_fixed"]
        worlds = backends.load_worlds("halo_worlds")
        core = CodemodeCore(worlds=meta["worlds"], run_judge=card._refuse, run_node=card._refuse, k_unseen=meta["k_unseen"])
        rows, _found = dataset.eval_rows(worlds, meta["splits"], meta["n_per_family"], seed=meta["seed"],
                                         k_unseen=meta["k_unseen"], mode="compile", ambiguous_n=meta["ambiguous_n"],
                                         format=meta["format"])  # fmt: skip
        _PROMPTS.update({r["id"]: (core.system_prompt(), core.user_prompt(r)) for r in rows})
    return _PROMPTS


def _dev_eval(tmp_path, card, spec, name, *, sampling_seed, weights, score, spec_eval="dev"):
    """A dev (block 400) eval under ``tmp_path/name`` whose item ``i`` of a family passes ``score(family, i)`` of its
    4 unseen instances (the first ones); ``spec_eval`` dev400_wf makes it a workflow-mode eval."""
    dev = spec["evals"][spec_eval]
    prompts = _prompts(card, spec)
    facts = {**spec["serving"]["expected"], "weights": weights}
    meta = {**dev["meta_fixed"], "model": "Qwen/Qwen3.8-27B", "sampling_seed": sampling_seed, "serving": facts,
            "serving_reported": {}}  # fmt: skip
    seen: dict[str, int] = {}
    eps, lines = [], [json.dumps({"meta": meta})]
    for item in dev["items"]:
        i = seen[item["family_id"]] = seen.get(item["family_id"], -1) + 1
        k = score(item["family_id"], i)
        eps.append({"id": item["id"], "family_id": item["family_id"], "split": item["split"], "slice": None,
                    "solved": k == 4, "invalid": False, "compile": {"pass_rate": k / 4}})  # fmt: skip
        system, user = prompts[item["id"]]
        runs = [{"seed": s, "role": "unseen", "passed": j < k} for j, s in enumerate(item["unseen_seeds"])]
        lines.append(json.dumps({"id": item["id"], "family_id": item["family_id"], "split": item["split"],
                                 "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                                 "record": {"family_id": item["family_id"], "prompt_seed": item["prompt_seed"],
                                            "unseen_seeds": item["unseen_seeds"], "ambiguous": item["ambiguous"],
                                            "runs": runs}}))  # fmt: skip
    stem = tmp_path / name
    Path(f"{stem}.json").write_text(json.dumps({"meta": meta, "episodes": eps}))
    Path(f"{stem}.trajectories.jsonl").write_text("\n".join(lines) + "\n")
    return str(stem)


def _families(spec):
    return sorted({i["family_id"] for i in spec["evals"]["dev"]["items"]})


def test_pair_refuses_until_t_is_set_and_reads_no_candidate(tmp_path, monkeypatch, capsys):
    """Before t, an eval not on the pinned base weights is refused in every pair mode (from its meta alone), whichever
    slot it is passed in."""
    card = _card()
    spec, _facts = _spec(tmp_path, monkeypatch, card)
    cand = _dev_eval(tmp_path, card, spec, "cand", sampling_seed=0, weights=CAND_WEIGHTS, score=lambda f, i: 2)
    base = _dev_eval(tmp_path, card, spec, "base", sampling_seed=0, weights=BASE_WEIGHTS, score=lambda f, i: 2)
    monkeypatch.setattr(card, "load", lambda stem: pytest.fail(f"read {stem} before t was set"))
    for argv in (["pair", base, cand], ["pair", "--mode", "milestone", base, cand], ["pair", base, base, "--dev", base, cand],
                 ["pair", base, base, "--siblings", cand]):  # fmt: skip
        assert card.main(argv) == 1
        out = capsys.readouterr().out
        assert out.startswith("keep rule v2.1: INCOMPLETE: the code-mode bar is not frozen: the dev family veto t") and f"{cand} has weights 'sha256:cccc" in out


def test_cells_refuses_a_candidate_until_t_is_set_but_reads_base(tmp_path, monkeypatch, capsys):
    card = _card()
    spec, _facts = _spec(tmp_path, monkeypatch, card)
    cand = _dev_eval(tmp_path, card, spec, "cand", sampling_seed=0, weights=CAND_WEIGHTS, score=lambda f, i: 2)
    base = _dev_eval(tmp_path, card, spec, "base", sampling_seed=0, weights=BASE_WEIGHTS, score=lambda f, i: 2)
    assert card.main(["cells", cand]) == 1
    assert capsys.readouterr().out.startswith("INCOMPLETE: the code-mode bar is not frozen: the dev family veto t")
    assert card.main(["cells", "--mode", "milestone", cand]) == 1
    assert card.main(["cells", base]) == 0  # base evals stay open: the band and calibration read them
    assert "dev " in capsys.readouterr().out
    _spec(tmp_path, monkeypatch, card, t=5)
    assert card.main(["cells", cand]) == 0


@needs_results
def test_base_against_base_pairs_stay_open_before_t(tmp_path, monkeypatch, capsys):
    card = _card()
    _spec_, facts = _spec(tmp_path, monkeypatch, card)
    one = _copy_eval(tmp_path, "one", sampling_seed=0, serving=facts, serving_reported={})
    assert card.main(["pair", "--mode", "milestone", Q, one]) == 0
    assert card.main(["pair", one, one]) == 0  # climb: the verdict is INCOMPLETE on the missing veto, never KEEP
    out = capsys.readouterr().out
    assert "keep rule v2.1: REPORTED ONLY (code mode: comparison arm, reported only; sampling seed 0 pair; the rule reads REVERT)" in out


def test_calibrate_veto_reads_each_items_three_base_scores_and_freezes_t(tmp_path, monkeypatch, capsys):
    """The triples handed to the calibration are each dev item's unseen passes at seeds 0, 1, 2, grouped by family; the
    written t is the calibration's; a second run refuses. Identical base runs give a null with no W or B mass, so the
    smallest t (1) already has a false-veto rate of 0."""
    card = _card()
    spec, _facts = _spec(tmp_path, monkeypatch, card)
    fams = _families(spec)

    def at(seed):
        return lambda f, i: (i + seed * (fams.index(f) == 0)) % 5

    stems = [_dev_eval(tmp_path, card, spec, f"base{s}", sampling_seed=s, weights=BASE_WEIGHTS, score=at(s)) for s in (2, 0, 1)]
    seen = {}
    real = paired.veto_threshold
    monkeypatch.setattr(paired, "veto_threshold", lambda triples, **kw: seen.setdefault("t", triples) and real(triples, **kw))
    assert card.main(["calibrate-veto", *stems]) == 0
    assert sorted(seen["t"]) == fams
    for f in fams:
        assert seen["t"][f] == [tuple(at(s)(f, i) for s in (0, 1, 2)) for i in range(20)]
    assert json.loads(card.SPEC.read_text())["keep_rule"]["family_veto"] is None  # no --write: nothing stored
    assert card.main(["calibrate-veto", *stems, "--write"]) == 0
    stored = json.loads(card.SPEC.read_text())["keep_rule"]["family_veto"]
    assert stored["t_null"] == real(seen["t"])["t"] and stored["t"] == max(stored["t_null"], stored["t_base_pairs"])
    assert sorted(stored["inputs"]) == ["results/eval-q3b/base0", "results/eval-q3b/base1", "results/eval-q3b/base2"]
    assert stored["inputs"]["results/eval-q3b/base1"]["sampling_seed"] == 1 and "r3.md section 3" in stored["method"]
    assert set(stored["seed_pair_family_worse_minus_better"]) == {"0->1", "0->2", "1->0", "1->2", "2->0", "2->1"}
    with pytest.raises(SystemExit, match="frozen at t ="):
        card.main(["calibrate-veto", *stems, "--write"])

    same = [_dev_eval(tmp_path, card, spec, f"same{s}", sampling_seed=s, weights=BASE_WEIGHTS, score=at(0)) for s in (0, 1, 2)]
    _spec(tmp_path, monkeypatch, card)
    capsys.readouterr()
    assert card.main(["calibrate-veto", *same]) == 0
    assert "family veto t = 1 (code mode, keep rule v2.1): max(t_null 1, 1 + base max 0 = 1" in capsys.readouterr().out


@needs_results
def test_calibrate_veto_takes_three_base_dev_evals_at_seeds_0_1_2(tmp_path, monkeypatch):
    card = _card()
    spec, _facts = _spec(tmp_path, monkeypatch, card)
    flat = lambda f, i: 2  # noqa: E731
    e = {s: _dev_eval(tmp_path, card, spec, f"e{s}", sampling_seed=s, weights=BASE_WEIGHTS, score=flat) for s in (0, 1, 2, 3)}
    with pytest.raises(SystemExit, match="exactly 3"):
        card.main(["calibrate-veto", e[0], e[1]])
    with pytest.raises(SystemExit, match=r"sampling seeds \[0, 1, 2\]"):
        card.main(["calibrate-veto", e[0], e[1], e[3]])
    with pytest.raises(SystemExit, match=r"sampling seeds \[0, 1, 2\]"):
        card.main(["calibrate-veto", e[0], e[1], e[1]])
    cand = _dev_eval(tmp_path, card, spec, "cand", sampling_seed=2, weights=CAND_WEIGHTS, score=flat)
    with pytest.raises(SystemExit, match="baseline's weights only"):
        card.main(["calibrate-veto", e[0], e[1], cand])
    cur = _copy_eval(tmp_path, "cur0", sampling_seed=0, serving=_facts, serving_reported={})
    with pytest.raises(SystemExit, match="is the curated eval, not the dev eval"):
        card.main(["calibrate-veto", cur, e[1], e[2]])


@needs_results
def test_the_band_takes_exactly_three_evals_at_seeds_0_1_2(tmp_path, monkeypatch):
    card = _card()
    spec, facts = _spec(tmp_path, monkeypatch, card)
    one = _copy_eval(tmp_path, "one", sampling_seed=1, serving=facts, serving_reported={})
    three = _copy_eval(tmp_path, "three", sampling_seed=3, serving=facts, serving_reported={})
    with pytest.raises(SystemExit, match="exactly 3"):
        card.main(["band", Q, one])
    with pytest.raises(SystemExit, match="exactly 3"):
        card.main(["band", Q, one, one, one])
    with pytest.raises(SystemExit, match=r"sampling seeds \[0, 1, 2\]"):
        card.main(["band", Q, one, three])


def _pair_setup(tmp_path, monkeypatch, card, *, t, cand_dev, seed=0):
    """Parent: the baseline's curated runs on the base weights at sampling seed ``seed`` and a flat base dev eval;
    candidate: the same runs under new weights (so curated is all ties) and a dev eval scored by ``cand_dev``, all at
    ``seed``."""
    spec, facts = _spec(tmp_path, monkeypatch, card, t=t)
    parent = _copy_eval(tmp_path, "parent", sampling_seed=seed, serving=facts, serving_reported={})
    cand = _copy_eval(tmp_path, "cand", sampling_seed=seed, serving={**facts, "weights": CAND_WEIGHTS}, serving_reported={})
    base_dev = _dev_eval(tmp_path, card, spec, "base_dev", sampling_seed=seed, weights=BASE_WEIGHTS, score=lambda f, i: 2)
    cand_dev_stem = _dev_eval(tmp_path, card, spec, "cand_dev", sampling_seed=seed, weights=CAND_WEIGHTS, score=cand_dev)
    return spec, cand, base_dev, cand_dev_stem, parent


@needs_results
def test_pair_reads_the_dev_rule_on_block_400_and_prints_the_split(tmp_path, monkeypatch, capsys):
    """Candidate dev: the first family loses 3 items, the second gains 4. Overall dev 4 better, 3 worse passes; at t = 3
    the first family is vetoed, at t = 4 it isn't. The first line carries the verdict and the train/dev split."""
    card = _card()
    spec = json.loads(card.SPEC.read_text())
    fams = _families(spec)

    def cand_dev(f, i):
        if f == fams[0] and i < 3:
            return 1
        if f == fams[1] and i < 4:
            return 3
        return 2

    for t, vetoed in ((3, True), (4, False)):
        sub = tmp_path / str(t)
        sub.mkdir()
        _spec_, cand, base_dev, cand_dev_stem, parent = _pair_setup(sub, monkeypatch, card, t=t, cand_dev=cand_dev)
        capsys.readouterr()
        assert card.main(["pair", parent, cand, "--dev", base_dev, cand_dev_stem]) == 0
        out = capsys.readouterr().out
        lines = out.splitlines()
        assert lines[0].startswith("keep rule v2.1: REPORTED ONLY (code mode: comparison arm, reported only; sampling seed 0 "
                                   "pair; the rule reads REVERT) | train items better 0 worse 0 (net +0")
        assert sum(x.startswith("keep rule v2.1:") for x in lines) == 1
        assert "| dev (block 400) items better 4 worse 3 (net +1, one-sided p " in lines[0]
        assert "curated dev (reported) items better 0 worse 0" in lines[0]
        assert "guardrail dev_not_worse: pass: dev items better 4, worse 3, one-sided p 0.5" in out
        assert f"guardrail dev_family_veto: {'FAIL' if vetoed else 'pass'}: t = {t}: " in out
        assert (f"VETO {fams[0]};" in out) is vetoed and f"{fams[0]} -3, {fams[1]} +4" in out
        assert "guardrail do_nothing_floor: FAIL: items where doing nothing is wrong: better 0, worse 0" in out
        assert "guardrail contamination: not given: no training-data manifest given" in out
        assert "per family (curated, better - worse):" in out and "per-cell deltas (curated, all cut):" in out
        assert "per-cell deltas (dev block 400, all cut):\n  dev|judged                   unseen +1 (120/240 -> 121/240)" in out


@needs_results
def test_pair_binds_the_dev_eval_and_guardrail_files_to_the_candidates_weights(tmp_path, monkeypatch, capsys):
    card = _card()
    spec, cand, base_dev, _cd, parent = _pair_setup(tmp_path, monkeypatch, card, t=5, cand_dev=lambda f, i: 2)
    other_dev = _dev_eval(tmp_path, card, spec, "other_dev", sampling_seed=0, weights="sha256:" + "d" * 64,
                          score=lambda f, i: 2)  # fmt: skip
    with pytest.raises(SystemExit, match="NOT COMPARABLE: the candidate's dev eval weights"):
        card.main(["pair", parent, cand, "--dev", base_dev, other_dev])
    with pytest.raises(SystemExit, match="NOT COMPARABLE: the parent's dev eval weights 'sha256:dddd"):
        card.main(["pair", parent, cand, "--dev", other_dev, _cd])
    with pytest.raises(SystemExit, match="NOT COMPARABLE: the parent's dev eval weights 'Qwen"):
        card.main(["pair", cand, cand, "--dev", base_dev, _cd])
    with pytest.raises(SystemExit, match="is the curated eval, not the dev eval"):
        card.main(["pair", parent, cand, "--dev", parent, cand])
    gc = {"runs": {"base": {"model": "base"}, "cand": {"model": "Qwen/Qwen3.8-27B", "serving": {"weights": BASE_WEIGHTS}}},
          "clear_drops": []}  # fmt: skip
    (tmp_path / "gc.json").write_text(json.dumps(gc))
    with pytest.raises(SystemExit, match="NOT COMPARABLE: gencheck"):
        card.main(["pair", parent, cand, "--gencheck", str(tmp_path / "gc.json")])
    gc["runs"]["cand"]["serving"]["weights"] = CAND_WEIGHTS
    (tmp_path / "gc.json").write_text(json.dumps(gc))
    manifest = {"name": "sft", "gate": {"pass": True, **{s: {"pass": True, "hits": 0} for s in paired.CONTAMINATION_SECTIONS}}}
    (tmp_path / "m.json").write_text(json.dumps(manifest))
    capsys.readouterr()
    assert card.main(["pair", parent, cand, "--gencheck", str(tmp_path / "gc.json"), "--data_manifest", str(tmp_path / "m.json")]) == 0
    out = capsys.readouterr().out
    assert "guardrail gencheck: pass" in out and "guardrail contamination: pass: sft provenance_allowlist pass (hits 0)" in out
    assert "guardrail dev_not_worse: not given" in out and "dev (block 400) not given" in out


@needs_results
def test_pair_applies_holm_over_siblings_read_against_the_same_parent(tmp_path, monkeypatch, capsys):
    card = _card()
    _spec_, cand, _bd, _cd, parent = _pair_setup(tmp_path, monkeypatch, card, t=5, cand_dev=lambda f, i: 2)
    capsys.readouterr()
    assert card.main(["pair", parent, cand, "--siblings", cand]) == 0
    out = capsys.readouterr().out
    assert "Holm over m = 2: siblings" in out and "Holm over m = 2: FAIL" in out


@needs_results
def test_an_eval_paired_with_itself(tmp_path, monkeypatch, capsys):
    """The baseline's runs (at sampling seed 0) against themselves: every item tied, so REVERT on the items rule; the
    floor has nothing better. The held-out pair is reported only, in milestone mode."""
    card = _card()
    _spec_, facts = _spec(tmp_path, monkeypatch, card, t=5)
    zero = _copy_eval(tmp_path, "zero", sampling_seed=0, serving=facts, serving_reported={})
    assert card.main(["pair", zero, zero]) == 0
    out = capsys.readouterr().out
    assert "all              items 120: better   0, worse   0, tied 120, one-sided p 1.0000 | runs  480: both  359, lost   0" in out
    assert out.startswith("keep rule v2.1: REPORTED ONLY (code mode: comparison arm, reported only; sampling seed 0 pair; "
                          "the rule reads REVERT) | train items better 0 worse 0")
    assert out.count("keep rule v2.1:") == 1
    assert "guardrail gold_probe: not given" in out and "guardrail do_nothing_floor: FAIL" in out
    with pytest.raises(SystemExit, match="milestone only"):
        card.main(["pair", H, H])
    assert card.main(["pair", "--mode", "milestone", H, H]) == 0
    out = capsys.readouterr().out
    assert "both   83" in out and "both  128" in out and "reported only" in out and "keep rule v2" not in out


@needs_results
def test_the_gold_probe_is_bound_to_the_candidates_weights(tmp_path, monkeypatch, capsys):
    """The baseline's own gold probe, served as the candidate's weights, passes (15/15 judged, 5/5 plumbing); without
    serving.weights it is not given (INCOMPLETE); under other weights it is NOT COMPARABLE."""
    card = _card()
    _spec_, cand, _bd, _cd, parent = _pair_setup(tmp_path, monkeypatch, card, t=5, cand_dev=lambda f, i: 2)
    gold = json.loads((WORK / GOLD).read_text())
    for name, serving in (("ok", {"weights": CAND_WEIGHTS}), ("bare", None), ("other", {"weights": BASE_WEIGHTS})):
        (tmp_path / f"{name}.json").write_text(json.dumps({**gold, "serving": serving}))
    capsys.readouterr()
    assert card.main(["pair", parent, cand, "--gold", str(tmp_path / "ok.json")]) == 0
    assert "guardrail gold_probe: pass: gold judged 15/15 (needs >= 14" in capsys.readouterr().out
    assert card.main(["pair", parent, cand, "--gold", str(tmp_path / "bare.json")]) == 0
    assert "guardrail gold_probe: not given: the gold probe has no serving.weights" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="NOT COMPARABLE: gold probe serving.weights"):
        card.main(["pair", parent, cand, "--gold", str(tmp_path / "other.json")])


@needs_results
def test_spec_keeps_a_calibrated_veto_and_band(tmp_path, monkeypatch):
    """Regenerating spec.json must not drop a frozen t (it would reopen calibration) or the band."""
    card = _card()
    spec = json.loads(card.SPEC.read_text())
    veto = {"t": 7, "inputs": {"results/eval-q3b/base0": {"sampling_seed": 0, "sha256": "x"}}}
    band = {"unit": "item", "value": 9.0, "pairs": []}
    spec["keep_rule"].update(family_veto=veto, noise_band=band)
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    monkeypatch.setattr(card, "SPEC", path)
    assert card.main(["spec"]) == 0
    rule = json.loads(path.read_text())["keep_rule"]
    assert rule["family_veto"] == veto and rule["noise_band"] == band


def test_a_scripted_run_of_the_dev_argv_writes_the_specced_meta_and_items():
    """The dev eval was specced before any run of it: today's lite eval, run with its argv and a scripted model, must
    write the meta (all but per-run and serving fields), the items and the system prompt spec.json records."""
    from unittest import mock

    from halo_env import backends, codemode_mode, lite_eval
    from halo_env import eval as halo_eval

    card = _card()
    spec = json.loads(card.SPEC.read_text())
    dev = spec["evals"]["dev"]

    class NoScript:
        def create(self, **_body):
            return {"choices": [{"message": {"role": "assistant", "content": "no script"}, "finish_reason": "stop"}], "usage": {}}

    args = halo_eval.parse_args(["--base_url", "http://offline.invalid/v1", *dev["argv"], "--sampling_seed", "0"])
    with mock.patch.object(codemode_mode, "adapters_for", lambda a: (card._refuse, card._refuse)):
        new = lite_eval.run(args, client=NoScript())
    meta = new["meta"]
    assert sorted(k for k in set(meta) | set(dev["meta_fixed"]) if k not in card.VARIABLE_META + card.SERVING_META
                  and meta.get(k) != dev["meta_fixed"].get(k)) == []  # fmt: skip
    eps = {r["id"]: r for r in new["episodes"]}
    traj = {t["id"]: t for t in new["_trajectories"]}
    assert card.which_eval(spec, eps, traj, backends.load_worlds("halo_worlds")) == "dev"
    assert {card.sha256(t["messages"][0]["content"].encode()) for t in traj.values()} == {dev["system_prompt_sha256"]}


def test_the_band_and_veto_inputs_in_the_tree_are_the_files_they_were_computed_from():
    """spec.json's noise band and family veto record each input eval json's sha256; the committed files must still
    hash to them (a rewritten or re-run base eval would silently move the KEEP bar)."""
    import hashlib

    rule = json.loads(_card().SPEC.read_text())["keep_rule"]
    recorded = dict((rule.get("noise_band") or {}).get("files") or {})
    recorded |= {stem + ".json": v["sha256"] for stem, v in ((rule.get("family_veto") or {}).get("inputs") or {}).items()}
    recorded = {k if k.endswith(".json") else k + ".json": v for k, v in recorded.items()}
    if not recorded:
        pytest.skip("no band or veto written yet")
    missing = [k for k in recorded if not (WORK / k).exists()]
    if len(missing) == len(recorded):
        pytest.skip("the base evals are not in this tree")
    assert not missing, f"band/veto inputs missing from the tree: {missing}"
    for path, sha in recorded.items():
        assert hashlib.sha256((WORK / path).read_bytes()).hexdigest() == sha, f"{path} no longer hashes to what spec.json recorded"
