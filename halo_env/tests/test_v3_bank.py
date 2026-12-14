"""V3SPEC (lead 12-02): the v3 judged dev bank (results/v3bank/manifest.json at 2c67f44) as spec eval
``banks.v3_wf``: workflow mode, executor and prompt as dev400_wf, items and unseen seeds read from the manifest in its
order, the oracle's gold pinned beside it, and verify_rows INCOMPLETE on any missing, duplicate, extra, out-of-order or
mismatched row. The expected hashes are the bank's, written here by hand, not read from the code under test."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from test_evalspec import WORK, _card

MANIFEST = "results/v3bank/manifest.json"
IDS_ORDERED = "1562a894ea3285cf40f1beebcae8d10ccd9048024226888b46ef042df5cc8fbb"  # the bank's ids_sha256 (ids in order)
ITEMS = "446a736d8ea97946daed19cdc125a813b01b03e46c02dc1752c5e04bc4af9c4a"  # the bank's spec_items_sha256
IDS_SORTED = "1d5ab000b0586ed1fba6c706067b48008982239d43368744ac972f2e5cb26f98"  # the same ids, the spec's sorted form
VERIFY = Path(__file__).resolve().parents[1] / "cards" / "eval-q3b" / "verify_rows.py"
GATES = WORK / "modal_launch"
MODEL = "Qwen/Qwen3.8-27B"
PREFIX = ["--model", MODEL, "--n", "5", "--seed", "0", "--splits", "dev", "train", "--max_workers", "16"]  # the eval runner's
WF = "--mode emit --format js --engine lite --max_turns 2"
V3_STEP = f"{WF} --splits dev --items_manifest {MANIFEST} --sampling_seed 0 --families all --spec_eval v3_wf"

pytestmark = pytest.mark.skipif(not (WORK / MANIFEST).exists(), reason="the v3 bank manifest is not in this tree")


def _canon_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _manifest() -> dict:
    return json.loads((WORK / MANIFEST).read_text())


def _verifier():
    spec = importlib.util.spec_from_file_location("verify_rows", VERIFY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gates():
    if str(GATES) not in sys.path:
        sys.path.insert(0, str(GATES))
    import session_gates

    return session_gates


class _Prose:
    def create(self, **body):
        return {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Done."}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2}}  # fmt: skip


@pytest.fixture(scope="module")
def dry(tmp_path_factory):
    """The no-model dry run: the spec's v3_wf argv through lite_eval with a prose policy; returns (stem, report)."""
    from halo_env import eval as halo_eval, lite_eval

    out = tmp_path_factory.mktemp("v3dry")
    ev = json.loads(_card().SPEC.read_text())["banks"]["v3_wf"]
    args = halo_eval.parse_args(["--base_url", "http://offline.invalid/v1", *ev["argv"], "--sampling_seed", "0", "--out", str(out)])
    report = lite_eval.run(args, client=_Prose())
    paths = lite_eval.write_outputs(report, str(out), "v3_dry_ss0")
    return str(paths["json"])[: -len(".json")], report


# --- the runner: rows from the manifest ---------------------------------------------------------------------------


def test_the_runner_rows_are_the_manifest_items_in_order_with_its_seeds():
    from halo_env import backends, dataset

    m = _manifest()
    rows = dataset.manifest_rows(backends.load_worlds("halo_worlds"), m, k_unseen=4, mode="compile", format="js")
    ids = [r["id"] for r in rows]
    assert len(ids) == 240 and ids == m["ids"]
    assert [r["unseen_seeds"] for r in rows] == [i["unseen_seeds"] for i in m["items"]]
    assert sum(len(r["unseen_seeds"]) for r in rows) == 960 == len({(r["id"], s) for r in rows for s in r["unseen_seeds"]})
    assert _canon_sha(ids) == IDS_ORDERED
    assert hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest() == IDS_SORTED


@pytest.mark.parametrize("tamper", ["swap", "seed", "drop", "duplicate", "train_seed", "three_seeds"])
def test_a_tampered_manifest_is_refused_before_any_row(tamper):
    from halo_env import backends, dataset

    m = copy.deepcopy(_manifest())
    items = m["items"]
    if tamper == "swap":  # two items trade places, ids list kept
        items[0], items[1] = items[1], items[0]
    elif tamper == "seed":
        items[5]["unseen_seeds"][2] += 1
    elif tamper == "drop":
        items.pop(7)
    elif tamper == "duplicate":
        items[9] = copy.deepcopy(items[8])
    elif tamper == "train_seed":  # hashes recomputed, so only the seed rule can refuse it
        items[3]["unseen_seeds"][0] = 1234
        m["spec_items_sha256"] = _canon_sha([{k: i.get(k) for k in dataset.MANIFEST_ITEM_FIELDS} for i in items])
    elif tamper == "three_seeds":
        items[4]["unseen_seeds"] = items[4]["unseen_seeds"][:3]
        m["spec_items_sha256"] = _canon_sha([{k: i.get(k) for k in dataset.MANIFEST_ITEM_FIELDS} for i in items])
    with pytest.raises(ValueError, match="items manifest refused"):
        dataset.manifest_rows(backends.load_worlds("halo_worlds"), m, k_unseen=4, mode="compile", format="js")


def test_items_manifest_flags():
    from halo_env import eval as halo_eval

    base = ["--base_url", "http://x/v1", "--model", "m", "--mode", "emit", "--format", "js", "--items_manifest", MANIFEST]
    for extra in (["--families", "billing.expense_categorize"], ["--ambiguous_n", "2"], ["--engine", "halo"], ["--train_block", "1"]):
        with pytest.raises(SystemExit):
            halo_eval.parse_args([*base, *extra])
    a = halo_eval.parse_args([*base, "--families", "all", "--n", "5", "--seed", "0"])
    assert a.families is None and halo_eval.resolve_engine(a) == "lite"


def test_the_launch_gate_renders_the_manifest_under_the_session_prefix():
    """prompt_parity.item_ids, as session_gates calls it: the eval runner's prefix (--n 5 --seed 0 --splits dev train) chooses
    nothing on a manifest run, and the step's --splits dev wins."""
    pp = importlib.util.spec_from_file_location("prompt_parity", WORK / "halo_env/cards/eval-q3b/prompt_parity.py")
    parity = importlib.util.module_from_spec(pp)
    pp.loader.exec_module(parity)
    gates = _gates()
    ids = parity.item_ids([*PREFIX, *gates.eval_argv(V3_STEP)])
    assert ids == _manifest()["ids"] and parity.ids_sha256(ids) == IDS_SORTED


# --- spec.json ------------------------------------------------------------------------------------------------------


def test_the_spec_bank_entry_pins_lane_as_hashes_and_dev400_wf_s_executor():
    card = _card()
    spec = json.loads(card.SPEC.read_text())
    assert "v3_wf" not in spec["evals"] and set(spec["banks"]) == {"v3_wf", "r4_wf", "r5_wf"}  # r4_wf: R4SPEC (test_r4spec.py); r5_wf: test_r5spec.py
    ev, dev = spec["banks"]["v3_wf"], spec["evals"]["dev400_wf"]
    assert (ev["n_items"], ev["items_sha256"], ev["ids_sha256"], ev["manifest_ids_sha256"]) == (240, ITEMS, IDS_SORTED, IDS_ORDERED)
    assert [i["id"] for i in ev["items"]] == _manifest()["ids"] and ev["item_order"] == "manifest"
    assert _canon_sha(ev["items"]) == ITEMS
    assert ev["executor"] == "workflow" and ev["system_prompt_sha256"] == dev["system_prompt_sha256"]
    item_flags = {"--n", "--seed", "--ambiguous_n", "--tag", "--items_manifest"}

    def flags(argv):
        out, i = {}, 0
        while i < len(argv):
            j = i + 1
            while j < len(argv) and not argv[j].startswith("--"):
                j += 1
            out[argv[i]] = argv[i + 1:j]
            i = j
        return {k: v for k, v in out.items() if k not in item_flags}

    assert flags(ev["argv"]) == flags(dev["argv"]) and ev["argv"][ev["argv"].index("--items_manifest") + 1] == MANIFEST
    item_meta = {"n_per_family", "seed", "ambiguous_n", "ambiguous_found", "items_manifest"}
    assert {k: v for k, v in ev["meta_fixed"].items() if k not in item_meta} == \
        {k: v for k, v in dev["meta_fixed"].items() if k not in item_meta}  # fmt: skip
    assert ev["meta_fixed"]["items_manifest"] == {"path": MANIFEST, "ids_sha256": IDS_ORDERED, "spec_items_sha256": ITEMS}


def test_the_gold_file_is_pinned_and_covers_every_graded_run():
    card = _card()
    ev = json.loads(card.SPEC.read_text())["banks"]["v3_wf"]
    data = (WORK / ev["gold"]["path"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == ev["gold"]["sha256"] and ev["gold"]["worlds_fingerprint"] == "9858c47c01182e9e"
    runs = json.loads(data)["runs"]
    want = [(i["id"], s) for i in _manifest()["items"] for s in (i["prompt_seed"], *i["unseen_seeds"])]
    assert [(g["id"], g["seed"]) for g in runs] == want and len(want) == 1200


def test_the_existing_evals_are_unchanged_and_readers_of_evals_do_not_see_the_bank():
    card = _card()
    spec = json.loads(card.SPEC.read_text())
    want = {"curated": 150, "heldout": 111, "dev": 80, "curated_wf": 150, "heldout_wf": 111, "dev400_wf": 80}
    assert {k: v["n_items"] for k, v in spec["evals"].items()} == want
    assert spec["evals"]["dev400_wf"]["ids_sha256"].startswith("31e48e4e4436")
    merged = card.with_react(spec)
    assert "v3_wf" in merged["evals"] and merged["modes"]["v3"]["evals"] == ["v3_wf"] and "v3" not in spec["modes"]
    assert card.executor_of("v3_wf") == "workflow"


# --- the session gate (modal_launch/session_gates.py:89, banks merged) -----------------------------------------------


def test_the_session_gate_accepts_the_v3_step_and_reads_every_other_eval_as_before():
    gates = _gates()
    spec = json.loads(gates.SPEC.read_text())
    got = gates.check_steps([f"eval=v3:{V3_STEP}"], weights="", prefix=PREFIX)["v3"]
    assert got == {"spec_eval": "v3_wf", "n_items": 240, "ids_sha256": IDS_SORTED}
    without = {k: v for k, v in spec.items() if k != "banks"}
    existing = {**spec["evals"], **spec["react"]["evals"]}
    assert len(existing) == 9
    for name, ev in existing.items():  # each existing eval's own argv: the same verdict with and without banks
        argv = [*PREFIX, *ev["argv"]]
        got = gates.item_gate(argv, name, spec=spec)
        assert got == gates.item_gate(argv, name, spec=without) == \
            {"spec_eval": name, "n_items": ev["n_items"], "ids_sha256": ev["ids_sha256"]}, name  # fmt: skip
    dev400 = f"{WF} --n 20 --seed 400 --ambiguous_n 0 --splits dev --sampling_seed 0 --families all --spec_eval dev400_wf"
    assert gates.check_steps([f"eval=dev400:{dev400}"], weights="", prefix=PREFIX)["dev400"]["ids_sha256"] \
        == "31e48e4e44364d0efbfcad033755efca04204e4243361802c89ea739a8d453b7"  # fmt: skip
    with pytest.raises(SystemExit, match="is not a spec.json eval"):
        gates.item_gate([*PREFIX, *gates.eval_argv(V3_STEP)], "v3_wf", spec=without)


# --- the dry run, cells and verify_rows -------------------------------------------------------------------------------


def test_the_dry_run_yields_the_240_ids_and_960_seeds_in_manifest_order(dry):
    stem, report = dry
    m = _manifest()
    lines = [json.loads(x) for x in Path(f"{stem}.trajectories.jsonl").read_text().splitlines() if x.strip()]
    rows = [x for x in lines if "id" in x]
    assert [e["id"] for e in report["episodes"]] == [r["id"] for r in rows] == m["ids"]
    assert [r["record"]["unseen_seeds"] for r in rows] == [i["unseen_seeds"] for i in m["items"]]
    assert sum(len(r["record"]["unseen_seeds"]) for r in rows) == 960
    meta = report["meta"]
    assert (meta["n_per_family"], meta["seed"], meta["ambiguous_n"]) == (None, None, None)
    assert meta["items_manifest"]["ids_sha256"] == IDS_ORDERED


def test_check_eval_names_the_dry_run_v3_wf_and_refuses_it_out_of_order(dry, tmp_path):
    from halo_env import backends

    card = _card()
    spec = card.with_react(json.loads(card.SPEC.read_text()))
    worlds = backends.load_worlds("halo_worlds")
    stem, _ = dry
    ok, line, (meta, eps, traj) = card.check_eval(spec, "v3_wf", stem, worlds, check_serving=False)
    assert ok, line
    assert card.which_eval(spec, eps, traj, worlds, meta) == "v3_wf"
    swapped = _write_tampered(stem, tmp_path, "swap")
    ok, line, _ = card.check_eval(spec, "v3_wf", swapped, worlds, check_serving=False)
    assert not ok and "items DIFFER" in line


def _write_tampered(stem: str, out: Path, how: str) -> str:
    """A copy of the dry run's files with rows swapped, dropped, duplicated or one extra (both files alike)."""
    summary = json.loads(Path(f"{stem}.json").read_text())
    lines = Path(f"{stem}.trajectories.jsonl").read_text().splitlines()
    header, rows = lines[0], lines[1:]
    eps = summary["episodes"]
    if how == "swap":
        eps[3], eps[4] = eps[4], eps[3]
        rows[3], rows[4] = rows[4], rows[3]
    elif how == "drop":
        eps.pop(10)
        rows.pop(10)
    elif how == "duplicate":
        eps.append(copy.deepcopy(eps[11]))
        rows.append(rows[11])
    elif how == "extra":
        ep, row = copy.deepcopy(eps[12]), json.loads(rows[12])
        ep["id"] = row["id"] = "support.churn_risk/1404999"
        eps.append(ep)
        rows.append(json.dumps(row))
    new = out / f"tampered_{how}"
    Path(f"{new}.json").write_text(json.dumps(summary))
    Path(f"{new}.trajectories.jsonl").write_text("\n".join([header, *rows]) + "\n")
    return str(new)


def test_verify_rows_verifies_the_dry_run(dry, capsys):
    stem, _ = dry
    assert _verifier().main([stem]) == 0
    out = capsys.readouterr().out
    assert "spec_eval v3_wf" in out and "VERIFIED" in out


@pytest.mark.parametrize("how", ["swap", "drop", "duplicate", "extra"])
def test_verify_rows_is_incomplete_on_a_missing_duplicate_extra_or_reordered_row(dry, tmp_path, capsys, how):
    stem, _ = dry
    assert _verifier().main([_write_tampered(stem, tmp_path, how)]) == 1
    assert "INCOMPLETE" in capsys.readouterr().out


def test_verify_rows_is_incomplete_when_the_gold_file_is_not_the_pinned_one(dry, tmp_path):
    v = _verifier()
    spec = json.loads(v.SPEC.read_text())
    gold = json.loads((WORK / spec["banks"]["v3_wf"]["gold"]["path"]).read_text())
    gold["runs"][0]["expected"]["output"] = {"tampered": True}
    path = tmp_path / "gold.json"
    path.write_text(json.dumps(gold))
    spec["banks"]["v3_wf"]["gold"]["path"] = str(path)
    summary, lines, _ = v.read(dry[0])
    counts, failures = v.verify(summary, lines, spec)
    assert counts["bank"] and any("gold file's sha256" in f for f in failures)


# --- the gold check on real checker output ----------------------------------------------------------------------------


def _graded(family, seed, output):
    """The checker's tests for ``output`` on a fresh world of (family, seed), as a run record carries them."""
    from halo_env import backends

    inst = family.sample(seed)
    world = backends.world_of(inst)
    return {"seed": seed, "role": "unseen", "status": "complete", "passed": False, "tests": list(inst.check(world, output).tests)}


def test_every_gold_run_is_what_the_checker_expects():
    """All 1,200 (id, seed): the checker's own expected values, on a correct output and on an empty one, read back from
    its test details, equal the pinned gold's."""
    from halo_env import backends

    v = _verifier()
    spec = json.loads(v.SPEC.read_text())
    gold, problem = v.read_gold(spec["banks"]["v3_wf"])
    assert problem is None and len(gold) == 1200
    worlds = backends.load_worlds("halo_worlds")
    for (rid, seed), expected in gold.items():
        family = worlds.get(rid.rsplit("/", 1)[0])
        for output in (expected["output"], {}):
            assert v.gold_failures(rid, {"runs": [_graded(family, seed, output)]}, gold) == [], (rid, seed)


def test_a_run_whose_expected_values_are_not_the_gold_is_named():
    from halo_env import backends

    v = _verifier()
    spec = json.loads(v.SPEC.read_text())
    gold, _ = v.read_gold(spec["banks"]["v3_wf"])
    worlds = backends.load_worlds("halo_worlds")
    item = _manifest()["items"][0]
    family, seed = worlds.get(item["family_id"]), item["unseen_seeds"][0]
    run = _graded(family, seed, {})
    bad = copy.deepcopy(gold)
    key = next(iter(bad[(item["id"], seed)]["output"]))
    bad[(item["id"], seed)]["output"][key] = "not the oracle's"
    assert any(f"output.{key}" in f for f in v.gold_failures(item["id"], {"runs": [run]}, bad))
    other = dict(run, seed=item["unseen_seeds"][0] + 10**6)  # a seed that is not the item's
    assert any("no gold" in f for f in v.gold_failures(item["id"], {"runs": [other]}, gold))
    garbled = dict(run, tests=[{**t, "detail": "expected ???"} if t["name"].startswith("output.") else t for t in run["tests"]])
    assert any("unparseable" in f for f in v.gold_failures(item["id"], {"runs": [garbled]}, gold))
    fewer = dict(run, tests=[t for t in run["tests"] if not t["name"].startswith("output.")])
    assert v.gold_failures(item["id"], {"runs": [fewer]}, gold)


STORED = [f"results/bakeoff/Qwen-Qwen3.8-27B/{d}/emit-js_{t}ss{s}__Qwen-Qwen3.8-27B__seed0.trajectories.jsonl"
          for d, t in (("wf-dev400-base", "dev400_"), ("wf-seeded-base", "")) for s in (0, 1, 2)]  # fmt: skip


@pytest.mark.skipif(not all((WORK / p).exists() for p in STORED), reason="the workflow-mode base evals are not in this tree")
def test_the_gold_reader_parses_the_runs_a_real_eval_stores():
    """The test details as the trajectory writer stores them, not as the checker returns them in memory: on every
    graded run of the six committed workflow-mode base evals (dev block 400 on v3's three families, and curated), the
    expected values read back from the stored tests are the oracle's for that (family, seed)."""
    from halo_env import backends

    v = _verifier()
    worlds = backends.load_worlds("halo_worlds")
    compared = 0
    for path in STORED:
        for line in (WORK / path).read_text().splitlines():
            row = json.loads(line)
            if "id" not in row:
                continue
            family = worlds.get(row["record"]["family_id"])
            for run in row["record"].get("runs") or []:
                if run.get("status") not in v.RUN_STATUSES:
                    continue
                want = json.loads(json.dumps(v.expected_of_gold(family.sample(run["seed"]).expected())))
                assert v.expected_of_tests(run["tests"]) == want, (row["id"], run["seed"])
                compared += 1
    assert compared > 1000, compared
