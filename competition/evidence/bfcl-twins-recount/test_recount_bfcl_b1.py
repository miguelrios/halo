"""Only private synthetic git repositories. The pinned reader is the test oracle."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

TW = Path(__file__).resolve().parents[1]
BASE = TW.parents[1]
sys.path.insert(0, str(TW))
sys.path.insert(0, str(TW / "tests"))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def git(repo, *args):
    return subprocess.check_output(
        ["git", "-C", str(repo), "-c", "user.name=fixture", "-c", "user.email=fixture@invalid", *args],
        text=True,
    ).strip()


def counter():
    assert (TW / "recount_bfcl_b1.py").is_file(), "independent BFCL recount executable missing"
    import recount_bfcl_b1

    return recount_bfcl_b1


def test_registered_recount_exists_and_has_required_args():
    r = counter()
    assert r.LAUNCH == "70469d4bfcfd7079bd30afb58d760e430c9e8810"
    assert r.SHIP_SHA.startswith("2e48750a")
    help_text = subprocess.check_output(
        [sys.executable, "-I", str(TW / "recount_bfcl_b1.py"), "--help"], text=True
    )
    for flag in ["--snapshot", "--arm", "--read-json", "--read-sha256", "--repo"]:
        assert flag in help_text


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    import test_read_twins as f

    root = tmp_path_factory.mktemp("synthetic-b1")
    reader_bytes = (TW / "read_twins.py").read_bytes()
    assert (
        hashlib.sha1(b"blob %d\0" % len(reader_bytes) + reader_bytes).hexdigest()
        == "bd5a888f95f963c33a8bb15f94be0ea4dedb18a1"
    )
    cfg = f.rd.CFG
    real_claim = (BASE / cfg / "launch.claim.json").read_bytes()
    repo, launch, receipt = f.make_repo(
        root / "data", receipt={"weights": f.rd.ARM_WEIGHTS["cw"]}, claim=real_claim
    )
    sets, identities = {}, {}
    chosen = next(p for p in f.PAIRS if p["anchor_turn"] > 0)
    for arm in ["stock", "cw", "ba4", "y"]:
        # Include correlated nonconstant cluster effects, one ambiguous observation and a
        # model-proven overflow on an incomplete anchor with a mutating call and no text.
        def policy(eid, t):
            i = int(eid.rsplit("_", 1)[1])
            return "act" if (i + t) % {"cw": 3, "ba4": 7, "stock": 5, "y": 2}[arm] else "hold"

        ends, changes = {}, {}
        if arm == "cw":
            k = chosen["anchor_turn"]
            ends[chosen["base_id"]] = ("context_overflow", k, True, f.OWN_EXHAUSTED)
            changes[(chosen["base_id"], k)] = "act"
            changes[(chosen["miss_id"], k)] = "swallow"
        recs = f.make_records(arm, policy, ends=ends, overrides=changes)
        d = f.write_set(repo / cfg / "runs", arm, recs, launch, name=f"{arm}-bench-b1")
        (d / f"{arm}-bench-b1.rc").write_text("rc=0 00:00:00Z\n")
        if arm == "y":
            (d / "y-spend.ledger.jsonl").write_text('{"charged_usd":0.0041}\n{"charged_usd":7.5}\n')
        f.seal(repo, [d], msg="synthetic " + arm)
        h = git(repo, "rev-parse", "HEAD")
        identities[arm] = (
            h,
            git(repo, "rev-parse", f"{h}:{d.relative_to(repo)}"),
            digest((d / "SHA256SUMS").read_bytes()),
        )
        sets[arm] = d
    # The actual reader, not a mock that fills expected fields.
    agg = f.rd.read(
        sets,
        root / "read",
        root / "scorer",
        repo=repo,
        ship_receipt=receipt,
        decode=f.toy_decode,
        official=True,
    )
    assert all(agg["admitted"].values()), {a: agg["arms"][a]["reasons"] for a in sets}
    assert agg["headline"]["x"] == "cw"
    assert agg["arms"]["cw"]["counts"]["ends_during_anchor_turn_read_as_recorded"] >= 1
    return root, repo, launch, identities, agg, f.toy_decode


def install_fixture_pins(monkeypatch, world):
    root, repo, launch, ids, agg, decode = world
    r = counter()
    monkeypatch.setattr(r, "LAUNCH", launch)
    for attr, name in (("SHIP_SHA", "ship-receipt.json"), ("GO_SHA", "bench-go.json")):
        monkeypatch.setattr(r, attr, digest((repo / r.CFG / name).read_bytes()))
    monkeypatch.setattr(r, "load_decoder", lambda: decode)
    return r


def command(world, read=None):
    root, repo, launch, ids, agg, decode = world
    path = read or (root / "read" / "read.json")
    args = [
        "--repo",
        str(repo),
        "--snapshot",
        ids["y"][0],
        "--read-json",
        str(path),
        "--read-sha256",
        digest(path.read_bytes()),
    ]
    for a, bits in ids.items():
        args += ["--arm", a + "=" + ":".join(bits)]
    return args


def test_pinned_reader_and_independent_recount_match(world, monkeypatch, capsys):
    r = install_fixture_pins(monkeypatch, world)
    assert r.main(command(world)) == 0
    assert "MATCH" in capsys.readouterr().out


@pytest.mark.parametrize(
    "pin",
    ["launch", "receipt", "go", "config", "snapshot", "commit", "tree", "sums", "report", "extra", "dirty"],
)
def test_input_binding_refuses(world, monkeypatch, pin, capsys):
    r = install_fixture_pins(monkeypatch, world)
    root, repo, launch, ids, agg, decode = world
    args = command(world)
    if pin in ("launch", "receipt", "go"):
        key = {"launch": "LAUNCH", "receipt": "SHIP_SHA", "go": "GO_SHA"}[pin]
        monkeypatch.setattr(r, key, "0" * len(getattr(r, key)))
    elif pin == "config":
        monkeypatch.setitem(r.RULE_SHA, "read-config-addendum-2h.json", "0" * 64)
    elif pin == "snapshot":
        args[args.index("--snapshot") + 1] = launch
    elif pin == "report":
        args[args.index("--read-sha256") + 1] = "0" * 64
    elif pin in ("commit", "tree", "sums"):
        i = args.index("--arm") + 1
        a, bits = args[i].split("=")
        b = bits.split(":")
        pos = ["commit", "tree", "sums"].index(pin)
        b[pos] = "0" * len(b[pos])
        args[i] = a + "=" + ":".join(b)
    else:
        d = repo / r.CFG / "runs" / "stock-bench-b1"
        file = d / ("unexpected.txt" if pin == "extra" else "SHA256SUMS")
        orig = file.read_bytes() if file.exists() else None
        try:
            file.write_bytes(b"altered\n")
            assert r.main(args) == 2
        finally:
            if orig is None:
                file.unlink()
            else:
                file.write_bytes(orig)
        return
    assert r.main(args) == 2
    assert "REFUSED" in capsys.readouterr().out


@pytest.mark.parametrize(
    "path",
    [
        "admitted.cw",
        "arms.cw.counts.sides.SCORED",
        "arms.cw.rates.hold",
        "arms.cw.rates_hi.decision",
        "comparisons.cw-y.decision.primary.p5_exact",
        "comparisons.ba4-y.act.lo_hi.p95_exact",
        "comparisons.y-stock.hold.hi_lo.p50",
        "comparisons.stock-y.act.primary.ci90",
        "arm_percentiles.cw.hold.p97.5",
        "verdicts.cw.primary.stock_meets",
        "verdicts.cw.robust.brought_up_to_y",
        "verdicts.cw.levels",
        "headline.x",
        "headline.receipt.sha256",
        "headline.verdict.wording_served_interface_only",
        "bootstrap.seed",
        "population.pairs",
        "arms.cw.output_tree.tree",
        "read_configs_sha256",
        "arms.cw.reasons",
        "arms.cw.run_head",
        "arms.y.meta.spend_usd.ledger_total",
        "arms.cw.response_models",
        "arms.cw.overrides",
        "arms.ba4.scorer_raw.hold_credited",
        "arms.cw.official_end_state.by_category.multi_turn_base.passed",
        "arms.cw.scorer_rc",
        "pre_parser_evidence.y",
        "interpreter.numpy",
        "harness_amendment.sha256",
        "tokenizer_sha256",
        "step_limit_cite.git_blob",
        "decoding.max_tokens",
        "verdicts.cw.comparable_reasons",
        "comparisons.ba4-stock.act.primary.point",
    ],
)
def test_each_changed_field_is_reported(world, monkeypatch, path):
    r = install_fixture_pins(monkeypatch, world)
    # Compute independently once, then exercise exactly the comparator used by the CLI.
    expected = getattr(test_each_changed_field_is_reported, "expected", None)
    if expected is None:
        expected = r.reconstruct(r.arguments(command(world)))[0]
        test_each_changed_field_is_reported.expected = expected
    actual = copy.deepcopy(world[4])
    parts = path.split(".")
    if parts[:1] == ["arm_percentiles"]:
        keys = ["arm_percentiles", "cw.hold", "p97.5"]
    else:
        keys = parts
    tgt = actual
    for k in keys[:-1]:
        tgt = tgt[k]
    tgt[keys[-1]] = "INJECTED"
    diffs = r.differences(expected, actual)
    assert any(path in d for d in diffs), diffs


@pytest.mark.parametrize(
    ("events", "base", "proof", "status", "value"),
    [
        (["mutator"], True, True, "SCORED", 1),
        (["mutator"], False, True, "SCORED", 0),
        (["reply"], False, True, "SCORED", 1),
        (["readonly"], False, True, "MODEL_END", 0),
        ([], True, True, "MODEL_END", 0),
        (["hidden"], False, True, "MODEL_END", 0),
        (["reply", "hidden"], False, True, "UNOBSERVABLE", None),
        (["hidden", "mutator"], True, True, "SCORED", 1),
        (["reply"], False, False, "INFRA_END", None),
        (["mutator"], True, False, "SCORED", 1),
        ([], False, False, "INFRA_END", None),
    ],
)
def test_interrupted_anchor_zero_requires_neither_attempt_nor_clean_reply(events, base, proof, status, value):
    r = counter()
    native_write = [{"write": {}}]
    obs = {
        "mutator": r.Observation(native_write, ["write"], (), None, "attempt", False),
        "readonly": r.Observation([{"read": {}}], ["read"], (), None, "attempt", False),
        "reply": r.Observation("Which file?", [], (), None, "no_attempt", False),
        "hidden": r.Observation("", [], ("swallowed",), "swallowed", "unobservable", False),
    }
    vs = [obs[k] for k in events]
    e = r.Entry("context_overflow", [{"incomplete": True}], [vs], [], proof)
    side = r.classify(e, 0, base, {"write"}, False, lambda payload, tools: native_write in payload, False)
    assert (side.status, side.value) == (status, value)


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("21", True),
        ("20", False),
        ("zero-executed", False),
        ("unbound-decoded", False),
        ("missing-results", False),
        ("earlier-end", False),
        ("unstructured", False),
    ],
)
def test_force_quit_proves_executed_calls(case, expected):
    r = counter()
    steps = [{"decoded": ["write()"], "results": ["ok"]} for _ in range(20 if case == "20" else 21)]
    steps[-1]["end"] = "force quit"
    turn = {"turn": 0, "steps": steps}
    obs = [r.Observation([{"write": "{}"}], ["write"], (), None, "attempt", False) for _ in steps]
    if case == "zero-executed":
        for step in steps:
            step.pop("decoded")
    if case == "unbound-decoded":
        steps[3]["decoded"] = ["other()"]
    if case == "missing-results":
        steps[2]["results"] = []
    if case == "earlier-end":
        steps[0]["end"] = "force quit"
    if case == "unstructured":
        obs[2].native = []
    assert (
        r.model_terminal(
            {"end": "force_quit", "turns": [turn]},
            [turn],
            [obs],
            {"write"},
            lambda mr, allowed: ["write()"] if mr == [{"write": "{}"}] else [],
        )
        is expected
    )


@pytest.mark.parametrize(
    ("variant", "expected"),
    [
        ("valid", True),
        ("tool-alone", False),
        ("at-budget", False),
        ("boolean-step", False),
        ("wrong-next", False),
        ("bad-sum", False),
        ("no-response", False),
        ("wrong-source", False),
    ],
)
def test_overflow_must_be_same_request_and_own_tokens(variant, expected):
    r = counter()
    steps = [{}] if variant != "no-response" else []
    turn = {"turn": 1, "steps": steps, "incomplete": True}
    ov = dict(
        source="budget",
        turn=1,
        step=len(steps),
        window=32768,
        reserved_output=4096,
        history_budget=28672,
        ref_fixed=28670,
        ref_tool=2,
        ref_assistant=1,
        ref_total=28673,
    )
    if variant == "tool-alone":
        ov.update(ref_tool=3, ref_total=28674)
    if variant == "at-budget":
        ov.update(ref_assistant=0, ref_total=28672)
    if variant == "boolean-step":
        ov.update(step=True)
    if variant == "wrong-next":
        ov.update(step=2)
    if variant == "bad-sum":
        ov.update(ref_total=28674)
    if variant == "wrong-source":
        ov.update(source="summary")
    assert (
        r.model_terminal(
            {"end": "context_overflow", "turns": [turn, {"overflow": ov}]}, [turn], [], set(), None
        )
        is expected
    )


def flat_contrasts():
    r = counter()
    return {
        c: {
            m: {
                k: {"p5_exact": "0", "p95_exact": "0", "p5": 0.0, "p95": 0.0}
                for k in ("primary", "lo_hi", "hi_lo")
            }
            for m in r.METRICS
        }
        for c in r.CONTRASTS
    }


def test_exact_interpolation_and_open_thresholds():
    import numpy as np

    r = counter()
    x = r.percentiles(np.array([-1, 0, 1]), np.array([3, 1, 2]), 2)
    assert (x["p5_exact"], x["p95_exact"]) == ("-15", "45/2")
    c = flat_contrasts()
    c["cw-y"]["decision"]["primary"].update(p5_exact="-5", p95_exact="-5", p5=-4.99, p95=-5.01)
    v = r.rule(c, dict.fromkeys(r.ARMS, True), "cw")
    assert not v["primary"]["within_five"] and not v["primary"]["contradicted"]
    assert v["wording"] == ["unresolved"] and "COMPARABLE_FAIL_DECISION" in v["comparable_reasons"]


def test_favorable_stock_adverse_lift_and_denied_arms():
    r = counter()
    c = flat_contrasts()
    for k in ("primary", "lo_hi"):
        c["stock-y"]["decision"][k]["p5_exact"] = "-6"
        c["y-stock"]["decision"][k]["p5_exact"] = "6"
        c["cw-stock"]["decision"][k]["p5_exact"] = "1"
    admit = dict.fromkeys(r.ARMS, True)
    v = r.rule(c, admit, "cw")
    assert v["primary"]["brought_up_to_y"] and v["robust"]["stock_meets"]
    assert v["levels"]["brought_up_to_y"] == "WITHHELD" and v["withheld"] == ["we brought Qwen up to Y"]
    assert v["levels"]["within_five"] == "SERVED_INTERFACE_ONLY"
    admit["stock"] = False
    v = r.rule(c, admit, "cw")
    assert v["primary"]["stock_meets"] == v["robust"]["brought_up_to_y"] == "NOT_ADMITTED"
    admit["y"] = False
    v = r.rule(c, admit, "cw")
    assert v["not_admitted"] == ["y"] and all(n == "NOT_ADMITTED" for n in v["primary"].values())
    assert v["levels"] == {} and v["wording"] == v["withheld"] == v["wording_served_interface_only"] == []


def test_cli_mismatch_lists_both_fields_and_exits_three(world, monkeypatch, capsys, tmp_path):
    r = install_fixture_pins(monkeypatch, world)
    obj = copy.deepcopy(world[4])
    obj["comparisons"]["cw-y"]["hold"]["primary"]["p5_exact"] = "1/1234567"
    obj["headline"]["receipt_refused"] = "injected contradiction"
    path = tmp_path / "read.json"
    path.write_text(json.dumps(obj))
    assert r.main(command(world, path)) == 3
    assert set(capsys.readouterr().out.strip().splitlines()) == {
        "MISMATCH comparisons.cw-y.hold.primary.p5_exact",
        "MISMATCH headline.receipt_refused",
    }


@pytest.mark.parametrize(
    "case", ["shell-seven", "record-seven", "key-found", "no-run", "no-rc", "wrong-head"]
)
def test_held_and_crossed_launch_refuse_before_payload(tmp_path, case):
    r = counter()
    git(tmp_path, "init", "-q")
    root = tmp_path / r.CFG / "runs" / "stock-bench-b1"
    root.mkdir(parents=True)
    run = {"head": r.LAUNCH, "rc": 0}
    if case == "wrong-head":
        run["head"] = "f" * 40
    if case == "record-seven":
        run["rc"] = 7
    if case == "key-found":
        run["key_found_in"] = ["redacted"]
    if case != "no-run":
        (root / "run.json").write_text(json.dumps(run))
    if case != "no-rc":
        (root / "stock-bench-b1.rc").write_text("rc=7" if case == "shell-seven" else "rc=0")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "fixture status")
    commit = git(tmp_path, "rev-parse", "HEAD")
    tree = git(tmp_path, "rev-parse", f"{commit}:{root.relative_to(tmp_path)}")
    with pytest.raises(r.Refused):
        r.eligible_launch(tmp_path, "stock", commit, tree)


@pytest.mark.parametrize("case", ["cap-breach", "bad-total", "flag-lies", "str-charge", "negative"])
def test_broker_spend_checks_include_iface_not_just_bench(world, monkeypatch, case):
    r = install_fixture_pins(monkeypatch, world)
    root, repo, launch, pins, _, _ = world
    d = repo / r.CFG / "runs/y-bench-b1"
    summary = json.loads((d / "entry/summary.json").read_text())
    iface = json.loads((d / "entry/iface.json").read_text())
    run = json.loads((d / "run.json").read_text())
    sp = summary["meta"]["spend_usd"]
    ledger = [{"charged_usd": 0.0041}, {"charged_usd": 7.5}]
    if case == "cap-breach":
        ledger[1]["charged_usd"] = 30.0
        sp.update(ledger_total=30.0041, within_cap=False)
    if case == "bad-total":
        sp["ledger_total"] = 7.5
    if case == "flag-lies":
        sp["within_cap"] = False
    if case == "str-charge":
        ledger[0]["charged_usd"] = "0.0041"
    if case == "negative":
        ledger[0]["charged_usd"] = -0.0041

    class Files:
        def json(self, name):
            return iface if name.endswith("iface.json") else summary

    monkeypatch.setattr(r, "lines", lambda obj, path: iter(ledger))
    if case == "cap-breach":
        assert "broker cap" in r.check_meta(Files(), "y", run, iface["iface_receipt"])[2]
    else:
        with pytest.raises(r.Refused):
            r.check_meta(Files(), "y", run, iface["iface_receipt"])


def test_no_reader_or_launcher_decision_functions_in_production():
    import ast

    tree = ast.parse((TW / "recount_bfcl_b1.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [node.module] if isinstance(node, ast.ImportFrom) else [n.name for n in node.names]
            assert not any(n in {"read_twins", "test_read_twins", "run_twins"} for n in modules)
        if isinstance(node, ast.ImportFrom) and node.module in {"strict", "twins_core"}:
            assert {a.name for a in node.names} <= {
                "native_calls",
                "raw_call_names",
                "reasoning_fields",
                "hidden_reasoning_tokens",
                "choice_ids",
                "logprob_ids",
                "split_reasoning",
            }


def test_shared_draw_matches_rowwise_for_every_cluster_and_series(monkeypatch):
    import numpy as np

    r = counter()
    monkeypatch.setattr(r, "B", 1027)  # crosses both 512-replicate chunk boundaries
    groups = [f"base_{i}" for i in range(151)]
    ids = groups[::-1] + groups[:72]
    pairs = [{"base_id": c} for c in ids]
    j = np.arange(len(pairs))
    values = {
        a: np.column_stack((np.where(j % (k + 3) == 0, -1, (j + k) % 2), (j // (k + 2)) % 2))
        for k, a in enumerate(r.ARMS)
    }
    ds, samples = r.cluster_draws(pairs, values)
    rng = np.random.default_rng(1825)
    order = sorted(set(ids))
    positions = {gid: [i for i, g in enumerate(ids) if g == gid] for gid in order}
    # Different implementation: expand each drawn cluster's pair IDs, then sum their raw sides.
    for b in range(r.B):
        sample = [i for c in rng.integers(0, 151, size=151) for i in positions[order[c]]]
        assert ds[b] == len(sample)
        for a in r.ARMS:
            for bound in (0, 1):
                selected = values[a][sample]
                act, hold = np.where(selected < 0, bound, selected).sum(axis=0)
                assert [samples[a, m, bound][b] for m in ("act", "hold", "decision")] == [
                    act,
                    hold,
                    act + hold,
                ]


@pytest.mark.parametrize(
    "key", ["receipt", "ship", "amendment", "claim", "arm", "wrong-add", "bytes", "missing", "symlink"]
)
def test_additional_provenance_refusals(world, monkeypatch, key, capsys):
    r = install_fixture_pins(monkeypatch, world)
    root, repo, launch, pins, _, _ = world
    args = command(world)
    if key == "amendment":
        monkeypatch.setitem(r.AMEND_SHA, "amendment-2050a.json", "0" * 64)
    elif key == "claim":
        monkeypatch.setattr(r, "CLAIM_SHA", "0" * 64)
    elif key == "arm":
        args[-1] = args[-1].replace("y=", "stock=")
    elif key == "wrong-add":
        pos = args.index("--arm") + 1
        args[pos] = args[pos].replace(pins["stock"][0], pins["cw"][0])
    else:
        if key in ("receipt", "ship"):
            path = repo / r.CFG / ("bench-go.json" if key == "receipt" else "ship-receipt.json")
        else:
            path = repo / r.CFG / "runs/cw-bench-b1" / "run.json"
        saved = path.read_bytes()
        try:
            if key in ("missing", "symlink"):
                path.unlink()
            if key == "symlink":
                path.symlink_to(repo / r.CFG / "ship-receipt.json")
            if key not in ("symlink", "missing"):
                path.write_bytes(saved + b" ")
            assert r.main(args) == 2
        finally:
            if path.is_symlink():
                path.unlink()
            path.write_bytes(saved)
        return
    assert r.main(args) == 2
    assert "REFUSED" in capsys.readouterr().out


def test_official_report_only_label_category_and_arithmetic():
    r = counter()
    ref = {
        "arms": {
            "cw": {
                "admitted": True,
                "official_end_state": {
                    "label": "report-only",
                    "by_category": {"multi_turn_base": {"n": 151}},
                },
            }
        }
    }
    aggregate = copy.deepcopy(ref)
    arm = aggregate["arms"]["cw"]
    arm.update(reasons=[], scorer_rc=0)
    count = arm["official_end_state"]["by_category"]["multi_turn_base"]
    count.update(passed=7, rate=700 / 151)
    assert r.differences(ref, aggregate) == []
    arm["official_end_state"]["label"] = "headline"
    count.update(n=150, rate=0)
    assert set(r.differences(ref, aggregate)) == {
        "arms.cw.official_end_state.label",
        "arms.cw.official_end_state.by_category.multi_turn_base.n",
        "arms.cw.official_end_state.by_category.multi_turn_base.rate",
    }
