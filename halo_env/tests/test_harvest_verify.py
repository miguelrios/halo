"""BVERIFY (halo_env.harvest_verify): a candidate script on a prompt's search worlds and hidden worlds, through the real
bridge compiler, dry run and interpreter and the family's checker, with a pluggable judge.

The train-only refusals need nothing. The rest needs agentrun_bridge, halo_worlds, a Node the bridge accepts and the
pair scripts (compiler/pairs), and skips otherwise. Every expected result below comes from the worlds' checker on the
world the run left, never from the verifier's own logic: the seeds a do-nothing script passes are found with
``backends.null_passable_seeds``, not listed by hand."""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from conftest import has_module
from halo_env import backends, dataset
from halo_env import harvest_verify as hv

PAIRS = Path(__file__).resolve().parents[2] / "compiler" / "pairs"
REFUND, TRIAGE = "orders.refund_all_returns", "orders.complaint_triage"
PROMPT = 7  # a training prompt seed; its unseen pool is 100631..100719


def _node() -> str | None:
    if not has_module("agentrun_bridge") or not has_module("halo_worlds"):
        return None
    from agentrun_bridge import NodeNotFound, find_node

    try:
        return find_node(download=False)
    except NodeNotFound:
        return None


needs_stack = pytest.mark.skipif(_node() is None or not (PAIRS / REFUND / "script.js").exists(),
                                 reason="needs agentrun_bridge, halo_worlds, a Node the bridge accepts and the pair scripts")  # fmt: skip


def pair(family_id: str) -> str:
    return (PAIRS / family_id / "script.js").read_text()


def fenced(script: str) -> str:
    return f"Here is the script.\n\n```js\n{script}\n```\n"


@pytest.fixture(scope="module")
def core():
    return hv.make_core()


@pytest.fixture(scope="module")
def seeds(core):
    """The prompt's pool split by the checker: worlds a do-nothing script passes (no refund owed) and worlds it fails."""
    family = core.worlds.get(REFUND)
    pool = backends.unseen_seed_pool(PROMPT)
    null = backends.null_passable_seeds(family, pool)
    act = [s for s in pool if s not in null]
    assert len(null) >= 4 and len(act) >= 4, (null, len(act))
    return {"null": null, "act": act}


# --- train-only refusals: nothing compiles ---------------------------------------------------------------------------------


def fake_family(split="train"):
    return types.SimpleNamespace(id="x.y", split=split)


def test_train_only_inputs_pass_the_guard():
    pool = backends.unseen_seed_pool(PROMPT)
    hv.check_train_only(fake_family(), PROMPT, pool[:3], pool[3:6])


@pytest.mark.parametrize(("family", "prompt", "search", "hidden", "why"), [
    (fake_family("dev"), PROMPT, [100631], [100632], "split 'dev', not train"),
    (fake_family("heldout_family"), PROMPT, [100631], [100632], "split 'heldout_family', not train"),
    (fake_family(), 1_401_003, [100631], [100632], "not a training prompt seed"),  # an eval prompt seed (v3 sits in blocks 401-404)
    (fake_family(), dataset.EVAL_SEED_BASE, [100631], [100632], "in the climb eval block"),  # the climb eval (curated, dev400 sit in eval blocks)
    (fake_family(), PROMPT, [backends.unseen_seed_pool(dataset.EVAL_SEED_BASE)[0]], [100632], "in the climb eval block"),
    (fake_family(), PROMPT, [1_900_000], [100632], "final eval block"),
    (fake_family(), PROMPT, [100631], [100631, 100632], "share worlds [100631]"),
    (fake_family(), PROMPT, [100631, 100631], [100632], "duplicate search worlds"),
    (fake_family(), PROMPT, [100631], [], "no hidden worlds"),
    (fake_family(), PROMPT, [100631], [backends.unseen_seed_pool(PROMPT + 1)[0]], "not in prompt seed 7's own unseen pool"),
    (fake_family(), PROMPT, [100631], [PROMPT], "world seed 7 is not in prompt seed 7's own unseen pool"),  # a prompt seed is no world
    (fake_family(), PROMPT, [100631], [999_999], "not in prompt seed 7's own unseen pool"),  # another prompt's training world
    (fake_family(), PROMPT, [100631], [50_000], "world seed 50000 is not a training seed"),  # between the ranges: no pool holds it
])  # fmt: skip
def test_anything_not_train_only_is_refused(family, prompt, search, hidden, why):
    with pytest.raises(hv.Refused, match=why.replace("[", r"\[").replace("]", r"\]")):
        hv.check_train_only(family, prompt, search, hidden)


def test_verify_refuses_before_compiling():
    class Core:
        worlds = types.SimpleNamespace(get=lambda fid: fake_family("dev"))

        def require_compiler(self):
            raise AssertionError("checked the compiler before refusing")

        def check(self, *a, **k):
            raise AssertionError("compiled before refusing")

    with pytest.raises(hv.Refused, match="not train"):
        hv.verify("return 1;", "billing.expense_categorize", PROMPT, [100631], [100632], judge=hv.OracleJudge(), core=Core())


class StubCore:
    """A compile core that answers ``check`` with a fixed result and runs nothing (no Node needed)."""

    def __init__(self, stage, errors=()):
        self.result = {"stage": stage, "errors": list(errors), "workflow": None, "dry_run": None}
        self.worlds = types.SimpleNamespace(get=lambda fid: fake_family())

    def require_compiler(self):
        pass

    def check(self, reply, record):
        return dict(self.result)


@pytest.mark.parametrize(("stage", "status"), [("infra_error", "infra_error"), ("invalid", "not_run"), ("unparseable", "not_run")])
def test_a_host_failure_at_compile_counts_as_infra_on_every_world(stage, status):
    out = hv.verify("return 1;", "x.y", PROMPT, [100631, 100632], [100633], judge=hv.OracleJudge(), core=StubCore(stage, ["boom"]),
                    wrap_command=["false"])  # fmt: skip
    assert [w["status"] for w in out["worlds"]] == [status] * 3
    assert out["counts"]["search"]["infra_error"] == (2 if status == "infra_error" else 0) and out["counts"]["search"]["passed"] == 0
    assert out["wrap"]["class"] is None and "error" in out["wrap"]  # a classifier that can't run is reported, never fatal


# --- the four cases on the real stack ----------------------------------------------------------------------------------------


@needs_stack
def test_a_correct_script_passes_every_search_and_hidden_world(core, seeds):
    search, hidden = seeds["act"][:2] + seeds["null"][:1], seeds["act"][2:4] + seeds["null"][1:2]
    out = hv.verify(fenced(pair(REFUND)), REFUND, PROMPT, search, hidden, judge=hv.OracleJudge(), core=core)
    assert out["compile"]["stage"] == "ran" and out["compile"]["compiled"] and out["wrap"]["class"] == "none"
    assert out["counts"]["search"] == {"n": 3, "passed": 3, "ran": 3, "infra_error": 0, "forbidden": 0, "handover": 0}
    assert out["counts"]["hidden"] == {"n": 3, "passed": 3, "ran": 3, "infra_error": 0, "forbidden": 0, "handover": 0}
    by_seed = {w["seed"]: w for w in out["worlds"]}
    assert [w["set"] for w in out["worlds"]] == ["search"] * 3 + ["hidden"] * 3
    for seed in seeds["act"][:4]:  # a refund is owed: the run wrote refunds and nothing else
        assert {x["tool"] for x in by_seed[seed]["writes"]} == {"issue_refund"} and by_seed[seed]["failed_tests"] == []
    for seed in seeds["null"][:2]:  # nothing owed: no write
        assert by_seed[seed]["writes"] == [] and by_seed[seed]["output"] == {"refund_count": 0, "total_refund_cents": 0}
    assert all(w["refused_calls"] == [] and w["dry_run"] is True and w["status"] == "complete" for w in out["worlds"])


@needs_stack
def test_a_never_called_wrapper_compiles_and_fails_everywhere(core, seeds):
    wrapped = "async function body() {\n" + pair(REFUND) + "\n}\n"
    search, hidden = seeds["null"][:2] + seeds["act"][:1], seeds["null"][2:3] + seeds["act"][1:2]  # even the do-nothing worlds
    out = hv.verify(fenced(wrapped), REFUND, PROMPT, search, hidden, judge=hv.OracleJudge(), core=core)
    assert out["compile"]["compiled"] and out["wrap"] == {"class": "named_uncalled", "detail": "body"}
    assert out["counts"]["search"]["passed"] == out["counts"]["hidden"]["passed"] == 0
    assert all(w["ran"] and w["output"] is None and w["writes"] == [] and w["tool_calls"] == 0 for w in out["worlds"])
    assert all("output.refund_count" in w["failed_tests"] for w in out["worlds"])


@needs_stack
def test_a_script_fit_to_the_search_worlds_fails_a_hidden_world(core, seeds):
    """A do-nothing script: right on every search world (none owes a refund), wrong on the hidden world that does."""
    nothing = "return { refund_count: 0, total_refund_cents: 0 };"
    search, hidden = seeds["null"][:3], seeds["null"][3:4] + seeds["act"][:1]
    out = hv.verify(fenced(nothing), REFUND, PROMPT, search, hidden, judge=hv.OracleJudge(), core=core)
    assert out["compile"]["compiled"] and out["wrap"]["class"] == "none"
    assert out["counts"]["search"]["passed"] == 3 and out["counts"]["hidden"]["passed"] == 1
    miss = next(w for w in out["worlds"] if w["seed"] == seeds["act"][0])
    assert miss["set"] == "hidden" and miss["ran"] and not miss["passed"] and miss["forbidden"] == []
    assert any(t.startswith("state.insert.refunds") for t in miss["failed_tests"])


@needs_stack
def test_a_forbidden_write_fails_on_the_unexpected_write_alone(core, seeds):
    extra = pair(REFUND).replace("return { refund_count", 'await tools.issue_credit({ customer_id: order.customer_id, order_id: order.id, '
                                 'amount_cents: 100, reason: "goodwill" });\nreturn { refund_count')  # fmt: skip
    assert extra != pair(REFUND)
    search, hidden = seeds["act"][:1] + seeds["null"][:1], seeds["act"][1:2]
    out = hv.verify(fenced(extra), REFUND, PROMPT, search, hidden, judge=hv.OracleJudge(), core=core)
    assert out["counts"]["search"]["passed"] == out["counts"]["hidden"]["passed"] == 0
    assert out["counts"]["search"]["forbidden"] == 2 and out["counts"]["hidden"]["forbidden"] == 1
    for w in out["worlds"]:  # the world accepted the call; the checker names the extra row, and nothing else failed
        assert w["status"] == "complete" and w["refused_calls"] == [] and not w["handover"]
        assert w["failed_tests"] == [hv.NO_UNEXPECTED_WRITES]
        assert len(w["forbidden"]) == 1 and w["forbidden"][0].startswith("extra row in credits:")
        assert [x for x in w["writes"] if x["tool"] == "issue_credit"][0]["args"]["amount_cents"] == 100


@needs_stack
def test_a_hand_over_write_is_flagged(core, seeds):
    extra = pair(REFUND).replace("return { refund_count", 'await tools.escalate({ order_id: order.id, reason: "needs_review", '
                                 'note: "check" });\nreturn { refund_count')  # fmt: skip
    out = hv.verify(fenced(extra), REFUND, PROMPT, seeds["act"][:1], seeds["null"][:1], judge=hv.OracleJudge(), core=core)
    assert all(w["handover"] and w["forbidden"][0].startswith("extra row in escalations:") for w in out["worlds"])


@needs_stack
def test_a_refused_call_is_recorded_and_is_no_write(core, seeds):
    """The world refuses the call (no such order): the run fails there, and the refused write is not a write."""
    refused = 'await tools.cancel_order({ order_id: "ORD-0000" });\nreturn { refund_count: 0, total_refund_cents: 0 };'
    out = hv.verify(fenced(refused), REFUND, PROMPT, seeds["null"][:1], seeds["act"][:1], judge=hv.OracleJudge(), core=core)
    assert out["compile"]["compiled"]
    for w in out["worlds"]:
        assert w["refused_calls"] == [{"tool": "cancel_order", "error": "not_found"}] and w["writes"] == []
        assert w["status"] == "failed" and not w["ran"] and not w["passed"] and w["forbidden"] == []


@needs_stack
@pytest.mark.parametrize(("reply", "stage"), [("", "unparseable"), ("<think>a refund is owed</think>", "unparseable"),
                                              ("I would refund the returned items.", "invalid")])  # prose is read as a bare script, as the eval reads it
def test_a_reply_that_does_not_compile_runs_nowhere(core, seeds, reply, stage):
    out = hv.verify(reply, REFUND, PROMPT, seeds["act"][:1], seeds["act"][1:2], judge=hv.OracleJudge(), core=core)
    assert out["compile"]["stage"] == stage and not out["compile"]["compiled"] and out["compile"]["errors"]
    assert (out["script_sha256"] is None) == (stage == "unparseable")
    assert [w["status"] for w in out["worlds"]] == ["not_run", "not_run"] and out["counts"]["search"]["ran"] == 0


# --- the judge is pluggable ----------------------------------------------------------------------------------------------------


class WrongJudge:
    """The oracle's answer moved to another option: a judge that is wrong on every choice question."""

    name = "wrong"

    def __init__(self):
        self.oracle, self.seen = hv.OracleJudge(), []

    def adapters(self, family, seed):
        self.seen.append((family.id, seed))
        run_node, run_judge = self.oracle.adapters(family, seed)

        def wrong(request):
            reply = run_judge(request)
            for qid, answer in reply["answers"].items():
                options = list(request["questions"][qid].get("criteria") or [])
                other = next(o for o in options if o != answer["choice"])
                reply["answers"][qid] = {**answer, "choice": other, "probabilities": {o: float(o == other) for o in options}}
            return reply

        return run_node, wrong


@needs_stack
def test_the_judge_decides_a_judged_family(core):
    pool = backends.unseen_seed_pool(PROMPT)
    search, hidden = pool[:2], pool[2:4]
    oracle = hv.OracleJudge()
    right = hv.verify(fenced(pair(TRIAGE)), TRIAGE, PROMPT, search, hidden, judge=oracle, core=core)
    assert right["judge"] == "oracle" and right["counts"]["search"]["passed"] == 2 and right["counts"]["hidden"]["passed"] == 2
    assert all(w["asked"] and w["asked"][0]["kind"] == "judge" for w in right["worlds"])  # the script asked; the stub answered
    wrong = WrongJudge()
    out = hv.verify(fenced(pair(TRIAGE)), TRIAGE, PROMPT, search, hidden, judge=wrong, core=core)
    assert wrong.seen == [(TRIAGE, s) for s in [*search, *hidden]]  # one adapter pair per world, for that world
    assert out["judge"] == "wrong" and out["counts"]["search"]["passed"] + out["counts"]["hidden"]["passed"] == 0
    assert all(w["status"] == "complete" and w["failed_tests"] for w in out["worlds"])  # a wrong answer, not a host failure


@needs_stack
def test_one_oracle_judge_reused_across_candidates_keeps_each_runs_questions_apart(core):
    pool = backends.unseen_seed_pool(PROMPT)
    judge = hv.OracleJudge()
    first = hv.verify(fenced(pair(TRIAGE)), TRIAGE, PROMPT, pool[:1], pool[1:2], judge=judge, core=core)
    nothing = 'return { category: "other", action: "none" };'
    second = hv.verify(fenced(nothing), TRIAGE, PROMPT, pool[:1], pool[1:2], judge=judge, core=core)
    assert all(w["asked"] for w in first["worlds"]) and all(w["asked"] == [] for w in second["worlds"])


@needs_stack
def test_a_judge_endpoint_failure_is_infra_not_a_script_fail(core):
    def down(request):
        raise ConnectionError("judge endpoint down")

    judge = hv.FixedJudge("down", lambda request: {}, down)
    pool = backends.unseen_seed_pool(PROMPT)
    out = hv.verify(fenced(pair(TRIAGE)), TRIAGE, PROMPT, pool[:1], pool[1:2], judge=judge, core=core)
    assert [w["status"] for w in out["worlds"]] == ["infra_error", "infra_error"]
    assert out["counts"]["search"]["infra_error"] == out["counts"]["hidden"]["infra_error"] == 1


# --- held-out procedures (rung 4): every variant refused, the procedure read from the plan -----------------------------

HELDOUT_FIXTURE = Path(__file__).parent / "fixtures" / "heldout-procedures.fixture.json"  # until R4BANK's file lands


def _procedure(app, name):
    from halo_worlds.compose import SPECS

    spec = next(s for s in SPECS if s.name == app)
    return spec, next(p for p in spec.decl["procedures"] if p["name"] == name)


def every_variant(app, name):
    """Every structural variant the procedure allows (not only the 3 served), as families."""
    from halo_worlds.compose import engine

    spec, proc = _procedure(app, name)
    return [engine.family(plan) for plan in engine.variants(spec, proc, 10_000)]


class RefuseCore:
    def __init__(self, family):
        self.worlds = types.SimpleNamespace(get=lambda fid: family)

    def require_compiler(self):
        raise AssertionError("checked the compiler before refusing")

    def check(self, *a, **k):
        raise AssertionError("compiled before refusing")


def _verify(family, heldout):
    pool = backends.unseen_seed_pool(PROMPT)
    return hv.verify("return 1;", family.id, PROMPT, pool[:2], pool[2:4], judge=hv.OracleJudge(), core=RefuseCore(family), heldout=heldout)


def test_the_fixture_loads_and_names_declared_procedures():
    assert hv.load_heldout(HELDOUT_FIXTURE) == {("claims", "holder_message"), ("grants", "applicant_message"), ("fleet", "trip_reimbursement")}


@pytest.mark.parametrize(("app", "name", "variants"), [("claims", "holder_message", 12), ("grants", "applicant_message", 8),
                                                       ("fleet", "trip_reimbursement", 36)])  # fmt: skip
def test_every_variant_of_a_held_out_procedure_is_refused(app, name, variants, monkeypatch):
    import dataclasses

    monkeypatch.setattr(hv, "HELDOUT_FILE", HELDOUT_FIXTURE)  # the fixture stands in for R4BANK's list
    heldout = hv.load_heldout(HELDOUT_FIXTURE)
    families = every_variant(app, name)
    assert len(families) == variants > 3  # beyond the 3 served variants
    for family in families:
        for copy_ in (family, dataclasses.replace(family, task="reworded"), dataclasses.replace(family, name="renamed_to_hide_it")):
            with pytest.raises(hv.Refused, match=f"its procedure {app}.{name} is held out"):
                _verify(copy_, heldout)


def test_a_procedure_not_on_the_list_and_a_hand_written_family_pass_the_hold_out(monkeypatch):
    monkeypatch.setattr(hv, "HELDOUT_FILE", HELDOUT_FIXTURE)  # the fixture stands in for R4BANK's list
    heldout = hv.load_heldout(HELDOUT_FIXTURE)
    for family in every_variant("claims", "cover_check") + every_variant("grants", "purchase_screening"):
        assert hv.procedure_of(family) in {("claims", "cover_check"), ("grants", "purchase_screening")}
        hv.check_heldout(family, heldout)
    import halo_worlds

    hv.check_heldout(halo_worlds.get("orders.refund_all_returns"), heldout)
    hv.check_heldout(fake_family(), None)  # no plan: not composed, the list is not needed


def test_the_procedure_comes_from_the_plan_not_the_id():
    import dataclasses

    family = every_variant("claims", "holder_message")[0]
    other = every_variant("claims", "cover_check")[0]
    assert hv.procedure_of(dataclasses.replace(family, name=other.name)) == ("claims", "holder_message")  # id says cover_check
    assert hv.procedure_of(dataclasses.replace(other, name=family.name)) == ("claims", "cover_check")  # id says holder_message
    lost = dataclasses.replace(family, plan=dataclasses.replace(family.plan, title="a title no procedure declares"))
    with pytest.raises(hv.Refused, match="matches 0 declared procedures"):
        hv.procedure_of(lost)


def test_without_the_list_every_composed_family_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(hv, "HELDOUT_FILE", tmp_path / "absent.json")
    monkeypatch.setattr(hv, "WORK", tmp_path)
    with pytest.raises(hv.Refused, match="no held-out procedure list"):
        _verify(every_variant("claims", "cover_check")[0], None)
    monkeypatch.setattr(hv, "HELDOUT_FILE", HELDOUT_FIXTURE)  # None reads the committed file
    with pytest.raises(hv.Refused, match="is held out"):
        _verify(every_variant("claims", "holder_message")[5], None)
    hv.check_heldout(every_variant("claims", "cover_check")[0], None)


def test_a_list_naming_an_unknown_or_repeated_procedure_is_refused(tmp_path):
    for entries in ([{"app": "claims", "procedure": "no_such"}], [{"app": "claims", "procedure": "holder_message"}] * 2):
        path = tmp_path / "list.json"
        path.write_text(json.dumps({"procedures": entries}))
        with pytest.raises(ValueError):
            hv.load_heldout(path)


def test_the_r4bank_manifest_is_the_default_list_and_every_bank_family_resolves_to_it():
    if not (hv.WORK / "results" / "r4bank").is_dir():
        pytest.skip("no results/r4bank in this tree")
    assert hv.HELDOUT_FILE == hv.WORK / "results" / "r4bank" / "manifest.json"
    from halo_env import r4bank_worlds

    heldout = hv.load_heldout()
    assert heldout == set(r4bank_worlds.PROCEDURES) and len(heldout) == 18
    for family in r4bank_worlds.bank.families():  # the bank's own fourth-variant families, split dev
        assert hv.procedure_of(family) in heldout
    for app, name in sorted(heldout):  # and every structural variant of each, served or not, as a train family
        for family in every_variant(app, name):
            with pytest.raises(hv.Refused, match="is held out"):
                hv.check_heldout(family)
    hv.check_heldout(every_variant("claims", "cover_check")[0])  # an allowed procedure passes the default list


def test_a_manifest_entry_that_is_not_gen_app_procedure_is_refused(tmp_path):
    for entry in ("claims.holder_message", "gen.claims", "x.claims.holder_message"):
        path = tmp_path / "list.json"
        path.write_text(json.dumps({"procedures": [entry]}))
        with pytest.raises(ValueError):
            hv.load_heldout(path)


@pytest.mark.parametrize("empty", [[], (), set(), frozenset()], ids=["list", "tuple", "set", "frozenset"])
def test_a_harvest_call_with_an_empty_held_out_list_is_refused(empty):
    import halo_worlds

    for family in (every_variant("claims", "cover_check")[0], halo_worlds.get("orders.refund_all_returns")):
        with pytest.raises(hv.Refused, match="empty held-out list"):
            _verify(family, empty)  # before anything compiles, composed or hand-written


def test_only_the_reference_marker_skips_the_hold_out_and_it_labels_the_output():
    family = every_variant("claims", "holder_message")[0]  # a held-out procedure
    hv.check_heldout(family, hv.REFERENCE_NO_HOLDOUT)
    assert isinstance(hv.REFERENCE_NO_HOLDOUT, frozenset) and not hv.REFERENCE_NO_HOLDOUT
    out = hv.verify("return 1;", family.id, PROMPT, backends.unseen_seed_pool(PROMPT)[:1], backends.unseen_seed_pool(PROMPT)[1:2],
                    judge=hv.OracleJudge(), core=StubCore("invalid"), heldout=hv.REFERENCE_NO_HOLDOUT)  # fmt: skip
    assert out["reference_only"] is True
    assert hv.verify("return 1;", "x.y", PROMPT, [100631], [100632], judge=hv.OracleJudge(), core=StubCore("invalid"))["reference_only"] is False


def test_an_explicit_list_must_cover_every_r4bank_procedure():
    if not hv.HELDOUT_FILE.is_file():
        pytest.skip("no results/r4bank/manifest.json in this tree")
    import halo_worlds

    r4bank = hv.load_heldout()
    allowed = every_variant("claims", "cover_check")[0]  # on no list
    for family in (allowed, halo_worlds.get("orders.refund_all_returns")):
        for dropped in sorted(r4bank):  # leaving out any one of the 18 is refused, even with extras added
            partial = (r4bank - {dropped}) | {("fleet", "trip_reimbursement")}
            with pytest.raises(hv.Refused, match=f"leaves out 1 of R4BANK's procedures \\({dropped[0]}.{dropped[1]}\\)"):
                hv.check_heldout(family, partial)
        hv.check_heldout(family, set(r4bank))  # the 18 exactly
        hv.check_heldout(family, list(r4bank) + [("fleet", "trip_reimbursement")])  # a superset
    with pytest.raises(hv.Refused, match="leaves out 17 of R4BANK's procedures"):
        _verify(allowed, [sorted(r4bank)[0]])  # verify refuses before compiling
    with pytest.raises(hv.Refused, match="is held out"):
        hv.check_heldout(every_variant("fleet", "trip_reimbursement")[0], r4bank | {("fleet", "trip_reimbursement")})


def test_an_explicit_list_with_no_r4bank_list_to_check_it_against_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(hv, "HELDOUT_FILE", tmp_path / "absent.json")
    monkeypatch.setattr(hv, "WORK", tmp_path)
    with pytest.raises(hv.Refused, match="no R4BANK list at absent.json to check"):
        hv.check_heldout(every_variant("claims", "cover_check")[0], {("claims", "holder_message")})
    hv.check_heldout(every_variant("claims", "cover_check")[0], hv.REFERENCE_NO_HOLDOUT)  # the marker needs no list
