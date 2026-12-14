"""V3CONTAM (lead 12-02): the contamination scan and the GRPO card's eval-overlap check read spec.json's item banks
(v3_wf, rung 3's bar) from their manifest, so a rung-3 training set is checked against the bar's own items. The climb
evals' numbers stay what they were: the committed rung-2 card (train arrow 2a2ef332) reproduces them exactly."""

from __future__ import annotations

import copy
import importlib.util
import json

import pytest

from test_evalspec import WORK

CARD = WORK / "halo_env/cards/grpo-env-q3b"
MANIFEST = "results/v3bank/manifest.json"
V3_COMMIT = "5af5b51"  # V3SPEC: the first spec.json with banks.v3_wf

pytestmark = pytest.mark.skipif(not (WORK / MANIFEST).exists(), reason="the v3 bank manifest is not in this tree")


def _build_card():
    spec = importlib.util.spec_from_file_location("build_card", CARD / "build_card.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _spec() -> dict:
    return json.loads((WORK / "halo_env/cards/eval-q3b/spec.json").read_text())


@pytest.fixture(scope="module")
def worlds():
    from halo_env import backends

    return backends.load_worlds("halo_worlds")


def test_the_rung2_card_reproduces_its_eval_overlap_and_now_sees_v3(worlds):
    """From the committed card's own row index (both sets, the real run's train arrow 2a2ef332): every number the
    card recorded comes back unchanged, and the v3 bank is checked beside it: 1200 worlds, no overlap."""
    bc = _build_card()
    m = json.loads((CARD / "manifest.json").read_text())
    assert m["real_run"]["files_sha256"]["train/data-00000-of-00001.arrow"].startswith("2a2ef332")
    blocks = {}
    for name, block in (("smoke", m), ("real_run", m["real_run"])):
        index = block["row_index"]
        got = bc.eval_overlap(worlds, index, {k: {r["prompt_sha256"] for r in v} for k, v in index.items()})
        old = block["overlap_with_eval_banks"]
        assert {k: got[k] for k in old} == old, name
        assert set(got) == set(old) | {"banks"}
        assert got["banks"]["v3_wf"]["eval_worlds"] == 1200
        assert all(got["banks"]["v3_wf"][k] == 0 for k in bc.OVERLAP_KEYS)
        blocks[name] = got
    gate = bc.eval_overlap_gate(blocks, {}, {})
    assert gate["pass"] is True and gate["hits"] == {} and "v3_wf" in gate["checks"]


def test_the_eval_overlap_gate_fails_on_a_bank_hit():
    bc = _build_card()
    clean = {k: 0 for k in bc.OVERLAP_KEYS}
    blocks = {"smoke": {**clean, "banks": {"v3_wf": dict(clean)}}, "real_run": {**clean, "banks": {"v3_wf": {**clean, "train_world_overlap": 3}}}}
    gate = bc.eval_overlap_gate(blocks, {}, {})
    assert gate["pass"] is False and gate["hits"] == {"real_run banks.v3_wf train_world_overlap": 3}
    blocks["smoke"]["test_prompt_overlap"] = 1  # a climb eval hit fails it too
    assert "smoke evals test_prompt_overlap" in bc.eval_overlap_gate(blocks, {}, {})["hits"]


def test_a_bank_whose_manifest_is_not_the_pinned_one_is_refused(worlds):
    from halo_env import dataset

    bank = copy.deepcopy(_spec()["banks"]["v3_wf"])
    assert [r["id"] for r in dataset.bank_rows(worlds, bank)] == json.loads((WORK / MANIFEST).read_text())["ids"]
    bank["manifest"]["spec_items_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="not the one spec.json pins"):
        dataset.bank_rows(worlds, bank)


def test_the_card_export_carries_the_bank_manifests():
    bc = _build_card()
    assert bc.bank_manifests(V3_COMMIT) == [MANIFEST]
    assert bc.bank_manifests(f"{V3_COMMIT}~") == []  # before V3SPEC: no banks, the export is what it was


def test_the_contamination_scan_reads_the_bank_apart_from_the_climb_evals(worlds):
    """bank_items renders v3_wf from its manifest (prompts checked against spec.json); with_banks adds banks.v3_wf
    and leaves the top-level report, the climb evals' scan, as it was."""
    from halo_env import contamination as c

    spec = _spec()
    items = c.bank_items(spec, worlds)["v3_wf"]
    manifest = json.loads((WORK / MANIFEST).read_text())
    assert [i["id"] for i in items] == [f"v3_wf:{x}" for x in manifest["ids"]]
    leaked = items[17]
    train = [{"set": "sft", "id": "row-1", "family_id": leaked["family_id"], "prompt_seeds": [leaked["prompt_seed"]],
              "text": leaked["text"]},
             {"set": "sft", "id": "row-2", "family_id": "orders.return_refund", "prompt_seeds": [5], "text": "a training row"}]  # fmt: skip
    split_of = {f.id: s for s in c.SPLITS for f in worlds.families(s)}
    report = c.overlap(train, [], split_of)
    before = copy.deepcopy(report)
    c.with_banks(report, train, {"v3_wf": items}, split_of)
    assert {k: v for k, v in report.items() if k != "banks"} == before
    bank = report["banks"]["v3_wf"]
    assert bank["eval_items"] == 240
    assert bank["exact"] == [{"row": "row-1", "set": "sft", "eval": [leaked["id"]]}]
    assert bank["seed"] == [{"row": "row-1", "set": "sft", "eval": [leaked["id"]]}]
    assert bank["scored"]["exact"] == 1 and bank["scored"]["seed"] == 1


# --- the gate version (lead 12-02 13:18 UTC): eval_overlap required from v2 on, the rung-2 card judged under v1 ---


def _sections(**over):
    s = {"provenance_allowlist": {"rows_checked": 10, "pass": True}, "bank_text": {"hits": 0, "pass": True},
         "judged_text": {"hits": 0, "pass": True}, "eval_overlap": {"hits": {}, "pass": True}}  # fmt: skip
    s.update(over)
    return {k: v for k, v in s.items() if v is not None}


def test_the_committed_rung2_card_is_judged_under_its_own_version():
    from halo_env import paired

    committed = json.loads((CARD / "manifest.json").read_text())
    assert "version" not in committed["gate"] and "eval_overlap" not in committed["gate"]  # built before V3CONTAM
    ok, why = paired.contamination_guardrail([committed])
    assert ok is True, why  # v1: no retroactive INCOMPLETE
    assert paired.contamination_guardrail([{"gate": {**_sections(eval_overlap=None), "pass": True, "version": 1}}])[0] is True


def test_a_card_built_now_must_carry_and_pass_eval_overlap():
    from halo_env import paired

    bc = _build_card()
    built = bc.card_gate(_sections())
    assert built["version"] == paired.CONTAMINATION_GATE_VERSION == 2 and built["pass"] is True
    assert paired.contamination_guardrail([{"gate": built}])[0] is True
    without = bc.card_gate(_sections(eval_overlap=None))
    assert without["pass"] is True  # every section it has passes, but v2 needs eval_overlap
    ok, why = paired.contamination_guardrail([{"name": "card", "gate": without}])
    assert ok is None and "gate.eval_overlap (gate v2)" in why
    hit = bc.card_gate(_sections(eval_overlap=bc.eval_overlap_gate({"real_run": {"train_world_overlap": 1}}, {}, {})))
    assert hit["pass"] is False and paired.contamination_guardrail([{"gate": hit}])[0] is False


@pytest.mark.parametrize("version", [3, "2", None, True])
def test_an_unknown_gate_version_is_incomplete(version):
    from halo_env import paired

    ok, why = paired.contamination_guardrail([{"name": "card", "gate": {**_sections(), "pass": True, "version": version}}])
    assert ok is None and "gate.version" in why
