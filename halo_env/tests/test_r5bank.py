"""R5-BANK candidate worlds (halo_env.r5bank_worlds): the 18 r4bank families on eval blocks 440 to 443, eval only;
the training-side refusals (ids, sources, seeds, shared judged text). No model, no network; nothing here reads a
pass rate. Bank text is only ever held in memory: no judged text or fragment is written in this file."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from halo_env import backends, dataset

WORK = Path(__file__).resolve().parents[2]
R4_MODULE = "halo_env/halo_env/r4bank_worlds.py"
R4_MODULE_SHA256 = "58f1ad06ea2885985ff085fc73f5652c036d636bbda74f424645e43942b5c7c8"  # the file at a23054c
R4_MODULE_BLOB = "e077782b633b9b0d3ec465c5263f65aeff1adab7"


@pytest.fixture(scope="module")
def r4():
    from halo_env import r4bank_worlds

    return r4bank_worlds


@pytest.fixture(scope="module")
def r5():
    from halo_env import r5bank_worlds

    return r5bank_worlds


def _item(r5, family_id: str, prompt_seed: int) -> dict:
    """A bank item as a manifest holds it, made here for one prompt seed (no manifest is drawn in tests)."""
    family = r5.bank.get(family_id)
    unseen = backends.derive_unseen_seeds(prompt_seed, 4, family=family)
    prompt = dataset.renderer("compile", "js")(backends.task_spec(family, family.sample(prompt_seed)))
    return {"id": f"{family_id}/{prompt_seed}", "family_id": family_id, "split": "dev", "prompt_seed": prompt_seed, "unseen_seeds": unseen,
            "slice": None, "ambiguous": False, "judged": True, "user_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}  # fmt: skip


@pytest.fixture(scope="module")
def items(r5):
    return [_item(r5, r5.FAMILY_IDS[0], 1_440_000), _item(r5, r5.FAMILY_IDS[-1], 1_443_007)]


# --- the frozen module and the blocks --------------------------------------------------------------------------------


def test_the_r4bank_module_is_unchanged():
    data = (WORK / R4_MODULE).read_bytes()
    assert hashlib.sha256(data).hexdigest() == R4_MODULE_SHA256
    assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == R4_MODULE_BLOB


def test_the_r4bank_module_is_the_committed_one():
    try:
        head = subprocess.run(["git", "rev-parse", f"HEAD:{R4_MODULE}"], cwd=WORK, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    assert head == R4_MODULE_BLOB


def test_the_two_banks_blocks_do_not_overlap(r4, r5):
    assert r4.BLOCKS == (430, 431, 432, 433) and r5.BLOCKS == (440, 441, 442, 443)
    assert not set(r4.BLOCKS) & set(r5.BLOCKS)
    old = [r for block in r4.BLOCKS for r in dataset._eval_block_ranges(block)]
    new = list(r5.block_ranges())
    assert len(old) == len(new) == 8
    for a in old:
        for b in new:
            assert a.stop <= b.start or b.stop <= a.start, (a, b)
    assert new[0] == range(1_440_000, 1_441_000) and new[6] == range(1_443_000, 1_444_000)
    assert all(pool.start >= 10**9 for pool in new[1::2])


def test_no_seed_of_one_bank_is_served_by_the_other(r4, r5):
    old, new = r4.bank.get(r4.FAMILY_IDS[0]), r5.bank.get(r5.FAMILY_IDS[0])
    old_unseen = backends.derive_unseen_seeds(1_430_000, 4, family=old)
    new_unseen = backends.derive_unseen_seeds(1_440_000, 4, family=new)
    assert not set(old_unseen) & set(new_unseen)
    for seed in (1_440_000, 1_443_999, *new_unseen):
        assert new.sample(seed).seed == seed
        with pytest.raises(ValueError, match="eval-only"):
            old.sample(seed)
    for seed in (1_430_000, 1_433_999, *old_unseen):
        assert old.sample(seed).seed == seed
        with pytest.raises(ValueError, match="eval-only"):
            new.sample(seed)


def test_the_blocks_are_not_training_seeds_or_another_reserved_block(r5):
    for r in r5.block_ranges():
        for seed in (r.start, r.stop - 1):
            assert not dataset.is_training_seed(seed)
            assert dataset.eval_block_of(seed) is None
            backends.refuse_final(seed)


# --- the eval-only view ----------------------------------------------------------------------------------------------


def test_the_view_serves_the_same_18_families_in_dev_only(r4, r5):
    assert r5.FAMILY_IDS is r4.FAMILY_IDS and r5.PROCEDURES is r4.PROCEDURES
    assert r5.bank.families("train") == [] and r5.bank.families("heldout_family") == []
    fams = r5.bank.families("dev")
    assert [f.id for f in fams] == list(r4.FAMILY_IDS) and len(fams) == 18
    assert {f.split for f in fams} == {"dev"}
    assert [f.id for f in backends.load_worlds("halo_env.r5bank_worlds:bank").families()] == list(r4.FAMILY_IDS)
    with pytest.raises(KeyError, match="r5bank"):
        r5.bank.get(r4.FAMILY_IDS[0] + "-late_reply")


@pytest.mark.parametrize("seed", [20, 9_000, 400_000, 999_999, 1_000_000, 1_430_000, 1_433_999, 1_434_000, 1_439_999, 1_444_000, 3_000_000, True, "1440000"])
def test_a_bank_family_refuses_every_seed_outside_its_blocks(r5, seed):
    fam = r5.bank.get(r5.FAMILY_IDS[0])
    with pytest.raises(ValueError, match=r"eval-only bank family \(r5bank\)"):
        fam.sample(seed)


def test_only_the_null_audits_seeds_are_open_below_the_blocks(r5):
    fam = r5.bank.get(r5.FAMILY_IDS[0])
    assert [fam.sample(s).seed for s in backends.CONSTANT_SEEDS] == list(range(20))
    backends.constant_output(fam)
    with pytest.raises(ValueError, match="eval-only"):
        dataset.build_rows(r5.bank, "dev", 21, seed=0, purpose="train")


def test_a_seed_both_views_serve_holds_the_same_world(r4, r5):
    """Same families: the view changes which seeds are served, not what a seed holds."""
    old, new = r4.bank.get(r4.FAMILY_IDS[3]), r5.bank.get(r5.FAMILY_IDS[3])
    assert json.dumps(old.sample(5).to_json(), sort_keys=True) == json.dumps(new.sample(5).to_json(), sort_keys=True)


def test_no_training_backend_serves_a_bank_family(r5):
    from halo_env import composed_worlds

    served = {f.id for f in composed_worlds.judged.families()}
    assert len(served) > 100 and not served & set(r5.FAMILY_IDS)
    for family_id in r5.FAMILY_IDS:
        with pytest.raises(KeyError):
            composed_worlds.judged.get(family_id)


def test_the_eval_runs_manifest_items_through_the_view(r5, items, tmp_path):
    """Two made-up items through lite_eval with a scripted model: the eval reads the manifest's seeds, and nothing it
    samples falls outside the bank's blocks (the view would raise)."""
    from halo_env import eval as halo_eval, lite_eval

    from test_react_executor import _Prose

    ids = [i["id"] for i in items]
    spec = [{k: i[k] for k in dataset.MANIFEST_ITEM_FIELDS} for i in items]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"items": items, "ids": ids, "ids_sha256": dataset.canon_sha256(ids),
                                "spec_items_sha256": dataset.canon_sha256(spec)}))  # fmt: skip
    argv = ["--base_url", "http://fake.invalid/v1", "--model", "scripted", "--engine", "lite", "--mode", "emit", "--format", "js",
            "--max_turns", "2", "--worlds", "halo_env.r5bank_worlds:bank", "--splits", "dev", "--k_unseen", "4",
            "--items_manifest", str(path), "--families", "all", "--runner", "halo_env.fakes:FakeCompilingRunner",
            "--node_adapters", "halo_env.fakes:scripted_adapters", "--out", str(tmp_path / "out")]  # fmt: skip
    report = lite_eval.run(halo_eval.parse_args(argv), client=_Prose())
    assert [e.get("error") for e in report["episodes"]] == [None, None]
    got = sorted((r["family_id"], r["prompt_seed"], r["unseen_seeds"]) for r in (t["record"] for t in report["_trajectories"]))
    assert got == sorted((i["family_id"], i["prompt_seed"], i["unseen_seeds"]) for i in items)


def test_the_r4bank_view_refuses_an_r5_manifest(r4, items):
    with pytest.raises(ValueError, match="eval-only"):
        dataset.manifest_rows(r4.bank, {"items": items, "ids": [i["id"] for i in items], "ids_sha256": dataset.canon_sha256([i["id"] for i in items]),
                                        "spec_items_sha256": dataset.canon_sha256([{k: i[k] for k in dataset.MANIFEST_ITEM_FIELDS} for i in items])},
                              k_unseen=4, mode="compile", format="js")  # fmt: skip


# --- training-side refusal: ids, sources, seeds ----------------------------------------------------------------------


def _write(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_bank_seeds_are_refused_and_training_seeds_and_sibling_ids_are_not(r5):
    sibling = r5.FAMILY_IDS[0] + "-late_reply"  # extends a bank id: a different (training) family
    ok = [{"id": "a", "family_id": sibling, "provenance": {"prompt_seed": 9002}},
          {"id": "b", "provenance": json.dumps({"prompt_seed": 5})},  # the null audit's seeds are ordinary
          {"id": "c", "provenance": {"prompt_seed": 1_439_999}},  # last seed before block 440
          {"id": "c2", "provenance": {"prompt_seed": 1_444_000}},  # first seed past block 443
          "not a mapping"]  # fmt: skip
    assert r5.training_conflicts(ok) == []
    for row in ({"id": "d", "provenance": {"prompt_seed": 1_440_000}},
                {"id": "e", "provenance": json.dumps({"episode_prompt_seed": 1_443_999})},
                {"id": "f", "prompt_seeds": [7, 1_441_500]}):
        found = r5.training_conflicts([row])
        assert [c.split(":")[0] for c in found] == [row["id"]] and "r5bank eval block (440-443)" in found[0]
    unseen = backends.derive_unseen_seeds(1_442_003, 4, family=r5.bank.get(r5.FAMILY_IDS[5]))[0]
    assert r5.training_conflicts([{"id": "g", "unseen_seeds": [unseen]}])
    assert r5.training_conflicts(iter([{"id": "h", "seed": 1_440_001}]))  # a one-pass iterable is read once


def test_what_r4bank_refuses_is_refused_here_too(r4, r5, tmp_path):
    named = {"id": "n", "family_id": r5.FAMILY_IDS[2], "provenance": {"prompt_seed": 9002}}
    old_seed = {"id": "o", "provenance": {"prompt_seed": 1_430_000}}
    for row in (named, old_seed):
        assert r4.training_conflicts([row]) and r5.training_conflicts([row]) == r4.training_conflicts([row])
    clean = {"id": "p", "messages": [{"role": "user", "content": "x"}], "provenance": {"prompt_seed": 12}}
    under = _write(tmp_path / "halo_env/data/sft-v1/messages.jsonl", [clean])
    with pytest.raises(r5.BankConflict, match="conflicts with r4bank"):
        r5.refuse_training_file(under, ids_only=True)
    record = r5.refuse_training_file(_write(tmp_path / "elsewhere/messages.jsonl", [clean]), ids_only=True)
    assert record["ids_only"] is True and record["judged_text"] == "not compared (ids_only)" and record["rows"] == 1
    with pytest.raises(r5.BankConflict, match="refused while r5bank is live"):
        r5.refuse_training([named], ids_only=True)


def test_the_r4bank_guard_does_not_see_an_r5_seed(r4):
    """Why the new module exists on the training side: the frozen guard passes a row drawn from blocks 440 to 443."""
    assert r4.training_conflicts([{"id": "d", "provenance": {"prompt_seed": 1_440_000}}]) == []


def test_a_training_file_holding_a_unicode_line_separator_is_still_one_row(r5, tmp_path):
    row = {"id": "u", "messages": [{"role": "user", "content": "one two"}], "provenance": {"prompt_seed": 1_440_000}}
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(r5.BankConflict, match="u: seed 1440000"):
        r5.refuse_training_file(path, ids_only=True)


# --- training-side refusal: shared judged text -----------------------------------------------------------------------


def _row(n: int, text: str) -> dict:
    return {"id": f"row-{n}", "messages": [{"role": "user", "content": text}, {"role": "assistant", "content": "{}"}],
            "provenance": {"prompt_seed": 12}}  # fmt: skip


def test_a_row_carrying_a_bank_judged_text_is_refused_and_named_without_the_text(r5, items):
    texts = r5.judged_texts(items)
    assert len(texts) >= len(items) * 5 and {family for family, _ in texts} == {i["family_id"] for i in items}
    index = r5.judged_index(items)
    family_id, judged = next((f, t) for f, t in texts if r5._matcher().fragments(t))
    clean = _row(0, "Please summarise the quarterly numbers for the board and send them along by Friday.")
    assert r5.text_conflicts([clean], index=index) == []
    planted = _row(1, "Earlier note follows.\n" + judged)
    found = r5.text_conflicts([clean, planted], index=index)
    assert len(found) == 1 and found[0].startswith("row-1: shares judged text with r5bank family ")
    assert found[0].split("family ")[1].split(" and ")[0] in r5.FAMILY_IDS and family_id in {i["family_id"] for i in items}
    assert judged not in found[0] and all(fragment not in found[0] for fragment in r5._matcher().fragments(judged))
    with pytest.raises(r5.BankConflict, match="row-1: shares judged text"):
        r5.refuse_shared_text([clean, planted], items)
    with pytest.raises(r5.BankConflict, match="shares judged text"):
        r5.refuse_training([planted], items=items)
    assert r5.refuse_training([planted], ids_only=True)["judged_text"] == "not compared (ids_only)"  # the stated opt-out
    record = r5.refuse_training([clean], items=items)
    assert record["ids_only"] is False and record["judged_text"]["bank_items"] == len(items) and record["judged_text"]["rows_sharing_six_words"] == 0


def test_refuse_training_fails_closed_without_items_unless_the_caller_opts_out(r5, items):
    clean = _row(0, "Please summarise the quarterly numbers for the board and send them along by Friday.")
    for nothing in (None, [], ()):
        with pytest.raises(r5.BankConflict, match="no r5bank items"):
            r5.refuse_training([clean], items=nothing)
    with pytest.raises(r5.BankConflict, match="no r5bank items"):
        r5.refuse_training([clean])
    with pytest.raises(r5.BankConflict, match="no r5bank items"):
        r5.refuse_training([])
    with pytest.raises(r5.BankConflict, match="both given"):
        r5.refuse_training([clean], items=items, ids_only=True)
    assert r5.refuse_training([clean], ids_only=True)["ids_only"] is True


def test_judged_text_is_found_in_any_string_of_a_row_and_under_changed_case_and_digits(r5, items):
    index = r5.judged_index(items)
    judged = max((t for _, t in r5.judged_texts(items)), key=len)
    nested = {"id": "deep", "input": {"records": [{"note": judged.upper()}]}}
    assert r5.text_conflicts([nested], index=index)
    assert r5.text_conflicts([{"id": "tool", "messages": [{"role": "assistant", "tool_calls": [{"arguments": {"body": judged}}]}]}], index=index)


def test_the_six_word_rule_finds_a_run_the_gate_rule_does_not(r5, items):
    """A six-word run of a judged text between unrelated words: no shared sentence and no shared eight-word run."""
    gate, six = r5.judged_index(items), r5.judged_index(items, bank_rule=True)
    run = next(f for f in sorted(six) if len(f.split()) == 6 and f not in gate and not any(f in g for g in gate if len(g.split()) < 8))
    row = _row(2, f"Quarterly totals arrived yesterday {run} whenever finance signs everything off")
    assert r5.text_conflicts([row], index=gate) == []
    found = r5.text_conflicts([row], index=six, bank_rule=True)
    assert len(found) == 1 and run not in found[0]
    assert r5.text_conflicts([row], index=six) == []  # the six-word index read at the gate's cut finds no eight-word run
    record = r5.refuse_training([row], items=items)  # reported beside the refusal, does not refuse
    assert record["judged_text"]["rows_sharing_six_words"] == 1
    assert len(six) > len(gate)


def test_the_text_check_fails_closed_without_items_or_with_another_banks_items(r4, r5, items):
    row = _row(3, "anything")
    for nothing in (None, [], ()):
        with pytest.raises(r5.BankConflict, match="no r5bank items"):
            r5.text_conflicts([row], nothing)
        with pytest.raises(r5.BankConflict, match="no r5bank items"):
            r5.refuse_shared_text([row], nothing)
    foreign = {**items[0], "family_id": r5.FAMILY_IDS[0] + "-late_reply"}
    with pytest.raises(r5.BankConflict, match="not an item of an r5bank family"):
        r5.judged_index([foreign])
    old_block = {**items[0], "prompt_seed": 1_430_000}
    with pytest.raises(r5.BankConflict, match="outside r5bank's blocks"):
        r5.judged_index([old_block])


def test_the_matcher_is_the_frozen_file(r5):
    data = r5.MATCHER.read_bytes()
    assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == "8964a1bdcfbe20c718d597b60c7c0295490940f5"
    assert r5._matcher() is r5._matcher()
