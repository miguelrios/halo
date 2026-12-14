"""recipe/brier_rows_repro.py and ``recipe/ba4.py rows``: the clean Brier rows rebuilt from the committed source, retention
file and guard ids.

CPU only, no model call; the full builds take about a minute in all. The live guards mode is not run here: it reads
the held-out bank manifests, which the published tree does not carry."""
import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

RECIPE = Path(__file__).resolve().parents[1]
WORK = RECIPE.parent

_spec = importlib.util.spec_from_file_location("ba4", RECIPE / "ba4.py")
ba4 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ba4
_spec.loader.exec_module(ba4)
repro = ba4.repro()

ROWS_SHA256 = "4cceb4a07082ef81aa0b0822cc60c3961cf5d2a49a9ff7be2af749a162c19622"


@pytest.fixture(scope="module")
def built():
    return repro.rebuild("manifest")


def test_the_manifest_mode_rebuilds_the_committed_rows_byte_for_byte(built):
    data, manifest, receipt = built
    assert hashlib.sha256(data).hexdigest() == ROWS_SHA256
    assert data == (WORK / "recipe/qwen3.8-27b/brier/v1.rows.jsonl").read_bytes()
    assert receipt["rows"]["training_rows"] == 2692
    assert receipt["rows"]["rotation_rows"] == 2415 and receipt["rows"]["retention_rows"] == 277
    assert receipt["manifest"]["differs"] == []
    assert receipt["model_calls"] == 0


def test_the_rebuilt_manifest_leaves_out_only_the_live_guard_fields(built):
    _, manifest, _ = built
    committed = json.loads((WORK / "recipe/qwen3.8-27b/brier/v1.rows-manifest.json").read_text())
    assert manifest["rows_sha256"] == committed["rows_sha256"] == ROWS_SHA256
    assert manifest["left_out"]["guard_ids"] == committed["left_out"]["guard_ids"]
    assert manifest["left_out"]["guard_by_check"] == {"committed_guard_ids": 597}
    assert repro.compare(manifest, committed, ()) == ["guards", "left_out.guard_by_check"]


def test_the_shipped_source_withholds_exactly_the_flagged_rows():
    """The shipped judge-labels is the original less every row the clean build left out (lead ruling, 2026-12-09):
    its 597 guard ids (the held-out-bank guards', the bank-text guard's and the defect guard's). The clean labels hold
    no yes/no row. None of them ships, and the counts make the original 1,191."""
    raw = (WORK / "worlds/judge_rows/judge-labels.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == repro.SHIPPED_SOURCE["sha256"] == "b6b0fe2d6a194f4714573ba251bf263e2931aa934c46c95e86315dfd4f373b79"
    ids = [json.loads(line)["id"] for line in raw.splitlines()]
    guard_ids = set(repro.committed_manifest()["left_out"]["guard_ids"])
    assert len(ids) == 594 and len(guard_ids) == 597
    assert repro.WITHHELD_YES_NO == ()
    assert not set(ids) & (guard_ids | set(repro.WITHHELD_YES_NO))
    assert repro.ORIGINAL_SOURCE["rows"] == 1191 == len(ids) + len(guard_ids)


def test_the_receipt_names_the_original_and_the_shipped_source(built):
    _, manifest, receipt = built
    assert manifest["source"]["sha256"] == "da9ff6aee2b1006665fc0ff44849ac51d5c7b1101808178ca3647048856c118f"
    assert receipt["source"]["shipped"]["sha256"].startswith("b6b0fe2d") and receipt["source"]["withheld_rows"] == 597


def test_a_freed_guard_id_refuses_because_its_row_is_withheld(monkeypatch):
    """The shipped source no longer carries the flagged rows, so a guard id can't be freed to put its item back: the
    withheld ids then no longer account for the original's rows."""
    committed = repro.committed_manifest()
    fewer = copy.deepcopy(committed)
    fewer["left_out"]["guard_ids"].pop(0)
    fewer["left_out"]["guard"] -= 1
    monkeypatch.setattr(repro, "committed_manifest", lambda path=None: fewer)
    with pytest.raises(repro.Refused, match="594 shipped rows and 596 withheld ids are not the original 1191"):
        repro.rebuild("manifest")


def test_a_guard_id_that_is_no_row_of_the_original_refuses(monkeypatch):
    committed = repro.committed_manifest()
    more = copy.deepcopy(committed)
    more["left_out"]["guard_ids"].append("judge/composed/not.a.family/0000/400000/answer")
    more["left_out"]["guard"] += 1
    monkeypatch.setattr(repro, "committed_manifest", lambda path=None: more)
    with pytest.raises(repro.Refused, match="594 shipped rows and 598 withheld ids are not the original 1191"):
        repro.rebuild("manifest")


def test_the_manifest_pin_refuses_other_bytes(tmp_path):
    raw = (WORK / "recipe/qwen3.8-27b/brier/v1.rows-manifest.json").read_bytes()
    assert repro.committed_manifest()["rows_sha256"] == ROWS_SHA256
    (tmp_path / "m.json").write_bytes(raw + b"\n")
    with pytest.raises(repro.Refused, match="is not sha256 84844faa"):
        repro.committed_manifest(tmp_path / "m.json")


def test_a_count_that_disagrees_with_the_ids_refuses():
    m = copy.deepcopy(repro.committed_manifest())
    m["left_out"]["guard"] += 1
    with pytest.raises(repro.Refused, match="guard count"):
        repro.ManifestGuards(m)


@pytest.mark.parametrize("row_id, item", [
    ("judge/composed/gen.a.b/1bdc8eec/400001/answer/r3", "judge/composed/gen.a.b/1bdc8eec/400001/answer"),
    ("judge/composed/gen.a.b/1bdc8eec/400001/answer", "judge/composed/gen.a.b/1bdc8eec/400001/answer"),
    ("judge/composed/gen.a.b/1bdc8eec/400001/r", "judge/composed/gen.a.b/1bdc8eec/400001/r"),
    ("judge/composed/gen.a.b/1bdc8eec/400001/rx", "judge/composed/gen.a.b/1bdc8eec/400001/rx"),
])
def test_a_rotation_row_maps_to_its_item(row_id, item):
    assert repro.ManifestGuards.item_id(row_id) == item


def test_ba4_rows_writes_the_pinned_bytes_and_exits_0(tmp_path, capsys):
    assert ba4.main(["rows", "--out", str(tmp_path / "rows")]) == 0
    data = (tmp_path / "rows" / "v1.rows.jsonl").read_bytes()
    assert hashlib.sha256(data).hexdigest() == ba4.BRIER_ROWS["sha256"] == ROWS_SHA256
    receipt = json.loads((tmp_path / "rows" / "receipt.json").read_text())
    assert receipt["ok"] and receipt["guards"]["mode"] == "manifest" and receipt["manifest"]["differs"] == []
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["ok"] is True


def test_ba4_rows_exits_1_when_the_rebuild_is_not_the_pin(tmp_path, monkeypatch):
    monkeypatch.setitem(ba4.BRIER_ROWS, "sha256", "0" * 64)  # a pin the rebuilt bytes are not
    assert ba4.main(["rows", "--out", str(tmp_path / "rows")]) == 1
    assert not json.loads((tmp_path / "rows" / "receipt.json").read_text())["ok"]


def test_verify_carries_the_rebuild(monkeypatch):
    """ba4.py verify's receipt holds the in-memory rebuild, and a rebuild off the pin fails verify."""
    monkeypatch.setattr(ba4, "split_ids", lambda root=ba4.ROOT: {"ok": True, "ran": False})
    r = ba4.verify(with_split=True)
    assert r["brier_rows_rebuild"]["ok"] and r["brier_rows_rebuild"]["sha256"] == ROWS_SHA256
    monkeypatch.setattr(ba4, "brier_rows_rebuild", lambda guards="manifest": (b"", {}, {"ok": False}))
    assert not ba4.verify(with_split=True)["ok"]


def test_the_withhold_script_makes_the_shipped_copy_from_the_original():
    """recipe/judge_labels_withhold.py on the original source gives the shipped bytes. The original sits at its
    committed path in the work repository; the fork does not ship it (fork-paths), so there this skips."""
    path = WORK / repro.ORIGINAL_SOURCE["path"]
    if not path.is_file():
        pytest.skip("the original judge-labels is not in this checkout")
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == repro.ORIGINAL_SOURCE["sha256"]

    class got:  # the original's bytes, as the old history read gave them
        stdout = raw
    spec = importlib.util.spec_from_file_location("judge_labels_withhold", RECIPE / "judge_labels_withhold.py")
    wh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wh)
    assert wh.withhold(got.stdout) == (WORK / "worlds/judge_rows/judge-labels.jsonl").read_bytes()
    with pytest.raises(SystemExit, match="the source is not sha256 da9ff6ae"):
        wh.withhold(got.stdout + b"\n")
