"""The submitted eval_data (lead G-R1, 12-02; GRADERPATH gap 6): the held-out eval's items only. Train-family items
sit at Jaccard >= 0.8 to training rows and dev items are the climb's guardrail, so the export refuses either, whatever
a row says its split is: the split comes from the worlds, not from the row."""

from __future__ import annotations

import hashlib
import json

import pytest

from conftest import has_module

pytestmark = pytest.mark.skipif(not has_module("halo_worlds"), reason="needs halo_worlds")


@pytest.fixture(scope="module")
def worlds():
    from halo_env import backends

    return backends.load_worlds("halo_worlds")


def _row(worlds, split):
    from halo_env import dataset

    rows, _ = dataset.eval_rows(worlds, [split], 1, seed=0, k_unseen=4)
    return rows[0]


@pytest.mark.parametrize("split", ["train", "dev"])
def test_a_train_or_dev_family_item_is_refused_even_when_it_claims_held_out(worlds, split):
    from halo_env import eval_data

    held = _row(worlds, "heldout_family")
    other = {**_row(worlds, split), "split": "heldout_family"}  # a row that lies about its split
    assert eval_data.guard_heldout_only([held], worlds) is None
    with pytest.raises(SystemExit, match=f"eval_data holds held-out families only: 1 item.*{other['family_id']}"):
        eval_data.guard_heldout_only([held, other], worlds)


def test_the_export_is_the_specs_held_out_eval_item_for_item(worlds, tmp_path):
    from halo_env import eval_data

    spec = json.loads(eval_data.SPEC.read_text())
    out = eval_data.export(spec, worlds, tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "eval_data.jsonl").read_text().splitlines()]
    # the submitted eval runs in workflow mode (HILLCLIMB 4ffe494): the export names that executor and its spec eval
    assert (out["eval"], out["executor"]) == ("heldout_wf", "workflow") == ("heldout_wf", spec["evals"]["heldout_wf"]["executor"])
    assert json.loads((tmp_path / "eval_data.json").read_text())["argv"] == spec["evals"]["heldout_wf"]["argv"]
    want = spec["evals"]["heldout_wf"]["items"]
    assert len(rows) == len(want) == out["items"] == 111
    assert [r["id"] for r in rows] == [i["id"] for i in want]
    assert all(hashlib.sha256(r["user_prompt"].encode()).hexdigest() == i["user_prompt_sha256"] for r, i in zip(rows, want))
    assert {r["split"] for r in rows} == {"heldout_family"}
    assert out["items_sha256"] == spec["evals"]["heldout_wf"]["items_sha256"]
    assert hashlib.sha256(out["system_prompt"].encode()).hexdigest() == spec["evals"]["heldout_wf"]["system_prompt_sha256"]


def test_the_export_refuses_an_eval_that_is_not_the_held_out_one(worlds, tmp_path):
    from halo_env import eval_data

    spec = json.loads(eval_data.SPEC.read_text())
    swapped = {**spec, "evals": {**spec["evals"], "heldout_wf": spec["evals"]["dev400_wf"]}}
    with pytest.raises(SystemExit, match="held-out families only"):
        eval_data.export(swapped, worlds, tmp_path)
    assert not (tmp_path / "eval_data.jsonl").exists()


@pytest.mark.parametrize("tamper", ["items_sha256", "user_prompt_sha256"])
def test_the_export_refuses_items_that_differ_from_spec_json(worlds, tmp_path, tamper):
    from halo_env import eval_data

    spec = json.loads(eval_data.SPEC.read_text())
    held = spec["evals"]["heldout_wf"]
    if tamper == "items_sha256":
        held["items_sha256"] = "0" * 64
    else:
        held["items"][7]["user_prompt_sha256"] = "0" * 64
    with pytest.raises(SystemExit, match="items differ from spec.json"):
        eval_data.export(spec, worlds, tmp_path)
    assert not (tmp_path / "eval_data.jsonl").exists()


def test_the_export_sets_up_codemode_when_halo_node_is_unset(monkeypatch):
    """A clean checkout has no HALO_NODE and no pi-codemode; the codemode core needs both even to render prompts."""
    from halo_env import eval_command, eval_data

    calls = []
    fake = {"HALO_NODE": "/opt/node", "AGENTRUN_NODE": "/opt/node"}
    monkeypatch.setattr(eval_command, "setup_node", lambda: calls.append(1) or dict(fake))
    for key in fake:  # _ensure_codemode writes these into os.environ itself. An empty value reads as unset there, and
        monkeypatch.setenv(key, "")  # unlike delenv on a missing key, setenv is always undone at teardown.
    eval_data._ensure_codemode()
    assert calls == [1] and eval_data.os.environ["HALO_NODE"] == "/opt/node"
    monkeypatch.setenv("HALO_NODE", "/given/node")
    eval_data._ensure_codemode()
    assert eval_data.os.environ["HALO_NODE"] == "/given/node"
