"""The host's half of a call node (result schemas by tool name) and the gold-derived SFT targets."""

from __future__ import annotations

import copy
import json

import pytest

from conftest import has_module
from halo_env import backends, fakes

RETURNS = {"get_order": {"type": "object", "properties": {"total": {"type": "number"}}}, "refund_order": None}


def workflow(*calls: dict, schemas: dict | None = None) -> dict:
    return {
        "v": 2,
        "name": "t",
        "schemas": {"Input": {"type": "object"}, "Output": {"type": "object"}, **(schemas or {})},
        "input": {"schemaId": "Input"},
        "output": {"schemaId": "Output", "path": "r"},
        "root": {"node": "chain", "steps": list(calls)},
    }


def call(tool: str, **extra) -> dict:
    return {"node": "call", "label": tool, "via": "tool", "tool": tool, "args": {}, "as": tool, **extra}


def test_a_call_without_out_gets_the_tools_result_schema_and_a_deadline():
    wf = workflow(call("get_order"))
    out = backends.attach_result_schemas(wf, RETURNS)
    node = out["root"]["steps"][0]
    assert node["out"] == "R_get_order" and node["deadline_s"] == backends.DEFAULT_DEADLINE_S
    assert out["schemas"]["R_get_order"] == RETURNS["get_order"]
    assert "out" not in wf["root"]["steps"][0] and "R_get_order" not in wf["schemas"]  # the input is not touched


def test_what_the_workflow_wrote_itself_is_kept():
    mine = {"type": "object", "properties": {"total": {"type": "integer"}}}
    wf = workflow(call("get_order", out="Mine", deadline_s=5), call("get_order", label="again"), schemas={"Mine": mine, "R_get_order": mine})
    out = backends.attach_result_schemas(wf, RETURNS)
    first, second = out["root"]["steps"]
    assert (first["out"], first["deadline_s"]) == ("Mine", 5)
    assert second["out"] == "R_get_order" and out["schemas"]["R_get_order"] == mine


def test_unknown_tools_and_tools_without_a_result_schema_are_left_for_the_validator():
    wf = workflow(call("refund_order"), call("invented_tool"))
    out = backends.attach_result_schemas(wf, RETURNS)
    assert all("out" not in n for n in out["root"]["steps"])
    assert fakes.structural_errors(out)  # the validator still refuses it


def test_non_workflows_pass_through():
    for value in (None, [], "x", {"v": 2}, {"root": {}, "schemas": []}):
        assert backends.attach_result_schemas(value, RETURNS) == value


def test_attach_is_idempotent_and_strip_inverts_it():
    wf = workflow(call("get_order"), {"node": "map", "label": "each", "itemsPath": "xs", "as": "ys", "body": call("get_order", label="inner")})
    once = backends.attach_result_schemas(wf, RETURNS)
    assert backends.attach_result_schemas(once, RETURNS) == once
    stripped = backends.strip_result_schemas(once, RETURNS)
    assert "R_get_order" not in stripped["schemas"]
    assert backends.attach_result_schemas(stripped, RETURNS) == once


def test_strip_keeps_a_result_schema_that_differs_from_the_tools():
    edited = {"type": "object"}
    wf = workflow(call("get_order", out="R_get_order", deadline_s=10), schemas={"R_get_order": edited})
    assert backends.strip_result_schemas(wf, RETURNS) == wf


# --- gold-derived SFT rows ----------------------------------------------------------------------------------------

needs_gold = pytest.mark.skipif(not has_module("halo_worlds"), reason="halo_worlds not importable")


@needs_gold
def test_sft_rows_cover_train_families_only_and_round_trip():
    import halo_worlds

    from halo_env.prompt import COMPILE_SYSTEM_PROMPT
    from halo_env.sft_data import build_sft_rows, default_gold_dir

    gold_dir = default_gold_dir(halo_worlds)
    if not gold_dir.is_dir():
        pytest.skip("no gold workflows beside halo_worlds")
    rows = build_sft_rows(halo_worlds, gold_dir, 2)
    train = {f.id for f in halo_worlds.families("train")}
    assert {r["family_id"] for r in rows} <= train and len(rows) == 2 * len({r["family_id"] for r in rows})
    for row in rows:
        system, user, assistant = row["messages"]
        assert system["content"] == COMPILE_SYSTEM_PROMPT and user["role"] == "user"
        target = json.loads(assistant["content"])
        assert not any(sid.startswith(backends.RESULT_SCHEMA_PREFIX) for sid in target["schemas"])
        family = halo_worlds.get(row["family_id"])
        gold = json.loads((gold_dir / f"{family.id}.json").read_text())
        returns = {t.name: t.returns for t in family.tools}
        assert backends.attach_result_schemas(target, returns) == gold


@needs_gold
def test_sft_refuses_a_target_that_would_not_round_trip(tmp_path):
    import halo_worlds

    from halo_env.sft_data import compact_target, default_gold_dir

    gold_dir = default_gold_dir(halo_worlds)
    if not gold_dir.is_dir():
        pytest.skip("no gold workflows beside halo_worlds")
    family = halo_worlds.get("orders.cancel_unshipped")
    gold = json.loads((gold_dir / f"{family.id}.json").read_text())
    broken = copy.deepcopy(gold)
    for node in broken["root"]["steps"]:
        if node.get("node") == "call":
            del node["deadline_s"]  # attach would add the default, not restore this
    with pytest.raises(ValueError, match="round-trip"):
        compact_target(family, broken)


def test_label_plan_lists_node_labels_in_order():
    from halo_env.sft_data import label_plan

    wf = workflow(call("get_order"), {"node": "code", "label": "decide", "code": "(s) => ({})", "as": "d"})
    assert label_plan(wf) == "Plan: get_order; decide."


@needs_gold
def test_gptoss_rows_carry_a_plan_and_an_effort():
    import halo_worlds

    from halo_env.sft_data import build_sft_rows, default_gold_dir

    gold_dir = default_gold_dir(halo_worlds)
    if not gold_dir.is_dir():
        pytest.skip("no gold workflows beside halo_worlds")
    row = build_sft_rows(halo_worlds, gold_dir, 1, thinking="plan", reasoning_effort="low")[0]
    assert row["reasoning_effort"] == "low" and row["messages"][2]["thinking"].startswith("Plan: ")
    with pytest.raises(ValueError):
        build_sft_rows(halo_worlds, gold_dir, 1, thinking="free")
