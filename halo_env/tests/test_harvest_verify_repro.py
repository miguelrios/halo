"""BVERIFY-REPRO pinned against the composed screen (e10e06d), on the committed fixture results/bverify-repro/fixtures.json
(built by results/bverify-repro/repro.py):
- the oracle judge reproduces every model-free world exactly (the screen's run made no judge and no model call there,
  so no judge answer can change the result). All of these are screen fails, so this alone can't tell a verifier that
  fails everything;
- replaying the screen's own recorded judge answers reproduces every judged world exactly, passes and fails both. That
  is the pin on execution and checking; the oracle-vs-live rate on judged worlds is reported, never pinned.

Needs the screen's trajectories and the fixture (results/ is checked out), agentrun_bridge, halo_worlds and a Node the
bridge accepts; skipped otherwise."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from conftest import has_module

WORK = Path(__file__).resolve().parents[2]
REPRO = WORK / "results" / "bverify-repro"
MODEL_FREE_WORLDS = 137  # the fixture's count; a fixture that shrinks must change this line, visibly
JUDGED_WORLDS = 887
SCREEN_PASSES = 783  # all on judged worlds: every model-free world of the fixture is a screen fail
ITEMS = 256
SCREEN = "results/bakeoff/Qwen-Qwen3.8-27B/wf-composed-screen/emit-js_composed-judged__Qwen-Qwen3.8-27B__train0.trajectories.jsonl"


def _ready() -> str | None:
    if not (REPRO / "fixtures.json").is_file() or not (REPRO / "repro.py").is_file():
        return "no results/bverify-repro in this tree"
    if not (WORK / SCREEN).is_file():
        return "no composed-screen trajectories in this tree"
    if not has_module("agentrun_bridge") or not has_module("halo_worlds"):
        return "needs agentrun_bridge and halo_worlds"
    from agentrun_bridge import NodeNotFound, find_node

    try:
        find_node(download=False)
    except NodeNotFound:
        return "needs a Node the bridge accepts"
    return None


pytestmark = pytest.mark.skipif(_ready() is not None, reason=str(_ready()))


def _repro():
    spec = importlib.util.spec_from_file_location("bverify_repro", REPRO / "repro.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_fixture_is_the_one_the_rule_builds():
    repro = _repro()
    committed = json.loads((REPRO / "fixtures.json").read_text())
    assert repro.build_fixtures() == committed
    assert len(committed["items"]) == ITEMS
    worlds = [w for item in committed["items"] for w in item["worlds"]]
    assert sum(repro.kind_of(w) == "model_free" for w in worlds) == MODEL_FREE_WORLDS
    assert sum(repro.kind_of(w) == "judged" for w in worlds) == JUDGED_WORLDS
    assert sum(w["passed"] for w in worlds) == SCREEN_PASSES


def test_the_oracle_reproduces_every_model_free_world_of_the_screen():
    from halo_env import harvest_verify as hv

    repro = _repro()
    fixtures = json.loads((REPRO / "fixtures.json").read_text())
    replies = repro.replies_by_id()
    core = hv.make_core(worlds=repro.WORLDS)
    checked, wrong = 0, []
    for item in fixtures["items"]:
        free = {w["seed"]: w for w in item["worlds"] if repro.kind_of(w) == "model_free"}
        if not free:
            continue
        reply = replies[item["id"]]
        assert hashlib.sha256(reply.encode()).hexdigest() == item["reply_sha256"]
        seeds = [w["seed"] for w in item["worlds"]]
        out = hv.verify(reply, item["family_id"], item["prompt_seed"], seeds[:2], seeds[2:], judge=hv.OracleJudge(), core=core, heldout=hv.REFERENCE_NO_HOLDOUT)
        for world in out["worlds"]:
            if world["seed"] in free:
                checked += 1
                assert world.get("asked") == [], (item["id"], world["seed"])  # model-free in verify too: nothing asked
                if bool(world["passed"]) != free[world["seed"]]["passed"]:
                    wrong.append((item["id"], world["seed"], free[world["seed"]]["passed"], world["status"], world.get("failed_tests")))
    assert checked == MODEL_FREE_WORLDS and wrong == []


def test_replaying_the_screen_answers_reproduces_every_judged_world():
    from halo_env import harvest_verify as hv

    repro = _repro()
    fixtures = json.loads((REPRO / "fixtures.json").read_text())
    replies, recorded = repro.replies_by_id(), repro.recorded_judge_calls()
    core = hv.make_core(worlds=repro.WORLDS)
    checked, passes, wrong = 0, 0, []
    for item in fixtures["items"]:
        judged = {w["seed"]: w for w in item["worlds"] if repro.kind_of(w) == "judged"}
        if not judged:
            continue
        seeds = [w["seed"] for w in item["worlds"]]
        judge = repro.ReplayJudge(recorded)
        out = hv.verify(replies[item["id"]], item["family_id"], item["prompt_seed"], seeds[:2], seeds[2:], judge=judge, core=core, heldout=hv.REFERENCE_NO_HOLDOUT)
        assert sum(judge.missed.values()) == 0, item["id"]
        for world in out["worlds"]:
            if world["seed"] in judged:
                checked += 1
                passes += bool(world["passed"])
                if bool(world["passed"]) != judged[world["seed"]]["passed"]:
                    wrong.append((item["id"], world["seed"], judged[world["seed"]]["passed"], world["status"], world.get("failed_tests")))
    assert (checked, passes, wrong) == (JUDGED_WORLDS, SCREEN_PASSES, [])
