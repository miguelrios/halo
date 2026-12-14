"""The branch bmin_select reads from a run's recorded effects against the branch the harvest builder says the world
requires, on stored first replies of the composed screen (block 0, model-free: the program oracle answers).

Counts only; no per-item outcome is kept. The sample is fixed by rule: in the screen file's order, the first 8 replies
per app that the screen solved, on the 54 families the harvest allows; each on its four unseen worlds. On every world
the checker passes under the oracle, the two branches must agree. The old reading (any accepted write call is an
action) disagrees on 18 of those worlds, where a call the world accepts leaves every table as it was; that count is
pinned too, so a change to the ledger or to ``branch`` cannot bring it back unseen.

Needs the composed-screen trajectories (not in every tree), agentrun_bridge, halo_worlds and a Node; skips otherwise.
"""

from __future__ import annotations

import collections
import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

from conftest import has_module

WORK = Path(__file__).resolve().parents[2]
SCREEN = WORK / "results/bakeoff/Qwen-Qwen3.8-27B/wf-composed-screen/emit-js_composed-judged__Qwen-Qwen3.8-27B__train0.trajectories.jsonl"
SCREEN_SHA256 = "0c4c22c8d3db919632a19f508014c66ecb9a64cb837a68995aa2d5358763806a"
BUILDER = WORK / "results" / "r4harvest" / "build_r4harvest.py"
PER_APP = 8


def _ready() -> str | None:
    if not SCREEN.is_file() or not BUILDER.is_file():
        return "no composed-screen trajectories or harvest builder in this tree"
    if not has_module("agentrun_bridge") or not has_module("halo_worlds"):
        return "needs agentrun_bridge and halo_worlds"
    from agentrun_bridge import NodeNotFound, find_node

    try:
        find_node(download=False)
    except NodeNotFound:
        return "needs a Node the bridge accepts"
    return None


pytestmark = pytest.mark.skipif(_ready() is not None, reason=_ready() or "")


def test_the_branch_from_effects_is_the_branch_the_world_requires_on_every_oracle_passing_world():
    from halo_env import bmin_select as sel
    from halo_env import bmin_verify as bv
    from halo_env import harvest_verify as hv
    from halo_env import wraprate

    assert hashlib.sha256(SCREEN.read_bytes()).hexdigest() == SCREEN_SHA256
    spec = importlib.util.spec_from_file_location("build_r4harvest", BUILDER)
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_r4harvest"] = module
    spec.loader.exec_module(module)
    builder = module.Builder()
    allowed = {f.id: f for fams in builder.families.values() for f in fams}
    _, trajectories = wraprate.load(SCREEN)
    core = hv.make_core(worlds=module.WORLDS_SPEC)
    replies: collections.Counter = collections.Counter()
    passing: collections.Counter = collections.Counter()
    disagree = ledger_disagree = other = 0
    for t in trajectories:
        family = allowed.get(t["family_id"])
        if family is None or not (t["record"].get("first_reply") or {}).get("solved") or replies[family.app] >= PER_APP:
            continue
        replies[family.app] += 1
        _, reply = bv.first_reply(t)
        unseen = t["record"]["unseen_seeds"]
        out = hv.verify(reply, family.id, t["record"]["prompt_seed"], unseen[:2], unseen[2:], judge=hv.OracleJudge(), core=core)
        for w in out["worlds"]:
            if not w.get("passed"):
                other += 1
                continue
            want = builder.kind(family, w["seed"])
            passing[want] += 1
            disagree += sel.branch(w) != want
            ledger_disagree += ("hand_over" if w["handover"] else "act" if w["writes"] else "no_action") != want
    assert dict(replies) == {app: PER_APP for app in builder.families} and len(replies) == 6
    assert dict(passing) == {"act": 93, "hand_over": 71, "no_action": 21} and other == 7  # 185 passing worlds of 192
    assert disagree == 0
    assert ledger_disagree == 18  # accepted calls that change nothing, all on worlds that require no action
