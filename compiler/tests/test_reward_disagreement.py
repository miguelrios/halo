"""compiler/reward_disagreement.py: the replay gate on recorded GRPO rollouts, and the summary's counting rules.

    PATH=<Node 24.22.3+>/bin:$PATH python -m pytest -q compiler/tests/test_reward_disagreement.py

The gate tests replay six real rollouts (fixtures/reward_disagreement_rows.json) through both executors with no judge.
Workflow mode must give back the reward training logged, and code mode the reward the pilot recorded. Among them:
- a nudged rollout (u-A-uL-A), which reproduces only under Halo's turn budget;
- the two compiler bugs at the pin: the for-of head TDZ (billing.client_statement) and the dropped `x.f.push()`
  (bookings.maintenance_closure).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

WORK = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(WORK / p) for p in ("halo_env", "worlds", "bridge")]
spec = importlib.util.spec_from_file_location("reward_disagreement", WORK / "compiler" / "reward_disagreement.py")
rd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rd)
ROWS = json.loads((Path(__file__).parent / "fixtures" / "reward_disagreement_rows.json").read_text())["rows"]


@pytest.fixture(scope="module")
def cores():
    from agentrun_bridge import _node

    try:
        _node.find_node(download=False)
    except _node.NodeNotFound as e:
        pytest.skip(f"the bridge needs Node: {e}")
    return rd.build_cores(argparse.Namespace(codemode_timeout=120.0))


@pytest.mark.parametrize("row", ROWS, ids=[f"{r['arm']}-{r['step']}-{r['pos']}-{r['family_id']}" for r in ROWS])
def test_the_replay_gives_back_the_logged_reward(row, cores):
    out = rd.replay(row, cores, "none")
    assert out["wf"]["reward"] == pytest.approx(row["logged"], abs=1e-6), out["wf"]
    assert out["cm"]["reward"] == pytest.approx(row["expect_cm"], abs=1e-6), out["cm"]


def test_the_nudged_rollout_reproduces_only_under_halos_turn_budget(cores):
    row = next(r for r in ROWS if r["kinds"] == ["u", "A", "uL", "A"] and r["logged"] == 0.05 and r["expect_cm"] == 0.05)
    from halo_env import lite

    samp = lite.Sampling(model="replay", temperature=0.0, top_p=1.0, max_tokens=1, extra_body={})
    base = {"id": "x", "family_id": row["family_id"], "split": "train", "prompt_seed": row["prompt_seed"],
            "unseen_seeds": row["unseen_seeds"], "prompt": row["prompt"]}
    rd._local.log, rd._local.judge = [], "none"
    client = rd.SequenceClient(row["replies"], rd.finishes_for(row["kinds"], len(row["replies"])))
    rec, _ = lite.compile_episode(cores["wf"], client, samp, base, max_turns=2, max_recoveries=1)
    assert client.exhausted  # lite's loop gives the cut-off a nudge and a repair turn, so it asks for a third reply


# --- the summary -------------------------------------------------------------------------------------------------------

def ep(step, pos, logged, wf, cm, judged=False, advantage=0.0, row="r"):
    side = lambda r: {"reward": r, "replies_used": 1, "stage": "ran", "unseen_passed": round((r - 0.1) / 0.225) if r >= 0.1 else 0,
                      "first_stage": "ran", "first_errors": [], "run_errors": []}
    return {"arm": "a", "step": step, "pos": pos, "row_id": row, "family_id": "f", "kinds": "u-A", "logged": logged,
            "advantage": advantage, "judged": judged, "wf": side(wf), "cm": side(cm), "cm_standin": False, "same_requests": None}


def test_gate_misses_are_counted_and_left_out_of_every_disagreement():
    eps = [ep(1, 0, 1.0, 1.0, 1.0), ep(1, 1, 0.0, 0.05, 1.0), ep(1, 2, 0.55, 0.55, 1.0)]
    s = rd.summarize(eps)
    assert s["gate"]["match"] == 2 and s["gate"]["mismatch"] == 1
    assert s["rollout_disagreement"]["unjudged"] == 2 and s["rollout_disagreement"]["differ"] == 1
    assert s["by_step_bucket"]["1-16"]["unjudged"] == 2


def test_the_floor_is_counted_with_and_without_it():
    s = rd.summarize([ep(20, 0, 0.05, 0.05, 0.1), ep(20, 1, 0.55, 0.55, 1.0), ep(20, 2, 1.0, 1.0, 0.775)])
    assert s["rollout_disagreement"]["differ"] == 3 and s["rollout_disagreement"]["cm_pays_more_floor_only"] == 1
    assert s["rollout_disagreement_without_floor"] == {"unjudged": 3, "differ": 2, "share": 0.6667, "cm_pays_more": 1,
                                                       "wf_pays_more": 1}
    assert s["by_step_bucket"]["17-32"]["differ_without_floor"] == 2


def test_judged_rollouts_are_never_pooled_with_unjudged_ones():
    s = rd.summarize([ep(1, 0, 1.0, 1.0, 1.0), ep(1, 1, 1.0, 1.0, 0.1, judged=True)])
    assert s["rollout_disagreement"]["unjudged"] == 1 and s["rollout_disagreement"]["differ"] == 0
    assert s["judged"]["rollouts"] == 1 and s["judged"]["replayed_wf_vs_replayed_cm_differ"] == 1


def test_advantage_reversals_are_counted_apart_from_groups_entering_the_gradient():
    # group A: all 1.0 under workflow mode, one rollout 0.1 under code mode -> 8 go 0 <-> nonzero, no reversal
    a = [ep(5, i, 1.0, 1.0, 0.1 if i == 0 else 1.0, row="A") for i in range(8)]
    # group B: [1, 1, 0.1 x 6] under workflow (mean 0.325); code mode lifts two 0.1s to 1.0 (mean 0.55):
    # the two lifted rollouts go - to +, and nothing else changes sign
    lw = [1.0, 1.0] + [0.1] * 6
    lc = [1.0, 1.0, 1.0, 1.0] + [0.1] * 4
    b = [ep(5, 10 + i, w, w, c, row="B", advantage=w - sum(lw) / 8) for i, (w, c) in enumerate(zip(lw, lc))]
    a = [{**e, "advantage": 0.0} for e in a]
    g = rd.summarize(a + b)["groups"]
    assert g["rollouts whose advantage goes 0 <-> nonzero"] == 8
    assert g["rollouts whose advantage sign reverses (+ <-> -)"] == 2 and g["groups with a reversal"] == 1
    assert g["degenerate wf=True cm=False"] == 1
    assert g["logged advantage sign == sign(r - group mean)"] == 2
