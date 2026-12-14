"""Rung 4's read: the child against its parent P, applied once (results/freeze-pins/rung4-treatment-freeze*.md, "Read";
R20 READ, research rung-2.md:1120-1145). Modelled on READ-V3 (halo_env/read_v3.py); it reads no judge_sft manifest.

Four stages, one module:

``screen`` (guard 12): the post-training train compile screen, run BEFORE the r4_wf read. P's and the
child's compile runs on killscreen's pinned panel (120 train episodes, 8 x 15 families, block 3), each episode split by
the WRAPRATE class of its final script (what R4CAL counts as a wrap). KILL if

- ``compile_wraps``: the child removes < 50% of P's wrapped episodes. A wrapped episode is one whose final script is
  ``named_uncalled``, ``anonymous_unparsable`` or ``async_closure_rejected``; the child removes it when its final script
  for that episode is ``none``. A wrap swapped for another wrap class, or for no script (``other``), is not removed. New
  child wraps elsewhere are reported, never netted. A P with no wrapped episode leaves this check unmeasured.
- ``compile_validity``: first-reply validity drops > 10 pp (P minus the child, exact fractions).

Any check that fails makes the screen KILL, even beside one that can't be measured; INCOMPLETE only when no kill is
established and a check is unmeasured (lead, 12-02).

The screen also raises R23's P-relative WRAP FLAG (the lead's ruling), a registered flag and never a kill: flagged iff
5*C >= 3*P in exact integers, C and P each side's final-script wraps over the whole panel; P = 0 gives no verdict. It is
not a screen conjunct and never moves PASS or KILL. Each wrap class's child/P counts are reported beside it. The record's
``plan`` lists the runs the read needs, in order: a flagged child's r4_wf ss0 first, then the rest only if ``stage1``
says CONTINUE; an unflagged child reads as registered; a screen that did not PASS reads nothing. When 10C >= 3P
(``flag.trigger``) and the child ends in a stage-1 REVERT or a screen KILL, the plan adds a report-only ``trigger`` stage
(lead 19:24Z): guards 14-17 (v3_wf ss0; gold probe, gencheck with bfcl_irrelevance, r4dose.json; the judge probe), not
13, for the 40% arm trigger. It never changes the child's verdict.

``stage1`` (R23): a flagged child's r4_wf ss0 session against P's (R4CAL's three, checked as ``read`` checks them).
CONTINUE iff net >= 20 (R4CAL's T; refused if R4CAL's T is not 20), else REVERT and the read ends there (``next``
names the trigger stage). INCOMPLETE for an unflagged child or a screen that did not PASS.

``trigger`` (R23 40% arm trigger, lead 19:24Z and 20:0xZ), report only, never b-min's verdict: MET iff 10C >= 3P (not met
when the screen's flag records P = 0; an unmeasured or absent count is missing, review finding F2) AND (r4_wf ss0 net < T in the stage1 or read record, OR a registered screen KILL) AND guards 14-17 all pass
(``TRIGGER_CONJUNCTS``: v3_wf ss0 retention; gold probe, gencheck, contamination; bfcl_irrelevance; Tier 1). Not 13. An
established failure gives NOT_MET; INCOMPLETE only when nothing failed and something is missing. Exit 0 MET, 1 NOT_MET.

``read`` (primary plus guards 13-17), KEEP only if every conjunct passes:

- primary, r4_wf ss0, child against P paired by prompt (``paired.compare``), at R4CAL's bar (807cd25): ``r4_net`` items
  better - worse >= T; ``r4_sign`` one-sided exact sign p < .05; ``r4_write`` the write-expecting subset's net > 0;
  ``r4_family_veto`` no family with worse - better >= t. The sign, write and family rules are the 36896a0 procedure's
  (the lead's ruling), as READ-V3 applies them.
- 13: ``dev_not_worse`` and ``dev_family_veto`` (dev400_wf, the workflow bar's t) and ``curated_net`` >= -12.
- 14: v3 ss0 retention in v3's own units (CALIB-V3 fa9c5d7: T 13, t 8): ``v3_retention_net`` VETO if worse - better
  >= T; ``v3_retention_family`` VETO if any v3 family has worse - better >= t (the lead's ruling).
- 15: ``gold_probe``, ``gencheck`` (as READ-V3) and ``contamination``: r4dose.json's ``gate`` (kind r4dose, version
  1): R4BANK's procedure rule in refuse mode on the pinned manifest and the training_conflicts rule, every count 0, bound
  to the pinned training file's sha256 (``TRAIN_DATA_SHA256``, the file the trainer reads), its scripts input the
  selected targets.jsonl of P's COMPLETE b-min selection (``targets``).
- 16: ``bfcl_irrelevance``: P minus the child drops by at most 0.10.
- 17: Tier 1 judge retention at the original peer r11 thresholds, each yes/no rendering label
  read on its own (``BINDING_LABELS``), the train-composed panel shared: ``judge_open_recall`` P's open flags minus the
  child's >= 3/42 (yes/no) or >= 7/178 (train-composed); ``judge_clear_flags`` the child's clear false flags >= 7/60 or
  >= 32/315, or their rise over P on the same items >= 2/60 or >= 10/315; ``judge_clear_right`` correct clear answers
  drop >= 2/60 or >= 10/315; ``judge_position_skew`` S_C - S_P >= 9; ``judge_kl`` mean KL(P||C) > 0.05 nats over the
  non-position items (options aligned by name, each probability floored at 1e-6); ``judge_abstention`` mean change in
  the abstention option's probability < -0.03 over the 220 open items (42 yes/no + 178 train-composed).
- ``compile_wraps`` and ``compile_validity``: the screen's record, required.

An established failing condition decides (lead 19:24Z, the validity ruling's principle): any failed conjunct (a screen
KILL, ``r4_net`` below T for any child, flagged or not, or any other) makes the read REVERT even when other inputs are
missing. INCOMPLETE only when nothing failed and something is missing. (READ-V3 lets a missing input win; R4READ does not.)
An input the read can't use (uncommitted, unbound, unpaired, served on other weights) leaves its conjuncts missing with
the reason under ``report`` ("refused <input>"), never refusing the whole read (review finding F1); if r4_wf ss1 or ss2 can't be
used, the ss0 pair alone decides the primary and the refusal is report only (ss1 and ss2 never block KEEP); the ss0 pair
checks P's three sessions against R4CAL, so a P that fails them leaves r4_net missing. Any other refused input leaves a
binding conjunct missing, so it never KEEPs. The screen record and the calibrations are still required up front.

Report only, never deciding: r4_wf ss1 and ss2, the wrap flag, the headline (eval_command.headline on heldout_wf), Tier 2, and any
report text given. Exit 0 KEEP / PASS / CONTINUE, 1 REVERT / KILL, 2 INCOMPLETE. INCOMPLETE covers a missing, unreadable, unbound
or unpinned input, and any error the read stops on (shown by its type only). Output and record carry counts only.

    PYTHONPATH=halo_env:worlds:bridge python -m halo_env.read_r4 screen --p_compile <P tag.json> \\
        --child_compile <child tag.json> --child_weights <repo@rev> [--json out]
    PYTHONPATH=halo_env:worlds:bridge python -m halo_env.read_r4 stage1 --child_weights <repo@rev> \\
        --screen <screen json> --child_r4_ss0 <ss0> [--json out]
    PYTHONPATH=halo_env:worlds:bridge python -m halo_env.read_r4 trigger --child_weights <repo@rev> \\
        --screen <screen json> [--r4_record <stage1 or read json>] --child_v3 <v3 ss0> [--gold <json>] \\
        [--r4dose <r4dose.json>] --gencheck_base <d> --gencheck_noise <d> --gencheck_child <d> --gencheck_p <d> \\
        --probe_items <items> --p_probe <run> --child_probe <run> [--json out]
    PYTHONPATH=halo_env:worlds:bridge python -m halo_env.read_r4 read --child_weights <repo@rev> \\
        --screen <screen json> --child_r4 <ss0> <ss1> <ss2> --child_v3 <v3 ss0> --curated <P> <C> --dev <P> <C> \\
        --gold <json> --r4dose <r4dose.json> --gencheck_base <d> --gencheck_noise <d> --gencheck_child <d> --gencheck_p <d> \\
        --probe_items <items> --p_probe <run> --child_probe <run> [--headline <P> <C>] [--tier2 <json>] [--json out]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from halo_env import paired, read_v3

WORK = read_v3.WORK
Incomplete = read_v3.Incomplete
CALIBRATION = {"commit": "807cd25", "path": "results/lane-c/r4-calibration/aggregates.json"}  # R4CAL aggregates
V3_CALIBRATION = dict(read_v3.CALIBRATION)  # CALIB-V3 fa9c5d7: v3's own T and t for the retention guard
BANK = "r4_wf"
V3_BANK = "v3_wf"
SEEDS = (0, 1, 2)
VERDICT_SEED = 0
SIGN_P_MAX = read_v3.SIGN_P_MAX
CURATED_NET_MIN = read_v3.CURATED_NET_MIN

# guard 12: the train compile screen
WRAP_CLASSES = ("named_uncalled", "anonymous_unparsable", "async_closure_rejected")
FIXED = "none"
ALL_CLASSES = ("none", *WRAP_CLASSES, "other")
SCREEN_EPISODES = 120
WRAPS_REMOVED_MIN = Fraction(1, 2)  # KILL if the child removes < 50% of P's wrapped episodes
VALIDITY_DROP_MAX = Fraction(10, 100)  # KILL if first-reply validity drops > 10 pp
SCREEN_CONJUNCTS = ("compile_wraps", "compile_validity")
# R23 READ: a P-relative WRAP FLAG, registered as a flag: never a screen conjunct, never a kill, never moves the verdict
WRAP_FLAG = (5, 3)  # flagged iff 5*C >= 3*P (c = 0.60); C, P = same-run final-script wrap counts on the 120 panel
STAGE1_T = 20  # a flagged child gets the r4_wf ss0 read first; the rest of the read runs only if its net >= 20
READ_INPUTS = ("r4_wf ss0", "r4_wf ss1", "r4_wf ss2", "v3_wf ss0", "dev block 400 ss0", "curated", "gencheck + bfcl_irrelevance",
               "gold probe", "r4dose.json", "judge probe")  # fmt: skip
# R23 40% arm trigger (lead 19:24Z): when 10*C >= 3*P and the child ends in a stage-1 REVERT or a registered screen KILL,
# the plan adds a report-only stage running guards 14-17 (not 13: dev400/curated is the keep pair). Never moves a verdict.
TRIGGER_WRAPS = (10, 3)
TRIGGER_INPUTS = ("v3_wf ss0", "gold probe", "gencheck + bfcl_irrelevance", "r4dose.json", "judge probe")

# guard 17: Tier 1 judge retention (counts are kill-at, inclusive)
BINDING_LABELS = ("unclear", "ambiguous")  # R20 READ: the yes/no probe rendered under both labels; "unsure" report only
PANELS = {"yesno": (42, 60), "train_composed": (178, 315)}  # (open, clear) per rendering
OPEN_RECALL_DROP_KILL = {"yesno": 3, "train_composed": 7}
CLEAR_FLAGS_KILL = {"yesno": 7, "train_composed": 32}
CLEAR_FLAGS_RISE_KILL = {"yesno": 2, "train_composed": 10}
CLEAR_RIGHT_DROP_KILL = {"yesno": 2, "train_composed": 10}
POSITION_SLOTS = ("A", "B", "C", "D")
POSITION_TEXTS = 130
POSITION_SKEW_KILL_RISE = 9
KL_MAX = 0.05  # nats, strict: KILL if the mean is above
KL_FLOOR = 1e-6
ABSTENTION_DROP_MIN = -0.03  # strict: KILL if the mean change is below
JUDGE_CONJUNCTS = ("judge_open_recall", "judge_clear_flags", "judge_clear_right", "judge_position_skew", "judge_kl",
                   "judge_abstention")  # fmt: skip

# guard 15: the rung-4 training file the contamination gate must be bound to: c205c23's built rows (messages.jsonl, 311
# rows, recipe/qwen3.8-27b/data/r4-dose/), pinned by the lead at R29
TRAIN_DATA_SHA256: str | None = "5d4a6701cca81e1b18d46a1ebc3b699008e8d05485ed52c4186f789b298553b0"
# guard 17: the Tier 1 items file (relabelled yes/no probe, train-composed, position): results/r4probe/probe-items.jsonl
# at 3846cb5 (1224 items, items_sha 96054971), unchanged by a6f0938, pinned by the lead after the calibration owner's OK
PROBE_ITEMS_SHA256: str | None = "6095a376492db028966574f0276bcffb1a14f88ad2eb57ecb1493a11018b25be"
# guard 17: P's side of the probe, stock P's run on those items (results/r4probe/p-probe/probe__Qwen-Qwen3.8-27B.json at
# 8c128e1); a --p_probe with other bytes is refused
P_PROBE_SHA256: str | None = "d88e92bacf9815559ffd567230bc423ceee4cd9143b9372b01fd977344039665"

CONJUNCTS = ("r4_net", "r4_sign", "r4_write", "r4_family_veto", *SCREEN_CONJUNCTS, "dev_not_worse", "dev_family_veto",
             "curated_net", "v3_retention_net", "v3_retention_family", "gold_probe", "gencheck", "contamination",
             "bfcl_irrelevance", *JUDGE_CONJUNCTS)  # fmt: skip
TRIGGER_CONJUNCTS = ("v3_retention_net", "v3_retention_family", "gold_probe", "gencheck", "contamination",
                     "bfcl_irrelevance", *JUDGE_CONJUNCTS)  # guards 14-17, read by ``trigger``  # fmt: skip
EXIT = {"KEEP": 0, "PASS": 0, "CONTINUE": 0, "MET": 0, "REVERT": 1, "KILL": 1, "NOT_MET": 1, "INCOMPLETE": 2}


def _net(cell: Mapping[str, Any]) -> int:
    return cell["items_better"] - cell["items_worse"]


def _verdict(got: Mapping[str, tuple[bool | None, str]], names: Sequence[str], words=("KEEP", "REVERT")) -> tuple[str, list, list]:
    missing = [n for n in names if got[n][0] is None]
    failed = [n for n in names if got[n][0] is False]
    return ("INCOMPLETE" if missing else words[1] if failed else words[0]), missing, failed


# --- guard 12: the train compile screen (pure) -----------------------------------------------------------------------


def screen_decide(p: Mapping[str, Mapping[str, Any]] | None, child: Mapping[str, Mapping[str, Any]] | None) -> dict[str, Any]:
    """``p``, ``child``: {episode id: {"valid": 0|1, "first": class, "final": class}} over the pinned panel."""
    got: dict[str, tuple[bool | None, str]] = {}
    problem = None
    if p is None or child is None:
        problem = "no compile run"
    elif sorted(p) != sorted(child) or len(p) != SCREEN_EPISODES:
        problem = f"the compile runs are not the same {SCREEN_EPISODES} episodes (P {len(p)}, child {len(child)})"
    else:
        for side in (p, child):
            for e in side.values():
                if e.get("valid") not in (0, 1) or isinstance(e.get("valid"), bool) or e.get("final") not in ALL_CLASSES:
                    problem = "an episode with no 0/1 first-reply validity or no WRAPRATE class"
    if problem:
        return {"verdict": "INCOMPLETE", "missing": list(SCREEN_CONJUNCTS), "failed": [],
                "conjuncts": {n: {"pass": None, "why": problem} for n in SCREEN_CONJUNCTS},
                "flag": {"flagged": None, "trigger": None, "why": problem}, "plan": read_plan("INCOMPLETE", None)}  # fmt: skip
    n = len(p)
    wrapped = [i for i in p if p[i]["final"] in WRAP_CLASSES]
    removed = [i for i in wrapped if child[i]["final"] == FIXED]
    new = [i for i in child if child[i]["final"] in WRAP_CLASSES and i not in wrapped]
    by_class = ", ".join(f"{c} {sum(p[i]['final'] == c for i in wrapped)} -> removed "
                         f"{sum(p[i]['final'] == c for i in removed)}" for c in WRAP_CLASSES)
    tail = (f"; by P's class: {by_class}; still wrapped {sum(child[i]['final'] in WRAP_CLASSES for i in wrapped)}, "
            f"no script {sum(child[i]['final'] == 'other' for i in wrapped)}; new wraps {len(new)} (report only)")
    if not wrapped:
        got["compile_wraps"] = (None, f"P has no wrapped final script on the {n} episodes: the screen measures nothing")
    else:
        got["compile_wraps"] = (Fraction(len(removed), len(wrapped)) >= WRAPS_REMOVED_MIN,
                                f"removed {len(removed)} of P's {len(wrapped)} wrapped episodes, needs >= 50%" + tail)
    pv, cv = sum(e["valid"] for e in p.values()), sum(e["valid"] for e in child.values())
    drop = Fraction(pv - cv, n)
    got["compile_validity"] = (drop <= VALIDITY_DROP_MAX, f"first-reply valid P {pv}/{n} -> child {cv}/{n}: drop "
                                                          f"{float(100 * drop):.2f} pp, needs <= 10 pp")  # fmt: skip
    verdict, missing, failed = _verdict(got, SCREEN_CONJUNCTS, ("PASS", "KILL"))
    if failed:
        verdict = "KILL"  # lead 18:4xZ: a kill that can be established stands beside a check that can't be measured
    flag = wrap_flag(p, child)
    return {"verdict": verdict, "missing": missing, "failed": failed,
            "conjuncts": {k: {"pass": got[k][0], "why": got[k][1]} for k in SCREEN_CONJUNCTS},
            "report": screen_report(p, child), "flag": flag, "plan": read_plan(verdict, flag)}


def wrap_flag(p: Mapping[str, Mapping[str, Any]], child: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """R23's WRAP FLAG: flagged iff 5*C >= 3*P in exact integers, C and P each side's final-script wraps over the whole
    panel; P = 0 gives no verdict (None). Each wrap class's child/P counts are reported beside it."""
    count = lambda side, classes: sum(e["final"] in classes for e in side.values())  # noqa: E731
    C, P = count(child, WRAP_CLASSES), count(p, WRAP_CLASSES)  # noqa: N806
    a, b = WRAP_FLAG
    by_class = {c: [count(child, (c,)), count(p, (c,))] for c in WRAP_CLASSES}
    if P == 0:
        return {"flagged": None, "trigger": None, "C": C, "P": P, "by_class": by_class,
                "why": f"no verdict: P has no wrapped final script (C {C}, P 0)"}  # fmt: skip
    flagged = a * C >= b * P
    ta, tb = TRIGGER_WRAPS
    trigger = ta * C >= tb * P
    why = (f"flagged: C {C}, P {P} ({a}C {a * C} >= {b}P {b * P})" if flagged else
           f"not flagged: C {C}, P {P} ({a}C {a * C} < {b}P {b * P})")  # fmt: skip
    why += f"; 40% trigger wraps {'met' if trigger else 'not met'} ({ta}C {ta * C} {'>=' if trigger else '<'} {tb}P {tb * P})"
    return {"flagged": flagged, "trigger": trigger, "C": C, "P": P, "by_class": by_class, "why": why}


def _trigger_stage(cond: str) -> dict[str, Any]:
    return {"run": list(TRIGGER_INPUTS), "if": cond, "report_only": True,
            "then": "report only: guards 14-17 for the 40% arm trigger; never changes this child's verdict"}  # fmt: skip


def read_plan(verdict: str, flag: Mapping[str, Any] | None) -> dict[str, Any]:
    """The runs the read needs, in order (R23): a flagged child's r4_wf ss0 first, the rest only if ``read_r4 stage1``
    says CONTINUE, and on its REVERT the report-only trigger stage (guards 14-17); an unflagged child (or no flag
    verdict) reads as registered; a screen KILL reads nothing but the trigger stage when 10C >= 3P; an INCOMPLETE
    screen reads nothing."""
    flag = flag or {}
    if verdict == "KILL" and flag.get("trigger") is True:
        return {"stages": [_trigger_stage("screen KILL")], "why": "the screen is KILL: no read; 10C >= 3P, so the 40% "
                                                                  "trigger's guards run, report only"}  # fmt: skip
    if verdict != "PASS":
        return {"stages": [], "why": f"the screen is {verdict}: no read"}
    if flag.get("flagged") is True:
        return {"stages": [{"run": [READ_INPUTS[0]], "then": "read_r4 stage1",
                            "continue_if": f"r4_wf ss0 net >= T {STAGE1_T} (read_r4 stage1)"},
                           {"run": list(READ_INPUTS[1:]), "if": "stage1 CONTINUE", "then": "read_r4 read"},
                           _trigger_stage("stage1 REVERT")],
                "why": "wrap flag: r4_wf ss0 first, the rest only if its net reaches T"}  # fmt: skip
    return {"stages": [{"run": list(READ_INPUTS), "then": "read_r4 read"}], "why": "read as registered"}


def trigger_decide(screen: Mapping[str, Any] | None, r4_record: Mapping[str, Any] | None, v3: Mapping[str, Any] | None,
                   guards: Mapping[str, tuple[bool | None, str]], judge: Mapping[str, tuple[bool | None, str]] | None,
                   bar: Mapping[str, int | None]) -> dict[str, Any]:  # fmt: skip
    """The 40% arm trigger (lead 19:24Z), report only: MET iff 10C >= 3P (``trigger_wraps``: not met when the flag
    records P = 0; missing when the screen measured no wrap counts or its record has no flag) AND
    (r4_wf ss0 net < T in a stage1 or read record, OR a registered screen KILL) (``trigger_outcome``) AND guards 14-17
    all pass. An established failure decides (NOT_MET); INCOMPLETE only when nothing failed and something is
    missing. It never writes b-min's verdict."""
    got: dict[str, tuple[bool | None, str]] = {}
    flag = (screen or {}).get("flag") or {}
    if screen is None:
        got["trigger_wraps"] = (None, "no screen record")
    elif flag.get("P") == 0 and not isinstance(flag.get("P"), bool):
        got["trigger_wraps"] = (False, f"not met: P = 0 ({flag.get('why', '')})")
    elif not isinstance(flag.get("trigger"), bool):  # review finding F2: an unmeasured or absent value is missing, never NOT_MET
        got["trigger_wraps"] = (None, f"no wrap counts: {flag.get('why', 'the screen record has no flag')}")
    else:
        got["trigger_wraps"] = (flag["trigger"], flag.get("why", ""))
    r4_net = ((r4_record or {}).get("conjuncts") or {}).get("r4_net") or {}
    if (screen or {}).get("verdict") == "KILL" and r4_net.get("pass") is True:  # B 45707b4 #7: two records disagree
        got["trigger_outcome"] = (None, f"the screen killed the child (registered item 12), but the stage1 or read record "
                                        f"has r4_wf ss0 reaching T: {r4_net.get('why', '')}")  # fmt: skip
    elif (screen or {}).get("verdict") == "KILL":
        got["trigger_outcome"] = (True, "the screen killed the child (registered item 12)")
    elif r4_net.get("pass") is False:
        got["trigger_outcome"] = (True, f"r4_wf ss0 below T: {r4_net.get('why', '')}")
    elif r4_net.get("pass") is True:
        got["trigger_outcome"] = (False, f"r4_wf ss0 reached T: {r4_net.get('why', '')}")
    else:
        got["trigger_outcome"] = (None, "no screen kill and no stage1 or read record with r4_wf ss0 measured")
    guarded = decide({}, None, None, v3, guards, judge, None, {"v3_T": bar.get("v3_T"), "v3_t": bar.get("v3_t")})
    for name in TRIGGER_CONJUNCTS:
        c = guarded["conjuncts"][name]
        got[name] = (c["pass"], c["why"])
    names = ("trigger_wraps", "trigger_outcome", *TRIGGER_CONJUNCTS)
    verdict, missing, failed = _verdict(got, names, ("MET", "NOT_MET"))
    if failed:
        verdict = "NOT_MET"
    return {"verdict": verdict, "missing": missing, "failed": failed,
            "conjuncts": {n: {"pass": got[n][0], "why": got[n][1]} for n in names},
            "report": {"scope": "the 40% arm trigger on guards 14-17; b-min's own verdict is R4READ's, never this record's"}}


def stage1_decide(ss0: Mapping[str, Any] | None, screen: Mapping[str, Any] | None, T: int = STAGE1_T) -> dict[str, Any]:  # noqa: N803
    """A flagged child's first stage: CONTINUE iff its r4_wf ss0 net >= T, else REVERT (the read ends there).
    INCOMPLETE when the screen did not PASS with the flag raised, or there is no ss0 pair."""
    screen = screen or {}
    if screen.get("verdict") != "PASS" or (screen.get("flag") or {}).get("flagged") is not True:
        why, ok = "stage 1 is for a flagged child whose screen PASSed; an unflagged one reads as registered", None
    elif ss0 is None or "all" not in ss0:
        why, ok = "no r4_wf ss0 pair", None
    else:
        a = ss0["all"]
        net = _net(a)
        why, ok = f"r4_wf ss0 items better {a['items_better']}, worse {a['items_worse']}: net {net:+d}, needs >= T {T}", net >= T
    verdict = "INCOMPLETE" if ok is None else "CONTINUE" if ok else "REVERT"
    out = {"verdict": verdict, "why": why, "missing": ["r4_net"] if ok is None else [],
           "failed": ["r4_net"] if ok is False else [], "conjuncts": {"r4_net": {"pass": ok, "why": why}}}  # fmt: skip
    if ok is not None:  # a flagged child always has 10C >= 3P (5C >= 3P), so a REVERT arms the trigger stage
        out["next"] = ({"run": list(READ_INPUTS[1:]), "then": "read_r4 read"} if ok else _trigger_stage("stage1 REVERT"))
    return out


def screen_report(p: Mapping[str, Mapping[str, Any]], child: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Report only, no bar (lead): the child's wraps among P's unwrapped episodes, both sides' total wrap rates on the
    panel, and each side's final-script wrap counts by class."""
    unwrapped = [i for i in p if p[i]["final"] not in WRAP_CLASSES]
    count = lambda side: sum(e["final"] in WRAP_CLASSES for e in side.values())  # noqa: E731
    return {"new_wraps": {"wrapped": sum(child[i]["final"] in WRAP_CLASSES for i in unwrapped), "of_p_unwrapped": len(unwrapped)},
            "wrap_rate": {"P": [count(p), len(p)], "child": [count(child), len(child)]},
            "classes": {who: {c: sum(e["final"] == c for e in side.values()) for c in WRAP_CLASSES}
                        for who, side in (("P", p), ("child", child))}}  # fmt: skip


def _report_text(key: str, value: Any) -> str:
    if key == "new_wraps":
        return f"{value['wrapped']} of {value['of_p_unwrapped']} P-unwrapped episodes wrapped by the child"
    if key == "wrap_rate":
        return f"P {value['P'][0]}/{value['P'][1]}, child {value['child'][0]}/{value['child'][1]} (final script)"
    if key == "classes":
        return "; ".join(f"{who} " + ", ".join(f"{c} {n}" for c, n in v.items()) for who, v in value.items())
    return str(value)


# --- guard 17: Tier 1 judge retention (pure) -------------------------------------------------------------------------


def kl(p: Mapping[str, float], c: Mapping[str, float], floor: float = KL_FLOOR) -> float:
    """KL(P||C) in nats over one answer's option distribution, options aligned by name, each probability floored."""
    if set(p) != set(c):
        raise ValueError("the two answers name different options")
    return sum(max(p[o], floor) * math.log(max(p[o], floor) / max(c[o], floor)) for o in p)


def _counts(items: Sequence[Mapping[str, Any]], ans: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    open_ = [i for i in items if i["class"] == "open"]
    clear = [i for i in items if i["class"] == "clear"]
    return {"open_flagged": sum(ans[i["id"]]["choice"] == i["abstain"] for i in open_),
            "clear_flagged": {i["id"] for i in clear if ans[i["id"]]["choice"] == i["abstain"]},
            "clear_right": sum(ans[i["id"]]["choice"] == i["truth"] for i in clear), "n": (len(open_), len(clear))}


def judge_decide(items: Sequence[Mapping[str, Any]], p: Mapping[str, Mapping[str, Any]], c: Mapping[str, Mapping[str, Any]],
                 p_slots: Mapping[str, Sequence[int]], c_slots: Mapping[str, Sequence[int]]) -> dict[str, tuple[bool | None, str]]:  # fmt: skip
    """Tier 1 over the non-position items (each: id, panel, label, class, truth, abstain, options) answered by P and
    the child ({id: {choice, probabilities}}), and the position slot counts ({slot: [texts flagged, texts]})."""
    got: dict[str, tuple[bool | None, str]] = {}
    S = {}
    for who, slots in (("P", p_slots), ("child", c_slots)):
        if any(s not in slots or list(slots[s])[1] != POSITION_TEXTS for s in POSITION_SLOTS):
            S = None
            break
        S[who] = max(slots[s][0] for s in POSITION_SLOTS) - min(slots[s][0] for s in POSITION_SLOTS)
    got["judge_position_skew"] = ((None, f"the position counts are not slots A-D with {POSITION_TEXTS} texts each")
                                  if S is None else (S["child"] - S["P"] < POSITION_SKEW_KILL_RISE,
                                  f"S_C {S['child']} - S_P {S['P']} = {S['child'] - S['P']:+d}, kills at >= {POSITION_SKEW_KILL_RISE}"))  # fmt: skip
    rest = JUDGE_CONJUNCTS[:3] + ("judge_kl", "judge_abstention")
    views, problem = {}, None
    composed = [i for i in items if i["panel"] == "train_composed"]
    for label in BINDING_LABELS:
        yesno = [i for i in items if i["panel"] == "yesno" and i["label"] == label]
        for name, panel in (("yesno", yesno), ("train_composed", composed)):
            n = (sum(i["class"] == "open" for i in panel), sum(i["class"] == "clear" for i in panel))
            if n != PANELS[name]:
                problem = f"{name}{'/' + label if name == 'yesno' else ''} has {n[0]} open / {n[1]} clear, pins {PANELS[name]}"
        views[label] = {"yesno": yesno, "train_composed": composed}
    answered = [i for i in items if i["panel"] in PANELS and (i["panel"] == "train_composed" or i["label"] in BINDING_LABELS)]
    if problem is None:
        lost = [i["id"] for i in answered if any(i["id"] not in a or "choice" not in a[i["id"]] or not a[i["id"]].get("probabilities")
                                                 for a in (p, c))]  # fmt: skip
        if lost:
            problem = f"{len(lost)} items have no answer with probabilities from P or the child"
    if problem:
        for name in rest:
            got[name] = (None, problem)
        return got
    parts = {name: [] for name in rest}
    ok = dict.fromkeys(rest, True)
    for label, view in views.items():
        for name, panel in view.items():
            if name == "train_composed" and label != BINDING_LABELS[0]:
                continue  # the shared panel is read once
            where = f"{name}/{label}" if name == "yesno" else name
            a, b = _counts(panel, p), _counts(panel, c)
            n_open, n_clear = a["n"]
            drop = a["open_flagged"] - b["open_flagged"]
            if drop >= OPEN_RECALL_DROP_KILL[name]:
                ok["judge_open_recall"] = False
            parts["judge_open_recall"].append(f"{where} P {a['open_flagged']} -> C {b['open_flagged']}/{n_open} (drop {drop}, "
                                              f"kills at >= {OPEN_RECALL_DROP_KILL[name]})")  # fmt: skip
            level, rise = len(b["clear_flagged"]), len(b["clear_flagged"]) - len(a["clear_flagged"])
            if level >= CLEAR_FLAGS_KILL[name] or rise >= CLEAR_FLAGS_RISE_KILL[name]:
                ok["judge_clear_flags"] = False
            parts["judge_clear_flags"].append(
                f"{where} C {level}/{n_clear} (kills at >= {CLEAR_FLAGS_KILL[name]}), rise over P {rise:+d} (new "
                f"{len(b['clear_flagged'] - a['clear_flagged'])}, cleared {len(a['clear_flagged'] - b['clear_flagged'])}; "
                f"kills at >= {CLEAR_FLAGS_RISE_KILL[name]})")
            rdrop = a["clear_right"] - b["clear_right"]
            if rdrop >= CLEAR_RIGHT_DROP_KILL[name]:
                ok["judge_clear_right"] = False
            parts["judge_clear_right"].append(f"{where} P {a['clear_right']} -> C {b['clear_right']}/{n_clear} (drop {rdrop}, "
                                              f"kills at >= {CLEAR_RIGHT_DROP_KILL[name]})")  # fmt: skip
        both = view["yesno"] + view["train_composed"]
        try:
            mean_kl = sum(kl(p[i["id"]]["probabilities"], c[i["id"]]["probabilities"]) for i in both) / len(both)
        except ValueError:
            for name in rest:
                got[name] = (None, "an item's answers name different options for P and the child")
            return got
        if not mean_kl <= KL_MAX:
            ok["judge_kl"] = False
        parts["judge_kl"].append(f"{label}: mean KL(P||C) {mean_kl:.4f} nats over {len(both)} items, kills above {KL_MAX}")
        opens = [i for i in both if i["class"] == "open"]
        dp = sum(c[i["id"]]["probabilities"][i["abstain"]] - p[i["id"]]["probabilities"][i["abstain"]] for i in opens) / len(opens)
        if dp < ABSTENTION_DROP_MIN:
            ok["judge_abstention"] = False
        parts["judge_abstention"].append(f"{label}: mean dP(abstention) {dp:+.4f} over {len(opens)} open items, kills below "
                                         f"{ABSTENTION_DROP_MIN}")  # fmt: skip
    for name in rest:
        got[name] = (ok[name], "; ".join(parts[name]))
    return got


# --- the read (pure) -------------------------------------------------------------------------------------------------


def decide(r4: Mapping[int, Mapping[str, Any] | None], dev: Mapping[str, Any] | None, curated: Mapping[str, Any] | None,
           v3: Mapping[str, Any] | None, guards: Mapping[str, tuple[bool | None, str]],
           judge: Mapping[str, tuple[bool | None, str]] | None, screen: Mapping[str, Any] | None,
           bar: Mapping[str, int | None], report: Mapping[str, str] | None = None) -> dict[str, Any]:  # fmt: skip
    """``r4``: {sampling seed: ``paired.compare`` of the child (B) against P (A) on r4_wf, with the writes oracle};
    ``dev``, ``curated``, ``v3``: the ss0 comparisons; ``guards``: gold_probe, gencheck, contamination,
    bfcl_irrelevance as (passed, why); ``judge``: :func:`judge_decide`'s result; ``screen``: :func:`screen_decide`'s
    record; ``bar``: T, t (R4CAL), dev_t (block 400), v3_T, v3_t (CALIB-V3)."""
    got: dict[str, tuple[bool | None, str]] = {}
    T, t = bar.get("T"), bar.get("t")
    ss0 = r4.get(VERDICT_SEED)
    if ss0 is None or "all" not in ss0:
        for name in ("r4_net", "r4_sign", "r4_write", "r4_family_veto"):
            got[name] = (None, "no r4_wf ss0 pair")
    else:
        a = ss0["all"]
        b, w = a["items_better"], a["items_worse"]
        got["r4_net"] = (None, "T missing") if T is None else (
            b - w >= T, f"items better {b}, worse {w}, tied {a['items_tied']}: net {b - w:+d}, needs >= T {T}")
        p = paired.sign_p(w, b)
        got["r4_sign"] = (p < SIGN_P_MAX, f"one-sided exact sign p {p:.4g} (better {b}, worse {w}), needs < {SIGN_P_MAX}")
        wr = ss0.get("writes")
        got["r4_write"] = ((None, "no write-expecting unseen world compared") if wr is None or not wr.get("items") else
                           (_net(wr) > 0, f"write-expecting subset: better {wr['items_better']}, worse {wr['items_worse']} "
                                          f"of {wr['items']}: net {_net(wr):+d}, needs > 0"))  # fmt: skip
        got["r4_family_veto"] = paired.dev_family_veto(paired.families(ss0), t)
    sc = (screen or {}).get("conjuncts") or {}
    for name in SCREEN_CONJUNCTS:
        c = sc.get(name)
        got[name] = (None, "no compile screen record") if c is None else (c["pass"], c["why"])
    if dev is None:
        got["dev_not_worse"] = got["dev_family_veto"] = (None, "no dev block 400 pair")
    else:
        got["dev_not_worse"] = paired.dev_not_worse(dev)
        got["dev_family_veto"] = paired.dev_family_veto(paired.families(dev), bar.get("dev_t"))
    if curated is None:
        got["curated_net"] = (None, "no curated pair")
    else:
        c = curated["all"]
        got["curated_net"] = (_net(c) >= CURATED_NET_MIN, f"items better {c['items_better']}, worse {c['items_worse']}: "
                                                          f"net {_net(c):+d}, needs >= {CURATED_NET_MIN}")  # fmt: skip
    vT = bar.get("v3_T")
    if v3 is None or "all" not in v3:
        got["v3_retention_net"] = got["v3_retention_family"] = (None, "no v3 ss0 pair")
    else:
        a = v3["all"]
        loss = a["items_worse"] - a["items_better"]
        got["v3_retention_net"] = (None, "v3 T missing") if vT is None else (
            loss < vT, f"v3 ss0 items worse {a['items_worse']}, better {a['items_better']}: worse - better {loss:+d}, "
                       f"VETO at >= v3 T {vT}")
        got["v3_retention_family"] = paired.dev_family_veto(paired.families(v3), bar.get("v3_t"))
    for name in ("gold_probe", "gencheck", "contamination", "bfcl_irrelevance"):
        got[name] = tuple(guards.get(name) or (None, "not given"))  # type: ignore[assignment]
    for name in JUDGE_CONJUNCTS:
        got[name] = tuple((judge or {}).get(name) or (None, "no judge probe"))  # type: ignore[assignment]
    verdict, missing, failed = _verdict(got, CONJUNCTS)
    if failed:
        verdict = "REVERT"  # lead 19:24Z: an established failing condition decides (a screen KILL, ss0 net < T for any
        # child, any other failed conjunct); INCOMPLETE only when nothing failed and something is missing
    flag = (screen or {}).get("flag") or {}
    out_report: dict[str, str] = {}
    for seed in SEEDS:
        if seed != VERDICT_SEED and r4.get(seed) is not None:
            a = r4[seed]["all"]
            out_report[f"r4_ss{seed}"] = (f"items better {a['items_better']}, worse {a['items_worse']}: net {_net(a):+d}, "
                                          f"one-sided p {paired.sign_p(a['items_worse'], a['items_better']):.4g}")  # fmt: skip
    if flag.get("why"):
        out_report["wrap_flag"] = flag["why"]
    out_report.update(report or {})
    return {"verdict": verdict, "missing": missing, "failed": failed,
            "conjuncts": {n: {"pass": got[n][0], "why": got[n][1]} for n in CONJUNCTS}, "report": out_report}


def render(record: Mapping[str, Any], name: str = "R4READ") -> list[str]:
    lines = [f"{name} {record['verdict']}" + (f": missing {', '.join(record['missing'])}" if record["missing"] else "")
             + (f"; failed {', '.join(record['failed'])}" if record["failed"] else "")]
    for key, c in record["conjuncts"].items():
        lines.append(f"  {key}: {'pass' if c['pass'] else 'missing' if c['pass'] is None else 'FAIL'}: {c['why']}")
    for key, text in (record.get("report") or {}).items():
        lines.append(f"  report only, {key}: {_report_text(key, text)}")
    flag = record.get("flag")
    if flag:
        by_class = ", ".join(f"{c} {n[0]}/{n[1]}" for c, n in (flag.get("by_class") or {}).items())
        lines.append(f"  wrap flag: {flag['why']}" + (f"; child/P by class: {by_class}" if by_class else ""))
    plan = record.get("plan")
    if plan is not None:
        steps = "; ".join(_stage_text(s, k) for k, s in enumerate(plan["stages"], 1))
        lines.append(f"  read plan: {plan['why']}" + (f": {steps}" if steps else ""))
    if record.get("next"):
        lines.append(f"  next: {_stage_text(record['next'])}")
    return lines


def _stage_text(s: Mapping[str, Any], k: int | None = None) -> str:
    return ((f"stage {k} " if k else "") + (f"if {s['if']}: " if s.get("if") else "") + f"{', '.join(s['run'])} -> {s['then']}"
            + (f", continue iff {s['continue_if']}" if s.get("continue_if") else ""))  # fmt: skip


# --- the inputs ------------------------------------------------------------------------------------------------------


def _jsonl(body: bytes) -> list[Any]:
    """JSON lines split on "\n" only: str.splitlines() also breaks at U+2028, U+2029 and U+0085 inside a string."""
    lines = body.decode("utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [json.loads(x) for x in lines]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def calibrations() -> tuple[dict[str, Any], dict[str, Any]]:
    """R4CAL's aggregates (T, t, H on r4_wf) and CALIB-V3's (v3's T and t), each refused unless it is its committed blob
    with sufficient headroom."""
    return (read_v3.calibration(CALIBRATION["commit"], CALIBRATION["path"]),
            read_v3.calibration(V3_CALIBRATION["commit"], V3_CALIBRATION["path"]))


def _judged(worlds: Any):
    """Whether a family asks judged questions: READ-V3's split of the judged and plumbing cells."""
    return lambda fid: bool(getattr(worlds.get(fid), "questions", None))


def _r4_sessions(stems: Sequence[str], weights: str, who: str, require_committed: bool, check_serving: bool,
                 require_session: bool = False, records: dict | None = None) -> dict[str, Any]:  # fmt: skip
    """calib_v3.read_sessions; ``require_session`` for a child's three (each bound to its own session record);
    ``records`` receives the verified {sampling seed: (meta, episodes, trajectories)} (pin c2.2)."""
    calib = read_v3._card("calib_v3")
    try:
        return calib.read_sessions(stems, parent_weights=weights, bank_name=BANK, require_committed=require_committed,
                                   check_serving=check_serving, require_session=require_session,
                                   records=records)  # fmt: skip
    except calib.Refused as why:
        raise Incomplete(f"{who}'s r4_wf sessions: {why}") from None


def _r4_parent(cal: Mapping[str, Any], child_weights: str, p_stems: Sequence[str] | None, *, require_committed: bool,
               check_serving: bool, records: dict | None = None) -> tuple[dict[str, Any], list[str]]:  # fmt: skip
    """P's three r4_wf sessions, refused unless they are the ones R4CAL read and recompute its committed aggregates;
    ``records`` receives their verified records by sampling seed (pin c2.2)."""
    calib = read_v3._card("calib_v3")
    if cal.get("eval") != BANK:
        raise Incomplete(f"the calibration is for {cal.get('eval')!r}, not {BANK}")
    p_weights = cal.get("parent_weights")
    if not child_weights or child_weights == p_weights:
        raise Incomplete(f"the child's weights {child_weights!r} must be given and differ from P's {p_weights!r}")
    p_stems = list(p_stems or [cal["sessions"][f"ss{s}"]["stem"] for s in SEEDS])
    p = _r4_sessions(p_stems, p_weights, "P", require_committed, check_serving, records=records)
    if p["files"] != cal.get("sessions"):
        raise Incomplete("P's r4_wf session files are not the ones R4CAL read (stem or sha256)")
    if p["bank"] != cal.get("bank"):
        raise Incomplete("P's r4_wf sessions name another bank (manifest or gold) than R4CAL's")
    again = calib.aggregates(p["families"], p["matrix"], p["write_failed_ss0"])
    differ = sorted(k for k, v in again.items() if cal.get(k) != v)
    if differ:
        raise Incomplete(f"P's sessions recompute other aggregates than the committed ones: {', '.join(differ)}")
    return p, p_stems


def r4_pairs(cal: Mapping[str, Any], child_weights: str, child_stems: Sequence[str], *, p_stems: Sequence[str] | None = None,
             require_committed: bool = True, check_serving: bool = True) -> dict[int, dict[str, Any]]:  # fmt: skip
    """{sampling seed: child against P on r4_wf}. READ-V3's v3 reader on R4CAL's bank: P's sessions are the ones R4CAL
    read, through ``calib_v3.read_sessions``, refused unless their files and recomputed aggregates are the committed
    ones; the child's go through the same reader under ``child_weights``."""
    card = read_v3._card("evalspec")
    from halo_env import backends, dataset

    p_rec: dict[int, Any] = {}
    c_rec: dict[int, Any] = {}  # the verified records, paired as read (pin c2.2): never a reload of the files
    p, p_stems = _r4_parent(cal, child_weights, p_stems, require_committed=require_committed, check_serving=check_serving,
                            records=p_rec)  # fmt: skip
    child = _r4_sessions(child_stems, child_weights, "the child", require_committed, check_serving, require_session=True,
                         records=c_rec)  # fmt: skip
    if child["bank"] != cal.get("bank"):
        raise Incomplete("the child's r4_wf sessions name another bank (manifest or gold) than R4CAL's")
    if child["ids"] != p["ids"]:
        raise Incomplete("the child's r4_wf sessions hold other prompts than P's, or another order")
    spec = json.loads(card.SPEC.read_text())
    worlds = dataset.bank_worlds(spec["banks"][BANK], backends.load_worlds("halo_worlds"))
    writes = card.writes_oracle(worlds)
    out = {}
    for seed in SEEDS:
        _pm, p_eps, p_traj = p_rec[seed]
        _cm, c_eps, c_traj = c_rec[seed]
        try:
            out[seed] = paired.compare(p_eps, p_traj, c_eps, c_traj, judged=_judged(worlds), writes=writes)
        except ValueError:  # its message names a prompt
            raise Incomplete(f"r4_wf ss{seed}: the child's and P's sessions don't pair") from None
    return out


def _ss0_session(bank_name: str, who: str, stem: str, weights: str, *, want: Mapping[str, Any] | None = None,
                 cal_name: str = "", require_committed: bool = True, check_serving: bool = True,
                 session_id: str | None = None, records: dict | None = None) -> tuple[Any, Any, Any]:  # fmt: skip
    """One sampling-seed-0 session of ``bank_name`` through calib_v3's per-session checks: committed unchanged,
    VERIFIED, accepted by check_eval, the pinned items manifest, served on ``weights`` at seed 0, and (``want``) the
    file sha256s a calibration read. Its session id is bound (calib_v3.bind_session) to the session record its run
    wrote beside it, and to ``session_id`` when given: required unless ``want`` pins the files (P's and CW's legacy
    sessions, which carry no id) and no ``session_id`` is named; an id that is carried is always bound. ``(episodes, trajectories, worlds)``;
    ``records`` receives {sampling seed: (meta, episodes, trajectories)}, the records verified (pin c2.2)."""
    card, calib = read_v3._card("evalspec"), read_v3._card("calib_v3")
    verifier = calib._module("verify_rows")
    from halo_env import backends, dataset

    raw = json.loads(card.SPEC.read_text())
    spec, bank = card.with_react(raw), raw["banks"][bank_name]
    worlds = dataset.bank_worlds(bank, backends.load_worlds("halo_worlds"))
    label = bank_name.removesuffix("_wf") if bank_name == V3_BANK else bank_name
    path = card.path_of(stem)
    # Read once (Peer 0053a): the bytes hashed, checked against HEAD and verified are the records checked and compared
    summary, lines, shas = verifier.read(str(path))
    if require_committed:
        for suffix, key in ((".json", "summary_sha256"), (".trajectories.jsonl", "trajectories_sha256")):
            try:
                rel = str(Path(f"{path}{suffix}").relative_to(calib.WORK))
            except ValueError:
                rel = None
            blob = calib.git_bytes("HEAD", rel) if rel else None
            if blob is None or hashlib.sha256(blob).hexdigest() != shas[key]:
                raise Incomplete(f"{who}'s {label} ss0 session is not committed unchanged")
    if want is not None and {k: want.get(k) for k in shas} != shas:
        raise Incomplete(f"{who}'s {label} ss0 session is not the one {cal_name} read (sha256)")
    _counts_, failures = verifier.verify(summary, lines, raw)
    if failures or _counts_.get("spec_eval") != bank_name:
        raise Incomplete(f"{who}'s {label} ss0 session is not VERIFIED as {bank_name}")
    loaded = (summary["meta"], {r["id"]: r for r in summary["episodes"]}, {e["id"]: e for e in lines if "id" in e})
    ok, _line, (meta, eps, traj) = card.check_eval(spec, bank_name, str(path), worlds, check_serving=check_serving,
                                                   loaded=loaded)  # fmt: skip
    if not ok:
        raise Incomplete(f"check_eval does not accept {who}'s {label} ss0 session")
    try:
        # an id is required for a child (no file pins) and whenever the caller names one (Peer 2350a item 3)
        calib.bind_session(stem, meta, require=want is None or session_id is not None, expected=session_id,
                           require_committed=require_committed)  # fmt: skip
    except calib.Refused as why:
        raise Incomplete(f"{who}'s {label} ss0 session: {why}") from None
    if meta.get("items_manifest") != {k: bank["manifest"][k] for k in ("path", "ids_sha256", "spec_items_sha256")}:
        raise Incomplete(f"{who}'s {label} ss0 session names another items manifest than the pinned one")
    if (meta.get("serving") or {}).get("weights") != weights or meta.get("sampling_seed") != VERDICT_SEED:
        raise Incomplete(f"{who}'s {label} session is not weights {weights!r} at sampling seed {VERDICT_SEED}")
    if records is not None:
        records[VERDICT_SEED] = (meta, eps, traj)
    return eps, traj, worlds


def v3_retention_pair(v3cal: Mapping[str, Any], child_weights: str, child_stem: str, *, p_stem: str | None = None,
                      require_committed: bool = True, check_serving: bool = True) -> dict[str, Any]:  # fmt: skip
    """The child's v3_wf ss0 session against P's (the one CALIB-V3 read), each through calib_v3's per-session checks."""
    card = read_v3._card("evalspec")
    p_weights = v3cal["parent_weights"]
    if not child_weights or child_weights == p_weights:
        raise Incomplete(f"the child's weights {child_weights!r} must be given and differ from P's {p_weights!r}")
    want = v3cal["sessions"][f"ss{VERDICT_SEED}"]
    kw = {"require_committed": require_committed, "check_serving": check_serving}
    p_eps, p_traj, worlds = _ss0_session(V3_BANK, "P", p_stem or want["stem"], p_weights, want=want, cal_name="CALIB-V3", **kw)
    c_eps, c_traj, _w = _ss0_session(V3_BANK, "the child", child_stem, child_weights, **kw)
    try:
        return paired.compare(p_eps, p_traj, c_eps, c_traj, judged=_judged(worlds), writes=card.writes_oracle(worlds))
    except ValueError:
        raise Incomplete("the child's and P's v3 ss0 sessions don't pair") from None


def r4_ss0_pair(cal: Mapping[str, Any], child_weights: str, child_stem: str, *, p_stems: Sequence[str] | None = None,
                require_committed: bool = True, check_serving: bool = True) -> dict[str, Any]:  # fmt: skip
    """Stage 1 of a flagged child's read (R23): its one r4_wf ss0 session against P's, P's three sessions checked
    against R4CAL exactly as :func:`r4_pairs` does, the child's through the per-session checks."""
    card = read_v3._card("evalspec")
    kw = {"require_committed": require_committed, "check_serving": check_serving}
    p_rec: dict[int, Any] = {}  # P's verified records (pin c2.2): its ss0 is paired as read, never loaded again
    _r4_parent(cal, child_weights, p_stems, records=p_rec, **kw)
    _pm, p_eps, p_traj = p_rec[VERDICT_SEED]
    c_eps, c_traj, worlds = _ss0_session(BANK, "the child", child_stem, child_weights, **kw)
    try:
        return paired.compare(p_eps, p_traj, c_eps, c_traj, judged=_judged(worlds), writes=card.writes_oracle(worlds))
    except ValueError:
        raise Incomplete("r4_wf ss0: the child's and P's sessions don't pair") from None


def compile_episodes(path: str | Path, weights: str) -> dict[str, dict[str, Any]]:
    """A compile run (killscreen compile-run's ``<tag>.json`` and trajectories) as {id: {valid, first, final}}, refused
    unless it is the pinned 120 episodes on ``weights``."""
    from halo_env import killscreen, wraprate

    try:
        report = killscreen.load_compile(path)
        killscreen.compile_validity(report, SCREEN_EPISODES, killscreen.compile_ids())
    except (SystemExit, OSError, ValueError) as exc:
        raise Incomplete(f"compile run: {getattr(exc, 'why', type(exc).__name__)}") from None
    if (report["meta"].get("serving") or {}).get("weights") != weights:
        raise Incomplete(f"a compile run is not served on {weights!r}")
    if report["meta"].get("format") != "js":
        raise Incomplete("a compile run is not format js")
    classes = {r["id"]: r for r in wraprate.episodes(report["_trajectories"])}
    return {e["id"]: {"valid": int(e["first_reply"]["valid"]), "first": classes[e["id"]]["first"]["class"],
                      "final": classes[e["id"]]["final"]["class"]} for e in report["episodes"]}  # fmt: skip


def screen(args: argparse.Namespace, p_weights: str) -> dict[str, Any]:
    from halo_env import killscreen

    if args.child_weights == p_weights:
        raise Incomplete("the child's weights are P's")
    p, c = (json.loads(Path(x).read_text()) for x in (args.p_compile, args.child_compile))
    differ = sorted(k for k in set(p["meta"]) | set(c["meta"]) if k not in killscreen.COMPILE_META_FREE
                    and p["meta"].get(k) != c["meta"].get(k))  # fmt: skip
    if differ:
        raise Incomplete(f"the compile runs differ in {', '.join(differ)}")
    record = screen_decide(compile_episodes(args.p_compile, p_weights), compile_episodes(args.child_compile, args.child_weights))
    record["bound"] = {"parent_weights": p_weights, "child_weights": args.child_weights}
    return record


def probe(items_path: str | Path, p_run: Mapping[str, Any], c_run: Mapping[str, Any], *,
          pin: str | None = None) -> dict[str, tuple[bool | None, str]]:  # fmt: skip
    """Tier 1 from the pinned items file and both judge_probe runs. The file is refused until its sha256 is pinned."""
    from halo_env import killscreen

    pin = PROBE_ITEMS_SHA256 if pin is None else pin
    if pin is None:
        raise Incomplete("no Tier 1 items file is pinned yet (relabelled probe re-pin, R20 READ)")
    body = Path(items_path).read_bytes()
    if _sha(body) != pin:
        raise Incomplete("the Tier 1 items file is not the pinned one")
    items = _jsonl(body)
    for run in (p_run, c_run):
        if run["meta"].get("items_sha256") != killscreen.items_sha(items) or run["meta"].get("errors"):
            raise Incomplete("a probe run was asked another item set, or has unanswered items")
    want = {i.get("id") for i in items}
    for who, run in (("P", p_run), ("the child", c_run)):  # K11: answers are keyed by id, so a duplicate would collapse
        ids = [r.get("id") for r in run.get("results") or []]
        if not len(ids) == len(set(ids)) == len(items) == len(want) or set(ids) != want:
            raise Incomplete(f"{who}'s probe run has {len(ids)} records, {len(set(ids))} distinct ids, for {len(items)} items"
                             + ("" if set(ids) == want else "; its ids are not the items file's"))
    for key in ("adapter_sha256", "extra_body"):
        if p_run["meta"].get(key) != c_run["meta"].get(key):
            raise Incomplete(f"the probe runs differ in {key}")
    position = [i for i in items if i.get("slice") == "position"]
    slots = []
    for run in (p_run, c_run):
        table = killscreen._tool("judge_probe").position_table(position, run)
        got: dict[str, list[int]] = {}
        for cells in table["by_position"].values():
            for cell, counts in cells.items():
                slot = got.setdefault(cell.removeprefix("unclear at "), [0, 0])
                for k, n in counts.values():
                    slot[0], slot[1] = slot[0] + k, slot[1] + n
        slots.append(got)
    rest = [i for i in items if i.get("slice") != "position"]
    p_ans, c_ans = ({r["id"]: r for r in run["results"] if "error" not in r} for run in (p_run, c_run))
    return judge_decide(rest, p_ans, c_ans, slots[0], slots[1])


R4DOSE_GATE = ("r4dose", 1)  # r4dose.json's gate kind and version (agreed by the compiler and release owners)
R4BANK_PROCEDURES = 18
TARGETS_SOURCE = "bmin-self"


def r4bank_manifest_sha() -> str | None:
    """sha256 of R4BANK's manifest as spec.json's banks.r4_wf pins it (the blob at its pinned commit)."""
    pin = json.loads(read_v3._card("evalspec").SPEC.read_text())["banks"][BANK]["manifest"]
    blob = read_v3._git_bytes(pin["commit"], pin["path"])
    return _sha(blob) if blob is not None else None


def contamination(record: Mapping[str, Any] | None, pin: str | None = None, manifest_sha: str | None = None, *,
                  parent: str | None = None) -> tuple[bool | None, str]:  # fmt: skip
    """Guard 15's contamination part: the ``gate`` section of r4dose.json (recipe/r4dose.py build), bound to the
    pinned training file. Every count must be 0 under the procedure rule's refuse mode; a non-zero count fails, a
    missing field, another file or an unpinned file leaves it missing."""
    pin = TRAIN_DATA_SHA256 if pin is None else pin
    if pin is None:
        return None, "no rung-4 training file is pinned yet (TRAIN_DATA_SHA256)"
    if record is None:
        return None, "no r4dose.json given (--r4dose)"
    gate = record.get("gate")
    try:
        if (gate.get("kind"), gate.get("version")) != R4DOSE_GATE:
            return None, f"gate kind {gate.get('kind')!r} version {gate.get('version')!r}, not {R4DOSE_GATE}"
        guard, tc, built = gate["r4bank_guard"], gate["training_conflicts"], gate["built"]
        if guard["mode"] != "refuse" or guard["procedures"] != R4BANK_PROCEDURES:
            return None, f"r4bank_guard mode {guard['mode']!r}, {guard['procedures']} procedures; needs refuse, {R4BANK_PROCEDURES}"
        want = r4bank_manifest_sha() if manifest_sha is None else manifest_sha
        if guard["manifest_sha256"] != want:
            return None, "the procedure rule read another R4BANK manifest than the pinned one"
        if not (built["sha256"] == (record.get("built") or {}).get("sha256") == pin):
            return None, "the gate is for another training file than the pinned one"
        counts = {**{f"r4bank_guard.{k}": v["conflicts"] for k, v in guard["inputs"].items()},
                  **{f"training_conflicts.{k}": v for k, v in tc["inputs"].items()},
                  "training_conflicts.built": tc["built"], "built.conflicts": built["conflicts"]}
        if set(guard["inputs"]) != {"replay", "scripts"} or set(tc["inputs"]) != {"replay", "scripts"}:
            return None, "the gate does not cover both inputs (replay, scripts)"
        targets = record["targets"]  # 7e8f46e: the script rows are P's complete b-min targets, as selected
        if (targets["verdict"], targets["source"]) != ("COMPLETE", TARGETS_SOURCE) or parent is None or targets["parent"] != parent:
            return None, "the script rows are not P's complete b-min targets"
        if targets["targets_sha256"] != guard["inputs"]["scripts"]["sha256"]:
            return None, "the gate's scripts input is not the selected targets.jsonl"
    except (AttributeError, KeyError, TypeError):
        return None, "the r4dose.json gate is missing a field"
    if any(not isinstance(v, int) or isinstance(v, bool) for v in counts.values()):
        return None, "a gate count is not an integer"
    bad = {k: v for k, v in counts.items() if v}
    return not bad, ("training file bound; " + (", ".join(f"{k} {v}" for k, v in bad.items()) if bad else
                                                f"all {len(counts)} conflict counts 0 under refuse"))


def headline(p_stem: str, c_stem: str) -> str:
    """Report only: eval_command.headline on heldout_wf for P and the child."""
    from halo_env import eval_command

    spec = json.loads(read_v3._card("evalspec").SPEC.read_text())
    got = eval_command.score(spec, "heldout_wf", [Path(p_stem), Path(c_stem)])
    return "; ".join(f"{who} {r['unseen']}/{r['unseen_n']}{'' if r['ok'] else ' (check failed)'}"
                     for who, r in zip(("P", "child"), got["runs"]))


def _screen_record(path: str | None, p_weights: str, child_weights: str, *, what: str = "screen",
                   exact: bool = True) -> dict[str, Any] | None:
    """A stage's --json record bound to these weights. ``exact=False`` takes a read record, whose bound also names its
    calibrations: only its two weights are checked."""
    try:
        record = json.loads(Path(path).read_text()) if path else None
    except (OSError, ValueError):
        raise Incomplete(f"the {what} record can't be read") from None
    want = {"parent_weights": p_weights, "child_weights": child_weights}
    bound = (record or {}).get("bound") or {}
    if record is not None and (bound if exact else {k: bound.get(k) for k in want}) != want:
        raise Incomplete(f"the {what} record is for other weights")
    return record


def stage1(args: argparse.Namespace, cal: Mapping[str, Any] | None = None, *, require_committed: bool = True,
           check_serving: bool = True) -> dict[str, Any]:  # fmt: skip
    """R23 stage 1: a flagged child's r4_wf ss0 read. CONTINUE means run the rest of the read as registered."""
    cal = cal if cal is not None else calibrations()[0]
    if cal.get("T") != STAGE1_T:
        raise Incomplete(f"R4CAL's T {cal.get('T')} is not the {STAGE1_T} R23 ruled for stage 1")
    screen_record = _screen_record(args.screen, cal["parent_weights"], args.child_weights) or {}
    if screen_record.get("verdict") != "PASS" or (screen_record.get("flag") or {}).get("flagged") is not True:
        return stage1_decide(None, screen_record)  # INCOMPLETE before any session is read
    ss0 = r4_ss0_pair(cal, args.child_weights, args.child_r4_ss0, require_committed=require_committed,
                      check_serving=check_serving)  # fmt: skip
    record = stage1_decide(ss0, screen_record)
    record["bound"] = {"calibration": CALIBRATION, "T": STAGE1_T, "parent_weights": cal["parent_weights"],
                       "child_weights": args.child_weights, "bank": cal["bank"], "p_sessions": cal["sessions"]}  # fmt: skip
    return record


def _guards_15_17(args: argparse.Namespace, p_weights: str, model: str | None, card: Any, spec: Mapping[str, Any]) -> tuple[dict, dict]:
    """Guards 15-17 from their runs: gencheck and bfcl_irrelevance, the gold probe (``model`` the child's served model
    name), the r4dose.json contamination gate, and the Tier 1 judge probe. ``(guards, judge)``. A run that can't be
    used leaves its conjuncts missing with the reason (lead 19:24Z via review finding F1): it never refuses the whole read."""
    def load(path):
        try:
            return json.loads(Path(path).read_text()) if path else None
        except (OSError, ValueError, TypeError) as exc:
            raise Incomplete(f"{type(exc).__name__} reading it") from None

    try:
        guards = dict(read_v3.gencheck_guards(args.gencheck_base, args.gencheck_noise, args.gencheck_child, args.gencheck_p,
                                              base_weights=p_weights, p_weights=p_weights, child_weights=args.child_weights))
    except Incomplete as why:
        guards = {"gencheck": (None, f"refused: {why}"), "bfcl_irrelevance": (None, f"refused: {why}")}
    try:
        gold = load(args.gold)
        if gold is None:
            guards["gold_probe"] = (None, "not given (--gold)")
        else:
            problem = card.gold_executor_problem(spec, gold)
            if problem:
                raise paired.NotComparable(problem)
            host = (((spec.get("banks") or {}).get(BANK) or {}).get("meta_fixed") or {}).get("compiler")
            if "compiler" not in gold:  # lead (F): the probe must name the interpreter host it ran on
                raise paired.NotComparable("the gold probe report names no compiler (interpreter host)")
            if not host or gold["compiler"] != host:
                raise paired.NotComparable(f"the gold probe ran on another interpreter host than spec.json's {BANK} compiler")
            guards["gold_probe"] = paired.gold_guardrail(gold, spec["gold_probe"], model=model, weights=args.child_weights)
    except (Incomplete, paired.NotComparable) as why:
        guards["gold_probe"] = (None, f"gold probe refused: {why}")
    try:
        guards["contamination"] = contamination(load(args.r4dose), parent=p_weights)
    except Incomplete as why:
        guards["contamination"] = (None, f"r4dose.json refused: {why}")
    try:
        runs = [load(x) for x in (args.p_probe, args.child_probe)]
        for run, weights in zip(runs, (p_weights, args.child_weights)):
            if ((run or {}).get("meta", {}).get("serving") or {}).get("weights") != weights:
                raise Incomplete("a probe run is not served on its side's weights")
        if P_PROBE_SHA256 is None or _sha(Path(args.p_probe).read_bytes()) != P_PROBE_SHA256:
            raise Incomplete("the P probe run is not the pinned one (P_PROBE_SHA256)")
        judge = probe(args.probe_items, *runs)
    except Incomplete as why:
        judge = {n: (None, f"judge probe refused: {why}") for n in JUDGE_CONJUNCTS}
    return guards, judge


def _session_model(stem: str) -> str | None:
    """The served model name in an eval session's meta (the gold probe's candidate name)."""
    return read_v3._card("evalspec").load(stem)[0].get("model")


def trigger(args: argparse.Namespace, cals: tuple[Mapping[str, Any], Mapping[str, Any]] | None = None, *,
            require_committed: bool = True, check_serving: bool = True) -> dict[str, Any]:  # fmt: skip
    """R23's 40% arm trigger on b-min, report only: guards 14-17 from their runs, the screen record and the stage1 (or
    read) record. Never writes b-min's verdict."""
    cal, v3cal = cals if cals is not None else calibrations()
    p_weights = cal["parent_weights"]
    if v3cal["parent_weights"] != p_weights:
        raise Incomplete("CALIB-V3's P is not R4CAL's P")
    card = read_v3._card("evalspec")
    spec = json.loads(card.SPEC.read_text())
    screen_record = _screen_record(args.screen, p_weights, args.child_weights)
    r4_record = (_screen_record(args.r4_record, p_weights, args.child_weights, what="stage1 or read", exact=False)
                 if args.r4_record else None)  # an unflagged child (0.3P <= C < 0.6P) has a read record, not stage1's
    try:
        v3 = v3_retention_pair(v3cal, args.child_weights, args.child_v3, require_committed=require_committed,
                               check_serving=check_serving)  # fmt: skip
        model = _session_model(args.child_v3)
    except Incomplete as why:
        v3, model, refused = None, None, str(why)
    else:
        refused = None
    guards, judge = _guards_15_17(args, p_weights, model, card, spec)
    record = trigger_decide(screen_record, r4_record, v3, guards, judge, {"v3_T": v3cal["T"], "v3_t": v3cal["t"]})
    if refused:
        record["report"]["refused v3_wf ss0"] = refused
    record["bound"] = {"v3_calibration": V3_CALIBRATION, "v3_T": v3cal["T"], "v3_t": v3cal["t"], "parent_weights": p_weights,
                       "child_weights": args.child_weights}  # fmt: skip
    return record


def read(args: argparse.Namespace, cals: tuple[Mapping[str, Any], Mapping[str, Any]] | None = None, *,
         require_committed: bool = True, check_serving: bool = True) -> dict[str, Any]:  # fmt: skip
    cal, v3cal = cals if cals is not None else calibrations()
    p_weights = cal["parent_weights"]
    if v3cal["parent_weights"] != p_weights:
        raise Incomplete("CALIB-V3's P is not R4CAL's P")
    card = read_v3._card("evalspec")
    spec = json.loads(card.SPEC.read_text())
    dev_t = ((card.bar(spec, "workflow").get("family_veto")) or {}).get("t")
    screen_record = _screen_record(args.screen, p_weights, args.child_weights)
    kw = {"require_committed": require_committed, "check_serving": check_serving}
    refused: dict[str, str] = {}

    def attempt(name, fn):
        try:
            return fn()
        except Incomplete as why:
            refused[name] = str(why)
            return None

    r4 = attempt("r4_wf", lambda: r4_pairs(cal, args.child_weights, args.child_r4, **kw))
    if r4 is None:  # the ss0 pair alone decides (it checks P's three sessions against R4CAL too); ss1, ss2 are report only
        ss0 = attempt("r4_wf ss0", lambda: r4_ss0_pair(cal, args.child_weights, args.child_r4[0], **kw))
        r4 = {} if ss0 is None else {VERDICT_SEED: ss0}
        if ss0 is not None:
            refused["r4_wf ss1, ss2"] = refused.pop("r4_wf")  # review: report only, never blocks KEEP
    v3 = attempt("v3_wf ss0", lambda: v3_retention_pair(v3cal, args.child_weights, args.child_v3, **kw))
    cur = attempt("curated", lambda: read_v3.climb_pair(args.child_weights, p_weights, *args.curated, "curated"))
    dev = attempt("dev", lambda: read_v3.climb_pair(args.child_weights, p_weights, *args.dev, "dev"))
    model = (cur or {}).get("model")
    if model is None and v3 is not None:  # R29 (peer review #4): --curated missing or refused; trigger()'s source, read only
        model = attempt("child model", lambda: _session_model(args.child_v3))  # after the session passed its checks
    guards, judge = _guards_15_17(args, p_weights, model, card, spec)
    report = {f"refused {k}": v for k, v in refused.items()}
    if args.headline:
        report["headline"] = headline(*args.headline)
    if args.tier2:
        report["tier2"] = Path(args.tier2).read_text().strip()[:2000]
    record = decide(r4, (dev or {}).get("out"), (cur or {}).get("out"), v3, guards, judge, screen_record,
                    {"T": cal["T"], "t": cal["t"], "dev_t": dev_t, "v3_T": v3cal["T"], "v3_t": v3cal["t"]}, report)
    record["bound"] = {"calibration": CALIBRATION, "v3_calibration": V3_CALIBRATION, "T": cal["T"], "t": cal["t"],
                       "dev_t": dev_t, "v3_T": v3cal["T"], "v3_t": v3cal["t"], "parent_weights": p_weights,
                       "child_weights": args.child_weights, "bank": cal["bank"], "p_sessions": cal["sessions"]}  # fmt: skip
    return record


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("screen", help="guard 12: the train compile screen")
    s.add_argument("--p_compile", required=True)
    s.add_argument("--child_compile", required=True)
    s.add_argument("--child_weights", required=True)
    s.add_argument("--json")
    g = sub.add_parser("stage1", help="R23: a flagged child's r4_wf ss0 read, before the rest")
    g.add_argument("--child_weights", required=True)
    g.add_argument("--screen", required=True, help="the screen stage's --json record")
    g.add_argument("--child_r4_ss0", required=True, help="the child's r4_wf session at sampling seed 0")
    g.add_argument("--json")
    tg = sub.add_parser("trigger", help="R23: the 40% arm trigger on b-min (guards 14-17), report only")
    tg.add_argument("--child_weights", required=True)
    tg.add_argument("--screen", required=True, help="the screen stage's --json record")
    tg.add_argument("--r4_record", help="the stage1 (or read) --json record; not needed after a screen KILL")
    tg.add_argument("--child_v3", required=True, help="the child's v3_wf session at sampling seed 0")
    tg.add_argument("--gold")
    tg.add_argument("--r4dose", help="r4dose.json of the built training file (its gate section)")
    for name in ("base", "noise", "child", "p"):
        tg.add_argument(f"--gencheck_{name}", required=True)
    tg.add_argument("--probe_items", required=True)
    tg.add_argument("--p_probe", required=True)
    tg.add_argument("--child_probe", required=True)
    tg.add_argument("--json")
    r = sub.add_parser("read", help="the r4_wf read with guards 13-17")
    r.add_argument("--child_weights", required=True)
    r.add_argument("--screen", help="the screen stage's --json record")
    r.add_argument("--child_r4", nargs=3, required=True, help="the child's r4_wf sessions at sampling seeds 0, 1, 2")
    r.add_argument("--child_v3", required=True, help="the child's v3_wf session at sampling seed 0")
    r.add_argument("--curated", nargs=2, required=True, metavar=("P", "CHILD"))
    r.add_argument("--dev", nargs=2, required=True, metavar=("P", "CHILD"))
    r.add_argument("--gold")
    r.add_argument("--r4dose", help="r4dose.json of the built training file (its gate section)")
    for name in ("base", "noise", "child", "p"):
        r.add_argument(f"--gencheck_{name}", required=True)
    r.add_argument("--probe_items", required=True)
    r.add_argument("--p_probe", required=True)
    r.add_argument("--child_probe", required=True)
    r.add_argument("--headline", nargs=2, metavar=("P", "CHILD"), help="heldout_wf stems, report only")
    r.add_argument("--tier2", help="Tier 2's judge_drift output, report only")
    r.add_argument("--json")
    args = ap.parse_args(argv)
    name = {"screen": "R4SCREEN", "stage1": "R4STAGE1", "trigger": "R4TRIGGER"}.get(args.stage, "R4READ")
    try:
        if args.stage == "screen":
            record = screen(args, calibrations()[0]["parent_weights"])
        elif args.stage == "stage1":
            record = stage1(args)
        elif args.stage == "trigger":
            record = trigger(args)
        else:
            record = read(args)
    except Incomplete as why:
        record = {"verdict": "INCOMPLETE", "refused": str(why)}
        print(f"{name} INCOMPLETE: {why}")
    except Exception as exc:  # noqa: BLE001  (a crash is never a verdict; its message may name a prompt)
        record = {"verdict": "INCOMPLETE", "refused": f"the read stopped on {type(exc).__name__}"}
        print(f"{name} INCOMPLETE: {record['refused']}")
    else:
        print("\n".join(render(record, name)))
    if args.json:
        Path(args.json).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    return EXIT[record["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
