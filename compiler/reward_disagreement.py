"""Reward disagreement between the two executors on frozen GRPO rollouts (pilot).

    python compiler/reward_disagreement.py --arm <label>=<completions dir> [--arm ...] --dataset <compile-grpo dir> \
        --out results/workflow_mode/reward-disagreement [--judge hash|none] [--steps 1-40] [--max_workers 16]

Each rollout in Halo's saved completions (``<output_dir>/completions/completions_<step>/rank*.parquet``) is the policy's
conversation on one train row: the prompt, one or two replies, and between them a compiler repair message or a
cut-off/empty nudge. Training paid it ``environment_reward``, the workflow-mode ladder on the row's 4 unseen worlds
(the dataset row's ``unseen_seeds``, noop-cap-1 already applied). This replays every rollout through both executors on
those same worlds with the training ladder (``cost_weight`` 0, ``repair_discount`` 1, r_invalid 0.05):

- **workflow mode** (``CompileCore``, ``format`` js, the pinned bridge): the replies in their recorded order. Where no
  judge is involved, this must give back the logged reward exactly: that is the reproduction gate.
- **code mode** (``CodemodeCore``, Pi's QuickJS): the same replies in the same order. Code mode asks for a second reply
  only when it cannot run the first (a syntax error), or after a cut-off or empty reply. A first reply the compiler
  refused but QuickJS runs is paid as is. Where code mode wants a second reply that was written in answer to compiler
  diagnostics, that reply is a stand-in (``cm_standin``): code mode would have shown QuickJS's error instead.

The judge. Training's judge was the policy's own server, whose answers the completions don't keep, so a rollout whose
script calls ``models.classify`` (or ``tools.extract_fields``) can't be checked against its logged reward. ``--judge
none`` answers no judge call and marks every rollout that made one ``judged``; those are left out of the exact
comparison. ``--judge hash`` answers each request from the sha256 of (seed, the request as canonical JSON): the same
request on the same world gets the same answer in both executors, and ``judge_requests`` records whether the two
executors sent the same requests at all (needed before any model-judge cache keyed by request can be trusted).

Group = (arm, step, prompt): 8 rollouts. Within-group order compares ladder rungs (rewards are exact multiples of
0.025 here), ties included; a group is degenerate when every reward is equal (drop_degenerate_groups removes it).
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

WORK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WORK / "halo_env"), str(WORK / "worlds"), str(WORK / "bridge")]

LADDER = {"cost_weight": 0, "repair_discount": 1}
K = 4
TURN = re.compile(r"^\[(user|assistant)\] ", re.M)


# --- reading the completions ------------------------------------------------------------------------------------------

def split_turns(completion: str) -> list[tuple[str, str]]:
    marks = list(TURN.finditer(completion))
    out = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(completion)
        out.append((m.group(1), completion[m.end():end].rstrip("\n")))
    return out


def turn_kinds(turns: list[tuple[str, str]], length_nudge: str, empty_nudge: str) -> list[str]:
    kinds = []
    for role, text in turns:
        if role == "assistant":
            kinds.append("A")
        elif text.strip() == length_nudge.strip():
            kinds.append("uL")
        elif text.strip() == empty_nudge.strip():
            kinds.append("uE")
        else:
            kinds.append("u")
    return kinds


def load_arm(label: str, cdir: str, steps: set[int] | None) -> tuple[list[dict], dict]:
    """Rows from every complete train step (both ranks present; the newest step is skipped while a run writes)."""
    from halo_env import js_surface

    dirs = sorted(d for d in glob.glob(f"{cdir}/completions_?????") if re.search(r"completions_\d{5}$", d))
    info = {"dir": cdir, "steps": [], "skipped": []}
    rows = []
    import pandas as pd

    for d in dirs:
        step = int(d[-5:])
        parts = sorted(glob.glob(d + "/rank*.parquet"))
        if steps is not None and step not in steps:
            continue
        if len(parts) < 2:
            info["skipped"].append({"step": step, "why": f"{len(parts)} rank file(s)"})
            continue
        info["steps"].append(step)
        df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        for i, r in df.iterrows():
            turns = split_turns(r["completion"])
            kinds = turn_kinds(turns, js_surface.LENGTH_NUDGE, js_surface.EMPTY_NUDGE)
            rows.append({"arm": label, "step": step, "pos": i, "prompt": r["prompt"], "kinds": kinds,
                         "replies": [t for (role, t) in turns if role == "assistant"],
                         "logged": round(float(r["environment_reward"]), 6),  # stored as float32
                         "advantage": float(r["advantage"])})
    return rows, info


# --- replaying ---------------------------------------------------------------------------------------------------------

class SequenceClient:
    """Answers the n-th chat request with the n-th recorded reply. A reply followed by a length nudge finished on
    length; one followed by the empty nudge was empty. Past the recorded replies: no reply (``exhausted``)."""

    def __init__(self, replies: list[str], finishes: list[str]):
        self.replies, self.finishes, self.n = replies, finishes, 0
        self.exhausted = False

    def create(self, **body: Any) -> dict[str, Any]:
        i = self.n
        self.n += 1
        if i >= len(self.replies):
            self.exhausted = True
            return {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
        return {"choices": [{"message": {"content": self.replies[i]}, "finish_reason": self.finishes[i]}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0}}


def finishes_for(kinds: list[str], n_replies: int) -> list[str]:
    out = []
    a = [i for i, k in enumerate(kinds) if k == "A"]
    for j, idx in enumerate(a):
        nxt = kinds[idx + 1] if idx + 1 < len(kinds) else None
        out.append("length" if nxt == "uL" else "stop")
    return out[:n_replies]


def canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def hash_answer(request: dict, seed: int) -> dict:
    """A deterministic stand-in judge: each question answered from sha256(seed, state, question id, question), so the
    answer doesn't depend on which other questions came in the same request."""
    answers = {}
    for qid, q in (request.get("questions") or {}).items():
        b = hashlib.sha256(f"{seed}|{canon({'state': request.get('state'), 'qid': qid, 'question': q})}".encode()).digest()[0]
        crit = q.get("criteria")
        t = q.get("type")
        if t == "noul":
            answers[qid] = {"type": "noul", "noul": 0.9 if b % 2 == 0 else 0.1}
        elif t == "choice":
            keys = sorted(crit) if isinstance(crit, dict) else list(crit or [])
            pick = keys[b % len(keys)]
            answers[qid] = {"type": "choice", "choice": pick, "probabilities": {k: 1.0 if k == pick else 0.0 for k in keys},
                            "confidence": 1.0}
        elif t == "score":
            answers[qid] = {"type": "score", "score": float(b % len(crit or [])), "confidence": 1.0}
        else:
            raise ValueError(f"hash judge: unknown question type {t!r}")
    return {"answers": answers}


_local = threading.local()


def adapters_for(family: Any, seed: int):
    """Per world: the judge (by --judge) and a run_node that refuses (no extract call is answered); both log. Called on
    the episode's thread; the bridge calls the adapters from its own threads, so they close over what they need."""
    log, judge = _local.log, _local.judge

    def run_judge(request: dict) -> dict:
        # The interpreter's request also carries run ids, a cancel event and the step path; a judge reads only the state
        # and the questions. One entry per question: the executors may bundle questions differently.
        for qid, q in sorted((request.get("questions") or {}).items()):
            log.append({"seed": int(seed), "kind": "judge", "request": canon({"state": request.get("state"), "qid": qid, "question": q})})
        if judge == "hash":
            return hash_answer(request, int(seed))
        raise RuntimeError("reward_disagreement: judge call with --judge none")

    def run_node(request: dict) -> Any:
        log.append({"seed": int(seed), "kind": "node", "request": canon(request)})
        raise RuntimeError("reward_disagreement: extract/node call is not answered in this pilot")

    return run_node, run_judge


def build_cores(args: argparse.Namespace) -> dict[str, Any]:
    from halo_env import codemode_mode
    from halo_env.compile_core import CompileCore

    wf = CompileCore(worlds="halo_worlds", runner="agentrun_bridge:Runner", runner_kwargs={"timeout": 120},
                     node_adapters="openai", node_base_url="http://127.0.0.1:9/v1", node_model="unused",
                     k_unseen=K, run_target=False, format="js", ladder=LADDER, adapters_for=adapters_for)
    wf.require_compiler()
    cm = codemode_mode.CodemodeCore("halo_worlds", run_judge=_refuse, run_node=_refuse, k_unseen=K, run_target=False,
                                    timeout_s=args.codemode_timeout, ladder=LADDER, adapters_for=adapters_for)
    return {"wf": wf, "cm": cm}


def _refuse(_request: dict) -> Any:
    raise RuntimeError("reward_disagreement: adapters_for answers every call")


def replay(row: dict, cores: dict, judge: str) -> dict:
    from halo_env import codemode_mode, lite

    samp = lite.Sampling(model="replay", temperature=0.0, top_p=1.0, max_tokens=1, extra_body={})
    base = {"id": f"{row['arm']}/{row['step']}/{row['pos']}", "family_id": row["family_id"], "split": "train",
            "prompt_seed": row["prompt_seed"], "unseen_seeds": row["unseen_seeds"], "prompt": row["prompt"]}
    finishes = finishes_for(row["kinds"], len(row["replies"]))
    # Halo's env counts a cut-off or empty reply's recovery against max_turns (2); the lite loop doesn't, so a recorded
    # recovery takes one turn off the lite budget here. The cut-off is the policy's, so both executors see it.
    turns = 2 - sum(k in ("uL", "uE") for k in row["kinds"])
    out: dict[str, Any] = {}
    for arm in ("wf", "cm"):
        _local.log, _local.judge = [], judge
        client = SequenceClient(row["replies"], finishes)
        t0 = time.monotonic()
        try:
            if arm == "wf":
                rec, traj = lite.compile_episode(cores["wf"], client, samp, base, max_turns=turns, max_recoveries=1)
            else:
                rec, traj = codemode_mode.codemode_episode(cores["cm"], client, samp, base, max_turns=turns)
        except Exception as exc:  # one row's failure must not lose the rest
            out[arm] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            continue
        record = traj.get("record") or {}
        runs = [r for r in record.get("runs") or [] if r.get("role") == "unseen"]
        out[arm] = {
            "reward": rec.get("reward"), "stage": record.get("final_stage"), "error": rec.get("error"),
            "replies_used": client.n, "exhausted": client.exhausted,
            "first_stage": ((record.get("attempts") or [{}])[0]).get("stage"),
            "first_errors": [str(e)[:200] for e in (((record.get("attempts") or [{}])[0]).get("errors") or [])][:3],
            "unseen_passed": sum(1 for r in runs if r.get("passed")),
            "run_errors": sorted({str((r.get("error") or {}).get("code") if isinstance(r.get("error"), dict) else r.get("error"))[:60]
                                  for r in runs if not r.get("passed")}),
            "judge_calls": sum(1 for e in _local.log if e["kind"] == "judge"),
            "node_calls": sum(1 for e in _local.log if e["kind"] == "node"),
            "requests": sorted(hashlib.sha256(f"{e['seed']}|{e['request']}".encode()).hexdigest()[:16] for e in _local.log),
            "request_samples": [{"seed": e["seed"], "kind": e["kind"], "request": e["request"][:6000]} for e in _local.log[:2]],
            "wall_s": round(time.monotonic() - t0, 2),
        }
    return out


# --- the report --------------------------------------------------------------------------------------------------------

def order_signature(rewards: list[float]) -> tuple:
    """Pairwise order of a group's rollouts: for i<j, -1/0/1."""
    q = [round(r * 40) for r in rewards]  # ladder rungs are multiples of 0.025
    return tuple((q[i] > q[j]) - (q[i] < q[j]) for i in range(len(q)) for j in range(i + 1, len(q)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", action="append", default=[], help="<label>=<completions dir>[@a-b]")
    ap.add_argument("--dataset", help="the arms' compile-grpo dataset dir (load_from_disk)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge", choices=("none", "hash"), default="none")
    ap.add_argument("--steps", default=None, help="a-b, inclusive")
    ap.add_argument("--limit", type=int, default=0, help="first N rollouts only (smoke)")
    ap.add_argument("--max_workers", type=int, default=16)
    ap.add_argument("--codemode_timeout", type=float, default=120.0)
    ap.add_argument("--summarize", help="re-summarize an earlier <out>.episodes.json; nothing is replayed")
    args = ap.parse_args(argv)
    if args.summarize:
        ep = json.loads(Path(args.summarize).read_text())
        summary = summarize(ep["episodes"])
        summary.update(arms=ep["arms"], judge=ep["judge"], wall_s=ep["wall_s"], ladder=LADDER, k_unseen=K)
        if args.arm:
            summary["rule_examples"] = rule_examples(ep["episodes"], dict(a.split("=", 1) for a in args.arm))
        Path(args.out + ".json").write_text(json.dumps(summary, indent=1) + "\n")
        print(json.dumps({k: summary[k] for k in ("rollouts", "gate", "rollout_disagreement", "rules", "groups")}, indent=1))
        return 0

    import datasets

    steps = None
    if args.steps:
        a, b = map(int, args.steps.split("-"))
        steps = set(range(a, b + 1))
    train = datasets.load_from_disk(args.dataset)["train"]
    by_prompt = {}
    for r in train:
        assert r["prompt"] not in by_prompt, "two train rows share a prompt"
        by_prompt[r["prompt"]] = r
    rows, arms = [], {}
    for spec in args.arm:
        label, cdir = spec.split("=", 1)
        arm_steps = steps
        if "@" in cdir:  # <label>=<dir>@a-b: this arm's steps
            cdir, rng = cdir.rsplit("@", 1)
            a, b = map(int, rng.split("-"))
            arm_steps = set(range(a, b + 1))
        r, info = load_arm(label, cdir, arm_steps)
        rows += r
        arms[label] = info
    for r in rows:
        d = by_prompt[r["prompt"]]
        r.update(family_id=d["family_id"], prompt_seed=int(d["prompt_seed"]), unseen_seeds=[int(s) for s in d["unseen_seeds"]], row_id=d["id"])
    if args.limit:
        rows = rows[:args.limit]
    cores = build_cores(args)
    t0 = time.monotonic()
    from concurrent.futures import ThreadPoolExecutor

    def one(row: dict) -> dict:
        try:
            return replay(row, cores, args.judge)
        except Exception as exc:  # one row's failure must not lose the rest
            return {"wf": {"error": f"crashed: {exc!r}"[:300]}, "cm": {"error": f"crashed: {exc!r}"[:300]}}

    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
        results = list(pool.map(one, rows))
    wall = time.monotonic() - t0

    episodes = []
    for row, res in zip(rows, results, strict=True):
        wf, cm = res.get("wf") or {}, res.get("cm") or {}
        judged = bool((wf.get("judge_calls") or 0) + (wf.get("node_calls") or 0) + (cm.get("judge_calls") or 0) + (cm.get("node_calls") or 0))
        episodes.append({
            "arm": row["arm"], "step": row["step"], "pos": row["pos"], "row_id": row["row_id"], "family_id": row["family_id"],
            "kinds": "-".join(row["kinds"]), "logged": row["logged"], "advantage": row["advantage"], "judged": judged,
            "wf": wf, "cm": cm,
            "cm_standin": bool(cm.get("replies_used", 0) >= 2 and "u" in row["kinds"][1:]),  # [0] is the prompt
            "same_requests": wf.get("requests") == cm.get("requests") if judged else None,
        })
    Path(args.out + ".episodes.json").write_text(json.dumps({"arms": arms, "judge": args.judge, "wall_s": round(wall, 1),
                                                             "episodes": episodes}, indent=0) + "\n")
    summary = summarize(episodes)
    summary.update(arms=arms, judge=args.judge, wall_s=round(wall, 1), ladder=LADDER, k_unseen=K)
    Path(args.out + ".json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k in ("rollouts", "gate", "rollout_disagreement", "groups")}, indent=1))
    return 0


CAUSES = (  # report labels for the compiler's first-reply diagnostic; the first needle found names it
    ("try/catch around a call", "try/catch around"),
    ("async callback outside Promise.all(map)", "An async function can only be"),
    ("Promise.all element not a call", "Each element of Promise.all"),
    ("reads a field the value lacks", "has no field"),
    ("tool argument missing or unknown", "needs the argument"),
    ("tool argument missing or unknown", "has no argument"),
    ("undefined name", "is not defined"),
    ("used before declared", "is used before it is declared"),
    ("effect inside a helper function", "inside a helper function"),
    ("effect not awaited where made", "must be awaited where it is made"),
    ("non-literal question", "must be a literal"),
    ("does not parse", "does not parse"),
)


def cause(errors: list[str]) -> str:
    errs = " | ".join(errors or [])
    return next((label for label, needle in CAUSES if needle in errs), "other: " + errs[:70])


def rule(e: dict) -> str:
    """Why the two executors paid one rollout differently, by which reply each one ran."""
    wf, cm = e["wf"], e["cm"]
    if wf["replies_used"] == cm["replies_used"]:
        if e["cm_standin"]:
            return "stand-in reply (both refused the first)"
        if wf["stage"] != cm["stage"]:
            return f"same script, compiler {wf['stage']}, QuickJS {cm['stage']}"
        return "same script, different runs"
    if cm["replies_used"] < wf["replies_used"]:
        return "compiler refused, QuickJS ran it: " + cause(wf["first_errors"])
    return "QuickJS refused, compiler ran it"


def rule_examples(episodes: list[dict], dirs: dict[str, str]) -> dict:
    """One rollout per rule, among the unjudged gate-matched rollouts whose rewards differ: the earliest by (arm, step,
    position), with the first reply as the policy wrote it (read back from the completions parquet)."""
    import pandas as pd

    exact = [e for e in episodes if not e["judged"] and "reward" in e["wf"] and "reward" in e["cm"]
             and abs(e["wf"]["reward"] - e["logged"]) < 1e-9 and abs(e["cm"]["reward"] - e["logged"]) >= 1e-9]
    picks: dict[tuple[str, str], dict] = {}
    for e in sorted(exact, key=lambda e: (e["arm"], e["step"], e["pos"])):
        side = "cm pays more" if e["cm"]["reward"] > e["logged"] else "wf pays more"
        picks.setdefault((rule(e), side), e)
    frames: dict[tuple[str, int], Any] = {}
    out = {}
    for (r, side), e in sorted(picks.items()):
        key = (e["arm"], e["step"])
        if key not in frames:
            parts = sorted(glob.glob(f"{dirs[e['arm']]}/completions_{e['step']:05d}/rank*.parquet"))
            frames[key] = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        turns = split_turns(frames[key].iloc[e["pos"]]["completion"])
        first = next(t for role, t in turns if role == "assistant")
        out.setdefault(r, {})[side] = {"arm": e["arm"], "step": e["step"], "pos": e["pos"], "family": e["family_id"],
                                       "logged": e["logged"], "cm": e["cm"]["reward"],
                                       "first_errors": e["wf"].get("first_errors"), "first_reply": first}
    return out


def advantage_sign(rewards: list[float]) -> list[int]:
    """The sign of each rollout's advantage, r - group mean. Checked against the logged advantages in summarize."""
    m = sum(rewards) / len(rewards)
    return [(r - m > 1e-9) - (r - m < -1e-9) for r in rewards]


def summarize(episodes: list[dict]) -> dict:
    s: dict[str, Any] = {"rollouts": len(episodes)}
    by_arm = collections.defaultdict(list)
    for e in episodes:
        by_arm[e["arm"]].append(e)
    if len(by_arm) > 1:
        s["by_arm"] = {a: summarize(es) for a, es in sorted(by_arm.items())}
    ok = [e for e in episodes if "reward" in e["wf"] and "reward" in e["cm"]]
    s["replay_errors"] = len(episodes) - len(ok)
    exact = [e for e in ok if not e["judged"]]
    gate = collections.Counter("match" if abs(e["wf"]["reward"] - e["logged"]) < 1e-9 else "mismatch" for e in exact)
    s["gate"] = {"unjudged": len(exact), **gate,
                 "mismatches": [{k: e[k] for k in ("arm", "step", "pos", "row_id", "kinds", "logged")} | {"wf": e["wf"]["reward"], "wf_stage": e["wf"]["stage"]}
                                for e in exact if abs(e["wf"]["reward"] - e["logged"]) >= 1e-9][:40]}
    s["judged"] = {"rollouts": sum(e["judged"] for e in ok),
                   "same_requests_both_executors": collections.Counter(str(e["same_requests"]) for e in ok if e["judged"]),
                   "same_requests_when_both_ran_the_same_reply": collections.Counter(
                       str(e["same_requests"]) for e in ok if e["judged"] and e["wf"]["replies_used"] == e["cm"]["replies_used"]
                       and e["wf"]["stage"] == e["cm"]["stage"] == "ran")}
    judged = [e for e in ok if e["judged"]]
    jdiff = [e for e in judged if abs(e["cm"]["reward"] - e["wf"]["reward"]) >= 1e-9]
    jrules = collections.defaultdict(collections.Counter)
    for e in jdiff:
        jrules[rule(e)]["cm pays more" if e["cm"]["reward"] > e["wf"]["reward"] else "wf pays more"] += 1
    s["judged"].update({
        "adapter_errors": sum(any("adapter_error" in str(x) for x in e["wf"]["run_errors"] + e["cm"]["run_errors"]) for e in judged),
        "replayed_wf_vs_replayed_cm_differ": len(jdiff), "share": round(len(jdiff) / max(1, len(judged)), 4),
        "rules": {k: dict(v) for k, v in sorted(jrules.items(), key=lambda kv: -sum(kv[1].values()))}})
    exact = [e for e in exact if abs(e["wf"]["reward"] - e["logged"]) < 1e-9]  # gate misses out: the replay isn't the run
    diff = [e for e in exact if abs(e["cm"]["reward"] - e["logged"]) >= 1e-9]
    s["rollout_disagreement"] = {
        "unjudged": len(exact), "differ": len(diff), "share": round(len(diff) / max(1, len(exact)), 4),
        "cm_pays_more": sum(e["cm"]["reward"] > e["logged"] for e in diff), "wf_pays_more": sum(e["cm"]["reward"] < e["logged"] for e in diff),
        "cm_pays_more_floor_only": sum(e["cm"]["reward"] > e["logged"] and e["cm"]["reward"] <= 0.1 for e in diff),
        "cm_passes_more_unseen": sum(e["cm"]["unseen_passed"] > e["wf"]["unseen_passed"] for e in diff),
        "wf_passes_more_unseen": sum(e["cm"]["unseen_passed"] < e["wf"]["unseen_passed"] for e in diff),
        "differ_without_standin": sum(1 for e in diff if not e["cm_standin"]), "standin_rollouts": sum(e["cm_standin"] for e in exact),
    }
    rules = collections.defaultdict(collections.Counter)
    for e in diff:
        rules[rule(e)]["cm pays more" if e["cm"]["reward"] > e["logged"] else "wf pays more"] += 1
    s["rules"] = {k: dict(v) for k, v in sorted(rules.items(), key=lambda kv: -sum(kv[1].values()))}
    s["cm_pays_more_examples"] = [{k: e[k] for k in ("arm", "step", "pos", "row_id", "logged")} | {"cm": e["cm"]["reward"], "rule": rule(e)}
                                  for e in diff if e["cm"]["reward"] > e["logged"]][:60]
    groups = collections.defaultdict(list)
    for e in episodes:
        groups[(e["arm"], e["step"], e["row_id"])].append(e)
    g = collections.Counter()
    for key, es in groups.items():
        if any(x not in exact for x in es):
            g["with a judged, errored or gate-miss rollout"] += 1
            continue
        g["clean"] += 1
        lw, lc = [x["logged"] for x in es], [x["cm"]["reward"] for x in es]
        floor = lambda rs: [max(r, 0.1) for r in rs]  # 0.05 (invalid) and 0.1 (ran, no pass) as one rung: both pass 0
        g["order changes, 0.05 and 0.1 merged"] += order_signature(floor(lw)) != order_signature(floor(lc))
        if order_signature(lw) != order_signature(lc):
            g["order changes"] += 1
            if all(not x["cm_standin"] for x in es):
                g["order changes, no stand-in"] += 1
        dw, dc = len(set(lw)) == 1, len(set(lc)) == 1
        g[f"degenerate wf={dw} cm={dc}"] += 1
        sw, sc = advantage_sign(lw), advantage_sign(lc)
        # + <-> - reverses a rollout's gradient direction; 0 <-> nonzero only means its group enters or leaves the
        # gradient (one executor all-equal), which the degenerate rows already count.
        reversals = sum(a * b == -1 for a, b in zip(sw, sc))
        g["rollouts whose advantage sign reverses (+ <-> -)"] += reversals
        g["groups with a reversal"] += bool(reversals)
        g["rollouts whose advantage goes 0 <-> nonzero"] += sum(a != b and a * b == 0 for a, b in zip(sw, sc))
        g["logged advantage sign == sign(r - group mean)"] += all(
            ((x["advantage"] > 1e-6) - (x["advantage"] < -1e-6)) == a for x, a in zip(es, sw))
    s["groups"] = dict(g)
    # Without the floor: 0.05 (refused) and 0.1 (ran, passed nothing) both pass 0 runs, and the gap between them is a
    # ladder artifact, not an executor property.
    fl = lambda r: max(r, 0.1)
    diff_nf = [e for e in exact if abs(fl(e["cm"]["reward"]) - fl(e["logged"])) >= 1e-9]
    s["rollout_disagreement_without_floor"] = {
        "unjudged": len(exact), "differ": len(diff_nf), "share": round(len(diff_nf) / max(1, len(exact)), 4),
        "cm_pays_more": sum(e["cm"]["reward"] > e["logged"] for e in diff_nf),
        "wf_pays_more": sum(e["cm"]["reward"] < e["logged"] for e in diff_nf)}
    s["by_step_bucket"] = {}
    for lo in (1, 17, 33, 49):
        hi = lo + 15
        ex = [e for e in exact if lo <= e["step"] <= hi]
        d1 = [e for e in ex if abs(e["cm"]["reward"] - e["logged"]) >= 1e-9]
        d2 = [e for e in ex if abs(fl(e["cm"]["reward"]) - fl(e["logged"])) >= 1e-9]
        gb = collections.Counter()
        for key, es in groups.items():
            if not lo <= key[1] <= hi or any(x not in exact for x in es):
                continue
            lw, lc = [x["logged"] for x in es], [x["cm"]["reward"] for x in es]
            gb["clean groups"] += 1
            gb["order changes"] += order_signature(lw) != order_signature(lc)
            gb["order changes, without floor"] += order_signature([fl(r) for r in lw]) != order_signature([fl(r) for r in lc])
        s["by_step_bucket"][f"{lo}-{hi}"] = {
            "unjudged": len(ex), "differ": len(d1), "differ_without_floor": len(d2),
            "cm_pays_more": sum(e["cm"]["reward"] > e["logged"] for e in d1),
            "cm_pays_more_without_floor": sum(e["cm"]["reward"] > e["logged"] for e in d2),
            "wf_pays_more": sum(e["cm"]["reward"] < e["logged"] for e in d1),
            "mean_logged_reward": round(sum(e["logged"] for e in ex) / max(1, len(ex)), 4), **gb}
    # Every group, judged rollouts included: replayed workflow against replayed code mode, one stand-in judge for both.
    ga = collections.Counter()
    for key, es in groups.items():
        if any(x not in ok for x in es):
            ga["with errored rollout"] += 1
            continue
        ga["groups"] += 1
        lw, lc = [x["wf"]["reward"] for x in es], [x["cm"]["reward"] for x in es]
        ga["order changes"] += order_signature(lw) != order_signature(lc)
        ga["order changes, 0.05 and 0.1 merged"] += order_signature([max(r, 0.1) for r in lw]) != order_signature([max(r, 0.1) for r in lc])
        ga[f"degenerate wf={len(set(lw)) == 1} cm={len(set(lc)) == 1}"] += 1
    s["groups_all_replayed"] = dict(ga)
    return s


if __name__ == "__main__":
    sys.exit(main())
