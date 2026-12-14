"""BMIN-SELECT: at most one verified first reply per harvest prompt (rung 4 b-min). No model, world or compiler.

Input: a prompt manifest (results/r4harvest: the 384 harvest prompts, or the 32-prompt yield screen) and the verify
driver's records, one per (prompt, generation subseed): the parent's first reply, kept verbatim, with what it did on the
prompt's own world (``target``), the four search worlds and the four hidden worlds under the parent's frozen judge
(``p``) and under the program oracle (``oracle``).

An attempt survives when none of ``REASONS`` holds (the registered verifier, Astra r11 item 2): the first reply itself
compiles with no wrapper and no uncalled function (nothing is repaired); under the parent's judge it passes the target,
every search world and every hidden world (the family's checker: outputs, writes, forbidden side effects, hand-overs);
under the oracle's answers it takes, on each of the nine, the branch that world requires (act, hand over or no action),
every question it asks is one of the procedure's, and on a judged family it asks at least one; and the prompt's nine
worlds hold both a clear action and a counterexample (no action or a hand-over), so both branches were run.

The oracle check is branch agreement only (rung-2 BVERIFY-REPRO). The branch a run took is read from what it left in
the world, as the verify driver records it (``effects.changed``: the tables differ from before the run; ``handover``:
the world accepted a call to a hand-over tool): never from an option id, never from the call ledger alone (a write
call the world accepts can leave every table as it was, which is no action), and not from the
checker's verdict under the oracle, which under-credits a script that offers its own uncertainty option. A script that
maps the judge's fields wrongly takes the wrong branch under the oracle's answers and is rejected by this check.

Among a prompt's survivors the one with the lowest ``sha256("bmin-select-v1|<prompt id>|<subseed>")`` is the target.
Every attempt is logged with its reasons, a prompt without a survivor is a shortfall, and nothing is refilled.

The all-pass cap (rung-2 round 20, item 5): a prompt whose every draw survives is all-pass; with A retained all-pass
prompts among N retained script-target prompts, 4A <= N (a prompt has at most one target, so prompts and targets are
one count). Surplus all-pass prompts are dropped, the highest
``sha256("bmin-allpass-v1|<prompt id>")`` first; selection.json records the seed, both counts before and after, and the
dropped ids. The count of prompts that yield a target, which the yield screen reads, is taken before the cap.
``select`` is the registered selection; ``cap_all_pass`` trims its result; the command applies both, so targets.jsonl
holds the retained targets only.

A record that is missing, doubled, on an unexpected subseed, not bound to this manifest, served by another parent than
the rest, on other worlds than the manifest's, whose reply is not its hash, or with an infra error on any world makes
the whole selection INCOMPLETE: nothing is selected.

    python -m halo_env.bmin_select --manifest M.json --attempts verify.jsonl --subseeds 0,1,2,3 --out DIR
        [--kill_at_or_below 10]

writes selection.json (counts, shortfalls, hashes), targets.jsonl (prompt messages and first reply verbatim) and
attempt-log.jsonl. Exit 0 COMPLETE or PASS, 1 KILL, 2 INCOMPLETE, 3 REFUSED, 4 the cap cannot be applied (not four
distinct draws per prompt), 5 an input cannot be read. Exits 3, 4 and 5 write nothing.

R4GUARD: a manifest prompt or a target row that names one of R4BANK's held-out procedures, bare or as any variant, is
refused through ``halo_env.r4bank_guard`` (the one shared rule) before anything is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from halo_env import r4bank_guard

SALT = "bmin-select-v1"
SETS = ("target", "search", "hidden")
REASONS = ("branches_not_covered", "not_compiled", "wrapped", "uncalled_function", "p_target_failed", "p_search_failed", "p_hidden_failed",
           "oracle_branch_disagrees", "question_not_the_procedures", "no_judge_call")  # fmt: skip
RULE = (f"lowest sha256('{SALT}|<prompt id>|<subseed>') among a prompt's surviving attempts; at most one target per prompt; "
        "every attempt logged; no refill. Oracle check: on each of the nine worlds the branch the run took under the oracle's answers, "
        "read from the world's recorded effects (tables unchanged = no action; changed with a hand-over write = hand over; changed "
        "otherwise = act), equals the branch "
        "the world requires; never an option id, never the checker's verdict under the oracle. A wrong judge-field mapping is caught here: "
        "it takes the wrong branch under the oracle's answers")  # fmt: skip
BRANCHES = ("act", "hand_over", "no_action")
K = 4  # the registered draws per prompt; "all-pass" is defined on them
CAP_SEED = "bmin-allpass-v1"
CAP_RULE = (f"an all-pass prompt is one whose every draw survives; with A retained all-pass prompts among N retained script-target prompts, "
            f"4A <= N; surplus all-pass prompts are dropped, highest sha256('{CAP_SEED}|<prompt id>') first, until it holds. A prompt yields "
            f"at most one target per prompt, so targets and prompts are the same count; a selection with two targets on a prompt is refused")  # fmt: skip


def branch(world: Mapping[str, Any]) -> str:
    """The branch a run took, from what it left in the world: nothing changed, a hand-over write, or another change."""
    if not world["effects"]["changed"]:
        return "no_action"
    return "hand_over" if world["handover"] else "act"


def required(item: Mapping[str, Any]) -> dict[int, str]:
    """seed -> the branch the manifest says that world requires."""
    out = {int(item["prompt_seed"]): item["opportunity"]}
    out |= {int(s): k for s, k in zip(item["search"], item["search_opportunity"], strict=True)}
    return out | {int(s): k for s, k in zip(item["hidden"], item["hidden_opportunity"], strict=True)}


def priority(prompt_id: str, subseed: int) -> str:
    return hashlib.sha256(f"{SALT}|{prompt_id}|{int(subseed)}".encode()).hexdigest()


def record_sha(record: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _seeds(item: Mapping[str, Any]) -> dict[str, list[int]]:
    return {"target": [int(item["prompt_seed"])], "search": [int(s) for s in item["search"]], "hidden": [int(s) for s in item["hidden"]]}


def binding(item: Mapping[str, Any], record: Mapping[str, Any], canon: str) -> list[str]:
    """Why this record cannot be read for this item (empty when it can)."""
    where = f"{record.get('prompt_id')}#{record.get('subseed')}"
    out = []
    if record.get("manifest_canon_sha256") != canon:
        out.append(f"{where}: verified against another manifest")
    if record.get("family_id") != item["family_id"] or record.get("prompt_seed") != item["prompt_seed"]:
        out.append(f"{where}: not the manifest's family and prompt seed")
    want = _seeds(item)
    if [int(s) for s in record.get("search") or []] != want["search"] or [int(s) for s in record.get("hidden") or []] != want["hidden"]:
        out.append(f"{where}: not the manifest's search and hidden worlds")
    reply = record.get("reply")
    if not isinstance(reply, str) or hashlib.sha256(reply.encode()).hexdigest() != record.get("reply_sha256"):
        out.append(f"{where}: the reply is not the one its hash names")
    for judge in ("p", "oracle"):
        got = {name: [int(w["seed"]) for w in (record.get(judge) or {}).get("worlds") or [] if w.get("set") == name] for name in SETS}
        if got != want:
            out.append(f"{where}: the {judge} run is not on the manifest's nine worlds")
        if any(w.get("status") == "infra_error" for w in (record.get(judge) or {}).get("worlds") or []):
            out.append(f"{where}: infra error under the {judge} judge")
    if not all(isinstance(w.get("handover"), bool) and isinstance((w.get("effects") or {}).get("changed"), bool)
               for w in (record.get("oracle") or {}).get("worlds") or []):  # fmt: skip
        out.append(f"{where}: an oracle world has no recorded effects (effects.changed, handover)")
    if set(required(item).values()) - set(BRANCHES):
        out.append(f"{where}: the manifest names a branch outside {BRANCHES}")
    return out


def reasons(item: Mapping[str, Any], record: Mapping[str, Any]) -> list[str]:
    """Every registered rejection that holds for this attempt, in REASONS order."""
    out = set()
    kinds = [item["opportunity"], *item["search_opportunity"], *item["hidden_opportunity"]]
    if "act" not in kinds or all(k == "act" for k in kinds):
        out.add("branches_not_covered")
    if (record.get("compile") or {}).get("stage") != "ran":
        out.add("not_compiled")
    if (record.get("wrap") or {}).get("class") != "none":
        out.add("wrapped")
    if record.get("uncalled"):
        out.add("uncalled_function")
    for name in SETS:
        if not all(w.get("passed") for w in record["p"]["worlds"] if w["set"] == name):
            out.add(f"p_{name}_failed")
    oracle = record["oracle"]["worlds"]
    want = required(item)
    if any(branch(w) != want[int(w["seed"])] for w in oracle):
        out.add("oracle_branch_disagrees")
    asked = [q for w in oracle for q in w.get("asked") or []]
    if any(q.get("key") is None for q in asked):
        out.add("question_not_the_procedures")
    if item.get("judged") and not asked:
        out.add("no_judge_call")
    return [r for r in REASONS if r in out]


def select(manifest: Mapping[str, Any], attempts: Iterable[Mapping[str, Any]], *, subseeds: Sequence[int], kill_at_or_below: int | None = None) -> dict[str, Any]:
    r4bank_guard.refuse(manifest["items"])  # R4GUARD: no prompt on a variant of a procedure R4BANK holds out
    items = {i["id"]: i for i in manifest["items"]}
    subseeds = sorted(int(s) for s in subseeds)
    if len(set(subseeds)) != len(subseeds):
        raise ValueError(f"a subseed is named twice in {subseeds}: each draw counts once")
    canon = manifest.get("canon_sha256")
    by_key: dict[tuple[str, int], Mapping[str, Any]] = {}
    problems: list[str] = []
    for record in attempts:
        key = (record.get("prompt_id"), record.get("subseed"))
        if key[0] not in items:
            problems.append(f"{key[0]}#{key[1]}: not a prompt of the manifest")
        elif key[1] not in subseeds:
            problems.append(f"{key[0]}#{key[1]}: not one of the subseeds {subseeds}")
        elif key in by_key:
            problems.append(f"{key[0]}#{key[1]}: appears twice")
        else:
            by_key[key] = record
            problems += binding(items[key[0]], record, canon)
    problems += [f"{pid}#{s}: missing" for pid in items for s in subseeds if (pid, s) not in by_key]
    servings = {json.dumps(r.get("serving"), sort_keys=True) for r in by_key.values()}
    if len(servings) > 1 or "null" in servings:
        problems.append(f"the records name {len(servings)} serving facts (or none): one parent serves a harvest")
    out: dict[str, Any] = {"name": "bmin-select", "rule": RULE, "reasons": list(REASONS), "manifest": {"name": manifest.get("name"), "canon_sha256": canon},
                           "subseeds": subseeds, "serving": json.loads(next(iter(servings))) if len(servings) == 1 else None}  # fmt: skip
    if problems:
        return {**out, "verdict": "INCOMPLETE", "problems": sorted(problems), "targets": [], "log": [], "shortfalls": [], "counts": {}}
    targets, log, shortfalls = [], [], []
    all_pass: set[str] = set()
    rejected: Counter = Counter()
    table: dict[str, dict[str, dict[str, int]]] = {}
    for pid, item in items.items():
        entries = []
        for s in subseeds:
            record = by_key[pid, s]
            why = reasons(item, record)
            rejected.update(why)
            entries.append({"prompt_id": pid, "subseed": s, "priority": priority(pid, s), "reasons": why, "selected": False,
                            "reply_sha256": record["reply_sha256"], "script_sha256": record.get("script_sha256"), "record_sha256": record_sha(record)})  # fmt: skip
        survivors = sorted((e for e in entries if not e["reasons"]), key=lambda e: e["priority"])
        cell = table.setdefault(item["app"], {}).setdefault(item["opportunity"], {"prompts": 0, "targets": 0})
        cell["prompts"] += 1
        if survivors:
            best = survivors[0]
            best["selected"] = True
            record = by_key[pid, best["subseed"]]
            cell["targets"] += 1
            all_pass.update({pid} if len(survivors) == len(entries) else ())
            targets.append({"prompt_id": pid, "family_id": item["family_id"], "procedure": item.get("procedure"), "app": item["app"], "opportunity": item["opportunity"],
                            "prompt_seed": item["prompt_seed"], "subseed": best["subseed"], "priority": best["priority"], "messages": record.get("messages"),
                            "reply": record["reply"], "reply_sha256": record["reply_sha256"], "script_sha256": record.get("script_sha256"), "record_sha256": best["record_sha256"]})  # fmt: skip
        else:
            lacking = all("branches_not_covered" in e["reasons"] for e in entries)  # a fact of the prompt's worlds, not of a reply
            shortfalls.append({"prompt_id": pid, "app": item["app"], "opportunity": item["opportunity"],
                               "why": "branches_not_covered" if lacking else "no attempt survived"})  # fmt: skip
        log += entries
    counts = {"prompts": len(items), "attempts": len(log), "attempts_surviving": sum(not e["reasons"] for e in log), "prompts_with_target": len(targets),
              "rejected_by_reason": {r: rejected[r] for r in REASONS if rejected[r]},
              "shortfalls_by_why": dict(sorted(Counter(s["why"] for s in shortfalls).items())),
              "by_app_and_opportunity": {app: dict(sorted(cells.items())) for app, cells in sorted(table.items())}}  # fmt: skip
    verdict = "COMPLETE" if kill_at_or_below is None else "KILL" if len(targets) <= kill_at_or_below else "PASS"
    return {**out, "verdict": verdict, "kill_at_or_below": kill_at_or_below, "problems": [], "counts": counts, "all_pass_prompts": sorted(all_pass), "shortfalls": shortfalls, "targets": targets, "log": log}


def cap_all_pass(result: Mapping[str, Any]) -> dict[str, Any]:
    """``select``'s result with the all-pass cap applied (item 5, R20): fewer targets, the dropped ones flagged in the
    log, ``all_pass_cap`` and ``counts.targets_retained`` added. The verdict and ``counts.prompts_with_target`` are
    the selection's own: the yield is counted before the cap. An INCOMPLETE selection is returned as it is."""
    if result["verdict"] == "INCOMPLETE":
        return dict(result)
    targets = list(result["targets"])
    if len(result["subseeds"]) != K:
        raise ValueError(f"the all-pass cap is defined for {K} draws per prompt, not {len(result['subseeds'])}")
    if len({t["prompt_id"] for t in targets}) != len(targets):
        raise ValueError("a prompt has more than one target: the cap counts prompts")
    ranked = sorted(result["all_pass_prompts"], key=lambda pid: hashlib.sha256(f"{CAP_SEED}|{pid}".encode()).hexdigest())
    keep = min(len(ranked), (len(targets) - len(ranked)) // 3)  # the largest A with 4A <= A + (the other targets)
    dropped = ranked[keep:]
    cap = {"seed": CAP_SEED, "rule": CAP_RULE, "before": {"all_pass": len(ranked), "targets": len(targets)},
           "after": {"all_pass": keep, "targets": len(targets) - len(dropped)}, "dropped": dropped}  # fmt: skip
    log = [{**e, "trimmed_all_pass": True} if e["selected"] and e["prompt_id"] in dropped else dict(e) for e in result["log"]]
    return {**result, "targets": [t for t in targets if t["prompt_id"] not in dropped], "log": log, "all_pass_cap": cap,
            "counts": {**result["counts"], "targets_retained": len(targets) - len(dropped)}}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--manifest", required=True)
    p.add_argument("--attempts", required=True, help="the verify driver's JSONL, one record per (prompt, subseed)")
    p.add_argument("--subseeds", required=True, help="the generation subseeds every prompt must have, e.g. 0,1,2,3")
    p.add_argument("--out", required=True)
    p.add_argument("--kill_at_or_below", type=int, default=None, help="the yield screen's bar: KILL when at most this many prompts yield a target")
    args = p.parse_args(argv)
    try:  # an uncaught error would exit 1, which is KILL's code
        body = Path(args.attempts).read_bytes()
        attempts = [json.loads(line) for line in body.decode("utf-8").split("\n") if line.strip()]
        manifest, subseeds = json.loads(Path(args.manifest).read_text()), [int(s) for s in args.subseeds.split(",")]
    except (OSError, ValueError) as exc:
        print(f"bmin_select: the inputs cannot be read: {exc}", file=sys.stderr)
        return 5
    try:
        result = cap_all_pass(select(manifest, attempts, subseeds=subseeds, kill_at_or_below=args.kill_at_or_below))
        targets, log = result.pop("targets"), result.pop("log")
        r4bank_guard.refuse(targets)  # the rows that become training text, checked again as written
    except r4bank_guard.Refused as exc:
        print(f"bmin_select: {exc}", file=sys.stderr)
        return 3
    except ValueError as exc:  # a subseed named twice, or the cap cannot be applied (not four draws, two targets on a prompt)
        print(f"bmin_select: {exc}", file=sys.stderr)
        return 4
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result["attempts_sha256"] = hashlib.sha256(body).hexdigest()
    if result["verdict"] != "INCOMPLETE":
        text = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in targets)
        (out / "targets.jsonl").write_text(text, encoding="utf-8")
        (out / "attempt-log.jsonl").write_text("".join(json.dumps(e) + "\n" for e in log))
        result["targets_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    (out / "selection.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": result["verdict"], "counts": result["counts"], "shortfalls": len(result["shortfalls"]), "problems": result["problems"][:5]}))
    return {"INCOMPLETE": 2, "KILL": 1}.get(result["verdict"], 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
