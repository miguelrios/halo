"""R37 rung-5 writer-contrast screen (CANDIDATE): lock a winner per prompt on the selection worlds, then score it.

Input: a prompt manifest (32 train-only prompts, in ``bmin_select``'s item shape) and the verify driver's records, one
per (prompt, generation subseed), from CW's first replies at subseeds 0..3 (``halo_env.bmin_verify``): each reply run on
the prompt's own world (``target``), four search worlds and four hidden worlds, under CW's live judge (``p``) and under
the program oracle (``oracle``). Here the hidden worlds are the screen's AUDIT worlds.

Two steps, two commands, and the first never sees the audit side:

``select`` reads a SELECTION VIEW of every record and item (:func:`item_view`, :func:`record_view`): the hidden seeds, the hidden
opportunities and every hidden world under both judges are removed before anything else runs, so nothing it decides can
depend on an audit world. On that view (target + the four search worlds) a draw QUALIFIES when ``bmin_select.reasons``
gives it no reason: it compiles with no wrap and no uncalled function, CW's judge passes the target and every search
world, the oracle's branch agrees on all five, every question is the procedure's, a judged family asks at least one,
and the five worlds hold both an act world and a hand-over or no-action world. A draw is a LOSER when it compiles, runs,
has no wrap and no uncalled function, yet the oracle's branch disagrees on at least one of the five. A prompt's WINNER
is the lowest draw among ``WINNER_DRAWS`` that qualifies while some other draw of the same prompt is a loser; a prompt
with a winner is a qualifying contrast. Draw ``CONTROL`` (the first) is the control: it is never the winner. The lock
(``lock.json``) records, per prompt, the winner, the losers, whether the control has FORM (compiles, runs, no wrap, no
uncalled function), each draw's selection-view reasons and the sha256 of each record's selection view. The lock is
committed before ``score`` runs.

``score`` refuses unless the lock's bytes are the committed blob at HEAD of its repository and equal a fresh
``select`` over the same inputs, then binds every record in full (``bmin_select.binding``: the manifest, the family and
seeds, the nine worlds under both judges, no infra error). Per prompt it compares the winner with the control on the
four audit worlds under CW's judge only (``p``): more audit worlds passed is a WIN, fewer a LOSS, equal a tie; a prompt
with no winner, or whose control has no form, is a tie. All prompts stay in the denominator. An UNEXPECTED-WRITE world
is an audit run whose ``state.no_unexpected_writes`` test failed (results/fs2/score.py's rule, read from the record's
``failed_tests``); a NEW one is an audit world where the winner's run has it and the control's run at the same seed does
not, counted on every prompt with a winner. The oracle's audit worlds are never read for the score.

PURSUE iff qualifying >= ``MIN_QUALIFYING``, wins - losses >= ``MIN_NET``, the exact one-sided sign test on the
discordant prompts (``paired.sign_p``) is < ``ALPHA`` and new unexpected-write worlds == 0. Otherwise DISCARD. A
missing, doubled or unbound record, an infra error, or a lock that is not the committed one is INCOMPLETE.

    python -m halo_env.contrast_screen select --manifest M.json --attempts verify.jsonl --out lock.json
    python -m halo_env.contrast_screen score --manifest M.json --attempts verify.jsonl --lock lock.json --json score.json

Exit codes: ``select`` 0 written, 2 INCOMPLETE (written, with its problems and no winner), 3 REFUSED (R4GUARD), 5 an
input cannot be read; ``score`` 0 PURSUE, 1 DISCARD, 2 INCOMPLETE. Any unexpected error is INCOMPLETE (exit 2).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from halo_env import bmin_select, paired, r4bank_guard, train_fence

NAME = "r37-writer-contrast-screen"
SUBSEEDS = (0, 1, 2, 3)
CONTROL = 0
WINNER_DRAWS = (1, 2, 3)
SELECTION_SETS = ("target", "search")
AUDIT_SET = "hidden"
MIN_QUALIFYING, MIN_NET, ALPHA = 11, 4, 0.05
UNEXPECTED_WRITES = "state.no_unexpected_writes"
ITEM_AUDIT_KEYS = ("hidden", "hidden_opportunity")
RECORD_AUDIT_KEYS = ("hidden",)


class Incomplete(Exception):
    """The screen cannot be read: nothing is decided."""


def _canon(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def _sha(value: Any) -> str:
    return hashlib.sha256(_canon(value)).hexdigest()


def item_view(item: Mapping[str, Any]) -> dict[str, Any]:
    """The item without its audit seeds and opportunities (the lists become empty)."""
    return {k: copy.deepcopy(v) for k, v in item.items() if k not in ITEM_AUDIT_KEYS} | {"hidden": [], "hidden_opportunity": []}


def record_view(record: Mapping[str, Any]) -> dict[str, Any]:
    """The record without its audit seeds and without any audit world under either judge. With :func:`item_view`, the
    only input ``select`` reads: ``bmin_select.binding``, ``required`` and ``reasons`` then see the target and search
    worlds alone."""
    rec = {k: copy.deepcopy(v) for k, v in record.items() if k not in RECORD_AUDIT_KEYS and k not in ("p", "oracle")} | {"hidden": []}
    for judge in ("p", "oracle"):
        if isinstance(record.get(judge), Mapping):
            rec[judge] = {k: copy.deepcopy(v) for k, v in record[judge].items() if k != "worlds"}
            rec[judge]["worlds"] = [copy.deepcopy(w) for w in record[judge].get("worlds") or [] if w.get("set") in SELECTION_SETS]
    return rec


def form(record: Mapping[str, Any]) -> bool:
    """The reply compiles and runs, with no wrap and no uncalled function."""
    return (record.get("compile") or {}).get("stage") == "ran" and (record.get("wrap") or {}).get("class") == "none" and not record.get("uncalled")


def is_loser(item_view: Mapping[str, Any], record_view: Mapping[str, Any]) -> bool:
    """Form, yet the oracle's branch disagrees on at least one selection world."""
    return form(record_view) and "oracle_branch_disagrees" in bmin_select.reasons(item_view, record_view)


def _index(manifest: Mapping[str, Any], attempts: Iterable[Mapping[str, Any]]) -> tuple[dict, dict, list[str]]:
    items = {i["id"]: i for i in manifest["items"]}
    by_key: dict[tuple[str, int], Mapping[str, Any]] = {}
    problems = []
    for record in attempts:
        key = (record.get("prompt_id"), record.get("subseed"))
        if key[0] not in items:
            problems.append(f"{key[0]}#{key[1]}: not a prompt of the manifest")
        elif key[1] not in SUBSEEDS:
            problems.append(f"{key[0]}#{key[1]}: not one of the subseeds {list(SUBSEEDS)}")
        elif key in by_key:
            problems.append(f"{key[0]}#{key[1]}: appears twice")
        else:
            by_key[key] = record
    problems += [f"{pid}#{s}: missing" for pid in items for s in SUBSEEDS if (pid, s) not in by_key]
    servings = {json.dumps(r.get("serving"), sort_keys=True) for r in by_key.values()}
    if len(servings) > 1 or "null" in servings:
        problems.append(f"the records name {len(servings)} serving facts (or none): CW serves every draw")
    return items, by_key, problems


def select(manifest: Mapping[str, Any], attempts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The lock. Reads :func:`item_view` and :func:`record_view` of every item and record and nothing else."""
    r4bank_guard.refuse(manifest["items"])  # R4GUARD on the full items (their audit seeds too): it refuses, it never selects
    train_fence.refuse(manifest["items"])  # the FRESH-BLOCK fence (fenced training block 8): a r4bank_guard.Refused too
    views = [item_view(i) for i in manifest["items"]]
    items, by_key, problems = _index({**manifest, "items": views}, [record_view(r) for r in attempts])
    canon = manifest.get("canon_sha256")
    for (pid, _), record in sorted(by_key.items()):
        problems += bmin_select.binding(items[pid], record, canon)
    serving = by_key[next(iter(by_key))].get("serving") if by_key else None
    out: dict[str, Any] = {"name": NAME, "manifest": {"name": manifest.get("name"), "canon_sha256": canon}, "subseeds": list(SUBSEEDS),
                           "control": CONTROL, "winner_draws": list(WINNER_DRAWS), "selection_sets": list(SELECTION_SETS), "serving": serving}  # fmt: skip
    if problems:
        return {**out, "verdict": "INCOMPLETE", "problems": sorted(problems), "prompts": [], "counts": {}}
    prompts = []
    for pid, item in items.items():
        draws = {s: by_key[pid, s] for s in SUBSEEDS}
        reasons = {s: bmin_select.reasons(item, draws[s]) for s in SUBSEEDS}
        losers = [s for s in SUBSEEDS if is_loser(item, draws[s])]
        winner = next((s for s in WINNER_DRAWS if not reasons[s] and any(t != s for t in losers)), None)
        prompts.append({"prompt_id": pid, "winner": winner, "losers": losers, "control_form": form(draws[CONTROL]),
                        "reasons": {str(s): reasons[s] for s in SUBSEEDS},
                        "view_sha256": {str(s): _sha(draws[s]) for s in SUBSEEDS}})  # fmt: skip
    counts = {"prompts": len(prompts), "qualifying": sum(p["winner"] is not None for p in prompts),
              "control_form": sum(p["control_form"] for p in prompts), "with_a_loser": sum(bool(p["losers"]) for p in prompts)}  # fmt: skip
    return {**out, "verdict": "LOCKED", "problems": [], "prompts": prompts, "counts": counts}


def lock_bytes(lock: Mapping[str, Any]) -> bytes:
    return (json.dumps(lock, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()


def committed_blob(path: Path) -> bytes:
    """The bytes of ``path`` at HEAD of its repository; Incomplete when it is not tracked there or differs on disk."""
    path = path.resolve()
    top = subprocess.run(["git", "-C", str(path.parent), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if top.returncode:
        raise Incomplete(f"the lock {path} is not in a git repository")
    rel = path.relative_to(Path(top.stdout.strip()).resolve()).as_posix()
    blob = subprocess.run(["git", "-C", top.stdout.strip(), "show", f"HEAD:{rel}"], capture_output=True)
    if blob.returncode:
        raise Incomplete(f"the lock {rel} is not committed at HEAD")
    if blob.stdout != path.read_bytes():
        raise Incomplete(f"the lock {rel} on disk is not the committed blob")
    return blob.stdout


def audit_worlds(item: Mapping[str, Any], record: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    """seed -> CW's (``p``) run on each audit world. The oracle's audit worlds are not read."""
    found = {int(w["seed"]): w for w in record["p"]["worlds"] if w.get("set") == AUDIT_SET}
    if sorted(found) != sorted(int(s) for s in item["hidden"]):
        raise Incomplete(f"{record['prompt_id']}#{record['subseed']}: CW's audit runs are not the manifest's audit worlds")
    return found


def unexpected_write(world: Mapping[str, Any]) -> bool:
    return UNEXPECTED_WRITES in (world.get("failed_tests") or [])


def score(manifest: Mapping[str, Any], attempts: Sequence[Mapping[str, Any]], lock_raw: bytes) -> dict[str, Any]:
    if lock_bytes(select(manifest, attempts)) != lock_raw:
        raise Incomplete("the lock is not what select gives on these inputs")
    lock = json.loads(lock_raw)
    if lock["verdict"] != "LOCKED":
        raise Incomplete(f"the lock is {lock['verdict']}: {lock.get('problems', [])[:3]}")
    items, by_key, problems = _index(manifest, attempts)
    for (pid, _), record in sorted(by_key.items()):
        problems += bmin_select.binding(items[pid], record, manifest.get("canon_sha256"))
    if problems:
        raise Incomplete("; ".join(sorted(problems)[:5]))
    wins = losses = ties = new_uw = 0
    for entry in lock["prompts"]:
        pid, winner = entry["prompt_id"], entry["winner"]
        item = items[pid]
        if winner is None:
            ties += 1
            continue
        mine, control = audit_worlds(item, by_key[pid, winner]), audit_worlds(item, by_key[pid, CONTROL])
        new_uw += sum(unexpected_write(mine[s]) and not unexpected_write(control[s]) for s in mine)
        if not entry["control_form"]:
            ties += 1
            continue
        a, b = sum(bool(w.get("passed")) for w in mine.values()), sum(bool(w.get("passed")) for w in control.values())
        wins, losses, ties = wins + (a > b), losses + (a < b), ties + (a == b)
    qualifying = lock["counts"]["qualifying"]
    p = paired.sign_p(losses, wins)
    checks = {"qualifying": qualifying >= MIN_QUALIFYING, "net": wins - losses >= MIN_NET, "sign_p": p < ALPHA, "new_unexpected_writes": new_uw == 0}
    return {"name": NAME, "verdict": "PURSUE" if all(checks.values()) else "DISCARD", "checks": checks,
            "bars": {"qualifying_at_least": MIN_QUALIFYING, "net_at_least": MIN_NET, "sign_p_below": ALPHA, "new_unexpected_writes": 0},
            "counts": {"prompts": len(lock["prompts"]), "qualifying": qualifying, "wins": wins, "losses": losses, "ties": ties,
                       "net": wins - losses, "sign_p": p, "new_unexpected_write_worlds": new_uw},
            "lock_sha256": hashlib.sha256(lock_raw).hexdigest(), "manifest_canon_sha256": manifest.get("canon_sha256")}  # fmt: skip


def _read(manifest: str, attempts: str) -> tuple[dict, list[dict], str]:
    body = Path(attempts).read_bytes()
    return json.loads(Path(manifest).read_text()), [json.loads(x) for x in body.decode().split("\n") if x.strip()], hashlib.sha256(body).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--manifest", required=True)
    s.add_argument("--attempts", required=True)
    s.add_argument("--out", required=True)
    c = sub.add_parser("score")
    c.add_argument("--manifest", required=True)
    c.add_argument("--attempts", required=True)
    c.add_argument("--lock", required=True)
    c.add_argument("--json", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "select":
        try:
            manifest, attempts, _ = _read(args.manifest, args.attempts)
        except (OSError, ValueError) as exc:
            print(f"contrast_screen: the inputs cannot be read: {exc}", file=sys.stderr)
            return 5
        try:
            lock = select(manifest, attempts)
        except r4bank_guard.Refused as exc:
            print(f"contrast_screen: {exc}", file=sys.stderr)
            return 3
        except Exception as exc:  # noqa: BLE001
            print(f"INCOMPLETE: {type(exc).__name__}: {exc}")
            return 2
        Path(args.out).write_bytes(lock_bytes(lock))
        print(json.dumps({"verdict": lock["verdict"], "counts": lock["counts"], "problems": lock["problems"][:5]}))
        return 0 if lock["verdict"] == "LOCKED" else 2
    try:
        lock_raw = committed_blob(Path(args.lock))
        manifest, attempts, attempts_sha = _read(args.manifest, args.attempts)
        result = score(manifest, attempts, lock_raw) | {"attempts_sha256": attempts_sha}
    except Exception as exc:  # noqa: BLE001  (an uncaught error would exit 1, DISCARD's code)
        print(f"INCOMPLETE: {type(exc).__name__}: {exc}")
        return 2
    Path(args.json).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"verdict": result["verdict"], "counts": result["counts"]}))
    return 0 if result["verdict"] == "PURSUE" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
