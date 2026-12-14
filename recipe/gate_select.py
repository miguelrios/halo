"""GATE-SELECT: the bmin-self-gated targets, the base selection's own targets with the GATE edit, re-verified (lead
ruling 09:47Z and design calls A and B, 10:1xZ).

The base is rung 4's COMPLETE selection (results/r4harvest/bmin-harvest-select, read with the verify records it was
selected from). Each base target's reply is edited by recipe/gate_edit.py (T = 0.5), re-verified on its own draw only
(the same prompt, subseed and nine worlds, the parent serving) by recipe/gate_reverify.py, and admitted iff

1. it is a retained base target (no other draw, no rescued attempt, no other prompt);
2. its edit is not refused, and the re-verified reply is byte for byte the edit of the base reply;
3. its record binds as bmin_select binds (``bmin_select.binding``: this manifest, family, prompt seed, worlds, reply
   hash, no infra error, effects on every oracle world), with the base record's serving fact, judge settings and prompt
   messages; and
4. ``bmin_select.reasons`` finds nothing (the registered verifier, unchanged).

A record that is missing, doubled, not an edited base target, or doesn't bind (rule 3) makes the selection INCOMPLETE:
nothing is selected. A target whose edit is refused or whose record has reasons is dropped and logged with them; nothing
is refilled. All-pass status is the base selection's (a fact of the prompt's four original draws); the all-pass cap is
applied again to the survivors with bmin_select's rule and rank.

The re-verify receipt (open item (b), review 1105a section 1): ``--attempts`` must be the re-verify job's own
gated-verify.jsonl and ``--receipt`` its gate_reverify.record.json (modal_launch/gate_modal.py run_job): the job's
name, no failure, every shard rc 0, no redaction refusal, its files_sha256 of gated-verify.jsonl equal to the
attempts' sha256, and its input the ``--input`` gate-input.json by sha256, whose base is this base (selection and
targets sha256, the original two hashes) and whose keys are exactly the edited targets. Any mismatch is a refusal
(exit 3). The selection records ``reverify`` (the receipt's path, sha256, dry flag, input, attempts and shard facts):
a dry receipt makes a dry selection, which recipe/r4dose.py refuses to build from; ``reverify.paths`` (the attempts,
input, manifest and base verify records it read) and ``reverify.targets_sha256`` (the targets it admitted from that job)
let r4dose reconcile the targets with the named job (5a, review 1320a: r4dose.reconcile reruns this selection from the
job's own records, read back by the receipt's hashes, and refuses any other target set). It also records ``disposition``
(each original base target: refused by the editor or R5BANK, failed re-verify with reasons, trimmed by the cap, or
selected) and ``ledger`` (per procedure: before, queued, passed, selected; r4dose adds dosed).

    python3 recipe/gate_select.py --base DIR --base-attempts verify.jsonl --manifest M.json --attempts gated.jsonl \
        --receipt gate_reverify.record.json --input gate-input.json --out DIR

writes selection.json, targets.jsonl and attempt-log.jsonl as bmin_select does (targets.jsonl rows carry the base
target's fields with the gated reply, plus ``gate``: the script and reply sha256 before the edit, the sites and T).
Exit 0 COMPLETE, 2 INCOMPLETE, 3 refused (base or guard), 5 an input can't be read. Exits 3 and 5 write nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

RECIPE = Path(__file__).resolve().parent
sys.path.insert(0, str(RECIPE))
import gate_edit as ge  # noqa: E402

sys.path.insert(0, str(RECIPE.parent / "halo_env"))
from halo_env import bmin_select as bs  # noqa: E402
from halo_env import r4bank_guard, r5bank_guard  # noqa: E402

SOURCE = "bmin-self-gated"
NAME = "gate-select"
RULE = ("a retained base target, its reply edited by gate_edit (T fixed) and re-verified on its own draw only, admitted iff "
        "the edit is not refused, the record binds (bmin_select.binding, the base record's serving, judge settings and "
        "messages) and bmin_select.reasons finds nothing; no other draw, no rescued attempt, no refill")
BASE_CAP_RULE = ("all-pass status is the base selection's (all_pass_prompts minus all_pass_cap.dropped); the cap "
                 f"(4A <= N, surplus dropped highest sha256('{bs.CAP_SEED}|<prompt id>') first) is applied again to the "
                 "survivors")


class BaseRefused(ValueError):
    """The base selection, its records or the manifest are not the ones the gated selection may be built on."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def key(pid: str, subseed: int) -> str:
    return f"{pid}#{int(subseed)}"


def rows(body: bytes) -> list[dict]:
    return [json.loads(line) for line in body.decode("utf-8").split("\n") if line.strip()]


def load_base(base_dir: Path, base_attempts: bytes, manifest: dict) -> dict:
    """The base selection, its targets (keyed) and the base verify record of each target, once they agree."""
    sel_bytes = (Path(base_dir) / "selection.json").read_bytes()
    sel = json.loads(sel_bytes)
    body = (Path(base_dir) / "targets.jsonl").read_bytes()
    if sel.get("verdict") != "COMPLETE":
        raise BaseRefused(f"the base selection's verdict is {sel.get('verdict')!r}, not COMPLETE")
    if sha256(body) != sel.get("targets_sha256"):
        raise BaseRefused("the base targets.jsonl is not its selection's targets_sha256")
    if sha256(base_attempts) != sel.get("attempts_sha256"):
        raise BaseRefused("the base verify records are not the ones the base selection read (attempts_sha256)")
    if (sel.get("manifest") or {}).get("canon_sha256") != manifest.get("canon_sha256"):
        raise BaseRefused("the manifest is not the base selection's (canon_sha256)")
    targets = {key(t["prompt_id"], t["subseed"]): t for t in rows(body)}
    if len(targets) != len(rows(body)) or len({t["prompt_id"] for t in targets.values()}) != len(targets):
        raise BaseRefused("the base targets name a draw or a prompt twice")
    records = {key(r["prompt_id"], r["subseed"]): r for r in rows(base_attempts)}
    missing = sorted(set(targets) - set(records))
    if missing:
        raise BaseRefused(f"{len(missing)} base targets have no base verify record, e.g. {missing[0]}")
    for k, t in targets.items():
        if records[k]["reply_sha256"] != t["reply_sha256"] or bs.record_sha(records[k]) != t["record_sha256"]:
            raise BaseRefused(f"{k}: the base record is not the one its target was selected from")
    cap = sel.get("all_pass_cap") or {}
    retained = set(sel.get("all_pass_prompts") or []) - set(cap.get("dropped") or [])
    if not retained <= {t["prompt_id"] for t in targets.values()}:
        raise BaseRefused("the base all-pass prompts are not among its targets")
    return {"selection": sel, "selection_sha256": sha256(sel_bytes), "targets": targets, "records": records,
            "all_pass": retained}


R5_REASON = "r5bank_conflict"


def r5_conflicts(targets: dict[str, dict]) -> dict[str, str]:
    """{key: the first conflict} for each target the R5BANK training guard (lead 12-03, after rung 4's build) refuses,
    as r4dose would refuse the whole file: dropped by ID before the re-verify, never trained. A guard that can't be
    built is a refusal (fail-closed)."""
    try:
        guard = r5bank_guard.Guard()
    except SystemExit as e:
        raise BaseRefused(f"the R5BANK guard can't be read: {e}") from None
    out = {}
    for k, t in sorted(targets.items()):
        found = guard.conflicts([t])
        if found:
            out[k] = found[0]
    return out


def expected(base: dict, t: float = ge.T) -> dict[str, dict]:
    """Each base target's gated reply and its facts, or ``{"refused": reason}``: the R5BANK guard first (on the base
    row and on the gated row), then gate_edit, recomputed here."""
    got = ge.gate_replies({k: v["reply"] for k, v in base["targets"].items()}, t)
    gated_rows = {k: {**base["targets"][k], "reply": g["reply"]} for k, g in got.items() if "refused" not in g}
    for k in {**r5_conflicts(base["targets"]), **r5_conflicts(gated_rows)}:
        got[k] = {"refused": R5_REASON}
    return got


def binding(item: dict, record: dict, base_record: dict, want: dict, canon: str) -> list[str]:
    where = key(record.get("prompt_id"), record.get("subseed"))
    out = bs.binding(item, record, canon)
    if record.get("reply") != want["reply"]:
        out.append(f"{where}: the re-verified reply is not the edit of the base reply")
    for field, got, base_fact in (("serving", record.get("serving"), base_record.get("serving")),
                                  ("judge settings", (record.get("p") or {}).get("settings"),
                                   (base_record.get("p") or {}).get("settings")),
                                  ("prompt messages", record.get("messages"), base_record.get("messages"))):
        if got != base_fact:
            out.append(f"{where}: its {field} are not the base record's")
    return out


def cap(survivors: list[str], all_pass: set[str]) -> dict:
    """bmin_select.cap_all_pass's arithmetic on the survivors' prompts, with the base's all-pass status."""
    listed = sorted(p for p in survivors if p in all_pass)
    ranked = sorted(listed, key=lambda pid: hashlib.sha256(f"{bs.CAP_SEED}|{pid}".encode()).hexdigest())
    keep = min(len(ranked), (len(survivors) - len(ranked)) // 3)
    dropped = ranked[keep:]
    return {"listed": listed, "dropped": dropped,
            "cap": {"seed": bs.CAP_SEED, "rule": bs.CAP_RULE, "status": BASE_CAP_RULE,
                    "before": {"all_pass": len(ranked), "targets": len(survivors)},
                    "after": {"all_pass": keep, "targets": len(survivors) - len(dropped)}, "dropped": dropped}}


def select(manifest: dict, base: dict, attempts: list[dict], t: float = ge.T, want: dict | None = None) -> dict:
    items = {i["id"]: i for i in manifest["items"]}
    canon = manifest["canon_sha256"]
    want = expected(base, t) if want is None else want
    edited = {k for k, v in want.items() if "refused" not in v}
    problems, by_key = [], {}
    for r in attempts:
        k = key(r.get("prompt_id"), r.get("subseed", -1))
        if k not in edited:
            problems.append(f"{k}: not an edited base target (no other draw, no rescued attempt)")
        elif k in by_key:
            problems.append(f"{k}: appears twice")
        else:
            by_key[k] = r
            problems += binding(items[r["prompt_id"]], r, base["records"][k], want[k], canon)
    problems += [f"{k}: missing" for k in sorted(edited - set(by_key))]
    sel = base["selection"]
    out = {"name": NAME, "source": SOURCE, "rule": RULE, "reasons": list(bs.REASONS),
           "manifest": {"name": manifest.get("name"), "canon_sha256": canon},
           "base": {"selection_sha256": base["selection_sha256"], "targets_sha256": sel["targets_sha256"],
                    "attempts_sha256": sel["attempts_sha256"], "targets": len(base["targets"])},
           "gate": {"t": t, "version": ge.VERSION, "mjs_sha256": ge.MJS_SHA256, "route_sha256": ge.ROUTE_SHA256,
                    "parser": ge.PARSER, "placeholder": ge.PLACEHOLDER},
           "draws": "each base target's own (prompt, subseed) only", "serving": sel.get("serving")}
    if problems:
        return {**out, "verdict": "INCOMPLETE", "problems": sorted(problems), "targets": [], "log": [], "counts": {}}
    log, survivors, dropped_by = [], [], Counter()
    for k, bt in sorted(base["targets"].items()):
        w = want[k]
        entry = {"prompt_id": bt["prompt_id"], "subseed": bt["subseed"], "script_sha256_before": bt["script_sha256"],
                 "reply_sha256_before": bt["reply_sha256"]}
        if "refused" in w:
            why = [f"edit_refused:{w['refused']}"]
        else:
            why = bs.reasons(items[bt["prompt_id"]], by_key[k])
            entry |= {"script_sha256_after": w["script_sha256_after"], "reply_sha256_after": w["reply_sha256_after"],
                      "record_sha256": bs.record_sha(by_key[k])}
        dropped_by.update(why)
        log.append({**entry, "reasons": why, "selected": not why})
        if not why:
            survivors.append(k)
    c = cap([base["targets"][k]["prompt_id"] for k in survivors], base["all_pass"])
    targets = []
    for k in survivors:
        bt, w, r = base["targets"][k], want[k], by_key[k]
        if bt["prompt_id"] in c["dropped"]:
            continue
        targets.append({**{f: bt[f] for f in ("prompt_id", "family_id", "procedure", "app", "opportunity", "prompt_seed",
                                              "subseed", "priority", "messages")},
                        "reply": w["reply"], "reply_sha256": w["reply_sha256_after"],
                        "script_sha256": w["script_sha256_after"], "record_sha256": bs.record_sha(r), "source": SOURCE,
                        "gate": {"t": t, "sites": w["sites"], "script_sha256_before": w["script_sha256_before"],
                                 "reply_sha256_before": w["reply_sha256_before"]}})
    log = [{**e, "trimmed_all_pass": True} if e["selected"] and e["prompt_id"] in c["dropped"] else e for e in log]
    counts = {"base_targets": len(base["targets"]), "edited": len(edited),
              "edit_refused": sum(1 for v in want.values() if "refused" in v), "reverified": len(by_key),
              "survived": len(survivors), "dropped_by_reason": dict(sorted(dropped_by.items())),
              "targets_retained": len(targets)}
    return {**out, "verdict": "COMPLETE", "problems": [], "counts": counts, "all_pass_prompts": c["listed"],
            "all_pass_cap": c["cap"], "targets": targets, "log": log}


RECEIPT_JOB = "gate-reverify"  # gate_modal.run_job's record["job"]
VERIFY_FILE = "gated-verify.jsonl"


def bind_receipt(receipt: bytes, receipt_path: str, attempts_body: bytes, input_bytes: bytes, base: dict,
                 edited: set[str], manifest_bytes: bytes | None = None) -> dict:
    """The re-verify receipt's facts, once it binds (module doc); BaseRefused naming the first problem otherwise."""
    rec = json.loads(receipt)
    problems = []
    if rec.get("job") != RECEIPT_JOB:
        problems.append(f"the receipt is a {rec.get('job')!r} record, not {RECEIPT_JOB!r}")
    if not isinstance(rec.get("dry"), bool):
        problems.append("the receipt does not say whether it was dry")
    if rec.get("failure") != "":
        problems.append(f"the re-verify failed: {str(rec.get('failure'))[:200]}")
    shards, rc = rec.get("shards") or [], rec.get("verify_rc") or {}
    if not shards or sorted(rc) != sorted(shards) or any(v != 0 for v in rc.values()):
        problems.append(f"not every shard of {shards} returned rc 0: {rc}")
    if rec.get("redaction_refused"):
        problems.append("the receipt refused a redaction")
    if (rec.get("files_sha256") or {}).get(VERIFY_FILE) != sha256(attempts_body):
        problems.append(f"--attempts is not the receipt's {VERIFY_FILE} (sha256)")
    if (rec.get("input") or {}).get("sha256") != sha256(input_bytes):
        problems.append("--input is not the gate-input.json the receipt's job read (sha256)")
    if manifest_bytes is not None and (rec.get("manifest") or {}).get("sha256") != sha256(manifest_bytes):
        problems.append("--manifest is not the manifest the receipt's job read (sha256)")
    inp = json.loads(input_bytes)
    sel = base["selection"]
    if inp.get("base") != {"selection_sha256": base["selection_sha256"], "targets_sha256": sel["targets_sha256"]}:
        problems.append("the re-verify input was not gated from this base (selection and targets sha256)")
    if sorted(inp.get("keys") or []) != sorted(edited) or (rec.get("input") or {}).get("draws") != len(edited):
        problems.append("the re-verify input's draws are not exactly the edited base targets")
    if problems:
        raise BaseRefused("re-verify receipt: " + "; ".join(problems))
    return {"receipt": receipt_path, "receipt_sha256": sha256(receipt), "dry": rec["dry"], "job": RECEIPT_JOB,
            "input_sha256": sha256(input_bytes), "base": inp["base"], "draws": len(edited),
            "gated_verify_sha256": sha256(attempts_body), "shards": len(shards), "code": rec.get("code"),
            "started_utc": rec.get("started_utc")}


def disposition(result: dict, base: dict, log: list[dict]) -> tuple[dict, dict]:
    """(each original base target's fate, the per-procedure ledger before/queued/passed/selected)."""
    fate, ledger = {}, {}
    for e in log:
        k = key(e["prompt_id"], e["subseed"])
        why = e["reasons"]
        fate[k] = (("refused_r5bank" if why == [f"edit_refused:{R5_REASON}"] else f"refused_editor:{why[0].split(':', 1)[1]}")
                   if why and why[0].startswith("edit_refused:") else f"failed:{','.join(why)}" if why
                   else "trimmed_all_pass" if e.get("trimmed_all_pass") else "selected")
        proc = base["targets"][k].get("procedure") or base["targets"][k]["family_id"]
        row = ledger.setdefault(proc, {"before": 0, "queued": 0, "passed": 0, "selected": 0})
        row["before"] += 1
        row["queued"] += not fate[k].startswith("refused")
        row["passed"] += fate[k] in ("selected", "trimmed_all_pass")
        row["selected"] += fate[k] == "selected"
    if len(fate) != len(base["targets"]) or sum(r["selected"] for r in ledger.values()) != len(result.get("targets") or []):
        raise BaseRefused("the disposition does not account for every base target once")
    return dict(sorted(fate.items())), dict(sorted(ledger.items()))


def _where(path: Path) -> str:
    """A path as the selection records it: repo-relative inside the checkout, absolute otherwise."""
    rp = Path(path).resolve()
    return str(rp.relative_to(RECIPE.parent)) if rp.is_relative_to(RECIPE.parent) else str(rp)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--base-attempts", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--attempts", required=True, type=Path)
    p.add_argument("--receipt", required=True, type=Path, help="the re-verify job's gate_reverify.record.json")
    p.add_argument("--input", required=True, type=Path, help="the gate-input.json the re-verify job read")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    try:
        manifest_bytes = a.manifest.read_bytes()
        manifest = json.loads(manifest_bytes)
        base_attempts = a.base_attempts.read_bytes()
        body = a.attempts.read_bytes()
        attempts = rows(body)
        receipt, input_bytes = a.receipt.read_bytes(), a.input.read_bytes()
    except (OSError, ValueError) as e:
        print(f"gate_select: the inputs cannot be read: {e}", file=sys.stderr)
        return 5
    try:
        base = load_base(a.base, base_attempts, manifest)
        want = expected(base)
        edited = {k for k, v in want.items() if "refused" not in v}
        reverify = bind_receipt(receipt, _where(a.receipt), body, input_bytes, base, edited, manifest_bytes)
        reverify["paths"] = {"attempts": _where(a.attempts), "input": _where(a.input), "manifest": _where(a.manifest),
                             "base_attempts": _where(a.base_attempts)}
        result = select(manifest, base, attempts, want=want)
        result["reverify"] = reverify
        if result["verdict"] == "COMPLETE":
            result["disposition"], result["ledger"] = disposition(result, base, result["log"])
        targets, log = result.pop("targets"), result.pop("log")
        r4bank_guard.refuse(targets)
    except (BaseRefused, r4bank_guard.Refused) as e:
        print(f"gate_select: {e}", file=sys.stderr)
        return 3
    a.out.mkdir(parents=True, exist_ok=True)
    result["attempts_sha256"] = sha256(body)
    if result["verdict"] == "COMPLETE":
        text = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in targets)
        (a.out / "targets.jsonl").write_text(text, encoding="utf-8")
        (a.out / "attempt-log.jsonl").write_text("".join(json.dumps(e) + "\n" for e in log))
        result["targets_sha256"] = result["reverify"]["targets_sha256"] = sha256(text.encode())
    (a.out / "selection.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": result["verdict"], "counts": result["counts"], "problems": result["problems"][:5]}))
    return 0 if result["verdict"] == "COMPLETE" else 2


if __name__ == "__main__":
    sys.exit(main())
