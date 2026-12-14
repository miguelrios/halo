"""DOSE3 v3.1 for the VALID arms (lead 2026-12-09): v2's 277 rows kept as they are, then the headroom up to a script
share of 0.75 filled in the lead's order:
(i) runtime-options A + B pairs (recipe/runtime_options.py), up to --rt pairs, the apps taken in turn;
(ii) generic B (recipe/compiler_rows.py), one per prompt, the break kind rotating;
(iii) generic A.

The share is the script share of trained tokens as stage 1 trains: ``train_on_last_assistant_only: true`` (the lead's
VALID-1 ruling), measured with the DOSE3 yaml (r4dose.CONFIG) plus that one key, so a B row costs its last turn only.
Each candidate's cost is its own trained count alone under that config; a candidate that would take the share over
the cap is skipped and the next one tried. The built file is then measured whole (r4dose.measure, packed train split
and whole file) under both configs, and rows are cut from the end of the added list until the last-assistant-only
share holds on both. The both-turns share is recorded beside it.

Every candidate passes r4dose.guard (r4bank, r5bank, train fence) and the dead-filter lint (recipe/script_lint.py)
first; refused rows are recorded by id. Brier retention is the 1-turn rows: v2 + the chosen A rows (runtime-options
and generic); B rows are stage 1 only.

    HALO_ROOT=<halo> python3 recipe/dose3_v31.py --dose3 recipe/qwen3.8-27b/data/dose3/messages.jsonl \\
        --rt-a RA.jsonl --rt-b RB.jsonl --gen-a A.jsonl --gen-b B.jsonl --out DIR

DOSE3 v3.2 (lead 2026-12-09, after wave 1): the same with no generic rows, ``--gen-a``/``--gen-b`` left out and
``--kind dose3-v3.2``: v2 plus the runtime-options pairs only, nothing cut while the share is under the cap.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import tempfile
from pathlib import Path

import r4dose
import script_lint

LAST_ONLY_KEY = "train_on_last_assistant_only: true\n"


def load(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def n_assistant(r: dict) -> int:
    return sum(m["role"] == "assistant" for m in r["messages"])


def kind_of(r: dict) -> str:
    if r["source"] in ("runtime-options-valid", "runtime-options-repair"):
        return r["source"]
    if r["source"] == "compiler-repair":
        return "compiler-repair/" + r["id"].split("/", 2)[1]
    return r["source"]


def rotate_apps(rows: list[dict]) -> list[dict]:
    """``rows`` (ids ``.../rtopts.<app>.<seed>``) with the apps taken in turn: every app's first row, then every app's
    second, ..., each app keeping its file order."""
    by_app: dict[str, list[dict]] = {}
    for r in rows:
        by_app.setdefault(r["id"].rsplit("/", 1)[1].split(".")[1], []).append(r)
    out, i = [], 0
    while len(out) < len(rows):
        out.extend(rs[i] for rs in by_app.values() if i < len(rs))
        i += 1
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dose3", required=True, type=Path)
    ap.add_argument("--rt-a", required=True, type=Path)
    ap.add_argument("--rt-b", required=True, type=Path)
    ap.add_argument("--gen-a", type=Path, help="generic A rows; left out: none")
    ap.add_argument("--gen-b", type=Path, help="generic B rows; left out: none")
    ap.add_argument("--kind", default="dose3-v3.1")
    ap.add_argument("--rt", type=int, default=40)
    ap.add_argument("--max-share", type=float, default=0.75)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    v2 = load(a.dose3)
    replay = [r for r in v2 if r["source"] == "self-replay"]
    gated = [r for r in v2 if r["source"] != "self-replay"]
    rt_a, rt_b, gen_a, gen_b = load(a.rt_a), load(a.rt_b), load(a.gen_a) if a.gen_a else [], load(a.gen_b) if a.gen_b else []

    refused: dict[str, str] = {}

    def ok(r: dict) -> bool:
        dead = [d for m in r["messages"] if m["role"] == "assistant" for d in script_lint.dead_filter_loops(m["content"])]
        if dead:
            refused[r["id"]] = f"lint: {dead}"
            return False
        try:
            r4dose.guard(r4dose.jr.dumps([r]))
        except Exception as e:  # noqa: BLE001  r4bank_guard.Refused or a fence refusal: the row is out
            refused[r["id"]] = f"guard: {str(e)[:200]}"
            return False
        return True

    from halo_text import HaloText

    halo_both = HaloText(r4dose.CONFIG)
    tmp = tempfile.TemporaryDirectory()  # held until the process ends: HaloText keeps the config path
    last_cfg = Path(tmp.name) / "r4_sft.last-assistant-only.yaml"
    last_cfg.write_text(Path(r4dose.CONFIG).read_text() + LAST_ONLY_KEY)
    halo_last = HaloText(last_cfg)
    for h in (halo_both, halo_last):
        if h.problems:
            raise SystemExit("; ".join(h.problems))
    if not halo_last.args.train_on_last_assistant_only or halo_both.args.train_on_last_assistant_only:
        raise SystemExit("the two configs do not differ in train_on_last_assistant_only as meant")

    rb = r4dose.jr.dumps(replay)
    cnt = r4dose.per_row_whole(halo_last, rb, r4dose.jr.dumps(gated + rt_a + rt_b + gen_a + gen_b))
    replay_t = sum(cnt[r["id"]] for r in replay)
    gated_t = sum(cnt[r["id"]] for r in gated)
    budget = a.max_share / (1 - a.max_share) * replay_t - gated_t
    twin_rt = {r["id"].split("/", 1)[1]: r for r in rt_a}
    chosen: list[dict] = []
    used, over_budget = 0, 0

    def take(rows: list[dict]) -> bool:
        nonlocal used, over_budget
        cost = sum(cnt[r["id"]] for r in rows)
        if used + cost > budget:
            over_budget += 1
            return False
        if not all([ok(r) for r in rows]):
            return False
        chosen.extend(rows)
        used += cost
        return True

    n_rt = 0
    for b_row in rotate_apps(rt_b):  # (i) runtime-options pairs, the apps in turn
        if n_rt >= a.rt:
            break
        twin = twin_rt.get(b_row["id"].split("/", 1)[1])
        if twin is not None and take([twin, b_row]):
            n_rt += 1
    kinds = ("template-question", "computed-criteria", "mutated-criteria")
    by_prompt: dict[str, dict[str, dict]] = {}
    for r in gen_b:
        _, kind, pid = r["id"].split("/", 2)
        by_prompt.setdefault(pid, {})[kind] = r
    for n, pid in enumerate(by_prompt):  # (ii) generic B, one per prompt, the kind rotating
        have = by_prompt[pid]
        pick = next((have[k] for k in kinds[n % 3:] + kinds[:n % 3] if k in have), None)
        if pick is not None:
            take([pick])
    for r in gen_a:  # (iii) generic A
        take([r])

    def measured(rows: list[dict]) -> dict:
        scripts = r4dose.jr.dumps(gated + rows)
        out = {}
        for name, h in (("last_assistant_only", halo_last), ("both_turns", halo_both)):
            res = r4dose.measure(h, rb, scripts)
            if res["problems"]:
                raise SystemExit("; ".join(res["problems"][:5]))
            out[name] = {"share": res["share"], "packs": res.get("packs"),
                         "trained": {g: {k: res[g][k]["trained"] for k in r4dose.KINDS} for g in ("train_packed", "whole_file")}}
        return out

    cut = 0
    while True:  # cut from the end: a pair's B follows its A, so no B stays without its twin
        kept = chosen[:len(chosen) - cut]
        m = measured(kept)
        if all(s is None or s <= a.max_share for s in m["last_assistant_only"]["share"].values()):
            break
        if cut == len(chosen):
            raise SystemExit(f"v2 alone is over the cap: {m['last_assistant_only']['share']}")
        cut += 1
    built = r4dose.jr.combine(rb, r4dose.jr.dumps(gated + kept))
    retention_rows = gated + [r for r in kept if n_assistant(r) == 1]
    retention = r4dose.jr.combine(rb, r4dose.jr.dumps(retention_rows))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "messages.jsonl").write_bytes(built)
    (a.out / "retention.messages.jsonl").write_bytes(retention)
    by_kind = collections.Counter(kind_of(r) for r in kept)
    rec = {"kind": a.kind,
           "rule": (f"script share of trained tokens <= {a.max_share}, train_on_last_assistant_only: true (DOSE3 yaml "
                    "+ that key), on both the packed train split and the whole file; fill order runtime-options "
                    "pairs, generic B, generic A"),
           "v2": {"rows": len(v2), "replay": len(replay), "gated": len(gated),
                  "sha256": hashlib.sha256(a.dose3.read_bytes()).hexdigest()},
           "inputs": {k: {"rows": len(load(p)), "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()} for k, p in
                      (("runtime_options_a", a.rt_a), ("runtime_options_b", a.rt_b), ("generic_a", a.gen_a),
                       ("generic_b", a.gen_b)) if p is not None},
           "added": {"rows": len(kept), "by_kind": dict(sorted(by_kind.items())), "runtime_options_pairs": n_rt,
                     "apps": dict(sorted(collections.Counter(r["id"].rsplit("/", 1)[1].split(".")[1] for r in kept
                                                             if r["source"] == "runtime-options-valid").items()))},
           "refused": refused, "skipped_over_budget": over_budget, "cut_after_measure": cut,
           "per_row_estimate": {"replay_trained": replay_t, "gated_trained": gated_t, "added_trained": used,
                                "share": round((gated_t + used) / (gated_t + used + replay_t), 4)},
           "measured": m,
           "built": {"rows": len(replay) + len(gated) + len(kept), "sha256": hashlib.sha256(built).hexdigest(),
                     "note": "stage 1 only; trained with train_on_last_assistant_only: true (lead VALID-1 ruling)"},
           "retention": {"rows": len(replay) + len(retention_rows), "sha256": hashlib.sha256(retention).hexdigest(),
                         "note": "Brier retention: 1-turn rows only (v2 + the chosen A rows)"}}
    (a.out / "record.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("added", "cut_after_measure", "measured", "built", "retention")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
