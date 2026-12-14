"""BT-GATE's PROJECTION of the dose, on CPU, before the re-verify: what r4dose would build if every gated draw passed
its nine worlds exactly as its base draw did. Never a build input: it writes under ``--out`` only, every file it writes
is named ``projected``, and bake_train trains only the committed gate dose at GATE_DOSE_SHA, set from the real build.

1. projected re-verify records: each gated draw's base verify record with the gated reply, its sha256 and its script's;
2. recipe/gate_select.py's ``select`` on them (the real code: binding, reasons, the all-pass cap);
3. recipe/r4dose.py's ``build`` on that selection with ``--gate-base`` (the real code: Halo's tokenizer, packing and
   collator, the 25% packed share, the all-pass recheck);
4. rung 4's shipped rows measured the same way, to show the derived train rows and packs reproduce rung4_lines' pins;
5. rung 4's 31 dosed prompts against the projected dose: kept gated, or why not (edit refused, not picked).

    HALO_NODE=<node> HALO_ROOT=<halo> python3 recipe/gate_project.py --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

RECIPE = Path(__file__).resolve().parent
WORK = RECIPE.parent
sys.path.insert(0, str(RECIPE))
import gate_edit as ge  # noqa: E402
import gate_select as gs  # noqa: E402
import r4dose as dose  # noqa: E402

BASE = WORK / "results/r4harvest/bmin-harvest-select"
HARVEST = WORK / "results/r4harvest/bmin-harvest-full"
MANIFEST = WORK / "results/r4harvest/harvest-manifest.json"
REPLAY = WORK / "recipe/qwen3.8-27b/data/replay-280.messages.jsonl"
R4_DOSE = WORK / "recipe/qwen3.8-27b/data/r4-dose/r4dose.json"
R4_ROWS = WORK / "recipe/qwen3.8-27b/data/r4-dose/messages.jsonl"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def projected_attempts(base: dict) -> list[dict]:
    """Each edited base target's base record, with the gated reply: the projection's one assumption."""
    out = []
    for k, w in gs.expected(base).items():
        if "refused" in w:
            continue
        r = dict(base["records"][k])
        r.update(reply=w["reply"], reply_sha256=w["reply_sha256_after"], script_sha256=w["script_sha256_after"])
        out.append(r)
    return out


def rung4_against(gate: dict, r4: dict, selection: dict) -> dict:
    """Rung 4's dosed prompts: kept in the gate dose, or why not; and the gate dose's prompts rung 4 did not dose."""
    pid = lambda i: i[len("bmin/"):].rsplit("#", 1)[0]  # noqa: E731
    r4_ids, g_ids = r4["scripts_kept"]["ids"], gate["scripts_kept"]["ids"]
    g_p = {pid(i) for i in g_ids}
    log = {e["prompt_id"]: e for e in selection.get("_log", [])}
    rows = []
    for i in r4_ids:
        p = pid(i)
        e = log.get(p) or {}
        why = ("kept_gated" if p in g_p else
               (e.get("reasons") or ["?"])[0] if not e.get("selected") else
               "all_pass_trimmed" if e.get("trimmed_all_pass") else "not_picked")
        rows.append({"prompt_id": p, "gate": why})
    kept = sum(r["gate"] == "kept_gated" for r in rows)
    return {"rung4_dosed": len(r4_ids), "kept_gated": kept, "not_kept": [r for r in rows if r["gate"] != "kept_gated"],
            "new_in_gate": sorted(g_p - {pid(i) for i in r4_ids})}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    manifest = json.loads(MANIFEST.read_text())
    attempts = b"".join((HARVEST / f"verify.shard{i}of32.jsonl").read_bytes() for i in range(32))
    base = gs.load_base(BASE, attempts, manifest)
    sel = gs.select(manifest, base, projected_attempts(base))
    if sel["verdict"] != "COMPLETE":
        raise SystemExit(f"projected selection {sel['verdict']}: {sel['problems'][:3]}")
    sel["disposition"], sel["ledger"] = gs.disposition(sel, base, sel["log"])
    targets, log = sel.pop("targets"), sel.pop("log")
    sdir = a.out / "projected-selection"
    sdir.mkdir(parents=True)
    text = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in targets)
    (sdir / "targets.jsonl").write_text(text, encoding="utf-8")
    sel["targets_sha256"] = sha(text)
    sel["projected"] = "every gated draw assumed to pass as its base draw did; not a build input"
    (sdir / "selection.json").write_text(json.dumps(sel, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    from halo_text import HaloText

    halo = HaloText(dose.CONFIG)
    if halo.problems:
        raise SystemExit("; ".join(halo.problems))
    gate = dose.build(halo, REPLAY, sdir, 0, dose.MAX_SHARE, a.out / "projected-dose", gate_base=BASE, projection=True)
    r4 = json.loads(R4_DOSE.read_text())
    replay, scripts = REPLAY.read_bytes(), R4_ROWS.read_bytes()[len(REPLAY.read_bytes()):]
    r4_measured = dose.measure(halo, replay, scripts)
    tp = r4_measured["train_packed"]
    report = {
        "projected": True, "assumption": sel["projected"],
        "selection": {"counts": sel["counts"], "all_pass_cap": sel["all_pass_cap"]["after"]},
        "dose": {"rows": gate["scripts_kept"]["rows"], "gated": sum(1 for _ in gate["scripts_kept"]["ids"]),
                 "share": gate["measured"]["share"], "packs": gate["measured"].get("packs"),
                 "train_rows": gate["measured"]["train_packed"]["replay"]["rows"] + gate["measured"]["train_packed"]["script"]["rows"],
                 "all_pass": gate["all_pass"], "tried": gate["tried"], "built_sha256": gate["built"]["sha256"],
                 "replay_sha256": gate["replay"]["sha256"], "seed": gate["seed"], "config_sha256": gate["config_sha256"]},
        "rung4_derivation": {"train_rows": tp["replay"]["rows"] + tp["script"]["rows"], "packs": r4_measured["packs"],
                             "share": r4_measured["share"], "built_sha256": r4_measured.get("built_sha256")},
        "rung4_31": rung4_against(gate, r4, {"_log": log}),
        "ledger": gate.get("gate_ledger"),
    }
    (a.out / "projected.report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
