#!/usr/bin/env python3
"""Strict Bar-1 (R2-BAR1-PREREG-1209.md) + Bar-2 (Peer PREREG.md) auditor & scorer for Round-2 arms.

Enforces ALL 5 INCOMPLETE clauses of R2-BAR1-PREREG-1209.md before issuing PASS/FAIL,
cross-checks Bar 2 against Peer's contract, and reads physical H100-h from container-meter.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, "<scratch>/r2-launch")
import score_r2 as sr

PANEL_ROOT = Path("<panel reads>/R2-PANEL-1209")
PEER_WT = Path("<home>/peer-panel-1209")
WT = Path("<scratch>/h1-wt")
DRAWS = (3, 4, 5, 6, 7, 8)
EXPECTED_PEER_COMMIT = "c474b0decf320287b7ea9ad908d3426690101e57"
FULL_MAN_SHA = "1326d9d467311bba431245aa1b480f8ee84bc81aa7ec8eeb49300a47f3606aec"
PUB_MAN_SHA = "5f4b7fbc475464f8c555ff11d86f8938bf312c983a2df5ecc08270f580e9cc05"
BA4_DIGEST = "ab529299b98964d38506d97e9acd1ca0d4cdf39c38678c1daee0658dd71ed99b"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def check_read_complete(label: str, expected_scope: str, expected_digest: str | None) -> tuple[list[str], dict]:
    issues: list[str] = []
    meta: dict = {"label": label}
    d = PANEL_ROOT / label
    sp = d / "screen.json"
    if not sp.is_file():
        return [f"{label}: missing screen.json"], meta
    screen = json.loads(sp.read_bytes())
    meta["screen"] = screen
    if screen.get("status") != "COMPLETE":
        issues.append(f"{label}: screen.status={screen.get('status')}")
    if screen.get("arm") != label:
        issues.append(f"{label}: screen.arm={screen.get('arm')}")
    if screen.get("scope") != expected_scope:
        issues.append(f"{label}: screen.scope={screen.get('scope')} != {expected_scope}")
    want_msha = FULL_MAN_SHA if expected_scope == "full" else PUB_MAN_SHA
    if screen.get("manifest_sha256") != want_msha:
        issues.append(f"{label}: manifest_sha256 mismatch")
    if screen.get("code_commit") != EXPECTED_PEER_COMMIT:
        issues.append(f"{label}: code_commit={screen.get('code_commit')} != {EXPECTED_PEER_COMMIT}")
    weights = (screen.get("serving") or {}).get("weights", "")
    meta["weights"] = weights
    if expected_digest and not weights.endswith("@sha256:" + expected_digest):
        issues.append(f"{label}: weights {weights} != digest {expected_digest}")

    rc_p = d / "rc"
    if not rc_p.is_file() or not rc_p.read_text().strip().startswith("rc=0 stopped=1"):
        issues.append(f"{label}: bad/missing rc ({rc_p.read_text().strip() if rc_p.is_file() else 'missing'})")
    td_p = d / "teardown.json"
    if not td_p.is_file():
        issues.append(f"{label}: missing teardown.json")

    sids: set[str] = set()
    sessions = screen.get("sessions") or {}
    for draw in DRAWS:
        if str(draw) not in sessions:
            issues.append(f"{label}: missing ss{draw} in screen.json")
            continue
        pp = d / f"ss{draw}/paired.json"
        if not pp.is_file():
            issues.append(f"{label}: missing ss{draw}/paired.json")
            continue
        raw = pp.read_bytes()
        if sha(raw) != sessions[str(draw)].get("paired_sha256"):
            issues.append(f"{label}: ss{draw} paired_sha256 mismatch")
        obj = json.loads(raw)
        if obj.get("schema") != 1 or obj.get("model") != label or obj.get("sampling_seed") != draw:
            issues.append(f"{label}: ss{draw} paired metadata mismatch")
        if obj.get("weights") != weights or obj.get("manifest_sha256") != want_msha:
            issues.append(f"{label}: ss{draw} paired weights/manifest mismatch")
        if obj.get("code_commit") != screen.get("code_commit") or obj.get("prereg_sha256") != screen.get("prereg_sha256"):
            issues.append(f"{label}: ss{draw} paired commit/prereg mismatch")
        sid = obj.get("session_id")
        if not sid or sid in sids:
            issues.append(f"{label}: ss{draw} missing/duplicate session_id {sid}")
        else:
            sids.add(sid)
    meta["session_ids"] = sids

    mp = d / "container-meter.json"
    if mp.is_file():
        meta["meter"] = json.loads(mp.read_text())
    return issues, meta


def audit_and_score(arm: str, guards_root: Path | None = None) -> dict:
    issues: list[str] = []
    ba4_issues, ba4_meta = check_read_complete("ba4", "full", BA4_DIGEST)
    issues.extend(ba4_issues)

    all_sids = set(ba4_meta.get("session_ids") or set())
    used_weights = {ba4_meta.get("weights")} if ba4_meta.get("weights") else set()
    meters = {}

    for sd in (42, 43, 44):
        lbl = f"{arm}-s{sd}"
        scope = "public" if sd == 44 else "full"
        # Look up committed 27-file digest from r2-build-records/<arm>/s<sd>/h2_latest.json
        rec_p = WT / f"<notes>/h2_latest.json"
        rec = json.loads(rec_p.read_text())
        exp_dig = rec["merged"]["serving_digest"]
        c_issues, c_meta = check_read_complete(lbl, scope, exp_dig)
        issues.extend(c_issues)
        if c_meta.get("meter"):
            meters[lbl] = c_meta["meter"]
        # Check serving settings match BA4 except weights, and unique weights/session_ids
        if "screen" in ba4_meta and "screen" in c_meta:
            b_srv = ba4_meta["screen"].get("serving") or {}
            c_srv = c_meta["screen"].get("serving") or {}
            for k, v in b_srv.items():
                if k != "weights" and c_srv.get(k) != v:
                    issues.append(f"{lbl}: serving.{k} mismatch vs ba4")
        w = c_meta.get("weights")
        if w:
            if w in used_weights:
                issues.append(f"{lbl}: duplicate weights {w}")
            used_weights.add(w)
        c_sids = c_meta.get("session_ids") or set()
        if not all_sids.isdisjoint(c_sids):
            issues.append(f"{lbl}: overlapping session_ids with another read")
        all_sids.update(c_sids)

    if issues:
        return {"arm": arm, "status": "INCOMPLETE", "issues": issues, "meters": meters}

    seed_dirs = {sd: PANEL_ROOT / f"{arm}-s{sd}" for sd in (42, 43, 44)}
    guard_dirs = {sd: guards_root / f"s{sd}/guards" for sd in (42, 43, 44)} if guards_root else None
    res = sr.score_arm(seed_dirs, PANEL_ROOT / "ba4", sessions=list(DRAWS), seeds_full=[42, 43], guard_dirs=guard_dirs)
    res["arm"] = arm
    res["status"] = "COMPLETE"
    res["bar1_prereg"] = "76eb2f71fe6c37413589a843eea898607ff8758f:<notes>/R2-BAR1-PREREG-1209.md"
    res["bar1_prereg_sha256"] = "58d6bdb05d7aaf4633316de4316fb426f93994376c8db48e83237a369073679e"
    res["meters"] = meters
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["h9", "r2a", "r2b", "r2c", "r2d", "r2e", "r2f", "r2g"])
    ap.add_argument("--guards-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    res = audit_and_score(args.arm, guards_root=args.guards_root)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
