"""Workflow-mode refusal census: which compiler rules refuse scripts that code mode runs.

    python compiler/refusal_census.py --cli <pin>/dist/cli.mjs --out <file.json> <tag> [<tag> ...]

Each tag names a paired replay in results/replay (<tag>.codemode.json, its trajectories, and <tag>.js.json). Every
unique script (family, sha256) is recompiled with the given CLI, the same call the js arm makes
(halo_env.js_format.compile_tools), and set against its code-mode outcome on the same seeds. The record counts, per
diagnostic code, the scripts code mode solved and the scripts it ran and failed. Run it on the replay's own pin:
`check` counts the scripts whose recompile disagrees with the js arm's own refusal, and should be 0.

Code mode's outcome under --oracle comes from the instance's oracle, which answers a classify whatever its state
holds. A refused script that code mode "solved" can therefore be broken in a way only a real judge would show. The
record keeps each such script's first diagnostics and their source lines, so it can be read case by case.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WORK / "halo_env"), str(WORK / "worlds")]

RAN = ("solved", "failed_after_writes", "failed_no_writes")


def load(tag: str) -> list[dict]:
    from halo_env.replay import outcome  # noqa: PLC0415

    base = WORK / "results" / "replay" / tag
    cm = {e["id"]: e for e in json.loads(Path(f"{base}.codemode.json").read_text())["episodes"] if not e.get("slice")}
    js = {e["id"]: e for e in json.loads(Path(f"{base}.js.json").read_text())["episodes"] if not e.get("slice")}
    out = []
    for line in Path(f"{base}.codemode.trajectories.jsonl").read_text().splitlines()[1:]:
        row = json.loads(line)
        script = (row.get("record") or {}).get("script")
        if row["id"] in cm and row["id"] in js and script:
            out.append({"tag": tag, "id": row["id"], "family": row["family_id"], "script": script,
                        "codemode": outcome(cm[row["id"]]), "js": outcome(js[row["id"]])})
    return out


def compile_all(cli: str, scripts: dict[tuple[str, str], str]) -> dict[tuple[str, str], dict]:
    import halo_worlds  # noqa: PLC0415
    from halo_env.js_format import compile_tools  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as tmp:
        tools = {}
        for fid in {k[0] for k in scripts}:
            tools[fid] = os.path.join(tmp, f"{fid}.json")
            Path(tools[fid]).write_text(json.dumps(compile_tools(halo_worlds.get(fid))))

        def one(key):
            proc = subprocess.run(["node", cli, "compile-script", "-", "--tools", tools[key[0]]], input=scripts[key],
                                  capture_output=True, text=True, timeout=120)
            try:
                return key, json.loads(proc.stdout)
            except ValueError:
                return key, {"ok": None, "error": proc.stderr.strip()[-300:]}

        with cf.ThreadPoolExecutor(16) as pool:
            return dict(pool.map(one, list(scripts)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cli", required=True, help="the pinned agentrun-dsl dist/cli.mjs")
    ap.add_argument("--out", required=True)
    ap.add_argument("tags", nargs="+")
    args = ap.parse_args(argv)

    episodes = [e for tag in args.tags for e in load(tag)]
    scripts = {}
    for e in episodes:
        e["key"] = (e["family"], hashlib.sha256(e["script"].encode()).hexdigest())
        scripts.setdefault(e["key"], e["script"])
    compiled = compile_all(args.cli, scripts)

    check = sum((e["js"] == "refused_before_run") != (compiled[e["key"]].get("ok") is False) for e in episodes)
    faults = sorted({e["key"][1][:12] for e in episodes if compiled[e["key"]].get("ok") is None})
    first = {}
    for e in episodes:  # a script's first episode stands for it
        first.setdefault(e["key"], e)

    table = collections.Counter()
    by_code = {o: collections.Counter() for o in RAN}
    sole = {o: collections.Counter() for o in RAN}
    cases = []
    for key, e in first.items():
        res = compiled[key]
        refused = res.get("ok") is False
        table[(e["tag"], e["codemode"], "refused" if refused else "compiled")] += 1
        if not refused or e["codemode"] not in RAN:
            continue
        codes = sorted({d["code"] for d in res.get("diagnostics") or []})
        for c in codes:
            by_code[e["codemode"]][c] += 1
        if len(codes) == 1:
            sole[e["codemode"]][codes[0]] += 1
        lines = e["script"].splitlines()
        cases.append({"id": e["id"], "tag": e["tag"], "codemode": e["codemode"], "sha256": key[1][:12], "codes": codes,
                      "diagnostics": [{"line": d.get("line"), "column": d.get("column"), "code": d.get("code"),
                                       "reason": d.get("reason"),
                                       "source": lines[d["line"] - 1].strip()[:200] if isinstance(d.get("line"), int)
                                       and 0 < d["line"] <= len(lines) else None}
                                      for d in (res.get("diagnostics") or [])[:4]]})

    record = {
        "what": "workflow-mode refusals of scripts code mode ran: each unique script recompiled with --cli, set against "
                "its code-mode outcome on the same seeds",
        "tags": args.tags, "cli_sha256": hashlib.sha256(Path(args.cli).read_bytes()).hexdigest(),
        "episodes": len(episodes), "scripts": len(first),
        "check_recompile_vs_js_arm_disagreements": check, "compiler_faults": faults,
        "table": [{"tag": t, "codemode": c, "workflow": w, "scripts": n} for (t, c, w), n in sorted(table.items())],
        "refused_by_code": {o: [{"code": c, "scripts": n, "only_code": sole[o][c]} for c, n in by_code[o].most_common()]
                            for o in RAN},
        "cases": sorted(cases, key=lambda c: (RAN.index(c["codemode"]), c["id"])),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1) + "\n")
    solved = sum(n for (_, c, _), n in table.items() if c == "solved")
    print(json.dumps({"scripts": len(first), "check": check, "faults": len(faults), "codemode_solved": solved,
                      "solved_refused": sum(by_code["solved"].values()) and len([c for c in cases if c["codemode"] == "solved"]),
                      "ran_failed_refused": len([c for c in cases if c["codemode"] != "solved"])}))
    return 1 if check or faults else 0


if __name__ == "__main__":
    sys.exit(main())
