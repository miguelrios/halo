"""Compile the pair scripts with the AgentRun workflow-mode compiler.

    python3.12 compiler/compile.py [family_id ...]

For each compiler/pairs/<family_id>/script[.<v>].js, writes compiler/out/<family_id>/ tools.json, then runs
`agentrun-dsl compile-script` and writes workflow[.<v>].json and result[.<v>].json (ok, diagnostics, facts).
The CLI is LANEF_DSL (default: the feat/workflow-mode worktree's packages/dsl/dist/cli.js).
Hand-over tools are the host's call: here, the escalation tools of the worlds.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
WORK = HERE.parent
sys.path[:0] = [str(WORK / "worlds" / "gold"), str(WORK / "worlds")]

import harness  # noqa: E402
import halo_worlds  # noqa: E402

CLI = os.environ.get("LANEF_DSL", str(pathlib.Path.home() / "worktrees/agentrun-workflow-mode/packages/dsl/dist/cli.js"))
HANDOVER = {"escalate", "escalate_ticket"}
PAIRS = HERE / "pairs"
OUT = HERE / "out"


def tool_specs(fam) -> list[dict]:
    return [{"name": t.name, "description": t.description, "parameters": t.parameters, "returns": t.returns,
             "effect": t.effect, "handover": t.name in HANDOVER} for t in fam.tools]


def compile_family(fid: str) -> list[tuple[str, dict]]:
    fam = halo_worlds.get(fid)
    gold = harness.load(fid)
    out = OUT / fid
    out.mkdir(parents=True, exist_ok=True)
    (out / "tools.json").write_text(json.dumps(tool_specs(fam), indent=1), encoding="utf-8")
    (out / "input.schema.json").write_text(json.dumps(gold["schemas"][gold["input"]["schemaId"]]), encoding="utf-8")
    (out / "output.schema.json").write_text(json.dumps(gold["schemas"][gold["output"]["schemaId"]]), encoding="utf-8")
    results = []
    for script in sorted((PAIRS / fid).glob("script*.js")):
        variant = script.name[len("script"):-len(".js")]
        proc = subprocess.run(["node", CLI, "compile-script", str(script), "--tools", str(out / "tools.json"),
                               "--input-schema", str(out / "input.schema.json"), "--output-schema", str(out / "output.schema.json"),
                               "--name", f"{fid}{variant}"], capture_output=True, text=True)
        if proc.returncode == 2 or not proc.stdout.strip():
            result = {"ok": False, "error": proc.stderr.strip()}
        else:
            result = json.loads(proc.stdout)
        wf = result.pop("workflow", None)
        if wf is not None:
            (out / f"workflow{variant}.json").write_text(json.dumps(wf, indent=1), encoding="utf-8")
        (out / f"result{variant}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        results.append((fid + variant, result))
    return results


def main(argv: list[str]) -> int:
    fams = argv or sorted(p.parent.name for p in PAIRS.glob("*/script.js"))
    bad = 0
    for fid in fams:
        for name, result in compile_family(fid):
            if result.get("ok"):
                f = result["facts"]
                print(f"{name}: ok  tools={[t['name'] for t in f['tools']]} writes={f['writes']} handovers={f['handovers']} "
                      f"model={[m['kind'] for m in f['modelCalls']]} loops={[(l['kind'], l['line']) for l in f['loops']]}")
            else:
                bad += 1
                print(f"{name}: REFUSED {result.get('error', '')}")
                for d in result.get("diagnostics", []):
                    print(f"   {d['line']}:{d['column']} {d['code']}: {d['reason']} | {d['rewrite']}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
