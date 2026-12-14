"""The workflow-mode subset check for EXPLORATION.md Q2: how much of what models write does the dialect accept?

An AST pass (``codemode_host/lint.mjs``, acorn) over each script reports what WORKFLOW-MODE.md's compiler refuses.
It approximates the contract until the compiler exists; the compiler decides. Findings have a ``kind``:

- ``contract``: a compile error the contract lists (an effect in a while loop or a ternary, try/catch around an
  effect, break, return or loop-carried reads in an effectful loop, recursion through effects, closures over state
  mutated after an effect, Date/fetch/eval and the like, unknown tools, arguments or result properties);
- ``unlowered``: a construct the contract gives no lowering for (an effect in a for(;;) or for...in loop, a switch,
  a callback other than ``Promise.all(arr.map(...))``, ``Promise.race``/``allSettled``, an effect not awaited, Pi
  globals such as ``text()`` or ``store()``);
- ``note``: allowed, counted (``console``).

A script is accepted when it parses and has no contract or unlowered finding. "Unbounded arrays from no source" is
not checked.

    python -m halo_env.js_lint <trajectory files or dirs> [--worlds halo_worlds halo_worlds.compose] --out results/lint

reads codemode-mode trajectories (``--mode codemode``) and writes ``js_lint.md`` and ``js_lint.json``: per model,
scripts, scripts whose target run passed, and how many of each the dialect accepts (the Q2 bar: at least 80% of
passing scripts).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from halo_env import backends, codemode_mode, js_surface
from halo_env.census import _lines, trajectory_files

LINTER = codemode_mode.HOST_DIR / "lint.mjs"
BLOCKING = ("contract", "unlowered")


@dataclass
class Script:
    source: str  # the trajectory file
    model: str
    id: str
    family_id: str
    split: str
    script: str
    target_passed: bool
    generalizes: bool
    stage: str | None = None
    parsed: bool = True
    error: str | None = None
    findings: list[dict] = field(default_factory=list)

    @property
    def accepted(self) -> bool:
        return self.parsed and not any(f["kind"] in BLOCKING for f in self.findings)


def tool_schemas(family: Any) -> dict[str, dict[str, Any]]:
    """``{name: {input, output}}`` for the linter: the family's tools, then the host tools it gets."""
    tools = [*js_surface.host_tools_for(family), *family.tools]
    return {t.name: {"input": getattr(t, "parameters", None), "output": getattr(t, "returns", None)} for t in tools}


def lint(items: Sequence[Mapping[str, Any]], *, command: Sequence[str] | None = None, timeout_s: float = 600.0) -> list[dict]:
    """Lint ``items`` (``{id, source, tools}``) in one linter process. One ``{id, parsed, error?, findings}`` each."""
    if not items:
        return []
    cmd = list(command) if command else [codemode_mode.resolve_node(), str(LINTER)]
    payload = "".join(json.dumps({"id": i, "source": it["source"], "tools": it.get("tools") or {}}) + "\n" for i, it in enumerate(items))
    done = subprocess.run(cmd, input=payload, capture_output=True, text=True, timeout=timeout_s, cwd=str(codemode_mode.HOST_DIR),
                          env=codemode_mode._runner_env(), check=False)  # fmt: skip
    if done.returncode:
        raise RuntimeError(f"linter failed: {done.stderr[-600:]}")
    results = [json.loads(line) for line in done.stdout.split("\n") if line.strip()]  # "\n" only
    if len(results) != len(items):
        raise RuntimeError(f"linter answered {len(results)} of {len(items)} scripts")
    return [{**r, "id": items[r["id"]].get("id", r["id"])} for r in sorted(results, key=lambda r: r["id"])]


def load_scripts(paths: Iterable[str | Path]) -> list[Script]:
    """Every codemode or ``--format js`` episode with a script, from the trajectory files under ``paths``."""
    out = []
    for path in trajectory_files(paths):
        lines = _lines(path)
        meta = (next(lines, None) or {}).get("meta") or {}
        if meta.get("mode") != "codemode" and meta.get("format") != "js":  # the scripts of either arm
            continue
        for line in lines:
            record = line.get("record") or {}
            script = record.get("script") or ((record.get("attempts") or [{}])[-1].get("script"))  # a host failure keeps it in the attempt
            if not script:
                continue
            runs = record.get("runs") or []
            target = [r for r in runs if r.get("role") == "target"]
            unseen = [r for r in runs if r.get("role") == "unseen"]
            passed = bool(target) and all(r.get("passed") for r in target)
            out.append(Script(
                source=path.name, model=meta.get("model") or "?", id=line.get("id") or "", family_id=line.get("family_id") or record.get("family_id") or "",
                split=line.get("split") or "", script=script, target_passed=passed,
                generalizes=passed and bool(unseen) and all(r.get("passed") for r in unseen), stage=record.get("final_stage"),
            ))  # fmt: skip
    return out


def lint_scripts(scripts: list[Script], worlds: Sequence[str]) -> list[Script]:
    families: dict[str, Any] = {}
    for spec in worlds:
        loaded = backends.load_worlds(spec)
        for family in loaded.families():
            families.setdefault(family.id, family)
    host = {t.name: {"input": t.parameters, "output": t.returns} for t in js_surface.HOST_TOOLS}
    items = [{"id": s.id, "source": s.script, "tools": tool_schemas(families[s.family_id]) if s.family_id in families else host} for s in scripts]
    for script, result in zip(scripts, lint(items), strict=True):
        script.parsed, script.error, script.findings = bool(result.get("parsed")), result.get("error"), list(result.get("findings") or [])
    return scripts


# --- the table -------------------------------------------------------------------------------------------------------


def _pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "-"


def summarize(scripts: Sequence[Script]) -> dict[str, Any]:
    by_model: dict[str, list[Script]] = defaultdict(list)
    for s in scripts:
        by_model[s.model].append(s)
    rows = {}
    for model, group in sorted(by_model.items()):
        passing = [s for s in group if s.target_passed]
        rules = Counter(f["rule"] for s in passing for f in {f["rule"]: f for f in s.findings if f["kind"] in BLOCKING}.values())
        rules_all = Counter(f["rule"] for s in group for f in {f["rule"]: f for f in s.findings if f["kind"] in BLOCKING}.values())
        rows[model] = {
            "scripts": len(group),
            "parsed": sum(s.parsed for s in group),
            "accepted": sum(s.accepted for s in group),
            "passing": len(passing),
            "passing_accepted": sum(s.accepted for s in passing),
            "generalizing": sum(s.generalizes for s in group),
            "generalizing_accepted": sum(s.accepted for s in group if s.generalizes),
            "rules_passing": dict(rules.most_common()),
            "rules_all": dict(rules_all.most_common()),
        }
    return rows


def render(scripts: Sequence[Script]) -> str:
    rows = summarize(scripts)
    lines = [
        "# Workflow-mode subset check (Q2)",
        "",
        "Scripts from codemode-mode runs, linted against the WORKFLOW-MODE.md refusal list (halo_env/js_lint.py). "
        "A script is accepted when it parses and has no `contract` or `unlowered` finding. Q2's bar: at least 80% of "
        "passing scripts (target run passed) accepted.",
        "",
        "| model | scripts | accepted | passing | passing accepted | generalizing accepted |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model, r in rows.items():
        lines.append(f"| {model} | {r['scripts']} | {_pct(r['accepted'], r['scripts'])} | {r['passing']} | "
                     f"{_pct(r['passing_accepted'], r['passing'])} | {_pct(r['generalizing_accepted'], r['generalizing'])} |")  # fmt: skip
    lines += ["", "Why passing scripts are refused (scripts with each finding; a script can have several):", "",
              "| model | rule | kind | passing scripts | all scripts |", "|---|---|---|---:|---:|"]  # fmt: skip
    kinds = {f["rule"]: f["kind"] for s in scripts for f in s.findings}
    for model, r in rows.items():
        for rule, n in r["rules_all"].items():
            lines.append(f"| {model} | {rule} | {kinds.get(rule, '')} | {r['rules_passing'].get(rule, 0)} | {n} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", help="trajectory files or directories")
    ap.add_argument("--worlds", nargs="+", default=["halo_worlds", "halo_worlds.compose"])
    ap.add_argument("--out", default="results/lint")
    args = ap.parse_args(argv)
    scripts = lint_scripts(load_scripts(args.paths), args.worlds)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "js_lint.json").write_text(json.dumps({"summary": summarize(scripts), "scripts": [asdict(s) for s in scripts]}, indent=1) + "\n")
    (out / "js_lint.md").write_text(render(scripts))
    print(render(scripts))


if __name__ == "__main__":
    main()
