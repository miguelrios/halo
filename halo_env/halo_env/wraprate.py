"""WRAPRATE: how often a workflow-mode eval's scripts wrap their work in a function the compiler can't use (report only).

Per episode of a js-format eval's ``<tag>.trajectories.jsonl``, two scripts are classified:

- ``first``: the first reply, the first assistant message decoded as the js format decodes it
  (:func:`halo_env.js_surface.extract_script`: the first fenced block, else the whole reply, a leading ``<think>``
  block dropped);
- ``final``: the script of the episode's last checked attempt (``record.attempts[-1].script``), the one graded.

Each gets one class from ``codemode_host/wraprate.mjs`` (an acorn parse with the bridge compiler's own options; the
definitions are in that file's header): ``none``, ``named_uncalled``, ``anonymous_unparsable``,
``async_closure_rejected`` or ``other``. An episode with no script (an empty or cut-off reply, a crashed episode, no
attempt) is ``other`` with detail ``no_script``, so the classes of each script sum to the episodes.

    python -m halo_env.wraprate <tag>.trajectories.jsonl [--json out.json]

prints counts per family and totals. It decides nothing: no threshold reads it.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from halo_env import codemode_mode, js_surface

CLASSIFIER = codemode_mode.HOST_DIR / "wraprate.mjs"
CLASSES = ("none", "named_uncalled", "anonymous_unparsable", "async_closure_rejected", "other")
SCRIPTS = ("first", "final")
NO_SCRIPT = "no_script"


class Refused(SystemExit):
    def __init__(self, why: str) -> None:
        super().__init__(f"REFUSED: {why}")


def classify(sources: Sequence[str], *, command: Sequence[str] | None = None, timeout_s: float = 600.0) -> list[dict]:
    """``{class, detail}`` for each source, in order, from one classifier process."""
    if not sources:
        return []
    unique = list(dict.fromkeys(sources))
    cmd = list(command) if command else [codemode_mode.resolve_node(), str(CLASSIFIER)]
    payload = "".join(json.dumps({"id": i, "source": s}) + "\n" for i, s in enumerate(unique))
    done = subprocess.run(cmd, input=payload, capture_output=True, text=True, timeout=timeout_s, cwd=str(codemode_mode.HOST_DIR), check=False)
    if done.returncode:
        raise RuntimeError(f"wraprate classifier failed: {done.stderr[-600:]}")
    answers = {r["id"]: r for r in (json.loads(line) for line in done.stdout.split("\n") if line.strip())}  # "\n" only
    if sorted(answers) != list(range(len(unique))):
        raise RuntimeError(f"the classifier answered {len(answers)} of {len(unique)} scripts")
    by_source = {s: {"class": answers[i]["class"], "detail": answers[i].get("detail") or ""} for i, s in enumerate(unique)}
    return [by_source[s] for s in sources]


def load(path: str | Path) -> tuple[dict, list[dict]]:
    lines = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]
    if not lines or "meta" not in lines[0]:
        raise Refused(f"{path} does not start with a meta line")
    meta = lines[0]["meta"]
    if meta.get("format") != "js":
        raise Refused(f"{path} is format {meta.get('format')!r}; the classes are about js-format (workflow mode) scripts")
    return meta, lines[1:]


def scripts_of(trajectory: Mapping[str, Any]) -> dict[str, str | None]:
    first = next((m.get("content") or "" for m in trajectory.get("messages") or [] if m.get("role") == "assistant"), None)
    attempts = (trajectory.get("record") or {}).get("attempts") or []
    return {"first": js_surface.extract_script(first)[0] if first is not None else None,
            "final": attempts[-1].get("script") if attempts else None}  # fmt: skip


def episodes(trajectories: Sequence[Mapping[str, Any]], **kw: Any) -> list[dict]:
    """One ``{id, family_id, first: {class, detail}, final: {class, detail}}`` per trajectory."""
    rows = [{"id": t.get("id"), "family_id": t.get("family_id"), **scripts_of(t)} for t in trajectories]
    sources = [r[k] for r in rows for k in SCRIPTS if r[k] is not None]
    answers = iter(classify(sources, **kw))
    out = []
    for r in rows:
        out.append({"id": r["id"], "family_id": r["family_id"],
                    **{k: next(answers) if r[k] is not None else {"class": "other", "detail": NO_SCRIPT} for k in SCRIPTS}})  # fmt: skip
    return out


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    totals = {k: Counter(r[k]["class"] for r in rows) for k in SCRIPTS}
    families: dict[str, dict[str, Counter]] = defaultdict(lambda: {k: Counter() for k in SCRIPTS})
    for r in rows:
        for k in SCRIPTS:
            families[r["family_id"]][k][r[k]["class"]] += 1
    other = {k: Counter(r[k]["detail"].split(":")[0].split(" at ")[0] for r in rows if r[k]["class"] == "other") for k in SCRIPTS}
    idle = {k: sum("uncalled_without_effect" in r[k]["detail"] for r in rows) for k in SCRIPTS}
    return {"episodes": len(rows),
            "totals": {k: {c: totals[k][c] for c in CLASSES} for k in SCRIPTS},
            "other_detail": {k: dict(sorted(other[k].items())) for k in SCRIPTS},
            "uncalled_without_effect": idle,
            "families": {f: {k: {c: v[k][c] for c in CLASSES} for k in SCRIPTS} for f, v in sorted(families.items())}}  # fmt: skip


def line(summary: Mapping[str, Any], script: str = "first") -> str:
    """The one report line: each wrap class's count and rate over the episodes."""
    n, t = summary["episodes"], summary["totals"][script]
    parts = ", ".join(f"{c} {t[c]}/{n} ({100 * t[c] / n:.1f}%)" for c in CLASSES[1:]) if n else "no episodes"
    return f"wrap ({script} reply): {parts} (report only)"


def render(summary: Mapping[str, Any]) -> str:
    head = f"{'family':60s} " + " ".join(f"{s}:{c[:10]:>10s}" for s in SCRIPTS for c in CLASSES[1:])
    out = [head]
    for fam, v in summary["families"].items():
        out.append(f"{fam[:60]:60s} " + " ".join(f"{v[s][c]:>{len(s) + 11}d}" for s in SCRIPTS for c in CLASSES[1:]))
    out.append(f"{'TOTAL (' + str(summary['episodes']) + ' episodes)':60s} "
               + " ".join(f"{summary['totals'][s][c]:>{len(s) + 11}d}" for s in SCRIPTS for c in CLASSES[1:]))  # fmt: skip
    out += [line(summary, s) for s in SCRIPTS]
    out += [f"other ({s}): {json.dumps(summary['other_detail'][s])}; uncalled functions with no effect, not counted: "
            f"{summary['uncalled_without_effect'][s]}" for s in SCRIPTS]  # fmt: skip
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m halo_env.wraprate", description=__doc__.split("\n\n")[0])
    ap.add_argument("trajectories", help="a js-format eval's <tag>.trajectories.jsonl")
    ap.add_argument("--json", default=None, help="also write the summary and every episode's classes here")
    args = ap.parse_args(argv)
    try:
        meta, trajectories = load(args.trajectories)
    except Refused as exc:
        print(exc.code)
        return 2
    rows = episodes(trajectories)
    summary = summarize(rows)
    print(render(summary))
    if args.json:
        Path(args.json).write_text(json.dumps({"source": str(args.trajectories), "model": meta.get("model"), **summary, "episodes_detail": rows},
                                              indent=1, sort_keys=True) + "\n")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
