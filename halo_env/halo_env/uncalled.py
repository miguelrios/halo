"""The uncalled-function check (FS-1, lead R16 READ, 12-02; FS-2 wiring): a workflow-mode script that declares a
top-level function, never calls it, and does nothing else at its top level.

A script is flagged when all hold (:func:`flag`):

1. it parses (acorn, with the bridge compiler's options);
2. a top-level named function declaration is never called: ``codemode_host/wraprate.mjs``'s class ``named_uncalled``
   (the uncalled function holds a tool or model call) or its detail ``uncalled_without_effect: <names>`` (it holds none);
3. the rest of the top-level code has no effect: no ``await``, no ``tools.*`` / ``models.*`` call, no top-level
   ``return <value>`` (``codemode_host/uncalled.mjs``).

Such a script compiles to a workflow that calls nothing and returns nothing. ``CompileCore(diag_uncalled=True)``
(``eval.py --diag_uncalled``) turns it into an invalid attempt with one compile diagnostic (:func:`diagnostic`), so the
existing repair turn answers it. ``results/fs1`` measures the same check on recorded replies.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from typing import Any

from halo_env import codemode_mode

CHECKER = codemode_mode.HOST_DIR / "uncalled.mjs"
ANSWER_KEYS = ("class", "detail", "parsed", "effects", "declared")
HOST_RUNS = "The host runs the script's top-level statements."  # the diagnostic's last sentence (lead, R17 READ)


def inspect(sources: Sequence[str], *, command: Sequence[str] | None = None, timeout_s: float = 600.0) -> list[dict[str, Any]]:
    """``{class, detail, parsed, effects, declared}`` for each source, in order, from one checker process."""
    if not sources:
        return []
    unique = list(dict.fromkeys(sources))
    cmd = list(command) if command else [codemode_mode.resolve_node(), str(CHECKER)]
    payload = "".join(json.dumps({"id": i, "source": s}) + "\n" for i, s in enumerate(unique))
    done = subprocess.run(cmd, input=payload, capture_output=True, text=True, timeout=timeout_s, cwd=str(codemode_mode.HOST_DIR), check=False)
    if done.returncode:
        raise RuntimeError(f"uncalled checker failed: {done.stderr[-600:]}")
    answers = {r["id"]: r for r in (json.loads(line) for line in done.stdout.split("\n") if line.strip())}  # "\n" only
    if sorted(answers) != list(range(len(unique))):
        raise RuntimeError(f"the uncalled checker answered {len(answers)} of {len(unique)} scripts")
    by_source = {s: {k: answers[i].get(k) for k in ANSWER_KEYS} for i, s in enumerate(unique)}
    return [by_source[s] for s in sources]


def uncalled_names(cls: Mapping[str, Any]) -> list[str]:
    """The never-called top-level named functions wraprate reports: the class's wrappers plus the idle ones."""
    detail = cls.get("detail") or ""
    head, _, idle = detail.partition("uncalled_without_effect: ")
    names = [n.strip() for n in idle.split(",") if n.strip()]
    if cls["class"] == "named_uncalled":
        names = [n.strip() for n in head.rstrip("; ").split(",") if n.strip()] + names
    return names


def flag(cls: Mapping[str, Any], top: Mapping[str, Any] | None) -> bool:
    """``cls``: wraprate's ``{class, detail}``; ``top``: ``{parsed, effects}`` (None: no script)."""
    return bool(top and top["parsed"] and uncalled_names(cls) and not top["effects"])


def diagnostic(answer: Mapping[str, Any]) -> str:
    """The compile diagnostic for a flagged script, facts only and no rewrite, at the first uncalled declaration."""
    names = uncalled_names(answer)
    where = (answer.get("declared") or {}).get(names[0]) or {}
    at = f"line {where['line']}:{where['column']}: " if where else ""
    if len(names) == 1:
        return f"{at}The script declares top-level function `{names[0]}` but never calls it, so it makes no calls and returns nothing. {HOST_RUNS}"
    listed = ", ".join(f"`{n}`" for n in names[:-1]) + f" and `{names[-1]}`"
    return f"{at}The script declares top-level functions {listed} but never calls them, so it makes no calls and returns nothing. {HOST_RUNS}"


def check(source: str, **kw: Any) -> dict[str, Any] | None:
    """``source``'s checker answer when it is flagged, else None."""
    [answer] = inspect([source], **kw)
    return answer if flag(answer, answer) else None
