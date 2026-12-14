"""The re-verify's input files, rebuilt from rung 4's harvest files and the committed gate input (stdlib only: the launch
host needs no node, no acorn and no halo_env).

``gate-input.json`` (written by ``recipe/gate_reverify.py prepare``) holds, for each base target the edit accepts, its
draw ``<prompt id>#<subseed>`` and gated reply with the sha256 of the reply before and after. :func:`apply` replaces, in
the harvest file of that subseed, the first assistant message's text of that draw's trajectory by the gated reply, after
checking that the text it replaces is the base reply (its sha256 is ``reply_sha256_before``). Every other line keeps its
bytes; a changed line is re-serialized as the harvest wrote it (``json.dumps(..., ensure_ascii=False)``). Every gated
draw must be replaced exactly once.
"""

from __future__ import annotations

import hashlib
import json

SUBSEEDS = (0, 1, 2, 3)
HARVEST_FILE = "bmin-harvest-ss{k}.trajectories.jsonl"


class InputMismatch(ValueError):
    """The harvest files and the gate input do not belong together."""


def sha256(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def draw_of(trajectory: dict, subseed: int) -> str:
    return f"{trajectory.get('family_id')}/{(trajectory.get('record') or {}).get('prompt_seed')}#{int(subseed)}"


def apply(harvest: dict[int, str], gated: dict[str, dict]) -> dict[int, str]:
    """{subseed: harvest text with the gated draws' first replies replaced}."""
    done: dict[str, int] = {}
    out = {}
    for k in SUBSEEDS:
        lines = harvest[k].split("\n")
        for n, line in enumerate(lines):
            if not line.strip():
                continue
            d = json.loads(line)
            if "record" not in d:
                continue
            draw = draw_of(d, k)
            g = gated.get(draw)
            if g is None:
                continue
            first = next((m for m in d.get("messages") or [] if m.get("role") == "assistant"), None)
            if first is None or not isinstance(first.get("content"), str):
                raise InputMismatch(f"{draw}: the harvest trajectory has no first reply")
            if sha256(first["content"]) != g["reply_sha256_before"]:
                raise InputMismatch(f"{draw}: the harvest's first reply is not the base target's reply")
            if sha256(g["reply"]) != g["reply_sha256_after"]:
                raise InputMismatch(f"{draw}: the gated reply is not its reply_sha256_after")
            first["content"] = g["reply"]
            lines[n] = json.dumps(d, ensure_ascii=False)
            done[draw] = done.get(draw, 0) + 1
        out[k] = "\n".join(lines)
    bad = sorted(d for d in gated if done.get(d) != 1)
    if bad:
        raise InputMismatch(f"{len(bad)} gated draws are not replaced exactly once, e.g. {bad[0]}")
    return out
