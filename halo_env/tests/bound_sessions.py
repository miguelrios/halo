"""Bound child sessions for the dry-run reader fixtures (the session binding, a documented contract change).

A child's session is read only when it carries the session id of the session record its run wrote beside it
(calib_v3.bind_session), at a ``<dir>/<bank>__<model>__seed<n>`` stem, and that record must sit inside the tree
(review 0034a: never outside it, never through a symlink). The dry-run fixtures used to write their children under
pytest's temporary directory; they now write them here, under a gitignored directory named per run (pid plus uuid,
so suites in sibling worktrees never share one). The fixture removes the directory at teardown by the exact path it
recorded at creation, never by a pattern."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

from test_evalspec import WORK

SCRATCH = WORK / ".test-sessions"  # gitignored
MODEL = "dry"


class Tree:
    """One run's directory under :data:`SCRATCH`; :meth:`remove` deletes exactly that path."""

    def __init__(self) -> None:
        self.path = SCRATCH / f"{os.getpid()}-{uuid.uuid4().hex}"
        self.path.mkdir(parents=True)

    def remove(self) -> None:
        shutil.rmtree(self.path)
        try:  # the parent only when empty: a sibling run may still hold its own directory
            SCRATCH.rmdir()
        except OSError:
            pass


def bound(src: str, root: Path, seed: int, weights: str, *, bank: str, name: str, sid: str | None = "new",
          serving: dict | None = None) -> str:
    """``src``'s two files at sampling seed ``seed`` served on ``weights`` (test_calib_v3._reseed's copy), written at
    ``root/name/ss<seed>/<bank>__dry__seed<seed>`` with ``meta.session_id`` and the session record beside it.
    ``sid``: "new" draws a fresh id; None leaves the key out of meta (an id-less child) while the record names one.
    ``serving``: the whole serving block to write (a legacy session keeps its own, so check_serving still reads it);
    by default ``{"weights": weights}``, as the dry fixtures need."""
    summary = json.loads(Path(f"{src}.json").read_text())
    lines = Path(f"{src}.trajectories.jsonl").read_text().splitlines()
    record_id = uuid.uuid4().hex if sid in ("new", None) else sid
    meta = {k: v for k, v in summary["meta"].items() if k != "session_id"}
    if serving is not None and serving.get("weights") != weights:
        raise ValueError(f"serving names {serving.get('weights')!r}, not {weights!r}")
    meta.update(sampling_seed=seed, serving=dict(serving) if serving is not None else {"weights": weights})
    if sid is not None:
        meta["session_id"] = record_id
    summary["meta"] = meta
    d = root / name / f"ss{seed}"
    d.mkdir(parents=True, exist_ok=True)
    stem = d / f"{bank}__{MODEL}__seed{seed}"
    Path(f"{stem}.json").write_text(json.dumps(summary))
    Path(f"{stem}.trajectories.jsonl").write_text("\n".join([json.dumps({"meta": meta}), *lines[1:]]) + "\n")
    (d / f"session__{MODEL}.json").write_text(json.dumps({"session_id": record_id}) + "\n")
    return str(stem)
