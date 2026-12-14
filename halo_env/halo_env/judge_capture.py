"""Each judge call's full typed answer, kept with its run (``InstanceRun.judge_calls``) so the trajectories carry the
judge's distributions for calibration work. Log only: the wrapper hands back the adapter's reply object unchanged, or
re-raises its exception, and nothing scored reads what it records.

One entry per ``run_judge`` call, appended when the call returns or raises:

    {"family_id", "seed",                      # the instance
     "label", "decision_id",                   # the workflow's node and the interpreter's decision id
     "questions": {qid: {"type", "options"?}}, # options: a choice or score question's criteria keys, in order
     "request": {...},                         # the request as asked, as JSON, without the bridge's ``cancelled`` Event
     "judged_sha256",                          # sha256_of({state, questions}): what the judge is shown, so the same
                                               #   question pairs across runs and judges (``request.run`` differs)
     "answers": {qid: answer},                 # the adapter's answers as returned: noul p, choice probabilities, ...
     "calibrated", "confidence_source",        # the adapter's integrity flags, when it gives them
     "model", "usage",                         # as the adapter returns them, else absent (never zero-filled); the
                                               #   bridge's usage is {input_tokens, output_tokens}, the judge server's
                                               #   prompt_tokens and completion_tokens summed over the call's questions
     "error",                                  # "<ExceptionName>: <message>" when the call raised, else absent
     "ms"}

The request is copied before the call and the object handed to the adapter is the caller's, unchanged, so recording
never changes what is sent (tests/test_judgerec.py compares the POSTed bytes). A request that can't be copied is
recorded as ``record_error`` and the call goes ahead. Off with ``HALO_CAPTURE_JUDGE=0`` (read per run), which leaves
``judge_calls`` empty.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from collections.abc import Callable, Mapping
from typing import Any


def enabled() -> bool:
    return os.environ.get("HALO_CAPTURE_JUDGE", "1") != "0"


CONTROL_KEYS = ("cancelled",)  # the bridge's cancellation Event: host plumbing, never sent to the judge


def _type_name(value: Any) -> str:
    return f"<{type(value).__name__}>"  # deterministic: no repr, so no memory address


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=_type_name)


def sha256_of(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def _request_fields(request: Mapping[str, Any]) -> dict[str, Any]:
    """The request as JSON (a copy) and the hash of what the judge is shown."""
    asked = {k: v for k, v in request.items() if k not in CONTROL_KEYS}
    return {"request": json.loads(json.dumps(asked, ensure_ascii=False, default=_type_name)),
            "judged_sha256": sha256_of({"state": request.get("state"), "questions": request.get("questions")})}


def _questions(request: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for qid, question in (request.get("questions") or {}).items():
        question = question if isinstance(question, Mapping) else {}
        entry: dict[str, Any] = {"type": question.get("type")}
        criteria = question.get("criteria")
        if question.get("type") in ("choice", "score") and isinstance(criteria, Mapping):
            entry["options"] = list(criteria)
        out[str(qid)] = entry
    return out


def recording(run_judge: Callable[[dict], dict], calls: list[dict[str, Any]], *, family_id: str,
              seed: int) -> Callable[[dict], dict]:
    """``run_judge`` that appends one entry per call to ``calls`` (list.append: safe across the bridge's threads)."""

    def judge(request: dict) -> dict:
        entry: dict[str, Any] = {"family_id": family_id, "seed": seed, "label": request.get("label"),
                                 "decision_id": request.get("decisionId"), "questions": _questions(request)}
        try:
            entry.update(_request_fields(request))
        except Exception as exc:  # noqa: BLE001 - recording must never stop the call
            entry["record_error"] = f"{type(exc).__name__}: {exc}"[:300]
        started = time.monotonic()
        try:
            reply = run_judge(request)
        except BaseException as exc:
            entry.update(error=f"{type(exc).__name__}: {exc}"[:300], ms=round((time.monotonic() - started) * 1000, 1))
            calls.append(entry)
            raise
        if isinstance(reply, Mapping):
            entry["answers"] = copy.deepcopy(reply.get("answers"))
            for key in ("calibrated", "confidence_source", "model", "usage"):
                if key in reply:
                    entry[key] = copy.deepcopy(reply[key])
        entry["ms"] = round((time.monotonic() - started) * 1000, 1)
        calls.append(entry)
        return reply

    return judge
