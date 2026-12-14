"""A stand-in for codemode_host/runner.mjs, for tests without Node. Speaks the same JSON lines.

The script's last line is a JSON object: ``{"calls": [[kind, name, args], ...], "done": {...}}``. Each call is sent
and its answer collected; then ``done`` is sent with ``value`` set to the answers (``{"ok", "value" | "message"}``) when
``done`` has no ``value`` and is ok. ``{"exit": true}`` exits without an answer; ``{"hang": true}`` never answers;
``{"check": {...}}`` is the reply to a check request.
"""

import json
import sys
import time


def main() -> None:
    msg = json.loads(sys.stdin.readline())
    job = msg.get("run") or msg.get("check")
    plan = json.loads(job["source"].rstrip("\n").splitlines()[-1])
    if "check" in msg:
        print(json.dumps({"checked": plan.get("check", {"ok": True})}), flush=True)
        return
    if plan.get("exit"):
        return
    if plan.get("hang"):
        time.sleep(60)
        return
    answers = []
    for seq, (kind, name, args) in enumerate(plan.get("calls", []), 1):
        print(json.dumps({"call": {"seq": seq, "kind": kind, "name": name, "args": args}}), flush=True)
        answer = json.loads(sys.stdin.readline())["answer"]
        assert answer["seq"] == seq
        answers.append({k: v for k, v in answer.items() if k != "seq"})
    done = dict(plan.get("done") or {"ok": True})
    if done.get("ok") and "value" not in done:
        done["value"] = answers
    done.setdefault("calls", len(answers))
    print(json.dumps({"done": done}), flush=True)


if __name__ == "__main__":
    main()
