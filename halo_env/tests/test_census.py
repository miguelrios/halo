"""The python-mode construct census: what ``analyze`` finds in hand-written programs, and the report over a file."""

from __future__ import annotations

import json

from halo_env import census

PLUMBING = '''
import datetime

def run(inputs, call, judge):
    order = call("get_order", {"order_id": inputs["order_id"]})["order"]
    if order["status"] == "cancelled":
        return {"credit": 0}
    elif order["status"] == "placed":
        late = 0
    else:
        late = (datetime.date.fromisoformat(order["delivered_on"]) - datetime.date.fromisoformat(order["promised_by"])).days
    credits = call("list_credits", {"customer_id": order["customer_id"]})["credits"]
    total = 0
    for c in credits:
        if c["reason"] != "late":
            continue
        call("void_credit", {"credit_id": c["id"]})
        total += c["amount"]
    best = sorted(credits, key=lambda c: c["amount"])
    call("note", {"text": f"late {late}"})
    return {"credit": min(late * 100, 500), "voided": total}
'''

CARRIED = '''
def run(inputs, call, judge):
    remaining = inputs["budget"]
    for item in call("list_items", {})["items"]:
        if remaining >= item["cost"]:
            call("buy", {"id": item["id"]})
            remaining -= item["cost"]
    return {"left": remaining}
'''

REFUSED = '''
def run(inp, tool, ask):
    def escalate(reason):
        tool("escalate", {"reason": reason})
    seen = []
    for t in tool("list_tickets", {})["tickets"]:
        if t["id"] in seen:
            break
        seen.append(t["id"])
        verdict = ask("Is this damaged?", t["text"], ["yes", "no", "unclear"])
        if verdict == "unclear":
            escalate("unclear")
    while inp["retry"]:
        tool("ping", {})
    try:
        tool("get", {})
    except Exception:
        pass
    names = [tool("get_name", {"id": i}) for i in inp["ids"]]
    score = 2 if ask("Urgent?", inp["text"], [True, False]) else 0
    score += 1
    return {"n": len(names), "score": score}
'''


def test_plumbing_constructs_and_nothing_hard():
    found, tools, judges = census.analyze(PLUMBING)
    for key in ("early_return", "if", "elif", "else", "for", "for_over_list", "lambda", "date_arithmetic",
                "string_formatting", "call_in_loop", "sort_min_max", "accumulator", "loop_continue_with_effect"):  # fmt: skip
        assert found.get(key), key
    for key in ("while", "try", "helper_def", "judge_in_loop", "loop_carried_state", "loop_break_with_effect",
                "effect_in_helper", "date_outside_prelude"):  # fmt: skip
        assert not found.get(key), key
    assert (tools, judges) == (4, 0)


TAIL = '''
def run(inputs, call, judge):
    def helper(x):
        if x:
            return 1
        return 2
    order = call("get_order", {"order_id": inputs["order_id"]})["order"]
    if order["late"]:
        call("credit", {"order_id": order["id"]})
        return {"credited": True}
    else:
        return {"credited": False}
'''


def test_only_a_return_with_more_of_run_after_it_is_early():
    assert not census.analyze(TAIL)[0].get("early_return")  # the last if/else's two arms and a helper's returns
    assert census.analyze(PLUMBING)[0].get("early_return") == 1  # the guard


def test_state_carried_across_a_loops_effects_but_not_a_plain_accumulator():
    assert census.analyze(CARRIED)[0].get("loop_carried_state")
    assert not census.analyze(PLUMBING)[0].get("loop_carried_state")  # total += ... is read only after the loop


def test_what_lowering_refuses_with_renamed_call_and_judge():
    found, tools, judges = census.analyze(REFUSED)
    for key in ("effect_in_helper", "loop_break_with_effect", "loop_carried_state", "judge_in_loop", "call_in_loop",
                "effect_in_while", "effect_in_try", "effect_in_comprehension", "judge_in_condition",
                "judge_in_arithmetic", "judge_unclear_option", "helper_def"):  # fmt: skip
        assert found.get(key), key
    assert not found.get("early_return")
    assert (tools, judges) == (5, 2)  # escalate("unclear") is a helper call, not a tool call site


def _write(path, mode, records):
    with path.open("w") as fh:
        fh.write(json.dumps({"meta": {"mode": mode, "model": "org/m-8B"}}) + "\n")
        for rec in records:
            fh.write(json.dumps(rec) + "\n")


def _episode(i, program, target, unseen):
    runs = [{"role": "target", "passed": target}] + [{"role": "unseen", "passed": u} for u in unseen]
    return {"id": f"f/{i}", "family_id": "f", "split": "dev", "record": {"program": program, "runs": runs, "final_stage": "ran"}}


def test_report_over_python_trajectories_only(tmp_path):
    _write(tmp_path / "python__m.trajectories.jsonl", "python", [
        _episode(1, PLUMBING, True, [True, True]),
        _episode(2, CARRIED, True, [True, False]),
        _episode(3, REFUSED, False, [False]),
        _episode(4, "def run(:", False, []),
    ])  # fmt: skip
    _write(tmp_path / "emit__m.trajectories.jsonl", "emit", [_episode(9, PLUMBING, True, [True])])
    census.main([str(tmp_path), "--out", str(tmp_path / "out")])
    rows = json.loads((tmp_path / "out" / "python_constructs.json").read_text())
    assert [r["id"] for r in rows] == ["f/1", "f/2", "f/3", "f/4"]
    assert [(r["target_passed"], r["generalizes"]) for r in rows[:2]] == [(True, True), (True, False)]
    assert rows[3]["parse_error"]
    md = (tmp_path / "out" / "python_constructs.md").read_text()
    assert "4 programs, 3 parse, 2 pass, 1 generalize." in md
    assert "| state read and written across a loop's effects | 1 (50%) | 1 (50%) | 0 (0%) | 2 (67%) |" in md
    assert "## Representative programs" in md and "```python" in md


def test_v0_acceptance_allows_inlined_helpers_and_refuses_effect_loops():
    def program(source: str) -> census.Program:
        p = census.Program(source="f", model="m", id="i", family_id="x", split="dev", program=source, target_passed=True,
                           generalizes=True, stage="ran")  # fmt: skip
        return census.census([p])[0]

    helper = "def run(inputs, call, judge):\n    def get(i):\n        return call('get', {'id': i})\n    return get(inputs['id'])\n"
    looped = "def run(inputs, call, judge):\n    while True:\n        call('get', {})\n        break\n"
    assert program(helper).found.get("effect_in_helper") and census.v0_accepted(program(helper))
    assert program(looped).found.get("effect_in_while") and not census.v0_accepted(program(looped))
    assert not census.v0_accepted(program("def run(:\n"))
