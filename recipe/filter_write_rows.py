"""VALID-JEV hedge (lead 2026-12-10): repair rows for the compiler's promise rules on a per-item write after a filter.
The refused shapes the model wrote on sift tasks:

- ``promise-all-form``: ``await Promise.all(kept.map((x) => tools.flag_x({...})))``, a non-async arrow returning an
  unawaited tool call (the compiler also reports the call as not awaited);
- ``promise-method``: ``models.classify(...).then(...)``.

The accepted forms the rows repair to: ``for (const x of kept) { await tools.flag_x({...}); }`` (most rows) and
``await Promise.all(kept.map(async (x) => { await tools.flag_x({...}); return x.id; }))`` (a few). The arrow returns a
value: with a void body the pinned compiler accepts the script but the workflow interpreter fails the map node
("missing_map_result") whenever an item is kept, so a void-bodied async map is never a training target.

No verified source script of ours does a per-item write after a filter (the composer's and the runtime-options
scripts write once), so the tasks are this generator's own (code, no model text), on the runtime-options apps
(warehouse, events, clinic, travel, school, hr) with new tool names, none a tool of the 24 frozen probe tasks: list
the items, ask one static literal bool question per item (the item's text passed as state), act on every item whose
yes-probability is >= 0.5, return the ids acted on and their count.

A fixed script is kept only when it compiles under the pinned bridge compiler, runs on the bridge interpreter
against the mock backend with an oracle judge and passes the task check (exactly one write per matching item, none
other, the right output), and runs and passes the same check in the code-mode executor (Pi's QuickJS sandbox,
halo_env.codemode_mode.run_script). Its broken twin is kept only when the real compiler refuses it with the named
rule. Rows are B only: [system, user, broken, the refusal in the host repair format, the fixed script].

    python3 recipe/filter_write_rows.py --per-template 4 --seed0 6000 --n 20 --out-b B.jsonl --record R.json
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
from pathlib import Path
from types import SimpleNamespace

from halo_env import js_format, js_surface, prompt as he_prompt
from halo_env.prompt import TaskSpec, ToolSpec

SOURCE = "promise-repair"
BREAKS = ("promise-all-form", "promise-method")
FIXES = ("for-of", "async-map")
RULES = {"promise-all-form": re.compile(r"Promise\.all|not awaited", re.I), "promise-method": re.compile(r"\.then|promise method|Promise method", re.I)}

# app, item noun, list tool, act tool, question id, instructions, true criterion, false criterion, request,
# texts that fit (yes), texts that do not (no). Each text names one item.
TEMPLATES = [
    ("warehouse", "return", "list_returns", "quarantine_return", "damaged",
     "Does this return note say the goods arrived damaged?",
     "The note says the goods are broken, cracked, crushed or otherwise damaged.",
     "The note gives another reason, or does not say the goods are damaged.",
     "Each day's customer returns are screened. List the returns and quarantine every return whose note says the "
     "goods arrived damaged. Leave the others alone. Return the ids you quarantined and how many.",
     ["The lamp base was cracked when I opened the box.", "Two of the glasses came smashed.",
      "The chair leg snapped off in transit.", "Screen is shattered straight out of the package.",
      "The kettle arrived with a big dent and leaks."],
     ["Wrong size, I ordered a medium.", "Changed my mind about the colour.", "Ordered two by mistake.",
      "It arrived later than I needed it.", "Found it cheaper elsewhere."]),
    ("events", "comment", "list_comments", "log_venue_issue", "venue_problem",
     "Does this attendee comment report a problem with the venue itself?",
     "The comment reports a fault in the venue: heating, seating, sound system, lifts, toilets or the like.",
     "The comment is about the talks, the speakers or something else, or praises the venue.",
     "After each session the organisers read attendee comments. List the comments and log a venue issue for every "
     "comment that reports a problem with the venue itself. Return the ids you logged and how many.",
     ["The air conditioning in hall B was broken all afternoon.", "Half the seats in the back row were wobbly.",
      "The microphones kept cutting out in room 3.", "The lift to the second floor was out of order.",
      "There was no hot water in the washrooms."],
     ["The keynote was inspiring.", "I wish the workshop had more exercises.", "Great networking at lunch.",
      "The second speaker ran over time.", "Please share the slides afterwards."]),
    ("clinic", "note", "list_notes", "alert_pharmacist", "side_effect",
     "Does this patient note mention a possible side effect of a medicine?",
     "The note describes a symptom the patient links to, or that started after, a medicine.",
     "The note is about something else: appointments, billing, or symptoms with no medicine involved.",
     "Patient notes left at the front desk are reviewed every evening. List the notes and alert the pharmacist about "
     "every note that mentions a possible side effect of a medicine. Return the ids you alerted on and how many.",
     ["Since starting the new tablets I get dizzy every morning.", "The antibiotic gave me a rash on my arms.",
      "My stomach has been upset since the dose was raised.", "I feel very drowsy after the evening pill.",
      "My ankles swell since I began the blood pressure medicine."],
     ["Can I move my appointment to Friday?", "I was charged twice for the last visit.",
      "Please send my records to my new address.", "My knee still hurts after the fall.",
      "Is the clinic open on the public holiday?"]),
    ("travel", "message", "list_messages", "open_baggage_case", "lost_bag",
     "Does this traveller message report a missing or delayed bag?",
     "The message says a bag or suitcase did not arrive, was lost, or is late.",
     "The message is about anything else: seats, refunds, meals, or a bag that did arrive.",
     "Messages from travellers come in after each flight. List the messages and open a baggage case for every "
     "message that reports a missing or delayed bag. Return the ids you opened cases for and how many.",
     ["My suitcase never showed up on the carousel.", "Our bags are still in Madrid, we landed hours ago.",
      "One of my two cases did not arrive.", "The airline lost my backpack on the connection.",
      "Still waiting for my luggage three days after landing."],
     ["Can I change my seat to an aisle?", "When will my refund arrive?", "The meal on board was cold.",
      "Thanks, my bag arrived fine.", "Can I add a child to my booking?"]),
    ("school", "absence", "list_absences", "notify_nurse", "illness",
     "Does this absence note give illness as the reason?",
     "The note says the child is ill, sick, feverish or otherwise unwell.",
     "The note gives another reason: a trip, an appointment that is not for illness, a family event.",
     "Absence notes are checked each morning. List the absence notes and notify the school nurse of every note that "
     "gives illness as the reason. Return the ids you notified on and how many.",
     ["Sam has a high temperature and is staying home.", "Mia was sick in the night.",
      "He has a bad cough and a fever.", "She has a stomach bug today.", "Leo is unwell with a heavy cold."],
     ["We are away at a family wedding.", "She has a dentist check-up this morning.",
      "He is at a regional chess tournament.", "Our car broke down on the way.", "We are moving house today."]),
    ("hr", "timesheet", "list_timesheets", "route_overtime", "overtime",
     "Does this timesheet note claim overtime?",
     "The note claims hours beyond the normal shift, extra hours or weekend work to be paid as overtime.",
     "The note claims normal hours, leave, or does not claim extra hours.",
     "Timesheets are reviewed every Friday. List the timesheets and route every one whose note claims overtime to "
     "the payroll manager. Return the ids you routed and how many.",
     ["Stayed four extra hours Tuesday to finish the audit.", "Worked Saturday to cover the stock count.",
      "Two late shifts past ten, extra hours claimed.", "Came in on Sunday for the system migration.",
      "Worked twelve hours Thursday, please pay the extra."],
     ["Normal week, forty hours.", "Took Monday as annual leave.", "Half day Friday for a medical appointment.",
      "Regular shifts, nothing to add.", "Training course all Wednesday, normal hours."]),
]


def _s(d: str = "") -> dict:
    return {"type": "string", **({"description": d} if d else {})}


def _obj(props: dict, req: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, **({"required": req} if req else {})}


def task_of(t: tuple, seed: int) -> dict:
    """One instance: 4 to 6 items, 0 to 3 of them fitting, shuffled; the truth is the fitting ids in list order."""
    app, item, list_t, act_t, qid, instr, yes_c, no_c, request, yes_texts, no_texts = t
    rng = random.Random(f"fw/{app}/{seed}")
    k = rng.choice([0, 1, 1, 2, 2, 3])
    n = rng.randint(max(4, k + 1), min(6, k + len(no_texts)))
    texts = [(x, True) for x in rng.sample(yes_texts, k)] + [(x, False) for x in rng.sample(no_texts, n - k)]
    rng.shuffle(texts)
    items = [{"id": f"{item[:3].upper()}-{seed % 1000 * 10 + i}", "text": x} for i, (x, _) in enumerate(texts)]
    truth = [it["id"] for it, (_, yes) in zip(items, texts) if yes]
    tools = (
        ToolSpec(name=list_t, description=f"List today's {item}s.", parameters=_obj({}),
                 returns=_obj({f"{item}s": {"type": "array", "items": _obj({"id": _s(), "text": _s()}, ["id", "text"])}},
                              [f"{item}s"]), effect="read"),
        ToolSpec(name=act_t, description=f"Act on one {item}.", parameters=_obj({f"{item}_id": _s()}, [f"{item}_id"]),
                 returns=_obj({"ok": {"type": "boolean"}}), effect="write"),
    )
    out_schema = _obj({"ids": {"type": "array", "items": _s()}, "count": {"type": "integer"}}, ["ids", "count"])
    return {"t": t, "seed": seed, "app": app, "item": item, "items": items, "truth": truth, "tools": tools,
            "out_schema": out_schema, "request": request, "inputs": {}, "family_id": f"fwrite.{app}.{seed}"}


def spec_of(task: dict) -> TaskSpec:
    return TaskSpec(family_id=task["family_id"], request=task["request"], inputs=task["inputs"],
                    input_schema=_obj({}), output_schema=task["out_schema"], tools=task["tools"], host_tools=())


def _classify(task: dict, form: str) -> str:
    app, item, list_t, act_t, qid, instr, yes_c, no_c = task["t"][:8]
    call = f"""models.classify(JUDGE, {{
    state: {{ {item}: x.text }},
    questions: {{
      {qid}: {{
        type: "bool",
        instructions: {json.dumps(instr)},
        criteria: {{ true: {json.dumps(yes_c)}, false: {json.dumps(no_c)} }},
      }},
    }},
  }})"""
    if form == "then":
        return f"  const p = await {call}.then((read) => read.answers.{qid}.probability);\n  scored.push({{ id: x.id, p }});\n"
    return f"  const read = await {call};\n  scored.push({{ id: x.id, p: read.answers.{qid}.probability }});\n"


def _write(task: dict, form: str) -> str:
    item, act_t = task["item"], task["t"][3]
    if form == "for-of":
        return f"for (const x of kept) {{\n  await tools.{act_t}({{ {item}_id: x.id }});\n}}\n"
    if form == "async-map":
        # The arrow returns a value: a void async body compiles but fails at run time in the workflow interpreter
        # (map node "missing_map_result") whenever kept is not empty.
        return f"await Promise.all(kept.map(async (x) => {{\n  await tools.{act_t}({{ {item}_id: x.id }});\n  return x.id;\n}}));\n"
    if form == "promise-all-form":
        return f"await Promise.all(kept.map((x) => tools.{act_t}({{ {item}_id: x.id }})));\n"
    raise ValueError(form)


def script(task: dict, write: str, classify: str = "await") -> str:
    item, list_t = task["item"], task["t"][2]
    return (f"const {{ {item}s }} = await tools.{list_t}({{}});\nconst scored = [];\nfor (const x of {item}s) {{\n"
            + _classify(task, classify) + "}\nconst kept = scored.filter((s) => s.p >= 0.5);\n" + _write(task, write)
            + "return { ids: kept.map((x) => x.id), count: kept.length };\n")


def fixed_script(task: dict, fix: str) -> str:
    return script(task, fix)


def broken_script(task: dict, brk: str, fix: str) -> str:
    return script(task, "promise-all-form") if brk == "promise-all-form" else script(task, fix, classify="then")


class World:
    def __init__(self, task: dict) -> None:
        self.task, self.calls = task, []

    def call(self, tool: str, args: dict) -> dict:
        t = self.task
        self.calls.append({"tool": tool, "args": dict(args)})
        if tool == t["t"][2]:
            return {f"{t['item']}s": [dict(x) for x in t["items"]]}
        if tool == t["t"][3]:
            if args.get(f"{t['item']}_id") not in {x["id"] for x in t["items"]}:
                raise KeyError(f"no {t['item']} {args}")
            return {"ok": True}
        raise KeyError(f"no tool {tool}")

    def check(self, output) -> tuple[bool, list[str]]:
        t = self.task
        fails = []
        if output != {"ids": t["truth"], "count": len(t["truth"])}:
            fails.append(f"output {output}")
        writes = sorted(c["args"].get(f"{t['item']}_id") for c in self.calls if c["tool"] == t["t"][3])
        if writes != sorted(t["truth"]) or any(set(c["args"]) != {f"{t['item']}_id"} for c in self.calls if c["tool"] == t["t"][3]):
            fails.append(f"writes {writes}")
        if [c["tool"] for c in self.calls].count(t["t"][2]) != 1:
            fails.append("list not called once")
        return not fails, fails


def oracle_judge(task: dict):
    yes = {x["text"] for x in task["items"] if x["id"] in task["truth"]}

    def run_judge(request: dict) -> dict:
        fit = (request.get("state") or {}).get(task["item"]) in yes
        return {"answers": {q: {"type": "noul", "noul": 0.93 if fit else 0.06} for q in (request.get("questions") or {})},
                "model": "oracle", "calibrated": True}

    def run_node(request: dict):
        raise RuntimeError("no model node in this task")

    return run_node, run_judge


def verify_fixed(core, task: dict, fixed: str) -> tuple[bool, str]:
    """The fixed script compiles, runs on the bridge interpreter and passes, and runs in the code-mode executor and
    passes."""
    from halo_env import backends, codemode_mode

    stub = SimpleNamespace(id=task["family_id"], app=task["app"], split="train", tools=list(task["tools"]), questions={})
    att = js_format.compile_reply(fixed, {"runner": core.runner, "family": stub})
    if att["stage"] != "ran":
        return False, f"not compiled: {att.get('errors')}"
    names = [x.name for x in task["tools"]]
    world = World(task)
    run_node, run_judge = oracle_judge(task)
    res = core.runner.run(att["workflow"], dict(task["inputs"]), run_node=run_node, run_judge=run_judge,
                          run_effect=backends.make_run_effect(world, names), limits=core.run_limits)
    status, output = backends._output_of(res)
    ok, why = world.check(output) if status == "complete" else (False, [f"status {status}: {str(res.get('error'))[:200]}"])
    if not ok:
        return False, f"workflow run: {why}"
    world = World(task)
    res = codemode_mode.run_script(fixed, dict(task["inputs"]), world, names, run_judge)
    ok, why = world.check(res.get("output")) if res["status"] == "complete" else (False, [res["status"], str(res.get("error"))[:200]])
    if not ok:
        return False, f"code mode: {why}"
    return True, ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-template", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=6000)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out-b", required=True, type=Path)
    ap.add_argument("--record", required=True, type=Path)
    a = ap.parse_args(argv)
    from halo_env import harvest_verify as hv

    core = hv.make_core()
    core.require_compiler()
    tasks = [task_of(t, a.seed0 + j) for j in range(a.per_template) for t in TEMPLATES]  # apps in turn
    rows, rec, fails, codes = [], collections.Counter(), [], collections.Counter()
    for task in tasks:
        if len(rows) >= a.n:
            break
        i = len(rows)
        brk = "promise-method" if i % 5 == 4 else "promise-all-form"
        fix = "async-map" if i % 5 == 2 else "for-of"
        fixed = fixed_script(task, fix)
        ok, why = verify_fixed(core, task, fixed)
        if not ok:
            rec["fix_not_verified"] += 1
            fails.append({"id": task["family_id"], "why": why})
            continue
        bad = broken_script(task, brk, fix)
        stub = SimpleNamespace(id=task["family_id"], app=task["app"], split="train", tools=list(task["tools"]), questions={})
        att = js_format.compile_reply(bad, {"runner": core.runner, "family": stub})
        errors = list(att.get("errors") or [])
        if att["stage"] == "ran" or not errors or not any(RULES[brk].search(e) for e in errors):
            rec["break_not_refused_by_rule"] += 1
            fails.append({"id": task["family_id"], "brk": brk, "stage": att["stage"], "errors": errors[:3]})
            continue
        for e in errors:
            codes[re.sub(r"^line \d+(:\d+)?: ", "", e)[:120]] += 1
        msg = he_prompt.render_repair_feedback(errors, footer=js_surface.REPAIR_FOOTER, header=js_surface.REPAIR_HEADER)
        msgs = [{"role": "system", "content": js_surface.JS_SYSTEM_PROMPT},
                {"role": "user", "content": js_surface.render_js_user_prompt(spec_of(task))}]
        rows.append({"id": f"promise/{brk}/{fix}/{task['family_id']}", "source": SOURCE, "messages": [
            *msgs, {"role": "assistant", "content": bad}, {"role": "user", "content": msg},
            {"role": "assistant", "content": fixed}], "tools": "null"})
        rec[f"{brk}+{fix}"] += 1
        rec["acted_on_" + str(len(task["truth"]))] += 1
    a.out_b.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    out = {"rows": len(rows), "counts": dict(rec), "fails": fails, "diagnostics": dict(codes),
           "apps": [t[0] for t in TEMPLATES], "seeds": [a.seed0, a.seed0 + a.per_template - 1]}
    a.record.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
