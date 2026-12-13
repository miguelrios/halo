"""VALID-1 v3.1 training rows for the runtime-options shape (lead 2026-12-09): the options of a decision come from a
tool at run time, so no choice question can list them. The valid form loops over the candidates and asks one static
literal bool question per candidate (the candidate and the item passed as state). It collects {id, p} and picks
after the loop: the best at p >= 0.5, otherwise a hand-over (needs_review).

Clean sources only. This generator is ours (code, no model text). Its apps and tools are new: warehouse, events,
clinic, travel, school, hr. None is an app of the 24 frozen dynamic-shape probe tasks (dynamic_probe.py, taskset
dfd5bf82), and no task id, tool name or request text is shared with them. The probe is same-generator-free but
same-shape: the prereg marks it so. recipe/tests/test_runtime_options.py checks the disjointness against the probe.

A rows: the rendered js-v3 prompt (JS_SYSTEM_PROMPT and render_js_user_prompt of the task), then the loop script.
A row is kept only when the script passes both checks:
- it compiles under the pinned bridge compiler;
- it RUNS on the bridge interpreter against this generator's mock tool backend with an oracle judge (yes for the
  fitting candidate, no for the rest) and passes the task's check: the output, the one write and no other.

B rows: the natural wrong attempt, a choice question whose criteria are built from the runtime list. The real
compiler refuses it, and the row holds the repair message as the host renders it, then the verified loop script.

    python3 recipe/runtime_options.py --per-template 8 --seed0 5000 --out-a A.jsonl --out-b B.jsonl --record R.json
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path
from types import SimpleNamespace

from halo_env import js_format, js_surface, prompt as he_prompt
from halo_env.prompt import TaskSpec, ToolSpec

SOURCE_A, SOURCE_B = "runtime-options-valid", "runtime-options-repair"

# app, item noun, item tool, list tool, candidate noun, assign tool, hand-over tool, request, candidates pool
# (name, description), and item texts per candidate: each text fits its candidate and no other.
TEMPLATES = [
    ("warehouse", "pallet", "get_pallet", "list_zones", "zone", "assign_zone", "flag_pallet",
     "An inbound pallet must go to the one storage zone whose rules fit its contents. Read the pallet, list the zones, "
     "and assign the pallet to the zone that fits. If no zone clearly fits, flag the pallet for a supervisor instead.",
     [("Cold room", "Chilled goods kept between 2 and 8 degrees: dairy, fresh meat, vaccines."),
      ("Hazmat cage", "Flammable or corrosive goods: solvents, paint, batteries, aerosol cans."),
      ("Bulk floor", "Heavy, durable goods stacked on the floor: tiles, cement bags, timber."),
      ("High shelf", "Light boxed consumer goods: shoes, toys, small electronics."),
      ("Secure room", "High-value small items: phones, jewellery, watches.")],
     ["Forty crates of yoghurt and soft cheese, keep refrigerated.", "Drums of paint thinner and spray cans.",
      "Pallet of ceramic floor tiles, 900 kg.", "Boxed trainers and children's board games.",
      "Two hundred new smartphones in sealed cartons."]),
    ("events", "question", "get_question", "list_tracks", "track", "route_question", "escalate_question",
     "An attendee question goes to the one conference track that covers its topic. Read the question, list the "
     "tracks, and route the question to the track that covers it. If no track clearly covers it, escalate it to the "
     "organisers instead.",
     [("Cloud infrastructure", "Running services on cloud providers: clusters, networking, cost."),
      ("Data science", "Statistics, model training and data pipelines."),
      ("Security", "Threats, access control, encryption and audits."),
      ("Design", "User research, interfaces and accessibility."),
      ("Careers", "Hiring, mentoring and moving between roles.")],
     ["How do I cut our Kubernetes cluster bill?", "Which loss function suits an imbalanced classifier?",
      "How should we rotate encryption keys for customer data?", "How do we test our app with screen readers?",
      "Any tips for moving from support into engineering?"]),
    ("clinic", "referral", "get_referral", "list_desks", "desk", "send_referral", "hold_referral",
     "A patient referral goes to the one specialist desk that handles its complaint. Read the referral, list the "
     "desks, and send the referral to the desk that handles it. If no desk clearly handles it, hold the referral for "
     "the triage nurse instead.",
     [("Dermatology", "Skin conditions: rashes, moles, eczema."),
      ("Orthopaedics", "Bones and joints: fractures, sprains, back pain."),
      ("Cardiology", "Heart: chest pain, palpitations, blood pressure."),
      ("Ophthalmology", "Eyes: blurred vision, eye pain, cataracts."),
      ("ENT", "Ear, nose and throat: hearing loss, sinus problems, tonsils.")],
     ["Itchy red rash on both forearms for three weeks.", "Twisted ankle while running, swollen and painful.",
      "Fluttering heartbeat and occasional chest tightness.", "Vision in the left eye has gone cloudy.",
      "Ringing in the ears and muffled hearing since the flight."]),
    ("travel", "request", "get_travel_request", "list_tours", "tour", "book_tour", "refer_request",
     "A traveller's request is booked on the one tour that matches it. Read the request, list the tours, and book the "
     "tour that matches it. If no tour clearly matches, refer the request to an agent instead.",
     [("Alpine hiking", "Guided mountain walks with hut stays."),
      ("Wine country", "Vineyard visits and tastings by coach."),
      ("City museums", "Art and history museums with a guide."),
      ("Island diving", "Boat trips with reef dives for certified divers."),
      ("Rail journey", "A scenic train route with sleeper cabins.")],
     ["We want to trek between mountain huts for five days.", "Looking for vineyards and tastings, no driving.",
      "Mostly galleries and history, with a guide.", "Two certified divers want to see reefs.",
      "We'd love an overnight train with good views."]),
    ("school", "message", "get_parent_message", "list_roles", "role", "forward_message", "flag_message",
     "A parent's message is forwarded to the one staff role responsible for its subject. Read the message, list the "
     "roles, and forward it to the responsible role. If no role is clearly responsible, flag the message for the "
     "office instead.",
     [("Bus coordinator", "School transport: routes, pick-up times, bus passes."),
      ("Cafeteria manager", "Meals: menus, allergies, lunch payments."),
      ("Sports coach", "Teams, training sessions and fixtures."),
      ("Librarian", "Books, overdue loans and the reading club."),
      ("Nurse", "Medication at school, illness and injuries.")],
     ["The morning bus skipped our stop twice this week.", "My son has a nut allergy, what is on the lunch menu?",
      "When are the football trials for the under-12 team?", "We lost a library book, how do we replace it?",
      "My daughter needs an inhaler during the day."]),
    ("hr", "candidate", "get_candidate", "list_openings", "opening", "shortlist", "review_candidate",
     "A candidate is shortlisted for the one open role their profile fits. Read the candidate, list the openings, and "
     "shortlist the candidate for the role that fits. If no opening clearly fits, send the candidate to a recruiter "
     "for review instead.",
     [("Payroll specialist", "Runs payroll, tax filings and benefits deductions."),
      ("Warehouse lead", "Leads a shift of pickers, forklift certified."),
      ("Frontend developer", "Builds web interfaces in TypeScript and React."),
      ("Sales manager", "Owns a regional sales team and targets."),
      ("Lab technician", "Prepares samples and runs lab equipment.")],
     ["Eight years running payroll and year-end tax filings.", "Shift supervisor in a depot, forklift licence.",
      "Three years building React apps in TypeScript.", "Managed a regional team that beat its sales targets.",
      "Ran PCR machines and prepared samples in a hospital lab."]),
]
UNCLEAR_TEXT = "Following up on my earlier note, please advise."


def _s(d: str = "") -> dict:
    return {"type": "string", **({"description": d} if d else {})}


def _obj(props: dict, req: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, **({"required": req} if req else {})}


def task_of(t: tuple, seed: int) -> dict:
    """One instance: the candidates (3 to 5 of the pool, shuffled), the item, and the truth (a candidate id or None)."""
    app, item, get_t, list_t, cand, assign_t, hand_t, request, pool, texts = t
    rng = random.Random(f"{app}/{seed}")
    k = rng.randint(3, 5)
    idx = rng.sample(range(len(pool)), k)
    cands = [{"id": f"{cand[:2].upper()}-{100 + i * 7 + seed % 50}", "name": pool[i][0], "description": pool[i][1]} for i in idx]
    unclear = rng.random() < 0.25
    pick = None if unclear else rng.randrange(k)
    text = UNCLEAR_TEXT if unclear else texts[idx[pick]]
    item_id = f"{item[:3].upper()}-{1000 + seed}"
    truth = None if pick is None else cands[pick]["id"]
    cand_schema = _obj({"id": _s(), "name": _s(), "description": _s()}, ["id", "name", "description"])
    tools = (
        ToolSpec(name=get_t, description=f"Read one {item}.", parameters=_obj({f"{item}_id": _s()}, [f"{item}_id"]),
                 returns=_obj({item: _obj({"id": _s(), "text": _s()}, ["id", "text"])}, [item]), effect="read"),
        ToolSpec(name=list_t, description=f"List every {cand} with its description.", parameters=_obj({}),
                 returns=_obj({f"{cand}s": {"type": "array", "items": cand_schema}}, [f"{cand}s"]), effect="read"),
        ToolSpec(name=assign_t, description=f"Assign the {item} to a {cand}.",
                 parameters=_obj({f"{item}_id": _s(), f"{cand}_id": _s()}, [f"{item}_id", f"{cand}_id"]),
                 returns=_obj({"ok": {"type": "boolean"}}), effect="write"),
        ToolSpec(name=hand_t, description=f"Hand the {item} to a person, with a short note.",
                 parameters=_obj({f"{item}_id": _s(), "note": _s()}, [f"{item}_id", "note"]),
                 returns=_obj({"ok": {"type": "boolean"}}), effect="write"),
    )
    out_schema = _obj({"decision": {"type": "string", "enum": ["assigned", "needs_review"]}, f"{cand}_id": _s()},
                      ["decision", f"{cand}_id"])
    return {"t": t, "seed": seed, "app": app, "item": item, "cand": cand, "cands": cands, "text": text, "item_id": item_id,
            "truth": truth, "tools": tools, "out_schema": out_schema, "request": request,
            "inputs": {f"{item}_id": item_id}, "family_id": f"rtopts.{app}.{seed}"}


def spec_of(task: dict) -> TaskSpec:
    return TaskSpec(family_id=task["family_id"], request=task["request"], inputs=task["inputs"],
                    input_schema=_obj({f"{task['item']}_id": _s()}, [f"{task['item']}_id"]), output_schema=task["out_schema"],
                    tools=task["tools"], host_tools=())


def loop_script(task: dict) -> str:
    app, item, get_t, list_t, cand, assign_t, hand_t = task["t"][:7]
    return f"""const {{ {item} }} = await tools.{get_t}({{ {item}_id: input.{item}_id }});
const {{ {cand}s }} = await tools.{list_t}({{}});
const scored = [];
for (const c of {cand}s) {{
  const read = await models.classify(JUDGE, {{
    state: {{ {item}: {item}.text, {cand}: c.name, description: c.description }},
    questions: {{
      fits: {{
        type: "bool",
        instructions: "Does this {cand} fit the {item}, going by the {cand}'s description?",
        criteria: {{ true: "The {cand} clearly fits the {item}.", false: "The {cand} does not fit, or it is unclear." }},
      }},
    }},
  }});
  scored.push({{ id: c.id, p: read.answers.fits.probability }});
}}
const best = scored.filter((s) => s.p >= 0.5).sort((a, b) => b.p - a.p);
if (best.length === 0) {{
  await tools.{hand_t}({{ {item}_id: input.{item}_id, note: "No {cand} clearly fits." }});
  return {{ decision: "needs_review", {cand}_id: "" }};
}}
await tools.{assign_t}({{ {item}_id: input.{item}_id, {cand}_id: best[0].id }});
return {{ decision: "assigned", {cand}_id: best[0].id }};
"""


def broken_script(task: dict) -> str:
    app, item, get_t, list_t, cand, assign_t, hand_t = task["t"][:7]
    return f"""const {{ {item} }} = await tools.{get_t}({{ {item}_id: input.{item}_id }});
const {{ {cand}s }} = await tools.{list_t}({{}});
const read = await models.classify(JUDGE, {{
  state: {{ {item}: {item}.text }},
  questions: {{
    pick: {{
      type: "choice",
      instructions: "Which {cand} fits the {item}?",
      criteria: Object.fromEntries({cand}s.map((c) => [c.id, c.description])),
    }},
  }},
}});
const chosen = read.answers.pick.choice;
await tools.{assign_t}({{ {item}_id: input.{item}_id, {cand}_id: chosen }});
return {{ decision: "assigned", {cand}_id: chosen }};
"""


class World:
    def __init__(self, task: dict) -> None:
        self.task, self.calls = task, []

    def call(self, tool: str, args: dict) -> dict:
        t = self.task
        app, item, get_t, list_t, cand, assign_t, hand_t = t["t"][:7]
        self.calls.append({"tool": tool, "args": dict(args)})
        if tool == get_t:
            if args.get(f"{item}_id") != t["item_id"]:
                raise KeyError(f"no {item} {args.get(f'{item}_id')}")
            return {item: {"id": t["item_id"], "text": t["text"]}}
        if tool == list_t:
            return {f"{cand}s": [dict(c) for c in t["cands"]]}
        if tool in (assign_t, hand_t):
            return {"ok": True}
        raise KeyError(f"no tool {tool}")

    def check(self, output) -> tuple[bool, list[str]]:
        t = self.task
        app, item, get_t, list_t, cand, assign_t, hand_t = t["t"][:7]
        writes = [c for c in self.calls if c["tool"] in (assign_t, hand_t)]
        fails = []
        if t["truth"] is None:
            if output != {"decision": "needs_review", f"{cand}_id": ""}:
                fails.append(f"output {output}")
            if [w["tool"] for w in writes] != [hand_t] or writes[0]["args"].get(f"{item}_id") != t["item_id"]:
                fails.append(f"writes {writes}")
        else:
            if output != {"decision": "assigned", f"{cand}_id": t["truth"]}:
                fails.append(f"output {output}")
            want = {f"{item}_id": t["item_id"], f"{cand}_id": t["truth"]}
            if [w["tool"] for w in writes] != [assign_t] or writes[0]["args"] != want:
                fails.append(f"writes {writes}")
        return not fails, fails


def oracle_judge(task: dict):
    def run_judge(request: dict) -> dict:
        state = request.get("state") or {}
        name = state.get(task["cand"])
        fit = any(c["name"] == name and c["id"] == task["truth"] for c in task["cands"])
        answers = {}
        for qid, q in (request.get("questions") or {}).items():
            p = 0.92 if fit else 0.08
            answers[qid] = {"type": "noul", "noul": p}  # the bridge's yes/no answer (equivalence._id_answer)
        return {"answers": answers, "model": "oracle", "calibrated": True}

    def run_node(request: dict):
        raise RuntimeError("no model node in this task")

    return run_node, run_judge


def build_pair(core, task: dict) -> dict:
    """One task's rows: ``a`` (None unless the loop script compiles under the pinned bridge compiler AND runs on the
    bridge interpreter against :class:`World` with the oracle judge AND passes the task check), ``b`` (None unless
    ``a`` is kept and the compiler refuses the broken script), ``why`` (the reason a row is missing)."""
    from halo_env import backends

    stub = SimpleNamespace(id=task["family_id"], app=task["app"], split="train", tools=list(task["tools"]), questions={})
    msgs = [{"role": "system", "content": js_surface.JS_SYSTEM_PROMPT},
            {"role": "user", "content": js_surface.render_js_user_prompt(spec_of(task))}]
    good = loop_script(task)
    att = js_format.compile_reply(good, {"runner": core.runner, "family": stub})
    if att["stage"] != "ran":
        return {"a": None, "b": None, "why": "a_not_compiled", "errors": list(att.get("errors") or [])[:3]}
    world = World(task)
    run_node, run_judge = oracle_judge(task)
    res = core.runner.run(att["workflow"], dict(task["inputs"]), run_node=run_node, run_judge=run_judge,
                          run_effect=backends.make_run_effect(world, [x.name for x in task["tools"]]), limits=core.run_limits)
    status, output = backends._output_of(res)
    ok, why = world.check(output) if status == "complete" else (False, [f"status {status}: {str(res.get('error'))[:200]}"])
    if not ok:
        return {"a": None, "b": None, "why": "a_failed_run", "errors": why}
    base = {"tools": "null"}  # as the gated rows: the tools are in the user prompt, none in the chat template
    row_a = {"id": f"rtopts-valid/{task['family_id']}", "source": SOURCE_A,
             "messages": [*msgs, {"role": "assistant", "content": good}], **base}
    bad = broken_script(task)
    batt = js_format.compile_reply(bad, {"runner": core.runner, "family": stub})
    if batt["stage"] == "ran":
        return {"a": row_a, "b": None, "why": "b_not_refused", "errors": []}
    msg = he_prompt.render_repair_feedback(batt["errors"], footer=js_surface.REPAIR_FOOTER, header=js_surface.REPAIR_HEADER)
    row_b = {"id": f"rtopts-repair/{task['family_id']}", "source": SOURCE_B, "messages": [
        *msgs, {"role": "assistant", "content": bad}, {"role": "user", "content": msg},
        {"role": "assistant", "content": good}], **base}
    return {"a": row_a, "b": row_b, "why": None, "errors": list(batt["errors"])}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-template", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=5000)
    ap.add_argument("--out-a", required=True, type=Path)
    ap.add_argument("--out-b", required=True, type=Path)
    ap.add_argument("--record", required=True, type=Path)
    a = ap.parse_args(argv)
    from halo_env import harvest_verify as hv

    core = hv.make_core()
    core.require_compiler()
    rows_a, rows_b, rec, fails = [], [], collections.Counter(), []
    for t in TEMPLATES:
        for j in range(a.per_template):
            task = task_of(t, a.seed0 + j)
            got = build_pair(core, task)
            if got["a"] is None:
                rec[got["why"]] += 1
                fails.append({"id": task["family_id"], "why": got["why"], "errors": got["errors"]})
                continue
            rec["a_ok_" + ("needs_review" if task["truth"] is None else "assigned")] += 1
            rows_a.append(got["a"])
            if got["b"] is None:
                rec[got["why"]] += 1
                fails.append({"id": task["family_id"], "why": got["why"]})
                continue
            rows_b.append(got["b"])
            rec["b_ok"] += 1
    a.out_a.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_a))
    a.out_b.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_b))
    out = {"a_rows": len(rows_a), "b_rows": len(rows_b), "counts": dict(rec), "fails": fails,
           "apps": [t[0] for t in TEMPLATES], "seeds": [a.seed0, a.seed0 + a.per_template - 1],
           "b_error_sample": rows_b[0]["messages"][3]["content"][:400] if rows_b else None}
    a.record.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out)[:2500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
