"""Generate compiler/DIALECT.md, the workflow-mode dialect boundary, from the checker itself.

    LANEF_DSL=<pinned cli.mjs> python3.12 compiler/dialect.py

Every example below runs through `agentrun-dsl check-script --batch` (the pinned build). The expected verdict is
written next to it; a mismatch fails the script, so the page cannot drift from the checker. The reason and rewrite
columns are the checker's own text, which is also the repair-turn message a model sees.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
CLI = os.environ.get("LANEF_DSL", "")  # the pinned build's dist/cli.mjs (7f4226b7f7); no default path


def obj(props: dict, required: bool = True) -> dict:
    return {"type": "object", "properties": props, "required": list(props) if required else [], "additionalProperties": False}


S, I, B = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}
LINE = obj({"id": S, "qty": I, "unit_cents": I, "final_sale": B})
ORDER = obj({"id": S, "customer_id": S, "status": S, "placed_on": S, "items": {"type": "array", "items": LINE}})
TOOLS = [
    {"name": "get_order", "effect": "read", "parameters": obj({"order_id": S}), "returns": obj({"order": ORDER})},
    {"name": "list_returns", "effect": "read", "parameters": obj({"order_id": S}),
     "returns": obj({"returns": {"type": "array", "items": obj({"line_id": S, "qty": I})}})},
    {"name": "refund", "effect": "write", "parameters": obj({"order_id": S, "line_id": S, "amount_cents": I}),
     "returns": obj({"refund": obj({"id": S})})},
    {"name": "add_note", "effect": "write", "parameters": obj({"order_id": S, "body": S}), "returns": obj({"note": obj({"id": S})})},
    {"name": "escalate", "effect": "write", "handover": True, "parameters": obj({"order_id": S, "reason": S}),
     "returns": obj({"escalation": obj({"id": S})})},
]
THEN = 'const order = await tools.get_order({ order_id: input.order_id })'
GET = 'const { order } = await tools.get_order({ order_id: input.order_id });\n'
ASK = ('const read = await models.classify(JUDGE, {\n  state: { note: input.note },\n'
       '  questions: { angry: { type: "bool", instructions: "Is the customer angry?", criteria: { true: "angry", false: "calm" } } },\n});\n')

# (section, construct, script, expected: "ok" or a refusal code)
CASES: list[tuple[str, str, str, str]] = [
    # ---- accepted ----
    ("Calls and values", "Awaited tool call, destructured, typed by the tool's result schema", GET + "return { status: order.status };", "ok"),
    ("Calls and values", "Two independent calls in Promise.all([...])",
     'const [{ order }, { returns }] = await Promise.all([tools.get_order({ order_id: input.order_id }), tools.list_returns({ order_id: input.order_id })]);\nreturn { n: returns.length, s: order.status };', "ok"),
    ("Calls and values", "Promise.all(list.map(async (x) => ...)) with a call per item",
     GET + 'const notes = await Promise.all(order.items.map(async (l) => {\n  const { note } = await tools.add_note({ order_id: order.id, body: l.id });\n  return note.id;\n}));\nreturn { notes };', "ok"),
    ("Calls and values", "models.classify(JUDGE, { state, questions }); choice and score questions take the same form",
     ASK + 'return { angry: read.answers.angry.probability >= 0.5 };', "ok"),
    ("Calls and values", "classify `state` held in a const object literal that is never changed",
     'const state = { note: input.note };\nconst read = await models.classify(JUDGE, { state, questions: { q: { type: "bool", instructions: "Angry?", criteria: { true: "y", false: "n" } } } });\nreturn { q: read.answers.q.probability };', "ok"),
    ("Calls and values", "tools.extract_fields({ text, fields }) lowers to an extract node",
     'const got = await tools.extract_fields({ text: input.note, fields: { order_id: "string", qty: "integer" } });\nreturn { id: got.order_id };', "ok"),
    ("Calls and values", "dates helpers on YYYY-MM-DD strings (weekday is 1 for Monday to 7 for Sunday)",
     GET + 'const age = dates.daysBetween(order.placed_on, input.today);\nreturn { age, wd: dates.weekday(input.today) };', "ok"),
    ("Branches", "if / else with calls in the arms, and early returns",
     GET + 'if (order.status !== "paid") return { action: "none" };\nif (order.items.length > 3) {\n  await tools.escalate({ order_id: order.id, reason: "big" });\n  return { action: "escalated" };\n}\nawait tools.add_note({ order_id: order.id, body: "ok" });\nreturn { action: "noted" };', "ok"),
    ("Branches", "An if with a call and no else, then more script",
     GET + 'let tag = "plain";\nif (order.status === "paid") {\n  await tools.add_note({ order_id: order.id, body: "paid" });\n  tag = "noted";\n}\nreturn { tag };', "ok"),
    ("Loops", "for...of with calls: continue, numeric += counters and push() lists (folded after the loop)",
     GET + 'let total = 0;\nconst done = [];\nfor (const l of order.items) {\n  if (l.final_sale) continue;\n  await tools.refund({ order_id: order.id, line_id: l.id, amount_cents: l.qty * l.unit_cents });\n  total += l.qty * l.unit_cents;\n  done.push(l.id);\n}\nreturn { total, done };', "ok"),
    ("Loops", "Loops with no calls: any form (for, while, for...of), break, and return out of them",
     GET + 'for (const l of order.items) { if (l.qty > input.max) return { decision: "too_many", line: l.id }; }\nlet i = 0;\nwhile (i < order.items.length) i++;\nawait tools.add_note({ order_id: order.id, body: "ok" });\nreturn { decision: "ok", i };', "ok"),
    ("Helpers", "A pure helper (arrow or function), re-declared in each step that calls it",
     GET + 'function cents(l) { return l.qty * l.unit_cents; }\nconst total = order.items.reduce((a, l) => a + cents(l), 0);\nawait tools.add_note({ order_id: order.id, body: `${total}` });\nreturn { total };', "ok"),
    ("Helpers", "A helper that calls tools is inlined where it is awaited; it may return from if / else arms or a pure loop",
     'async function load(id) {\n  if (!id) return null;\n  const { order } = await tools.get_order({ order_id: id });\n  return order;\n}\nconst order = await load(input.order_id);\nreturn { status: order ? order.status : "none" };', "ok"),
    ("Calls and values", "Accepted 12-01: one awaited .then((r) => <expression>) on a tool call: the call, then a step for the projection",
     THEN + '.then((r) => r.order);\nreturn { s: order.status };', "ok"),
    ("Helpers", "An awaited async IIFE is inlined; its returns are its value",
     'const result = await (async () => {\n' + GET + '  if (order.status !== "paid") return { action: "none" };\n  return { action: "seen" };\n})();\nreturn result;', "ok"),
    ("State between steps", "A Set or Map used after a call: carried as Array.from(value), rebuilt in the next step, may change after the call",
     GET + 'const finals = new Set(order.items.filter((l) => l.final_sale).map((l) => l.id));\nconst { returns } = await tools.list_returns({ order_id: order.id });\nfinals.add(input.extra);\nreturn { n: returns.filter((r) => !finals.has(r.line_id)).length };', "ok"),
    # ---- refused ----
    ("Calls and values", "Unknown tool", 'await tools.ship({ order_id: input.order_id });\nreturn {};', "unknown-tool"),
    ("Calls and values", "Arguments that miss the tool's parameters", 'await tools.get_order({ id: input.order_id });\nreturn {};', "tool-args"),
    ("Calls and values", "A field the tool's result schema does not have", GET + 'return { s: order.state };', "unknown-field"),
    ("Calls and values", "A call that is not awaited", 'const p = tools.get_order({ order_id: input.order_id });\nreturn {};', "effect-not-awaited"),
    ("Calls and values", "Awaiting something that is not a tool or model call", 'const x = await Promise.resolve(1);\nreturn { x };', "await-non-effect"),
    ("Calls and values", "A call in a ternary or && / || operand",
     'const o = input.order_id ? await tools.get_order({ order_id: input.order_id }) : null;\nreturn {};', "effect-in-expression"),
    ("Calls and values", ".catch or .finally on a call (a failed call fails the run)",
     THEN + '.catch(() => null);\nreturn {};', "promise-method"),
    ("Calls and values", "A chained .then, or a .then with a second callback",
     THEN + '.then((r) => r).then((r) => r.order);\nreturn {};', "promise-method"),
    ("Calls and values", "A .then that is not awaited where it is made",
     'const p = tools.get_order({ order_id: input.order_id }).then((r) => r.order);\nconst order = await p;\nreturn {};', "promise-method"),
    ("Calls and values", "A .then callback that is async, a block, destructures, calls a tool, or reads a variable the script assigns",
     THEN + '.then(async (r) => r.order);\nreturn {};', "promise-method"),
    ("Calls and values", ".then on models.classify",
     ASK.replace("});\n", "}).then((x) => x.answers);\n", 1) + 'return {};', "promise-method"),
    ("Calls and values", "classify options built from data (criteria must be a literal)",
     'const read = await models.classify(JUDGE, { state: { t: input.t }, questions: { pick: { type: "choice", instructions: "?", criteria: { ...input.options } } } });\nreturn { pick: read.answers.pick.choice };', "classify-shape"),
    ("Calls and values", "A bool question whose criteria are not exactly { true, false }",
     'const read = await models.classify(JUDGE, { state: { t: input.t }, questions: { q: { type: "bool", instructions: "?", criteria: { yes: "y", no: "n" } } } });\nreturn { q: 1 };', "classify-shape"),
    ("Calls and values", "A map callback whose expression body awaits inside a larger expression (known gap; use a block body)",
     GET + 'const ids = await Promise.all(order.items.map(async (l) => (await tools.add_note({ order_id: order.id, body: l.id })).note.id));\nreturn { ids };', "effect-in-expression"),
    ("Calls and values", "Returning a field the output schema does not have (checked when the host passes an output schema)", GET + 'return { status: order.status, extra: 1 };', "output-field"),
    ("Branches", "try / catch around a call (a failed call fails the run)",
     'try {\n  await tools.get_order({ order_id: input.order_id });\n} catch (e) {\n  return { error: true };\n}\nreturn {};', "effect-in-try"),
    ("Branches", "switch with a call inside",
     'switch (input.kind) {\n  case "a": await tools.add_note({ order_id: "O-1", body: "a" }); break;\n}\nreturn {};', "effect-in-switch"),
    ("Loops", "while / do / for(;;) with a call (no bound the compiler can see)",
     'let i = 0;\nwhile (i < 3) { await tools.add_note({ order_id: "O-1", body: `${i}` }); i++; }\nreturn {};', "effect-in-loop"),
    ("Loops", "return inside a loop with calls", GET + 'for (const l of order.items) {\n  await tools.add_note({ order_id: order.id, body: l.id });\n  if (l.final_sale) return { stopped: l.id };\n}\nreturn {};', "return-in-effect-loop"),
    ("Loops", "break inside a loop with calls", GET + 'for (const l of order.items) {\n  if (l.final_sale) break;\n  await tools.add_note({ order_id: order.id, body: l.id });\n}\nreturn {};', "break-in-effect-loop"),
    ("Loops", "Reading state that changes in every item of a loop with calls",
     GET + 'let last = "";\nfor (const l of order.items) {\n  await tools.add_note({ order_id: order.id, body: last });\n  last = l.id;\n}\nreturn {};', "loop-carried"),
    ("Loops", "Changing an outer object or Map inside a loop with calls (compute the plan first, then loop)",
     GET + 'const seen = new Map();\nfor (const l of order.items) {\n  await tools.add_note({ order_id: order.id, body: l.id });\n  seen.set(l.id, true);\n}\nreturn {};', "outer-mutation"),
    ("Helpers", "Recursion through a helper that calls tools",
     'async function walk(id) {\n  const { order } = await tools.get_order({ order_id: id });\n  return walk(order.customer_id);\n}\nreturn await walk(input.order_id);', "recursion"),
    ("Helpers", "A helper that calls tools, passed as a value",
     'const load = async (id) => (await tools.get_order({ order_id: id })).order;\nconst f = load;\nreturn {};', "helper-as-value"),
    ("Helpers", "A helper that calls tools, called without await",
     'const load = async (id) => (await tools.get_order({ order_id: id })).order;\nconst p = load(input.order_id);\nreturn {};', "helper-not-awaited"),
    ("Helpers", "A helper that calls tools, returning from inside a loop with calls",
     'async function first(id) {\n  const { order } = await tools.get_order({ order_id: id });\n  for (const l of order.items) {\n    await tools.add_note({ order_id: id, body: l.id });\n    if (l.final_sale) return l.id;\n  }\n  return null;\n}\nreturn { f: await first(input.order_id) };', "helper-return"),
    ("State between steps", "A Set or Map shared by reference across a call",
     'const seen = new Set(["L-1"]);\nconst copy = seen;\nawait tools.get_order({ order_id: "O-1" });\nreturn { has: copy.has("L-1") };', "not-serializable"),
    ("State between steps", "A RegExp, WeakMap or WeakSet used after a call",
     'const re = /L-\\d/;\nawait tools.get_order({ order_id: "O-1" });\nreturn { ok: re.test("L-1") };', "not-serializable"),
    ("Globals", "Date (a step has no clock; take today from input)", 'const now = new Date();\nreturn {};', "forbidden-global"),
    ("Globals", "fetch, require, import, eval, timers", 'const r = await fetch("https://example.com");\nreturn {};', "forbidden-global"),
    ("Globals", "Classes", 'class A {}\nreturn {};', "class"),
]


def main() -> int:
    if not CLI:
        print("set LANEF_DSL to the pinned agentrun-dsl build's dist/cli.mjs (7f4226b7f7)", file=sys.stderr)
        return 2
    output = obj({"status": S})
    reqs = [{"id": str(i), "source": src, "tools": TOOLS, **({"outputSchema": output} if code == "output-field" else {})}
            for i, (_, _, src, code) in enumerate(CASES)]
    proc = subprocess.run(["node", CLI, "check-script", "--batch"], input="\n".join(json.dumps(r) for r in reqs) + "\n",
                          capture_output=True, text=True)
    results = {json.loads(l)["id"]: json.loads(l) for l in proc.stdout.splitlines()}
    wrong = []
    rows: dict[str, list[str]] = {}
    for i, (section, construct, src, expected) in enumerate(CASES):
        r = results.get(str(i), {"error": proc.stderr[-500:]})
        if "error" in r:
            wrong.append(f"{construct}: {r['error']}")
            continue
        codes = [d["code"] for d in r["diagnostics"]]
        got = "ok" if r["ok"] else codes[0]
        if (expected == "ok") != r["ok"] or (expected != "ok" and expected not in codes):
            wrong.append(f"{construct}: expected {expected}, got {codes or 'ok'}")
            continue
        d = next((d for d in r["diagnostics"] if d["code"] == expected), None)
        cell = lambda s: s.replace("|", "\\|").replace("\n", " ")
        verdict = "accepted" if expected == "ok" else f"refused `{expected}`"
        why = "" if d is None else f"{cell(d['reason'])} *Rewrite:* {cell(d['rewrite'])}"
        example = "<br>".join(f"`{cell(line)}`" for line in src.strip().splitlines()[:6]) + ("<br>..." if src.count("\n") > 5 else "")
        rows.setdefault(section, []).append(f"| {construct} | {verdict} | {why} | {example} |")
    if wrong:
        print("\n".join(wrong), file=sys.stderr)
        return 1
    out = [
        "# Workflow-mode dialect boundary",
        "",
        "Generated by `compiler/dialect.py` from the pinned checker "
        f"(`{pathlib.Path(CLI).parent.parent.name}`); do not edit by hand. Each row's example was run through "
        "`check-script`, and the reason and rewrite are the checker's own text (the repair-turn message). "
        "Every accepted script is also a valid Pi codemode script; the dialect is a strict subset.",
        "",
    ]
    for section, lines in rows.items():
        out += [f"## {section}", "", "| Construct | Verdict | Checker's reason and rewrite | Example |", "| --- | --- | --- | --- |", *lines, ""]
    notes = HERE / "dialect-notes.md"
    if notes.exists():
        out += [notes.read_text(encoding="utf-8").rstrip(), ""]
    (HERE / "DIALECT.md").write_text("\n".join(out), encoding="utf-8")
    print(f"{len(CASES)} cases agree with the checker; wrote {HERE / 'DIALECT.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
