"""Family composer: one plan is the source of a family's task text, generator, reference solver and workflow.

An app is declared (entities, fields, rules, actions, text banks) and its tools and seeded worlds are generated
from the declaration. A procedure in the declaration lists optional checks, filters and outputs; `variants`
turns each choice of them into a `Plan`, and `family(plan)` into a `Family` whose id starts with "gen.".

Expressions are tuples, e.g. (">", ("f", "t", "amount_cents"), ("r", "limit_cents")). `ev` evaluates one in
Python, `js` renders it for an AgentRun code node, `en` renders it as English. All three read one operator table,
so the solver, the workflow and the task text cannot drift apart silently.

Limit: the expected writes of an item are what the reference solver does on a scratch copy of the world. The
independent check on a composed family is its emitted workflow, which runs in the real interpreter.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import random
from dataclasses import dataclass, field
from typing import Any

from ..core import UNSURE, App, Builder, Family, Tool, ToolError, Unordered, World, diff_snapshots, obj
from .. import bank
from ..textgen import add_days, company, days_between, message, person, start_day

# --- expressions ---------------------------------------------------------------------------------------------

CMP = {  # op: (python, js, english)
    ">": (lambda a, b: a > b, ">", "is greater than"), ">=": (lambda a, b: a >= b, ">=", "is at least"),
    "<": (lambda a, b: a < b, "<", "is less than"), "<=": (lambda a, b: a <= b, "<=", "is at most"),
    "==": (lambda a, b: a == b, "===", "is"), "!=": (lambda a, b: a != b, "!==", "is not"),
    "before": (lambda a, b: a < b, "<", "is before"), "after": (lambda a, b: a > b, ">", "is after"),
    "onbefore": (lambda a, b: a <= b, "<=", "is on or before"), "onafter": (lambda a, b: a >= b, ">=", "is on or after"),
}
FLIP = {">": "<", ">=": "<=", "<": ">", "<=": ">=", "==": "==", "!=": "!=", "before": "after", "after": "before", "onbefore": "onafter", "onafter": "onbefore"}
DAYNUM = ("const dn = d => { const [y, m, dd] = d.split('-').map(Number); const a = Math.floor((14 - m) / 12), yy = y + 4800 - a, "
          "mm = m + 12 * a - 3; return dd + Math.floor((153 * mm + 2) / 5) + 365 * yy + Math.floor(yy / 4) - Math.floor(yy / 100) + "
          "Math.floor(yy / 400); };")


def walk(e):
    """Every sub-expression of e, e included."""
    if isinstance(e, tuple):
        yield e
        for part in e[1:]:
            if isinstance(part, tuple):
                yield from walk(part)


def ev(e, env) -> Any:
    k = e[0]
    if k == "c":
        return e[1]
    if k == "in":
        return env["inp"][e[1]]
    if k == "f":
        return env[e[1]][e[2]]
    if k == "r":
        return env["rules"][e[1]]
    if k == "d":
        return ev(env["plan"].derived[e[1]], env)
    if k == "j":
        return "unclear" if env["unsure"] else env["j"]
    if k == "unsure":
        return env["unsure"]
    if k == "dec":
        return env["dec"]
    if k in CMP:
        return CMP[k][0](ev(e[1], env), ev(e[2], env))
    if k in ("+", "-", "*", "min", "max", "pct"):
        a, b = ev(e[1], env), ev(e[2], env)
        return {"+": a + b, "-": a - b, "*": a * b, "min": min(a, b), "max": max(a, b), "pct": a * b // 100}[k]
    if k in ("in_", "nin"):
        return (ev(e[1], env) in e[2]) == (k == "in_")
    if k in ("has", "lacks"):
        return (e[2] in ev(e[1], env)) == (k == "has")
    if k == "and":
        return ev(e[1], env) and ev(e[2], env)
    if k == "or":
        return ev(e[1], env) or ev(e[2], env)
    if k == "days":
        return days_between(ev(e[1], env), ev(e[2], env))
    if k == "when":
        return ev(e[2], env) if env["dec"] in e[1] else ev(e[3], env)
    q = qualifying(env)
    if k == "count":
        return len(q)
    if k == "sum":
        return sum(x[e[1]] for x in q)
    if k == "ids":
        return [x["id"] for x in q]
    if k == "best":
        ranked = sorted(q, key=lambda x: x["id"])
        for f, way in reversed(e[1]):  # stable sorts, last key first: works for dates and names as well as numbers
            ranked.sort(key=lambda x: x[f], reverse=way == "desc")
        return ranked[0][e[2]] if ranked else e[3]
    raise ValueError(f"unknown expression {e!r}")


def qualifying(env) -> list[dict]:
    plan = env["plan"]
    return [x for x in env["k"] if plan.qualifies is None or ev(plan.qualifies, {**env, "x": x})]


def js(e, plan) -> str:
    k = e[0]
    if k == "c":
        return json.dumps(e[1])
    if k == "in":
        return f"s.{e[1]}"
    if k == "f":
        return f"x.{e[2]}" if e[1] == "x" else f"{plan.path(e[1])}.{e[2]}"
    if k == "r":
        return f"s.rules.{plan.spec.rules['key']}.{e[1]}"
    if k == "d":
        return e[1]
    if k == "j":
        return f"(U ? 'unclear' : s.jq.{plan.topic['key']})"
    if k == "unsure":
        return "U"
    if k == "dec":
        return "decision"
    a = js(e[1], plan) if len(e) > 1 and isinstance(e[1], tuple) else None
    b = js(e[2], plan) if len(e) > 2 and isinstance(e[2], tuple) else None
    if k in CMP:
        return f"({a} {CMP[k][1]} {b})"
    if k in ("+", "-", "*"):
        return f"({a} {k} {b})"
    if k in ("min", "max"):
        return f"Math.{k}({a}, {b})"
    if k == "pct":
        return f"Math.floor({a} * {b} / 100)"
    if k in ("in_", "nin"):
        return f"{'' if k == 'in_' else '!'}{json.dumps(list(e[2]))}.includes({a})"
    if k in ("has", "lacks"):
        return f"{'' if k == 'has' else '!'}{a}.includes({json.dumps(e[2])})"
    if k in ("and", "or"):
        return f"({a} {'&&' if k == 'and' else '||'} {b})"
    if k == "days":
        return f"(dn({b}) - dn({a}))"
    if k == "when":
        return f"({json.dumps(list(e[1]))}.includes(decision) ? {js(e[2], plan)} : {js(e[3], plan)})"
    if k == "count":
        return "Q.length"
    if k == "sum":
        return f"Q.reduce((t, x) => t + x.{e[1]}, 0)"
    if k == "ids":
        return "Q.map(x => x.id)"
    if k == "best":
        order = " || ".join([f"(a.{f} < b.{f} ? {lo} : a.{f} > b.{f} ? {-lo} : 0)" for f, way in e[1] for lo in [-1 if way == "asc" else 1]] + ["(a.id < b.id ? -1 : 1)"])
        return f"(B => B ? B.{e[2]} : {json.dumps(e[3])})(Q.slice().sort((a, b) => {order})[0])"
    raise ValueError(f"unknown expression {e!r}")


def a_(noun: str) -> str:
    return f"{'an' if noun[:1].lower() in 'aeiou' else 'a'} {noun}"


def en(e, plan) -> str:
    k = e[0]
    if k == "c":
        return {True: "true", False: "false"}.get(e[1], f"'{e[1]}'") if isinstance(e[1], (str, bool)) else str(e[1])
    if k == "in":
        return "today" if e[1] == "today" else f"the given {e[1]}"
    if k == "f":
        return f"its {e[2]}" if e[1] == "x" else f"the {plan.label(e[1])}'s {e[2]}"
    if k in ("r", "d"):
        return e[1]
    if k == "j":
        return f"the {plan.topic['key']} you decided"
    a = en(e[1], plan) if len(e) > 1 and isinstance(e[1], tuple) else None
    b = en(e[2], plan) if len(e) > 2 and isinstance(e[2], tuple) else None
    if k in CMP:
        return f"{a} {CMP[k][2]} {b}"
    if k in ("+", "-", "*", "pct", "min", "max"):
        a, b = (f"({v})" if part[0] in ("+", "-", "*", "pct", "min", "max") else v for v, part in ((a, e[1]), (b, e[2])))
    if k in ("+", "-", "*"):
        return f"{a} {dict(zip('+-*', ('plus', 'minus', 'times')))[k]} {b}"
    if k in ("min", "max"):
        return f"the {'smaller' if k == 'min' else 'larger'} of {a} and {b}"
    if k == "pct":
        return f"{b} percent of {a} (rounded down)"
    if k in ("in_", "nin"):
        names = ", ".join(f"'{v}'" for v in e[2][:-1]) + (" or " if len(e[2]) > 1 else "") + f"'{e[2][-1]}'"
        if len(e[2]) == 1:
            return f"{a} is {'' if k == 'in_' else 'not '}{names}"
        if len(e[2]) == 2 and k == "nin":
            return f"{a} is neither '{e[2][0]}' nor '{e[2][1]}'"
        return f"{a} is one of {names}" if k == "in_" else f"{a} is not any of {names}"
    if k in ("has", "lacks"):
        many = e[1][0] == "f" and e[1][2].endswith("s")
        return f"{a} {('include' if many else 'includes') if k == 'has' else ('do not include' if many else 'does not include')} '{e[2]}'"
    if k in ("and", "or"):
        return f"{a} {k} {b}"
    if k == "days":
        return f"the number of days from {a} to {b}"
    if k == "when":
        return f"{en(e[2], plan)} when the decision is {' or '.join(repr(x) for x in e[1])}, otherwise {en(e[3], plan)}"
    kid = plan.spec.entities[plan.kids]
    if k == "count":
        return f"the number of qualifying {kid['plural']}"
    if k == "sum":
        return f"the sum of {e[1]} over the qualifying {kid['plural']}"
    if k == "ids":
        return f"the ids of the qualifying {kid['plural']}"
    if k == "best":
        dated = {f for f, kind in kid["fields"].items() if kind[0] == "date"}
        keys = ", then ".join(f"{(('earliest', 'latest') if f in dated else ('lowest', 'highest'))[way != 'asc']} {f}" for f, way in e[1])
        return f"the {e[2]} of the qualifying {kid['label']} with the {keys} (remaining ties: lowest id), or {en(('c', e[3]), plan)} if none qualifies"
    raise ValueError(f"unknown expression {e!r}")


# --- declared apps -------------------------------------------------------------------------------------------

_TYPE = {"enum": "string", "cents": "integer", "int": "integer", "date": "string", "bool": "boolean", "name": "string", "company": "string",
         "text": "string", "ref": "string", "word": "string"}


class Spec:
    """A declared app: `decl` is a dict with name, about, rules, entities, actions, topics, procedures."""

    def __init__(self, decl: dict):
        self.decl = decl
        self.name = decl["name"]
        self.rules = decl["rules"]
        self.entities: dict[str, dict] = {}
        for name, ent in decl["entities"].items():
            ent = {"name": name, "table": ent["plural"], "arg": f"{name}_id", "env": name, "envs": ent["plural"], "get": f"get_{name}",
                   "list": f"list_{ent['plural']}" if ent.get("parent") else None, "find": None, **ent}
            if ent.get("parent"):
                ent["fields"] = {f"{ent['parent']}_id": ("ref", ent["parent"]), **ent["fields"]}
            self.entities[name] = ent
        self.actions = {name: {"name": name, "params": {}, **act} for name, act in decl["actions"].items()}
        self.topics = {key: {"key": key, **topic} for key, topic in decl.get("topics", {}).items()}
        for key, topic in self.topics.items():
            bank.register({
                "id": f"{self.name}.{key}", "about": decl["about"], "question": topic["question"],
                "source": ("a message that was sent in (the question says by whom)" if topic["on"][0] == "input"
                           else f"the text of a record's '{topic['on'][1]}' field (the question says what kind of text it is)"),
                "options": {o: crit for o, (crit, _) in topic["options"].items()},
                "eval": {o: texts for o, (_, texts) in topic["options"].items()}, "unclear": topic["unclear"]})
        self.app = App(self.name, decl["about"])
        self._tools()

    # tools

    def _row_schema(self, ent: dict) -> dict:
        props = {"id": {"type": "string"}}
        for name, kind in ent["fields"].items():
            props[name] = {"type": "array", "items": {"type": "string"}} if kind[0] == "tags" else {"type": _TYPE[kind[0]]}
        return {"type": "object", "properties": props, "required": sorted(props)}

    def _add(self, name: str, description: str, params: dict, effect: str, returns: dict, handler) -> None:
        assert name not in self.app.tools, name
        schema = {"type": "object", "properties": params, "required": list(params), "additionalProperties": False}
        wrapped = {"type": "object", "properties": returns, "required": sorted(returns)}
        self.app.tools[name] = Tool(name, description, schema, effect, wrapped)
        self.app.handlers[name] = handler

    def _tools(self) -> None:
        rules = self.rules
        self.rules_table = f"{self.name}_rules"
        rule_schema = {"type": "object", "properties": {k: {"type": "integer" if isinstance(v[0], int) else "string"} for k, v in rules["fields"].items()},
                       "required": sorted(rules["fields"])}
        self._add(rules["tool"], rules["desc"], {}, "read", {rules["key"]: rule_schema},
                  lambda w: {rules["key"]: {k: v for k, v in w.tables[self.rules_table][0].items() if k != "id"}})
        for ent in self.entities.values():
            row = self._row_schema(ent)
            label = ent["label"]
            self._add(ent["get"], f"Read one {label} by id.", {ent["arg"]: {"type": "string", "description": f"{label.capitalize()} id"}}, "read",
                      {ent["env"]: row}, lambda w, _e=ent, **a: {_e["env"]: w.get(_e["table"], a[_e["arg"]])})
            if ent["list"]:
                parent = self.entities[ent["parent"]]
                self._add(ent["list"], f"List the {ent['plural']} of one {parent['label']}.",
                          {parent["arg"]: {"type": "string", "description": f"{parent['label'].capitalize()} id"}}, "read",
                          {ent["envs"]: {"type": "array", "items": row}},
                          lambda w, _e=ent, _p=parent, **a: {_e["envs"]: self._kids(w, _e, _p, a[_p["arg"]])})
            if ent["find"]:
                tool, by = ent["find"]
                self._add(tool, f"Find a {label} by exact {by}.", {by: {"type": "string", "description": f"The {label}'s {by}"}}, "read",
                          {ent["env"]: row}, lambda w, _e=ent, _by=by, **a: {_e["env"]: self._find(w, _e, _by, a[_by])})
        for act in self.actions.values():
            self._action(act)

    def _kids(self, w, ent, parent, parent_id):
        w.get(parent["table"], parent_id)
        return w.where(ent["table"], **{f"{parent['name']}_id": parent_id})

    def _find(self, w, ent, by, value):
        rows = w.where(ent["table"], **{by: value})
        if len(rows) != 1:
            raise ToolError("not_found", f"no single {ent['label']} with {by} {value!r}")
        return rows[0]

    def _action(self, act: dict) -> None:
        ent = self.entities[act["on"]]
        params = {ent["arg"]: {"type": "string", "description": f"{ent['label'].capitalize()} id"}}
        for name, kind in act["params"].items():
            params[name] = ({"type": "string", "description": name.replace("_", " ").capitalize(), "enum": list(kind)} if isinstance(kind, (list, tuple))
                            else {"type": "integer", "description": name.replace("_", " ").capitalize(), "minimum": 0} if kind == "int"
                            else {"type": "string", "description": name.replace("_", " ").capitalize()})
        returns = {ent["env"]: self._row_schema(ent)}
        if act.get("insert"):
            table, _, fields = act["insert"]
            props = {"id": {"type": "string"}}
            for fname, value in fields.items():
                kind = act["params"].get(value[1:]) if isinstance(value, str) and value.startswith("$") else None
                props[fname] = {"type": "integer" if kind == "int" or (isinstance(value, int) and not isinstance(value, bool)) else "string"}
            returns = {**returns, act.get("env", table.rstrip("s")): {"type": "object", "properties": props, "required": sorted(props)}}

        def handler(w, _act=act, _ent=ent, **args):
            row = w.get(_ent["table"], args[_ent["arg"]])
            for fname, allowed in _act.get("need", {}).items():
                if row[fname] not in allowed:
                    raise ToolError("invalid_state", f"{_ent['label']} {row['id']} has {fname} {row[fname]!r}")

            def value(v):
                if isinstance(v, str) and v.startswith("$"):
                    return {"today": w.today, "id": row["id"]}.get(v[1:], args.get(v[1:]))
                return v

            for fname, v in _act.get("set", {}).items():
                row[fname] = value(v)
            for fname, v in _act.get("add", {}).items():
                row[fname] = row[fname] + value(v)
            if _act.get("tag"):
                tag_field, tag = _act["tag"]
                if value(tag) not in row[tag_field]:
                    row[tag_field] = row[tag_field] + [value(tag)]
            out = {_ent["env"]: row}
            if _act.get("insert"):
                table, prefix, fields = _act["insert"]
                out[_act.get("env", table.rstrip("s"))] = w.insert(table, prefix, {k: value(v) for k, v in fields.items()})
            return out

        self._add(act["name"], act["desc"], params, "write", returns, handler)

    # worlds

    def build(self, b: Builder) -> None:
        rng = b.rng
        b.today = start_day(rng)
        b.table(self.rules_table).append({"id": "RULES", **{k: rng.choice(v) for k, v in self.rules["fields"].items()}})
        taken: set = set()
        for ent in self.entities.values():
            parents = b.table(self.entities[ent["parent"]]["table"]) if ent.get("parent") else [None]
            for parent in list(parents):
                for _ in range(rng.randint(*ent["n"])):
                    row = {}
                    for name, kind in ent["fields"].items():
                        row[name] = parent["id"] if kind[0] == "ref" else self.value(b, kind)
                        while kind[0] in ("name", "company") and (ent["name"], row[name]) in taken:
                            row[name] = self.value(b, kind)
                        taken.add((ent["name"], row[name])) if kind[0] in ("name", "company") else None
                    b.add(ent["table"], ent["prefix"], **row)
        for act in self.actions.values():
            if act.get("insert"):
                b.table(act["insert"][0])

    def value(self, b: Builder, kind: tuple):
        rng = b.rng
        k = kind[0]
        if k in ("enum", "word", "text"):
            return rng.choice(kind[1])
        if k in ("cents", "int"):
            return rng.randrange(kind[1], kind[2] + 1) * (kind[3] if len(kind) > 3 else 1)
        if k == "date":
            return add_days(b.today, rng.randint(kind[1], kind[2]))
        if k == "bool":
            return rng.random() < kind[1]
        if k == "tags":
            return rng.sample(list(kind[1]), rng.randrange(0, min(3, len(kind[1]) + 1)))
        return person(rng) if k == "name" else company(rng)


# --- plans ---------------------------------------------------------------------------------------------------


@dataclass
class Plan:
    spec: Spec
    name: str
    title: str
    intro: str
    target: str  # entity of the record the task starts from ("t")
    via: str = "id"  # "id" or "find"
    kids: str | None = None  # child entity listed under the target ("k"); x is one of them
    topic: dict | None = None
    qualifies: tuple | None = None
    derive: list = field(default_factory=list)  # [(name, expr)]
    each: list = field(default_factory=list)  # [(action, {param: expr})] per qualifying child
    gates: list = field(default_factory=list)  # [(label, cond, [(action, args)])]
    default: tuple = ("done", [])
    out: list = field(default_factory=list)  # [(key, expr, kind, description)]
    extra: list = field(default_factory=list)  # [(input name, schema, generator(rng, env))]
    style: int = 0

    def __post_init__(self):
        assert not (self.each and (self.gates or self.topic)), f"{self.name}: a per-item loop cannot be combined with a decision"
        self.derived = dict(self.derive)
        roots, self.derive = list(self.derive), []
        used, grew = {e[1] for top in self.exprs() for e in walk(top) if e[0] == "d"}, True
        while grew:  # a derived value stays only if a check, a call, a filter or an output reads it, directly or through another
            more = {e[1] for name in used for e in walk(self.derived[name]) if e[0] == "d"} - used
            used, grew = used | more, bool(more)
        self.derive = [(name, e) for name, e in roots if name in used]
        self.derived = dict(self.derive)
        if self.topic:
            self.gates = [("needs_review", ("unsure",), [self.topic["unclear_call"]])] + self.gates

    # structure

    def exprs(self):
        yield from (e for _, e in self.derive)
        yield from (g[1] for g in self.gates)
        yield from (e for _, e, _, _ in self.out)
        if self.qualifies:
            yield self.qualifies
        for _, calls in [("each", self.each), self.default] + [(g[0], g[2]) for g in self.gates]:
            for _, args in calls:
                yield from args.values()

    def uses(self, kind: str, var: str | None = None) -> bool:
        return any(e[0] == kind and (var is None or e[1] == var) for top in self.exprs() for e in walk(top))

    def parent(self) -> dict | None:
        ent = self.spec.entities[self.target]
        return self.spec.entities[ent["parent"]] if ent.get("parent") and self.uses("f", "p") else None

    def label(self, var: str) -> str:
        return {"t": self.spec.entities[self.target]["label"], "p": (self.parent() or {}).get("label")}[var]

    def path(self, var: str) -> str:
        return f"s.{var}.{(self.spec.entities[self.target] if var == 't' else self.parent())['env']}"

    def outcomes(self) -> list[tuple]:
        return [(g[0], g[2]) for g in self.gates] + [self.default]

    def target_arg(self, action: str, in_each: bool) -> tuple:
        on = self.spec.actions[action]["on"]
        if in_each:
            return ("f", "x", "id")
        if on == self.target:
            return ("f", "t", "id")
        if self.spec.entities[self.target].get("parent") == on:
            return ("f", "t", f"{on}_id")
        raise ValueError(f"{self.name}: {action} acts on {on}; give its id as '@'")

    def call_args(self, action: str, args: dict, in_each: bool = False) -> dict:
        ent = self.spec.entities[self.spec.actions[action]["on"]]
        rest = {k: v for k, v in args.items() if k != "@"}
        return {ent["arg"]: args.get("@") or self.target_arg(action, in_each), **rest}

    def id_input(self) -> str:
        ent = self.spec.entities[self.target]
        return ent["arg"] if self.via == "id" else ent["find"][1]

    def tools(self) -> list[str]:
        ent = self.spec.entities[self.target]
        names = [ent["get"] if self.via == "id" else ent["find"][0]]
        if self.parent():
            names.append(self.parent()["get"])
        if self.kids:
            names.append(self.spec.entities[self.kids]["list"])
        if self.uses("r"):
            names.append(self.spec.rules["tool"])
        for _, calls in [("each", self.each)] + self.outcomes():
            names += [action for action, _ in calls]
        return list(dict.fromkeys(names))

    # schemas

    def input_schema(self) -> dict:
        ent = self.spec.entities[self.target]
        props = {self.id_input(): {"type": "string", "description": f"{ent['label'].capitalize()} id" if self.via == "id" else f"The {ent['label']}'s {ent['find'][1]}"}}
        for name, schema, _ in self.extra:
            props[name] = schema
        if self.topic and self.topic["on"][0] == "input":
            props["message"] = {"type": "string", "description": "The message, verbatim"}
        if self.uses("in", "today"):
            props["today"] = {"type": "string", "description": "Today's date, YYYY-MM-DD"}
        return obj(**props)

    def output_schema(self) -> dict:
        props = {}
        for key, e, kind, desc in self.out:
            if kind == "dec":
                props[key] = {"type": "string", "description": desc, "enum": list(dict.fromkeys(label for label, _ in self.outcomes()))}
            elif kind == "j":
                props[key] = {"type": "string", "description": desc, "enum": list(self.topic["options"]) + ["unclear"]}
            elif kind == "ids":
                props[key] = {"type": "array", "items": {"type": "string"}, "description": desc + ", in any order"}
            else:
                props[key] = {"type": {"int": "integer", "str": "string"}[kind], "description": desc}
        return obj(**props)

    # solver

    def solve(self, w, inp: dict, judge) -> dict:
        spec, ent = self.spec, self.spec.entities[self.target]
        env: dict = {"plan": self, "inp": inp, "k": [], "unsure": False, "j": None, "dec": None}
        if self.via == "id":
            env["t"] = w.call(ent["get"], {ent["arg"]: inp[ent["arg"]]})[ent["env"]]
        else:
            env["t"] = w.call(ent["find"][0], {ent["find"][1]: inp[ent["find"][1]]})[ent["env"]]
        parent = self.parent()
        if parent:
            env["p"] = w.call(parent["get"], {parent["arg"]: env["t"][f"{parent['name']}_id"]})[parent["env"]]
        if self.kids:
            kid = spec.entities[self.kids]
            env["k"] = w.call(kid["list"], {ent["arg"]: env["t"]["id"]})[kid["envs"]]
        if self.uses("r"):
            env["rules"] = w.call(spec.rules["tool"], {})[spec.rules["key"]]
        if self.topic:
            source = self.topic["on"]
            answer = judge(self.topic["question"], inp["message"] if source[0] == "input" else env["t"][source[1]])
            env["unsure"], env["j"] = answer == UNSURE, answer
        label, calls = next(((g[0], g[2]) for g in self.gates if ev(g[1], env)), self.default)
        env["dec"] = label
        output = {key: ev(e, env) for key, e, _, _ in self.out}  # read everything before the first write
        todo = [(a, {k: ev(v, {**env, "x": x}) for k, v in self.call_args(a, args, True).items()}) for x in qualifying(env) for a, args in self.each]
        todo += [(a, {k: ev(v, env) for k, v in self.call_args(a, args).items()}) for a, args in calls]
        for action, args in todo:
            w.call(action, args)
        return output

    # text

    def say(self, action: str, args: dict) -> str:
        act = self.spec.actions[action]
        return act["say"].format(**{k: en(v, self) for k, v in args.items() if k != "@"})

    def do(self, calls: list) -> str:
        return ", then ".join(self.say(a, args) for a, args in calls) if calls else "change nothing"

    def task(self) -> str:
        spec, ent, st = self.spec, self.spec.entities[self.target], self.style
        parts = [self.intro]
        if self.via == "find":
            parts.append(f"Look the {ent['label']} up by {ent['find'][1]} with {ent['find'][0]}.")
        used = sorted({e[1] for top in self.exprs() for e in walk(top) if e[0] == "r"})
        if used:
            one = len(used) == 1
            parts.append((f"Read {', '.join(used)} with {spec.rules['tool']}; never assume {'its value' if one else 'their values'}.",
                          f"{', '.join(used)} {'comes' if one else 'come'} from {spec.rules['tool']} and can change, so read {'it' if one else 'them'} each time.",
                          f"The configured values ({', '.join(used)}) are not fixed: get them from {spec.rules['tool']}.")[st])
        if self.topic:
            source = "the message" if self.topic["on"][0] == "input" else f"the {ent['label']}'s {self.topic['on'][1]}"
            lines = "\n".join(f"- {opt}: {crit}" for opt, (crit, _) in self.topic["options"].items())
            parts.append(f"Read {source} and decide the {self.topic['key']}: {self.topic['question']}\n{lines}")
            keyed = next((key for key, _, kind, _ in self.out if kind == "j"), None)
            parts.append(f"If the text is genuinely ambiguous about the {self.topic['key']} (it fits two of the options equally, or you cannot tell), do not guess: "
                         f"{self.do([self.topic['unclear_call']])}, do nothing else, and report decision 'needs_review'"
                         + (f" with {keyed} 'unclear'." if keyed else ".") + " Otherwise continue.")
        if self.kids:
            kid = spec.entities[self.kids]
            how = f"{a_(kid['label']).capitalize()} qualifies when {en(self.qualifies, self)}." if self.qualifies else f"Every {kid['label']} qualifies."
            parts.append(f"{('Look at', 'Go through', 'Take')[st]} the {kid['plural']} of the {ent['label']} ({kid['list']}). {how}")
        for name, e in self.derive:
            parts.append(f"{name} is {en(e, self)}.")
        if self.each:
            kid = spec.entities[self.kids]
            parts.append(f"For every qualifying {kid['label']}: {self.do([(a, {k: v for k, v in args.items()}) for a, args in self.each])}.")
        if self.gates:
            head = ("Apply these checks in order and stop at the first that fires:", "Work through the following in order; the first that applies decides:",
                    "Rules, first match wins:")[st]
            lines = []
            for i, (label, cond, calls) in enumerate(g for g in self.gates if g[1] != ("unsure",)):
                lines.append((f"{i + 1}. If {en(cond, self)}: {self.do(calls)}; decision '{label}'.", f"- When {en(cond, self)}, {self.do(calls)} and report decision '{label}'.",
                              f"({'abcdefgh'[i]}) {en(cond, self)} -> {self.do(calls)}. Decision '{label}'.")[st])
            label, calls = self.default
            lines.append((f"{len(lines) + 1}. Otherwise: {self.do(calls)}; decision '{label}'.", f"- In every other case, {self.do(calls)} and report decision '{label}'.",
                          f"({'abcdefgh'[len(lines)]}) none of the above -> {self.do(calls)}. Decision '{label}'.")[st])
            parts.append(head + "\n" + "\n".join(lines))
        elif self.default[1]:
            parts.append(f"Then {self.do(self.default[1])}.")
        for key, e, kind, _ in self.out:
            if kind not in ("dec", "j") and not (e[0] == "d" and e[1] == key):
                parts.append(f"Report {key}: {en(e, self)}.")
        return "\n".join(parts)

    # generator

    def gen(self, b: Builder) -> None:
        spec, rng, ent = self.spec, b.rng, self.spec.entities[self.target]
        spec.build(b)
        rows = b.table(ent["table"])
        kid = spec.entities[self.kids] if self.kids else None
        if kid:
            rows = [r for r in rows if any(x[f"{ent['name']}_id"] == r["id"] for x in b.table(kid["table"]))] or rows
        t = rng.choice(rows)
        env: dict = {"plan": self, "t": t, "rules": b.table(spec.rules_table)[0], "unsure": False, "j": None, "dec": None,
                     "k": [x for x in b.table(kid["table"]) if x[f"{ent['name']}_id"] == t["id"]] if kid else []}
        if ent.get("parent"):
            env["p"] = next(r for r in b.table(spec.entities[ent["parent"]]["table"]) if r["id"] == t[f"{ent['parent']}_id"])
        inp = {self.id_input(): t["id"] if self.via == "id" else t[ent["find"][1]]}
        env["inp"] = inp
        for name, _, make in self.extra:
            inp[name] = make(rng, env)
        if self.uses("in", "today"):
            inp["today"] = b.today
        env["inp"] = {**inp, "today": b.today}
        labels: dict = {}
        if self.topic:
            topic, unclear = self.topic, b.borderline()
            option = rng.choice(list(topic["options"]))
            qid = f"{spec.name}.{topic['key']}"
            between, core = bank.draw(b, rng, qid, bank.UNCLEAR, topic["unclear"]) if unclear else ((), bank.draw(b, rng, qid, option, topic["options"][option][1]))
            text = message(rng, core, env.get("p", t).get("name")) if topic.get("wrap", True) else core
            if topic["on"][0] == "input":
                inp["message"] = text
            else:
                t[topic["on"][1]] = text
            b.unsure(topic["question"], text, between) if unclear else b.label(topic["question"], text, option)
            labels[(topic["question"], text)] = UNSURE if unclear else option
        self.stage(b, env)
        b.inputs = inp
        scratch = World(spec.app, copy.deepcopy(b.tables), b.today)
        before = scratch.snapshot()
        output = self.solve(scratch, inp, lambda q, text: labels[(q, text)])
        delta = diff_snapshots(before, scratch.snapshot())
        for table, row_id, fields in delta["changed"]:
            b.expect_update(table, row_id, **{k: new for k, (_, new) in fields.items()})
        free = {table: [f for f, v in fields.items() if isinstance(v, str) and v.startswith("$") and act["params"].get(v[1:]) == "str"]
                for act in spec.actions.values() if act.get("insert") for table, _, fields in [act["insert"]]}
        for table, row in delta["added"]:
            b.expect_insert(table, nonempty=tuple(free.get(table, ())), **{k: v for k, v in row.items() if k != "id" and k not in free.get(table, ())})
        b.output = {key: Unordered(output[key]) if kind == "ids" else output[key] for key, _, kind, _ in self.out}
        decision = next((g[0] for g in self.gates if ev(g[1], {**env, "unsure": UNSURE in labels.values(), "j": next(iter(labels.values()), None)})), self.default[0])
        count = len(qualifying(env)) if kid else None
        b.case = "unclear" if UNSURE in labels.values() else decision if self.gates else f"{min(count, 3)}{'+' if count >= 3 else ''}_qualifying"
        if self.gates and kid and decision == self.default[0]:
            b.case += f"_{min(count, 2)}"
        who = inp[self.id_input()]
        b.ask = rng.choice((f"{self.title} for {who}.", f"Next in the queue: {who}. {self.title}.", f"Please handle {who}: {self.title[0].lower()}{self.title[1:]}."))

    def stage(self, b: Builder, env: dict) -> None:
        """Move the fields the checks read to either side of their thresholds, edges included, so every branch occurs."""
        rng, spec = b.rng, self.spec
        real = [g for g in self.gates if g[1] != ("unsure",)]
        tests = [(g[1], None, 1 / (len(real) + 1 - i)) for i, g in enumerate(real)]  # every outcome about equally often
        if self.qualifies:
            parts = sum(1 for e in walk(self.qualifies) if e[0] != "and" and (e[0] in CMP or e[0] in ("in_", "nin", "has", "lacks")))
            tests.append((self.qualifies, "x", 0.55 ** (1 / max(1, parts))))
        rng.shuffle(tests)  # two checks on one field: either may be the one that places it
        for top, scope, p in tests:
            for e in walk(self.expand(top)):
                rows = env["k"] if scope == "x" else [None]
                for x in rows:
                    here = {**env, "x": x} if x is not None else env
                    try:
                        self._stage_one(b, e, here, p)
                    except (KeyError, TypeError):
                        pass  # the other side is not known yet (an aggregate, a judgment): leave it to chance
        best = next((e for top in self.exprs() for e in walk(top) if e[0] == "best"), None)
        ranked = sorted(qualifying(env), key=lambda x: x["id"]) if best else []
        if len(ranked) >= 2 and rng.random() < 0.4:  # a tie on the first key, so the tie-break matters
            a, c = rng.sample(ranked, 2)
            c[best[1][0][0]] = a[best[1][0][0]]

    def expand(self, e):
        """e with every derived name replaced by its expression."""
        if not isinstance(e, tuple):
            return e
        if e[0] == "d":
            return self.expand(self.derived[e[1]])
        return tuple(self.expand(part) for part in e)

    def _stage_one(self, b: Builder, e: tuple, env: dict, p: float) -> None:
        rng, k = b.rng, e[0]

        def cell(side):
            if side[0] == "f" and side[1] in env and isinstance(env[side[1]], dict):
                return env[side[1]], side[2]
            return None

        def kind_of(row, name):
            for ent in self.spec.entities.values():
                if row in b.table(ent["table"]):
                    return ent["fields"].get(name)
            return None

        if k in ("in_", "nin") and cell(e[1]):
            row, name = cell(e[1])
            options = kind_of(row, name)[1]
            inside = (rng.random() < p) == (k == "in_")
            pool = [o for o in options if (o in e[2]) == inside] or list(options)
            row[name] = rng.choice(pool)
        elif k in ("has", "lacks") and cell(e[1]):
            row, name = cell(e[1])
            row[name] = [v for v in row[name] if v != e[2]] + ([e[2]] if (rng.random() < p) == (k == "has") else [])
        elif k in CMP:
            op, a, c = k, e[1], e[2]
            if not (cell(a) or (a[0] == "days" and (cell(a[1]) or cell(a[2])))):
                op, a, c = FLIP[k], e[2], e[1]
            want = rng.random() < p
            if cell(a):
                row, name = cell(a)
                kind, other = kind_of(row, name), ev(c, env)
                if kind[0] in ("enum", "bool", "word"):
                    options = [True, False] if kind[0] == "bool" else list(kind[1])
                    row[name] = rng.choice([o for o in options if CMP[op][0](o, other) == want] or options)
                elif kind[0] == "date":
                    row[name] = add_days(other, self._offset(rng, op, want, 20))
                else:
                    value = other + self._offset(rng, op, want, max(3, other // 2))
                    if value < 0:  # no negative amounts: mirror it if that keeps the intended truth, else sit on zero
                        value = -value if CMP[op][0](-value, other) == want else 0
                    row[name] = value
            elif a[0] == "days" and (cell(a[1]) or cell(a[2])):
                other = ev(c, env)
                n = max(0, other + self._offset(rng, op, want, max(3, other)))
                if cell(a[1]):
                    row, name = cell(a[1])
                    row[name] = add_days(ev(a[2], env), -n)
                else:
                    row, name = cell(a[2])
                    row[name] = add_days(ev(a[1], env), n)
            elif "x" not in env:
                self._search(b, e, env, want)

    def _search(self, b: Builder, e: tuple, env: dict, want: bool) -> None:
        """Neither side is a plain field (a sum, a percentage, a product): try values of one number it depends on."""
        rng = b.rng
        cells = [(env[part[1]], part[2]) for part in walk(e) if part[0] == "f" and part[1] in ("t", "p") and part[1] in env]
        cells += [(row, part[1]) for part in walk(e) if part[0] in ("sum",) for row in qualifying(env)]
        kinds = {ent["table"]: ent["fields"] for ent in self.spec.entities.values()}
        numeric = []
        for row, name in cells:
            kind = next((fields.get(name) for table, fields in kinds.items() if any(r is row for r in b.table(table))), None)
            if kind and kind[0] in ("cents", "int"):
                numeric.append((row, name, kind))
        if not numeric or ev(e, env) == want:
            return
        row, name, kind = rng.choice(numeric)
        step = kind[3] if len(kind) > 3 else 1
        before = row[name]
        for _ in range(24):
            row[name] = rng.randrange(kind[1], kind[2] * 3 + 1) * step if rng.random() < 0.3 else rng.randrange(kind[1], kind[2] + 1) * step
            if ev(e, env) == want:
                return
        row[name] = before

    @staticmethod
    def _offset(rng, op: str, want: bool, spread: int) -> int:
        """A distance from the threshold that makes `value op threshold` come out as `want`; the exact edge is common."""
        truth = {d: CMP[op][0](d, 0) for d in (-1, 0, 1)}
        sides = [d for d in (-1, 0, 1) if truth[d] == want]
        d = rng.choice(sides)
        if d == 0 or rng.random() < 0.35:
            return d  # at the edge, or one step from it
        return d * rng.randint(1, max(1, spread))

    # workflow

    def workflow(self, family_id: str, tools: dict[str, Tool]) -> dict:
        spec, ent = self.spec, self.spec.entities[self.target]
        schemas: dict = {"Input": self.input_schema(), "Output": self.output_schema()}

        def call(label, tool, args, to):
            schemas[f"R_{tool}"] = copy.deepcopy(tools[tool].returns)
            return {"node": "call", "label": label, "via": "tool", "tool": tool, "args": args, "out": f"R_{tool}", "as": to, "deadline_s": 10}

        steps = [call(f"read {ent['label']}", ent["get"], {ent["arg"]: f"{{{ent['arg']}}}"}, "t") if self.via == "id"
                 else call(f"find {ent['label']}", ent["find"][0], {ent["find"][1]: f"{{{ent['find'][1]}}}"}, "t")]
        parent = self.parent()
        if parent:
            steps.append(call(f"read {parent['label']}", parent["get"], {parent["arg"]: f"{{t.{ent['env']}.{parent['name']}_id}}"}, "p"))
        if self.kids:
            kid = spec.entities[self.kids]
            steps.append(call(f"list {kid['plural']}", kid["list"], {ent["arg"]: f"{{t.{ent['env']}.id}}"}, "k"))
        if self.uses("r"):
            steps.append(call("read rules", spec.rules["tool"], {}, "rules"))
        lines = []
        if self.topic:
            topic, source = self.topic, self.topic["on"]
            schemas["Question"] = obj(**{topic["key"]: {"type": "string", "enum": list(topic["options"]),
                                                        "description": topic["question"] + " " + "; ".join(f"{o}: {c}" for o, (c, _) in topic["options"].items())}})
            steps.append({"node": "judge", "label": f"decide the {topic['key']}", "out": "Question", "as": "jq",
                          "state": {"text": "{message}" if source[0] == "input" else f"{{t.{ent['env']}.{source[1]}}}"}})
            lines.append(f"const U = s['jq$answers'].confidence.{topic['key']} < 0.7;")
        if any(e[0] == "days" for top in self.exprs() for e in walk(top)):
            lines.append(DAYNUM)
        if self.kids:
            kid = spec.entities[self.kids]
            lines.append(f"const Q = s.k.{kid['envs']}" + (f".filter(x => {js(self.qualifies, self)});" if self.qualifies else ";"))
        lines += [f"const {name} = {js(e, self)};" for name, e in self.derive]
        decision = "".join(f"{js(cond, self)} ? {json.dumps(label)} : " for label, cond, _ in self.gates) + json.dumps(self.default[0])
        lines.append(f"const decision = {decision};")
        fields = ["decision"]

        def args_for(tag: str, action: str, args: dict, in_each: bool = False) -> tuple[dict, list[str]]:
            placed, computed = {}, []
            for i, (name, e) in enumerate(self.call_args(action, args, in_each).items()):
                if e[0] == "c":
                    placed[name] = e[1]
                else:
                    key = f"{tag}_{name}"
                    placed[name] = f"{{item.{key}}}" if in_each else f"{{plan.{key}}}"
                    computed.append(f"{key}: {js(e, self)}")
            return placed, computed

        each_calls = []
        if self.each:
            item_fields = ["id: x.id"]
            for i, (action, args) in enumerate(self.each):
                placed, computed = args_for(f"e{i}", action, args, True)
                item_fields += computed
                each_calls.append(call(action.replace("_", " "), action, placed, f"w{i}"))
            fields.append(f"items: Q.map(x => ({{ {', '.join(item_fields)} }}))")
        branches = {}
        for n, (label, calls) in enumerate(self.outcomes()):
            body = []
            for i, (action, args) in enumerate(calls):
                placed, computed = args_for(f"g{n}_{i}", action, args)
                fields += computed
                body.append(call(action.replace("_", " "), action, placed, f"r{i}"))
            if label not in branches or body:
                branches[label] = body
        fields.append("out: { " + ", ".join(f"{key}: {js(e, self)}" for key, e, _, _ in self.out) + " }")
        lines.append("return { " + ", ".join(fields) + " };")
        steps.append({"node": "code", "label": "plan", "code": "s => { " + " ".join(lines) + " }", "as": "plan"})
        if each_calls:
            body = each_calls[0] if len(each_calls) == 1 else {"node": "chain", "steps": each_calls}
            steps.append({"node": "map", "label": f"each qualifying {spec.entities[self.kids]['label']}", "itemsPath": "plan.items", "body": body,
                          "as": "done", "maxConcurrency": 1, "resultPath": "item.id"})
        nothing = {"node": "code", "label": "nothing to write", "code": "s => ({})"}
        if len(branches) == 1:
            steps += next(iter(branches.values()))
        elif any(branches.values()):
            steps.append({"node": "route", "label": "act", "valuePath": "plan.decision", "branches": {
                label: {"body": nothing if not body else body[0] if len(body) == 1 else {"node": "chain", "steps": body}} for label, body in branches.items()}})
        steps.append({"node": "code", "label": "result", "code": "s => s.plan.out", "as": "result"})
        return {"v": 2, "name": family_id.replace(".", "-").replace("_", "-"), "schemas": schemas, "input": {"schemaId": "Input"},
                "output": {"schemaId": "Output", "path": "result"}, "root": {"node": "chain", "steps": steps}}


# --- families ------------------------------------------------------------------------------------------------


@dataclass
class ComposedFamily(Family):
    plan: Plan | None = None

    @property
    def id(self) -> str:
        return f"gen.{self.app}.{self.name}"

    @property
    def text_template(self) -> str:
        """The task text as the engine renders it. `task` is always this string."""
        return self.task

    @property
    def task_paraphrase(self) -> str | None:
        """An open model's rewording of `task` (see `paraphrase.py`), or None when there is no current one."""
        from . import paraphrase
        return paraphrase.lookup(self.id, self.task)

    def workflow(self) -> dict:
        """The AgentRun workflow for this family, emitted from the same plan as the solver and the task text."""
        return self.plan.workflow(self.id, self.app_ref.tools)

    def script(self, gate: str = "unclear", threshold: float = 0.7) -> str:
        """The task as a workflow-mode script, written from the plan (see `script.py`). `gate` is how an unclear text
        is caught: an "unclear" label among the criteria, or "confidence" below `threshold`."""
        from .script import script
        return script(self.plan, gate, threshold)


def family(plan: Plan) -> ComposedFamily:
    spec = plan.spec
    needs = plan.tools()
    order = random.Random(f"{spec.name}.{plan.name}")
    spare = [n for n, t in spec.app.tools.items() if n not in needs]
    writes = [n for n in spare if spec.app.tools[n].effect == "write"]
    distractors = order.sample(writes, min(2, len(writes)))
    distractors += order.sample([n for n in spare if n not in distractors], min(2, len(spare) - len(distractors)))
    skills = (["judgment", "escalate"] if plan.topic else []) + (["loop"] if plan.each else []) + (["join"] if plan.kids or plan.parent() else ["lookup"]) \
        + (["policy"] if plan.gates else []) + (["arithmetic"] if plan.derive or plan.uses("sum") or plan.uses("days") else [])
    return ComposedFamily(
        app_ref=spec.app, name=plan.name, split="train", title=plan.title, task=plan.task(), needs=needs, distractors=distractors,
        input_schema=plan.input_schema(), output_schema=plan.output_schema(), gen=plan.gen, solver=plan.solve,
        questions={plan.topic["key"]: {"question": plan.topic["question"], "type": "choice", "options": list(plan.topic["options"]),
                                       "text": "the message" if plan.topic["on"][0] == "input" else f"the record's {plan.topic['on'][1]} field"}} if plan.topic else {},
        skills=skills, hard="Composed from a declared procedure; see halo_worlds.compose.", plan=plan)


def variants(spec: Spec, proc: dict, limit: int = 12) -> list[Plan]:
    """Every choice of optional checks, filters and outputs a procedure allows, up to `limit`, each as a Plan."""
    def subsets(items, lo, hi, must=()):
        picked = []
        for n in range(lo, min(hi, len(items)) + 1):
            for combo in itertools.combinations(range(len(items)), n):
                chosen = [items[i] for i in combo]
                if all(any(c[0] == m for c in chosen) for m in must):
                    picked.append(chosen)
        return picked or [[]]

    checks = subsets(proc.get("checks", []), *proc.get("pick", (1, 3)), must=proc.get("must", ()))
    preds = subsets(proc.get("preds", []), *proc.get("pick_preds", (1, 2)), must=proc.get("must_preds", ()))
    outs = subsets(proc.get("outs", []), *proc.get("pick_outs", (2, 3))) if proc.get("outs") else [[]]
    combos = list(itertools.product(checks, preds, outs))
    order = random.Random(f"{spec.name}.{proc['name']}")
    order.shuffle(combos)

    def tags_of(combo):
        gates, pred, out = combo
        return [g[0] for g in gates] + [p[0] for p in pred] + [o[0] for o in out]

    kept, covered = [], set()
    while len(kept) < min(limit, len(combos)):  # first the variants that show a part no kept variant shows yet
        best = max((c for c in combos if c not in kept), key=lambda c: len(set(tags_of(c)) - covered))
        kept.append(best)
        covered |= set(tags_of(best))
    plans = []
    for gates, pred, out in kept:
        tags = tags_of((gates, pred, out))
        name = proc["name"] + ("__" + "-".join(tags) if tags and len(combos) > 1 else "")
        qualifies = None
        for _, e in pred:
            qualifies = e if qualifies is None else ("and", qualifies, e)
        plans.append(Plan(
            spec=spec, name=name, title=proc["title"], intro=proc["intro"], target=proc["target"], via=proc.get("via", "id"), kids=proc.get("kids"),
            topic={**spec.topics[proc["topic"]], "unclear_call": proc["unclear"]} if proc.get("topic") else None, qualifies=qualifies,
            derive=list(proc.get("derive", [])), each=list(proc.get("each", [])), gates=[(g[0], g[1], g[2]) for g in gates],
            default=proc.get("default", ("done", [])), out=list(proc.get("out", [])) + list(out), extra=list(proc.get("extra", [])),
            style=int(hashlib.sha256(name.encode()).hexdigest(), 16) % 3))
    return plans
