"""A composed family as a script in the workflow-mode dialect, written from its plan.

The script is the program a person would write for the task: read the record, settle the judgment and hand an unclear
text over before anything else is read, read what is left together, then one `if` per rule with an early return.
It is not derived from `Plan.workflow()`: both come from the plan, and the compiler lowers the script to a
workflow of its own.

    script(plan)                       an "unclear" label among the classify criteria (the default)
    script(plan, gate="confidence")    no extra label: a choice below `threshold` confidence is handed over

Globals the script relies on are the dialect's: `input`, `tools`, `models`, `JUDGE` and `dates`.
"""
from __future__ import annotations

import json

from .engine import CMP, Plan, walk

UNCLEAR = "The text does not settle it: it fits two of the answers equally well, or what would decide it is missing."
RESERVED = {"item", "item_index", "result", "input", "tools", "models", "dates", "read", "JUDGE"}
NUMERIC = {"cents", "int"}
WIDTH = 118


def lit(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def key(name: str) -> str:
    return name if name.isidentifier() else lit(name)


def record(pairs: list[tuple[str, str]], indent: str = "") -> str:
    """An object literal on one line when it fits, else one property per line. `a: a` is written `a`."""
    parts = [k if key(k) == v else f"{key(k)}: {v}" for k, v in pairs]
    flat = "{ " + ", ".join(parts) + " }" if parts else "{}"
    if len(indent) + len(flat) <= WIDTH - 10 and "\n" not in flat:
        return flat
    return "{\n" + "".join(f"{indent}  {p},\n" for p in parts) + indent + "}"


class Writer:
    def __init__(self, plan: Plan, gate: str = "unclear", threshold: float = 0.7):
        assert gate in ("unclear", "confidence"), gate
        self.plan, self.spec, self.gate, self.threshold = plan, plan.spec, gate, threshold
        ent = self.spec.entities[plan.target]
        taken = RESERVED | set(plan.input_schema()["properties"]) | {name for name, _ in plan.derive}
        self.names: dict[str, str] = {}

        def name(role: str, wanted: str, fallback: str) -> str:
            chosen = wanted if wanted not in taken else fallback
            assert chosen not in taken, (plan.name, role, chosen)
            taken.add(chosen)
            self.names[role] = chosen
            return chosen

        self.t_key = ent["env"]
        placed = [e for _, calls in plan.outcomes() for action, args in calls for e in plan.call_args(action, args).values()]
        reads_target = plan.via != "id" or bool(plan.parent()) or bool(plan.topic and plan.topic["on"][0] != "input") or any(
            e[0] == "f" and e[1] == "t" and e[2] != "id" for top in list(plan.exprs()) + placed for e in walk(plan.expand(top)))
        if reads_target:
            name("t", ent["env"], "record")
        if plan.parent():
            self.p_key = plan.parent()["env"]
            name("p", self.p_key, "owner")
        if plan.kids:
            kid = self.spec.entities[plan.kids]
            self.k_key = kid["envs"]
            name("k", self.k_key, "rows")
            single = self.k_key[:-1] if self.k_key.endswith("s") else "row"
            name("x", single, "row" if "row" not in taken else "entry")
            name("q", "qualifying", "matching")
            name("acc", "sum", "acc")
        if plan.uses("r"):
            self.r_key = self.spec.rules["key"]
            name("r", self.r_key, "rules")
        if plan.topic:
            name("j", plan.topic["key"], "answer")
        self.ranked: dict[tuple, str] = {}
        for e in (part for top in plan.exprs() for part in walk(plan.expand(top)) if part[0] == "best"):
            if e[1:2] and tuple(map(tuple, e[1])) not in self.ranked:
                first = e[1][0][0].removesuffix("_cents").removesuffix("_on")
                wanted = "by" + "".join(w.capitalize() for w in first.split("_"))
                self.ranked[tuple(map(tuple, e[1]))] = name(f"best{len(self.ranked)}", wanted, f"ranked{len(self.ranked) + 1}")
        self.needs_cmp = False

    # --- expressions ---

    def x(self, e, label: str | None = None, outer: int = 0) -> str:
        """JavaScript for an expression. `label` is the decision of the branch it is written in, when there is one;
        `outer` is the binding strength of the operator around it, so parentheses appear only where they are needed."""
        plan, n, k = self.plan, self.names, e[0]

        def op(strength: int, text: str) -> str:
            return f"({text})" if strength < outer else text

        if k == "c":
            return lit(e[1])
        if k == "in":
            return f"input.{e[1]}"
        if k == "f":
            if e[1] == "t" and "t" not in n:  # the record itself is never read: its id is the one that was given
                assert e[2] == "id", (plan.name, e)
                return f"input.{self.spec.entities[plan.target]['arg']}"
            return f"{n[e[1]]}.{e[2]}"
        if k == "r":
            return f"{n['r']}.{e[1]}"
        if k == "d":
            return e[1]
        if k == "j":
            return lit("unclear") if label == "needs_review" and plan.topic else n["j"]
        if k == "dec":
            assert label is not None, plan.name
            return lit(label)
        if k == "when":
            assert label is not None, plan.name
            return self.x(e[2] if label in e[1] else e[3], label, outer)
        if k == "or":
            return op(1, f"{self.x(e[1], label, 1)} || {self.x(e[2], label, 1)}")
        if k == "and":
            return op(2, f"{self.x(e[1], label, 2)} && {self.x(e[2], label, 2)}")
        if k in ("==", "!=") and e[2][0] == "c" and isinstance(e[2][1], bool):
            return self.x(e[1], label, 9) if e[2][1] == (k == "==") else f"!{self.x(e[1], label, 9)}"
        if k in CMP:
            return op(3, f"{self.x(e[1], label, 4)} {CMP[k][1]} {self.x(e[2], label, 4)}")
        if k in ("+", "-"):
            return op(4, f"{self.x(e[1], label, 4)} {k} {self.x(e[2], label, 5)}")
        if k == "*":
            return op(5, f"{self.x(e[1], label, 5)} * {self.x(e[2], label, 6)}")
        if k in ("min", "max"):
            return f"Math.{k}({self.x(e[1], label)}, {self.x(e[2], label)})"
        if k == "pct":
            return f"Math.floor(({self.x(e[1], label, 5)} * {self.x(e[2], label, 6)}) / 100)"
        if k in ("in_", "nin"):
            return f"{'' if k == 'in_' else '!'}{lit(list(e[2]))}.includes({self.x(e[1], label)})"
        if k in ("has", "lacks"):
            return f"{'' if k == 'has' else '!'}{self.x(e[1], label, 9)}.includes({lit(e[2])})"
        if k == "days":
            return f"dates.daysBetween({self.x(e[1], label)}, {self.x(e[2], label)})"
        q = n["q"]
        if k == "count":
            return f"{q}.length"
        if k == "sum":
            return f"{q}.reduce(({n['acc']}, {n['x']}) => {n['acc']} + {n['x']}.{e[1]}, 0)"
        if k == "ids":
            return f"{q}.map(({n['x']}) => {n['x']}.id)"
        if k == "best":
            ranked = self.ranked[tuple(map(tuple, e[1]))]
            return op(0 if outer else 9, f"{ranked}.length > 0 ? {ranked}[0].{e[2]} : {lit(e[3])}")
        raise ValueError(f"unknown expression {e!r}")

    def needs(self, exprs) -> set[str]:
        """Which reads and names these expressions depend on: p, k, r, and derived names (followed through)."""
        plan, out = self.plan, set()
        todo = [part for e in exprs for part in walk(e)]
        while todo:
            e = todo.pop()
            if e[0] == "f" and e[1] in ("p", "x"):
                out.add("p" if e[1] == "p" else "k")
            elif e[0] == "r":
                out.add("r")
            elif e[0] in ("count", "sum", "ids", "best"):
                out.add("k")
                if plan.qualifies:
                    todo += list(walk(plan.qualifies))
            elif e[0] == "d" and ("d", e[1]) not in out:
                out.add(("d", e[1]))
                todo += list(walk(plan.derived[e[1]]))
        return out

    # --- statements ---

    def call(self, action: str, args: dict, in_each: bool, label: str | None, indent: str) -> str:
        pairs = [(name, self.x(e, label)) for name, e in self.plan.call_args(action, args, in_each).items()]
        if in_each:
            pairs = [(name, f"{self.names['x']}.id" if e == ("f", "x", "id") else text)
                     for (name, text), e in zip(pairs, self.plan.call_args(action, args, True).values())]
        return f"{indent}await tools.{action}({record(pairs, indent)});"

    def returns(self, label: str, indent: str) -> str:
        return f"{indent}return {record([(k, self.x(e, label)) for k, e, _, _ in self.plan.out], indent)};"

    def read(self, role: str) -> tuple[str, str]:
        """(the name bound, the tool call) for one read."""
        plan, spec, n = self.plan, self.spec, self.names
        ent = spec.entities[plan.target]
        bind = lambda k, name: f"{{ {k} }}" if k == name else f"{{ {k}: {name} }}"  # noqa: E731
        if role == "t":
            arg = ent["arg"] if plan.via == "id" else ent["find"][1]
            return bind(self.t_key, n["t"]), f"tools.{ent['get'] if plan.via == 'id' else ent['find'][0]}({{ {arg}: input.{arg} }})"
        if role == "p":
            parent = plan.parent()
            return bind(self.p_key, n["p"]), f"tools.{parent['get']}({{ {parent['arg']}: {n['t']}.{parent['name']}_id }})"
        if role == "k":
            kid = spec.entities[plan.kids]
            source = f"input.{ent['arg']}" if plan.via == "id" and "t" not in self.done else f"{n['t']}.id"
            return bind(self.k_key, n["k"]), f"tools.{kid['list']}({{ {ent['arg']}: {source} }})"
        return bind(self.r_key, n["r"]), f"tools.{spec.rules['tool']}({{}})"

    def reads(self, roles: list[str]) -> list[str]:
        roles = [r for r in roles if r not in self.done]
        if not roles:
            return []
        pairs = [self.read(r) for r in roles]
        self.done |= set(roles)
        if len(pairs) == 1:
            return [f"const {pairs[0][0]} = await {pairs[0][1]};"]
        return [f"const [{', '.join(b for b, _ in pairs)}] = await Promise.all([", *[f"  {c}," for _, c in pairs], "]);"]

    def locals_for(self, wanted: set) -> list[str]:
        """The qualifying rows, rankings and derived values in `wanted` that are not declared yet, in dependency order."""
        plan, n, lines = self.plan, self.names, []
        if "k" in wanted and "q" not in self.done:
            self.done.add("q")
            if plan.qualifies:
                line = f"const {n['q']} = {n['k']}.filter(({n['x']}) => {self.x(plan.qualifies)});"
                if len(line) > WIDTH and plan.qualifies[0] == "and":
                    terms, e = [], plan.qualifies
                    while e[0] == "and":
                        terms.insert(0, e[2])
                        e = e[1]
                    terms.insert(0, e)
                    line = f"const {n['q']} = {n['k']}" + "".join(f"\n  .filter(({n['x']}) => {self.x(t)})" for t in terms) + ";"
                lines.append(line)
            else:
                n["q"] = n["k"]
            for keys, ranked in self.ranked.items():
                kid = self.spec.entities[plan.kids]
                terms = []
                for f, way in keys:
                    a, b = ("a", "b") if way == "asc" else ("b", "a")
                    if kid["fields"][f][0] in NUMERIC:
                        terms.append(f"{a}.{f} - {b}.{f}")
                    else:
                        self.needs_cmp = True
                        terms.append(f"order({a}.{f}, {b}.{f})")
                self.needs_cmp = True
                terms.append("order(a.id, b.id)")
                lines.append(f"const {ranked} = [...{n['q']}].sort((a, b) => {' || '.join(terms)});")
        for name, e in plan.derive:
            if ("d", name) in wanted and name not in self.done:
                self.done.add(name)
                lines.append(f"const {name} = {self.x(e)};")
        return lines

    def prepare(self, exprs) -> list[str]:
        """Reads and locals these expressions need and the script does not have yet."""
        wanted = self.needs(exprs)
        return self.reads([r for r in ("p", "k", "r") if r in wanted]) + self.locals_for(wanted)

    def classify(self) -> list[str]:
        plan, n, topic = self.plan, self.names, self.plan.topic
        source = topic["on"]
        state = ("message", "input.message") if source[0] == "input" else (source[1], f"{n['t']}.{source[1]}")
        criteria = [(o, lit(c)) for o, (c, _) in topic["options"].items()] + ([("unclear", lit(UNCLEAR))] if self.gate == "unclear" else [])
        lines = ["const read = await models.classify(JUDGE, {", f"  state: {{ {state[0]}: {state[1]} }},", "  questions: {", f"    {key(topic['key'])}: {{",
                 '      type: "choice",', f"      instructions: {lit(topic['question'])},", "      criteria: {",
                 *[f"        {key(o)}: {c}," for o, c in criteria], "      },", "    },", "  },", "});"]
        answer = f"read.answers.{topic['key']}"
        if self.gate == "unclear":
            return lines + [f"const {n['j']} = {answer}.choice;"]
        return lines + [f"const {{ choice: {n['j']}, confidence }} = {answer};"]

    def branch(self, label: str, cond: str | None, calls: list, indent: str = "") -> list[str]:
        inner = indent + ("  " if cond else "")
        body = [self.call(a, args, False, label, inner) for a, args in calls] + [self.returns(label, inner)]
        if not cond:
            return body
        if not calls and "\n" not in body[0] and len(f"if ({cond}) {body[0].strip()}") <= WIDTH:
            return [f"{indent}if ({cond}) {body[0].strip()}"]
        return [f"{indent}if ({cond}) {{", *body, f"{indent}}}"]

    def script(self) -> str:
        plan = self.plan
        self.done: set[str] = set()
        parallel_first = plan.via == "id" and not plan.topic and not plan.parent() and (plan.kids or plan.uses("r"))
        target = ["t"] if "t" in self.names else []
        out: list[str] = []
        if parallel_first:  # nothing waits on the record's own fields: read everything together
            out += self.reads(target + (["k"] if plan.kids else []) + (["r"] if plan.uses("r") else []))
        else:
            out += self.reads(target)
        gates = list(plan.gates)
        if plan.topic:
            _, _, calls = gates.pop(0)
            mine = [e for action, args in calls for e in plan.call_args(action, args).values()]
            mine += [e for _, e, _, _ in plan.out]
            early = [e for e in mine if not any(part[0] == "j" for part in walk(plan.expand(e)))]
            out += self.classify()
            cond = f"{self.names['j']} === \"unclear\"" if self.gate == "unclear" else f"confidence < {self.threshold}"
            before = self.prepare(self._resolved(early, "needs_review"))
            out += before + self.branch("needs_review", cond, calls) + [""]
        everything = [g[1] for g in gates] + [e for _, calls in [(g[0], g[2]) for g in gates] + [plan.default] for _, args in calls for e in args.values()]
        everything += [e for _, args in plan.each for e in args.values()] + ([plan.qualifies] if plan.qualifies and plan.kids else [])
        labels = [g[0] for g in gates] + [plan.default[0]]
        everything += [r for label in labels for r in self._resolved([e for _, e, _, _ in plan.out], label)]
        if plan.kids:
            everything.append(("count",))
        out += self.prepare(everything)
        if plan.each:
            x = self.names["x"]
            out += ["", f"for (const {x} of {self.names['q']}) {{", *[self.call(a, args, True, None, "  ") for a, args in plan.each], "}"]
        for label, cond, calls in gates:
            out += self.branch(label, self.x(cond, label), calls)
        out += self.branch(plan.default[0], None, plan.default[1])
        if self.needs_cmp:
            at = next(i for i, line in enumerate(out) if "order(" in line)
            out.insert(at, "const order = (a, b) => (a < b ? -1 : a > b ? 1 : 0);")
        while out and not out[-1]:
            out.pop()
        return "\n".join(out) + "\n"

    def _resolved(self, exprs, label: str) -> list:
        """The expressions as they read in the branch `label`: `when` picks its side, the decision is a constant."""
        def pick(e):
            if not isinstance(e, tuple):
                return e
            if e[0] == "when":
                return pick(e[2] if label in e[1] else e[3])
            if e[0] == "dec":
                return ("c", label)
            return tuple(pick(p) for p in e)
        return [pick(e) for e in exprs]


def script(plan: Plan, gate: str = "unclear", threshold: float = 0.7) -> str:
    return Writer(plan, gate, threshold).script()
