"""Census of the constructs in python-mode programs, to size what a workflow-mode compiler has to lower.

    python -m halo_env.census results/ [more dirs or trajectory files] --out ../results/census

Reads every ``*.trajectories.jsonl[.gz]`` whose meta line says ``mode: python``, parses each episode's program with
``ast`` and counts, per program and overall: early return, if / elif / else, for loops, while, try/except, helper
defs, comprehensions, date arithmetic, string formatting, ``call`` and ``judge`` inside loops, judge results in
conditions or arithmetic, sorting / min / max and accumulators. It also flags the patterns the workflow-mode
lowering rules (WORKFLOW-MODE.md) refuse or have to restructure: an effect (``call`` / ``judge``) inside a while
loop, a try block, a helper, a comprehension or a lambda; break, continue or return inside a loop with an effect;
state carried across a loop's effects; an effect in a conditional expression or a short-circuit operand; dates
outside the ``dates`` prelude; and Python semantics a JS port must restate (``round``, ``//``, ``%``, Decimal).

Passing means solved by the eval's definition: the target instance passed. ``generalizes`` adds every unseen
instance passing. A script over trajectories, not an eval: no model, no worlds.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# (key, row label, section). Sections: "construct" (what the lead asked to count), "hard" (what lowering refuses or
# restructures), "semantics" (Python behavior a JS script has to state differently).
CONSTRUCTS: list[tuple[str, str]] = [
    ("early_return", "early return (a return with more of run after it)"),
    ("if", "if"),
    ("elif", "elif chain"),
    ("else", "else"),
    ("for", "for loop"),
    ("for_over_list", "for over a list (not range)"),
    ("while", "while loop"),
    ("try", "try/except"),
    ("helper_def", "helper def"),
    ("lambda", "lambda"),
    ("comprehension", "comprehension or generator"),
    ("date_arithmetic", "date arithmetic"),
    ("string_formatting", "string formatting (f-string, format, %, concatenation)"),
    ("call_in_loop", "call() inside a loop"),
    ("judge_in_loop", "judge() inside a loop"),
    ("judge_in_condition", "judge() result in a condition"),
    ("judge_in_arithmetic", "judge() result in arithmetic"),
    ("sort_min_max", "sorted / sort / min / max"),
    ("accumulator", "accumulator (+=, append, dict item set in a loop)"),
    ("judge_unclear_option", "judge() offered an unclear-style answer"),
]
HARD: list[tuple[str, str]] = [
    ("effect_in_while", "effect inside a while loop (refused)"),
    ("effect_in_try", "effect inside a try block (refused in v0)"),
    ("effect_in_helper", "effect inside a helper def (inlined when not recursive)"),
    ("effect_in_comprehension", "effect inside a comprehension (lowers to map)"),
    ("effect_in_lambda", "effect inside a lambda"),
    ("loop_break_with_effect", "break or return in a loop with an effect (each has no early exit)"),
    ("loop_continue_with_effect", "continue in a loop with an effect (allowed in a pure region)"),
    ("loop_carried_state", "state read and written across a loop's effects"),
    ("nested_effect_loops", "a loop with an effect inside another loop (map in map)"),
    ("effect_in_expression_branch", "effect in a conditional expression or and/or operand"),
    ("recursion", "recursion"),
    ("raise", "raise (fails the run)"),
    ("date_outside_prelude", "date work outside dates.* (now/today, times, months, strftime)"),
]
SEMANTICS: list[tuple[str, str]] = [
    ("round", "round() (Python rounds half to even)"),
    ("floor_div_or_mod", "// or % on numbers (floor semantics)"),
    ("decimal_fraction", "Decimal or Fraction"),
    ("collections", "collections (Counter, defaultdict)"),
]
ALL_KEYS = [k for k, _ in CONSTRUCTS + HARD + SEMANTICS]
# What the WORKFLOW-MODE.md v0 contract refuses (or gives no lowering), of the HARD patterns, as of 12-01 evening:
# helpers with effects are inlined, continue in a pure region and nested effectful loops lower, so those are allowed.
# A Python proxy for Q2: the model's JS would be written differently, so this bounds the subset tax, it doesn't measure it.
V0_REFUSED = ("effect_in_while", "effect_in_try", "effect_in_lambda", "loop_break_with_effect", "loop_carried_state",
              "effect_in_expression_branch", "recursion", "date_outside_prelude")  # fmt: skip

UNCLEAR_WORDS = ("unclear", "unsure", "unknown", "ambiguous", "uncertain", "cannot tell", "can't tell", "not sure")
MUTATORS = {"append", "extend", "add", "update", "setdefault", "insert", "pop", "remove", "discard", "clear"}
DATE_PRELUDE_ATTRS = {"fromisoformat", "date", "days", "weekday", "isoweekday", "isoformat", "timedelta", "strptime"}
DATE_OUTSIDE_ATTRS = {"now", "today", "utcnow", "hour", "minute", "second", "month", "year", "strftime",
                      "isocalendar", "replace", "timestamp", "astimezone"}  # fmt: skip


@dataclass
class Program:
    source: str  # the run file's name
    model: str
    id: str
    family_id: str
    split: str
    program: str
    target_passed: bool
    generalizes: bool
    stage: str | None
    found: dict[str, int] = field(default_factory=dict)
    tool_calls: int = 0
    judge_calls: int = 0
    parse_error: str | None = None


# --- reading -------------------------------------------------------------------------------------------------------


def trajectory_files(paths: Iterable[str | Path]) -> Iterator[Path]:
    for path in map(Path, paths):
        if path.is_dir():
            yield from sorted(p for p in path.rglob("*.trajectories.jsonl*") if p.suffix in (".jsonl", ".gz"))
        elif path.exists():
            yield path


def _lines(path: Path) -> Iterator[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def load_programs(paths: Iterable[str | Path]) -> list[Program]:
    """Every python-mode episode with a program, from the trajectory files under ``paths``."""
    out = []
    for path in trajectory_files(paths):
        lines = _lines(path)
        meta = (next(lines, None) or {}).get("meta") or {}
        if meta.get("mode") != "python":
            continue
        for line in lines:
            record = line.get("record") or {}
            program = record.get("program")
            if not program:
                continue
            runs = record.get("runs") or []
            target = [r for r in runs if r.get("role") == "target"]
            unseen = [r for r in runs if r.get("role") == "unseen"]
            target_passed = bool(target) and all(r.get("passed") for r in target)
            out.append(Program(
                source=path.name, model=meta.get("model") or "?", id=line.get("id") or "", family_id=line.get("family_id") or "",
                split=line.get("split") or "", program=program, target_passed=target_passed,
                generalizes=target_passed and bool(unseen) and all(r.get("passed") for r in unseen),
                stage=record.get("final_stage"),
            ))  # fmt: skip
    return out


# --- analysis ------------------------------------------------------------------------------------------------------


def _run_def(tree: ast.Module) -> ast.FunctionDef | None:
    return next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run"), None)


def _effect_names(run: ast.FunctionDef | None) -> tuple[set[str], set[str]]:
    """The names ``call`` and ``judge`` go by: run's second and third parameters (a program may rename them)."""
    params = [a.arg for a in run.args.args] if run else []
    call = {params[1]} if len(params) > 1 else {"call"}
    judge = {params[2]} if len(params) > 2 else {"judge"}
    return call, judge


def _callee(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


class _Analyzer(ast.NodeVisitor):
    def __init__(self, call_names: set[str], judge_names: set[str]):
        self.call_names, self.judge_names = call_names, judge_names
        self.found: Counter[str] = Counter()
        self.tool_calls = self.judge_calls = 0
        self.loops: list[ast.AST] = []  # enclosing for/while
        self.ctx: list[str] = []  # enclosing try / helper / comprehension / lambda / ifexp / boolop
        self.func_stack: list[str] = []
        self.judge_vars: set[str] = set()
        self.date_names: set[str] = set()
        self.effectful_helpers: set[str] = set()
        self.first_bound: dict[str, int] = {}  # name -> first line that binds it

    # effects
    def is_effect(self, node: ast.AST) -> str | None:
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else None
            if name in self.call_names:
                return "call"
            if name in self.judge_names:
                return "judge"
            if name in self.effectful_helpers:
                return "helper"
        return None

    def contains_effect(self, node: ast.AST) -> bool:
        return any(self.is_effect(n) for n in ast.walk(node))

    def visit_Call(self, node: ast.Call) -> None:
        kind = self.is_effect(node)
        name = _callee(node)
        if kind in ("call", "judge"):
            if kind == "call":
                self.tool_calls += 1
            else:
                self.judge_calls += 1
                if len(node.args) >= 3:
                    answers = node.args[2]
                    texts = [c.value.lower() for c in ast.walk(answers) if isinstance(c, ast.Constant) and isinstance(c.value, str)]
                    if any(w in t for t in texts for w in UNCLEAR_WORDS):
                        self.found["judge_unclear_option"] += 1
            if self.loops:
                self.found[f"{kind}_in_loop"] += 1
            if any(isinstance(loop, ast.While) for loop in self.loops):
                self.found["effect_in_while"] += 1
            if "try" in self.ctx:
                self.found["effect_in_try"] += 1
            if "helper" in self.ctx:
                self.found["effect_in_helper"] += 1
            if "comprehension" in self.ctx:
                self.found["effect_in_comprehension"] += 1
            if "lambda" in self.ctx:
                self.found["effect_in_lambda"] += 1
            if "branch_expr" in self.ctx:
                self.found["effect_in_expression_branch"] += 1
        if kind == "helper" and self.loops:
            self.found["call_in_loop"] += 1  # an effectful helper called in a loop is an effect in a loop
        if name in ("sorted", "min", "max", "sort"):
            self.found["sort_min_max"] += 1
        if name == "round" and isinstance(node.func, ast.Name):
            self.found["round"] += 1
        if name in ("format",) and isinstance(node.func, ast.Attribute):
            self.found["string_formatting"] += 1
        if name in ("Decimal", "Fraction"):
            self.found["decimal_fraction"] += 1
        if name in ("Counter", "defaultdict", "OrderedDict", "deque", "namedtuple"):
            self.found["collections"] += 1
        if name in ("append", "extend", "add", "update", "setdefault") and isinstance(node.func, ast.Attribute) and self.loops:
            self.found["accumulator"] += 1
        if self.func_stack and name == self.func_stack[-1] and isinstance(node.func, ast.Name):
            self.found["recursion"] += 1
        self.generic_visit(node)

    # control flow
    def visit_If(self, node: ast.If, elif_: bool = False) -> None:
        self.found["elif" if elif_ else "if"] += 1
        self._judge_in(node.test, "judge_in_condition")
        self.visit(node.test)
        for stmt in node.body:
            self.visit(stmt)
        if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
            self.visit_If(node.orelse[0], elif_=True)
        else:
            if node.orelse:
                self.found["else"] += 1
            for stmt in node.orelse:
                self.visit(stmt)

    def _loop(self, node: ast.For | ast.While) -> None:
        if self.contains_effect(node):
            if any(self.contains_effect(outer) for outer in self.loops):
                self.found["nested_effect_loops"] += 1
            exits = _own_exits(node)
            if any(isinstance(e, (ast.Break, ast.Return)) for e in exits):
                self.found["loop_break_with_effect"] += 1
            if any(isinstance(e, ast.Continue) for e in exits):
                self.found["loop_continue_with_effect"] += 1
            if self._loop_carried(node):
                self.found["loop_carried_state"] += 1
        self.loops.append(node)
        self.generic_visit(node)
        self.loops.pop()

    def visit_For(self, node: ast.For) -> None:
        self.found["for"] += 1
        if not (isinstance(node.iter, ast.Call) and _callee(node.iter) == "range"):
            self.found["for_over_list"] += 1
        self._loop(node)

    def visit_While(self, node: ast.While) -> None:
        self.found["while"] += 1
        self._judge_in(node.test, "judge_in_condition")
        self._loop(node)

    def _loop_carried(self, loop: ast.For | ast.While) -> bool:
        """A name bound before the loop that the body both changes (assigns, or mutates with append / add / item set)
        and reads: a later iteration depends on an earlier one, which independent ``each`` items cannot express. A
        pure accumulator (``total += x``, ``out.append(x)`` read only after the loop) is not carried: it lowers to
        collecting the items' results."""
        targets = {n.id for n in ast.walk(loop.target) if isinstance(n, ast.Name)} if isinstance(loop, ast.For) else set()
        body = [n for stmt in loop.body for n in ast.walk(stmt)]
        first_write: dict[str, tuple[int, int]] = {}
        skip: set[int] = set()

        def wrote(name: str, at: ast.AST) -> None:
            pos = (at.end_lineno or at.lineno, at.end_col_offset or 0)  # a statement's value is read before it binds
            first_write[name] = min(first_write.get(name, pos), pos)

        for n in body:
            if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                    for name in ast.walk(t):
                        if isinstance(name, ast.Name):
                            wrote(name.id, n)
                        elif isinstance(name, ast.Subscript) and isinstance(name.value, ast.Name):
                            wrote(name.value.id, n)
                            skip.add(id(name.value))
            elif isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                local = {t.id for g in n.generators for t in ast.walk(g.target) if isinstance(t, ast.Name)}
                skip |= {id(m) for m in ast.walk(n) if isinstance(m, ast.Name) and m.id in local}  # its own scope
            elif isinstance(n, ast.For):
                for name in ast.walk(n.target):
                    if isinstance(name, ast.Name):
                        wrote(name.id, n.iter)
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in MUTATORS and isinstance(n.func.value, ast.Name):
                wrote(n.func.value.id, n)
                skip.add(id(n.func.value))
        first_read: dict[str, tuple[int, int]] = {}
        for n in body:
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and id(n) not in skip:
                pos = (n.lineno, n.col_offset)
                first_read[n.id] = min(first_read.get(n.id, pos), pos)
        before = {name for name, line in self.first_bound.items() if line < loop.lineno}
        carried = {name for name in first_write.keys() & first_read.keys() - targets
                   if name in before and first_read[name] < first_write[name]}  # fmt: skip
        return bool(carried)

    def visit_Try(self, node: ast.Try) -> None:
        self.found["try"] += 1
        self.ctx.append("try")
        for stmt in node.body:
            self.visit(stmt)
        self.ctx.pop()
        for part in (*node.handlers, *node.orelse, *node.finalbody):
            self.visit(part)

    visit_TryStar = visit_Try

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name != "run" or self.func_stack:
            self.found["helper_def"] += 1
            self.ctx.append("helper")
            self.func_stack.append(node.name)
            self.generic_visit(node)
            self.func_stack.pop()
            self.ctx.pop()
        else:
            self.func_stack.append("run")
            self.generic_visit(node)
            self.func_stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.found["lambda"] += 1
        self.ctx.append("lambda")
        self.generic_visit(node)
        self.ctx.pop()

    def _comprehension(self, node: ast.AST) -> None:
        self.found["comprehension"] += 1
        for gen in getattr(node, "generators", []):
            for cond in gen.ifs:
                self._judge_in(cond, "judge_in_condition")
        self.ctx.append("comprehension")
        self.generic_visit(node)
        self.ctx.pop()

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _comprehension

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self._judge_in(node.test, "judge_in_condition")
        self.visit(node.test)
        self.ctx.append("branch_expr")
        self.visit(node.body)
        self.visit(node.orelse)
        self.ctx.pop()

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        self.visit(node.values[0])
        self.ctx.append("branch_expr")
        for value in node.values[1:]:
            self.visit(value)
        self.ctx.pop()

    def visit_Raise(self, node: ast.Raise) -> None:
        self.found["raise"] += 1
        self.generic_visit(node)

    # data
    def visit_Assign(self, node: ast.Assign) -> None:
        if self._mentions_judge(node.value):
            self.judge_vars |= {n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
        if self.loops and any(isinstance(t, ast.Subscript) for t in node.targets):
            self.found["accumulator"] += 1
        for t in node.targets:  # x = x + y in a loop
            if self.loops and isinstance(t, ast.Name) and isinstance(node.value, ast.BinOp) and any(
                    isinstance(n, ast.Name) and n.id == t.id for n in ast.walk(node.value)):  # fmt: skip
                self.found["accumulator"] += 1
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.found["accumulator"] += 1
        self._judge_in(node.value, "judge_in_arithmetic")
        if isinstance(node.target, ast.Name) and node.target.id in self.judge_vars:
            self.found["judge_in_arithmetic"] += 1
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, (ast.FloorDiv, ast.Mod)) and not (
                isinstance(node.op, ast.Mod) and isinstance(node.left, (ast.Constant, ast.JoinedStr)) and isinstance(
                    getattr(node.left, "value", None), str)):  # fmt: skip
            self.found["floor_div_or_mod"] += 1
        if isinstance(node.op, ast.Mod) and isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
            self.found["string_formatting"] += 1
        if isinstance(node.op, ast.Add) and any(
                isinstance(side, (ast.Constant, ast.JoinedStr)) and isinstance(getattr(side, "value", ""), str)
                for side in (node.left, node.right)):  # fmt: skip
            self.found["string_formatting"] += 1
        if not isinstance(node.op, ast.Mod) or not isinstance(node.left, ast.Constant):
            self._judge_in(node, "judge_in_arithmetic")
        self.generic_visit(node)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        self.found["string_formatting"] += 1
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        self._judge_in(node, "judge_in_condition")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        base = node.value
        datey = (isinstance(base, ast.Name) and base.id in self.date_names) or node.attr in ("days", "fromisoformat", "strptime")
        if datey or (node.attr in DATE_PRELUDE_ATTRS | DATE_OUTSIDE_ATTRS and self.date_names and any(
                isinstance(n, ast.Name) and n.id in self.date_names for n in ast.walk(base))):  # fmt: skip
            self.found["date_arithmetic"] += 1
            if node.attr in DATE_OUTSIDE_ATTRS:
                self.found["date_outside_prelude"] += 1
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in ("timedelta", "date") and node.id in self.date_names:
            self.found["date_arithmetic"] += 1

    def _mentions_judge(self, node: ast.AST) -> bool:
        return any((isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in self.judge_names)
                   or (isinstance(n, ast.Name) and n.id in self.judge_vars) for n in ast.walk(node))  # fmt: skip

    def _judge_in(self, node: ast.AST, key: str) -> None:
        if self._mentions_judge(node):
            self.found[key] += 1


def analyze(program: str) -> tuple[dict[str, int], int, int]:
    """``(construct counts, static tool call sites, static judge call sites)``. Raises ``SyntaxError``."""
    tree = ast.parse(program)
    run = _run_def(tree)
    call_names, judge_names = _effect_names(run)
    a = _Analyzer(call_names, judge_names)
    for node in ast.walk(tree):  # module-level imports name the date helpers
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "datetime":
                    a.date_names.add(alias.asname or "datetime")
        elif isinstance(node, ast.ImportFrom) and node.module == "datetime":
            a.date_names |= {alias.asname or alias.name for alias in node.names}
    # A helper is effectful when it calls call/judge or another effectful helper, or calls one of its own parameters
    # that some call site fills with call or judge.
    defs = {n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name != "run"}
    effect_names = call_names | judge_names
    effectful: set[str] = set()
    changed = True
    while changed:
        changed = False
        for name, node in defs.items():
            called = {n.func.id for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
            params = {arg.arg for arg in node.args.args}
            if name not in effectful and (called & (effect_names | effectful)
                                          or (called & params and _passes_effect(tree, name, effect_names))):  # fmt: skip
                effectful.add(name)
                changed = True
    a.effectful_helpers = effectful
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            a.first_bound[node.id] = min(a.first_bound.get(node.id, node.lineno), node.lineno)
        elif isinstance(node, ast.arg):
            a.first_bound[node.arg] = min(a.first_bound.get(node.arg, node.lineno), node.lineno)
    a.visit(tree)
    found = dict(a.found)
    if run is not None:
        early = _returns(run.body, tail=True)
        if early:
            found["early_return"] = early
    return found, a.tool_calls, a.judge_calls


def _returns(block: list[ast.stmt], *, tail: bool) -> int:
    """Returns in ``block`` that are not in tail position: a return is in tail position when nothing in run follows
    it (the last statement of run, or the last statement of an if / else / try arm that is itself last). Nested defs
    are skipped; a return inside a loop is never in tail position."""
    count = 0
    for i, stmt in enumerate(block):
        last = tail and i == len(block) - 1
        if isinstance(stmt, ast.Return):
            count += not last
        elif isinstance(stmt, ast.If):
            count += _returns(stmt.body, tail=last) + _returns(stmt.orelse, tail=last)
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            count += _returns(stmt.body, tail=False) + _returns(stmt.orelse, tail=False)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            count += _returns(stmt.body, tail=last)
        elif isinstance(stmt, ast.Try) or type(stmt).__name__ == "TryStar":
            arms = [stmt.body, *(h.body for h in stmt.handlers), stmt.orelse]
            count += sum(_returns(arm, tail=last and not stmt.finalbody) for arm in arms) + _returns(stmt.finalbody, tail=last)
        elif isinstance(stmt, ast.Match):
            count += sum(_returns(case.body, tail=last) for case in stmt.cases)
    return count


def _own_exits(loop: ast.For | ast.While) -> list[ast.AST]:
    """The break / continue statements that leave ``loop`` itself (not a nested loop), and every return inside it."""
    out, stack = [], list(loop.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(node, (ast.Break, ast.Continue, ast.Return)):
            out.append(node)
        nested_loop = isinstance(node, (ast.For, ast.While))
        for child in ast.iter_child_nodes(node):
            if nested_loop:  # only returns escape a nested loop
                out += [n for n in ast.walk(child) if isinstance(n, ast.Return)]
            else:
                stack.append(child)
    return out


def _passes_effect(tree: ast.Module, helper: str, effect_names: set[str]) -> bool:
    """Whether some call of ``helper`` passes ``call`` or ``judge`` as an argument."""
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == helper
               and any(isinstance(a, ast.Name) and a.id in effect_names for a in n.args) for n in ast.walk(tree))  # fmt: skip


def census(programs: list[Program]) -> list[Program]:
    for p in programs:
        try:
            p.found, p.tool_calls, p.judge_calls = analyze(p.program)
        except SyntaxError as exc:
            p.parse_error = f"{exc.msg} (line {exc.lineno})"
    return programs


# --- report --------------------------------------------------------------------------------------------------------


def v0_accepted(program: Program) -> bool:
    return program.parse_error is None and not any(program.found.get(k) for k in V0_REFUSED)


def _short_model(model: str) -> str:
    return model.split("/")[-1]


def _pct(k: int, n: int) -> str:
    return f"{k} ({100 * k / n:.0f}%)" if n else "-"


def _table(rows: list[tuple[str, str]], groups: list[tuple[str, list[Program]]]) -> list[str]:
    head = "| construct | " + " | ".join(f"{name} (n={len(ps)})" for name, ps in groups) + " |"
    lines = [head, "|---|" + "---:|" * len(groups)]
    for key, label in rows:
        cells = [_pct(sum(1 for p in ps if p.found.get(key)), len(ps)) for _, ps in groups]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def pick_representatives(passing: list[Program]) -> list[tuple[str, Program]]:
    """Three short passing programs: plumbing with a branch and no loop, a loop with an effect inside, and judgment
    whose answer drives a branch. Generalizing programs first, then the fewest hard-to-lower patterns, then the
    shortest, so the excerpt stays readable."""
    def best(pred) -> Program | None:
        pool = [p for p in passing if pred(p)]
        pool.sort(key=lambda p: (not p.generalizes, sum(1 for k, _ in HARD if p.found.get(k)), len(p.program)))
        return pool[0] if pool else None

    picks = [
        ("plumbing: lookups, arithmetic and a guarded write, no loop",
         best(lambda p: p.tool_calls >= 2 and not p.found.get("for") and not p.judge_calls and p.found.get("if"))),
        ("a loop with a tool call inside", best(lambda p: p.found.get("call_in_loop"))),
        ("judgment whose answer decides a write", best(lambda p: p.judge_calls and p.found.get("judge_in_condition"))),
    ]  # fmt: skip
    return [(why, p) for why, p in picks if p is not None]


def _headlines(passing: list[Program]) -> list[str]:
    """Computed one-liners over the passing programs: common constructs, and which lowering problems occur."""
    n = len(passing)
    if not n:
        return ["No passing programs yet."]

    def share(key: str) -> int:
        return sum(1 for p in passing if p.found.get(key))

    labels = dict(CONSTRUCTS + HARD)
    common = [f"{labels[k]} {share(k)}" for k, _ in CONSTRUCTS if share(k) * 2 >= n]
    refused = [f"{labels[k]} {share(k)}" for k, _ in HARD if share(k) and k in V0_REFUSED]
    lowered = [f"{labels[k]} {share(k)}" for k, _ in HARD if share(k) and k not in V0_REFUSED]
    absent = [labels[k].split(" (")[0] for k, _ in HARD if not share(k)]
    return [
        f"- Used by at least half of the {n} passing programs: " + "; ".join(common) + ".",
        "- Refused by the v0 contract, in passing programs: " + ("; ".join(refused) if refused else "none") + ".",
        "- Lowered by a v0 rule the compiler needs, in passing programs: " + ("; ".join(lowered) if lowered else "none") + ".",
        "- Absent from every passing program: " + "; ".join(absent) + ".",
    ]


def render(programs: list[Program]) -> str:
    parsed = [p for p in programs if p.parse_error is None]
    passing = [p for p in parsed if p.target_passed]
    general = [p for p in passing if p.generalizes]
    models = sorted({p.model for p in passing})
    groups = [(f"passing, {_short_model(m)}", [p for p in passing if p.model == m]) for m in models]
    groups += [("passing, all", passing), ("generalizing", general), ("every parsed program", parsed)]
    sources = Counter(p.source for p in programs)
    out = [
        "# Constructs in passing python-mode programs",
        "",
        "Generated by `python -m halo_env.census` from the python-mode trajectory files below; rerun it as runs land.",
        "A program passes when its target instance passed (the eval's solved). It generalizes when its unseen",
        "instances passed too. Each cell counts the programs that use the construct at least once.",
        "",
        "| run file | programs |",
        "|---|---:|",
        *[f"| {s} | {n} |" for s, n in sorted(sources.items())],
        "",
        f"{len(programs)} programs, {len(parsed)} parse, {len(passing)} pass, {len(general)} generalize.",
        "",
        *_headlines(passing),
        "",
        "## Constructs",
        "",
        *_table(CONSTRUCTS, groups),
        "",
        "## What is hard to lower to a workflow graph",
        "",
        "From the lowering rules in WORKFLOW-MODE.md: an effect is a `call` or a `judge`, or a helper that makes one.",
        "",
        *_table(HARD, groups),
        "",
        "## Accepted by the v0 refusal list (Q2, Python proxy)",
        "",
        "Programs with none of: " + ", ".join(V0_REFUSED) + " (the patterns above that WORKFLOW-MODE.md refuses or gives no",
        "lowering). Recursion counts any recursion here, not only recursion through effects. The scripts themselves are",
        "checked by `python -m halo_env.js_lint` once codemode runs land.",
        "",
        "| group | accepted |",
        "|---|---:|",
        *[f"| {name} | {_pct(sum(1 for p in ps if v0_accepted(p)), len(ps))} of {len(ps)} |" for name, ps in groups],
        "",
        "## Python semantics a JS script states differently",
        "",
        *_table(SEMANTICS, groups),
        "",
        "## Effects per passing program",
        "",
        "| static sites | tool calls | judge calls |",
        "|---|---:|---:|",
    ]
    for label, lo, hi in (("0", 0, 0), ("1-2", 1, 2), ("3-5", 3, 5), ("6+", 6, 10**9)):
        t = sum(1 for p in passing if lo <= p.tool_calls <= hi)
        j = sum(1 for p in passing if lo <= p.judge_calls <= hi)
        out.append(f"| {label} | {t} | {j} |")
    out += ["", "## Per passing program", "",
            "| id | model | gen | tools | judges | constructs | hard to lower |", "|---|---|---|---:|---:|---|---|"]  # fmt: skip
    for p in sorted(passing, key=lambda p: (p.family_id, p.model, p.id)):
        cons = ", ".join(k for k, _ in CONSTRUCTS if p.found.get(k))
        hard = ", ".join(k for k, _ in HARD if p.found.get(k)) or "-"
        out.append(f"| {p.id} | {_short_model(p.model)} | {'y' if p.generalizes else ''} | {p.tool_calls} | "
                   f"{p.judge_calls} | {cons} | {hard} |")  # fmt: skip
    reps = pick_representatives(passing)
    if reps:
        out += ["", "## Representative programs", ""]
        for i, (why, p) in enumerate(reps, 1):
            out += [f"### {i}. {why}", "",
                    f"`{p.id}`, {_short_model(p.model)}, {'generalizes' if p.generalizes else 'target only'}. "
                    f"Hard to lower: {', '.join(k for k, _ in HARD if p.found.get(k)) or 'nothing'}.", "",
                    "```python", p.program.strip(), "```", ""]  # fmt: skip
    return "\n".join(out).rstrip() + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", help="trajectory files or directories searched for *.trajectories.jsonl[.gz]")
    ap.add_argument("--out", required=True, help="directory for python_constructs.md and python_constructs.json")
    args = ap.parse_args(argv)
    programs = census(load_programs(args.paths))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "python_constructs.md").write_text(render(programs))
    rows = [{"id": p.id, "source": p.source, "model": p.model, "family_id": p.family_id, "split": p.split,
             "target_passed": p.target_passed, "generalizes": p.generalizes, "tool_calls": p.tool_calls,
             "judge_calls": p.judge_calls, "found": p.found, "parse_error": p.parse_error, "v0_accepted": v0_accepted(p)}
            for p in programs]  # fmt: skip
    (out / "python_constructs.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"{len(programs)} programs, {sum(p.target_passed for p in programs)} passing -> {out / 'python_constructs.md'}")


if __name__ == "__main__":
    main()
