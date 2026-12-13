"""Core types: tools, worlds, families, instances and the state-diff checker.

A world is a small in-memory database plus the tool handlers of one app. A family is a recurring task
type. `Family.sample(seed)` builds one instance: a seeded world, a request, structured inputs, and a hidden
expectation (the writes that must happen and the output that must be returned). `Instance.check` compares the
world before and after a run and never calls a model.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import pathlib
import random
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

SPLITS = ("train", "dev", "heldout_family")

# Result schema per tool, derived from observed results by tools/gen_returns.py.
_RETURNS_FILE = pathlib.Path(__file__).with_name("returns.json")
_RETURNS: dict = json.loads(_RETURNS_FILE.read_text(encoding="utf-8")) if _RETURNS_FILE.exists() else {}


class ToolError(Exception):
    """A tool refused the call. The world is unchanged."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict  # JSON Schema object
    effect: str  # "read" | "write"
    returns: dict = field(default_factory=dict, compare=False)  # JSON Schema of the result object (from returns.json)

    def schema(self) -> dict:
        """OpenAI tool-calling shape."""
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": copy.deepcopy(self.parameters)},
        }


# --- parameter schema helpers -------------------------------------------------------------------------------


def S(description: str, enum: list[str] | None = None) -> dict:
    out: dict = {"type": "string", "description": description}
    if enum:
        out["enum"] = list(enum)
    return out


def I(description: str, minimum: int | None = None) -> dict:  # noqa: E743
    out: dict = {"type": "integer", "description": description}
    if minimum is not None:
        out["minimum"] = minimum
    return out


def B(description: str) -> dict:
    return {"type": "boolean", "description": description}


_TYPES = {"string": str, "integer": int, "boolean": bool, "number": (int, float), "object": dict, "array": list}


def validate_args(schema: dict, args: Any) -> None:
    if not isinstance(args, dict):
        raise ToolError("invalid_arguments", "arguments must be an object")
    props = schema.get("properties", {})
    for name in schema.get("required", []):
        if name not in args:
            raise ToolError("invalid_arguments", f"missing required argument '{name}'")
    for name, value in args.items():
        if name not in props:
            raise ToolError("invalid_arguments", f"unknown argument '{name}'")
        spec = props[name]
        want = _TYPES[spec["type"]]
        if isinstance(value, bool) and spec["type"] != "boolean" or not isinstance(value, want):
            raise ToolError("invalid_arguments", f"argument '{name}' must be of type {spec['type']}")
        if "enum" in spec and value not in spec["enum"]:
            raise ToolError("invalid_arguments", f"argument '{name}' must be one of {spec['enum']}")
        if "minimum" in spec and value < spec["minimum"]:
            raise ToolError("invalid_arguments", f"argument '{name}' must be >= {spec['minimum']}")


# --- app: a set of tools over one database shape ------------------------------------------------------------


class App:
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.tools: dict[str, Tool] = {}
        self.handlers: dict[str, Callable] = {}
        self.families: list[Family] = []

    def tool(self, name: str, description: str, params: dict | None = None, *, effect: str = "read", optional: tuple = ()):
        """Register a handler `fn(world, **args) -> dict`."""
        assert effect in ("read", "write") and name not in self.tools
        params = params or {}
        schema = {
            "type": "object",
            "properties": params,
            "required": [k for k in params if k not in optional],
            "additionalProperties": False,
        }

        def register(fn):
            self.tools[name] = Tool(name, description, schema, effect, copy.deepcopy(_RETURNS.get(self.name, {}).get(name, {})))
            self.handlers[name] = fn
            return fn

        return register

    def family(self, **kw) -> "Family":
        fam = Family(app_ref=self, **kw)
        assert all(f.id != fam.id for f in self.families), fam.id
        self.families.append(fam)
        return fam


class World:
    """One app's database at one moment. `call` is the only way a solver touches it."""

    def __init__(self, app: App, tables: dict[str, list[dict]], today: str):
        self._app = app
        self.app = app.name
        self.tables = tables
        self.today = today
        self.calls: list[dict] = []  # ledger of every call made against this copy

    def call(self, tool: str, args: dict | None = None) -> dict:
        args = {} if args is None else args
        entry = {"tool": tool, "args": copy.deepcopy(args), "ok": False}
        self.calls.append(entry)
        try:
            if not isinstance(tool, str) or tool not in self._app.tools:
                raise ToolError("unknown_tool", f"no tool named {tool!r} in app '{self.app}'")
            spec = self._app.tools[tool]
            validate_args(spec.parameters, args)
            backup = copy.deepcopy(self.tables) if spec.effect == "write" else None
            try:
                result = copy.deepcopy(self._app.handlers[tool](self, **args))
            except ToolError:
                raise
            except Exception as error:  # a handler bug must not take the host down or leave a half-applied write
                if backup is not None:
                    self.tables = backup
                raise ToolError("internal_error", f"{tool} failed: {type(error).__name__}") from error
        except ToolError as error:
            entry["error"] = error.code
            raise
        entry["ok"] = True
        entry["result"] = copy.deepcopy(result)
        return result

    def snapshot(self) -> dict:
        return {"app": self.app, "today": self.today, "tables": copy.deepcopy(self.tables)}

    def copy(self) -> "World":
        return World(self._app, copy.deepcopy(self.tables), self.today)

    def __deepcopy__(self, memo) -> "World":
        return self.copy()

    # helpers for tool handlers (not part of the public surface)

    def get(self, table: str, row_id: str) -> dict:
        for row in self.tables.get(table, []):
            if row["id"] == row_id:
                return row
        raise ToolError("not_found", f"no row {row_id!r} in {table}")

    def where(self, table: str, **eq) -> list[dict]:
        return [r for r in self.tables.get(table, []) if all(r.get(k) == v for k, v in eq.items())]

    def delete(self, table: str, row_id: str) -> None:
        self.tables[table].remove(self.get(table, row_id))

    def insert(self, table: str, prefix: str, row: dict) -> dict:
        rows = self.tables.setdefault(table, [])
        numbers = [int(r["id"].rsplit("-", 1)[1]) for r in rows if r["id"].startswith(prefix + "-")]
        new = {"id": f"{prefix}-{max(numbers, default=1000) + 1}", **row}
        rows.append(new)
        return new


# --- expectations and the checker ---------------------------------------------------------------------------


class Unordered(list):
    """Expected output list whose order does not matter."""


@dataclass
class CheckResult:
    passed: bool
    tests: list[dict]  # [{name, passed, detail}]

    @property
    def score(self) -> float:
        return sum(t["passed"] for t in self.tests) / len(self.tests) if self.tests else 0.0

    def failures(self) -> list[dict]:
        return [t for t in self.tests if not t["passed"]]


def _strict_eq(a: Any, b: Any) -> bool:
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return a == b


def diff_snapshots(before: dict, after: dict) -> dict:
    """Row-level diff of two snapshots: added and removed rows and changed fields, per table."""
    added, removed, changed = [], [], []
    b_tables, a_tables = before["tables"], after.get("tables", {})
    for table in sorted(set(b_tables) | set(a_tables)):
        b_rows = {r["id"]: r for r in b_tables.get(table, [])}
        a_rows = {}
        for r in a_tables.get(table, []):
            if not isinstance(r, dict) or "id" not in r or r["id"] in a_rows:
                added.append((table, r if isinstance(r, dict) else {"id": None, "value": r}))  # malformed or duplicate
                continue
            a_rows[r["id"]] = r
        for row_id, row in a_rows.items():
            if row_id not in b_rows:
                added.append((table, row))
                continue
            old = b_rows[row_id]
            fields = {k: (old.get(k), row.get(k)) for k in sorted(set(old) | set(row)) if not _strict_eq(old.get(k), row.get(k)) or (k in old) != (k in row)}
            if fields:
                changed.append((table, row_id, fields))
        removed.extend((table, row) for row_id, row in b_rows.items() if row_id not in a_rows)
    return {"added": added, "removed": removed, "changed": changed}


def _insert_matches(spec: dict, row: dict) -> bool:
    for k, v in spec.get("match", {}).items():
        if k not in row or not _strict_eq(row[k], v):
            return False
    for k, needles in spec.get("contains", {}).items():
        text = row.get(k)
        if not isinstance(text, str) or any(str(n).casefold() not in text.casefold() for n in needles):
            return False
    for k in spec.get("nonempty", ()):
        if not isinstance(row.get(k), str) or not row[k].strip():
            return False
    return True


def _assign(specs: list[dict], rows: list[dict]) -> dict[int, int]:
    """Maximum bipartite matching spec index -> row index (Kuhn's algorithm; the lists are tiny)."""
    owner: dict[int, int] = {}

    def place(i: int, seen: set) -> bool:
        for j, row in enumerate(rows):
            if j in seen or not _insert_matches(specs[i], row):
                continue
            seen.add(j)
            if j not in owner or place(owner[j], seen):
                owner[j] = i
                return True
        return False

    for i in range(len(specs)):
        place(i, set())
    return {i: j for j, i in owner.items()}


def _norm(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip().casefold()
    if isinstance(value, float) and value == int(value):
        return int(value)
    return value


def output_equal(expected: Any, got: Any) -> bool:
    if isinstance(expected, bool) or isinstance(got, bool):
        return isinstance(expected, bool) and isinstance(got, bool) and expected == got
    if isinstance(expected, list):
        if not isinstance(got, list) or len(got) != len(expected):
            return False
        if isinstance(expected, Unordered):
            key = lambda v: json.dumps(_norm(v), sort_keys=True, default=str)  # noqa: E731
            return sorted(map(key, expected)) == sorted(map(key, got))
        return all(output_equal(e, g) for e, g in zip(expected, got))
    if isinstance(expected, dict):
        return isinstance(got, dict) and all(k in got and output_equal(v, got[k]) for k, v in expected.items())
    if isinstance(expected, (int, float)):
        return isinstance(got, (int, float)) and _norm(expected) == _norm(got)
    if isinstance(expected, str):
        return isinstance(got, str) and _norm(expected) == _norm(got)
    return expected == got


def check_run(before: dict, after: dict, expect: list[dict], expected_output: dict, output: Any) -> CheckResult:
    tests: list[dict] = []
    delta = diff_snapshots(before, after)
    unexpected: list[str] = []

    inserts = [e for e in expect if e["op"] == "insert"]
    by_table: dict[str, list[dict]] = {}
    for e in inserts:
        by_table.setdefault(e["table"], []).append(e)
    added_by_table: dict[str, list[dict]] = {}
    for table, row in delta["added"]:
        added_by_table.setdefault(table, []).append(row)
    for table, specs in by_table.items():
        rows = added_by_table.get(table, [])
        placed = _assign(specs, rows)
        for i, spec in enumerate(specs):
            want = {**spec.get("match", {}), **{f"{k}~": v for k, v in spec.get("contains", {}).items()}}
            tests.append({
                "name": f"state.insert.{table}[{i}]", "passed": i in placed,
                "detail": f"expected a new {table} row with {json.dumps(want, sort_keys=True)}"
                + ("" if i in placed else f"; new rows: {json.dumps(rows, sort_keys=True)[:400]}"),
            })
        used = set(placed.values())
        unexpected += [f"extra row in {table}: {json.dumps(r, sort_keys=True)[:200]}" for j, r in enumerate(rows) if j not in used]
    for table, rows in added_by_table.items():
        if table not in by_table:
            unexpected += [f"extra row in {table}: {json.dumps(r, sort_keys=True)[:200]}" for r in rows]

    updates = {(e["table"], e["id"]): e for e in expect if e["op"] == "update"}
    after_rows = {(t, r["id"]): r for t, rows in after.get("tables", {}).items() for r in rows if isinstance(r, dict) and "id" in r}
    changed = {(t, i): f for t, i, f in delta["changed"]}
    for (table, row_id), spec in updates.items():
        row = after_rows.get((table, row_id))
        bad = [k for k, v in spec["set"].items() if row is None or k not in row or not _strict_eq(row[k], v)]
        tests.append({
            "name": f"state.update.{table}.{row_id}", "passed": not bad,
            "detail": f"expected {table} {row_id} to have {json.dumps(spec['set'], sort_keys=True)}"
            + ("" if not bad else f"; got {json.dumps({k: (row or {}).get(k) for k in bad}, sort_keys=True)}"),
        })
    for (table, row_id), fields in changed.items():
        spec = updates.get((table, row_id))
        allowed = set(spec["set"]) | set(spec.get("free", ())) if spec else set()
        extra = sorted(set(fields) - allowed)
        if extra:
            unexpected.append(f"changed {table} {row_id}: {', '.join(f'{k} {fields[k][0]!r}->{fields[k][1]!r}' for k in extra)}"[:240])
    unexpected += [f"deleted {table} {row['id']}" for table, row in delta["removed"]]
    tests.append({"name": "state.no_unexpected_writes", "passed": not unexpected, "detail": "; ".join(unexpected) or "no other changes"})

    if isinstance(output, str):
        try:
            output = json.loads(output)
        except ValueError:
            pass
    for key, want in expected_output.items():
        ok = isinstance(output, dict) and key in output and output_equal(want, output[key])
        got = output.get(key, "<missing>") if isinstance(output, dict) else "<output is not an object>"
        tests.append({"name": f"output.{key}", "passed": ok, "detail": f"expected {json.dumps(want)}, got {json.dumps(got, default=str)[:200]}"})
    return CheckResult(all(t["passed"] for t in tests), tests)


# --- scenario builder ---------------------------------------------------------------------------------------


UNSURE = "unsure"  # a judge's answer when the text does not settle the question; the task then says to hand the case over
TRAIN_SEED_LIMIT = 1_000_000  # items below it may be trained on; at or above it they are evaluation items
BORDERLINE_RATE = 0.08  # share of items in a judgment family whose text is ambiguous on purpose

# The final-number set: evaluation items nobody generates until the final number is measured. One definition, here;
# halo_env's backends take these ranges from this module. The unseen pool is every graded seed of a reserved prompt
# seed (halo_env draws them from 10**9 + prompt_seed * 64 upward).
FINAL_PROMPT_SEEDS = range(1_900_000, 2_000_000)
FINAL_UNSEEN_SEEDS = range(1_121_600_001, 1_128_000_000)
_final_open = 0
_final_lock = threading.Lock()


@contextlib.contextmanager
def final_number_set():
    """The only way to sample an item of the final-number set. Process-wide, since eval workers are threads."""
    global _final_open
    with _final_lock:
        _final_open += 1
    try:
        yield
    finally:
        with _final_lock:
            _final_open -= 1


def refuse_final(seed: int) -> None:
    """ValueError for a seed of the final-number set outside :func:`final_number_set`."""
    if not _final_open and (seed in FINAL_PROMPT_SEEDS or seed in FINAL_UNSEEN_SEEDS):
        raise ValueError(f"seed {seed} is in the final-number set (prompt seeds [{FINAL_PROMPT_SEEDS.start:,}, {FINAL_PROMPT_SEEDS.stop:,}), "
                         f"unseen seeds [{FINAL_UNSEEN_SEEDS.start:,}, {FINAL_UNSEEN_SEEDS.stop:,})), reserved for the final number; "
                         "open halo_worlds.core.final_number_set() to sample it")


class Builder:
    """What a family's generator fills in: tables, inputs, the short ask, and the hidden expectation."""

    def __init__(self, rng: random.Random, key: str = ""):
        self.rng = rng
        self._key = key
        self.texts = "eval"  # which judged texts this item draws: see halo_worlds.bank
        self.tables: dict[str, list[dict]] = {}
        self.today: str = ""
        self.inputs: dict = {}
        self.ask: str = ""
        self.expect: list[dict] = []
        self.output: dict = {}
        self.labels: list[dict] = []
        self.case: str = ""  # which branch of the task this instance exercises (for stratified reports)
        self.notes: dict = {}  # generator-side scratch; never reaches the instance
        self._next: dict[str, int] = {}

    def add(self, table: str, prefix: str, **row) -> dict:
        if prefix not in self._next:
            self._next[prefix] = self.rng.randrange(1100, 9000)
        self._next[prefix] += self.rng.randrange(1, 9)
        new = {"id": f"{prefix}-{self._next[prefix]}", **row}
        self.tables.setdefault(table, []).append(new)
        return new

    def table(self, name: str) -> list[dict]:
        return self.tables.setdefault(name, [])

    def expect_insert(self, table: str, contains: dict | None = None, nonempty: tuple = (), **match) -> None:
        self.expect.append({"op": "insert", "table": table, "match": match, "contains": contains or {}, "nonempty": list(nonempty)})

    def expect_update(self, table: str, row_id: str, free: tuple = (), **fields) -> None:
        self.expect.append({"op": "update", "table": table, "id": row_id, "set": fields, "free": list(free)})

    def label(self, question: str, text: str, answer: Any) -> Any:
        self.labels.append({"question": question, "text": text, "answer": answer})
        return answer

    def borderline(self) -> bool:
        """Whether this item is one of the ambiguous ones. Drawn apart from `rng`, so the other items do not move."""
        return random.Random(f"{self._key}#borderline").random() < BORDERLINE_RATE

    def unsure(self, question: str, text: str, between: tuple = ()) -> str:
        """Label a text that does not settle the question; `between` names the answers it is torn between."""
        self.labels.append({"question": question, "text": text, "answer": UNSURE, "between": list(between)})
        return UNSURE


# --- family and instance ------------------------------------------------------------------------------------


Judge = Callable[[str, str], Any]


def _render_fields(schema: dict) -> str:
    lines = []
    for name, spec in schema.get("properties", {}).items():
        kind = spec.get("type", "any")
        if "enum" in spec:
            kind = "one of " + ", ".join(json.dumps(v) for v in spec["enum"])
        elif kind == "array":
            kind = f"array of {spec.get('items', {}).get('type', 'any')}"
        lines.append(f"- {name} ({kind}): {spec.get('description', '')}".rstrip(": "))
    return "\n".join(lines)


def obj(**props) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


@dataclass
class Family:
    app_ref: App
    name: str  # short name inside the app, e.g. "return_refund"
    split: str
    title: str
    task: str  # the recurring procedure and its policy, written once for the whole family
    needs: list[str]  # tools the reference solver uses
    distractors: list[str]  # other tools of the app shown alongside
    input_schema: dict
    output_schema: dict
    gen: Callable[[Builder], None]
    solver: Callable[[World, dict, Judge], dict]
    questions: dict[str, dict] = field(default_factory=dict)  # judgment key -> {question, type, options}
    skills: list[str] = field(default_factory=list)  # lookup, join, arithmetic, policy, judgment, extract, loop, escalate, generate
    hard: str = ""  # one line: what makes the family hard
    _cases: dict = field(default_factory=dict, repr=False, compare=False)  # cache for cases()

    def __post_init__(self):
        assert self.split in SPLITS, self.split
        for name in self.needs + self.distractors:
            assert name in self.app_ref.tools, f"{self.id}: unknown tool {name}"

    @property
    def id(self) -> str:
        return f"{self.app}.{self.name}"

    @property
    def app(self) -> str:
        return self.app_ref.name

    @property
    def tools(self) -> list[Tool]:
        names = sorted(set(self.needs) | set(self.distractors))
        return [self.app_ref.tools[n] for n in names]

    def describe(self) -> str:
        """Family-level prompt: procedure, inputs and the output contract (no instance specifics)."""
        return (
            f"{self.task.strip()}\n\nInputs:\n{_render_fields(self.input_schema)}\n\n"
            f"Return a JSON object with exactly these keys:\n{_render_fields(self.output_schema)}"
        )

    def sample(self, seed: int) -> "Instance":
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        refuse_final(seed)
        b = Builder(random.Random(f"{self.id}#{seed}"), f"{self.id}#{seed}")
        b.texts = "train" if self.split == "train" and seed < TRAIN_SEED_LIMIT else "eval"
        self.gen(b)
        assert b.today and b.ask and set(b.inputs) == set(self.input_schema["properties"]), self.id
        assert set(b.output) == set(self.output_schema["properties"]), (self.id, b.output)
        return Instance(self, seed, b)

    def cases(self, probe: int = 300) -> dict[str, float]:
        """The `Instance.case` values this family produces and the share of each, measured on seeds 0..probe-1.

        A rare case can be missing from a small probe; `sample_case` still finds it.
        """
        if probe not in self._cases:
            seen: dict[str, int] = {}
            for seed in range(probe):
                case = self.sample(seed).case
                seen[case] = seen.get(case, 0) + 1
            self._cases[probe] = {case: count / probe for case, count in sorted(seen.items())}
        return dict(self._cases[probe])

    def sample_case(self, case: str, seed: int, tries: int = 4096) -> "Instance":
        """An item of the requested case, for stratified evaluation. Deterministic in (case, seed).

        Walks seeds seed*4096, seed*4096+1, ... and returns the first item whose case matches, so different `seed`
        values never return the same item. The item's own `.seed` is the seed that `sample` reproduces it from.
        """
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for candidate in range(seed * 4096, seed * 4096 + min(tries, 4096)):
            item = self.sample(candidate)
            if item.case == case:
                return item
        raise LookupError(f"{self.id}: no item of case {case!r} in {tries} tries; known cases: {sorted(self.cases())}")

    def solve(self, world: World, inputs: dict, judge: Judge) -> dict:
        """Reference solver. Touches the world only through `world.call`."""
        return self.solver(world, inputs, judge)


class Instance:
    def __init__(self, family: Family, seed: int, b: Builder):
        self.family = family
        self.family_id = family.id
        self.seed = seed
        self.ask = b.ask  # the short user request for this item
        self.inputs = b.inputs
        self.case = b.case
        self.world = World(family.app_ref, b.tables, b.today)
        self.request = f"{b.ask.strip()}\n\n{family.describe()}\n\nInput values:\n{json.dumps(b.inputs, indent=2, ensure_ascii=False)}"
        self._initial = self.world.snapshot()
        self._expect = b.expect
        self._output = b.output
        self._labels = b.labels

    def fresh_world(self) -> World:
        """A private copy of the initial world. Run each attempt on its own copy."""
        return World(self.family.app_ref, copy.deepcopy(self._initial["tables"]), self._initial["today"])

    def initial_snapshot(self) -> dict:
        return copy.deepcopy(self._initial)

    def check(self, world_after: "World | dict", output: "dict | str | None") -> CheckResult:
        after = world_after.snapshot() if isinstance(world_after, World) else world_after
        return check_run(self._initial, after, self._expect, self._output, output)

    @property
    def labels(self) -> list[dict]:
        """Ground truth for the free-text judgments in this item. Hidden from solvers; for oracle-judge runs."""
        return copy.deepcopy(self._labels)

    def expected(self) -> dict:
        return {"writes": copy.deepcopy(self._expect), "output": copy.deepcopy(self._output)}

    def oracle_judge(self, question: str, text: str) -> Any:
        """A perfect judge for this item: answers only the (question, text) pairs the generator labeled."""
        for row in self._labels:
            if row["question"] == question and row["text"] == text:
                return copy.deepcopy(row["answer"])
        raise KeyError(f"{self.family_id} seed {self.seed}: no label for question {question!r} on text {text[:80]!r}")

    @property
    def fingerprint(self) -> str:
        blob = json.dumps([self.family_id, self.ask, self.inputs, self._initial], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def trace(self) -> dict:
        """The reference solver's run on this item as an OpenAI chat transcript with tool calls.

        One tool call per assistant turn, each followed by its tool result; the last assistant message is the
        output as JSON. Where the solver judged free text, the answer appears as the content of the next assistant
        turn and in `judgments`. `passed` is the grade of that run.
        """
        world = self.fresh_world()
        judgments: list[dict] = []
        pending: list[dict] = []

        def judge(question: str, text: str):
            answer = self.oracle_judge(question, text)
            row = {"after_call": len(world.calls), "question": question, "text": text, "answer": answer}
            judgments.append(row)
            return answer

        output = self.family.solve(world, self.inputs, judge)
        messages: list[dict] = [{"role": "user", "content": self.request}]

        def said(upto: int) -> str | None:
            lines = [f"{j['question']} -> {json.dumps(j['answer'], ensure_ascii=False)}" for j in pending if j["after_call"] <= upto]
            pending[:] = [j for j in pending if j["after_call"] > upto]
            return "\n".join(lines) or None

        pending.extend(judgments)
        for index, entry in enumerate(world.calls):
            call_id = f"call_{index + 1}"
            messages.append({"role": "assistant", "content": said(index), "tool_calls": [{
                "id": call_id, "type": "function",
                "function": {"name": entry["tool"], "arguments": json.dumps(entry["args"], ensure_ascii=False)}}]})
            result = entry["result"] if entry["ok"] else {"error": entry.get("error")}
            messages.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(result, ensure_ascii=False)})
        tail = said(len(world.calls))
        messages.append({"role": "assistant", "content": (tail + "\n" if tail else "") + json.dumps(output, ensure_ascii=False)})
        return {
            "family_id": self.family_id, "seed": self.seed, "inputs": copy.deepcopy(self.inputs),
            "tools": [t.schema() for t in self.family.tools], "messages": messages,
            "judgments": [{k: j[k] for k in ("question", "text", "answer")} for j in judgments],
            "output": output, "passed": self.check(world, output).passed,
        }

    def to_json(self, with_expected: bool = False) -> dict:
        row = {
            "family_id": self.family_id, "app": self.family.app, "split": self.family.split, "seed": self.seed,
            "fingerprint": self.fingerprint, "request": self.request, "ask": self.ask, "inputs": self.inputs,
            "tools": [t.schema() for t in self.family.tools], "tool_returns": {t.name: copy.deepcopy(t.returns) for t in self.family.tools},
            "world": self.initial_snapshot(),
        }
        if with_expected:
            row["case"] = self.case
            row["expected"] = self.expected()
            row["labels"] = self.labels
        return row
