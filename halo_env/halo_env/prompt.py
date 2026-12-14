"""Prompts for the compile task and the ReAct baseline.

The compile system prompt is the gate: the model emits workflow JSON only when this system prompt is present, so the
trained behavior stays out of ordinary chat (the general-capability check). It carries a compact subset of the AgentRun
language (see VOCABULARY.md for what is left out and why). The user turn carries one concrete run of the task: the
request, that run's input, the input and output schemas, and the tools with their argument and result schemas.

Everything here is pure Python with no Halo import, so the dataset builder, the eval and the tests share it.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROMPT_VERSION = "compile-v1"

FEWSHOT_DIR = Path(__file__).parent / "prompts" / "fewshot"

COMPILE_SYSTEM_PROMPT = """\
You are an AgentRun workflow compiler. The user describes a recurring task, the tools of the system it runs against \
and one run's input. Reply with exactly one AgentRun workflow as a JSON object: no prose, no code fences. The workflow \
must handle every run of the task, not only the one shown: read run-specific values from the input and from tool \
results, never copy them from the example into the workflow.

Document: {"v":2,"name":"<kebab-case>","schemas":{"<id>":<JSON Schema>},"input":{"schemaId":"Input"},\
"output":{"schemaId":"Output","path":"<state key>"},"root":<node>}
- Put the given input schema in schemas as "Input" and the given output schema as "Output". Every schema id a node \
names must exist in schemas, except tool results (see call).
- Every node is an object {"node":"<kind>",...}; every node but chain also has a unique short "label".
- State is one object that starts as the input. Each node writes its result under its "as" key; a node reads only \
input keys and keys an earlier node wrote. output.path names the key holding the final value, which must match Output.
- "{a.b}" in call args and node state maps is replaced from state; a placeholder that is the whole string keeps the \
value's type. It is a path, not an expression: compute a value in a code node first. instructions and code are \
literal text.

Nodes (only these):
- chain {"steps":[node,...]}: run in order.
- call {"via":"tool","tool","args","as"}: one tool call, no model. tool is a tool name listed by the user. Its result \
lands at "as" shaped as the tool's returns; the host supplies that schema, so write no "out" for it.
- code {"code","as"?}: one JavaScript function expression such as "(s) => ({ total: s.a + s.b })" over the full \
state; it returns new keys (merged into state when there is no "as"). No I/O and no Date: compare ISO dates as \
strings, or count days with const dn = d => { const [y,m,dd] = d.split('-').map(Number); const a = Math.floor((14-m)/12), \
yy = y+4800-a, mm = m+12*a-3; return dd+Math.floor((153*mm+2)/5)+365*yy+Math.floor(yy/4)-Math.floor(yy/100)+\
Math.floor(yy/400); }. Use code for exact work: lookups, filters, arithmetic, dates, comparisons, building results \
and the arguments of later calls. Never use it to read meaning from free text.
- judge {"state","out","as"}: typed questions about text, answered by a judge model. out names a question schema: a \
flat object whose property descriptions are the questions; a boolean property is a yes/no question, a string enum a \
choice. The answers land at "as"; the raw ones at "<as>$answers", where s['<as>$answers'].confidence.<property> \
is a choice's confidence and s['<as>$answers'].answers.<property>.noul a yes/no question's probability of yes. When \
the task says what to do with a text that does not settle a question, gate on these in a code node.
- route {"state","instructions","branches":{"<name>":{"criteria","body"}},"as"}: the judge chooses one branch by \
meaning and runs its body. Or {"valuePath","branches":{"<name>":{"body"}},"otherwise"?,"as"}: branch on a state \
string the workflow already holds (often set by a code node); no question is asked. At least two branches, each with \
a body; a branch with nothing to do has body {"node":"code","label":"<label>","code":"(s) => ({})"}. "as" records \
the choice as an object: read its .taken for the name of the branch that ran.
- map {"itemsPath","body","as","resultPath"?}: run body once per item of a state list; the body sees "item" and \
"item_index"; resultPath picks one key from each item's state. "as" is required.
- extract {"state","instructions","out","as","tools":[]}: a model copies facts present in its state into schema out; \
it invents nothing.
- decide {"state","instructions","out","as","tools":[]}: a model makes a judgment that needs a written answer. \
Prefer judge or route when a fixed set of answers fits.

Rules:
- Use only the listed tools. Perform every write the task asks for with a call node (an escalation or hand-off too, \
through its tool), and never report a write that no call node performed. Some listed tools are not needed.
- Judgment about free text goes to judge or route; exact work goes to code.
- Keep the workflow small: every judge, route, extract and decide node is a model call each time the workflow runs.\
"""

REACT_SYSTEM_PROMPT = """\
You are an operations agent. Complete the task for the run described, using the tools provided. Read what you need, \
perform every write the task asks for, and do not report actions you did not take. When you are done, reply with only \
a JSON object that matches the output schema, with no other text.\
"""

# The judge behind the python baseline's judge(question, text, answers) (halo_env.python_mode).
PY_JUDGE_SYSTEM_PROMPT = """\
You answer one question about a text. Reply with exactly one of the allowed answers, copied as written, and nothing \
else.\
"""

REPAIR_HEADER = "The workflow you returned was rejected, so nothing ran:"
REPAIR_FOOTER = "Reply with the corrected complete workflow JSON."


@dataclass(frozen=True)
class ToolSpec:
    """The prompt's view of one tool; built from a halo_worlds Tool or a few-shot record."""

    name: str
    description: str
    parameters: Mapping[str, Any]
    returns: Mapping[str, Any] | None = None
    effect: str = "read"


@dataclass(frozen=True)
class TaskSpec:
    """One concrete run of a recurring task, as the model sees it."""

    family_id: str
    request: str
    inputs: Mapping[str, Any]
    input_schema: Mapping[str, Any] | None
    output_schema: Mapping[str, Any] | None
    tools: Sequence[ToolSpec] = field(default_factory=tuple)
    app: str | None = None
    ask: str | None = None  # this run's own short request (ReAct only; the compiler gets the procedure)
    host_tools: Sequence[ToolSpec] = field(default_factory=tuple)  # js surface: host tools this family gets (extract_fields)


def compact_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, sort_keys=False)


def render_tool(tool: ToolSpec) -> str:
    lines = [f"- {tool.name} [{tool.effect}]: {tool.description.strip()}", f"  args: {compact_json(tool.parameters)}"]
    if tool.returns is not None:
        lines.append(f"  returns: {compact_json(tool.returns)}")
    return "\n".join(lines)


def render_tools(tools: Iterable[ToolSpec]) -> str:
    return "\n".join(render_tool(t) for t in tools)


def _schema_line(label: str, schema: Mapping[str, Any] | None) -> str:
    return f"{label}: {compact_json(schema) if schema is not None else 'not given; infer it from the request'}"


def render_compile_user_prompt(task: TaskSpec) -> str:
    """The user turn of the compile task; the dataset's ``prompt`` column."""
    return "\n".join(
        [
            f"Task: {task.request.strip()}",
            "",
            f"This run's input (each run passes its own input as the initial state): {compact_json(task.inputs)}",
            _schema_line("Input schema", task.input_schema),
            _schema_line("Output schema (the workflow's output must match it)", task.output_schema),
            "",
            "Tools:",
            render_tools(task.tools),
        ]
    )


def render_react_user_prompt(task: TaskSpec) -> str:
    """The user turn of the ReAct baseline: the same task and run; the tools travel as native tool schemas."""
    head = [f"Request: {task.ask.strip()}", ""] if task.ask else []
    return "\n".join(
        head
        + [
            f"Procedure: {task.request.strip()}",
            "",
            f"Input for this run: {compact_json(task.inputs)}",
            _schema_line("Output schema (your final reply must be one JSON object matching it)", task.output_schema),
        ]
    )


# --- few-shot ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FewShotExample:
    task: TaskSpec
    workflow: Mapping[str, Any]


def _tool_from_record(rec: Mapping[str, Any]) -> ToolSpec:
    return ToolSpec(
        name=rec["name"],
        description=rec.get("description", ""),
        parameters=rec.get("parameters") or {"type": "object", "properties": {}},
        returns=rec.get("returns"),
        effect=rec.get("effect", "read"),
    )


def load_fewshot(paths: Iterable[Path] | None = None) -> list[FewShotExample]:
    """The few-shot library: one JSON file per example with the task fields and a ``workflow`` that passes the real
    validator and dry run (tests/test_prompt.py checks the shape; scripts check the validator)."""
    files = sorted(FEWSHOT_DIR.glob("*.json")) if paths is None else [Path(p) for p in paths]
    examples = []
    for path in files:
        rec = json.loads(Path(path).read_text())
        task = TaskSpec(
            family_id=rec["family_id"],
            app=rec.get("app"),
            request=rec["request"],
            inputs=rec["inputs"],
            input_schema=rec.get("input_schema"),
            output_schema=rec.get("output_schema"),
            tools=tuple(_tool_from_record(t) for t in rec.get("tools", [])),
        )
        examples.append(FewShotExample(task=task, workflow=rec["workflow"]))
    return examples


def select_fewshot(
    library: Sequence[FewShotExample], n: int, *, family_id: str | None, app: str | None
) -> list[FewShotExample]:
    """The first ``n`` examples from another family and another app than the episode's, so an example never shows the
    answer to the task being compiled."""
    picked = [
        ex for ex in library if ex.task.family_id != family_id and (app is None or ex.task.app is None or ex.task.app != app)
    ]
    return picked[:n]


def build_compile_system_prompt(examples: Sequence[FewShotExample] = (), fmt: Any = None) -> str:
    """The compile system prompt, rewritten for ``fmt`` (a :class:`halo_env.emission.EmissionFormat`; JSON when None),
    with ``examples`` replied in that format."""
    base = fmt.system_prompt(COMPILE_SYSTEM_PROMPT) if fmt is not None else COMPILE_SYSTEM_PROMPT
    if not examples:
        return base
    encode = fmt.encode if fmt is not None else compact_json
    if encode is None:
        raise ValueError(f"the {fmt.name} format has no encoder, so it has no few-shot replies")
    parts = [base, "", "Examples of a request and the workflow to reply with:"]
    for i, ex in enumerate(examples, 1):
        parts += ["", f"### Example {i}", render_compile_user_prompt(ex.task), "Reply:", encode(ex.workflow)]
    return "\n".join(parts)


def render_repair_feedback(errors: Sequence[Mapping[str, Any] | str], *, max_errors: int = 8, footer: str = REPAIR_FOOTER,
                           header: str = REPAIR_HEADER) -> str:  # fmt: skip
    """The repair turn's user message: the validator's or dry run's own errors, never anything about unseen runs."""
    lines = [header]
    for err in list(errors)[:max_errors]:
        if isinstance(err, str):
            lines.append(f"- {err}")
            continue
        where = err.get("path") or ""
        code = err.get("code") or "error"
        lines.append(f"- {code}{' at ' + where if where else ''}: {err.get('message', '')}".rstrip())
    if len(errors) > max_errors:
        lines.append(f"- ... and {len(errors) - max_errors} more")
    lines.append(footer)
    return "\n".join(lines)


# --- token budget -------------------------------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """A conservative token estimate for budget checks without a tokenizer: JSON-heavy English runs ~3.2-4 chars per
    token on the Qwen3 and o200k vocabularies; 3.0 overestimates, so a pass here holds for the real tokenizers."""
    return (len(text) + 2) // 3
