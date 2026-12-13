"""The workflow-mode surface (WORKFLOW-MODE.md): what the model is shown when it writes a Pi codemode script, and how
its reply becomes the script. Both executors read the same script from the same reply: ``--mode codemode`` runs it
in Pi's QuickJS sandbox (:mod:`halo_env.codemode_mode`), and ``--format js`` compiles it to a workflow.

The system prompt follows Pi codemode's tool description (``DESCRIPTION_INTRO``, the globals list, then "Nested
tools:" with one ``### `name``` section per tool, as ``renderToolSection`` in pi's coding-agent extension at
:data:`halo_env.codemode_declarations.PI_CODEMODE_COMMIT`). Pi's globals for output, the store and tool search are
left out: a task script has none of them in workflow mode. The task's own globals come from the host: ``input``
(a prelude ``const input = {...};``), ``dates`` (the prelude of ``compiler/pairs/dates.js``) and ``models.classify``.

The tool sections go in the user turn with the task, so the system prompt is the same for every task. The rules
paragraph mirrors python mode's (:data:`halo_env.python_mode.PYTHON_SYSTEM_PROMPT`).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from halo_env.codemode_declarations import CodemodeTool, codemode_tool, render_declarations, render_tool_sample, to_codemode_identifier
from halo_env.prompt import TaskSpec, ToolSpec, _schema_line, compact_json

# The workflow-mode surface's version: what codemode and --format js prompts, rows and run meta carry as their
# prompt_version. Bump it on any change to the prompt, the prelude or the host tools. js-v1 (12-01): JUDGE in the
# prelude, tools.extract_fields listed after every family's tools. js-v2 (12-01): extract_fields listed only for
# families whose questions need extraction (host_tools_for). js-v3 (12-01, lead C5): the classify bullet ends with a
# TS declaration (Pi's renderDeclarations layout) stating that `questions` maps question ids to questions, as Pi's own
# error says ("context.questions must map question IDs to questions"), and that `answers` uses the same ids. Nothing
# else changed.
JS_SURFACE_VERSION = "js-v3"

# Lead 12-01: the prompt keeps this sentence (an "unclear" label is the model's option, Q6b decides the convention);
# run meta records it so a later change is visible.
UNCLEAR_SENTENCE = (
    'Give a choice question a label such as "unclear" when the task says what to do with a text that does not '
    "settle the question."
)

# Decided 12-01 (WORKFLOW-MODE.md): scripts pass the host prelude constant JUDGE to models.classify, so no vendor id
# appears in a prompt or a training row. The prelude declares it; the host decides which judge answers.
JUDGE_MODEL = '{ provider: "typesafe", id: "jev-latest" }'
JUDGE_CONSTANT: str | None = "JUDGE"
CLASSIFY_MODEL = JUDGE_CONSTANT or JUDGE_MODEL

# js-v3: the classify context and answer shapes as a declaration, rendered by Pi's renderDeclarations layout.
CLASSIFY_DECLARATION = render_declarations(globals_=(CodemodeTool(
    name="models.classify",
    description="`questions` maps each question id to a question: an object, not an array. `answers` uses the same ids.",
    signature=(
        f"(model: typeof {CLASSIFY_MODEL}, context: {{ state: object; questions: {{ [id: string]: {{ type: \"choice\" | \"score\" | "
        "\"bool\"; instructions: string; criteria: object | string[] } } }): Promise<{ answers: { [id: string]: { type: "
        "\"choice\" | \"score\" | \"bool\"; choice?: string; probabilities?: { [label: string]: number }; confidence?: number; "
        "score?: number; probability?: number } }; stopReason: string; errorMessage?: string }>"
    ),
),))  # fmt: skip

JS_SYSTEM_PROMPT = f"""\
You write one JavaScript script that performs a recurring task. The user describes the task, the tools of the system \
it runs against and one run's input. Reply with only the script: raw JavaScript (not JSON, no code fence), run as an \
async function body in a QuickJS sandbox: top-level `await` and `return` work. No Node, file system, network, or \
timers. The script handles every run of the task, not only the one shown: read run-specific values from `input` and \
from tool results, never copy them from the example into the script.
- `await tools.<name>({{ ...args }})` resolves to the object the tool's declaration returns, and rejects with an Error \
on failure. A refused call changes nothing.

Globals:
- `input`: this run's input, an object matching the input schema.
- `dates`: calendar dates written YYYY-MM-DD. `dates.isDate(value)`; `dates.daysBetween(a, b)`, whole days from a to \
b, positive when b is later; `dates.addDays(date, n)`; `dates.compare(a, b)`, -1, 0 or 1; `dates.weekday(date)`, 1 \
for Monday to 7 for Sunday. `Date` is not available.
- `JUDGE`: the decision model, the first argument of every `models.classify` call.
- `await models.classify({CLASSIFY_MODEL}, {{ state, questions }})`: a decision model answers typed questions about \
the JSON object `state`. Each question is {{ type: "choice", instructions, criteria: {{ <label>: <meaning> }} }}, \
{{ type: "score", instructions, criteria: [<lowest level>, ..., <highest level>] }}, or {{ type: "bool", \
instructions, criteria: {{ true: <meaning>, false: <meaning> }} }}. It resolves to {{ answers: {{ <question id>: \
answer }}, stopReason, errorMessage? }}, each answer {{ type: "choice", choice, probabilities, confidence }}, \
{{ type: "score", score, confidence }} (score is the expected level index, 0 to criteria.length - 1), or \
{{ type: "bool", probability }} (the probability of true). Its declaration:
```ts
{CLASSIFY_DECLARATION}
```
- `return` the run's result, an object matching the output schema.

Rules: perform every write the task asks for through a tool call (an escalation or hand-off too, through its tool), \
and never report a write you did not perform. Some listed tools are not needed. Exact work (lookups, arithmetic, \
dates, comparisons) is plain JavaScript; judgment about free text goes to models.classify, with the original text in \
state. {UNCLEAR_SENTENCE} Each classify call costs a model call each time the script runs.\
"""

# --- host tools ----------------------------------------------------------------------------------------------------
# Decided 12-01 (WORKFLOW-MODE.md): extraction of non-categorical values is a host tool, tools.extract_fields, listed
# for the families whose questions need extraction (lead answer 3, 12-01: "for families with extract nodes"). In Pi it is an extension tool; the compiler lowers it to an ``extract`` node. The
# declaration and the run_node request below are provisional until the compiler's lowering is fixed: both executors
# must send the same request.

EXTRACT_TYPES = {"string": "string", "integer": "integer", "number": "number", "boolean": "boolean"}
EXTRACT_FIELDS = ToolSpec(
    name="extract_fields",
    description=(
        "Read typed values out of free text: a model reads `text` and returns one value per entry of `fields`, typed "
        'as the entry says ("string", "integer", "number" or "boolean"). Pass the original text. Each call costs a '
        "model call each time the script runs."
    ),
    parameters={
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "the original text"},
            "fields": {"type": "object", "additionalProperties": {"type": "string", "enum": list(EXTRACT_TYPES)},
                       "description": "field name to type"},
        },
        "required": ["text", "fields"],
    },  # fmt: skip
    returns={"type": "object", "additionalProperties": {"type": ["string", "integer", "number", "boolean"]}},
)
HOST_TOOLS: tuple[ToolSpec, ...] = (EXTRACT_FIELDS,)
# A family needs extraction when one of its oracle questions asks for a value read out of a text (a count, an hour, a
# name) rather than a judgment over fixed options. Those families, and only those, get ``tools.extract_fields``.
EXTRACTION_QUESTION_TYPES = frozenset({"integer", "number", "string"})


def host_tools_for(family: Any) -> tuple[ToolSpec, ...]:
    """The host tools ``family``'s scripts may call: ``extract_fields`` when a question needs extraction and the family
    has no tool of that name itself, else none."""
    questions = getattr(family, "questions", None) or {}
    needs = any(isinstance(q, dict) and q.get("type") in EXTRACTION_QUESTION_TYPES for q in questions.values()) \
        if isinstance(questions, dict) else False
    own = {t.name for t in getattr(family, "tools", ())}
    return tuple(t for t in HOST_TOOLS if needs and t.name not in own)


def extract_request(args: Any) -> tuple[dict[str, Any] | None, str | None]:
    """``(run_node request, None)`` for one ``tools.extract_fields(args)`` call, or ``(None, why)`` when the arguments
    do not fit its declaration. The request is the one an ``extract`` node sends: the text as the user turn and an
    object schema with every field required."""
    if not isinstance(args, dict) or set(args) - {"text", "fields"}:
        return None, "extract_fields takes { text, fields }"
    text, fields = args.get("text"), args.get("fields")
    if not isinstance(text, str):
        return None, "extract_fields: text must be a string"
    if not isinstance(fields, dict) or not fields:
        return None, "extract_fields: fields must be a non-empty object of field name to type"
    bad = sorted(k for k, v in fields.items() if not isinstance(v, str) or v not in EXTRACT_TYPES)
    if bad:
        return None, f"extract_fields: fields {', '.join(bad)} need a type among {', '.join(EXTRACT_TYPES)}"
    schema = {"type": "object", "properties": {k: {"type": EXTRACT_TYPES[v]} for k, v in fields.items()},
              "required": list(fields), "additionalProperties": False}  # fmt: skip
    return {"schema": schema, "user": text}, None


def extract_value_problem(fields: dict[str, str], value: Any) -> str | None:
    """Why ``value`` is not an object typed by ``fields`` (the interpreter fails an extract node whose answer does not
    match its schema), or None."""
    if not isinstance(value, dict):
        return f"extract_fields: the model answered {type(value).__name__}, not an object"
    for name, kind in fields.items():
        v = value.get(name)
        ok = {
            "string": isinstance(v, str),
            "integer": isinstance(v, int) and not isinstance(v, bool),
            "number": isinstance(v, (int, float)) and not isinstance(v, bool),
            "boolean": isinstance(v, bool),
        }[kind]  # fmt: skip
        if not ok:
            return f"extract_fields: {name} should be {kind}, the model answered {json.dumps(v)[:80]}"
    extra = sorted(set(value) - set(fields))
    return f"extract_fields: unexpected fields {', '.join(extra)}" if extra else None


REPAIR_HEADER = "The script you returned was rejected, so nothing ran:"
REPAIR_FOOTER = "Reply with the corrected complete script."
LENGTH_NUDGE = "Your previous reply was cut off before the script was complete, so nothing was recorded. Reply with the complete script now."
EMPTY_NUDGE = "Your previous reply contained no script, so nothing was recorded. Reply with the complete script now."

_THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
_FENCE = re.compile(r"```(?:javascript|js|typescript|ts|mjs)?[ \t]*\n(?P<body>.*?)```", re.DOTALL | re.IGNORECASE)


def tool_section(tool: Any) -> str:
    """One tool as Pi's ``renderToolSection`` writes it: a ``### `id``` heading, then the tool's sample."""
    cm = codemode_tool(tool)
    ident = to_codemode_identifier(cm.name)
    heading = f"### `{ident}`" if ident == cm.name else f"### `{ident}` (`{cm.name}`)"
    return f"{heading}\n{render_tool_sample(cm).strip()}"


def render_js_user_prompt(task: TaskSpec) -> str:
    """The user turn: the task, this run's input, the schemas, then Pi's "Nested tools:" sections (the family's tools,
    then the host tools this family gets)."""
    lines = [
        f"Task: {task.request.strip()}",
        "",
        f"This run's input (each run gets its own input as `input`): {compact_json(task.inputs)}",
        _schema_line("Input schema", task.input_schema),
        _schema_line("Output schema (the script's return value must match it)", task.output_schema),
    ]
    sections = [tool_section(t) for t in (*task.tools, *task.host_tools)]
    if sections:
        lines += ["", "\n\n".join(["Nested tools:", *sections])]
    return "\n".join(lines)


def extract_script(reply: str) -> tuple[str | None, str | None]:
    """``(script, None)`` or ``(None, why)``: the first fenced block when the reply has one, else the whole reply
    (reasoning in a leading ``<think>`` block is dropped)."""
    body = _THINK.sub("", reply or "", count=1).strip()
    fenced = _FENCE.search(body)
    script = fenced.group("body") if fenced else body
    if not script.strip():
        return None, "empty reply: no script"
    return script.strip("\n") + "\n", None


# --- the prelude ---------------------------------------------------------------------------------------------------

_DATES_SOURCE: str | None = None


def dates_source() -> str:
    """The ``dates`` prelude: ``$HALO_DATES_JS``, else compiler/pairs/dates.js in this checkout (CODE_HELPERS_SOURCE
    of AgentRun branch (b), verbatim), so code mode and the compiled workflow share one source."""
    global _DATES_SOURCE
    if _DATES_SOURCE is None:
        path = os.environ.get("HALO_DATES_JS") or str(Path(__file__).resolve().parents[2] / "compiler" / "pairs" / "dates.js")
        _DATES_SOURCE = Path(path).read_text(encoding="utf-8").rstrip("\n") + "\n"
    return _DATES_SOURCE


def prelude(inputs: Any) -> str:
    """What the host prepends to a script: ``const input = ...;`` on one line, the judge constant when there is one,
    then ``dates``."""
    judge = f"const {JUDGE_CONSTANT} = {JUDGE_MODEL};\n" if JUDGE_CONSTANT else ""
    return f"const input = {json.dumps(inputs, ensure_ascii=False)};\n{judge}{dates_source()}"


def prelude_lines(inputs: Any) -> int:
    return prelude(inputs).count("\n")
