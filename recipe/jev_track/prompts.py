"""System and user prompt renderers for the Jev-node data track.

Track J1 uses Halo's exact ``js-v3`` surface (``halo_env.js_surface.JS_SYSTEM_PROMPT`` + ``render_js_user_prompt``).
Track J2 uses a dedicated, gated ``jev-dsl-v1`` system prompt derived verbatim from AgentRun's ``language.md`` and
``jev-decisions.md`` so native DSL v2 JSON workflows stay strictly gated on this prompt and never leak into ``js-v3``
or general chat.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from halo_env.prompt import TaskSpec, _schema_line, compact_json, render_tools

JEV_DSL_PROMPT_VERSION = "jev-dsl-v1"

JEV_DSL_SYSTEM_PROMPT = """\
You author AgentRun v2 workflows with Jev decision nodes. Reply with exactly one valid AgentRun workflow JSON object: \
no prose, no code fences. Handle every run of the task: read run-specific values from state and tool results, never \
hardcode values from the example input.

Document: {"v":2,"name":"<kebab-case>","schemas":{"<id>":<JSON Schema>},"input":{"schemaId":"Input"},\
"output":{"schemaId":"Output","path":"<state key>"},"root":<node>}
- Put the input schema in schemas as "Input" and the output schema as "Output". Every schema id named by a node \
must exist in schemas (call tool results also declare their output schema).
- State is one object starting as input. Each node writes under "as" (code without "as" merges returned object keys). \
Engine keys with "$" are read-only: "<as>$answers" (raw judge answers & confidences) and "<as>$verify" (verifier drives).
- "{dot.path}" interpolates state in state maps, call args, pick/sift describe ("{item...}"), and escalate.summary. \
instructions and code are literal text.

Jev judgment nodes (typed questions, one request each, no tools):
- judge {"node":"judge","label","state","out","as"}: flat question schema "out". Each property's description is the \
question: boolean -> yes-probability (Noul, read s['<as>$answers'].answers.<p>.noul for thresholds != 0.5); \
string enum -> choice (read s.<as>.<p> & s['<as>$answers'].confidence.<p>); \
integer with minimum:0, maximum:N-1, criteria:[l0,...,lN-1] (2..10 levels) -> expected score (read \
s['<as>$answers'].answers.<p>.score & s['<as>$answers'].confidence.<p>). Batch independent questions over the same state.
- pick {"node":"pick","label","itemsPath","describe","instructions","state"?,"allowNone":true|false,"as"}: chooses one \
item from itemsPath; returns {index, item, none, option}. Use allowNone:true when no candidate may fit.
- sift {"node":"sift","label","itemsPath","describe"?,"state"?,"out","keep":{"path":"<q>|<q>.confidence","gte"?},"as"}: \
judges every item in itemsPath and retains passing items in order at <as>.items.
- route (semantic) {"node":"route","label","state","instructions","branches":{"<name>":{"criteria"?,"body"}},"unsure":{"branch","gte"},"as"}: \
judge selects a branch; if confidence < gte, runs unsure.branch and sets <as>.unsure=true.
- route (deterministic) {"node":"route","label","valuePath","branches":{"<name>":{"body"}},"otherwise"?,"as"}: \
zero judge calls; dispatches on a state string computed earlier (e.g. a code node applying thresholds to judge output).

Control, effect, and verification nodes:
- chain {"node":"chain","steps":[...]} | parallel {"node":"parallel","label","branches":[...]}
- code {"node":"code","label","code":"(s) => ({ ... })","as"?}: pure synchronous JS for lookups, arithmetic, thresholds.
- call {"node":"call","label","via":"tool","tool","args","out","as","deadline_s":30}: one host tool call.
- map {"node":"map","label","itemsPath","body","as","resultPath"?}
- escalate {"node":"escalate","label","when":<predicate>,"kind","stage","summary"}: halts the run with status="escalated" \
(use ONLY when the task asks for workflow escalation; when the task names a handover tool and an output schema, call the \
handover tool and return the output instead).
- extract / decide {"node":"extract"|"decide","label","state","instructions","out","as","tools":[],"verify"?}: \
optional verify {"out":<bool question schema>,"maxDrives":2,"override":{"below":0.3}} checks groundedness via judge.

Predicates (for escalate.when): field_true {path}, field_equals {path,value}, in {path,values}, lt {path,n}, gte {path,n}, \
count_gte {path,n}, empty {path}, not {of}.

Rules: Ask Jev only what needs judgment; compute exact arithmetic, lookups, and thresholds in code, then route by \
valuePath rather than asking a second semantic route. Always handle uncertainty explicitly.\
"""


def render_dsl_user_prompt(
    task: TaskSpec,
    *,
    expect_escalation: bool = False,
    extra_note: str = "",
) -> str:
    lines = [
        f"Task: {task.request.strip()}",
        "",
        f"Example input (each run passes its own input): {compact_json(task.inputs)}",
        _schema_line("Input schema", task.input_schema),
        _schema_line("Output schema", task.output_schema),
    ]
    if task.tools:
        lines += ["", "Tools:", render_tools(task.tools)]
    else:
        lines += ["", "Tools: none (use pure state, Jev judgment nodes, and code)."]
    if expect_escalation:
        lines += [
            "",
            "Escalation contract: when the uncertainty or failure condition holds, halt the workflow using an "
            "AgentRun `escalate` node (returning status='escalated').",
        ]
    if extra_note:
        lines += ["", extra_note.strip()]
    return "\n".join(lines)


def make_sft_row(
    row_id: str,
    system_prompt: str,
    user_prompt: str,
    assistant_content: str,
    meta: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "id": row_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_content},
        ],
        "meta": dict(meta),
    }
