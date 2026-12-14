# What the compile prompt exposes of AgentRun

The compile system prompt (`halo_env/prompt.py`, `PROMPT_VERSION = "compile-v1"`) teaches a subset of the AgentRun
language (`@parcha/agentrun-dsl` 0.1.0-beta.80, the host vendored in `bridge/`). The interpreter accepts the whole
language; the prompt names only what these tasks need, so a small model spends its context on the task.

## Node kinds: 8 of 17

| Exposed | Why |
|---|---|
| `chain` | Sequence; every workflow's root. |
| `call` (`via: tool` only) | The only way to read or write the world. Shell and executor transports are host integration. |
| `code` | Exact work: lookups, arithmetic, dates, joins, building the arguments of later calls. 19 of 24 gold workflows need no model call at all. |
| `judge` | One typed question per property about free text (choice, yes/no), with confidences in `<as>$answers`. |
| `route` | Both forms: a judge choosing a branch by meaning, and `valuePath` branching on a string the workflow already holds (the common one: a code node decides, the route acts). |
| `map` | Batch families (refund every return, remind every overdue invoice): a code node builds the list, `map` runs a `call` per item. |
| `extract` | Numbers or strings that are in the text but are no fixed choice (`bookings.request_from_email` needs a head count and an hour). |
| `decide` | A judgment that needs a written answer. Kept for completeness; no gold workflow uses it. |

| Left out | Why |
|---|---|
| `agent` | Open-ended tool use inside the workflow is the behavior the compile step replaces. |
| `report`, `artifact` | Prose and file deliverables; every task here returns a typed object. |
| `parallel` | Order rarely matters at this size; `map` covers fan-out. |
| `loop` | No task needs an unbounded retry; a predicate language would be needed for `until`. |
| `escalate` | The worlds escalate through a tool (`escalate`, `escalate_ticket`, `request_review`) plus an output value, so an escalation is an ordinary `call`. A run-level escalation is graded as a failed run. |
| `workflow` | Sub-workflows: one level is enough here. |
| `pick`, `sift` | Item selection by Jev; `judge` plus `code` covers it at these list sizes. |

## Fields and features left out

- Predicates (`field_true`, `in`, `gte`, `lt`, `empty`, `ask`, ...): only `loop`, `escalate`, `requires` and call
  `poll` take them, and none of those is exposed. Thresholds go in a code node over `<as>$answers`.
- `route.unsure`, `requires`, `sopSection`, `effort`, `thinking`, `verify`, `tier`, `budget_usd`, `retry`, `poll`,
  `produces`, `metadata`, `maxConcurrency`: host policy or reliability knobs the task does not exercise.
- `call.out` and `deadline_s`: the environment supplies them (next section).

## What the host supplies

A `call` node names its tool; `halo_env.backends.attach_result_schemas` adds `"out": "R_<tool>"`, the tool's result
schema (`Tool.returns`) under that id, and `deadline_s: 30` before validation, keeping anything the workflow wrote
itself. Result schemas were 59% of the bytes of the hand-written gold workflows and copying them is no part of the
skill being trained. Without this step the real validator refuses every call node ("out schema required").

## Size

Measured with the real tokenizers (`scripts/measure_prompt_tokens.py`, all 34 families):

| Tokenizer | System | System + 2 examples | User median | User max | Zero-shot max | Two-shot max | SFT target median / max |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen/Qwen3-8B | 1,071 | 2,744 | 1,825 | 2,345 | 3,416 | 5,089 | 684 / 1,095 |
| unsloth/gpt-oss-20b-BF16 | 1,061 | 2,768 | 1,919 | 2,455 | 3,516 | 5,223 | 699 / 1,105 |

The largest user prompt is `inventory.supplier_notice`. The chat template adds a few dozen tokens (gpt-oss harmony
adds its system header, about 60). The tests hold the prompt to 6,000 (zero-shot) and 8,000 (two-shot) tokens with a
chars/3 estimate, which overcounts these tokenizers by about 40%.
