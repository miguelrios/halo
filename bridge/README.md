# agentrun_bridge

Run AgentRun workflows from Python. The interpreter is TypeScript; this package keeps one `agentrun-dsl host`
process per Python process and talks to it in JSON-RPC 2.0 over stdio (protocol `agentrun-host/1`, documented
upstream in `docs/host-integration.md`, "A host in another language"). The interpreter calls back into Python
for every model call, typed question, tool call and (optionally) code node, so Python keeps its models, tools and
budgets. Standard library only.

```python
from agentrun_bridge import Runner, Reply, openai_run_node, openai_run_judge

runner = Runner()
runner.validate(workflow, inputs)    # {"ok", "errors": [{"code", "path", "message"}], "warnings"}
runner.dry_run(workflow, inputs)     # {"ok", "errors", "report"}: runs every node with synthetic answers
runner.compile(script, tools)        # workflow mode: {"ok", "diagnostics", "facts"} plus "workflow" when ok
runner.check(script, tools)          # the same without the workflow
result = runner.run(workflow, inputs,
                    run_node=openai_run_node("http://127.0.0.1:8000/v1", "my-model"),
                    run_judge=openai_run_judge("http://127.0.0.1:8000/v1", "my-model"),
                    run_effect=lambda request: world.call(request["node"]["tool"], request["input"]),
                    limits={"timeout_s": 60, "max_effects": 20})
result["ok"], result["output"], result["counters"], result["trace"]
```

## What a run returns

| Key | |
| --- | --- |
| `ok` | `True` when the run completed |
| `status` | `complete`, `escalated` or `error` |
| `output` | the workflow's output (when `ok`) |
| `state` | the run's final state, including each typed question's answers at `<as>$answers` |
| `error` | `None`, or a dict with `name`, `message` and usually `code` (below) |
| `counters` | `model_calls`, `judge_calls`, `effects`, `code_calls`, `prompt_tokens`, `completion_tokens`, `wall_ms` |
| `trace` | `{"kind": "call", "method", "label", "ms", "ok", "error"?}` per adapter call, and `{"kind": "event", ...}` per interpreter event (`limits={"events": False}` turns those off) |

## Why a run failed

`error["code"]` says whose failure it was:

| `code` | Meaning | Extra keys |
| --- | --- | --- |
| `adapter_error` | `run_node`, `run_judge` or `run_code` raised: the host's model or code side failed (endpoint down, unparseable answer) | `adapter`, `label`, `exception` (the Python exception's class name) |
| `effect_failed` | `run_effect` raised: the tool refused the call | `adapter`, `label`, `exception` |
| `limit_exceeded` | a `max_*` limit stopped the run | |
| the interpreter's own | e.g. `input_invalid`, `workflow_invalid`, `output_invalid` (a model answer did not match its schema), `effect_outcome_unknown` | `problems`, `stage`, ... |

Without a `code`: `{"name": "escalated", "escalation"}` (the workflow escalated; `status` is `escalated`),
`{"name": "TimeoutError"}` (the run passed `timeout_s`, e.g. a code node that loops) and `{"name": "HostCrashed"}`
(the host process died: infrastructure).

## The adapters

Each is a plain callable taking the interpreter's request as a dict (every request also carries `run` and
`executionPath`), plus `cancelled`, a `threading.Event` set
when the interpreter abandons the call (a cancelled run, an effect past its deadline). Calls run on a thread
pool, so a `map` node's items and concurrent runs proceed in parallel.

| Callable | Request (main keys) | Answer |
| --- | --- | --- |
| `run_node` | `label`, `kind`, `system` (list of strings), `user`, `schema`, `review` | a value matching `schema`, or `Reply(value, {"prompt_tokens", "completion_tokens"})` |
| `run_judge` | `label`, `kind`, `questions` ({id: {type, instructions, criteria}}), `state`, `decisionId` | `{"answers": {id: answer}, "usage"?: {"input_tokens", "output_tokens"}}`; an answer is `{"type": "noul", "noul": p}`, a `choice` with `probabilities` and `confidence`, or a `score` with `legend` and `confidence` |
| `run_effect` | `node` (with `tool`, `via`), `input` (the resolved args), `schema`, `attempt`, `deadlineMs`, `idempotencyKey` | the tool's result, matching the node's `out` schema |
| `run_code` | `node`, `state`, `ctx` | the code node's result (only with `Runner(trusted=False)`) |

Raise to fail the node. An exception with a `data` dict naming a `retryClass` (`timeout`, `http_5xx`, `http_429`,
`connection`, `exit`) is retried as far as the call node's `retry` allows; any other failure is not retried.

## OpenAI-compatible model adapters

`openai_run_node(base_url, model, *, api_key=None, temperature=0, max_tokens=2048, extra_body=None)` asks for
JSON matching the node's schema (`response_format: json_schema`); if the server refuses that, it falls back to
plain text, parses the first JSON object, and remembers the refusal. It offers the model no tools.

`openai_run_judge(base_url, model, *, logprobs=True, top_logprobs=20, extra_body=None, harmony=None,
fallback="text")` asks each question as a one-token answer (`yes`/`no`, a letter per option, a digit per level)
and reads the probabilities from that token's top logprobs: each label's mass, summed over case and spacing
variants and over a long label's first piece ("unc" for "unclear"; a piece of one character, or one that begins
two labels, counts for nothing), renormalized over the labels. A choice's and a score's `confidence` is derived
from the distribution (`confidence_source: "derived"`).

| Model | How it is asked |
| --- | --- |
| any chat model | `/v1/chat/completions`, `max_tokens` 1, `logprobs`, and `return_tokens_as_token_ids: false`, so a vLLM server started with `--return-tokens-as-token-ids` (GRPO's rollout server) still names its tokens. A server that rejects that key with a 400 naming it is asked without it from then on. |
| Qwen3 (by name) | the same, with `chat_template_kwargs.enable_thinking: false` unless `extra_body` sets it |
| gpt-oss (by name, or `harmony=True`) | harmony spends its first token on a channel header, so: `POST {root}/tokenize` with the chat messages and `reasoning_effort: low`, append the ids of `<|channel|>final<|message|>` (fetched once from `/tokenize`), then `POST /v1/completions` with those ids, `max_tokens` 1, `logprobs` 20, `return_tokens_as_token_ids: false`. Needs vLLM (or a server with its `/tokenize`). |

When no label has any mass (no logprobs came back, or every token is a "token_id:N"), `fallback="text"` asks once
more for a short reply (`max_tokens` 1024, reasoning effort low for gpt-oss) and reads the label from it: the
whole reply, else exactly one label as a whole word; a one-token reply that already is a label is used without
asking again. That answer is one-hot and the result says it has no probability behind it:
`confidence_source: {id: "uncalibrated"}` and `calibrated: false` (a fully logprob-read result has `calibrated:
true`). The engine records `confidence_source` in the decision receipt; a workflow's own confidence gate does not
see it, and reads a one-hot answer as confidence 1. `fallback="error"` raises instead, for runs whose gates must
see real probabilities. A reply that names no label, or several, raises (an `adapter_error` on runJudge).

## Node

The host needs Node >= 24.22.3. `find_node()` takes, in order: `$AGENTRUN_NODE`; `node` on `PATH` if new enough;
a previously downloaded copy; else it downloads the official Node 24.22.3 `.tar.gz` for linux-x64 or
linux-arm64 from nodejs.org, checks it against the SHA-256 pinned in `_node.py`, and unpacks only `bin/node`
and its license into `$AGENTRUN_NODE_CACHE` (default `~/.cache/agentrun-bridge`). Nothing is installed; parallel
processes share one download through a file lock. Measured: 1.6 s cold on a fast link, then a stat. An
`$AGENTRUN_NODE` below the floor is refused. A bundle built by `scripts/vendor_host.sh <checkout>` also checks the
floor itself (taken from the package's `engines.node`); a pin copied with `--prebuilt` does not, so a host started
by hand with an older Node fails on whatever it reaches first.

## The host bundle

`agentrun_bridge/vendor/` holds the host as one file, `bin/agentrun-host.mjs` (the `@parcha/agentrun-dsl` CLI
with its one dependency, typebox, inlined by esbuild, about 1 MB), the workflow schema it loads at runtime,
and the Apache-2.0 and MIT licenses. `SOURCE.json` names the AgentRun commit and each file's SHA-256. Plain
files: no submodule, no symlink, no `node_modules`, each well under 10 MB. Rebuild it from a built AgentRun
checkout with `scripts/vendor_host.sh <checkout>`, or copy an already-built pin byte for byte with
`scripts/vendor_host.sh --prebuilt <pin folder> <agentrun git repo> <commit>` (the vendored host then has the
pin's sha256, which tests pinned to it check). The vendored host is halo/integration 00ff5b5a19, copied byte for byte
(sha256 75d1bb6d…1063). `$AGENTRUN_HOST_JS` (or `Runner(host_js=...)`) points at
another host, for example a checkout's `packages/dsl/dist/cli.js`.

## Isolation

`Runner(confine=True)` (the default) starts Node under its permission model: the host may read its own files
and nothing else, write nothing, and start no process or worker. That matters because a workflow's `code`
nodes run inside the host, and the interpreter's code lint is not a boundary: `(0, eval)` reaches `process`.
The tests prove a code node can read a local file unconfined and cannot when confined. What confinement does
not stop: network access from a code node, and CPU or memory use. A code node that never returns blocks the
host; the run's `timeout_s` then cancels, and if the host does not answer within 5 s the Runner kills and
restarts it, which also fails every other run in flight on that process.

`Runner(trusted=False)` goes further: the host refuses a workflow with code nodes (error `-32001`) unless the
caller passes `run_code`, and then each code node is a call back into Python.

## Processes and threads

A `Runner` keeps two host processes: one for runs, one for `validate`, `dry_run` and `inspect`. On a trusted host
those checks evaluate code nodes (validate does when given inputs), so a check gets `check_timeout` (default 30 s)
and, past it, returns a `TIMEOUT` error and restarts only the check process; runs in flight are untouched.
`default_runner()` gives a shared Runner per Python process. A Runner is safe to use from many threads at once
(runs multiplex over the one pipe). After a `fork` (Ray workers, multiprocessing) the
child sees a foreign pid and starts its own host on first use. A host that exits is restarted on the next call;
`runner.restarts` counts restarts.

## Tests and examples

```sh
PYTHONPATH=.:../halo_env:../worlds python -m unittest discover -s tests   # 71 tests: real host, fake adapters, a fake OpenAI server, a stand-in pre-workflow-mode host (tests/old_host); no network. Without halo_env importable the two codemode comparisons in test_caught_effect skip
python examples/toy_tool.py                    # the five-node refund workflow with a Python tool backend
python examples/fake_openai_judge.py           # the same, judged through logprobs from a fake OpenAI server
python examples/bench_overhead.py              # per-call overhead with instant adapters
```

Overhead measured with `bench_overhead.py` (confined host, events on, a loaded 48-core box): cold start plus the
first validate 184 ms; warm `validate` 1.2 ms p50 / 2.0 ms p95; warm five-node run (two tool calls, a typed
question, a model call, a code node) 10.7 ms p50 / 17.6 ms p95; 95 runs/s from 16 threads on one host. With
events off and no confinement the run is 7.3 ms p50 and 200 runs/s.
