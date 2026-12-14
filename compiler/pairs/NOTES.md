# Script → workflow pairs: lowering conventions and problems common to all pairs

Each `<family>/` holds `script.js` (Pi codemode dialect), `workflow.json` (the hand lowering) and `NOTES.md`.
`check.py` runs both on the same items. `python3.12 compiler/pairs/check.py [family ...] [seeds]`:
- the workflow goes through the bridge Runner with the gold harness's adapters, the same path as `worlds/gold/try.py`;
- the script runs unchanged in Pi's QuickJS codemode (`@earendil-works/pi-codemode` 1.7.0, `codemode_runner.mjs`),
  with the prelude `const input = ...;` plus `dates.js`, and tools proxied to a fresh world of the same item;
- the gold workflow also runs, for effect counts.

A seed agrees when both runs pass, return the same output and leave an identical world snapshot. Mutation check: a
script mutant (`Math.max(1, …)`) and a workflow mutant (fold seeded with 1) both showed up as disagreements.

Target interpreter: the bridge's vendored `@parcha/agentrun-dsl` at c86874b2 (beta.80).

Setup to re-run: pi-codemode 1.7.0 and quickjs-wasi are vendored in `halo_env/codemode_host/node_modules`
(`halo_env/codemode_host/THIRD_PARTY_NOTICES.md`), the default; `LANEF_QJS` points at another install. Node 22.19+ on
`PATH`.

```sh
python3.12 compiler/pairs/check.py 0-99
```

Not exercised: the runner injects `models.classify` as a sandbox global answered by the oracle. Pi's own
`resolveModel` and `checkClassifierContext` (packages/durable/src/codemode/models.ts) did not run. I checked by
reading the source: the classify context has the shape they accept, and the model literal names a catalog id
(`typesafe/jev-latest`, packages/ai/catalog/providers/typesafe.ts).

## Conventions the hand lowering follows (what compiler v0 would emit)

| Script | Workflow |
| --- | --- |
| `input.x` | state key `x` (the input object is the initial state) |
| `const r = await tools.T(args)` | `call` via tool, `as: "T_<n>"`, `out: "R_T"` (the tool's declared result schema), `deadline_s: 10` (a compile option, host policy). `r` aliases `T_<n>` |
| `const { a } = await tools.T(...)` | the same call. `a` aliases the path `T_<n>.a` and emits no node |
| `await Promise.all([tools.A(..), tools.B(..)])` | `parallel`, one call per branch. Destructured results alias as above |
| args that are plain references or literals | inlined: `"{T_1.order.id}"`. A whole-string placeholder keeps the type |
| straight-line code between effect points | one `code` node with no `as`. It returns its live-out variables, which merge as top-level state keys named after the variables |
| `if (c)` whose arms hold an effect or a return | the preceding code node also returns `if_L<line>: c ? 'then' : 'else'`, followed by `route` with `valuePath: "if_L<line>"` |
| `if (c) { ...; return x } rest` | `route { then: ...; result = x, else: rest }`. Every leaf writes `result`, the workflow's `output.path` |
| `return {...}` | `code` with `as: "result"` |
| `for (const x of arr)` with an effect inside | `map` with `maxConcurrency: 1` (for...of is sequential) and `itemsPath` = arr's path. `x` aliases `item` |
| `continue` in a pure region of a loop body | the code node returns early with `next_L<line>: 'continue'`, followed by a route |
| `acc += v` after an effect in the loop | per-iteration delta at `resultPath`, then a fold code node after the map |
| `models.classify(m, {state, questions})` | `judge`, `state` interpolated, `out` = a question schema built from `questions`, `metadata.classify_model` = m |
| `r.answers.<id>.choice` / `.confidence` / `.probabilities` | `r$answers.answers.<id>.…`, the same shape as Pi's ClassifierChoiceAnswer |
| `r.answers.<id>.probability` (bool) | `r$answers.answers.<id>.noul`: Pi says `bool`/`probability`, AgentRun says `noul`/`noul` |
| node labels | `L<line> <what>`, so traces and compile errors point back to the script |

## Problems common to all pairs

1. **`dates` is not in the vendored interpreter.** A code node calling `dates.daysBetween` passes `validate` and
   fails at run time with `dates is not defined` (probed). The helper is on agentrun `feat/code-dates`
   (eb1e73cd36, branch (b)), which is not on origin/main and not in c86874b2. The late-delivery workflow inlines
   `CODE_HELPERS_SOURCE` (2.9 KB) in its code node. Once (b) lands and the bridge re-vendors, the inline goes away.
   Until then the compiler inlines it wherever a region names `dates`.
2. **The language has no `each` node.** The spec's "for...of becomes each" is `map` with `maxConcurrency: 1`.
   Bounded by the array length, so the effect bound is `len(arr) × effects per body`.
3. **Booleans cannot route.** `valuePath` takes a string, so every `if` costs a code-node selector
   (`'then'`/`'else'`). A route needs at least 2 branches, so an `if` with no else and no return needs a no-op arm
   (`code s => ({})`). These pairs never hit that case: every effectful `if` ends in `return` or `continue`.
4. **Early returns nest.** The rest of the script becomes the `else` arm, so depth grows by one per early return
   (churn: 3 levels). This is correct and checkable, but deep. A v1 rewrite can fold a run of
   `if (v === 'lit') return` on one variable into a single route with literal branches.
5. **Validator blind spot (probed).** After the first code node the validator stops checking state paths.
   Mutated copies of the late-delivery workflow behave like this:
   - `{credti}` in the L16 args: `validate` ok;
   - `{get_order_9.order.customer_id}` in the L6 args: `validate` ok;
   - `{order_idd}` in the L1 call, before any code node: `STATE_PATH_UNPRODUCED`.

   `dry_run` on the `{credti}` copy also returns ok, because its routes follow synthetic data and need not reach
   L16. So a mistyped path after a code node can pass both and fail only at run time, on the seeds that take
   that arm. The compiler
   must run its own def-use check. It has the variable map, so this is cheap. That check should also flag names that collide with input
   keys, `item`, `item_index`, `result`, `T_<n>` keys, or contain `$`.
6. **Literal `{word}` in args is interpolated.** There is no escape. The compiler must hoist any literal that
   matches `\{[A-Za-z0-9_.$]+\}` into a code node and pass it by whole-string placeholder. Not hit here.
7. **Code nodes are trusted host JavaScript.** In workflow mode their bodies are model-written. The engine's
   denied-globals check is a lint, not a boundary (code-exec.ts says so). The compiler's own refusal list covers
   the dialect, but runs on untrusted output should use `Runner(trusted=False)` with `run_code` isolation
   (QuickJS would keep the same semantics as code mode).
8. **Line numbers.** In Pi the prelude is prepended to the script, so the compiler must compile the script alone,
   with `input` and `dates` as known globals, to report script-relative `line:col`.
9. **The model argument.** Pi's `resolveModel` wants `{provider, id}`. The scripts pass a literal
   `{ provider: "typesafe", id: "jev-latest" }`, which runs unchanged in Pi and becomes judge `metadata`. The dialect
   should freeze this literal, or a prelude constant, before Dec 2 18:00.

## Risk for the 24-family tripwire (not in these pairs)

**`bookings.request_from_email` (dev) needs numeric extraction, which Pi's `models` surface lacks.** Gold uses an
`extract` node for three integers: attendees, start_hour and hours. In Pi codemode, `models` offers only the
catalog, `classify` (choice / score / bool) and `generateImages`, with no chat or extraction call. `score` takes
2 to 10 levels, so start_hour (0-23) does not fit. These options need a decision before the Dec 2 18:00 freeze:

- (a) Ask each integer as a `choice` with string labels ("0".."23", "1".."12", "1".."N"). This needs no new
  dialect, lowers to a judge with an enum, and AgentRun allows up to 240 options. It is ugly for the model to
  write, and the oracle and judge must map labels to integers.
- (b) Add an extraction call to the dialect, for example `models.extract(model, {state, schema})`, lowered to
  an `extract` node. Pi does not have it, so the script no longer runs unchanged in Pi codemode. This breaks
  the one rule unless the host also injects it there as a global.
- (c) Parse the integers with regex in plain code. This is against the house rule (code never reads meaning
  from prose) and is brittle on paraphrased messages.
