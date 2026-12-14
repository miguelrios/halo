## Notes the checker cannot show

- **`bool` questions** take exactly `criteria: { true: "...", false: "..." }`; `choice` takes 2 or more options, `score` takes 2 to 10 levels as an array. The refusal's rewrite says so.
- **`dates.weekday`** returns 1 for Monday to 7 for Sunday (ISO), not 0 to 6.
- **The model argument** is `JUDGE` (a host prelude constant); it is recorded as judge metadata, and the host decides which judge answers.
- **A tool without `effect: "read"` counts as a write**, and a loop over it runs one item at a time.
- **`.then` (accepted 12-01, lead F-THEN):** `await tools.f(args).then((r) => <expression>)` compiles to the call, then a code step for the projection, typed by the tool's result schema. The callback is a synchronous arrow with one plain parameter and an expression body that calls no tool or model and reads no variable the script assigns.
- **Pi difference:** in Pi a classify that fails at the provider returns `answers: {}` and the script goes on; in workflow mode a failed judgment fails the run.

## Known gaps (refused today, Pi runs them)

| Shape | Status |
| --- | --- |
| classify options built from data (`criteria: { ...macros.reduce(...) }`) | Refused by decision (lead, 12-01): a judge node needs literal options. Rewrite: a fixed option set, or one bool question per candidate. |
| `.catch(() => fallback)` / `.finally` on a call, `try` around a call | Refused (`promise-method`, `effect-in-try`): a failed call fails the run, as in python mode. |
| A `.then` beyond the accepted projection: chained, a second callback, async or block callback, not awaited, on `models.classify` | Refused (`promise-method`), rewrite: await the call, then read the field. |
| An expression-bodied map callback that awaits inside a larger expression | Refused (`effect-in-expression`); use a block body. Not seen in Q2. |
| `xs.map((x) => helper(x))` with a non-async callback calling a helper with tool calls | Refused; not seen in Q2. |
| Changing an outer Map, Set or object inside a loop with calls | Refused (`outer-mutation`). Compute the plan first (a pure pre-pass that folds per key when keys repeat), then loop. |

## Q2 refusals of scripts that passed in code mode (gpt-oss, pin 934203137f)

Each refused script that passed its target item, and the verdict: is the check too strict, or did the script pass by luck?

| Script | Refusal | Verdict |
| --- | --- | --- |
| js-v2 support.close_stale 1000001, 1000002 | `effect-in-try` | By design in v0: try/catch around a call is refused. |
| js-v2 billing.late_fees 1000003 | `unknown-field` | Passed by luck. `get_client` returns `{ client }`, so `client.fee_waiver` is always undefined; `get_policy` returns `{ policy }`, so `policy.late_fee_pct` is undefined and every fee is NaN (none charged). |
| held-out leave.decide_request 1000002 | `unknown-field`, `await-non-effect` (`promise-method` since 7f4226b7f7) | Passed by luck. `request.employee.team_id`: the request has no `employee`, so Pi would throw there; the target item returned earlier. Also `.catch` on a call. |
| held-out support.reply_with_macro 1000000 | `classify-shape` | By decision: data-derived classify options (see known gaps). |
| held-out inventory.reorder_low_stock 1000002 | `await-non-effect` | The check was too strict: `.then((r) => r.x)` on calls. Accepted since 7f4226b7f7; QuickJS and compiled agree on 53/53 items. |
| js-v2 support.route_ticket 1000002, held-out inventory.supplier_notice 1000003 | `classify-shape` | The check was too strict (`state` held in a const). Accepted since e44f164a60. |

Counts on 934203137f: js-v1 106/106, js-v2 100/103, held-out 52/55 passing scripts accepted.
Counts on 7f4226b7f7 (`.then` accepted): js-v1 106/106, js-v2 100/103, held-out 53/55. The only verdict that changed is reorder_low_stock 1000002; elsewhere `.then` / `.catch` refusals are now reported as `promise-method`. Four Qwen scripts that passed use an async or block `.then` callback (maintenance_closure x3, book_room x1) and stay refused by the narrow rule.
