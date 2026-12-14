# DSL friction met while writing the gold workflows

Written against the host vendored in `bridge/` (`@parcha/agentrun-dsl` 0.1.0-beta.80), while hand-compiling 24
families from `family.describe()` and the tool schemas. Every family was expressible. All 24 validate, dry-run
and pass `check` on 100 fresh seeds (`tests/test_gold.py`). Nineteen need no model call at all, four need one
typed question, one needs one `extract` and one typed question.

Ordered by how much each one cost.

## 1. Call result schemas are most of the workflow, and dry run needs them exact

A tool `call` must name an `out` schema ("out schema required for a tool call"). OpenAI-shape tool schemas carry
no result shape, so an author who has only the tool list cannot write it. We added `Tool.returns` to the worlds
for this.

With full result schemas, the 24 files total 121,824 bytes and 71,775 of them (59%) are schemas. Replacing every
result schema with `{"type": "object"}` still validates, but then dry run fails on 24 of 24: it builds each tool
result from the schema, so `{order.order.customer_id}` "is not present in the state" and code nodes read
`undefined`. So a compiler model either copies about 3 KB of result schema per workflow or loses the dry-run rung.

Suggested: let the host supply result schemas by tool name (validate and dry run already accept a `tools` list),
so `out` can be left off a call when the host knows the tool. For our entry, the environment can add the
`R_<tool>` schemas to the model's output before validating, and the model emits only the root and its own
question schemas.

## 2. Dry run fails a correct workflow when a lookup misses on made-up data

`orders.complaint_triage` finds the order line by the input id: `o.items.find(x => x.id === s.order_item_id)`.
On real data the line always exists. Dry run invents both the input id and the items, the find returns
`undefined`, and the report says "deterministic path threw over schema-conforming inputs". The fix was a
fallback object the real run never uses. A model will hit this often: any join between an input and a tool
result is a miss under dry run. The message is accurate but does not say the data was synthesized, so it reads
like a bug in the workflow.

## 3. Code nodes have no `Date`

Nine of the 24 need a difference between two ISO dates (return windows, days late, notice periods, ageing).
`new Date(...)` validates and then fails at dry run or run time with "Date is not a constructor". Each of the
nine carries a hand-written day-number function (`dn` in `author.py`), repeated in every code node that needs
it. A deterministic date helper (parse ISO date, days between, add days) would remove the most error-prone code
in the set. Validation could also reject `Date` up front, as the reference already says it is unavailable.

## 4. Conditional writes take three nodes and a dummy

There is no "run this node if" form. Every policy-gated write became: a code node that computes a decision
string, a `route` with `valuePath` on it, and a final code node for the output. A branch that writes nothing
still needs a body, and an empty chain is rejected ("chain needs steps"), so 16 branches across 12 of the files are
`code: s => ({})`. A route with one real branch is also rejected ("route needs at least two named branches"),
so a plain if-then is a two-branch route with one dummy. A `when` predicate on `call`, or an allowed empty
branch, would shorten those 12 and remove the decision-string indirection from most of the rest.

## 5. A judge cannot return a number that is in the text

`bookings.request_from_email` needs attendees, start hour and length from an email. A question schema allows a
boolean, an enum or a levelled score, so free integers need an `extract` node: one generative call with no
probability attached, where the rest of the set uses typed questions. Workable, but it is the one place the
workflow leaves the typed path. An enum of "0".."23" would work for the hour and not for a head count.

## 6. `route` `as` holds an object, not the branch name

The reference says "`as` records the choice". The value is `{branch, taken, unsure}`. Using `s.category` as the
string produced an output schema error two nodes later ("#/properties/category: must be string") with no
pointer back to the route. The reference should show the shape; `taken` vs `branch` also needs one line saying
which to read when `unsure` redirects.

## 7. Loops over writes are a code node plus a `map`

Batch families (refund every line, tag every breach, remind every overdue invoice) are: a code node that builds
the list of writes with their arguments already computed, then `map` with a `call` body. That reads well. Rough
edges: `as` is required on the map even when nobody reads the results; a per-item read whose results feed a
later decision (`support.close_stale` reads each ticket's account) comes back as a parallel array that the next
code node joins by index; text for each item (notice bodies, reminder bodies) has to be built in the code node
because a `call` argument is a placeholder, not an expression.

## 8. Smaller things

- `deadline_s` is required on every call; 112 identical `"deadline_s": 10` in the set.
- A route that asks a question sends it under the fixed id `branch`, while a judge's ids are the schema property
  names. A host answering from a table keyed by question id has to treat the two differently.
- Helper functions cannot be shared between code nodes; the overlap test and the room chooser are pasted into
  each bookings workflow.

## 9. Acting on a judge's doubt

Five gold workflows hand a case over when the judge is unsure. On a route this is one field
(`"unsure": {"branch": "other", "gte": 0.7}`) and reads well. After a `judge` node it is a code node reading
`s['read$answers'].confidence.category < 0.7`: the `$` in the key forces bracket syntax, and the shape of
`<as>$answers` (`answers`, `confidence`, `weakest`, `min_confidence`) is not in the reference; we found it by
printing state. A boolean's confidence is |2p - 1|, so "unsure" is `confidence < 0.5` for a yes-probability
between 0.25 and 0.75, which is easy to get wrong. A `gte` on the judge node with an `unsure` value or branch
would cover every case we had.

An `extract` node has no way to say a field is unclear, so the one boolean that can be ambiguous in
`bookings.request_from_email` moved out of the extract into its own judge node: two model calls where one did.

## Not a problem

Placeholders that keep the value's type (`"amount_cents": "{plan.amount_cents}"`), `valuePath` routing, `map`
with `resultPath`, and the validator's path-and-label error format were all easy to use correctly the first time.
