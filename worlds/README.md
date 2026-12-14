# halo_worlds

Seeded back-office worlds for training and testing a model that turns a recurring tool-using task into a
workflow. Each world is a small in-memory database behind mock API tools. Each task family is one recurring
procedure ("refund a returned item under the store's policy"). A seed gives one fresh item: a new database, a
request, and a hidden expectation. Runs are graded by comparing the database before and after, plus the
returned output. No model is involved in grading.

Python 3.11+, standard library only, CPU only. All names, companies and records are synthetic. Apache-2.0.

## Use

```python
import halo_worlds

fam = halo_worlds.get("orders.return_refund")
item = fam.sample(seed=7)            # same seed, same item, on any machine
world = item.fresh_world()           # a private copy; run each attempt on its own
tools = [t.schema() for t in fam.tools]   # OpenAI tool-calling shape, distractors included

order = world.call("get_order", {"order_id": item.inputs["order_id"]})   # raises ToolError when refused
...
result = item.check(world, {"decision": "refunded", "amount_cents": 4599})
result.passed    # bool
result.tests     # [{name, passed, detail}]: one per expected write, one for "no other changes", one per output key
```

What an item holds:

| Field | Meaning |
|---|---|
| `request` | Everything a solver needs as text: the short ask, the family's procedure and policy, the input fields, the output keys, and the input values |
| `ask` | Only the short ask for this item |
| `inputs` | The structured inputs (the workflow input), matching `family.input_schema` |
| `world` | The seeded world. `fresh_world()` or `copy.deepcopy(item.world)` gives a private copy |
| `check(world_after, output)` | Grades a run. `world_after` is a `World` or a `World.snapshot()` dict; `output` is a dict or a JSON string |
| `labels`, `oracle_judge(question, text)` | Ground truth for the free-text judgments in this item, for upper-bound runs. Hidden from the tools |
| `fingerprint` | SHA-256 of the item's ask, inputs and initial database, for contamination checks |

Each tool also has `tool.returns`, a JSON Schema of its result object, derived from observed results by
`tools/gen_returns.py` (stored in `halo_worlds/returns.json`; rerun the script after changing a tool).

`family.task` is the procedure text without item specifics, `family.describe()` adds the input and output
contract, and `family.questions` lists the free-text judgments a solver has to make.

## Generating fresh items

```sh
python -m halo_worlds list                                   # families, splits, skills
python -m halo_worlds describe --family billing.late_fees    # task text, schemas, tools
python -m halo_worlds sample --family orders.return_refund --seeds 0-99 --out x.jsonl
python -m halo_worlds sample --split heldout_family --seeds 5000-5019 --out heldout.jsonl
python -m halo_worlds sample --family orders.return_refund --seeds 0-9 --with-expected   # adds expected writes, output, labels
python -m halo_worlds selfcheck --seeds 0-199                # reference solver + perfect judge on every family
python -m halo_worlds check --family F --seed N --world after.json --output out.json    # grade one run from files
```

Any nonnegative integer is a valid seed, so there is no fixed test set to leak. A JSONL row carries the
request, inputs, tool schemas and the initial database; `family.sample(seed)` rebuilds the same item with its
checker. Generation runs at about 150,000 items per minute on one core.

## How grading works

A family's generator first picks which case the item will exercise (for example "returned one day outside the
window"), builds the database to fit, and writes down the expectation from that choice:

- **expected inserts**: a new row in a table with given field values; free-text fields may instead be required
  to be non-empty or to contain given facts (an order id, an amount);
- **expected updates**: given fields of a given row have given values;
- **nothing else changed**: any other new row, changed field or deleted row fails the run;
- **expected output**: exact values per key. Strings compare case-insensitively after trimming, integers and
  booleans strictly, lists in order unless the family marks them order-free. Extra output keys are ignored.

`passed` is true only when every test passes. `score` is the fraction passed.

Every family also has a reference solver in plain Python that reaches the world only through `World.call` and
an injected `judge(question, text)`. It is written separately from the generator's expectation, and the test
suite requires the two to agree on 200 seeds per family.

## Apps

| App | What it models | Tools (writes) | Families |
|---|---|---|---|
| `orders` | Online shop back office: orders, returns, refunds, store credit | 17 (9) | 7 |
| `bookings` | Coworking space: rooms, reservations, closures, charges | 20 (10) | 7 |
| `support` | B2B helpdesk: accounts, contacts, tickets, canned responses | 23 (12) | 7 |
| `billing` | Finance: client invoices and payments, employee expense claims | 23 (12) | 7 |
| `inventory` | Warehouse and procurement: stock, suppliers, purchase orders | 22 (13) | 6 |
| `leave` | People operations: staff, teams, leave balances, time-off requests, public holidays | 18 (9) | 5 |

Each family shows a subset of its app's tools: the ones the procedure needs plus three or four distractors,
some of which are writes that would be wrong to make. The world accepts every tool of its app.

## Split policy

- `train` (20 families): for training data. Use any seeds.
- `dev` (4 families, one per training app): for model selection. Never train on these families.
- `heldout_family` (15 families): for the final claim. Never train on these. It contains the whole `inventory`
  and `leave` apps, whose tool names do not occur in any training family, and one family from each other app.

Two kinds of fresh item follow from this: new seeds of training families (new worlds, seen procedure) and any
seed of a held-out family (unseen procedure, and for `inventory` and `leave` unseen tools). We keep training seeds below
1,000,000 and evaluate seen families on seeds from 1,000,000 up, so the two sets cannot overlap.

The judged texts follow the same line. The hand-written texts in the apps are for evaluation only. A train family
sampled at a seed below 1,000,000 draws its judged texts from `halo_worlds/banks/<app>/train_texts_1017.jsonl`
instead; a seed from 1,000,000 up, and every dev and held-out family, draws the hand-written ones. The bank texts
were written by one open model (DeepSeek-V4.1-Flash-1017) for a label the program chose, and kept only when the
same model, shown the text alone at temperature 0, gave that label. For an "unclear" text the writer was told which
two answers the text should be torn between. Each row records the question, intended label, blind label, model,
prompt hash and seed. `tools/write_train_texts.py` writes the files and a `.stats.json` with the counts per label;
`tests/test_bank.py` checks that no text is in both sets and that train items draw only bank texts.

Keep rates: 6,842 of 6,986 texts written for a clear label were kept (98%), and 2,043 of 8,969 written to be
unclear (23%, between 3% and 77% by question). Two kept texts were dropped afterwards because they contained a
hand-written text. Every clear label has 60 texts. The two thinnest unclear labels were then topped up
(`--examples 4`: the writer also saw four kept texts of that label, all written by the same model): `claims.answer`
went from 19 to 60 (41 kept of 387 more written) and `grants.reference` from 11 to 52 (41 of 626). Those 82 rows
carry an `examples` field. The files hold 8,965 rows. Nine unclear labels have fewer than 60 texts, from 29
(`library.search_result`) to 59. A label with no bank text at all would fall back to a hand-written one;
`bank.missing()` lists such labels and the tests fail on a non-empty list.

Since then the bank has grown to 9,285 rows: expense descriptions (`billing.expense`) and the three parts of the
orders returns page (`orders.policy_*`) were added, because a dev and a held-out family judge those texts and
training worlds show them as scenery. Expense descriptions of training items also end in their own tails.

**How far training text is from judged evaluation text.** A bank text is refused when it shares a sentence or a
six-word run with any text a dev or held-out item has judged, the families' filler lines included
(`judged_text_check.bank_shared`; 34 texts were dropped and rewritten under this rule). The claim, measured on the
6,400 GRPO training worlds, the SFT rows and the judge rows (`audit/matcher-6-vs-8.after-bank-rule.json`): no bank
text shares a six-word run with judged eval text; filled-in department lists can still line up with two
neighbouring words (25 of 6,400 GRPO worlds on the final manifest `7279e570`,
`audit/matcher-6-vs-8.grpo-7279e570.json`; 2 of 2,964 row worlds of the final SFT rows `0823e283`,
`audit/matcher-6-vs-8.sft-0823e283.json`; 2 of 1,200 judge row worlds of the rebuilt judge rows `e353aadf`,
`audit/matcher-6-vs-8.judge-e353aadf.json`); 0 at eight words.
In the SFT rows' own text, three sign-off sentences in general-pool replies ("Let me know if you need ...") share a
six-word run with a judged eval sentence; none shares eight. The gate every
training artifact passes (`tools/judged_text_check.py`) reads eight-word runs and whole sentences.

**What is code and what is model text.** Environment text is generator constants (code) plus 1017 bank texts:
ticket subjects, background ticket bodies, request wordings and the like are literals in the generators, shown to
the student as input only. No Claude or GPT output is a training target or a bank text.

## Families

Skills: `lookup` (single reads), `join` (combine several reads), `arithmetic`, `policy` (thresholds and rule
order), `judgment` (classify free text), `extract` (pull values out of free text), `loop` (act on every
matching row), `escalate` (hand off when outside policy), `generate` (write text that must carry given facts).

| Family | Split | Skills | What makes it hard |
|---|---|---|---|
| `orders.order_status_lookup` | train | lookup, join, arithmetic | Three chained reads; pick the newest of several orders; total needs quantity x price plus shipping. |
| `orders.cancel_unshipped` | train | lookup, policy, arithmetic | State gate before two writes; the refund amount is computed, and the no-op branches must write nothing. |
| `orders.return_refund` | train | join, arithmetic, policy, escalate | Four denial rules joined across three reads, date arithmetic with an inclusive edge, a percentage fee with rounding, and an approval limit read from the world. |
| `orders.refund_all_returns` | train | join, arithmetic, loop | A loop over line items with a three-table join per line; split, partial, over-logged and already-refunded returns; one write per line that is owed money and none elsewhere. |
| `orders.complaint_triage` | train | judgment, join, arithmetic, escalate | The branch depends on the meaning of a noisy free-text message; each branch is a different write with its own computed argument. |
| `orders.late_delivery_credit` | dev | join, arithmetic, policy | Date difference, tier multiplier and cap read from the world, and a duplicate check that must ignore credits on other orders or for other reasons. |
| `orders.written_policy_return` | heldout_family | judgment, policy, join, generate | Eligibility comes from a policy paragraph whose wording changes per world (sometimes stated as what is excluded, sometimes as what is allowed), combined with a second judgment on the customer's message. |
| `bookings.book_room` | train | lookup, policy, arithmetic | The write tool accepts double bookings, so the interval-overlap test (half-open, cancelled rows ignored) and the closure check must be done before writing. |
| `bookings.find_and_book` | train | join, policy, arithmetic | A four-condition filter joined across rooms, closures and reservations, then a three-key tie-break; cheaper or equal rooms that are busy, closed, too small or missing a feature sit next to the right one. |
| `bookings.reschedule` | train | lookup, join, policy | The room comes from the reservation, not the inputs; the overlap test must skip the reservation itself and cancelled rows; one update, not cancel-and-rebook. |
| `bookings.cancel_with_fee` | train | join, arithmetic, policy | Three fee tiers keyed on a date difference with thresholds read from the world, a plan waiver, a percentage with rounding, and a charge that must exist only when the fee is positive. |
| `bookings.maintenance_closure` | train | loop, generate, policy | A loop of two writes per affected row (0 to 5 rows), a written notice that must carry the right id to the right member, and a closure record that must not be duplicated. |
| `bookings.request_from_email` | dev | extract, judgment, join, policy | Four values must be read out of a cluttered message (am/pm and 'noon' clock forms, number words, 'me plus N', start-to-end ranges, an implied video need) before the same filter and tie-break as find_and_book. |
| `bookings.monthly_overage` | heldout_family | loop, join, arithmetic, policy, escalate | An aggregate over up to 12 rows with cancelled rows mixed in, a plan-keyed allowance from a nested policy field, a duplicate-bill check that must match kind and period, and an escalation threshold with an inclusive edge. |
| `support.route_ticket` | train | judgment, join, policy | Two judgments on one noisy ticket body (a four-way topic and an outage flag), joined with the account's plan to produce two writes. |
| `support.sla_breach_sweep` | train | loop, arithmetic, policy | A loop with date arithmetic against per-priority limits read from the world, an exclusive edge, already-flagged rows to skip, and one or two writes per breached ticket. |
| `support.close_stale` | train | loop, join, arithmetic, policy, generate | A loop with a date threshold read from the world, two exemptions (one needs a join to the account), and two writes per closed ticket; the note must be internal, not a customer reply. |
| `support.update_contact` | train | lookup, join | The name alone is not a key: namesakes at other accounts must be filtered by a second lookup, and the zero-match and two-match cases must write nothing. |
| `support.refund_request` | train | join, arithmetic, policy, escalate | Pick the latest invoice among several, then ordered rules across four reads: duplicate check, inclusive date window, plan rule and amount limit, with deny taking precedence over escalate. |
| `support.churn_risk` | dev | judgment, join, policy, escalate | A judgment where the surface words mislead (complaints and 'cancel' without a threat), then a threshold read from the world with an inclusive edge, and a branch that writes nothing. |
| `support.reply_with_macro` | heldout_family | judgment, join, generate, escalate | Pick one of a per-world list of responses from a paraphrased question (or recognise that none fits), then write a reply that quotes world-specific text and the contact's first name. |
| `billing.apply_payment` | train | lookup, arithmetic, policy, escalate | The balance must be computed from earlier payments; four branches with different writes, and off-by-one-cent payments flip the branch. |
| `billing.overdue_reminders` | train | join, arithmetic, policy, loop, generate | A loop with two date thresholds read from the world (one strict, one inclusive), a three-table join, and a generated body that must carry the computed balance. |
| `billing.late_fees` | train | join, arithmetic, policy, loop | Per-invoice arithmetic with integer division twice (periods, percent), a cap, and netting against fees already charged; a client-level waiver short-circuits everything. |
| `billing.expense_approval` | train | lookup, arithmetic, policy, escalate | Rule order matters (a claim over the limit without a receipt is rejected, not escalated); three thresholds read from the world, each with its own inclusive edge. |
| `billing.client_statement` | train | lookup, join, arithmetic | Read-only join of invoices and payments with status filtering; three aggregates, one of them an argmin with a 'none' case. |
| `billing.expense_categorize` | dev | judgment, lookup, policy, escalate | The category comes from a short free-text description and selects which limit applies; the claim needs two writes whose second depends on that limit. |
| `billing.dispute_triage` | heldout_family | judgment, join, policy, escalate | A free-text judgment picks the branch, and two branches then need their own verification join over the client's other invoices (same amount within a date window; any other overdue open invoice) before a destructive write is allowed. |
| `inventory.stock_lookup` | heldout_family | lookup, join, arithmetic | Two different aggregates over the same rows (sum of on_hand minus reserved, argmax of on_hand with a tie rule) and a strict threshold comparison. |
| `inventory.reorder_low_stock` | heldout_family | loop, join, arithmetic, policy, escalate | A loop over products with a three-way join (product, stock row at one site, open order lines at that site); missing stock rows, an exact threshold edge, closed or other-site orders that must not block, and a supplier gate that replaces all writes with one escalation. |
| `inventory.receive_shipment` | heldout_family | loop, join, arithmetic, policy | A loop over a list input joined to order lines with earlier partial receipts; over-deliveries are capped and logged; the final status depends on every line, including ones that did not arrive. |
| `inventory.transfer_stock` | heldout_family | lookup, join, arithmetic, policy | Two gates in a fixed order: reserved units reduce what may leave the source, and the destination check sums every product in that warehouse against a percentage of capacity read from the world; edges are exact. |
| `inventory.supplier_notice` | heldout_family | judgment, extract, arithmetic, policy, loop, escalate | A four-way branch on the meaning of a noisy email; the delay branch needs a number extracted from prose ('a fortnight'), date arithmetic and a limit read from the world; cancellation fans out to one write per product on the order. |
| `inventory.damage_writeoff` | heldout_family | judgment, lookup, arithmetic, policy, escalate | The branch depends on a terse inspector's note; the value limit read from the world applies only to the unsellable branch (high-value B-stock must not escalate), with an exact at-limit edge. |
| `leave.leave_cost_lookup` | heldout_family | lookup, join, arithmetic | Counting working days needs the weekday of every date in a range and a per-country holiday list (weekend and foreign holidays must not count); the balance is net of pending requests of one type only, with an exact edge. |
| `leave.decide_request` | heldout_family | join, arithmetic, policy, escalate | Four ordered gates with thresholds read from the world and exact edges; the coverage gate is a date-overlap join across the team that must count people, not requests, and ignore unapproved, adjacent and other-team absences. |
| `leave.cancel_request` | heldout_family | lookup, policy, arithmetic | Two gates before a write (status, then a date edge where today is too late and tomorrow is not), and a second write that is owed only for approved annual leave. |
| `leave.carryover_sweep` | heldout_family | loop, join, arithmetic, policy | A loop over team members with one read per member and a write only for some: a cap read from the world with an exact edge, an exemption flag, missing balance rows, and a second balance type that must not be capped. |
| `leave.absence_message` | heldout_family | judgment, join, policy, escalate | A three-way judgment on a short message where the surface words mislead (appointments, sick relatives, working from home), then a date-containment check against existing requests that must ignore dead ones, and two different writes. |

## Tests

```sh
python -m unittest discover -s tests
```

They cover: the reference solvers on 200 seeds per family; determinism across processes and hash seeds;
isolation of world copies; refused calls leaving state unchanged; and wrong runs failing (wrong amount, extra
write, missing escalation, a write where policy says deny, wrong output, doing nothing, a wrong judgment).

## Limits

- Free text comes from templates with slot filling and clutter (greetings, filler, typos), several phrasings
  per label. It is more regular than real mail.
- Judgment labels are exact by construction. The ambiguous messages (below) are ambiguous by template: two
  complaints of equal weight, or a text that leaves the answer open. Whether a given model finds them as unclear
  as we do is something to measure, not assume.
- Lists are short (at most 12 rows) and tools do not page.
- One request, one run: no multi-turn dialogue with a simulated user.

## Adding a family

In `halo_worlds/apps/<app>.py`: write `gen_x(b)` that picks a case, fills `b.tables`, `b.inputs`, `b.ask`,
`b.output` and the expected writes; write `solve_x(world, inputs, judge)` using only `world.call` and `judge`;
register both with `app.family(...)`. `python tools/appcheck.py <app> 0-499` reports pass rate, uniqueness and
the case mix.

## Cases

`Instance.case` names the branch an item exercises (`refunded`, `over_limit`, `unclear`, ...). `family.cases()`
returns the cases and their share on seeds 0-299. `family.sample_case(case, seed)` returns an item of that case,
deterministic in `(case, seed)` and different for different seeds; the item's `.seed` is the plain seed that
`family.sample` reproduces it from. Score a workflow on one item per case rather than on K random items: K items
of one case can share an output and an empty write set, which a constant workflow passes. Every family has at
least 3 cases except `billing.client_statement` (2), and in every family the expected output of one case fails
`check` on at least one other case.

## Ambiguous messages

About 8% of the items in each of the 11 judgment families carry a text that does not settle the question the task
asks of it (`core.BORDERLINE_RATE`). The task text says what to do then: guess nothing, hand the case over with
reason `needs_review` (the app's `escalate`, `escalate_ticket`, `request_review` or `refer_to_hr`), and report the stated
output (`unclear`, `unassigned`, or action `needs_review`, depending on the family). A solver that guesses either
candidate answer fails `check`.

For these texts the label's `answer` is `halo_worlds.UNSURE` (the string `"unsure"`), `oracle_judge` returns it,
and the label lists the two candidates under `between` when the question is a choice. A workflow sees this as
low confidence from its judge: `gold/harness.py` answers such a question with a yes-probability of 0.5 or a
choice split 0.47/0.47, and the gold workflows gate on it (`route.unsure`, or a code node reading
`<as>$answers.confidence`). Whether an item is ambiguous is drawn from its own random stream, so the other items
are the same as before this was added. Their `case` is `unclear` (`unclear_video`, `excluded_defect_unclear`).

## Traces

`python -m halo_worlds traces --family F --seeds 0-4 --out traces.jsonl` writes the reference solver's run on
each item as an OpenAI chat transcript: the request, then one assistant tool call and its tool result per step,
then the output as JSON. Where the solver judged free text, the question and its answer are the content of the
next assistant turn and are listed under `judgments`. `Instance.trace()` returns the same row. Successful entries
in `world.calls` now carry `result`.

## Gold workflows

`gold/<family_id>.json` is one hand-written AgentRun workflow per train and dev family (24). There are none for
held-out families, on purpose. `gold/author.py` is the readable source and rewrites the JSON files;
`gold/harness.py` runs a workflow on an item through the bridge with `World.call` as the effect adapter and
answers typed questions from the item's labels; `gold/try.py <family_id> [seeds]` prints pass counts and
counters. `tests/test_gold.py` proves each one passes `check` on 100 seeds. `gold/FRICTION.md` lists what was
awkward in the DSL.

## Composed train families

`halo_worlds.compose` generates train families from declared apps, so training can draw on hundreds of families
while the 39 hand-written ones stay the curated evaluation set.

```python
from halo_worlds import compose
fams = compose.composed()                 # vetted families; compose.composed("fleet") for one app
fam = halo_worlds.get("gen.fleet.advance_request__over_cap-on_hold")   # gen.* ids resolve here too
item = fam.sample(7)                      # the same Family / Instance API as everywhere else
workflow = fam.workflow()                 # an AgentRun workflow that solves the family
```

- Ids are `gen.<app>.<procedure>__<parts>`, the split is always `train`, and `halo_worlds.families()` does not
  return them.
- An app is a declaration in `compose/apps/<name>.py`: three entities (parent, record, child rows), a rules tool,
  actions, text banks for judged questions, and procedures. Tools, result schemas and seeded worlds are generated
  from it. The six apps (repairs, grants, fleet, library, claims, rentals) share no tool name with the hand-written
  apps' dev families or with the held-out apps.
- A procedure lists optional checks, filters and outputs. Each kept choice of them is one family, built from one
  plan: task text (three phrasings), generator, reference solver, expected writes and workflow. The building
  blocks are lookup by id or by name, parent join, child filter, count / sum / tie-break, thresholds read from the
  rules tool, date and percent arithmetic, a judged text with the `needs_review` convention, a write per
  qualifying child, and hand-over above a limit.
- Count procedures, not families, when judging variety: variants of one procedure have the same shape. There are
  96 procedures (16 per app) behind the 288 families, at most 3 variants each, chosen so every optional check
  appears in one of them. 36 procedures include a judgment over free text.
- `python tools/vet_composed.py --write` is the gate: per family the solver on 50 seeds, at least 3 cases, every
  declared outcome reached by the generator, and the emitted workflow in the real interpreter on 20 fresh seeds plus
  two items of every case. It writes `compose/catalog.json`, which is what `composed()` serves.
- Ids and item contents follow the declarations and the engine: a change to `variants()` or to staging changes
  which ids exist or what a seed produces. Treat either as a data-version change and re-run the gate.
- `python -m halo_worlds.compose.audit` compares every composed family with the 19 dev and held-out families:
  shared tool names, shared judged texts, word 5-gram similarity of the task texts (limit 0.10), and the procedure
  shape (the kinds of step and the gate structure, with every noun removed), so a held-out procedure cannot come
  back under new names. A dev family with the same shape is listed, not failed.
- `family.task` is the template text (`family.text_template` is the same string). `family.task_paraphrase` is one
  rewording by an open model, or None. `tools/paraphrase_composed.py` writes them to `compose/paraphrases.json`
  with the model name and a hash of the template; a rewording is kept only if every tool name, field name, quoted
  value and number survives, the decisions keep their order and under half of the template's word 4-grams remain.
  A paraphrase whose template has changed since is not served. `halo_worlds.compose.paraphrased` serves the
  families with the paraphrase as the task, for checking a rewording with a model. Composed families are train
  split only and `halo_env.dataset.eval_rows` refuses them on eval seeds, so the check runs on training seeds:
  `--worlds halo_worlds.compose.paraphrased --splits train --train_block <b>`. For the 108 judged families only,
  use `--worlds halo_env.composed_worlds:judged --splits train --train_block <b>`. The module's own docstring
  still shows the bare `--worlds` form; the file is part of the worlds fingerprint, so it was left as it is.
  All 288 served rewordings were written by DeepSeek-V4.1-Flash-1017 (each row names its model). An earlier set by
  another open model is kept in `compose/paraphrases.deepseek-v4-flash.json` for comparison only; no code reads it
  for serving, but it is part of the worlds fingerprint (`halo_env.sft_build.worlds_fingerprint`), so it ships.

Limit: the expected writes of a composed item are what its own plan's solver does, so `selfcheck` cannot catch a
wrong plan. The checks that do not share the plan's code are the emitted JavaScript workflow run by the interpreter
and the hand recomputation of two procedures in `tests/test_compose.py`. The English is rendered from the same
expressions and has been read per procedure, not proven.

### Scripts

`family.script()` on a composed family returns the same plan as a script in the Pi codemode JavaScript dialect
(`tools.<name>(...)`, `models.classify(JUDGE, ...)`, `return`), written the way a person would: reads first, the
judged question, an early return for a text that does not settle it, then the checks in order. `gate="unclear"`
(the default) offers an "unclear" option in the question; `gate="confidence", threshold=0.7` asks without it and
hands over below the threshold.

`AGENTRUN_DSL_CLI=<path to the dsl cli.js> python tools/vet_scripts.py` compiles every script with the AgentRun
workflow-mode compiler and runs the compiled workflow through the checks `vet_composed.py` applies to the emitted
workflow. All 288 families pass in both conventions. `tests/test_script.py` skips the compile checks when the
variable is not set.

`gold_js_heldout/` holds one hand-written script per held-out family, checked the same way by
`tools/check_script.py`. Like `gold/`, these are tests of what the dialect can express, never training data. Its
README lists the three scripts the compiler refused as first written and why.

