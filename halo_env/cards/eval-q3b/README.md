# eval-q3b: the eval every Qwen3.8 checkpoint gets

This is the eval behind Qwen3.8-27B's baseline cells in `results/bakeoff/COMPARE.md`. It is taken from the eval files' own meta, the argv line in their `.log`, and the bake-off session record. A checkpoint's number compares with the baseline cell for cell only when it is produced exactly this way. `spec.json` is the machine-readable copy. `evalspec.py` writes it, checks it, scores a checkpoint against it, and compares two evals run by run for the climb (`HILLCLIMB.md` at the work tree root).

## Executors: code mode here, workflow mode decides

Everything below that names an argv, a baseline cell or a headline is **CODE MODE** (`--mode codemode`, the script run
as plain JavaScript in Pi's QuickJS sandbox), the comparison arm. The submission is scored in **workflow mode**
(`--mode emit --format js`: the same reply compiled by the pinned AgentRun compiler and run on the AgentRun
interpreter), and so is every keep/revert call from rung 1 on. Its spec evals are `curated_wf`, `dev400_wf` and
`heldout_wf`, on the same items with byte-identical prompts (`prompt_parity.py`). `eval_command.py` runs workflow mode
by default (`--executor workflow`), and its bar is `keep_rule.workflow` (`a0fa2ae`: band 12.33 items, family veto t 7,
from the workflow-mode base runs in `393aba4`). The workflow-mode headline cells are pending: they are not in this card
yet, and the code-mode cells below are not them. `pair` and `cells` read each eval's executor from its meta and refuse
to compare across executors.

## Modes

| mode | evals | use |
|---|---|---|
| `climb` | curated (dev + train families), dev (block 400) | every keep/revert call: curated decides, dev carries the dev guardrails |
| `milestone` | curated + held-out families | reported at milestones; held-out never decides a keep/revert call |

`cells` and `pair` default to `climb`, and climb refuses a held-out stem. `cells` names each stem's eval by its items and takes one stem per eval. The held-out families stay unseen by every climbing decision, so their number at a milestone is still a held-out number.

## Command

The code-mode argv: there are two evals, plus the gold probe. All three run in one bake-off session against one vLLM server that serves the checkpoint (session steps `gold;eval=codemode:...;eval=codemode_heldout:...`). `modal_launch/halo_modal.py eval_remote` runs `python -m halo_env.eval --base_url <server> --out <dir>` followed by:

```
curated (dev + train):
  --model <served name> --n 5 --seed 0 --splits dev train --max_workers 16
  --chat_template_kwargs '{"enable_thinking": false}'
  --node_extra_body '{"return_tokens_as_token_ids": false, "chat_template_kwargs": {"enable_thinking": false}}'
  --tag codemode__<model>__seed0 --mode codemode --max_turns 2 --ambiguous_n 6
held-out: the same, then --splits heldout_family (the last --splits wins), tag codemode_heldout__<model>__seed0
dev (block 400, keep rule v2): the curated argv with --n 20 --seed 400 --ambiguous_n 0 --splits dev
  and tag codemode_dev400__<model> (spec.json evals.dev.argv holds the exact line)
```

These values resolve from parser defaults, and `check-baseline` confirms them against the meta:
- engine `lite`, k_unseen 4, worlds `halo_worlds`, node_adapters `openai`, so judge_adapter `logprobs` (the checkpoint judges its own `models.classify` calls, first-token logprobs);
- temperature 0.6, top_p 0.95, max_tokens 4096, codemode_timeout 30 s (request_timeout 300 s is not in the meta: it is the parser default, and `eval.py` is unchanged since `78cdb4e`);
- format `json`, prompt_version `js-v3`, pi_codemode 1.7.0.

The session's eval step calls `eval_remote` with no `env_extra` (`halo_modal.py`, same at `78cdb4e`), so no extra request body is added. Each policy request sends exactly `{model, temperature 0.6, top_p 0.95, max_tokens 4096, chat_template_kwargs {enable_thinking: false}}`. The baseline sent no sampling seed, so each item is one draw at T=0.6, and a cell moves by sampling noise alone.

**`--sampling_seed N`** (lite engine only, since `854180e`) makes each policy request carry its own vLLM `seed`, a function of N, the item id and the request's place in the episode (`lite.request_seed`). Two evals with the same N draw alike, and two different Ns draw apart. The meta records `sampling_seed` (null without the flag). Use it for the noise band (below) and to make a checkpoint's eval repeatable.

**What may change per checkpoint:** `--model` (the served name), `--tag`, `--out`, `--base_url`, `--sampling_seed`, and the meta keys `model`, `base_url_host`, `wall_s` and `sampling_seed`. **Everything else is fixed:** the argv above and every other meta key (`spec.json` `evals.*.meta_fixed`). The server is fixed too: H100, `halo:vllm-0.32.0-1.3.0`, eval image `halo:hopper-1.3.0`, `--enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 --chat-template /opt/halo-templates/qwen3/qwen3.8-reasoning-effort.jinja --max-num-seqs 256`, thinking off (`spec.json` `server`). The baseline ran at code head `78cdb4e`, clean. Nothing machine-checks the server: the checkpoint's session json must match `spec.json` `server` by hand.

**Gold probe:** the hand-written gold workflows on the 4 dev families, seeds 1000000-1000004, with the served model as node model and judge. It runs two variants: `as_served`, and `token_strings` (with `return_tokens_as_token_ids: false`). Baseline `as_served`: judged families 15/15, plumbing 5/5. The checkpoint judges itself, so a judged cell that moves can be judge drift or script quality. The gold probe is the only measurement that tells the two apart, so run it with every checkpoint. The probe is
workflow mode in both arms: it runs the gold workflows on the AgentRun interpreter (`spec.json` `gold_probe.executor`,
`d31ec7b`), and `pair` refuses probe rows that carry QuickJS counters.

## Items

| eval | items | of which ambiguous slice | items sha256 |
|---|---:|---:|---|
| curated (dev + train) | 150 | 30 | `a9db269f22126f3b8088c9fbd51cd4908cca44598c1d78102b3b296eaa96098d` |
| held-out | 111 | 36 | `260f583cad2ef97179e7e3d7df1fcd58a162b07f7c39e4f2530304dc53d90661` |
| dev (block 400) | 80 | 0 | `f066c25328d9aa328bd5c738f7996c1801406afcdf9a6357fd1f399a6e556ed0` |

**The dev eval** (keep rule v2, lead 2026-12-02): 20 prompt seeds for each of the 4 dev families at eval block 400 (prompt seeds 1,400,000-1,400,019, unseen seeds above 10^9 from their pools), with no ambiguous slice. That gives 80 items: 60 judged and 20 plumbing, 4 of them ambiguous by draw. Its items were specced before any eval of it existed, so `spec.json` `evals.dev` has `stem: null`, cell sizes computed from the items (`cell_sizes`) and no baseline cells yet. Base is scored on it at sampling seeds 0, 1 and 2. `tests/test_dev_block.py` fails if any block-400 prompt or unseen seed lies in the climb block, the GRPO test block 300, the teachers' gold-judge (1,500,000) or judge-confidence (1,600,000) ranges, the gold probe's seeds, the final-number set or any training seed.

`spec.json` lists every item: `id, family_id, split, prompt_seed, unseen_seeds, slice, ambiguous, judged, user_prompt_sha256`. The sha is sha256 over `json.dumps(items sorted by id, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`. The system prompt sha256 is `4af6e8e4...3138`. Prompt seeds start at 1,000,000 and unseen seeds are above 10^9, so they are disjoint from every training seed. `spec.json` `files` holds the sha256 of each baseline file.

## The final-number set (held back)

| | range | eval flag |
|---|---|---|
| prompt seeds | [1,900,000, 2,000,000) | `--seed 900..999` |
| their unseen seeds | [1,121,600,001, 1,128,000,000) | |

No eval, dataset or training set has used these seeds. Checked 2026-12-02: no `seed` or `prompt_seed` in `results/` (tracked or not) or `compiler/` falls in either range. In `worlds/` the only hits are six `seed` values of the train text banks (`banks/*/train_texts_1017.jsonl`) inside the unseen range. Those are the sampling seeds sent to the model that wrote the texts (`tools/write_train_texts.py`, `rng.randrange(1, 2**31)`), which `bank.py` never reads. They are not item seeds. Seed blocks in use are 1,000,000 (this eval, seed 0), 1,300,000 (GRPO test split), 1,400,000 (the dev eval), 1,500,000 (teachers' gold judge) and 1,600,000 (judge confidence). Since `e1b2bc2` every halo_env row builder (`dataset.prompt_seeds`, `_row`, `eval_rows`, `build_rows`), episode record (`new_record` of both cores) and script-run site (`backends.run_on_instance`, the cores' `run_all`, react, `script_verify`) raises `ValueError` on them. The gold probe runs through `run_on_instance`, so it is covered too.

The one way in is `python -m halo_env.eval --engine lite --final_number_set --seed 9xx ...` (`0153e26`). It opens the set for that run only, refuses any other seed, and writes `final_number_set: true` in the meta. Run it once, for the final number, after climbing stops.

halo_worlds is adding the same guard to `family.sample()` itself (Lane A, `worlds/halo_worlds/core.py`, uncommitted at `161225a`). When `halo_worlds.core` defines the set, `backends` takes its ranges from there (one definition), and `backends.final_number_set()` opens the worlds' guard too (`97b7319`). Until it lands, `worlds/` tools that call `sample()` directly are not guarded.

**Reading the final number.** Its items are not in `spec.json` (they stay unseen by design), so `cells` refuses that eval: the seed differs. Read its cells with the same rule (`compare.py`, `floor.py`), from an eval whose argv is this card's with `--seed 9xx --final_number_set` added. Which models run on the set, and with which seed, is the lead's call. Proposed: the baseline and the final checkpoint, once each, on `--seed 900`, both evals.

## Fresh blocks (for a grader)

| | range | flag |
|---|---|---|
| prompt seeds | [1,700,000, 1,900,000) | `eval_command.py --fresh_block 700..898` |
| their unseen seeds | [1,108,800,001, 1,121,600,000) | |

Spent blocks (`eval_command.SPENT_BLOCKS`; the command refuses them):

| block | spent on | run |
|---|---|---|
| 899 | spent: lead's end-to-end check, base weights | `ap-Y437nZEO1UWs2S0bESHsf5` at work `45a0ede`, rc 0; `results/fresh-899/` (`d4bff97`), not a baseline |

Block 899 is the one end-to-end check of this path: the stock weights in workflow mode, run once with
`--fresh_block 899 --spend_block 899`. The command refuses 899 without `--spend_block`, with other weights or with
the code executor, and refuses it for good now that the run is recorded in `SPENT_BLOCKS`. Use 700-898.

The held-out items in `eval_data` are published, so a model could be tuned to them. A fresh block draws the same 15
held-out families with the same argv at an eval seed block no one has scored a model on:

```
python halo_env/scripts/eval_command.py --weights Qwen/Qwen3.8-27B --fresh_block 7xx
python halo_env/scripts/eval_command.py --weights <checkpoint> --fresh_block 7xx
```

Pick the block yourself, and score the base and the checkpoint on the same block: a block's cells compare only with
cells from that block. The command checks each result with `check_fresh` in place of the items sha. It requires:

- every item from a held-out family, by the worlds' split and by its own label;
- every prompt and unseen seed inside the block;
- 5 main items per family and 111 items in all (rendered without a model at every block 700-899: each gives 111
  items, the spec's 6 ambiguous items for each of the same 6 families, and every seed inside its block);
- the held-out eval's meta (all but `seed` and `ambiguous_found`), system prompt and serving facts.

It prints cells and compares them with no baseline. `tests/test_fresh_blocks.py` fails if any spec eval item, the
climb, GRPO-test or dev block, the teachers' ranges, the final-number set or a training seed falls in these ranges.
Run on a GPU once, at block 899 (the spent-blocks table above).

Use so far (2026-12-02): no model has been scored on blocks 700-898; block 899 holds the lead's one check (stock
weights, table above). Checked: no seed-named value (`seed`,
`prompt_seed`, `unseen_seeds` and the like), item id suffix or `--seed` argument in `results/` (tracked or not, other
lanes' uncommitted files included), `compiler/`, `worlds/`, `bridge/`, `recipe/`, `modal_launch/` or halo_env's code,
cards and tests falls in either range, with two kinds of exception. The train text banks
(`worlds/halo_worlds/banks/*/train_texts_1017.jsonl`) hold 71 `seed` values in the unseen range: the sampling seeds
sent to the model that wrote the texts, as in the final-number set above, not item seeds. The two base general-check
runs (`results/bakeoff/.../gencheck-base-*/.../items.jsonl`) hold 12 `request_seed` values there: vLLM sampling
seeds (`lite.request_seed`), not item seeds. `halo_env.contamination --fresh_seed 700` renders prompts at block 700 to
compare them with the training rows, and scores nothing. Nothing reserves these blocks: a tool that later draws or
scores at one of them spends it, and this paragraph has to say so. Block 899 is spent (table above).

**What a fresh block does not change.** Held-out families draw their judged texts from the hand-written pool at every
seed, so a fresh item is a new instance (ids, dates, amounts, which texts, which order), not new prose. In the run
inputs at block 700, 0 of 111 prompts equal a published one. Of the 101 distinct sentences of six or more words, 24
also appear in the published held-out items; at block 800, 24 of 97. Texts that tools return are not in the prompt
and were not counted. Training never draws these texts: train items below seed 1,000,000 draw the 1017 bank texts
(`worlds/halo_worlds/bank.py`).

**Train-family items at fresh seeds collide with training rows.** A fresh block draws held-out families only, and
held-out and dev families have no training rows. A grader who draws train-family items at fresh seeds will find some
equal to a training prompt, because some train families have small instance spaces. At 100 seeds per train family in
blocks 700 and 800 (4,000 items, 20 families), the prompts equal to an SFT or GRPO row (n=64 real-run set) are:

| family | SFT rows 77019914 + GRPO | SFT rows 0823e283 + GRPO |
|---|---|---|
| support.close_stale | 5 | 5 |
| orders.refund_all_returns | 4 | 3 |
| support.route_ticket | 3 | 3 |
| support.sla_breach_sweep | 3 | 3 |
| orders.cancel_unshipped | 1 | 1 |
| orders.order_status_lookup | 1 | 1 |
| all (of 4,000) | 17 (SFT 3, GRPO 14) | 16 (SFT 2, GRPO 14) |

The other 14 train families have none. A prompt is the full compile prompt the eval sends.

## Cells

In CODE MODE (the comparison arm), the headline cell is unseen pass in the eval .md cut. The workflow-mode headline
is pending (see Executors, above). The rule is that of `results/bakeoff/compare.py` and `floor.py`:
- ambiguous-slice rows are out;
- an item is judged when its family has `questions`;
- each item counts `round(pass_rate * 4)` of its 4 unseen seeds.

| code-mode baseline | dev judged | dev plumbing | train judged | train plumbing | held-out judged | held-out plumbing |
|---|---:|---:|---:|---:|---:|---:|
| unseen pass (code-mode headline) | 39/60 | 12/20 | 28/40 | 280/360 | **83/120** | **128/180** |
| unseen pass, ambiguous items out | 36/56 | 12/20 | 28/40 | 280/360 | 78/112 | 128/180 |
| solved (target seed) | 11/15 | 3/5 | 7/10 | 69/90 | 21/30 | 32/45 |
| unseen pass, writes > 0 | 27/48 | 6/10 | 28/40 | 141/183 | 74/111 | 68/90 |

`spec.json` `evals.*.baseline_cells` holds all 24 cells (`all`/`unambiguous` × split × kind, each also restricted to `|writes`).

### First reply and turns

Since `854180e` every lite compile episode stores `first_reply`: the first reply graded on its own, as if no nudge or repair turn followed it. It holds `stage`, `cut_off`, `parse`, `valid`, `pass_rate`, `unseen_passed`, `solved` and that reply's own `completion_tokens`. The episode also stores `repair_turns` and `nudges`. A cut-off or empty first reply is unparseable. It is never derived from `solved` and the call count. The eval summary's `turns` block has the means. For the baseline files, written before these fields existed, `evalspec.py` rebuilds them from the stored record and messages (`first_reply_of`, `turns_of`). `tests/test_evalspec.py` checks that the rebuild equals what today's eval stores, and `check-baseline` checks it on every replayed item (below).

| baseline, first reply alone | dev judged | dev plumbing | train judged | train plumbing | held-out judged | held-out plumbing |
|---|---:|---:|---:|---:|---:|---:|
| unseen pass | 39/60 | 12/20 | 28/40 | 260/360 | 83/120 | 112/180 |
| solved | 11/15 | 3/5 | 7/10 | 64/90 | 21/30 | 28/45 |
| final (after repair), for reference | 39/60 | 12/20 | 28/40 | 280/360 | 83/120 | 128/180 |

| baseline turns | episodes | output tokens / episode | first-reply tokens (n known) | calls | repair turns | nudges |
|---|---:|---:|---:|---:|---:|---:|
| dev judged | 15 | 779 | 779 (15) | 15 | 0 | 0 |
| dev plumbing | 5 | 543 | 360 (3) | 7 | 2 | 0 |
| train judged | 10 | 727 | 727 (10) | 10 | 0 | 0 |
| train plumbing | 90 | 430 | 391 (79) | 101 | 11 | 0 |
| held-out judged | 30 | 913 | 839 (28) | 32 | 2 | 0 |
| held-out plumbing | 45 | 447 | 396 (39) | 51 | 6 | 0 |

A baseline first reply's own tokens are known only when it was the episode's one call; today's eval stores them always. `spec.json` `evals.*.baseline_first_reply` and `baseline_turns` hold these.

### Scoring a checkpoint

Run from `halo_env` with `PYTHONPATH=.:../worlds:../bridge`:

```
python cards/eval-q3b/evalspec.py cells <curated stem>                                   # climb
python cards/eval-q3b/evalspec.py cells --mode milestone <curated stem> <heldout stem>   # milestone
```

It refuses (exit 1, "NOT COMPARABLE") in any of these cases:
- the eval's fixed meta, its items or its system prompt differ from the spec;
- any cell's item count or unseen denominator differs, which is what an errored episode causes;
- any episode is invalid (a host failure; the baseline has 0).

Otherwise it prints every cell, every first-reply cell and the turn counts next to the baseline's. Re-run `check-baseline` at the commit that runs a checkpoint's eval. `spec` itself refuses unless the 24 cells equal `results/bakeoff/floor.json`, which `floor.py` wrote independently.

### The final number

The final-number set (`eval --engine lite --final_number_set --seed 9xx`) is opened once, after the final recipe's
from-base retrain. Base and that checkpoint are each scored at 3 sampling seeds, mirroring the graders' 3-seed rerun.
Its items are in no spec eval, so `pair` and plain `cells` call it NOT COMPARABLE. Read it with:

```
python cards/eval-q3b/evalspec.py cells --final <base ss0> <base ss1> <base ss2> <final ss0> <final ss1> <final ss2>
```

This reads the eval files alone, with no spec.json lookup.

It refuses (exit 2) when:
- a stem isn't marked `final_number_set`;
- a marked stem has a prompt or unseen seed outside the held-back ranges;
- the executor is unknown, or `k_unseen` isn't 4.

It groups the evals by executor and splits. Within a group it prints NOT COMPARABLE (exit 1) when evals differ in:
- items;
- system prompt;
- any meta field but the model, weights, host, wall time and sampling seed;
- or when an eval of the same weights repeats a sampling seed.

Otherwise it prints every cell per weights: unseen and solved at each sampling seed, and their total over the seeds. Errored or invalid episodes are counted per eval and make the exit 1, but the cells still print. It makes no keep call.

## Serving facts

The checkpoint judges itself, so the server is part of the measurement. `eval --serving <json or @file>` records the
server's facts in the meta (`halo_env/serving.py`):
- `weights`: `<hub id>@<revision>` for base, or the merged dir's sha;
- `served_model_name`, `dtype` (resolved), `max_model_len`, `vllm_version`, `chat_template_sha256`;
- `sampling_defaults`: what vLLM takes from the weights' `generation_config.json`;
- `launch_args`: the `vllm serve` flags that change answers, as an order-free map. That covers the parsers,
  `--logprobs-mode`, `--return-tokens-as-token-ids`, `--default-chat-template-kwargs` and `--max-num-seqs`. It drops
  the weights path, host, port, key and memory headroom, plus the flags the other fields hold.

Before the run, `eval` asks the server (`/v1/models`, `/version`) and refuses facts it contradicts: the served name,
the context length or the version. It also refuses facts that don't name `--model`. Without `--serving` the meta has
no `serving` key, so `check-baseline` is unchanged.

`spec.json` `serving.expected` holds the baseline's facts as its session file and launch code give them (template
sha256 from the Halo checkout's `jinja-templates/`, version from the server image tag). `pin-serving <seeded baseline
stem>` pins the facts from the first seeded baseline eval run with `--serving`. It refuses when:
- the facts differ from `expected` in any field;
- the weights are not `Qwen/Qwen3.8-27B@<revision>`;
- the eval is not seeded;
- a pin with other facts already exists.

From then on, `cells`, `pair` and `band` (through `check_eval`) refuse NOT COMPARABLE on any field that differs from the
pin, except `weights`, which a checkpoint changes. The line names the field. Before the pin, every eval except the
baseline's own files (accepted by sha256) is NOT COMPARABLE. `band` also takes the pinned base weights only.

## Paired comparison and the keep rule

```
python cards/eval-q3b/evalspec.py calibrate-veto <base dev s0> <base dev s1> <base dev s2> [--write]  # once, before any candidate
python cards/eval-q3b/evalspec.py band <base curated s0> <base curated s1> <base curated s2> [--write]  # the item-level noise band
python cards/eval-q3b/evalspec.py pair <parent curated> <candidate curated> --dev <parent dev> <candidate dev> \
    --gold <probe.json> --gencheck <compare.json> --data_manifest <manifest.json> [...] [--siblings <sibling curated> ...]
```

`pair` checks both evals as `cells` does, then compares them item by item and run by run (`halo_env/paired.py`):
- **Items decide.** An item is better when the candidate's unseen pass count on it is higher, worse when lower; ties drop out. There are 120 main items on the climb eval. `p_better` is the one-sided exact sign test (the chance of at least `better` ups in `better + worse` fair flips).
- **Runs are reported.** It also counts unseen runs (480 on the climb eval, 120 × 4) both passed, `lost`, `gained` and neither, with the two-sided McNemar `p_runs`. An item's 4 unseen runs share one script, so run-level p overstates significance; it never decides.
- Both, overall and per split and kind. Each eval's passed runs must equal its cells' unseen count, or `pair` stops.

Offline, on stored runs: the baseline paired with itself gives 0 better, 0 worse, 120 tied, and lost 0, gained 0 with 359/480 runs passed both times. Held-out paired with itself, milestone mode, gives 83/120 and 128/180. The baseline against Gemma 4 26B-A4B on the climb eval gives items better 11, worse 63, and runs lost 203, gained 35.

**Keep rule v2 (lead, 2026-12-02; HILLCLIMB.md, research/peers/rungs/round-1-decisions.md).** On the curated eval's `all` cell (120 main items), KEEP the candidate only when all of these hold:
1. `items_better` > `items_worse` with one-sided `p_better` < 0.05. With `--siblings` (other candidates read against the same parent), `pair` computes each sibling's p against the parent and applies Holm (strict `<`) over all of them;
2. `items_better - items_worse` > the noise band and ≥ 4;
3. every guardrail passes.

A failed condition or guardrail is REVERT. When nothing failed but the band or a guardrail is missing, `pair` prints INCOMPLETE and names what is missing; it never prints KEEP without all of them. Held-out never enters. `paired.keep` implements the rule; `tests/test_paired.py` and `tests/test_keep_v2.py` pin it, including the clustered case: 3 items each gaining all 4 runs is 12 runs gained, 0 lost (run-level p 0.0005) but 3 items better, p 1/8, so REVERT.

Until `spec.json` `keep_rule.family_veto.t` is set, `pair` (every mode, every stem including `--dev` and `--siblings`) and `cells` refuse with INCOMPLETE any eval whose `meta.serving.weights` are not the pinned base weights, reading its meta only. Base evals (the pinned weights, or the measured baseline files by sha256) stay open, since the band and the calibration read them. Its first line (the eval check lines follow it) is the verdict with the train/dev split: train items better/worse (net, p), the block-400 dev items better/worse (net, dev p), and the curated dev items (reported). Then the reasons, the curated cells, the curated per-family direction, the block-400 cells (with per-family rows), per-cell unseen and solved deltas (judged/plumbing × train/dev) for both evals, and one line per guardrail.

**Guardrails** (`spec.json` `keep_rule.guardrails`; `paired.GUARDRAILS`):
- `gold_probe` (`--gold`): the candidate's gold probe json from its session's `gold` step, `as_served` run. The judged families' rows must pass at least the baseline's 15 minus 1 (14/15 passes with a WARN naming the failed row), and the plumbing rows (no judge or model call) must pass 5/5.
- `gencheck` (`--gencheck`): general_check's `compare.json` for the candidate against base. It passes with no clear drop.
- `contamination` (`--data_manifest`, one or more): each of the candidate's training-data manifests carries a `gate` with `pass: true` and the sections `provenance_allowlist`, `bank_text` and `judged_text`, each `pass: true`. Any other section present must pass too. A false anywhere is REVERT; no manifest or a missing section is INCOMPLETE. Hits are printed and never decide.
- `dev_not_worse` (`--dev`): on the block-400 dev eval, items better ≥ worse (a tie passes); the dev p is printed. The dev families are the generalization signal, since training rows sit close to the train families' prompts. The curated eval's 20 dev items are reported only.
- `dev_family_veto` (`--dev`): no block-400 dev family with items worse − better ≥ t (below).
- `do_nothing_floor` (from the curated pair): per item, only the passes on its write-expecting unseen instances count, and items with none drop out; items better > worse. The no-write half is printed beside it and doesn't decide.

**Weights binding.** The gold report's top-level `serving.weights`, the gencheck's `runs.cand.serving.weights` and the candidate's dev eval `meta.serving.weights` must equal the candidate curated eval's `meta.serving.weights`. The parent's dev eval must carry the parent curated eval's weights (for the measured baseline file, which predates the field, the pinned base weights). Missing weights on a guardrail file make it INCOMPLETE; other weights are NOT COMPARABLE. A model-name mismatch, gold families, n or seed differing from `spec.json` `gold_probe`, a gold row not complete, or an uncalibrated judge answer are NOT COMPARABLE too.

**Family veto t** (`calibrate-veto`, astra-r3.md section 3). Score base on the dev eval at sampling seeds 0, 1 and 2 (pinned base weights). Each dev item gets its three unseen-pass counts (s0, s1, s2). With c the number of unequal pairs among them, the null over the 6 ordered assignments of those runs to parent and candidate gives the item weights (W, tie, B) = (c, 6 − 2c, c). Per family the exact distribution of W − B is the convolution of its items' weights, and t is the smallest positive integer with P(no family at W − B ≥ t) ≥ 90%, computed in integers. `--write` stores t, the per-family tables, the tail rates, the item weight histogram, the method, the inputs (stem, sampling seed, sha256) and each ordered seed pair's per-family worse − better in `keep_rule.family_veto`. It refuses once t is set; t is never recalibrated, and `spec` keeps it.

**Noise band.** Score the baseline on the curated eval at sampling seeds 0, 1 and 2 (pinned base weights), nothing else changed. Then run `band <s0 stem> <s1 stem> <s2 stem> --write`. Over the 3 pairs, the band is the largest of `|better - worse|` and `2 * sqrt(better + worse)` on items, so a pair whose item changes cancel by luck still sets a bar. `--write` stores the band (`unit: item`), the pairs, the sampling seeds and the files' sha256 in `spec.json` `keep_rule.noise_band`, and `spec` keeps it (a band without `unit: item` is dropped). `band` takes exactly 3 evals, at sampling seeds 0, 1 and 2.

How strict the rule is: with d items that changed, p < 0.05 alone already needs:

| changed items d | smallest passing better/worse | net | one-sided p |
|---:|---|---:|---:|
| 5 | 5/0 | +5 | 0.031 |
| 10 | 9/1 | +8 | 0.011 |
| 20 | 15/5 | +10 | 0.021 |
| 30 | 20/10 | +10 | 0.049 |
| 40 | 26/14 | +12 | 0.040 |
| 60 | 37/23 | +14 | 0.046 |

So the band adds a bar beyond the p value only when baseline-vs-baseline item changes are about the candidate's or larger. On 120 climb items, a net of +5 to +14 items is the smallest that can be kept; the floor of 4 binds only when p is met at a smaller net, which the sign test never allows at p < 0.05.

## Offline check: the baseline reproduces at today's tip

`evalspec.py check-baseline` makes no model call and uses no network. Latest run: a `git archive` export of work `161225a`, which holds this card and halo_env with the first reply, sampling seed, paired comparison and final-number guard; worlds at `fa658b1` and bridge at `9f148a0` (vendored host fd651a1507). On that export, `spec` rewrites `spec.json` byte for byte. Earlier runs at `76ab3f0`, `d5fcbaf` and `7cbfee2` gave the same result. It runs today's `lite_eval.run` with the baseline's argv and a replay client. For each request, the client returns the stored reply for that exact message list, so a single changed prompt, nudge or repair message would be a miss. The judge and node adapters refuse.

| | curated | held-out |
|---|---|---|
| meta that today's code writes, minus model/host/wall | equal | equal |
| replay misses (prompt, nudge or repair text that changed) | 0 | 0 |
| attempts, final stage, final script | 150/150 equal | 111/111 equal |
| runs re-executed in today's QuickJS host, compared on status, passed, output, tests, effects, counters, error | 460, 0 differ | 290, 0 differ |
| runs kept as stored (the run made judge or model calls) | 275 | 250 |
| ladder from today's `grade()` | equal | equal |
| all 24 cells | equal | equal |
| first reply and turn counts today's eval stores = the rebuild from the baseline files (items whose first reply ran on judged runs are left out: the replay has no judge) | 95 checked, 0 differ | 64 checked, 0 differ |
| one-call episodes whose first-reply grade = the final grade | 137, 0 differ | 100, 0 differ |

The gold probe's 5 plumbing rows (no judge or model call) re-run through today's bridge Runner: 5/5 equal.

What this proves, cell by cell:
- **Plumbing cells (12/20, 280/360, 128/180) are re-executed in full.** Every stored run is re-executed and matches.
- **Judged cells are regraded, not re-executed.** Every dev and train judged run called the judge (0 of 100 unseen runs re-executed). On held-out judged, 24 of 116 unseen runs re-executed, and 81 of the 83 passes come from runs that called the judge.
  - For these runs, the items, prompts, scripts, stages and grading are today's.
  - The judge's answers are the baseline's, and they are not stored, so re-executing these runs needs the GPU judge.
  - No code the logprobs judge uses changed since `78cdb4e`: `bridge/agentrun_bridge/openai.py` and the codemode host are unchanged, and the `backends.py` hunks don't touch `load_node_adapters` or `judge_adapter_name`.
  - The missing runs (dev+train plumbing 12, held-out plumbing 8, held-out judged 4) belong to items whose script never ran. Each counts 0, as in the baseline.

Negative controls:
- A script replaced by `return null` is flagged by `run_diffs` on passed, output, effects, tests and counters.
- A changed repair header (`js_surface.REPAIR_HEADER`) makes `check-baseline` fail with 24 replay misses (13 curated, 11 held-out, the items that needed a repair turn). Exit 1.
- Putting noop-cap-1 on the eval rows (`build_rows` default `max_noop=1`) makes `spec` refuse on both evals.
- A checkpoint eval with temperature 1.0 makes `cells` refuse, and so does one with a single errored episode per eval (cell sizes differ).

## halo_env commits since the baseline (78cdb4e)

None moves an eval row or a cell, as shown above. Their reach into `halo_env.eval --mode codemode`:

| commit | change | on the eval path? |
|---|---|---|
| 957f764 | noop-cap-1 | no: only `build_grpo_splits` train passes `max_noop`; eval items are byte-equal (sha above) |
| eb47f9a | C-EMPTY, text-match re-ask | no: `text_match` is the `text-match` adapter; this eval uses `openai` (logprobs) |
| 69e0c73 | memo_judge lock | no: memo_judge is used by `script_verify` and `replay` only |
| 375a28b | fakes refusal | no: `halo_env.fakes` is test-only |
| 1e94b1b | do-nothing flags | additive: new record fields and .md rows; cells unchanged |
| 84927c5 | per-seed `adapters_for` | default None takes the old path |
| 2c5bbac, 37e2346, 5ec3eb6, e372eb1, 3950130, a84bc38, ee220bf, 3f02022, a0c1d5e | decontam, dialect pins, oracle, replay, compile preflight | no: SFT/GRPO data, replay or the compile arm, not codemode eval |
| 0bb329b, 2dbb22c, 0c4f88c, d97a549, c27d4de | dataset cards | no code |
| bridge 027c2f0 .. 9f148a0 | refusal as EffectFailure, vendored host to fd651a1507 | the gold probe's Runner only (codemode doesn't use the bridge Runner); its 5 plumbing rows re-run equal |
| e1b2bc2 | final-number guard | refuses seeds 1.9M..2M and their unseen pool only; this eval's seeds are 1.0M blocks, so it is untouched |
| 854180e | first reply, turn counts, `--sampling_seed` | additive record and summary fields; without the flag no seed is sent (replay bodies equal) |
| 08b683c, 0153e26 | `paired.py`, `--final_number_set` | not on the eval path unless the flag is given |
| 0929824 | vendored `codemode_host/node_modules` (no npm at setup); the commit also carried Lane C's executor default in `eval_command.py`: `--executor` (default `workflow`), `spec_eval()`, and `heldout_wf` as the default eval of `check_fresh` and `score_fresh` | codemode runs the same packages (byte-equal to `npm ci --ignore-scripts`); the grader command's default executor moved to workflow |

`compiler/` (its `pairs/dates.js` is the codemode `dates` prelude) and `worlds/gold` have no diff since `78cdb4e`.

Worlds `4c9933b` rewrote the task paraphrases. Those are served only by `halo_worlds.compose.paraphrased` (train), not by `halo_worlds`, and the user prompts are byte-equal.
