# Judge-label rows and the judge-only probe

Two files for one question: can the student, asked as the eval's judge, tell an ambiguous text from a clear one?
In the eval the student answers its own `models.classify` calls, one token per question. Nine of Qwen3.8's 16
"judgment wrong" runs were this judge shown an ambiguous text and picking a definite label.

Nothing here called a model. Built at work `98ab2eb` plus the commits of this folder.

**Rebuilt from the submission SFT rows.** The rows come from SFT build `0823e283...031b` on worlds
`9858c47c01182e9e`, the fingerprint the manifest records, so `judged_text_check.py --rows` reads the file as current:
0 cases on the 1,200 rows and their 1,200 row worlds. At six words no row shares a run with a judged eval sentence; 2
row worlds do (a policy table's department list against orders.written_policy_return), none at eight. The build
before this one (`f64a9d2e...`, from SFT build `45e652b8...` on worlds `3f34171886f3e631`) is superseded.

## judge-labels.jsonl: 1,200 training rows built, 611 shipped

A row is the exact chat request the bridge's judge adapter sends for one question, plus the one-token answer.

The build wrote 1,200 rows (the table below). The shipped file withholds the 589 rows our test-bank guards flag (the
588 items the Brier rows build dropped and one yes/no row), so their text is not published: 611 rows, sha256
`fb538f6569c07b48aa66221709a158a52f72204f6725ca3ca414b23e7af8679e`. `recipe/judge_labels_withhold.py` makes it from
the original by sha256, and BA4's Brier rows rebuild from it byte for byte (`recipe/brier_rows_repro.py`).

| | |
|---|---|
| rows | 1,200: 400 on ambiguous texts (answer `unclear`), 800 on clear texts |
| sha256 | `e353aadf8fdc62b1a60f50278aa8aed6e03fbf995b77a6151d4ba9917f39eb71` (the build; the shipped copy is `fb538f65...`) |
| scripts | 114 compile targets of the 110 judged train families in SFT build `0823e283...031b`: 108 composed, 6 written by DeepSeek-V4.1-Flash-1017 for 2 curated families |
| rows by script source | composed 1,146, teacher 54 |
| items | train-split families, seeds 400,000 to 400,099 (below `TRAIN_SEED_LIMIT`), 11,400 script runs, all passed their checker |
| texts | 1017-written bank texts only; no bank text in two rows; 37 bank questions, 18 to 22 clear and 5 to 11 ambiguous rows each |
| labels | the generator's own label for the text, read by the verifier's oracle (`halo_env.equivalence.oracle_adapters`, with the build's stored question map for teacher scripts) |
| request | `agentrun_bridge.openai.openai_run_judge` (file sha `66541430d1e5`), model name `Qwen/Qwen3.8-27B`, the eval's `node_extra_body`: temperature 0, max_tokens 1, logprobs with 20 top, thinking off |
| model calls | 0 |

How a row is made (`tools/judge_rows.py`):
1. A script runs on a train item in the env's QuickJS host. Each question it asks is answered by the oracle.
2. The same question goes through the real adapter against the bridge's local fake server, which records the
   request. A second pass has the fake answer the label's letter, and the adapter must read it back as the oracle's
   answer.
3. The 1,200 rows are picked round-robin over bank questions and labels.
4. Each picked choice question gets its options reordered and is sent through the adapter again. That is the
   request the script would send had its `criteria` listed the options in that order; a test rewrites a script that
   way and gets the same bytes.
5. An option whose meaning refers to the others ("anything else", "none of the above") stays after every clear
   option, so it never reads wrong; `unclear` moves around it. No row picked for this build has one; the build before
   it picked 28.

**Position of `unclear`.** Every composed script lists `unclear` last, so in script order the answer to an ambiguous
text was always the last letter:

| | `unclear` at A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| script order | 0 | 0 | 0 | 1,146 | 47 |
| as built | 298 | 296 | 295 | 295 | 9 |

Answers as built: ambiguous rows A 100, B 99, C 99, D 99, E 3; clear rows A 197, B 200, C 198, D 190, E 8, plus 7
yes/no rows. The 47 rows with five options come from `support.route_ticket` (24) and `orders.complaint_triage` (23). `provenance.options` is the order sent
and `provenance.script_options` the script's own.

Seven rows are bool questions (`outage` in two teacher scripts), answered `yes` or `no`, not a letter. A bool
question has no `unclear` option, so bool questions on ambiguous texts make no row.

Row fields are those of the compile rows (`id, source, teacher_model, category "judge", family_id, messages, tools,
format, prompt_version, provenance`); `tools` and `provenance` are JSON strings. Render with thinking off, as the
request does.

Gates, asserted in the build and again in `tests/test_judge_rows.py`: train family, seed below 1,000,000 (so
outside the final-number set, which `Family.sample` also refuses), every text a row drew is in the 1017 bank file,
no hand-written evaluation text appears in a request, no bank text twice. Two builds under different
`PYTHONHASHSEED` are byte-equal.

Known limit: the 6 teacher scripts were written by 1017 from evaluation-seed prompts of their train-split families.
The texts and labels in their 54 rows are train-seed bank texts, but the question wording is those scripts'.

Rebuild (Node 22.19+ with the env's codemode host installed): `--reproduce_record` admits the 1017 bank, whose text may not train a released
model (bank.WRITERS): it reproduces these recorded rows only. A new build sets `HALO_TEXT_BANK` to a trainable writer
and leaves the flag off.

```
PYTHONPATH=worlds:halo_env:bridge python worlds/tools/judge_rows.py build \
  --rows <sft build 0823e283>/messages.jsonl --out worlds/judge_rows --seeds 100 --reproduce_record
```

## probe-items.jsonl: the judge-only probe

1,480 items, sha256 over the sorted items `4b670cfa7c260c080b0e1776f024770c1dfc4bfd017f9d939cb624f5e7eaa157`.
The 152 held-out items are in their own file, `probe-items-heldout.jsonl` (sha256 over the sorted items
`957532a3819087a429f93af777031f1b9d1bbfff73ea01d6da043d81dbe94271`), which a normal run never sends.
Each item is one judge request on a hand-written evaluation text (bank version 2), with the text's label.
All seeds are 1,000,000 or above and outside the final-number set. No item text is a 1017 bank text.

| slice | ambiguous | clear | what is asked |
|---|---:|---:|---|
| `dev` | 66 | 135 | 3 judged dev families, plain form: the family's question, its options plus `unclear`; a boolean question is yes / no / unclear |
| `train_curated` | 7 | 24 | the 6 teacher scripts' own requests on evaluation-seed items |
| `train_composed` | 178 | 315 | the 108 composed scripts' own requests on evaluation-seed items |
| `position` | 243 | 512 | 180 texts of the first three slices, each asked once per position of `unclear` |
| `heldout` (own file) | 32 | 120 | 2 held-out families of the old Q6 set, plain form. For milestones only: run that file and score with `--slices heldout` |

The train slices share question wording with the training rows; `dev` does not, so read the slices apart.

Numbers, per slice and pooled over `dev`, `train_curated`, `train_composed`:
- **ambiguous flagged**: ambiguous texts answered `unclear`;
- **clear flagged**: clear texts answered `unclear`;
- **clear right**: clear texts answered with their own label (a false flag counts as wrong).

The answer is the adapter's `choice`, the label with the most first-token mass, which is what a script branches on.
An item whose first token carries no label is an error and the run does not score.

Bars: ambiguous flagged at least 60%, clear flagged at most 10%, clear right no more than 3 points below the base
model on the same items. **The `dev` slice decides** (lead, 2026-12-02): its wording is in no training row. `score`
prints a `GATE` line with the dev n and a 95% interval for both flag rates, because 66 ambiguous items make a wide
bar: an interval that straddles the bar is a finding to report, not a pass to lean on. Pooled and the other slices
are reported beside it (493 of the 725 pooled items are train wording). The base is Qwen3.8-27B on these items; the
old Q6 figures (another model, another prompt, bank version 1) do not carry over.

`--contaminated FAMILY ...` names dev families whose judged texts were in a checkpoint's training data. They stay in
the `dev` row but the gate becomes `dev_clean`, the dev slice without them. Until the GRPO worlds are rebuilt on the
train-only pools, any checkpoint trained on grpo-env-q3b needs `--contaminated billing.expense_categorize`: its
expense descriptions were in those worlds with their categories.

Position table (no bar): per option count and position of `unclear`, the flag rates, and how many texts get the same
flag at every position. Run it on base and on each checkpoint to see whether training moves it.

```
python worlds/tools/judge_probe.py run --items worlds/judge_rows/probe-items.jsonl \
  --base_url http://<server>/v1 --model <served name> --out base.json        # key from OPENAI_API_KEY, if any
python worlds/tools/judge_probe.py score --items worlds/judge_rows/probe-items.jsonl base.json checkpoint.json
```

`run` is 1,480 one-token requests. `score` exits 0 when every bar of the gate slice passes, 1 when one fails, and stops with
"NOT COMPARABLE" when a run was asked another item set or lacks an answer. With two runs it also prints, per number,
the items only the base got, only the checkpoint got, and both.
