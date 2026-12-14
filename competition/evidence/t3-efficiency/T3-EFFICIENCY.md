# Cost per solve: BA4 against stock, from recorded runs

Nothing was re-run for this table. Every number is read from the `summary` block of a committed eval record: aggregate
fields only, with no episode or item read.

## Which records

Every arm ran our internal development eval (288 prompts, 4 worlds each) under one harness configuration. We checked
that every record's `meta` holds the same settings: `js-v3` prompt, temperature 0.6, at most 2 turns, 0-shot,
max_tokens 4096, logprob judge, `emit` mode, `lite` engine. Each arm has sampling seeds 0, 1 and 2.

Paths are under `results/bakeoff/Qwen-Qwen3.8-27B/`.

| arm | records |
|---|---|
| stock | `r4base/ss{0,1,2}/` |
| CW | `rung4-child/r4/ss{0,1,2}/` |
| DOSE3 | `rung4-gate-dose3/r4/ss0/`, `seed-check/sft-dose3-s51/r4/ss{1,2}/` |
| BA4 | `brier-anchor-4-read-child/r4/ss0/`, `brier-anchor-4-r4cal-child/r4/ss{1,2}/` |

## What the fields mean

The definitions are in `halo_env/halo_env/aggregate.py`.
- **Episode.** One prompt. The model writes a script, gets at most 1 repair turn, and the script runs.
- **Solved.** The episode's own `solved` flag. Separately, the script runs on the prompt's 4 worlds:
  `compile.pass_rate` x 1,152 gives worlds passed.
- **Cost of an episode.** Writer calls plus the judge calls in the workflow run. Tokens are prompt plus completion,
  so most of the roughly 4,000 per episode is prompt; completion is about 590. Wall time is writer wall plus run wall.
- **Per solved.** The mean cost over solved episodes only.
- **Amortized.** Total cost over all scored episodes, divided by the number solved: the cost of one solve, counting the
  failures it took.
- **Repair turns.** Writer attempts after the first reply, per episode.
- **Latency.** Measured under batched serving (all prompts in flight, at most 256 sequences), so it is per-episode
  wall under load, not single-request latency.

## Result (mean of seeds 0, 1, 2; per-seed values in brackets)

| | stock | CW | DOSE3 | BA4 | BA4 / stock |
|---|---:|---:|---:|---:|---:|
| prompts solved, of 288 | 231.3 [236/229/229] | 272.0 | 273.0 | 274.7 [272/277/275] | +43.3 |
| worlds passed, of 1,152 | 847 [869/830/842] | 995 | 1,031 | 1,074 [1,076/1,077/1,069] | +227 |
| **tokens per solve, amortized** | 5,653 [5,593/5,563/5,805] | 4,229 | 4,300 | 4,242 [4,266/4,155/4,304] | **0.75** |
| tokens per solved episode | 4,298 | 3,965 | 4,074 | 4,038 | 0.94 |
| **model calls per solve, amortized** | 2.53 | 2.17 | 2.18 | 2.16 | **0.85** |
| model calls per solved episode | 2.12 | 2.04 | 2.06 | 2.06 | 0.97 |
| judge calls per run | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| judge tokens per run | 236.8 | 234.5 | 237.6 | 229.4 | 0.97 |
| **repair turns per episode** | 0.175 (151 of 864) | 0.050 (43) | 0.061 (53) | 0.057 (49 of 864) | **0.32** |
| writer completion tokens per episode | 642 | 558 | 591 | 589 | 0.92 |
| **wall per solve, amortized (s)** | 24.3 | 18.5 | 18.8 | 18.6 | **0.76** |
| wall per solved episode (s) | 18.6 | 17.4 | 17.8 | 17.7 | 0.95 |
| whole read wall (s) | 389 | 385 | 380 | 375 | 0.96 |

## Reading

- On the same 288 prompts, BA4 solves 43 more prompts per seed than stock (227 more worlds).
- Counting failed attempts, each BA4 solve costs 25% fewer tokens, 15% fewer model calls and 24% less wall time than
  a stock solve.
- BA4 needs a repair turn a third as often as stock.
- Most of this saving comes from CW, the script-form fix, and BA4 keeps it. CW is already at 4,229 tokens and 2.17
  calls per solve. The confidence branch (DOSE3) and the calibration fit (BA4) add no measurable cost: judge calls
  stay at 1.00 per run and judge tokens at about 230.
- The saving comes from fewer failures, not cheaper successes. Counting only solved episodes, BA4 is within 3-6% of
  stock on tokens, calls and wall time.
- We ran no significance test on these fields. Per-seed amortized tokens range over 4,155-4,304 for BA4 and
  5,563-5,805 for stock, and the two ranges do not overlap.
