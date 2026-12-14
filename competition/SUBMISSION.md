# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.8-27B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal
- Team lead: @miguelrios
- Team: solo, with the AI agents disclosed in the manifest's agents list
- Branch of the public fork that holds the final code: `ft-hf-handover` (github.com/miguelrios/halo)

## What changed and why

Qwen3.8-27B writes workflow scripts that ask it small typed questions and read each answer's confidence; the host's
compiler checks every script before anything runs, and a refused script gets one repair turn with the compiler's
message. Our first recipe (BA4-clean) taught the model to hand a case to a person when the record does not settle the
question: an SFT on its own sandbox-verified scripts that hand over below 0.5 confidence, then a Brier fit of that
confidence over every rotation of the answer options, anchored to the SFT model on clear items.

Most of the workflow runs BA4-clean still lost were scripts the compiler refused (74 of the 77 judged runs lost on its
seed-42 fit), nearly all for one rule: a question must be a literal, or a constant that holds one. They came from tasks
whose options are known only at run time. VALID-JEV-3 teaches one pattern for that shape: loop over the candidates,
ask one fixed yes/no question about each, then pick after the loop or hand the case over. Its first stage adds 80 rows
that code generated (40 compiler-valid scripts, and 40 refused scripts followed by the compiler's real error and the
fix, on small apps that share no tool name with our frozen probe) to BA4-clean's stage-1 rows, and trains on each row's
last assistant turn only. Its second stage fits confidence on four decision types (choice, pick with a none option,
yes/no and a leveled score) instead of choice alone.

RFT-1 keeps that recipe and adds 101 stage-1 rows written by stock Qwen3.8-27B itself: first-shot
workflow scripts sampled on 380 train-split tasks and kept only by deterministic verifiers (the AgentRun compiler
accepts the script first shot, the world checker passes it on two seeds, it passes when run as plain JavaScript, and
our data checks refuse nothing), then filtered for the frozen probe's tool names, our test-bank guards and two script
lints. No other model wrote, judged or edited a training row. SOUP-2, the submitted model, is the uniform average of
RFT-1's five training fits (seeds 42-46, fixed before they ran): one stage 1, five Brier fits on it, each folded, and
the five folds averaged with weight 1/5 (`recipe/soup2_merge.py`). The recipe, the data builders and the configs are under
`recipe/` (RFT-1's provenance: `recipe/valid1/README.md`), and the task generator is under `worlds/`.

## Result

The submitted model is SOUP-2, the uniform average of RFT-1's five training fits. No Fireworks-served text and no
DeepSeek-V4.1-Flash text is in its training data: its texts were written by stock Qwen3.8-27B or by code. Improved using
Qwen: 102 replay prompts come from SmolTalk, which Hugging Face generated with Qwen2.5-72B-Instruct.

eval_command, published set, workflow executor, runs passed of 300 per seed, sampling seeds 0-2, stock and SOUP-2
measured in one job: stock 199.33, SOUP-2 286.33 (66.4% -> 95.4%). The code executor: stock 209.67, SOUP-2 277.33.

| one job: one container, one H100, one checked tree | sampling seeds | workflow, per seed (mean) | code, per seed (mean) |
|---|---|---|---|
| stock | 0, 1, 2 | 199, 195, 204 (199.33) | 217, 204, 208 (209.67) |
| SOUP-2 | 0, 1, 2 | 284, 288, 287 (286.33) | 282, 274, 276 (277.33) |

That job measured the already-chosen candidate, as the template asks (base and commit in the same job, same seeds,
same data), and its result was taken as it came. The runs before it:

| SOUP-2 run (all on one scoring path) | sampling seeds | workflow, per seed (mean) | code, per seed (mean) |
|---|---|---|---|
| first read | 0, 1, 2 | 286, 289, 290 (288.33) | 280, 273, 275 (276.00) |
| re-run (confirmation i) | 0, 1, 2 | 284, 287, 286 (285.67) | 280, 273, 277 (276.67) |
| new seeds (confirmation ii) | 3, 4, 5 | 286, 278, 290 (284.67) | 284, 275, 277 (278.67) |
| stock, an earlier separate run | 0, 1, 2 | 199, 194, 209 (200.67) | 195, 209, 209 (204.33) |

- The first read and its re-run at seeds 0-2 average 287.00 workflow and 276.33 code. The re-run repeats the same
  sampling seeds, so it adds no new samples; seeds 3-5 do.
- Confirmation, frozen before the last two scoring runs: the re-run at seeds 0-2 and the run at seeds 3-5,
  pooled, had to beat RFT-1's same-path five-fit means (workflow 283.87, code 274.21); they give 285.17 and 277.67.
  General check 0.9000 with no clear drops; frozen probe 1 of 72 runs refused.
- These ran on a Modal-only path that ships the clean tree to the scoring container as a checked git bundle; on that
  path VALID-JEV-3 s42 re-scored 286/283/280 against 286/280/278 originally. Stock's runs are the ones read in the
  earlier scoring run, on the same item file.

One H100, Qwen/Qwen3.8-27B served as the eval card pins, chat template with thinking off, 3 repeats per run.

The loop-pattern fix of the recipe was designed from failure counts on the published set (counts only, no item text),
so the published-set gain is test-set-informed; the frozen probe, which shares no tool name with the new rows, and the
frozen confirmation runs are the independent checks. From Dec 9 through Dec 11, we logged 178 published-set executor runs for model selection
(88 workflow, 90 code) and four paired stock/SOUP-2 measurement passes, for 182 total.
Six earlier paired discovery comparisons covered JEV-4, LBC and RFT1-UNANCHOR.
Of the ten arms preregistered after we added the paired local gate, nine stopped locally with zero published reads and
only Arm E reached published discovery, where it fell 0.33 workflow and 10.00 code passes per seed below SOUP-2
(see “After SOUP-2” in the writeup). The organizers' rerun on fresh items is the test of generalization.

**BA4, the first training run (not submitted).** Replaced because its training texts came from a service whose terms
bar training use (text banks written by DeepSeek-V4.1-Flash, served by Fireworks AI). Its measurements are reported
only in the writeup's history section; none of them is a measurement of SOUP-2.

## How to reproduce

```bash
HALO_SCRATCH=/path/to/large/volume bash recipe/soup2_chain.sh   # run.command: verify, then every stage from stock
```

`python3 recipe/soup2.py verify` runs first, on CPU: RFT-1's checks (the training rows, the frozen probe's taskset, the
stage-1 split and config, the fit's configuration and 72-step schedule), then that the five fits differ only in their
seed and that the shipped merge script is the one the soup ran. The rerun installs nothing, so it uses Halo's torch
gated-backward kernel instead of the tilelang kernel our runs were trained with; the writeup reports how far that moved
a rebuild of BA4.

On the pinned public image, the submitted command rebuilt SOUP-2 from stock in 12,774.2 seconds (212.9 minutes).
The full job took 12,825.5 seconds on two H100s (7.1253 H100-hours). The run used a shared Hugging Face cache.
For an empty cache, including the stock download, our estimate is 275 minutes. [Timing receipt](evidence/repro-soup2/chain-summary.json)

Score a model with `python halo_env/scripts/eval_command.py --weights miguelriosberrios/qwen3.8-27b-handover@4e03f8f4496893d7f60cdc26e6888182e3fa733c --seed 0`
(seeds 0, 1 and 2; about 4 to 5 minutes per seed on one H100,
serving included).

## What it builds on

Qwen/Qwen3.8-27B (Apache-2.0); HuggingFaceTB/smoltalk `smol-constraints` (120 replay prompts, Apache-2.0; improved using Qwen) and NVIDIA's
nvidia/Nemotron-Post-Training-Dataset-v1 `tool_calling` (120) and `stem` (40) (160 replay prompts, CC BY 4.0), prompts only, source
responses removed;
DeepSeek-V4.1-Flash-1017 served by Fireworks AI: new evaluation texts and a decision-model comparison; BA4's training text banks, first run only (not submitted); none of its text trains BA4-clean; BFCL act-or-hold twins at
7f20cf1 (Apache-2.0) and When2Call at 0582f774 (CC-BY-4.0) (evaluation); Halo 1.3.0 (competition base 2ffbfc15); vLLM 0.32.0; AgentRun (@parcha/agentrun-dsl 0.1.0-beta.80 (commit fd651a15), vendored in the fork under bridge/agentrun_bridge/vendor/; bundles typebox 1.3.27, MIT); pi-codemode, acorn and quickjs-wasi
(comparison run); general check: IFEval at 966cd895 (Apache-2.0), MMLU at c30699e8 (MIT), GSM8K at 740312ad (MIT), BFCL at
61fc0608 (Apache-2.0); τ²-bench v2.0.0 (MIT) and SOP-Bench at f6d43858 (CC-BY-NC-4.0, non-commercial, evaluation only), CW only;
CW paper panel: GPQA-Diamond at 56686c06 (MIT repository, CC-BY-4.0 card), AIME 2025 and 2026 (CC-BY-NC-SA-4.0, non-commercial),
LiveCodeBench release v6 at 0fe84c39 (licence: the card says only "cc" and names no variant).
The same entries as `builds_on`.

## Limits

We measured SOUP-2 on both published executors, the frozen refusal probe, the general check and our local suite.
On the local r4 workflow development eval at seed 0, SOUP-2 as the base passed 996–1,008 of 1,152 runs across four
same-job comparisons (SOUP-3, the rebuild, D1-SR and Arm E). In local code mode at seed 0, SOUP-2 passed 951 of
1,152 runs when paired with Arm E and 955 of 1,152 when paired with stock. The transfer, cost and guard results
in the writeup are from BA4. We did not repeat those measurements on SOUP-2. The
code executor is below BA4-clean's 291.67: it checks only syntax, so scripts the workflow compiler would refuse and the
model would repair crash at run time there. The stock-written rows are the scripts stock already wrote correctly on
the first shot; stock solved none of the runtime-options tasks, so those rows stay code-generated. The recipe's fix is
test-set-informed, and its ship rules were frozen after reads. The development eval is internal (its family names are
in the published rows manifest); our internal test banks are sampled from the same world generator we publish, so the
generator can produce items close to them; we withhold item texts our guards flag, but the generator itself is public.
No measured transfer to plain tool-calling chat. Hand-written ambiguous text is harder than model-written text.
Knowledge (MMLU) has a lower bound below stock. The guards cannot be rerun, because their inputs index our test banks;
the rows rebuild from the recorded guard decisions. The model is tuned for one host (the pinned AgentRun compiler and
interpreter). The public image uses torch's gated-backward kernel in place of tilelang's, which measurably changed
BA4's stage-2 fit. The SOUP-2 rebuild passed all four frozen checks. On paired r4 it passed 1,001 of 1,152 runs
against 1,004 for the shipped checkpoint. [Rebuild verdict](evidence/repro-soup2/verdict.json)

## Acknowledgment

- Rules read and accepted by: @miguelrios, 2026-12-13
