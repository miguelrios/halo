# Teaching Inkling-2-Mini to write workflow scripts

The clean adapter passed **267.50 of 300 workflow runs** per sampling seed, up from **238.00** for stock Inkling-2-Mini. Running its JavaScript directly in QuickJS gave a larger gain, from **221.00 to 279.67**. Both improvements held on all six sampling seeds.

| Runs passed per 300 | Stock Mini | Clean adapter | Paired gain | Paired 95% interval |
|---|---:|---:|---:|---|
| Workflow compiler | 238.00 | 267.50 | +29.50 | +20.83 to +38.17 |
| QuickJS code executor | 221.00 | 279.67 | +58.67 | +46.50 to +71.00 |

## What changed

Given a task and a list of tools, Mini writes a JavaScript function body. In workflow mode, a compiler translates the body into an executable workflow. In code mode, QuickJS executes the body. Both executors check the resulting world state. We trained Mini on scripts that its own stock checkpoint could already write and that both executors could verify.

The training set contains 563 scripts from 305 simulator families. A script had to compile on its first attempt, pass checks on ten training worlds, run in QuickJS and pass the row cleaner. We kept one verified script per task and applied loss only to the final assistant reply. With seed 44, two epochs and a learning rate of 0.0003 after two warmup steps, the fit took 36 updates on one H200. The rank-16 adapter covers the query, key, value and output projections on physical layers 6–17.

## The final paired run

| Sampling seed | Stock workflow | Adapter workflow | Stock code | Adapter code |
|---|---:|---:|---:|---:|
| 12 | 231 | 270 | 225 | 286 |
| 13 | 261 | 272 | 230 | 286 |
| 14 | 232 | 282 | 233 | 279 |
| 15 | 215 | 252 | 211 | 270 |
| 16 | 235 | 272 | 210 | 278 |
| 17 | 254 | 257 | 217 | 279 |
| Mean | 238.00 | 267.50 | 221.00 | 279.67 |

Across the six sampling seeds, empty initial replies triggered 609 native writer recovery turns for stock Mini in workflow mode and 604 in code mode, with zero such turns for the adapter in either mode (`writer.recovery.n`).

For each sampling seed we tested stock Mini and the adapter on the same cold B200 server. Each mode saw the same 15 primary families, five procedures per family and four unseen worlds per procedure. The 36 ambiguity procedures were scored separately. We resampled procedures within each family 100,000 times, keeping their worlds and all six sampling seeds together. The intervals measure uncertainty within block 909. A second block could give a different gain. The primary attempt passed the structural checks before anyone read scores. It used zero redraws. Two earlier starts stopped before item generation or inference.

## How we selected the recipe

We registered 117 candidates. Of 81 confirmation evaluations, 73 passed, six missed and two were invalid. Twelve registered snapshots received no evaluation. Results varied across training seeds. Confirmation scores chose the recipe and overstate its expected score. The table above comes from the separate cold paired evaluation on sampling seeds 12–17.

Four of 214 selection stages were invalid because the compiler could put two separately scoped declarations with the same JavaScript identifier into a single workflow step. The validator rejected the duplicate declaration. This happened to three adapter episodes and one stock episode. The final protocol allowed one structural redraw decided before score access.

## Training provenance

A field-by-field reconstruction found that 70 of the original 633 prompts contained wording from a retired Fireworks-served bank. A whole-string cleaner had missed sentences embedded in structured input fields. We retired the earlier c108 adapter, removed exactly those rows and repeated the selected recipe. All 563 retained system and user prompts reproduce with the Qwen bank. We kept the original scripts and row order. No replacement samples were drawn. [Training audit and reconstruction](https://github.com/miguelrios/halo/tree/ft-inkling-handover/recipe/inkling)

## Reproduction

Run `bash recipe/inkling/train.sh` from the public fork with `HALO_SCRATCH` set to a writable directory. The native training template used effort header 0.9. For evaluation the stock and adapter writer and typed roles both use effort none (header 0). The typed client appends the assistant text header after tokenization and reads the registered label probabilities. The cold evaluation used the released engine adapter on the dedicated Halo 1.3.0 vLLM image.

Set `SAMPLING_SEED` to each value from 12 through 17. Supply the immutable model and evaluation-dataset revisions in the command below and use a distinct output directory for each seed.

```bash
bash recipe/inkling/evaluate.sh --adapter 'miguelriosberrios/inkling-2-mini-handover@e82341ce456ce4438a2ccf15b12ccfe24d97ac7f' --dataset 'miguelriosberrios/inkling-2-mini-handover-eval@fd9439c84dba8c06186275ce15b1855802bdd52b' --seed "${SAMPLING_SEED:?}" --out "/scratch/final-s${SAMPLING_SEED}" --writer-effort none --typed-client prefill_v1
```

## Third-party materials and platforms

Thinking Machines supplied Inkling-2-Mini and its tokenizer. White Circle supplied Halo and the upstream PR #407 adapter conversion. The evaluator uses the vendored AgentRun workflow compiler and QuickJS. Improved using Qwen. The retained requests use canonical task templates and the Qwen text bank. [Recipe, serving configuration and credits](https://github.com/miguelrios/halo/blob/ft-inkling-handover/competition/SUBMISSION.md)

**Team lead:** @miguelrios

**Platforms used:** Modal for sampling, training, adapter conversion and paired evaluation. Prepared for the White Circle Halo Competition, ft-inkling track.
