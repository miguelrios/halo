# Teaching Inkling-2-Mini to write verifiable workflow scripts

**White Circle Halo Competition · ft-inkling**

- Team lead: @miguelrios
- Branch of the public fork that holds the final code: `ft-inkling-handover` in `miguelrios/halo`
- Base commit: `2ffbfc15639dc288163214618e17a2e76d63c1fa`
- Best-use track: Modal

## What we trained

Stock Inkling-2-Mini wrote the scripts for **c108-clean563**. We kept answers that compiled and passed both the training worlds and the QuickJS executor. On one H200 we trained a rank-16 LoRA adapter on the 563 retained scripts, targeting q/k/v/o attention projections on physical layers 6–17. The fit used seed 44, learning rate 0.0003 and two epochs. Only the final assistant turn received loss.

## Final paired evaluation

The headline is the mean number of workflow runs passed out of 300 per seed. We also report the code executor. For each seed, stock and adapter use the same B200 server, tasks and worlds. Both use writer effort NONE and typed effort none. The `prefill_v1` client appends token IDs 200001 and 200004 to the rendered typed question before reading label probabilities. The manifest records the serving image, client hash, sampling settings and full launch-argument reference.

| Sampling seed | Stock workflow | Adapter workflow | Stock code | Adapter code |
|---|---:|---:|---:|---:|
| 12 | 231 | 270 | 225 | 286 |
| 13 | 261 | 272 | 230 | 286 |
| 14 | 232 | 282 | 233 | 279 |
| 15 | 215 | 252 | 211 | 270 |
| 16 | 235 | 272 | 210 | 278 |
| 17 | 254 | 257 | 217 | 279 |
| Mean | 238.00 | 267.50 | 221.00 | 279.67 |

Paired 95% intervals: workflow +20.83 to +38.17, code +46.50 to +71.00 (within-family bootstrap on one block). The six seeds replayed primary block 909. The adapter improved on every seed in both modes. Workflow gained +29.50 runs per 300 and code gained +58.67. The reserve was unused.

## Reproduction

Set `HALO_SCRATCH` to an existing writable directory. The training command takes about 29 minutes for the fit and export, excluding setup and queue time.

```bash
bash recipe/inkling/train.sh
```

For each sampling seed, set `SAMPLING_SEED`. The command pins the published Hub revisions and scores both roles and both modes.

```bash
bash recipe/inkling/evaluate.sh --adapter 'miguelriosberrios/inkling-2-mini-handover@e82341ce456ce4438a2ccf15b12ccfe24d97ac7f' --dataset 'miguelriosberrios/inkling-2-mini-handover-eval@fd9439c84dba8c06186275ce15b1855802bdd52b' --seed "${SAMPLING_SEED:?}" --out "/scratch/final-s${SAMPLING_SEED}" --writer-effort none --typed-client prefill_v1
```

The public base, Halo training recipe, upstream PR #407 adapter export, dedicated Halo 1.3.0 vLLM image and vendored AgentRun build are credited in the manifest. Modal hosted sampling, training and evaluation. Improved using Qwen. The companion Qwen paraphrases were unused in these training requests.

## Limits

- A whole-string cleaner missed bank text embedded in structured inputs. Re-rendering the prompts by family and seed identified 70 of 633 rows with retired Fireworks-served DeepSeek-1017 wording. We removed all 70 without replacements. All 563 remaining prompts reproduce with the Qwen bank. [Field-level proof](../recipe/inkling/data/proof.json)
- Confirmation scores selected the recipe and overstate its expected score. There were 117 registrations and 81 confirmation evaluations. Training seeds varied substantially in performance. The table reports the clean retrain’s separate cold paired evaluation.
- The JS-to-workflow compiler can combine same-named declarations from separate scopes into one code step. The validator then rejects a duplicate declaration. This invalidated 4 of 214 selection stages across stock and adapter. The final permits one whole-pair redraw for structural invalidity before scores are read.
- Four evaluator files differ from the evaluated tree only in attribution strings; hashes and the equivalence check are in SCRUB-INKLING.json. The startup amendment checks both model identities and allows a null adapter parent. The adapter can inherit the verified stock context limit when its own limit is missing. Conflicting metadata stops the run. [Scrub record](SCRUB-INKLING.json) · [Startup amendment](SCRUB-INKLING-STARTUP.json)

[Full writeup](WRITEUP.md)

Public writeup Space: [huggingface.co/spaces/miguelriosberrios/inkling-2-mini-handover-writeup](https://huggingface.co/spaces/miguelriosberrios/inkling-2-mini-handover-writeup). Rules read and accepted by: @miguelrios, 2026-12-13. X post: [https://x.com/MiguelriosEN/status/2132323114805854683](https://x.com/MiguelriosEN/status/2132323114805854683). Final review is `true`.
