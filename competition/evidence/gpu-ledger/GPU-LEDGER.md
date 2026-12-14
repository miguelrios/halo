# GPU hours: H100 time from our committed run records

Every number here comes from a run record our launchers committed. Nothing was re-run to make this table. All
training and evaluation ran on Modal, one H100 80GB job at a time on demand. Record paths are the paths in our
working repository. The records behind section 1 are copied beside this file under `records/`, with the same file
names. `records.tsv` lists every record counted, one line per record.

## How the records were counted

- **Seconds.** We take the first field that is present, in this order: `local_wall_s` (bake and merge launchers),
  `wall_s.total` (Brier fits and recipe stages), `meta.wall_s` (eval runs), then `fit.fit_s`.
- **GPU count.** We take `gpu` (`H100!` = 1, `H100:N` = N), then `gpus_allocated`. For the rebuild stages we read the
  device list the stage recorded.
- **Eval runs count as 1 H100.** Their serving arguments set no tensor parallelism.
- **Replays count as CPU.** These are scripts re-run against recorded model answers, with no model server.
- **H100-s.** GPU count times seconds. 3,600 H100-s = 1 H100-hour.

## What the records cannot show, so every total is a lower bound

1. **Unpublished records.** Records for our unpublished test banks are not counted.
2. **Launches with no record.** Failed boots and cancelled apps left nothing to count.
3. **Server start-up.** Eval `meta.wall_s` starts once the server is up. vLLM start-up measured 180-245 s per launch
   on four launches, and we estimate it separately.
4. **Missing GPU count.** Some merges, one fit and most "other" launches did not record a GPU count. Their wall time
   is listed, and it enters a total only as a marked estimate at 1 GPU.
5. **Dollars.** No invoice was read. The dollar figures use about $3.95 per H100-hour, the rate implied by one
   recorded launch (0.60 H100-h for $2.37). They are estimates.

## 1. Reproducing BA4 from stock

| launch | GPUs | seconds | H100-s | record |
|---|---:|---:|---:|---|
| DOSE3 SFT (3 epochs, 383 rows; trainer runtime 369.4 s) | 2 | 621.9 | 1,243.8 | `results/bakeoff/Qwen-Qwen3.8-27B/rung4-gate-dose3/sft_r4__20261205-212620-rung4-gate-dose3-Qwen3.8-27B.json` |
| DOSE3 merge into bf16 | 3 | 507.1 | 1,521.3 | `results/bakeoff/Qwen-Qwen3.8-27B/rung4-gate-dose3/merge__20261205-212620-rung4-gate-dose3-Qwen3.8-27B__merged-sft-s51.json` |
| BA4 Brier fit and fold into DOSE3 (hash 69.5, load 22.1, fit 2,085.6, fold 251.0) | 1 | 2,680.9 | 2,680.9 | `results/bakeoff/Qwen-Qwen3.8-27B/brier-anchor-4-child/brier__20261206-090752-brier-anchor-4-Qwen3.8-27B.json` |
| **total** | | | **5,446.0 (1.51 H100-h, about $6)** | |

**Our rebuild from stock with the packaged recipe** (6-7 Dec 2026, 23:36 to 00:54 UTC). Records are under
`results/bakeoff/Qwen-Qwen3.8-27B/rebuild-1-child/`, named `v2__20261206-233540-rebuild-1-Qwen3.8-27B.<stage>.json`.

| stage | GPUs | seconds | H100-s |
|---|---:|---:|---:|
| s0: hash and recheck the base | not recorded | 97.2 | est. 97 |
| dose3_sft (trainer 461.6 s) | 2 | 535.3 | 1,070.6 |
| merge_dose3_sft (merge 185.4 s, then checks) | not recorded | 838.5 | est. 839 at 1 GPU |
| brier_fit (fit 2,102.4 s) | 1 | 2,182.4 | 2,182.4 |
| merge_brier_fit | not recorded | 504.3 | est. 504 at 1 GPU |
| **total** | | 4,157.7 | **about 4,693 (1.30 H100-h), estimate** |

Two earlier attempts stopped early: 368.6 s, about 556 H100-s, tag 20261206-225933.

## 2. BA4's evaluation reads

Records are under `results/bakeoff/Qwen-Qwen3.8-27B/` unless the path says otherwise.

| read | serving seconds | record |
|---|---:|---|
| probe, 17 prompts | 40.4 | `brier-anchor-4-child/probe-adopt/gate-probe__Qwen-Qwen3.8-27B__seed0.json` |
| compile, 120 first replies | 111.5 | `brier-anchor-4-ks-compile-child/ks-compile.json` |
| dev bank, seed 0 | 128.7 | `brier-anchor-4-read-child/dev-ss0/emit-js_dev400_ss0__Qwen-Qwen3.8-27B__seed0.json` |
| training-side bank, seed 0 | 177.4 | `brier-anchor-4-read-child/cur-ss0/emit-js_ss0__Qwen-Qwen3.8-27B__seed0.json` |
| development eval, seed 0 | 367.3 | `brier-anchor-4-read-child/r4/ss0/r4__Qwen-Qwen3.8-27B__seed0.json` |
| judgment-retention bank, seed 0 | 442.0 | `brier-anchor-4-read-child/v3/ss0/v3__Qwen-Qwen3.8-27B__seed0.json` |
| general check, seeds 1-3 | 347.9 | `brier-anchor-4-read-child/gencheck-s123/general_check__Qwen-Qwen3.8-27B/summary.json` |
| development eval, seeds 1 and 2 | 358.0 + 400.3 | `brier-anchor-4-r4cal-child/r4/ss{1,2}/r4__Qwen-Qwen3.8-27B__seed0.json` |
| general check, seeds 4-6 (IFEval, MMLU) | 259.9 | `results/exploratory/ba4-gc-if-mmlu-s456/ba4/general_check__Qwen-Qwen3.8-27B__s456/summary.json` |
| ship-gate bank, seed 0 | 350.3 | `ship-gate-a8/r5/ss0/r5__Qwen-Qwen3.8-27B__seed0.json` |
| **total** | **2,983.7 s = 0.83 H100-h**, plus start-up (5-6 launches at 180-245 s: 0.25-0.41 H100-h, estimate) | |

Not in this table: the block-8 read (record not published), and the new-text, writer-gap, style, BFCL-twins and
When2Call reads. Those launches recorded only their caps, and a cap is not a measurement.

## 3. The whole project, by kind (lower bounds)

Totals are sums over `records.tsv`.

| kind | records | H100-h, GPU count recorded | wall-h, GPU count not recorded |
|---|---:|---:|---:|
| bakes (SFT, GRPO, smoke tests, judge screens) | 43 | 21.51 | 0.28 |
| Brier and calibration fits | 8 | 4.85 | 0.61 |
| merges | 18 | 3.99 | 1.50 |
| model-serving evals | 397 | 27.51 | 0 |
| other GPU launches (pair builds, soups, DPO, judge distillation, harvests, tau2-bench shards) | 101 | 9.61 | 18.38 |
| recipe stage 0 (hashing) | 2 | 0 | 0.06 |
| replays (CPU, 2.30 CPU-h) | 99 | 0 | 0 |
| **measured total** | | **67.5 H100-h (about $266)** | |
| **with estimates** (start-up for 146 eval launches, 7.3-9.9 H100-h; unknown-count wall at 1 GPU, 20.8 h) | | **about 95-98 H100-h (about $377-387)** | |

A few eval and replay records repeat another record's session under a second path. They are counted twice above,
which adds at most 0.06 H100-h.

## 4. Launches on 8 Dec 2026

| launch | H100-h | basis |
|---|---:|---|
| transfer check T1 | 0.23 | reserved GPU time over two attempts (a third stopped before any GPU work) |
| soup 1A probe | 0.0702 | measured: 252.75 H100-s of container time, one probe pass of an existing adapter, no training |
| soup 1B | PENDING | |
| BA4 against a step-by-step agent | PENDING | cap 6,900 H100-s |
| **8 Dec so far** | **0.30** | |

GPU-PENDING: the final scoring chain (stock and BA4, two item sets, two executors).
