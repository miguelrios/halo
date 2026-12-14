# LOG-BRIER on published internal development

**NO-GO.** Each model trained on the original BA4 rows, with equal weight on the Brier and logarithmic losses. Each training seed had to gain at least 12 paired runs, reach one-sided exact p < 0.05 and avoid a family losing eight net items.

| Training seed | Sampling sessions | Runs | Gained | Lost | Net runs | One-sided run p | Better items | Worse items | Net items | One-sided item p | Worst family, net items |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | ss0–ss2 pooled | 3,456 | 54 | 54 | +0 | 0.538299 | 48 | 41 | +7 | 0.262507 | -6 |
| 42 | ss0 | 1,152 | 17 | 17 | +0 | 0.567917 | 14 | 14 | +0 | 0.574723 | -3 |
| 42 | ss1 | 1,152 | 17 | 15 | +2 | 0.430025 | 16 | 11 | +5 | 0.221034 | -3 |
| 42 | ss2 | 1,152 | 20 | 22 | -2 | 0.678016 | 18 | 16 | +2 | 0.432083 | -2 |
| 43 | ss0–ss2 pooled | 3,456 | 53 | 51 | +2 | 0.460974 | 53 | 47 | +6 | 0.30865 | -11 |
| 43 | ss0 | 1,152 | 21 | 18 | +3 | 0.374629 | 21 | 17 | +4 | 0.313551 | -6 |
| 43 | ss1 | 1,152 | 16 | 20 | -4 | 0.797484 | 16 | 19 | -3 | 0.75022 | -2 |
| 43 | ss2 | 1,152 | 16 | 13 | +3 | 0.355536 | 16 | 11 | +5 | 0.221034 | -3 |

The additional +12 net-item condition in the successor notes was missed across the two training seeds.
A development pass would still require the separate confirmation and release checks.

## E59 sensitivity

The same baseline-defined exclusions apply to both models. The run-level check removes eight eval runs. The prompt-level check removes all four eval runs for each of the eleven affected prompt/session combinations, including three with an affected target.

| Training seed | Exclusion | Runs | Gained | Lost | Net runs | One-sided run p | Net items | Worst family, net items |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 8 eval runs | 3,448 | 54 | 54 | +0 | 0.538299 | +7 | -6 |
| 42 | 11 prompt/session combinations | 3,412 | 53 | 54 | -1 | 0.576599 | +6 | -6 |
| 43 | 8 eval runs | 3,448 | 53 | 51 | +2 | 0.460974 | +6 | -11 |
| 43 | 11 prompt/session combinations | 3,412 | 52 | 51 | +1 | 0.5 | +5 | -11 |

## Provenance and cost

Preregistration `e704b9c4dd974d6fbf41484bc9e3a00997aaa54c6bf248262151f203acbb9e09` was written at 2026-12-08T15:41:01Z. Training used `6833df5c7de21c65bffe236da4ae50e190a7740f`. Both reads used `fd05115334add603d4544b4bb63d98fc36da26bd` and the public development harness at `5857b589b31a90fa6cf027a96e05ea902af0d716`. BA4 reference trajectories come from `ce47585c` for ss0 and `f0b095e2` for ss1 and ss2. All 27 serving files per candidate were verified against its training receipt.

| Training seed | Job | H100-s | Tasks at stop |
|---:|---|---:|---:|
| 42 | fit and fold | 2,957.46 | 0 |
| 42 | three dev sessions | 1,432.01 | 0 |
| 43 | fit and fold | 2,846.34 | 0 |
| 43 | three dev sessions | 1,487.78 | 0 |

Total measured allocation was **8,723.59 H100-s (2.4232 H100-h)** against the 13,800 H100-s cap. Modal TaskGetInfo supplied physical allocation times. Both fits completed 72 updates and used distinct LoRA initializations. All four apps stopped with zero tasks.

Seed 42 serving digest `301d7d6e0b306132a4d1485501d4e1399c67f6e7df3766c43c2ab88aed0e7092`.
Seed 43 serving digest `0529ab23938fda934300f1735329f6a822f77e80b604e52886e2d380fb70ed28`.

Aggregate results, paired inputs, pinned source hashes and Modal teardown receipts are archived privately (LOG-BRIER-1208, not shipped).
