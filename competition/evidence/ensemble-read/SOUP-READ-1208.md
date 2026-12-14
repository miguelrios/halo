# BA4 soup falsifier · 8 December 2026

**Both arms closed.** The seed ensemble recovered one more ambiguous item at BA4's four clear flags. The registered minimum was five. Its AUROC gain was +0.000693 against a required +0.010, and the paired bootstrap interval crossed zero.

| Our 295-item probe set (143 published in full, 152 as ids and hashes) | AUROC | Difference from BA4 | Paired 95% interval | Ambiguous recovered at four clear flags |
|---|---:|---:|---:|---:|
| BA4 | 0.960455 | — | — | 85 |
| BA4 + HARD-AMBIG, equal probabilities | 0.968909 | +0.008454 | [+0.000946, +0.016709] | 101 (+16) |
| BA4 + seeds 2 and 3, equal probabilities | 0.961148 | +0.000693 | [-0.003603, +0.005141] | 86 (+1) |

HARD-AMBIG trained on the exact state text of 48/295 test items. Its apparent +16 recovery carries zero evidentiary weight. For BA4 and both seed fits, 48/295 test IDs matched the training set, all with the same family, seed and label. None matched the exact state text. The canonical state-text similarity ratios ranged from 0.1450 to 0.7089, median 0.3734, with zero at or above 0.9. The report-only subset with no training-ID overlap contained 89 ambiguous and 158 clear items. BA4 AUROC was 0.966221, the seed ensemble scored 0.966292, and the difference was +0.000071.

The seed-2 retrain falls outside the registered stability envelope. AUROC moved from 0.960455 to 0.951446 (−0.009009, inside ±0.01). Total flags moved from 95 to 98 (+3, outside ±2). Both models flagged 91 ambiguous items. Seed 2 flagged seven clear items and BA4 flagged four.

The 72-step schedules and item/retention lists matched BA4 in both completed retrains. The seed changed LoRA initialization. The trainer orders the same rows deterministically at these seeds. The initial seed-3 allocation was preempted at 45/72. Its automatic replay refused the existing output directory. The replacement used the identical seed, head and recipe in a new directory under ADD1. The partial artifact remained unread.

| Arm | Measured H100-s |
|---|---:|
| ha | 252.75 |
| s2 | 3027.45 |
| s3 | 1625.73 |
| s3b | 2650.97 |

Combined allocation was 7,556.90 H100-s (2.0991 H100-h) against the amended 10,580 H100-s cap. All four apps stopped with zero tasks. The conditional ensemble fold and full reads did not run.

The registration is b68d9ef4e16d305b260c1a023a0f511ad6d7343ac5f9afef8c8f91f7e3b45527, written 12:11:32Z. ADD1 is 773530ba2b179a51b4e1f2231eb8b41968098111cc6cb761048d1e815a013a2b, written 12:45:44Z before reading the seed-2 output. The paired bootstrap used 2,000 resamples with seed 0. The audit is committed on climb/soup-1208 at 69d178ab86123a580abe6e86bf6a4b54ce113305, with the amended retry reader at 5c9302d089f6e519d389e71da69007d0f6b2b1a7. The private evidence archive includes raw member checksums, the aggregate audit, receipts, metering and teardown.
