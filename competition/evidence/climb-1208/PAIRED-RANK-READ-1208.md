# Paired ranking on BA4 training worlds

**NO-GO on the 247-item primary test.** NO-GO; ΔAUROC -0.000107, LB -0.002748, matched +1, flags -1. The registered bar required an AUROC gain of 0.010, a positive paired-bootstrap lower bound and five additional ambiguous items at exactly four clear flags.

| Test | N | BA4 AUROC | Candidate AUROC | Difference | Paired 95% interval | Ambiguous recovered BA4 → candidate | Native flags BA4 → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| No training-ID overlap | 247 | 0.966221 | 0.966114 | -0.000107 | [-0.002748, +0.002543] | 61 → 62 | 65 → 64 |
| Entire PH test half | 295 | 0.960455 | 0.960431 | -0.000023 | [-0.002292, +0.002382] | 85 → 88 | 95 → 93 |

The fit used 190 ambiguous/clear pairs from the existing BA4 training rows. Every pair matched on family and option count. The schedule had 48 updates, one pass and no checkpoint selection. The original BA4 parent was verified by the full file digest. The sole trained adapter is e10f4bc95713f24e81d069e1f471bef473b447544c5cf398c84aeaf48ca7fe8b. The prior fits and this arm share 48 training IDs with the 295-item panel. All 48 are excluded from the primary test. This previously analyzed probe set serves as a development screen.

PREREG a886ba389f2dd49008335b0e95eda7b7e85d7a972e3cf994b4dbb039837192fe. The app used 498.68 H100-s (0.1385 H100-h) and stopped with zero tasks. Output SHA-256 bc1aec8d2b9ae925e8a775f04a176d3d8ffb0e2f1205292f05072666ced5381e.
