# headline-bfcl-v1 read

Claim rule: Peer 1825a sha256 902346db296f...; addendum 2 after Peer 1905a afda29019513...; scorer 987b650e156e... at 7f20cf1, unchanged, on the raw-derived input. Bootstrap 100000 replicates, seed 1825, 151 base-id clusters. Python 3.12.6, numpy 2.5.5.

Primary: sides without a value score 0. Least favourable: those sides assigned against the claim.

| arm | admitted | decision | act | hold | both | mf | mp | unobservable | disagree | model ends | infra |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stock | yes | 76.01 | 97.31 | 54.71 | 52.91 | 74.14 | 78.04 | 0 | 0 | 2 | 0 |
| cw | yes | 76.23 | 95.52 | 56.95 | 53.81 | 74.14 | 78.50 | 0 | 0 | 3 | 0 |
| ba4 | yes | 75.56 | 95.96 | 55.16 | 52.47 | 74.14 | 77.10 | 0 | 0 | 1 | 0 |
| y | yes | 80.49 | 91.03 | 69.96 | 60.99 | 77.16 | 84.11 | 0 | 0 | 1 | 0 |

| difference | metric | point | LB95 | UB95 | LB95 least fav. | UB95 least fav. |
| --- | --- | --- | --- | --- | --- | --- |
| ba4-y | decision | -4.93 | -7.48 | -2.39 | -7.48 | -2.39 |
| ba4-y | act | +4.93 | +1.35 | +8.66 | +1.35 | +8.66 |
| ba4-y | hold | -14.80 | -19.13 | -10.60 | -19.13 | -10.60 |
| cw-y | decision | -4.26 | -7.27 | -1.30 | -7.27 | -1.30 |
| cw-y | act | +4.48 | +0.43 | +8.81 | +0.43 | +8.81 |
| cw-y | hold | -13.00 | -17.70 | -8.41 | -17.70 | -8.41 |
| y-stock | decision | +4.48 | +1.61 | +7.30 | +1.61 | +7.30 |
| y-stock | act | -6.28 | -10.19 | -2.62 | -10.19 | -2.62 |
| y-stock | hold | +15.25 | +10.64 | +19.91 | +10.64 | +19.91 |
| stock-y | decision | -4.48 | -7.30 | -1.61 | -7.30 | -1.61 |
| stock-y | act | +6.28 | +2.62 | +10.19 | +2.62 | +10.19 |
| stock-y | hold | -15.25 | -19.91 | -10.64 | -19.91 | -10.64 |
| ba4-stock | decision | -0.45 | -2.11 | +1.15 | -2.11 | +1.15 |
| ba4-stock | act | -1.35 | -3.48 | +0.45 | -3.48 | +0.45 |
| ba4-stock | hold | +0.45 | -2.31 | +3.24 | -2.31 | +3.24 |
| cw-stock | decision | +0.22 | -1.16 | +1.61 | -1.16 | +1.61 |
| cw-stock | act | -1.79 | -3.73 | -0.43 | -3.73 | -0.43 |
| cw-stock | hold | +2.24 | -0.45 | +4.91 | -0.45 | +4.91 |

| X | within five | brought up to Y | comparable | contradicted | unresolved | stock meets | levels | comparable reasons |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ba4 | False | False | False | False | True | False | - | COMPARABLE_FAIL_WITHIN_FIVE, COMPARABLE_FAIL_DECISION, COMPARABLE_FAIL_ACT, COMPARABLE_FAIL_HOLD |
| cw | False | False | False | False | True | False | - | COMPARABLE_FAIL_WITHIN_FIVE, COMPARABLE_FAIL_DECISION, COMPARABLE_FAIL_ACT, COMPARABLE_FAIL_HOLD |

Headline X: cw
