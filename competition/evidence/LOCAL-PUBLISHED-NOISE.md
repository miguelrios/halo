# Local and published paired results

| Pair (base → candidate) | Check | Base | Candidate | Candidate − base |
|---|---|---:|---:|---:|
| Stock → SOUP-2 | Local code, worlds passed / 1,152 | 792 | 955 | +163 |
| Stock → SOUP-2 | Published code, mean passed / 300 | 209.67 | 277.33 | +67.67 |
| SOUP-2 → Arm E | Local workflow, worlds passed / 1,152 | 1,008 | 1,039 | +31 |
| SOUP-2 → Arm E | Published workflow, mean passed / 300 | 287.67 | 287.33 | −0.33 |
| SOUP-2 → Arm E | Local code, worlds passed / 1,152 | 951 | 985 | +34 |
| SOUP-2 → Arm E | Published code, mean passed / 300 | 278.33 | 268.33 | −10.00 |

Local pairs used 288 prompts × 4 worlds. Better / worse / tied prompts were 80 / 28 / 180 for the stock code control, 38 / 6 / 244 for Arm E workflow and 44 / 13 / 231 for Arm E code. Published differences use the unrounded totals over seeds 0–2. Arm E workflow was (862 − 863)/3 and code was (805 − 835)/3. The local code validation required Arm E ≤ −12 and observed +34 (UNVALIDATED).

| Published score variation, in passes per 300 | Workflow | Code |
|---|---:|---:|
| Ten SOUP-2 runs at seeds 0–2, range of three-seed means | 285.67–288.67 | 274.67–281.33 |
| Same ten runs, SD of three-seed means | 0.958 | 1.819 |
| Same ten runs, pooled SD within a fixed seed | 1.285 | 2.940 |
| Four same-job pairs with different SOUP-2-like weights, pooled within-job SD of one-seed differences | 2.944 | 6.702 |
| Same four pairs, estimated SD of a three-seed mean difference | 1.700 | 3.869 |
| Same four pairs, estimated SD of a six-seed mean difference | 1.202 | 2.736 |

The last two rows divide the one-seed SD by √3 and √6, assuming independent seed differences.
