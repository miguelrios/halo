# tau2-transfer-v2 read, gated

**Verdict of record (gated): NO-DIFFERENCE, non-regression INCONCLUSIVE, not fragile.** The gate passed: no
failures, no notes, nothing demoted. The gated line is the same as the reader's.

- **Inputs:** the raw stock and cw outputs, committed byte-exact and unread at df5ed99 (branch coordinator/tau2-raw-ecd5ff3).
  - That commit holds 862 files, all under results/bench/tau2/{stock,cw}/.
  - Both arms are COMPLETE with rc 0. They were launched at ecd5ff3.
- **Code and rule:** a clean detached checkout at 42c11f9.
  - bench/tau2/read_tau2.py is unchanged since the rule pin.
  - The rule is bench/tau2/rule-v2.json, sha256 9d223436…
  - bench/gate/gate.py is BT-GATE 42c11f9.
- **Order run, 2026-12-05 from 05:17:26Z:**
  1. `python3 -B bench/gate/gate.py tau2 --stock results/bench/tau2/stock --cw results/bench/tau2/cw --out results/bench/tau2/read`
     printed gate.json and gate.md, rc 0.
  2. `python3 -B bench/tau2/read_tau2.py --stock results/bench/tau2/stock --cw results/bench/tau2/cw --out results/bench/tau2/read --rule bench/tau2/rule-v2.json`
     printed read.json and read.md, rc 0.
  3. The gate's demotion over the reader's output: none.
- **Result:**
  - Sign test p = 1 (better/worse/ties 22/23/55).
  - Paired mean difference in pass^1 (CW - stock): -0.8 pp, 95% bootstrap CI [-5.5 pp, +4.0 pp].
  - The CI lower bound is below the -5.0 pp margin, so non-regression is INCONCLUSIVE, not shown.
  - Kept 100 of 100, dropped 0.
  - Per domain (CW - stock): airline -3.8 pp, retail -1.9 pp, telecom +1.9 pp.
- **Gate checks T1-T9 all passed:**
  - Status COMPLETE rc 0 and not resumed in either arm.
  - Every shard's entry.json is present and equal to the pinned protocol.
  - The listed tasks equal the test split's 20/40/40 in both arms.
  - No simulation of a task outside the split.
  - No simulation with a missing reward_info or an unknown termination.
- **Graded termination:** one CW telecom trial ended `too_many_errors`. tau2 grades that termination: the agent
  exceeded its error budget. It is not one of the rule's infra terminations (infrastructure_error, user_error,
  unexpected_error), so it counts as a failed trial, as the rule says.
- The gate design is in <notes>/bt-bench.md under BT-GATE. Its mutant table follows.

## Mutants (BT-GATE 42c11f9)

Run serially with python -B in a detached worktree and judged by the pytest exit code (non-zero means
KILLED). Each mutant makes one edit to bench/gate/gate.py. M1-M14 ran at 53198db. M6 and M15 ran again at 42c11f9,
the BT-GATE commit, after the T2 test was changed to assert the failure's reason ("<arm> <domain>: the listed
tasks are not the test split's ... (extra ... xN, missing xM)") for each arm and domain, not only the path.

| # | check | edit | verdict |
| --- | --- | --- | --- |
| M1 | demote | `if outcome == NC or NC in kinds:` -> `if outcome == NC:` | KILLED |
| M2 | T5 | `if status == "COMPLETE" and rc == 0:` -> `if True:` | KILLED |
| M3 | T9 | `if run.get("previous_launches"):` -> `if False:` | KILLED |
| M4 | T3 | the missing-entry.json failure -> a note | KILLED |
| M5 | T4 | the entry-pin mismatch set -> `{}` | KILLED |
| M6 | T2 | `if listed and sorted(set(listed)) != sorted(test_ids[dom]):` -> `if False:` | SURVIVED at 53198db; KILLED at 42c11f9 (rc 1) |
| M7 | T7 | `if a and b and sorted(a) != sorted(b):` -> `if False:` | EQUIVALENT |
| M8 | T8 | the `reward_info is None` test removed | KILLED |
| M9 | T8 | `if got_nr != r["non_regression"]:` -> `if False:` | KILLED |
| M10 | T1 | the non-regression label dropped from the headline | KILLED |
| M11 | P1 | `if missing:` -> `if False:` | KILLED |
| M12 | P2/P3 | `if lab != x["label"]:` -> `if False:` | KILLED |
| M13 | P4 | `if cores["stock"] != cores["cw"]:` -> `if False:` | KILLED |
| M14 | P8 | `if r["drops_within_margin"]:` -> `if False:` | KILLED |
| M15 | T7 | `if foreign:` -> `if False:` (added, not a replacement for M7) | KILLED at 42c11f9 (rc 1) |

Why M7 is equivalent: M7 disables only the cross-arm comparison `a and b and sorted(a) != sorted(b)`, where a and b
are the task ids each arm lists for one domain. For that comparison to fire, both lists must be non-empty and must
differ as multisets. Each arm's list then falls into one of two cases:
- Its distinct ids differ from the split's test ids. Then the T2 check `listed and sorted(set(listed)) != sorted(test_ids[dom])`
  already files NOT-COMPARABLE for that arm.
- Its distinct ids equal the split's but it lists an id twice. Then T2's duplicate check
  `len(listed) != len(set(listed))` already files NOT-COMPARABLE.

If neither T2 check fires for either arm, both lists equal the split's test ids with no duplicates, so they are
equal and M7's comparison can't fire. Every input that reaches M7's check is therefore already NOT-COMPARABLE through
T2, in the same domain, and demote() maps any number of NOT-COMPARABLE failures to the same outcome. The only
observable difference is one extra row in the failure list. The check stays in gate.py as a second guard. k in the
freeze line counts the non-equivalent mutants only: M1-M6, M8-M14 and M15, 14/14 killed.
