# Decision-surface coverage of clean training rows

**594/594 Brier decisions use an enum with an explicit unclear class.** The 2415 letter rotations present those same decisions. The clean DOSE3 file contains 131 harvested programs; their JavaScript was parsed without execution. All counts below count a row once per pattern.

Brier source `93a66839af6f27703f52ba5f03bc8f9800386539:results/clean-step3/brier/v1.rows.jsonl`, SHA-256 `6ce94effda80c4f5bde6498a3015bfb6f37d33864e17f22f1459abee0c7063ed`. Decision-line SHA-256 `3d337ce9e84d75f25e8a6c1320d386794d5f6d65224a2077d01376bf5cd50569`. DOSE3 source `93a66839af6f27703f52ba5f03bc8f9800386539:recipe/qwen3.8-27b/data/dose3/messages.jsonl`, SHA-256 `b0a3eabf8a8d2022c10f63bb60bbbd0f6c585442804c32f36c7d37159f135c8f`. These totals exclude retention/replay and all evaluation sets.

## Brier question types

| Pattern | Count |
|---|---:|
| enum choice with an explicit unclear option | 594 |
| boolean yes-probability | 0 |
| integer score levels | 0 |
| pick with allowNone | 0 |
| sift with keep | 0 |
| route with unsure | 0 |

The native Brier reader sees four or five named alternatives with a one-hot choice target. The textual unclear class is a supervised alternative. It does not teach a calibrated yes-probability or a numeric confidence gate.

## Harvested script patterns

| Pattern | Count |
|---|---:|
| judge used inside an item iterator or loop | 0 |
| fixed choice criteria in the question | 131 |
| parallel tool grouping with Promise.all | 57 |
| models.classify | 131 |
| call to domain tool | 131 |
| explicit needs_review branch and domain handover | 131 |
| confidence/probability comparison | 131 |
| confidence/probability output read | 131 |
| explicit loop or collection iterator | 23 |
| map | 5 |
| filter | 22 |
| reduce | 17 |
| explicit loop statement | 1 |
| multiple model call sites (verification candidates) | 0 |
| second model verifier/reject-retry primitive | 0 |
| selection by find or sort on a collection | 0 |
| explicit semantic pick or sift | 0 |
| dynamic options or choices field | 0 |

Of 131 scripts, 131 use the literal test `confidence < 0.5`. In this producer the gate maps low confidence to the explicit unclear branch. A collection filter or map typically handles amounts, flags and identifiers mechanically. It does not by itself demonstrate a semantic candidate decision. A handover action on an explicit unclear label is distinct from comparing a numeric probability with a threshold. Static call sites describe the program; some run on different branches.

The scripts call 69 distinct domain tool methods. The only repeated call to a read method in one target is loan_record, twice before any write. It supplies no post-write verification. All other repeated tool methods are actions on alternative branches or distinct requested writes. The producer’s oracle/served re-verification is external evidence; it is not a verifier node taught by the target.

## How the Jev nodes map to the scripts

| Jev contract | Equivalent behavior in the harvested targets |
|---|---|
| judge over one input | 131/131 make a single choice call with literal option criteria and consume its choice and confidence. |
| route by a previously chosen value; low-confidence fallback | 131/131 threshold confidence at 0.5, map low confidence to unclear, and use ordinary JavaScript branches. None asks a second router to choose a new branch. |
| ask, boolean judge, integer Score | No target asks for a boolean probability or described ordinal levels. A numeric amount computed in code is a different operation. |
| pick with allowNone; sift with keep | No target submits a dynamic candidate list for model judgment. Collection operations act on ordinary state fields. |
| map with an independent judge per candidate | No judge runs inside a loop or collection callback. |
| verify on a proposed answer | No second judge, validation question, or model-driven corrective retry. |

## Data gaps for the next round

Add separate training examples with per-candidate evidence and a valid none answer, boolean confidence targets, ordinal scores with explicit level criteria, and decisions that learn when to re-check or select a different branch. The scripts already teach a fixed 0.5 fallback; vary the downstream cost and compare thresholds as their own training arm. A program can pass all of its sampled worlds without covering these other question types. This map is for planning.

Definitions follow [AgentRun workflow language](packages/dsl/skills/author/references/language.md) and [Jev decisions](packages/dsl/skills/author/references/jev-decisions.md).
