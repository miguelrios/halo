# Data-quality reports on the clean training data (E82)

A reviewer read the clean recipe's training data and wrote these reports. Their judgments are evaluation only: no
report, label or verdict here trains anything. Each file is the reviewer's text byte for byte; SHA256SUMS lists them.

| file | what it covers |
|---|---|
| BANK-1017-COMPARISON.md | the Qwen3.8-27B text bank against the 1017 bank it replaced: label agreement, unclear items, editorial flags |
| BRIER-QUALITY-AUDIT.md | the Brier training file as it stood before the v2 replay filter (rows 6ce94eff): its 594 decisions (CONCERN) and its replay rows (STOP) |
| SHIPPED-LABEL-QUALITY.md | the 594 shipped labels (worlds/judge_rows/judge-labels.jsonl, b6b0fe2d) against the Brier decisions |
| LABEL-QUALITY-AUDIT.md | the full clean label file (1,191 labels, da9ff6ae): independent disagreement with its labels |
| REPLAY-FLAGS.md | the 22 replay rows dropped first (8 over a word limit, 14 abstention rows that call a tool) |
| REPLAY-FLAGS-V2.md, REPLAY-FLAGS-V2.ids | the full replay read: 57 more rows dropped, 201 of 280 kept; the ids recipe/replay_filter.py reads |
| V2-TRAINING-QUALITY.md | the v2 training files (DOSE3 acef93df, Brier rows 4cceb4a0) against both flag lists |

Two files the reports link to are not published: the reviewer's per-row ledger (REPLAY-REVIEW-V2.jsonl) and its
application receipt (REPLAY-V2-APPLICATION.json). The counts above are in the reports themselves.

## The verdict rule

The reports' STOP / CONCERN / OK verdict comes from the reviewer's scoring script, `final_rows.py` (work repository
commit b915a48d8583746d8cb4e8f32ca4cdc50c3f7ab5, git blob 03a1ff1c396961c286c025f10b0dee275bec63e6, file sha256
9eb20331e2b4c9d7…), lines 343-353; the rule is lines 349-352:

```python
    weighted = sum(
        count * sum(not r["ok"] for r in grouped[k]) / len(grouped[k])
        for k, count in corpus.items()
    ) / len(rows)
    records = [r["prompt"].split("\n\nQuestion: ", 1)[0] for r in rows]
    dup = len(records) - len(set(records))
    verdict = (
        "STOP"
        if len(bad) / n > 0.10 or u_bad / len(unclear) > 0.25 or dup / len(rows) > 0.05
        else "CONCERN" if bad or editorial else "OK"
    )
```

STOP when more than 10% of the sampled decisions disagree with their label, more than 25% of the intended-unclear
ones do, or more than 5% of the records are duplicates; else CONCERN when any disagree or carry an editorial flag;
else OK. The full script is not published: its sample salts and repository path are internal, and a copy with them
changed would not reproduce the sample.
