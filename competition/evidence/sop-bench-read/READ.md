# Read of the confirm records

The read ran on 2026-12-05 at 08:45:40Z on the committed records: `cafb6f8` (records) and `9b0ad49` (hold evidence and
logs). `SHA256SUMS` verified the files first.

`sopx.binding` at `a6916c0` was run on this committed copy and gave **BINDING OK** with rc 0. Its output is in
`binding.txt`.

The reader was `f9a7013`'s, which Peer's peer-0815a review passed. At this commit, the reader, rule, RULE.md and
manifest are byte-identical to `f9a7013`.

```sh
cd results/sop2x2-v2/confirm-f9a7013 && PYTHONPATH=$W/bench/sop python -B -m sopx.read \
  --stock sop-stock.jsonl --cw sop-cw.jsonl --mode confirm \
  --rule-sha 5e439374decf9a62b95d2b8bf8ff8d13e59a25137970bfcd48d9c6bf4d2763ec --json read.json
```

The reader exited 0. Its outputs, stored byte for byte, are `read.json`, `read.stdout.txt` and `read.stderr.txt` (empty).
`read.SHA256SUMS` covers them, `binding.txt` and this file.

Verdict: **NO-TRANSFER NO-SYSTEM-GAIN PARETO-INCONCLUSIVE AGENT:NO-MATERIAL-LOSS NO-WF-REGRESSION**. All 264 rows paired
in every comparison, and every row was admitted.
