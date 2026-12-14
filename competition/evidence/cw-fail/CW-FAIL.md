# Why CW fails on r4_wf, and which failures the next rung can reach

CW (the rung-4 child) passes 2,985 of the 3,456 runs of r4_wf, our internal development eval: 288 prompts x 4 worlds x 3 sessions. This note
classifies all 471 failed runs by mechanism and ranks the mechanisms by how many runs a fix could recover. CPU only.
The inputs are the committed trajectories HEADLINE-JOIN.md joined (f6ad609) and the rung-4 bank (98f7324).
No gold_probe, spec.json or session file was opened. Every number is printed by:

```sh
python3 -B results/sop2x2-v2/analysis/cw_fail.py --repo <work checkout>
```

## Method: mechanisms from what each run records

A run is one world of one prompt in one session. Each failed CW run gets exactly one mechanism. It is decided
from three things the run records about itself:
1. `effects.ambiguous`: whether the world's message is one the task says to treat as unclear;
2. the run's one `models.classify` choice question: its options, the judge's choice and its confidence (every CW
   run has exactly one, and every one offers `unclear`);
3. the names of the failing tests, and the run's `output`.

A failing `output.<f>` whose value is the judge's choice is "the judged field". The tests' `detail` strings spell
out the expected values, so they are not read. Anything these fields can't explain would be "wrong answer, reason
unknown". No run needed it.

| mechanism | rule |
|---|---|
| **ambiguity_miss** | ambiguous world; the judge chose a definite label over `unclear` |
| over_unclear | clear world; the judge chose `unclear` |
| judged_field_wrong | clear world; definite label; the judged field is among the failing tests |
| unclear_path_output | ambiguous world; the judge chose `unclear`; the run still failed |
| wrong_answer_reason_unknown | anything else |

## Result

CW failed 471: **(A) 49** where stock passed the same run, and **(B) 422** where both failed.

| mechanism | runs | A / B | ss0 (keep) | ss1+ss2 (clean) | prompts | eval-only procedures (of 18) | bank procedures (of 17) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ambiguity_miss** | **412** | 39 / 373 | 138 | 274 | 154 | 18 | 0 |
| judged_field_wrong | 29 | 5 / 24 | 8 | 21 | 14 | 4 | 0 |
| over_unclear | 27 | 5 / 22 | 11 | 16 | 14 | 6 | 0 |
| unclear_path_output | 3 | 0 / 3 | 1 | 2 | 2 | 1 | 0 |
| wrong_answer_reason_unknown | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 0 |
| total | 471 | 49 / 422 | 158 | 313 | | | |

- **Procedures.** Procedure ids come from the records' family ids, the part before `__`. r4_wf's 18 procedures are
  R4BANK's eval-only set, and the bank's 17 procedures are disjoint from them (overlap: none). So "bank procedures
  touched" is 0 for every mechanism by construction. Rung 4 trained on none of these procedures.
- **The failures are almost all one thing.** 412 of 471 (87%) are ambiguous worlds where the judge picked a
  definite label. They span all 18 procedures and 154 of 288 prompts.
  - CW fails 415 of its 606 ambiguous worlds (68%), the same rate in every session: 139, 139, 137.
  - Stock fails 385 of 567 (68%).
  - On clear worlds, CW fails 56 of 2,850 (2%).
- **Rung 4 didn't move this.**
  - The judge is each arm's own served weights. On the 87 judge requests that were byte-identical in both arms,
    the largest per-label probability difference has median 0.011 and max 0.072.
  - The bank's 31 script rows all carry the `unclear` label in their gold, but none reads the answer's confidence.
  - No CW script (0 of 864 prompt-sessions) and no stock script (0 of 802) reads `confidence` or `probabilities`.
- **The signal is there.** On ambiguity misses, the judge's choice confidence has median 0.503. On clear-world runs
  that passed with a definite label, the median is 0.989. When the judge does choose `unclear` on an ambiguous world,
  the script's unclear path passes 191 of 194.
- **ss1+ss2, the clean view.** 313 failures, with the same mix: ambiguity_miss 274, judged_field_wrong 21,
  over_unclear 16, unclear_path_output 2.

## Ranked by recoverable runs

**Recoverable estimate: 137 runs (90 on ss1+ss2).** A confidence gate turns a choice below t into `unclear`.
- t = 0.45 was picked on ss0, the keep session, by largest net (ss0: recovers 64, breaks 17).
- Applied unchanged to ss1+ss2, it recovers 120 ambiguity misses and breaks 30 clear-world passes: **net 90**.
- Over all three sessions it recovers 184, breaks 47, net 137. That pooled figure includes ss0, where t was chosen.
- It assumes a recovered run then passes, as 191 of 194 unclear-path runs do.
- The ceiling, if the judge called every ambiguous world right, is the full 412.

1. **ambiguity_miss: 412 runs; about 137 recoverable by a gate, up to 412 by calibration.**
   - **Fix: training.** Two row types work:
     - *gate rows*: script rows whose gold reads `answers.<id>.confidence` and routes a low-confidence choice to the
       task's unclear path;
     - *judge rows*: classify requests on ambiguous messages answered `unclear`. These are the only way past the
       gate's ceiling.
   - **Bank coverage: zero.** The bank has 31 of 31 rows with an `unclear` label but 0 reading confidence, and no
     judge rows.
   - Gate rows can't come from bmin-self, because the parent never writes a gate (0 of 1,666 scripts). They need a
     new source, which is a sources-registry decision.
   - The **harness alternative** is one compile-prompt sentence stating the convention (a `prompt_version` bump that
     changes both arms' eval surface).
2. **judged_field_wrong: 29 runs; ceiling 29; a gate recovers none.** The judge picked the wrong definite label on a
   clear message. The fix is training, with judge rows on clear messages in these procedures' style. The bank has no
   judge rows. A gate can't help: turning the choice into `unclear` still fails.
3. **over_unclear: 27 runs; ceiling 27; the gate works against it.** The judge called a clear message unclear. Only
   judge calibration fixes this; a gate adds to it (that is the "breaks" column above). The fix is training (the
   same judge rows, both directions). The bank has no rows.

unclear_path_output (3 runs) is a script bug: on its unclear path, pickup_reply reports `loans_out` 0 instead of the
value it read. It is too small to target.

## Caveats

- **The gate estimate assumes three things:**
  - each run's recorded confidence is what a gated script would see;
  - a recovered run then passes (191/194);
  - a broken run then fails.

  t is chosen in-sample on ss0, so the 137 pooled figure is optimistic. The 90 on ss1+ss2 is the cleaner number.
- **ss1+ss2 are the same prompts as ss0**, with new sampling. They reduce selection exposure but don't remove it
  (HEADLINE-JOIN.md).
- **The ambiguous flag is the run's own `effects.ambiguous`.** It says which worlds the task wants treated as unclear,
  so it is a property of the world. Using it to classify, not to score, needs no gold.
- **(A) is small and noisy.** Its 49 runs are 39 ambiguity misses, 5 over_unclear and 5 judged_field_wrong. On those
  runs stock's judge happened to land on the expected side. It is the same mechanism mix as (B), not a different
  failure.
