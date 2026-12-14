# A stronger teacher as BA4's judge: negative result

A team member, 2026-12-08. CPU replay plus $1.16 of teacher calls. Verdict: **CLOSE**, which closes the axis of
judge distillation from DeepSeek-V4.1-Flash-1017 on r4.

## Question and pre-registration

Advisor item 9 asked whether a stronger judge, with BA4's scripts unchanged, beats BA4's own judge answers on r4.
If it does, distilling the teacher's judgments into the student has a real ceiling. If it doesn't, the axis is
closed.

- Pre-registration: `TEACHER-PREREG.md` (this directory, scrubbed copy), sha256
  `b9a9bfe94fcfd2ab660a73db49d29982f1ee602f5be563bc8db5c0d644dee185`, written 2026-12-08T11:59:44Z. That was before
  any teacher request.
- Rule: **GO** for distillation iff net >= +20 items of 576 (ss1 + ss2) over BA4, otherwise **CLOSE**. INCOMPLETE if
  any validity condition fails.

## Method

- **Records:** BA4's published r4_wf records, sessions ss1 and ss2. That is 288 prompts each, 1,440 judge questions
  per session, all single-choice.
- **Harness:** the Dec 5 gate replay (`gate_replay.py`), unchanged. The OFF arm serves BA4's recorded answers. The
  ON arm runs the same scripts, but every judge question goes to the teacher. The teacher's prompt is the bridge
  judge's own prompt, byte-identical to what BA4 saw.
- **Teacher:** DeepSeek-V4.1-Flash-1017 through a local model proxy, no-think, the same client path as the
  JUDGE-DISTILL teacher draw.
- **Probabilities:** the broker returns no logprobs for 1017, so each question got 8 draws at T = 1.0. The label
  shares stand in for first-token mass, and the bridge computes the choice and confidence from them as usual.
- **Validity:** all conditions held.
  - OFF reproduced 288/288 in both sessions.
  - ON had 0 unresolved runs and 0 host failures out of 2,880.
  - 3 invalid draws out of 22,056, and 0 text fallbacks.
  - No stop fired, and every reply's model string matched exactly.

## Result

| | ss1 | ss2 | total |
|---|---|---|---|
| Items better / worse (teacher vs BA4) | 13 / 91 | 19 / 86 | 32 / 177 |
| **Net** | −78 | −67 | **−145** (GO needed +20) |
| Writes subset net | −85 | −73 | −158 |
| Worst family net (veto t = 8) | −10, fails | −10, fails | |
| Ambiguous-world runs broken / recovered | 86 / 3 | 78 / 2 | 164 / 5 |
| Clear-world runs recovered / broken | 15 / 11 | 21 / 12 | 36 / 23 |

## Three readings

1. **The loss is on ambiguous worlds.** The teacher gave the same answer in all 8 draws on 2,455 of 2,757 distinct
   questions (89%). Its confidence therefore almost never fell below the scripts' 0.5 "unclear" gate, and it rarely
   chose "unclear" on its own. BA4's Brier-calibrated answers are what earn those passes, and the teacher gives them
   away (164 broken, 5 recovered).
2. **Clear worlds bound the whole axis.** On clear worlds calibration doesn't change the argmax, so these runs
   measure the teacher's resolution alone. It nets +13 runs of 2,880, about 6 per 1,152 development-eval worlds. A perfectly
   calibrated 1017 would still not reach +20 items. Distillation from this teacher has no ceiling on r4, and this
   closes the axis, not just this arm.
3. **BA4's residual is a resolution problem that a stronger external judge doesn't solve.** This agrees with the
   zero-training replays from the same day. The confidence-gate thresholds peaked at +11 per 576 (T 0.65), and the
   abstain thresholds at +10 (tau 0.15). Neither cleared the +12 bar.

## Cost

$1.159 on 22,056 requests, all priced from the broker's cost header, plus a $0.00002 canary. The cap was $10. The
pre-registered projection was $2.35. Wall time was about 23 minutes on CPU, with at most 16 requests in flight to
the proxy.

## Data hygiene

- Teacher replies were eval-time only. The draws log (`teacher/teacher-draws.NOT-FOR-TRAINING.jsonl`) is never a
  rows source.
- Only published sets were read. The fence hit log stayed at 273 before and after.
- Nothing was committed, and no GPU or Modal job ran.

## Artifacts

All in scratch, not shipped:

- `teacher/teacher-replay.json` (sha 2be19c12…)
- `teacher/teacher-spend.json` (sha 9d4fc409…)
- `teacher/run.log` (sha 49dc6ef8…)
- `teacher/projection.txt`
- `ba4_teacher_replay.py` (sha 62cac2c4…)
- `gate_replay.py` (f48dd29 copy, unchanged)
