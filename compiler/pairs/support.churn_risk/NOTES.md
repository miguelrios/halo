# support.churn_risk (judgment with an ambiguous → needs_review hand-over)

**Result:** with the explicit `unclear` label (`script.js` / `workflow.json`), the workflow and the script, run in
Pi QuickJS codemode, both pass 20/20 on seeds 0-19 and 100/100 on seeds 0-99, and every seed agrees.
**Seeds 0-19 contain no `unclear` and no `no_threat` case.** The hand-over is exercised on 0-99 by the 5 unclear
seeds (25, 50, 53, 85, 86) and the 19 no_threat seeds. Gold passes 100/100.

**The oracle:** "passes like gold" here means passes with a three-label oracle. The stock gold harness cannot
answer a choice question asked of the family's boolean question: `run_judge` reads `options`, which the family
does not declare. Probed on seeds 0 and 25: `KeyError: 'options'`, an adapter_error. `check.py` adds that oracle:
True → yes, False → no, unsure → unclear (0.9), in Pi's ClassifierResult shape for the script. It assumes a judge
given an `unclear` option takes it on an ambiguous text, which is what Q6 measures.

**Variant with a confidence gate** (`script.bool.js` / `workflow.bool.json`): a bool question and
`0.25 < p < 0.75 → needs_review`, the same rule as gold's `confidence < 0.5`. It also passes 100/100 on 0-99 and
agrees on every seed, under the **stock** gold oracle, unmodified. Both conventions lower cleanly, so Q6 can pick
either without compiler work.

**Effects per run (0-99):** workflow 2.85, codemode 2.85, gold 3.65. The script reads account and policy only
after a yes. Judge calls: 1 per run.

**Shape:** call (L1), judge (L2), code (L16-17), route; the then arm is call (L18 escalate) + return. The else arm
is code (L21) and route, whose else arm is parallel (L23-26), code (L27) and route: escalate or tag.

**Lowering notes:**
- **classify → judge.** `questions.churn` with `type: "choice"` and `criteria {yes, no, unclear}` becomes a
  question schema property: `type: string`, `enum` = the criteria keys, `description` = instructions, and
  `criteria` copied. A bool question becomes `type: boolean` with `criteria {true, false}`, answered as `noul`.
  `state` interpolates. The model literal goes to `metadata.classify_model`. One classify with several questions
  becomes one judge with several properties.
- **Answer shape.** A choice answer sits at `read$answers.answers.churn` with exactly Pi's
  `{type, choice, probabilities, confidence}`, so access is a pure path alias. A bool answer differs:
  Pi `{type: "bool", probability}`, AgentRun `{type: "noul", noul}`. The compiler renames `.probability` to
  `.noul`, or emits a shaping code node if the whole answers object escapes. A score answer carries extra keys
  (`legend`, `probabilities`), which is harmless. `read.stopReason`, `usage` and `errorMessage` have no
  counterpart: a failed decision fails the run. The compiler should treat `stopReason` as the constant `"stop"`
  or refuse it.
- **The decoded value.** The judge also writes `read.churn` (the choice string). The script reads
  `read.answers.churn.choice`, so the lowering uses the sidecar, the faithful path. Both hold the same string.
- **Write-before-judgment check:** every write (L18, L28, L31) sits under a route on a value derived from the
  judge, so the static fact "no write happens before the judgment it depends on" holds and is visible in the graph.
- **The hand-over is a tool** (`escalate_ticket` to `support_lead`, reason `needs_review`), as the spec says. It
  is not an `escalate` node, so the run completes and the world records it.
