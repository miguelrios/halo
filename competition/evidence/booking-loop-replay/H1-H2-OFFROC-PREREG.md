# PREREG: H1 (`HANDCRAFT-SFT`) + H2 (`MISSING-FACT-BRIER`) — Off-ROC Headline Breakthroughs

Author: a team member (assignment 1215n-1208)
Scope: CPU falsifiers executed immediately after hashing this PREREG; GPU falsifiers require coordinator GO on this PREREG SHA-256 and will NOT be launched without explicit GO.

## Non-Contamination & Data Provenance Declaration

- Zero eval-split text (`dev`, `heldout_family`, `r4`, `r5`, `BFCL`, `When2Call`, or any seed `>= 1,000,000`) may ever enter training data or generator prompts.
- **H1 (`HANDCRAFT-SFT`) data provenance:** Every added workflow script must come strictly from the **20 legal `train` hand-crafted app families** defined in `worlds/README.md` (`orders`, `bookings`, `support`, `billing` `split == "train"` only; seeds `< 1,000,000`), generated/verified against `halo_worlds`'s deterministic checker and filtered through `r4bank_guard`, `r5bank_guard`, and `judged_text_check` (0 conflicts required).
- **H2 (`MISSING-FACT-BRIER`) data provenance:** Every added ambiguous and clear-negative judge item must be synthesized strictly on **train-side procedure questions** (legal `train` families only, seeds `< 1,000,000`) from abstract structural archetypes (missing attachment, missing prior context, unresolved reference, deferred third-party decision) plus matched clear-negative controls — never derived from or paraphrased from `dev`/`heldout_family`/`r4` texts — and filtered through `r4bank_guard`, `r5bank_guard`, and `judged_text_check` (0 conflicts required).
- **Standing fence compliance:** No path carrying `sealed`, `heldout`, `fresh`, `gold`, `session__`, or `r5_wf` will be opened, listed, grepped, hashed, or named. All committed records are read strictly via `git show <sha>:<non-fence-path>`.

---

## Hypothesis H1 (`HANDCRAFT-SFT`): Fix Hand-Crafted App Script Coverage Blind Spot

### Mechanism
All 300 scored headline worlds per seed in `eval_command` are hand-crafted app workflows (`180` plumbing + `120` judged), yet **0/103** scripts in DOSE3 (`5f5b3873:recipe/qwen3.8-27b/data/dose3/r4dose.json`) and **0/31** scripts in CW (`competition/cw-rows.json`) come from the 20 legal `train` hand-crafted app families. BA4 inherited and amplified two non-judge script failures:
1. Silent JS nested-loop `continue` bug (`for (const f of requiredFeatures) { if (!room.features.includes(f)) continue; }`) in `bookings.request_from_email` (52.5% of BA4 `v3` scripts, 76.2% of E3 `v3` scripts).
2. Tool return-envelope unwrapping failures (`orders.order_status_lookup` runtime crash `orders is not iterable` on Stock/CW/BA4; `support.churn_risk` Attempt-0 compile error `Its fields are: ticket.` on 60/80 BA4 `v3` prompts).

### CPU Falsifier (`H1-CPU`, cost: 0 GPU, ~2 min CPU)
Run an exact counterfactual execution replay on committed BA4 `v3_ss0` (`02c9279a`), BA4 `dev400_ss0` (`02c9279a`), and E3 `v3_ss0` `bookings.request_from_email` scripts through the real `AgentRun` host (`HALO_NODE` Node 24) and deterministic `halo_worlds` checker, using each run's exact recorded judge calls (zero LLM calls!):
- Patch ONLY scripts exhibiting the nested-loop inner-`continue` pattern, replacing the dead inner-loop `continue` with a semantically equivalent outer-loop feature check (`if (!<req>.every(f => <room>.features.includes(f))) continue;` or `let __ok = true; ... if (!__ok) continue;`).
- Re-execute ALL 4 unseen worlds per prompt across all 80 `v3` prompts (320 unseen runs) and 20 `dev400` prompts (80 unseen runs) for BA4, and all 80 `v3` prompts for E3, verifying first that unpatched replay reproduces committed pass/fail outcomes 100% identically (`0` mismatches!).
- Also audit all 20 legal `train` families in `halo_worlds` (`split == "train"`) to confirm legal train coverage of (a) wrapped-envelope `list_*`/`get_*` tool returns and (b) multi-condition array/feature filtering workflows.

### Pre-Registered Bar & Falsifier Rule (`H1-CPU`)
- **GO to GPU Falsifier `H1-GPU` iff ALL hold:**
  1. Unpatched replay reproduces committed pass/fail on **100%** of BA4 `v3` (`320/320`), BA4 `dev400` (`80/80`), and E3 `v3` (`320/320`) `bookings.request_from_email` unseen runs (0 replay mismatches).
  2. Patched replay yields **net `>= +20 / 320`** unseen runs on BA4 `v3` (`0` regressions!), **net `>= +5 / 80`** on BA4 `dev400` (`0` regressions!), and **net `>= +30 / 320`** on E3 `v3` (`0` regressions!) — lifting E3 `v3` `bookings` out of the `-8` veto zone against CW (`282/320`).
  3. At least `15/20` legal `train` families have wrapped-envelope tool returns and at least `2/20` legal `train` families exercise multi-criterion list/feature filtering (confirming legal zero-contamination training coverage).
- **KILL (`NO-GO`) otherwise.**

### Staged GPU Falsifier (`H1-GPU`, awaits coordinator GO; cost: 1.8 H100-h)
- Build `HANDCRAFT-DOSE3` rows: swap ~35–40 redundant composed `gen.*` scripts in DOSE3 (`103` scripts) for verified oracle-passing scripts from all 20 legal `train` hand-crafted app families (seeds `< 1,000,000`, `<= 0.6` script token share, `280` chat replay unchanged, 0 guard conflicts).
- Run Stage 1 SFT (`dose3_sft` config, `~0.5 H100-h`) + BA4 Stage 2 Brier fit (`~0.5 H100-h`) + reads (`r4_ss0`, `v3_ss0`, `dev400_ss0`, `curated_ss0`, `compile`, `gc`: `~0.8 H100-h`).
- **GPU GO bar:** `v3` `bookings` nested-loop bug rate drops from `52.5%` to `<= 15%`; `v3` `support.churn_risk` Attempt-0 unwrap error rate drops from `75%` to `<= 25%`; `curated` `orders.order_status_lookup` = `100%` (`20/20` unseen); `r4_ss0` net vs BA4 `>= -4` (no judge regression); all c2.2 guards PASS.

---

## Hypothesis H2 (`MISSING-FACT-BRIER`): Train Missing-Fact / Terse / Abstention-Synonym Brier Calibration

### Mechanism
All 605 items in BA4's Brier training file (`v1.rows.jsonl` at `5082c1e9`) use literal `'unclear'` and pair-torn DeepSeek-V4.1-Flash texts (`median 26 words`). Hand-written judged workflows exhibit a distinct ambiguity geometry — **missing-fact / missing-attachment / unresolved-external-reference** and **terse unhedged prose (`<= 17 words`)** — where BA4 fails systematically (`52/80` ambiguous runs on `v3` `support.churn_risk`, `37.5%` vs `8.6%` miss rate in `gap-anatomy.json` short tercile).

### CPU Falsifier (`H2-CPU`, cost: 0 GPU, ~1 min CPU)
Quantitatively audit:
1. All `605` judge items in `v1.rows.jsonl` (`5082c1e9`) and all `9,285` rows in `worlds/halo_worlds/banks/*/train_texts_1017.jsonl` for: (a) abstention option names (`unclear` vs `ambiguous`/synonyms), (b) word-length distribution vs hand-written `H` (`gap-anatomy.json`), and (c) share of ambiguous items exhibiting missing-fact / missing-attachment / unresolved-external-reference structure vs pair-torn structure.
2. All `80` ambiguous unseen runs of `support.churn_risk` on BA4 `v3_ss0` (`02c9279a`), `dev400_ss0`, and `curated_ss0`: exact counts of `missing_attachment`, `missing_prior_context`, `missing_external_conversation`, and `deferred_decision` pass/fail rates, plus comparison against CW and E3.
3. All `76` failing runs of BA4 `r4_wf ss0` (from our byte-equal `HEADROOM-2` output `adbb5bd2...`) cross-checked with `gap-anatomy.json` (`b4720b3e`).

### Pre-Registered Bar & Falsifier Rule (`H2-CPU`)
- **GO to GPU Falsifier `H2-GPU` iff ALL hold:**
  1. In BA4's `605` Brier items: `'ambiguous'` abstention option count = `0`, AND missing-fact / external-reference ambiguous items account for `< 5%` of BA4's ambiguous Brier items.
  2. In BA4's `v3` `support.churn_risk` ambiguous misses (`52` runs): `>= 80%` (`>= 42/52`) belong to the missing-fact / external-reference / deferred-decision archetypes (not pair-torn), AND `missing_attachment` pass rate is `<= 10%`.
  3. On `gap-anatomy.json` (`b4720b3e`), hand-written `H` short-tercile (`<= 17 words`) miss rate exceeds bank `B` short-tercile miss rate by `>= 20 pp`.
- **KILL (`NO-GO`) otherwise.**

### Staged GPU Falsifier (`H2-GPU`, awaits coordinator GO; cost: 1.0 H100-h standalone or +0.5 H100-h stacked on H1)
- Synthesize ~200 train-side `MISSING-FACT` + terse (`8–18w`) + abstention-synonym (`ambiguous`, `cannot_tell`, `needs_review`) ambiguous items + ~100 matched terse clear-negative controls (e.g., mentions attachment/colleague *while stating the deciding fact*) + ~40 clear-boundary items (`other` catch-all, third-party entity distractors), strictly on legal `train` questions, verified 0 guard conflicts.
- Run Stage 2 Brier fit (`~0.5 H100-h`) + reads (`~0.5 H100-h`).
- **GPU GO bar:** `v3` `support.churn_risk` ambiguous unseen pass rises by `>= +20/80` (from `28/80` to `>= 48/80`), clear-item `brier_clear <= 0.042` (no clear degradation!), `r4_ss0` net vs BA4 `>= +0`, and all c2.2 guards PASS.
