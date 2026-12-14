# Round-2 Bar 1 Binding Ruling Addendum — `R2-BAR1-BINDING-1209`

- **Frozen UTC:** `2026-12-09T06:21:40Z`
- **Amends (without modifying):** `<notes>/R2-BAR1-PREREG-1209.md` (E78, commit `76eb2f71fe6c37413589a843eea898607ff8758f`, `sha256 = 58d6bdb05d7aaf4633316de4316fb426f93994376c8db48e83237a369073679e` — preserved verbatim).
- **Pre-launch sources restored:** `<notes>/NOISE-1209.md` (commit `1fe1f8a4d131dacafaabf877d57ebd44086cdf43`, `sha256 = df42152c46760f5a1ade638965b6625fcabe9065d12d063963d2d786852a5b12`), `<notes>/R2A-H2-72-KL4-PREREG.md` (`sha256 = 2729a24dfd4a29c11a05b8d4b5251f362480afe8eb73e6a8e7c816fa8e1bde5a`).
- **Updated scorer:** `<notes>/score_r2.py` (`sha256 = 346bfeab78791eeed2acb1decf5f999a9840f502ed14d1cce398f7ce4e0e291d`), outputting **BOTH verdicts per arm — `verdicts.bar1_binding` FIRST, then `verdicts.bar1_as_filed_e78` SECOND**.

## 1. Coordinator Ruling (06:25Z): Binding Bar-1 Verdict
Because E78 (`76eb2f71f`) was committed after the first partial session receipts and loosened two thresholds relative to pre-launch text, a bar cannot loosen after receipts land. The **BINDING Bar-1 verdict** tightens those two items back to the pre-launch rules while keeping every other clause of E78 (`58d6bdb0...`) intact:

1. **Training-seed variance floor $\sigma_{\text{tr}} = 3.70$ is GATING (in addition to empirical / 72-step-floor variance):**
   - Both $z_{\text{proper}} \ge 1.645$ ($p_{\text{proper}} < 0.05$ using $\sigma_{\text{tr}} = \max(\hat{\sigma}_{\text{tr,MoM}}, 1.50)$) **AND** $z_{\text{conserv,tr37}} \ge 1.645$ ($p_{\text{conserv,tr37}} < 0.05$ using $\sigma_{\text{tr}} = \max(\hat{\sigma}_{\text{tr,MoM}}, 3.70)$) MUST pass, both on all `288` prompts and after the E59 exclusion.
2. **Prompt-block bootstrap bound is the 2.5th percentile (`prompt_boot_p025_binding > 0.0`):**
   - Using `5,000` paired prompt-block resamples of the `288` published prompts (fixed RNG seed `20261209`), the 2.5th percentile (`boots[125]`, lower edge of the two-sided 95% bootstrap CI) MUST be strictly $> 0.0$ (replacing E78's 5th percentile `boots[250]` for the binding verdict).
3. **Unchanged clauses:** All other gates from E78 (`\bar{Y} >= +4.0`/sess, all 3 seeds $> 0$, no family veto $W - B < 8$ per 3-sess equiv pooled and per seed, E59 exclusion, pass-driven non-`r4` guards, strict `ss0–ss2` exclusion, BA4 reference `ab529299`, and all 5 `INCOMPLETE` clauses) remain binding as filed.
4. **Dual reporting:** `score_r2.py` reports `verdicts.bar1_binding` FIRST (authoritative) and `verdicts.bar1_as_filed_e78` SECOND (descriptive).

## 2. E59 Exclusion Confirmation (`YES`)
- **Question:** Are E78's four E59 `(prompt_seed, world_seed)` pairs — `(1430001, 1091520069)`, `(1431002, 1091584129)`, `(1432000, 1091648001)`, `(1433000, 1091712003)` in `gen.library.card_renewal__not_due-moved_away-short_card-card` — the exact same runs as `R2-A` prereg's `"gen.library.card_renewal.residency"` exclusion?
- **Answer:** **YES — exact 1-to-1 identity.**
- **How checked (reproducible CPU verification):**
  1. Read `<scratch>/label-audit.json` (`sha256 = 5850db7effd5c0276a571fc95214314c4c13a814373893d2c7655f74e601cae0`): all `11` E59 hits across `ss1 + ss2` decompose into `3` `role == "target"` runs (not scored in Bar 1's unseen runs: `2` in `card_renewal`, `1` in `gen.repairs.collection_plan`) plus `8` `role == "unseen"` runs (`4` in `ss1` + `4` in `ss2`), EVERY ONE of which is `family == "gen.library.card_renewal__not_due-moved_away-short_card-card"`, `qkey == "residency"`, `label == "local"`, `both == "unclear"`.
  2. Exhaustively sampled all `16 × 4 = 64` unseen runs of `gen.library.card_renewal__not_due-moved_away-short_card-card` in `<test bank manifest>` (`sha256 = 5f4b7fbc475464f8c555ff11d86f8938bf312c983a2df5ecc08270f580e9cc05`) via `r4bank_worlds.bank.get(...).sample(unseen_seed)` and verified against BA4 `ss0` trajectories: **exactly `4` of `64`** unseen runs contain the audited `residency` label `"Lease document shows the old riverside address, no end date on it."` (`answer == "local"`), and their exact `(prompt_seed, world_seed)` pairs are `(1430001, 1091520069)`, `(1431002, 1091584129)`, `(1432000, 1091648001)`, and `(1433000, 1091712003)` (`4 × 6 = 24` unseen runs/seed across `ss3..ss8`).
