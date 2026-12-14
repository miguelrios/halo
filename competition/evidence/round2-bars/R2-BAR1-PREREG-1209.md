# Round-2 Bar 1 Pre-Registration — Pooled Random-Effects Development Gate (2026-12-09)

## 1. Pre-Read Freeze Attestation & Scope
- **Frozen UTC:** `2026-12-09T06:15:36Z` (**BEFORE any Round-2 panel read completed**: `0 / 25` `screen.json` files present under `<panel reads>/R2-PANEL-1209/` at freeze time).
- **Authoritative Bar-1 Specification:** Single committed reference for Peer's pooled random-effects development gate across all 8 Peer Round-2 arms (`R2-H9`, `R2-B`, `R2-C`, `R2-A`, `R2-D`, `R2-E`, `R2-F`, `R2-G`), derived from `<notes>/NOISE-1209.md` (`commit = 1fe1f8a4d131dacafaabf877d57ebd44086cdf43`, `sha256 = df42152c46760f5a1ade638965b6625fcabe9065d12d063963d2d786852a5b12`) and implemented in `<notes>/score_r2.py` (`sha256 = 1e462aba476818e66ef22affa59eb1dc5f6ce6d10d04913881d27b7ae9033242`).
- **Companion Bar & Non-Gating Calibration:**
  - **Bar 2 (Peer crossed-variance test, seeds `42, 43`, all `1,332` prompts, `ss3..ss8`):** Frozen separately in `climb/r2-panel-1209:recipe/round2/PREREG.md` (`commit = c474b0decf320287b7ea9ad908d3426690101e57`, `sha256 = d0b38b7c4ffc0468876acab9b8413e588cdbf0180c3e4f01884d29236b95785b`).
  - **Official `ss0, ss1, ss2` (`calibration/`):** Collected in the same server boot for downstream successor calibration only. **`ss0`, `ss1`, and `ss2` are STRICTLY EXCLUDED from Bar 1** (they informed Round-2 arm designs), are NEVER a gate, and are NEVER combined with `ss3..ss8`.
- **Claim Scope:** Bar 1 is a per-arm development screen (no across-arm multiplicity adjustment). **A Bar-1 PASS is never an `X` claim**; successor qualification requires separate non-`r4` guards and the authorized successor lane.

## 2. Shared Panel, Reader & BA4 Reference Pins (All Script-Computed)
- **Shared reader harness:** Peer's `climb/r2-panel-1209` at commit `c474b0decf320287b7ea9ad908d3426690101e57` running historical **reader `5857b589` with `calib_v3` argv on `r4_wf`**, vLLM `0.32.0`, and BA4 serving settings, one H100 server per model, reading sessions `ss3..ss8` sequentially.
- **Panel manifests:**
  - **Full `1,332`-prompt panel (used for `ba4` and candidate seeds `42`, `43`):** `climb/r2-panel-1209:recipe/round2/manifest.json`, `sha256 = 1326d9d467311bba431245aa1b480f8ee84bc81aa7ec8eeb49300a47f3606aec` (`1,332` prompts = `288` published prefix in exact manifest order + `1,044` natural dev additions, `4` fixed unseen worlds/prompt).
  - **Published `288`-prompt subset (evaluated by Bar 1 across all 3 seeds; directly run for candidate seed `44`):** `<test bank manifest>`, `sha256 = 5f4b7fbc475464f8c555ff11d86f8938bf312c983a2df5ecc08270f580e9cc05` (`288` prompts × `4` unseen worlds = `1,152` paired unseen runs/session, `6,912` runs/seed, `20,736` runs/arm across `N = 3 × M = 6`).
  - **Projection rule:** For `ba4`, `s42`, and `s43`, Bar 1 projects the exact `1,152` `(family_id, prompt_seed, world_seed)` unseen runs belonging to the published `288`-prompt manifest from each session's `ss{3..8}/paired.json` (the first `288` rows in manifest order). For `s44`, Bar 1 uses all `288` rows of `ss{3..8}/paired.json`.
- **BA4 Reference (shared across all arms, launched by Peer):**
  - **Weights & serving digest:** `bake/20261206-090752-brier-anchor-4-Qwen3.8-27B/merged@sha256:ab529299b98964d38506d97e9acd1ca0d4cdf39c38678c1daee0658dd71ed99b`
  - **Pinned BA4 receipt:** `<scratch>/ba4.json` (`sha256 = 5b9057e40f4dad6fb4a7d9f774d0ae22d8fe074cb397f0b0faadf6dda2d669d6`)
  - **Output directory:** `<panel reads>/R2-PANEL-1209/ba4` (`ss3..ss8` full-panel read, projected onto the `288` published prompts).

## 3. Exact Bar-1 Test Statistic, Variance Model & Thresholds
Let $s \in \{42, 43, 44\}$ index the $N = 3$ training seeds and $m \in \{3, 4, 5, 6, 7, 8\}$ index the $M = 6$ unseen sampling sessions. For each $(s, m)$ over the exact `1,152` published unseen runs:
- Let $C_{s,m} \in \{0, \dots, 1152\}$ be the candidate's passed unseen runs, $B_m \in \{0, \dots, 1152\}$ be BA4's passed unseen runs, and $Y_{s,m} = C_{s,m} - B_m$ be the paired session net.
- **Per-seed mean & pooled grand mean (runs/session):**
  $$\bar{Y}_s = \frac{1}{M}\sum_{m=3}^{8} Y_{s,m}, \qquad \bar{Y} = \frac{1}{N}\sum_{s \in \{42,43,44\}} \bar{Y}_s$$
  *(3-session equivalent net $= 3\bar{Y}$; $+4.0$ runs/session $= +12.0$ runs per 3-session equivalent.)*
- **Empirical variance components (runs/session):**
  - Shared BA4 session SD: $\hat{\sigma}_{\text{BA4}} = \sqrt{\frac{1}{M-1}\sum_{m=3}^{8} (B_m - \bar{B})^2}$
  - Candidate single-model session SD (pooled across seeds): $\hat{\sigma}_{\text{ch}} = \sqrt{\frac{1}{N(M-1)}\sum_s \sum_{m=3}^{8} (C_{s,m} - \bar{C}_s)^2}$
  - Training-seed method-of-moments SD: $\hat{\sigma}_{\text{tr,MoM}} = \sqrt{\max\!\left(0,\; \frac{1}{N-1}\sum_s (\bar{Y}_s - \bar{Y})^2 - \frac{\hat{\sigma}_{\text{ch}}^2}{M}\right)}$
- **Noise-calibrated variance floors (per `NOISE-1209.md`, guaranteeing null Type-I error $\alpha \le 0.05$ even if small-sample empirical SDs dip):**
  $$\sigma_{\text{BA4}} = \max(\hat{\sigma}_{\text{BA4}},\; 4.24), \qquad \sigma_{\text{ch}} = \max(\hat{\sigma}_{\text{ch}},\; 4.24), \qquad \sigma_{\text{tr}} = \max(\hat{\sigma}_{\text{tr,MoM}},\; 1.50)$$
- **Proper random-effects standard error, one-sided $z$-test & 95% CI:**
  $$\text{SE}(\bar{Y}) = \sqrt{\frac{\sigma_{\text{tr}}^2}{N} + \frac{\sigma_{\text{ch}}^2}{NM} + \frac{\sigma_{\text{BA4}}^2}{M}}, \qquad z = \frac{\bar{Y}}{\text{SE}(\bar{Y})}, \qquad p_{\text{proper}} = 1 - \Phi(z)$$
  Two-sided 95% CI: $[\bar{Y} - 1.96\,\text{SE}(\bar{Y}),\; \bar{Y} + 1.96\,\text{SE}(\bar{Y})]$. *(Descriptive sensitivity also reported at pooled $\sigma_{\text{tr}} = \max(\hat{\sigma}_{\text{tr,MoM}}, 3.70)$, not gating.)*
- **Paired prompt-block bootstrap lower bound:** For each of the `288` published prompts $p$, let $d_p = \frac{1}{NM}\sum_{s,m} \sum_{w=1}^{4} (c_{s,m,p,w} - b_{m,p,w})$. Resample `288` prompts with replacement `5,000` times (fixed RNG seed `20261209`); `prompt_boot_lb95` is the 5th percentile (`index 250`) of the resampled sums.

### Binding Bar-1 PASS Rule (All Criteria 1–6 Required for `r4_wf` Screen PASS; No Re-Cuts)
1. **Effect floor:** $\bar{Y} \ge +4.0$ runs/session (`+12.0` per 3-session equivalent).
2. **Proper random-effects significance ($\alpha = 0.05$ one-sided):** $z \ge 1.645$ ($p_{\text{proper}} < 0.05$).
3. **Prompt-cluster robustness:** `prompt_boot_lb95 > 0.0`.
4. **Per-seed positivity:** Every training seed individually positive: $\bar{Y}_{42} > 0$, $\bar{Y}_{43} > 0$, $\bar{Y}_{44} > 0$.
5. **No family veto:** Across all `18` development families, worst-family 3-session-equivalent net strictly $> -8.0$ (equivalently $W - B < 8$ runs per 3-session equivalent) BOTH pooled across all 3 seeds AND for each individual seed (`42`, `43`, `44`).
6. **E59 label-audit exclusion holds:** Excluding the exact `4` audited `gen.library.card_renewal__not_due-moved_away-short_card-card` unseen runs per session (`(1430001, 1091520069)`, `(1431002, 1091584129)`, `(1432000, 1091648001)`, `(1433000, 1091712003)` — `24` runs/seed across `ss3..ss8`) on both candidate and BA4, both $\bar{Y}_{\text{-E59}} \ge +4.0$ AND $p_{\text{proper,-E59}} < 0.05$ hold.
7. **Pass-driven non-`r4` guards (required before any successor hand-off on a Bar-1 or Bar-2 winner):** `dev400` seed-mean $\ge 0$ (no seed $< -3$ runs); `v3` seed-mean $\ge 0$ (no seed $< -5$ runs, `churn_clear >= 235/240` per seed); `curated` seed-mean $\ge 0$; `gencheck` mean within `0.015` / `tool_use` within `0.020` of BA4 per seed; `compile valid = 120/120`, `invalid = 0`, `solved >= 119/120` per seed.

## 4. What Counts as `INCOMPLETE` (Hard Disqualification From PASS)
An arm's Bar-1 evaluation is marked **`INCOMPLETE`** (and cannot be declared `PASS`) if ANY of the following holds:
1. **Missing or non-`COMPLETE` screen receipt:** `<panel reads>/R2-PANEL-1209/<label>/screen.json` is absent or has `status != "COMPLETE"` for `ba4` or ANY of `<arm>-s42`, `<arm>-s43`, `<arm>-s44`.
2. **Incomplete session set or checksum mismatch:** Fewer than all `6` sessions `ss3..ss8` exist, or any `ss{3..8}/paired.json` fails its `paired_sha256` in `screen.json`, has `schema != 1`, or disagrees with `screen.json`'s `code_commit`, `prereg_sha256`, `weights`, or `manifest_sha256`.
3. **Manifest, key, or serving-setting mismatch:** `manifest_sha256 != 1326d9d467311bba431245aa1b480f8ee84bc81aa7ec8eeb49300a47f3606aec` on `ba4`/`s42`/`s43` or `!= 5f4b7fbc475464f8c555ff11d86f8938bf312c983a2df5ecc08270f580e9cc05` on `s44`; any of the `1,152` published `(family_id, prompt_seed, world_seed)` unseen keys is missing or duplicated in any session; `code_commit` differs from `ba4` (`c474b0decf320287b7ea9ad908d3426690101e57`); or any non-`weights` field of `serving` differs from `ba4`. *(Per `contract.py`, an individual episode whose emitted script fails to execute scores its `4` designated unseen worlds as `False` and does NOT render the session incomplete.)*
4. **Weight or session identity violation:** Any `session_id` repeats across `ba4`, seeds, or sessions; any candidate's serving `weights_digest` fails to match its committed 27-file build record (`944327a298fb2df8b0b6effacbb276b9b73447d9:<notes>/h2_latest.json`); or any candidate shares a `weights_digest` with `ba4` or with another seed.
5. **Unresolved worker/teardown failure:** Any of the 4 reads (`ba4`, `s42`, `s43`, `s44`) ends with `rc != 0` or fails stopped-task verification in `teardown.json`.

## 5. Peer Round-2 Arms Covered (Driver `3a59bd3ed`, Build Records Committed at `944327a29`)
| Arm | Panel Labels | Frozen Per-Arm Preregs & Addenda (`<notes>/r2-preregs`) |
|---|---|---|
| `R2-H9` | `h9-s{42,43,44}` | `R2H9-H9-RETEST-PREREG.md` (`01fe09246641`), `R2H9-ADDENDUM-1.md` (`24bd8551697f`) |
| `R2-B` | `r2b-s{42,43,44}` | `R2B-H2-72-KL45-RET1-PREREG.md` (`3840ab67fae8`), `R2B-ADDENDUM-1.md` (`8c3efabf30de`), `R2B-ADDENDUM-2.md` (`b6882f178059`) |
| `R2-C` | `r2c-s{42,43,44}` | `R2C-BANK-H2-72-KL45-RET1-PREREG.md` (`29baf40bcd91`), `R2C-ADDENDUM-1.md` (`c4827065e0e0`), `R2C-ADDENDUM-2.md` (`293ce983192c`) |
| `R2-A` | `r2a-s{42,43,44}` | `R2A-H2-72-KL4-PREREG.md` (`2729a24dfd4a`), `R2A-ADDENDUM-1.md` (`4d25edac5ad1`), `R2A-ADDENDUM-2.md` (`96f110270b6d`) |
| `R2-D` | `r2d-s{42,43,44}` | `R2D-H2-72-KL4-LR6E5-RET1-PREREG.md` (`e6e51505e5b5`), `R2D-ADDENDUM-1.md` (`6bf7121f2c1b`), `R2D-ADDENDUM-2.md` (`0bd96fea0747`) |
| `R2-E` | `r2e-s{42,43,44}` | `R2E-H9-RET15-PREREG.md` (`a191cdbeedd7`) |
| `R2-F` | `r2f-s{42,43,44}` | `R2F-BANK-H2-72-KL6-RET15-PREREG.md` (`e7f302493031`) |
| `R2-G` | `r2g-s{42,43,44}` | `R2G-H2-2X-72-KL5-RET15-PREREG.md` (`19b40443aa03`) |
