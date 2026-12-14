# BA4 public-image kernel rehearsal · 8 December 2026

**The ten-step loss-parity smoke failed.** DOSE3 passed all ten registered comparisons. Brier passed the first three and exceeded the 1% tolerance on steps 4–10. The first failing loss was 0.00607265 against 0.00569630 (+6.61%) and the largest absolute relative difference was 30.02% at step 5. The public image executed all twenty updates without installing packages.

The measured recipe was 9a6e8896d on public Halo hopper-1.3.0 at OCI digest aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5, using the upstream d18283633 kernel. Both physical H100 setups reported Triton 3.6.0, torch gated backward selected and tilelang absent. DOSE3 ran on two ranks against the stock snapshot with its full 51-step schedule. Brier started from BA4's original DOSE3 parent, verified all 27 files, and used the original 72-step schedule. Neither reference provides per-step standard errors. Relative errors use the archived loss values before table rounding. The historical SFT receipt rounds its loss values.

| Step | DOSE3 historical | Public | Difference | Public s | Brier historical | Public | Difference | Historical s | Public s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.195200 | 0.195202 | +0.001% | 17.63 | 0.01994467 | 0.01994467 | +0.000% | 141.31 | 92.76 |
| 2 | 0.168800 | 0.168848 | +0.029% | 7.44 | 0.01224151 | 0.01224151 | +0.000% | 25.86 | 29.80 |
| 3 | 0.256600 | 0.256931 | +0.129% | 8.40 | 0.00686055 | 0.00680231 | -0.849% | 64.95 | 35.34 |
| 4 | 0.118900 | 0.119336 | +0.367% | 7.74 | 0.00569630 | 0.00607265 | +6.607% | 47.63 | 34.94 |
| 5 | 0.206500 | 0.206107 | -0.190% | 7.97 | 0.00707235 | 0.00494929 | -30.019% | 23.73 | 29.06 |
| 6 | 0.104000 | 0.104236 | +0.227% | 7.47 | 0.00809253 | 0.00754618 | -6.751% | 59.13 | 32.03 |
| 7 | 0.118500 | 0.118549 | +0.042% | 7.46 | 0.00627988 | 0.00672098 | +7.024% | 22.66 | 28.80 |
| 8 | 0.157900 | 0.157475 | -0.269% | 7.45 | 0.00409342 | 0.00382094 | -6.657% | 23.57 | 29.15 |
| 9 | 0.185700 | 0.186626 | +0.499% | 7.43 | 0.00382623 | 0.00369229 | -3.501% | 27.83 | 32.67 |
| 10 | 0.186100 | 0.185962 | -0.074% | 7.42 | 0.00975588 | 0.01107170 | +13.487% | 20.06 | 26.27 |

DOSE3 averaged 8.64 s/update. Step 1 took 17.63 s, and steps 2–10 averaged 7.64 s. The historical receipt supplies 369.4 training seconds over 51 steps (7.24 s/update); its archived log contains only the tail. Individual historical SFT step clocks were unavailable. Brier averaged 37.08 s/update against 45.67 s historically, or 0.812× historical wall. Its first step took 92.76 s against 141.31 s. Steps 2–10 averaged 30.90 s against 35.05 s.

For scale only, apply the observed first-ten ratios to the original optimizer times (369.4 SFT seconds and 1,875.22 Brier seconds). Holding other stages and overhead fixed gives 58.8 minutes versus the 3,810-second original and approximately 1.45 H100-h on the original allocation pattern. The timing ratios include cold first steps and the SFT baseline is a run-wide average. The estimate excludes a cold Hub download. A full from-stock rehearsal is needed to measure the manifest's 90-minute figure.

| Stage | H100-s measured | Cap | Teardown |
|---|---:|---:|---|
| DOSE3 | 471.16 | 1,400 | Stopped, zero tasks |
| Brier | 632.19 | 2,200 | Stopped, zero tasks |

Total 1103.35 H100-s (0.3065 H100-h). Prereg 617b2e332a3d39c5e79aa6fafe1066769554a3ce5f794fa27ab90a6752aa44ac was frozen at 13:28:08Z. The DOSE3 reference is c64dbe38, receipt 248a3f76. The Brier reference is 8bc64bb9, receipt 5b9057e4.

## Behavioral parity

On our 295-item probe set (143 published in full, 152 as ids and hashes), the from-stock public-image rehearsal fell outside the preregistered BA4 training-seed envelope. The behavioral-parity claim remains on hold. See the final model read below for the two gate values.

## noise floor

At step 4 the two independent tilelang reruns differed by 4.02205% of the historical loss, against the preregistered 3% criterion for several-percent drift. Their individual differences from historical BA4 were +4.33938% and +0.31733%. The maximum pairwise self-drift over ten steps was 21.29803%. Two reruns describe the observed variation only.

Each signed percentage is 100 × (observed loss − original loss) / original loss. The comparison uses the larger of the two absolute tilelang deviations from the original. Strict exceedances use unrounded values.

| Step | Original loss | Tilelang A vs original | Tilelang B vs original | Torch vs original | Max abs. tilelang deviation | Torch exceeds max? |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.01994467 | +0.0000% | +0.0000% | +0.0000% | 0.0000% | No |
| 2 | 0.01224151 | +0.0000% | +0.0000% | +0.0000% | 0.0000% | No |
| 3 | 0.00686055 | -1.5360% | -1.0384% | -0.8490% | 1.5360% | No |
| 4 | 0.00569630 | +4.3394% | +0.3173% | +6.6069% | 4.3394% | Yes |
| 5 | 0.00707235 | -24.0576% | -2.7595% | -30.0192% | 24.0576% | Yes |
| 6 | 0.00809253 | -1.5201% | -1.8391% | -6.7512% | 1.8391% | Yes |
| 7 | 0.00627988 | -9.9316% | -2.7645% | +7.0241% | 9.9316% | No |
| 8 | 0.00409342 | -2.0482% | -1.8962% | -6.6566% | 2.0482% | Yes |
| 9 | 0.00382623 | -18.3159% | -7.2906% | -3.5006% | 18.3159% | No |
| 10 | 0.00975588 | +8.7391% | -1.7739% | +13.4875% | 8.7391% | Yes |

Torch exceeded the observed absolute tilelang deviations at steps 4, 5, 6, 8, 10. At step 5 the original loss was 0.00707235, tilelang A was 0.00537092, B was 0.00687719, and torch was 0.00494929. Torch's signed deviation was -30.0192%, which exceeds the larger control deviation (24.0576%) by 5.9616 percentage points. The small denominator magnifies the absolute loss difference; two controls do not identify its cause.

Both controls used the original BA4 fit at 4d6e92b1 and restored tilelang 0.1.16 using the stock image's pinned runtime_patch and lock. The original pair of launches stopped before the first forward because the observer omitted the required output-directory argument. ADD1 b7502fd0 recorded the repair. Both successful fits got the same original seed (42), rows and schedule. The initial launches are included in the 4 H100-h ledger. Noise prereg 14332206de220cf81834fbd2ac312d7275dce8ad2a4f37c23e40d2df89a76649.

## Original first merge and public-image comparison

The original DOSE3 merge that supplied BA4’s Brier parent (`7fd3dc2c`) ran the same four-row diagnostic. The rows digest (`9be39ca7`), 4,096-token limit, model classes and thresholds match the rehearsal. Both runs exceeded all three limits. This discrepancy was already present in the original merge. The registered PH295 read determines behavioral parity.

| First merge | Worst mean target-logp difference, all positions | Worst mean target-logp difference, completion only | Worst fraction of adapter effect |
|---|---:|---:|---:|
| Diagnostic limit | 0.02000 | 0.02000 | 0.05000 |
| Original DOSE3, checkpoint 51 | 0.09300 | 0.02654 | 0.19271 |
| Public-image rehearsal, checkpoint 51 | 0.07981 | 0.02758 | 0.18504 |
| Public-image ten-step smoke | — | — | — |

The ten-step smoke stopped both fits after update 10. The Brier smoke loaded the historical DOSE3 parent. Neither run performed a merge or emitted a four-row logits check. The original receipt records `chain.logits.ok=false`, `gated=false`, and `chain.ok=true`. Its SHA-256 is `0c758537980f52331e82490af24d79b8b77f5130a3283b7cef57071e135b2e3a` (shipped byte-exact as `competition/evidence/gpu-ledger/records/merge__20261205-212620-rung4-gate-dose3-Qwen3.8-27B__merged-sft-s51.json`). The rehearsal `CHAIN_LOGITS` record comes from the first-merge log (SHA-256 `6f030f29…`).

## From-stock rehearsal

The rehearsal ran recipe commit **`9a6e8896d0cd264902d08cb53773c96870c2ed43`** for all four stages. The mounted recipe and kernel files match that commit byte for byte. The public Halo base for the underlying training code and merge script was `2ffbfc15639dc288163214618e17a2e76d63c1fa`. The source manifest SHA-256 is `caefc626958b20d1e5e43d7df3112825f04af5300a37fdbcac3e209aba4c70f4`.

The original preregistration (REHEARSAL-PREREG.md, not shipped) has SHA-256 `3802c77ab071b04cdcc9733dca69bce4d4161ec78c78c0c2b386929b63e38d6d`.

Four-stage status: COMPLETE, on the public image. End-to-end wall from the first stage dispatch to the final response: 71.96 minutes. The stock checkpoint was cached at the pinned revision. The command clock includes scoring-independent training and merges. It excludes a cold Hub download and Docker Compose orchestration.

| Stage | Command wall (s) | Required command rc | Optimizer updates | Recorded fold checks |
|---|---:|---:|---:|---|
| dose3 | 596.28 | 0 | 51 | {} |
| fold-dose3 | 733.22 | 0 | — | {"fold": 0, "logits": 1} |
| brier | 2359.54 | 0 | 72 | {} |
| fold-ba4 | 541.24 | 0 | — | {"fold": 0, "logits": 1} |

Final serving SHA-256 3fd78c4cea44f020a9d1fbebdf4fee19a07a14fa59796b896cff927748a265c4. Final adapter SHA-256 6c8d61710c4034ef5390c0c9544ef3bdd718b9150e207763bbe49516c901104c. The Brier stage consumed this rehearsal's DOSE3 merge. All four stages used the same public image and pinned code, each in an independent two-H100 container.

The final merge’s four-row logits diagnostic recorded 0.02794 worst mean target-logp difference across all positions, 0.01120 over completion tokens, and 0.20554 as the worst fraction of adapter effect. The limits were 0.02, 0.02 and 0.05 respectively. The required identity and weight checks passed and the independent fold check exited zero.

The historical manifest estimate was 90 minutes and 1.5 H100-h. The measured four-stage rehearsal took 71.96 minutes (18.04 minutes under 90) and used 2.3894 H100-h (8,601.75 physical H100-seconds across the four two-GPU allocations). The model read is accounted for separately.

Rehearsal prereg 3802c77ab071b04cdcc9733dca69bce4d4161ec78c78c0c2b386929b63e38d6d.

## Final model on PH295

**OUTSIDE the registered training-seed envelope.** BA4 AUROC was 0.960455, the rehearsal was 0.956389, and the difference was -0.004065. BA4 flagged 95 items and the rehearsal flagged 102 (94 ambiguous, 8 clear). At exactly four clear flags, BA4 recovered 85 ambiguous items and the rehearsal recovered 92 (+7). The absolute AUROC limit was 0.010 and the total-flag limit was three.

On the 247 items without BA4 training-ID exposure, BA4 AUROC was 0.966221 and the rehearsal scored 0.962879 (Δ -0.003342). At four clear flags, recovery was 61 → 61 on these 247 items. The registered verdict uses all 295. Model-read prereg cd3cf19aa02833b1bdcc378ae3565426d3b08e94a00c5e520942c27ac4b64025.

## Diagnostic allocation

| App / stage | Measured H100-s | State |
|---|---:|---|
| noise-a | 130.66 | stopped, 0 tasks |
| noise-b | 137.45 | stopped, 0 tasks |
| noise-a2 | 633.32 | stopped, 0 tasks |
| noise-b2 | 732.54 | stopped, 0 tasks |
| rehearsal | 8601.75 | stopped, 0 tasks |
| model-read | 208.15 | stopped, 0 tasks |

Measured diagnostics to date: 10,443.87 H100-s. Including the earlier 1,103.35 H100-s smoke, this is 11,547.21 H100-s against the revised combined 16,200 H100-s ceiling. Read ADD1 reserves the increase exclusively for the model read and retains its 740 H100-s cap.
