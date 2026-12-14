# Round-two development comparison

Frozen before any round-two model read. The panel is commit `3a0e59a5a5af2804194584bea3b85be96f4cc79a`, SHA-256 `1326d9d467311bba431245aa1b480f8ee84bc81aa7ec8eeb49300a47f3606aec`. Its published 288-row prefix comes from SHA-256 `5f4b7fbc475464f8c555ff11d86f8938bf312c983a2df5ecc08270f580e9cc05`. The reference is BA4 `ab529299b98964d38506d97e9acd1ca0d4cdf39c38678c1daee0658dd71ed99b`. The five prespecified comparisons are H9 re-test, R2-A, R2-B, R2-C and R2-D.

## Matched reads

Use the historical 5857b589 development evaluator, vLLM 0.32.0 and BA4 serving settings, one server per model, six sequential sampling sessions ss3 through ss8 and four fixed worlds per prompt. BA4 and fit seeds 42 and 43 use all 1,332 prompts. Fit seed 44 uses just the published 288 with their original world assignments. Peer’s three-seed comparison uses the same subset, with the BA4, 42 and 43 outcomes projected from their full reads. Preserve the original evaluator summary and trajectories for each draw. Deduplicate by model, sampling session, prompt ID and world seed. A missing session or mismatched manifest, weight digest, serving setting, prompt or seed leaves that comparison incomplete. An unexecuted script counts its designated worlds as failed under the pinned paired reader.

## Peer’s test

For each of the two full-panel fit seeds, sum candidate pass minus BA4 pass over 1,332 prompts × six sessions × four worlds (31,968 paired runs). All 18 families count. An arm passes when **each of seeds 42 and 43** has net ≥12 and net strictly greater than 1.645 times the frozen crossed-design SD. The minimum passing integer net is **+100 per seed**. Report gains, losses and net by seed. Use these counts once, without exclusions or recalibration. A per-arm pass is a screen result. No across-arm multiplicity adjustment was registered.

The calibration input is `NOISE-PEER-1209/components.json`, SHA-256 `a02bae61acc750a5282efd1d92bb888d6a6b53ad825db910d731e76953459f23`, using its pooled `all.v` vector. With S=6, I=1332 and N=S×I, the variance of total net is N² times the sum of each variance coefficient divided by its denominator.

| Component | Coefficient | Denominator |
|---|---:|---:|
| Training seed | 0 | 1 |
| Sampling session | 0.000134351502527216 | S |
| Item | 0.020644550623498712 | I |
| Seed × session | 0.000012075459335107458 | S |
| Seed × item | 0.00867231835976059 | I |
| Session × item | 0.04103040699071829 | N |
| Residual | 0.049459247667132014 | N |

The SD is 60.72693966774634 net runs and the one-sided threshold is 99.89581575344273. This uses the model fitted before the round-two read. The estimated 80.2% power in the independent report applies to two full-panel training seeds at its specified effect.

## Side-by-side reporting

Report three separately labeled columns for each arm. Peer uses the full-panel threshold above. Peer applies its frozen pooled test on the published 288 for all three seeds across ss3–ss8, including its training-variance floor, bootstrap, per-seed, family and E59 checks. Cite its scoring receipt. Official R2(a) uses the published 288 on ss0–ss2, exact one-sided runs sign p<0.05, net ≥12 and no family with summed worse minus better ≥8 items. Cite a comparable official read when it exists and show “pending” otherwise. No substitution of later sessions or of one gate for another.

## Budget and opening signal

The BA4 reference estimates 3.10 H100-h with a 4.5 H100-h wall cap inside Peer’s 30 H100-h allocation. Peer owns the candidate reads under its 55 H100-h ceiling. Each launch prints the cost, executes the auth wrapper in a detached session and has a wall timeout and teardown receipt. Only coordinator’s actual terminal post opens the window. An estimated opening time cannot trigger a launch.
