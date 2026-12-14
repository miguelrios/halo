# Rung 3 pilot: KILL (guardrail, compile validity). Coordinator ruling 2026-12-02T22:24Z

The frozen rule (98a460d, rung3-treatment-freeze.md, "Kill screen"): "KILL (guardrail) if ... train-only compile
first-reply validity drops > 10 pp below P on 120", integer boundary "the pilot KILLs at valid <= 83 or abrupt >= 7
(valid 84 and abrupt 6 survive)", and "any kill means no child, and rung 3 falls back". The epoch-2 merge is
discarded unscored.

- P reference: 2541078, rung3-ks-compile-P: valid 96/120, abrupt 0/120.
- Pilot: 721d26d, rung3-ks-compile-pilot (chain 7493ffe; record c6e141a, merged-epoch1, served
  X@sha256:4da7127afe0d50b0c6fa39255fb53be54df159e04b2d8cab2954f3d8634bfbf2, served files = merged.files_sha256):
  valid 71/120, abrupt 0/120. Drop 25, bar 13.
- Comparability (coordinator, from the committed records): the two ks-compile.record.json files differ only in weights,
  serving launch path, timings, output shas and code head. Between code heads 45ac3f1 and 7493ffe, the compile-relevant
  paths changed only halo_env/killscreen.py, which is the split-line print (d714041); the compile harness, bridge,
  compiler, codemode host and templates are unchanged. Result meta differs only in serving and wall_s.
- Formal decide: not run. Decide exits NOT COMPARABLE while R is unset, and R is owner's pick; R is not pinned and no
  probe is run to produce a decide record. The guardrail binds regardless of R.

Report only, not part of the verdict: end-to-end solved P 92/120 vs pilot 90/120; model calls per solved 1.18 vs 1.36.
First-reply wraprate P none 89 / anonymous_unparsable 12 / async_closure_rejected 11 / named_uncalled 8; pilot
71 / 24 / 23 / 1 (+1 other). The judge SFT (2114 rows incl. REPLAY-280) shifted first-reply code form.

Consequences: no child; checkpoint-32 is never served or merged; the probe is not run as a gate (a report-only
diagnostic probe is owner's call, MORNING-LIST); composition (49d07ff) has no J and is moot until a judge child exists.
Fallback per freeze: composed-family env GRPO only if its screen shows enough mixed, judgment-driven groups, under
its own freeze before any training.
