# BA4 headroom map, and the next levers off the dose axis

Author ambig-research, 2026-12-06. Branch `<notes>/headroom`, cut from `f518e492`. No GPU, no launch. Every
number below is a field a committed reader output already states. Nothing is recounted from eval records, and no
fenced path was opened.

Sources (BA4 read chain, `results/bakeoff/Qwen-Qwen3.8-27B/brier-anchor-4-read-child/`):
- `guards.json` (`c4e4eace`, promote_read_c2 de1889ff);
- `net.json` (`8466a3fc`: r4 vs CW, report.families, report.mechanism.cells);
- `gain.json` (`ee85258a`, shot_read_gain 5ab233a3: vs DOSE3 and vs CW);
- `rule-ae.json` (`001f8ead`).

E3 (`.../brier-anchor-4-e3-read-child/`):
- `guards.json` (`7927a7a0`);
- `net.json` (`63a3ee16`);
- `rule-ae.json` (`c8b351a0`, DISCARD);
- `gain-vs-ba4.json` (`a0616e41`, R2).

## 1. The map

The readers state paired deltas (better/worse vs a comparator) per family, not absolute misses per family. The one
absolute count they state is r4's gate on/off cell table. Where a reader gives no per-family absolute, I say so and
give the stated deltas.

### r4_wf ss0 (288 prompts x 4 eval worlds = 1,152 runs): the only line that decides displacement (R2)

**Stated absolute cells** (`net.json` report.mechanism.cells; every run, gate on/off):

| Cell | Meaning | BA4 | E3 | E3 - BA4 |
|---|---|---:|---:|---:|
| ambiguous\|onoff | ambiguous world solved, gate on and off (native abstention) | 131 | 128 | -3 |
| ambiguous\|on- | solved only with the gate (recovered) | 19 | 28 | +9 |
| **ambiguous\|--** | **ambiguous world failed either way** | **52** | 46 | -6 |
| clear\|onoff | clear world passed | 926 | 902 | -24 |
| **clear\|-off** | **broken by the gate** | **8** | 14 | +6 |
| **clear\|--** | **clear world failed either way (script or other, not the gate)** | **16** | 34 | **+18** |
| failing runs | | **76** | 94 | +18 |

So BA4's r4 headroom is 76 runs: 52 ambiguous, 16 clear non-gate, 8 gate-broken. E3's extra epoch traded 6
ambiguous solves for 24 clear runs (18 non-gate, 6 gate-broken).

**Per family, as stated** (items better - worse, ss0). Families are listed by procedure; the long suffixes are
dropped here, and the readers give the full ids.

| Family | BA4 vs CW | BA4 vs DOSE3 | E3 vs CW | E3 vs DOSE3 | **E3 vs BA4 (R2)** |
|---|---:|---:|---:|---:|---:|
| claims.emergency_help | +1 | +1 | +2 | +2 | +1 |
| claims.holder_message | +8 | **-1** | +9 | +0 | +1 |
| claims.recovery_check | +7 | +7 | +7 | +7 | +0 |
| fleet.delivery_complaint | +6 | +0 | +6 | +0 | +0 |
| fleet.incident_report | +0 | +0 | +1 | +1 | +1 |
| fleet.vehicle_swap | +10 | +8 | +9 | +7 | -1 |
| grants.purchase_screening | +2 | +0 | +5 | +3 | +3 |
| **grants.referee_letter** | +3 | +2 | **-9** | **-9** | **-12 (VETO, t 5)** |
| grants.report_review | +2 | **-1** | +2 | -1 | +0 |
| library.card_renewal | +4 | +4 | +3 | +3 | -1 |
| library.member_message | +4 | +1 | +2 | -1 | -2 |
| library.pickup_reply | +7 | +3 | +7 | +3 | -1 |
| rentals.charge_query | +7 | +5 | +5 | +4 | -1 |
| rentals.maintenance_triage | +5 | +3 | +5 | +3 | +0 |
| rentals.move_out_inspection | +7 | +4 | +8 | +6 | +2 |
| repairs.collection_plan | +3 | +0 | +2 | -1 | -1 |
| repairs.quote_reply | +1 | +2 | -1 | +0 | -2 |
| repairs.supplier_update | +3 | +3 | +2 | +2 | -1 |
| **total** | 87/7, **+80** | 58/17, **+41** | 88/23, +65 | 61/32, +29 | 22/36, **-14** |

Reading:
- BA4's only families at or below DOSE3 are holder_message (-1) and report_review (-1). Four more are flat vs DOSE3
  (delivery_complaint, incident_report, purchase_screening, collection_plan).
- E3's loss vs BA4 is one family: referee_letter, -12. That is about the size of the whole clear\|-- rise (+18
  runs). Elsewhere E3 is -1 to +3 per family, which is noise.
- More judge fit broke a family's clear runs, not its ambiguous ones. The collateral damage, not the ambiguous
  headroom, is what binds the dose axis.

### v3_wf ss0 (retention; BA4 and E3 each vs CW, guards.json)

| Family | BA4 | E3 |
|---|---:|---:|
| billing.expense_categorize | -4 | -1 |
| **bookings.request_from_email** | **+3** | **-13 (VETO at 8)** |
| support.churn_risk | +8 | **+19** |
| total worse / better | 24 / 31 (W-B -7) | 31 / 36 (W-B -5) |

The judge lever keeps paying on churn (+8, then +19). bookings.request_from_email is the family that collapses
under more judge fit. It is the same family that vetoed FP32-SOUP-1, BRIER-A25, BRIER-A50 and now E3. BA4 sits 11
items from that veto.

### dev400_wf ss0 (vs CW)

BA4: better 10, worse 3, p 0.046. E3: 11 / 5, p 0.105. Per family (better - worse):

| Family | BA4 | E3 |
|---|---:|---:|
| billing.expense_categorize | +2 | +1 |
| bookings.request_from_email | +0 | +1 |
| orders.late_delivery_credit | +0 | +0 |
| support.churn_risk | +5 | +4 |

dev_not_worse passes on B >= W for both, so the reported p is not a bar. No per-family absolute is stated.

### Other lines (BA4 → E3)

- **curated ss0, vs CW:** BA4 6/1 (+5), E3 9/5 (+4). No family split is stated.
- **gc:** BFCL irrelevance P 34/60, BA4 37/60, E3 35/60. gencheck D (drop) for BA4 / E3, threshold in brackets:
  - instruction_following: +0.020 / +0.010 (0.039 / 0.041);
  - knowledge: 0 / -0.007 (0.029);
  - math: +0.017 / +0.017 (0.0215);
  - **tool_use: +0.040 vs threshold 0.0408 for BA4**, +0.033 vs 0.0377 for E3.

  BA4's tool_use is the thinnest guard margin it has (0.0008).
- **compile:** BA4 120/120 and 0 wraps; E3 119/120 and 0 wraps (bar 116).
- **judge_probe (Tier 1):**
  - open recall, yes/no unclear / train_composed / yes/no ambiguous: BA4 32/42, 109/178, 32/42; E3 29/42, 119/178,
    30/42;
  - clear_right on train_composed: BA4 307/315, E3 303/315;
  - clear flags: BA4 5/315, E3 6/315;
  - **brier_clear: BA4 0.0402, E3 0.0587**, against a bar of 0.0491. E3 fails it;
  - judge_kl (report only): 0.236, then 0.344.
- **gold probe:** 15/15 for both.

### What the map says

1. r4 headroom is 76 runs. The judge-side ambiguous pool (52) is the largest, but every lever that has pushed on it
   so far (w_kl down, epochs up, JD-1, A25/A50) paid in clear runs and in bookings. E3 put numbers on the exchange:
   -6 ambiguous for +24 clear failures, and a 12-item hit in one family.
2. The binding constraints are collateral: bookings (v3), brier_clear, a family veto on r4 (referee_letter in E3),
   and BA4's thin tool_use margin. A lever that adds judge fit without adding collateral is what's missing.
3. clear\|-- (16) is script-side and not reachable by judge levers.

## 2. Levers off the dose axis, ranked by expected net vs BA4

R2 bars against BA4: net >= +12, sign p < 0.05, writes >= +1, family veto < 5. R1 is Rule A vs DOSE3. For
reference, the two arms in flight:
- **HARD-AMBIG**: +5 [-7, +16] given GO, P(displace) 0.06 overall;
- **BETWEEN-SOFT**: +3 [-7, +13], 0.07.

| Rank | Lever | One variable vs BA4 | Net vs BA4 [80%] | P(R1 KEEP) | P(displace) | H100-h exp / cap |
|---|---|---|---|---|---|---|
| 1 | **BRIER-ON-RR** | parent (and reference and retention rows, which follow the parent by the recipe's rule): SFT-DOSE3 → REF-RESET | **+5 [-10, +18]** | 0.40 | **0.08** | 1.9 / 2.9 |
| 2 | **BA4-ON-SOUP** | fold base of BA4's kept adapter: DOSE3 → SOUP-1 theta_fp32 (GPTQ fold) | +3 [-9, +14] | 0.40 | 0.05 | 1.2 / 1.8 |
| 3 | **RKL-BA4** (REPLAY-KL on BA4) | + w_rkl 0.5 script-turn KL to the parent on its own trajectories | +1 [-8, +10] | 0.75 | 0.04 | 2.7 / 4.0 |
| in flight | HARD-AMBIG | half of the ambiguous texts made hard | +5 [-7, +16] | 0.55 | 0.06 | 1.8 / 2.8 |
| in flight | BETWEEN-SOFT | ambiguous target spread | +3 [-7, +13] | 0.70 | 0.07 | 1.76 / 2.71 |

### 2.1 BRIER-ON-RR (top pick)

**Why it's off-axis.** REF-RESET is the ship-gate finalist (`7becf447`, Condorcet). It beat SFT-DOSE3 by net +13
(p 0.030) on r4 in the tournament, with mechanism net only +14 against DOSE3's +41. So its edge over DOSE3 is mostly
not on the gate sites. BA4's edge (+41 over DOSE3) is judge-side, and 131 of its 150 ambiguous solves are native
abstention (onoff), which needs no gate edit in the script. The two gains sit on different sites, so the stack can
add. Every other lever re-spends the same judge-side budget.

**Change.**
- BA4's recipe, rows (`702de78b` items), loss and seed stay unchanged.
- Parent, reference and fold base become REF-RESET (`0d57a61c`).
- Retention: BA4 used its parent's own training rows (DOSE3's 383). The same rule gives REF-RESET's own rows. If the
  coordinator prefers DOSE3's rows, that is a second variable and should be named.

R1 is unchanged: Rule A vs DOSE3, `rule_ae_read` takes DOSE3 as comparator, and the arm's base is free. R2 is vs BA4.

**What must be built.**
- `brier_modal` pins: parent and record for REF-RESET (a three-adapter chain, merged at `0d57a61c`), a retention
  source and pin, `VARIANT_OF` BA4 with `EXPECTED_DIFF {"parent": [...], "retention": [...]}`.
- A contamination record for REF-RESET's lineage plus BA4's rows. REF-RESET's own record is `6756a6a9`, and the
  rows record is `6c8c4965`.
- A canary. REF-RESET is class (b)+swap, so KEEP needs cap_signoff (Amendment 5).

**Blind:**

| Quantity | Prediction |
|---|---|
| Net vs BA4 | +5 [-10, +18] |
| Net vs DOSE3 | +46 [+30, +60] |
| ambiguous_solved_on | 145 [125, 165] |
| v3 churn | -4 [-16, +8] (SR-REF-RESET's churn -16 is the warning) |
| bookings | +0 [-8, +6] |

P(R1 KEEP) 0.40. The risks are v3 churn and dev_not_worse; REF-RESET's dev pass was forecast at about 0.35 in
0005n. P(displace) 0.08.

**Falsifier.** The additivity claim is falsified if net vs DOSE3 is <= +41 (no stacking), or if
ambiguous_solved_on is < 130 (BA4's judge gain didn't carry to the RR base).

**Cost.** Build as BA4, about 0.8 / 1.2 H100-h. Probe 0.08 / 0.13. ss0 0.93 / 1.37. Canary about 0.1. Total
**about 1.9 / 2.9 H100-h**.

### 2.2 BA4-ON-SOUP

**Change.** No refit: fold BA4's kept adapter (`bake/20261206-090752-brier-anchor-4-Qwen3.8-27B/adapter`, LoRA
trained on DOSE3) onto SOUP-1's fp32 theta (P + 0.5 tau_D3 + 0.5 (tau_CW + tau_L1 + tau_RR), lineage `04:13Z`) with
the GPTQ fold. GPTQ kept bookings clear (-3) where RNE vetoed (-8). The variable is the base the adapter folds onto.

**Why it might add.** SOUP-1-GPTQ beat DOSE3 by +11 (`6711d546`), with mechanism net +27. Its RNE twin FP32-SOUP-1 (`9b820457`) had mechanism +36, recovered 47 and broken 11. **Why it
might not:** the adapter was fit to DOSE3's activations, and the soup holds only half of DOSE3's delta. The soup's
own gain is partly judge-side (the RNE twin recovered 47), so it overlaps with BA4's. Compile was SOUP-GPTQ's one failure
(115/120 against the bar of 116), and BA4's adapter carries no compile fix.

**Blind.** +3 [-9, +14]. P(R1 KEEP) 0.40 (compile 0.55 to pass, bookings 0.80). P(displace) 0.05.

**Build.** A gptq_round fold with the adapter added to theta_fp32 before rounding. H comes from the RNE child as
before, and the reproduction test is to fold the soup alone and match SOUP-1-GPTQ within 1 ULP. Contamination is the
union of the soup's and BA4's existing records.

**Cost.** Fold about 0.3 / 0.5, probe 0.08 / 0.13, ss0 0.93 / 1.37: **about 1.2 / 1.8 H100-h**. Cheapest of the
three.

**Falsifier.** ambiguous_solved_on below SOUP-GPTQ's own count (the adapter didn't transfer), or net vs DOSE3 <=
+41.

### 2.3 RKL-BA4 (built by rkl-builder, not launched)

**Change.** `fd04eaf1` (forward token KL to the parent on the parent's own script-turn trajectories, w_rkl 0.5),
rebased onto BA4's recipe. On BA4 alone it adds little: BA8's table gave +1 [-8, +10], 0.04, and bookings is clear
on BA4. Its value is as the collateral guard the map points to. E3 showed bookings (-13) and one r4 family (-12)
breaking as judge fit grows. RKL is the one built mechanism that anchors script behavior directly.

**Recommendation.** Don't read it as a displacement arm. Hold it as the pairing for whichever judge-side arm
(HARD-AMBIG or BETWEEN-SOFT) reads PURSUE with a collateral failure, as that arm's second step.

**Falsifier** (as fd04eaf1): v3 bookings W-B does not improve vs its partner arm, or script-turn KL to the parent
doesn't fall.

**Cost.** 2.7 / 4.0 (fd04eaf1) plus a rebase build.

### Ranking against what's in flight

By P(displace): BRIER-ON-RR 0.08, then BETWEEN-SOFT 0.07, then HARD-AMBIG 0.06, then BA4-ON-SOUP 0.05, then RKL-BA4
0.04. All are within noise of each other, and none clears 0.1.

BRIER-ON-RR is the only one whose gain doesn't come out of the judge-side budget E3 showed is near spent on
collateral. That is the reason to rank it first, rather than the 0.01 gap. BA4-ON-SOUP is the cheap way to probe the
same "stack two lineages" idea first (1.2 H100-h, no fit). If it reads net vs DOSE3 > +41, BRIER-ON-RR's prior goes
up.

## 3. Levers checked and blocked

- **Gate threshold in scripts** (T 0.5 → another value). The adoption checks (`gate_read.py:22-27`, gate_adopt v4)
  and the stage-1 probe score scripts at (L, 0.49) vs (L, 0.5). A script at any other T fails adoption and the probe
  by construction, so this needs a rule amendment.
- **In-script voting or rotation averaging.** VOTE-SFT's replay can't reproduce voting runs (duplicate judged_sha256,
  `replay.py:186`). Under Rule A, ambiguous_solved_on would be missing, so no KEEP is possible until the
  replay-vote fix lands.
- **Fold method or adapter serving for BA4.** On SOUP-1, RNE and GPTQ gave the same r4 net vs DOSE3 (+11 / +11).
  Fold method moved bookings and compile, not r4. Expected net vs BA4 is about 0, and the ship path for adapters is
  still unchecked (MORNING-LIST).
- **Script-side dose** (DOSE-SCALE, SR folds): decided DISCARD earlier tonight. The clear\|-- 16 runs have no other
  built lever.
