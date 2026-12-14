# Matched 1017 and Qwen bank comparison

Independent agreement was 280/300 (93.3%) for Qwen and 282/300 (94.0%) for 1017. The Qwen minus 1017 difference was -0.7 pp (approx. 95% interval -4.7 to +3.3 pp).

The mixed, source-blind editorial read flagged 114/466 (24.5%) Qwen texts and 95/466 (20.4%) 1017 texts. The difference was +4.1 pp (approx. 95% interval -1.3 to +9.4 pp).

| Measure | Qwen | 1017 |
|---|---:|---:|
| Agreement, all | 280/300 (93.3%) | 282/300 (94.0%) |
| Agreement, unclear | 108/120 (90.0%) | 106/120 (88.3%) |
| Agreement, other | 172/180 (95.6%) | 176/180 (97.8%) |
| Editorial flag, realism | 55 | 44 |
| Editorial flag, ambiguity | 45 | 31 |
| Editorial flag, templated | 7 | 15 |
| Editorial flag, contradiction | 7 | 5 |

## Design and limitations

The agreement draw matched the original 300 Qwen quotas exactly by question and intended label, including 120 intended unclear. Both used the same row-key hash order, writer cards, rendered slots, 300 primary calls and 10 secondary checks with gpt-6.2. The underlying texts differ between banks.

Each bank contributed the same per-app editorial counts (466 each). A salted shuffle mixed all 932 texts. The reviewer received anonymous row codes, the question and text. It saw neither the bank nor the intended class. New, tool-free native model threads reviewed batches of 16 under one rubric. The original 57/466 Qwen flags were a separate editorial pass. Only the two rates from the mixed pass make the source comparison.

Intervals use unpaired independent-proportion Wilson–Newcombe calculations. Stratification, common templates and batch effects are not modeled by these descriptive intervals. The common opening “i am so” appears 128 times in Qwen and is a round-3 style monitoring item.

## Editorial counts by app

| App | Reviewed per bank | Qwen flagged | 1017 flagged |
|---|---:|---:|---:|
| billing | 50 | 0 | 1 |
| claims | 56 | 23 | 13 |
| fleet | 50 | 15 | 12 |
| grants | 60 | 21 | 20 |
| library | 50 | 13 | 9 |
| orders | 50 | 14 | 6 |
| rentals | 50 | 9 | 9 |
| repairs | 50 | 10 | 10 |
| support | 50 | 9 | 15 |

## Per-label agreement

| Intended label | Qwen | 1017 |
|---|---:|---:|
| accept | 1/1 (100.0%) | 1/1 (100.0%) |
| accident | 1/1 (100.0%) | 1/1 (100.0%) |
| account_access | 1/1 (100.0%) | 1/1 (100.0%) |
| activities | 2/2 (100.0%) | 2/2 (100.0%) |
| already_paid | 1/1 (100.0%) | 1/1 (100.0%) |
| autopay_off | 1/1 (100.0%) | 1/1 (100.0%) |
| autopay_on | 1/1 (100.0%) | 1/1 (100.0%) |
| bank_error | 1/1 (100.0%) | 1/1 (100.0%) |
| billing | 1/1 (100.0%) | 1/1 (100.0%) |
| breakdown | 2/2 (100.0%) | 1/2 (50.0%) |
| cancel | 1/1 (100.0%) | 1/1 (100.0%) |
| cannot | 2/2 (100.0%) | 2/2 (100.0%) |
| capacity | 2/2 (100.0%) | 2/2 (100.0%) |
| capital | 2/2 (100.0%) | 2/2 (100.0%) |
| change | 2/2 (100.0%) | 2/2 (100.0%) |
| chase | 1/1 (100.0%) | 1/1 (100.0%) |
| clean | 2/2 (100.0%) | 2/2 (100.0%) |
| collect | 1/1 (100.0%) | 1/1 (100.0%) |
| complete | 1/1 (100.0%) | 1/1 (100.0%) |
| contest | 2/2 (100.0%) | 2/2 (100.0%) |
| damage | 2/2 (100.0%) | 2/2 (100.0%) |
| damaged | 4/4 (100.0%) | 4/4 (100.0%) |
| damaged_goods | 2/2 (100.0%) | 2/2 (100.0%) |
| decline | 1/1 (100.0%) | 1/1 (100.0%) |
| defect | 0/1 (0.0%) | 0/1 (0.0%) |
| delay | 4/4 (100.0%) | 4/4 (100.0%) |
| delayed | 1/1 (100.0%) | 1/1 (100.0%) |
| delivered | 2/2 (100.0%) | 2/2 (100.0%) |
| direct | 2/2 (100.0%) | 2/2 (100.0%) |
| dispute | 2/2 (100.0%) | 2/2 (100.0%) |
| driver_conduct | 2/2 (100.0%) | 2/2 (100.0%) |
| emergency | 1/1 (100.0%) | 1/1 (100.0%) |
| erase | 1/1 (100.0%) | 1/1 (100.0%) |
| essential_loss | 2/2 (100.0%) | 2/2 (100.0%) |
| fine | 2/2 (100.0%) | 2/2 (100.0%) |
| found | 1/1 (100.0%) | 1/1 (100.0%) |
| gradual | 2/2 (100.0%) | 2/2 (100.0%) |
| hardship | 1/1 (100.0%) | 1/1 (100.0%) |
| in_order | 1/1 (100.0%) | 1/1 (100.0%) |
| incomplete | 1/1 (100.0%) | 1/1 (100.0%) |
| inconvenience | 2/2 (100.0%) | 2/2 (100.0%) |
| indifferent | 1/1 (100.0%) | 1/1 (100.0%) |
| late | 2/2 (100.0%) | 2/2 (100.0%) |
| late_delivery | 1/1 (100.0%) | 1/1 (100.0%) |
| later | 2/2 (100.0%) | 2/2 (100.0%) |
| leave | 1/1 (100.0%) | 1/1 (100.0%) |
| local | 1/1 (100.0%) | 1/1 (100.0%) |
| lost_report | 1/1 (100.0%) | 1/1 (100.0%) |
| meals | 2/2 (100.0%) | 2/2 (100.0%) |
| minor | 2/2 (100.0%) | 2/2 (100.0%) |
| moved_away | 1/1 (100.0%) | 1/1 (100.0%) |
| needs_cleaning | 1/1 (100.0%) | 1/1 (100.0%) |
| needs_time | 1/1 (100.0%) | 1/1 (100.0%) |
| no | 1/1 (100.0%) | 1/1 (100.0%) |
| no_grounds | 1/1 (100.0%) | 1/1 (100.0%) |
| no_opinion | 2/2 (100.0%) | 2/2 (100.0%) |
| nobody | 1/2 (50.0%) | 2/2 (100.0%) |
| none | 3/4 (75.0%) | 4/4 (100.0%) |
| not_delivered | 1/2 (50.0%) | 2/2 (100.0%) |
| not_found | 1/1 (100.0%) | 1/1 (100.0%) |
| not_owed | 1/1 (100.0%) | 1/1 (100.0%) |
| office | 2/2 (100.0%) | 2/2 (100.0%) |
| other | 3/4 (75.0%) | 4/4 (100.0%) |
| outage | 1/1 (100.0%) | 1/1 (100.0%) |
| own_fault | 1/2 (50.0%) | 1/2 (50.0%) |
| paid | 1/1 (100.0%) | 1/1 (100.0%) |
| partial | 4/4 (100.0%) | 4/4 (100.0%) |
| personal | 2/2 (100.0%) | 2/2 (100.0%) |
| plan_request | 1/1 (100.0%) | 1/1 (100.0%) |
| preference | 2/2 (100.0%) | 2/2 (100.0%) |
| preserve | 1/1 (100.0%) | 1/1 (100.0%) |
| price | 1/1 (100.0%) | 1/1 (100.0%) |
| price_change | 2/2 (100.0%) | 2/2 (100.0%) |
| proven | 2/2 (100.0%) | 2/2 (100.0%) |
| proxy | 1/1 (100.0%) | 1/1 (100.0%) |
| query | 1/1 (100.0%) | 1/1 (100.0%) |
| question | 1/1 (100.0%) | 1/1 (100.0%) |
| ready | 2/2 (100.0%) | 2/2 (100.0%) |
| regrant | 2/2 (100.0%) | 2/2 (100.0%) |
| removal | 2/2 (100.0%) | 2/2 (100.0%) |
| renew | 2/2 (100.0%) | 2/2 (100.0%) |
| reservations | 2/2 (100.0%) | 2/2 (100.0%) |
| return_claim | 1/1 (100.0%) | 1/1 (100.0%) |
| revise | 2/2 (100.0%) | 2/2 (100.0%) |
| routine | 1/1 (100.0%) | 1/1 (100.0%) |
| sales | 1/1 (100.0%) | 1/1 (100.0%) |
| self | 1/1 (100.0%) | 1/1 (100.0%) |
| sent | 2/2 (100.0%) | 2/2 (100.0%) |
| ship | 1/1 (100.0%) | 1/1 (100.0%) |
| shipped | 1/1 (100.0%) | 1/1 (100.0%) |
| software | 2/2 (100.0%) | 2/2 (100.0%) |
| status | 2/2 (100.0%) | 2/2 (100.0%) |
| substitution | 2/2 (100.0%) | 2/2 (100.0%) |
| sudden_damage | 2/2 (100.0%) | 2/2 (100.0%) |
| supportive | 2/2 (100.0%) | 2/2 (100.0%) |
| technical | 1/1 (100.0%) | 1/1 (100.0%) |
| temporary | 1/1 (100.0%) | 0/1 (0.0%) |
| tenant_job | 1/1 (100.0%) | 1/1 (100.0%) |
| theft | 2/2 (100.0%) | 2/2 (100.0%) |
| third_party | 2/2 (100.0%) | 2/2 (100.0%) |
| time | 1/1 (100.0%) | 1/1 (100.0%) |
| travel | 2/2 (100.0%) | 2/2 (100.0%) |
| unavailable | 0/1 (0.0%) | 1/1 (100.0%) |
| unclear | 108/120 (90.0%) | 106/120 (88.3%) |
| uninhabitable | 2/2 (100.0%) | 2/2 (100.0%) |
| unusable | 2/2 (100.0%) | 2/2 (100.0%) |
| vehicle_fault | 1/1 (100.0%) | 1/1 (100.0%) |
| wear | 1/1 (100.0%) | 1/1 (100.0%) |
| withdraw | 5/5 (100.0%) | 5/5 (100.0%) |
| work | 1/2 (50.0%) | 2/2 (100.0%) |
| workmanship | 1/1 (100.0%) | 1/1 (100.0%) |
| wrong_item | 1/1 (100.0%) | 1/1 (100.0%) |
| yes | 1/1 (100.0%) | 1/1 (100.0%) |

These are evaluation-only judgments. The source-specific matched editorial entries and short reasons are recorded in the mixed audit ledger.
