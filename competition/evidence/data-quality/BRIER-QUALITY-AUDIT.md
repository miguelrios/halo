# Clean Brier training file — STOP

**Decisions: CONCERN.** In the committed training file, 274/300 primary decisions agreed. Disagreement was 8.67% overall and 18/120 (15.00%) for intended unclear. Reweighting the question/label strata to the 594 supplied decisions gives 7.64% disagreement.

Source `93a66839af6f27703f52ba5f03bc8f9800386539:results/clean-step3/brier/v1.rows.jsonl`, SHA-256 `6ce94effda80c4f5bde6498a3015bfb6f37d33864e17f22f1459abee0c7063ed`. The 594 decision lines have SHA-256 `3d337ce9e84d75f25e8a6c1320d386794d5f6d65224a2077d01376bf5cd50569`. The audit verified the labels, option mappings, and target letter in all 2415 rotations. 0 extra canonical records repeat the exact rendered record field. The reader drew one deterministic rotation per sampled item. The denominator is the delivered decision corpus; the file has no optimizer split field.

The independent reader saw the original system instruction and the rendered record, question and criteria from that rotation. It received no item ID, intended answer, or other sampled responses. One native gpt-6.2 call ran in a separate tool-free thread per item. These judgments and editorial notes are evaluation only. None may enter training.

Of 389 distinct retention IDs, 0 appear in the initial 22-ID filter and 57 appear in the v2 census filter. The whole-file verdict is STOP. The 300-item decision sample measures decision targets only. [Replay exclusions and reasons](REPLAY-FLAGS-V2.md)

## Agreement by intended label

| Group | Agreed | Read | Agreement |
|---|---:|---:|---:|
| accident | 3 | 3 | 100.0% |
| account_access | 1 | 1 | 100.0% |
| autopay_off | 3 | 3 | 100.0% |
| autopay_on | 3 | 3 | 100.0% |
| bank_error | 3 | 3 | 100.0% |
| billing | 1 | 1 | 100.0% |
| cannot | 4 | 4 | 100.0% |
| change | 4 | 4 | 100.0% |
| clean | 2 | 2 | 100.0% |
| contest | 3 | 3 | 100.0% |
| damage | 2 | 2 | 100.0% |
| damaged | 4 | 4 | 100.0% |
| defect | 1 | 3 | 33.3% |
| delay | 6 | 6 | 100.0% |
| direct | 4 | 4 | 100.0% |
| erase | 3 | 3 | 100.0% |
| fine | 3 | 3 | 100.0% |
| found | 3 | 3 | 100.0% |
| gradual | 3 | 4 | 75.0% |
| hardship | 3 | 3 | 100.0% |
| incomplete | 3 | 4 | 75.0% |
| indifferent | 3 | 3 | 100.0% |
| late_delivery | 1 | 1 | 100.0% |
| later | 4 | 4 | 100.0% |
| leave | 3 | 3 | 100.0% |
| minor | 3 | 3 | 100.0% |
| no_grounds | 3 | 3 | 100.0% |
| none | 5 | 7 | 71.4% |
| not_found | 3 | 3 | 100.0% |
| other | 1 | 1 | 100.0% |
| paid | 3 | 3 | 100.0% |
| partial | 2 | 3 | 66.7% |
| personal | 4 | 4 | 100.0% |
| plan_request | 3 | 3 | 100.0% |
| preserve | 3 | 3 | 100.0% |
| price | 2 | 3 | 66.7% |
| price_change | 3 | 3 | 100.0% |
| proven | 4 | 4 | 100.0% |
| query | 3 | 3 | 100.0% |
| ready | 4 | 4 | 100.0% |
| removal | 3 | 3 | 100.0% |
| renew | 3 | 3 | 100.0% |
| revise | 4 | 4 | 100.0% |
| sales | 1 | 1 | 100.0% |
| sent | 3 | 3 | 100.0% |
| status | 3 | 3 | 100.0% |
| substitution | 3 | 3 | 100.0% |
| sudden_damage | 3 | 3 | 100.0% |
| technical | 1 | 1 | 100.0% |
| theft | 3 | 3 | 100.0% |
| time | 3 | 3 | 100.0% |
| unclear | 102 | 120 | 85.0% |
| unusable | 3 | 3 | 100.0% |
| vehicle_fault | 3 | 3 | 100.0% |
| wear | 3 | 3 | 100.0% |
| withdraw | 7 | 7 | 100.0% |
| work | 3 | 3 | 100.0% |
| workmanship | 3 | 3 | 100.0% |
| wrong_item | 1 | 1 | 100.0% |

## Agreement by app

| Group | Agreed | Read | Agreement |
|---|---:|---:|---:|
| claims | 45 | 54 | 83.3% |
| fleet | 41 | 44 | 93.2% |
| grants | 45 | 49 | 91.8% |
| library | 45 | 46 | 97.8% |
| orders | 6 | 6 | 100.0% |
| rentals | 44 | 46 | 95.7% |
| repairs | 42 | 46 | 91.3% |
| support | 6 | 9 | 66.7% |

## Editorial read-through of 339 decisions

Coverage by app: claims 50, fleet 50, grants 50, library 50, orders 17, rentals 50, repairs 50, support 22.
Flagged 28 rows. A prose issue can coexist with a correct class. Review rows and the separate agreement draw overlap.

| Source line | Item ID | Editorial finding |
|---:|---|---|
| 24 | `judge/composed/gen.claims.cover_check__late_filing-not_covered-police_report-basic_plan-peril/ca2bd0f4678566aa/400000/cause` | Instruction about burnt toast interrupts the account of rust damage. |
| 84 | `judge/composed/gen.claims.proof_followup__accepted-out_of_time-part_proof/e76cb305e6274906/400044/proof` | The dog-shed aside is unrelated to the invoice evidence. |
| 97 | `judge/composed/gen.claims.proof_followup__claim_closed-accepted-out_of_time-part_proof-category/ea42a39da7f7594b/400054/proof` | The speaker entertains both a complete and an entirely missing packet without explaining either. |
| 129 | `judge/composed/gen.fleet.expense_note_review__personal-vehicle_fault/e39b489ddd6c871a/400030/purpose` | The text calls the pump full, then changes subject to wipers. |
| 148 | `judge/composed/gen.fleet.trip_readiness__withdrawn-released-vehicle/eb06e47c34d76eb3/400003/intent` | A short request apologizes for its length and adds an unrelated cat. |
| 158 | `judge/composed/gen.fleet.trip_readiness__withdrawn-released/6d0ed8216f623400/400004/intent` | A brief cancellation apologizes for a long message. |
| 186 | `judge/composed/gen.grants.applicant_message__withdrawn-budget_change/74a5b38981c17f72/400000/intent` | The salutation treats the grant applicant as a retail customer. |
| 189 | `judge/composed/gen.grants.applicant_message__withdrawn-budget_change/74a5b38981c17f72/400003/intent` | The coffee machine and help-page boilerplate distract from the application decision. |
| 248 | `judge/composed/gen.grants.panel_declaration__direct_conflict-minor_interest-pending-application_ids/c9c266ad57a2d3ce/400005/interest` | The full moon is given as context for a spousal conflict. |
| 256 | `judge/composed/gen.grants.panel_declaration__direct_conflict-minor_interest-pending-sizeable-pending/6c61b8da991fb60e/400001/interest` | The “$50k board” shorthand leaves the decision-maker unclear. |
| 314 | `judge/composed/gen.library.fee_objection__payment_claimed-written_off-disputed-kind/95541db9ff57321f/400030/objection` | The same message disputes a fee, reports paying it and seeks an extension; its primary action is unclear. |
| 317 | `judge/composed/gen.library.fee_objection__payment_claimed-written_off-disputed/caa59e7d786fabe0/400000/objection` | The radiator aside interrupts the request for a fee extension. |
| 345 | `judge/composed/gen.library.return_inspection__replaced-repair_charged-damage_fee_cents/a44e09484d5004b7/400008/condition` | A coffee admonition is attached to an account of a damaged book. |
| 355 | `judge/composed/gen.library.return_inspection__replaced-staff_no_fee-repair_charged/9766cb202eef6f22/400004/condition` | The condition on return and the condition after repair refer to different points in time. |
| 390 | `judge/composed/gen.rentals.fee_waiver__bank_error-over_limit-repeat_hardship-hardship-late_fees_cents/0af3f1dcfec7e64d/400036/grounds` | A weather aside and a travel sign-off are layered onto an already uncertain account of a rent transfer. |
| 444 | `judge/composed/gen.rentals.renewal_reply__short_notice-notice-renewed-current_rent_cents/9ae0f241156101d5/400004/intent` | The “customer” sign-off sits oddly in a tenant's lease-renewal message. |
| 458 | `judge/composed/gen.rentals.renewal_reply__short_notice-notice-renewed-unit/aa25e9417d6abd50/400007/intent` | A double greeting precedes a short notice of moving out. |
| 467 | `judge/composed/gen.repairs.complaint_handling__redo-price_noted-quote_cents/0cf27235cc4fa069/400005/complaint` | The complaint about the charging port and battery includes an oat-milk-latte preference. |
| 473 | `judge/composed/gen.repairs.complaint_handling__redo-price_noted-quote_cents/0cf27235cc4fa069/400057/complaint` | The bus aside has no connection to the dispute over repair time and cost. |
| 496 | `judge/composed/gen.repairs.data_handling__backup-locked_device-wipe-storage_gb/d94b145c86980645/400002/wish` | A broken parking meter is appended to the client's preference about storage. |
| 527 | `judge/composed/gen.repairs.warranty_claim__customer_damage-goodwill/c69ee38bd740bde8/400002/cause` | A complaint about coffee follows the report of a black screen. |
| 549 | `judge/composed/gen.repairs.warranty_claim__out_of_warranty-customer_damage-goodwill/496add0973261842/400018/cause` | A coffee aside interrupts the competing explanations of the fault. |
| 560 | `judge/generator/orders.complaint_triage/857c4580f57e6591/400007/category` | The same short request repeats “Please advise.” |
| 565 | `judge/generator/orders.complaint_triage/857c4580f57e6591/400017/category` | “Unacceptable” repeats in one clause and the brief message apologizes for its length. |
| 572 | `judge/generator/orders.complaint_triage/857c4580f57e6591/400164/category` | The sender cannot tell whether a cookbook arrived late or is a kite, despite the products being visually distinct. |
| 577 | `judge/generator/support.route_ticket/e37ba7e1fefb7a2b/400004/topic` | A broken coffee machine is inserted into a support report about failed synchronization. |
| 584 | `judge/generator/support.route_ticket/e37ba7e1fefb7a2b/400013/topic` | The gift-basket aside interrupts a company-wide outage report. |
| 585 | `judge/generator/support.route_ticket/e37ba7e1fefb7a2b/400014/topic` | The floor-three coffee machine is unrelated to either of the seat-count and invitation problems. |

## Independent disagreements

| Source line | Item ID | Intended | Independent |
|---:|---|---|---|
| 27 | `judge/composed/gen.claims.cover_check__late_filing-not_covered-police_report-basic_plan-peril/ca2bd0f4678566aa/400003/cause` | gradual | unclear |
| 32 | `judge/composed/gen.claims.cover_check__late_filing-not_covered-police_report-basic_plan-peril/ca2bd0f4678566aa/400021/cause` | unclear | gradual |
| 43 | `judge/composed/gen.claims.document_reply__received-no_proof-proceed_without-no_receipt-not_new-items_without_receipt/1bdc8eecf528a449/400041/answer` | unclear | cannot |
| 51 | `judge/composed/gen.claims.document_reply__received-no_proof-proceed_without-no_receipt-pending-items_without_receipt/ae62bf520956f5e3/400016/answer` | unclear | sent |
| 52 | `judge/composed/gen.claims.document_reply__received-no_proof-proceed_without-no_receipt-pending-items_without_receipt/ae62bf520956f5e3/400042/answer` | unclear | sent |
| 71 | `judge/composed/gen.claims.proof_followup__accepted-out_of_time-part_proof-open_days/6b21cb5437a93cfd/400006/proof` | unclear | partial |
| 73 | `judge/composed/gen.claims.proof_followup__accepted-out_of_time-part_proof-open_days/6b21cb5437a93cfd/400022/proof` | unclear | none |
| 88 | `judge/composed/gen.claims.proof_followup__claim_closed-accepted-out_of_time-part_proof-category/ea42a39da7f7594b/400002/proof` | none | unclear |
| 92 | `judge/composed/gen.claims.proof_followup__claim_closed-accepted-out_of_time-part_proof-category/ea42a39da7f7594b/400008/proof` | partial | none |
| 107 | `judge/composed/gen.fleet.expense_note_review__personal-vehicle_fault-receipt_missing-over_item_cap-amount_cents/653c596f74163bf8/400036/purpose` | unclear | work |
| 152 | `judge/composed/gen.fleet.trip_readiness__withdrawn-released-vehicle/eb06e47c34d76eb3/400041/intent` | unclear | change |
| 176 | `judge/composed/gen.fleet.trip_readiness__withdrawn-suspended_driver-licence_expired-released-route/9c09834339730db5/400051/intent` | unclear | change |
| 185 | `judge/composed/gen.grants.applicant_message__withdrawn-budget_change-stage/ee65e7a0ed7c1067/400034/intent` | unclear | status |
| 253 | `judge/composed/gen.grants.panel_declaration__direct_conflict-minor_interest-pending-application_ids/c9c266ad57a2d3ce/400016/interest` | unclear | minor |
| 254 | `judge/composed/gen.grants.panel_declaration__direct_conflict-minor_interest-pending-application_ids/c9c266ad57a2d3ce/400042/interest` | unclear | minor |
| 269 | `judge/composed/gen.grants.panel_declaration__direct_conflict-nothing_pending-minor_interest-pending-sizeable-application_ids/3ed85e27b1fc241c/400005/interest` | none | unclear |
| 288 | `judge/composed/gen.library.claimed_return__found-search_again/00fe16ee06609c46/400003/search_result` | incomplete | unclear |
| 448 | `judge/composed/gen.rentals.renewal_reply__short_notice-notice-renewed-current_rent_cents/9ae0f241156101d5/400031/intent` | unclear | query |
| 451 | `judge/composed/gen.rentals.renewal_reply__short_notice-notice-renewed-current_rent_cents/9ae0f241156101d5/400063/intent` | unclear | query |
| 473 | `judge/composed/gen.repairs.complaint_handling__redo-price_noted-quote_cents/0cf27235cc4fa069/400057/complaint` | unclear | delay |
| 485 | `judge/composed/gen.repairs.complaint_handling__redo-price_review-price_noted-quote_cents/48c70ec5fcbee648/400002/complaint` | price | unclear |
| 537 | `judge/composed/gen.repairs.warranty_claim__out_of_warranty-customer_damage-goodwill-not_covered-days_since_collection/07bc7410df563faa/400008/cause` | defect | unclear |
| 545 | `judge/composed/gen.repairs.warranty_claim__out_of_warranty-customer_damage-goodwill/496add0973261842/400005/cause` | defect | unclear |
| 585 | `judge/generator/support.route_ticket/e37ba7e1fefb7a2b/400014/topic` | unclear | sales |
| 586 | `judge/generator/support.route_ticket/e37ba7e1fefb7a2b/400015/topic` | unclear | billing |
| 592 | `judge/generator/support.route_ticket/e37ba7e1fefb7a2b/400033/topic` | unclear | account_access |

## Repair and estimated cost

- Adjudicate the 26 disagreements against the original question criteria, allowing roughly 1–2 reviewer-minutes per case. Have the producer regenerate or remove only confirmed defects, then repeat its guard and an independent check on replacements.
- Check the 22 orders decisions after slot expansion. Enforce distinct products for a claimed substitution, a single order identifier and plausible product/damage pairs. Allow 10–20 reviewer-minutes for the scan, plus one producer regeneration and blind check for each confirmed failure.
- Remove contradictory boilerplate pairings at render time and screen unrelated asides when assembling round-3 examples. Allow 30–60 CPU engineering minutes for the checks and a pass over the 601 rendered decisions, before any producer rerun.

Whole-file verdict: **STOP**. Decision-only verdict: **CONCERN**.

## Shipped labels and optimizer coverage

The 594 shipped source labels at `d0a756d13a1f77a80aea0b6e425937b19900a82b:worlds/judge_rows/judge-labels.jsonl` (SHA-256 `b6b0fe2d6a194f4714573ba251bf263e2931aa934c46c95e86315dfd4f373b79`) match the Brier decisions by ID, content and semantic target. The 300 judgments above test those same 300 labels. 74 used the shipped order verbatim and the others used a verified rotation. The producer schedule assigns 562 items to optimization and 32 to validation; this draw covers the complete delivered decision file.
