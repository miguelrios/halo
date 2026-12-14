## emit · deepseek-ai/DeepSeek-V4.1-Flash-1017 · seed 0 · n=1/family

| split | family | scored | success | gen. errors | invalid | calls / solved | tokens / solved | s / solved | calls amortized | tokens amortized | run-only calls | run-only tokens | unseen pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | **all** | 4 | 100.0% | 0 | 0 | 2.0 | 508 | 1.09 | 2.0 | 508 | 1.0 | 308 | 83.3% |
| dev | billing.expense_categorize | 1 | 100.0% | 0 | 0 | 2.0 | 369 | 1.38 | 2.0 | 369 | 1.0 | 169 | 100.0% |
| dev | bookings.request_from_email | 1 | 100.0% | 0 | 0 | 3.0 | 1033 | 1.90 | 3.0 | 1033 | 2.0 | 833 | 66.7% |
| dev | orders.late_delivery_credit | 1 | 100.0% | 0 | 0 | 1.0 | 200 | 0.04 | 1.0 | 200 | 0.0 | 0 | 100.0% |
| dev | support.churn_risk | 1 | 100.0% | 0 | 0 | 2.0 | 432 | 1.05 | 2.0 | 432 | 1.0 | 232 | 66.7% |
| train | **all** | 20 | 100.0% | 0 | 0 | 1.1 | 232 | 0.48 | 1.1 | 232 | 0.1 | 32 | 98.3% |
| train | billing.apply_payment | 1 | 100.0% | 0 | 0 | 1.0 | 200 | 0.23 | 1.0 | 200 | 0.0 | 0 | 100.0% |
| train | billing.client_statement | 1 | 100.0% | 0 | 0 | 1.0 | 200 | 0.09 | 1.0 | 200 | 0.0 | 0 | 100.0% |
| train | billing.expense_approval | 1 | 100.0% | 0 | 0 | 1.0 | 200 | 0.25 | 1.0 | 200 | 0.0 | 0 | 100.0% |
| train | billing.late_fees | 1 | 100.0% | 0 | 0 | 1.0 | 200 | 0.60 | 1.0 | 200 | 0.0 | 0 | 100.0% |
| train | billing.overdue_reminders | 1 | 100.0% | 0 | 0 | 1.0 | 200 | 0.26 | 1.0 | 200 | 0.0 | 0 | 100.0% |
| train | bookings.book_room | 1 | 100.0% | 0 | 0 | 1.0 | 200 | 0.19 | 1.0 | 200 | 0.0 | 0 | 100.0% |
| train | bookings.cancel_with_fee | 1 | 100.0% | 0 | 0 | 1.0 | 200 | 0.39 | 1.0 | 200 | 0.0 | 0 | 100.0% |
| train | bookings.find_and_book | 1 | 100.0% | 0 | 0 | 1.0 | 200 | 0.28 | 1.0 | 200 | 0.0 | 0 | 100.0% |
| train | bookings.maintenance_closure | 1 | 100.0% | 0 | 0 | 1.0 | 200 | 0.66 | 1.0 | 200 | 0.0 | 0 | 100.0% |
| train | bookings.reschedule | 1 | 100.0% | 0 | 0 | 1.0 | 200 | 0.30 | 1.0 | 200 | 0.0 | 0 | 100.0% |
| train | orders.cancel_unshipped | 1 | 100.0% | 0 | 0 | 1.0 | 200 | 0.31 | 1.0 | 200 | 0.0 | 0 | 100.0% |
| train | orders.complaint_triage | 1 | 100.0% | 0 | 0 | 2.0 | 410 | 1.29 | 2.0 | 410 | 1.0 | 210 | 66.7% |
| train | orders.order_status_lookup | 1 | 100.0% | 0 | 0 | 1.0 | 200 | 0.12 | 1.0 | 200 | 0.0 | 0 | 100.0% |
| train | orders.refund_all_returns | 1 | 100.0% | 0 | 0 | 1.0 | 200 | 0.21 | 1.0 | 200 | 0.0 | 0 | 100.0% |
| train | orders.return_refund | 1 | 100.0% | 0 | 0 | 1.0 | 200 | 0.25 | 1.0 | 200 | 0.0 | 0 | 100.0% |
| train | support.close_stale | 1 | 100.0% | 0 | 0 | 1.0 | 200 | 0.38 | 1.0 | 200 | 0.0 | 0 | 100.0% |
| train | support.refund_request | 1 | 100.0% | 0 | 0 | 1.0 | 200 | 0.23 | 1.0 | 200 | 0.0 | 0 | 100.0% |
| train | support.route_ticket | 1 | 100.0% | 0 | 0 | 3.0 | 640 | 2.99 | 3.0 | 640 | 2.0 | 440 | 100.0% |
| train | support.sla_breach_sweep | 1 | 100.0% | 0 | 0 | 1.0 | 200 | 0.35 | 1.0 | 200 | 0.0 | 0 | 100.0% |
| train | support.update_contact | 1 | 100.0% | 0 | 0 | 1.0 | 200 | 0.17 | 1.0 | 200 | 0.0 | 0 | 100.0% |

Failed episodes, on the target world: (a) what they left in the world, (b) when they were caught (before any tool call: unparseable, invalid or cut off; react: no tool call). (c) Ambiguous items, whose expected action is a hand-over. The judge here is text-match (uncalibrated, confidence always 1.0), so a confidence gate never fires: (c) measures the gate convention together with the model.

| split | family | failed | wrong/partial writes | right writes, wrong output | no writes | before any tool call | after tool calls | after writes | ambiguous | handed over | wrong action | no action |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | **all** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| dev | billing.expense_categorize | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| dev | bookings.request_from_email | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| dev | orders.late_delivery_credit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| dev | support.churn_risk | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | **all** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | billing.apply_payment | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | billing.client_statement | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | billing.expense_approval | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | billing.late_fees | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | billing.overdue_reminders | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | bookings.book_room | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | bookings.cancel_with_fee | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | bookings.find_and_book | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | bookings.maintenance_closure | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | bookings.reschedule | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | orders.cancel_unshipped | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | orders.complaint_triage | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | orders.order_status_lookup | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | orders.refund_all_returns | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | orders.return_refund | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | support.close_stale | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | support.refund_request | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | support.route_ticket | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | support.sla_breach_sweep | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train | support.update_contact | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
