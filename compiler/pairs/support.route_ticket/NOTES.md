# support.route_ticket

TEST-ONLY. Claude wrote this script. It must never become an SFT row or a few-shot example.

**Problem: the stock QuickJS oracle can't answer `topic`.** This is the same oracle gap as billing.expense_categorize:
`topic` is a choice over billing / technical / account_access / sales, and `check.classify` refuses any choice that
isn't yes/no/unclear. `outage` is a bool and the stock oracle answers it. The dialect needs no change.

The family declares two questions, so the oracle maps answers by question id. The script must use the ids `topic`
and `outage` exactly. It asks them in two classify calls, because `outage` is only asked once the team is clear. The
solver does the same, and the labels for an unclear item may not carry an outage row. A `topic` confidence below
0.6 escalates to support_lead as needs_review. `outage` with a probability of 0.5 or more makes the priority urgent;
otherwise the priority comes from the account plan.

Checked with a helper outside the repo whose choice oracle is the one in `worlds/gold/harness.py`. Result: seeds 0-99,
100/100 passes, all 16 cases covered (unclear 13/13). This is not a stock check.py pass.
