# orders.complaint_triage

TEST-ONLY. Claude wrote this script. It must never become an SFT row or a few-shot example.

**Problem: the stock QuickJS oracle can't answer this family's question.** The question is the same oracle gap as
billing.expense_categorize (see its NOTES.md): `category` is a choice over damaged / wrong_item / late_delivery /
other, and `check.classify` raises ValueError on any choice that isn't yes/no/unclear. The dialect needs no change.

The script asks one `choice` question (criteria keys = the four family options) and then calls `get_order`.
Low confidence (< 0.6) is escalated as needs_review and reported as category `unclear`.

Checked with a helper outside the repo whose choice oracle is the one in `worlds/gold/harness.py`. Result: seeds 0-99,
100/100 passes, all 5 cases covered (unclear 7/7). This is not a stock check.py pass.
