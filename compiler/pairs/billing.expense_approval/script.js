const [{ expense }, { policy }] = await Promise.all([
  tools.get_expense({ expense_id: input.expense_id }),
  tools.get_policy({}),
]);
if (expense.status !== "submitted") return { decision: "already_decided" };

const tooOld = dates.daysBetween(expense.incurred_on, input.today) > policy.max_claim_age_days;
const missingReceipt = expense.amount_cents > policy.receipt_required_over_cents && !expense.has_receipt;
if (tooOld || missingReceipt) {
  await tools.decide_expense({ expense_id: expense.id, decision: "rejected" });
  return { decision: "rejected" };
}
if (expense.amount_cents > policy.expense_limits_cents[expense.category]) {
  await tools.escalate({
    subject_type: "expense", subject_id: expense.id, reason: "over_limit",
    note: "Claim exceeds the category limit; manager approval needed.",
  });
  return { decision: "escalated" };
}
await tools.decide_expense({ expense_id: expense.id, decision: "approved" });
return { decision: "approved" };
