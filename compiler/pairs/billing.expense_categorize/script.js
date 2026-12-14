const { expense } = await tools.get_expense({ expense_id: input.expense_id });
const read = await models.classify(JUDGE, {
  state: { description: expense.description },
  questions: {
    category: {
      type: "choice",
      instructions: "Which expense category does this expense description belong to?",
      criteria: {
        travel: "Transport, lodging, mileage and fees of a business trip.",
        meals: "Food and drink.",
        software: "Software licenses and subscriptions.",
        office: "Office supplies and desk equipment.",
        other: "Anything that fits none of the other categories.",
      },
    },
  },
});
const { choice, confidence } = read.answers.category;
if (confidence < 0.6) {
  await tools.escalate({
    subject_type: "expense", subject_id: expense.id, reason: "needs_review",
    note: "The description fits more than one category.",
  });
  return { category: "unclear", decision: "escalated" };
}

await tools.set_expense_category({ expense_id: expense.id, category: choice });
if (choice === "other") {
  await tools.escalate({ subject_type: "expense", subject_id: expense.id, reason: "needs_review", note: "Does not fit a standard category." });
  return { category: "other", decision: "escalated" };
}
const { policy } = await tools.get_policy({});
if (expense.amount_cents > policy.expense_limits_cents[choice]) {
  await tools.escalate({ subject_type: "expense", subject_id: expense.id, reason: "over_limit", note: `Over the ${choice} limit.` });
  return { category: choice, decision: "escalated" };
}
await tools.decide_expense({ expense_id: expense.id, decision: "approved" });
return { category: choice, decision: "approved" };
