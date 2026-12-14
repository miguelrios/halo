const { ticket } = await tools.get_ticket({ ticket_id: input.ticket_id });
const read = await models.classify(JUDGE, {
  state: { ticket_body: ticket.body },
  questions: {
    churn: {
      type: "choice",
      instructions: "Is the customer saying they will or may end their subscription or move to another vendor?",
      criteria: {
        yes: "They say they will or may cancel, not renew, or move to another vendor.",
        no: "They do not: ordinary complaints, cancelled meetings or ending a trial of an add-on do not count.",
        unclear: "The text hints at leaving without saying so, and a careful reader could go either way.",
      },
    },
  },
});
const churn = read.answers.churn.choice;
if (churn === "unclear") {
  await tools.escalate_ticket({ ticket_id: ticket.id, to: "support_lead", reason: "needs_review", note: "Unclear whether the customer intends to leave." });
  return { threatens_cancel: false, action: "needs_review" };
}
if (churn === "no") return { threatens_cancel: false, action: "none" };

const [{ account }, { policy }] = await Promise.all([
  tools.get_account({ account_id: ticket.account_id }),
  tools.get_policy({}),
]);
if (account.mrr_cents >= policy.churn_mrr_threshold_cents) {
  await tools.escalate_ticket({ ticket_id: ticket.id, to: "account_manager", reason: "churn_risk", note: "Customer is talking about leaving." });
  return { threatens_cancel: true, action: "escalated" };
}
await tools.add_tag({ ticket_id: ticket.id, tag: "churn_risk" });
return { threatens_cancel: true, action: "tagged" };
