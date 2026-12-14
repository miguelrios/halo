const { ticket } = await tools.get_ticket({ ticket_id: input.ticket_id });
const routed = await models.classify(JUDGE, {
  state: { ticket_body: ticket.body },
  questions: {
    topic: {
      type: "choice",
      instructions: "Which team should handle this support ticket?",
      criteria: {
        billing: "Invoices, charges, payment.",
        technical: "The product misbehaves.",
        account_access: "Logins, roles, invitations, ownership.",
        sales: "Plans, quotes, demos, buying more.",
      },
    },
  },
});
const { choice: team, confidence } = routed.answers.topic;
if (confidence < 0.6) {
  await tools.escalate_ticket({
    ticket_id: ticket.id, to: "support_lead", reason: "needs_review",
    note: "The ticket could belong to more than one team.",
  });
  return { team: "unassigned", priority: "unset" };
}

const severity = await models.classify(JUDGE, {
  state: { ticket_body: ticket.body },
  questions: {
    outage: {
      type: "bool",
      instructions: "Is the customer reporting that the product is completely unusable for their whole organization right now?",
      criteria: {
        true: "The product is completely unusable for their whole organization right now.",
        false: "Anything less: one user, one feature, a slowdown, or a question.",
      },
    },
  },
});
let priority = "urgent";
if (severity.answers.outage.probability < 0.5) {
  const { account } = await tools.get_account({ account_id: ticket.account_id });
  priority = { enterprise: "high", growth: "normal", starter: "low" }[account.plan];
}

await tools.assign_ticket({ ticket_id: ticket.id, team });
await tools.set_priority({ ticket_id: ticket.id, priority });
return { team, priority };
