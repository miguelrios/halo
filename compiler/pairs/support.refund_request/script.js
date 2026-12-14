const { ticket } = await tools.get_ticket({ ticket_id: input.ticket_id });
const [{ account }, { invoices }, { credit_notes: creditNotes }, { policy }] = await Promise.all([
  tools.get_account({ account_id: ticket.account_id }),
  tools.list_invoices({ account_id: ticket.account_id }),
  tools.list_credit_notes({ account_id: ticket.account_id }),
  tools.get_policy({}),
]);
const invoice = invoices.reduce((best, i) => (best === null || dates.compare(i.issued_on, best.issued_on) > 0 ? i : best), null);

const credited = creditNotes.some((c) => c.invoice_id === invoice.id);
const tooOld = dates.daysBetween(invoice.issued_on, input.today) > policy.refund_window_days;
if (credited || tooOld) {
  await tools.add_tag({ ticket_id: ticket.id, tag: "refund_denied" });
  return { decision: "denied", invoice_id: invoice.id, amount_cents: 0 };
}
if (account.plan === "enterprise" || invoice.amount_cents > policy.refund_limit_cents) {
  await tools.escalate_ticket({
    ticket_id: ticket.id, to: "finance", reason: "outside_policy",
    note: `Refund of invoice ${invoice.id} needs finance approval.`,
  });
  return { decision: "escalated", invoice_id: invoice.id, amount_cents: 0 };
}
await tools.create_credit_note({ account_id: account.id, invoice_id: invoice.id, amount_cents: invoice.amount_cents });
return { decision: "credited", invoice_id: invoice.id, amount_cents: invoice.amount_cents };
