const { invoice } = await tools.get_invoice({ invoice_id: input.invoice_id });
const balance = invoice.amount_cents - invoice.payments.reduce((n, p) => n + p.amount_cents, 0);

if (invoice.status !== "open") {
  await tools.escalate({
    subject_type: "invoice", subject_id: invoice.id, reason: "payment_on_closed_invoice",
    note: `Payment of ${input.amount_cents} cents received on a ${invoice.status} invoice.`,
  });
  return { decision: "escalated", remaining_cents: balance };
}
if (input.amount_cents > balance) {
  await tools.escalate({
    subject_type: "invoice", subject_id: invoice.id, reason: "overpayment",
    note: `Payment of ${input.amount_cents} cents exceeds the balance of ${balance} cents.`,
  });
  return { decision: "escalated", remaining_cents: balance };
}

await tools.record_payment({ invoice_id: invoice.id, amount_cents: input.amount_cents, method: input.method });
if (input.amount_cents === balance) {
  await tools.mark_invoice_paid({ invoice_id: invoice.id });
  return { decision: "paid_in_full", remaining_cents: 0 };
}
return { decision: "partial", remaining_cents: balance - input.amount_cents };
