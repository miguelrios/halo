const [{ policy }, { invoices }, { payments }, { reminders }] = await Promise.all([
  tools.get_policy({}),
  tools.list_invoices({ client_id: input.client_id }),
  tools.list_payments({ client_id: input.client_id }),
  tools.list_reminders({ client_id: input.client_id }),
]);

const recentlyReminded = (invoiceId) =>
  reminders.some((r) => r.invoice_id === invoiceId && dates.daysBetween(r.sent_on, input.today) < policy.reminder_gap_days);
const due = invoices
  .filter((inv) => inv.status === "open")
  .filter((inv) => dates.daysBetween(inv.due_on, input.today) > policy.grace_days)
  .filter((inv) => !recentlyReminded(inv.id))
  .map((inv) => {
    const balance = inv.amount_cents - payments.filter((p) => p.invoice_id === inv.id).reduce((n, p) => n + p.amount_cents, 0);
    return { invoice_id: inv.id, balance };
  });

for (const d of due) {
  await tools.send_reminder({
    invoice_id: d.invoice_id,
    body: `Invoice ${d.invoice_id} is past due. Outstanding balance: ${(d.balance / 100).toFixed(2)}. Please arrange payment.`,
  });
}
return { reminder_count: due.length, reminded_balance_cents: due.reduce((n, d) => n + d.balance, 0) };
