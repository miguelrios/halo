const { client } = await tools.get_client({ client_id: input.client_id });
if (client.fee_waiver) return { fee_count: 0, total_fee_cents: 0 };

const [{ policy }, { invoices }, { payments }, { fees }] = await Promise.all([
  tools.get_policy({}),
  tools.list_invoices({ client_id: client.id }),
  tools.list_payments({ client_id: client.id }),
  tools.list_fees({ client_id: client.id }),
]);
const sumFor = (rows, invoiceId) => rows.filter((r) => r.invoice_id === invoiceId).reduce((n, r) => n + r.amount_cents, 0);

const charges = invoices
  .filter((inv) => inv.status === "open")
  .map((inv) => {
    const periods = Math.floor(dates.daysBetween(inv.due_on, input.today) / 30);
    const balance = inv.amount_cents - sumFor(payments, inv.id);
    const owed = Math.min(policy.late_fee_cap_cents, Math.floor((balance * policy.late_fee_pct * periods) / 100));
    return { invoice_id: inv.id, amount_cents: owed - sumFor(fees, inv.id), period: periods };
  })
  .filter((c) => c.period >= 1 && c.amount_cents > 0);

for (const c of charges) {
  await tools.add_late_fee({ invoice_id: c.invoice_id, amount_cents: c.amount_cents, period: c.period });
}
return { fee_count: charges.length, total_fee_cents: charges.reduce((n, c) => n + c.amount_cents, 0) };
