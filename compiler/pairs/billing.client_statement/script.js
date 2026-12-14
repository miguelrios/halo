const { client } = await tools.find_client({ name: input.client_name });
const [{ invoices }, { payments }] = await Promise.all([
  tools.list_invoices({ client_id: client.id }),
  tools.list_payments({ client_id: client.id }),
]);

const open = invoices.filter((i) => i.status === "open");
const paidOn = (id) => payments.filter((p) => p.invoice_id === id).reduce((n, p) => n + p.amount_cents, 0);
const outstanding = open.reduce((n, i) => n + i.amount_cents - paidOn(i.id), 0);
const overdue = open.filter((i) => dates.compare(i.due_on, input.today) < 0);
const oldest = overdue.reduce((best, i) => (best === null || dates.compare(i.due_on, best.due_on) < 0 ? i : best), null);

return {
  outstanding_cents: outstanding,
  overdue_count: overdue.length,
  oldest_overdue_invoice_id: oldest === null ? "none" : oldest.id,
};
