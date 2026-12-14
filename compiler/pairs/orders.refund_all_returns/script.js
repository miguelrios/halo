const [{ order }, { returns }, { refunds }] = await Promise.all([
  tools.get_order({ order_id: input.order_id }),
  tools.list_returns({ order_id: input.order_id }),
  tools.list_refunds({ order_id: input.order_id }),
]);

let refundCount = 0;
let totalCents = 0;
for (const line of order.items) {
  if (line.final_sale) continue;
  const returnedQty = returns
    .filter((r) => r.order_item_id === line.id && r.status === "approved")
    .reduce((n, r) => n + r.qty, 0);
  const alreadyRefunded = refunds
    .filter((r) => r.order_item_id === line.id)
    .reduce((n, r) => n + r.amount_cents, 0);
  const owed = Math.min(line.qty, returnedQty) * line.unit_price_cents - alreadyRefunded;
  if (owed <= 0) continue;
  await tools.issue_refund({ order_id: order.id, order_item_id: line.id, amount_cents: owed, reason: "return" });
  refundCount += 1;
  totalCents += owed;
}
return { refund_count: refundCount, total_refund_cents: totalCents };
