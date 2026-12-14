const { order } = await tools.get_order({ order_id: input.order_id });
if (order.status === "cancelled") return { decision: "already_cancelled", refund_cents: 0 };
if (order.status !== "paid") return { decision: "too_late", refund_cents: 0 };

const total = order.items.reduce((n, i) => n + i.qty * i.unit_price_cents, 0) + order.shipping_cents;
await tools.cancel_order({ order_id: order.id });
await tools.issue_refund({ order_id: order.id, amount_cents: total, reason: "cancellation" });
return { decision: "cancelled", refund_cents: total };
