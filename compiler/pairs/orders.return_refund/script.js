const [{ policy }, { order }, { returns }, { refunds }] = await Promise.all([
  tools.get_policy({}),
  tools.get_order({ order_id: input.order_id }),
  tools.list_returns({ order_id: input.order_id }),
  tools.list_refunds({ order_id: input.order_id }),
]);
const line = order.items.find((i) => i.id === input.order_item_id);
const approved = returns.filter((r) => r.order_item_id === line.id && r.status === "approved");
const alreadyRefunded = refunds.some((r) => r.order_item_id === line.id);
if (line.final_sale || approved.length === 0 || alreadyRefunded) return { decision: "denied", amount_cents: 0 };

const ret = approved[0];
if (dates.daysBetween(order.delivered_on, ret.received_on) > policy.return_window_days) return { decision: "denied", amount_cents: 0 };

const gross = ret.qty * line.unit_price_cents;
const amount = ret.condition === "opened" ? gross - Math.floor((gross * policy.restocking_fee_pct) / 100) : gross;
if (amount > policy.approval_limit_cents) {
  await tools.escalate({ order_id: order.id, reason: "over_limit", note: `Refund of ${amount} cents on ${line.id} exceeds the approval limit.` });
  return { decision: "escalated", amount_cents: 0 };
}
await tools.issue_refund({ order_id: order.id, order_item_id: line.id, amount_cents: amount, reason: "return" });
return { decision: "refunded", amount_cents: amount };
