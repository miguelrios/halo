const { order } = await tools.get_order({ order_id: input.order_id });
const daysLate = order.delivered_on ? Math.max(0, dates.daysBetween(order.promised_by, order.delivered_on)) : 0;
if (daysLate === 0) return { days_late: 0, credit_cents: 0 };

const [{ credits }, { customer }, { policy }] = await Promise.all([
  tools.list_credits({ customer_id: order.customer_id }),
  tools.get_customer({ customer_id: order.customer_id }),
  tools.get_policy({}),
]);
if (credits.some((c) => c.order_id === order.id && c.reason === "late_delivery")) {
  return { days_late: daysLate, credit_cents: 0 };
}

const perDay = policy.late_credit_cents_per_day * (customer.tier === "gold" ? 2 : 1);
const credit = Math.min(policy.late_credit_cap_cents, daysLate * perDay);
await tools.issue_credit({ customer_id: order.customer_id, order_id: order.id, amount_cents: credit, reason: "late_delivery" });
return { days_late: daysLate, credit_cents: credit };
