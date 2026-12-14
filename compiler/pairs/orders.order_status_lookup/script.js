const { customer } = await tools.find_customer({ email: input.email });
const { orders } = await tools.list_orders({ customer_id: customer.id });
const latest = orders.reduce((best, o) => (best === null || dates.compare(o.placed_on, best.placed_on) > 0 ? o : best), null);
const { order } = await tools.get_order({ order_id: latest.id });

return {
  order_id: order.id,
  status: order.status,
  total_cents: order.items.reduce((n, i) => n + i.qty * i.unit_price_cents, 0) + order.shipping_cents,
  item_count: order.items.reduce((n, i) => n + i.qty, 0),
};
