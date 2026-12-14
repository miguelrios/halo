const read = await models.classify(JUDGE, {
  state: { message: input.message },
  questions: {
    category: {
      type: "choice",
      instructions: "What is this customer message mainly about?",
      criteria: {
        damaged: "The item arrived broken, defective or damaged.",
        wrong_item: "They received something other than what they ordered.",
        late_delivery: "The order arrived later than promised.",
        other: "Anything else.",
      },
    },
  },
});
const { order } = await tools.get_order({ order_id: input.order_id });
const { choice, confidence } = read.answers.category;
if (confidence < 0.6) {
  await tools.escalate({ order_id: order.id, reason: "needs_review", note: "The message does not say clearly which complaint it is." });
  return { category: "unclear", action: "escalate" };
}

const line = order.items.find((i) => i.id === input.order_item_id);
if (choice === "damaged") {
  await tools.issue_refund({ order_id: order.id, order_item_id: line.id, amount_cents: line.qty * line.unit_price_cents, reason: "damaged" });
  return { category: "damaged", action: "refund" };
}
if (choice === "wrong_item") {
  await tools.create_replacement({ order_item_id: line.id, qty: line.qty });
  return { category: "wrong_item", action: "replacement" };
}
if (choice === "late_delivery") {
  await tools.issue_credit({
    customer_id: order.customer_id, order_id: order.id,
    amount_cents: order.shipping_cents > 0 ? order.shipping_cents : 500, reason: "late_delivery",
  });
  return { category: "late_delivery", action: "credit" };
}
await tools.escalate({ order_id: order.id, reason: "needs_review", note: "Message is not a damage, wrong-item or late-delivery complaint." });
return { category: "other", action: "escalate" };
