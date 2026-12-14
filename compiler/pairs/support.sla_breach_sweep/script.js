const [{ sla_days: slaDays }, { tickets }] = await Promise.all([
  tools.get_sla_policy({}),
  tools.list_tickets({ status: "open", team: input.team }),
]);
const RAISE = { low: "normal", normal: "high", high: "urgent", urgent: "urgent" };

const breached = tickets.filter(
  (t) => t.status === "open" && t.team === input.team && !t.tags.includes("sla_breach") &&
    dates.daysBetween(t.created_on, input.today) > slaDays[t.priority],
);

for (const t of breached) {
  await tools.add_tag({ ticket_id: t.id, tag: "sla_breach" });
  if (t.priority !== "urgent") await tools.set_priority({ ticket_id: t.id, priority: RAISE[t.priority] });
}
return { breached_ids: breached.map((t) => t.id), count: breached.length };
