const [{ stale_days: staleDays }, { tickets }] = await Promise.all([
  tools.get_sla_policy({}),
  tools.list_tickets({ status: "pending_customer", team: input.team }),
]);
const stale = tickets.filter(
  (t) => t.status === "pending_customer" && t.team === input.team && dates.daysBetween(t.last_customer_reply_on, input.today) > staleDays,
);

const accountIds = stale.map((t) => t.account_id).filter((id, i, ids) => ids.indexOf(id) === i);
const accounts = await Promise.all(accountIds.map(async (id) => {
  const { account } = await tools.get_account({ account_id: id });
  return account;
}));
const enterprise = accounts.filter((a) => a.plan === "enterprise").map((a) => a.id);
const exempt = (t) => t.tags.includes("hold") || enterprise.includes(t.account_id);
const toClose = stale.filter((t) => !exempt(t));

for (const t of toClose) {
  await tools.close_ticket({ ticket_id: t.id });
  await tools.add_note({ ticket_id: t.id, body: `Closed automatically: no customer reply for more than ${staleDays} days.` });
}
return { closed_ids: toClose.map((t) => t.id), skipped_count: stale.length - toClose.length };
