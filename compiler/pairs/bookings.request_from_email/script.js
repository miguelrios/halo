const { attendees, start_hour, hours } = await tools.extract_fields({
  text: input.message,
  fields: { attendees: "integer", start_hour: "integer", hours: "integer" },
});
const end_hour = start_hour + hours;

const read = await models.classify(JUDGE, {
  state: { message: input.message },
  questions: {
    video: {
      type: "bool",
      instructions: "Does this request need video-conferencing equipment in the room (some participants join remotely or by video call)?",
      criteria: {
        true: "Someone joins remotely or by video call.",
        false: "Everyone attends in person; other wishes in the message are not requirements.",
      },
    },
  },
});
const p = read.answers.video.probability;
if (p > 0.25 && p < 0.75) {
  await tools.escalate({
    member_id: input.member_id, reason: "needs_review",
    note: "The request does not say clearly whether video equipment is needed.",
  });
  return { decision: "needs_review", room_id: "", start_hour, end_hour, attendees };
}
const features = p >= 0.5 ? ["video"] : [];

const [{ rooms }, { maintenance }, { reservations }] = await Promise.all([
  tools.list_rooms({}),
  tools.list_maintenance({ date: input.date }),
  tools.list_reservations({ date: input.date }),
]);
const isFree = (room) =>
  !maintenance.some((m) => m.room_id === room.id) &&
  !reservations.some((r) => r.room_id === room.id && r.status === "booked" && r.start_hour < end_hour && start_hour < r.end_hour);
const byId = (a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
const candidates = rooms
  .filter((room) => room.capacity >= attendees)
  .filter((room) => features.every((f) => room.features.includes(f)))
  .filter(isFree)
  .sort((a, b) => a.capacity - b.capacity || a.hourly_rate_cents - b.hourly_rate_cents || byId(a, b));
if (candidates.length === 0) return { decision: "none_available", room_id: "", start_hour, end_hour, attendees };

const room = candidates[0];
await tools.create_reservation({
  room_id: room.id, member_id: input.member_id, date: input.date, start_hour, end_hour, attendees,
});
return { decision: "booked", room_id: room.id, start_hour, end_hour, attendees };
