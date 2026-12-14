const [{ rooms }, { maintenance }, { reservations }] = await Promise.all([
  tools.list_rooms({}),
  tools.list_maintenance({ date: input.date }),
  tools.list_reservations({ date: input.date }),
]);

const isFree = (room) =>
  !maintenance.some((m) => m.room_id === room.id) &&
  !reservations.some(
    (r) => r.room_id === room.id && r.status === "booked" && r.start_hour < input.end_hour && input.start_hour < r.end_hour,
  );
const byId = (a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
const candidates = rooms
  .filter((room) => room.capacity >= input.attendees)
  .filter((room) => input.features.every((f) => room.features.includes(f)))
  .filter(isFree)
  .sort((a, b) => a.capacity - b.capacity || a.hourly_rate_cents - b.hourly_rate_cents || byId(a, b));
if (candidates.length === 0) return { decision: "none_available", room_id: "", cost_cents: 0 };

const room = candidates[0];
await tools.create_reservation({
  room_id: room.id, member_id: input.member_id, date: input.date,
  start_hour: input.start_hour, end_hour: input.end_hour, attendees: input.attendees,
});
return { decision: "booked", room_id: room.id, cost_cents: (input.end_hour - input.start_hour) * room.hourly_rate_cents };
