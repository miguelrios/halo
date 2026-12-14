const [{ maintenance }, { reservations }, { room }] = await Promise.all([
  tools.list_maintenance({ date: input.date }),
  tools.list_reservations({ date: input.date, room_id: input.room_id }),
  tools.get_room({ room_id: input.room_id }),
]);
if (maintenance.some((m) => m.room_id === input.room_id)) return { decision: "room_closed", cost_cents: 0 };

const overlaps = reservations.some(
  (r) => r.room_id === input.room_id && r.status === "booked" && r.start_hour < input.end_hour && input.start_hour < r.end_hour,
);
if (overlaps) return { decision: "conflict", cost_cents: 0 };

await tools.create_reservation({
  room_id: input.room_id, member_id: input.member_id, date: input.date,
  start_hour: input.start_hour, end_hour: input.end_hour, attendees: input.attendees,
});
return { decision: "booked", cost_cents: (input.end_hour - input.start_hour) * room.hourly_rate_cents };
