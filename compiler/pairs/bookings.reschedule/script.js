const { reservation } = await tools.get_reservation({ reservation_id: input.reservation_id });
if (reservation.status !== "booked") return { decision: "not_active" };

const [{ maintenance }, { reservations }] = await Promise.all([
  tools.list_maintenance({ date: input.new_date }),
  tools.list_reservations({ date: input.new_date, room_id: reservation.room_id }),
]);
const closed = maintenance.some((m) => m.room_id === reservation.room_id);
const clash = reservations.some(
  (r) => r.id !== reservation.id && r.room_id === reservation.room_id && r.status === "booked" &&
    r.start_hour < input.new_end_hour && input.new_start_hour < r.end_hour,
);
if (closed || clash) return { decision: "conflict" };

await tools.move_reservation({
  reservation_id: reservation.id, date: input.new_date, start_hour: input.new_start_hour, end_hour: input.new_end_hour,
});
return { decision: "moved" };
