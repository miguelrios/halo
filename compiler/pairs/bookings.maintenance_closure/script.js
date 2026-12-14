const [{ maintenance }, { reservations }] = await Promise.all([
  tools.list_maintenance({ date: input.date }),
  tools.list_reservations({ date: input.date, room_id: input.room_id }),
]);
if (!maintenance.some((m) => m.room_id === input.room_id)) {
  await tools.add_maintenance({ room_id: input.room_id, date: input.date, note: input.reason });
}

const affected = reservations.filter((r) => r.room_id === input.room_id && r.status === "booked");
for (const r of affected) {
  await tools.cancel_reservation({ reservation_id: r.id });
  await tools.send_notice({
    member_id: r.member_id,
    subject: "Reservation cancelled",
    body: `Your reservation ${r.id} on ${input.date} was cancelled because the room is closed for ${input.reason}.`,
  });
}
return { cancelled_count: affected.length, cancelled_ids: affected.map((r) => r.id) };
