const { reservation } = await tools.get_reservation({ reservation_id: input.reservation_id });
if (reservation.status !== "booked") return { decision: "not_active", fee_cents: 0 };
const notice = dates.daysBetween(input.today, reservation.date);
if (notice < 0) return { decision: "past", fee_cents: 0 };

const [{ policy }, { member }, { room }] = await Promise.all([
  tools.get_policy({}),
  tools.get_member({ member_id: reservation.member_id }),
  tools.get_room({ room_id: reservation.room_id }),
]);
await tools.cancel_reservation({ reservation_id: reservation.id });

const waived = policy.fee_waived_plans.includes(member.plan) || notice >= policy.free_cancel_days;
const pct = notice === 0 ? policy.same_day_fee_pct : policy.late_fee_pct;
const cost = (reservation.end_hour - reservation.start_hour) * room.hourly_rate_cents;
const fee = waived ? 0 : Math.floor((cost * pct) / 100);
if (fee > 0) {
  await tools.add_charge({ member_id: member.id, amount_cents: fee, kind: "cancellation_fee", reservation_id: reservation.id });
}
return { decision: "cancelled", fee_cents: fee };
