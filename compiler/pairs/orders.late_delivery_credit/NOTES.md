# orders.late_delivery_credit (plumbing)

**Result:** the workflow and the script, run in Pi QuickJS codemode, both pass 20/20 on seeds 0-19 and 100/100 on
seeds 0-99. Every seed agrees on output and world. The seeds cover the cases late, late_capped, early, on_time,
not_delivered and already_credited. Gold passes 100/100 on the same seeds.

**Effects per run:** workflow 3.44, codemode 3.44, gold 4.55. The early return at L3 skips three reads on the
on-time, early and not-delivered cases, so the lowering is not a copy of gold.

**Shape:** call, code (L2-3), route (L3) whose else arm holds parallel (L5-9, 3 reads), code (L10), and route (L10)
whose else arm holds code (L14-15), call (L16) and code (L17 return).

**Lowering notes:**
- L2 uses `dates.daysBetween`, so the code node carries the inlined helper source (common problem 1).
  The python baseline used `datetime`; gold hand-rolled a day number. The helper keeps one meaning across both
  executors.
- L10 `credits.some(...)` in an `if` with a return: a pure test becomes the selector, the arm a code node. Clean.
- L16's args are all plain references (`order.customer_id`, `order.id`, `credit`) or literals, so they inline as
  placeholders with no arg node.
- Awkward: three tiny code nodes (L10 selector, L11 return, L17 return) for what is three lines of JS. They are
  correct but noisy. A v1 peephole could merge a selector into the code node before it when no effect lies between.
