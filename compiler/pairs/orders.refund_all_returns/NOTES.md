# orders.refund_all_returns (loop with per-item writes)

**Result:** the workflow and the script, run in Pi QuickJS codemode, both pass 20/20 on seeds 0-19 and 100/100 on
seeds 0-99, with 2 to 6 lines per order. Every seed agrees on output and world, including refund row order and ids.
Gold passes 100/100.

**Effects per run:** workflow 5.27, codemode 5.27, gold 5.27. The reads and writes are the same as gold's: 3 reads,
plus one write per owed line.

**Shape:** parallel (L1-5, 3 reads), then code (L7-8 init), then map (L9, `maxConcurrency: 1`,
`resultPath: iter_L9`), then code (fold + L23 return). The map body is code (L10-18) followed by a route on
`next_L9`: `continue` writes a zero delta; `go` runs the call (L19) and then code (L20-21 deltas).

**Lowering notes. This is the pair where the lowering is least direct:**
- **Accumulators across an effect.** `refundCount += 1; totalCents += owed` follow an awaited write inside the
  loop. A map item cannot write outer state: item state is isolated, and only `resultPath` comes back. Lowered as
  per-iteration deltas (`iter_L9 = {refundCount, totalCents}`) and a fold after the map that adds them to the
  initial values. This is sound only for reductions (`+=`, `++`, `push`, min/max) whose running value is never
  read inside the loop. If a loop-carried variable is read inside a loop that has an effect, there is no clean
  lowering. Examples: a running budget (`if (spent + x > cap) break`), dedupe against what this loop already
  wrote, `break`, or `return` inside the loop. `loop` with an index would carry state, but its `maxIters` must be
  a static integer, so the bound from the array is lost. v0 should refuse these with a rewrite hint: "compute the
  list of writes first in plain code, then loop over it". None of the 24 gold workflows uses a `loop` node, so
  this may never bite on the curated set. Not yet verified against the 24 scripts.
- **`continue` before the effect.** Both `continue`s sit in the pure region (L10, L18), so the code node returns
  a selector early. The skip arm must still write the `resultPath` key, or the map fails with
  `missing_map_result`. Gold instead hoists the filter into one code node before the map (fission). Fission is
  valid when the pre-effect region reads no loop-carried state, and it gives smaller maps and cleaner effect
  bounds. A v1 optimisation, not needed for correctness.
- **Loop variable name.** The script says `line`, and the map body sees `item`, so the compiler aliases.
  Nested for...of with effects would shadow the outer `item`. The compiler must copy it to a fresh key before
  the inner map. Not hit here.
- **Static bound:** `|order.items| × 1` write. It is known before any effect once `get_order` returns, not at
  compile time. The static facts should therefore say "bounded by get_order.order.items" rather than give a number.
