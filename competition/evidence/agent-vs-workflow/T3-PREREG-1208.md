# T3 · BA4 workflow efficiency · 8 December 2026

The team registers the three-way confirmation before dispatch or new output. This is a measurement on the existing confirmation items. Block 410 provides no selection information.

## Sample and serving

Use the 40 BT-PARETO confirmation items at a566a7798506fedbba7bb2e20b03adea5100cc62, 20 dev (block 410) and 20 composed (training block 6). Use the item-generation arguments, K=4, agent and workflow step definitions, time and token accounting, concurrency 1 and 4, and order within each block from the original rule and plan. The pooled c1 read is primary. Report c4 and slice results separately. Keep runtime, tools, templates, sampling defaults and item order as in the 4e2a49e7b3ebbfd51ef86a1d129fd8b78bd109d3 launcher. No item text or ID in any report.

One matched H100 serving container runs vLLM 0.32.0, bf16. Three sequential blocks run in this order. Block p reruns stock_agent and stock_wf on Qwen/Qwen3.8-27B revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0. Block ba4 runs ba4_wf on BA4's merged weights, serving digest ab529299b98964d38506d97e9acd1ca0d4cdf39c38678c1daee0658dd71ed99b, fit receipt 8bc64bb9, sha256 5b9057e40f4dad6fb4a7d9f774d0ae22d8fe074cb397f0b0faadf6dda2d669d6. Block cw reruns cw_wf on CW's merged weights, serving digest 697d2e41a9cb088f07fa1f90e6f70de5d5c8440ee8d1a0ef796bb947addff759. Stock and CW serving facts come from the published confirmation run.json at a566a779, sha256 29d806f93c50f9e6f8a4e1116198789ee8f6d41184691501e4a43faedf5df069. BA4 shares the CW serving settings and substitutes only its pinned weights. The original client hashes the live baked weights. Use exact named published sources for preflight.

## Verdicts

Apply modal_launch/pareto_rule.json, sha256 d0908a749eb4ef164d40319c46b3ecf4bbf2217d4f670501fed209ad8f80bb3b, and modal_launch/pareto_conf.json, sha256 75bd17c7289381470db6d4d8191a5f4eb87e03b27df510dbbd401f803a8ae799, with BA4 in the CW comparison slot. Preserve the original paired-item wall statistics and verdict implementation. PURSUE requires both median-per-resolved speedups (end-to-end and request) >=2 and a BA4 minus stock workflow pass-rate gain >=10 percentage points. DISCARD_SPEED applies when either speedup is undefined or their minimum is <1.5. Otherwise report MEASURED. Apply the confirmation's completeness and matched-serving validity checks to the speed verdict, including same container, block order and the 1.05 pace-validity limit.

**SAME SCORE, FEWER TOKENS** passes iff ba4_wf resolves at least as many new sampled runs at K=4 as stock_agent on the same pooled c1 items AND its total prompt plus completion tokens divided by its resolved runs is strictly below 10% of the corresponding stock_agent ratio. Use the unrounded integer counts. Require all 40 paired items, four trials each, complete comparable cells and nonzero denominators for this line. Report passes out of 160, total tokens and calls, tokens and calls per resolved run. Report BA4 vs the re-served CW on the same items and the startup pace ratio across the blocks as diagnostics. Neither changes the registered score-and-token comparison. Reused historical results do not count as new runs.

## Budget and stop

One H100, hard cap 6,900 H100-seconds (1.9167 H100-h). Budget estimate is the historical matched stock+CW measurement with one additional CW-like workflow block for BA4, including an extra server start. Print cost before launch. Execute the auth wrapper under setsid, install the exit/stop trap and wall-clock watchdog, retain app ID and verify zero live tasks by 2026-12-09 01:30 UTC. An incomplete run yields no showcase headline.
