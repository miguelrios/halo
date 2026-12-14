# RFT-1's stage-1 scripts: written by stock Qwen3.8-27B, kept by deterministic verifiers

RFT-1's stage-1 rows (`recipe/qwen3.8-27b/data/rft1/messages.jsonl`, 382 rows, sha256 33a6b68c) are DOSE3 v3.2's 201
replay rows and 80 runtime-options rows, and 101 JavaScript workflow scripts that STOCK Qwen3.8-27B wrote (the
competition's base model at 37561816; allowed training text). No other model wrote any of them, and no person or model
edited them. They were chosen only by deterministic code:

1. `build_rft1_tasks.py` builds 380 tasks from train-split worlds only (`halo_worlds` core and compose families,
   runtime-options and filter-and-write tasks).
2. `modal_launch/rft1_sample_modal.py` serves stock Qwen3.8-27B with vLLM and samples 3,616 first-shot scripts
   (temperature 0.8, top_p 0.95, top_k 20, thinking off, no repair turn).
3. `verify_rft1_samples.py` keeps a script only if it passes every gate: the AgentRun compiler accepts it first shot
   (842ec2db70), the world checker passes it in workflow mode on two train seeds, it runs to a passing check in QuickJS
   code mode, and `clean_rows.py check --sft` refuses nothing. 1,105 of 3,616 passed; 534 rows after de-duplication
   (`recipe/qwen3.8-27b/data/rft1/verified_kept.jsonl.gz`, unpacked sha256 fbddf6ee, with `verify_report.json`).
4. `build_rft1_both_arms.py` drops kept rows that share a tool name with our frozen probe, that the test-bank guards (`r4dose.guard`), the dead-filter lint
   (`script_lint.py`) or the non-async `map` inside `Promise.all` filter flag, keeps a script share of at most 0.75 of
   trained tokens under last-assistant-only training, and writes the stage-1 rows, the one-turn retention rows and the
   stage-2 bundle (the JEV-3c bundle's 594 judge items and 62 scripts with RFT-1's 342 retention rows).

`python3 recipe/rft1.py verify` checks, on CPU, that every one of the 101 scripts is a row of the kept file, that the
other 281 rows are DOSE3 v3.2's, and that the bundle is the JEV-3c bundle's items and scripts plus RFT-1's retention
rows. It does not rerun the sampler (a GPU) or the verifier (the compiler CLI and Node 24.22.3, `HALO_COMPILER_CLI` and
`HALO_NODE`). `build_rft1_both_arms.py` reads our frozen probe (`dynamic_probe.py`, 24 tasks generated on training
apps, taskset sha256 dfd5bf82, which `verify` recomputes) for its tool-overlap filter. The task manifest the sampler
read ships as `recipe/qwen3.8-27b/data/rft1/rft1_tasks.jsonl` (380 tasks, sha256 6073c9d8); the 3,616 raw samples do
not ship.
