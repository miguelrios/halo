# The JEV-3c stage-2 bundle's builders

VALID-JEV-3's stage-2 rows (`recipe/qwen3.8-27b/jev3c/stage2.rows.jsonl`, 973 rows, sha256 3ec45707) were built by the
code in this folder, in two steps, from inputs that ship beside it. `recipe/valid_jev3.py verify` checks the bundle
against those inputs on CPU (`bundle_composition`); it does not rerun the builders, which need the AgentRun compiler
CLI (`HALO_COMPILER_CLI`, the build at 842ec2db70) and Node 24.22.3 (`HALO_NODE`) to verify each script they emit.

| Rows | Where they come from | Checked by `verify` |
| --- | --- | --- |
| 300 choice items | BA4-clean's Brier rows (`recipe/qwen3.8-27b/brier/v1.rows.jsonl`), a stratified subset (`build_jev3b_bundle.py`) | equal as JSON |
| 294 J3 items (114 pick, 100 yes/no, 80 score) | `build_jev_brier_rows.py` over the train split of the Qwen3.8-27B text bank (`splits.py`); its train output is `artifacts/j3_all_train.jsonl`, a stratified subset taken by `build_jev3b_bundle.py` | equal as JSON to the artifact |
| 317 retention rows | DOSE3 v3.2's one-turn rows (`recipe/qwen3.8-27b/data/dose3-valid32/retention.messages.jsonl`) | equal as a multiset of message lists |
| 26 JS workflow scripts | `build_jev_js_sft.py` (templates over train-split worlds, compiler- and host-verified; no model wrote them); its output is `artifacts/j1_js_sft.jsonl`, a stratified subset taken by `build_jev3b_bundle.py` | messages equal to the artifact |
| 36 plumbing scripts | `build_jev3c_bundle.py`: the scripts of 36 `halo_worlds.compose` train families with no question (6 apps x 6 templates), each run on both executors | equal to the family's own script |

`prompts.py` writes the rows' system and user turns; `splits.py` holds the train/eval split of the bank texts (the
builders read the train split only).
