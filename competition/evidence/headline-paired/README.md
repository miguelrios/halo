# Stock and SOUP-2 measured in one job (E110)

The Halo template asks to "measure the base commit and your commit in the same job, with the same seed and the same
data". This is that measurement: one Modal job, one container, one H100, one checked copy of the clean tree 54c7dceab
(head, clean, the tree listing's digest), sampling seeds 0, 1 and 2, the published set. The four passes ran in this
order: stock workflow, SOUP-2 workflow, stock code, SOUP-2 code (`modal_launch/headline_bundle_modal.py`,
`run_paired_baseline`, at b6a028f27). Every seed evaluation reports errored 0, invalid 0.

| arm | weights | workflow executor | code executor |
|---|---|---|---|
| `stock/` | `Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0` | 199, 195, 204 (mean 199.33) | 217, 204, 208 (mean 209.67) |
| `soup2/` | SOUP-2, served digest `sha256:eb147a9e00a1d4565f35ea64531920a8e0343d7ed3cc60634195f6077bea70fd` | 284, 288, 287 (mean 286.33) | 282, 274, 276 (mean 277.33) |

- These are the submission's baseline and value: workflow 199.33 -> 286.33, code 209.67 -> 277.33.
- This run is a measurement, not a selection: SOUP-2 was already the candidate (SHIP-RULE-6, E89), and the result was
  taken as it came. The earlier SOUP-2 runs (E89) and stock's earlier separate run (E77) stay as disclosed reads.
- Files per pass: `score.json` and `serving.json` are the eval's own; `run.json` is the job's record of the pass (its
  `summary.json`, renamed to match E89's layout). Container, GPU, image and app ids become one token each
  (`<container 1>`, `<gpu 1>`), so the four passes visibly share them; machine paths are scrubbed as in E89.
  `../SCRUB.json` lists each file's source and committed sha256.
