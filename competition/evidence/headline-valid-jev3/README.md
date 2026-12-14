# The published-set passes of VALID-JEV-3, training fit seed 42 (E87)

`eval_command` on the published set, sampling seeds 0-2, runs passed of 300 (unseen-pass):

| model | workflow executor | code executor |
|---|---|---|
| stock Qwen3.8-27B | 199, 194, 209 (mean 200.67) | 195, 209, 209 (mean 204.33) |
| VALID-JEV-3 (training fit seed 42) | 286, 280, 278 (mean 281.33) | 255, 272, 278 (mean 268.33) |

- `bound-workflow/` and `bound-code/`: the submitted model's passes, served as
  `20261209-233504-valid-jev3-v32-72step-s42-Qwen3.8-27B@sha256:65e8615a1e1ffdbb046800c7f994f81332c118764783e53bdc2b98c9fc75048d`
  (the eval's own serving digest of the seed-42 fit's fold; the fold's files digest to 83678d8e, `recipe/valid_jev3.py`
  COMPARISON['fit']). `score.json` and `run.json` are the eval's own files; `summary.json` is the run receipt's record
  of the pass. Run at work commit 54c7dceab, the clean tree BA4-clean's headline (`../headline-clean-v2/`) ran at.
- Workflow executor, judged runs passed of 120 per seed: 112, 105, 107; runs that need no judgment, of 180: 174, 175,
  171 (`score.json`'s cells).
- The stock rows are not rerun: they are the stock passes of the BA4 headline, reused as they are
  (`../headline-published/stock-workflow/` and `stock-code/`, E77; same eval, set, seeds, image and vLLM 0.32.0).
- Scrubbed as E77 and E84 were (container and image ids, the /opt, /mnt and /tmp paths); `../SCRUB.json` lists each
  file's source and committed sha256. In `summary.json` the expected weights' volume path and the image id are dropped
  and the fold label is added. The run's launcher wrote no `served.json`; the served weights are in each `run.json`'s
  output and `summary.json`'s `weights_recorded`.
