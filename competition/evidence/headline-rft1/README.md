# The published-set passes of RFT-1, training fit seed 42 (E88)

`eval_command` on the published set, sampling seeds 0-2, runs passed of 300 (unseen-pass):

| model | workflow executor | code executor |
|---|---|---|
| stock Qwen3.8-27B | 199, 194, 209 (mean 200.67) | 195, 209, 209 (mean 204.33) |
| RFT-1 (training fit seed 42) | 283, 284, 289 (mean 285.33) | 271, 279, 274 (mean 274.67) |

- `bound-workflow/` and `bound-code/`: the submitted model's passes, served as
  `20261210-062943-rft1-replace76-72step-s42-Qwen3.8-27B@sha256:b4c35578595eaab1053a19dc89bf1d593afce244e6869696fd0539f2d81f523c`
  (the eval's own serving digest of the seed-42 fit's fold; the fold's files digest to e4997fbf, `recipe/rft1.py`
  COMPARISON['fit']). Workflow executor, judged runs passed of 120 per seed: 109, 109, 111; runs that need no judgment,
  of 180: 174, 175, 178 (`score.json`'s cells).
- Where it ran: not through the step-6 launcher of E84 and E87, but on the Modal-only bundle path
  (`modal_launch/headline_bundle_modal.py` at 4368731ee): the clean tree 54c7dceab is shipped to the container as a git
  bundle and checked there (head, clean, the tree listing's digest) before `eval_command` runs. Same eval, set, seeds,
  served flags and vLLM 0.32.0 (`serving.json`).
- Reproducibility of that path: VALID-JEV-3 s42, re-scored there, passed 286, 283, 280 workflow runs, against 286, 280,
  278 in its original scoring (E87). The same-path reference means for VALID-JEV-3's five training fits are 282.20
  (workflow) and 270.87 (code).
- The stock rows are not rerun: they are E77's (`../headline-published/stock-workflow/` and `stock-code/`).
- Files: `score.json` and `serving.json` are the eval's own; `run.json` is the bundle runner's record of the run
  (its `summary.json`, renamed to match E84's layout); `summary.json` is the run receipt's record of the pass. Scrubbed
  as E77, E84 and E87 were (container and image ids, the /mnt and /tmp paths); `../SCRUB.json` lists each file's source
  and committed sha256. In `summary.json` the expected weights' volume path is dropped and the fold label added.
