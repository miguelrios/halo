# The published-set passes of BA4-clean v2 (E84)

`eval_command` on the published set, sampling seeds 0-2, runs passed of 300 (unseen-pass):

| model | workflow executor | code executor |
|---|---|---|
| stock Qwen3.8-27B | 199, 194, 209 (mean 200.67) | 195, 209, 209 (mean 204.33) |
| BA4-clean v2 (seed 42) | 257, 271, 272 (mean 266.67) | 291, 295, 289 (mean 291.67) |

- `bound-workflow/` and `bound-code/`: the clean model's passes, served as
  `merged@sha256:aed4080292864a6e48a6defba279090f8151be04ac62c631f2890b30e47f7a1a` (the seed-42 Brier fit's fold,
  `recipe/ba4.py` COMPARISON). `score.json` and `run.json` are the eval's own files; `summary.json` is the run receipt's
  record of the pass. Run at work commit 54c7dceab, the clean recipe of record.
- The stock rows are not rerun: they are the stock passes of the BA4 headline, reused as they are
  (`../headline-published/stock-workflow/` and `stock-code/`, E77; same eval, set, seeds, image and vLLM 0.32.0).
- Scrubbed as E77 was (container and image ids, the /opt, /mnt and /tmp paths); `../SCRUB.json` lists each file's
  source and committed sha256. The run's `served.json` was not written by this run's launcher, so there is none here;
  the served weights are in each `run.json`'s output and `summary.json`'s `weights_recorded`.
