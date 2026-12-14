# The published-set passes of SOUP-2 (E89)

SOUP-2 is the uniform average of RFT-1's five training fits (seeds 42-46; `recipe/soup2.py`), served as
`20261210-soup2-rft1-5fit-uniform-Qwen3.8-27B@sha256:eb147a9e00a1d4565f35ea64531920a8e0343d7ed3cc60634195f6077bea70fd`
(the eval's own serving digest; the soup's files digest to 7ad09c82, `recipe/soup2.py` COMPARISON['soup']).
`eval_command` on the published set, runs passed of 300 (unseen-pass), three runs:

| run | sampling seeds | workflow executor | code executor |
|---|---|---|---|
| `discovery-s0-2/` (the first read) | 0, 1, 2 | 286, 289, 290 (mean 288.33) | 280, 273, 275 (mean 276.00) |
| `rerun-s0-2/` (confirmation run i) | 0, 1, 2 | 284, 287, 286 (mean 285.67) | 280, 273, 277 (mean 276.67) |
| `new-seeds-s3-5/` (confirmation run ii) | 3, 4, 5 | 286, 278, 290 (mean 284.67) | 284, 275, 277 (mean 278.67) |
| stock Qwen3.8-27B (E77, reused) | 0, 1, 2 | 199, 194, 209 (mean 200.67) | 195, 209, 209 (mean 204.33) |

- The submission's value is the mean of the two independent seeds-0-2 runs: workflow (288.33 + 285.67) / 2 = 287.00,
  code (276.00 + 276.67) / 2 = 276.33. Neither run is picked over the other.
- Workflow judged runs passed of 120 per seed: 111, 113, 111 (discovery); 110, 111, 108 (re-run); 110, 105, 110 (seeds
  3-5). Runs that need no judgment, of 180: 175, 176, 179; 174, 176, 178; 176, 173, 180.
- The confirmation rule, frozen before either confirmation run (SHIP-RULE-6), verbatim: "SOUP-2 (7ad09c82) replaces
  RFT-1 s42 as the candidate iff two NEW independent headline runs on the bundle path, (i) sampling seeds 0-2 re-run and
  (ii) sampling seeds 3-5, give a pooled workflow mean > 283.87 (RFT-1's same-path 5-fit mean) and a pooled code mean >
  274.21, with the general/probe/Part B results already in hand. The original 288.3 / 276.0 run is NOT in the pool."
  The pool of runs (i) and (ii): workflow 1,711 of 1,800 (285.17 > 283.87), code 1,666 of 1,800 (277.67 > 274.21):
  PASS. All nine seeds together: workflow 286.22, code 277.11.
- Where they ran: on the Modal-only bundle path (`modal_launch/headline_bundle_modal.py` at 4368731ee), the clean tree
  54c7dceab shipped to the container as a git bundle and checked there (head, clean, the tree listing's digest) before
  `eval_command` runs; same eval, set, served flags and vLLM 0.32.0 (`serving.json`). On that path VALID-JEV-3 s42
  re-scored 286, 283, 280 workflow runs against 286, 280, 278 in its original scoring (E87). Same-path reference means:
  VALID-JEV-3's five fits 282.20 (workflow) and 270.87 (code); RFT-1's five fits 283.87 and 274.21.
- Files: `score.json` and `serving.json` are the eval's own; `run.json` is the bundle runner's record of the run (its
  `summary.json`, renamed to match E84's layout); `summary.json` is the run receipt's record of the pass. Scrubbed as
  E77, E84, E87 and E88 were (container and image ids, the /mnt and /tmp paths); `../SCRUB.json` lists each file's
  source and committed sha256. In `summary.json` the expected weights' volume path is dropped and the soup label added.
