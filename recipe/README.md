# Qwen3.8-27B retrain recipe

This retrains our checkpoint on Halo's public two-container layout (`docker-compose.vllm.yml`), in one of the stage
orders (Stages below). `judge`: rung 3, a judge-answer LoRA SFT from the base, on judge rows and the base's own general
replay rows, both shipped in `qwen3.8-27b/data/`. `replay-check`: an optional check that samples the replay again and
reports it beside the shipped rows. `sft-grpo`: rung 1, LoRA SFT, then rung 2, env GRPO from the rung-1 merge.
`grpo-judge` (env GRPO first, then the judge stages from its merge) is kept but refuses at its replay: see below. Every stage runs on the stock images, and the only change to either image
is the runtime patch, applied when each container starts. The run needs 3 H100s: the trainer
takes GPUs 0 and 1, and the vLLM server takes GPU 2.

| File | What |
| --- | --- |
| `qwen3.8-27b/sft.yaml` | Rung 1 Halo SFT config |
| `qwen3.8-27b/env_grpo.yaml` | Rung 2 Halo environmental GRPO config |
| `qwen3.8-27b/judge_sft.yaml` | Rung 3 Halo SFT config: `sft.yaml` with the judge-answer settings and datasets |
| `qwen3.8-27b/r4_sft.yaml` | Rung 4 Halo SFT config: `judge_sft.yaml` with warmup 2, lr 2e-5, a save every 10 updates (update 10 and the last kept) and the `r4dose.py build` rows |
| `qwen3.8-27b/dose3_sft.yaml` | PROPOSED, SFT-DOSE3 (BA4's parent): `r4_sft.yaml` with 3 epochs, lr 3e-5 and `lora_dropout: 0.05` written out; `make_configs.py` writes it |
| `qwen3.8-27b/data/` | The judge SFT's shipped inputs: REPLAY-280's replay rows and generation record, the judge rows and the replay prompts, each a byte copy of the committed file that made it (`inputs.json` pins them) |
| `qwen3.8-27b/data/r4-dose/` | Rung 4's shipped training file: `r4dose.py build`'s `messages.jsonl` (REPLAY-280, then the dosed b-min script rows), its `r4dose.json` gate record and `scripts.jsonl`, byte copies of the build on the committed selection (`inputs.json` r4_dose_data pins them) |
| `judge_sft_row.schema.json`, `judge_rows.py` | The one row shape both rung-3 inputs (judge rows, replay rows) are written in; the replay row builder, the one-file combine, and `check`, which runs Halo's loader on two input files |
| `qwen3.8-27b/inputs.json` | Everything else the run reads, by path and sha256: Halo commit and images, base model revision, templates, AgentRun host, the datasets and their build command, the rung-3 replay prompts (pinned) with the replay's serving and decoding, the judge rows (pinned), and the combined training file (unpinned until the rung-3 freeze), rung settings |
| `verify/halo_text.py`, `verify/packcheck.py` | Halo's own SFT data path on CPU (its parser, tokenizer, loader, packing and collator, no model); PACKCHECK: every packed row attends only to itself |
| `r4dose.py` | The rung-4 script dose: trained tokens per source on the built file after packing, and a builder that keeps the longest seeded prefix of script rows at a script share of at most 0.25. Script rows enter only as b-min targets (`--targets`, a COMPLETE `bmin_select` selection, hashes checked, served by the parent being trained) |
| `token_mix.py` | A training file's trained tokens per replay stratum and per judge source, packed train split and whole file, through the same path as `r4dose.py` |
| `cat_lora.py` | Two LoRA adapters as one, the rank-concatenated sum of the composition pin (`results/freeze-pins/composition-pin.md`): A stacked by rows, B by columns, r and alpha doubled so the scale stays; refuses adapters whose configs or tensors don't match, and records both input digests |
| `composition_precheck.py` | The composition pin's pre-check: `cat_lora.py`, Halo's stock streaming fold of the result and of a zero-delta copy, then the PASS rule (configs, P's non-target tensors and serving files byte-equal, every target within 1% of the FP32 summed delta of the two original adapters, the zero fold equal to P, and a refold without adapter 2 that must fail) |
| `runtime_patch.py`, `runtime_lock.json` | tilelang 0.1.16, cloudpickle 3.1.3 and z3-solver 4.15.4.0 installed with `--no-deps` from sha256-pinned wheels; every other distribution in the image is checked against the lock before and after |
| `gated_backward_check.py` | The BA4 stages' check in place of the patch: Halo's torch gated-delta chunk backward (`halo/kernels/gated_delta_backward.py` and `halo/kernels/fla_launch.py`, vendored at their upstream bytes and sha256-checked) registered with fla; installs nothing |
| `ba4_chain.sh` | `bash recipe/ba4_chain.sh`: `ba4.py verify`, then the four BA4 stages in order; stops on the first failure, stamps each finished stage under `$HALO_SCRATCH/ba4-chain` and skips stamped stages on a rerun of the same commit. On a docker host each command runs in the compose `training` service; inside the Halo image (no docker) it runs them directly with that service's environment |
| `prereq.py` | A host check before the stages: the train image digest, and CUDA on every GPU inside it |
| `run_stage.py` | One stage inside the training container: the checks, the patch, then Halo's own commands |
| `make_configs.py` | Writes the `qwen3.8-27b/` files from `modal_launch/bake_train.py`, which trains the rungs; `--check` fails if they have drifted |
| `valid_jev3.py`, `valid_jev3_chain.sh` | VALID-JEV-3 (the `valid-jev3` order below): its pins, its zero-GPU verifier and its one command |
| `qwen3.8-27b/vj3_sft.yaml`, `qwen3.8-27b/vj3_fit.json` | VALID-JEV-3's stage-1 Halo SFT config (`dose3_sft.yaml` with DOSE3 v3.2's rows and `train_on_last_assistant_only: true`) and its JEV-3c fit's rows pin, loss weights and training settings |
| `qwen3.8-27b/data/dose3-valid32/`, `qwen3.8-27b/jev3c/` | VALID-JEV-3's stage-1 rows (DOSE3 v3.2, with its record and one-turn retention rows) and its stage-2 bundle |
| `dose3_v31.py`, `runtime_options.py`, `script_lint.py` | DOSE3 v3.2's build: DOSE3 v2's rows, then the runtime-options pairs (`qwen3.8-27b/data/runtime-options/`) up to a script share of 0.75 under last-assistant-only training |
| `soup2.py`, `soup2_merge.py`, `soup2_chain.sh`, `SOUP-2.md` | SOUP-2 (the `soup2` order): RFT-1's fit at five seeds and their uniform soup, its verifier, command and recipe card |
| `rft1.py`, `rft1_chain.sh`, `qwen3.8-27b/rft1_sft.yaml`, `qwen3.8-27b/rft1_fit.json`, `qwen3.8-27b/data/rft1/`, `qwen3.8-27b/rft1/`, `valid1/` | RFT-1 (the `rft1` order): its pins, verifier, command, configs, rows, and the code that sampled and verified its stock-written scripts (`valid1/README.md`) |
| `jev_track/`, `VALID-JEV-3.md` | The stage-2 bundle's builders and their inputs (`jev_track/README.md`), and VALID-JEV-3's recipe card |

Why the patch: on Hopper, fla 0.6.0 refuses Qwen3.8's gated-delta backward under the image's Triton 3.6.0 (fla #640),
and tilelang is the backend fla supports instead. A plain `pip install tilelang` also replaces the image's NCCL and
cuBLAS. `--no-deps` with the lock keeps them as shipped. On the stock image the patch takes about 5 s, and the
patched backward matches fp32 references (`results/bakeoff/Qwen-Qwen3.8-27B/tilelang_runtime/`).

The BA4 stages install nothing: they register Halo's own torch backward (`gated_backward_check.py`) instead of the
patch, so they run on the public image as shipped. The older rungs keep the patch. The torch backward replaces the
tilelang one BA4 was trained with; it is the torch gated-backward fallback upstream Halo added for Hopper (README at
d18283633), and the stages install nothing. A from-stock rerun on the public image gives a close but not identical model. On the published PH test (295
items) it scored AUROC 0.956389 against BA4's 0.960455 (-0.004065) and flagged 102 items against BA4's 95 (+7); at
four clear flags it recovered 92 ambiguous items against BA4's 85. That is outside the seed envelope we registered
(AUROC within 0.01, flags within ±3) on flags. Report-only: on the 247 items without BA4 training-ID exposure the AUROC
difference was -0.003342 (0.966221 to 0.962879), and retraining BA4's own recipe with another seed on the original
setup moved AUROC by -0.009 and flags by +3 (0.951446, 98). The rerun was rehearsed at
9a6e8896d0cd264902d08cb53773c96870c2ed43, and later commits change no stage code (only the one-command wrapper,
eval_command's `--seed` and placeholder check, docs, tests and evidence); on 2026-12-08 it took four two-H100 containers, 2.3894 H100-h (8,601.75 H100-seconds) and 71.96 minutes of wall time with the stock checkpoint
cached (a cold Hub download not included); final serving sha256
`3fd78c4cea44f020a9d1fbebdf4fee19a07a14fa59796b896cff927748a265c4`. The ten-step smoke before the rerun moved the Brier fit's losses by up to 30%
from its fourth step, and two reruns with the original tilelang backward moved them by up to 24% at step 5, so a
ten-step loss trace does not separate the two backwards.

## Layout

All commands run from the root of a Halo checkout at the commit in `inputs.json` (`2ffbfc1`). This tree's `halo_env/`,
`worlds/`, `bridge/`, `modal_launch/` and `recipe/` sit beside `halo/` in that root. The `training` service mounts the
root at `/workspace` and runs from there. `HALO_SCRATCH` is a large host volume. Both services mount it at the same
path, so the server can load the merged checkpoint the trainer writes there.

whitehalo 1.3.0 needs Python 3.12 or newer. On a host whose `python3` is older, pip finds no release at all, so the
install below falls back to uv, which fetches a 3.12 interpreter for it:

```sh
if python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
  python3 -m venv ~/whv && ~/whv/bin/pip install whitehalo==1.3.0 && export PATH="$HOME/whv/bin:$PATH"
else
  python3 -m venv ~/uvv && ~/uvv/bin/pip install uv==0.13.12 && ~/uvv/bin/uv tool install --python 3.12 whitehalo==1.3.0 \
    && export PATH="$HOME/.local/bin:$PATH"
fi && whitehalo setup --with-vllm
export HALO_SCRATCH=/path/to/large/volume && mkdir -p "$HALO_SCRATCH/tmp"   # compose sets the trainer's TMPDIR there
set -a; . recipe/qwen3.8-27b/compose.env; set +a                           # images, GPU split, server flags
dc() { docker compose -f docker-compose.vllm.yml "$@"; }
python3 recipe/prereq.py                                                    # the host check below
```

`compose.env` names both images by tag and digest, so docker runs exactly the images the recipe was checked on. The
runtime lock's held set was read on that train image digest.

`recipe/prereq.py` checks the train image digest, then starts CUDA on every GPU inside the train image and runs a
one-element op on each. It exits non-zero, naming the problem, and it never changes the host. On NVSwitch (SXM) H100
hosts, `nvidia-fabricmanager` must be active before any CUDA process starts. Without it, CUDA init fails with error 802
("system not yet initialized"), and the check prints `systemctl is-active nvidia-fabricmanager`. Start it with
`sudo systemctl start nvidia-fabricmanager` and rerun the check.

## Data

The submission is BA4 (the `ba4` order below), and BA4 trains only on the two files that order reads. The data of our
first fine-tune's earlier rungs (CW) is not shipped in the published fork: its rung-1 SFT rows and its rung-3 judge
rows (`judge-rows.jsonl`) carry text our test-bank guards flag, and no BA4 stage or `ba4.py verify` reads them. The CW
stages below, and the `judge-labels.jsonl` rebuild from the SFT rows, then stop at their input check in a fork.

The SFT rows are pinned by sha256 in `inputs.json` (`0823e283...e031b`, 1,440 rows, `halo_env/cards/sft-q3b-js`).
In the work tree they sit gzipped (`halo_env/data/sft-q3b-js-train6h/messages.jsonl.gz`, 2.1 MB, because no file may be
over 10 MB): when `messages.jsonl` is absent, every stage that reads the rows unpacks it there and checks the unpacked
bytes against the pin. A file already at that path is checked as is and never overwritten, so rows from the Hugging
Face dataset (once published) go there too. The rows aren't rebuilt here: the card's build reads the teacher
trajectories and asks DeepSeek-V4.1-Flash-1017 live for its equivalence check. The data stage below unpacks the rows
and builds the GRPO set, from code with no key needed, checking each against its pin:

```sh
dc run --rm --no-deps training python3 recipe/run_stage.py data
```

## Stages

`recipe/run_stage.py` holds the orders (`ORDERS`), and `python3 recipe/run_stage.py order NAME` prints the host
commands below. Each stage checks that the stage before it left what it needs, and stops with the reason otherwise.

Every merge folds a stage's last adapter (`--of sft`, the default; `--of env_grpo`, the run's last step; `--of
judge_sft`, the last epoch) into a bf16 model under `$HALO_SCRATCH/qwen3.8-27b/` (`merged`, `merged-grpo`,
`merged-judge`), without the checkpoint's optimizer, scheduler or prefetch state. It then gates the merge: the identity
check (the base's tokenizer, template and generation config restored and shown equivalent) and the weight check (every
LoRA target equals bf16(W + s*B@A) within 1% of the delta, every other tensor byte-equal to the base). Two more steps
print a record and never gate: the logit comparison (merged vs base + adapter) and `recipe/fold_check.py` (how much of
the adapter's delta the bf16 fold keeps). The SFT and env GRPO adapters fold onto the hub base at the pinned revision.
The judge adapter folds onto its parent (`--parent base`, the default, or `--parent grpo`, `merged-grpo`), and every
gate compares against it; the merge refuses an adapter that names any other base.

Each server block exports the server's variables for the whole stage: compose re-reads them on every command, and a
later command run without them would see another server definition. A stage that needs the server checks first that
`/v1/models` serves the model it expects. A rollout server (env GRPO) keeps `compose.env`'s args; the replay server
takes `inputs.json`'s `replay_prompts.serve` args in their place and its `gpu_memory_utilization`, which together with
`compose.env`'s chat template are the server the base's general_check ran on (tool-call parser `qwen3_xml` with auto
tool choice, reasoning parser `qwen3`, thinking off by default, max-model-len 32768, 256 sequences, 0.90 of the GPU).

`cw` rebuilds CW, the rung-4 checkpoint, from the stock base. `r4_sft` runs `r4_sft.yaml` unchanged: LoRA SFT on the
shipped dose rows (`qwen3.8-27b/data/r4-dose/messages.jsonl`, 311 rows, pinned with its gate record and script rows in
`inputs.json` `r4_dose_data`) from `Qwen/Qwen3.8-27B` at the pinned revision, 2 epochs, an adapter every 10 updates.
CW's own run used exactly that file apart from its paths, on the stock base, and passed no model override; the yaml's
header line about an override is older than that run and is left as written, since the file's sha256 is pinned. CW's
run took 18 updates and kept adapters 10 and 18. `merge --of r4_sft` takes update 18 and refuses any other set of
checkpoints. Its identity and logit gates read the dose rows, not rung 1's. It writes `merged-cw-rebuild`, never
`merged-cw`: that slot holds CW's own bytes, pinned by digest, and only those can be the `cw` parent.

```sh
dc run --rm --no-deps training python3 recipe/run_stage.py r4_sft
dc run --rm --no-deps training python3 recipe/run_stage.py merge --of r4_sft
```

`r4_sft` downloads the base before it starts the trainer and times the download on its own. The stage writes the wall
time of each of its steps to `$HALO_SCRATCH/qwen3.8-27b/r4-sft.wall.json`. The merge then sets the rebuild beside CW's
records and writes the comparison to `$HALO_SCRATCH/qwen3.8-27b/merged-cw-rebuild.compare.json`. The comparison
covers:

- the folded adapter's sha256 against CW's (`75c01616…`);
- the merged directory's digest against CW's (`697d2e41…`);
- each merged file against CW's 27 (`qwen3.8-27b/cw-merged-files.json`, copied from CW's merge record), listed as
  same, differ, missing or extra;
- the last step against 18;
- each update's training loss, read from the adapter's `trainer_state.json`, against CW's.

The comparison never gates. A bf16 retrain on two GPUs isn't expected to reproduce CW's bytes, and what a different
rebuild must meet to count as CW isn't decided here. The record also gives the wall time of each of the merge's steps:
the runtime patch, the base snapshot, the merge, the gates, the fold record and the comparison. Training is the only
part of the two stages outside the 30-minute budget.

`merge --of r4_sft --adapter DIR` folds a given update-18 adapter instead of the run's own, for example CW's own adapter
from a backup. This needs no training run. If the merge reproduces 697d2e41 from CW's adapter, any difference in a full
rebuild comes from training, not from the merge.

`ba4` (PROPOSED) rebuilds BRIER-ANCHOR-4 from the stock base: SFT-DOSE3, its fold, a Brier-calibration LoRA fit on that
fold, and its fold. Every stage takes the previous stage's local output as its parent, its reference and its fold
base, and none reads a Modal volume path, a historical receipt or a claim file.

```sh
python3 recipe/ba4.py verify --receipt ba4-verify.json
dc run --rm --no-deps training python3 recipe/run_stage.py dose3_sft
dc run --rm --no-deps training python3 recipe/run_stage.py merge --of dose3_sft
dc run --rm --no-deps training python3 recipe/run_stage.py brier_fit
dc run --rm --no-deps training python3 recipe/run_stage.py merge --of brier_fit
```

`recipe/ba4.py verify` needs no GPU. It checks the two row files and DOSE3's record by sha256, DOSE3's four held-out split
ids in order (Halo's loader), the Brier fit's 72-step schedule digest recomputed from the rows, and `dose3_sft.yaml`
against SFT-DOSE3's recorded effective config. `dose3_sft` is Halo's trainer on `dose3_sft.yaml` (an adapter every 10
updates; `merge --of dose3_sft` takes update 51 and refuses any other set) and writes `merged-dose3`. `brier_fit` is
`modal_launch/brier_local.py`: the fit on `merged-dose3`, with the adapter recorded against that directory, saved under
`checkpoints/qwen3.8-27b/brier-ba4`; `merge --of brier_fit` folds it onto `merged-dose3` and writes `merged-ba4`. Each
merge writes `<merged>.compare.json` beside the original run's adapter and serving digest, reported and never gating.
`bash recipe/ba4_chain.sh` runs the verify and the four stages as one command (it needs `HALO_SCRATCH`, as the
stages do); `competition/submission.yaml` is the submission manifest and names that command.

The Brier rows rebuild on CPU with no model call: `python3 recipe/ba4.py rows --out <dir>` runs the original builder
(`modal_launch/brier_rows.py`, through `recipe/brier_rows_repro.py`) on `worlds/judge_rows/judge-labels.jsonl` and
DOSE3's `messages.jsonl`, and exits non-zero unless the output is sha256 `702de78b...` (2,848 rows: 605 items at 2,465
rotations, then DOSE3's 383 rows). `ba4.py verify` runs the same rebuild in memory. The original build dropped 588
items that our test-bank guards flagged. Those rows are withheld from the shipped `judge-labels.jsonl` (611 of the
original 1,200 rows; `recipe/judge_labels_withhold.py`), and no kept item came from them, so the rebuild is still byte
for byte. The bank manifests aren't published, so the rebuild takes the dropped ids from the committed manifest
(`brier/v1.rows-manifest.json`, sha256 pinned); `--guards live` runs the guards instead and needs the banks. `judge-labels.jsonl` itself rebuilds from the SFT rows with `worlds/tools/judge_rows.py build` (Node
22.19+ and the codemode host; the command is in `brier_rows_repro.py`). The fit trains 573 of the 605 items;
`brier_train.split_holdout` keeps 32 out for its letter-drift diagnostic.

`valid-jev3` rebuilds VALID-JEV-3 from the stock base: a LoRA SFT on DOSE3 v3.2 that trains only each row's last
assistant turn, its fold, the JEV-3c Brier fit on that fold, and its fold. Every stage takes the previous stage's local
output as its parent, reference and fold base, and the stages install nothing (as BA4's).

```sh
python3 recipe/valid_jev3.py verify --receipt valid-jev3-verify.json
dc run --rm --no-deps training python3 recipe/run_stage.py vj3_sft
dc run --rm --no-deps training python3 recipe/run_stage.py merge --of vj3_sft
dc run --rm --no-deps training python3 recipe/run_stage.py vj3_fit
dc run --rm --no-deps training python3 recipe/run_stage.py merge --of vj3_fit
```

`vj3_sft` is Halo's trainer on `vj3_sft.yaml`: `dose3_sft.yaml` with DOSE3 v3.2's 357 rows (DOSE3 v2's 277, then 40
runtime-options scripts and 40 repair rows; sha256 13dc03e9) and `train_on_last_assistant_only: true`, 3 epochs, 48
updates, an adapter every 10; `merge --of vj3_sft` takes update 48 and writes `merged-vj3-s1`. `vj3_fit` is
`modal_launch/brier_local.py fit --fit-config recipe/qwen3.8-27b/vj3_fit.json` on `merged-vj3-s1`: BA4's Brier fit on
the JEV-3c bundle (594 judge items: 300 of BA4-clean's choice items, 114 pick, 100 yes/no and 80 score items; 379
retention rows), with `allow_fixed_labels` (a yes/no or score item is one row in its options' order, not rotated),
learning rate 6e-5 and retention weight 0.5, 72 steps; `merge --of vj3_fit` folds it onto `merged-vj3-s1` and writes
`merged-vj3`. Each merge writes `<merged>.compare.json` beside the original run's adapter and serving digest
(`valid_jev3.py` COMPARISON), reported and never gating.

`recipe/valid_jev3.py verify` needs no GPU. It checks the row files, the bundle builders' inputs and DOSE3 v3.2's record
by sha256, stage 1's four held-out split ids in order (Halo's loader), `vj3_sft.yaml` against the stage-1 run's
effective config, the fit's configuration and its 72-step schedule digest recomputed from the bundle (the recipe card's
s42 digest is its prefix), and what the bundle is made of, against the files it was made from (`jev_track/README.md`).
`bash recipe/valid_jev3_chain.sh` runs the verify and the four stages as one command, as `ba4_chain.sh` does for BA4.

`rft1` is `valid-jev3` with RFT-1's files: the same four stages, settings and judge items, with stage-1 rows that add
101 scripts written by stock Qwen3.8-27B and kept only by deterministic verifiers (`recipe/valid1/README.md`), and a
fit bundle whose retention rows are RFT-1's.

```sh
python3 recipe/rft1.py verify --receipt rft1-verify.json
dc run --rm --no-deps training python3 recipe/run_stage.py rft1_sft
dc run --rm --no-deps training python3 recipe/run_stage.py merge --of rft1_sft
dc run --rm --no-deps training python3 recipe/run_stage.py rft1_fit
dc run --rm --no-deps training python3 recipe/run_stage.py merge --of rft1_fit
```

`bash recipe/rft1_chain.sh` runs the verify and the four stages as one command.

`soup2` rebuilds SOUP-2, the uniform average of RFT-1's five training fits: RFT-1's stage 1 and its merge, RFT-1's
JEV-3c fit at training seeds 42, 43, 44, 45 and 46 on that one merge (`brier_local.py --seed`; every other setting is
`rft1_fit.json`'s) with each fit folded onto it, then `recipe/soup2_merge.py` on CPU: every floating tensor of the five
folds averaged with weight 1/5 in fp32 and cast back, the stage-1 merge plus the mean of the five deltas. The seeds were
fixed before the fits ran. `recipe/soup2.py verify` runs RFT-1's verifier and checks that the five fits differ only in
their seed and that the merge the original soup ran (`modal_launch/soup2_merge_modal.py`, the same arithmetic on
Modal) is the shipped one; `bash recipe/soup2_chain.sh` runs the verify and every stage as one command.

```sh
python3 recipe/soup2.py verify --receipt soup2-verify.json
dc run --rm --no-deps training python3 recipe/run_stage.py rft1_sft
dc run --rm --no-deps training python3 recipe/run_stage.py merge --of rft1_sft
dc run --rm --no-deps training python3 recipe/run_stage.py soup2_fit_s42
dc run --rm --no-deps training python3 recipe/run_stage.py merge --of soup2_fit_s42
dc run --rm --no-deps training python3 recipe/run_stage.py soup2_fit_s43
dc run --rm --no-deps training python3 recipe/run_stage.py merge --of soup2_fit_s43
dc run --rm --no-deps training python3 recipe/run_stage.py soup2_fit_s44
dc run --rm --no-deps training python3 recipe/run_stage.py merge --of soup2_fit_s44
dc run --rm --no-deps training python3 recipe/run_stage.py soup2_fit_s45
dc run --rm --no-deps training python3 recipe/run_stage.py merge --of soup2_fit_s45
dc run --rm --no-deps training python3 recipe/run_stage.py soup2_fit_s46
dc run --rm --no-deps training python3 recipe/run_stage.py merge --of soup2_fit_s46
dc run --rm --no-deps training python3 recipe/run_stage.py soup2_merge
```

`judge` samples nothing. Its replay rows are REPLAY-280, the base's answers to the 280 general replay prompts, shipped
in `qwen3.8-27b/data/replay-280.messages.jsonl` with the record of the run that sampled them (`replay-280.json`), both
pinned in `inputs.json` (`replay_rows`). vLLM's sampling isn't byte-reproducible (the same seed gave 12 of 32 identical
first replies across runs), so replay rows sampled again on a new box would never rebuild the pinned training file;
the recipe ships the rows it trained on instead. The judge rows (`judge-rows.jsonl`) and the replay prompts
(`replay-prompts.jsonl`) ship beside them, each a byte copy of the committed file that made it.

`replay-check` (optional, verify-only): `self_replay` has the base, served by vLLM at the pinned revision, answer each
general replay prompt in `inputs.json` (`replay_prompts`) as general_check asks the base, the way REPLAY-280 was made: temperature 0.6, top_p 0.95, max_tokens 4096,
thinking off, each request's seed from the row id and run seed 1 by general_check's rule, 32 requests at a time. A
tool-call reply is stored with its calls as the parser read them. A reply that hit the token limit, or that the parsers
didn't read cleanly (call markup left in the text, arguments that aren't a JSON object, a tool the prompt doesn't
offer, reasoning text with thinking off), is dropped and counted in its stratum with its reason, never stored or
repaired. Past `replay_prompts.drop_limits` (more than 14 drops in all of the 280, or more than 10% of any stratum's
prompts) the stage refuses with nothing written. A prompt in a stratum `replay_prompts.strata` doesn't name (math) is
refused before any request, and `judge_rows.py check` refuses a replay row that is not a prompt of the pinned prompts
file in a pinned stratum. It writes the rows and a record of the parent, server, pins, every drop and the
output sha256 under `checkpoints/qwen3.8-27b/replay-check/`, and prints them beside REPLAY-280's record (rows, drops,
finish reasons, same bytes or not). Nothing trains on them, and a different file is reported, not refused.

```sh
set -a; . recipe/qwen3.8-27b/compose.env; set +a
export VLLM_GPU_MEM=0.9
export VLLM_MODEL=Qwen/Qwen3.8-27B
export VLLM_EXTRA_ARGS="--enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 --default-chat-template-kwargs '{\"enable_thinking\": false}' --max-model-len 32768 --max-num-seqs 256 --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0"
dc up -d --wait vllm-server
dc run --rm --no-deps training python3 recipe/run_stage.py self_replay
dc down
```

`judge_sft` trains from the base on the judge rows (`judge_rows`) and the shipped replay rows. It refuses replay rows
that aren't the pinned file, a record that isn't the pinned record, and a record that names another parent or revision,
another prompt set or another rows file. Both inputs are rows of one
schema, `judge_sft_row.schema.json` (`id`, `source`, `messages` with exactly the keys `role`, `content`, `thinking`,
`tool_calls`, `tool_call_id`, and `tools` as a JSON string), checked row by row. Halo can't load them as two files: its
loader infers each file's column types and only bridges a column that is entirely null, so the judge rows' null
`tool_calls` beside the replay rows' typed ones are refused. `judge_sft` therefore writes them as one file, the replay
rows first (Halo's JSON reader also refuses a typed value first met past its first chunk), checks it against
`inputs.json`'s `judge_sft_data.sha256`, records its inputs and row order beside it (`judge_sft_data.json`), loads it
with Halo's loader, and trains on it. The row order isn't the training order: Halo's loader splits off the test rows
with a seeded shuffle, and the trainer samples batches at random from a seed. A row's `source` is one of
`oracle-label`, `brief-label` or `self-replay`. `python3 recipe/judge_rows.py check JUDGE REPLAY` runs the same checks on any two files. The merge
folds the judge adapter onto the base:

```sh
dc run --rm --no-deps training python3 recipe/run_stage.py judge_sft
dc run --rm --no-deps training python3 recipe/run_stage.py merge --of judge_sft
```

`grpo-judge`: env GRPO from the base first. Its fields come from a card, a JSON file `{"fields": {...}}` that sets
`max_steps`, `learning_rate`, `lr_scheduler_type`, `warmup_steps` and `save_steps` (and may set other scalar Halo
fields, never the recipe's paths); `env_grpo.yaml`'s own numbers are rung 2's smoke values and never this order's.
`GRPO_CARD` is the card's path as the training container sees it (under the checkout root or `$HALO_SCRATCH`). The
stage records the card's sha256 and the run's last step beside the checkpoints, and `merge --of env_grpo` reads that
record and refuses a run with no card The judge stages would then take the merge as their parent.

`grpo-judge` is not runnable, and `order grpo-judge`, `self_replay --parent grpo` and `judge_sft --parent grpo` stop
with the reason. Its replay rows would have to be sampled from the GRPO merge on the box, and since sampling isn't
byte-reproducible there is no pinned static set for them; only the base's REPLAY-280 ships. Its env GRPO stage and that
stage's merge still run on their own.

`sft-grpo`: rung-1 SFT (3 epochs, seed 42, an adapter per epoch under `checkpoints/qwen3.8-27b/sft`), its merge, then
env GRPO from the merge:

```sh
dc run --rm --no-deps training python3 recipe/run_stage.py data
dc run --rm --no-deps training python3 recipe/run_stage.py sft
dc run --rm --no-deps training python3 recipe/run_stage.py merge
set -a; . recipe/qwen3.8-27b/compose.env; set +a
export VLLM_MODEL="$HALO_SCRATCH/qwen3.8-27b/merged"
export VLLM_EXTRA_ARGS="$VLLM_EXTRA_ARGS --served-model-name Qwen/Qwen3.8-27B"
dc up -d --wait vllm-server
dc run --rm --no-deps training python3 recipe/run_stage.py env_grpo
dc down
```

The replay prompts are pinned (`qwen3.8-27b/data/replay-prompts.jsonl`, 280 rows after the math stratum's removal, with
the replay's serving and decoding), and so are the replay rows (`replay-280.messages.jsonl`, 280 rows, and their record),
the judge rows (`judge-rows.jsonl`, 1,834 rows) and the combined training file (`judge_sft_data`, 2,114 rows).
`judge_sft` stops with the reason on any unpinned or differing input.

Pass `--dry-run` to any stage to print its commands without running them. `--set key=value` adds a Halo field
override to `sft`, `env_grpo`, `judge_sft`, `r4_sft` or `dose3_sft` (a short smoke, for example); the committed configs are the recipe. Pass
`--gap-dump` to `env_grpo` to log the trainer-vs-vLLM log-prob gap at every step. It's a diagnostic, and nothing
needs it.

### The merge's fold record

A bf16 fold rounds each weight to the nearest representable value, so any part of the adapter's delta under half a
bf16 ulp of its weight is dropped. In our 4-step GPU smoke (results/recipe/gpu_smoke__20261202.json), the fold was
exact against bf16 arithmetic on all 256 targets, and still lost a median 86% of that small adapter's delta. The
logit comparison read the same loss as 22% of the adapter's effect. Read fold_check's `resid` on every merge: near 0,
the merged model carries the adapter that was trained; near 1, it is mostly the base.

## Checks

```sh
HALO_ROOT=<Halo checkout at 2ffbfc1> python -m pytest -q recipe/tests    # needs Halo's Python deps; no GPU
```

The tests check that the configs are what `bake_train.py` builds and that they parse under Halo's own config loader
at the pinned commit. They also check every path and sha named in the configs and `inputs.json`, the runtime lock,
and the stage commands.

## Tests

The whole suite of a fork checkout (Halo at 2ffbfc1 with the submission overlay in it) runs from the checkout's root
in four processes, with no GPU, no network and no model:

```sh
export HALO_ROOT=<a clean Halo checkout at 2ffbfc1> HALO_NODE=<node 24.22.3> AGENTRUN_NODE=<node 24.22.3>
export PYTHONPATH=halo_env:worlds:worlds/tools:bridge:recipe
python -m pytest -q -p no:cacheprovider -rs halo_env
python -m pytest -q -p no:cacheprovider -rs recipe compiler
python -m pytest -q -p no:cacheprovider -rs worlds
(cd bridge && PYTHONPATH=.:../halo_env:../worlds python -m unittest discover -s tests &&
  cd experiments/e4 && PYTHONPATH=../..:../../../halo_env:../../../worlds python -m pytest -q -p no:cacheprovider test_e4.py)
```

- `HALO_ROOT` is a separate, clean Halo checkout at the pinned commit 2ffbfc1, never the fork checkout itself. The
  tests import Halo from it and read Halo's files at that commit; the fork has the overlay on top of it.
- Two Node floors apply, and one Node 24.22.3 meets both. Code mode needs 22.19 or later in `HALO_NODE`
  (`halo_env/halo_env/codemode_mode.py:49`). The AgentRun bridge needs 24.22.3 or later in `AGENTRUN_NODE` or on
  `PATH` (`bridge/agentrun_bridge/_node.py:23`). Without them the code-mode and bridge tests fail or skip.
- `halo_env/configs/fork-tests.json` records one such run: each process's command and counts, and the test files the
  overlay ships.
