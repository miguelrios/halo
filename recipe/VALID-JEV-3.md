<!-- VALID-JEV-3's recipe card as written at the end of its runs, scrubbed with competition/evidence/scrub.py (Modal app
ids, volume and machine paths, agent and people names) and one full commit id shortened. Source sha256 791f63cb...;
the rebuild is recipe/valid_jev3.py and `bash recipe/valid_jev3_chain.sh` (recipe/README.md, "VALID-JEV-3"). -->

# VALID-JEV-3 (`DOSE3 v3.2` + `JEV-3c` Stage 2) — Reproducibility & Provenance Recipe Card

- **Status:** Candidate weights (`VALID-JEV-3 s42`) passed provisional confirmation rule **`SHIP-RULE-3-1210`** (`climb/peer-valid1 @ cf36836c9`, `0444`, SHA `91630c5d`) on fresh confirmation fits `s45` + `s46` (`wf mean 283.8/300`, `general_check 0.8983 / 0.9066`, `probe 0/72 / 1/72`, `Part B` PASS 2/2). Final ship decision rests with owner.
- **Base Model:** `Qwen/Qwen3.8-27B` @ Hub revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0` (Apache-2.0).
- **Environment Contract:** Zero compiler, validator, or host changes; all published headlines scored on clean checkout `54c7dceab308acee202330105e02d5eaad426d59` with pinned vLLM serving (`vllm 0.32.0`, `enable_thinking: false`, `max_model_len 32768`, `chat_template_sha256 ccd62a46e6118c63528730cd3e21a738c142ae390ac10566529f08d321ce7d86`).

---

## 1. Designated Candidate Weights (`s42`, Gate Seed Frozen Before Any Result)

| Field | Exact Value |
|---|---|
| **Volume path** | `models/20261209-233504-valid-jev3-v32-72step-s42-Qwen3.8-27B` (volume `<cache volume>`) |
| **Folded weight digest** | `83678d8e6911b322364ce7f6ecf43f0790805a60ec081b2a28975de7c8e11317` |
| **vLLM served `weights_id`** | `20261209-233504-valid-jev3-v32-72step-s42-Qwen3.8-27B@sha256:65e8615a1e1ffdbb046800c7f994f81332c118764783e53bdc2b98c9fc75048d` |
| **Stage-2 LoRA adapter SHA** | `56fc2278df2f53b628886d9c63da5310f8a5ba5cb0175fcb2a6d277dfafb7411` (`adapter_digest b85d5f159413`) |
| **Training image (S1 & S2)** | `im-VWDm1h4DWM3KIlk8xsnbY0` (`causal-conv1d 1.6.2.post1`, `flash-linear-attention 0.6.0`) |
| **Serving / eval image** | `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (`im-Ij3zCQjkcxQbpKmjpoIrsi`) |

---

## 2. Stage 1 — `DOSE3 v3.2` Last-Assistant-Only SFT + CPU Merge

- **Source data commit:** `x-clean/dose3-v3 @ 2f4c5a967fd1f40fcf54ff9932343ba44a26a480`
- **Data file (`dose3-valid32/messages.jsonl`):** SHA-256 `13dc03e9f0f0b39385e23f11fea7766410d37def58266871c9bffbd0783f8e47` (`357` rows: `201` self-replay + `76` `bmin-self-gated` + `40` `runtime-options-valid` + `40` `runtime-options-repair`; `0` generic rows; `0` probe tool/app/text overlap; `clean_rows --sft refused=0`; `r5bank=0`; script share `0.6781` packed / `0.6846` whole under `last-assistant-only`).
- **Config (`modal_launch/peer_h1_modal.py::valid1_sft_and_merge`, `climb/peer-valid1 @ 9f9acfa2ef710874c92c35df85f883a1bdfa9c3f`):** `train_on_last_assistant_only: true`, `chat_template: qwen3.8-sft-thinking-off.jinja` (`force_chat_template: true`), LoRA `r=64, alpha=128`, targets `[q,k,v,o,gate,up,down]_proj`, `epochs=3` (`48` steps), `lr=3e-5` (cosine, `warmup_steps=2`), `per_device_train_batch_size=1`, `gradient_accumulation_steps=2`, `max_length=8192`, `packing=true`, `seed=42`, `data_seed=42`, `test_size=0.01` (`353` train / `4` val), `2x H100!` (`fsdp_reshard_after_forward: true`).
- **Run & Parent Artifact:** App `<modal app>` (`0.2933 H100-h`, wall `527.9s` SFT + `311.8s` CPU merge) -> `bake/20261209-231955-valid-jev3-dose3-v32-2f4c5a967-sft-Qwen3.8-27B/merged-sft-final` (**parent digest `23ff0b0ff21b502e8e48a119478c27fd6554741f4c67a338b7011ad90fb5f055`**).
- **Stage-1 diagnostic probe (`dfd5bf82`, zero tool overlap):** `<modal app>` (`0.1204 H100-h`, `433.3s`) -> `2/72` Turn-1 -> **`0/72` (`0.0%`)** final invalid.

---

## 3. Stage 2 — `JEV-3c` Multi-Primitive Brier Calibration + Retention + CPU Fold

- **Retention base (`dose3-valid32/retention.messages.jsonl`):** SHA-256 `a3108d57d20fddffc563954c6c30238c0d017572018ce6a6035543e04202fde3` (`317` 1-turn rows, `0` repair rows).
- **Stage-2 bundle (`valid_jev_stage2.rows.jsonl`):** SHA-256 **`3ec45707e7ad6e6277d23105f9f5b9ddb9fad9c7db96297dc8b39c394a04ff82`** (`973` rows = `594` `JEV-3c` judge items [`562` train / `32` holdout, `361` clear] + `317` `v3.2` 1-turn retention + `62` `JEV-3c` J1/plumbing retention = `379` retention rows).
- **`FIT_CFG` (`twin_train.py` unchanged; `climb/peer-jev @ 014e9b134ee4`, `brier-cal-v1`):** `epochs=2`, `items_per_step=16` (`36` steps/epoch, **`72` total steps**), `micro_rows=20`, `learning_rate=6e-5`, `warmup_steps=4`, `max_grad_norm=1.0`, `lora_r=64`, `lora_alpha=128`, targets `[q,k,v,o,gate,up,down]_proj`, `gradient_checkpointing=true`, `loss: {w_brier: 1.0, w_kl: 4.0, w_rot: 0.25, w_ret: 0.5, anchor_mask: "clear", allow_fixed_labels: true}`, `1x H100!`, seeds `42..46` (`s42` schedule SHA `d6f48d04b4c1`, `lora_init_sha256 111f6fee70fe`, `ref_sha256 85dcac68dfcf`).
- **Wrapper commits:** Stage 1 & preregs `climb/peer-valid1 @ 9f9acfa2e` (addendum `8fb79baa`) / `cf36836c9` (`SHIP-RULE-3-1210.md`); Stage 2 `climb/peer-jev @ 014e9b134`; Local Jev eval `climb/peer-jev-r3win @ 688b5bb2b`; Published headline `54c7dceab` (`launch_step6_headline.sh`).

---

## 4. Complete App ID Ledger, Results & Physical GPU Meters (`s42..s46`)

| Seed / Role | Stage-2 Fit App (Digest, H100-h) | Workflow Headline (`54c7dceab`, s0-2) | Code Headline (disclosed, s0-2) | Local Jev Suite (`a,a2,b,c`) | Dynamic Probe (`dfd5bf82`, 0 overlap) | `general_check` (`served`, s1-3) |
|---|---|---|---|---|---|---|
| **s42 (gate / candidate)** | `<modal app>` (`83678d8e`, `0.6503h`) | `<modal app>` (`0.2266h`) -> **`281.3`** (`286/280/278`) | `<modal app>` (`0.1951h`) -> `268.3` (`255/272/278`) | `<modal app>` (`0.2241h`) -> Part B PASS (`noul 0.1423`, `pick 0.1633`); A `6/14`, A2 `12/16` | `<modal app>` (`0.0964h`) -> **`1/72`** (`1.4%`) | `<modal app>` (`0.1879h`) -> **`0.9092`** (`0` drops) |
| **s43 (dev)** | `<modal app>` (`80cd2747`, `0.6426h`) | `<modal app>` (`0.2359h`) -> **`283.7`** (`287/284/280`) | `<modal app>` (`0.2195h`) -> `266.7` (`260/271/269`) | `<modal app>` (`0.2126h`) -> Part B PASS (`noul 0.1287`, `pick 0.1597`); A `5/14`, A2 `12/16` | `<modal app>` (`0.1202h`) -> **`0/72`** (`0.0%`) | — |
| **s44 (dev)** | `<modal app>` (`26b93024`, `0.5842h`) | `<modal app>` (`0.2072h`) -> **`285.3`** (`281/284/291`) | `<modal app>` (`0.2106h`) -> `264.7` (`257/262/275`) | `<modal app>` (`0.1986h`) -> Part B PASS (`noul 0.1239`, `pick 0.1412`); A `6/14`, A2 `13/16` | `<modal app>` (`0.1020h`) -> **`2/72`** (`2.8%`) | — |
| **s45 (confirm)** | `<modal app>` (`a19a5888`, `0.7146h`) | `<modal app>` (`0.2463h`) -> **`280.7`** (`279/281/282`) | `<modal app>` (`0.2081h`) -> `273.0` (`266/279/274`) | `<modal app>` (`0.1892h`) -> Part B PASS (`noul 0.1268`, `pick 0.1461`); A `6/14`, A2 `13/16` | `<modal app>` (`0.1208h`) -> **`0/72`** (`0.0%`) | `<modal app>` (`0.1871h`) -> **`0.8983`** (`0` drops) |
| **s46 (confirm)** | `<modal app>` (`f36fbd0a`, `0.6636h`) | `<modal app>` (`0.2375h`) -> **`287.0`** (`284/289/288`) | `<modal app>` (`0.2046h`) -> `277.0` (`273/275/283`) | `<modal app>` (`0.2132h`) -> Part B PASS (`noul 0.1494`, `pick 0.1801`); A `6/14`, A2 `14/16` | `<modal app>` (`0.1207h`) -> **`1/72`** (`1.4%`) | `<modal app>` (`0.1899h`) -> **`0.9066`** (`0` drops) |

- **GPU Meter Totals (Modal physical H100 allocation wall for metered jobs; container wall for probe/gencheck; CPU merges = `0.0 H100-h`):**
  - **Single candidate (`s42`) end-to-end training:** **`0.9436 H100-h`** (`0.2933` Stage 1 + `0.6503` Stage 2); `s42` full eval battery: **`0.9302 H100-h`**.
  - **Full 5-seed arm (`s42..s46`) totals:** Training **`3.5486 H100-h`** (`0.2933` S1 + `3.2553` 5×S2) | Evals **`4.4745 H100-h`** (`0.1204` S1 probe + `4.3541` 5-seed evals) | **Grand total: `8.0231 H100-h`**.
- **Summary Means:** Confirmation set (`s45, s46`): WF **`283.8/300`** (`+17.0` vs BA4 `266.8`), Code `275.0/300`, Probe **`0.5/72`** (`0.7%`), General `0.8983 / 0.9066` (`0` clear drops). All 5 seeds (`s42..s46`): WF **`283.6/300`** (`min 280.7`, `max 287.0`), Code `269.9/300`, Probe **`0.8/72`** (`1.1%`).

---

## 5. Provenance & Clean-Room Audit (Full Stage-2 Bundle `3ec45707`, All `973` Rows)

Audited on the exact Stage-2 training bundle `<scratch>/valid_jev_stage2.rows.jsonl` (SHA-256 `3ec45707e7ad6e6277d23105f9f5b9ddb9fad9c7db96297dc8b39c394a04ff82`, `973` rows = `594 kind=item` + `379 kind=retention`, `0` unclassified) using `clean_rows.py` at `x-clean/dose3-v3 @ 9351ed308` (with `2fa7ff89f` validator and `8eff45a2a` clean Qwen3.8 paraphrases):

### 5.1 Complete Row-by-Row Source Accounting (`973 / 973`)

| Slice | Kind | Rows | Source & Provenance Verification |
|---|---|---:|---|
| **BA4-clean Brier v2 choice items** | `item` | **`300`** | `279 judge/composed/*` + `21 judge/generator/*` (`200` clear / `100` unclear). **Confirmed BA4-clean Brier v2 (`4cceb4a07082ef81aa0b0822cc60c3961cf5d2a49a9ff7be2af749a162c19622`), NOT original BA4 (`702de78b293c50b6...`):** **`300 / 300`** full-JSON exact match to `4cceb4a0` (`300 / 300` ID match), **`0 / 300`** full-JSON match to legacy original BA4 `702de78b`. |
| **J3 multi-primitive judge items (`jev/j3/*`)** | `item` | **`294`** | `114 jev/j3/pick`, `100 jev/j3/noul`, `80 jev/j3/score` (`177` clear / `117` unclear). Built from clean `Qwen/Qwen3.8-27B` `train_texts_qwen38.jsonl` 80% train split (`jev_splits.load_qwen38_split(app, "train")`; `0` untrainable bank texts). |
| **`DOSE3 v3.2` 1-turn retention** | `retention` | **`317`** | `201 self-replay` (`102` IF, `16` knowledge, `83` tool_use) + `76 bmin-self-gated` + `40 runtime-options-valid`. Verified **`317 / 317` exact `messages` multiset match** to `dose3-valid32/retention.messages.jsonl` (`a3108d57d20fddffc563954c6c30238c0d017572018ce6a6035543e04202fde3`). |
| **J1 multi-primitive JS scripts (`jev/j1/*`)** | `retention` | **`26`** | `6 js-batch-bool-score`, `6 js-batch-choice-bool`, `5 js-bool-noul-band`, `4 js-choice-handover`, `3 js-score-0to3`, `2 js-map-classify-sift`. **Authored deterministically by `recipe/jev_track/build_jev_js_sft.py` (`climb/peer-jev @ e87bb8fc4`)** from hand-coded Python JS templates parameterized over clean `split=="train"` worlds + clean `Qwen/Qwen3.8-27B` train bank texts, compiler- (`842ec2db70`) and Node-host-verified — **zero model/LLM generation**. |
| **`halo_worlds.compose` clean plumbing** | `retention` | **`36`** | `jev/jev3c/plumbing-dual-js/*` (`6` apps × `6` scenarios: `claims`, `fleet`, `grants`, `library`, `rentals`, `repairs`), deterministically emitted by `halo_worlds.compose` (`fam.script()`) via `build_jev3c_bundle.py`, dual-verified on QuickJS + JS-to-DSL — **zero model/LLM generation**. |
| **Total** | | **`973`** | `594` `item` (`377` clear / `217` unclear; `562` train / `32` holdout) + `379` `retention` (`0` unclassified). |

### 5.2 Official `clean_rows.py check` Results (`x-clean/dose3-v3 @ 9351ed308`)

- **`clean_rows.py check --brier` (full bundle `3ec45707`, `973` rows):** `rows=973, refused=114, by_reason={"question not the generator's": 114}`.
  - **`0`** `untrainable bank text`, **`0`** `teacher item`, **`0`** `options not the spec's`.
  - Slice-by-slice check: `300` BA4-clean `4cceb4a0` (`refused=0`), `100` `jev/j3/noul` (`refused=0`), `80` `jev/j3/score` (`refused=0`); **`114 / 114` refusals are exclusively `jev/j3/pick`**, whose multi-option `pick(allowNone)` prompt wording intentionally differs from the single-question generator spec checked by `--brier`.
- **`clean_rows.py check --sft` (all `379` retention rows):** `rows=379, refused=0, by_reason={}` (`317` `v3.2` retention `refused=0`; `26` J1 scripts `refused=0`; `36` `jev3c` plumbing `refused=0`).

### 5.3 `1017` / DeepSeek Bank-Text & 3-Way Paraphrase Audit

| Corpus Checked | Stage-2 Bundle `3ec45707` (`973` rows) | Stage-1 `DOSE3 v3.2` `13dc03e9` (`357` rows) |
|---|---:|---:|
| Untrainable `DeepSeek-V4.1-Flash-1017` bank texts (`10,399` texts across all apps) | **`0 / 973`** | **`0 / 357`** |
| `1017` task paraphrases (`4c9933bc9`, `288` strings, SHA `7f36a5ba`) | **`0 / 973`** | **`0 / 357`** |
| `DeepSeek-v4-flash` task paraphrases (`62314a05c`, `282` strings) | **`0 / 973`** | **`0 / 357`** |
| Teacher / `deepseek` / `1017` string or `clean_rows.TEACHER` hits | **`0 / 973`** | **`0 / 357`** |
| Clean `Qwen/Qwen3.8-27B` task paraphrases (`8eff45a2a`, `285` strings, SHA `683fbf4a`) | **`76 / 973`** (`76/76` `bmin-self-gated`) | **`76 / 357`** (`76/76` `bmin-self-gated`) |
