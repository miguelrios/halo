<!-- SOUP-2's recipe card as written after its confirmation, scrubbed with competition/evidence/scrub.py (Modal app
ids, volume and machine paths, agent and people names). Source sha256 fe194c14...; the rebuild is recipe/soup2.py and
`bash recipe/soup2_chain.sh` (recipe/README.md, "soup2"). -->

# `SOUP-2` Recipe & Packaging Provenance Card (`2026-12-10`)

- **Status:** **PROVISIONAL CANDIDATE (`SHIP-RULE-6-1210` PASS, PROVISIONAL-PENDING-OWNER)** — Replaces `RFT-1 s42` (`e4997fbf`) under frozen [SHIP-RULE-6-1210.md](SHIP-RULE-6-1210.md) (`0444`, SHA `6f1192f0a448`, committed at `9cdc57b5b`). Ready for packaging agent (Package D).
- **Branch / Owner:** `climb/peer-valid1` / Peer.

---

## 1. Merged Model Artifact (`SOUP-2`)

| Field | Value |
|---|---|
| **Volume path** | `models/20261210-soup2-rft1-5fit-uniform-Qwen3.8-27B` (Modal volume `<cache volume>`) |
| **Merged `dir_sha256`** | `7ad09c828ff962ad7fb8b9db1622cdd6397ade5f729b1706a9af9d7ac63772de` (`7ad09c82`) |
| **vLLM served `weights_id`** | `20261210-soup2-rft1-5fit-uniform-Qwen3.8-27B@sha256:eb147a9e00a1d4565f35ea64531920a8e0343d7ed3cc60634195f6077bea70fd` |
| **Merge method** | Uniform `1/5` (`[0.2, 0.2, 0.2, 0.2, 0.2]`) CPU streaming FP32 accumulate -> BF16 across all 12 shards (`1,199` tensors, `delta_l2_vs_s42 = 4.783663`, `0.00` GPU H100-h, `381.1s`) |
| **Merge script & SHA-256** | `modal_launch/soup2_merge_modal.py` — SHA-256 `e36d0293f6206061d52a264d8971f1f50d7c41da441f4b7f022d6f34b9a36a51` (committed at `climb/peer-valid1 @ 6f1db82d2`) |
| **Merge Modal App & Record** | `<modal app>` — volume `/mnt/halo/soup2/merge_record.json`, local copy `<home>/merge_record.json` |
| **Preregistration** | [SOUP-2-PREREG-1210.md](SOUP-2-PREREG-1210.md) (`0444`, SHA `25799ebf1e4ecb394bed91eb431d2d594d03c636c89aa2839f6f6ab647e7fce1`) |

### Merged Safetensors Shard SHA-256s (`12` shards)
- `model-00001-of-00012.safetensors`: `c65db13bbad3a898cd21730af53eab4550535898966872401d5c0857d714d25a`
- `model-00002-of-00012.safetensors`: `bff66780bd5a8c7f3eb86e30aae4de962acad823aaa779e3db6e32b4d16978ec`
- `model-00003-of-00012.safetensors`: `69ea8415710fba7299e2783f1dccb7172cfd9a1c224f1d3a3296c2ea2e2fd005`
- `model-00004-of-00012.safetensors`: `37e0c86f517e6f43d50f8b1ba6ed18871a9c2d3f69399e4c508d6f31d43ea04f`
- `model-00005-of-00012.safetensors`: `ed75b4d00ac5e0e3c83d98b51a2afc3e6016ffc41640be8a06a50a2d8d9123cd`
- `model-00006-of-00012.safetensors`: `a2ec556f5036f67713ffafc46a4a89ae0aeba18025df0f6f62d6f6e619546054`
- `model-00007-of-00012.safetensors`: `1b3dbe7a593648f365cf90cca84bcece6bb104af97782e51ec764572507535a3`
- `model-00008-of-00012.safetensors`: `2f7f0dbd0f404756092ab2cfe7f2b7a03735c41cbc92bdb7958f8c67ff9588a0`
- `model-00009-of-00012.safetensors`: `a68838d37a5c786a9f814a4778aaebf86c00bebc1f65e4c564b8b8967e7fde7c`
- `model-00010-of-00012.safetensors`: `f7e1b5fe5c3603fee81318bd247529ed1c219250c7e5b45113b65e0a864e799a`
- `model-00011-of-00012.safetensors`: `6580d7a2e2d43af4984252c1b3f1fb6ac8df1951a02803fe3cb17fcc120fd9ca`
- `model-00012-of-00012.safetensors`: `1d3479509e21494658f9b64d317f5ea8e55c4025d28c702d6c4d0b356ce8ea06`

---

## 2. Exact Five Parent Fits (`RFT-1 s42..s46`, Uniform 1/5 Weight, Zero Seed Selection)

All five members descend from the identical `RFT-1` Stage-1 parent (`bake/20261210-061355-rft1-replace76-sft-Qwen3.8-27B/merged-sft-final`, digest `15cc44756c0722df5966b427508ab2ca58ddad09ec5ec109094a35a72a1e8331`, Stage-1 rows SHA `33a6b68c`, app `<modal app>`; base `Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0`) and identical `RFT-1` Stage-2 bundle (`rft1_stage2.rows.jsonl`, `998` rows, SHA `babe9c059285ccf29ed3b8949d58727a22f24ad22ddf7decc069047ff6d2c8f0`; see [RFT-1-RECIPE.md](RFT-1-RECIPE.md) for complete data/training provenance):

| Seed | Modal App | Volume Weights Path | Fold `serving_digest` | Stage-2 Record Path (Local Filtered) |
|---|---|---|---|---|
| `s42` | `<modal app>` | `models/20261210-062943-rft1-replace76-72step-s42-Qwen3.8-27B` | `e4997fbf2a3655f278b6518a28b3ff3f6db0eb94118ce6b29b26d9f07338075f` | `<home>/stage2-record.json` |
| `s43` | `<modal app>` | `models/20261210-065820-rft1-replace76-72step-s43-Qwen3.8-27B` | `ce1915c5ab70f51a060c8168f8765ce7e597b0c4bb155b69053f01d37d581d18` | `<home>/jev_stage2_latest.json` |
| `s44` | `<modal app>` | `models/20261210-062953-rft1-replace76-72step-s44-Qwen3.8-27B` | `2b7392960d9859d56b9c1083fcf5975d545042bf93d8b52f24837530ebde2358` | `<home>/jev_stage2_latest.json` |
| `s45` | `<modal app>` | `models/20261210-073446-rft1-replace76-72step-s45-Qwen3.8-27B` | `3299bb9c0047ee77a3bfe3397ecd5ee050363c7f2667f576d7a449d9aa54524c` | `<home>/jev_stage2_latest.json` |
| `s46` | `<modal app>` | `models/20261210-073451-rft1-replace76-72step-s46-Qwen3.8-27B` | `3c3996b371584f71285bd14f7b56292f92885c2080ea38fd6f6c31eb02b047cb` | `<home>/jev_stage2_latest.json` |

---

## 3. Evaluation Evidence (All Non-Headline Gates & Discovery Headline Complete)

| Suite | Modal App | Result | Status | Local Filtered Path |
|---|---|---|---|---|
| **Discovery Headline** (`54c7dceab` bundle, s0–2; excluded from `SHIP-RULE-6` pool) | `<modal app>` | WF **`288.33/300`** (`286/289/290`, `865/900`), Code **`276.00/300`** (`280/273/275`, `828/900`), `ok=true, errored 0, invalid 0` | **PASS** (`SOUP-2-PREREG`) | `<home>/headline_summary.json` |
| **`general_check`** (`served`, s1–3) | `<modal app>` | **`0.9000`** (`IF 0.8467, K 0.9000, M 0.9733, T 0.8800`; `0` clear drops vs `ba4-clean-v2-s42-s123`, `infra 0`) | **PASS** (`>= 0.8817`) | `<home>/gencheck` |
| **Frozen Probe** (`dfd5bf82`, s0–2, `0` probe overlap) | `<modal app>` | **`1/72` T1 -> `1/72` (`1.39%`) final invalid** (`24/24, 23/24, 24/24`) | **PASS** (`<= 5/72`) | `<home>/probe` |
| **Local Jev Suite** (`a,a2,b,c`) | `<modal app>` | Part B **PASS** (`noul 0.1377, pick 0.1863 [none_rec 75.85%], score 0.1971`); Part A `14/14` oracle (`13/14` live); Part A2 `16/16` (`sift 4/4`); Part C `12/12 json, 7/12 dsl, 4/12 host` | **PASS** | `<home>/jev_eval_result.json` |
| **Confirmation Headline (i) `s0–2` re-run** (`54c7dceab` bundle, s0–2) | `<modal app>` | WF **`285.67/300`** (`284/287/286`, `857/900`), Code **`276.67/300`** (`280/273/277`, `830/900`), `ok=true, errored 0, invalid 0` | **PASS** (in `SHIP-RULE-6` pool) | `<home>/run-receipt.json` |
| **Confirmation Headline (ii) `s3–5` fresh** (`54c7dceab` bundle, s3–5) | `<modal app>` | WF **`284.67/300`** (`286/278/290`, `854/900`; `180/180` plumbing on `s5`), Code **`278.67/300`** (`284/275/277`, `836/900`), `ok=true, errored 0, invalid 0` | **PASS** (in `SHIP-RULE-6` pool) | `<home>/run-receipt.json` |
| **`SHIP-RULE-6` Official 6-Seed Confirmation Pool** (discovery EXCLUDED) | `<modal app>` + `<modal app>` | **Pooled WF `1,711/1,800 = 285.17/300`** (`> 283.87`, `+1.30`), **Pooled Code `1,666/1,800 = 277.67/300`** (`> 274.21`, `+3.46`) | **PASS (ALL CLAUSES)** | Filtered Package D root: `<home>/soup2-pkg` |

### Notes & Filtered Package D Paths
- **Descriptive all-9-seed mean (incl. discovery `<modal app>`, not used in `SHIP-RULE-6` gate):** WF `2,576/2,700 = 286.22/300`, Code `2,494/2,700 = 277.11/300`.
- **Bundle-path repro note:** All `SOUP-2`, `RFT-1`, and `VALID-JEV-3` reference headline runs executed on `modal_launch/headline_bundle_modal.py` (`54c7dceab`, `ls_tree_sha e85d9c2ff2c5`; `VALID-JEV-3 s42` wf repro check read `+1.7` vs original checkout; 5-fit `VALID-JEV-3` same-path ref = `282.20` WF / `270.87` Code; 5-fit `RFT-1` same-path ref = `283.87` WF / `274.21` Code).
- **Exact filtered Package D paths (ONLY non-fence `score.json`, `serving.json`, `summary.json`, `vllm.log` + receipts):**
  - Merge record: `<home>/merge_record.json`
  - Discovery headline (`<modal app>`, `s0–2`): `<home>/run-receipt.json`
  - Confirmation `(i)` (`<modal app>`, `s0–2` re-run): `<home>/run-receipt.json`
  - Confirmation `(ii)` (`<modal app>`, `s3–5` fresh): `<home>/run-receipt.json`
- **Fence & compliance hygiene:** Zero external teachers, zero held-out data in training, zero non-sparse local checkouts, zero Peer hits in `<scratch>/fenceguard-hits.log` (unchanged at `357`).
