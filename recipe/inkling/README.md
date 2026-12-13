# Training Inkling-2-Mini

From the checkout root, set `HALO_SCRATCH` to a writable directory with room for the base model, checkpoints and its Hub cache. Run `bash recipe/inkling/train.sh` on one H200. The script uses the Hopper 1.3.1 training image by digest, applies the three runtime changes from White Circle Halo PR [#407](https://github.com/whitecircle/halo/pull/407), then runs the image’s SFT trainer on the committed data. The CPU input check is `python recipe/inkling/train.py --verify`. It needs PyYAML.

The checked-in YAML has the SHA-256 recorded before launch. The driver relocates only the local model, dataset and output paths. The producer used seed and data seed 44, rank 16, alpha 32, zero LoRA dropout, learning rate 0.0003, two warmup steps followed by a constant rate, and two epochs. Only the last assistant reply receives loss. The clean fit uses 563 documents in their original order. The trainer records its packed count and terminal update. The 48 projections are q/k/v/o on physical layers 6 through 17. Training omitted an effort field, so the native template used its default header, 0.9. Both evaluation roles use effort NONE (0).

The terminal checkpoint is converted to the static engine adapter. The exporter checks both LoRA tensors of each projection against the source. It folds the native scaling factor 2 into B, writes rank 16 and alpha 16, and leaves effective scaling unchanged. Training and conversion use Hopper 1.3.1; the shipped adapter runs with the unmodified dedicated 1.3.0 inference image. A new stochastic fit may produce different weights. The released adapter and its two file hashes identify the measured artifact.

Run `python recipe/inkling/generation/check_inputs.py` from the repository root to verify both input turns against the filtered task pool. The earlier whole-string cleaner missed bank text embedded in structured inputs. A field-level reconstruction identified the 70 removed training rows.

## Regenerating training messages

Replaying the checked-in training rows rebuilds the fit. Resampling the data is optional. The two compressed sampler pools preserve row order and continued sample indices; their union is 742 training tasks. We removed 71 tasks whose prompt inputs depended on a retired text bank. Of these, 70 had yielded a selected script. The 563 remaining conversations kept their original bytes. The sampling-position map preserves the original seed assigned to each retained occurrence. Serve the registered stock revision on the sampling image `public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133-1.3.1` with quantization `inkling2`, context 16384, the Inkling reasoning parser and the public base model name. Use no tool-call parser. The sampler tokenizes the unmodified conversation at effort NONE, appends token IDs 200001 and 200004, then samples with temperature 0.8, top-p 0.95, top-k 20, 3,072 output tokens, and a −100 bias on IDs 200049 and 200057. It writes one line per draw. Use Node 24.22.3 on the verifier host.

```bash
g=recipe/inkling/generation
python "$g/sample.py" --endpoint http://127.0.0.1:8000 --out samples.jsonl
gzip -dc "$g/tasks.jsonl.gz" > tasks.jsonl
python "$g/verify.py" --tasks tasks.jsonl --samples samples.jsonl --out-dir verified \
  --tag mini-direct --n-wf-seeds 10 --max-per-task 1 --pick-mode median
python "$g/assemble.py" verified/sft_direct_nothink.jsonl training.jsonl
```

The verifier compiles a first reply, executes it in training worlds against a deterministic oracle and checks the QuickJS run. It deduplicates normalized scripts and picks the middle script by length per solved task. The final checker tests the selected messages against normalized exclusions. Its published dictionary contains SHA-256 hashes only. The released rows came from the core and composed families, all verified on ten worlds. The original verifier tried up to four worlds on the runtime-options and filter-write branches; neither supplied an accepted script in this fit. New draws may differ even with fixed seeds.

## Credits

The base model and its tokenizer are from Thinking Machines. The training text bank used stock Qwen3.8-27B. All task requests in the fit follow canonical templates. Improved using Qwen. The 563 assistant replies came from stock Mini. Upstream Halo PR #407 supplies Mini-to-vLLM adapter sync and export, revision `93c3ccb49c21c49b23cb788464c787cca46fe046`. See the upstream Halo license and Apache-2.0 text in the repository root. The bundled generation compiler is AgentRun DSL build `842ec2db70`, under Apache-2.0, with Acorn (MIT) and TypeBox (MIT). The evaluation bridge and QuickJS host retain their notices and licenses.
