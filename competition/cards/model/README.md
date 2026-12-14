---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
datasets:
  - miguelriosberrios/qwen3.8-27b-handover-train
tags: [agentrun, workflow, abstention, calibration, halo-competition]
---

# SOUP-2 · Qwen3.8-27B for AgentRun workflows

SOUP-2 writes JavaScript workflows that call tools, ask typed questions and hand uncertain cases to a person. It is the selected ft-hf submission for the White Circle Halo competition. Team lead: @miguelrios. The model serves a single merged checkpoint. Improved using Qwen.

## Paired stock comparison

Runs passed out of 300 per sampling seed on the competition's published items, with stock Qwen3.8-27B and SOUP-2 evaluated in the same job. Each cell reports **stock → SOUP-2**.

| Executor | Stock → SOUP-2 |
|---|---|
| Workflow (competition default) | 199.33 → **286.33** (seeds 0-2: 199/195/204 → 284/288/287) |
| Plain JavaScript (QuickJS) | 209.67 → **277.33** (seeds 0-2: 217/204/208 → 282/274/276) |

The workflow executor compiles the script before execution and gives the model one repair turn after a refusal. QuickJS checks syntax and can encounter runtime errors the typed compiler would have caught. The published set informed recipe selection. Reports on new sampling seeds measure variation on the same items. The frozen 72-run compiler probe recorded one final refusal. SOUP-2 scored 0.9000 on the general check with zero clear drops. The historical transfer and cost experiments in the writeup measured earlier checkpoints.

## Recipe and identity

Stock `Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0` supplied the base. Stage 1 used 201 replay rows, 80 program-generated loop and repair examples, and 101 stock-written first-shot scripts. Each new script had to compile on its first try, pass a two-seed workflow world check, run correctly in QuickJS, and pass row and overlap filters. Stage 2 calibrated four decision types with Brier loss while retaining script-writing examples.

All five RFT-1 fits (training seeds 42–46) started from the same stage-1 parent, `15cc44756c0722df5966b427508ab2ca58ddad09ec5ec109094a35a72a1e8331`. We folded each fit separately and averaged every corresponding floating tensor with weight 1/5 per fit, accumulating in FP32 and casting back to its original dtype. Each inference call uses one model. No DeepSeek or Fireworks-served text was used for training.

| Identity | SHA-256 |
|---|---|
| SOUP-2 merged directory before packaging | `7ad09c828ff962ad7fb8b9db1622cdd6397ade5f729b1706a9af9d7ac63772de` |
| Weights recorded by the scoring server | `eb147a9e00a1d4565f35ea64531920a8e0343d7ed3cc60634195f6077bea70fd` |

## Running the checkpoint

The evaluation used vLLM 0.32.0, BF16, one H100 80 GB, the Halo Qwen3.8 template, and thinking disabled. The server used `--reasoning-parser qwen3` and `--tool-call-parser qwen3_xml`. For evaluation use `chat_template_kwargs={"enable_thinking": false}`. The Hub template defaults to thinking off. Its SHA-256 is `2fb8d83459751e6f77deb32243c634d8e39287f2213208dacf44c18392e16767`, both in the Jinja file and inside the tokenizer configuration. Every weight shard retains its original digest.

From the release checkout, `HALO_SCRATCH=/path/to/large/volume bash recipe/soup2_chain.sh` verifies the inputs and rebuilds the five fits and CPU merge from stock. The submitted recipe budgets 275 minutes with two H100s and about 250 GB of scratch. The public-image rebuild completed the chain in 212.9 minutes and used 7.1253 H100-hours for the whole job. It passed all four reproduction gates. [Rebuild evidence](https://github.com/miguelrios/halo/tree/ft-hf-handover/competition/evidence/repro-soup2)

Training dataset revision: `772b8f8c3d94105b30536126e5d856f875ad628c`.

The training dataset supplies the input rows and merge configuration. [Training dataset](https://huggingface.co/datasets/miguelriosberrios/qwen3.8-27b-handover-train) · [Release code](https://github.com/miguelrios/halo/tree/ft-hf-handover)

## Licence

The model follows Qwen3.8-27B's Apache-2.0 licence. The training dataset card gives the separate licences and changes for retained SmolTalk and Nemotron prompts, including CC BY 4.0 for the NVIDIA prompts.

**Replay prompt notices.**

After an independent review of all 280 replay answers, 201 rows remain in the training data: 102 of the 120
SmolTalk prompts and 99 of the 160 Nemotron prompts (83 `tool_calling`, 16 `stem`).

REPLAY-280 includes 120 prompts selected from `HuggingFaceTB/smoltalk`, config `smol-constraints`, split `train`, by
Hugging Face, licensed under Apache License 2.0. We selected the prompts, removed the source responses,
and generated new responses with stock Qwen3.8-27B. The prompts were not written by us; Hugging Face generated them
with Qwen2.5-72B-Instruct. Source: https://huggingface.co/datasets/HuggingFaceTB/smoltalk. Improved using Qwen.

REPLAY-280 includes 160 prompts selected from NVIDIA Corporation's `nvidia/Nemotron-Post-Training-Dataset-v1`, version
1, splits `stem` and `tool_calling`, licensed under CC BY 4.0. We selected prompt rows, removed the source responses, and
generated new responses with stock Qwen3.8-27B: 120 rows from `tool_calling` and 40 from `stem`. The prompts were not
written by us. Every selected row records `license` "CC BY 4.0"; its `generator` field, which names the model that wrote
the source reply we removed, is Qwen3-235B-A22B on all 120 `tool_calling` rows and DeepSeek-R1-0528 on all 40 `stem` rows.
NVIDIA does not endorse this work. Source: https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1.
License: https://creativecommons.org/licenses/by/4.0/.

Provenance: `recipe/replay280_provenance.json` in the code fork lists each of the 280 prompts' dataset, config, split,
row index and prompt sha256, and copies each Nemotron row's own uuid, `license`, `generator`, version and category; it
holds no prompt text, and `recipe/replay280_provenance.py` rebuilds it. Revisions: the prompts were read on Dec 2
through the Hugging Face dataset viewer, which serves each dataset's default branch and returns no commit, so no
dataset revision is recorded; each source page read is pinned by sha256 instead. The citation blocks both dataset
cards ask for are under "Citation" below.

**Citation.**

The replay prompts come from two public datasets whose cards ask for these citations, copied exactly as the cards give
them.

SmolTalk (`HuggingFaceTB/smoltalk`):

```bibtex
@misc{allal2025smollm2smolgoesbig,
      title={SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model},
      author={Loubna Ben Allal and Anton Lozhkov and Elie Bakouch and Gabriel Martín Blázquez and Guilherme Penedo and Lewis Tunstall and Andrés Marafioti and Hynek Kydlíček and Agustín Piqueres Lajarín and Vaibhav Srivastav and Joshua Lochner and Caleb Fahlgren and Xuan-Son Nguyen and Clémentine Fourrier and Ben Burtenshaw and Hugo Larcher and Haojun Zhao and Cyril Zakka and Mathieu Morlon and Colin Raffel and Leandro von Werra and Thomas Wolf},
      year={2025},
      eprint={2502.02737},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2502.02737},
}
```

Nemotron-Post-Training-Dataset-v1 (`nvidia/Nemotron-Post-Training-Dataset-v1`), the model and the dataset:

```bibtex
@misc{bercovich2025llamanemotronefficientreasoningmodels,
      title={Llama-Nemotron: Efficient Reasoning Models}, 
      author={Akhiad Bercovich and Itay Levy and Izik Golan and Mohammad Dabbah and Ran El-Yaniv and Omri Puny and Ido Galil and Zach Moshe and Tomer Ronen and Najeeb Nabwani and Ido Shahaf and Oren Tropp and Ehud Karpas and Ran Zilberstein and Jiaqi Zeng and Soumye Singhal and Alexander Bukharin and Yian Zhang and Tugrul Konuk and Gerald Shen and Ameya Sunil Mahabaleshwarkar and Bilal Kartal and Yoshi Suhara and Olivier Delalleau and Zijia Chen and Zhilin Wang and David Mosallanezhad and Adi Renduchintala and Haifeng Qian and Dima Rekesh and Fei Jia and Somshubra Majumdar and Vahid Noroozi and Wasi Uddin Ahmad and Sean Narenthiran and Aleksander Ficek and Mehrzad Samadi and Jocelyn Huang and Siddhartha Jain and Igor Gitman and Ivan Moshkov and Wei Du and Shubham Toshniwal and George Armstrong and Branislav Kisacanin and Matvei Novikov and Daria Gitman and Evelina Bakhturina and Jane Polak Scowcroft and John Kamalu and Dan Su and Kezhi Kong and Markus Kliegl and Rabeeh Karimi and Ying Lin and Sanjeev Satheesh and Jupinder Parmar and Pritam Gundecha and Brandon Norick and Joseph Jennings and Shrimai Prabhumoye and Syeda Nahida Akter and Mostofa Patwary and Abhinav Khattar and Deepak Narayanan and Roger Waleffe and Jimmy Zhang and Bor-Yiing Su and Guyue Huang and Terry Kong and Parth Chadha and Sahil Jain and Christine Harvey and Elad Segal and Jining Huang and Sergey Kashirsky and Robert McQueen and Izzy Putterman and George Lam and Arun Venkatesan and Sherry Wu and Vinh Nguyen and Manoj Kilaru and Andrew Wang and Anna Warno and Abhilash Somasamudramath and Sandip Bhaskar and Maka Dong and Nave Assaf and Shahar Mor and Omer Ullman Argov and Scot Junkin and Oleksandr Romanenko and Pedro Larroy and Monika Katariya and Marco Rovinelli and Viji Balas and Nicholas Edelman and Anahita Bhiwandiwalla and Muthu Subramaniam and Smita Ithape and Karthik Ramamoorthy and Yuting Wu and Suguna Varshini Velury and Omri Almog and Joyjit Daw and Denys Fridman and Erick Galinkin and Michael Evans and Katherine Luna and Leon Derczynski and Nikki Pope and Eileen Long and Seth Schneider and Guillermo Siman and Tomasz Grzegorzek and Pablo Ribalta and Monika Katariya and Joey Conway and Trisha Saar and Ann Guan and Krzysztof Pawelec and Shyamala Prayaga and Oleksii Kuchaiev and Boris Ginsburg and Oluwatobi Olabiyi and Kari Briski and Jonathan Cohen and Bryan Catanzaro and Jonah Alben and Yonatan Geifman and Eric Chung and Chris Alexiuk},
      year={2025},
      eprint={2505.00949},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2505.00949}, 
}
```

```bibtex
@software{NemotronPostTrainingDatasetV1,
      author = {Nathawani, Dhruv and Gitman, Igor and Majumdar, Somshubra and Bakhturina, Evelina and Sunil Mahabaleshwarkar, Ameya and and Zhang, Jian and Polak Scowcroft, Jane},
      title = {{Nemotron-Post-Training-Dataset-v1}},
      version = {1.0},
      publisher = {{NVIDIA}},
      year = {2025}, month = July,
      url = {https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1}
}
```
