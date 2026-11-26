<div align="center">

# EuroVL

**European vision-language models, trained with Megatron-Bridge**

[Documentation](docs/models/euro_vl/index.md) | [Models](#models) | [Quickstart](#quickstart) | [Evaluation](evals/README.md) | [Upstream Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge)

</div>

EuroVL joins a **MoonViT-SO-400M** vision encoder to a decoder-only language model through a
patch-merging MLP connector. It reads images at native resolution, multi-image documents and video,
and is trained for English and the 24 official EU languages. The language backbone is either
**EuroLLM** (multilingual European) or **Qwen3** (a reference arm for the same recipe).

This repository is the EuroVL fork of NVIDIA's
[NeMo Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge): the model, recipes, data
pipeline and evaluation harness live here, on top of the upstream library.

## Models

| Model | Language backbone | Vision encoder | Hugging Face |
| --- | --- | --- | --- |
| EuroVL-EuroLLM-9B | EuroLLM-9B-Instruct | MoonViT-SO-400M | [utter-project/EuroVL-EuroLLM-9B](https://huggingface.co/utter-project/EuroVL-EuroLLM-9B) |
| EuroVL-EuroLLM-2B | EuroLLM-1.7B-Instruct | MoonViT-SO-400M | [utter-project/EuroVL-EuroLLM-2B](https://huggingface.co/utter-project/EuroVL-EuroLLM-2B) |
| EuroVL-Qwen3-8B | Qwen3-8B | MoonViT-SO-400M | [utter-project/EuroVL-Qwen3-8B](https://huggingface.co/utter-project/EuroVL-Qwen3-8B) |
| EuroVL-Qwen3-2B | Qwen3-1.7B | MoonViT-SO-400M | [utter-project/EuroVL-Qwen3-2B](https://huggingface.co/utter-project/EuroVL-Qwen3-2B) |

The checkpoints are internal research snapshots in private repositories; model cards with
evaluation results come with the release.

## What EuroVL adds

* **Message-tree packing**: a clip with several independent annotations is encoded once, and each
  annotation attends only to the clip and itself ([design notes](docs/models/euro_vl/message-tree-packing.md)).
* **CornerAttentionPool (CAP)**: opt-in video token pooling, 9 patches per token instead of 4, with
  equal-pixel (CAP-eq) and frame-difference (CAP-T) variants.
* **Interleaved M-RoPE** for both EuroLLM and Qwen3 backbones.
* **9B and 8B at tensor parallelism 2** with sequence parallelism and data-parallel communication overlap.
* **Training-data handling**: 1/sqrt(N) loss weighting, train-only JPEG augmentation, a minimum image
  token count, and Energon data loading that resumes without replaying the stream.

All of it is described in the [EuroVL documentation](docs/models/euro_vl/index.md); the
[architecture trace](docs/models/euro_vl/architecture-trace.md) follows the model end to end.

## Quickstart

### Use a model

```python
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

repo = "utter-project/EuroVL-Qwen3-2B"
processor = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16)

messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe the image."}]}]
text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
inputs = processor(text=[text], images=[image], return_tensors="pt")  # image: a PIL image
out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
print(processor.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

The model code ships with each checkpoint (`trust_remote_code=True`); `flash-attn` is optional.

### Train

Training runs in two stages, projector alignment then full SFT, with one recipe per backbone and stage
in [`recipes/euro_vl/euro_vl.py`](src/megatron/bridge/recipes/euro_vl/euro_vl.py):

| Stage | EuroLLM backbone | Qwen3 backbone |
| --- | --- | --- |
| Projector alignment | `euro_vl_2b_pa_sft_config`, `euro_vl_9b_pa_sft_config` | `qwen3_euro_vl_pa_sft_config`, `qwen3_euro_vl_8b_pa_sft_config` |
| Full SFT | `euro_vl_2b_sft_config`, `euro_vl_9b_sft_config` | `qwen3_euro_vl_2b_sft_config`, `qwen3_euro_vl_8b_sft_config` |

```bash
uv run python -m torch.distributed.run --nproc_per_node=4 scripts/training/run_recipe.py \
    --recipe qwen3_euro_vl_2b_sft_config --step_func vlm_step
```

Multi-node Slurm launchers: [`scripts/slurm_eurollm_sft_full_64n.sh`](scripts/slurm_eurollm_sft_full_64n.sh)
and [`scripts/slurm_qwen3_sft_full_64n.sh`](scripts/slurm_qwen3_sft_full_64n.sh). Data comes from
Megatron-Energon datasets blended by a `mixture.yaml` ([data pipeline](docs/models/euro_vl/index.md#data-pipeline)).

### Evaluate

The harness covers image, multi-image, video, OCR, text and EU-multilingual benchmarks with lmms-eval,
VLMEvalKit, MEGA-Bench and lm-eval. Start with [`evals/README.md`](evals/README.md), then
[`evals/vision`](evals/vision/README.md) and [`evals/text`](evals/text/README.md). The `skills/eval-*`
guides cover exporting checkpoints, running suites, re-scoring and reviewing results.

## Where things live

| Path | Contents |
| --- | --- |
| [`src/megatron/bridge/models/euro_vl/`](src/megatron/bridge/models/euro_vl/) | Model, MoonViT, M-RoPE, video pooling, HF conversion and processor |
| [`src/megatron/bridge/recipes/euro_vl/`](src/megatron/bridge/recipes/euro_vl/) | Training recipes |
| [`src/megatron/bridge/data/energon/`](src/megatron/bridge/data/energon/) | Energon data provider and task encoders |
| [`scripts/`](scripts/) | Slurm launchers, probes, the Hugging Face release bundler (`scripts/eurovl/`) |
| [`evals/`](evals/) | Evaluation harness, tasks and dashboard sources |
| [`docs/models/euro_vl/`](docs/models/euro_vl/) | EuroVL documentation |
| [`skills/`](skills/) | Guides for recurring tasks (evaluation, training, debugging) |

## Built on NeMo Megatron-Bridge

Megatron-Bridge is NVIDIA's PyTorch-native bridge between Hugging Face and Megatron-Core, with
checkpoint conversion and optimized training recipes. Its own README is kept in
[`docs/upstream-readme.md`](docs/upstream-readme.md), and the upstream project lives at
[NVIDIA-NeMo/Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge). Installation, the
container and the Megatron-Core submodule work as described there.

Licensed under the Apache License 2.0, like the upstream project ([LICENSE](LICENSE)).
