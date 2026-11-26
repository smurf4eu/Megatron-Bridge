---
name: eval-checkpoint-export
description: Turn a EuroVL Megatron training checkpoint into the HF directories every eval needs (the vLLM VLM dir and the text-only LM dir), verify it is really the requested iteration, and make inference variants (image-token caps, think-block templates). Use whenever a new EuroVL checkpoint must be evaluated, an `iter_*` needs exporting, a `*_vllm` or `*_lm` dir is missing or suspect, or someone asks "export iteration N", "evaluate the latest checkpoint", "why do two checkpoints score identically", even if they don't say "export".
---

# EuroVL checkpoint export for evaluation

Every eval reads an HF directory, never a Megatron checkpoint. One training iteration becomes up to three dirs under
`/e/scratch/e-ext-2025e01-100/viveiros1/hf_models/` (below `$H`):

| Dir | What it is | Used by |
|---|---|---|
| `<tag>_export` | raw HF export from `convert_checkpoints.py export` | input to the next two |
| `<tag>_vllm` | the full VLM in the layout vLLM/lmms-eval load (weights + MoonViT code + processor) | every vision eval |
| `<tag>_lm` | the language model alone, as a `*ForCausalLM` | every text eval (lm-eval) |

Tags follow the run: `eurovl_wombat_iter28546`, `eurovl9b_wombat_iter28546`, `eurovl9b_eurollm_iter8000`,
`eurovl_quokka_iter24546`, `eurovl_eurollm_quokka_iter24546`. Training checkpoints are
`/e/scratch/e-ext-2025e01-100/viveiros1/euro_vl_runs/<run>/iter_000N/`.

## 1. Export: one script per backbone

The scripts live in `/e/scratch/e-ext-2025e01-100/viveiros1/quokka_eval/` (2B Qwen3: `sanity_check/export_eurovl_ckpt.sh`
in the repo). Each is an sbatch job (1 GPU, apptainer for megatron.core + TE) that exports, guards, and assembles:

| Backbone | Script |
|---|---|
| Qwen3-1.7B (full-mix, Quokka, WOMBAT) | `sanity_check/export_eurovl_ckpt.sh` |
| EuroLLM-1.7B | `export_eurollm_ckpt.sh` |
| Qwen3-8B (EuroVL-9B) | `export_eurovl9b_ckpt.sh`, then `post_export_eurovl9b.sh <TAG>` on a login node (merges shards, assembles, extracts the LM) |
| EuroLLM-9B | `export_eurovl9b_eurollm_ckpt.sh` |

```bash
RUN=qwen3_8b_sft_full_wombat ITER=28546 TAG=eurovl9b_wombat_iter28546 sbatch export_eurovl9b_ckpt.sh
```

**Why the scripts pass the iteration directory, not the run directory.** `AutoBridge.load_megatron_model` ignores
`latest_checkpointed_iteration.txt` and loads `max(iter_*)` under the path it is given. Rewriting the tracker once
produced an "iter_15000" export byte-identical to iter_18615, and ten benchmarks agreed to the decimal before anyone
noticed. The scripts therefore pass `.../iter_000N` and refuse to continue if its `run_config.yaml` is missing.

**The md5 guard.** After export, the script compares `model.safetensors` against every other export and refuses on a
byte-identical match. Never skip it: a wrong-iteration export cannot be detected from scores.

## 2. Extract the text LM

```bash
/e/scratch/e-ext-2025e01-100/eurovl/envs/text/bin/python evals/text/extract_language_model.py --src $H/<tag>_vllm --out $H/<tag>_lm
```

Text-only input makes M-RoPE equal 1-D RoPE, so the extracted LM computes exactly what the VLM computes on text.
Iteration 0 of an extracted LM is the backbone, bit-identical.

## 3. Check before any eval job

Run these on a login node, not inside a GPU job.

1. `cmp` the new dir's `config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`,
   `generation_config.json` (and `preprocessor_config.json` for `_vllm`) against an earlier, known-good export of the
   same run. Only the weights should differ. `quokka_eval/preflight_ckpt.sh` automates this for Quokka-style arms.
2. EuroLLM backbones: vocab must be 128512 (padded for TP); a 128000 vocab is an old, broken export.
3. Render the chat template once with `AutoTokenizer.apply_chat_template` and read the generation prompt.
4. Smoke one benchmark (`LIMIT=20`, or `PART=smoke` in the per-run submit script) before the full suite.

## 4. Inference variants (no new weights)

Make a new dir that symlinks the weights and changes one config file, so the variant is explicit in the path:

- **Image-token cap / floor**: `in_token_limit` (cap) and `min_token_limit` (floor, e.g. 336 patches) live in
  `preprocessor_config.json`. `EuroVLProcessor.from_pretrained` ignores kwargs and `EXTRA_MODEL_ARGS=max_pixels` is a
  different knob, so the file is the only place this takes effect. Example: `eurovl_wombat_iter28546_vllm_res8192`.
- **Think-block template** (`*_lm_nothink`): copy `chat_template.jinja` with the generation prompt ending
  `<|im_start|>assistant\n<think>\n\n</think>\n\n`, for models trained in the Qwen3 hybrid-think format. Render it
  to confirm the file actually took effect: `chat_template.jinja` wins over `tokenizer_config.json`.

## Traps

- `$HOME` is near its inode quota: exports, caches and logs go to scratch.
- An 8B export comes out sharded; `post_export_eurovl9b.sh` merges it tensor by tensor and verifies the merge.
- A checkpoint saved at a time limit has an odd number (EuroVL-9B "8000" is `iter_0007687`); label it as the
  dashboard does and record the real iteration in `SOURCE_ITER` inside the dir.
