# evals/text — text-only capability track

Checks whether multimodal training degrades the LLM's text abilities. Runs **lm-evaluation-harness** (vLLM backend)
on the language model extracted from each checkpoint. With no image, M-RoPE positions have t=h=w, so the extracted
`*ForCausalLM` computes exactly what the VLM computes on text-only input.

**Initial list, subject to change.** Storage, envs and the results sheet are described in `../README.md`.

```
text/
  tasks/ifbench/   custom lm-eval task (IFBench is not in lm-eval); scored with IFBench's own checkers
  slurm/           run_lm_eval.sh (model-agnostic: MODEL=..., TASKS=..., LIMIT=..., EXTRA_MODEL_ARGS=...)
```

| Category | Benchmarks | lm-eval task |
|---|---|---|
| Instruction Following | IFEval, IFBench | `ifeval`, `ifbench` (custom) |
| General & Domain-Specific Knowledge | MMLU, MMLU-Pro, GPQA | `mmlu`, `mmlu_pro`, `gpqa_main_zeroshot` (gated) |
| Mathematical Reasoning | _TBD_ | candidates: GSM8K, MATH-500, AIME |
| Coding | _TBD_ | candidates: HumanEval(+), MBPP(+), LiveCodeBench |
| Multilingual | _TBD_ | candidates: Global-MMLU, INCLUDE, MGSM, Belebele (EU-language subsets) |
| **Avg.** | mean of category averages | |

## Models
- Reference: Qwen3-VL-2B-Instruct and Kimi-VL-A3B-Instruct, language model extracted.
- EuroVL checkpoints: LLM extracted from the HF export (`language_model.*`).
- Base LLMs (EuroLLM-1.7B-Instruct, Qwen3-1.7B) as the "no multimodal training" reference.

## Running
```bash
MODEL=<extracted LLM dir> LIMIT=20 sbatch evals/text/slurm/run_lm_eval.sh              # smoke
MODEL=<extracted LLM dir> EXTRA_MODEL_ARGS=enable_thinking=False sbatch evals/text/slurm/run_lm_eval.sh   # Qwen3 family
```
Default split over 4 GPUs: `mmlu_pro` | `mmlu` | `ifeval,ifbench` | `gpqa_main_zeroshot`.

## Pitfalls (several carried over from `evaluations/base_vs_instruct`)

- **Never run two `humaneval*` scorers against one `HF_METRICS_CACHE`.** HF `evaluate` keys its scratch
  arrow file on the metric name alone (`code_eval/default/default_experiment-1-0.arrow`; lm-eval passes no
  `experiment_id`), so concurrent code_eval processes write and delete the SAME file and the slower one dies
  with `FileNotFoundError` on `os.remove` — after generating every answer, and taking the results json of every
  other task in that process with it. Three concurrent checkpoint jobs on 2026-10-12 lost two IFBench runs this
  way. `run_lm_eval.sh` now sets a per-job, per-GPU `HF_METRICS_CACHE`; keep it that way.
- Qwen3-family chat models: pass `enable_thinking=False`. Otherwise IFEval/IFBench score the `<think>` block and
  generative tasks truncate mid-reasoning.
- Instruct checkpoints run with `--apply_chat_template`. Don't force one `--num_fewshot` across tasks; use each
  task's default.
- IFBench's `instructions_util` calls `nltk.download()` at import. Compute nodes are offline, so NLTK data is
  pre-fetched into `/e/scratch/e-ext-2025e01-100/eurovl/nltk_data` (`NLTK_DATA` set in the slurm script).
- IFBench scoring drops kwargs that are `None` (IFBench's `evaluation_lib`), not all falsy kwargs as lm-eval's IFEval does.
- Datasets are prepared online once on the login node. GPQA needs an HF token with access (`HF_TOKEN_PATH`).
