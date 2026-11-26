---
name: eval-run-text
description: Run text-only evaluations (knowledge, math, code, instruction following, EU multilingual) on EuroVL language models, backbones and text-only SFT experiments with lm-eval on JUPITER, including thinking-mode runs with raw-generation capture. Covers the Slurm runner, the five-job text suite, chat-template matching, generation budgets and known scorer artefacts. Use whenever someone asks for text scores of a checkpoint or LLM, compares a VLM's text ability with its backbone, runs a text-recovery or text-only arm, evaluates a model in thinking mode, or asks why a text score looks too good, too bad or identical.
---

# Running EuroVL text evals

Text evals run on the extracted language model (`<tag>_lm`, see `eval-checkpoint-export`), never on the VLM dir.
Text-only input makes M-RoPE equal 1-D RoPE, so the scores are the VLM's. Read `eval-review` sections 1, 3 and 6 first.

## The runner: `evals/text/slurm/run_lm_eval.sh`

One node, 4 GPUs, one lm-eval process per GPU, env `text`, vLLM backend, `--apply_chat_template` (which already
makes few-shot multi-turn). Results: `$EVAL_OUT_ROOT/results/<TAG>_text_<YYYYMMDD_HHMM>/gpuN/`.

| Variable | Meaning |
|---|---|
| `MODEL` (required), `TAG`, `TASKS` | LM dir, result tag, comma list split over the GPUs |
| `EVALS` | task-definition root: default repo `evals/`; `/e/scratch/e-ext-2025e01-100/viveiros1/textfix/evals` (prefixed MMLU/GPQA, GSM8K/MATH-500 fixes); `/e/scratch/e-ext-2025e01-100/viveiros1/catfill_videotext/evals` (AIME, MBPP, MGSM, Global-MMLU, Belebele) |
| `EXTRA_MODEL_ARGS` | appended to `pretrained=…,tensor_parallel_size=1,gpu_memory_utilization=0.85,max_model_len=16384` |
| `GEN_KWARGS` | e.g. `max_gen_toks=2048`. lm-eval's vLLM default is 256: always set it for generative tasks |
| `UNSAFE_CODE=1` | required for HumanEval/MBPP (two opt-ins: lm-eval's flag and HF `code_eval`) |
| `LIMIT`, `SUBSAMPLE_N`, `NO_CHAT_TEMPLATE` | smoke slice, fixed subsample, raw (no template) runs |
| `EVAL_OUT_ROOT` | results and caches root (default `/e/scratch/e-ext-2025e01-100/eurovl`); set your own if you cannot write there |

## The standard suite: `submit_textonly.sh`

`/e/scratch/e-ext-2025e01-100/viveiros1/quokka_eval/submit_textonly.sh` submits the five jobs every dashboard text
column needs, with the dashboard's settings:

| Job | Tasks |
|---|---|
| `text-lm` | MMLU-Pro, MMLU, IFEval, HumanEval, GPQA, GSM8K, MATH-500, IFBench |
| `textfix` | GSM8K, MATH-500 at 2,048 tokens; prefixed (neutral) MMLU and GPQA |
| `txt` (catfill) | AIME24/25, MBPP, MBPP+, MGSM (de/en/es/fr), Global-MMLU (13 EU), Belebele (23 EU) |
| `ml-txt` | WMT24++ en→xx (21 EU), MMLU-ProX-Lite (8) |
| `include` | INCLUDE, prefixed (14 EU languages) |

```bash
T=textonly_myarm LM=/e/scratch/e-ext-2025e01-100/viveiros1/hf_models/<tag>_lm bash submit_textonly.sh
```

Options: `XA=enable_thinking=False` for Qwen3-style hybrid templates (as the Qwen3 references ran); `TM=3` multiplies
wall time (8B); `LMLEN=16384` caps `max_model_len` for the text-lm and textfix jobs (8B). A 2B suite takes about
10–20 minutes per job; an 8B suite needs `TM=3`. Then run the GSM8K-digit and MMLU-ProX re-scores (`eval-rescore`).

## Chat templates decide the score

Compare templates byte for byte before comparing models, and render one prompt with
`AutoTokenizer.apply_chat_template(..., add_generation_prompt=True)`. Known cases:

- Qwen3 with `enable_thinking=False` ends the prompt with an empty `<think>\n\n</think>\n\n`; EuroVL's template has none.
  That alone moved MMLU by 11.8 points.
- Backbones evaluated with their own template can differ from the EuroVL LM export only in whitespace (EuroLLM-9B trims
  each turn): identical prompts on GSM8K, MATH-500, GPQA, INCLUDE, Global-MMLU, Belebele, WMT and MGSM.
- `*_lm_nothink` dirs end the generation prompt with an empty think block for models trained in the hybrid format.
  Tasks that prefill the assistant turn (HumanEval, MBPP: "Here is the completed function:") bypass it.
- The "neutral prefix" tasks (MMLU, GPQA, Global-MMLU, Belebele, INCLUDE) score a letter after `The answer is` by
  log-likelihood: no generation, so they cannot measure thinking.

## Thinking mode

`/e/scratch/e-ext-2025e01-100/viveiros1/think_eval/submit_think.sh` runs GSM8K, MATH-500, AIME24/25, MMLU-Pro and
generative GPQA (`gpqa_main_cot_zeroshot`) greedy at `max_gen_toks=8192` with `think_end_token=</think>`
(`XA=enable_thinking=True` for Qwen3). lm-eval strips everything up to `</think>` before it saves `resps`, so the
script puts `think_eval/pyhook` on `PYTHONPATH`. That `sitecustomize.py` saves each raw generation (keyed by prompt
sha1) under `results/<T>_raw_*/`. `think_eval/think_stats.py` joins them to the samples and reports truncation, share
without `</think>`, think length and extraction failures. Score MATH-500 with `math_verify` (minerva's `exact_match`
needs "Final Answer:"). GPQA strict-match is unusable (it needs the literal "The answer is"); use flexible-extract.

## Known artefacts

- Qwen3-8B (own template) opens MGSM answers with `**Frage:**` / `**Pregunta:**`; the task's stop strings cut the reply
  to `**` (de 183/250, es 46/250). Report MGSM en/fr only for those models, or keep the column empty.
- lm-eval's stock `flexible-extract` reads `$$` as the GSM8K answer: use the digit re-score.
- An 8B job can hang on exit after all four GPUs wrote `results_*.json` and end as TIMEOUT: check before resubmitting.
- Results of text-only/text-recovery experiments are not dashboard material; report them where the requester tracks them.
