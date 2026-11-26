---
name: eval-review
description: Checklist for running and trusting EuroVL evaluations — matching settings to the reference, spotting harness bugs, reading traces, deciding whether a model reasons (CoT) or answers directly, and telling style drift from knowledge loss. Every item comes from a bug or near-miss that already produced a wrong number.
when_to_use: Launching or reviewing an eval run (lmms-eval, lm-eval, VLMEvalKit); a score that looks too good, too bad or surprisingly flat; comparing checkpoints or against a reference; reading traces; 'is this drop real', 'why did X go up', 'does the model use CoT', 'add a benchmark', 'text regression'.
---

# EuroVL eval review

**Rule zero: a number is not a result until it has been checked against something.** That can be the published score, a matched control, the noise floor, or the raw responses. File layout is in `evals/site/DATA-LAYOUT.md`, and dashboard traps are in `evals/site/NOTES.md`.

Standing constraints from the user:
- Rule-based scoring only. No LLM judges unless a category would otherwise be empty.
- Multilingual means the 24 EU official languages only.
- Ask before methodology choices (splits, exclusions, thresholds).

## 1. Before launching: make the comparison fair

| Check | Why (what went wrong before) |
|---|---|
| **Settings match the reference run**: prompt, `max_new_tokens`, frame cap, greedy vs sampling, option shuffling | ALM-Bench unshuffled made EuroVL "beat" Qwen3-VL. ERQA vs EmbSpatial needed different Qwen dirs (`_default` vs `_short`). MathVista/MMMU have sampling-config runs on disk. ViMUL must use the 16-frame control |
| **lmms-eval's `max_new_tokens` model arg is a FLOOR, not a cap**: the effective cap is max(task cap, model cap), and the chat vLLM default is 4096 | `EXTRA_MODEL_ARGS=max_new_tokens=16` did not make EmbSpatialBench run at 16; it ran at its task's 1024 |
| **Chat template identical across compared models** | Qwen3-1.7B with `enable_thinking=False` ends the prompt with `<think>\n\n</think>\n\n`, while EuroVL's template has no think block. That alone moved MMLU +11.8 with zero knowledge change |
| **Use the benchmark's `max_gen_tokens` from `runs.yaml`; set `max_gen_toks` explicitly on every generative lm-eval task** | lm-eval's vLLM default is **256** (`vllm_causallms.py:76`). 81% of Qwen3-1.7B MATH-500 answers were truncated, which faked a +12 "gain" |
| **Benchmark not in the training mixture** | grep `EuroVL-Data/energon-data/mixture.yaml`, then CHECK THE TEST ITEMS themselves against the shards, not just the name. Contaminated, verified 2026-10-14: ChartMimic (470/496 test reference codes verbatim in `image/code/chartmimic`), MathVision (304/304 testmini questions). In-domain (train split in mixture; keep but flag): A-OKVQA/OKVQA, InfoVQA, ChartQA, RefCOCO, MTVQA. Multimodal-coding candidates Plot2Code/Web2Code/WebSight are all in the mixture |
| **Correct checkpoint exported** | the Megatron→HF export loads max(iter_*) and ignores the tracker; pass the iter dir |
| **Inference-time knobs set where they actually take effect** | `in_token_limit` lives in `preprocessor_config.json`, and `EuroVLProcessor.from_pretrained` ignores kwargs. `EXTRA_MODEL_ARGS=max_pixels` is a different knob and is silently ignored |
| **Text evals on the extracted LM** | text-only input makes M-RoPE equal 1D RoPE, so the LM computes exactly what the VLM does. Iteration 0 is the backbone, bit-identical |
| **VLMEvalKit: always `--judge exact_matching`** | without it, MCQ/YoN silently default to gpt-4o-mini. LogicVista has no rule path at all |
| **lm-eval under `--apply_chat_template` already sets `fewshot_as_multiturn`** | `FEWSHOT_MULTITURN=1` changes nothing on that path |

## 2. While it runs

- **Slurm RUNNING does not mean alive.** Check `gpu*.log` freshness. A sharded group can run on one GPU while the other three sit idle.
- **`--limit`/`--offset` apply per LEAF task.** Shard groups (MVBench, BLINK, MMLU) with `GROUPS_SPEC`, never `SHARD_TASK`. A single-leaf task can use `SHARD_TASK`, but the exporter does not merge doc-sharded results.
- **Never subsample or `--limit` OCRBench**: its aggregator divides by a constant 1000.
- **Compute nodes are offline.** Cache datasets, NLTK data and metrics on the login node; jobs run with `HF_HUB_OFFLINE=1`.
- **Two concurrent `code_eval` jobs race on one arrow file.** `run_lm_eval.sh` sets `HF_METRICS_CACHE` per process.
- **Jobs stuck pending:**
  - Read `/etc/motd` for maintenance, and `sbatch --test-only` for start estimates.
  - A job whose time limit crosses a maintenance window will not start.
- **`$HOME` sits near its inode quota.**
  - Keep caches (Triton, Inductor, vLLM, matplotlib, HF) on scratch.
  - New files under `/e/home` can fail with EDQUOT.
- **VLMEvalKit ChartMimic:**
  - Generated code runs via bare `python`/`python3`, so the env's bin must lead PATH.
  - poppler needs libraries that the LOGIN node has in /usr/lib64 but compute nodes do not: OpenJPEG (libopenjp2) and NSPR (libnspr4/plc4/plds4). It also needs GCCcore's libstdc++, and cairo needs bzip2. `run_vlmevalkit.sh` now puts all of them on `LD_LIBRARY_PATH` explicitly (job 2300409's failure, diagnosed by job 2305633).
  - Test library wiring on a compute node: a login-node check passes when the job will fail. Never let a guard swallow stderr (`> /dev/null 2>&1` hid the real error).
  - In rule-only mode, `primary_metric` = average/2. Pin `average`.

## 3. After it finishes: validate the number

1. **Exact metric key.** Prefix matching once read `*_stderr` as the score. `ocrbench_accuracy` is a per-doc dict. GSM8K stores two filters; pin `exact_match,flexible-extract`.
2. **Complete aggregates.** ALM-Bench needs 24 languages, ViMUL 5, MVBench 20 subtasks. `--check` fails on a partial set. Never average a partial one.
3. **Reference sanity.** Our Qwen3-VL-2B run should land within ~1–2 pts of its published number. If not, suspect the prompt or setting before the model.
4. **Noise floor.** About **1.5 pts** at temperature 0 on a full run (6–7% answer churn). n=200 per benchmark cannot resolve 2–4 pt category differences; use paired bootstrap before claiming a change.
5. **Response shape**, before accepting a score:
   - truncation rate (responses at the token ceiling);
   - extraction-failure / `[invalid]` rate;
   - predicted-letter distribution (positional bias: a model answering "A" 57% of the time is not measuring knowledge);
   - median response length;
   - whether a final answer is present at all.
6. **Scorer vs answer format.** Check that the extractor reads every model's format, not just the reference's:
   - lm-eval's stock `flexible-extract` (`(-?[$0-9.,]{2,})|(-?[0-9]+)`, last match) matches the LaTeX delimiter `$$`. Qwen3 replies ending `\boxed{109}\n$$` scored 0: MGSM read Qwen3-1.7B as 43.9 instead of 65.4, and GSM8K at it0 as 72.6 instead of 74.7. Use the digit-requiring pattern (`gsm8k_digit`, `mgsm_*_local`).
   - POPE's upstream scorer needs the exact string "yes"/"no", so EuroVL's "No." scored wrong (50.5 instead of 88.4 at it15000). Use `pope_local` (first word).
   - Re-score from stored samples (no GPU): `evals/common/rescore_gsm8k_digit.py`, `rescore_pope_local.py`. First re-apply the stock scorer and require it to reproduce every stored per-doc score.
   - MCQ benchmarks where references reason (AI2D, MMStar, MMMU, MMMU-Pro, BLINK, VisualPuzzles, MUIRBench) are re-scored by the dashboard exporter itself with one robust final-answer extractor (`rescore: robust_mcq` in runs.yaml, `evals/common/robust_mcq.py`); VLMs Are Blind uses the per-task mean (`rescore: task_mean`). Match the stock AGGREGATION too: MMStar is a mean of l2-category means, and MMMU open questions use `eval_open`. See `evals/site/NOTES.md`.
7. **Scorer vs long answers.** A scorer can fail on long reasoning even when the reasoning is right: all 556 of Qwen3-VL's reasoning answers on MUIRBench score 0. Check the score split by reasoning vs answer-only before blaming the model.

## 4. Reading traces

On the dashboard's Traces tab, or the `samples_*.jsonl` files:
- Start with the **best right / current wrong** bucket, and read **at least 15 real responses** per benchmark before generalising.
- Put every flip into one of these:
  - **format/extraction failure** (answer present but unparsed, wrong format);
  - **truncation** (hit the token cap);
  - **missing reasoning** (bare answer where reasoning was expected);
  - **substantively wrong** (well-formed and wrong).

  Only the last one is a capability loss.
- For IFEval, break failures down by instruction id. For code, separate syntax errors from logic errors.
- Quote 2–3 short representative examples in any report.

## 5. CoT or direct answer?

- **Definition (agreed 2026-10-13):** a response "reasons first" when the response minus its final answer has **≥ 15 words**. The final answer is the extracted answer if it is in the response, else the last line, else the last sentence. This is `site_traces.rationale_words`.
- **Raw generation location:**
  - lm-eval keeps it in `resps`.
  - lmms-eval drops `resps` when it equals `filtered_resps`, so then `filtered_resps` IS the generation.
- **Free-form benchmarks** (OCR transcription, IFEval essays, HumanEval code) have no separate final answer. Mark them `free_form` and do not count them.
- **Report three things:** what the prompt asks for, the % that reason first, and the score with vs without reasoning.
- **Known state, 2026-10-13:**
  - EuroVL answers every vision benchmark directly, ~0% reasoning from it500 on.
  - Qwen3-VL-2B reasons on 35–51% of MathVista and MMMU.
  - On text, EuroVL still reasons (94–98%), but in shorter, few-shot-copying chains (MMLU-Pro median 140 → ~50 words).
- **Edge case:** terse arithmetic CoT can fall under 15 words. Spot-check by hand before trusting a shift.

## 6. Style drift vs knowledge loss (text regression method)

A drop on generative benchmarks does not mean lost knowledge. To separate the two:
1. **Log-likelihood MC is style-free only under a neutral prompt.** Score `…The answer is` + ` X`, or run without the chat template. A neutral re-score put MMLU at ~64 for it0, it500 and it18615 alike, so knowledge was intact.
2. **Same questions, two scorers.** `leaderboard_mmlu_pro` (log-likelihood) vs generative `mmlu_pro`. Same knowledge, different output mode. At it18615 the log-likelihood score went +1.8 while generated CoT went −7.9: knowledge kept, generation regressed. About 3–4 pts of the −7.9 was a missing "The answer is (X)".
3. **Gold-solution bits-per-byte** of reference solutions, in chat / chat-with-think-block / raw framing:
   - flat while accuracy fell → style;
   - worse in raw → capability loss;
   - worse only in chat → reply-style shift.
4. **Raw few-shot vs chat few-shot gap:**
   - a much smaller raw gap puts the loss in chat behaviour;
   - a raw gap as large or larger means the base continuation itself shifted.
   On GSM8K, chat flexible-extract is flat but raw 8-shot fell ~10 pts. That is the second case.
5. Classify the flips (section 4) before concluding anything.

Probe tasks and runner live in `/e/scratch/e-ext-2025e01-100/viveiros1/textdrop_B/` (`gold_bpb/`, `run_text_probes.sh`, `analyze_probes.py`).
