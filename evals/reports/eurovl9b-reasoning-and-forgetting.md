# EuroVL-9B: can it still reason, and did it forget Qwen3-8B's knowledge?

*2026-11-10. Model: EuroVL-9B (Qwen3-8B LLM + MoonViT), WOMBAT SFT recipe, final step 28,546. No training was done for this
note; everything is evaluation, re-scoring and weight interpolation.*

## Summary

- **Reasoning on images: asking for it does not help.** With a "think step by step, then answer" prompt, MMMU moves
  50.4 → 49.2 and MMMU-Pro 27.8 → 28.5, both within noise. The model obeys the format (99% end with `Answer: X`), but its
  reasoning is a median 29–46 words, written like a solution manual, often with invented intermediate numbers.
- **Knowledge: not forgotten.** When it only has to pick an answer (likelihood scoring), the 9B matches or beats Qwen3-8B
  (MMLU 75.1 vs 72.4). On generative MMLU-Pro it trails (56.3 vs 63.2), and the gap sits in computation-heavy subjects
  (math −14.5, chemistry −12.5, physics −12.0). Recall-heavy subjects (history, law, psychology) are at Qwen3-8B's level.
- **What was lost is multi-step reasoning in generation, and it is still close by in weight space.** Blending the 9B's
  language model halfway back to Qwen3-8B recovers MMLU-Pro to 62.5 (Qwen3-8B 63.2), almost entirely in math and the
  sciences.
- **The blend is not a usable model.** The same blend breaks vision: OCRBench 84.4 → 53.2, DocVQA 90.6 → 57.5. At a
  lighter blend (a = 0.3), MMLU-Pro gains +4.2, but most image benchmarks lose 2–7 points.
- **Implication for training:** replaying reasoning-heavy text (math and science with worked solutions) during multimodal
  SFT is the lever to test; the knowledge itself does not need restoring.

## Test 1: does the 9B reason when asked to?

Same benchmarks, scored by the same robust final-answer checker the dashboard uses. Greedy decoding, 16,384-token cap.
"Direct" uses the benchmark's answer-only prompt; "reason first" asks for step-by-step reasoning ending in `Answer: X`
(upstream MMMU-Pro CoT prompts for MMMU-Pro).

| Benchmark | Direct | Reason first | Change (95% CI) | Qwen3-VL-8B (direct) |
|---|---|---|---|---|
| MMMU val (900) | 50.4 | 49.2 | −1.2 [−4.7, +2.3] | 56.3 |
| MMMU-Pro standard (1,730) | 39.7 | 37.3 | −2.3 [−4.7, +0.1] | |
| MMMU-Pro vision (1,730) | 16.0 | 19.7 | +3.7 [+1.4, +6.0] | |
| MMMU-Pro, mean of the two | 27.8 | 28.5 | +0.7 [−0.8, +2.3] | 44.8 |

How the "reason first" replies look (MMMU / MMMU-Pro standard / MMMU-Pro vision):

| | MMMU | Pro standard | Pro vision |
|---|---|---|---|
| End with an `Answer: X` line | 99.4% | 99.3% | 99.0% |
| Write 15+ words before the answer | 88% | 82% | 89% |
| Median reply length | 38 words | 29 words | 46 words |
| Hit the token cap (looping) | 0.3% | 0.5% | 0.9% |
| On questions where it did reason: reason-first vs direct | 48.6 vs 50.3 | 36.3 vs 39.0 | 20.1 vs 16.6 |

The one real gain is MMMU-Pro vision, where the prompt also tells the model to first write out the question shown in the
image (a transcription step). Typical replies:

> *(Black-Scholes question; its direct answer was right)* "V = 50 × e^(−0.03×0.5) × 0.6120 − 50 × e^(−0.05×0.5) × 0.4267 =
> $6.45. Answer: D"

> *(circuit question)* "I = 1.15∠90.7° mA; I2' = 0.997∠90.7° mA; I2'' = 0.157∠0° mA; I2 = I2' + I2'' = 1.15∠90.7° mA.
> Answer: A" (the sum does not add up)

> *(a case it got right)* "Planet A: W = 60GM/R²; Planet B: 30GM/R²; Planet C: 20GM/R². So the ranking is A > B > C.
> Answer: D"

**Verdict.** Prompting does not bring back multi-step reasoning on images. A prompt cannot separate "cannot reason" from
"trained to answer tersely"; stronger elicitation (a thinking template, long worked examples) was not tried.

## Question 2: did it forget Qwen3-8B's text knowledge?

Text scores of the 9B's language model (extracted from the VLM; identical computation on text) against Qwen3-8B:

| Benchmark | How it is scored | EuroVL-9B | Qwen3-8B | Change |
|---|---|---|---|---|
| MMLU | likelihood of the answer letter (no generation) | 75.1 | 72.4 | +2.7 |
| GPQA | likelihood of the answer letter | 34.2 | 36.2 | −2.0 (n = 448, within noise) |
| MMLU-Pro | generated 5-shot reasoning | 56.3 | 63.2 | −6.9 |
| GSM8K | generated, digit-robust scoring | 85.3 | 90.1 | −4.8 |

Knowledge measured without generation is intact; the losses are in generated reasoning. On MMLU-Pro the 9B's chains are
shorter (median 54 words vs 90), it leaves slightly more answers unreadable (3.1% vs 0.9%, about 1 point of the gap), and
it is less accurate among readable answers (58.1 vs 63.8).

## Test 2: blend the 9B's language model toward Qwen3-8B

Language-model weights W = (1 − a)·W₉B + a·W_Qwen3-8B over all 399 LM tensors (embeddings and output head included),
computed in fp32, stored in bf16. The vision tower and projector are the 9B's, unchanged. For scale: SFT moved each weight
matrix about 10% (relative L2) away from Qwen3-8B, the output head 17.6%.

| Benchmark | 9B (a = 0) | a = 0.3 | a = 0.5 | Reference |
|---|---|---|---|---|
| **MMLU-Pro (text)** | 56.3 | **60.5** | **62.5** | Qwen3-8B 63.2 · Qwen3-VL-8B 64.4 |
| MMMU val | 50.4 | 50.8 | 49.7 | Qwen3-VL-8B 56.3 |
| MMMU-Pro (mean) | 27.8 | 26.9 | 25.6 | 44.8 |
| AI2D | 83.0 | 79.7 | 74.2 | 83.8 |
| MMStar | 62.3 | 58.7 | 51.0 | 65.1 |
| RealWorldQA | 65.0 | 63.1 | 59.5 | 69.7 |
| ERQA | 42.8 | 37.8 | 34.0 | 42.5 |
| OCRBench | 84.4 | 78.5 | 53.2 | 89.4 |
| DocVQA val | 90.6 | 83.6 | 57.5 | 95.6 |
| ChartQA (final "." removed) | 86.1 | 81.0 | 64.6 | 85.2 |

- **MMLU-Pro recovers in substance, not format.** Unreadable answers stay at about 3% (3.0% and 2.7%); accuracy among
  readable answers rises 58.1 → 62.3 → 64.3 (Qwen3-8B 63.8). Chains get only slightly longer (median 54 → 59 → 60 words).
- **The image losses are real.** Reply format on AI2D, MMStar, DocVQA and OCRBench is unchanged (one-word answers), so
  the drops are reading errors (e.g. "44.5g" read as "4.5g").
- **ChartQA as stock-scored reads 48.0 / 42.4 / 64.5**, which only reflects the 9B ending 70% of its answers with a full
  stop (counted wrong) while the a = 0.5 blend almost never does. The table shows all three with the full stop removed.

### Where MMLU-Pro is lost and where the blend recovers it

| Subject | n | 9B | a = 0.3 | a = 0.5 | Qwen3-8B | a = 0.5 vs 9B | Qwen3-8B vs 9B |
|---|---|---|---|---|---|---|---|
| Math | 1,351 | 63.7 | 70.2 | 75.6 | 78.2 | +12.0 | +14.5 |
| Chemistry | 1,132 | 53.9 | 60.9 | 65.5 | 66.4 | +11.7 | +12.5 |
| Computer science | 410 | 58.3 | 62.7 | 65.9 | 67.1 | +7.6 | +8.8 |
| Engineering | 969 | 43.3 | 48.9 | 50.3 | 52.0 | +6.9 | +8.7 |
| Physics | 1,299 | 55.7 | 61.0 | 62.1 | 67.7 | +6.4 | +12.0 |
| Other | 924 | 52.2 | 56.8 | 57.6 | 56.5 | +5.4 | +4.3 |
| Philosophy | 499 | 49.9 | 53.7 | 55.3 | 49.7 | +5.4 | −0.2 |
| Biology | 717 | 75.5 | 79.8 | 80.8 | 80.8 | +5.3 | +5.3 |
| Business | 789 | 62.6 | 63.9 | 66.9 | 70.0 | +4.3 | +7.4 |
| Law | 1,101 | 30.2 | 33.5 | 34.1 | 32.9 | +3.8 | +2.6 |
| Psychology | 798 | 68.3 | 71.1 | 71.8 | 68.8 | +3.5 | +0.5 |
| Economics | 844 | 68.2 | 71.2 | 71.7 | 73.0 | +3.4 | +4.7 |
| Health | 818 | 60.8 | 61.7 | 64.2 | 63.3 | +3.4 | +2.6 |
| History | 381 | 52.5 | 53.5 | 53.3 | 51.7 | +0.8 | −0.8 |

**Verdict.** MMLU-Pro climbs back toward Qwen3-8B as the language model moves toward it, while image scores fall. The
9B lost text reasoning (math and science chains), not knowledge, and text replay during SFT should prevent it. Neither
blend is a better model overall: the reasoning gain costs far more on vision than it brings.

## Caveats

- Greedy runs vary by about 1.5 points between identical runs (and ~6% of per-question answers churn). The MMLU-Pro gains
  and the image drops are well beyond that, except RealWorldQA at a = 0.3 (−1.8) and the MMMU/MMMU-Pro changes in Test 2.
- Qwen3-8B was scored with its own chat template in non-thinking mode, which ends the prompt with an empty think block;
  the 9B and the blends use EuroVL's template (no think block). Under EuroVL's template Qwen3-8B thinks on every item.
- One greedy run per setting; no sampling or seeds.
- Test 1 reuses a run from 2026-11-08 with exactly these settings; its stored replies were re-scored, not regenerated.

## Provenance

- Results root `/e/scratch/e-ext-2025e01-100/eurovl/results/`:
  - Test 1: `eurovl9b28546_min336_cot_vision_20261108_1652` (reason first); direct baselines in
    `eurovl9b28546_min336_doc_vision_20261108_1650` and `catfill_eurovl9b28546_min336_stem_vision_20261108_1649`.
  - Test 2: `eurovl9b28546_qwenblend{30,50}_min336_vision_vision_20261110_*`,
    `eurovl_eurovl9b28546_qwenblend{30,50}_lm_text_20261110_1641`.
  - Text references: `eurovl_eurovl9b28546_lm_text_20261108_1525`, `textfix_eurovl9b28546_text_20261108_1525`,
    `eurovl_qwen3_8b_base_lm_text_20261108_1607`, `textfix_qwen3_8b_base_text_20261108_1607`.
- Blend checkpoints: `/e/scratch/e-ext-2025e01-100/viveiros1/hf_models/eurovl9b_wombat_iter28546_qwenblend{30,50}_{vllm,lm}`.
  Builder, logs and scratch scoring: `/e/scratch/e-ext-2025e01-100/viveiros1/qwenblend_9b/`. Checks: a = 0 reproduces
  every 9B tensor exactly; every written tensor re-read and verified; config, tokenizer and template files byte-identical
  to the 9B's.
- Compute: 1.4 node-hours (Slurm jobs 2811144–46, 2811258, 2811260, 2811262, 2811264).
