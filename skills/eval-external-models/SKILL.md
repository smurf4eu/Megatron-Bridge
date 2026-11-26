---
name: eval-external-models
description: Add an external or reference VLM/LLM (Qwen, Molmo2, Apertus, EuroVLM, TowerVision, a new release) to the EuroVL evaluation with settings matched to the existing references, and avoid the per-model traps that already cost runs. Use whenever someone wants to benchmark a new outside model against EuroVL, add a reference row or a decoding/resolution variant (repetition penalty, image-token cap, card sampling, thinking), check a reference against its published numbers, or asks why an external model scores far below its paper.
---

# Evaluating external and reference models

A reference is only useful if it ran under the same harness and settings as the rows it is compared with. Start
from `/e/scratch/e-ext-2025e01-100/viveiros1/ext_models/SUITE.md`: it states every shared setting and where each
comes from. Then use `submit_suite.sh` in the same folder.

## Steps

1. **Download on a login node** into `/e/scratch/e-ext-2025e01-100/eurovl/models/<Name>` (compute nodes are
   offline). Extract the LM for the text track:
   `$R/envs/text/bin/python evals/text/extract_language_model.py --src <model> --out <model>-LM`.
2. **Read its card and paper settings**: image resolution or crops, chat template, system-prompt support, sampling
   policy, thinking mode. Make a symlinked variant dir when a config file must change (e.g. `Molmo2-4B-c24`).
3. **Check the template**: render one prompt, compare its tokenizer `legacy`, eos and stop tokens (SUITE.md section 2).
4. **Dry run, then smoke**: `MODEL=<dir> PREFIX=ext_<short> LM=<lm dir> bash submit_suite.sh smoke`. `DRY_RUN=1` is the
   default and only prints; set `DRY_RUN=0` to submit. Modes: `smoke|vision|text|vlmeval|post|all`; `VISION_EXTRA`,
   `TEXT_EXTRA` (e.g. `enable_thinking=False`), `VLMEVAL_CONFIG` (a JSON with one model key = `PREFIX`).
5. **One full benchmark before scaling**: run one complete benchmark, check zero failed requests, no crash and a sane
   response shape, and compare with the published number. Our Qwen3-VL-2B lands within 1–2 points of its card;
   Qwen3-VL-8B DocVQA 96.0 vs 96.1. A larger gap means a setting is wrong, not the model.
6. **Then the full suite**, the re-scores (`eval-rescore`), and a note to the dashboard owner with the dir names.

## Per-model traps (each one already cost a run)

| Model | Trap and fix |
|---|---|
| Molmo2-4B/8B | shipped `max_crops: 8`; the paper uses 24 → `*-c24` dirs (8 crops cost 5 DocVQA points). vLLM needs `enforce_eager=True,dtype=bfloat16,max_model_len=36864,max_num_batched_tokens=36864`. No system role: `chat_template=ext_models/molmo2_chat_template_sysfold.jinja`. The HF remote code needs the transformers 4.57.1 overlay (`PYTHONPATH=ext_models/tf457`, never with `python -I`). Not runnable: RefCOCO (outputs points), MMBench/HallusionBench via VLMEvalKit, MEGA-Bench, video |
| Apertus 1.5 8B | needs Swiss AI's vLLM fork: `ext_models/run_apertus_lmms.sh` serves one server per GPU and runs lmms-eval as an OpenAI client. A dead server returns `[LMMS_EVAL_REQUEST_FAILED…]`, which would score as wrong; the launcher fails the job on any |
| TowerVision-2B | HF `llava_hf` backend with `FORCE_SIMPLE=1`, or every response is empty (score 0). Gemma-2 based: under transformers 5 / vLLM ≥ 0.29 the vision features arrive 48× too quiet (embedding scale moved into the lookup), so use the `TowerVision-2B-scaled` dir. Context 8,192 tokens; batch 1, slow |
| EuroVLM-1.7B/9B | `dtype=bfloat16`; 32k context, so huge multi-image prompts fail with "decoder prompt longer than max_model_len" |
| Qwen3.5-2B thinking | needs `presence_penalty=1.5` (the card's setting): without it 15–59% of answers loop and never close the think block |
| Qwen3 LLMs (text refs) | `XA=enable_thinking=False`, and remember the empty think block it adds (see `eval-run-text`) |
| EuroLLM-9B LM / EuroVL-9B (EuroLLM) | vLLM torch.compile crashes: `enforce_eager=True` everywhere, including VLMEvalKit configs |

## Variant rows

A decoding or resolution change is a separate dashboard row with its own run id and `publish_traces: false`. Examples:
`qwen3-vl-2b-rep105` (repetition penalty 1.05), `qwen3.5-2b-cap1024tok` (images capped at EuroVL's 1,024 tokens),
`qwen3.5-2b-cardsamp` (the card's sampling instead of greedy). Run only the benchmarks the question needs, on the same
documents as the base row, and use a tag that names the change (`GEN_KWARGS` / `EXTRA_MODEL_ARGS` + a distinct `TAG`).

## Size class

Every model belongs to the 2B class (reference Qwen3-VL-2B, text reference Qwen3-1.7B) or the 8B class (Qwen3-VL-8B,
text reference Qwen3-8B). Its scores are shown as % of its class reference, so state the class when reporting.
