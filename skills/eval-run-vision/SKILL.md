---
name: eval-run-vision
description: Run EuroVL vision evaluations (image, multi-image, video, OCR, multilingual VQA) on JUPITER with lmms-eval, VLMEvalKit and MEGA-Bench, for EuroVL checkpoints or reference VLMs. Covers the Slurm runner and its knobs (task groups, doc sharding, per-backend model args), the per-checkpoint suite scripts, native and long video, OCRBench v2, and where results land. Use whenever someone wants to evaluate a VLM checkpoint, rerun a benchmark, add a reference model's vision scores, shard a slow task, or asks why a vision job failed or produced an empty/zero score.
---

# Running EuroVL vision evals

Read `eval-review` first (settings must match the reference) and `eval-checkpoint-export` if the model dir does not
exist yet. Paths: `$R=/e/scratch/e-ext-2025e01-100/eurovl` (envs, models, HF caches, shared results),
`$Q=/e/scratch/e-ext-2025e01-100/viveiros1/quokka_eval` (suite scripts, `jobs.txt`),
`$H=/e/scratch/e-ext-2025e01-100/viveiros1/hf_models` (exported checkpoints).

## The runner: `evals/vision/slurm/run_lmms_eval.sh`

One node, 4 GPUs, one independent lmms-eval process per GPU (vLLM data-parallel desyncs with lmms-eval, so it is not
used). Env `bench`. Results go to `$EVAL_OUT_ROOT/results/<TAG>_vision_<YYYYMMDD_HHMM>/gpu{0..3}/`.

| Variable | Meaning |
|---|---|
| `MODEL` (required), `TAG` | model dir; tag that names the result dir |
| `TASKS` | comma list, spread round-robin over the 4 GPUs |
| `GROUPS_SPEC` | explicit per-GPU split, `"t1,t2;t3;t4;t5"`; use it for group tasks (MVBench, BLINK) |
| `SHARD_TASK` + `SHARD_DOCS` | one long single-leaf task split into 4 contiguous doc ranges (`--offset/--limit`); never for a group |
| `EXTRA_MODEL_ARGS` | appended to `model=…,tensor_parallel_size=1,gpu_memory_utilization=0.85,fps=2` |
| `GROUP_EXTRA_ARGS` | per-GPU extra model args, `"a;b;c;d"` |
| `LMMS_MODEL`, `MODEL_ARGS_OVERRIDE`, `FORCE_SIMPLE` | non-vLLM backends (below) |
| `GEN_KWARGS` | merged into every task's generation kwargs; the only way to change sampling. Use a distinct `TAG` |
| `LIMIT` / `SUBSAMPLE_N` | smoke slice / fixed random subsample (200 docs ~ +-5 points). Never on OCRBench v1 |
| `INCLUDE_PATH` | task dir (default `evals/vision/tasks`, which holds the `*_local` fixed copies) |
| `EVAL_OUT_ROOT` | where results and caches go (default `$R`). Set it to your own folder if you cannot write `$R` |

```bash
MODEL=$H/eurovl_wombat_iter28546_vllm TAG=wombat28546_mytest TASKS=mmstar,realworldqa \
  EXTRA_MODEL_ARGS="enforce_eager=True,max_model_len=16384" \
  sbatch --time=02:00:00 evals/vision/slurm/run_lmms_eval.sh
```

Log every submission to `$Q/jobs.txt` (`date job-name job-id`), as the suite scripts do.

## Model args by family (reuse the model's own earlier run)

The settings that produced a dashboard row are in its results JSON (`config.model_args`). Reuse them; do not guess.

| Model | Backend and args |
|---|---|
| EuroVL (all) | vllm, `enforce_eager=True,max_model_len=16384` |
| Qwen3-VL-2B/8B, Qwen3.5-2B | vllm, nothing extra |
| Molmo2-4B/8B | vllm on the `-c24` dirs, `enforce_eager=True,dtype=bfloat16,max_model_len=36864,max_num_batched_tokens=36864` |
| EuroVLM-1.7B/9B | vllm, `dtype=bfloat16` (32k context: very long multi-image prompts fail) |
| TowerVision-2B | `LMMS_MODEL=llava_hf FORCE_SIMPLE=1 MODEL_ARGS_OVERRIDE="pretrained=<dir>,dtype=bfloat16,device_map=cuda"`; without `FORCE_SIMPLE` every response is empty and scores 0. HF backend, batch 1: slow |
| Apertus 1.5 8B | `/e/scratch/e-ext-2025e01-100/viveiros1/ext_models/run_apertus_lmms.sh` (Swiss AI vLLM fork served per GPU, lmms-eval openai client) with `LMMS_MODEL=openai MODEL_ARGS_OVERRIDE="model_version=apertus,api_key=EMPTY,timeout=1200,max_retries=3,num_concurrent=32,httpx_trust_env=False"` |

## Full suites per checkpoint (in `$Q`)

| Run | Script |
|---|---|
| 2B Qwen3 WOMBAT / Quokka | `N=<iter> bash submit_wombat.sh` / `submit_quokka.sh` |
| 2B EuroLLM-Quokka | `submit_eurollm.sh` |
| EuroVL-9B (Qwen3-8B) | `N=<iter> PART=smoke bash submit_eurovl9b.sh`, check, then `PART=rest` (`PART=images SUF=_min336` = image jobs only) |
| EuroVL-9B (EuroLLM-9B) | `submit_eurovl9b_eurollm.sh` |
| a new reference model | `/e/scratch/e-ext-2025e01-100/viveiros1/ext_models/submit_suite.sh` (see `eval-external-models`) |

Each suite submits about a dozen jobs (core images, documents, ALM-Bench, multilingual, RefCOCO, Mantis, native video,
long video, MEGA-Bench, VLMEvalKit, text). Afterwards run the re-scores (`eval-rescore`).

## Special paths

- **Native video** (the frame and pixel policy used in training): `$Q/run_video_native_quokka.sh` (Qwen3 arms) and
  `run_video_native_eurollm.sh` (EuroLLM arms, `max_model_len 32768`), backend `eurovl_video`,
  `SPEC="gpu|arm|task,task[|frames:fps];…"`. Long video: `INCLUDE_PATH=anneal/cap/eval_video/tasks_stage2`,
  `SPEC="0|arm|videomme_medium_local;1|arm|videomme_long_local;2|arm|lvbench" LABEL=longvid` (about 35 min, 2B).
- **OCRBench v2 (English)**: task `ocrbench_v2_en_local` (7,400 docs, `max_new_tokens` 8192, greedy).
  `SHARD_TASK=ocrbench_v2_en_local SHARD_DOCS=7400`, then merge with
  `evals/common/merge_ocrbench_v2_shards.py RUN_DIR [RUN_DIR …] OUT_DIR`. About 1.2 node-h for a 2B model. To
  split one model over several jobs (HF backends), use `$Q/run_lmms_eval_shardbase.sh` with `SHARD_BASE`.
- **VLMEvalKit** (MMBench, HallusionBench, WeMath, ChartMimic): `evals/vision/slurm/run_vlmevalkit.sh` with a config
  JSON (`evals/vision/vlmevalkit_configs/`). Always `--judge exact_matching`. Data is pre-extracted in
  `$R/vlmevalkit_cache` (`SETUP.md`). Convert per GPU: `evals/common/vlmevalkit_to_results_json.py`.
- **MEGA-Bench Coding**: `/e/scratch/e-ext-2025e01-100/viveiros1/megabench_coding/` (two-stage scorer, then
  `evals/common/megabench_to_results_json.py`).

## Slurm facts

- Account `e-ext-2025e01-100`, partition `booster`, QOS `normal`: **12 h maximum**. Write `--time=HH:MM:SS`
  (`02:30` means two and a half minutes).
- `sbatch --test-only` shows whether the limit is accepted and an estimated start time.
- Check `gpuN.log` freshness while running. TIMEOUT after every GPU wrote `*_results.json` = an exit hang; results are valid.
- Compute nodes are offline: anything not in `$R/hf_cache` must be fetched on a login node first.
