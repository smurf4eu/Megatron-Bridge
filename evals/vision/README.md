# evals/vision — image, video and multilingual benchmarks

Runs the **exported** model (HF now, vLLM plugin later), which is the same artifact external users run, not raw
Megatron checkpoints. Coverage follows the Qwen3-VL report, minus Perception-with-Tool, plus a
European-multilingual track. The benchmark list (in `../BENCHMARKS.md`) is not final and will change.

Storage, envs and the shared results sheet are described in `../README.md`.

```
vision/
  tasks/     pinned lmms-eval tasks (--include_path): muirbench_interleaved, vimul_bench_mcq
  slurm/     run_lmms_eval.sh (model-agnostic: MODEL=..., TASKS=..., LIMIT=...)
```

## Harness

- **lmms-eval** (primary): its generic `--model vllm` / `--model openai` backends run any vLLM-loadable model or
  OpenAI-compatible server, so EuroVL needs no per-model harness code.
- **VLMEvalKit**: only for benchmarks lmms-eval lacks (Design2Code, ChartMimic, UniSVG, RoboSpatialHome).

## Phasing

Benchmarks are scheduled by whether we have a working scorer, not by whether the task looks like it needs
"reasoning" — a non-reasoning model still has a real, measurable score on a reasoning-flavored benchmark (see
`evals/BENCHMARKS.md`'s STEM & Puzzle category, added back to the suite 2026-09-15; a model not being a reasoning
model is not a reason to skip evaluating it).

- **Now:** benchmarks with a working scorer (rule-based, or the local Qwen judge already used by `caption_judge`).
- **Needs harness work:** no usable rule-based task in lmms-eval; needs a VLMEvalKit runner or a custom task.
- **Later stage:** needs capabilities outside the current training stage (agents, some spatial/3D benchmarks).
- **Long-context stage:** long video / long document, not meaningful at 8K context.
- **Dropped:** Perception with Tool.

The full, current benchmark list (purpose, harness, status, published score) is in
[`../BENCHMARKS.md`](../BENCHMARKS.md), generated from the shared results sheet's **Benchmarks** tab — edit
statuses there, not here, and run `python evals/common/pull_benchmarks.py --gsheet <id>` to refresh the mirror.

## Running

Environment: `/e/scratch/e-ext-2025e01-100/eurovl/envs/bench` (vLLM 0.29.0 wheel, torch 2.13+cu130, lmms-eval editable).

1. **Prepare datasets once, on the login node (online).** HF snapshots alone are not enough: `datasets` needs one
   online `load_dataset` to build its cache, and video tasks unzip into `$HF_HOME/<cache_dir>` on that first load.
   Afterwards the same tasks load with `HF_HUB_OFFLINE=1` on compute nodes.

   **Prepare with the same `LMMS_EVAL_DATASETS_CACHE` the job uses, or the prep does not count.** A bare
   `load_dataset`/`TaskManager` call on the login node builds the Arrow cache under `$HF_HOME/datasets`, but
   `run_lmms_eval.sh` exports `LMMS_EVAL_DATASETS_CACHE=$R/hf_cache/lmms_eval_datasets` and lmms-eval reads only
   that directory (`api/task.py:_resolve_hf_datasets_cache_dir`). A dataset prepared into the wrong one looks
   fully cached -- the HF hub snapshot is there, an offline `load_dataset` succeeds -- yet the job still tries to
   re-prepare it, hits the offline compute node and dies with a `tenacity.RetryError` wrapping a `ConnectionError`
   that names no dataset and no URL (job 2147895, ScreenSpot-Pro + OSWorld-G). Always prefetch with:
   ```bash
   R=/e/scratch/e-ext-2025e01-100/eurovl
   env HF_HOME=$R/hf_cache LMMS_EVAL_DATASETS_CACHE=$R/hf_cache/lmms_eval_datasets \
       HF_TOKEN=$(cat $HOME/.cache/huggingface/token) \
       $R/envs/bench/bin/python -c "
   from lmms_eval.tasks import TaskManager
   tm = TaskManager(include_path='<repo>/evals/vision/tasks')
   t = tm.load_task_or_group(['<task>'])['<task>']
   print(len(list((t if hasattr(t,'config') else t[1]).test_docs())))"
   ```
   (If `LMMS_EVAL_DATASETS_CACHE` is unset, lmms-eval notices `$HF_HOME` is on remote GPFS and silently redirects
   to node-local `/tmp/lmms_eval_hf_datasets/$USER`, which is empty on every fresh compute node -- same failure.)
2. **Run** (1 node, 4 GPUs, one independent single-GPU lmms-eval process per GPU):
   ```bash
   MODEL=/e/scratch/e-ext-2025e01-100/eurovl/models/Qwen3-VL-2B-Instruct LIMIT=20 sbatch evals/vision/slurm/run_lmms_eval.sh  # smoke
   MODEL=... sbatch evals/vision/slurm/run_lmms_eval.sh                                   # full phase-1 image set
   MODEL=... TASKS=mvbench,lvbench,vimulmcq_test sbatch evals/vision/slurm/run_lmms_eval.sh  # video + multilingual
   ```
3. **Fill the shared sheet** from a finished run (refuses `--limit` runs):
   ```bash
   python evals/common/fill_results_sheet.py --results_dir <run dir> --model "Qwen3-VL-2B-Instruct" --kind ours
   ```

Gotchas found so far:
- Many lmms-eval tasks set `token: True`; jobs export `HF_TOKEN_PATH=~/.cache/huggingface/token` (no token copied to shared storage).
- Don't use vLLM `data_parallel_size>1` under `torchrun` with lmms-eval: vLLM's per-step DP all-reduces desync with
  lmms-eval's collectives (gloo "Received data size doesn't match").
- Don't set a low `max_new_tokens` floor: verbose multi-image answers get cut before the option letter.
- `ocrbench_accuracy` divides by a fixed 1000, so `--limit` runs show tiny OCRBench scores. Only full runs are meaningful.
- Upstream MUIRBench has no `doc_to_messages`, so lmms-eval places all images before the text and leaves literal
  `<image>` markers in the question (Qwen3-VL-2B: 23.3 vs 47.4 published). Use our pinned
  `tasks/muirbench_interleaved` instead: same scoring, images inserted at their markers.
- Video decoding needs the cluster FFmpeg 7.1.2 libs plus LAME/x264/x265/bzip2/fontconfig/X11 on `LD_LIBRARY_PATH`
  (set in the slurm script). Compute nodes lack libXv/fontconfig that the login node has, so verify library fixes on a
  compute node (`evals/common/env/probe_torchcodec_libs.sh`, ~2 min). Without them torchcodec fails to load,
  qwen-vl-utils falls back to `torchvision.io.read_video` (removed in torchvision 0.28), and lmms-eval still exits 0,
  so the script fails any GPU shard that writes no results JSON.
- **TowerVision (LLaVA-NeXT + Gemma-2) needs two fixes before any number from it is real.** Both fail silently.
  1. `LMMS_MODEL=llava_hf` alone resolves to lmms-eval's **chat** class, which feeds the processor OpenAI-style
     content *lists*. TowerVision's `chat_template.jinja` is the stock Gemma-2 one (`{{ message['content'] | trim }}`,
     a string), so jinja stringifies the list: the prompt carries a literal `[{'type': 'image'}, ...]` and **zero**
     `<image>` tokens. `generate()` raises `Image features and image tokens do not match, tokens: 0, features: N`,
     the wrapper catches it and returns `""` -- run exits 0, every response empty, every score 0 (job 2266297).
     Pass `FORCE_SIMPLE=1` to get the simple class, which builds `"<image>\n{context}"` as the model card prescribes.
  2. Its `config.json` ships top-level `"tie_word_embeddings": false` while the checkpoint contains **no**
     `lm_head.weight` (Gemma-2 ties it to `embed_tokens`). transformers 5.x honors the top-level flag, so `lm_head`
     is randomly initialized -- `lm_head std == initializer_range == 0.02` -- and the model emits multilingual noise
     on text-only prompts too. Fixed locally by setting `"tie_word_embeddings": true` in the model dir
     (`config.json.orig` is the pristine upstream copy). The only line in the load report is
     `lm_head.weight | MISSING`; treat that line as fatal, not cosmetic.

- ViMUL-Bench tasks ship in its dataset repo. They are pinned (dereferenced copy) in `tasks/vimul_bench_mcq`; the slurm
  script passes `--include_path evals/vision/tasks`.
- `tasks/cot_ab` holds the chain-of-thought A/B (`cotab_{mmmu_val,mathvista,visulogic}_{direct,cot}`): three
  benchmark pairs whose two arms differ only in the prompt, scored by one CoT-aware extractor that is applied to
  BOTH arms. Every tracked benchmark otherwise suppresses reasoning ("answer with the option letter only", or
  `max_new_tokens=16`), so this is the only measurement of CoT capability in the suite. Each task reports
  `cot_acc` (CoT-aware extraction), `cot_acc_upstream` (the benchmark's stock extractor, so the direct arm stays
  comparable to the tracked number), `cot_commit_rate` and `cot_median_chars` -- a flat delta with a low commit
  rate means "cannot terminate", not "reasoning does not help". See `tasks/cot_ab/SOURCE.txt`.

## First milestone: replicate Qwen3-VL-2B-Instruct

Before trusting EuroVL numbers, reproduce the reference model on a subset of benchmarks via lmms-eval + native
vLLM, with Qwen3-VL instruct sampling (top_p 0.8, top_k 20, temperature 0.7, presence_penalty 1.5, seed 3407) and
greedy as a second setting. Target: within ~1–2 points of the published score. Qwen notes that some prompts were
modified for their report, so small, consistent gaps are expected.
