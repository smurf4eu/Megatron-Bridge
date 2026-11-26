#!/usr/bin/env bash
# ==============================================================================
# Vision benchmarks (image / video / multilingual) with lmms-eval + native vLLM.
# Rule-based scoring, task-default greedy decoding. See evals/vision/README.md.
#
# One node, 4 GPUs, 4 independent single-GPU lmms-eval processes, each with its
# own task subset. vLLM data_parallel_size>1 under torchrun is NOT used: vLLM's
# per-step DP all-reduces interleave with lmms-eval's own collectives and desync.
#
# Compute nodes are offline: models + datasets must already be prepared under
# /e/scratch/e-ext-2025e01-100/eurovl (see evals/README.md "Storage").
#
# Usage (from anywhere):
#   MODEL=/e/scratch/e-ext-2025e01-100/eurovl/models/Qwen3-VL-2B-Instruct LIMIT=20 sbatch evals/vision/slurm/run_lmms_eval.sh
#   MODEL=... sbatch evals/vision/slurm/run_lmms_eval.sh                       # phase-1 image set
#   MODEL=... TASKS=mvbench,lvbench,vimulmcq_test sbatch evals/vision/slurm/run_lmms_eval.sh
# Env: MODEL (required), TAG (default: model dir name), TASKS, LIMIT, EXTRA_MODEL_ARGS, SUBSAMPLE_N, SUBSAMPLE_SEED,
#      LMMS_MODEL, MODEL_ARGS_OVERRIDE, FORCE_SIMPLE, GROUP_EXTRA_ARGS, GEN_KWARGS
# GEN_KWARGS (e.g. repetition_penalty=1.05) is passed as --gen_kwargs and merged into EVERY task's
# generation_kwargs; it is the only way to set sampling params, since the vLLM backend builds SamplingParams
# from them and ignores the model dir's generation_config.json. Use a distinct TAG so the run is not
# mistaken for a default-decoding one.
# ==============================================================================

#SBATCH --job-name=eurovl-vision
#SBATCH --account=e-ext-2025e01-100
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --time=04:00:00
#SBATCH --output=/e/scratch/e-ext-2025e01-100/eurovl/logs/slurm/%x_%j.out
#SBATCH --error=/e/scratch/e-ext-2025e01-100/eurovl/logs/slurm/%x_%j.err

set -uo pipefail

R=/e/scratch/e-ext-2025e01-100/eurovl
EVALS=${EVALS:-$HOME/Megatron-Bridge/evals}
: "${MODEL:?set MODEL to a model directory, e.g. $R/models/Qwen3-VL-2B-Instruct}"
# A typo'd MODEL is only discovered when vLLM tries to load it, minutes into a job that already holds
# four GPUs (jobs 2283083/2283084 pointed at $R/hf_models instead of the real .../viveiros1/hf_models).
[ -d "$MODEL" ] || { echo "no such model directory: $MODEL"; exit 1; }
TAG=${TAG:-$(basename "$MODEL")}
LIMIT=${LIMIT:-}
NGPU=4

# Default: phase-1 image set, split balanced by doc count / image size. TASKS overrides (round-robin over GPUs).
TASK_GROUPS=(
  "docvqa_val"
  "infovqa_val,chartqa"
  "ai2d,ocrbench,mmstar,countbench"
  "muirbench_interleaved,blink,realworldqa"
)
if [ -n "${GROUPS_SPEC:-}" ]; then
  # Explicit per-GPU groups, ';'-separated (e.g. "lvbench;vimulmcq_arabic_test,vimulmcq_bengali_test;...").
  IFS=';' read -r -a TASK_GROUPS <<< "$GROUPS_SPEC"
  while [ ${#TASK_GROUPS[@]} -lt $NGPU ]; do TASK_GROUPS+=(""); done
elif [ -n "${TASKS:-}" ]; then
  TASK_GROUPS=("" "" "" "")
  i=0
  for t in ${TASKS//,/ }; do
    g=$((i % NGPU)); TASK_GROUPS[$g]="${TASK_GROUPS[$g]:+${TASK_GROUPS[$g]},}$t"; i=$((i + 1))
  done
fi

# One long task on all GPUs: SHARD_TASK=<task> SHARD_DOCS=<total docs> gives each GPU a contiguous --offset/--limit
# slice. fill_results_sheet.py merges the slices (sample-weighted) only if they cover the whole task.
SHARD_ARGS=("" "" "" "")
if [ -n "${SHARD_TASK:-}" ]; then
  : "${SHARD_DOCS:?set SHARD_DOCS to the total doc count of the task}"
  # --limit/--offset are applied PER LEAF TASK (api/task.py build_all_requests), not across a group. On a
  # group task the offset-0 shard therefore sweeps EVERY subtask in full while the others find no docs at
  # all and exit in seconds -- so "4-way sharded" silently becomes "one GPU does 100% of the work, and
  # times out". That burned two 12h jobs on `mvbench` (20 subtasks x 200 docs); use GROUPS_SPEC to split a
  # group by SUBTASK instead.
  for _dir in "${INCLUDE_PATH:-$EVALS/vision/tasks}" "$R/third_party/lmms-eval/lmms_eval/tasks"; do
    _y=$(find "$_dir" -name "${SHARD_TASK}.yaml" 2>/dev/null | head -1)
    [ -n "$_y" ] || continue
    if grep -qE '^group:' "$_y"; then
      echo "SHARD_TASK=$SHARD_TASK is a GROUP ($_y): --offset would give shard 0 the whole task."
      echo "Split it by subtask with GROUPS_SPEC instead."; exit 1
    fi
    break
  done
  [ -n "$LIMIT" ] && { echo "SHARD_TASK and LIMIT are mutually exclusive"; exit 1; }
  chunk=$(( (SHARD_DOCS + NGPU - 1) / NGPU ))
  for g in $(seq 0 $((NGPU - 1))); do
    TASK_GROUPS[$g]=$SHARD_TASK
    SHARD_ARGS[$g]="--limit $chunk --offset $((g * chunk))"
  done
fi
# Video tasks with long clips (LVBench: up to 768 frames/request) need smaller batches to bound host RAM.
BATCH_SIZE=${BATCH_SIZE:-64}

source $R/envs/bench/bin/activate
# EVAL_OUT_ROOT (default: $R) receives results, dataset caches and the vLLM/FlashInfer caches. $R stays the source of
# environments, models and the HF hub cache, which need only read access. A project member who cannot write to $R
# sets EVAL_OUT_ROOT to a folder of their own (and passes sbatch --output/--error for the Slurm logs).
O=${EVAL_OUT_ROOT:-$R}
export HF_HOME=$R/hf_cache
if [ "$O" != "$R" ]; then export HF_DATASETS_CACHE=$O/hf_cache/datasets; fi
# Many lmms-eval tasks set `token: True`; point at the user's own token instead of copying it into shared storage.
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}
export LMMS_EVAL_DATASETS_CACHE=$O/hf_cache/lmms_eval_datasets
# NLTK corpora for the OCR/document scorers (ocrbench_v2's METEOR, cc_ocr's doc-parsing F1). Prefetched on the
# login node; without this the compute node cannot find them and the task dies at SCORING time, after all
# generation is already done -- `tenacity.RetryError[LookupError]`, naming no task (job 2148285, gpu0).
export NLTK_DATA=$R/nltk_data
# Python imports `sitecustomize` at startup, so this makes every shard retry a transient video
# read instead of dying on it. qwen_vl_utils falls back to torchvision.io.read_video (REMOVED in
# torchvision 0.28) on ANY backend error, and that AttributeError escapes its try block -- one
# flaky GPFS open under four concurrent shards therefore kills a 12 h job while naming the wrong
# cause. Cost us jobs 2271187 and two shards of 2283099. EUROVL_VIDEO_RETRY=0 disables it.
export PYTHONPATH="$EVALS/vision/sitecustomize${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Video decoding: torchcodec needs the cluster FFmpeg 7 libs + codec deps; compute nodes also lack libXv/fontconfig
# (verified with evals/common/env/probe_torchcodec_libs.sh). Without them qwen-vl-utils falls back to
# torchvision.io.read_video, removed in torchvision 0.28.
SW=/e/software/default/stages/2026/software
for p in FFmpeg/7.1.2-GCCcore-14.3.0 LAME/3.100-GCCcore-14.3.0 x264/20250831-GCCcore-14.3.0 x265/4.1-GCCcore-14.3.0 \
         bzip2/1.0.8-GCCcore-14.3.0 fontconfig/2.17.0-GCCcore-14.3.0 X11/20250608-GCCcore-14.3.0; do
  export LD_LIBRARY_PATH=$SW/$p/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
done

RUN=${TAG}_vision_$(date +%Y%m%d_%H%M)${LIMIT:+_limit${LIMIT}}${SUBSAMPLE_N:+_sub${SUBSAMPLE_N}}
OUT=$O/results/$RUN
mkdir -p "$OUT"

echo "=== $(date) | job ${SLURM_JOB_ID:-local} | node ${SLURMD_NODENAME:-$(hostname)} ==="
echo "model=$MODEL limit=${LIMIT:-none} out=$OUT"
python -c "import vllm, torch, lmms_eval; print('vllm', vllm.__version__, 'torch', torch.__version__)"
# Prove the video-retry patch is actually loaded, rather than inferring it from the absence of a
# crash: sitecustomize logs at INFO before any basicConfig runs, so its install message never
# reaches a shard log and "no error" looks identical to "never installed".
python -c "
import sys, sitecustomize
armed = any(type(f).__name__ == '_PatchOnImport' for f in sys.meta_path)
print('video-retry patch:', 'ARMED' if armed else 'NOT ARMED', '<-', sitecustomize.__file__)
" || echo "video-retry patch: NOT LOADED (sitecustomize import failed)"

# max_new_tokens is a FLOOR, not a cap. `simple/vllm.py:_select_max_new_tokens` returns
# max(task_yaml_value, model_default), and chat/vllm.py's default is 4096 -- so a task yaml asking for LESS than
# 4096 is silently ignored (upstream ocrbench_v2's 128, vsibench's 16, erqa/embspatial's 1024 all run at 4096).
# Raising a task above 4096 works via its yaml; LOWERING it is only possible here, e.g.
#   EXTRA_MODEL_ARGS=max_new_tokens=16
# That matters for scorers that read only the first word/line of the response (vsibench's fuzzy_matching,
# embspatial's start-anchored letter regex): at the 4096 floor a chatty answer scores 0 no matter how right it is.
# fps=2 (Qwen3-VL's recommended sampling): frame count adapts to clip length (capped by max_frame_num). A fixed
# nframes=32 crashes on short clips (MVBench has 30-frame videos: "nframes should in interval [2, 30]").
MODEL_ARGS="model=${MODEL},tensor_parallel_size=1,gpu_memory_utilization=0.85,fps=2${EXTRA_MODEL_ARGS:+,${EXTRA_MODEL_ARGS}}"
# GROUP_EXTRA_ARGS="a;b;c;d" appends per-GPU model args (aligned with GROUPS_SPEC) after EXTRA_MODEL_ARGS, so a
# task that needs a different max_new_tokens floor (mtvqa_local runs at 64) can share a job with default tasks.
IFS=';' read -r -a GROUP_EXTRA <<< "${GROUP_EXTRA_ARGS:-}"
# Non-vLLM backends (e.g. LMMS_MODEL=llava_hf, whose own model card prescribes the stock HF
# LlavaNextProcessor/LlavaNextForConditionalGeneration path) take different model args entirely,
# so MODEL_ARGS_OVERRIDE replaces the string wholesale rather than appending to it.
LMMS_MODEL=${LMMS_MODEL:-vllm}
[ -n "${MODEL_ARGS_OVERRIDE:-}" ] && MODEL_ARGS="$MODEL_ARGS_OVERRIDE"
echo "backend=$LMMS_MODEL model_args=$MODEL_ARGS"
# FORCE_SIMPLE=1 adds --force_simple, which makes lmms-eval pick a backend's `simple` class over its `chat` one
# (models/__init__.py:_build_available_models_preferred prefers chat whenever both exist).
# REQUIRED for llava_hf on TowerVision: chat/llava_hf.py hands the processor OpenAI-style content LISTS, but
# TowerVision's chat_template.jinja is the stock Gemma-2 one -- `{{ message['content'] | trim }}` assumes a
# STRING, so jinja stringifies the list and the prompt ends up containing the literal
# "[{'type': 'image'}, {'type': 'text', ...}]" and ZERO <image> tokens. generate() then raises
# "Image features and image tokens do not match, tokens: 0, features: N", which the wrapper CATCHES and turns
# into "" -- the run completes, every response is empty and every score is 0 (job 2266297).
# simple/llava_hf.py instead builds "<image>\n{context}" as a string and applies the tokenizer's own chat
# template, which is exactly what the TowerVision model card prescribes.
INCLUDE_PATH=${INCLUDE_PATH:-$EVALS/vision/tasks}

# SUBSAMPLE_N=200 scores a fixed random subsample of each task instead of the full set, for tracking a model
# across checkpoints cheaply. 200 is the recommended size, measured by bootstrapping the stored per-doc scores
# of real full runs (4000 draws/size): the 90th percentile of |subsample - full score| is ~5 points at n=200
# against ~8 at n=100 and ~11 at n=50, on any benchmark scoring near 50% (AI2D, MMStar, RealWorldQA, ViMUL).
# Benchmarks sitting at an extreme are tighter (DocVQA at 92.7 -> 2.7). So n=200 sees a
# real ~10-point move; it cannot see +2. For a bare regression check n=100 still gets the DIRECTION right ~100%
# of the time when the true gap is ~20 points. NOT --limit: that takes a contiguous slice (api/task.py:536), which on these
# source-grouped datasets is one narrow corner of the benchmark and moves for reasons unrelated to the model.
# The sample is fixed by (seed, task, size, split size), so every checkpoint sees the same documents.
# DO NOT subsample OR --limit OCRBench (LIMIT hits the same bug: a 20-doc run that got 20/20
# right reported 2.0, i.e. 20/1000 -- seen on the Molmo2-4B smoke, job 2267044). Its aggregator ends `return Final_score / 1000` (tasks/ocrbench/utils.py) --
# a HARDCODED denominator, not len(results) -- so a subsampled run scales the score by n/1000 and reports a
# silently tiny number with nothing marking it wrong (full 4.5 -> 0.3 at n=100, 0.5 at n=200). Any task whose
# aggregate divides by a constant has the same flaw; OCRBench is the only one among the benchmarks we run.
# The run dir is tagged _sub<N> and fill_results_sheet.py refuses it without --allow_subsample + --out.
if [ -n "${SUBSAMPLE_N:-}" ]; then
  export SUBSAMPLE_N SUBSAMPLE_SEED=${SUBSAMPLE_SEED:-1234}
  LAUNCHER="python $EVALS/common/lmms_eval_subsample.py"
  echo "subsample: $SUBSAMPLE_N docs/task (seed $SUBSAMPLE_SEED) -- progress signal, not a benchmark result"
else
  LAUNCHER="python -m lmms_eval"
fi

pids=()
for g in $(seq 0 $((NGPU - 1))); do
  tasks=${TASK_GROUPS[$g]}
  [ -z "$tasks" ] && continue
  echo "--- GPU $g: $tasks"
  # FlashInfer JITs its kernels into one shared workspace by default; concurrent jobs writing it at once
  # crashed vLLM startup (~9 node-h lost in the 2026-10-14 category fill). One workspace per job and GPU.
  CUDA_VISIBLE_DEVICES=$g VLLM_CACHE_ROOT=$O/cache/vllm/gpu$g \
    FLASHINFER_WORKSPACE_BASE=$O/cache/flashinfer/${SLURM_JOB_ID:-local}/gpu$g \
    $LAUNCHER \
      --model "$LMMS_MODEL" \
      --model_args "${MODEL_ARGS}${GROUP_EXTRA[$g]:+,${GROUP_EXTRA[$g]}}" \
      --tasks "$tasks" \
      --include_path "$INCLUDE_PATH" \
      --batch_size "$BATCH_SIZE" \
      --output_path "$OUT/gpu$g" \
      --log_samples --log_samples_suffix "$TAG" \
      ${LIMIT:+--limit $LIMIT} ${SHARD_ARGS[$g]} ${GEN_KWARGS:+--gen_kwargs "$GEN_KWARGS"} \
      ${FORCE_SIMPLE:+--force_simple} \
      > "$OUT/gpu$g.log" 2>&1 &
  pids+=($!)
done

fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
# lmms-eval can exit 0 after a per-request crash, so also require a results file per shard.
for g in $(seq 0 $((NGPU - 1))); do
  [ -z "${TASK_GROUPS[$g]}" ] && continue
  if ! compgen -G "$OUT/gpu$g/*/*_results.json" > /dev/null; then
    echo "FAIL: GPU $g (${TASK_GROUPS[$g]}) produced no results json"; fail=1
  fi
done
for g in $(seq 0 $((NGPU - 1))); do
  [ -f "$OUT/gpu$g.log" ] && { echo "--- GPU $g tail"; grep -vE "DEBUG|Processed prompts|Rendering|Adding requests" "$OUT/gpu$g.log" | tail -25; }
done
echo "=== $(date) | done (fail=$fail) -> $OUT ==="
exit $fail
