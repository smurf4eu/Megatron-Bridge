#!/usr/bin/env bash
# ==============================================================================
# Text-only benchmarks with lm-evaluation-harness + vLLM. See evals/text/README.md.
#
# MODEL must be a plain *ForCausalLM directory: for VLMs, extract the language model first (text-only input makes
# M-RoPE identical to 1D RoPE, so the extracted LM computes exactly what the VLM does on text).
#
# One node, 4 GPUs, 4 independent single-GPU lm_eval processes with their own task subsets.
# Compute nodes are offline: datasets (and NLTK data for IFEval/IFBench) must be prepared on the login node.
#
# Usage:
#   MODEL=/e/scratch/e-ext-2025e01-100/eurovl/models/<llm> LIMIT=20 sbatch evals/text/slurm/run_lm_eval.sh
#   MODEL=... EXTRA_MODEL_ARGS=enable_thinking=False sbatch evals/text/slurm/run_lm_eval.sh   # Qwen3-family chat models
#   MODEL=... TASKS=humaneval,mbpp UNSAFE_CODE=1 sbatch evals/text/slurm/run_lm_eval.sh   # coding tasks
# Env: MODEL (required), TAG, TASKS, LIMIT, EXTRA_MODEL_ARGS, UNSAFE_CODE, SUBSAMPLE_N, SUBSAMPLE_SEED, GEN_KWARGS,
#      FEWSHOT_MULTITURN (pass --fewshot_as_multiturn; only meaningful for few-shot tasks under a chat template),
#      NO_CHAT_TEMPLATE (=1: drop --apply_chat_template and score raw text, the standard base-model setting;
#      the run dir gets a _nochat suffix). Without it lm-eval already defaults fewshot_as_multiturn to True
#      whenever --apply_chat_template is set, so FEWSHOT_MULTITURN=1 changes nothing on that path.
#
# GEN_KWARGS overrides a task's generation settings, e.g. GEN_KWARGS=max_gen_toks=8192.
#
# NOTE on MMLU-ProX: 18-86% of its responses score [invalid] (no parseable answer letter). At the 2048-token
# default the invalid responses sat exactly at the ceiling, which looked like truncation -- but raising the
# budget to 8192 did NOT help: the rate stayed put (English 32% -> 34%) and the invalid responses simply grew
# to fill the new ceiling (median ~8k chars at 2048, ~23-37k chars at 8192). The model expands to whatever
# budget it is given without converging on an answer, the same behaviour already documented for MMMU. So the
# low MMLU-ProX scores are a genuine model property (failure to terminate), not a harness bug to tune away,
# and raising max_gen_toks only makes the failures more expensive.
#
# HF_METRICS_CACHE is set PER PROCESS because hf `evaluate` keys its scratch arrow file on the metric name
# alone: every code_eval scorer writes and then deletes the SAME
# $HF_METRICS_CACHE/code_eval/default/default_experiment-1-0.arrow (lm-eval calls `evaluate.load("code_eval")`
# with no experiment_id). Run two humaneval processes at once and whichever finishes first removes the file out
# from under the other, which dies with FileNotFoundError on os.remove -- after generating every answer, and
# taking the results json for every OTHER task in that process down with it. Seen on 2026-10-12: three
# concurrent checkpoint jobs, two lost the race and lost ifbench along with humaneval.
#
# UNSAFE_CODE=1 passes lm-eval's --confirm_run_unsafe_code, which the coding tasks (humaneval*, mbpp*) require
# because scoring EXECUTES the model's generated Python in-process on the compute node. Opt-in on purpose: it is
# off for every other task group, so a stray code task can never silently start executing generations.
# ==============================================================================

#SBATCH --job-name=eurovl-text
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
: "${MODEL:?set MODEL to a *ForCausalLM directory}"
TAG=${TAG:-$(basename "$MODEL")}
LIMIT=${LIMIT:-}
NGPU=4

# Instruction Following: ifeval, ifbench | Knowledge: mmlu, mmlu_pro, gpqa_main_zeroshot
TASK_GROUPS=(
  "mmlu_pro"
  "mmlu"
  "ifeval,ifbench"
  "gpqa_main_zeroshot"
)
if [ -n "${TASKS:-}" ]; then
  TASK_GROUPS=("" "" "" "")
  i=0
  for t in ${TASKS//,/ }; do
    g=$((i % NGPU)); TASK_GROUPS[$g]="${TASK_GROUPS[$g]:+${TASK_GROUPS[$g]},}$t"; i=$((i + 1))
  done
fi

source $R/envs/text/bin/activate
# EVAL_OUT_ROOT (default: $R) receives results, the datasets cache and the vLLM/FlashInfer/metric caches. $R stays the
# read-only source of environments, models and the HF hub cache, so a project member who cannot write to $R sets
# EVAL_OUT_ROOT to a folder of their own (and passes sbatch --output/--error for the Slurm logs).
O=${EVAL_OUT_ROOT:-$R}
export HF_HOME=$R/hf_cache
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}
export HF_DATASETS_CACHE=$O/hf_cache/lm_eval_datasets
export NLTK_DATA=$R/nltk_data
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# The coding tasks need TWO independent opt-ins, not one: lm-eval's --confirm_run_unsafe_code (passed below)
# AND the HF `code_eval` metric's own HF_ALLOW_CODE_EVAL=1, which it checks itself and otherwise raises
# `ValueError(_WARNING)` from code_eval.py. Setting only the first still fails at scoring time, after all
# generation is done, and takes the math task sharing that GPU down with it (job 2149508).
# Both are gated on the same UNSAFE_CODE opt-in, so neither can switch on for a non-coding run.
[ -n "${UNSAFE_CODE:-}" ] && export HF_ALLOW_CODE_EVAL=1

# SUBSAMPLE_N=200 scores a fixed random subsample of each task, for tracking a model across checkpoints.
# 200 is the recommended size; see the measurement note in evals/vision/slurm/run_lmms_eval.sh.
# NOT --limit: that is a contiguous slice, and on the grouped multilingual benchmarks (MMLU-ProX, MMMLU) the
# first N rows of a subtask are one subject, not a sample. lm-eval raises if limit and samples are both set,
# so the two are mutually exclusive here too. Run dirs are tagged _sub<N>; fill_results_sheet.py refuses them.
if [ -n "${SUBSAMPLE_N:-}" ]; then
  [ -n "$LIMIT" ] && { echo "SUBSAMPLE_N and LIMIT are mutually exclusive (lm-eval rejects both)"; exit 1; }
  export SUBSAMPLE_N SUBSAMPLE_SEED=${SUBSAMPLE_SEED:-1234}
  LAUNCHER="python $EVALS/common/lm_eval_subsample.py"
  echo "subsample: $SUBSAMPLE_N docs/task (seed $SUBSAMPLE_SEED) -- progress signal, not a benchmark result"
else
  LAUNCHER="python -m lm_eval"
fi

CHAT_ARGS="--apply_chat_template ${FEWSHOT_MULTITURN:+--fewshot_as_multiturn}"
if [ -n "${NO_CHAT_TEMPLATE:-}" ]; then
  # lm-eval rejects --fewshot_as_multiturn without a chat template.
  [ -n "${FEWSHOT_MULTITURN:-}" ] && { echo "NO_CHAT_TEMPLATE and FEWSHOT_MULTITURN are mutually exclusive"; exit 1; }
  CHAT_ARGS=""
fi

RUN=${TAG}_text_$(date +%Y%m%d_%H%M)${LIMIT:+_limit${LIMIT}}${SUBSAMPLE_N:+_sub${SUBSAMPLE_N}}${NO_CHAT_TEMPLATE:+_nochat}
OUT=$O/results/$RUN
mkdir -p "$OUT"

echo "=== $(date) | job ${SLURM_JOB_ID:-local} | node ${SLURMD_NODENAME:-$(hostname)} ==="
echo "model=$MODEL limit=${LIMIT:-none} out=$OUT"

MODEL_ARGS="pretrained=${MODEL},tensor_parallel_size=1,gpu_memory_utilization=0.85,max_model_len=16384${EXTRA_MODEL_ARGS:+,${EXTRA_MODEL_ARGS}}"

pids=()
for g in $(seq 0 $((NGPU - 1))); do
  tasks=${TASK_GROUPS[$g]}
  [ -z "$tasks" ] && continue
  echo "--- GPU $g: $tasks"
  # FlashInfer JITs its kernels into one shared workspace by default; concurrent jobs writing it at once
  # crashed vLLM startup (~9 node-h lost in the 2026-10-14 category fill). One workspace per job and GPU.
  CUDA_VISIBLE_DEVICES=$g VLLM_CACHE_ROOT=$O/cache/vllm/gpu$g \
    FLASHINFER_WORKSPACE_BASE=$O/cache/flashinfer/${SLURM_JOB_ID:-local}/gpu$g \
    HF_METRICS_CACHE=$O/cache/metrics/${SLURM_JOB_ID:-local}/gpu$g \
    $LAUNCHER \
      --model vllm \
      --model_args "$MODEL_ARGS" \
      --tasks "$tasks" \
      --include_path "$EVALS/text/tasks" \
      $CHAT_ARGS \
      --batch_size auto \
      --output_path "$OUT/gpu$g" \
      --log_samples \
      ${LIMIT:+--limit $LIMIT} ${UNSAFE_CODE:+--confirm_run_unsafe_code} ${GEN_KWARGS:+--gen_kwargs $GEN_KWARGS} \
      > "$OUT/gpu$g.log" 2>&1 &
  pids+=($!)
done

fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
for g in $(seq 0 $((NGPU - 1))); do
  [ -z "${TASK_GROUPS[$g]}" ] && continue
  if [ -z "$(find "$OUT/gpu$g" -name 'results_*.json' 2>/dev/null | head -1)" ]; then
    echo "FAIL: GPU $g (${TASK_GROUPS[$g]}) produced no results json"; fail=1
  fi
  echo "--- GPU $g tail"; tail -30 "$OUT/gpu$g.log"
done
echo "=== $(date) | done (fail=$fail) -> $OUT ==="
exit $fail
