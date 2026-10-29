#!/usr/bin/env bash
# ==============================================================================
# Projector alignment (PA) for the large EuroVL backbones, at TP=2:
#   eurollm -> euro_vl_9b_pa_sft_config       (EuroLLM-9B-Instruct-2512v2)
#   qwen3   -> qwen3_euro_vl_8b_pa_sft_config (Qwen3-8B)
#
# Submits the production launcher scripts/slurm_eurollm_sft_full_64n.sh (self-chaining, recipe
# stamp, host-memory settings) with the run settings of the 2B PA run eurollm_pa_v2 (job 1873151):
# 3720 iterations at GBS 1024, 8 workers, packing buffer 90, save/eval every 500, 64 eval iters.
# The recipe sets the same values (tests/unit_tests/recipes/test_euro_vl_large_recipes.py pins
# them); they are repeated here only because that launcher overrides them with its SFT defaults.
#
#   scripts/slurm_pa_large.sh eurollm                       # 64 nodes: ~8 h (9B) / ~6 h (8B), one link
#   scripts/slurm_pa_large.sh qwen3 --nodes=16              # extra args go to sbatch
#
# Smoke (two 10-iteration links at GBS 128, the second resuming the first, into a scratch dir):
#   SMOKE=1 scripts/slurm_pa_large.sh eurollm --nodes=4 --time=00:40:00
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

model=${1:?usage: slurm_pa_large.sh <eurollm|qwen3> [sbatch args...]}
shift
case $model in
    eurollm) recipe=euro_vl_9b_pa_sft_config run=eurollm_9b_pa ;;
    qwen3) recipe=qwen3_euro_vl_8b_pa_sft_config run=qwen3_8b_pa ;;
    *) echo "model must be eurollm or qwen3"; exit 1 ;;
esac
runs=/e/scratch/e-ext-2025e01-100/viveiros1/euro_vl_runs

export RECIPE=$recipe
export TRAIN_ITERS=3720 GBS=1024 NUM_WORKERS=8 PACK_BUF=90
export SAVE_INTERVAL=500 EVAL_INTERVAL=500 EVAL_ITERS=64
export SAVE_DIR=$runs/$run RUN_NAME=${run//_/-}
# The launcher pins TP=1 for the 2B SFT; these come after it on the command line and win.
export EXTRA_ARGS="model.tensor_model_parallel_size=2 model.sequence_parallel=true ${EXTRA_ARGS:-}"
name=${run//_/-}
if [ "${SMOKE:-0}" = 1 ]; then
    export TRAIN_ITERS=20 GBS=128 SAVE_INTERVAL=10 EVAL_INTERVAL=10 EVAL_ITERS=2
    export SAVE_DIR=$runs/smoke_$run RUN_NAME=smoke-${run//_/-}
    export EXTRA_ARGS="$EXTRA_ARGS train.exit_interval=10"
    export CHAIN_SBATCH_ARGS="${CHAIN_SBATCH_ARGS:---time=00:40:00}"
    name=smoke-$name
fi

# Queued below every other job of ours (priorities here differ by < 2,000; the age factor adds at
# most 32,500 over 7 days), so the 2B Quokka links and eval jobs go first. NICE=0 for normal priority.
NICE=${NICE:-10000}

mkdir -p logs/pa_large
logs="--output=logs/pa_large/${name}_%j.out --error=logs/pa_large/${name}_%j.err"
# Chained links keep these logs too (the launcher's own #SBATCH --output is the Quokka SFT's dir).
export CHAIN_SBATCH_ARGS="$logs --nice=$NICE ${CHAIN_SBATCH_ARGS:-}"
# shellcheck disable=SC2086
sbatch --parsable --nodes=64 --nice="$NICE" --job-name="$name" $logs "$@" scripts/slurm_eurollm_sft_full_64n.sh
