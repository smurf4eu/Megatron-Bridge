#!/usr/bin/env bash
# ==============================================================================
# EuroVL-2B (EuroLLM-1.7B + MoonViT, M-RoPE) full SFT — full real mixture.yaml.
#
# 1-hour throughput/timing estimation run: no fixed train_iters target, just
# let it run for the walltime and read iteration-time/TFLOP-s off the log to
# extrapolate a real run's total wall-clock time.
#
# Requires a PA checkpoint to already exist (euro_vl_2b_sft_config raises
# FileNotFoundError otherwise -- see euro_vl.py).
#
# Usage:
#   sbatch scripts/slurm_sft_full_mix.sh
#   NNODES=8 sbatch scripts/slurm_sft_full_mix.sh   # override node count
# ==============================================================================

#SBATCH --job-name=eurollm-sft-full-mix
#SBATCH --account=e-ext-2025e01-100
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/eurollm_sft_full_mix/slurm_%j.out
#SBATCH --error=logs/eurollm_sft_full_mix/slurm_%j.err

set -euo pipefail

# ── Tunables (env-overridable) ───────────────────────────────────────────
RECIPE="${RECIPE:-euro_vl_2b_sft_config}"
NUM_WORKERS="${NUM_WORKERS:-8}"
PACK_BUF="${PACK_BUF:-256}"
GBS="${GBS:-1024}"
# Large placeholder -- this run is walltime-bound (1h), not iteration-bound;
# only used to size the LR warmup/decay schedule shape, not expected to finish.
TRAIN_ITERS="${TRAIN_ITERS:-10000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-500}"
EVAL_INTERVAL="${EVAL_INTERVAL:-500}"
EVAL_ITERS="${EVAL_ITERS:-64}"
# Separate throwaway save dir so this timing run never touches the real
# eurollm_sft checkpoint/resume state.
SAVE_DIR="${SAVE_DIR:-/e/scratch/e-ext-2025e01-100/viveiros1/euro_vl_runs/eurollm_sft_full_mix_timing}"
RUN_NAME="${RUN_NAME:-eurollm-sft-full-mix-timing}"

cd "$HOME/Megatron-Bridge"

echo "=== $(date) | job $SLURM_JOB_ID | nodes=$SLURM_JOB_NUM_NODES ($SLURM_JOB_NODELIST) ==="
echo "expect world_size = 4 * $SLURM_JOB_NUM_NODES = $((4 * SLURM_JOB_NUM_NODES))"
echo "recipe=$RECIPE workers=$NUM_WORKERS pack_buf=$PACK_BUF gbs=$GBS iters=$TRAIN_ITERS (walltime-bound, 1h)"
echo "mixture=<recipe default: EuroVL-Data/energon-data/mixture.yaml> save_dir=$SAVE_DIR run_name=$RUN_NAME"

# srun-native: inherits nodes x ntasks-per-node from the header. --gpu-bind=none lets
# every task see all 4 GPUs so Bridge selects by LOCAL_RANK.
srun --gpu-bind=none ./apptainer.sh \
    uv run --no-sync python scripts/training/run_recipe.py \
        --recipe "$RECIPE" --step_func vlm_step \
        logger.log_interval=1 \
        logger.wandb_exp_name="$RUN_NAME" \
        train.micro_batch_size=1 \
        train.train_iters="$TRAIN_ITERS" \
        train.global_batch_size="$GBS" \
        dataset.num_workers="$NUM_WORKERS" \
        dataset.packing_buffer_size="$PACK_BUF" \
        checkpoint.save_interval="$SAVE_INTERVAL" \
        checkpoint.save="$SAVE_DIR" \
        checkpoint.load="$SAVE_DIR" \
        logger.wandb_save_dir="$SAVE_DIR/wandb" \
        validation.eval_interval="$EVAL_INTERVAL" \
        validation.eval_iters="$EVAL_ITERS" \
        scheduler.lr_decay_iters="$TRAIN_ITERS" \
        scheduler.lr_warmup_iters="$((TRAIN_ITERS / 10))"

echo "=== $(date) | job $SLURM_JOB_ID done ==="
