#!/usr/bin/env bash
# ==============================================================================
# eurollm_pa_v2 (PA run trained with the corrected legacy=True tokenizer):
#   1. export the Megatron checkpoint to HF
#   2. generate image_eval_100 captions with the KV-cached HF backend
# Judging is a separate step (run_eurollm_pa_v2_judge.sh) so the captions can be inspected first.
#
# Usage:  sbatch evals/caption_judge/scripts/run_eurollm_pa_v2_generate.sh
# ==============================================================================

#SBATCH --job-name=eurollm-pa-v2-gen
#SBATCH --account=e-ext-2025e01-100
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --time=02:00:00
#SBATCH --output=logs/euro_vl_eval/eurollm_pa_v2_gen_%j.out
#SBATCH --error=logs/euro_vl_eval/eurollm_pa_v2_gen_%j.err

set -uo pipefail
cd "$HOME/Megatron-Bridge"
export HF_HUB_OFFLINE=1

MOONVIT="/scratch/hf_models/moonshotai-MoonViT-SO-400M"
EUROLLM_BASE="/scratch/hf_models/euro_vl_2b_2512_hf"
CKPT="/scratch/euro_vl_runs/eurollm_pa_v2/iter_0003720"
EXPORT="/scratch/hf_models/eurollm_pa_v2_iter3720_export"
TAG="eurollm-pa-v2-iter3720"

echo "=== $(date) | job $SLURM_JOB_ID | node $SLURMD_NODENAME | tag=$TAG ==="

if [ -e "$EXPORT" ]; then
  echo "FATAL: $EXPORT already exists, refusing to overwrite"
  exit 1
fi

echo "--- export Megatron -> HF $(date) ---"
./apptainer.sh uv run --no-sync python examples/conversion/convert_checkpoints.py export \
    --hf-model "$EUROLLM_BASE" --megatron-path "$CKPT" --hf-path "$EXPORT" \
    || { echo "EXPORT FAILED"; exit 1; }

echo "--- generate image_eval_100 (HF backend) $(date) ---"
CUDA_VISIBLE_DEVICES=0 ./apptainer.sh uv run --no-sync python -m torch.distributed.run --nproc_per_node=1 \
    --master_port=29500 -m evals.caption_judge.generate_captions \
    --manifest evals/caption_judge/data/image_eval_100.jsonl \
    --model_backend hf --model_variant eurollm \
    --hf_model_path "$EXPORT" \
    --tokenizer_path "$EUROLLM_BASE" --moonvit_path "$MOONVIT" \
    --model_tag "$TAG" --max_new_tokens 640 \
    || { echo "GENERATE FAILED"; exit 1; }

echo "=== $(date) | job $SLURM_JOB_ID done ==="
