#!/usr/bin/env bash
# ==============================================================================
# EuroVL-9B throughput probe (2026-11-19): does the 9B fit and how much faster is it with
#   (B) activation recompute OFF
# against
#   (A) the WOMBAT production settings (selective recompute of core_attn + mlp),
# run back to back in ONE allocation on identical data (same seed, same mixture, same packs).
# Both runs keep DP overlap OFF. MODE=overlap instead runs one 60-step check of DP overlap + no
# recompute, the setting that deadlocked in job 2993513 before the vision_participation_term fix:
#   MODE=overlap ITERS=60 sbatch --time=00:30:00 scripts/slurm_eurovl_perf_probe.sh
# MODE=buckets repeats that check once per gradient bucket size in BUCKETS_MI (millions of
# parameters, x 2^20; default "128 256"). Without it MCore uses max(40M, 1M x DP) = 40M at DP=32,
# which split the 9B into 97 buckets in job 3015094 (2026-11-20):
#   MODE=buckets ITERS=60 sbatch --time=00:35:00 scripts/slurm_eurovl_perf_probe.sh
# Since 2026-11-20 the SFT recipes overlap the DP syncs in 256M-parameter buckets by default.
# MODE=overlap_ab times any recipe three ways on the same data: no overlap (B_nooverlap), MCore's
# default buckets (O_default) and the recipe's own settings (O_recipe), e.g. the Qwen3 2B at the
# 64-node shape (DP=64, GBS 256 -> 4 micro-batches per GPU, as GBS 1024 at DP=256):
#   MODE=overlap_ab RECIPE=qwen3_euro_vl_2b_sft_config TP=1 GBS=256 \
#     MIXTURE=/e/scratch/e-ext-2025e01-100/EuroVL-Data/energon-data/mixture_wombat.yaml \
#     sbatch --time=00:45:00 scripts/slurm_eurovl_perf_probe.sh
# MODE=resume checks checkpoint save, resume and validation with the recipe's settings (overlap,
# 256M buckets, async save): link 1 validates every 10 steps, saves at step 20 and exits; link 2
# resumes from that checkpoint and runs to ITERS (default 30), validating at step 30:
#   MODE=resume sbatch --time=00:40:00 scripts/slurm_eurovl_perf_probe.sh
#
# Shape: 16 nodes, TP=2 + SP, GBS 64 -> DP=32 and 2 micro-batches per step, the same
# accumulation depth as the 256-node production run (GBS 1024, DP=512). Starts from the 9B PA
# checkpoint (eurollm_9b_pa iter_0003720) with the WOMBAT 9B mixture, exactly like the first
# WOMBAT link. 30 steps per run, no checkpoint saves (save_interval=0), no validation.
#
# Instrumentation:
#   * logger.timing_log_level=1: per-phase timers (forward-backward, grad reduce-scatter,
#     param all-gather, optimizer) with min/max across ranks, every 5 steps;
#   * both runs: PyTorch profiler trace of steps 22-24 on ranks 0 and 32 (two nodes);
#   * every node: nvidia-smi per-second samples (GPU utilization, power, memory, SM clock),
#     the same figures the site monitoring shows, but per phase.
# If run B fails (e.g. OOM without recompute), run C = MLP-only recompute.
#
#   sbatch scripts/slurm_eurovl_perf_probe.sh
# Output: $PROBE_ROOT/<jobid>/{B_norecompute,C_mlp_recompute,A_baseline}/ and logs/perf_probe/.
# ==============================================================================

#SBATCH --job-name=eurovl-perf-probe
#SBATCH --account=e-ext-2025e01-100
#SBATCH --partition=booster
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --time=01:00:00
#SBATCH --output=logs/perf_probe/slurm_%j.out
#SBATCH --error=logs/perf_probe/slurm_%j.err

set -euo pipefail
cd "$HOME/Megatron-Bridge"
mkdir -p logs/perf_probe

PROBE_ROOT="${PROBE_ROOT:-/e/scratch/e-ext-2025e01-100/viveiros1/euro_vl_runs/_perf_probe_9b}"
OUT="$PROBE_ROOT/$SLURM_JOB_ID"
MIXTURE="${MIXTURE:-/e/scratch/e-ext-2025e01-100/EuroVL-Data/energon-data/mixture_eurollm9b.yaml}"
ITERS="${ITERS:-30}"
GBS="${GBS:-64}"
RECIPE="${RECIPE:-euro_vl_9b_sft_config}"
TP="${TP:-2}"
SP=$([ "$TP" -gt 1 ] && echo true || echo false)
# recompute_ab: no recompute (B) vs the WOMBAT recompute settings (A), as in job 2994047.
# overlap:      DP overlap ON + no recompute only (O), to check the vision_participation_term fix
#               (the same setting deadlocked after step 5 in job 2993513). A short NCCL timeout
#               makes a deadlock fail in minutes instead of holding the nodes for an hour.
# buckets:      as overlap, once per bucket size in BUCKETS_MI.
# overlap_ab:   no overlap vs MCore default buckets vs the recipe's settings (any RECIPE/TP).
# resume:       save at step 20 + resume + validation, recipe settings, no profiler.
MODE="${MODE:-recompute_ab}"
BUCKETS_MI="${BUCKETS_MI:-128 256}"
DIST_TIMEOUT="${DIST_TIMEOUT:-$([ "$MODE" = recompute_ab ] && echo 60 || echo 10)}"
mkdir -p "$OUT"

# Same host settings as scripts/slurm_eurollm_sft_full_64n.sh (see the comments there).
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-131072}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
CPU_NODES=$(numactl -H | awk '/^node [0-9]+ cpus: [0-9]/ {print $2}' | paste -sd,)
export CPU_NODES OUT

echo "=== $(date) | job $SLURM_JOB_ID | nodes=$SLURM_JOB_NUM_NODES | out=$OUT | commit=$(git rev-parse --short HEAD) ==="
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$OUT/nodes.txt"

# Per-task wrapper: local rank 0 of every node samples all 4 GPUs once a second for the life of
# the step (slurmstepd kills the sampler when the step ends), then the task execs the trainer.
cat > "$OUT/task.sh" <<'EOF'
#!/usr/bin/env bash
TAG=$1; shift
if [ "$SLURM_LOCALID" = 0 ]; then
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,power.draw,power.limit,memory.used,clocks.sm \
        --format=csv,noheader,nounits -l 1 > "$OUT/$TAG/smi_$(hostname -s).csv" 2>&1 &
fi
exec numactl --membind="$CPU_NODES" ./apptainer.sh uv run --no-sync python scripts/training/run_recipe.py "$@"
EOF
chmod +x "$OUT/task.sh"

COMMON=(
    --recipe "$RECIPE" --step_func vlm_step
    logger.log_interval=5
    logger.timing_log_level=1
    train.micro_batch_size=1
    train.global_batch_size="$GBS"
    train.train_iters="$ITERS"
    dataset.mixture_file="$MIXTURE"
    dataset.num_workers=4
    dataset.num_val_workers=0
    dataset.packing_buffer_size=256
    dataset.val_packing_buffer_size=32
    model.tensor_model_parallel_size="$TP"
    model.sequence_parallel="$SP"
    dist.distributed_timeout_minutes="$DIST_TIMEOUT"
)
if [ "$MODE" = resume ]; then
    # Production-like: async save (as the 64-node launchers), validation every 10 steps.
    COMMON+=(checkpoint.save_interval=20 checkpoint.async_save=true
             validation.eval_interval=10 validation.eval_iters=2)
else
    COMMON+=(checkpoint.save_interval=0 checkpoint.async_save=false validation.eval_iters=0)
fi

run() {
    local tag=$1; shift
    mkdir -p "$OUT/$tag"
    echo "=== $(date +%T) start $tag: $* ==="
    local rc=0
    # checkpoint.load points at an empty dir, so the run starts from the recipe's
    # pretrained_checkpoint (its PA iter_0003720), as the first WOMBAT link did. RUN_CKPT lets
    # several runs share one checkpoint dir (MODE=resume).
    local ckpt="${RUN_CKPT:-$OUT/$tag/ckpt}"
    srun --gpu-bind=none "$OUT/task.sh" "$tag" "${COMMON[@]}" \
        logger.tensorboard_dir="$OUT/$tag/tb" \
        logger.wandb_exp_name="perf-probe-$tag" \
        logger.wandb_save_dir="$OUT/$tag/wandb" \
        checkpoint.save="$ckpt" \
        checkpoint.load="$ckpt" \
        "$@" > "$OUT/$tag/train.log" 2>&1 || rc=$?
    echo "=== $(date +%T) end $tag rc=$rc ==="
    return $rc
}

# Recompute is explicit in every run: the 9B recipe default changed to none on 2026-11-19, so
# the WOMBAT baseline (A) must ask for its attention + MLP recompute itself.
NORECOMPUTE=(model.recompute_granularity=null model.recompute_modules=null)
WOMBAT_RECOMPUTE=(model.recompute_granularity=selective "model.recompute_modules=[core_attn,mlp]")
# DP overlap is explicit in every run too: the SFT recipes overlap in 256M-parameter buckets since
# 2026-11-20, so the A/B runs switch it off and O asks for MCore's default buckets (bucket_size=null).
NO_OVERLAP=(ddp.overlap_grad_reduce=false ddp.overlap_param_gather=false ddp.bucket_size=null)
OVERLAP=(ddp.overlap_grad_reduce=true ddp.overlap_param_gather=true)
PROFILE=(profiling.use_pytorch_profiler=true profiling.profile_step_start=22
         profiling.profile_step_end=24 "profiling.profile_ranks=[0,32]")

case "$MODE" in
    recompute_ab)
        if ! run B_norecompute "${NO_OVERLAP[@]}" "${NORECOMPUTE[@]}" "${PROFILE[@]}"; then
            # Fallback if no recompute does not fit: MLP recompute only (core_attn adds little memory saving).
            run C_mlp_recompute "${NO_OVERLAP[@]}" model.recompute_granularity=selective \
                "model.recompute_modules=[mlp]" "${PROFILE[@]}" || true
        fi
        run A_baseline "${NO_OVERLAP[@]}" "${WOMBAT_RECOMPUTE[@]}" "${PROFILE[@]}" || true
        ;;
    overlap)
        run O_overlap "${OVERLAP[@]}" ddp.bucket_size=null "${NORECOMPUTE[@]}" "${PROFILE[@]}" || true
        ;;
    buckets)
        for mi in $BUCKETS_MI; do
            run "O_bucket${mi}Mi" "${OVERLAP[@]}" ddp.bucket_size=$((mi * 1024 * 1024)) \
                "${NORECOMPUTE[@]}" "${PROFILE[@]}" || true
        done
        ;;
    overlap_ab)
        run B_nooverlap "${NO_OVERLAP[@]}" "${PROFILE[@]}" || true
        run O_default "${OVERLAP[@]}" ddp.bucket_size=null "${PROFILE[@]}" || true
        run O_recipe "${PROFILE[@]}" || true
        ;;
    resume)
        # Both links share one checkpoint dir: link 1 starts from the PA checkpoint, saves at step
        # 20 and exits; link 2 finds iter_0000020 there and resumes with its optimizer state.
        RUN_CKPT="$OUT/resume_ckpt"
        if run R1_save train.exit_interval=20; then
            run R2_resume || true
        fi
        ;;
    *)
        echo "unknown MODE=$MODE"; exit 1
        ;;
esac

echo "=== $(date) | job $SLURM_JOB_ID done ==="
