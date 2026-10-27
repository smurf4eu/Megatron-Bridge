#!/usr/bin/env bash
# ==============================================================================
# EuroVL-2B (EuroLLM-1.7B backbone) full SFT — full mixture.yaml, 64 nodes (256 GPUs).
#
# The `normal` QoS caps a job at 12 h, so one epoch (~18,615 iterations) cannot
# run in a single job. This script CHAINS itself: each job trains for
# EXIT_MINS minutes, saves, exits cleanly, and resubmits the next link until
# latest_checkpointed_iteration.txt reaches TRAIN_ITERS. checkpoint.load ==
# checkpoint.save, so every link resumes from the previous one's checkpoint.
#
#   sbatch scripts/slurm_eurollm_sft_full_64n.sh                  # 1 epoch (TRAIN_ITERS=24546)
#   sbatch --nodes=32 scripts/slurm_eurollm_sft_full_64n.sh       # fewer nodes
#   CHAIN=0 sbatch scripts/slurm_eurollm_sft_full_64n.sh          # single link only
#
# SAVE_DIR is stamped with the recipe on the first link (run.recipe); a launch refuses a SAVE_DIR
# stamped by another recipe, or one holding a checkpoint without a stamp (an older run), so a new
# run can never silently resume someone else's checkpoint. The Qwen3 twin is
# scripts/slurm_qwen3_sft_full_64n.sh; the two differ only in recipe, names and paths.
#
# Smoke (1 node, two 10-iteration links, the second resuming the first):
#   TRAIN_ITERS=20 SAVE_INTERVAL=10 EVAL_INTERVAL=10 EVAL_ITERS=2 GBS=16 SAVE_DIR=<scratch dir> \
#   EXTRA_ARGS="train.exit_interval=10" CHAIN_SBATCH_ARGS="--time=00:45:00" \
#   sbatch --nodes=1 --time=00:45:00 scripts/slurm_eurollm_sft_full_64n.sh
# ==============================================================================

#SBATCH --job-name=eurollm-sft-full
#SBATCH --account=e-ext-2025e01-100
#SBATCH --partition=booster
#SBATCH --nodes=64
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --time=12:00:00
#SBATCH --output=logs/eurollm_sft_full/slurm_%j.out
#SBATCH --error=logs/eurollm_sft_full/slurm_%j.err

set -euo pipefail
mkdir -p logs/eurollm_sft_full

RECIPE="${RECIPE:-euro_vl_2b_sft_config}"
# One epoch of the Quokka mixture: the 2026-10-26 token census gives 197.5B weighted train tokens
# = 23,546 iterations at 1024 x 8192 and full packing. The real FFD at packing_buffer_size=256 fills
# ~98.7% on this mixture's length profile (sanity_check/perf/sim_pack_fill.py over the census means),
# so one epoch is ~23,900 iterations; 24,546 adds ~3% for overflow samples that are skipped.
# Recompute from the census whenever mixture.yaml changes (the previous mixture's was 18,615).
TRAIN_ITERS="${TRAIN_ITERS:-24546}"
GBS="${GBS:-1024}"
# ~3.5 h apart at the measured ~12.6 s/iter -> 25 checkpoints, ~0.7 TB per run (29 GB each). Every
# link also saves when it exits (exit_duration_in_mins), so a crash costs at most one interval.
# Was 500 while the first links were unproven: run 2175069 lost 4 h of 64-node compute because no
# checkpoint had been written yet when it died (of the validation-loader OOM, see VAL_WORKERS below).
SAVE_INTERVAL="${SAVE_INTERVAL:-1000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-1000}"
# 8 x GBS = 8192 validation samples. The standard error of a loss mean over 8k samples is far
# below any difference we act on, and lowering this from 32 more than repays the eval slowdown
# from VAL_WORKERS=0 below (~113 s -> ~230 s at 32 iters, ~58 s at 8).
EVAL_ITERS="${EVAL_ITERS:-8}"
# Training dataloader workers PER RANK (4 ranks/node, so 4x this many processes per node).
# Host RAM per node = num_workers x packing_buffer_size x bytes_per_encoded_sample, plus a
# fixed per-process cost (interpreter, torch/CUDA imports, allocator arenas). 8 workers was
# the dominant term in three deaths: 64-node 2242091 (SIGBUS), 2255677 (SIGBUS at iteration
# 4170, 146.4 GiB/rank MaxRSS) and 2258072 (workers died of host OOM at iteration 5910, one
# rank could not produce a batch and the other 255 hit the NCCL collective timeout).
#
# 8-node probe, ~540 iterations each, worst-node MemAvailable and mean step time:
#   8 workers x 256 buf (job 2258077)   49.6 GiB   3572 ms   <- what kept dying
#   8 workers x 128 buf (job 2258079)   78.4 GiB   3720 ms   costs ~0.9 pp packing fill
#   4 workers x 256 buf (job 2258078)  166.9 GiB   3908 ms   costs nothing in packing
#
# 4 workers is chosen over a smaller buffer because packing_buffer_size is what feeds the
# FFD in select_samples_to_pack: halving it measurably worsens fill (sanity_check/perf/
# sim_pack_fill.py). Worker count does not -- each worker runs its own buffer and its own
# FFD, so 4x256 packs exactly as well as 8x256. The +9.4% step time is the price.
NUM_WORKERS="${NUM_WORKERS:-4}"
# Validation workers. Energon hardcodes persistent_workers=True whenever num_workers > 0
# (savable_loader.py:685, :1157), so ANY positive value forks a second loader set at the first
# eval that then lives for the rest of the run, holding its packing buffers.
#   8 workers (job 2241689) -> 5 of 8 nodes reached 0.0 GiB MemAvailable, SIGKILL, 150.4 GiB/rank
#   2 workers (job 2241688) -> clean over 120 iterations, but that run was too short to show the
#                              steady state; at 64 nodes job 2242091 reached iteration 1750 with
#                              40 loader processes per node holding 524 GiB, 7.1 GiB free, and
#                              died of SIGBUS on /dev/shm
#   0 workers                -> energon's branch is skipped entirely: no validation worker
#                              processes at all, nothing to persist. Validation loads in the
#                              training process, ~2x eval wall time, repaid by EVAL_ITERS above.
VAL_WORKERS="${VAL_WORKERS:-0}"
PACK_BUF="${PACK_BUF:-256}"
# With VAL_WORKERS=0 the validation packing buffer lives in the TRAINING process, charged
# against the same RSS that holds the model, so it is kept far below PACK_BUF. Validation only
# needs enough buffered samples to pack EVAL_ITERS batches.
VAL_PACK_BUF="${VAL_PACK_BUF:-32}"
# Stop and save this many minutes in, leaving head-room under the 12 h wall for
# the final async checkpoint to flush before Slurm kills the step.
EXIT_MINS="${EXIT_MINS:-660}"            # 11 h of a 12 h job
SAVE_DIR="${SAVE_DIR:-/e/scratch/e-ext-2025e01-100/viveiros1/euro_vl_runs/eurollm_sft_full_quokka}"
RUN_NAME="${RUN_NAME:-eurollm-sft-full-quokka}"
# Extra Hydra-style overrides appended to the training command (smoke tests, one-off settings).
EXTRA_ARGS="${EXTRA_ARGS:-}"
# Extra sbatch flags for the chained link (e.g. --time for a short smoke).
CHAIN_SBATCH_ARGS="${CHAIN_SBATCH_ARGS:-}"

CHAIN="${CHAIN:-1}"
# Slurm runs a SPOOLED COPY of this file, so $0 is not a usable path for resubmission.
SELF="$HOME/Megatron-Bridge/scripts/slurm_eurollm_sft_full_64n.sh"

TRACKER="$SAVE_DIR/latest_checkpointed_iteration.txt"
START_ITER=$( [ -f "$TRACKER" ] && cat "$TRACKER" || echo 0 )

# 72 cores/task are now visible; cap OMP so torch does not spawn 72 threads
# per rank on top of the dataloader workers.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

# glibc's mmap threshold is ADAPTIVE: a large block (an image decode buffer) is first served
# by mmap, but once it is freed glibc raises the threshold -- up to 32 MB -- so later large
# blocks come from the heap via sbrk instead, and heap memory is never returned to the OS.
# That is a one-way ratchet, and it is why a dataloader worker reached 24.9 GiB RSS on
# 64-node 2259274 against a packing-buffer ceiling of only 256 x 77 MB = 19.7 GiB.
# Pinning both thresholds disables the adaptation, so big transients keep going through mmap
# and are genuinely freed.
#
# 8-node probe, 700 iterations, 4 workers x 256 buffer, worst-node MemAvailable / step time:
#   unset                            (job 2260566)   145.3 GiB   3826 ms
#   mmap+trim pinned                 (job 2260567)   247.8 GiB   3842 ms
#   mmap+trim pinned, ARENA_MAX=2    (job 2260568)   249.8 GiB   3825 ms
# +102 GiB of headroom for +0.4% step time (inside noise). MALLOC_ARENA_MAX is deliberately
# NOT set: it added 2 GiB over the thresholds alone and risks allocator contention.
# Apptainer passes the host environment through, so these reach the forked dataloader workers.
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-131072}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"

cd "$HOME/Megatron-Bridge"
mkdir -p "$SAVE_DIR"
STAMP="$SAVE_DIR/run.recipe"
if [ -f "$STAMP" ]; then
    [ "$(cat "$STAMP")" = "$RECIPE" ] || { echo "SAVE_DIR $SAVE_DIR belongs to recipe $(cat "$STAMP"), not $RECIPE"; exit 1; }
elif [ -f "$TRACKER" ]; then
    echo "SAVE_DIR $SAVE_DIR already holds a checkpoint from an unstamped run; pick a new SAVE_DIR"; exit 1
else
    echo "$RECIPE" > "$STAMP"
fi

echo "=== $(date) | job ${SLURM_JOB_ID} | nodes=${SLURM_JOB_NUM_NODES} | world=$((4 * SLURM_JOB_NUM_NODES)) ==="
echo "recipe=$RECIPE  train_iters=$TRAIN_ITERS  resuming_from=$START_ITER"
echo "gbs=$GBS save_interval=$SAVE_INTERVAL eval=$EVAL_ITERS/$EVAL_INTERVAL exit_after=${EXIT_MINS}min"
echo "workers: train=$NUM_WORKERS val=$VAL_WORKERS | pack_buf: train=$PACK_BUF val=$VAL_PACK_BUF"
echo "save_dir=$SAVE_DIR run_name=$RUN_NAME commit=$(git rev-parse --short HEAD 2>/dev/null) extra=$EXTRA_ARGS"
df -h /e/scratch/e-ext-2025e01-100 | tail -1

# GH200: each GPU's HBM is also a CPU-less NUMA node, and host pages (data-loader buffers, page
# cache) spill into it under host-memory pressure, invisible until a CUDA OOM (CornerAttentionPool
# arm, job 2440795). Bind host memory to the Grace nodes so an overflow fails as a host OOM.
CPU_NODES=$(numactl -H | awk '/^node [0-9]+ cpus: [0-9]/ {print $2}' | paste -sd,)
echo "host memory bound to NUMA nodes: $CPU_NODES"

# Pending links of THIS run (same job name), other than this job. `|| true`: grep -v exits 1 when
# nothing is left, which under `set -euo pipefail` would end the script (it once silently stopped
# every chain).
other_pending() {
    squeue -h -u "$USER" -n "$SLURM_JOB_NAME" -t PENDING -o "%i" 2>/dev/null \
        | grep -v "^${SLURM_JOB_ID}$" | tr '\n' ' ' || true
}

# The successor is queued when a link STARTS (dependency afterany on this job), so a link that dies
# hard (node failure, batch script killed) still hands over; the end-of-link block then finds it
# queued and does not resubmit. Guards against a broken run looping:
#   * run already finished (a pre-queued successor of the final link): exit before training;
#   * previous link made no progress (started at the same iteration as this one): run this link
#     as the one retry, but queue no successor.
CHAIN_LOG="$SAVE_DIR/chain_starts.log"
if [ "$START_ITER" -ge "$TRAIN_ITERS" ]; then
    echo "run already finished ($START_ITER / $TRAIN_ITERS): exiting without training."
    exit 0
fi
PREV_START=$( [ -f "$CHAIN_LOG" ] && tail -1 "$CHAIN_LOG" | awk '{print $2}' || true )
echo "${SLURM_JOB_ID} ${START_ITER} $(date +%FT%T)" >> "$CHAIN_LOG"
if [ "$CHAIN" = "1" ]; then
    if [ -n "$PREV_START" ] && [ "$PREV_START" = "$START_ITER" ]; then
        echo "previous link made no progress (also started at $START_ITER): this link is the retry, no successor queued."
    elif [ -n "$(other_pending | tr -d ' ')" ]; then
        echo "successor already queued: $(other_pending)"
    else
        # shellcheck disable=SC2086
        NEXT=$(sbatch --parsable --nodes="${SLURM_JOB_NUM_NODES}" --job-name="$SLURM_JOB_NAME" \
            --dependency=afterany:"${SLURM_JOB_ID}" $CHAIN_SBATCH_ARGS "$SELF")
        echo "queued successor: job $NEXT (afterany:${SLURM_JOB_ID})"
    fi
fi

# `|| RC=$?` is load-bearing: `set -e` at the top of this script otherwise aborts the whole
# batch script the moment srun returns non-zero, so RC and the chain block below were
# unreachable on every failure path. Job 2242091 died at iteration ~1750 with a valid
# checkpoint at 1500 and did NOT resubmit because of this.
RC=0
srun --gpu-bind=none numactl --membind="$CPU_NODES" ./apptainer.sh \
    uv run --no-sync python scripts/training/run_recipe.py \
        --recipe "$RECIPE" --step_func vlm_step \
        logger.log_interval=10 \
        logger.wandb_exp_name="$RUN_NAME" \
        logger.wandb_save_dir="$SAVE_DIR/wandb" \
        train.micro_batch_size=1 \
        train.global_batch_size="$GBS" \
        train.train_iters="$TRAIN_ITERS" \
        train.exit_duration_in_mins="$EXIT_MINS" \
        train.exit_signal_handler=true \
        dataset.num_workers="$NUM_WORKERS" \
        dataset.num_val_workers="$VAL_WORKERS" \
        dataset.packing_buffer_size="$PACK_BUF" \
        dataset.val_packing_buffer_size="$VAL_PACK_BUF" \
        model.tensor_model_parallel_size=1 \
        checkpoint.save="$SAVE_DIR" \
        checkpoint.load="$SAVE_DIR" \
        checkpoint.save_interval="$SAVE_INTERVAL" \
        checkpoint.async_save=true \
        validation.eval_interval="$EVAL_INTERVAL" \
        validation.eval_iters="$EVAL_ITERS" $EXTRA_ARGS || RC=$?

END_ITER=$( [ -f "$TRACKER" ] && cat "$TRACKER" || echo 0 )
echo "=== $(date) | job ${SLURM_JOB_ID} finished rc=$RC | iteration $START_ITER -> $END_ITER ==="

# Chain the next link unless we are done, the run made no progress (a real
# failure -- do not spin), or chaining was disabled.
if [ "$CHAIN" = "1" ] && [ "$END_ITER" -lt "$TRAIN_ITERS" ]; then
    if [ "$END_ITER" -le "$START_ITER" ]; then
        echo "NO PROGRESS ($START_ITER -> $END_ITER): not resubmitting. Investigate before rerunning."
        exit 1
    fi
    # Do not resubmit if a successor is already queued (normally the one this link queued at
    # start). Two links starting at once would resume from the same checkpoint and write the same
    # SAVE_DIR concurrently, corrupting the tracker.
    PENDING=$(other_pending)
    if [ -n "${PENDING// /}" ]; then
        echo "successor already queued (job(s): $PENDING): not resubmitting."
        exit 0
    fi
    # Keep this run's job name: the successor guard above matches on it, so a chained link
    # submitted under the script's default name would collide with another run's links.
    # shellcheck disable=SC2086
    NEXT=$(sbatch --parsable --nodes="${SLURM_JOB_NUM_NODES}" --job-name="$SLURM_JOB_NAME" $CHAIN_SBATCH_ARGS "$SELF")
    echo "chained next link: job $NEXT  ($END_ITER / $TRAIN_ITERS done)"
else
    echo "chain complete or disabled ($END_ITER / $TRAIN_ITERS)."
    # A successor queued at start is pointless once the run is done: cancel it rather than let it
    # take 64 nodes only to hit the finished guard.
    if [ "$END_ITER" -ge "$TRAIN_ITERS" ] && [ -n "$(other_pending | tr -d ' ')" ]; then
        echo "cancelling queued successor(s): $(other_pending)"
        # shellcheck disable=SC2046
        scancel $(other_pending)
    fi
fi
