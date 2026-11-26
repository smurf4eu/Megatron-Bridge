#!/usr/bin/env bash
# ==============================================================================
# Rule-based-only VLMEvalKit benchmarks: MMBench-EN/CN, HallusionBench, We-Math (default set), plus UniSVG
# and ChartMimic on request (ChartMimic is rule-only via CHARTMIMIC_RULE_ONLY -- see the block below).
# Mirrors run_lmms_eval.sh's shape (1 node, 4 GPUs, 4 independent single-GPU
# processes, one dataset per GPU) since VLMEvalKit has no --nproc GPU-split flag
# of its own; its built-in parallelism is torchrun+env-var sharding within one
# dataset, which isn't what we want here.
#
# Dedicated env (evals/vision/vlmevalkit_configs, envs/vlmevalkit): VLMEvalKit's
# requirements.txt pins antlr4-python3-runtime==4.11.1, which conflicts with the
# antlr4 4.13.2 installed in envs/bench for mathvision_local -- kept isolated.
# The GPU stack (torch/transformers/qwen_vl_utils) is reused from envs/bench via
# a .pth path extension rather than reinstalled, to avoid guessing the exact
# cu130 wheel source. decord (video) has no wheel for this platform and is stubbed directly in the env's
# site-packages (see evals/vision/vlmevalkit_configs/SETUP.md) since `import vlmeval` unconditionally imports
# it even though we never use video.
#
# --judge exact_matching is REQUIRED and must never be omitted: VLMEvalKit
# silently defaults to calling gpt-4o-mini as the judge for MCQ/Y-N datasets
# otherwise (get_default_judge_model). LogicVista has NO rule-based path at all
# (confirmed by reading its evaluate()) -- not included here, see BENCHMARKS.md.
#
# Compute nodes are offline: datasets must already be prepared (LMUData) via
# `vlmeval.dataset.build_dataset(name)` on the login node -- see evals/vision/README.md.
#
# Usage (from anywhere):
#   MODEL=Qwen3-VL-2B-Instruct sbatch evals/vision/slurm/run_vlmevalkit.sh
#   MODEL=... DATASETS=MMBench_DEV_EN_V11 sbatch evals/vision/slurm/run_vlmevalkit.sh   # single dataset
#   MODEL=... DATASETS=ChartMimic_v1_direct,ChartMimic_v1_customized sbatch evals/vision/slurm/run_vlmevalkit.sh
# Env: MODEL (required, must be a key in the --config JSON), TAG (default: MODEL), DATASETS, CONFIG, OUT, REUSE
#
# NOTE: VLMEvalKit has no --limit/--offset of any kind (run.py's argparse has no such flag), and its only
# built-in subsetting is RANK/WORLD_SIZE sharding, which needs a real torchrun process group (inference.py
# calls dist.barrier() whenever world_size > 1). Truncating a TSV in LMUData does not work either: every
# dataset is md5-pinned (DATASET_MD5), so a short copy fails the check and the loader tries to re-download,
# which an offline node cannot do. The smallest honest smoke is therefore ONE full dataset on ONE GPU.
# ==============================================================================

#SBATCH --job-name=eurovl-vlmevalkit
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
VLMEVALKIT=$R/third_party/VLMEvalKit
: "${MODEL:?set MODEL to a --config JSON key, e.g. Qwen3-VL-2B-Instruct}"
TAG=${TAG:-$MODEL}
CONFIG=${CONFIG:-$EVALS/vision/vlmevalkit_configs/qwen3vl_2b_instruct.json}

# EuroVLChat serves our own checkpoints through the out-of-tree vLLM plugin in evals/vision/vllm_euro_vl.
# Point the wrapper at it with EUROVL_VLLM_PLUGIN_PATH rather than putting $EVALS/vision on PYTHONPATH:
# that directory also contains a `sitecustomize/` dir, and having it on sys.path makes `sitecustomize`
# resolve to the DIRECTORY as a namespace package, so the real sitecustomize.py (the video-read retry
# patch run_lmms_eval.sh relies on) silently never executes. Verified: it resolves to _NamespacePath.
export EUROVL_VLLM_PLUGIN_PATH=${EUROVL_VLLM_PLUGIN_PATH:-$EVALS/vision}
NGPU=4

# Default: the 4 rule-based-only datasets this runner targets. Round-robin one per GPU.
DATASETS_STR=${DATASETS:-MMBench_DEV_EN_V11,MMBench_DEV_CN_V11,HallusionBench,WeMath}
DATA_GROUPS=("" "" "" "")
i=0
for d in ${DATASETS_STR//,/ }; do
  g=$((i % NGPU)); DATA_GROUPS[$g]="${DATA_GROUPS[$g]:+${DATA_GROUPS[$g]} }$d"; i=$((i + 1))
done

source $R/envs/vlmevalkit/bin/activate
# vLLM (reused from envs/bench) JIT-compiles kernels at engine start-up with `ninja`, which only envs/bench ships:
# without it the engine dies with FileNotFoundError: 'ninja' whenever the kernel cache misses (job 2575528).
# Appended, not prepended, so python/python3 still resolve to this env (ChartMimic relies on that, see below).
export PATH=$PATH:$R/envs/bench/bin

# UniSVG scores by rendering the model's SVG with cairosvg, which is only a binding: without libcairo on the
# node every sample raises OSError('no library called "cairo-2" was found'), the metrics dict comes back None
# and the whole dataset dies with 'NoneType' object has no attribute 'items' -- AFTER a full inference pass
# (job 2157356: infer_fail_rate 0/2850, judge_fail_rate 2850/2850). Same LD_LIBRARY_PATH pattern the
# lmms-eval runner uses for FFmpeg/X11.
SW=/e/software/default/stages/2026/software
# freetype is required too: libcairo.so.2 alone fails with `undefined symbol: FT_Get_Transform`. bzip2 is listed
# explicitly because freetype/fontconfig link libbz2.so.1.0, which the OS does not ship (it has only libbz2.so.1):
# do not rely on the submitting shell's module environment to carry it -- a job's LD_LIBRARY_PATH is whatever
# the submitter happened to have loaded.
for p in cairo/1.18.4-GCCcore-14.3.0 freetype/2.13.3-GCCcore-14.3.0 \
         fontconfig/2.17.0-GCCcore-14.3.0 X11/20250608-GCCcore-14.3.0 bzip2/1.0.8-GCCcore-14.3.0; do
  export LD_LIBRARY_PATH=$SW/$p/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
done

# ChartMimic only. Its scorer renders the model's generated matplotlib code to PDF and rasterises it with
# pdf2image, which shells out to poppler's pdftoppm; without it every item dies in evaluate()'s pdf2image
# self-test. Same LD_LIBRARY_PATH pattern as the cairo block above -- PATH alone is NOT enough, pdftoppm then
# fails with `libpoppler.so.155: cannot open shared object file`. libjpeg-turbo/LibTIFF/jbigkit/libdeflate are
# poppler's own transitive deps. OpenJPEG and NSPR are listed because the LOGIN node's /usr/lib64 has
# libopenjp2.so.7 / libnspr4.so / libplc4.so / libplds4.so but the COMPUTE nodes' does not: pdftoppm runs on the
# login node and dies on a compute node with `libopenjp2.so.7: cannot open shared object file` (job 2300409;
# confirmed with ldd on jpbo-090-29 in job 2305633). Always test this wiring on a compute node, not the login
# node. GCCcore/14.3.0/lib64 is listed explicitly too: poppler needs GLIBCXX_3.4.31/32, which the OS
# libstdc++.so.6 lacks, so without GCCcore's libstdc++ pdftoppm fails on `GLIBCXX_3.4.32 not found`. Never
# rely on the inherited LD_LIBRARY_PATH (the submitter's module environment) to carry any of these.
if [[ ",$DATASETS_STR," == *",ChartMimic"* ]]; then
  export PATH=$SW/poppler/25.12.0-GCCcore-14.3.0/bin:$PATH
  for p in poppler/25.12.0-GCCcore-14.3.0 libjpeg-turbo/3.1.1-GCCcore-14.3.0 LibTIFF/4.7.0-GCCcore-14.3.0 \
           jbigkit/2.1-GCCcore-14.3.0 libdeflate/1.24-GCCcore-14.3.0 OpenJPEG/2.5.3-GCCcore-14.3.0 \
           NSPR/4.37-GCCcore-14.3.0; do
    export LD_LIBRARY_PATH=$SW/$p/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  done
  export LD_LIBRARY_PATH=$SW/GCCcore/14.3.0/lib64:$LD_LIBRARY_PATH
  # Headless node, and the scorer execs arbitrary plotting code: without Agg, matplotlib picks an interactive
  # backend and the generated script dies before it writes its PDF.
  export MPLBACKEND=Agg

  # THE TRAP: ChartMimic runs the generated code with bare `subprocess.run(["python", ...])`
  # (chartmimic.py:290) and `["python3", ...]` (utils/chartmimic/eval_configs/global_config.py:50) -- NOT
  # sys.executable. So the interpreter is whatever PATH resolves to, not the one running VLMEvalKit. The
  # inherited PATH points python3 at an unrelated env with no matplotlib; the generated script then raises
  # ModuleNotFoundError, no PDF is written, and the item scores 0 with no error surfaced anywhere -- every
  # item, a clean 0.0 run that looks like a model result. Pin the env's bin ahead of everything (incl. the
  # poppler bin prepended just above) and verify it, so a regression fails here instead of silently at 0.
  export PATH=$R/envs/vlmevalkit/bin:$PATH
  if ! python3 -c "import matplotlib" 2>/dev/null || [ "$(command -v python3)" != "$R/envs/vlmevalkit/bin/python3" ]; then
    echo "FATAL: python3 on PATH is $(command -v python3), not $R/envs/vlmevalkit/bin/python3 with matplotlib."
    echo "       ChartMimic execs generated code via bare 'python'/'python3'; a wrong interpreter scores every item 0 silently."
    exit 1
  fi
  if ! python3 -c "import pdf2image, squarify, matplotlib_venn, colormath" 2>/dev/null; then
    echo "FATAL: ChartMimic scoring deps missing (pdf2image/squarify/matplotlib_venn/colormath) in $R/envs/vlmevalkit."
    exit 1
  fi
  if ! pdftoppm_err=$(pdftoppm -v 2>&1); then
    echo "FATAL: pdftoppm not runnable -- poppler PATH/LD_LIBRARY_PATH wiring above is broken:"
    echo "$pdftoppm_err" | head -5
    exit 1
  fi

  # CHARTMIMIC_RULE_ONLY=1 is our patch in vlmeval/dataset/chartmimic.py: it skips build_judge() and its
  # working() probe, which otherwise assert a live gpt-4o key (ChartMimic ignores --judge exact_matching --
  # its DEFAULT_JUDGE_MODEL is gpt-4o and evaluate() builds a judge unconditionally). Report ONLY the rule
  # metrics: exec_rate, text_score, layout_score, chart_type_score, color_score, average.
  # gpt_score and overall come back 0 and are MEANINGLESS -- do not put them in the sheet.
  export CHARTMIMIC_RULE_ONLY=1
  # CHARTMIMIC_UNFENCED_FALLBACK=1 is our second patch in chartmimic.py: the prompt never asks for a ```python
  # fence, but upstream only executes fenced code, so a model answering with bare code scored 0 without running
  # (EuroVL: 90-99% bare code, exec_rate 0.8% / 0.0% on 2026-10-14). Falls back to any fence, then to the whole
  # reply when it is recognisably matplotlib code. Applies to every model, references included.
  export CHARTMIMIC_UNFENCED_FALLBACK=1

  # UNSAFE: scoring EXECUTES untrusted model-generated Python on the compute node, ~5x per item (the direct
  # generation plus the per-axis instrumented variants), under a 120s timeout each, and --api-nproc of them
  # concurrently. Explicitly approved by the user for this benchmark, in the same spirit as UNSAFE_CODE=1 in
  # evals/text/slurm/run_lm_eval.sh: it is gated on the ChartMimic dataset name so it can never switch on for
  # any other dataset this runner handles.
  echo "ChartMimic: rule-only scoring; EXECUTES model-generated Python on this node (approved)."
fi

export LMUData=$R/vlmevalkit_cache
# VLMEvalKit's LMUDataRoot() only honors $LMUData if the directory already EXISTS; otherwise it silently falls
# back to ~/LMUData. Fail loudly instead -- a silent fallback put 1.4GB in HOME and, worse, meant the 4 GPU
# processes extracted images into an unprepared cache concurrently (see the pre-extraction note below).
if [ ! -d "$LMUData" ]; then
  echo "FATAL: LMUData dir $LMUData does not exist. Run the login-node dataset prep first (evals/vision/vlmevalkit_configs/SETUP.md)."
  exit 1
fi
# Images must be pre-extracted on the login node. MMBench-EN and MMBench-CN share one image dir
# (images/MMBench_V11/), so two GPU processes extracting it at once race and one reads a half-written PNG
# ("PIL.UnidentifiedImageError: cannot identify image file .../885.png", job 2108833). Pre-extracted = read-only here.
if [ ! -d "$LMUData/images" ]; then
  echo "FATAL: $LMUData/images missing -- images not pre-extracted. See evals/vision/vlmevalkit_configs/SETUP.md."
  exit 1
fi
# ChartMimic's prepare_tsv() wget's dataset-old.tar.gz from hf-mirror.com whenever images/ChartMimic/v1/{ori_500,
# customized_500} is missing, and that wget sits outside its try/except -- on an offline node the dataset dies
# with CalledProcessError before load() is ever reached. Say so here instead.
if [[ ",$DATASETS_STR," == *",ChartMimic_v1"* ]] \
   && { [ ! -d "$LMUData/images/ChartMimic/v1/ori_500" ] || [ ! -d "$LMUData/images/ChartMimic/v1/customized_500" ]; }; then
  echo "FATAL: ChartMimic v1 assets missing under $LMUData/images/ChartMimic/v1/. Stage them on the login node."
  exit 1
fi
export HF_HOME=$R/hf_cache
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Never let a missing/unset OPENAI_API_KEY silently succeed into a judge call: with --judge exact_matching the
# rule-based path never touches this, so if something regresses and does reach for a judge, it fails loudly here
# instead of billing an API key that happened to be in the environment.
unset OPENAI_API_KEY

RUN=${TAG}_vlmevalkit_$(date +%Y%m%d_%H%M)
# MODE=eval scores already-cached predictions without re-running inference. Needed for UniSVG: its scorer
# parallelises with fork while LPIPS/CLIP sit on CUDA, which raises
# `Cannot re-initialize CUDA in forked subprocess` on 1728/2850 samples (job 2158839). Scoring-only needs no
# GPU, and with CUDA hidden uni_svg picks device="cpu" (utils/uni_svg.py:37), so the conflict disappears.
# Also clear any *_EVAL.pkl first: that scoring cache makes a rerun skip every sample and report 0.0.
#
# REUSE=1 picks the MOST RECENT prior run under OUT as the reuse source, not the most complete one. An
# aborted run left in place will be chosen over a good one: a 20-prediction stub shadowed a 2620-prediction
# cache and the job started regenerating (job 2157100). Move aborted eval_id dirs aside before resuming.
#
# REUSE=1 passes --reuse, which is what actually continues a previous run. Setting OUT alone is NOT enough:
# VLMEvalKit nests results under a per-run eval_id (`<work-dir>/<model>/T<timestamp>/`), so the same work-dir
# just gets a NEW timestamp directory and the run starts from zero. UniSVG lost a full 12h allocation to this
# (job 2156880 regenerating from scratch while a sibling dir held 2620 predictions). Use OUT *and* REUSE.
#
# OUT can point at a previous run's directory to RESUME it. VLMEvalKit caches each dataset's predictions in
# <work-dir>/<model>/<eval_id>/NN_<dataset>.pkl and skips work already in that file (`osp.exists(out_file)` in
# vlmeval/inference.py), so a run killed by the walltime can be continued instead of restarted. Needed for slow
# single-dataset runs: UniSVG generates ~4 docs/min (2850 docs ~ 11.6h), well past any one allocation.
# EVAL_OUT_ROOT (default: $R): results root for project members who cannot write to $R (LMUData is only read).
OUT=${OUT:-${EVAL_OUT_ROOT:-$R}/results/$RUN}
mkdir -p "$OUT"

echo "=== $(date) | job ${SLURM_JOB_ID:-local} | node ${SLURMD_NODENAME:-$(hostname)} ==="
echo "model=$MODEL config=$CONFIG out=$OUT"

cd "$VLMEVALKIT"
pids=()
for g in $(seq 0 $((NGPU - 1))); do
  data=${DATA_GROUPS[$g]}
  [ -z "$data" ] && continue
  echo "--- GPU $g: $data"
  # --config supplies the full dataset list to run (it can't be narrowed by --data alongside it: run.py asserts
  # --data/--model are unset when --config is passed), so each GPU gets its own config with just its dataset(s),
  # sharing the shared config's model definition.
  gpu_config="$OUT/gpu${g}_config.json"
  python -c "
import json, sys
cfg = json.load(open('$CONFIG'))
data = {k: v for k, v in cfg['data'].items() if k in '$data'.split()}
json.dump({'model': cfg['model'], 'data': data}, open('$gpu_config', 'w'))
"
  # MODE=eval scores cached predictions and needs no GPU; hiding CUDA makes uni_svg pick device="cpu",
  # which avoids its fork-vs-CUDA crash. Any other mode gets this GPU as usual.
  gpu_env=$g; [ "${MODE:-all}" = "eval" ] && gpu_env=""
  CUDA_VISIBLE_DEVICES=$gpu_env python run.py \
      --config "$gpu_config" \
      --work-dir "$OUT/gpu$g" \
      --judge exact_matching \
      --mode ${MODE:-all} ${REUSE:+--reuse} \
      > "$OUT/gpu$g.log" 2>&1 &
  pids+=($!)
done

fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
for g in $(seq 0 $((NGPU - 1))); do
  [ -z "${DATA_GROUPS[$g]}" ] && continue
  if ! compgen -G "$OUT/gpu$g/$MODEL/status.json" > /dev/null; then
    echo "FAIL: GPU $g (${DATA_GROUPS[$g]}) produced no status.json"; fail=1
  fi
done
for g in $(seq 0 $((NGPU - 1))); do
  [ -f "$OUT/gpu$g.log" ] && { echo "--- GPU $g tail"; tail -40 "$OUT/gpu$g.log"; }
done
echo "=== $(date) | done (fail=$fail) -> $OUT ==="
exit $fail
