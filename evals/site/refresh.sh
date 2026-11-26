#!/usr/bin/env bash
# Refresh the EuroVL eval dashboard after runs.yaml changed or new results landed, up to the publish:
#   check -> build (cached) -> rotate traces -> bundle -> render check -> stage the changed files.
# The publish itself is an Artifact tool call: pass each batch of <stage>/batches.json in order, then
#   $PY evals/common/stage_publish.py --stage <stage> --mark-published
#
# Usage: evals/site/refresh.sh <stage dir> [needle ...]
#   <stage dir>  where the publish batches are staged (recreated); must be a path the publish tool accepts
#   needle       strings the rendered page must contain (e.g. a new checkpoint's iteration)
# Env: PY (python with the bench deps), R (scratch root), RENDER_NODE_MODULES (node_modules holding
#   evals/site/render_check/package.json's deps), NO_CACHE=1 (cold rebuild), SKIP_RENDER=1 (not before a publish).
set -euo pipefail

STAGE=${1:?usage: refresh.sh <stage dir> [needle ...]}
shift
REPO=$(cd "$(dirname "$0")/../.." && pwd)
R=${R:-/e/scratch/e-ext-2025e01-100}
PY=${PY:-$R/eurovl/envs/bench/bin/python}
DATA=$(readlink -f "$REPO/evals/site/data")
# The thumbnail stage opens the HF dataset caches; without these it logs "dataset unavailable", exits 0,
# and new benchmarks publish with no images (see the eval-dashboard skill).
export HF_HOME=${HF_HOME:-$R/eurovl/hf_cache}
export LMMS_EVAL_DATASETS_CACHE=${LMMS_EVAL_DATASETS_CACHE:-$R/eurovl/hf_cache/lmms_eval_datasets}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
CACHE_FLAG=()
[ "${NO_CACHE:-0}" = 1 ] && CACHE_FLAG=(--no-cache)

cd "$REPO"
t0=$SECONDS
step() { echo "== [$((SECONDS - t0))s] $*" >&2; }

step "check runs.yaml against disk"
"$PY" evals/common/build_site_data.py --check "${CACHE_FLAG[@]}" 2>&1 | grep -E "PROBLEM|check passed|problem" >&2

step "build index, traces, reasoning, thumbnails"
"$PY" evals/common/build_site_data.py "${CACHE_FLAG[@]}" 2> "$DATA/.build.log" || { tail -20 "$DATA/.build.log" >&2; exit 1; }
grep -E "took|traces:|thumbnails:|reasoning:" "$DATA/.build.log" >&2

step "rotate traces (traces -> traces_raw, keep earlier traces this build did not regenerate)"
cd "$DATA"
rm -rf traces_raw.prev
mv traces_raw traces_raw.prev
mv traces traces_raw
kept=0
for f in traces_raw.prev/*.json; do
  b=$(basename "$f")
  [ -e "traces_raw/$b" ] || { cp -p "$f" "traces_raw/$b"; kept=$((kept + 1)); }
done
echo "kept $kept earlier trace(s)" >&2
cd "$REPO"

step "bundle traces and thumbnails"
"$PY" evals/common/bundle_traces.py "${CACHE_FLAG[@]}" 2>&1 | grep -v "^INFO cache " >&2

if [ "${SKIP_RENDER:-0}" = 1 ]; then
  step "render check SKIPPED (SKIP_RENDER=1): do not publish this"
else
  step "render check"
  node evals/site/render_check/render.js evals/site/index.html "$DATA" "$@" | tail -"$((3 + $#))" >&2
fi

step "stage changed files"
"$PY" evals/common/stage_publish.py --stage "$STAGE"
step "done"
