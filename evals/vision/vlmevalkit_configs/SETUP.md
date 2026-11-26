# envs/vlmevalkit setup

Reproduces `/e/scratch/e-ext-2025e01-100/eurovl/envs/vlmevalkit`, built 2026-09-28. Dedicated env, not `envs/bench`:
VLMEvalKit's `requirements.txt` pins `antlr4-python3-runtime==4.11.1`, which conflicts with the `antlr4 4.13.2`
installed in `envs/bench` for `evals/vision/tasks/mathvision_local`.

```bash
R=/e/scratch/e-ext-2025e01-100/eurovl
VLMEVALKIT=$R/third_party/VLMEvalKit

# 1. Plain venv (matches envs/bench/envs/text's own creation, not uv).
/e/software/default/stages/2026/software/Python/3.13.5-GCCcore-14.3.0/bin/python3.13 -m venv "$R/envs/vlmevalkit"
"$R/envs/vlmevalkit/bin/pip" install --upgrade pip -q

# 2. Reuse envs/bench's already-working GPU stack (torch 2.13.0+cu130, transformers 5.17.0, qwen_vl_utils)
#    instead of reinstalling it -- the exact cu130 wheel source envs/bench used isn't recorded, and
#    requirements.txt doesn't pin a torch version at all (would resolve to a CPU-only build by default).
echo "$R/envs/bench/lib/python3.13/site-packages" > \
    "$R/envs/vlmevalkit/lib/python3.13/site-packages/bench_gpu_stack.pth"

# 3. VLMEvalKit's own pure-Python deps, excluding what's reused from envs/bench (torch/torchvision/torchmetrics/
#    transformers/qwen_vl_utils) and video-only deps with no wheel for this platform (decord, cd-fvd -- not
#    needed for the image-only benchmarks this runner targets).
grep -viE "^torch$|^torchvision|^torchmetrics|^transformers$|^qwen_vl_utils$|^vllm|^decord|^cd-fvd|^moviepy|^av$" \
    "$VLMEVALKIT/requirements.txt" > /tmp/vlmevalkit_reqs.txt
"$R/envs/vlmevalkit/bin/pip" install -r /tmp/vlmevalkit_reqs.txt

# 4. rouge_score is imported by vlmeval/dataset/utils/mmlongbench_metrics.py but missing from requirements.txt
#    (upstream gap, not something we filtered out).
"$R/envs/vlmevalkit/bin/pip" install rouge_score

# 5. decord stub: `vlmeval/dataset/__init__.py` unconditionally imports decord (dsrbench.py, cambrian_s.py, ...)
#    at package-init time, even though we never touch a video dataset. No decord wheel exists for aarch64/
#    py3.13. Write a minimal stub raising NotImplementedError on actual use (VideoReader, cpu, bridge.set_bridge)
#    so `import vlmeval` succeeds:
mkdir -p "$R/envs/vlmevalkit/lib/python3.13/site-packages/decord"
cat > "$R/envs/vlmevalkit/lib/python3.13/site-packages/decord/__init__.py" <<'EOF'
class VideoReader:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("decord is stubbed out; video datasets are out of scope for this runner.")

def cpu(*args, **kwargs):
    raise NotImplementedError("decord is stubbed out; video datasets are out of scope for this runner.")

class _Bridge:
    @staticmethod
    def set_bridge(*args, **kwargs):
        raise NotImplementedError("decord is stubbed out; video datasets are out of scope for this runner.")

bridge = _Bridge()
EOF

# Verify:
cd "$VLMEVALKIT" && "$R/envs/vlmevalkit/bin/python" -c "import vlmeval"   # should succeed, no ModuleNotFoundError
```

## Dataset prep (login node, online, once)

**`mkdir -p "$R/vlmevalkit_cache"` FIRST.** `LMUDataRoot()` (`vlmeval/smp/file.py`) only honors `$LMUData` if the
directory already exists — otherwise it silently falls back to `~/LMUData`. Skipping the mkdir put 1.4GB in HOME
and left the cache unprepared for the GPU job (job 2108833).

**Images must be pre-extracted here, serially.** VLMEvalKit decodes each dataset's base64 images to
`$LMUData/images/<dataset>/` lazily, on first inference. MMBench-EN and MMBench-CN share one image dir
(`images/MMBench_V11/`), so running them on two GPUs at once makes both processes extract the same files
concurrently — one then reads a half-written PNG and dies with
`PIL.UnidentifiedImageError: cannot identify image file .../885.png`. Pre-extracting serially makes the compute
nodes read-only, which is also what the project's "prep once on the login node" convention already asks for.

```bash
mkdir -p "$R/vlmevalkit_cache"
cd "$VLMEVALKIT"
LMUData=$R/vlmevalkit_cache "$R/envs/vlmevalkit/bin/python" -c "
from vlmeval.dataset import build_dataset
for name in ['MMBench_DEV_EN_V11', 'MMBench_DEV_CN_V11', 'HallusionBench', 'WeMath']:
    ds = build_dataset(name)
    # dump_image() is what writes images/<dataset>/*.png; force it now, serially, for every row.
    for i in range(len(ds.data)):
        ds.dump_image(ds.data.iloc[i])
    print(name, '->', len(ds.data), 'docs, images extracted')
"
```
Confirmed 2026-09-28: MMBench-EN/CN 4876 docs each, HallusionBench 951, We-Math 1740.

## pandas pin

`envs/bench` has pandas 3.0.5, which removed `DataFrame._append`; VLMEvalKit's We-Math scoring still calls it
(`AttributeError: 'DataFrame' object has no attribute '_append'`, job 2108833). Installing pandas 2.x into this
env shadows bench's copy for this env only (the venv's own site-packages precedes the `.pth`-appended bench path;
verified bench still reports 3.0.5 afterwards):

```bash
"$R/envs/vlmevalkit/bin/pip" install 'pandas<3'
```
