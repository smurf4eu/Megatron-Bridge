# EuroVL benchmark suite

> Generated from the shared Google Sheet by `evals/common/pull_benchmarks.py`. Edit the Sheet, not this file.

What each benchmark measures, whether it already runs end-to-end in our pipeline, and if not, why not yet.
**Verified** means a full run went through our pipeline (`evals/vision` lmms-eval + vLLM, `evals/text` lm-eval +
vLLM, or `evals/caption_judge`) and the Qwen3-VL-2B-Instruct replication was checked against its published score.

## Status tags

| Tag | Meaning | # |
|---|---|---|
| ✅ Verified | Full run through our pipeline; score checked against the published one | 28 |
| 🔄 In preparation | Rule-based scoring exists; dataset download / task wiring in progress | 1 |
| 🟡 Ready, not run | Rule-based lmms-eval task exists; just not scheduled yet | 9 |
| 🧩 Needs harness work | No usable rule-based task in lmms-eval; needs our VLMEvalKit runner or a custom task | 6 |
| ⚖ Needs LLM judge | Scoring needs an LLM judge; judge-scored benchmarks come after the rule-based ones | 11 |
| ⏭ Later stage | Needs capabilities or harnesses outside the current training stage | 19 |
| 🎬 Long-context stage | Long video / long document; not meaningful at 8K context, so not part of the SFT evals | 4 |
| 🟠 Multilingual | Benchmark name in orange: multilingual benchmark, kept in its capability category |  |
| ⏸ Paused | Deprioritized for now (not blocked/broken); the benchmark name is greyed out in its category | 1 |

## STEM & Puzzle

| Benchmark | Purpose | Harness / task | Status | Why not yet / next step | Qwen3-VL-2B published | Qwen3-VL-2B ours |
|---|---|---|---|---|---|---|
| MMMU (val) | College-level multi-discipline questions with images | evals/vision/tasks/mmmu_val_local (mmmu_val_local) | ✅ Verified | Verified: 44.0 vs published 53.4. Custom max_new_tokens 16384 (upstream 128 truncated ~50% of responses mid-thought); the model itself doesn't reliably converge to an answer letter regardless of budget (same behavior as VisuLogic). | 53.4 | 44 |
| MMMU-Pro | Harder MMMU: 10 options, vision-only questions | evals/vision/tasks/mmmu_pro_local (mmmu_pro_standard_local / mmmu_pro_vision_local) | ✅ Verified | Verified: 28.5 (mean of standard 26.8 + vision 30.2) vs published 36.5. Custom max_new_tokens 16384 (upstream 256); same convergence limit as MMMU (val). Also found (not fixed, ~3% effect): upstream's shared MMMU letter-parser mis-parses some clearly-lettered responses via tiered substring matching. | 36.5 | 28.5 |
| MathVista-mini | Math reasoning over plots, diagrams and figures | evals/vision/tasks/mathvista_rule (mathvista_testmini_rule) | ✅ Verified | Verified: 62.7 vs published 61.3 -- close replication. Pinned task with rule-based answer extraction (upstream calls GPT). Also fixes upstream's float-precision bug, which marked all 40 float questions wrong. | 61.3 | 62.7 |
| MathVision | Competition math problems with visual context | evals/vision/tasks/mathvision_local (mathvision_testmini_local) | ✅ Verified | Verified: 10.9 vs published 31.6. Rule-based standard eval (exact string/symbolic match via latex2sympy2); likely stricter than GPT-extracted scoring, not yet root-caused further. | 31.6 | 10.9 |
| MathVisionWP | MathVision variant (Qwen3-VL report) | – | 🧩 Needs harness work | No task in lmms-eval or VLMEvalKit; source still to be identified | – |  |
| MathVerse-mini | Whether models really read math diagrams (varying text/vision info) | evals/vision/tasks/mathverse_local (mathverse_testmini_local, built but not run) | ⏸ Paused | Paused (user, 2026-09-28): only rule-based option is quick_match (raw model_response == answer on the unextracted response, too crude -- no boxed/lettered answer extraction). Upstream ships no regex-based extractor to fix (unlike MathVista/MathVision), only GPT extract-then-match. Would need a new custom extractor built from scratch, not validated yet -- paused rather than trusting an unvalidated score. | 52.1 |  |
| We-Math | Step-wise visual math, knowledge vs. generalization | VLMEvalKit WeMath | ✅ Verified | Score (Strict); Loose is 35.24. VLMEvalKit sets no `primary_metric` for We-Math, so `status.json` shows nothing even on a clean run (0/1740 infer failures) — the score comes from `*_WeMath_*_score.csv` | – | 15.62 |
| DynaMath | Robustness of visual math to varied question instances | VLMEvalKit DynaMath | ⚖ Needs LLM judge | VLMEvalKit scoring uses an LLM judge; lmms-eval only has a thinking-mode variant | – |  |
| Math-VR | Visual math reasoning | – | 🧩 Needs harness work | No task in lmms-eval or VLMEvalKit; source still to be identified | – |  |
| ZeroBench (sub) | Very hard visual reasoning, near-zero for current models | lmms-eval zerobench_subquestions_local | ✅ Verified | **14.4 vs published 13.2** — closest replication in the suite. Exact match, rule-based. Upstream ships **no task for the subquestions split** (the one this row tracks), only the main split, which scores 0.0 as designed; `_local` adds it and raises `max_new_tokens` 128 → 16384 | 13.2 | 14.4 |
| VlmsAreBlind | Simple geometric perception tasks VLMs fail at | lmms-eval vlmsareblind | ✅ Verified | Verified: 49.5 (no published score to compare). Rule-based. | – | 49.5 |
| LogicVista | Logical reasoning in visual contexts | VLMEvalKit LogicVista | 🧩 Needs harness work | No rule-based path exists in VLMEvalKit either (not just 'needs our runner'): DEFAULT_JUDGE_MODEL is force-injected regardless of --judge, and the whole scoring block is gated on `model is not None`, so --judge exact_matching yields no score at all. Needs an LLM judge or a custom extractor. | – |  |
| VisuLogic | Vision-centric logic puzzles, not solvable by text | evals/vision/tasks/visulogic_local (visulogic_local) | ✅ Verified | Verified: 5.9 (no published score; near chance, 25%). Model loops for thousands of tokens without committing to an answer letter even at max_new_tokens 16384 -- genuine model behavior, not a harness bug. | – | 5.9 |
| VisualPuzzles | Puzzles testing reasoning with minimal domain knowledge | evals/vision/tasks/visualpuzzles_local (visualpuzzles_direct_local) | ✅ Verified | Verified: 30.1 (no published score to compare). Fixed max_new_tokens 16384 (upstream 4096 truncated 33% of responses); score barely moved (30.7 -> 30.1) despite avg tokens used jumping ~4x -- same convergence limit as MMMU, not a truncation artifact. | – | 30.7 |

## General VQA

| Benchmark | Purpose | Harness / task | Status | Why not yet / next step | Qwen3-VL-2B published | Qwen3-VL-2B ours |
|---|---|---|---|---|---|---|
| MMBench-EN (dev v1.1) | Broad perception + reasoning MCQ across 20 ability dimensions | VLMEvalKit MMBench_DEV_EN_V11 | 🧩 Needs harness work | lmms-eval scores MMBench only through a GPT grader; VLMEvalKit's exact-match scoring needs our VLMEvalKit runner (not built yet) | 77.8 |  |
| MMBench-CN (dev v1.1) | Chinese version of MMBench | evals/vision/slurm/run_vlmevalkit.sh (VLMEvalKit, --judge exact_matching) | ✅ Verified | Verified: 75.5 (no published score to compare). Rule-based MCQ letter extraction via --judge exact_matching; judge_fail_rate 0.00% (0/4876), so no LLM judge involved. | – | 75.5 |
| RealWorldQA | Real-world spatial understanding from vehicle/robot photos | lmms-eval realworldqa | ✅ Verified |  | 63.9 | 65.4 |
| MMStar | Vision-indispensable MCQ, filtered to avoid text-only leakage | lmms-eval mmstar | ✅ Verified |  | 58.3 | 55.4 |
| SimpleVQA | Factual visual knowledge | – | ⚖ Needs LLM judge | Answers are graded for factual correctness by an LLM | 40.7 |  |
| 🟠 ALM-Bench (MCQ) | Culturally diverse VQA in 100 languages (TowerVision eval); per-language MCQ split covers most EU languages | custom task evals/vision/tasks/alm_bench_local (sonalsannigrahi/alm-bench-lang-split) | ✅ Verified | Verified: 70.7 = mean over 24/24 EU language splits (no published score to compare). MCQ only (decision 2026-09-15), rule-scored. **Options are deterministically shuffled per sample**: the dataset lists the correct answer first, so 96% of gold was letter A and an unshuffled run is unscorable. Re-running shuffled barely moved the scores (fr 92.3→90.4, en 84.4→87.5), confirming the model reads the options rather than exploiting position. Irish is a real outlier at 31.5 (next lowest bg 57.7) and survives shuffling. | – | 70.7 |
| 🟠 Multi30K | Image-grounded caption translation en→de/fr/cs (TowerVision eval) | custom task (romrawinjp/multi30k test) | ⏭ Later stage | Postponed (decision 2026-09-15). When resumed: COMET is the likely metric (needs unbabel-comet + ~2 GB model); BLEU/chrF available via sacrebleu | – |  |
| 🟠 CoMMuTE | Resolving ambiguous source sentences with the image in translation (TowerVision eval) | custom task (Unbabel CoMMuTE, local copy) | ⏭ Later stage | Postponed (decision 2026-09-15). Needs: dataset copy from a personal HF cache (removed from the Hub) and a log-prob scorer, since contrastive scoring is unsupported by the vLLM backend | – |  |
| 🟠 Crossmodal-3600 | Image captioning in 36 languages | – | ⚖ Needs LLM judge | Caption quality needs an LLM judge or reference metrics we have not chosen yet | – |  |

## Alignment

| Benchmark | Purpose | Harness / task | Status | Why not yet / next step | Qwen3-VL-2B published | Qwen3-VL-2B ours |
|---|---|---|---|---|---|---|
| HallusionBench | Visual hallucination and illusion robustness (yes/no) | evals/vision/slurm/run_vlmevalkit.sh (VLMEvalKit, --judge exact_matching) | ✅ Verified | Verified: 44.2 vs published 51.4. Rule-based Y/N string matching via --judge exact_matching; judge_fail_rate 0.00% (0/951), so no LLM judge involved. | 51.4 | 44.2 |
| MM-MT-Bench | Multi-turn multimodal chat quality | – | ⚖ Needs LLM judge | Not implemented in either harness (0 hits for `mm_mt`/`MM-MT` across lmms-eval and VLMEvalKit); also judge-scored by design (published 5.9 is a 1-10 judge scale) | 5.9 |  |
| MIA-Bench | Following complex, layered instructions about images | – | ⚖ Needs LLM judge | Judge-only in BOTH harnesses, confirmed: lmms-eval POSTs to an OpenAI API and returns `gpt_eval_score` (no fallback, no key ⇒ all zeros); VLMEvalKit pins `DEFAULT_JUDGE_MODEL='gpt-4o'`. The score IS the rubric grade — no extractable answer | 83.6 |  |

## Document Understanding

| Benchmark | Purpose | Harness / task | Status | Why not yet / next step | Qwen3-VL-2B published | Qwen3-VL-2B ours |
|---|---|---|---|---|---|---|
| DocVQA | Question answering on scanned documents (ANLS) | lmms-eval docvqa_val | ✅ Verified |  | 93.3 (test) | 92.7 (val) |
| InfoVQA | QA over infographics: layout, charts, text (ANLS) | lmms-eval infovqa_val | ✅ Verified |  | 72.4 (test) | 72.6 (val) |
| AI2D (w. M.) | Science diagram MCQ | lmms-eval ai2d | ✅ Verified |  | 76.9 | 73.6 |
| ChartQA | Chart reading and numeric reasoning (relaxed acc) | lmms-eval chartqa | ✅ Verified |  | – | 79.5 |
| OCRBench | OCR: text recognition, scene text, KIE, handwriting (/10) | lmms-eval ocrbench | ✅ Verified |  | 85.8 | 86.1 |
| OCRBench_v2 (en) | Harder OCR incl. localization and parsing, English split | lmms-eval ocrbench_v2_local | 🟡 Ready, not run | Upstream caps `max_new_tokens` at 128; ~2,600/10,000 docs are long-output (full-page OCR, doc/table/chart parsing, spotting). `_local` raises it to 8192 | 56.3 |  |
| OCRBench_v2 (zh) | Harder OCR incl. localization and parsing, Chinese split | lmms-eval ocrbench_v2_local | 🟡 Ready, not run | Same single task as the English split — one run fills both rows | 53 |  |
| CC-OCR | Multi-scene, multilingual OCR | lmms-eval cc_ocr | 🟡 Ready, not run | 4 subtasks (multi_scene_ocr, multi_lan_ocr, kie, doc_parsing), 7,058 docs. Rule-based (macro/micro F1, tree edit distance, TEDS); already 4096 tokens and greedy | 72.8 |  |
| 🟠 MTVQA | Multilingual text-in-image VQA | lmms-eval mtvqa | 🟡 Ready, not run | Next batch of image runs | – |  |
| OmniDocBench (en/zh) | Full-page document parsing (text, tables, formulas, reading order); edit distance | lmms-eval omnidocbench | 🟡 Ready, not run | Earlier "no lmms-eval task" note was stale: the task exists, is rule-based (Levenshtein + TEDS + Hungarian matching, zero judge refs) and already runs at 4096 tokens | – |  |
| CharXiv (DQ) | Descriptive questions about charts from scientific papers | – | ⚖ Needs LLM judge | Confirmed: lmms-eval uses gpt-4o for both extraction and grading; VLMEvalKit pins `DEFAULT_JUDGE_MODEL` unconditionally. No rule-based path | 62.3 |  |
| CharXiv (RQ) | Reasoning questions about charts from scientific papers | – | ⚖ Needs LLM judge | Same as DQ — no rule-based path in either harness | 26.8 |  |
| MMLongBench-Doc | QA over long, multi-page PDF documents | – | 🎬 Long-context stage | Long-context stage: many pages do not fit 8K context; also needs an LLM judge | 31.6 |  |

## 2D/3D Grounding

| Benchmark | Purpose | Harness / task | Status | Why not yet / next step | Qwen3-VL-2B published | Qwen3-VL-2B ours |
|---|---|---|---|---|---|---|
| RefCOCO (avg) | Referring-expression box grounding: mean ACC@0.5 over RefCOCO/+ val/testA/testB and RefCOCOg val/test | evals/vision/tasks/refcoco_rec1000 (group refcoco_rec1000) | ✅ Verified | Verified: 80.5 mean ACC@0.5 across all 8 splits (no published score to compare). Pinned task in EuroVL's box format (training-style prompt, 0-1000 <\|box_start\|> boxes). Held-out: eval splits are image-disjoint from RefCOCO train; our shards' train-only content not verified. | – | 80.5 |
| CountBench | Object counting | lmms-eval countbench | ✅ Verified |  | 88.4 | 84.5 |
| ODinW-13 | Open-vocabulary detection in the wild (mAP) | lmms-eval odinw13 | ✅ Verified | **mAP 38.1 vs published 43.4** (also IoU 66.5, ACC@0.5 76.0, Center_ACC 82.2), 4938/4938 docs. No coordinate-space problem here — unlike the GUI benchmarks, the box format lines up with the scorer | 43.4 | 38.1 |
| ARKitScenes | 3D object grounding in real indoor scans | – | ⏭ Later stage | 3D box output is not trained in PA or planned SFT; no lmms-eval task | 56.2 |  |
| Hypersim | 3D object grounding in photorealistic synthetic indoor scenes | – | ⏭ Later stage | 3D box output is not trained in PA or planned SFT; no lmms-eval task | 12 |  |
| SUNRGBD | 3D object detection from RGB-D indoor images | lmms-eval sunrgbd | ⚠ Scores ~0, unresolved | Ran clean (10292/10292, needed `shapely` installed for 3D IoU) but **mAP 0.003 vs published 33.8**. NOT malformed output: the model emits well-formed boxes in exactly the documented training format, `{"bbox_3d": [x,y,z,sx,sy,sz,roll,pitch,yaw], "label": "chair"}`, and the parser accepts them. So the gap is a 3D convention/matching mismatch (axis order, origin, rotation representation, or label vocabulary) between prediction and `doc["bboxes_3d"]` — the 3D analogue of the 0-1000 coordinate bug that cost ScreenSpot 0.76→33.1. Not pursued: 3D conventions are open-ended and multilingual was prioritised. Earlier "no lmms-eval task" note was stale | 33.8 | (0.003 unresolved) |

## Embodied / Spatial

| Benchmark | Purpose | Harness / task | Status | Why not yet / next step | Qwen3-VL-2B published | Qwen3-VL-2B ours |
|---|---|---|---|---|---|---|
| ERQA | Embodied reasoning questions for robotics | lmms-eval erqa | ✅ Verified | **37.5 vs published 28.3** — beats published by 9 pts. Rule-based priority-ranked letter regex, 400/400 docs, zero judge refs | 28.3 | 37.5 |
| VSI-Bench | Visual-spatial reasoning (distances, layouts) from indoor videos | lmms-eval vsibench | ✅ Verified | **47.0 vs published 53.9**, 5130/5130 docs. Requires `EXTRA_MODEL_ARGS=max_new_tokens=16`: its `fuzzy_matching` keeps only the FIRST WORD of the response, so at the vLLM 4096-token floor any preamble scores 0 — and a yaml cannot lower the budget below that floor, only model args can | 53.9 | 47.0 |
| EmbSpatialBench | Spatial relations from an embodied (egocentric) viewpoint | lmms-eval embspatial | 🔄 Running | Rule-based, 3640 docs. Needs `EXTRA_MODEL_ARGS=max_new_tokens=16`: the letter regex is start-anchored and the vLLM floor would otherwise force 4096 tokens of preamble. Verified applied — responses now come back as `'D) basket'` (~9.5 tokens/doc) | 69.2 |  |
| RefSpatialBench | Pointing to locations described by spatial language | lmms-eval refspatial_*_local | ✅ Verified | **8.1 mean** (location 20.4 / placement 2.4 / unseen 1.5), 277 docs. Upstream **cannot score this task at all**: lmms-eval strips image-typed columns before `process_results`, and the ground truth `mask` IS an image column → `KeyError: 'mask'`. Fixed with `process_results_use_image: true`. Second fix: upstream's default protocol asks for [0,1] coords and scores with `normalization_constant=1`, while the model emits 0-1000 → every point lands off-image; `_local` selects upstream's own `0_999` protocol instead. ⚠ The metric averages hit-rate over EVERY predicted point and this model often emits dozens (one sample: 82 points, acc 0.18), so it is not directly comparable to a single-point model — published 30.3 may also be location-only rather than a 3-split mean | 30.3 | 8.1 |
| RoboSpatialHome | Spatial understanding for robot manipulation at home | lmms-eval robo_spatial | ⏭ Later stage | Rule-based, but does NOT load: cached config hash does not match the yaml's `data_files`, needs local-parquet wiring. Also scores a missing mask as **-1.0** and averages it in, so a cache miss silently drags the mean negative | 49.1 |  |

## Multi-Image

| Benchmark | Purpose | Harness / task | Status | Why not yet / next step | Qwen3-VL-2B published | Qwen3-VL-2B ours |
|---|---|---|---|---|---|---|
| BLINK | Core perception across multiple images (depth, correspondence, ...) | lmms-eval blink | ✅ Verified |  | 53.8 | 51.6 |
| MUIRBench | Multi-image understanding with interleaved images | evals/vision/tasks/muirbench_interleaved | ✅ Verified | Runs, but ~10 points below published; still investigating | 47.4 | 37 |

## Video Understanding

| Benchmark | Purpose | Harness / task | Status | Why not yet / next step | Qwen3-VL-2B published | Qwen3-VL-2B ours |
|---|---|---|---|---|---|---|
| MVBench | Short-clip temporal understanding, 20 tasks | lmms-eval mvbench | ✅ Verified |  | 61.7 | 57.3 |
| Video-MME (w/o sub) | General video QA, short to long | lmms-eval videomme | 🎬 Long-context stage | Long-context stage: medium/long splits need far more frames than 8K context allows (~30 frames); published score uses up to 2048 frames. ~389 GB download | 61.9 |  |
| 🟠 Video-MME v2 (w/ sub) |  |  |  |  |  |  |
| MLVU (M-Avg) | Long-video understanding | lmms-eval mlvu_dev | 🎬 Long-context stage | Long-context stage: long videos sampled to ~30 frames at 8K context mostly measure frame luck. ~346 GB download | 68.3 |  |
| LVBench | Extreme long-video (hour-scale) QA; long-context eval | lmms-eval lvbench | 🎬 Long-context stage | Long-context stage: hour-long videos at ~30 frames are near chance. Pipeline works (sharded: SHARD_TASK=lvbench SHARD_DOCS=1549 BATCH_SIZE=8) | 47.4 |  |
| 🟠 LVBench (w/ Mem.) |  |  |  |  |  |  |
| Charades-STA | Temporal grounding of events in video (mIoU) | lmms-eval temporal_grounding_charades | 🟡 Ready, not run | Task name is `temporal_grounding_charades`, not `charades_sta`. 16.35GB download; score will be dominated by the unfixed timestamp-format TODO | 54.5 |  |
| VideoMMMU | Learning knowledge from lecture videos and applying it | lmms-eval video_mmmu_{perception,comprehension,adaptation} | ⛔ Blocked: gated | Rule-based (0 judge refs — the earlier "needs LLM judge" note was wrong). Dataset download returns `GatedRepoError`; needs the HF terms accepted, same as ZeroBench | 41.9 |  |
| MMVU | Expert-level, multi-discipline video understanding | lmms-eval mmvu_mcq_local | 🔄 Running | Restricted to the multiple-choice half (625/1000). The open-ended half routes through an OpenAI verifier that fails **silently** without a key, falling back to a cruder comparison — a pessimistic number with nothing marking it. Reported as MMVU-MCQ, not comparable to a published full-MMVU figure | – |  |
| 🟠 VideoDR (w/ Search) |  |  |  |  |  |  |
| 🟠 EgoLife (w/ Mem.) |  |  |  |  |  |  |
| 🟠 TVBench |  |  |  |  |  |  |
| 🟠 ViMUL-Bench MCQ | Culturally diverse video QA in 14 languages (fr/de/es/sv/ru/...) | evals/vision/tasks/vimul_bench_mcq | ✅ Verified |  | – | 48.6 |
| 🟠 ViMUL-Bench open-ended | Free-form version of ViMUL-Bench video QA in 14 languages | – | ⚖ Needs LLM judge | Free-form answers graded by an LLM | – |  |
| 🟠 MINERVA-Cultural | Multicultural long-video reasoning: ~2,200 human-written QA pairs over 540 region-specific cultural videos in 18 locales, with multi-step reasoning in native languages | – | ⚖ Needs LLM judge | Free-form answers scored 0/1/2 by an LLM judge (Gemini-2.5-Flash) for semantic alignment; no rule-based path exists. Data is a JSON on Google Cloud Storage, not HuggingFace (google-deepmind/neptune). Covers 6/24 EU languages; es is es-MX and pt is pt-BR, counted by language not country. arXiv 2601.10649 | – |  |

## Multi-Modal Coding

| Benchmark | Purpose | Harness / task | Status | Why not yet / next step | Qwen3-VL-2B published | Qwen3-VL-2B ours |
|---|---|---|---|---|---|---|
| Design2Code | Turn a webpage screenshot into HTML/CSS | VLMEvalKit | ⏭ Later stage | Scoring IS rule-based (block matching + CIEDE2000 + CLIP, no judge), but needs a Playwright/Chromium install to render the HTML, `bs4`, and the dataset host's TLS cert is expired (download needs verification disabled) | – |  |
| ChartMimic | Turn a chart image into plotting code | VLMEvalKit | ⚖ Needs LLM judge | Computes real rule-based metrics (exec rate, text/layout/type/color F1) but they sit behind a hard `assert judge_model.working()` and `overall` averages in a gpt-4o score. Would need a source patch, plus poppler and 3 pip packages | – |  |
| UniSVG | Understanding and generating SVG graphics | VLMEvalKit UniSVG | ⛔ Blocked: scorer | **Inference is COMPLETE and cached (2850/2850, 0 failures)** — only scoring is blocked. Three stacked problems: (1) `cairosvg` needs system libcairo **+ freetype** (`no library called "cairo-2"`, then `undefined symbol: FT_Get_Transform`) — FIXED via LD_LIBRARY_PATH; (2) a stale `*_EVAL.pkl` scoring cache makes a rerun skip every sample and silently report 0.0 — must be deleted before re-scoring; (3) **unresolved**: the scorer forks while LPIPS/CLIP are on CUDA → `Cannot re-initialize CUDA in forked subprocess` on 1728/2850. `--mode eval` with CUDA hidden fixes the scorer but breaks vLLM, which is still constructed in eval mode. Resolving it needs a patch to vendored VLMEvalKit (force the scorer's device to CPU, or nproc=1) — deliberately not done. Note its metrics are CLIP/LPIPS/BERTScore similarity, i.e. learned not rule-based | – |  |

## Multi-Modal Agent

| Benchmark | Purpose | Harness / task | Status | Why not yet / next step | Qwen3-VL-2B published | Qwen3-VL-2B ours |
|---|---|---|---|---|---|---|
| ScreenSpot Pro | Locating UI elements in professional desktop software | lmms-eval screenspot_pro_local | ✅ Verified | Upstream scored **0.76**: it reads the model's native 0-1000 output as absolute pixels on 3840×2160 screens, collapsing every click into the top-left. `_local` accepts 0-1000 and drops the `[0,1]` instruction the model ignores → **33.1**. Remaining gap to 48.5 is NOT image downscaling: that was tested (job 2148637) and ruled out — `--model vllm` (`simple/vllm.py`) has no `max_pixels` arg at all, so the override was silently swallowed by `**kwargs` (identical runtime, ttft and token counts), and the processor's own cap is 16.7M px against a 4K image's 8.3M, so these are already processed at native resolution. `icon_acc` 15.1 vs `text_acc` 44.4 — small-target grounding looks like a genuine model limit | 48.5 | 33.1 |
| OSWorldG | GUI element grounding on OSWorld screens | lmms-eval osworld_g_local | ✅ Verified | Same coordinate-space fix: **0.85 → 41.4** (within 4.7 of published; these screens are 1080p so barely downscaled, unlike ScreenSpot-Pro's 4K). Record only `osworld_g_acc` — `refusal_acc` is a spurious 0.0 because the dataset has no refusal docs (470 bbox + 40 polygon), so it averages an empty set | 46.1 | 41.4 |
| AndroidWorld | Completing tasks in a live Android environment | – | ⏭ Later stage | Needs an interactive Android emulator and agent training | 36.4 |  |
| OSWorld | Completing tasks in a live desktop OS | – | ⏭ Later stage | Needs an interactive desktop environment and agent training | – |  |
| WindowsAA | Completing tasks in Windows (Windows Agent Arena) | – | ⏭ Later stage | Needs an interactive Windows environment and agent training | – |  |

## Text: Instruction Following

| Benchmark | Purpose | Harness / task | Status | Why not yet / next step | Qwen3-VL-2B published | Qwen3-VL-2B ours |
|---|---|---|---|---|---|---|
| IFEval | Verifiable format constraints (length, keywords, JSON, ...) | lm-eval ifeval | ✅ Verified |  | – | 69.7 |
| IFBench | Harder, out-of-distribution verifiable constraints | evals/text/tasks/ifbench | ✅ Verified |  | – | 18 |

## Text: Knowledge

| Benchmark | Purpose | Harness / task | Status | Why not yet / next step | Qwen3-VL-2B published | Qwen3-VL-2B ours |
|---|---|---|---|---|---|---|
| MMLU | 57-subject general knowledge MCQ | lm-eval mmlu | ✅ Verified | Setup still to decide: 0-shot default vs 5-shot vs generative | – | 52.8 |
| MMLU-Pro | Harder 10-option knowledge + reasoning MCQ | lm-eval mmlu_pro | ✅ Verified |  | – | 44.3 |
| BBH |  |  |  |  |  |  |
| GPQA (main) / (diamond) | Graduate-level science questions | lm-eval gpqa_main_zeroshot | ✅ Verified |  | – | 25.7 |

## Text: Mathematical Reasoning

| Benchmark | Purpose | Harness / task | Status | Why not yet / next step | Qwen3-VL-2B published | Qwen3-VL-2B ours |
|---|---|---|---|---|---|---|
| GSM8K, MATH-500, AIME24, AIME25, AIME26 | Grade-school to competition math | lm-eval | ✅ Verified | **GSM8K 67.6** (`flexible-extract`; `strict-match` reads 45.7). **MATH-500 26.4** via `minerva_math500`'s `math_verify` (sympy equivalence) — its `exact_match` reads 3.0 because string equality fails on equivalent forms; `hendrycks_math500` is unusable here (filter `none`, exact-matches the whole CoT → 0.0/500). **AIME24 13.3**, **AIME25 10.0** (30 docs each). AIME needed `max_model_len=40960`: it requests `max_gen_toks=32768` against the runner's 16384 default, so vLLM's prompt budget went negative and it died with "decoder prompt cannot be empty". AIME26 has no harness task |  | GSM8K 67.6 / MATH-500 26.4 / AIME24 13.3 / AIME25 10.0 |

## Text: Coding

| Benchmark | Purpose | Harness / task | Status | Why not yet / next step | Qwen3-VL-2B published | Qwen3-VL-2B ours |
|---|---|---|---|---|---|---|
| HumanEval, HumanEval+, MBPP, MBPP+ | Python code generation, pass@1 | lm-eval | 🔶 Partial | **HumanEval 63.4** via `humaneval_instruct` — plain `humaneval` scores **0.0/164** because under `--apply_chat_template` the model replies in prose + a markdown fence while the task wants a raw continuation. `humaneval_plus` has no instruct variant and stays 0.0 (not comparable). **MBPP/MBPP+ UNRESOLVED at 0.0** after three fixes: (1) extractor fixed — upstream's regex ate the first word of the code as a language tag, `mbpp_instruct_local` now returns the full function; (2) budget raised 256→1024, **verified applied** (max length 1200→5240 chars) but median stayed 240 chars and valid-Python went 5%→4%, so generations were never budget-limited; (3) `--fewshot_as_multiturn` — no change. Remaining symptom: with `until: []` and no stop sequence, the model emits short code that halts mid-statement (`if ...:`, `most_common =`). The same model writes good HumanEval code, so this points at MBPP's 3-shot prompt format, not capability. Both tasks also need `--confirm_run_unsafe_code` AND `HF_ALLOW_CODE_EVAL=1` |  | HumanEval 63.4 |

## Text: Multilingual

| Benchmark | Purpose | Harness / task | Status | Why not yet / next step | Qwen3-VL-2B published | Qwen3-VL-2B ours |
|---|---|---|---|---|---|---|
| MMLU-ProX, MMMLU, MGSM | Multilingual knowledge + grade-school math, EU-24 subsets only | lm-eval | 🔄 In progress | **MGSM-EU 46.4** (full: en 49.2/de 47.2/es 46.0/fr 43.2; use `flexible-extract` — `remove_whitespace` reads 0.0 on all four). **MMLU-ProX EU-8 ≈ 28.5** (100/subtask: en 43.8, es 32.4, pt 31.9, fr 30.4, de 29.6, it 27.8, cs 23.3, hu 9.3). **MMMLU EU-5 ≈ 30.2** (fr 36.7, es 31.2, de 30.7, it 28.6, pt 23.7). 18-86% of MMLU-ProX responses score `[invalid]`; this was NOT truncation — 4x the budget (2048→8192, identical docs via the same seed) moved the mean only 28.4→28.6 and made the failures longer (invalid median ~8k→~23-37k chars). The model expands to fill any budget without converging, same as MMMU. Hungarian 9.3 is genuine, identical at both budgets. EU coverage is capped by the benchmarks: MGSM ships 4 EU languages, MMLU-ProX 8, MMMLU 5 |  | MGSM 46.4 / ProX 28.5 / MMMLU 30.2 |

## PA caption quality

| Benchmark | Purpose | Harness / task | Status | Why not yet / next step | Qwen3-VL-2B published | Qwen3-VL-2B ours |
|---|---|---|---|---|---|---|
| Caption pairwise judge (image_eval_100) | Compare PA checkpoints' captions with an A/B/tie vision LLM judge | evals/caption_judge | ✅ Verified |  |  |  |

## Multilingual coverage

Scope: the 24 EU official languages only (English included). All other languages, including EuroLLM's ca, gl, no, uk, ru, tr, are excluded from our scores and averages.

| Benchmark | Category | Status | EU languages covered | en | bg | cs | da | de | el | es | et | fi | fr | ga | hr | hu | it | lt | lv | mt | nl | pl | pt | ro | sk | sl | sv | Other languages (excluded) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ALM-Bench (MCQ) | General VQA | ✅ Verified | 24/24 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ca, gl, no, uk, ru, tr, is, hi, ja, ko, zh-Hans, zh-Hant |
| Multi30K | General VQA | ⏭ Later stage | 4/24 | ✓ |  | ✓ |  | ✓ |  |  |  |  | ✓ |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| CoMMuTE | General VQA | ⏭ Later stage | 3/24 |  |  | ✓ |  | ✓ |  |  |  |  | ✓ |  |  |  |  |  |  |  |  |  |  |  |  |  |  | ru, ar, zh |
| Crossmodal-3600 | General VQA | ⚖ Needs LLM judge | 16/24 | ✓ |  | ✓ | ✓ | ✓ | ✓ | ✓ |  | ✓ | ✓ |  | ✓ | ✓ | ✓ |  |  |  | ✓ | ✓ | ✓ | ✓ |  |  | ✓ | no, ru, tr, uk, ar, bn, fa, fil, he, hi, id, ja, ko, mi, quz, sw, te, th, vi, zh |
| MTVQA | Multilingual text-centric VQA | lmms-eval mtvqa_local | ✅ Verified | **EU-3 35.9** (DE 31.4 / FR 40.4 / IT 36.8); all-9-language average 27.1. Upstream **cannot load this task at all**: `process_docs` duplicates each image across its QA pairs (2116 images → 6778 rows) and `Dataset.from_list` overflows Arrow's 2GB per-chunk limit (`ArrowInvalid: offset overflow`) — an explicit `features=` map fails identically, so it is not schema inference. `_local` uses `from_generator(writer_batch_size=50)` and adds an `mtvqa_score_eu` metric. Run at `max_new_tokens=64` (substring scorer; the 4096 floor would swamp it). EU scores ~9 pts above the global mean, which AR 10.0 / RU 12.4 / TH 12.1 depress |  | 35.9 |
| ViMUL-Bench MCQ | Video Understanding | ✅ Verified | 5/24 | ✓ |  |  |  | ✓ |  | ✓ |  |  | ✓ |  |  |  |  |  |  |  |  |  |  |  |  |  | ✓ | ru, ar, bn, zh, hi, ja, si, ta, ur |
| ViMUL-Bench open-ended | Video Understanding | ⚖ Needs LLM judge | 5/24 | ✓ |  |  |  | ✓ |  | ✓ |  |  | ✓ |  |  |  |  |  |  |  |  |  |  |  |  |  | ✓ | ru, ar, bn, zh, hi, ja, si, ta, ur |
| MINERVA-Cultural | Video Understanding | ⚖ Needs LLM judge | 6/24 | ✓ |  |  |  | ✓ |  | ✓ |  |  | ✓ |  |  |  | ✓ |  |  |  |  |  | ✓ |  |  |  |  | ar, bn, hi, id, ja, kn, ko, mr, ru, ta, te, zh |
| **EuroVL training samples (k)** | all modalities | language_counts.md |  | 17,596 | 585 | 1,153 | 420 | 3,093 | 385 | 2,206 | 426 | 518 | 2,812 | 673 | 406 | 622 | 1,896 | 400 | 361 | 142 | 1,875 | 1,471 | 1,420 | 723 | 403 | 405 | 714 |  |
| **Low training data (<150k)** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | ⚠ |  |  |  |  |  |  |  |  |

Training sample counts: /e/home/jusers/viveiros1/jupiter/smurf4eu-vision-curator/data_sync/language_counts.md (image, multi-image and text datasets; video not tracked).
