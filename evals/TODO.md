# EuroVL eval & inference TODO

Status: `[x]` done, `[~]` in progress, `[ ]` open.

## Stage 1 — M-RoPE HF export (EuroLLM + Qwen3)
- [x] Shared `EuroVLTextForCausalLM` (Qwen3VLTextModel trunk, QK-norm registry by model_type) in `modeling_euro_vl_hf.py`
- [x] Unit tests `tests/unit_tests/models/euro_vl/test_modeling_euro_vl_hf.py` (9/9 pass)
- [x] Export `eurollm_pa/iter_0003720` -> `$SCRATCH/hf_models/eurollm_pa_iter3720_export`
- [x] Logit parity Megatron vs HF: EuroLLM cosine 0.99987, Qwen3 regression 0.99946, same top-1
- [x] HF-backend captions (image_eval_100): ~24 ms/token vs ~112 ms/token Megatron (~4.6x)
- [x] Vision-judge pairwise HF-iter3720 vs Megatron-iter3720 (job 1795222): Megatron 47 / HF 38 / tie 15 — within noise (p≈0.4)
- [x] Commit Stage 1 (pre-commit, sign-off) — d56f4c319 on feat/euro-vl-message-tree

## Stage 2 — vLLM integration (out-of-tree plugin, no vLLM fork)
Target: vLLM 0.20.2 at `$SCRATCH/vllm` (host venv `envs/eurovlm`).
- [ ] Export change: write `mrope_section` + `mrope_interleaved: true` into `text_config.rope_parameters`
      (vLLM's `get_rope` switches to `MRotaryEmbeddingInterleaved` on these; also makes the HF default explicit)
- [ ] Plugin package `vllm_euro_vl` registered via `ModelRegistry.register_model("EuroVLForConditionalGeneration", ...)`
  - [ ] Vision: reuse vLLM `models/moonvit.py` `MoonVitPretrainedModel` (same tower as Kimi-VL)
  - [ ] Projector: our 2-layer fc1-GELU-fc2 (not Kimi-VL's projector)
  - [ ] LLM: `init_vllm_registered_model` from `text_config` -> stock `LlamaForCausalLM` (EuroLLM) / `Qwen3ForCausalLM` (Qwen3)
  - [ ] `SupportsMRoPE.get_mrope_input_positions`: port `megatron.bridge.models.euro_vl.rope.get_rope_index`
        (vision_start token, 2D per-frame video); reference `qwen3_vl.py:get_mrope_input_positions`
  - [ ] Multimodal processor / placeholder expansion wrapping `EuroVLProcessor` (highest-risk piece)
  - [ ] Weight name mapping HF export -> vLLM modules
- [ ] Parity vs HF export: next-token logits on the same image+prompt (both backbones)
- [ ] Caption pairwise judge vLLM vs HF (image_eval_100)
- [ ] Throughput benchmark (batched, 4 GPUs)
- [ ] Video + multi-image smoke tests

## Restructure into Megatron-Bridge/evals (agreed 2026-09-14)
- [x] Layout: `caption_judge/`, `vision/{tasks,slurm}`, `text/{tasks,slurm}`, `common/`, shared xlsx + `third_party` symlink gitignored
- [x] `vision/slurm/run_lmms_eval.sh` (model-agnostic), `common/fill_results_sheet.py`, READMEs (top + vision + text)
- [x] Removed `../evaluations/eurovl_bench` after video smoke from `evals/` passed (job 1796726: MVBench, LVBench, ViMUL 14 langs; fps=2 fixed short clips)
- [~] Full video run Qwen3-VL-2B (MVBench, LVBench, ViMUL MCQ); fill script now handles MVBench 0-100 scale + ViMUL mean over languages
  - [x] MVBench 57.3 in sheet (job 1796859)
  - [x] LVBench was killed by the 4h limit at 87% (~9.6 s per 64-sample batch): rerun with `--time=06:00:00` on its own GPU (`GROUPS_SPEC`)
  - [x] ViMUL crashed: lmms-eval lists `.webm` as audio, so 16 clips went to vLLM as `audio_url` → `doc_to_visual` now returns `{"type": "video"}`; the 13 languages are split over 3 GPUs
  - [x] ViMUL MCQ 48.6 (mean of 14 languages; job 1799282). English 64.4, Sinhala 23.2, Tamil 39.4
  - [x] LVBench killed again at 87% (job 1799282, 3h47m, ~447 GB peak node RSS). Host RAM, not the time limit: 64 requests × up to 768 frames per batch.
  - [ ] LVBench PAUSED (user, 2026-09-15: long-context benchmark; job 1804242 cancelled). When resuming, use the sharded rerun: `SHARD_TASK=lvbench SHARD_DOCS=1549 BATCH_SIZE=8` (4 contiguous `--offset/--limit` slices, one per GPU); `fill_results_sheet.py` merges the slices sample-weighted and refuses partial coverage

## Shared results sheet (Google Sheets, agreed 2026-09-15)
- [x] Empty Google Sheet "EuroVL Benchmark Results" created in the owner's Drive (id `1zLug4cU1VVXKHGAkJnUEzLg4OxNyZNDzZxxiT62yp98`)
- [x] `common/sheet_backend.py` (xlsx + Google Sheet backends), `fill_results_sheet.py --gsheet`, `common/push_sheet.py` (one-time seed); gspread in `envs/bench`
- [x] Verified offline: xlsx path matches the shared xlsx for the vision and text runs; Google backend checked against a mocked worksheet; ruff clean
- [x] Service account `sheetmanagement@eurovl.iam.gserviceaccount.com`: key moved out of the repo to `~/.config/gspread/service_account.json` (600, owner-only ACL); Sheets API enabled; sheet shared with it as Editor (2026-09-15)
- [x] Seeded with `push_sheet.py` (Benchmarks / Results / Text / Setup); read back: scores match the xlsx, category averages are live formulas
- [x] `fill_results_sheet.py --gsheet` works end-to-end (Qwen3-VL-2B text run: values, 0.0 format and source-run notes). Fixed a gspread quirk: batch_update rewrites the range dicts in place.
- [ ] From now on, fill new runs with `--gsheet`; the local xlsx is only the seed and an offline fallback

## Language scope (user, 2026-09-15)
- [x] Multilingual evals use the 24 EU official languages only (English included). EuroLLM's ca, gl, no, uk, ru, tr and every non-EU language are excluded from scores and averages.
- [x] Sheet tab "Multilingual": per-benchmark ✓ coverage over the 24 languages, excluded languages, and training samples per language from smurf4eu-vision-curator/data_sync/language_counts.md (Maltese < 150k flagged).
- [x] `fill_results_sheet.py` SUBTASK_MEANS: ViMUL MCQ = EU-only mean (en/fr/de/es/sv); it fails loudly if an EU subtask is missing. Qwen3-VL-2B: 48.6 (14 langs) → 54.4 (5 EU langs), re-filled in the Sheet.
- [ ] Apply the same EU filter when implementing MTVQA (de/fr/it), Crossmodal-3600 (16), ALM-Bench (24), Multi30K (de/fr/cs)
- [x] Kaleidoscope removed from the benchmark suite (user, 2026-09-28): now used as a training datasource instead of an eval. Deleted its row from the Sheet's Benchmarks/Multilingual/Results tabs (targeted `deleteDimension`, not a tab rewrite), the local xlsx, `evals/eurovl_benchmarks.csv`, `evals/vision/README.md`; `BENCHMARKS.md` regenerated from the Sheet via `pull_benchmarks.py`.

## VisuLogic (user, 2026-09-15: option a)
- [x] Keep `visulogic_local` at max_new_tokens 16384 and report the score as is. Smoke (job 1811347): Qwen3-VL-2B loops for 35-75k chars without committing to a letter (16/20 no letter), 5% vs 25% chance. It's the model, not the harness.

## Multilingual placement (user, 2026-09-15)
- [x] No separate Multilingual category: multilingual benchmarks sit in their capability category, benchmark name in orange (legend "🟠 Multilingual"). ViMUL MCQ and open-ended → Video, MTVQA → Document, Kaleidoscope → STEM & Puzzle; ALM-Bench (MCQ), Multi30K, CoMMuTE, Crossmodal-3600 → General VQA. Results tab restructured in place (averages over P1 rows rebuilt, Overall rebuilt, merges and lines rebuilt, no #REF).
- [ ] INCIDENT: the Benchmarks tab was deleted and re-pushed although its guard reported 165 differing cells (guard ran inside a chained Bash call). Any edits made directly in that tab are lost from the live sheet. Restore via File → Version history (copy the old tab) and tell me which edits to re-apply. The Text tab still has a (TBD) "Multilingual" category for text-only benchmarks; not changed.

## MINERVA-Cultural (user, 2026-10-04) — added as a tracked row, NOT run
- Multicultural long-video reasoning, arXiv 2601.10649, `google-deepmind/neptune`. ~2,200 human-written QA
  pairs over 540 region-specific cultural videos, 18 locales, multi-step reasoning in native languages.
- **Judge-only**: free-form answers scored 0/1/2 by Gemini-2.5-Flash for semantic alignment. No rule-based
  path, so per the standing no-judge policy it is recorded with status `⚖ Needs LLM judge` and not wired to a
  runner — we already have rule-scored multilingual video coverage via ViMUL-Bench MCQ.
- EU coverage **6/24** (de, en, es, fr, it, pt). Counted by language, not country (user, 2026-10-04): the
  Spanish locale is es-MX and the Portuguese is pt-BR. Worth remembering when reading EuroVL scores, since
  the benchmark is explicitly about region-specific culture.
- Data is a JSON on Google Cloud Storage, not HuggingFace — would need a fetch step on the login node.

## BENCHMARKS.md and the Sheet's "Benchmarks" tab have diverged (found 2026-10-04)
- `common/pull_benchmarks.py` overwrites the markdown from the Sheet. Running it today **reverts ~15 rows**:
  We-Math (Verified 15.62 -> Needs harness work), ZeroBench sub (Verified 14.4 -> In preparation/gated),
  ODinW-13 (Verified 38.1 -> Ready not run), ERQA (37.5), VSI-Bench (47.0), RefSpatialBench (8.1),
  SUNRGBD (Scores ~0 -> Later stage), plus OCRBench_v2 / CC-OCR / OmniDocBench / CharXiv harness notes.
- Cause: scores were pushed to the Sheet's **Results** tab by `fill_results_sheet.py`, but statuses and
  "why not yet" notes were only ever edited in the markdown, never in the **Benchmarks** tab.
- [ ] Decide the direction: push the markdown's statuses/notes up to the Benchmarks tab (then the Sheet is
      the source of truth again and `pull_benchmarks.py` is safe), or stop using `pull_benchmarks.py`.
      Until then **do not run it** — it is destructive, despite its docstring saying it cannot erase edits.

## Multilingual from TowerVision (user, 2026-09-15): ALM-Bench, Multi30K, CoMMuTE
- ALM-Bench: `sonalsannigrahi/alm-bench-lang-split` (public, 0.5 GB, one split per language incl. most EU languages; the Czech split is MCQ only, 70 q). The full `MBZUAI/ALM-Bench` (2.1 GB) also has short/long/true-false questions; short/long need a judge. No lmms-eval/VLMEvalKit task → custom task.
- Multi30K: `romrawinjp/multi30k` test (1000 images, en→de/fr/cs, 344 MB). Scoring: sacrebleu BLEU/chrF (installed); COMET not installed (only `wmt23-cometkiwi-da-xl` QE is cached). No lmms-eval task → custom task.
- CoMMuTE: `Unbabel/commute_multimodal_mt` is gone from the Hub (404). A full copy survives in the owner's old HF cache (1.1 GB; ar/cs/de/fr/ru/zh, ~300 each; image, source, correct/incorrect translation). Contrastive scoring needs log-likelihoods, and lmms-eval's vLLM model does not implement `loglikelihood` → HF backend or a custom vLLM prompt-logprob scorer.
- [ ] CoMMuTE POSTPONED (user, 2026-09-15). When resumed: copy `viveiros1/.cache/huggingface/datasets/Unbabel___commute_multimodal_mt` to shared storage (needs owner OK), and implement vLLM prompt-logprob contrastive scoring (preferred over an MCQ reformulation).
- [x] ALM-Bench: multiple-choice only (user, 2026-09-15). Custom task over `sonalsannigrahi/alm-bench-lang-split`, 24 EU language splits, rule-scored, per-language + EU mean. **Done** — `evals/vision/tasks/alm_bench_local`, EU-24 mean 70.7 (Qwen3-VL-2B-Instruct). Two traps found: (a) the dataset lists the correct answer first, so gold was 96% letter A — options are now shuffled with a per-sample deterministic seed; (b) comma-split option lists reach 13 entries, so the letter alphabet must be `string.ascii_uppercase`, not `"ABCDEFGH"`.
- [ ] Multi30K POSTPONED (user, 2026-09-15); COMET likely when resumed.
- Note: no need to replicate TowerVision's eval setup; to compare, run TowerVision-2B through our pipeline.

## Grounding / spatial (user, 2026-09-15: part of the training data, evaluate now)
- [x] Cached on the login node (lmms-eval, rule-based): RefCOCO REC val/testA/testB (25080/5657/5095 docs), RefCOCO+ REC val/testA/testB (10758/5726/4889), RefCOCOg REC val/test (14432/9602), ODinW-13 (4938), SUNRGBD (10292), ERQA (400), VSI-Bench (5130), EmbSpatial (3640), RefSpatial (277), RoboSpatial all (350)
- [x] Training box format (energon `image/grounding/*`): `<|object_ref_start|>X<|object_ref_end|><|box_start|>(x1,y1),(x2,y2)<|box_end|>`, 0-1000; 3D (`hypersim_3d_ground`): JSON `bbox_3d` [x,y,z,sx,sy,sz,roll,pitch,yaw]
- [x] Pinned `evals/vision/tasks/refcoco_rec1000` (user OK 2026-09-15). Group `refcoco_rec1000` = RefCOCO/RefCOCO+ (`refcocoplus_*`) val/testA/testB + RefCOCOg val/test. Training-style prompt; parser for box tokens, JSON bbox_2d and brackets; 0-1000 unless all values ≤ 1. Upstream preprocessing and IoU/ACC aggregations. Offline tests pass (perfect box IoU ≈ 1 in all 3 formats, shifted 0.51, no box 0, ACC@0.5 aggregation); ruff clean.
- [ ] Held-out check not finished (user: move on). The eval splits are image-disjoint from RefCOCO train by construction. processed-data `refcoco_ground` parquet rows carry `image_id=refcoco_ground-<src>-<shard>_<idx>` + original raw tar paths only (no COCO id), so verifying train-only content would need the raw-data build inputs.
- [ ] ARKitScenes / Hypersim 3D: no public task; would need a 3D-IoU task on held-out scenes
- [x] RefCOCO full run on Qwen3-VL-2B (job 2094381, all 8 splits, ~81k docs): "RefCOCO (avg)" ACC@0.5 = 80.5, filled in Sheet + local xlsx
- [ ] Update Sheet statuses for the remaining grounding/spatial rows (ODinW-13, ARKitScenes, Hypersim, SUNRGBD, ERQA, VSI-Bench, EmbSpatialBench, RefSpatialBench, RoboSpatialHome still tagged "Later stage"; cached but not run)
- [x] Long-context benchmarks (user, 2026-09-15): LVBench, MLVU, Video-MME, MMLongBench-Doc tagged "🎬 Long-context stage" in Benchmarks, their rows removed from Results (Video Understanding average is now MVBench + Charades-STA). Not part of the SFT evals; revisit after long-context training. No Stage column for now.

## Text track (lm-eval)
- [x] Categories: Instruction Following (IFEval, IFBench), Knowledge (MMLU, MMLU-Pro, GPQA); Math/Coding/Multilingual = TBD placeholders
- [x] Text env `eurovl/envs/text` (vLLM 0.29.0, lm-eval 0.4.14.dev0 [vllm,ifeval]); datasets downloaded (GPQA gated OK)
- [x] Custom `text/tasks/ifbench` (IFBench checkers), `text/slurm/run_lm_eval.sh`
- [x] IFBench install + NLTK data + online/offline task prep on login node (IFEval 541, IFBench 300, MMLU 57 subtasks, MMLU-Pro 14, GPQA main 448)
- [x] `text/extract_language_model.py`: Qwen3-VL-2B → Qwen3ForCausalLM (text-only logits identical to the VLM, max|diff| 0.0), EuroVL-EuroLLM PA it3720 → LlamaForCausalLM; Kimi-VL-A3B → DeepseekV3ForCausalLM (rename-only, 5344 tensors, needs trust_remote_code for tokenizer)
- [x] "Text" tab in the shared sheet (categories, category averages, model columns incl. base LLMs)
- [x] Text smoke (job 1796732, LIMIT=20, Qwen3-VL-2B LM): all 5 tasks scored; fill script handles lm-eval `results_*.json` → "Text" tab
- [x] Base LLM text runs in sheet: Qwen3-1.7B IFEval 66.7 / IFBench 17.7 / MMLU 47.5 / MMLU-Pro 45.8 / GPQA 25.2; EuroLLM-1.7B-Instruct-2512 36.8 / 13.3 / 34.4 / 14.6 / 23.0
- [ ] Decide MMLU setup: lm-eval default is 0-shot loglikelihood letter scoring under the chat template (depresses chat models, e.g. Qwen3-1.7B 47.5); options: keep (consistent across models), `--num_fewshot 5`, or `mmlu_generative`
- [ ] Note: EuroLLM MMLU-Pro has 12.1% answer-extraction failures ("correct answer is option A", repetition loops); even counting all as correct it stays < 27, so mostly a real capability gap
- [x] Root-caused the EuroVL-EuroLLM PA-LM vs base EuroLLM text gap (IFEval 32.0 vs 36.8). The assembled `euro_vl_2b_2512_hf` tokenizer (re-saved by `eurollm_bridge.py`) drops the `▁` after special tokens (`user` instead of `▁user`, `ass`+`istant` instead of `▁assistant`). With base-tokenizer ids the logits are identical to base EuroLLM, so the frozen PA LM's text scores are the base scores.
- [x] Tokenizer fixed by user (2026-09-15): `eurollm_bridge.py` restores `legacy: true` after save (`preserve_legacy_tokenizer_flag`); `euro_vl_2b_2512_hf/tokenizer_config.json` patched. Confirmed in training container (transformers 5.3): chat-rendered ids identical to base EuroLLM-2512.
- [~] Full text runs: Qwen3-VL-2B LM, EuroVL-EuroLLM PA it3720 LM, Kimi-VL LM; Kimi-VL LM smoke passed (job 1796979; native Kimi chat template verified in prompts; low IFEval is genuine constraint-following misses) → full run submitted
- [~] Vision video smoke from `evals/vision` with fps=2 (MVBench 30-frame clips crashed with fixed nframes=32)
- [x] MUIRBench interleaved full run: Qwen3-VL-2B 37.0 (was 23.3 with upstream layout; published 47.4)

## Reorganize evals (plan: ~/.claude/plans/eurovl-eval-codebase.md)
- [x] Move PA caption-judge pipeline into `evals/caption_judge/` (imports, scripts, gitignore, manifests, 64 sanity_check callers) — imports/report/tests verified in container
- [x] Scaffold `../evaluations/eurovl_bench`: README (initial benchmark list + ViMUL), `third_party/` -> scratch (lmms-eval 2b8eb1a5, VLMEvalKit f71d473), results xlsx
- [x] Shared storage `/e/scratch/e-ext-2025e01-100/eurovl/`: Qwen3-VL-2B-Instruct, Kimi-VL-A3B-Instruct, 12 image/multilingual datasets (18G)
- [x] Bench env `eurovl/envs/bench` (vLLM 0.29.0, torch 2.13+cu130, transformers 5.17, lmms-eval editable)
- [x] Offline dataset prep (online once on login node, then offline recheck): 10 image P1 tasks + ViMUL MCQ (14 langs) + MVBench + LVBench
- [x] Smoke replication LIMIT=20 (job 1795772) — pipeline works; fixes: 4 single-GPU processes (no vLLM DP under torchrun), no max_new_tokens floor
- [x] Full image P1 replication (job 1795919, 20 min) → sheet filled. Ours vs published Qwen3-VL-2B: DocVQA 92.7/93.3, InfoVQA 72.6/72.4, OCRBench 86.1/85.8, RealWorldQA 65.4/63.9, MMStar 55.4/58.3, AI2D 73.6/76.9, CountBench 84.5/88.4, BLINK 51.6/53.8, MUIRBench 23.3/47.4 (interleaving bug), ChartQA 79.5
- [x] Kimi-VL-A3B-Instruct published column filled from model card
- [~] Video smoke rerun with FFmpeg libs on LD_LIBRARY_PATH
- [ ] MUIRBench interleaving (images-first + literal `<image>` markers) — override or VLMEvalKit
- [ ] Video replication run (MVBench, LVBench, ViMUL MCQ); Video-MME (~389 GB) + MLVU-dev (~346 GB) awaiting user go-ahead
- [ ] MMBench/HallusionBench via VLMEvalKit rule-based scoring
- [x] STEM & Puzzle added back to the suite (user, 2026-09-15). Status and reasons per row in `evals/BENCHMARKS.md`.
  - [x] Cached on the login node: MMMU val (900), MMMU-Pro standard/vision (1730 each), MathVision testmini (304), VlmsAreBlind (8016), VisualPuzzles_direct (1168), VisuLogic (1000), MathVista testmini, MathVerse testmini (3940). MathVista/MathVerse import an OpenAI client, so prep needs a dummy `OPENAI_API_KEY` (no calls are made).
  - [ ] ZeroBench: `jonathan-roberts1/zerobench` is gated (403); accept its terms on HF, then re-run prep
  - [x] MathVista: pinned `evals/vision/tasks/mathvista_rule` (`mathvista_testmini_rule`, metric `mathvista_rule_accuracy`, 0-100). Answers are extracted by rules, never GPT, and the float precision is cast to int: upstream round(x, 1.0) raises, so all 40 float questions score wrong. Offline tests on real docs pass (MC letter / verbose / choice text, int, float, no-LLM guard, aggregation).
  - [x] Smoke job 1807964 findings:
    - mmmu_val 0.40, VisualPuzzles 0.40, mmmu_pro_standard 0.10, vlmsareblind 0.10. The limited VlmsAreBlind samples are all Subway Connections; the MMMU official parser mis-parses "J. A ..." as A, but a leading-letter check flips only 2/20 → keep the official parser.
    - VisuLogic failed offline (the data_files config cache is not found) → `tasks/visulogic_local` (json loader on the local snapshot).
    - MathVision crashed with NameError is_number: latex2sympy2 is broken on Python 3.13 → `tasks/mathvision_local` (registers latex2sympy2_extended as latex2sympy2). Installed latex2sympy2_extended[antlr4_13_2] and antlr4 4.13.2 in envs/bench.
    - Both copies pass offline tests.
  - [~] Smoke re-run: mathvision_testmini_local, visulogic_local, mmmu_pro_vision
  - [x] STEM smoke LIMIT=20 on Qwen3-VL-2B (job 1807964): mmmu_val, mmmu_pro_standard, mmmu_pro_vision, mathvision_testmini, vlmsareblind, VisualPuzzles_direct, visulogic. Then add the metrics to `fill_results_sheet.py` and run in full (+ mathvista_testmini_rule)
  - [ ] We-Math, LogicVista (exact_matching) via VLMEvalKit; DynaMath and MathVerse need a judge; Math-VR and MathVisionWP have no harness yet
  - [x] First STEM run on Qwen3-VL-2B (job 2094381, full, no LIMIT), filled in Sheet + local xlsx: MMMU (val) 44.7 (pub 53.4), MMMU-Pro 29.0 (pub 36.5, mean of standard+vision), MathVista-mini 62.7 (pub 61.3), MathVision 10.9 (pub 31.6), VisuLogic 5.9, VisualPuzzles 30.7, VlmsAreBlind 49.5. `fill_results_sheet.py` gained `VISION_METRICS` entries for all 6 direct tasks plus a new generic `TASK_MEANS` dict (unweighted mean over named exact task names) for MMMU-Pro and RefCOCO. Caught and fixed a scale bug in a dry run before pushing (`mathvista_rule_accuracy` is already 0-100, not 0-1).
  - [x] **Root-caused the MMMU (val) and MMMU-Pro gaps vs published (user flagged, 2026-09-27): a real bug, not the model.** `mmmu_val`/`mmmu_pro_standard` run on unmodified upstream task configs (`max_new_tokens` 128/256 upstream), and effectively landed at ~4096 in job 2094381 (lmms-eval's `max(task_budget, model_default)` floor) -- still too short: 871/1730 (50%) of `mmmu_pro_standard` responses and roughly half of `mmmu_val`'s were long, verbose chains of thought that never reached a clean answer letter (one sample looped repeating the same reasoning paragraph until cut off). Same failure mode already fixed for VisuLogic/MathVision. Also found (small, ~3% effect, not fixed): upstream's shared `parse_mmmu_multi_choice_response` mis-parses some clearly-lettered responses via tiered substring matching (e.g. `"F. A warning"` -> `"A"`, because `"A "` inside `"A warning"` matches an earlier tier than `"F."`) -- shared with everyone using this canonical parser, not something to diverge from the standard protocol for. Fixed: new `evals/vision/tasks/mmmu_val_local` + extended `mmmu_pro_local` to also cover the `standard` config, both at `max_new_tokens: 16384`. Also ruled out a second hypothesis (upstream's default `until: ["\n\n"]` stop sequence truncating multi-paragraph reasoning): confirmed the `simple/vllm.py` backend we use (`--model vllm`) never forwards `until`/`stop` into `SamplingParams` at all, so it's inert for us.
  - [x] `evals/common/token_usage.py` (new): reports avg/p95/max generated tokens per benchmark per model from a run's `samples_*.jsonl`, records into the xlsx "Token Usage" tab. Confirms the fix took effect (`mathvision_testmini_local`/`visulogic_local`/`mmmu_pro_vision_local` now averaging 5000-13000 tokens under the 16384 cap) and surfaces a follow-up: `mathvision_testmini_local` and `mmmu_pro_vision_local` still hit the 16384 ceiling at p95 -- some fraction of docs are truncated even at that budget. Also: several RefCOCO splits show a `max` of 4096 despite a ~45-token average, meaning a handful of docs make the model loop/ramble on what should be a short bounding-box answer.
  - [x] Rerun `mmmu_val_local`, `mmmu_pro_standard_local`, `mmmu_pro_vision_local` full (job 2095970, 1h28m, exit 0) and refilled the Sheet + local xlsx: MMMU (val) 44.0 (was 44.7), MMMU-Pro 28.5 (was 29.0) -- barely moved. **Refined finding**: avg generated tokens jumped ~4x (mmmu_pro_standard 1499 -> 5871) confirming the model really was budget-constrained before, but the fraction of responses that never reach a decisive answer letter is *unchanged* (872/1730 long-response-no-letter now vs 871/1730 before). Qwen3-VL-2B-Instruct genuinely doesn't converge to a terse answer on ~50% of these docs regardless of budget -- same class of behavior already documented for VisuLogic ("loops without committing to a letter... it's the model, not the harness"), not a truncation artifact. The fix was still correct (eliminates any doubt that we were silently truncating), it just isn't what explains the remaining gap vs published.
  - [x] Tested the candidate follow-up: Qwen3-VL's own `qwen3_vl` prompt-format variant (terser: "Answer with the option letter only", `format: qwen3_vl`, from the technical report, shipped in upstream's yaml but never auto-selected by our generic `--model vllm` backend). Single-dataset smoke on `mmmu_val` (job 2102471, full 900 docs): 44.44 vs our default prompt's 44.0 -- no meaningful difference. Confirms the gap is a genuine convergence limit, not prompt-format. Not pursuing further.
  - [x] Response-audit fork (2026-09-28) over all completed STEM/RefCOCO runs, looking for bugs beyond the ones already found. Found: `VisualPuzzles_direct` had the identical untouched budget bug (33% of responses truncated at upstream's 4096 cap, job 2094381). Ruled out (ruled out, not a bug): suspected RefCOCO bbox-coordinate-space mismatch -- verified 0-1000 assumption is correct (99.2% `bbox_2d` responses, mean IoU 0.81). VlmsAreBlind and a repetition-loop scan across 5 corrected tasks came back clean. Fixed VisualPuzzles: new `evals/vision/tasks/visualpuzzles_local` (`max_new_tokens: 16384`), reran full (job 2102851): 30.7 -> 30.1, barely moved despite ~4x more tokens used -- same convergence-limit pattern as MMMU. Filled Sheet + local xlsx + Token Usage tab.
  - [ ] MathVerse-mini PAUSED (user, 2026-09-28): upstream ships no rule-based extractor (only crude `quick_match` raw-string-equality, or a GPT judge); a real extractor would need to be built from scratch and validated, out of scope for now. `evals/vision/tasks/mathverse_local` built (quick_match variant) but not run; greyed out + new `⏸ Paused` status tag added to the Benchmarks tab legend (Sheet + local xlsx).
  - [~] ZeroBench (sub): user accepted the HF gate (2026-09-28); dataset now loads on the login node (100 docs, plus 334 subquestions). Upstream yaml hardcodes `max_new_tokens: 128` and `temperature: 0` -- needs the same `_local` budget fix before running.
  - [~] **Greedy vs recommended sampling (2026-09-28).** Every lmms-eval run so far was greedy: `lmms_eval/models/simple/vllm.py` does `gen_kwargs.setdefault("temperature", 0)`, and none of our `_local` yamls set temperature. Qwen3-VL-2B-Instruct's own model card prescribes `greedy=false, top_p=0.8, top_k=20, temperature=0.7, repetition_penalty=1.0, presence_penalty=1.5, out_seq_length=16384` (the Setup tab already listed this as the primary setting, greedy as secondary). Confirmed the published numbers are the Instruct model's (not Thinking). Test via `GEN_KWARGS` (job 2105639, `mmmu_val_local`): 48.56 vs 44.0 greedy, with fewer tokens on average (4383 vs 5528). Confirming on a second benchmark (VisuLogic, job 2107603) before rerunning the rest of STEM.
  - [~] VLMEvalKit runner for MMBench-EN/CN, HallusionBench, We-Math (rule-based via `--judge exact_matching`; without that flag VLMEvalKit silently uses gpt-4o-mini). Dedicated `envs/vlmevalkit` (antlr4 pin conflicts with envs/bench), setup in `evals/vision/vlmevalkit_configs/SETUP.md`; `evals/vision/slurm/run_vlmevalkit.sh`; datasets prepped (MMBench-EN/CN 4876 each, HallusionBench 951, We-Math 1740). LogicVista has no rule-based path in VLMEvalKit either (scoring gated on a judge model) -- stays out.
    - **First real scores (job 2108833, 2 of 4 datasets): MMBench-CN 75.46 (published –), HallusionBench 44.18 (published 51.4).** Both at `judge_fail_rate 0.00%`, confirming the `--judge exact_matching` rule-based path needs no API calls. Results under `$R/results/Qwen3-VL-2B-Instruct_vlmevalkit_20260928_2020/`.
    - Five bugs found and fixed getting there, all mine or upstream's, none model-related: (1) `--config` mode needs `model`+`data` sections in one JSON and forbids `--data`/`--model` on the CLI, so per-GPU dataset splitting needs one generated config per GPU; (2) `Qwen3VLChat`'s non-vLLM path hardcodes `attn_implementation='flash_attention_2'` and `flash_attn` isn't installed -- set `use_vllm: true` instead (vLLM already works in the reused bench stack); (3) the `{}` dataset shortcut only resolves for *video* datasets, image ones need explicit `class`/`dataset`; (4) `LMUDataRoot()` only honors `$LMUData` if the dir already EXISTS, so a missing mkdir silently put 1.4GB in `$HOME/LMUData` -- runner now fails loudly, cache moved to `$R/vlmevalkit_cache`; (5) MMBench-EN/CN share `images/MMBench_V11/`, so two GPUs extracting concurrently made one read a half-written PNG (`UnidentifiedImageError` on 885.png) -- a rescan found 0/4876 unreadable afterwards, confirming a transient race, so images are now pre-extracted serially on the login node and the runner requires `$LMUData/images` to exist.
    - pandas pin: bench has 3.0.5 (no `DataFrame._append`), which broke We-Math *scoring* after inference succeeded; `pandas<3` installed into `envs/vlmevalkit` only (shadows bench via venv-precedes-.pth; bench still 3.0.5, verified).
    - [~] Rerun of the 2 failed datasets (MMBench-EN, We-Math) after those fixes: job 2146074.
    - [x] `evals/common/fill_vlmevalkit_results.py` written against the real `status.json` and used to fill MMBench-CN 75.5 + HallusionBench 44.2 into the Sheet + xlsx (Results tab), with Benchmarks-tab statuses flipped to ✅ Verified. Two traps it handles, both caught in a dry run rather than by writing a wrong number: (a) **scales differ per benchmark** -- MMBench reports a 0-1 fraction (0.7546) while HallusionBench is already 0-100 (44.18), with nothing in the output distinguishing them, so the scale is pinned per dataset and an unpinned dataset is refused; (b) **`primary_metric` is not always a literal `metrics` key** -- MMBench's is (`split=dev|Overall`) but HallusionBench's is a bare `Avg` that only exists suffixed per split, so it resolves exact -> `split=Overall|<name>` -> unique suffix match, and refuses when ambiguous. Also note `status: "done"` is set even for failed datasets (they carry an `error_message` and no `primary_metric`), so presence of `primary_metric` is the real success signal.
  - [ ] We-Math, LogicVista, MathVisionWP, Math-VR: no working rule-based scorer today -- need either a VLMEvalKit runner (not built) or have no identified harness/source at all. Out of scope until that infra exists.
  - [x] **Dataset prep must use the job's `LMMS_EVAL_DATASETS_CACHE` (2026-10-02).** Job 2147895 (ScreenSpot-Pro + OSWorld-G) died with `tenacity.RetryError[ConnectionError]` naming no dataset and no URL. Not missing data: both HF snapshots were fully downloaded (6.3GB / 122MB) and an offline `load_dataset` succeeded. Cause: `run_lmms_eval.sh` exports `LMMS_EVAL_DATASETS_CACHE=$R/hf_cache/lmms_eval_datasets`, but the prep had built the Arrow cache in the default `$HF_HOME/datasets`, so the job re-prepared from scratch and hit the offline node. (With the var unset, `api/task.py:_resolve_hf_datasets_cache_dir` instead redirects to node-local `/tmp/lmms_eval_hf_datasets/$USER`, empty on every fresh node -- same failure.) This had silently mis-prepared all 5 newly added datasets. Re-prepped all 8 into the correct cache (screenspot_pro 1581, osworld_g 510, ocrbench_v2_local 10000, omnidocbench 981, cc_ocr 2750/1500/2008/800) and documented the correct prefetch invocation in `evals/vision/README.md`.
  - [x] **`max_new_tokens` is a floor, not a cap -- and that blocks LOWERING it.** Already noted for MMMU; the runner's own comment had the wrong value (said model default 1024, actually 4096 in `chat/vllm.py:39`). Consequence not previously recorded: a task yaml asking for *less* than 4096 is silently ignored, so scorers that read only the first word or line of a response cannot be fixed in their yaml. `vsibench` (`fuzzy_matching` = `pred.split(" ")[0]`) and `embspatial` (start-anchored letter regex) will score ~0 at the 4096 floor no matter how good the model is; they need `EXTRA_MODEL_ARGS=max_new_tokens=16`. Documented in `run_lmms_eval.sh`.
  - [x] **`SUBSAMPLE_N` random subsampler (`evals/common/lmms_eval_subsample.py`).** For tracking a model across checkpoints cheaply, per user request (100 docs/benchmark, intermediate signal only). `--limit` could not serve this: it takes a *contiguous* slice (`api/task.py:536`), and these datasets are grouped by source/subtask, so the first N rows are one narrow corner that moves for reasons unrelated to the model (an earlier VlmsAreBlind `--limit 20` returned all "Subway Connections"). The sample is keyed only on `(seed, task, size, split size)` -- not run order, model, or GPU -- so every checkpoint is scored on identical documents. Patches `ConfigurableTask.download` and cuts `dataset` and `dataset_no_image` with the *same* indices (they are indexed by the same doc id; cutting only one would misattribute every result). Run dirs are tagged `_sub<N>` and `fill_results_sheet.py` now refuses them without `--allow_subsample` + `--out`, since nothing inside a subsampled result file distinguishes it from a complete run of a small benchmark. Verified: determinism (stable/per-task/per-seed), index validity, real 510 -> 100 cut with `dataset_no_image` aligned, and the refusal regex (incl. not matching "subtitle").
  - [x] **We-Math scored: 15.62 (Strict) / 35.24 (Loose)** (job 2146074, 0/1740 infer failures). Looked like a failure at first: VLMEvalKit sets **no `primary_metric` for We-Math**, so `status.json` showed `primary_metric: None` *and* `error_message: None` -- indistinguishable from the documented failure shape -- while the full score table was printed to the log and written to `*_WeMath_*_score.csv`. `fill_vlmevalkit_results.py` gained a pinned `CSV_FALLBACK_METRICS` path (per-dataset column, parsing the trailing-`%` strings) rather than guessing. MMBench-EN also confirmed at 76.3 (published 77.8) -- closest replication so far.
  - [x] **Benchmark-viability sweep across 5 categories (2026-10-02), all claims re-verified against source before acting.** Two of our own BENCHMARKS.md entries were wrong: **VideoMMMU is rule-based** (0 judge/openai refs; was tagged "needs LLM judge") and **OmniDocBench's "no lmms-eval task" was stale** (task exists, rule-based, already 4096 tokens). Charades' task name is `temporal_grounding_charades`, not `charades_sta`. Newly runnable and judge-free: `ocrbench_v2` (both en+zh rows from one run; needed a `_local` at 8192 since ~2,600/10,000 docs are long-output, plus NLTK wordnet/punkt/omw-1.4 prefetched), `cc_ocr` (4 subtasks), `omnidocbench`, `screenspot_pro`, `osworld_g`, `erqa`, `embspatial`, `refspatial`, `vsibench`, `UniSVG` (VLMEvalKit, no `DEFAULT_JUDGE_MODEL`, local scoring only -- blocker is 4 weight prefetches). Confirmed genuinely judge-only, no rule-based path anywhere: MIA-Bench (both harnesses), CharXiv DQ/RQ, ChartMimic (rule metrics exist but sit behind a hard `assert judge_model.working()`); MM-MT-Bench is implemented in neither harness. Deferred with reasons: MMLongBench-Doc (oracle-evidence protocol + online PDF fetch + no PDF renderer installed), RoboSpatial-Home (cached config hash mismatch; also scores a missing mask as **-1.0** and averages it in), Design2Code (needs Playwright/Chromium + expired-cert download), MMVU (open-ended half silently degrades to a pessimistic rule score). 22 BENCHMARKS.md rows corrected.
  - [x] **Wrong task VARIANT, not a broken model: three implausible zeros traced to protocol mismatches (2026-10-03).** With `--apply_chat_template` a chat model answers conversationally, which several lm-eval tasks are not built for. `humaneval` scored **0.0/164** -- the model replied "Here's the completed function..." plus a markdown fence while the task wants a raw code continuation, and the stop sequences cut it off; `humaneval_instruct` scores **63.4**. `hendrycks_math500` scored **0.0/500** because its filter is `none`, so the whole chain-of-thought is exact-matched against `\left( 3, \frac{\pi}{2} \right)` -- `minerva_math500` has real extraction plus a `math_verify` metric. `humaneval_plus` has **no** instruct variant and stays at 0.0; report it as not-comparable rather than publishing the zero. Rule of thumb: for a chat model prefer the `_instruct` / minerva-style variant, and treat any 0.0 on a benchmark the model should pass as a protocol bug until proven otherwise.
  - [x] **The MMLU-ProX `[invalid]` rate is the model, not truncation -- hypothesis tested and rejected.** 18-86% of responses yield no parseable answer letter. The invalid ones sat exactly at the 2048-token ceiling, which looked conclusive, so the budget was raised to 8192 with the same seed (identical documents). The rate did not move (English 32% -> 34%), the EU-8 mean went 28.4 -> 28.6, Hungarian was unchanged at 9.3, and the invalid responses simply grew to fill the new ceiling (median ~8k -> ~23-37k chars). The model expands to any budget without converging, exactly as already documented for MMMU. Upside: two independent runs agreeing to 0.2 points make these numbers budget-invariant and therefore trustworthy. Hungarian is also the least efficiently tokenized of the eight (1.94 chars/token vs English 5.42), but that does not explain the ranking (pt 3.69 -> 18% invalid, es 4.27 -> 51%).
  - [x] **Scoring-time failures dominate: four separate crashes today all fired AFTER full generation.** `ocrbench_v2` needed two fixes -- `NLTK_DATA` was never exported by the vision runner (`LookupError`), then our own 8192-token budget produced ~11k-char transcriptions that blew NLTK's `MAX_DISTANCE_INPUT_LEN` of 2000 (`ValueError`), fixed by delegating to the `Levenshtein` C extension (verified identical on 160 random pairs, 0.003s on the case that broke it). The coding tasks need TWO opt-ins, `--confirm_run_unsafe_code` AND `HF_ALLOW_CODE_EVAL=1`. The text subsampler misaligned docs and results. Mitigation now standard: dry-run with `--model dummy` before resubmitting (it caught or confirmed four of these for seconds of CPU), though note `DummyLM` hardcodes an uncached tokenizer so it cannot exercise `--apply_chat_template`.
  - [x] **Slurm RUNNING is not a liveness signal.** Three jobs died but never exited, holding 4 GPUs each while `sacct` reported RUNNING -- the first went unnoticed for ~3 hours. Monitors now flag any RUNNING job whose per-GPU logs have not been written in 25 minutes, which caught the next two within minutes. Related: a job-level FAILED does not mean every task failed (ERQA's 37.5 was sitting complete in a "failed" run), and one crashing task kills its whole GPU process, taking its siblings' finished work with it -- so prefer one task per GPU when a task is unproven.
  - [x] **Silently ignored settings are a recurring trap.** `max_pixels` is not a parameter of `simple/vllm.py` (only `chat/vllm.py`), so it was swallowed by `**kwargs`: identical runtime, ttft and token counts, and a confident unchanged result that nearly became a published conclusion. `GROUPS_SPEC` is a vision-runner feature the text runner ignores, which would have silently run the default task list. Always verify a setting took effect (log echo, timing, token counts, or an observable change in outputs), not merely that the command was accepted.
  - [x] **Coordinate space, not capability, explained the GUI scores.** ScreenSpot-Pro **0.76 -> 33.1** and OSWorld-G **0.85 -> 41.4** after `_local` variants that accept the model's native 0-1000 grid (upstream reads it as absolute pixels, collapsing every click into the top-left of a 4K screen). Diagnosed by re-scoring the existing generations offline, which reproduced the harness's 0.85 exactly. RefSpatial has the same bug (a point parsed to `(64000, 96000)`) plus a separate filter-key `KeyError`; still blocked. Image downscaling was tested as the cause of ScreenSpot-Pro's residual gap and **ruled out** -- the processor cap is 16.7M px against a 4K image's 8.3M, so these were always at native resolution.
  - STEM & Puzzle status as of 2026-09-28: 7/14 benchmarks verified (MMMU val, MMMU-Pro, MathVista-mini, MathVision, VlmsAreBlind, VisuLogic, VisualPuzzles); 1 paused by user call (MathVerse-mini); 1 blocked on user action (ZeroBench); 4 need unbuilt VLMEvalKit infra; 1 needs a judge (DynaMath, out of scope per user's no-judges preference).
- [ ] Kimi-VL-A3B-Instruct runs; EuroVL runs once served (HF OpenAI server / vLLM plugin)
- [ ] Core suite + aggregation; multilingual coverage matrix

## Evals (`../evaluations/base_vs_instruct`)
- [ ] VLMEvalKit custom model wrapping HF `EuroVLForConditionalGeneration` + manual KV-cached decode (start evals before vLLM lands)
- [ ] Shard VLMEvalKit runs across 4 GPUs per node
- [ ] Text evals (lm-eval, vLLM backend) on base EuroLLM / Qwen3 — LLM frozen in PA, text-only M-RoPE == 1D RoPE
- [ ] Switch VLMEvalKit to the vLLM plugin once Stage 2 parity passes

## Reference models: TowerVideo-9B and TowerVision-9B (user, 2026-10-28) — NOT run yet
- [ ] Add TowerVision-9B and TowerVideo-9B as `reference/*` models in `evals/site/runs.yaml` and run them on the
      dashboard set, next to TowerVision-2B.
- Check before running: TowerVision-2B's processor silently drops video frames (no `pixel_values`), so a video run
  scores blind instead of erroring. Confirm each 9B model's video path actually reaches the vision tower
  (TowerVideo presumably has one; TowerVision likely does not, so it should get image/text benchmarks only).
- Match the TowerVision-2B settings (llava_hf backend + FORCE_SIMPLE for TowerVision; see `run_lmms_eval.sh`).

## Qwen3 Quokka + CAP from PA (user, 2026-10-30) — one 12 h link, then decide
- Run: Qwen3 2B SFT on the Quokka mixture with `EUROVL_VIDEO_POOL=corner_attention` (CAP "tokens" policy: 64 frames,
  378 px floor, ~1.9x pixels/frame at -14% video tokens), from the Qwen3 PA, same schedule as Quokka (24,546 iters),
  64 nodes, CHAIN=0. Save dir `euro_vl_runs/qwen3_sft_full_quokka_cap`, checkpoints every 1000.
- [ ] Export iter 2000 and 7000 (pass the iter dir) and evaluate against `eurovl-qwen3-quokka/sft` @2000/@7000
      (already on the dashboard). Gates: MUIRBench drift (CAP anneals lost 1.8-2.6), pooled video, long video
      (Video-MME long, LVBench). Read pooled results, not single benchmarks (twin-run noise is +-1-2 pts).
- [ ] Decide: continue to 24,546 (resubmit with CHAIN=1, same SAVE_DIR) or stop and switch CAP on at the
      long-context stage instead.

## Text recovery plan (user, 2026-10-30) — survey in euro_vl_runs/TEXT_RETENTION_SURVEY.md
Qwen3 Quokka loses generative text (MMLU-Pro CoT -8.6, MATH-500 -10.6, IFEval -6.1, HumanEval -7.9 vs Qwen3-1.7B;
most of it by step 1000) while knowledge/multilingual hold; EuroLLM improves from a weak base. Phases, cheapest first:
- [ ] P0 diagnose: sqrt(N)-weighted text share of the loss (CPU dry run); Qwen3-1.7B and Quokka@24546 in thinking
      vs non-thinking mode on MATH-500/IFEval/HumanEval; flip classification on Quokka@24546.
- [ ] P1 merge sweep (eval only): LLM W = a*W_sft + (1-a)*W_qwen3_1.7b, a in {0.4, 0.6, 0.8}, vision + projector
      from SFT; text suite + core vision.
- [ ] P2 self-distilled text replay data: Qwen3-1.7B regenerates EuroBlocks EN + open math/code/IF prompts
      (licence-checked), verified where possible; keep EuroBlocks for non-EN; target 25-33% text samples.
- [ ] P3 short SFT from PA (2,000 steps) with the replay mix vs Quokka@1000/@2000; read with a twin control.
- [ ] P4 KL to frozen Qwen3-1.7B on text-only samples (offline top-k logits; not on OCR/doc data).
- [ ] P5 EuroLLM improvement: OpenThoughts3 / Nemotron-Post-Training-v2 math+code (+EU languages) at 10-20%.
- [ ] Twin control (same config, new seed, ~80 node-h) to measure run-to-run noise for every A/B.

## Parked: contrastive PA loss (Ak et al., ECCVW 2024) (user, 2026-10-30)
- Idea: add a CLIP-style InfoNCE between the frozen LLM's final [EOS] hidden state for (image + EOS) and for
  (caption + EOS) during PA, weight 1:1 with next-token loss. Paper: ~+2 avg on LLaVA-1.5, single runs, MME down in
  every row. Parked because our 24.5k-step full-model SFT likely erases PA-stage differences and it does not target
  a diagnosed gap. If revived: cheap variant (pool from the generative pass, gather negatives across DP, captioning
  samples only), 2B PA+short-SFT ablation ~160 node-h, only with a twin control.
