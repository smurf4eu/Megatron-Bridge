# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fill one model column of evals/eurovl_benchmark_results.xlsx from a finished eval run directory.

Handles both tracks, detected from the result files under ``--results_dir`` (one per GPU shard in our slurm scripts):
  * vision (lmms-eval, ``*_results.json``) -> sheet "Results"
  * text (lm-evaluation-harness, ``results_*.json``) -> sheet "Text"
Task metrics are mapped onto benchmark rows (column B) and written on a 0-100 scale into the column whose header
matches ``--model`` (row 2) / ``--kind`` (row 3). Each written cell gets a comment naming the source run.

Usage:
  python evals/common/fill_results_sheet.py \
      --results_dir /e/scratch/e-ext-2025e01-100/eurovl/results/<run> --model "Qwen3-VL-2B-Instruct" --kind ours
  Add ``--gsheet <sheet id>`` to write into the shared Google Sheet instead (see evals/README.md "Shared sheet").
"""

import argparse
import glob
import json
import os
import re
import sys


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sheet_backend import DEFAULT_SERVICE_ACCOUNT, GoogleSheet, Sheet, XlsxSheet  # noqa: E402


# sheet benchmark name -> (task, metric key, scale to 0-100)
VISION_METRICS = {
    "MMStar": ("mmstar", "average,none", 100),
    # GUI grounding. Scored with our _local variants, which accept the model's native 0-1000 coordinate grid --
    # upstream's scorers read it as absolute pixels and returned ~0.8 (see BENCHMARKS.md). Values are 0-1
    # fractions, verified against job 2148483's raw json (osworld_g_acc 0.4137).
    # Only the overall metrics are recorded: osworld_g_refusal_acc is a spurious 0.0 because OSWorld-G contains
    # no refusal docs at all (470 bbox + 40 polygon), so its aggregation averages an empty set.
    "ScreenSpot Pro": ("screenspot_pro_local", "screenspot_pro_action_acc,none", 100),
    # The sheet row tracks the SUBQUESTIONS split (published 13.2). Upstream ships no task for it -- only the
    # near-unsolvable main split, which scores 0.0 -- so zerobench_subquestions_local adds it. 0-1 fraction,
    # verified against job 2148574's raw json (0.1437).
    "ZeroBench (sub)": ("zerobench_subquestions_local", "zerobench_exact_match,none", 100),
    "OmniDocBench (en/zh)": ("omnidocbench", "omnidocbench_overall,none", 1),  # already 0-100
    # Embodied/spatial. 0-1 fractions, verified against job 2150018's raw json (erqa_acc 0.375).
    "ERQA": ("erqa", "erqa_acc,none", 100),
    # Run with EXTRA_MODEL_ARGS=max_new_tokens=32 -- exact_match on a short phrase, which the 4096-token
    # vLLM floor would break. 0-1 fraction (job 2156370: 0.2237). Languages are CN/EN only, not EU-multilingual.
    "SimpleVQA": ("simplevqa", "exact_match,none", 100),
    # Detection. mAP is the headline (published 43.4); the task also reports IoU 66.5 / ACC@0.5 76.0.
    # 0-1 fraction (job 2159710: mAP 0.3812). No coordinate-space problem here, unlike the GUI benchmarks.
    "ODinW-13": ("odinw13", "odinw13_mAP,none", 100),
    # EU-only metric (DE/FR/IT, 2818 QA pairs) from our mtvqa_local, which also fixes upstream's inability
    # to load the task at all (ArrowInvalid: 2GB chunk overflow from duplicating images across QA pairs).
    # Already 0-100 (job 2156910: eu 35.912, all-9-language 27.073) -> scale 1. The all-language figure is in
    # the cell note: EU scores ~9 pts above it, since AR/RU/TH drag the global mean down.
    "MTVQA": ("mtvqa_local", "mtvqa_score_eu,none", 1),
    # Requires EXTRA_MODEL_ARGS=max_new_tokens=16 -- its letter regex is start-anchored, and the vLLM floor
    # would otherwise force 4096 tokens of preamble ahead of the answer. 0-1 fraction (job 2150017: 0.6846).
    "EmbSpatialBench": ("embspatial", "embspatial_acc,none", 100),
    # Same max_new_tokens=16 requirement: vsibench's `fuzzy_matching` keeps only the FIRST WORD of the
    # response, so at the 4096-token floor any preamble scores 0. 0-1 fraction (job 2150017: 0.4701).
    "VSI-Bench": ("vsibench", "vsibench_overall,none", 100),
    # Video. Both already 0-100 in the raw json (job 2150081: mmvu 60.48, charades mIOU 21.69) -> scale 1.
    # MMVU is the MCQ half only (625/1000); not comparable to a published full-MMVU number.
    # One ocrbench_v2_local run fills BOTH sheet rows: the task reports _en and _cn separately.
    # 0-1 fractions, verified against job 2149888's raw json (en 0.558, cn 0.472).
    "OCRBench_v2 (en)": ("ocrbench_v2_local", "ocrbench_v2_accuracy_en,none", 100),
    "OCRBench_v2 (zh)": ("ocrbench_v2_local", "ocrbench_v2_accuracy_cn,none", 100),
    "MMVU": ("mmvu_mcq_local", "accuracy,none", 1),
    "Charades-STA": ("temporal_grounding_charades", "charades_sta_mIOU,none", 1),
    "OSWorldG": ("osworld_g_local", "osworld_g_acc,none", 100),
    "RealWorldQA": ("realworldqa", "exact_match,none", 100),
    "OCRBench": ("ocrbench", "ocrbench_accuracy,none", 100),  # sheet stores OCRBench as score/10
    "AI2D (w. M.)": ("ai2d", "exact_match,flexible-extract", 100),
    "ChartQA": ("chartqa", "relaxed_overall,none", 100),
    "DocVQA": ("docvqa_val", "anls,none", 100),
    "InfoVQA": ("infovqa_val", "anls,none", 100),
    "CountBench": ("countbench", "acc,none", 100),
    "MUIRBench": ("muirbench_interleaved", "muirbench_score_overall,flexible-extract", 100),
    "BLINK": ("blink", "blink_acc,none", 100),
    "MVBench": ("mvbench", "mvbench_accuracy,none", 1),  # already 0-100
    "LVBench": ("lvbench", "lvbench_score,none", 100),
    "MMMU (val)": ("mmmu_val_local", "mmmu_acc,none", 100),
    "MathVista-mini": ("mathvista_testmini_rule", "mathvista_rule_accuracy,none", 1),  # already 0-100
    "MathVision": ("mathvision_testmini_local", "mathvision_standard_eval,none", 1),  # already 0-100
    "VisuLogic": ("visulogic_local", "visulogic_acc,none", 100),
    "VisualPuzzles": ("visualpuzzles_direct_local", "exact_match,none", 100),
    "VlmsAreBlind": ("vlmsareblind", "accuracy,none", 100),
}
TEXT_METRICS = {
    "IFEval": ("ifeval", "prompt_level_strict_acc,none", 100),
    "IFBench": ("ifbench", "prompt_level_strict_acc,none", 100),
    "MMLU": ("mmlu", "acc,none", 100),
    "MMLU-Pro": ("mmlu_pro", "exact_match,custom-extract", 100),
    "GPQA": ("gpqa_main_zeroshot", "acc,none", 100),
    # Math. GSM8K/MGSM need `flexible-extract`: the `strict-match` / `remove_whitespace` filters read 0.0 on
    # chain-of-thought output. MATH-500 needs `math_verify` (sympy equivalence) -- its `exact_match` reads 3.0
    # because string equality fails on equivalent forms, and `hendrycks_math500` is unusable entirely
    # (filter `none` exact-matches the whole CoT).
    "GSM8K": ("gsm8k", "exact_match,flexible-extract", 100),
    "MATH-500": ("minerva_math500", "math_verify,none", 100),
    "AIME24": ("aime24", "exact_match,none", 100),
    "AIME25": ("aime25", "exact_match,none", 100),
    # Coding. The `_instruct` variants are required for a chat model; see BENCHMARKS.md.
    "HumanEval": ("humaneval_instruct", "pass@1,create_test", 100),
    "HumanEval+": ("humaneval_plus", "pass@1,create_test", 100),
    "MBPP": ("mbpp_instruct_local", "pass_at_1,extract_code", 100),
    "MBPP+": ("mbpp_plus_instruct_local", "pass_at_1,extract_code", 100),
}

# Multilingual text benchmarks: sheet value = unweighted mean over the EU-language subtasks only
# (decision 2026-09-15). Coverage is capped by what each benchmark ships: MGSM has 4 EU languages,
# MMLU-ProX 8, MMMLU 5 (whose es_la/pt_br are LatAm/Brazilian variants of EU-official languages).
TEXT_TASK_MEANS: dict[str, tuple[tuple[str, ...], str, float]] = {
    "MGSM (EU-4)": (
        ("mgsm_direct_de", "mgsm_direct_en", "mgsm_direct_es", "mgsm_direct_fr"),
        "exact_match,flexible-extract",
        100,
    ),
    "MMLU-ProX (EU-8)": (
        tuple(f"mmlu_prox_{lang}" for lang in ("cs", "de", "en", "es", "fr", "hu", "it", "pt")),
        "exact_match,custom-extract",
        100,
    ),
    "MMMLU (EU-5)": (
        ("mmmlu_de_de", "mmmlu_es_la", "mmmlu_fr_fr", "mmmlu_it_it", "mmmlu_pt_br"),
        "acc,none",
        100,
    ),
}

# Benchmarks reported only per subtask: sheet value = unweighted mean over matching subtasks (already 0-100).
# Multilingual benchmarks only average the EU official languages (decision 2026-09-15); other subtasks are ignored.
SUBTASK_MEANS = {
    "ViMUL-Bench MCQ": (
        "vimulmcq_",
        "_test",
        "mint_perception_score,none",
        {"english", "french", "german", "spanish", "swedish"},
    ),
}

# Benchmarks reported as several separate lmms-eval tasks with no shared prefix/suffix: sheet value =
# unweighted mean over whichever of the named tasks are present in the run, scaled to 0-100.
# Benchmarks split into subtasks that each report a DIFFERENT primary metric, which TASK_MEANS's single shared
# key cannot express. Sheet value = unweighted mean over the named (task, metric) pairs, scaled to 0-100.
# CC-OCR: lmms-eval defines `group: cc_ocr` but NO aggregate_metric_list, so the harness publishes no canonical
# overall -- this mean is our own aggregation and the cell note records exactly which metrics went into it.
# macro_f1 (not micro_f1) for the two OCR tracks: micro is far lower (0.31 vs 0.75) and macro is what the
# CC-OCR leaderboard reports. All four are 0-1 fractions (verified in job 2148285's raw json).
METRIC_MEANS: dict[str, tuple[dict[str, str], float]] = {
    "CC-OCR": (
        {
            "cc_ocr_multi_scene_ocr": "macro_f1,none",
            "cc_ocr_multi_lan_ocr": "macro_f1,none",
            "cc_ocr_kie": "f1_score,none",
            "cc_ocr_doc_parsing": "overall_score,none",
        },
        100,
    ),
}

TASK_MEANS: dict[str, tuple[tuple[str, ...], str, float]] = {
    # Custom EU-24 task (no upstream task exists in either harness). Unweighted mean over all 24 EU official
    # languages. NOTE TASK_MEANS averages whichever languages are present and records "mean of N/24" in the
    # cell note -- it does NOT fail on a partial run, so check that note reads 24/24 before quoting this as
    # the EU-24 figure. 0-1 fractions (job 2165763). 1308 docs after dropping 88 gold answers
    # that could not be aligned to an option (6%, logged per language).
    "ALM-Bench (MCQ)": (
        (
            "alm_bench_bulgarian",
            "alm_bench_croatian",
            "alm_bench_czech",
            "alm_bench_danish",
            "alm_bench_dutch",
            "alm_bench_english",
            "alm_bench_estonian",
            "alm_bench_finnish",
            "alm_bench_french",
            "alm_bench_german",
            "alm_bench_greek",
            "alm_bench_hungarian",
            "alm_bench_irish",
            "alm_bench_italian",
            "alm_bench_latvian",
            "alm_bench_lithuanian",
            "alm_bench_maltese",
            "alm_bench_polish",
            "alm_bench_portuguese",
            "alm_bench_romanian",
            "alm_bench_slovak",
            "alm_bench_slovenian",
            "alm_bench_spanish",
            "alm_bench_swedish",
        ),
        "alm_bench_acc,none",
        100,
    ),
    # Three sibling tasks sharing one metric; 0-1 fractions (job 2155632: 0.3633/0.2533/0.2033).
    # Run with EXTRA_MODEL_ARGS=max_frame_num=64 -- these are lecture videos, so at fps=2 the 768-frame
    # default would be hit and blow memory. A different frame budget will move the number.
    # Three splits sharing one metric; 0-1 fractions (job 2155883: location .2036 / placement .0244 /
    # unseen .0146). NOTE the metric averages the hit-rate over EVERY predicted point, and this model often
    # emits dozens per query (one sample: 82 points, acc 0.18) -- a single-point answer scores higher for the
    # same grounding ability, so this is not directly comparable to a model that emits one point.
    "RefSpatialBench": (
        ("refspatial_location_local", "refspatial_placement_local", "refspatial_unseen_local"),
        "refspatial_acc,none",
        100,
    ),
    "VideoMMMU": (
        ("video_mmmu_perception", "video_mmmu_comprehension", "video_mmmu_adaptation"),
        "mmmu_acc,none",
        100,
    ),
    "MMMU-Pro": (("mmmu_pro_standard_local", "mmmu_pro_vision_local"), "mmmu_acc,none", 100),
    "RefCOCO (avg)": (
        (
            "refcoco_rec1000_val",
            "refcoco_rec1000_testA",
            "refcoco_rec1000_testB",
            "refcocoplus_rec1000_val",
            "refcocoplus_rec1000_testA",
            "refcocoplus_rec1000_testB",
            "refcocog_rec1000_val",
            "refcocog_rec1000_test",
        ),
        "refcoco_ACC@0.5,none",
        100,
    ),
}

TRACKS = {
    "vision": ("*_results.json", "Results", VISION_METRICS, SUBTASK_MEANS, TASK_MEANS, METRIC_MEANS),
    "text": ("results_*.json", "Text", TEXT_METRICS, {}, TEXT_TASK_MEANS, {}),
}

DEFAULT_XLSX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eurovl_benchmark_results.xlsx")


def load_results(results_dir: str) -> tuple[str, dict, float | None]:
    """Collect task metrics from every result file under ``results_dir``; returns (track, task -> metrics, limit)."""
    found = {
        track: sorted(glob.glob(os.path.join(results_dir, "**", pattern), recursive=True))
        for track, (pattern, *_rest) in TRACKS.items()
    }
    tracks = [t for t, files in found.items() if files]
    if len(tracks) != 1:
        raise SystemExit(f"Expected results from exactly one track under {results_dir}, found: {tracks or 'none'}")
    track = tracks[0]
    # task -> list of (metrics, effective n, original n, offset, limit), one entry per result file
    parts: dict[str, list] = {}
    for path in found[track]:
        data = json.load(open(path))
        config = data.get("config", {})
        for task, metrics in data.get("results", {}).items():
            n = data.get("n-samples", {}).get(task, {})
            parts.setdefault(task, []).append(
                (metrics, n.get("effective"), n.get("original"), config.get("offset") or 0, config.get("limit"))
            )

    results, limit = {}, None
    for task, shards in parts.items():
        if len(shards) == 1:
            metrics, _, _, _, shard_limit = shards[0]
            results[task] = metrics
            limit = limit or shard_limit
            continue
        results[task] = merge_shards(task, shards)
    return track, results, limit


def merge_shards(task: str, shards: list) -> dict:
    """Sample-weighted mean of a task run as contiguous --offset/--limit slices (SHARD_TASK in run_lmms_eval.sh).

    Only valid for mean-aggregated metrics, and only if the slices start at 0, are contiguous, and together cover
    every doc of the task; anything else raises instead of writing a partial score.
    """
    shards = sorted(shards, key=lambda s: s[3])
    expected_offset, total = 0, 0
    for _, effective, original, offset, _ in shards:
        if effective is None or original is None or offset != expected_offset:
            raise SystemExit(
                f"{task}: shards are not contiguous from offset 0 (got offset {offset}, expected {expected_offset})"
            )
        expected_offset += effective
        total += effective
    if total != shards[0][2]:
        raise SystemExit(f"{task}: shards cover {total} of {shards[0][2]} docs")
    keys = [k for k, v in shards[0][0].items() if isinstance(v, (int, float)) and "stderr" not in k]
    merged = {k: sum(s[0][k] * s[1] for s in shards) / total for k in keys}
    print(f"{task}: merged {len(shards)} shards covering {total} docs")
    return merged


def find_column(ws: Sheet, model: str, kind: str) -> int:
    """Return the column whose row-2 header is ``model`` and row-3 header is ``kind``."""
    for col in range(1, ws.max_column + 1):
        if ws.value(2, col) == model and ws.value(3, col) == kind:
            return col
    raise ValueError(f"No column with header {model!r} / {kind!r} in rows 2-3 of sheet {ws.title!r}")


def main() -> None:
    """Write one run's scores into the local xlsx or, with ``--gsheet``, the shared Google Sheet."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--model", required=True, help="Header text in row 2, e.g. 'Qwen3-VL-2B-Instruct'")
    parser.add_argument("--kind", default="ours", help="Header text in row 3: 'ours' or 'published'")
    parser.add_argument("--xlsx", default=DEFAULT_XLSX)
    parser.add_argument("--out", default=None, help="Write to this path instead of overwriting --xlsx")
    parser.add_argument(
        "--gsheet", default=None, help="Google Sheet id: write into the shared Google Sheet instead of the xlsx"
    )
    parser.add_argument(
        "--service_account", default=DEFAULT_SERVICE_ACCOUNT, help="Service account key JSON for --gsheet"
    )
    parser.add_argument("--allow_limit", action="store_true", help="Accept --limit runs (only together with --out)")
    parser.add_argument(
        "--allow_subsample",
        action="store_true",
        help="Accept SUBSAMPLE_N progress runs (only together with --out)",
    )
    args = parser.parse_args()
    if args.allow_limit and not args.out:
        parser.error("--allow_limit requires --out so partial runs never reach the shared sheet")
    # --allow_subsample is permitted for the shared sheet too, but only as an explicit opt-in: the EU
    # multilingual benchmarks (MMLU-ProX, MMMLU) are run at 100 docs/subtask by agreement, and were shown
    # budget-invariant (two runs at 2048 vs 8192 tokens on identical docs agreed to 0.2 points). Every such
    # cell carries a SUBSAMPLE marker in its note so a reader can never mistake it for a full run.
    if args.gsheet and args.out:
        parser.error("--out is for local xlsx copies; it cannot be combined with --gsheet")

    track, results, limit = load_results(args.results_dir)
    if limit and not args.allow_limit:
        raise SystemExit(f"Refusing to write a --limit {limit} run into the shared sheet")
    # A SUBSAMPLE_N run cuts the dataset itself, so its result files look like a complete run of a small
    # benchmark -- `limit` is unset and n.original is already the subsample size. Nothing inside the results
    # distinguishes it, so the guard keys on the run directory's `_sub<N>` tag, which run_lmms_eval.sh adds.
    subsample = re.search(r"_sub(\d+)(?:_|$)", os.path.basename(os.path.normpath(args.results_dir)))
    if subsample and not args.allow_subsample:
        raise SystemExit(
            f"Refusing to write a {subsample.group(1)}-doc subsample run into the shared sheet: these are an "
            "intermediate progress signal, not benchmark results. Use --allow_subsample with --out."
        )
    _, sheet, metrics, subtask_means, task_means, metric_means = TRACKS[track]

    if args.gsheet:
        ws: Sheet = GoogleSheet(args.gsheet, sheet, args.service_account)
    else:
        ws = XlsxSheet(args.xlsx, sheet, args.out)
    col = find_column(ws, args.model, args.kind)
    rows = {ws.value(r, 2): r for r in range(4, ws.max_row + 1) if ws.value(r, 2)}
    run = os.path.basename(os.path.normpath(args.results_dir))
    if subsample:
        run = f"{run}\nSUBSAMPLE: {subsample.group(1)} docs/subtask, not a full run"
    print(f"track={track} sheet={sheet} column={args.model!r}/{args.kind!r}")

    for bench, (task, key, scale) in metrics.items():
        if task not in results or key not in results[task] or bench not in rows:
            continue
        value = round(float(results[task][key]) * scale, 1)
        ws.write(rows[bench], col, value, f"run: {run}\ntask: {task}\nmetric: {key}")
        print(f"{bench:20s} <- {task}:{key} = {value}")

    for bench, (prefix, suffix, key, languages) in subtask_means.items():
        subs = {
            t: m[key]
            for t, m in results.items()
            if t.startswith(prefix) and t.endswith(suffix) and key in m and t[len(prefix) : -len(suffix)] in languages
        }
        if not subs or bench not in rows:
            continue
        missing = sorted(languages - {t[len(prefix) : -len(suffix)] for t in subs})
        if missing:
            raise SystemExit(f"{bench}: EU-language subtasks missing from the run: {missing}")
        value = round(sum(subs.values()) / len(subs), 1)
        note = f"run: {run}\nEU-only mean of {len(subs)} subtasks {prefix}*{suffix} ({', '.join(sorted(languages))})\nmetric: {key}"
        ws.write(rows[bench], col, value, note)
        print(f"{bench:20s} <- EU-only mean of {len(subs)} {prefix}*{suffix} = {value}")

    for bench, (task_names, key, scale) in task_means.items():
        present = [t for t in task_names if t in results and key in results[t]]
        if not present or bench not in rows:
            continue
        value = round(sum(results[t][key] for t in present) / len(present) * scale, 1)
        note = f"run: {run}\nmean of {len(present)}/{len(task_names)} tasks: {', '.join(present)}\nmetric: {key}"
        ws.write(rows[bench], col, value, note)
        print(f"{bench:20s} <- mean of {len(present)}/{len(task_names)} tasks = {value}")

    for bench, (task_keys, scale) in metric_means.items():
        present = {t: k for t, k in task_keys.items() if t in results and k in results[t]}
        if not present or bench not in rows:
            continue
        if len(present) != len(task_keys):
            missing = sorted(set(task_keys) - set(present))
            raise SystemExit(f"{bench}: subtasks missing from the run, refusing a partial mean: {missing}")
        value = round(sum(results[t][k] for t, k in present.items()) / len(present) * scale, 1)
        detail = ", ".join(f"{t}:{k}" for t, k in sorted(present.items()))
        ws.write(rows[bench], col, value, f"run: {run}\nour unweighted mean of {len(present)} subtasks\n{detail}")
        print(f"{bench:20s} <- mean of {len(present)} subtasks = {value}")

    print("saved", ws.save())


if __name__ == "__main__":
    main()
