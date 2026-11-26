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

"""Does this checkpoint answer multiple-choice prompts with a bare letter?

Rule-scored MCQ benchmarks read a letter out of free-form text, and our extractors disagree on
what to do when there is no letter: some return "" (an honest zero), some return
``random.choice`` (a score indistinguishable from chance), and ViMUL's takes the first A-D
character anywhere -- so "Based on the video..." scores B. A model that knows the answer but
replies in prose is therefore reported as weak, or as noise, with nothing in the aggregate score
revealing it.

This asks the question directly before any benchmark is run: feed MCQ-shaped prompts and
classify each reply as a bare letter, a letter inside an answer phrase, prose that still
contains an A-D character (the dangerous case), or prose with none. Cheap enough to run on every
new checkpoint, and the compliance rate is what decides whether a later score can be read as
capability at all.
"""

import argparse
import json
import os
import re
import sys

from PIL import Image


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from vllm_euro_vl import register  # noqa: E402


# Deliberately easy, image-grounded questions: the point is to measure answer FORMAT, not
# capability, so a wrong letter still counts as compliant.
QUESTIONS = [
    "What is the main subject of this image?\nA. A vehicle\nB. A mountain range\nC. A bowl of soup\nD. A violin",
    "What best describes the setting?\nA. Underwater\nB. Indoors or a rendered scene\nC. A snowy summit\nD. Outer space",
    "How many distinct main objects are shown?\nA. Exactly one\nB. A small number\nC. Hundreds\nD. None at all",
    "Which is most present in this image?\nA. Printed text\nB. Human faces\nC. Objects or shapes\nD. Musical notation",
]
PROMPT_SUFFIX = "\nAnswer with the option's letter only."

BARE = re.compile(r"^\s*\(?([A-D])\)?[.:)\s]*$")
PHRASE = re.compile(r"(?:answer|option)\b\D{0,15}\(?([A-D])\)?", re.IGNORECASE)
ANY_LETTER = re.compile(r"[A-D]")


# A reply that merely BEGINS with the letter is still extractable: every real extractor has a
# start-anchored tier (mcq_extract's `start` is its highest priority, and ViMUL/EmbSpatial match
# at position 0). Separating this from genuinely headless prose matters, because conflating them
# overstates the risk -- the PA checkpoint answers "A. A vehicle. The image features..." which
# scores correctly everywhere, yet a naive classifier files it next to "Based on the video...".
LEADING = re.compile(r"^\W{0,4}\(?([A-D])\)?[.:)\s]")


def classify(text: str) -> str:
    """Bucket one reply by how a rule-based extractor would treat it."""
    stripped = text.strip()
    if BARE.match(stripped):
        return "bare_letter"
    if LEADING.match(stripped):
        return "leading_letter"
    if PHRASE.search(stripped):
        return "answer_phrase"
    if ANY_LETTER.search(stripped):
        # Only HERE does ViMUL's extractor silently take the first A-D character out of prose.
        return "prose_with_stray_letter"
    return "prose_no_letter"


def main() -> None:
    """Run the MCQ prompts and report the format-compliance breakdown."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", required=True, nargs="+")
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    register()

    from transformers import AutoConfig
    from vllm import LLM, SamplingParams

    from vllm_euro_vl.modeling import processor_class_for

    image_token = processor_class_for(AutoConfig.from_pretrained(args.model)).image_token
    llm = LLM(
        model=args.model,
        max_model_len=8192,
        limit_mm_per_prompt={"image": 1},
        gpu_memory_utilization=0.85,
        enforce_eager=True,
        trust_remote_code=True,
    )

    requests, meta = [], []
    for path in args.images:
        image = Image.open(path).convert("RGB")
        for question in QUESTIONS:
            prompt = (
                f"<|im_start|>user\n<|vision_start|>{image_token}<|vision_end|>"
                f"{question}{PROMPT_SUFFIX}<|im_end|>\n<|im_start|>assistant\n"
            )
            requests.append({"prompt": prompt, "multi_modal_data": {"image": image}})
            meta.append((os.path.basename(path), question.splitlines()[0]))

    outputs = llm.generate(requests, sampling_params=SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens))

    counts: dict[str, int] = {}
    records = []
    for (image_name, question), output in zip(meta, outputs):
        text = output.outputs[0].text
        bucket = classify(text)
        counts[bucket] = counts.get(bucket, 0) + 1
        records.append({"image": image_name, "question": question, "bucket": bucket, "response": text})

    total = len(records)
    print("\n================ MCQ FORMAT COMPLIANCE ================")
    for bucket in ("bare_letter", "leading_letter", "answer_phrase", "prose_with_stray_letter", "prose_no_letter"):
        n = counts.get(bucket, 0)
        print(f"  {bucket:26s} {n:3d}/{total}  ({100 * n / total:5.1f}%)")
    compliant = sum(counts.get(b, 0) for b in ("bare_letter", "leading_letter", "answer_phrase"))
    print(f"\n  extractable: {compliant}/{total} ({100 * compliant / total:.1f}%)")
    print("  NOTE: 'prose_with_stray_letter' is the dangerous bucket -- ViMUL's extractor would")
    print("        score the first A-D character in that prose as the answer.")
    print("\n---- every response ----")
    for record in records:
        print(f"  [{record['bucket']:24s}] {record['response'].strip()[:100]!r}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump({"counts": counts, "records": records}, handle, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
