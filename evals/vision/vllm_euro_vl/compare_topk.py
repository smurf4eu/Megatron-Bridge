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

"""Compare the HF-export and vLLM first-step top-k dumps, and report pass/fail.

The prompt token ids are checked first and treated as fatal. If the two legs tokenised or
expanded ``<image>`` differently they were never answering the same question, and every
downstream number would be meaningless -- a mismatch here is the failure mode most likely to be
mistaken for a small numerical discrepancy.

What the gate asserts on was chosen by experiment, not intuition. Serving the same checkpoint
with ``mrope_interleaved: false`` -- the exact trap this chain exists to catch -- produced:

    metric              EuroLLM right/wrong   Qwen3 right/wrong
    top-1 token         1918 / 1918           785 / 785        <- does NOT discriminate
    top-5 ordering      identical / identical identical / identical  <- does NOT discriminate
    shared in top-20    19/20 vs 14/20        19/20 vs 18/20   <- WEAK, see below
    mean |dlogprob|     0.073 vs 0.491        0.072 vs 0.478   <- the load-bearing check
    greedy divergence   -- vs decode step 6

top-1 and top-5 ordering are useless here: the first generated token is dominant enough that a
position-encoding error cannot dislodge it, and both settings produce fluent captions differing
only in content. An earlier version of this file gated on ordering and passed the broken
configuration.

Of the two remaining checks, only **mean |dlogprob|** is reliable. It separates right from wrong
by ~6.6x on both families (0.072-0.073 against 0.478-0.491). Shared-top-k does not: the broken
Qwen3 engine still scored 18/20 against 19/20 for a correct one, so it would have passed a
threshold of 18 and a threshold of 19 would sit flush against the correct case with no margin.
It is kept as a loose sanity bound, not as the gate.

Calibrated on a single prompt, these are a tripwire, not a proof. The unambiguous test is
greedy-sequence agreement over many decode steps (the chunked run diverges at step 6), which
needs the HF KV-cached loop and is tracked as the C1->C2 link.
"""

import argparse
import json


def _load(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _mean_shared_delta(hf_top: list, vllm_top: list) -> float:
    """Mean |delta logprob| over tokens present in both top-k lists."""
    hf_lp = {e["token_id"]: e["logprob"] for e in hf_top}
    vllm_lp = {e["token_id"]: e["logprob"] for e in vllm_top}
    shared = set(hf_lp) & set(vllm_lp)
    if not shared:
        return float("inf")
    return sum(abs(hf_lp[t] - vllm_lp[t]) for t in shared) / len(shared)


def main() -> None:
    """Compare two dumps and exit non-zero if the model paths disagree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", required=True)
    parser.add_argument("--vllm", required=True)
    # Midpoints of the measured interleaved-vs-chunked gap (0.073 vs 0.491; 19/20 vs 14/20).
    parser.add_argument("--max_mean_logprob_delta", type=float, default=0.25)
    parser.add_argument("--min_shared_topk", type=int, default=18)
    # Exact greedy agreement is unachievable across two engines in bf16: once two logits are
    # near-tied the argmax flips and the streams never re-converge.
    #
    # An early divergence is NOT sufficient evidence of a bug. The Qwen3 SFT checkpoint diverges
    # at step 8 on '-render' vs ' rendering' -- a real coin-flip between two near-equivalent
    # continuations -- while agreeing on the first token better than any other run measured
    # (mean |dlogprob| 0.057). Divergence depth is a property of the model's own confidence, so
    # a threshold calibrated on one checkpoint does not transfer to the next.
    #
    # What distinguishes the two cases is the pair, not either number alone: a position bug
    # derails early AND disagrees on the distribution, whereas a tie derails early while the
    # distributions still match. So an early divergence only fails when the logprob delta is
    # also bad.
    parser.add_argument("--min_divergence_step", type=int, default=30)
    args = parser.parse_args()

    hf, vllm = _load(args.hf), _load(args.vllm)
    failures: list[str] = []

    hf_ids, vllm_ids = hf["prompt_token_ids"], vllm["prompt_token_ids"]
    print(f"prompt tokens: HF={len(hf_ids)} vLLM={len(vllm_ids)}")
    if hf_ids != vllm_ids:
        if len(hf_ids) != len(vllm_ids):
            failures.append(f"prompt length differs: HF={len(hf_ids)} vLLM={len(vllm_ids)}")
        else:
            bad = [i for i, (a, b) in enumerate(zip(hf_ids, vllm_ids)) if a != b]
            failures.append(f"prompt token ids differ at {len(bad)} positions, first at index {bad[0]}")
        print("  FATAL: the two legs did not see the same prompt; later numbers are meaningless")
    else:
        print("  identical prompt token streams")

    hf_top = hf["first_step_topk"]
    vllm_top = vllm["first_step_topk"]
    print(f"\ntop-1: HF={hf_top[0]['token_id']}  vLLM={vllm_top[0]['token_id']}")
    if hf_top[0]["token_id"] != vllm_top[0]["token_id"]:
        failures.append(f"top-1 differs: HF={hf_top[0]['token_id']} vLLM={vllm_top[0]['token_id']}")

    hf_order = [e["token_id"] for e in hf_top[:5]]
    vllm_order = [e["token_id"] for e in vllm_top[:5]]
    print(f"top-5 order HF  : {hf_order}")
    print(f"top-5 order vLLM: {vllm_order}")
    if hf_order != vllm_order:
        # ADVISORY ONLY, and the asymmetry is measured in both directions: the chunked-M-RoPE
        # control kept an identical top-5 ordering while being wrong, and the Qwen3 SFT
        # checkpoint reorders ranks 2-5 while being right (20/20 shared tokens, mean
        # |dlogprob| 0.051) because near-tied logits swap rank freely. Ordering therefore
        # neither catches the bug nor clears a good engine, so it is printed, never gated on.
        print("  (advisory: near-tied ranks swap between engines; not gated on)")

    hf_lp = {e["token_id"]: e["logprob"] for e in hf_top}
    vllm_lp = {e["token_id"]: e["logprob"] for e in vllm_top}
    shared = sorted(set(hf_lp) & set(vllm_lp))
    print(f"\nshared tokens in top-{len(hf_top)}: {len(shared)}/{len(hf_top)}")
    if len(shared) < args.min_shared_topk:
        failures.append(
            f"only {len(shared)}/{len(hf_top)} shared top-k tokens (< {args.min_shared_topk}); "
            f"the chunked-M-RoPE control scored 14/20"
        )
    if shared:
        deltas = {t: abs(hf_lp[t] - vllm_lp[t]) for t in shared}
        worst = max(deltas, key=deltas.get)
        mean_delta = sum(deltas.values()) / len(deltas)
        print(f"max |delta logprob| = {deltas[worst]:.6f} (token {worst})")
        print(f"mean |delta logprob| = {mean_delta:.6f}")
        if mean_delta > args.max_mean_logprob_delta:
            failures.append(
                f"mean |delta logprob| {mean_delta:.4f} exceeds {args.max_mean_logprob_delta}; "
                f"the chunked-M-RoPE control scored 0.491 against 0.073 for a correct engine"
            )

    # Multi-step decode: the only check that exercises mrope_position_delta. Both sides decode
    # greedily from the same prompt, so with matching engines the token streams are identical.
    mean_delta = _mean_shared_delta(hf_top, vllm_top)
    hf_gen = hf.get("generated_token_ids")
    vllm_gen = vllm.get("generated_token_ids")
    # Harnesses differ on whether "generated" includes the prompt; normalise before comparing,
    # otherwise a prompt-prefixed stream diverges at step 0 no matter how well the engines agree.
    for side, gen in (("HF", hf_gen), ("vLLM", vllm_gen)):
        if gen and gen[: len(hf_ids)] == hf_ids:
            print(f"  ({side} decode stream includes the prompt; stripping {len(hf_ids)} tokens)")
    if hf_gen and hf_gen[: len(hf_ids)] == hf_ids:
        hf_gen = hf_gen[len(hf_ids) :]
    if vllm_gen and vllm_gen[: len(vllm_ids)] == vllm_ids:
        vllm_gen = vllm_gen[len(vllm_ids) :]
    if hf_gen and vllm_gen:
        n = min(len(hf_gen), len(vllm_gen))
        div = next((i for i in range(n) if hf_gen[i] != vllm_gen[i]), None)
        print(f"\ngreedy decode: HF {len(hf_gen)} tokens, vLLM {len(vllm_gen)} tokens, compared {n}")
        if div is None:
            print(f"  identical for all {n} steps")
        elif div >= args.min_divergence_step or mean_delta <= args.max_mean_logprob_delta:
            why = (
                f">= step {args.min_divergence_step}"
                if div >= args.min_divergence_step
                else f"early, but mean |dlogprob| {mean_delta:.4f} <= {args.max_mean_logprob_delta}"
            )
            print(f"  first divergence at step {div} of {n} ({why}: bf16 tie-breaking, not a position bug)")
            print(f"    HF  : {hf_gen[max(0, div - 3) : div + 5]}")
            print(f"    vLLM: {vllm_gen[max(0, div - 3) : div + 5]}")
        else:
            print(f"  FIRST DIVERGENCE at decode step {div}")
            print(f"    HF  : {hf_gen[max(0, div - 3) : div + 5]}")
            print(f"    vLLM: {vllm_gen[max(0, div - 3) : div + 5]}")
            failures.append(
                f"greedy decode diverges at step {div} of {n} (before step {args.min_divergence_step}) "
                f"AND mean |dlogprob| is {mean_delta:.4f}; both together is the chunked-M-RoPE "
                f"signature (step 6 at 0.491). Either alone would be benign."
            )
    else:
        print("\ngreedy decode: not compared (re-run the HF dump with --generate N)")

    print("\n" + ("FAILED\n  " + "\n  ".join(failures) if failures else "PASS: vLLM matches the HF export"))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
