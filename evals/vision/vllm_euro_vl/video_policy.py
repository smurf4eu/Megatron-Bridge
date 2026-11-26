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

"""The video frame policy a EuroVL checkpoint trained with, and the training sampler for one clip.

Shared by the vLLM plugin, the ``eurovl_video`` lmms-eval backend and both parity legs, so all
of them sample and size frames identically. Deliberately free of vLLM imports: the HF parity leg
runs inside the training container, which has no vLLM.
"""

from typing import Any

import numpy as np


# Context length every EuroVL SFT/anneal recipe trains video at (recipes/euro_vl/euro_vl.py).
# The processor derives the video pixel budget from it (0.85 * seq_length tokens per clip).
_TRAINING_SEQ_LENGTH = 8192
# Frame cap every EuroVL recipe trains with (stock path default; set explicitly for pooled arms).
_TRAINING_MAX_FRAMES = 64


def training_video_policy(config: Any) -> dict[str, int | float]:
    """Processor kwargs that reproduce the video frame policy the checkpoint trained with.

    ``seq_length`` never reaches ``config.json``, so it is restated here. The rest depends on the
    export:

    * Stock path: the processor's defaults (40,000 px floor, 64 frames).
    * Pooled export that records its policy (``video_min_pixels``, plus ``video_budget_merge_kernel_size``
      when the budget window differs from the pool window; e.g. CAP-eq, 40,000 px at the 2x2 budget):
      ``EuroVLProcessor.from_pretrained`` reads both from ``config.json`` itself, so neither is passed
      here, since an explicit kwarg would override what the checkpoint trained with.
    * Pooled export written before those fields existed (``cap_pool_r2``): it trained with a 378x378
      floor (142,884 px = 81 pooled tokens), which only this function knows.

    ``max_frames=64`` is the recipe's cap for every pooled arm (also the processor default).

    Test-time frame override (``eval_video_max_frames`` / ``eval_video_fps`` on the config, set only
    by an eval harness through vLLM ``hf_overrides``, never exported): ``max_frames`` and ``fps``
    change, and the clip pixel budget scales with the frame cap (via ``seq_length``), so each
    frame keeps the size it had in training and only the frame count changes. ``eval_video_seq_length``
    sets the clip budget explicitly (taking precedence), e.g. 64 frames at 2x budget = 2x pixels per frame.
    """
    policy = {"seq_length": _TRAINING_SEQ_LENGTH}
    if getattr(config, "video_pool", None) is not None:
        policy["max_frames"] = _TRAINING_MAX_FRAMES
        if getattr(config, "video_min_pixels", None) is None:
            policy["min_pixels"] = 142_884
    max_frames = getattr(config, "eval_video_max_frames", None)
    if max_frames is not None:
        if not isinstance(max_frames, int) or isinstance(max_frames, bool) or max_frames <= 0:
            raise ValueError(f"eval_video_max_frames must be a positive int, got {max_frames!r}")
        policy["max_frames"] = max_frames
        policy["seq_length"] = round(_TRAINING_SEQ_LENGTH * max_frames / _TRAINING_MAX_FRAMES)
    seq_length = getattr(config, "eval_video_seq_length", None)
    if seq_length is not None:
        # Explicit clip budget: with the frame cap unchanged, each frame gets larger instead of more frames.
        if not isinstance(seq_length, int) or isinstance(seq_length, bool) or seq_length <= 0:
            raise ValueError(f"eval_video_seq_length must be a positive int, got {seq_length!r}")
        policy["seq_length"] = seq_length
    fps = getattr(config, "eval_video_fps", None)
    if fps is not None:
        if not isinstance(fps, (int, float)) or isinstance(fps, bool) or fps <= 0:
            raise ValueError(f"eval_video_fps must be a positive number, got {fps!r}")
        policy["fps"] = float(fps)
    return policy


def decode_clip(processor: Any, path: str) -> tuple[np.ndarray, list[float]]:
    """Training-sampler frames of one clip as ``[T, H, W, 3]`` uint8, plus their timestamps (s).

    ``processor`` must be built with ``training_video_policy``: the frame count depends on the
    pixel budget and frame floor. Frames stay at native resolution; the processor resizes them.
    """
    with open(path, "rb") as handle:
        frames, timestamps = processor.video_processor.decode_video_bytes(handle.read())
    return np.stack([np.asarray(frame) for frame in frames]), [float(t) for t in timestamps]
