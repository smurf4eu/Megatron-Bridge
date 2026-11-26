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

"""Serving-side ``EuroVLConfig``, registered with transformers so ``AutoConfig`` resolves it.

The training package defines its own ``EuroVLConfig``, but it is not importable from a serving
environment (no ``megatron.core`` / Transformer Engine there), so this is a deliberately small
re-declaration of the same schema rather than an import.

The vision sub-config is vLLM's own ``MoonViTConfig``: EuroVL's tower is the same MoonViT that
Kimi-VL serves, and vLLM's field defaults (patch 14, 27 layers, hidden 1152, intermediate 4304,
2x2 merge) already match what the export writes, so reusing it keeps the tower weights loadable
by vLLM's ``MoonVitPretrainedModel`` without any adapter.
"""

from transformers import AutoConfig
from transformers.configuration_utils import PretrainedConfig
from vllm.transformers_utils.configs.moonvit import MoonViTConfig


# Mirrors megatron.bridge.models.euro_vl.video_pool.VIDEO_POOLS. Repeated rather than imported:
# this module is loaded by AutoConfig before the plugin's by-path loader runs.
_VIDEO_POOLS = ("corner_attention",)


class EuroVLConfig(PretrainedConfig):
    """Composite config for EuroVL: a MoonViT tower, an MLP connector and a text backbone."""

    model_type = "euro_vl"
    sub_configs = {"text_config": AutoConfig, "vision_config": MoonViTConfig}

    def __init__(
        self,
        text_config=None,
        vision_config=None,
        projector_input_dim: int = 4608,
        projector_output_dim: int = 2048,
        image_token_id: int = 128000,
        video_token_id: int = 128004,
        vision_start_token_id: int = 128001,
        vision_end_token_id: int = 128002,
        vision_pad_token_id: int = 128003,
        video_pool: str | None = None,
        video_merge_kernel_size: int = 3,
        video_pool_num_heads: int = 16,
        video_budget_merge_kernel_size: int | None = None,
        video_min_pixels: int | None = None,
        video_pool_temporal: bool = False,
        eval_video_max_frames: int | None = None,
        eval_video_fps: float | None = None,
        eval_video_seq_length: int | None = None,
        **kwargs,
    ):
        # Opt-in video pooling (CornerAttentionPool). The names and defaults match the training
        # EuroVLConfig and the bridge, which writes these three fields only for a pooled export;
        # an export without them is the stock 2x2-merge video path. An unknown pool is refused
        # here rather than served as the stock path, which would load and run without error but
        # with the wrong placeholder count per frame.
        if video_pool is not None and video_pool not in _VIDEO_POOLS:
            raise ValueError(f"unknown video_pool {video_pool!r}; expected one of {_VIDEO_POOLS} or None")
        if isinstance(vision_config, dict):
            vision_config = MoonViTConfig(**vision_config)
        elif vision_config is None:
            vision_config = MoonViTConfig()
        self.vision_config = vision_config

        if isinstance(text_config, dict):
            # Resolve through AutoConfig so the backbone stays swappable (llama for EuroLLM,
            # qwen3 for the oracle arm) instead of being pinned to one architecture.
            text_config = AutoConfig.for_model(**text_config)
        self.text_config = text_config

        self.projector_input_dim = projector_input_dim
        self.projector_output_dim = projector_output_dim
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id
        self.vision_pad_token_id = vision_pad_token_id
        self.video_pool = video_pool
        self.video_merge_kernel_size = video_merge_kernel_size
        self.video_pool_num_heads = video_pool_num_heads
        # The pooled arm's training frame policy, when the export records it (None on older exports
        # and the stock path). Read by EuroVLProcessor.from_pretrained from config.json; kept here so
        # training_video_policy can tell a self-describing export from one that predates the fields.
        self.video_budget_merge_kernel_size = video_budget_merge_kernel_size
        self.video_min_pixels = video_min_pixels
        # CAP-T: the pool also sees each patch's change since the previous frame (build_video_pool
        # reads this flag; extra kt/vt weights in the export). False on every other export.
        self.video_pool_temporal = bool(video_pool_temporal)
        # Test-time frame override for eval experiments (more frames than training). Set only through
        # vLLM hf_overrides by the eval harness; never written by an export. See video_policy.py.
        self.eval_video_max_frames = eval_video_max_frames
        self.eval_video_fps = eval_video_fps
        self.eval_video_seq_length = eval_video_seq_length

        super().__init__(**kwargs)

    @property
    def vocab_size(self) -> int:
        """Expose the text backbone's vocabulary; vLLM reads this off the top-level config."""
        return self.text_config.vocab_size


def register() -> None:
    """Make ``AutoConfig.from_pretrained`` resolve ``model_type: euro_vl``. Idempotent."""
    try:
        AutoConfig.register("euro_vl", EuroVLConfig)
    except ValueError:
        # Already registered (re-import in the same interpreter); the existing entry is ours.
        pass
