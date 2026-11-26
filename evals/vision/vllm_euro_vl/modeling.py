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

"""vLLM model definition for EuroVL (``EuroVLForConditionalGeneration``).

EuroVL is MoonViT + a two-layer MLP connector + a text backbone, which is structurally what
vLLM already serves as Kimi-VL, and the Megatron->HF export names its weights
``vision_tower.*`` / ``multi_modal_projector.*`` / ``language_model.*`` -- the same module tree.
So the tower is vLLM's own ``MoonVitPretrainedModel`` and the backbone is loaded through
``init_vllm_registered_model``; ``AutoWeightsLoader`` then resolves the export unmodified.

Two things are genuinely ours:

* **The connector.** Kimi-VL's projector is ``pre_norm -> linear_1 -> GELU -> linear_2`` with
  the 2x2 merge reshaped inside it. EuroVL's is ``fc1 -> GELU -> fc2`` with no pre-norm, and
  the merge is flattened by the caller, so the layer and the call site both differ.
* **Positions.** EuroVL uses Qwen3-VL *interleaved* M-RoPE, and for video ``t_index`` stays 0
  (temporal order comes from timestamp text, not a t-axis increment), so positions come from
  the repository's own ``get_rope_index`` rather than any generic helper.

Video is served natively: one ``(frames, {"timestamps": [...]})`` item expands to the training
prompt, ``<{t} seconds><|vision_start|><video>*N<|vision_end|>`` per frame, and is encoded by
the repository's ``encode_video_frames``, i.e. the stock 2x2 merge or, for a checkpoint whose
config sets ``video_pool``, CornerAttentionPool over raw patches. The caller must pass the
frames and timestamps the training sampler would have produced (``decode_video_bytes``); the
frame-size policy is applied here, by the same processor training used.
"""

import functools
import logging
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Any, ClassVar, Literal

import torch
from torch import nn
from transformers import BatchFeature
from vllm.config import VllmConfig
from vllm.config.multimodal import BaseDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.models.interfaces import SupportsMRoPE, SupportsMultiModal, SupportsPP
from vllm.model_executor.models.moonvit import MoonVitPretrainedModel
from vllm.model_executor.models.utils import AutoWeightsLoader, init_vllm_registered_model, maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems, NestedTensors
from vllm.multimodal.parse import ImageProcessorItems, MultiModalDataItems, MultiModalDataParser
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.sequence import IntermediateTensors
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.tensor_schema import TensorSchema, TensorShape

from ._repo import (
    EuroVLProcessor,
    Qwen3EuroVLProcessor,
    build_video_pool,
    compute_moonvit_visual_tokens,
    encode_video_frames,
    format_timestamp,
    mrope_positions_and_delta,
    video_spatial_merge_size,
)
from .configuration import EuroVLConfig
from .video_policy import training_video_policy


logger = logging.getLogger(__name__)


# Dummy-profiling image size. MoonViT is native-resolution with an ``in_token_limit`` cap, so
# any image at or above the cap profiles the same peak; 1024x1024 sits at the cap.
_DUMMY_IMAGE_SIZE = 1024
# Dummy-profiling video frame size: large enough that every frame is downscaled to the per-frame
# cap, so a max_frames clip spends the whole video token budget.
_DUMMY_VIDEO_SIZE = (1280, 720)


def processor_class_for(config: EuroVLConfig):
    """Pick the processor matching the text backbone.

    Both EuroVL families share the MoonViT tower and the connector; only the backbone differs,
    and with it the vision placeholder strings. Qwen3 ships vision tokens in its base vocab
    (``<|image_pad|>`` 151655 / ``<|video_pad|>`` 151656) so the processor uses those directly,
    while EuroLLM appends its own ``<image>`` / ``<video>``. Using the wrong one expands the
    wrong marker, which misaligns the scatter rather than raising.
    """
    if config.text_config.model_type == "qwen3":
        return Qwen3EuroVLProcessor
    return EuroVLProcessor


@functools.lru_cache(maxsize=8)
def _cached_processor(processor_cls: type, model_dir: str, frozen_kwargs: tuple[tuple[str, object], ...]):
    """Load a processor once per (class, model dir, kwargs).

    vLLM asks for the processor once per image placeholder (``get_num_image_tokens``) plus once per
    request, and ``from_pretrained`` re-reads the tokenizer from disk each time (~0.7 s). Uncached, a
    16-frame video spent ~14 s per request on the CPU while the GPU idled -- 8x slower than Qwen3-VL,
    whose built-in processor vLLM already caches. The processor holds no per-request state.
    """
    return processor_cls.from_pretrained(model_dir, **dict(frozen_kwargs))


class EuroVLImagePixelInputs(TensorSchema):
    """Packed MoonViT patches plus the per-image grid.

    Dimensions:
        - np: total patches across every image in the batch
        - ps: patch size
        - ni: number of images
    """

    type: Literal["pixel_values"] = "pixel_values"

    pixel_values: Annotated[torch.Tensor | list[torch.Tensor], TensorShape("np", 3, "ps", "ps")]
    # (t, h, w) with t == 1; MoonViT is 2D, so t is dropped before encoding.
    image_grid_thw: Annotated[torch.Tensor, TensorShape("ni", 3)]


class EuroVLMultiModalProjector(nn.Module):
    """``fc1 -> GELU -> fc2`` over merged MoonViT tokens (4608 -> 2048 -> 2048)."""

    def __init__(self, config: EuroVLConfig, prefix: str = ""):
        super().__init__()
        self.fc1 = ReplicatedLinear(
            config.projector_input_dim,
            config.projector_output_dim,
            bias=True,
            prefix=maybe_prefix(prefix, "fc1"),
        )
        self.act = nn.GELU()
        self.fc2 = ReplicatedLinear(
            config.projector_output_dim,
            config.projector_output_dim,
            bias=True,
            prefix=maybe_prefix(prefix, "fc2"),
        )

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        """Project pre-merged patch features into the language hidden space."""
        hidden, _ = self.fc1(image_features)
        hidden, _ = self.fc2(self.act(hidden))
        return hidden


class EuroVLProcessingInfo(BaseProcessingInfo):
    """Tells vLLM how many placeholder tokens each image expands to."""

    def get_hf_config(self) -> EuroVLConfig:
        """Return the served EuroVL config."""
        return self.ctx.get_hf_config(EuroVLConfig)

    def get_hf_processor(self, **kwargs: object) -> EuroVLProcessor:
        """Build EuroVL's own processor instead of resolving ``AutoProcessor``.

        EuroVL is assembled in-repo rather than published, so no ``EuroVLProcessor`` is
        registered with transformers and the served directory carries no ``processor_config``.
        Constructing the repository's processor directly also guarantees serving preprocesses
        pixels exactly as training did -- the parity tests compare model outputs, so any
        divergence here would be invisible to them.
        """
        config = self.get_hf_config()
        processor_cls = processor_class_for(config)
        kwargs = {**training_video_policy(config), **kwargs}
        try:
            frozen = tuple(sorted(kwargs.items()))
            hash(frozen)
        except TypeError:  # an unhashable kwarg value: build uncached rather than guess a key
            return processor_cls.from_pretrained(self.ctx.model_config.model, **kwargs)
        return _cached_processor(processor_cls, self.ctx.model_config.model, frozen)

    def get_data_parser(self) -> MultiModalDataParser:
        """Require per-video metadata: the frame timestamps are part of the prompt."""
        return MultiModalDataParser(
            video_needs_metadata=True,
            expected_hidden_size=self._get_expected_hidden_size(),
            allow_missing_mm_embeddings=self.allow_missing_mm_embeddings,
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        """EuroVL trains on multi-image documents, so images are unbounded; one video per prompt."""
        return {"image": None, "video": 1}

    def get_video_merge_size(self) -> int:
        """Patches per token side on the video path: the pool window when pooled, else the merge."""
        config = self.get_hf_config()
        return video_spatial_merge_size(config, config.vision_config.merge_kernel_size[0])

    def get_video_prompt_ids(self, timestamps: Sequence[float], tokens_per_frame: int) -> list[int]:
        """Token ids of one expanded video: per frame ``<ts><|vision_start|><video>*N<|vision_end|>``.

        The same string ``EuroVLProcessor.__call__`` builds for training. Every timestamp but the
        first sits after ``<|vision_end|>``, a special token, so its ids do not depend on context.
        The first one follows the chat template's ``user\\n``, and a SentencePiece tokenizer
        (EuroLLM) encodes a string-initial ``<`` with its word-start marker (``▁<``, 4594) where
        the full prompt has a bare ``<`` (120155). So the block is tokenized after a ``\\n`` and the
        newline's own ids are stripped, which reproduces the in-prompt ids for both EuroLLM and
        Qwen3. A video placed after other text (not right after the role header) would need that
        text's last character as context instead; the prompt-parity test covers the template layout.
        """
        processor = self.get_hf_processor()
        block = processor.vision_start_token + processor.video_token * tokens_per_frame + processor.vision_end_token
        text = "".join(f"<{format_timestamp(float(ts), processor.timestamp_format)}>{block}" for ts in timestamps)
        tokenizer = processor.tokenizer
        context = tokenizer.encode("\n", add_special_tokens=False)
        ids = tokenizer.encode("\n" + text, add_special_tokens=False)
        if ids[: len(context)] != context:
            raise ValueError(f"newline context {context} is not a prefix of the encoded video block {ids[:8]}")
        return ids[len(context) :]

    def get_num_image_tokens(self, *, image_width: int, image_height: int) -> int:
        """Visual tokens MoonViT emits for one image.

        Delegates to the repository's ``compute_moonvit_visual_tokens`` rather than
        reimplementing the rescale/pad/merge arithmetic: the placeholder count must equal the
        projected feature count exactly or the scatter is silently misaligned, so there must be
        one implementation, not two.
        """
        image_processor = self.get_hf_processor().image_processor
        return compute_moonvit_visual_tokens((image_width, image_height), image_processor)


class EuroVLDummyInputsBuilder(BaseDummyInputsBuilder[EuroVLProcessingInfo]):
    """Synthetic inputs used for memory profiling."""

    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        """One full vision block per image and per video, matching the chat template."""
        config = self.info.get_hf_config()
        tokenizer = self.info.get_tokenizer()
        start = tokenizer.decode([config.vision_start_token_id])
        image = tokenizer.decode([config.image_token_id])
        video = tokenizer.decode([config.video_token_id])
        end = tokenizer.decode([config.vision_end_token_id])
        return f"{start}{image}{end}" * mm_counts.get("image", 0) + f"{start}{video}{end}" * mm_counts.get("video", 0)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions],
    ) -> MultiModalDataDict:
        """Images at the token-limit cap, which is where peak memory sits.

        The cap is read from the image processor rather than fixed at 1024 px: a model dir
        whose ``preprocessor_config.json`` raises ``in_token_limit`` (the resolution sweep uses
        8192 and 16384 patches) would otherwise be profiled at a quarter or a sixteenth of its
        real peak, and the KV-cache budget vLLM derives from that profile would be too large.
        """
        image_processor = self.info.get_hf_processor().image_processor
        in_token_limit = getattr(image_processor, "in_token_limit", None)
        patch_size = getattr(image_processor, "patch_size", 14)
        side = _DUMMY_IMAGE_SIZE
        if in_token_limit:
            # Side length that lands exactly on the cap, plus one patch so the rescale path is exercised.
            side = max(side, (math.isqrt(int(in_token_limit)) + 1) * patch_size)
        # Videos: max_frames frames, each downscaled to the per-frame cap, which spends the whole
        # seq_length-derived budget -- the most tokens and patches one clip can produce.
        video_processor = self.info.get_hf_processor().video_processor
        num_frames = int(video_processor.max_frames)
        width, height = _DUMMY_VIDEO_SIZE
        videos = self._get_dummy_videos(
            width=width,
            height=height,
            num_frames=num_frames,
            num_videos=mm_counts.get("video", 0),
            overrides=mm_options.get("video"),
        )
        return {
            "image": self._get_dummy_images(
                width=side,
                height=side,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            ),
            "video": [(frames, {"timestamps": [float(i) for i in range(len(frames))]}) for frames in videos],
        }


class EuroVLMultiModalProcessor(BaseMultiModalProcessor[EuroVLProcessingInfo]):
    """Expands each ``<image>`` marker into its image's worth of placeholder tokens."""

    def _get_hf_processor_text(self, mm_counts: Mapping[str, int]) -> str:
        return self.dummy_inputs.get_dummy_text(mm_counts)

    def _preprocess_hf_mm_data(
        self,
        mm_data: Mapping[str, object],
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> tuple[Mapping[str, object], Mapping[str, object]]:
        """Split each ``(frames, metadata)`` video into the processor's ``videos`` + ``video_metadata``.

        Only the per-frame ``timestamps`` are taken from the metadata, and they are required:
        they are part of the prompt, and a fallback (``frame / fps``) would put different
        timestamps in front of the frames than the training sampler did.
        """
        videos = mm_data.get("videos")
        if not videos:
            return mm_data, hf_processor_mm_kwargs
        frames_list, metadata_list = [], []
        for frames, metadata in videos:
            timestamps = (metadata or {}).get("timestamps")
            if timestamps is None:
                raise ValueError(
                    "EuroVL video items need metadata['timestamps'] (seconds, one per frame); sample "
                    "frames with the training sampler (MoonViTVideoProcessor.decode_video_bytes)"
                )
            if len(timestamps) != len(frames):
                raise ValueError(f"{len(timestamps)} timestamps for {len(frames)} frames")
            frames_list.append(frames)
            metadata_list.append({"timestamps": [float(t) for t in timestamps]})
        return {**mm_data, "videos": frames_list, "video_metadata": metadata_list}, hf_processor_mm_kwargs

    def _postprocess_hf_mm_data(
        self,
        mm_data: Mapping[str, object],
        hf_processor_mm_kwargs: Mapping[str, object],
        processed_data: BatchFeature,
    ) -> BatchFeature:
        """Carry each video's timestamps to ``_get_prompt_updates``, which rebuilds its prompt."""
        if "video_metadata" in mm_data:
            processed_data["timestamps"] = [md["timestamps"] for md in mm_data["video_metadata"]]
        return processed_data

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        """Pixels arrive as one packed tensor per modality; slice it by per-item patch count."""
        grid_thw = hf_inputs.get("image_grid_thw", torch.empty((0, 3)))
        video_grid_thw = hf_inputs.get("video_grid_thw", torch.empty((0, 3)))
        return dict(
            pixel_values=MultiModalFieldConfig.flat_from_sizes("image", grid_thw.prod(-1)),
            image_grid_thw=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
            pixel_values_videos=MultiModalFieldConfig.flat_from_sizes("video", video_grid_thw.prod(-1)),
            video_grid_thw=MultiModalFieldConfig.batched("video", keep_on_cpu=True),
            timestamps=MultiModalFieldConfig.batched("video", keep_on_cpu=True),
        )

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        """Expand ``<image>`` to its feature count, and each video block to its per-frame blocks.

        An image keeps the template's ``<|vision_start|>``/``<|vision_end|>`` and only its one
        ``<image>`` token is replaced. A video's whole ``<|vision_start|><video><|vision_end|>``
        block is replaced, as ``EuroVLProcessor`` does, and only its ``<video>`` tokens receive
        embeddings; the timestamps and per-frame start/end tokens stay text.
        """
        config = self.info.get_hf_config()
        image_token_id = config.image_token_id
        video_token_id = config.video_token_id
        video_merge = self.info.get_video_merge_size()

        def get_replacement(item_idx: int) -> list[int]:
            images = mm_items.get_items("image", ImageProcessorItems)
            size = images.get_image_size(item_idx)
            num_tokens = self.info.get_num_image_tokens(
                image_width=size.width,
                image_height=size.height,
            )
            return [image_token_id] * num_tokens

        def get_video_replacement(item_idx: int) -> PromptUpdateDetails:
            out_item = out_mm_kwargs["video"][item_idx]
            t, h, w = (int(x) for x in out_item["video_grid_thw"].data)
            timestamps = out_item["timestamps"].data
            if isinstance(timestamps, torch.Tensor):
                timestamps = timestamps.tolist()
            if len(timestamps) != t:
                raise ValueError(f"video {item_idx}: {len(timestamps)} timestamps for {t} frames")
            ids = self.info.get_video_prompt_ids(timestamps, (h // video_merge) * (w // video_merge))
            return PromptUpdateDetails.select_token_id(ids, video_token_id)

        return [
            PromptReplacement(
                modality="image",
                target=[image_token_id],
                replacement=get_replacement,
            ),
            PromptReplacement(
                modality="video",
                target=[config.vision_start_token_id, video_token_id, config.vision_end_token_id],
                replacement=get_video_replacement,
            ),
        ]


@MULTIMODAL_REGISTRY.register_processor(
    EuroVLMultiModalProcessor,
    info=EuroVLProcessingInfo,
    dummy_inputs=EuroVLDummyInputsBuilder,
)
class EuroVLForConditionalGeneration(nn.Module, SupportsMultiModal, SupportsMRoPE, SupportsPP):
    """MoonViT tower + MLP connector + text backbone, served under interleaved M-RoPE."""

    merge_by_field_config = True

    # Per-family markers, defaulting to the EuroLLM set. vLLM declares get_placeholder_str as a
    # classmethod so it cannot read the config, yet the two EuroVL families need different
    # markers while sharing one architecture string.
    #
    # Caveat, measured rather than assumed: __init__ runs in the EngineCore/worker process while
    # vLLM calls get_placeholder_str in the FRONTEND, so the frontend keeps this default even
    # when serving the Qwen3 family. That is currently harmless because every EuroVL model dir
    # ships a chat_template.jinja that loops over message.content, which makes vLLM pick the
    # "openai" content format, and on that path the return value is discarded
    # (vllm/entrypoints/chat_utils.py) -- the marker actually sent to the model comes from the
    # template, which is per-checkpoint and therefore always correct.
    #
    # It would become a silent-wrong bug under chat_template_content_format="string", or with a
    # string-format chat_template= override, where this value IS used. Do not rely on it being
    # right for the Qwen3 family.
    _placeholders: ClassVar[dict[str, str]] = {"image": "<image>", "video": "<video>"}

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        """The marker this checkpoint's chat template emits for each modality."""
        for key, token in cls._placeholders.items():
            if modality.startswith(key):
                return token
        raise ValueError(f"unsupported modality: {modality}")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config: EuroVLConfig = vllm_config.model_config.hf_config
        self.config = config
        self.multimodal_config = vllm_config.model_config.multimodal_config

        self.vision_tower = MoonVitPretrainedModel(
            config.vision_config,
            prefix=maybe_prefix(prefix, "vision_tower"),
        )
        self.multi_modal_projector = EuroVLMultiModalProjector(
            config,
            prefix=maybe_prefix(prefix, "multi_modal_projector"),
        )
        # Opt-in video pool, the repository's own module (same name as the HF and Megatron
        # models, so the export's video_pool.* weights load 1:1). None = stock 2x2 merge.
        self.video_pool = build_video_pool(config) if config.video_pool is not None else None
        # Backbone is selected from text_config, so the EuroLLM (llama) and Qwen3 oracle arms
        # share this file instead of needing two model classes.
        self.language_model = init_vllm_registered_model(
            vllm_config=vllm_config,
            hf_config=config.text_config,
            prefix=maybe_prefix(prefix, "language_model"),
        )
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors

        processor_cls = processor_class_for(config)
        type(self)._placeholders = {
            "image": processor_cls.image_token,
            "video": processor_cls.video_token,
        }

    # -- positions -----------------------------------------------------------------

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[Any],
    ) -> tuple[torch.Tensor, int]:
        """Build 3D ``(t, h, w)`` positions and the decode delta for one prompt."""
        # Sorted by placeholder offset: get_rope_index consumes image_grid_thw in prompt order,
        # so an unsorted list would silently pair each image with another image's grid.
        grids: dict[str, list[torch.Tensor]] = {"image": [], "video": []}
        for feature in sorted(mm_features, key=lambda f: f.mm_position.offset):
            if feature.modality not in grids:
                continue
            if feature.data is None:
                raise ValueError(
                    f"multimodal feature has no data; EuroVL needs {feature.modality}_grid_thw to place M-RoPE positions"
                )
            grids[feature.modality].append(feature.data[f"{feature.modality}_grid_thw"].data.reshape(3))

        merge = self.config.vision_config.merge_kernel_size[0]
        return mrope_positions_and_delta(
            torch.tensor(input_tokens, dtype=torch.long).unsqueeze(0),
            image_grid_thw=torch.stack(grids["image"]) if grids["image"] else None,
            video_grid_thw=torch.stack(grids["video"]) if grids["video"] else None,
            image_token_id=self.config.image_token_id,
            video_token_id=self.config.video_token_id,
            vision_start_token_id=self.config.vision_start_token_id,
            spatial_merge_size=merge,
            video_spatial_merge_size=video_spatial_merge_size(self.config, merge),
        )

    # -- vision --------------------------------------------------------------------

    def _parse_image_input(self, **kwargs: object) -> EuroVLImagePixelInputs | None:
        pixel_values = kwargs.pop("pixel_values", None)
        if pixel_values is None:
            return None
        return EuroVLImagePixelInputs(
            type="pixel_values",
            pixel_values=pixel_values,
            image_grid_thw=kwargs.pop("image_grid_thw"),
        )

    def _process_image_input(self, image_input: EuroVLImagePixelInputs) -> tuple[torch.Tensor, ...]:
        """Encode and project, mirroring the HF path's merge-flatten exactly."""
        grid_thw = image_input["image_grid_thw"]
        pixel_values = image_input["pixel_values"]

        vision_dtype = next(self.vision_tower.parameters()).dtype
        # MoonViT is 2D: drop the unit temporal dim, as the HF model does.
        features = self.vision_tower(pixel_values.to(vision_dtype), grid_thw[:, 1:])
        # MoonViT returns per-image [N_i, merge_area, hidden]; flatten the merge dim to 4608.
        features = torch.cat(features, dim=0).flatten(1)
        projected = self.multi_modal_projector(features)

        merge_area = math.prod(self.config.vision_config.merge_kernel_size)
        sizes = (grid_thw.prod(-1) // merge_area).tolist()
        return tuple(projected.split(sizes))

    def _process_video_input(
        self, pixel_values_videos: torch.Tensor, video_grid_thw: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Encode and project videos exactly as the HF model's ``get_video_features`` does."""
        # MoonViT is 2D: each video's (t, h, w) becomes t per-frame (h, w) rows.
        frame_hws = torch.repeat_interleave(video_grid_thw[:, 1:], video_grid_thw[:, 0], dim=0)
        vision_dtype = next(self.vision_tower.parameters()).dtype
        # The pooled path calls patch_embed/encoder directly, bypassing the gpu_sync_allowed block
        # inside MoonViT's forward that covers their grid reads; allow them here the same way.
        # A temporal pool (CAP-T) needs the video boundaries to compute frame-to-frame changes.
        # Passed only then, so the plugin keeps working with training code that predates CAP-T.
        extra = {}
        if getattr(self.video_pool, "temporal", False):
            extra["frames_per_video"] = video_grid_thw[:, 0]
        if os.environ.get("EUROVL_DEBUG_VIDEO_BATCH"):
            # Opt-in: shows whether one encoder call mixes several videos (the CAP-T boundary case).
            logger.warning(
                "video encoder call: %d videos, frames %s", len(video_grid_thw), video_grid_thw[:, 0].tolist()
            )
        with gpu_sync_allowed():
            features = encode_video_frames(
                self.vision_tower, pixel_values_videos.to(vision_dtype), frame_hws, self.video_pool, **extra
            )
        projected = self.multi_modal_projector(features)

        merge = video_spatial_merge_size(self.config, self.config.vision_config.merge_kernel_size[0])
        sizes = (video_grid_thw.prod(-1) // (merge * merge)).tolist()
        return tuple(projected.split(sizes))

    def embed_multimodal(self, **kwargs: object) -> NestedTensors | None:
        """Projected vision embeddings for this batch, or None when it is text-only.

        Modalities are returned in the order their keys arrive, which is how vLLM groups them
        (cf. ``qwen3_vl.py``), images and videos each in item order.
        """
        embeddings: list[torch.Tensor] = []
        for key in list(kwargs):
            if key == "pixel_values":
                image_input = self._parse_image_input(**kwargs)
                embeddings.extend(self._process_image_input(image_input))
            elif key == "pixel_values_videos":
                embeddings.extend(self._process_video_input(kwargs["pixel_values_videos"], kwargs["video_grid_thw"]))
        return tuple(embeddings) if embeddings else None

    # -- language ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> IntermediateTensors | torch.Tensor:
        """Delegate to the text backbone; vision is already scattered into ``inputs_embeds``."""
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        """Project hidden states to vocabulary logits."""
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        """Load the export as-is; its names already match this module tree.

        A pooled config whose export lacks ``video_pool.*`` must not serve: the pool would run
        at its init (identity-like value/output projections) and still produce plausible text.
        """
        loaded = AutoWeightsLoader(self).load_weights(weights)
        if self.video_pool is not None:
            expected = {f"video_pool.{name}" for name, _ in self.video_pool.named_parameters()}
            missing = expected - set(loaded)
            if missing:
                raise ValueError(
                    f"config sets video_pool={self.config.video_pool!r} but the export lacks {sorted(missing)}"
                )
        return loaded
