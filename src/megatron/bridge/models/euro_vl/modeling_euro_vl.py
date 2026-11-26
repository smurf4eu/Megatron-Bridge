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

import logging
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn as nn
from megatron.core.tensor_parallel.mappings import scatter_to_sequence_parallel_region
from megatron.core.transformer.module import MegatronModule
from torch import Tensor

from megatron.bridge.models.euro_vl.moonvit.modeling_moonvit import MoonVitPretrainedModel
from megatron.bridge.models.euro_vl.video_pool import (
    build_video_pool,
    check_video_pool_flags,
    encode_video_frames,
    video_spatial_merge_size,
)
from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.bridge.utils.common_utils import (
    hook_hf_module_setattr_for_tp_grad_sync,
    slice_batch_for_context_parallel,
)


logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from megatron.core.packed_seq_params import PackedSeqParams


class EuroVLProjector(nn.Module):
    """Two-layer MLP projector mapping MoonViT patch tokens to EuroLLM hidden space.

    Input:  [N, projector_input_dim]  — merged patch tokens from MoonViT
    Output: [N, projector_output_dim] — tokens in EuroLLM embedding space
    """

    def __init__(self, *, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, output_dim, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(output_dim, output_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def vision_participation_term(
    vision_tower: nn.Module,
    projector: nn.Module,
    *,
    patch_size: int,
    merge_kernel_size: int | tuple[int, int] | list[int],
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """Run the vision tower and projector on a tiny blank image and return ``0 * sum(output)``.

    A training micro-batch with no images and no video would otherwise skip both modules. With
    DP communication overlap that is a deadlock: ``overlap_param_gather`` issues each bucket's
    parameter all-gather when a module first runs in the forward, and ``overlap_grad_reduce``
    issues each bucket's gradient reduce-scatter once every parameter in it has a gradient, so a
    rank that skipped the vision tower issues a different sequence of collectives than its
    data-parallel peers (16-node 9B probe, job 2993513, 2026-11-19). Adding this term to the
    embeddings makes every rank run the same modules in the same order, and gives every vision
    parameter an exact zero gradient, so the training math is unchanged.

    Args:
        vision_tower: The MoonViT tower, called as ``vision_tower(pixel_values, grid_hws)``.
        projector: The vision-to-LLM projector.
        patch_size: Pixel side of one patch (MoonViT: 14).
        merge_kernel_size: Patches merged per output token, ``(h, w)`` or one int for both sides;
            the blank image is exactly one merged token.
        dtype: Vision dtype for the blank pixels.
        device: Device of the micro-batch.

    Returns:
        A zero scalar tensor connected to every vision-tower and projector parameter.
    """
    if isinstance(merge_kernel_size, int):
        kh = kw = merge_kernel_size
    else:
        kh, kw = int(merge_kernel_size[0]), int(merge_kernel_size[1])
    pixel_values = torch.zeros(kh * kw, 3, patch_size, patch_size, dtype=dtype, device=device)
    grid_hws = torch.tensor([[kh, kw]], dtype=torch.long, device=device)
    features = torch.cat(vision_tower(pixel_values, grid_hws), dim=0).flatten(1)
    return projector(features).sum() * 0.0


class EuroVLModel(MegatronModule):
    """EuroVL: MoonViT (HF) + MLP projector + EuroLLM (Megatron-Core GPT).

    Architecture overview:
    - Vision tower:   MoonVitPretrainedModel loaded via AutoModel
    - Projector:      EuroVLProjector  (4608 → 2048)
    - Language model: Megatron GPT decoder (EuroLLM-1.7B)

    MoonViT outputs List[Tensor[N_i, 4*hidden_size]] after its internal patch merger
    (merge_kernel_size=[2,2], hidden_size=1152 → 4608 per merged token).  Each N_i
    depends on the input image resolution, enabling native-resolution encoding.
    """

    def __init__(
        self,
        config: GPTModelProvider,
        pre_process: bool = True,
        post_process: bool = True,
        vp_stage: Optional[int] = None,
    ) -> None:
        super().__init__(config=config)
        self.pre_process = pre_process
        self.post_process = post_process
        self._vision_dtype = config.params_dtype

        if pre_process:
            # Build the vendored MoonViT vision tower from the in-repo config object
            # (no AutoConfig/AutoModel, no trust_remote_code). Force flash-attn varlen
            # (cu_seqlens, O(N) per image) — HF otherwise auto-selects the sdpa path, which
            # materializes a dense [N, N] patch mask (O(N^2)) and OOMs at long packed lengths.
            config.vision_config._attn_implementation = "flash_attention_2"
            self.vision_tower = MoonVitPretrainedModel(config.vision_config).to(config.params_dtype)
            hook_hf_module_setattr_for_tp_grad_sync(self.vision_tower)

            self.multi_modal_projector = EuroVLProjector(
                input_dim=config.projector_input_dim,
                output_dim=config.projector_output_dim,
            )
            hook_hf_module_setattr_for_tp_grad_sync(self.multi_modal_projector)

            # Opt-in video pooling. Only built when enabled, so a model without it has exactly
            # the parameter set (and checkpoint layout) it always had.
            check_video_pool_flags(config)
            video_pool = getattr(config, "video_pool", None)
            if video_pool is not None:
                self.video_pool = build_video_pool(config)
                hook_hf_module_setattr_for_tp_grad_sync(self.video_pool)

        self.language_model = config.provide_language_model(
            pre_process=pre_process, post_process=post_process, vp_stage=vp_stage
        )
        self.share_embeddings_and_output_weights = config.share_embeddings_and_output_weights
        self.shared_embedding_or_output_weight = self.language_model.shared_embedding_or_output_weight

    def set_input_tensor(self, input_tensor) -> None:
        """Pass pipeline-parallel input tensor to the language model."""
        self.language_model.set_input_tensor(input_tensor)

    def freeze(
        self,
        *,
        freeze_language_model: bool,
        freeze_vision_model: bool,
        freeze_vision_projection: bool,
    ) -> None:
        """Set requires_grad=False on selected sub-modules."""
        if freeze_language_model and hasattr(self, "language_model"):
            for p in self.language_model.parameters():
                p.requires_grad = False
        if freeze_vision_model and hasattr(self, "vision_tower"):
            for p in self.vision_tower.parameters():
                p.requires_grad = False
        if freeze_vision_projection and hasattr(self, "multi_modal_projector"):
            for p in self.multi_modal_projector.parameters():
                p.requires_grad = False
            # The video pool sits between the (frozen or not) tower and the projector; it is
            # connector-side, so it follows the projector's freeze flag.
            if hasattr(self, "video_pool"):
                for p in self.video_pool.parameters():
                    p.requires_grad = False

    def _compute_bidirectional_attention_mask(self, input_ids: torch.Tensor) -> Optional[torch.Tensor]:
        """Build a causal mask with bidirectional attention within each vision block.

        A vision block spans from ``<|vision_start|>`` to ``<|vision_end|>`` inclusive,
        covering the delimiter tokens and all ``<image>`` placeholders between them.
        All positions within the same vision block attend to each other bidirectionally;
        all other positions follow standard causal masking.

        Only used when config.use_bidirectional_image_attention=True.  Default is pure
        causal (attention_mask=None), which lets Megatron Core handle masking normally.

        @TODO: Verify attention mask sign convention against Megatron Core's expectation
               (True = blocked vs True = allowed) before enabling this code path.
        """
        if not self.pre_process:
            return None
        batch_size, seq_len = input_ids.shape
        causal_mask = torch.tril(torch.ones((batch_size, 1, seq_len, seq_len), device=input_ids.device))

        # Assign a unique block index to every token inside a vision block
        # (<|vision_start|>, <image>*N, <|vision_end|>).  Tokens outside any
        # vision block get block_idx=0 and are excluded from bidirectional attention.
        vision_start = input_ids == self.config.vision_start_token_id
        vision_end = input_ids == self.config.vision_end_token_id
        # Cumulative count of opened blocks minus closed blocks gives in-block flag.
        opened = torch.cumsum(vision_start, dim=-1)
        closed = torch.cumsum(
            vision_end.roll(1, dims=-1).masked_fill(torch.arange(seq_len, device=input_ids.device) == 0, False), dim=-1
        )
        in_block = (opened - closed) > 0
        # Use opened as block ID (unique per vision block).
        block_idx = opened * in_block  # 0 outside blocks, ≥1 inside

        bidirectional = torch.logical_and(
            block_idx[:, None, :] == block_idx.unsqueeze(-1),
            block_idx.unsqueeze(-1) > 0,
        )
        return ~torch.logical_or(causal_mask, bidirectional.unsqueeze(1))

    def _build_branch_mask(
        self,
        subsegment_ids: Optional[torch.Tensor],
        packed_seq_params: Optional["PackedSeqParams"],
    ):
        """Build the message-tree ``BlockMask`` for this batch, or ``None``.

        Returns ``None`` -- keeping today's TE fused kernel -- when the feature is off, when the
        batch carries no ``subsegment_ids``, or when the pack happens to contain no branches.

        Args:
            subsegment_ids: ``[1, seq_len]`` ids from the task encoder, or ``None``.
            packed_seq_params: THD metadata of this batch.

        Returns:
            A FlexAttention ``BlockMask``, or ``None``.
        """
        if not getattr(self.config, "message_tree_attention", False):
            return None
        from megatron.bridge.models.euro_vl.branch_attention import (
            BranchIsolatedDotProductAttention,
            build_branch_block_mask,
            has_message_tree,
        )

        if not has_message_tree(subsegment_ids):
            return None
        # Fail loudly if nothing would consume the mask (e.g. a provider that builds the language
        # model without the core_attention patch): otherwise branches would silently see each other
        # while the run claims they are isolated. Checked once per model.
        if not getattr(self, "_branch_attention_checked", False):
            if not any(isinstance(m, BranchIsolatedDotProductAttention) for m in self.language_model.modules()):
                raise RuntimeError(
                    "message_tree_attention=True but the language model has no BranchIsolatedDotProductAttention "
                    "layers; this provider does not support branch isolation."
                )
            self._branch_attention_checked = True
        if packed_seq_params is None:
            raise ValueError("message-tree batches must be packed (THD); got no packed_seq_params")
        return build_branch_block_mask(subsegment_ids, packed_seq_params.cu_seqlens_q)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        runtime_gather_output: Optional[bool] = None,
        packed_seq_params: Optional["PackedSeqParams"] = None,
        *,
        loss_mask: Optional[Tensor] = None,
        subsegment_ids: Optional[torch.Tensor] = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Forward pass combining MoonViT vision encoding with EuroLLM language model.

        Args:
            input_ids: Token ids, shape [B, T].  Must contain image_token_id placeholders.
            pixel_values: Packed pixel patches for MoonViT, shape [total_patches, C, H, W].
            image_grid_thw: Per-image grid dimensions, shape [num_images, 3] (t, height, width
                in patches). MoonViT is 2D-only so t=1; the temporal dim is stripped before the
                vision tower. Kept in the codebase-wide ``image_grid_thw`` form for the shared
                FLOPs counter.
            pixel_values_videos: Packed video-frame patches for MoonViT, shape
                [total_patches, C, H, W]. Frames are packed exactly like images.
            video_grid_thw: Per-video grid dimensions, shape [num_videos, 3] (t, height, width),
                where t = number of frames. MoonViT is per-frame 2D, so this is expanded to
                per-frame (h, w) grids before the vision tower and scattered into
                ``video_token_id`` positions.
            labels: Shifted token ids for cross-entropy loss.
            loss_mask: Boolean mask selecting positions that contribute to the loss.

        Returns:
            Tuple of (model_output, loss_mask) where loss_mask may be CP-sliced.
        """
        if self.pre_process:
            # All vision encoding (images, video, or the blank image below) runs BEFORE the
            # embedding lookup, so every micro-batch first touches the modules in the same order
            # and in their registration order (vision tower, projector, language model). With DP
            # param-gather overlap each bucket's all-gather is issued when its module first runs,
            # so that order must not depend on what a micro-batch contains. Results are identical
            # to scattering each feature set right after it is computed.
            projected = None
            if pixel_values is not None and image_grid_thw is not None:
                pixel_values = pixel_values.to(self._vision_dtype)
                # MoonViT is 2D-only: drop the (unit) temporal dim -> [num_images, 2] (h, w).
                grid_hws = image_grid_thw[:, 1:]
                image_features = self.vision_tower(pixel_values, grid_hws)
                # MoonViT returns List[Tensor[N_i, merge_k*merge_k, hidden]] — flatten merge dim.
                all_image_features = torch.cat(image_features, dim=0).flatten(1)
                projected = self.multi_modal_projector(all_image_features)

            projected_videos = None
            if pixel_values_videos is not None and video_grid_thw is not None:
                pixel_values_videos = pixel_values_videos.to(self._vision_dtype)
                # video_grid_thw is [num_videos, (t, h, w)] with t = #frames. MoonViT is
                # per-frame 2D and the video processor packs frames exactly like images, so
                # expand to per-frame (h, w): t rows of (h, w) per video, in temporal order.
                frame_hws = torch.repeat_interleave(video_grid_thw[:, 1:], video_grid_thw[:, 0], dim=0)
                all_video_features = encode_video_frames(
                    self.vision_tower,
                    pixel_values_videos,
                    frame_hws,
                    getattr(self, "video_pool", None),
                    recompute_blocks=getattr(self.config, "video_pool_recompute_blocks", None),
                    frames_per_video=video_grid_thw[:, 0],
                )
                projected_videos = self.multi_modal_projector(all_video_features)

            # Text-only training micro-batch: keep the vision modules in the graph (see
            # vision_participation_term). Not needed in eval, where training disables the DDP
            # forward pre-hooks and no gradients flow. The optional video pool is NOT covered: a
            # micro-batch without video skips it, so DP overlap is unsupported with a video pool.
            zero_vision = None
            if projected is None and projected_videos is None and self.training and torch.is_grad_enabled():
                device = input_ids.device if input_ids is not None else inputs_embeds.device
                zero_vision = vision_participation_term(
                    self.vision_tower,
                    self.multi_modal_projector,
                    patch_size=int(self.config.vision_config.patch_size),
                    merge_kernel_size=self.config.vision_config.merge_kernel_size,
                    dtype=self._vision_dtype,
                    device=device,
                )

            if inputs_embeds is None:
                inputs_embeds = self.language_model.embedding(
                    input_ids=input_ids, position_ids=None
                )  # [decoder_seq_len, b, h_language]

                inputs_embeds = inputs_embeds.transpose(1, 0).contiguous()  # [b, decoder_seq_len, h_language]

            if zero_vision is not None:
                inputs_embeds = inputs_embeds + zero_vision.to(inputs_embeds.dtype)

            for token_id, features in (
                (self.config.image_token_id, projected),
                (self.config.video_token_id, projected_videos),
            ):
                if features is None:
                    continue
                special_mask = (input_ids == token_id).unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
                inputs_embeds = inputs_embeds.masked_scatter(special_mask, features.to(inputs_embeds.dtype))

            inputs_embeds = inputs_embeds.transpose(0, 1).contiguous()

        if self.config.use_bidirectional_image_attention and input_ids is not None:
            attention_mask = self._compute_bidirectional_attention_mask(input_ids)
        else:
            attention_mask = None

        # Message-tree branch isolation: build the FlexAttention BlockMask once per micro-batch and
        # attach it to this micro-batch's packed_seq_params, which reaches every layer's
        # core_attention (and, unlike `attention_mask`, survives activation recompute). Packs
        # without branches get no mask and keep the TE fused kernel. See branch_attention.py.
        if subsegment_ids is not None and input_ids is not None and subsegment_ids.shape[-1] != input_ids.shape[-1]:
            raise ValueError(f"subsegment_ids length {subsegment_ids.shape[-1]} != token length {input_ids.shape[-1]}")
        branch_mask = self._build_branch_mask(subsegment_ids, packed_seq_params)
        if packed_seq_params is not None and getattr(self.config, "message_tree_attention", False):
            from megatron.bridge.models.euro_vl.branch_attention import attach_branch_mask

            # Always (re)set, None included: a mask must never outlive the micro-batch it was
            # built for, even if a caller reuses the same PackedSeqParams object.
            attach_branch_mask(packed_seq_params, branch_mask)

        inputs_embeds, labels, loss_mask, position_ids, attention_mask = slice_batch_for_context_parallel(
            inputs_embeds=inputs_embeds,
            labels=labels,
            loss_mask=loss_mask,
            position_ids=position_ids,
            attention_mask=attention_mask,
            packed_seq_params=packed_seq_params,
            pg_collection=self.config._pg_collection,
        )

        if self.config.sequence_parallel and inputs_embeds is not None:
            inputs_embeds = scatter_to_sequence_parallel_region(inputs_embeds)

        outputs = self.language_model.forward(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            decoder_input=inputs_embeds,
            labels=labels,
            loss_mask=loss_mask,
            runtime_gather_output=runtime_gather_output,
            packed_seq_params=packed_seq_params,
        )
        return outputs, loss_mask


class Qwen3EuroVLModel(EuroVLModel):
    """EuroVL vision path (MoonViT + projector) on a Qwen3-VL interleaved-M-RoPE LLM backbone.

    Validation / oracle variant (see ``current.md``): reuses :class:`EuroVLModel`'s vision
    integration and Qwen3-VL's proven interleaved-M-RoPE GPT (``Qwen3VLGPTModel``, built by
    :meth:`Qwen3EuroVLModelProvider.provide_language_model`) as the language model. Only ``forward``
    differs from :class:`EuroVLModel`: it computes 3D ``[3, B, S]`` ``(t, h, w)`` position ids via
    :func:`get_rope_index` (resetting per packed sub-sequence) and feeds them to the M-RoPE LLM,
    which a stock 1D ``GPTModel`` cannot consume. Deepstack is left off (``Qwen3VLGPTModel``
    defaults ``deepstack_visual_embeds`` to ``None``).

    TODO(P4): validate CP>1 with 3D position ids (``slice_batch_for_context_parallel`` currently
    assumed CP=1).
    """

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        runtime_gather_output: Optional[bool] = None,
        packed_seq_params: Optional["PackedSeqParams"] = None,
        *,
        loss_mask: Optional[Tensor] = None,
        subsegment_ids: Optional[torch.Tensor] = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Compute 3D M-RoPE position ids, then run the shared EuroVL forward.

        Overrides any 1D ``position_ids`` from the step: M-RoPE positions are derived from the
        token stream + ``image_grid_thw`` / ``video_grid_thw`` (each video row's t frames are
        laid out as per-frame blocks inside ``get_rope_index``), resetting per packed
        sub-sequence (``cu_seqlens``).
        """
        from megatron.bridge.models.euro_vl.rope import get_rope_index

        cu_seqlens = getattr(packed_seq_params, "cu_seqlens_q", None) if packed_seq_params is not None else None
        # Per-branch position reset and branch-isolated attention must switch together: resetting
        # positions while branches can still attend to each other would give two visible tokens
        # the same position. With the flag off, tree samples keep continuous positions and plain
        # causal attention, i.e. they train as an ordinary multi-turn conversation.
        tree_ids = subsegment_ids if getattr(self.config, "message_tree_attention", False) else None
        # MoonViT spatial merge factor (merge_kernel_size=[2,2] -> 2).
        merge_cfg = getattr(self.config.vision_config, "merge_kernel_size", 2)
        spatial_merge_size = merge_cfg[0] if isinstance(merge_cfg, (list, tuple)) else merge_cfg
        position_ids = get_rope_index(
            input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            cu_seqlens=cu_seqlens,
            subsegment_ids=tree_ids,
            spatial_merge_size=spatial_merge_size,
            video_spatial_merge_size=video_spatial_merge_size(self.config, spatial_merge_size),
            image_token_id=self.config.image_token_id,
            video_token_id=self.config.video_token_id,
            vision_start_token_id=self.config.vision_start_token_id,
        )
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            labels=labels,
            runtime_gather_output=runtime_gather_output,
            packed_seq_params=packed_seq_params,
            loss_mask=loss_mask,
            subsegment_ids=subsegment_ids,
        )
