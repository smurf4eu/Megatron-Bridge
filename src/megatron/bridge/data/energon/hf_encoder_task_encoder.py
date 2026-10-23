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

"""Generic HF-encoder VLM task encoder for Energon dataloading.

Works with any HF processor that handles tokenization + vision preprocessing
in a single ``processor()`` call (e.g. Gemma3-VL, Ministral3, GLM-4.5V).
"""

import dataclasses
import functools
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from megatron.energon import Batch, DefaultTaskEncoder, SkipSample, WorkerConfig
from megatron.energon.task_encoder.base import stateless

from megatron.bridge.data.energon.task_encoder_utils import (
    IGNORE_INDEX,
    ChatMLSample,
    _images_to_pil,
    _videos_to_pil,
    cook_chatml_sample,
    find_pattern_indices,
    get_ltor_masks_and_position_ids,
)
from megatron.bridge.training.utils.visual_inputs import GenericVisualInputs


logger = logging.getLogger(__name__)


def stateless_restore_seeds(fn):
    """Mark ``encode_sample`` stateless for energon, reseeding the global RNGs per sample inside a loader.

    A resumed packed run re-encodes each worker's packing buffer from restore keys, which energon
    allows only for a stateless ``encode_sample``. Energon's ``stateless(restore_seeds=True)`` also
    seeds the global RNGs from the worker seed and sample index, so a re-encoded sample comes out
    identical -- but it needs an active energon worker config. Outside a loader (unit tests, offline
    scripts calling ``encode_sample`` directly) the function runs unseeded, exactly as before.
    """
    seeded = stateless(fn, restore_seeds=True)

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        if WorkerConfig.active_worker_config is None:
            return fn(self, *args, **kwargs)
        return seeded(self, *args, **kwargs)

    wrapper.__stateless__ = True
    return wrapper


@dataclass
class HFEncoderTaskSample:
    """Encoded sample for a generic HF-encoder VLM."""

    __key__: str
    __subflavors__: Dict
    input_ids: torch.Tensor  # [seq_len]
    labels: torch.Tensor  # [seq_len]
    loss_mask: torch.Tensor  # [seq_len]
    visual_tensors: Dict[str, torch.Tensor] = field(default_factory=dict)
    # The input sample's energon restore key, extended by energon as the sample moves through the
    # pipeline. A resumed packed run rebuilds each worker's packing buffer from these keys; without
    # the field energon records None and the restore fails in the loader workers.
    __restore_key__: Tuple = ()


@dataclass
class HFEncoderTaskBatch(Batch):
    """Batched format for a generic HF-encoder VLM."""

    __keys__: List[str] = field(default_factory=list)
    __subflavors__: List[Dict] = field(default_factory=list)
    input_ids: torch.Tensor = field(default_factory=lambda: torch.empty(0))  # [B, seq_len]
    labels: torch.Tensor = field(default_factory=lambda: torch.empty(0))  # [B, seq_len]
    loss_mask: torch.Tensor = field(default_factory=lambda: torch.empty(0))  # [B, seq_len]
    attention_mask: torch.Tensor = field(default_factory=lambda: torch.empty(0))  # [B, 1, seq_len, seq_len]
    position_ids: torch.Tensor = field(default_factory=lambda: torch.empty(0))  # [B, seq_len]
    visual_tensors: Dict[str, Optional[torch.Tensor]] = field(default_factory=dict)


class HFEncoderVLMTaskEncoder(DefaultTaskEncoder[ChatMLSample, HFEncoderTaskSample, HFEncoderTaskBatch, dict]):
    """Task encoder for HF-encoder VLMs that rely on ``processor()`` for tokenization + vision.

    Args:
        processor: HF ``AutoProcessor`` instance. Must support ``apply_chat_template``
            and ``__call__(text=..., images=..., ...)`` returning ``input_ids`` and
            visual tensor keys.
        seq_length: Maximum sequence length (tokens are truncated to this).
        visual_keys: Which keys from the processor output to capture as visual
            tensors (e.g. ``("pixel_values",)`` for Gemma3-VL / Ministral3,
            ``("pixel_values", "pixel_values_videos", "image_grid_thw",
            "video_grid_thw")`` for GLM-4.5V).
        min_pixels: Optional min pixel constraint forwarded to the processor.
        max_pixels: Optional max pixel constraint forwarded to the processor.
        skip_on_truncation: When True, raise ``SkipSample`` instead of truncating any sample
            whose natural length exceeds ``seq_length``. Off by default (existing behavior:
            truncate and warn); ``EuroVLTaskEncoder`` opts in.
        min_answer_tokens_after_trim: Only with ``skip_on_truncation``. When set, an overflowing
            sample whose cut falls inside its FINAL assistant answer is truncated instead of
            skipped, provided at least this many answer tokens survive. The closing template
            tokens (``<|im_end|>``...) go with the cut, so the model never learns to stop
            mid-answer. ``None`` (default) keeps plain skip-on-overflow.
    """

    def __init__(
        self,
        processor,
        seq_length: int = 4096,
        visual_keys: Sequence[str] = ("pixel_values",),
        min_pixels: Optional[int] = None,
        max_pixels: Optional[int] = None,
        skip_on_truncation: bool = False,
        min_answer_tokens_after_trim: int | None = None,
    ):
        super().__init__()
        if min_answer_tokens_after_trim is not None:
            if not skip_on_truncation:
                raise ValueError(
                    "min_answer_tokens_after_trim only applies with skip_on_truncation=True "
                    "(without it every overflowing sample is truncated anyway)"
                )
            if min_answer_tokens_after_trim <= 0:
                raise ValueError(f"min_answer_tokens_after_trim must be positive, got {min_answer_tokens_after_trim}")
        self.processor = processor
        self.seq_length = seq_length
        self.visual_keys: Tuple[str, ...] = tuple(visual_keys)
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        # When True, any sample whose natural (pre-truncation) length exceeds seq_length raises
        # SkipSample instead of truncating -- truncating risks cutting off the answer itself, and
        # with packing another real sample fills the slot anyway, so skipping costs nothing. Off
        # by default so existing HF-encoder VLMs (Gemma3-VL, Ministral3, GLM-4.5V) keep their
        # current truncate-and-warn behavior; EuroVLTaskEncoder opts in.
        self.skip_on_truncation = skip_on_truncation
        # Exception to skip_on_truncation: when the overflow lies inside the final answer, cut the
        # answer's tail instead of dropping the sample. Every kept token is still the true next
        # token given the full, untouched video + question, so this never teaches anything false
        # (unlike trimming the question, which can drop the option the answer refers to). A
        # 2026-09 census found ~7% of 8K overflow is of this kind, all in long-answer datasets
        # (dense captions, document conversions); the rest overflows on the input side.
        self.min_answer_tokens_after_trim = min_answer_tokens_after_trim

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def _tokenizer(self):
        """Return the underlying tokenizer from the processor."""
        return getattr(self.processor, "tokenizer", self.processor)

    @property
    def _pad_token_id(self) -> int:
        return self._tokenizer.pad_token_id

    @property
    def _eos_token_id(self) -> int:
        return self._tokenizer.eos_token_id

    @property
    def _image_token_id(self) -> Optional[int]:
        """Resolve image token ID from the processor, or ``None`` if unavailable."""
        if hasattr(self.processor, "image_token_id"):
            return self.processor.image_token_id
        image_token = getattr(self.processor, "image_token", None)
        if image_token is not None:
            return self._tokenizer.convert_tokens_to_ids(image_token)
        return None

    @property
    def _video_token_id(self) -> Optional[int]:
        """Resolve video token ID from the processor, or ``None`` if unavailable."""
        if hasattr(self.processor, "video_token_id"):
            return self.processor.video_token_id
        video_token = getattr(self.processor, "video_token", None)
        if video_token is not None:
            return self._tokenizer.convert_tokens_to_ids(video_token)
        return None

    @staticmethod
    def _find_contiguous_blocks(arr: np.ndarray, value: int) -> List[Tuple[int, int]]:
        """Return ``[(start, end), ...]`` for each contiguous run of *value* in *arr*."""
        mask = arr == value
        blocks: List[Tuple[int, int]] = []
        i, n = 0, len(mask)
        while i < n:
            if mask[i]:
                start = i
                while i < n and mask[i]:
                    i += 1
                blocks.append((start, i))
            else:
                i += 1
        return blocks

    def _build_loss_mask(self, input_ids_np: np.ndarray, conversation: List[Dict]) -> np.ndarray:
        """Per-token 0/1 mask over ``input_ids_np`` marking assistant-answer tokens.

        Runs on the full, untruncated sequence. The default searches each assistant answer's
        standalone tokenization; override it when a tokenizer renders answers differently in
        context (e.g. SentencePiece dropping the leading ``▁`` after a newline).

        Args:
            input_ids_np: Token ids of the whole rendered conversation.
            conversation: The normalized conversation (assistant turns carry string content).

        Returns:
            A float32 array of the same length, 1.0 on supervised tokens.
        """
        loss_mask_np = np.zeros(len(input_ids_np), dtype=np.float32)
        search_start = 0
        for turn in conversation:
            if turn["role"] == "assistant":
                answer_tokens = self._tokenizer.encode(turn["content"], add_special_tokens=False)
                ans_start, ans_end = find_pattern_indices(input_ids_np, answer_tokens, search_start)
                if ans_start >= 0:
                    loss_mask_np[ans_start:ans_end] = 1.0
                    search_start = ans_end
        return loss_mask_np

    @staticmethod
    def _final_answer_span(loss_mask_np: np.ndarray) -> Tuple[int, int]:
        """``(start, end)`` of the last contiguous run of supervised tokens, i.e. the final answer.

        Returns ``(-1, -1)`` when nothing is supervised, which makes the trim rule skip.
        """
        supervised = np.flatnonzero(loss_mask_np > 0)
        if supervised.size == 0:
            return (-1, -1)
        end = int(supervised[-1]) + 1
        start = end - 1
        while start > 0 and loss_mask_np[start - 1] > 0:
            start -= 1
        return (start, end)

    @staticmethod
    def _kept_final_answer_tokens(final_answer_span: Tuple[int, int], max_len: int) -> int:
        """Answer tokens that survive truncating at ``max_len``, or 0 if trimming is not allowed.

        Returns 0 -- i.e. "skip" -- when the final answer was not located, or when the cut would
        start before it (reaching into the question or the media, which the trim never touches).
        A cut that lands after the answer removes only closing template tokens and keeps the
        whole answer.
        """
        start, end = final_answer_span
        if start < 0 or max_len <= start:
            return 0
        return min(max_len, end) - start

    # ------------------------------------------------------------------
    # encode_sample
    # ------------------------------------------------------------------

    @staticmethod
    def _structure_media_placeholders(conversation: List[Dict], has_images: bool, has_videos: bool) -> None:
        """Replace ``<image>``/``<video>`` in string turn contents with structured content items.

        Mutates ``conversation`` in place so ``apply_chat_template`` inserts the model-specific
        vision tokens. Both markers are handled in one ordered split so a turn may interleave
        images and videos; markers with no matching media are left as plain text.
        """
        if not (has_images or has_videos):
            return
        for turn in conversation:
            text = turn["content"]
            if not isinstance(text, str):
                continue  # already structured content
            if not (("<image>" in text and has_images) or ("<video>" in text and has_videos)):
                continue
            content_parts: list = []
            for part in re.split(r"(<image>|<video>)", text):
                if part == "<image>" and has_images:
                    content_parts.append({"type": "image"})
                elif part == "<video>" and has_videos:
                    content_parts.append({"type": "video"})
                elif part.strip():
                    content_parts.append({"type": "text", "text": part.strip()})
            turn["content"] = content_parts

    def _run_processor(self, prompt_text: str, images_pil, videos_pil, video_metadata=None) -> Dict[str, Any]:
        """Jointly tokenize ``prompt_text`` and preprocess its images/videos with the HF processor."""
        proc_kwargs = {"text": prompt_text, "return_tensors": "pt"}
        if images_pil is not None:
            proc_kwargs["images"] = images_pil
        if videos_pil is not None:
            proc_kwargs["videos"] = videos_pil
        if self.min_pixels is not None:
            proc_kwargs["min_pixels"] = self.min_pixels
        if self.max_pixels is not None:
            proc_kwargs["max_pixels"] = self.max_pixels
        # Optional per-video metadata (e.g. real frame timestamps) if the sample carries it.
        if video_metadata is not None and videos_pil is not None:
            proc_kwargs["video_metadata"] = video_metadata
        return self.processor(**proc_kwargs)

    def _collect_visual_tensors(self, proc_output: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Pull ``self.visual_keys`` out of the processor output as tensors."""
        visual_tensors: Dict[str, torch.Tensor] = {}
        for key in self.visual_keys:
            val = proc_output.get(key)
            if val is not None:
                visual_tensors[key] = val if isinstance(val, torch.Tensor) else torch.tensor(val)
        return visual_tensors

    # Stateless so a packed run can resume: energon re-encodes the packing buffer from restore keys.
    @stateless_restore_seeds
    def encode_sample(self, sample: ChatMLSample) -> HFEncoderTaskSample:
        """Encode a single ChatML sample into model-ready tensors.

        1. Convert WDS tensor images/videos to PIL.
        2. Normalize conversation via ``cook_chatml_sample``.
        3. Use the HF processor's ``apply_chat_template`` to get the prompt text,
           then call ``processor(text=..., images=...)`` for joint tokenization +
           vision preprocessing.
        4. Build a loss mask that only supervises assistant turns.
        5. Truncate to ``seq_length``.
        """
        # 1. Images / videos -> PIL
        images_pil = _images_to_pil(sample.imgs) if sample.imgs is not None and len(sample.imgs) > 0 else None
        videos_pil = _videos_to_pil(sample.videos) if sample.videos is not None and len(sample.videos) > 0 else None

        # 2. Normalize conversation
        conversation = cook_chatml_sample(sample.conversation)

        # 2b. Convert <image>/<video> placeholders to structured multimodal content so that
        #     apply_chat_template inserts the model-specific vision tokens.
        self._structure_media_placeholders(conversation, images_pil is not None, videos_pil is not None)

        # 3. Get the full prompt text from chat template (not tokenized)
        # Use processor (not tokenizer) because conversation may contain
        # structured multimodal content dicts that only the processor can handle.
        prompt_text = self.processor.apply_chat_template(conversation, tokenize=False)

        # 4. Run processor for joint tokenization + vision preprocessing
        proc_output = self._run_processor(prompt_text, images_pil, videos_pil, getattr(sample, "video_metadata", None))

        input_ids_t = proc_output["input_ids"]  # [1, seq]
        if input_ids_t.dim() == 2:
            input_ids_np = input_ids_t[0].numpy()
        else:
            input_ids_np = input_ids_t.numpy()

        # 5. Build loss mask: only supervise assistant content. Done on the FULL sequence, before
        #    any truncation, so an answer later cut by the trim rule (6b) is still located and its
        #    kept part stays supervised; subclasses swap the search via _build_loss_mask.
        loss_mask_np = self._build_loss_mask(input_ids_np, conversation)
        final_answer_span = self._final_answer_span(loss_mask_np)

        # 6. Labels = left-shifted input_ids; positions without valid label get IGNORE_INDEX
        labels_np = np.full(len(input_ids_np), IGNORE_INDEX, dtype=np.int64)
        labels_np[:-1] = input_ids_np[1:]
        # Zero out labels where loss_mask is 0 (shift loss_mask accordingly)
        shifted_loss = np.zeros_like(loss_mask_np)
        shifted_loss[:-1] = loss_mask_np[1:]
        labels_np[shifted_loss == 0.0] = IGNORE_INDEX
        # Also shift loss_mask to align with labels
        loss_mask_np = shifted_loss

        # 6b. Skip (rather than truncate) any sample whose natural length exceeds seq_length.
        #     Truncating risks cutting off the answer itself (e.g. a reasoning chain that
        #     concludes "Final Answer: D" at the very end) -- with packing filling the slot
        #     from another real sample either way, skipping costs nothing but avoids teaching
        #     answerless, truncated completions.
        #     Exception (min_answer_tokens_after_trim): if the cut starts inside the FINAL answer
        #     and enough of that answer survives, truncate instead -- step 7 then drops the tail
        #     together with the closing <|im_end|>, and the label shift makes the last kept
        #     position predict the true next answer token rather than an end-of-turn.
        max_len = self.seq_length
        if self.skip_on_truncation and len(input_ids_np) > max_len:
            kept_answer_tokens = self._kept_final_answer_tokens(final_answer_span, max_len)
            if self.min_answer_tokens_after_trim is None or kept_answer_tokens < self.min_answer_tokens_after_trim:
                logger.warning(
                    "Skipping sample %s: pre-truncation length %d exceeds seq_length=%d; "
                    "truncating would risk cutting off the answer.",
                    sample.__key__,
                    len(input_ids_np),
                    max_len,
                )
                raise SkipSample()
            logger.debug(
                "Trimming final answer of sample %s: length %d -> %d, keeping %d answer tokens.",
                sample.__key__,
                len(input_ids_np),
                max_len,
                kept_answer_tokens,
            )

        # 7. Truncate
        input_ids_pre_trunc = input_ids_np
        input_ids_np = input_ids_np[:max_len].copy()
        labels_np = labels_np[:max_len].copy()
        loss_mask_np = loss_mask_np[:max_len].copy()

        # 7b. Handle partial image token blocks caused by truncation.
        #     If truncation split an image's token block, remove the partial
        #     tokens (replace with pad) and track how many complete images remain
        #     so the corresponding visual tensors can be sliced.
        num_images = len(images_pil) if images_pil else 0
        num_complete_images = num_images
        if num_images > 0 and len(input_ids_np) < len(input_ids_pre_trunc):
            image_token_id = self._image_token_id
            if image_token_id is not None:
                orig_blocks = self._find_contiguous_blocks(input_ids_pre_trunc, image_token_id)
                num_complete_images = sum(1 for s, e in orig_blocks if e <= max_len)

                if num_complete_images < len(orig_blocks):
                    for start, end in orig_blocks[num_complete_images:]:
                        s = max(start, 0)
                        e = min(end, max_len)
                        if s < e:
                            input_ids_np[s:e] = self._pad_token_id
                            labels_np[s:e] = IGNORE_INDEX
                            loss_mask_np[s:e] = 0.0

                    if num_complete_images < num_images:
                        logger.warning(
                            "Truncation to seq_length=%d removed %d of %d images whose "
                            "token blocks did not fit. Consider increasing seq_length.",
                            max_len,
                            num_images - num_complete_images,
                            num_images,
                        )

        # 8. Collect visual tensors
        visual_tensors = self._collect_visual_tensors(proc_output)

        # 8b. Slice visual tensors to keep only complete images
        if num_complete_images < num_images:
            # pixel_values has one row per PATCH (sum of h_i*w_i across images), not per image,
            # so it can't be cropped by :num_complete_images like image_grid_thw (one row per
            # image) -- need the patch-count boundary instead, read off the already-correct
            # per-image grid.
            grid = visual_tensors.get("image_grid_thw")
            n_patches_kept = None
            if grid is not None and grid.shape[0] == num_images:
                n_patches_kept = int(grid[:num_complete_images, 1:].prod(dim=1).sum())

            for key in list(visual_tensors.keys()):
                t = visual_tensors[key]
                if t is None:
                    continue
                if key == "pixel_values" and n_patches_kept is not None:
                    # Patch-count slice, not the generic image-count branch below.
                    keep = n_patches_kept
                elif t.dim() >= 1 and t.shape[0] == num_images:
                    # Generic case: one row per image (image_grid_thw and any future
                    # per-image tensor) -- kept as-is for back-compat.
                    keep = num_complete_images
                else:
                    continue

                if keep > 0:
                    visual_tensors[key] = t[:keep]
                else:
                    del visual_tensors[key]

        return HFEncoderTaskSample(
            __key__=sample.__key__,
            __subflavors__=sample.__subflavors__,
            __restore_key__=sample.__restore_key__,
            input_ids=torch.from_numpy(input_ids_np.copy()),
            labels=torch.from_numpy(labels_np.copy()),
            loss_mask=torch.from_numpy(loss_mask_np.copy()),
            visual_tensors=visual_tensors,
        )

    # ------------------------------------------------------------------
    # batch
    # ------------------------------------------------------------------

    def batch(self, samples: List[HFEncoderTaskSample]) -> HFEncoderTaskBatch:
        """Pad and collate a list of encoded samples into a batch."""
        max_seq_len = max(s.input_ids.size(0) for s in samples)
        if max_seq_len > self.seq_length:
            logger.warning(f"Max batch seq_len {max_seq_len} exceeds seq_length {self.seq_length}")

        pad_id = self._pad_token_id
        batch_size = len(samples)

        input_ids_mat = np.full((batch_size, max_seq_len), pad_id, dtype=np.int64)
        labels_mat = np.full((batch_size, max_seq_len), IGNORE_INDEX, dtype=np.int64)
        loss_mask_mat = np.zeros((batch_size, max_seq_len), dtype=np.float32)

        for i, s in enumerate(samples):
            seq_len = min(max_seq_len, s.input_ids.size(0))
            input_ids_mat[i, :seq_len] = s.input_ids.numpy()[:seq_len]
            labels_mat[i, :seq_len] = s.labels.numpy()[:seq_len]
            loss_mask_mat[i, :seq_len] = s.loss_mask.numpy()[:seq_len]

        tokens = torch.from_numpy(input_ids_mat)
        # Replace pad tokens with 0 for model input (consistent with Qwen encoder)
        tokens[tokens == pad_id] = 0

        labels = torch.from_numpy(labels_mat)
        loss_mask_t = torch.from_numpy(loss_mask_mat)

        attention_mask, _, position_ids = get_ltor_masks_and_position_ids(
            data=tokens,
            eod_token=self._eos_token_id,
            eod_mask_loss=False,
            reset_attention_mask=False,
            reset_position_ids=False,
        )

        # Aggregate visual tensors across samples
        all_visual_keys = set()
        for s in samples:
            all_visual_keys.update(s.visual_tensors.keys())

        batched_visual: Dict[str, Optional[torch.Tensor]] = {}
        for key in all_visual_keys:
            tensors = [s.visual_tensors[key] for s in samples if key in s.visual_tensors]
            if tensors:
                batched_visual[key] = torch.cat(tensors, dim=0)
            else:
                batched_visual[key] = None

        batch_kwargs: Dict = dict(
            __keys__=[s.__key__ for s in samples],
            __subflavors__=[s.__subflavors__ for s in samples],
            input_ids=tokens,
            labels=labels,
            loss_mask=loss_mask_t,
            attention_mask=attention_mask,
            position_ids=position_ids,
            visual_tensors=batched_visual,
        )
        # Energon Batch base class may require __key__ / __restore_key__
        _batch_fields = {f.name for f in dataclasses.fields(HFEncoderTaskBatch)}
        if "__key__" in _batch_fields:
            batch_kwargs["__key__"] = samples[0].__key__
        if "__restore_key__" in _batch_fields:
            batch_kwargs["__restore_key__"] = ()

        return HFEncoderTaskBatch(**batch_kwargs)

    # ------------------------------------------------------------------
    # encode_batch
    # ------------------------------------------------------------------

    def encode_batch(self, batch: HFEncoderTaskBatch) -> dict:
        """Convert batch dataclass to dict, wrapping visual tensors in ``GenericVisualInputs``."""
        raw = dataclasses.asdict(batch)

        # Remove Batch base-class metadata not needed downstream
        for meta_key in ("__key__", "__keys__", "__restore_key__", "__subflavors__", "__sources__"):
            raw.pop(meta_key, None)

        # Replace the raw visual_tensors dict with a GenericVisualInputs container
        vt = batch.visual_tensors if batch.visual_tensors else {}
        raw["visual_inputs"] = GenericVisualInputs(**{k: v for k, v in vt.items() if v is not None})
        raw.pop("visual_tensors", None)

        return raw
