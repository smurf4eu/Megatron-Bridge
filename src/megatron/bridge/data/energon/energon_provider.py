# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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

from dataclasses import dataclass, field
from typing import Any, Optional

from megatron.energon.task_encoder.base import get_stateless
from torch import int_repr

from megatron.bridge.data.energon.base_energon_datamodule import EnergonMultiModalDataModule
from megatron.bridge.data.utils import DatasetBuildContext, DatasetProvider


@dataclass(kw_only=True)
class EnergonProvider(DatasetProvider):
    """Energon Provider."""

    path: str = ""  # may be generated at runtime by a subclass (e.g. EuroVLEnergonProvider)
    image_processor: Optional[Any] = None
    seq_length: int
    micro_batch_size: int
    global_batch_size: int
    num_workers: int_repr
    # Workers for the VALIDATION loader. None inherits num_workers, which is what shipped and
    # what killed 64-node jobs 2175069 and 2219442: energon forces persistent_workers=True
    # (savable_loader.py:685 and :1157, inside `if num_workers > 0`), so the first eval forks a
    # SECOND set of num_workers processes that then live for the rest of the run, on top of the
    # training workers. At 8 workers and 4 ranks/node that is 64 worker processes per node, each
    # filling its own packing_buffer_size of encoded samples, and the kernel OOM killer took the
    # largest process on 9 (resp. 64) nodes.
    #
    # 0 is the only setting that removes the permanent cost rather than shrinking it: it skips
    # energon's `num_workers > 0` branch entirely, so there are no validation worker processes
    # and nothing to persist. Validation then loads in the training process -- measured at
    # roughly 2x the eval wall time (113 s -> ~230 s for 32 eval iters at 4 micro-batches/rank),
    # which is ~3% of a 1000-iteration eval_interval and is repaid several times over by
    # lowering eval_iters. Job 2242091 died with num_val_workers=2 still resident: 40 loader
    # processes per node holding 524 GiB, 7.1 GiB free, SIGBUS on /dev/shm.
    num_val_workers: int | None = None
    dataloader_type: str = "external"
    task_encoder: Optional[Any] = None
    # Task encoder for the VALIDATION split; None reuses task_encoder. Set it when training
    # encodes samples in a way validation must not, e.g. EuroVL's train-only JPEG augmentation.
    validation_task_encoder: Optional[Any] = None
    # Enable batch-level online sequence packing (vlm_step in-batch packer).
    pack_sequences_in_batch: bool = False
    # Enable energon fill-to-seq_length packing: buffers this many encoded samples and
    # packs each training sequence up to seq_length (task encoder must implement the
    # select_samples_to_pack / pack_selected_samples hooks). None disables.
    packing_buffer_size: Optional[int] = None
    # Packing buffer for the VALIDATION split; None inherits packing_buffer_size. With
    # num_val_workers=0 the validation buffer lives in the training process rather than in its
    # own workers, so it is charged against the same RSS that holds the model -- keep it well
    # below the training value. Validation only needs enough buffered samples to pack
    # eval_iters batches, not the training loader's packing quality.
    val_packing_buffer_size: Optional[int] = None
    # Max samples loaded from a tar shard at once (energon); None loads the whole shard.
    max_samples_per_sequence: Optional[int] = None
    # Empty by default -> no behavior change. Used e.g. to set ``auto_decode=False``
    energon_dataset_kwargs: dict = field(default_factory=dict)
    # Directory to save the training loader's stream position into at each checkpoint. None colocates
    # it under ``{checkpoint.save}/energon``, so a resumed run continues the data stream instead of
    # replaying it from the first batch (see training/checkpointing.py: maybe_save_dataloader_state).
    dataloader_save: str | None = None
    # Directory to restore the stream position from on resume. None resolves to the ``energon``
    # subdirectory of the checkpoint actually loaded. A checkpoint without that directory (saved
    # before this feature) starts the stream fresh, with a warning.
    dataloader_load: str | None = None
    # A saved stream position only applies to the same data-parallel size and loader worker count.
    # On a mismatch the resume fails unless this is True, which restarts the stream from the first
    # batch (with a warning) -- e.g. when num_workers is lowered to save host memory.
    allow_dataloader_restart: bool = False

    def build_datasets(self, context: DatasetBuildContext):
        assert self.path, "EnergonProvider.path must be set. Use CLI override: dataset.path=<path>"
        # The two packing modes are mutually exclusive: energon packing already yields
        # sequences pre-packed to seq_length with cu_seqlens; the in-batch packer would
        # re-concatenate and corrupt those boundaries.
        if self.packing_buffer_size is not None:
            assert not self.pack_sequences_in_batch, (
                "packing_buffer_size (energon fill-to-seq_length packing) is mutually exclusive "
                "with pack_sequences_in_batch (vlm_step in-batch packing)."
            )
            assert self.micro_batch_size == 1, (
                "energon packing yields one packed sequence per batch; set "
                f"train.micro_batch_size=1 (got {self.micro_batch_size}). THD/CP requires it."
            )
        if self.packing_buffer_size is not None and self.task_encoder is not None:
            # A resumed packed run re-encodes each worker's packing buffer from restore keys; energon
            # refuses that unless encode_sample is stateless, and the error would surface inside the
            # loader workers on the first step after the resume. Fail here instead.
            encode = getattr(self.task_encoder, "encode_sample", None)
            if encode is not None and not get_stateless(encode):
                raise ValueError(
                    f"{type(self.task_encoder).__name__}.encode_sample must be decorated with "
                    "@stateless(restore_seeds=True) (megatron.energon.task_encoder.base) when "
                    "packing_buffer_size is set, or a resumed run cannot restore its packing buffer."
                )
        if self.pack_sequences_in_batch:
            for encoder in (self.task_encoder, self.validation_task_encoder):
                if encoder is not None and hasattr(encoder, "pack_sequences"):
                    encoder.pack_sequences = True
        dataset = EnergonMultiModalDataModule(
            path=self.path,
            tokenizer=context.tokenizer if context.tokenizer is not None else self.tokenizer,
            image_processor=self.image_processor,
            seq_length=self.seq_length,
            task_encoder=self.task_encoder,
            validation_task_encoder=self.validation_task_encoder,
            micro_batch_size=self.micro_batch_size,
            global_batch_size=self.global_batch_size,
            num_workers=self.num_workers,
            num_val_workers=self.num_val_workers,
            packing_buffer_size=self.packing_buffer_size,
            val_packing_buffer_size=self.val_packing_buffer_size,
            max_samples_per_sequence=self.max_samples_per_sequence,
            pg_collection=context.pg_collection,
            **self.energon_dataset_kwargs,
        )
        # The training loader is returned as the EnergonDataloader itself (an iterator), not
        # ``iter()`` of it: that would hand the training loop a bare generator without
        # ``save_state``/``restore_state``, and checkpoints could not carry the stream position.
        return (
            dataset.train_dataloader(),
            iter(dataset.val_dataloader()),
            iter(dataset.val_dataloader()),
        )
