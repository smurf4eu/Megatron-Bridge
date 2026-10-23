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

from unittest.mock import MagicMock, patch

from megatron.bridge.data.energon.energon_provider import EnergonProvider
from megatron.bridge.data.utils import DatasetBuildContext


class TestEnergonProvider:
    @patch("megatron.bridge.data.energon.energon_provider.EnergonMultiModalDataModule")
    def test_init_and_build_datasets(self, mock_datamodule_cls):
        # Setup mock instance
        mock_dataset_instance = MagicMock()
        mock_datamodule_cls.return_value = mock_dataset_instance

        # Setup mock return values for dataloaders
        # Making them iterable
        mock_dataset_instance.train_dataloader.return_value = iter([1, 2])
        # Since val_dataloader is called twice and returns an iterator, we need to be careful.
        # However, calling iter() on an iterator is fine.
        # But if the method returns a list, iter() works.
        # If it returns an iterator, and we iterate it once, the second time it will be empty if it's the SAME iterator.
        # The implementation calls `iter(self.dataset.val_dataloader())`.
        # So `val_dataloader()` is called twice.
        # We should make sure it returns a new iterable/iterator each time.
        mock_dataset_instance.val_dataloader.side_effect = lambda: iter([3, 4])

        mock_dataset_instance.seq_length = 2048

        # Define params
        params = {
            "path": "test/path",
            "image_processor": MagicMock(),
            "seq_length": 2048,
            "micro_batch_size": 1,
            "global_batch_size": 8,
            "num_workers": 4,
            "task_encoder": MagicMock(),
        }

        # Instantiate provider
        provider = EnergonProvider(**params)

        # Check sequence_length property
        assert provider.seq_length == 2048

        # Test build_datasets
        context = MagicMock(spec=DatasetBuildContext)
        train_iter, val_iter, test_iter = provider.build_datasets(context)

        # Check if EnergonMultiModalDataModule was initialized with correct args
        mock_datamodule_cls.assert_called_once_with(
            path=params["path"],
            tokenizer=context.tokenizer,
            image_processor=params["image_processor"],
            seq_length=params["seq_length"],
            task_encoder=params["task_encoder"],
            validation_task_encoder=None,
            micro_batch_size=params["micro_batch_size"],
            global_batch_size=params["global_batch_size"],
            num_workers=params["num_workers"],
            num_val_workers=None,
            packing_buffer_size=None,
            val_packing_buffer_size=None,
            max_samples_per_sequence=None,
            pg_collection=context.pg_collection,
        )

        # Check dataloader calls
        mock_dataset_instance.train_dataloader.assert_called_once()
        assert mock_dataset_instance.val_dataloader.call_count == 2

        # Verify returned iterators
        assert list(train_iter) == [1, 2]
        assert list(val_iter) == [3, 4]
        assert list(test_iter) == [3, 4]

    @patch("megatron.bridge.data.energon.energon_provider.EnergonMultiModalDataModule")
    def test_validation_task_encoder_is_forwarded(self, mock_datamodule_cls):
        """A separate validation encoder reaches the datamodule (which uses it for the val split)
        and gets the same in-batch packing switch as the training encoder."""
        mock_datamodule_cls.return_value.val_dataloader.side_effect = lambda: iter([])
        train_encoder, val_encoder = MagicMock(), MagicMock()
        provider = EnergonProvider(
            path="test/path",
            seq_length=2048,
            micro_batch_size=1,
            global_batch_size=8,
            num_workers=4,
            task_encoder=train_encoder,
            validation_task_encoder=val_encoder,
            pack_sequences_in_batch=True,
        )
        provider.build_datasets(MagicMock(spec=DatasetBuildContext))

        kwargs = mock_datamodule_cls.call_args.kwargs
        assert kwargs["task_encoder"] is train_encoder
        assert kwargs["validation_task_encoder"] is val_encoder
        assert train_encoder.pack_sequences is True
        assert val_encoder.pack_sequences is True


class TestTrainLoaderKeepsStateMethods:
    """The training iterator must expose save_state/restore_state so checkpoints carry the stream position."""

    @patch("megatron.bridge.data.energon.energon_provider.EnergonMultiModalDataModule")
    def test_train_loader_is_returned_unwrapped(self, mock_datamodule_cls):
        loader = MagicMock(name="EnergonDataloader")
        mock_datamodule_cls.return_value.train_dataloader.return_value = loader
        mock_datamodule_cls.return_value.val_dataloader.side_effect = lambda: iter([])
        provider = EnergonProvider(
            path="p", seq_length=8, micro_batch_size=1, global_batch_size=1, num_workers=1, task_encoder=MagicMock()
        )
        train, _, _ = provider.build_datasets(MagicMock(spec=DatasetBuildContext))
        # iter() of an EnergonDataloader is a bare generator without save_state; the object itself is returned.
        assert train is loader

    def test_resume_fields_default_off(self):
        provider = EnergonProvider(
            path="p", seq_length=8, micro_batch_size=1, global_batch_size=1, num_workers=1, task_encoder=MagicMock()
        )
        assert provider.dataloader_save is None
        assert provider.dataloader_load is None
        assert provider.allow_dataloader_restart is False


class _FakeSavableLoader:
    """Stands in for energon's SavableDataLoader: yields 0..n-1 from a restorable offset."""

    def __init__(self, n, num_workers):
        self.n, self.offset = n, 0
        self.worker_config = MagicMock(num_workers=num_workers)

    def __iter__(self):
        return iter(range(self.offset, self.n))

    def save_state_rank(self):
        return MagicMock(worker_states=[None] * max(1, self.worker_config.num_workers), offset=self.offset)

    def restore_state_rank(self, state):
        self.offset = state.offset


class TestEnergonDataloaderState:
    def test_state_mismatch_on_worker_count(self):
        from megatron.bridge.data.energon.base_energon_datamodule import EnergonDataloader

        saved = EnergonDataloader(_FakeSavableLoader(10, num_workers=8)).save_state()
        assert EnergonDataloader(_FakeSavableLoader(10, num_workers=8)).state_mismatch(saved) is None
        reason = EnergonDataloader(_FakeSavableLoader(10, num_workers=4)).state_mismatch(saved)
        assert reason is not None and "8 loader worker" in reason and "has 4" in reason

    def test_zero_workers_counts_as_one(self):
        from megatron.bridge.data.energon.base_energon_datamodule import EnergonDataloader

        saved = EnergonDataloader(_FakeSavableLoader(10, num_workers=0)).save_state()
        assert len(saved.worker_states) == 1
        assert EnergonDataloader(_FakeSavableLoader(10, num_workers=0)).state_mismatch(saved) is None

    def test_restore_rebuilds_the_iterator_at_the_saved_position(self):
        from megatron.bridge.data.energon.base_energon_datamodule import EnergonDataloader

        fake = _FakeSavableLoader(10, num_workers=1)
        dl = EnergonDataloader(fake)
        state = MagicMock(offset=7)
        dl.restore_state(state)
        assert [next(dl), next(dl), next(dl)] == [7, 8, 9]


class _NotStartedLoader(_FakeSavableLoader):
    """energon returns None from save_state_rank while its workers have not started."""

    def save_state_rank(self):
        return None


class TestSaveBeforeFirstBatch:
    def test_save_before_first_batch_returns_the_restored_position(self):
        """A relaunch of a finished run saves again without reading a batch; it must not save None."""
        from megatron.bridge.data.energon.base_energon_datamodule import EnergonDataloader

        dl = EnergonDataloader(_NotStartedLoader(10, num_workers=2))
        restored = MagicMock(offset=7, worker_states=[None, None])
        dl.restore_state(restored)
        assert dl.save_state() is restored

    def test_fresh_loader_saves_none_which_restores_as_stream_start(self):
        from megatron.bridge.data.energon.base_energon_datamodule import EnergonDataloader

        dl = EnergonDataloader(_NotStartedLoader(10, num_workers=2))
        assert dl.save_state() is None
        assert dl.state_mismatch(None) is None


class TestDataFingerprint:
    def test_blend_file_hash_tracks_content(self, tmp_path):
        from megatron.bridge.data.energon.base_energon_datamodule import data_fingerprint

        f = tmp_path / "blend.yaml"
        f.write_text("a: 1\n")
        first = data_fingerprint(str(f))
        assert first == data_fingerprint(str(f))
        f.write_text("a: 1\nb: 2\n")
        assert data_fingerprint(str(f)) != first

    def test_directory_path_falls_back_to_the_path(self, tmp_path):
        from megatron.bridge.data.energon.base_energon_datamodule import data_fingerprint

        assert data_fingerprint(str(tmp_path)) == "path:" + str(tmp_path)


class TestPackedRunsNeedStatelessEncode:
    def _provider(self, task_encoder):
        return EnergonProvider(
            path="p",
            seq_length=8,
            micro_batch_size=1,
            global_batch_size=1,
            num_workers=1,
            task_encoder=task_encoder,
            packing_buffer_size=4,
        )

    def test_unmarked_encode_sample_is_refused_when_packing(self):
        import pytest

        class Plain:
            def encode_sample(self, sample):
                return sample

        with pytest.raises(ValueError, match="stateless"):
            self._provider(Plain()).build_datasets(MagicMock(spec=DatasetBuildContext))

    def test_euro_vl_encoder_is_stateless(self):
        from megatron.energon.task_encoder.base import get_stateless

        from megatron.bridge.data.energon.euro_vl_task_encoder import EuroVLTaskEncoder
        from megatron.bridge.data.energon.hf_encoder_task_encoder import HFEncoderVLMTaskEncoder

        assert get_stateless(EuroVLTaskEncoder.encode_sample)
        assert get_stateless(HFEncoderVLMTaskEncoder.encode_sample)
