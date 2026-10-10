"""Validation-loader resource knobs: worker count and packing buffer.

Regression cover for the host-RAM exhaustion that killed 64-node jobs 2175069, 2219442 and
2242091. energon hardcodes ``persistent_workers=True`` whenever ``num_workers > 0``, so the
validation loader forked at the first eval never exits -- its workers hold their packing
buffers for the rest of the run. The only way to avoid that permanent cost is
``num_val_workers=0``, which skips energon's branch entirely.

That made ``0`` a load-bearing value, and the datamodule resolved it with ``or``, so it
silently became ``num_workers``. These tests pin the resolution and the per-split buffer
split so neither can regress back.
"""

import inspect
from unittest.mock import MagicMock, patch

import pytest

from megatron.bridge.data.energon.base_energon_datamodule import EnergonMultiModalDataModule


def _datamodule(**overrides):
    kwargs = dict(
        path="test/path",
        tokenizer=MagicMock(),
        image_processor=MagicMock(),
        num_workers=8,
    )
    kwargs.update(overrides)
    return EnergonMultiModalDataModule(**kwargs)


@pytest.mark.parametrize(
    "num_val_workers, expected",
    [
        (None, 8),  # inherit
        (0, 0),  # the load-bearing case: must NOT collapse to num_workers
        (2, 2),
        (8, 8),
    ],
)
def test_num_val_workers_resolution(num_val_workers, expected):
    assert _datamodule(num_val_workers=num_val_workers).num_val_workers == expected


@pytest.mark.parametrize(
    "packing_buffer_size, val_packing_buffer_size, expected",
    [
        (256, None, 256),  # inherit
        (256, 32, 32),  # independent val buffer
        (None, None, None),  # packing disabled everywhere
        (None, 32, 32),  # val-only packing is permitted, if odd
    ],
)
def test_val_packing_buffer_resolution(packing_buffer_size, val_packing_buffer_size, expected):
    dm = _datamodule(
        packing_buffer_size=packing_buffer_size,
        val_packing_buffer_size=val_packing_buffer_size,
    )
    assert dm.val_packing_buffer_size == expected
    assert dm.packing_buffer_size == packing_buffer_size


def test_each_split_gets_its_own_packing_buffer():
    """The train buffer must not leak into validation, which is the whole point of the field."""
    dm = _datamodule(packing_buffer_size=256, val_packing_buffer_size=32)
    worker_config = MagicMock()

    with patch("megatron.bridge.data.energon.base_energon_datamodule.get_train_dataset") as mock_get:
        dm.datasets_provider(worker_config, split="train")
        assert mock_get.call_args.kwargs["packing_buffer_size"] == 256

        mock_get.reset_mock()
        dm.datasets_provider(worker_config, split="val")
        assert mock_get.call_args.kwargs["packing_buffer_size"] == 32


def test_energon_still_hardcodes_persistent_workers():
    """Pin the upstream constraint that forces num_val_workers=0 on us.

    If a future energon exposes ``persistent_workers``, this fails and we should prefer a few
    non-persistent validation workers (fast eval, no permanent cost) over loading in-process.
    """
    from megatron.energon.savable_loader import BasicDataLoader, SavableDataLoader

    for cls in (SavableDataLoader, BasicDataLoader):
        params = inspect.signature(cls.__init__).parameters
        assert "persistent_workers" not in params, (
            f"{cls.__name__} now accepts persistent_workers; revisit num_val_workers=0"
        )

    source = inspect.getsource(SavableDataLoader.__init__)
    assert "persistent_workers" in source and "num_workers > 0" in source, (
        "energon no longer gates persistent_workers on num_workers > 0; num_val_workers=0 may no longer disable it"
    )
