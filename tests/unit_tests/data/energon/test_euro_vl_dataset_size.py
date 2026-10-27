"""EuroVLEnergonProvider._dataset_size: train-split counts from a prepared energon index."""

import os
import sqlite3

import pytest
import yaml

from megatron.bridge.data.energon.euro_vl_energon_provider import EuroVLEnergonProvider


def _prepared_dataset(root, rows_per_shard, split_parts):
    meta = root / ".nv-meta"
    meta.mkdir(parents=True)
    con = sqlite3.connect(meta / "index.sqlite")
    con.execute("create table samples (id integer primary key, tar_file_id integer)")
    for shard, n in enumerate(rows_per_shard):
        con.executemany("insert into samples (tar_file_id) values (?)", [(shard,)] * n)
    con.commit()
    con.close()
    if split_parts is not None:
        (meta / "split.yaml").write_text(yaml.safe_dump({"split_parts": split_parts}))
    return str(root)


@pytest.mark.unit
def test_counts_train_split_only(tmp_path):
    path = _prepared_dataset(
        tmp_path / "ds",
        [10, 20, 5],
        {"train": ["shard-000000.tar", "shard-000001.tar"], "val": ["shard-000002.tar"]},
    )
    assert EuroVLEnergonProvider._dataset_size(path) == 30


@pytest.mark.unit
def test_falls_back_to_total_without_split(tmp_path):
    assert EuroVLEnergonProvider._dataset_size(_prepared_dataset(tmp_path / "ds", [3, 4], None)) == 7


@pytest.mark.unit
def test_reads_while_the_index_is_locked(tmp_path):
    """The read takes no lock: it succeeds while another connection holds an exclusive lock.

    A plain mode=ro open has to take a shared lock first and fails here ("database is locked").
    On the shared filesystem, 256+ ranks taking those locks at once failed with "disk I/O error"
    and killed 64-node runs at start-up; an immutable open makes no lock calls at all.
    """
    path = _prepared_dataset(tmp_path / "ds", [6, 2], {"train": ["shard-000000.tar"], "val": ["shard-000001.tar"]})
    idx = os.path.join(path, ".nv-meta", "index.sqlite")
    holder = sqlite3.connect(idx, isolation_level=None)
    holder.execute("begin exclusive")
    try:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            sqlite3.connect(f"file:{idx}?mode=ro", uri=True, timeout=0).execute(
                "select count(*) from samples"
            ).fetchone()
        assert EuroVLEnergonProvider._dataset_size(path) == 6
    finally:
        holder.execute("rollback")
        holder.close()


@pytest.mark.unit
def test_leaves_no_sidecar_files(tmp_path):
    path = _prepared_dataset(tmp_path / "ds", [1], None)
    meta = os.path.join(path, ".nv-meta")
    before = set(os.listdir(meta))
    EuroVLEnergonProvider._dataset_size(path)
    assert set(os.listdir(meta)) == before
