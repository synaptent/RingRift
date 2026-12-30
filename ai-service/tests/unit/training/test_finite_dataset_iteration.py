"""Iteration must stop even when a dataset intentionally wraps indexed reads."""

from itertools import islice

import numpy as np
import pytest
from torch.utils.data import DataLoader

from app.training.ebmo_dataset import EBMODataset
from app.training.reanalysis import ReanalyzedDataset


@pytest.fixture
def shard(tmp_path):
    path = tmp_path / "experimental_iteration.npz"
    np.savez(
        path,
        features=np.ones((3, 14, 8, 8), dtype=np.float32),
        globals=np.zeros((3, 20), dtype=np.float32),
        values=np.array([-1, 0, 1], dtype=np.float32),
    )
    return path


def _check_epoch(dataset, length):
    assert len(dataset) == length
    # Never hang the suite if the sequence protocol starts wrapping again.
    for _ in range(2):
        assert len(list(islice(dataset, length + 1))) == length
    loader = DataLoader(dataset, batch_size=2, num_workers=0)
    assert sum(len(batch[0]) for batch in islice(loader, length + 1)) == length


@pytest.mark.parametrize("preload", [True, False])
def test_ebmo_iteration_stops_without_disabling_index_wrap(shard, preload):
    dataset = EBMODataset(data_paths=[str(shard)], preload=preload, max_samples_per_game=3)
    _check_epoch(dataset, 3)
    if preload:
        assert dataset[3][-1].equal(dataset[0][-1])
    else:
        # Lazy reads choose a new position from the selected file.
        assert dataset[3][0].shape == (14, 8, 8)


@pytest.mark.parametrize("fresh,again", [(True, False), (False, True), (True, True)])
def test_reanalysis_iteration_stops_for_one_or_both_sources(shard, fresh, again):
    dataset = ReanalyzedDataset([shard] if fresh else [], [shard] if again else [])
    _check_epoch(dataset, 6 if fresh and again else 3)
    assert [row[2].item() for row in islice(dataset, 3)] == [-1, 0, 1]
    assert dataset[len(dataset)][2].item() == -1


def test_empty_datasets_and_zero_sampling_budget(shard):
    _check_epoch(ReanalyzedDataset([], []), 0)
    _check_epoch(EBMODataset(data_paths=[]), 0)
    zero = EBMODataset(data_paths=[str(shard)], max_samples_per_game=0)
    with pytest.raises(IndexError):
        _ = zero[0]
    _check_epoch(zero, 0)
