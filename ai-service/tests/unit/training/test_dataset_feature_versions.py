"""Equal-shaped positions must still agree on the version 4 opponent choice."""

from pathlib import Path

import numpy as np
import pytest

from app.training.ebmo_dataset import EBMODataset, EBMOStreamingDataset
from app.training.reanalysis import ReanalyzedDataset


def _shard(path: Path, version: int | None) -> Path:
    np.savez(
        path,
        features=np.zeros((1, 56, 8, 8), np.float32),
        globals=np.zeros((1, 20), np.float32),
        values=np.ones(1, np.float32),
        **({} if version is None else {"feature_version": np.asarray(version)}),
    )
    return path


def _read(kind, first, second):
    paths = [first, second]
    if kind == "fresh":
        return ReanalyzedDataset(paths, [])
    if kind == "reanalyzed":
        return ReanalyzedDataset([], paths)
    if kind == "mixed":
        return ReanalyzedDataset([first], [second])
    # A glob and an explicit path overlap. Resolve all shards only once.
    patterns = [str(first.parent / "*.npz"), str(first)]
    if kind == "stream":
        return EBMOStreamingDataset(data_paths=patterns)
    return EBMODataset(data_paths=patterns, preload=kind == "preload", max_samples_per_game=1)


@pytest.mark.parametrize("kind", ["fresh", "reanalyzed", "mixed", "stream", "lazy", "preload"])
@pytest.mark.parametrize("versions", [(3, 4), (4, None), (None, 4), (4, 4), (3, None), (1, 3)])
def test_dataset_version_boundaries(tmp_path, kind, versions):
    first = _shard(tmp_path / "experimental_a.npz", versions[0])
    second = _shard(tmp_path / "experimental_b.npz", versions[1])
    if 4 in versions and versions[0] != versions[1]:
        with pytest.raises(ValueError, match="can't be mixed"):
            _read(kind, first, second)
    else:
        dataset = _read(kind, first, second)
        if kind in ("stream", "lazy", "preload"):
            assert dataset.file_paths == [str(first), str(second)]
        else:
            assert len(dataset) == 2
