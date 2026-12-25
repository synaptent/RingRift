from io import BytesIO
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize("size, prefix", [(512, b"PK sample prefix"), (1024, b"\x93NUMPY"), (4096, b"PK\x03\x04")])
@pytest.mark.parametrize("new_first", [True, False])
@pytest.mark.parametrize("reader", ["preflight", "stream"])
def test_hdf5_user_block_does_not_hide_the_input_version(tmp_path: Path, new_first, reader, size, prefix):
    h5py = pytest.importorskip("h5py")
    from app.training.data_loader import StreamingDataLoader
    from app.training.training_exclusions import check_trainer_inputs

    def sample(version):
        return dict(
            features=np.zeros((2, 56, 8, 8), np.float32),
            globals=np.full((2, 20), 99 if version == 4 else 11, np.float32),
            values=np.array([1, -1], np.float32),
            policy_indices=np.array([[0], [1]], np.int32),
            policy_values=np.ones((2, 1), np.float32),
            feature_version=np.asarray(version),
        )

    new = tmp_path / "new.h5"
    old = tmp_path / "old.npz"
    with h5py.File(new, "w", userblock_size=size) as archive:
        for key, value in sample(4).items():
            archive[key] = value
    with new.open("r+b") as f:
        f.write(prefix)
    assert h5py.is_hdf5(str(new))

    def read_pair(other_version):
        np.savez(old, **sample(other_version))
        paths = [str(new), str(old)] if new_first else [str(old), str(new)]
        if reader == "preflight":
            check_trainer_inputs(paths, other_version)
        else:
            loader = StreamingDataLoader(paths, batch_size=2, policy_size=2, shuffle=False)
            try:
                assert loader.total_samples == 4
            finally:
                loader.close()

    read_pair(4)
    with pytest.raises(ValueError, match="feature versions"):
        read_pair(2)

    from app.ai.feature_versions import file_feature_version

    renamed = new.rename(tmp_path / "training.data")
    assert file_feature_version(renamed) == 4


def test_a_file_readable_as_both_npz_and_hdf5_is_ambiguous(tmp_path):
    h5py = pytest.importorskip("h5py")
    from app.ai.feature_versions import UnusableFeatureVersion, refuse_mixed_files

    path = tmp_path / "ambiguous.h5"
    with h5py.File(path, "w", userblock_size=512) as data:
        data["feature_version"] = 4
    buffer = BytesIO()
    np.savez(buffer, feature_version=2)
    with path.open("ab") as stream:
        stream.write(buffer.getvalue())
    with path.open("r+b") as stream:
        stream.write(b"PK\x03\x04")
    with h5py.File(path, "r") as data:
        assert data["feature_version"][()] == 4
    with np.load(path, allow_pickle=False) as data:
        assert data["feature_version"] == 2
    with pytest.raises(UnusableFeatureVersion, match="ambiguous"):
        refuse_mixed_files([path], 4)
