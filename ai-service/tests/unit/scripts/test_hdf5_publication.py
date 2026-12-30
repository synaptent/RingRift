"""A failed conversion must leave no partial HDF5 file for a later run to reuse."""

from pathlib import Path

import numpy as np
import pytest

from scripts import convert_npz_to_hdf5 as cli

h5py = pytest.importorskip("h5py")


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "one.npz"
    np.savez(path, features=np.ones((3, 4)), values=np.ones(3), globals=np.ones((3, 2)))
    return path


@pytest.mark.parametrize("library", [True, False])
@pytest.mark.parametrize("replace", [True, False])
def test_write_failure_preserves_destination(source, monkeypatch, library, replace):
    from app.training import datasets

    target = source.with_suffix(".h5")
    if replace:
        target.write_bytes(b"previous")
    create = h5py.Group.create_dataset

    def interrupt(group, name, *args, **kwargs):
        if name == "values":
            assert "features" in group
            raise OSError("interrupted conversion")
        return create(group, name, *args, **kwargs)

    monkeypatch.setattr(h5py.Group, "create_dataset", interrupt)
    if library:
        assert datasets.convert_npz_to_hdf5(str(source), str(target)) is False
    else:
        with pytest.raises(OSError, match="interrupted conversion"):
            cli.convert_npz_to_hdf5(source, target)
    assert target.exists() is replace
    if replace:
        assert target.read_bytes() == b"previous"
    assert not list(source.parent.glob(".atomic-*"))


@pytest.mark.parametrize("library", [True, False])
@pytest.mark.parametrize("alias", ["same", "hardlink", "symlink"])
def test_output_cannot_replace_input(source, library, alias):
    from app.training import datasets

    target = source if alias == "same" else source.with_suffix(".h5")
    if alias == "hardlink":
        target.hardlink_to(source)
    if alias == "symlink":
        target.symlink_to(source)
    before = source.read_bytes()
    if library:
        assert datasets.convert_npz_to_hdf5(str(source), str(target)) is False
    else:
        with pytest.raises(ValueError, match="input"):
            cli.convert_npz_to_hdf5(source, target)
    assert source.read_bytes() == before
    assert target.samefile(source)


def test_verification_failure_preserves_old_file_and_allows_retry(source, monkeypatch):
    target = source.with_suffix(".h5")
    target.write_bytes(b"previous")
    with monkeypatch.context() as patch:
        patch.setattr(cli, "compute_array_checksum", lambda _: object())
        result = cli.convert_npz_to_hdf5(source, target, verify=True)
    assert not result["success"] and "values" in result["verification_failed"]
    assert result["hdf5_path"] == str(target)
    assert target.read_bytes() == b"previous"
    assert cli.convert_npz_to_hdf5(source, target, verify=True)["verified"]


def test_directory_counts_only_verified_files_and_retries_failure(source, monkeypatch):
    second = source.with_name("two.npz")
    second.write_bytes(source.read_bytes())
    out = source.parent / "output"
    original = cli.compute_array_checksum
    calls = 0

    def fail_first(array):
        nonlocal calls
        calls += 1
        return "mismatch" if calls == 1 else original(array)

    with monkeypatch.context() as patch:
        patch.setattr(cli, "compute_array_checksum", fail_first)
        result = cli.convert_directory(source.parent, out, verify=True)
    assert not result["success"]
    assert result["files_failed"] == result["files_converted"] == 1
    assert result["total_samples"] == 3
    assert not (out / "one.h5").exists()
    assert (out / "two.h5").is_file()
    retry = cli.convert_directory(source.parent, out, verify=True)
    assert retry["success"] and retry["files_skipped"] == retry["files_converted"] == 1


def test_empty_directory_exits_with_a_diagnostic(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["convert", "--input-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as result:
        cli.main()
    assert result.value.code == 1
    assert "No NPZ files found" in capsys.readouterr().err


def test_directory_honors_cli_chunk_size(source, monkeypatch):
    out = source.parent / "out"
    monkeypatch.setattr(
        "sys.argv",
        [
            "convert",
            "--input-dir",
            str(source.parent),
            "--output-dir",
            str(out),
            "--chunk-size",
            "2",
        ],
    )
    with pytest.raises(SystemExit) as result:
        cli.main()
    assert result.value.code == 0
    with h5py.File(out / "one.h5") as converted:
        assert converted["features"].chunks == (2, 4)


@pytest.mark.parametrize("samples", [0, 3])
def test_chunking_uses_each_dataset_shape(tmp_path, samples):
    source = tmp_path / "input.npz"
    target = tmp_path / "output.h5"
    np.savez(source, features=np.zeros((samples, 2)), feature_version=np.array([3]))
    assert cli.convert_npz_to_hdf5(source, target, compress=True, verify=True)["verified"]
    with h5py.File(target) as output:
        assert output["features"].shape == (samples, 2)
        assert output["feature_version"][:].tolist() == [3]


@pytest.mark.parametrize("library", [True, False])
def test_replacing_through_link_preserves_target_mode(source, library):
    from app.training import datasets

    target = source.with_suffix(".h5")
    target.write_bytes(b"old")
    target.chmod(0o600)
    link = target.with_name("link.h5")
    link.symlink_to(target)
    if library:
        assert datasets.convert_npz_to_hdf5(str(source), str(link))
    else:
        assert cli.convert_npz_to_hdf5(source, link)["hdf5_path"] == str(link)
    assert link.is_symlink()
    assert target.stat().st_mode & 0o777 == 0o600
    with h5py.File(target) as output:
        assert output["features"].shape == (3, 4)


def test_batch_does_not_overwrite_a_later_input_via_an_output_link(source):
    second = source.with_name("two.npz")
    before = source.read_bytes()
    second.write_bytes(before)
    out = source.parent / "out"
    out.mkdir()
    (out / "one.h5").symlink_to(second)
    result = cli.convert_directory(source.parent, out, skip_existing=False)
    assert not result["success"] and result["files_converted"] == result["files_failed"] == 1
    assert second.read_bytes() == before
    assert (out / "two.h5").is_file()


def test_batch_rejects_two_results_at_one_destination(source):
    source.with_name("two.npz").write_bytes(source.read_bytes())
    out = source.parent / "out"
    out.mkdir()
    (out / "one.h5").symlink_to("two.h5")
    result = cli.convert_directory(source.parent, out, skip_existing=False)
    assert not result["success"]
    assert result["files_failed"] == result["files_converted"] == 1
    with h5py.File(out / "two.h5") as converted:
        assert converted.attrs["source_file"].endswith("two.npz")


def test_input_link_loop_does_not_block_an_independent_conversion(source):
    source.with_name("bad.npz").symlink_to("bad.npz")
    out = source.parent / "out"
    result = cli.convert_directory(source.parent, out)
    assert not result["success"]
    assert result["files_failed"] == result["files_converted"] == 1
    assert (out / "one.h5").is_file()


@pytest.mark.parametrize("library", [False, True])
@pytest.mark.parametrize("width", [0, 1, 2])
def test_equal_length_sparse_rows_stay_with_their_positions(source, library, width):
    from app.ai.feature_versions import file_feature_version
    from app.training import datasets

    # export_replay_dataset uses dtype=object even when every row has the same width.
    indices = np.arange(3 * width, dtype=np.int32).reshape(3, width)
    weights = np.full((3, width), 1 / max(width, 1), dtype=np.float32)
    np.savez(
        source,
        features=np.ones((3, 14, 8, 8), dtype=np.float32),
        globals=np.ones((3, 20), dtype=np.float32),
        values=np.array([1, -1, 1], dtype=np.float32),
        policy_indices=np.array(list(indices), dtype=object),
        policy_values=np.array(list(weights), dtype=object),
        feature_version=np.asarray(4),
    )
    target = source.with_suffix(".h5")
    if library:
        assert datasets.convert_npz_to_hdf5(str(source), str(target))
    else:
        assert cli.convert_npz_to_hdf5(source, target, verify=True)["verified"]
    assert file_feature_version(target) == 4
    with h5py.File(target) as output:
        for name, rows in [("policy_indices", indices), ("policy_values", weights)]:
            assert len(output[name]) == len(rows)
            for index, row in enumerate(rows):
                np.testing.assert_array_equal(output[name][index], row)


@pytest.mark.parametrize("library", [False, True])
@pytest.mark.parametrize("players", [np.asarray(3), np.asarray([3])])
def test_streaming_reads_file_player_counts_and_column_values(source, library, players):
    from app.training import datasets

    np.savez(
        source,
        features=np.ones((3, 14, 8, 8), dtype=np.float32),
        globals=np.ones((3, 20), dtype=np.float32),
        values=np.asarray([[0.0], [-1.0], [1.0]], dtype=np.float32),
        values_mp=np.eye(3, dtype=np.float32),
        num_players=players,
    )
    target = source.with_suffix(".h5")
    if library:
        assert datasets.convert_npz_to_hdf5(str(source), str(target))
    else:
        assert cli.convert_npz_to_hdf5(source, target, compress=True, verify=True)["verified"]
    dataset = datasets.StreamingRingRiftDataset(str(target), return_num_players=True)
    try:
        assert len(dataset) == 3
        assert [dataset[i][2].item() for i in range(3)] == [0.0, -1.0, 1.0]
        assert [dataset[i][-1].item() for i in range(3)] == [3, 3, 3]
    finally:
        dataset.close()


@pytest.mark.parametrize("library", [False, True])
@pytest.mark.parametrize("field", ["globals", "values", "policy_indices", "policy_values"])
def test_inconsistent_position_rows_cannot_replace_previous_output(source, library, field):
    from app.training import datasets

    data = {
        "features": np.ones((3, 14, 8, 8), dtype=np.float32),
        "globals": np.ones((3, 20), dtype=np.float32),
        "values": np.zeros(3),
        "policy_indices": np.array([[1], [2], [3]], dtype=object),
        "policy_values": np.ones((3, 1), dtype=object),
    }
    data[field] = np.ones((3, 2)) if field == "values" else data[field][:2]
    np.savez(source, **data)
    target = source.with_suffix(".h5")
    target.write_bytes(b"previous")
    if library:
        assert not datasets.convert_npz_to_hdf5(str(source), str(target))
    else:
        with pytest.raises(ValueError, match=field):
            cli.convert_npz_to_hdf5(source, target)
    assert target.read_bytes() == b"previous"
