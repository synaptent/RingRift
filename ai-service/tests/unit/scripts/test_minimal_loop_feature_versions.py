"""Synthetic shards only. No self-play, training or real checkpoints."""

import json
import zipfile

import numpy as np
import pytest

from app.training.data_quality import embed_checksums_in_save_kwargs, verify_npz_checksums
from app.training.replay_filter import REPLAY_FILTER_VERSION
from app.training.training_exclusions import TrainingExclusion
from scripts import minimal_alphazero_loop as loop


def _shard(path, version, marker):
    game = f"synthetic-{marker}"
    columns = {
        "features": np.full((1, 1, 1, 1), marker, dtype=np.float32),
        "game_ids": np.array([game]),
        "game_keys": np.asarray(json.dumps({game: game})),
        "replay_filter_version": np.asarray(REPLAY_FILTER_VERSION),
    }
    if version is not None:
        columns["feature_version"] = np.asarray(version)
    np.savez(path, **embed_checksums_in_save_kwargs(columns))
    return path


@pytest.mark.parametrize("versions", [
    (4, 2), (2, 4), (4, None), (None, 4), (4, 4), (2, 4, 2),
    (3, 2), (2, 1), (None, 2), (2, None), (5, 2), ([2, 4], 2), (2.5, 2),
])
def test_join_refuses_before_writing(tmp_path, monkeypatch, versions):
    monkeypatch.setattr(loop, "FEATURE_VERSION", 2)
    paths = [_shard(tmp_path / f"{i}.npz", v, i) for i, v in enumerate(versions)]
    output = tmp_path / "out.npz"
    with pytest.raises(TrainingExclusion, match="feature version"):
        loop._combine_npz_files(paths, output)
    assert not output.exists()


@pytest.mark.parametrize("version", [None, 1, 2, 3])
def test_matching_shards_keep_rows_version_replay_mark_and_checksums(tmp_path, monkeypatch, version):
    monkeypatch.setattr(loop, "FEATURE_VERSION", version or 2)
    tag = [version] if version is not None else None
    inputs = [_shard(tmp_path / f"{i}.npz", tag, i) for i in range(2)]
    output = tmp_path / "out.npz"
    assert loop._combine_npz_files(inputs, output) == (output, 2)
    with np.load(output, allow_pickle=False) as data:
        assert data["features"].ravel().tolist() == [0, 1]
        assert data["replay_filter_version"].item() == REPLAY_FILTER_VERSION
        if version is None:
            assert "feature_version" not in data
        else:
            assert data["feature_version"].shape == ()
            assert data["feature_version"].item() == version
    valid, _, errors = verify_npz_checksums(output)
    assert valid, errors


def test_preparation_refuses_one_incompatible_input_and_preserves_prior_result(tmp_path, monkeypatch):
    monkeypatch.setattr(loop, "FEATURE_VERSION", 2)
    current = _shard(tmp_path / "iter_001.npz", 4, 1)
    with pytest.raises(TrainingExclusion, match="feature version"):
        loop._prepare_training_data(current, 1, 1, set(), None, {})
    extra = tmp_path / "extra"
    extra.mkdir()
    _shard(extra / "supplement.npz", 2, 2)
    previous = _shard(tmp_path / "combined_001.npz", 2, 3)
    original = previous.read_bytes()
    with pytest.raises(TrainingExclusion, match="feature version"):
        loop._prepare_training_data(current, 1, 1, set(), extra, {})
    assert previous.read_bytes() == original


@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("version", [None, 4])
@pytest.mark.parametrize("check_only", [False, True])
def test_preflight_accounts_for_the_upcoming_export(tmp_path, monkeypatch, override, version, check_only):
    extra = tmp_path / "extra"
    extra.mkdir()
    if override:
        columns = {} if version is None else {"feature_version": version}
        np.savez(extra / "input.npz", features=np.zeros((1, 2)), **columns)
    else:
        _shard(extra / "input.npz", version, 0)
    model = tmp_path / "seed.pth"
    model.write_bytes(b"synthetic")
    args = ["loop", "--model", str(model), "--work-dir", str(tmp_path / "work"),
            "--supplemental-data-dir", str(extra)]
    if check_only:
        args.append("--check-files")
    if override:
        args.append("--allow-unchecked-games")
    monkeypatch.setattr("sys.argv", args)
    monkeypatch.setattr(loop, "_git_revision", lambda: "synthetic")
    monkeypatch.setattr(loop, "run_selfplay", lambda *a, **kw: pytest.fail("played"))
    with pytest.raises(SystemExit) as error:
        loop.main()
    assert error.value.code == loop.REFUSED_FILES


def test_cli_stops_on_late_version_error(tmp_path, monkeypatch):
    path = _shard(tmp_path / "late.npz", 4, 0)
    monkeypatch.setattr(loop, "FEATURE_VERSION", 2)
    monkeypatch.setattr(loop, "main", lambda: loop._check_feature_versions([path]))
    with pytest.raises(SystemExit) as error:
        loop._cli()
    assert error.value.code == loop.REFUSED_FILES


def test_cli_preserves_unrelated_training_exclusion(monkeypatch):
    original = TrainingExclusion("reserved game")

    def excluded():
        raise original

    monkeypatch.setattr(loop, "main", excluded)
    with pytest.raises(TrainingExclusion) as error:
        loop._cli()
    assert error.value is original


@pytest.mark.parametrize("broken_first", [True, False])
def test_cli_does_not_stop_retries_or_skip_a_truncated_shard(tmp_path, monkeypatch, broken_first):
    monkeypatch.setattr(loop, "FEATURE_VERSION", 2)
    broken = _shard(tmp_path / "partial.npz", 2, 0)
    broken.write_bytes(broken.read_bytes()[:-22])  # Cut off the ZIP end record.
    good = _shard(tmp_path / "good.npz", 2, 1)
    output = _shard(tmp_path / "combined.npz", 2, 2)
    previous = output.read_bytes()
    paths = [broken, good] if broken_first else [good, broken]
    monkeypatch.setattr(loop, "main", lambda: loop._combine_npz_files(paths, output))
    with pytest.raises(zipfile.BadZipFile):
        loop._cli()
    assert output.read_bytes() == previous
