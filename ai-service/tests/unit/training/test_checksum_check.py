"""Training stops if its data doesn't fit the checksums of the export."""

from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from app.training import data_quality
from app.training.data_quality import (
    compute_array_checksum,
    compute_npz_checksums,
    embed_checksums_in_save_kwargs,
    verify_npz_checksums,
)
from app.training.npz_combiner import NPZCombinerConfig, combine_npz_files
from app.training.source_weighting import add_engine_mode_to_npz
from app.training.train_cli import parse_args
from app.training.train_validation import validate_data_checksums, validate_npz_structure_files
from scripts.compare_soft_hard_policy import convert_soft_to_hard
from scripts.create_synthetic_soft_targets import convert_hard_to_soft
from scripts.ingest_policy_selfplay import _augment_npz_with_manifest
from scripts.merge_training_datasets import merge_datasets
from tests.unit.training.test_val_split_by_game import _config, _pipeline, _write_npz

AI_SERVICE = Path(__file__).resolve().parents[3]


def _columns(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as data:  # Written by these tests
        return {name: data[name] for name in data.files}


def _export(path: Path, seed: int = 0) -> Path:
    """A small file with checksums, like the one of an export."""
    _write_npz(path, seed=seed)
    columns = _columns(path)
    columns.update({
        "board_type": np.asarray("square8"), "metadata": np.asarray({"sample_count": len(columns["values"])}),
        "game_ids": np.asarray([f"{seed}-{name}" for name in columns["game_ids"]]),
    })
    np.savez(path, **embed_checksums_in_save_kwargs(columns))
    return path


def _damage(path: Path, column: str = "values") -> Path:
    columns = _columns(path)
    columns[column] = columns[column].copy()
    columns[column][0] = 0.5
    np.savez(path, **columns)
    return path


@pytest.mark.parametrize("use_streaming", [False, True])
def test_training_stops_if_a_column_does_not_fit(tmp_path, use_streaming, caplog) -> None:
    path = _export(tmp_path / "a.npz")
    assert _pipeline(path, use_streaming=use_streaming, config=_config()) is not None
    _damage(path)
    with pytest.raises(ValueError, match=r"a\.npz: Checksum mismatch for values(.|\n)*new export") as error:
        _pipeline(path, use_streaming=use_streaming, config=_config())
    assert "globals" not in str(error.value)

    assert _pipeline(path, use_streaming=use_streaming, config=_config(), allow_checksum_mismatch=True) is not None
    assert "Checksum mismatch for values" in caplog.text


@pytest.mark.parametrize("use_streaming", [False, True])
def test_each_computer_checks_its_own_copy(tmp_path, use_streaming, monkeypatch) -> None:
    path = _damage(_export(tmp_path / "a.npz"))
    options = {"use_streaming": use_streaming, "config": _config(), "is_main": False}
    monkeypatch.setenv("LOCAL_RANK", "1")  # The first process of this computer checks
    assert _pipeline(path, **options) is not None
    monkeypatch.setenv("LOCAL_RANK", "0")
    with pytest.raises(ValueError, match=r"Checksum mismatch for values(.|\n)*combining them again"):
        _pipeline(path, **options)


def test_streaming_checks_every_file_of_the_folder(tmp_path) -> None:
    unused, folder = _damage(_export(tmp_path / "unused.npz")), tmp_path / "data"
    folder.mkdir()
    _export(folder / "a.npz")
    _export(folder / "b.npz", seed=1)
    assert _pipeline(unused, use_streaming=True, config=_config(), data_dir=str(folder)) is not None
    _damage(folder / "b.npz")
    with pytest.raises(ValueError, match=r"b\.npz: Checksum mismatch"):
        _pipeline(unused, use_streaming=True, config=_config(), data_dir=str(folder))


def test_a_column_without_a_checksum_is_named(tmp_path) -> None:
    """Earlier appends left out the one of max_policy_index."""
    path = _export(tmp_path / "a.npz")
    np.savez(path, **_columns(path), max_policy_index=np.asarray(7))
    with pytest.raises(ValueError, match=r"a\.npz: No checksum for max_policy_index"):
        validate_data_checksums([str(path)])


def test_files_that_cannot_be_checked_are_named(tmp_path, caplog) -> None:
    _write_npz(tmp_path / "old.npz")
    (tmp_path / "a.h5").write_bytes(b"x")
    with caplog.at_level(logging.WARNING):
        results = validate_data_checksums([str(tmp_path / "old.npz"), str(tmp_path / "a.h5")])
    assert results == {str(tmp_path / "old.npz"): (True, [])}
    assert "old.npz was not checked for damage: it has no checksums" in caplog.text
    assert "a.h5 was not checked for damage" in caplog.text


def test_an_unreadable_file_stops_training(tmp_path) -> None:
    path = _export(tmp_path / "a.npz")
    path.write_bytes(path.read_bytes()[:-200])
    with pytest.raises(ValueError, match="Failed to load NPZ"):
        validate_data_checksums([str(path)])


def test_reading_in_pieces_gives_the_same_checksums(tmp_path, monkeypatch) -> None:
    ragged = np.empty(3, dtype=object)
    ragged[:] = [np.arange(count, dtype=np.int32) for count in (1, 2, 3)]
    columns = {
        "numbers": np.arange(1000, dtype=np.float32).reshape(10, 100), "columns_first": np.asfortranarray(np.eye(5)),
        "text": np.asarray(["a", "bcd"]), "one": np.asarray(7), "none": np.zeros((0, 4)), "ragged": ragged,
        "same_length": np.array([[1], [2]], dtype=object), "yes": np.asarray(True), "names": np.array(["x", "y"], dtype=object),
    }
    np.savez_compressed(tmp_path / "a.npz", **columns)
    monkeypatch.setattr(data_quality, "CHECKSUM_PIECE_BYTES", 7)
    valid, computed, errors = verify_npz_checksums(tmp_path / "a.npz", compute_npz_checksums(columns))
    assert valid, errors
    assert computed == {name: compute_array_checksum(column) for name, column in columns.items()}


def _combine(sources, out):
    result = combine_npz_files(sources, out, config=NPZCombinerConfig(freshness_weight=1.0))
    if not result.success:
        raise ValueError(result.error)


def _ingest(sources, out):
    shutil.copy(sources[0], out)
    _augment_npz_with_manifest(out, {"board_type": "square8", "num_players": 2, "provenance": {}})


@pytest.mark.parametrize("write", [
    _combine,
    lambda sources, out: merge_datasets(sources, out, verbose=False),
    lambda sources, out: add_engine_mode_to_npz(str(sources[0]), str(out)),
    lambda sources, out: convert_soft_to_hard(str(sources[0]), str(out)),
    _ingest,
], ids=["combine", "merge", "engine_mode", "hard", "ingest"])
def test_programs_that_change_a_file_give_it_new_checksums(tmp_path, write) -> None:
    sources = [_export(tmp_path / "a.npz"), _export(tmp_path / "b.npz", seed=1)]
    write(sources, tmp_path / "out.npz")
    valid, computed, errors = verify_npz_checksums(tmp_path / "out.npz")
    assert valid, errors
    assert computed

    for source in sources:
        _damage(source)
    with pytest.raises(ValueError):  # Else a damaged file would get right checksums
        write(sources, tmp_path / "other.npz")


def test_the_combined_file_names_the_sources_that_were_left_out(tmp_path) -> None:
    sources = [_export(tmp_path / "a.npz"), _damage(_export(tmp_path / "b.npz", seed=1)), tmp_path / "c.npz"]
    sources[2].write_bytes(sources[0].read_bytes()[:-200])  # Cut off
    out, config = tmp_path / "out.npz", NPZCombinerConfig(freshness_weight=1.0)
    result = combine_npz_files(sources, out, config=config)
    assert result.success and result.metadata["source_count"] == 1
    combined = _columns(out)
    assert {str(game)[0] for game in combined["game_ids"]} == {"0"}  # Only games of a.npz
    metadata = combined["metadata"].item()
    assert metadata["source_files"] == [str(sources[0])]
    assert set(metadata["sources_left_out"]) == {str(sources[1]), str(sources[2])}
    assert "Checksum mismatch for values" in metadata["sources_left_out"][str(sources[1])]

    before = out.read_bytes()
    result = combine_npz_files(sources[1:], out, config=config)
    assert not result.success and "Checksum mismatch for values" in result.error
    assert out.read_bytes() == before


def test_the_structure_check_runs(tmp_path) -> None:
    """It looked for a module that doesn't exist, and then found nothing wrong in any file."""
    good, bad = _export(tmp_path / "a.npz"), tmp_path / "b.npz"
    np.savez(bad, features=np.zeros((3, 2)), values=np.zeros(2))
    results = validate_npz_structure_files([str(good), str(bad)])
    assert results[str(good)].valid, results[str(good)].errors
    assert not results[str(bad)].valid
    with pytest.raises(ValueError, match="structure validation FAILED"):
        validate_npz_structure_files([str(bad)], fail_on_invalid=True)


def test_synthetic_soft_targets_get_new_checksums(tmp_path) -> None:
    source, columns = tmp_path / "a.npz", {}
    columns["policy_indices"], columns["policy_values"] = np.arange(1, 21).reshape(20, 1), np.ones((20, 1))
    np.savez(source, **embed_checksums_in_save_kwargs(columns))
    convert_hard_to_soft(str(source), str(tmp_path / "out.npz"))
    valid, computed, errors = verify_npz_checksums(tmp_path / "out.npz")
    assert valid, errors
    assert computed


def test_only_a_person_can_switch_the_check_off(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["train"])
    assert parse_args([]).allow_checksum_mismatch is False
    assert parse_args(["--allow-checksum-mismatch"]).allow_checksum_mismatch is True
    users = {
        path.relative_to(AI_SERVICE).as_posix()
        for folder in ("app", "scripts") for kind in ("*.py", "*.sh") for path in (AI_SERVICE / folder).rglob(kind)
        if "--allow-checksum-mismatch" in path.read_text(errors="ignore")
    }
    assert users == {"app/training/train_cli.py", "app/training/train_validation.py"}
