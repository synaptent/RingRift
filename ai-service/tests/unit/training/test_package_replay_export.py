"""Both public entry points must export through the replay-checked offline path."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from app.training.data_quality import verify_npz_checksums
from app.training.export import ExportConfig, ExportOrchestrator, ExportResult, FilterConfig, export_dataset
from tests.unit.training.test_equal_games import _play, _store


@pytest.fixture(scope="module")
def games():
    return _play(1), _play(2)


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    manifest = Mock(side_effect=AssertionError("package exports are local"))
    monkeypatch.setattr("app.distributed.cluster_manifest.get_cluster_manifest", manifest)
    monkeypatch.setattr("app.training.canonical_sources.AI_SERVICE_ROOT", tmp_path)
    monkeypatch.delenv("RINGRIFT_MAX_EXPORT_SAMPLES", raising=False)
    yield
    manifest.assert_not_called()


def test_simple_export_then_append_keeps_existing_rows_and_skips_duplicates(tmp_path, games):
    source = _store(tmp_path / "a.db", games[0], "a")
    target = tmp_path / "experimental_rows.npz"
    progress = []
    result = export_dataset(
        [str(source)], "hex8", 2, str(target), encoder_version="v2", sample_every=2, min_moves=3,
        max_games=1, progress_callback=progress.append,
    )
    assert isinstance(result, ExportResult) and result.success
    assert result.output_path == target and result.total_games == 1 and result.total_samples > 1
    assert len(progress) == 1
    assert progress[0].games_processed == progress[0].databases_total == progress[0].databases_processed == 1
    assert progress[0].samples_collected == result.total_samples
    with np.load(target) as data:
        assert data["analysis_only"].item() is True
        assert data["features"].shape == result.arrays["features"]
        assert data["move_numbers"].tolist() == list(range(0, len(games[0][1]), 2))
        first = data["features"]
    second = _store(tmp_path / "b.db", games[0], "copy")
    _store(second, games[1], "other")
    added = export_dataset([second], "hex8", 2, target, append=True, encoder_version="v2", sample_every=2)
    assert added.success and added.total_games == 2 and added.total_samples > result.total_samples
    assert added.deduplicated_games == 1
    with np.load(target) as data:
        np.testing.assert_array_equal(data["features"][:len(first)], first)
        assert data["features"].shape[0] == added.total_samples
    assert verify_npz_checksums(target)[0]
    before = target.read_bytes()
    duplicate = export_dataset([source], "hex8", 2, target, append=True, encoder_version="v2")
    assert not duplicate.success and duplicate.total_samples == 0 and duplicate.deduplicated_games == 1
    assert duplicate.error and target.read_bytes() == before


def test_configured_export_honors_filters_and_keeps_progress_snapshots(tmp_path, games):
    paths = [_store(tmp_path / f"{i}.db", game, str(i)) for i, game in enumerate(games)]
    target = tmp_path / "experimental_rows.npz"
    config = ExportConfig("hex8", 2, target, encoder_version="v2")
    orchestrator = ExportOrchestrator()
    filters = FilterConfig(max_move_index=0, include_sources={"selfplay"}, min_game_length=3)
    snapshots = []
    result = orchestrator.export(paths, config, filters, progress_callback=snapshots.append)
    assert result.success and result.total_samples == result.total_games == 2
    assert [(p.games_processed, p.samples_collected) for p in snapshots] == [(1, 1), (2, 2)]
    assert [p.current_database for p in snapshots] == list(map(str, paths))
    assert result.partial_games == 2
    with np.load(target) as data:
        assert data["move_numbers"].tolist() == [0, 0]
    before = target.read_bytes()
    skipped = orchestrator.export(paths, config, FilterConfig(exclude_sources={"selfplay"}))
    assert not skipped.success and skipped.filtered_games == 2
    assert target.read_bytes() == before


def test_failed_callback_does_not_publish_or_mistake_old_rows_for_success(tmp_path, games):
    source = _store(tmp_path / "a.db", games[0], "a")
    target = tmp_path / "experimental_rows.npz"
    target.write_bytes(b"prior")
    result = export_dataset([source], "hex8", 2, target, progress_callback=Mock(side_effect=RuntimeError("stop")))
    assert not result.success and "stop" in result.error
    assert result.total_samples == 0 and target.read_bytes() == b"prior"


def test_ungated_sources_cannot_become_training_data(tmp_path, games):
    source = _store(tmp_path / "a.db", games[0], "a")
    target = tmp_path / "training.npz"
    result = export_dataset([source], "hex8", 2, target)
    assert not result.success and "canonical" in result.error.lower()
    assert not target.exists()


def test_no_script_dependency_and_no_process_setting_left_behind(tmp_path, monkeypatch, games):
    source = _store(tmp_path / "a.db", games[0], "a")
    monkeypatch.setitem(sys.modules, "scripts.export_replay_dataset", None)
    monkeypatch.delenv("RINGRIFT_FORCE_CPU", raising=False)
    config = ExportConfig("hex8", 2, tmp_path / "experimental_rows.npz", max_samples=2)
    result = ExportOrchestrator().export([source], config)
    assert result.success and result.total_samples == 2 and result.partial_games == 1
    assert "RINGRIFT_FORCE_CPU" not in os.environ


def test_cutoff_before_the_last_row_counts_a_partial_game(tmp_path, games):
    source = _store(tmp_path / "a.db", games[0], "a")
    config = ExportConfig("hex8", 2, tmp_path / "experimental_rows.npz", encoder_version="v2")
    filters = FilterConfig(max_move_index=len(games[0][1]) - 2)
    result = ExportOrchestrator().export([source], config, filters)
    assert result.success and result.partial_games == 1
    assert result.total_samples == len(games[0][1]) - 1


@pytest.mark.parametrize("entry", ["export_replay_dataset", "data_prep", "build_canonical_dataset"])
def test_documented_script_entry_needs_no_project_pythonpath(tmp_path, entry):
    command = Path(__file__).resolve().parents[3] / "scripts" / f"{entry}.py"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    run = subprocess.run(
        [sys.executable, str(command), "--help"], cwd=tmp_path, env=env, text=True,
        capture_output=True, timeout=60, check=False,
    )
    assert run.returncode == 0, run.stderr
    assert "--board-type" in run.stdout
    if entry != "build_canonical_dataset":
        assert "--max-samples" in run.stdout


def test_alias_cannot_replace_a_source(tmp_path, games):
    source = _store(tmp_path / "experimental_source.db", games[0], "a")
    target = tmp_path / "experimental_rows.npz"
    target.symlink_to(source)
    result = export_dataset([source], "hex8", 2, target)
    assert not result.success and "replace" in result.error
    assert target.is_symlink() and target.samefile(source)


def test_training_path_uses_canonical_gate_and_excludes_held_out_game_copies(tmp_path, monkeypatch, games):
    source = _store(tmp_path / "a.db", games[0], "training_copy")
    _store(source, games[1], "kept")
    evaluation = _store(tmp_path / "b.db", games[0], "match", source="tournament")
    # Only the gate is stubbed. The replay filter still checks the generated moves.
    gate = Mock()
    monkeypatch.setattr("app.training.canonical_sources.enforce_canonical_sources", gate)
    target = tmp_path / "training.npz"
    result = export_dataset([source, evaluation], "hex8", 2, target)
    gate.assert_called_once_with([source, evaluation])
    assert result.success and result.total_games == 1
    with np.load(target, allow_pickle=True) as data:
        assert set(data["game_ids"]) == {"kept"}


def test_package_reuses_readers_for_other_copies_and_closes_them(tmp_path, games, monkeypatch):
    from app.db.game_replay import GameReplayDB
    from tests.unit.training.test_equal_games import _add_probabilities

    first = _store(tmp_path / "a.db", games[0], "a")
    second = _store(tmp_path / "b.db", games[0], "b")
    _add_probabilities(second, games[0], "b", 2)
    target = tmp_path / "experimental_rows.npz"
    opened = []
    original = GameReplayDB.__init__

    def track(self, *args, **kwargs):
        assert kwargs.get("read_only")
        original(self, *args, **kwargs)
        opened.append(self)

    monkeypatch.setattr(GameReplayDB, "__init__", track)
    result = export_dataset([first, second], "hex8", 2, target, encoder_version="v2")
    assert result.success and result.deduplicated_games == 1
    assert len(opened) == 2 and all(reader._closed for reader in opened)
    with np.load(target, allow_pickle=True) as data:
        assert set(data["game_ids"]) == {"b"}


@pytest.mark.parametrize("option", [{"include_intermediate": False}, {"augment_symmetries": True}])
def test_unsupported_transform_is_never_silently_ignored(tmp_path, option):
    config = ExportConfig("hex8", 2, tmp_path / "experimental_rows.npz", **option)
    result = ExportOrchestrator().export([tmp_path / "source.db"], config)
    assert not result.success and next(iter(option)) in result.error
    assert not config.output_path.exists()


@pytest.mark.parametrize("canonical_names", [True, False])
def test_canonical_output_requires_the_same_source_names_as_the_cli(tmp_path, games, monkeypatch, canonical_names):
    from scripts.export_replay_dataset import _enforce_canonical_db_policy

    # Isolate the filename rule from the separate registry and parity checks.
    gate = Mock()
    monkeypatch.setattr("app.training.canonical_sources.enforce_canonical_sources", gate)
    first = _store(tmp_path / "canonical_hex8.db", games[0], "first")
    second = _store(tmp_path / ("canonical_other.db" if canonical_names else "legacy_other.db"), games[1], "second")
    target = tmp_path / "canonical_rows.npz"
    sources = [first, second]
    if canonical_names:
        _enforce_canonical_db_policy(list(map(str, sources)), str(target), allow_noncanonical=False)
        result = export_dataset(sources, "hex8", 2, target)
        assert result.success and result.total_games == 2
        gate.assert_called_once_with(sources)
    else:
        with pytest.raises(SystemExit, match="legacy_other.db") as rejection:
            _enforce_canonical_db_policy(list(map(str, sources)), str(target), allow_noncanonical=False)
        target.write_bytes(b"keep")
        result = export_dataset(sources, "hex8", 2, target)
        assert not result.success and result.error == str(rejection.value)
        assert target.read_bytes() == b"keep"
