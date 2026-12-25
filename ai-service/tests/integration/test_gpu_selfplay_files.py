"""No run of the GPU simulator overwrites the games of another, and no two games share an id.

The importer and the training export keep only one of two games with the same id.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pytest
import torch

import scripts.import_gpu_selfplay_to_db as importer
from app.db.game_replay import GameReplayDB
from app.utils.numpy_utils import safe_load_npz
from scripts import run_gpu_selfplay as script
from scripts.export_replay_dataset import main as export


class OneMoment(datetime):
    """A clock that stands still, so that all runs start in the same second."""

    @classmethod
    def now(cls, tz=None):
        return cls(2026, 1, 1, tzinfo=tz)


@pytest.fixture(autouse=True)
def same_second(monkeypatch):
    monkeypatch.setattr(script, "datetime", OneMoment)
    monkeypatch.setattr(script, "_emit_gpu_selfplay_complete", lambda **_: None)


def _run(folder: Path, seed: int) -> None:
    script.run_gpu_selfplay(
        "square8", 2, 2, str(folder), batch_size=2, max_moves=400, seed=seed, canonical_export=True,
        engine_mode="random-only",
    )


def _games(files) -> list[dict]:
    return [json.loads(line) for file in files for line in file.read_text().splitlines()]


def test_all_runs_in_one_folder_reach_the_training_file(tmp_path, monkeypatch):
    """As with --continuous: one process, one folder, one second."""
    folder = tmp_path / "games"
    _run(folder, seed=1)
    (first,) = folder.glob("*.jsonl")
    before = first.read_bytes()
    _run(folder, seed=2)

    files = sorted(folder.glob("games_square8_2p_*.jsonl"))
    assert len(files) == 2 == len(list(folder.glob("*.jsonl")))
    assert first.read_bytes() == before
    ids = {game["game_id"] for game in _games(files)}
    assert len(ids) == 4

    database = tmp_path / "games.db"
    for file in files:
        monkeypatch.setattr(sys, "argv", ["import", "--input", str(file), "--output", str(database)])
        with pytest.raises(SystemExit) as done:
            importer.main()
        assert done.value.code == 0
    assert GameReplayDB(str(database)).get_game_count() == 4

    out = tmp_path / "experimental_out.npz"
    assert export([
        "--db", str(database), "--board-type", "square8", "--num-players", "2", "--output", str(out),
        "--board-aware-encoding", "--allow-noncanonical", "--no-strict", "--min-moves", "2",
        "--single-threaded",
    ]) == 0
    with safe_load_npz(out) as data:
        assert set(map(str, data["game_ids"])) == {f"gpu_square8_{game_id}" for game_id in ids}


def test_the_same_seed_twice_keeps_both_files_and_ids_apart(tmp_path):
    """The settings may differ between the runs, and so may the games."""
    _run(tmp_path, seed=1)
    _run(tmp_path, seed=1)
    files = list(tmp_path.glob("*.jsonl"))
    assert len(files) == 2
    assert len({game["game_id"] for game in _games(files)}) == 4


def test_a_file_that_exists_is_refused_and_unchanged(tmp_path):
    file = tmp_path / "games.jsonl"
    file.write_text("finished games\n")
    generator = script.GPUSelfPlayGenerator(
        board_size=8, board_type="square8", num_players=2, batch_size=1, max_moves=400,
        device=torch.device("cpu"), canonical_export=True, engine_mode="random-only",
    )
    with pytest.raises(FileExistsError):
        generator.generate_games(1, output_file=str(file))
    assert file.read_text() == "finished games\n"


@pytest.mark.parametrize("finished", [0, 1])
def test_a_failed_run_leaves_its_finished_games_but_no_empty_file(tmp_path, monkeypatch, finished):
    generator = script.GPUSelfPlayGenerator(
        board_size=8, board_type="square8", num_players=2, batch_size=1, max_moves=400,
        device=torch.device("cpu"), canonical_export=True, engine_mode="random-only",
    )
    play = generator.generate_batch
    batches = iter(range(2))

    def fail_after_some(**kwargs):
        if next(batches) == finished:
            raise RuntimeError("no memory")
        return play(**kwargs)

    monkeypatch.setattr(generator, "generate_batch", fail_after_some)
    with pytest.raises(RuntimeError, match="no memory"):
        generator.generate_games(2, output_file=str(tmp_path / "games.jsonl"))
    files = list(tmp_path.iterdir())
    assert len(files) == len(_games(files)) == finished


def test_a_quality_tier_run_keeps_the_games_of_the_one_before(tmp_path):
    for _ in range(2):
        # One move is enough: this is about the file and the ids.
        script.run_quality_tier_selfplay("square8", 2, 1, str(tmp_path), "maxn", max_moves=1)
    files = list(tmp_path.glob("games_maxn_square8_2p_*.jsonl"))
    assert len(files) == 2
    assert len({game["game_id"] for game in _games(files)}) == 2


def test_a_game_keeps_the_versions_that_made_it(tmp_path, monkeypatch):
    """Not the versions of the program that imports it, which may be newer."""
    made_by = {"git_commit": "a" * 40, "rules_version": "1.0 (2026-01-01)"}
    monkeypatch.setattr(script, "program_version", lambda: dict(made_by))
    _run(tmp_path, seed=1)
    (file,) = tmp_path.glob("*.jsonl")
    new, old = _games([file])
    assert made_by.items() <= new["metadata"].items()

    del old["metadata"]  # As in files from before the versions were stored
    database = GameReplayDB(str(tmp_path / "games.db"))
    for game, expected in ((new, made_by), (old, dict.fromkeys(made_by, "unknown"))):
        assert importer.import_game(database, game, file.stem)
        stored = database.get_game_metadata(f"gpu_square8_{game['game_id']}")
        assert expected.items() <= json.loads(stored["metadata_json"]).items()

    script.run_quality_tier_selfplay("square8", 2, 1, str(tmp_path), "maxn", max_moves=1)
    (game,) = _games(tmp_path.glob("games_maxn_*.jsonl"))
    assert game["metadata"] == {**made_by, "move_selection": "maxn-search"}
