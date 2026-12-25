"""The training export finds the hexagonal games of the job manager, and never takes hex8 for hexagonal."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from app.db.game_replay import GameReplayDB
from app.utils.game_discovery import GameDiscovery


def _database(root: Path, folder: str, *boards: str, players: int = 2) -> Path:
    """Store one won game per board, without its moves. The search reads the winner, not the status."""
    path = root / "data/selfplay/p2p_gpu" / folder / "job" / "games.db"
    path.parent.mkdir(parents=True)
    GameReplayDB(str(path)).close()
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.executemany(
            "INSERT INTO games (game_id, board_type, num_players, winner, created_at, game_status, "
            "total_moves, total_turns, schema_version) VALUES (?, ?, ?, 1, '2026-01-01', 'active', 9, 9, 1)",
            [(f"{board}-{number}", board, players) for number, board in enumerate(boards)],
        )
    return path


def _found(root: Path, board: str, players: int = 2) -> dict[Path, int]:
    # As scripts/export_replay_dataset.py --use-discovery: databases without a game are left out
    databases = GameDiscovery(root).find_databases_for_config(board, players)
    return {info.path: info.game_count for info in databases if info.game_count}


def test_both_folder_names_are_found_and_hex8_stays_apart(tmp_path):
    job_manager = _database(tmp_path, "hex_2p", "hexagonal", "hexagonal")
    usual = _database(tmp_path, "hexagonal_2p", "hexagonal")
    small = _database(tmp_path, "hex8_2p", "hex8", "hex8", "hex8")
    three = _database(tmp_path, "hex_3p", "hexagonal", players=3)

    assert _found(tmp_path, "hexagonal") == {job_manager: 2, usual: 1}
    assert _found(tmp_path, "hex8") == {small: 3}
    assert _found(tmp_path, "hexagonal", 3) == {three: 1}
    for board in ("square8", "square19"):
        assert _found(tmp_path, board) == {}
    assert GameDiscovery(tmp_path).count_games_by_config().by_config == {
        "hexagonal_2p": 3, "hex8_2p": 3, "hexagonal_3p": 1
    }


@pytest.mark.parametrize("stored, board", [("hex8", "hexagonal"), ("hexagonal", "hex8")])
def test_a_game_in_the_wrong_folder_is_not_taken_for_the_other_board(tmp_path, stored, board):
    for folder in ("hex_2p", "hexagonal_2p", "hex8_2p"):
        _database(tmp_path, folder, stored)
    assert _found(tmp_path, board) == {}
