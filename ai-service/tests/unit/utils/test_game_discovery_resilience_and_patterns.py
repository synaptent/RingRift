"""Regression tests for GameDiscovery resilience, pattern labeling, and cache safety."""

from __future__ import annotations

import errno
import sqlite3
import threading
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.routes import human_games
from app.utils.game_discovery import GameDiscovery


def _create_minimal_replay_db(path: Path, rows: list[tuple[str, int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                winner INTEGER
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE game_moves (
                game_id TEXT NOT NULL,
                move_number INTEGER NOT NULL,
                move_json TEXT NOT NULL
            )
            """
        )
        for idx, (board_type, num_players, winner) in enumerate(rows):
            conn.execute(
                "INSERT INTO games (game_id, board_type, num_players, winner) VALUES (?, ?, ?, ?)",
                (f"g-{idx}", board_type, num_players, winner),
            )
        conn.commit()


def test_human_games_stats_survives_vanished_db_and_directory_at_db_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /human-games/stats must not 500 when a globbed DB disappears before stat() or selfplay.db is a dir."""
    # Non-wildcard central DB path is a directory, not a regular file.
    (tmp_path / "data" / "games" / "selfplay.db").mkdir(parents=True)
    # Wildcard synced DB disappears between glob/is_file and stat (TOCTOU race).
    vanishing_db = tmp_path / "data" / "games" / "node1_synced.db"
    vanishing_db.write_bytes(b"placeholder")

    discovery = GameDiscovery(root_path=tmp_path)
    monkeypatch.setattr(human_games, "get_discovery", lambda: discovery)

    real_stat = Path.stat
    stat_calls = {"count": 0}

    def flaky_stat(self: Path, *args, **kwargs):
        if self == vanishing_db:
            stat_calls["count"] += 1
            # Fail with a real ENOENT on stat to simulate TOCTOU removal during scan.
            if stat_calls["count"] >= 2:
                raise FileNotFoundError(errno.ENOENT, "No such file or directory", str(self))
        return real_stat(self, *args, **kwargs)

    with (
        patch.object(Path, "stat", autospec=True, side_effect=flaky_stat),
        patch("app.main.ADMIN_API_KEY", "test-admin-key"),
    ):
        client = TestClient(app, raise_server_exceptions=False)
        response = client.get("/api/human-games/stats", headers={"X-Admin-Key": "test-admin-key"})

    assert response.status_code == 200
    body = response.json()
    assert body["total_games"] == 0
    # After the fix, stat() happens once per matched file; even if a later probe
    # raises ENOENT/EACCES, the endpoint stays HTTP 200 instead of crashing 500.
    assert body["skipped_databases"] in (0, 1)


def test_glob_pattern_does_not_yield_directory_for_literal_db_path(tmp_path: Path) -> None:
    """Literal DB paths like data/games/selfplay.db must ignore directories."""
    (tmp_path / "data" / "games" / "selfplay.db").mkdir(parents=True)
    discovery = GameDiscovery(root_path=tmp_path)

    assert discovery.find_all_databases(use_cache=False) == []


def test_single_placeholder_db_pattern_preserves_main_label_and_scans_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """data/selfplay/canonical_{board_type}.db must be queried once while keeping main's (board_type, 2) label."""
    db_path = tmp_path / "data" / "selfplay" / "canonical_hex8.db"
    _create_minimal_replay_db(db_path, [("hex8", 2, 1), ("hex8", 3, 2)])

    discovery = GameDiscovery(root_path=tmp_path)
    real_get_counts = discovery._get_config_counts_dict
    queried_paths: list[Path] = []

    def counting_get_counts(path: Path):
        queried_paths.append(path)
        return real_get_counts(path)

    monkeypatch.setattr(discovery, "_get_config_counts_dict", counting_get_counts)

    found = discovery.find_all_databases(use_cache=False)
    assert len(found) == 1
    info = found[0]
    assert info.path == db_path
    assert info.board_type == "hex8"
    assert info.num_players == 2
    assert info.game_count == 2
    assert queried_paths == [db_path]


def test_short_alias_db_filenames_keep_main_board_type_none(tmp_path: Path) -> None:
    """Legacy hex_/sq8_/sq19_ database names must keep board_type=None as on main."""
    alias_dbs = [
        tmp_path / "data" / "games" / "hex_2p_synced.db",
        tmp_path / "data" / "games" / "sq8_3p_synced.db",
        tmp_path / "data" / "games" / "sq19_4p_synced.db",
    ]
    for db_path, n_players in zip(alias_dbs, (2, 3, 4), strict=True):
        _create_minimal_replay_db(db_path, [("hexagonal", n_players, 1)])

    discovery = GameDiscovery(root_path=tmp_path)
    by_path = {info.path: info for info in discovery.find_all_databases(use_cache=False)}

    for db_path, n_players in zip(alias_dbs, (2, 3, 4), strict=True):
        assert db_path in by_path
        assert by_path[db_path].board_type is None
        assert by_path[db_path].num_players == n_players


def test_jsonl_discovery_preserves_board_and_player_labels_for_partial_and_catchall_patterns(
    tmp_path: Path,
) -> None:
    """Catch-all and partial-placeholder JSONL patterns must not mislabel files as square8_2p."""
    catchall_hex8_4p = tmp_path / "data" / "gpu_training_hex8_4p.jsonl"
    catchall_hex8_4p.parent.mkdir(parents=True, exist_ok=True)
    catchall_hex8_4p.write_text('{"game_id": "g1"}\n', encoding="utf-8")

    hex_3p = (
        tmp_path
        / "data"
        / "selfplay"
        / "p2p_gpu"
        / "hex_3p"
        / "pull-1"
        / "games_hexagonal_3p_abc.jsonl"
    )
    hex_3p.parent.mkdir(parents=True, exist_ok=True)
    hex_3p.write_text('{"game_id": "g2"}\n{"game_id": "g3"}\n', encoding="utf-8")

    discovery = GameDiscovery(root_path=tmp_path)
    all_jsonl = discovery.find_all_jsonl_files(use_cache=False)
    by_path = {info.path: info for info in all_jsonl}

    assert catchall_hex8_4p in by_path
    assert by_path[catchall_hex8_4p].board_type == "hex8"
    assert by_path[catchall_hex8_4p].num_players == 4

    assert hex_3p in by_path
    assert by_path[hex_3p].board_type == "hexagonal"
    assert by_path[hex_3p].num_players == 3

    assert [j.path for j in discovery.find_jsonl_for_config("hex8", 4, use_cache=False)] == [
        catchall_hex8_4p
    ]
    assert [j.path for j in discovery.find_jsonl_for_config("hexagonal", 3, use_cache=False)] == [
        hex_3p
    ]
    assert discovery.find_jsonl_for_config("square8", 2, use_cache=False) == []


def test_cache_returns_isolated_copies_under_concurrent_access(tmp_path: Path) -> None:
    """Mutating a returned discovery list must not corrupt cached results across threads."""
    db_path = tmp_path / "data" / "games" / "hex8_2p.db"
    _create_minimal_replay_db(db_path, [("hex8", 2, 1)])

    discovery = GameDiscovery(root_path=tmp_path)
    first = discovery.find_all_databases(use_cache=True)
    assert len(first) == 1
    first.clear()

    second = discovery.find_all_databases(use_cache=True)
    assert len(second) == 1

    errors: list[Exception] = []

    def worker() -> None:
        try:
            for _ in range(15):
                items = discovery.find_all_databases(use_cache=True)
                assert len(items) == 1
                discovery.clear_cache()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
