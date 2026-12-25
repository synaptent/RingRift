"""Tests for pre-commit orphan sweep safety in scripts/consolidate_jsonl_databases.py."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from scripts import consolidate_jsonl_databases
from tests.fixtures.replay_check import every_game_passes


@pytest.fixture(autouse=True)
def _every_game_passes(monkeypatch):
    every_game_passes(monkeypatch)


def _insert_saved_position_game(db_path: Path, game_id: str) -> None:
    """Insert a game recorded only as an initial state / saved position (no game_moves)."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            INSERT INTO games (
                game_id, board_type, num_players, created_at, game_status,
                winner, total_moves, total_turns, source
            ) VALUES (?, 'square8', 2, '2026-12-23T00:00:00Z', 'active', NULL, 0, 0, 'saved_position')
            """,
            (game_id,),
        )
        conn.execute(
            """
            INSERT INTO game_initial_state (game_id, initial_state_json, compressed)
            VALUES (?, ?, 0)
            """,
            (game_id, json.dumps({"board": "square8", "saved": True})),
        )
        conn.commit()
    finally:
        conn.close()


def _create_source_db(db_path: Path, game_ids: list[str]) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        consolidate_jsonl_databases.ensure_canonical_schema(db_path)
        for idx, gid in enumerate(game_ids):
            conn.execute(
                """
                INSERT INTO games (
                    game_id, board_type, num_players, created_at, game_status,
                    winner, total_moves, total_turns, source
                ) VALUES (?, 'square8', 2, '2026-12-23T01:00:00Z', 'completed', 1, 6, 6, 'selfplay')
                """,
                (gid,),
            )
            for m in range(6):
                mj = json.dumps({"type": "place_ring", "to": {"x": m, "y": idx}})
                conn.execute(
                    """
                    INSERT INTO game_moves (game_id, move_number, player, move_type, move_json)
                    VALUES (?, ?, ?, 'place_ring', ?)
                    """,
                    (gid, m, (m % 2) + 1, mj),
                )
        conn.commit()
    finally:
        conn.close()


def test_precommit_sweep_preserves_preexisting_saved_position_game_on_stale_existing_ids(
    tmp_path: Path,
) -> None:
    """A pre-existing destination game without game_moves must never be deleted by the sweep."""
    src_db = tmp_path / "jsonl_aggregated.db"
    dest_db = tmp_path / "canonical_square8_2p.db"

    consolidate_jsonl_databases.ensure_canonical_schema(dest_db)
    _insert_saved_position_game(dest_db, "saved-pos-1")
    _create_source_db(src_db, ["saved-pos-1", "new-game-1"])

    # Simulate stale/empty existing_ids (direct caller, concurrent writer, or transient read error)
    existing_ids: set[str] = set()
    stats = consolidate_jsonl_databases.merge_games(
        source_db=src_db,
        dest_db=dest_db,
        board_type="square8",
        num_players=2,
        existing_ids=existing_ids,
    )

    assert stats.games_duplicate == 1
    assert stats.games_merged == 1
    assert stats.errors == []

    conn = sqlite3.connect(str(dest_db))
    try:
        games = {
            row[0]: (row[1], row[2], row[3])
            for row in conn.execute(
                "SELECT game_id, game_status, total_moves, source FROM games"
            ).fetchall()
        }
        assert "saved-pos-1" in games, "Pre-existing saved-position game was deleted!"
        assert games["saved-pos-1"] == ("active", 0, "saved_position")
        assert games["new-game-1"] == ("completed", 6, "selfplay")

        saved_state = conn.execute(
            "SELECT initial_state_json FROM game_initial_state WHERE game_id = 'saved-pos-1'"
        ).fetchone()
        assert saved_state is not None
        assert json.loads(saved_state[0]) == {"board": "square8", "saved": True}

        new_moves = conn.execute(
            "SELECT COUNT(*) FROM game_moves WHERE game_id = 'new-game-1'"
        ).fetchone()[0]
        assert new_moves == 6
    finally:
        conn.close()


def test_precommit_sweep_preserves_preexisting_game_when_parent_insert_ignored(
    tmp_path: Path,
) -> None:
    """Even when a BEFORE INSERT trigger ignores a pre-existing row, sweep must not delete it."""
    src_db = tmp_path / "jsonl_aggregated.db"
    dest_db = tmp_path / "canonical_square8_2p.db"

    consolidate_jsonl_databases.ensure_canonical_schema(dest_db)
    _insert_saved_position_game(dest_db, "saved-pos-2")
    _create_source_db(src_db, ["saved-pos-2", "new-game-2"])

    # Known existing_ids case: also must preserve saved-pos-2
    existing_ids = consolidate_jsonl_databases.get_existing_game_ids(dest_db)
    assert existing_ids == {"saved-pos-2"}

    stats = consolidate_jsonl_databases.merge_games(
        source_db=src_db,
        dest_db=dest_db,
        board_type="square8",
        num_players=2,
        existing_ids=existing_ids,
    )

    assert stats.games_duplicate == 1
    assert stats.games_merged == 1
    assert stats.errors == []

    conn = sqlite3.connect(str(dest_db))
    try:
        ids = {row[0] for row in conn.execute("SELECT game_id FROM games").fetchall()}
        assert ids == {"saved-pos-2", "new-game-2"}
    finally:
        conn.close()


def test_precommit_sweep_still_removes_orphan_inserted_in_this_run_only(
    tmp_path: Path,
) -> None:
    """Sweep removes a row inserted in THIS run if its moves vanish before commit, not pre-existing ones."""
    src_db = tmp_path / "jsonl_aggregated.db"
    dest_db = tmp_path / "canonical_square8_2p.db"

    consolidate_jsonl_databases.ensure_canonical_schema(dest_db)
    _insert_saved_position_game(dest_db, "preexisting-saved")
    _create_source_db(src_db, ["preexisting-saved", "run-game-1", "run-game-2"])

    # Trigger that deletes run-game-1's moves when run-game-2 is inserted later in the same run
    conn = sqlite3.connect(str(dest_db))
    try:
        conn.execute(
            """
            CREATE TRIGGER wipe_run_game_1_moves_on_game_2
            AFTER INSERT ON games
            WHEN NEW.game_id = 'run-game-2'
            BEGIN
                DELETE FROM game_moves WHERE game_id = 'run-game-1';
            END;
            """
        )
        conn.commit()
    finally:
        conn.close()

    stats = consolidate_jsonl_databases.merge_games(
        source_db=src_db,
        dest_db=dest_db,
        board_type="square8",
        num_players=2,
        existing_ids=set(),
    )

    conn = sqlite3.connect(str(dest_db))
    try:
        ids = {row[0] for row in conn.execute("SELECT game_id FROM games").fetchall()}
        assert "preexisting-saved" in ids, "Pre-existing game must never be deleted"
        assert "run-game-1" not in ids, "Orphan inserted in this run should be swept"
        assert "run-game-2" in ids, "Valid game inserted in this run should remain"
        assert conn.execute("SELECT COUNT(*) FROM game_moves WHERE game_id = 'run-game-2'").fetchone()[0] == 6
    finally:
        conn.close()

    assert stats.games_duplicate == 1
    assert stats.games_merged == 1
    assert any("Removed 1 orphan games" in err for err in stats.errors)
