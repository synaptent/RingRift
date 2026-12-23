"""Indexed reads for replay upload verification."""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.db.replay_serialization import _decompress_json

if TYPE_CHECKING:
    import sqlite3

    from app.db.game_replay import GameReplayDB


def read_recorded_final_state(db: GameReplayDB, game_id: str, move_count: int) -> str | None:
    """Read the writer's final row, never an earlier cached or reconstructed board."""
    with db._get_conn() as conn:
        row = conn.execute(
            "SELECT state_json, compressed FROM game_state_snapshots WHERE game_id=? AND move_number=?",
            (game_id, max(0, move_count - 1)),
        ).fetchone()
    return _snapshot_json(row)


def read_recorded_initial_state(db: GameReplayDB, game_id: str) -> str | None:
    """Read without the legacy reader's coercions, defaults or state synthesis."""
    with db._get_conn() as conn:
        row = conn.execute(
            "SELECT initial_state_json AS state_json, compressed FROM game_initial_state WHERE game_id=?",
            (game_id,),
        ).fetchone()
    return _snapshot_json(row)


def _snapshot_json(row: sqlite3.Row | None) -> str | None:
    if row is None:
        return None
    data = row["state_json"]
    if row["compressed"] == 1 and isinstance(data, bytes):
        return _decompress_json(data)
    if row["compressed"] == 0 and isinstance(data, str):
        return data
    return None


def read_recorded_phases(db: GameReplayDB, game_id: str) -> dict[int, str]:
    """The tracked writer saves the actual phase before each action separately."""
    with db._get_conn() as conn:
        return dict(conn.execute(
            "SELECT move_number, phase_before FROM game_history_entries WHERE game_id=?",
            (game_id,),
        ))
