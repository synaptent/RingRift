"""Bounded choice reads for replay upload verification."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import sqlite3

    from app.db.game_replay import GameReplayDB


def read_recorded_choices(db: GameReplayDB, game_id: str, expected_count: int) -> list[sqlite3.Row]:
    """Read one extra row to detect surplus choices, including on an empty submission."""
    with db._get_conn() as conn:
        return conn.execute(
            """
            SELECT move_number, choice_type, player, options_json, selected_option_json, ai_reasoning
            FROM game_choices
            WHERE game_id = ?
            ORDER BY move_number, choice_type
            LIMIT ?
            """,
            (game_id, expected_count + 1),
        ).fetchall()
