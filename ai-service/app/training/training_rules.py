"""Keep games with other rules than the networks' own out of training data.

New games on the site have points, a points target and other ring counts since 28 December
2026 (``rulesOptions``; see docs/rules/STANDARD_RULES.md). The networks are trained on games
without these options. The position alone doesn't show which rules a game has, so a network
that learns from both gets results that contradict each other.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import zlib
from collections.abc import Container, Iterable
from typing import TYPE_CHECKING

from app.rules.history_validation import noncanonical_rules_options
from app.training.checked_games import failing_games, game_problem

if TYPE_CHECKING:
    from app.models import GameState

logger = logging.getLogger(__name__)

OTHER_RULES = "other_rules"  # The reason, as those in replay_filter.py


def has_other_rules(state: GameState) -> bool:
    """Whether a game that starts like this has other rules than the networks are trained on."""
    return bool(noncanonical_rules_options(state.rules_options, state.board_type))


def _stored_game_has_other_rules(conn: sqlite3.Connection, game_id: str) -> bool:
    """A start that is missing or can't be read says nothing about the rules. The replay check finds those games."""
    from app.db.replay_serialization import _decompress_json

    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    try:
        row = cursor.execute("SELECT * FROM game_initial_state WHERE game_id = ?", (game_id,)).fetchone()
    except sqlite3.OperationalError:  # No such table
        return False
    if row is None:
        return False
    try:
        # Databases of earlier versions don't have the column compressed
        compressed = "compressed" in row.keys() and row["compressed"]  # noqa: SIM118
        raw = row["initial_state_json"]
        start = json.loads(_decompress_json(raw) if compressed else raw)
        # Cached features can bypass BoardState validation. The board itself
        # can carry joined edges even when the recording has no rulesOptions.
        board = start.get("board")
        if isinstance(board, dict) and (board.get("edges") or board.get("territoryJoins")):
            return True
        options = start.get("rulesOptions", start.get("rules_options"))
        board_type = start.get("boardType", start.get("board_type"))
    except (ValueError, OSError, EOFError, zlib.error, TypeError, AttributeError):
        return False
    return bool(noncanonical_rules_options(options, board_type))


def other_rules_games(conn: sqlite3.Connection, game_ids: Iterable[str]) -> dict[str, str]:
    """Those of the games of an open database that have other rules, each with the reason."""
    game_ids = list(game_ids)
    found = {game_id: OTHER_RULES for game_id in game_ids if _stored_game_has_other_rules(conn, game_id)}
    if found:
        logger.warning(
            f"Left out {len(found)} of {len(game_ids)} games with other rules than the networks are trained on, "
            f"such as {next(iter(found))}"
        )
    return found


def training_problem(
    conn: sqlite3.Connection, game_id: str, marked: Container[str], allow_unchecked: bool
) -> str | None:
    """Why a stored game may not be used for training, or None. Marked games already passed the replay check."""
    if _stored_game_has_other_rules(conn, game_id):
        return OTHER_RULES
    return None if allow_unchecked or game_id in marked else game_problem(conn, game_id)


def games_to_leave_out(conn: sqlite3.Connection, game_ids: Iterable[str], allow_unchecked: bool) -> dict[str, str]:
    """Those of the games that may not be used for training, each with its problem."""
    game_ids = list(game_ids)
    found = other_rules_games(conn, game_ids)
    if not allow_unchecked:
        found |= failing_games(conn, [game_id for game_id in game_ids if game_id not in found])
    return found
