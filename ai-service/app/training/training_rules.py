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
from collections.abc import Iterable
from typing import TYPE_CHECKING

from app.rules.history_validation import noncanonical_rules_options

if TYPE_CHECKING:
    from app.models import GameState

logger = logging.getLogger(__name__)

OTHER_RULES = "other_rules"  # The reason, as those in replay_filter.py


def has_other_rules(state: GameState) -> bool:
    """Whether a game that starts like this has other rules than the networks are trained on."""
    return bool(noncanonical_rules_options(state.rules_options, state.board_type))


def other_rules_games(conn: sqlite3.Connection, game_ids: Iterable[str]) -> dict[str, str]:
    """Those of the games of an open database that have other rules, each with the reason.

    A start that is missing or can't be read says nothing about the rules. The replay check
    finds those games.
    """
    from app.db.replay_serialization import _decompress_json

    game_ids = list(game_ids)
    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    found = {}
    for game_id in game_ids:
        try:
            row = cursor.execute("SELECT * FROM game_initial_state WHERE game_id = ?", (game_id,)).fetchone()
        except sqlite3.OperationalError:  # No such table
            break
        if row is None:
            continue
        try:
            # Databases of earlier versions don't have the column compressed
            compressed = "compressed" in row.keys() and row["compressed"]  # noqa: SIM118
            raw = row["initial_state_json"]
            start = json.loads(_decompress_json(raw) if compressed else raw)
            options = start.get("rulesOptions", start.get("rules_options"))
            board_type = start.get("boardType", start.get("board_type"))
        except (ValueError, OSError, EOFError, zlib.error, TypeError, AttributeError):
            continue
        if noncanonical_rules_options(options, board_type):
            found[game_id] = OTHER_RULES
    if found:
        logger.warning(
            f"Left out {len(found)} of {len(game_ids)} games with other rules than the networks are trained on, "
            f"such as {next(iter(found))}"
        )
    return found
