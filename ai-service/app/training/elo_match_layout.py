"""Read and write match_history in either of the two layouts that are in use.

EloService and the deprecated EloDatabase share data/unified_elo.db, and
whichever opens it first decides the layout:

- EloService: the match id is the text primary key `id`, the players are in the
  JSON list `participant_ids`, a draw has no `winner_id`, and `timestamp` is ISO text.
- EloDatabase: the match id is `game_id`, `id` is a local row number, the players
  are also in `participant_a` and `participant_b`, the winner is also in `winner`,
  a draw has equal `rankings`, and `timestamp` is in epoch seconds.

EloDatabase also adds columns such as `game_id` and `rankings` to an EloService
file that it opens. `id` still tells the two apart.

Matches travel between databases in the form that normalize_match() returns.

EloSyncManager also sends this file to other nodes and runs it there, where the
repository may be older and cannot be imported. So it must work on its own, with
only the standard library.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any

# Jan 13, 2026: Import harness extraction for preserving harness_type in sync
try:
    from app.training.composite_participant import extract_harness_type
except ImportError:
    # Fallback if import fails (e.g., on minimal nodes)
    def extract_harness_type(participant_id: str) -> str | None:
        """Extract harness type from composite participant ID (model:harness:config)."""
        if not participant_id or ":" not in participant_id:
            return None
        parts = participant_id.split(":")
        if len(parts) >= 2:
            return parts[1]
        return None

# Some nodes have older files with other names for the first two players
PLAYER_COLUMNS = (
    ("participant_a", "participant_b"),
    ("model_a_id", "model_b_id"),
    ("model_a", "model_b"),
)


def table_columns(conn: sqlite3.Connection | sqlite3.Cursor, table: str) -> dict[str, str]:
    """Get the columns of a table and their declared types."""
    return {row[1]: row[2].upper() for row in conn.execute(f"PRAGMA table_info({table})")}


def match_columns(conn: sqlite3.Connection | sqlite3.Cursor) -> dict[str, str]:
    """Get the columns of match_history, or raise ValueError if matches cannot be saved in it."""
    columns = table_columns(conn, "match_history")
    if not columns:
        raise sqlite3.OperationalError("no such table: match_history")
    if not (has_text_id(columns) or "game_id" in columns):
        raise ValueError(f"match_history has no column for the match id: {sorted(columns)}")
    if "participant_ids" not in columns and not any(a in columns for a, _ in PLAYER_COLUMNS):
        raise ValueError(f"match_history has no participant column: {sorted(columns)}")
    return columns


def has_text_id(columns: dict[str, str]) -> bool:
    """Whether `id` is the match id, as EloService has it, and not a row number."""
    return columns.get("id") == "TEXT"


def epoch_seconds(timestamp: float | str) -> float:
    """Read a timestamp of either layout. ISO text without a zone counts as UTC."""
    try:
        return float(timestamp)
    except ValueError:
        moment = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.timestamp()


def iso_timestamp(seconds: float) -> str:
    """Write a timestamp the way EloService does."""
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def get_participants(row: dict[str, Any]) -> list[str]:
    """Get the players of a match_history row of either layout."""
    names = row.get("participant_ids")
    if isinstance(names, str):
        with contextlib.suppress(ValueError):
            names = json.loads(names)
    if not isinstance(names, list) or not names:
        pairs = ([row.get(a), row.get(b)] for a, b in PLAYER_COLUMNS)
        names = next((pair for pair in pairs if all(pair)), [])
    if len(names) < 2 or not all(names):
        raise ValueError(f"match does not name its participants: {row}")
    return names


def get_match_id(row: dict[str, Any]) -> str:
    """Get the id that a match keeps on every node.

    A numeric `id` is only a row number of one database. The few rows with no
    other id (migrated ones) are known by their players, board and time.
    """
    if row.get("game_id"):
        return row["game_id"]
    if row.get("id") and isinstance(row["id"], str):
        return row["id"]
    return "|".join([
        *get_participants(row), str(row.get("board_type")), str(row.get("num_players")),
        f"{epoch_seconds(row['timestamp']):.6f}",
    ])


def normalize_match(row: dict[str, Any]) -> dict[str, Any]:
    """Give a match_history row of either layout the columns of both.

    The row's own `id` becomes `game_id`, and `timestamp` is in epoch seconds.
    """
    match = {name: value for name, value in row.items() if name != "id"}
    names = get_participants(row)
    winner = row.get("winner") or row.get("winner_id")
    match.update(
        game_id=get_match_id(row),
        participant_ids=json.dumps(names),
        participant_a=row.get("participant_a") or names[0],
        participant_b=row.get("participant_b") or names[1],
        winner=winner,
        # Some older rows spell out a draw, but nobody is called that
        winner_id=None if winner == "draw" else winner,
        timestamp=epoch_seconds(row["timestamp"]),
    )
    # EloService saves only finished games, so no winner is a draw. EloDatabase
    # needs the rankings to tell a draw from a game without a result.
    is_draw = winner == "draw" or (winner is None and isinstance(row.get("id"), str))
    if is_draw and len(names) == 2 and not match.get("rankings"):
        match["rankings"] = "[0, 0]"
    # Jan 13, 2026: Extract harness_type from participant_id or use provided value
    if not match.get("harness_type"):
        match["harness_type"] = extract_harness_type(match["participant_a"])
    return match


def insert_match(
    conn: sqlite3.Connection | sqlite3.Cursor, columns: dict[str, str], match: dict[str, Any]
) -> sqlite3.Cursor:
    """Save a match that has the columns of both layouts, as normalize_match() returns it.

    Args:
        columns: What match_columns() returns for this database.
    """
    # Column names come from the database, never from the sender
    values = {name: match[name] for name in columns if match.get(name) is not None}
    for column_a, column_b in PLAYER_COLUMNS:
        if column_a in columns:
            values[column_a], values[column_b] = match["participant_a"], match["participant_b"]
    if has_text_id(columns):
        values["id"] = match["game_id"]
    if columns.get("timestamp") == "TEXT":
        values["timestamp"] = iso_timestamp(match["timestamp"])
    names = ", ".join('"' + name.replace('"', '""') + '"' for name in values)
    return conn.execute(
        f"INSERT INTO match_history ({names}) VALUES ({', '.join('?' * len(values))})",
        tuple(values.values()),
    )


def get_known_match_ids(cursor: sqlite3.Cursor, columns: dict[str, str]) -> set[str]:
    """Get the ids of all matches in the database."""
    names = [name for name in (
        "id", "game_id", "participant_ids", *(name for pair in PLAYER_COLUMNS for name in pair),
        "board_type", "num_players", "timestamp",
    ) if name in columns]
    known = set()
    for row in cursor.execute(f"SELECT {', '.join(names)} FROM match_history"):
        # A row too damaged to have an id cannot be the one being merged
        with contextlib.suppress(KeyError, TypeError, ValueError):
            known.add(get_match_id({name: row[i] for i, name in enumerate(names)}))
    return known


def insert_new_matches(
    cursor: sqlite3.Cursor, rows: Iterable[dict[str, Any]], rejected: list | None = None
) -> list[dict[str, Any]]:
    """Save the matches that the database does not have yet, and return those.

    The rows and the database can each have either layout.

    Args:
        rejected: Gets the rows that cannot be saved, among them games without a
            result, which EloService would take for draws. If this is left out,
            such a game counts as a draw and any other bad row raises an error.
    """
    columns = match_columns(cursor)
    known_ids = get_known_match_ids(cursor, columns)
    inserted = []
    for row in rows:
        try:
            match = normalize_match(row)
            if match["game_id"] in known_ids:
                continue
            if rejected is not None and has_text_id(columns) and not (
                match["winner"] or match.get("rankings")
            ):
                raise ValueError(f"match has no result: {row}")
            insert_match(cursor, columns, match)
        except (KeyError, TypeError, ValueError, sqlite3.IntegrityError):
            if rejected is None:
                raise
            rejected.append(row)
            continue
        known_ids.add(match["game_id"])
        inserted.append(match)
    return inserted
