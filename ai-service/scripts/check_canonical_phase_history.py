from __future__ import annotations

"""
Canonical phase-history checker for GameReplayDB databases.

This script replays every recorded game from a given SQLite DB using the
Python GameEngine.apply_move path, which now enforces a strict
phase→MoveType invariant. Any game that violates the canonical
per-phase move taxonomy (action / skip / no-action) will cause a hard
failure.

Usage:

  PYTHONPATH=. python scripts/check_canonical_phase_history.py \\
      --db data/games/canonical_square8_2p.db

Exit codes:
  0 – all games satisfied the canonical phase-history invariant
  1 – at least one game violated the invariant
  2 – invalid arguments, including a missing or unrecognized replay database
"""

import argparse
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Literal

_AI_SERVICE_ROOT = str(Path(__file__).resolve().parents[1])
if _AI_SERVICE_ROOT not in sys.path:
    sys.path.insert(0, _AI_SERVICE_ROOT)

from app.db.game_replay import GameReplayDB
from app.db.replay_serialization import UnreadableInitialStateError, UnreadableMovesError
from app.game_engine import GameEngine
from app.utils.sqlite_utils import (
    has_sqlite_sidecar,
    is_sqlite_cantopen,
    sqlite_cantopen_error,
)


class ReplayInputError(ValueError):
    """The replay database could not be recognized or read."""


def check_db(db_path: str, game_ids: list[str] | None = None) -> int:
    # The directory scanner calls this function directly. GameReplayDB would
    # otherwise initialize missing files and unrelated databases as empty replays.
    path = Path(db_path)
    try:
        is_file = path.is_file()
    except OSError as exc:
        raise ReplayInputError(f"cannot access replay database {db_path}: {exc}") from exc
    if not is_file:
        raise ReplayInputError(f"expected an existing replay database file: {db_path}")
    try:
        if not _has_replay_schema(path):
            raise ReplayInputError(f"not a recognized replay database: {db_path}")
    except (sqlite3.Error, OSError) as exc:
        raise ReplayInputError(f"cannot read replay database {db_path}: {exc}") from exc

    try:
        with GameReplayDB(db_path) as db:
            return _check_games(db, game_ids)
    except (sqlite3.Error, OSError) as exc:
        raise ReplayInputError(f"cannot read replay database {db_path}: {exc}") from exc


def _check_games(db: GameReplayDB, game_ids: list[str] | None) -> int:
    if game_ids is None:
        with db._get_conn() as conn:  # type: ignore[attr-defined]
            rows = conn.execute("SELECT game_id FROM games").fetchall()
            game_ids = [row["game_id"] for row in rows]

    violations = 0

    for game_id in game_ids:
        try:
            state = db.get_initial_state(game_id)
        except UnreadableInitialStateError as exc:
            # An unreadable recording proves nothing about the legality of play.
            raise ReplayInputError(str(exc)) from exc
        if state is None:
            print(f"[CANONICAL-PHASE] game {game_id}: missing initial state", file=sys.stderr)
            violations += 1
            continue

        try:
            moves = db.get_moves(game_id)
        except UnreadableMovesError as e:
            print(f"[CANONICAL-PHASE] {e}", file=sys.stderr)
            violations += 1
            continue
        for idx, move in enumerate(moves):
            try:
                state = GameEngine.apply_move(state, move, trace_mode=True, recorded_replay=True)
            except Exception as e:
                print(
                    f"[CANONICAL-PHASE] game {game_id}: "
                    f"violation at move {idx} type={move.type} player={move.player}: {e}",
                    file=sys.stderr,
                )
                violations += 1
                break

    return 0 if violations == 0 else 1


ReplayDatabaseKind = Literal["replay", "unrelated", "incomplete"]


def _has_replay_schema(path: Path, *, for_migration: bool = False) -> bool:
    return replay_database_kind(path, for_migration=for_migration) == "replay"


def replay_database_kind(path: Path, *, for_migration: bool = False) -> ReplayDatabaseKind:
    """Distinguish an unrelated database from a damaged replay during discovery."""
    try:
        is_empty = path.stat().st_size == 0
    except OSError:
        is_empty = False
    if is_empty:
        if has_sqlite_sidecar(path):
            raise sqlite_cantopen_error(
                f"Refusing to open empty database {path} beside SQLite sidecar"
            )
        return "incomplete"
    try:
        return _inspect_schema(path, "ro")
    except sqlite3.OperationalError as exc:
        # Some SQLite builds need new sidecars for a checkpointed WAL file.
        # Only a caller preparing for migration may allow that fallback.
        if not for_migration or not is_sqlite_cantopen(exc):
            raise
        return _inspect_schema(path, "rw")


def _inspect_schema(path: Path, mode: str) -> ReplayDatabaseKind:
    with closing(sqlite3.connect(path.absolute().as_uri() + f"?mode={mode}", uri=True)) as conn:
        conn.execute("PRAGMA query_only=ON")
        schema = dict(conn.execute("SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view')"))
        if not schema:
            return "incomplete"
        if not any(name == "games" or name.startswith("game_") for name in schema):
            return "unrelated"
        if schema.get("games") != "table":
            return "incomplete"
        columns = {row[1] for row in conn.execute("PRAGMA table_info(games)")}
        # Older databases can store moves inline and predate schema_metadata.
        if not {"game_id", "board_type", "num_players"} <= columns:
            return "incomplete"
        return "replay" if schema.get("game_moves") == "table" or "moves" in columns else "incomplete"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check canonical phase-history invariants for a replay DB")
    parser.add_argument("--db", required=True, help="Path to an existing GameReplayDB SQLite file")
    parser.add_argument(
        "--game-id",
        action="append",
        dest="game_ids",
        help="Specific game_id(s) to check (can be provided multiple times). When omitted, all games are checked.",
    )
    args = parser.parse_args(argv)

    try:
        return check_db(args.db, args.game_ids)
    except ReplayInputError as exc:
        parser.error(f"--db: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
