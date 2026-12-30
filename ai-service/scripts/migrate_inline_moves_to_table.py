#!/usr/bin/env python3
"""Migrate inline moves from games.moves column to normalized game_moves table.

Run on a legacy copy. Storage conversion leaves the original inline data intact
and does not qualify a database for training. Use the canonical replay and
history checks separately. Short histories stay inline. Damaged games are
reported and skipped, and the command returns a nonzero exit code.

Usage:
    # Dry run - show what would be migrated
    python scripts/migrate_inline_moves_to_table.py --db data/games/my_db.db --dry-run

    # Migrate all games
    python scripts/migrate_inline_moves_to_table.py --db data/games/my_db.db

    # Migrate a batch at a time
    python scripts/migrate_inline_moves_to_table.py --db data/games/my_db.db --batch-size 1000

    # Migrate legacy copies matching a pattern
    python scripts/migrate_inline_moves_to_table.py --pattern "data/legacy_*.db"

December 2025: Created for inline moves migration.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

# Add project root to path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.coordination.canonical_schema import is_canonical
from app.db.move_data_validator import MIN_MOVES_REQUIRED, MoveDataValidator
from app.db.replay_schema import GAME_MOVES_TABLE_SQL, MOVE_LOOKUP_INDEX_SQL
from app.db.replay_serialization import _short_reason, _unwrap_move_record
from app.models import Move
from app.rules.history_contract import validate_canonical_move
from app.rules.move_validation import validate_move_positions_strict
from app.utils.sqlite_utils import open_readonly_sqlite

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def ensure_game_moves_table(conn: sqlite3.Connection) -> None:
    """Create just the replay table. Do not upgrade the rest of a legacy database."""
    conn.execute(GAME_MOVES_TABLE_SQL)
    conn.execute(MOVE_LOOKUP_INDEX_SQL)


def _candidates(conn: sqlite3.Connection) -> str:
    where = "FROM games g WHERE g.moves IS NOT NULL"
    if MoveDataValidator.has_game_moves_table(conn):
        where += " AND NOT EXISTS (SELECT 1 FROM game_moves m WHERE m.game_id = g.game_id)"
    return where


def count_games_needing_migration(conn: sqlite3.Connection) -> tuple[int, int]:
    """Count inline candidates (before parsing) and games already normalized."""
    count = conn.execute("SELECT COUNT(*) " + _candidates(conn)).fetchone()[0]
    existing = 0
    if MoveDataValidator.has_game_moves_table(conn):
        existing = conn.execute("SELECT COUNT(DISTINCT game_id) FROM game_moves").fetchone()[0]
    return count, existing


def _action(entry: object, index: int) -> tuple[dict, Move, str, int | None]:
    """Validate a plain action or a legacy SQLite row embedded in the array."""
    if isinstance(entry, str):
        entry = json.loads(entry)
    raw = _unwrap_move_record(entry)
    if not isinstance(raw, dict):
        raise ValueError("expected a move object")
    wrapper = entry if raw is not entry and isinstance(entry, dict) else {}
    if wrapper.get("move_number") not in (None, index):
        raise ValueError("wrapper disagrees with the move index")
    if "moveType" in raw:
        if "type" in raw and raw["type"] != raw["moveType"]:
            raise ValueError("conflicting move types")
        if "type" not in raw and "move_json" not in raw:
            raw["type"] = raw["moveType"]
    if "moveNumber" in raw and "move_number" in raw and raw["moveNumber"] != raw["move_number"]:
        raise ValueError("conflicting move numbers")
    move = Move.model_validate(raw)
    if isinstance(raw["player"], bool):
        raise ValueError("invalid player")
    phase = wrapper.get("phase") or move.phase
    if phase is not None and (not isinstance(phase, str) or (move.phase and move.phase != phase)):
        raise ValueError("invalid or conflicting move phase")
    check = validate_canonical_move(phase, move.type.value)
    if not check.ok:
        raise ValueError(check.reason)
    validate_move_positions_strict(move)

    turn = raw.get("turnNumber", raw.get("turn_number"))
    if wrapper.get("turn_number") is not None:
        if turn is not None and wrapper["turn_number"] != turn:
            raise ValueError("conflicting turn numbers")
        turn = wrapper["turn_number"]
    if turn is not None and type(turn) is not int:
        raise ValueError("invalid turn number")
    return raw, move, check.effective_phase, turn


def _move_rows(
    game_id: str,
    text: str | bytes,
    total_moves: int | None = None,
    num_players: int | None = None,
) -> list[dict]:
    """Validate the whole array before letting even one row shadow the inline history."""
    records = json.loads(text) if text not in ("", b"") else None
    if isinstance(records, str):
        records = json.loads(records)
    if records is None and not total_moves:
        return []
    if not isinstance(records, list):
        raise ValueError("expected a move array")
    if total_moves and len(records) != total_moves:
        raise ValueError("move count disagrees with total_moves")
    if len(records) < MIN_MOVES_REQUIRED:
        return []

    rows = []
    previous_player = None
    turn = 0
    first_number = None
    for index, entry in enumerate(records):
        raw, move, phase, recorded = _action(entry, index)
        if not 1 <= move.player <= (num_players or 4):
            raise ValueError("player outside the roster")
        if move.move_number is not None:
            if first_number is None:
                first_number = move.move_number - index
            if first_number not in (0, 1) or move.move_number != index + first_number:
                raise ValueError("inconsistent move numbers")
        if previous_player is not None and move.player != previous_player:
            turn += 1
        previous_player = move.player
        if recorded is not None:
            turn = recorded
        # Check SQLite integer limits during preview as well as the write.
        if not 0 <= turn < 2**63:
            raise ValueError("invalid turn number")
        if move.think_time is not None and not -(2**63) <= move.think_time < 2**63:
            raise ValueError("think time outside SQLite integer range")

        # get_moves uses zero-based SQL ranges, but apply_recorded_action
        # requires one-based payloads. Preserve fields unknown to Python.
        raw["moveNumber"] = index + 1
        if "move_number" in raw:
            raw["move_number"] = index + 1
        rows.append(
            {
                "game_id": game_id,
                "move_number": index,
                "turn_number": turn,
                "player": move.player,
                "phase": phase,
                "move_type": move.type.value,
                "move_json": json.dumps(raw, allow_nan=False),
                "timestamp": move.timestamp.isoformat() if move.timestamp else None,
                "think_time_ms": move.think_time,
            }
        )
    return rows


_REQUIRED_COLUMNS = ("game_id", "move_number", "turn_number", "player", "phase", "move_type", "move_json")


def _insert_rows(conn: sqlite3.Connection, columns: set[str], rows: list[dict]) -> None:
    # Older versions of this script created a table without the two timing columns.
    names = [*_REQUIRED_COLUMNS, *(k for k in ("timestamp", "think_time_ms") if k in columns)]
    fields = ", ".join(names)
    params = ", ".join(":" + name for name in names)
    result = conn.executemany(f"INSERT INTO game_moves ({fields}) VALUES ({params})", rows)
    if result.rowcount != len(rows):
        raise sqlite3.IntegrityError("incomplete game_moves insert")


def migrate_game(conn: sqlite3.Connection, game_id: str, moves_json: str) -> int:
    """Migrate one history in the caller's transaction, or leave it untouched."""
    try:
        rows = _move_rows(game_id, moves_json)
    except (ValueError, TypeError, RecursionError, OverflowError) as exc:
        logger.warning("Skipping game %s: %s", game_id, _short_reason(exc))
        return 0
    if not rows or conn.execute("SELECT 1 FROM game_moves WHERE game_id = ?", (game_id,)).fetchone():
        return 0
    if not conn.in_transaction:
        conn.execute("BEGIN")
    conn.execute("SAVEPOINT inline_game")
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(game_moves)")}
        _insert_rows(conn, columns, rows)
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK TO inline_game")
        raise
    finally:
        if conn.in_transaction:
            conn.execute("RELEASE inline_game")
    return len(rows)


def _batch(conn, columns, last, batch_size):
    total = "g.total_moves" if "total_moves" in columns else "NULL"
    players = "g.num_players" if "num_players" in columns else "NULL"
    # One malformed TEXT cell would abort the entire SELECT. On UTF-16
    # databases SQLite must still transcode the text before we parse it.
    payload = "g.moves"
    if conn.execute("PRAGMA encoding").fetchone()[0] == "UTF-8":
        payload = "CASE WHEN typeof(g.moves)='text' THEN CAST(g.moves AS BLOB) ELSE g.moves END"
    # Advance even over rejected games. OFFSET on the shrinking set of
    # candidates would skip valid games after a commit.
    where = _candidates(conn)
    if last is not None:
        where += " AND g.game_id > ?"
    return conn.execute(
        f"SELECT g.game_id, {payload}, {total}, {players} {where} ORDER BY g.game_id LIMIT ?",
        (batch_size,) if last is None else (last, batch_size),
    ).fetchall()


def _migrate_batches(conn: sqlite3.Connection, columns: set[str], batch_size: int, dry_run: bool, stats: dict) -> None:
    duplicate = "SELECT 1 FROM games GROUP BY game_id HAVING game_id IS NULL OR count(*) > 1 LIMIT 1"
    if conn.execute(duplicate).fetchone():
        raise ValueError("missing or duplicate game_id")

    last = None
    target = {r[1] for r in conn.execute("PRAGMA table_info(game_moves)")}
    if target and not set(_REQUIRED_COLUMNS) <= target:
        raise ValueError("existing game_moves table cannot store full move records")
    while True:
        migrated = inserted = skipped = errors = 0
        with conn:
            conn.execute("BEGIN" if dry_run else "BEGIN IMMEDIATE")
            batch = _batch(conn, columns, last, batch_size)
            if not batch:
                return
            for game_id, text, expected, seats in batch:
                try:
                    rows = _move_rows(game_id, text, expected, seats)
                except (ValueError, TypeError, RecursionError, OverflowError) as exc:
                    logger.warning("Skipping game %s: %s", game_id, _short_reason(exc))
                    errors += 1
                    skipped += 1
                    continue
                if not rows:
                    skipped += 1
                    continue
                if not dry_run:
                    if not target:
                        ensure_game_moves_table(conn)
                        target = {r[1] for r in conn.execute("PRAGMA table_info(game_moves)")}
                    _insert_rows(conn, target, rows)
                    inserted += len(rows)
                migrated += 1
            last = batch[-1][0]
        # Do not count a batch if writing or committing it failed.
        stats["games_migrated"] += migrated
        stats["moves_inserted"] += inserted
        stats["games_skipped"] += skipped
        stats["errors"] += errors


def migrate_database(db_path: Path, batch_size: int = 1000, dry_run: bool = False) -> dict:
    """Copy complete games in batches. Leave original JSON and existing rows alone."""
    stats = {
        "db_path": str(db_path),
        "games_migrated": 0,
        "moves_inserted": 0,
        "games_skipped": 0,
        "errors": 0,
        "duration_seconds": 0,
    }
    start = time.monotonic()
    try:
        if batch_size < 1:
            raise ValueError("batch size must be positive")
        if is_canonical(db_path):
            if not dry_run:
                raise ValueError("use a legacy copy, this command does not check replay parity")
            logger.warning("Preview only. To migrate, use a legacy copy outside canonical storage.")
        if not db_path.stat().st_size:
            raise ValueError("refusing to open an empty database")
        uri = db_path.resolve().as_uri() + "?mode=rw"
        with closing(open_readonly_sqlite(db_path) if dry_run else sqlite3.connect(uri, uri=True)) as conn:
            columns = {r[1] for r in conn.execute("PRAGMA table_info(games)")}
            if "moves" not in columns:
                logger.info("%s has no games.moves column", db_path.name)
                return stats
            count, existing = count_games_needing_migration(conn)
            logger.info("%s: %d candidates, %d already normalized", db_path.name, count, existing)
            if not count:
                return stats
            _migrate_batches(conn, columns, batch_size, dry_run, stats)
            logger.info(
                "%s %d games, skipped %d",
                "Would migrate" if dry_run else "Migrated",
                stats["games_migrated"],
                stats["games_skipped"],
            )
    except (sqlite3.Error, ValueError, OSError, OverflowError) as exc:
        logger.error("Migration error for %s: %s", db_path, exc)
        stats["errors"] += 1
    finally:
        stats["duration_seconds"] = time.monotonic() - start
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Migrate inline moves to normalized game_moves table",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--db",
        type=str,
        help="Path to a single database to migrate",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        help="Glob pattern to find databases (e.g., 'data/**/*.db')",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="Number of games to process per batch (default: 1000)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be migrated without modifying database",
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not args.db and not args.pattern:
        parser.error("Either --db or --pattern is required")

    db_paths = []
    if args.db:
        db_paths.append(Path(args.db))
    if args.pattern:
        db_paths.extend(Path(p) for p in glob.glob(args.pattern, recursive=True))

    if not db_paths:
        logger.error("No databases found")
        return 1

    logger.info(f"Found {len(db_paths)} database(s) to process")

    total_stats = {
        "databases_processed": 0,
        "games_migrated": 0,
        "moves_inserted": 0,
        "games_skipped": 0,
        "errors": 0,
    }

    for db_path in db_paths:
        logger.info(f"\nProcessing: {db_path}")
        stats = migrate_database(db_path, args.batch_size, args.dry_run)

        total_stats["databases_processed"] += 1
        total_stats["games_migrated"] += stats["games_migrated"]
        total_stats["moves_inserted"] += stats["moves_inserted"]
        total_stats["games_skipped"] += stats["games_skipped"]
        total_stats["errors"] += stats["errors"]

    logger.info("\n" + "=" * 60)
    logger.info("MIGRATION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Databases processed: {total_stats['databases_processed']}")
    logger.info("%s: %d", "Games to migrate" if args.dry_run else "Games migrated", total_stats["games_migrated"])
    logger.info("Games skipped: %d", total_stats["games_skipped"])
    logger.info(f"Moves inserted: {total_stats['moves_inserted']}")
    logger.info(f"Errors: {total_stats['errors']}")

    return 0 if total_stats["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
