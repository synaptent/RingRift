#!/usr/bin/env python3
"""
Keep old/buggy games out of training without deleting them.

The data quality analysis showed that games before Dec 22, 2025 had bugs
causing severe balance issues (e.g., 88.5% P1 win rate in square8_3p).

This script marks games from before a date with excluded_from_training = 1, as
quarantine_bad_games.py does, and lists them in the table games_quarantined with the
reason. The games and their moves stay in the database.

Usage:
    # Dry run (report only)
    python scripts/quarantine_old_data.py --db data/games/selfplay.db --dry-run

    # Mark games before Dec 22
    python scripts/quarantine_old_data.py --db data/games/selfplay.db --cutoff 2025-12-22
"""

import argparse
import sqlite3
import sys
from contextlib import closing
from pathlib import Path


def quarantine_old_games(db_path: str, cutoff_date: str, dry_run: bool = True) -> dict:
    """Mark the games from before the cutoff date, and return the counts."""
    if Path(db_path).exists() and not Path(db_path).stat().st_size:
        # SQLite would delete a -wal file beside it, which can hold games
        raise sqlite3.DatabaseError("empty file, not opened; a -wal file beside it can hold games")
    mode = "ro" if dry_run else "rw"  # Never creates a missing database
    uri = f"{Path(db_path).absolute().as_uri()}?mode={mode}"
    with closing(sqlite3.connect(uri, uri=True, timeout=30, isolation_level=None)) as conn:
        if not dry_run:
            conn.execute("BEGIN IMMEDIATE")  # All or nothing: closing without COMMIT undoes it
        result = {
            "total": conn.execute("SELECT COUNT(*) FROM games").fetchone()[0],
            "by_config": conn.execute(
                """
                SELECT board_type, num_players, COUNT(*) FROM games WHERE created_at < ?
                GROUP BY board_type, num_players ORDER BY COUNT(*) DESC
                """,
                (cutoff_date,),
            ).fetchall(),
        }
        if dry_run:
            return result

        conn.execute("""
            CREATE TABLE IF NOT EXISTS games_quarantined (
                game_id TEXT PRIMARY KEY,
                board_type TEXT,
                num_players INTEGER,
                created_at TEXT,
                winner INTEGER,
                termination_reason TEXT,
                total_moves INTEGER,
                source TEXT,
                quarantined_at TEXT,
                quarantine_reason TEXT
            )
        """)
        conn.execute(
            """
            INSERT OR IGNORE INTO games_quarantined
            SELECT
                game_id, board_type, num_players, created_at, winner,
                termination_reason, total_moves, source, datetime('now'), ?
            FROM games
            WHERE created_at < ?
            """,
            (f"created before {cutoff_date}", cutoff_date),
        )
        if "excluded_from_training" not in {row[1] for row in conn.execute("PRAGMA table_info(games)")}:
            conn.execute("ALTER TABLE games ADD COLUMN excluded_from_training INTEGER DEFAULT 0")
        result["marked"] = conn.execute(
            "UPDATE games SET excluded_from_training = 1"
            " WHERE created_at < ? AND COALESCE(excluded_from_training, 0) != 1",
            (cutoff_date,),
        ).rowcount
        conn.execute("COMMIT")
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Keep old/buggy games out of training. Deletes nothing.")
    parser.add_argument("--db", required=True, help="Path to database file")
    parser.add_argument(
        "--cutoff", default="2025-12-22", help="Games from before this date are marked. Default: 2025-12-22"
    )
    parser.add_argument("--dry-run", action="store_true", help="Only report what would be marked")
    args = parser.parse_args()

    try:
        result = quarantine_old_games(args.db, args.cutoff, dry_run=args.dry_run)
    except sqlite3.Error as e:
        print(f"ERROR: {args.db}: {e}. Nothing was changed.")
        return 1

    old = sum(count for _, _, count in result["by_config"])
    print(f"{args.db}: {old} of {result['total']} games are from before {args.cutoff}")
    for board, players, count in result["by_config"]:
        print(f"  {board}_{players}p: {count} games")
    if args.dry_run:
        print("[DRY RUN] Nothing was changed.")
    else:
        print(f"Marked now: {result['marked']}. The games stay in the database.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
