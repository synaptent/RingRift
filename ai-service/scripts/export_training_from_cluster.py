#!/usr/bin/env python3
"""List the game databases across the cluster.

It used to export training positions too, straight from the saved positions. It replays
no game, so it can't check one against the rules, and now refuses to export. Use
scripts/export_replay_dataset.py for that.

Usage:
    python scripts/export_training_from_cluster.py --board hexagonal --list-only
    python scripts/export_training_from_cluster.py --board square19 --db-dir data/selfplay --list-only
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).parent
AI_SERVICE_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(AI_SERVICE_ROOT))

from app.utils.sqlite_utils import open_readonly_sqlite


def find_game_databases(
    base_dir: Path,
    board_type: str | None = None,
) -> list[Path]:
    """Find all game databases in directory tree."""
    dbs = []

    # Search patterns
    patterns = [
        "**/*.db",
        "**/games.db",
    ]

    for pattern in patterns:
        for db_path in base_dir.glob(pattern):
            # Skip non-game databases
            if "wal" in db_path.name or "shm" in db_path.name:
                continue

            # Filter by board type if specified
            if board_type:
                path_str = str(db_path).lower()
                board_aliases = {
                    "hexagonal": ["hex", "hexagonal"],
                    "hex8": ["hex8"],
                    "square8": ["sq8", "square8"],
                    "square19": ["sq19", "square19"],
                }
                aliases = board_aliases.get(board_type, [board_type])
                if not any(alias in path_str for alias in aliases):
                    continue

            dbs.append(db_path)

    return dbs


def get_db_stats(db_path: Path) -> dict[str, Any]:
    """Get statistics from a game database."""
    try:
        # Open in read-only mode to avoid locking issues and preserve pending WAL sidecars
        with closing(open_readonly_sqlite(db_path, recover_hot_journal=True)) as conn:
            cursor = conn.cursor()

            # Check tables exist
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [r[0] for r in cursor.fetchall()]

            if "games" not in tables:
                return {"error": "no games table"}

            # Count games
            cursor.execute("SELECT COUNT(*) FROM games")
            num_games = cursor.fetchone()[0]

            # Check for moves table
            num_moves = 0
            if "game_moves" in tables:
                cursor.execute("SELECT COUNT(*) FROM game_moves")
                num_moves = cursor.fetchone()[0]

            return {
                "games": num_games,
                "moves": num_moves,
                "tables": tables,
            }

    except Exception as e:
        return {"error": str(e)}


def main():
    parser = argparse.ArgumentParser(description="Export training data from game databases")
    parser.add_argument("--board", type=str, required=True, help="Board type (hexagonal, square8, square19, hex8)")
    parser.add_argument("--players", type=int, default=2, help="Number of players")
    parser.add_argument("--db-dir", type=str, default="data", help="Directory to search for databases")
    parser.add_argument("--output-dir", type=str, default="data/training", help="Output directory for NPZ files")
    parser.add_argument("--max-games", type=int, default=10000, help="Max games per database")
    parser.add_argument("--sample-every", type=int, default=3, help="Sample every N positions")
    parser.add_argument("--merge", action="store_true", help="Merge all output files into one")
    parser.add_argument("--list-only", action="store_true", help="Just list databases, don't export")

    args = parser.parse_args()

    base_dir = AI_SERVICE_ROOT / args.db_dir

    # Find databases
    print(f"Searching for {args.board} databases in {base_dir}...")
    dbs = find_game_databases(base_dir, args.board)
    print(f"Found {len(dbs)} databases")

    if args.list_only:
        for db in dbs:
            stats = get_db_stats(db)
            print(f"  {db}: {stats}")
        return

    sys.exit(
        "Nothing exported. This script takes saved positions as they are and replays no game, so it "
        "can't tell whether a game follows today's rules. Use scripts/export_replay_dataset.py. "
        "--list-only still lists the databases."
    )


if __name__ == "__main__":
    main()
