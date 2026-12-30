#!/usr/bin/env python
"""Normalize known completion labels in offline replay databases.

Keep the short victory labels used by replay tools as well as the full
GameOutcome names in GAME_REPLAY_DATABASE_SPEC.md. A last-player win
(lps) is distinct from a stalemate. Unrecognized values are left intact.

Preview runs queries only. Each database commits separately.
On a file error the command continues with the next path and returns 1.

Usage:
    python scripts/normalize_termination_reason.py [--dry-run] [db_path...]
    python scripts/normalize_termination_reason.py --all  # Process all DBs in data/
"""

from __future__ import annotations

import argparse
import glob
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.utils.sqlite_utils import open_readonly_sqlite
from app.utils.victory_type import VICTORY_TYPES

# Only unwrap formats produced by the legacy replay and JSONL writers.
# Matching just the final word could turn an interrupted run into a win.
_COMPLETIONS = VICTORY_TYPES | {"resignation", "draw"}
CANONICAL_VALUES = _COMPLETIONS | {"last_player_standing", "territory_control", "abandonment"}
NORMALIZATION_MAP = {
    **{f"status:completed:{value}": value for value in _COMPLETIONS},
    "status:completed:elimination": "ring_elimination",
    "elimination": "ring_elimination",
}


def normalize_value(value: str | None) -> str | None:
    """Normalize only known legacy labels, preserving unknowns and nulls."""
    if value is None:
        return None
    return NORMALIZATION_MAP.get(value, value)


def _counts(conn: sqlite3.Connection) -> dict:
    # Preview and write must compare the same exact labels even on a NOCASE column.
    return dict(
        conn.execute("SELECT termination_reason, COUNT(*) FROM games GROUP BY termination_reason COLLATE BINARY")
    )


def normalize_db(db_path: str, dry_run: bool = False) -> dict:
    """Normalize termination_reason values in a database.

    Returns stats about changes made.
    """
    if not os.path.exists(db_path):
        print(f"Error: Database not found: {db_path}", file=sys.stderr)
        return {"error": "not_found"}

    path = Path(db_path)
    if dry_run:
        connection = open_readonly_sqlite(path)
    else:
        if not path.stat().st_size:
            # Opening an empty database could delete its sibling WAL.
            raise sqlite3.DatabaseError("empty file, not opened")
        connection = sqlite3.connect(f"{path.absolute().as_uri()}?mode=rw", uri=True)
    with closing(connection) as conn, conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='games'").fetchone():
            return {"error": "no_games_table"}

        if not dry_run:
            conn.execute("BEGIN IMMEDIATE")
        before_counts = _counts(conn)
        stats = {
            "db": db_path,
            "before": before_counts,
            "updates": {},
            "already_canonical": 0,
            "updated": 0,
            "unknown": 0,
        }

        for old_value, count in before_counts.items():
            new_value = normalize_value(old_value)
            if new_value != old_value:
                stats["updates"][old_value] = {"new": new_value, "count": count}
                stats["updated"] += count
            elif old_value in CANONICAL_VALUES:
                stats["already_canonical"] += count
            else:
                stats["unknown"] += count

        if not dry_run:
            for old_value, info in stats["updates"].items():
                conn.execute(
                    "UPDATE games SET termination_reason = ? WHERE termination_reason COLLATE BINARY = ?",
                    (info["new"], old_value),
                )
            stats["after"] = _counts(conn)
        return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Normalize termination_reason values to canonical format")
    parser.add_argument(
        "db_paths",
        nargs="*",
        help="Database file paths to process",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all *.db files in data/ directory",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be changed without making changes",
    )

    args = parser.parse_args()

    db_paths = args.db_paths
    if args.all:
        # Find all DB files in data/
        script_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(os.path.dirname(script_dir), "data")
        db_paths = glob.glob(os.path.join(data_dir, "**/*.db"), recursive=True)
        print(f"Found {len(db_paths)} database files in {data_dir}")

    if not db_paths:
        parser.print_help()
        sys.exit(1)

    total_updated = 0
    total_already_canonical = 0
    total_unknown = 0
    failed = False

    for db_path in db_paths:
        try:
            stats = normalize_db(db_path, dry_run=args.dry_run)
        except (sqlite3.Error, OSError) as exc:
            print(f"  ERROR {db_path}: {exc}", file=sys.stderr)
            failed = True
            continue

        if "error" in stats:
            print(f"  SKIP {db_path}: {stats['error']}")
            if not args.all or stats["error"] != "no_games_table":
                failed = True
            continue

        if stats["updates"]:
            prefix = "[DRY-RUN] " if args.dry_run else ""
            print(f"{prefix}Processed {db_path}:")
            for old, info in stats["updates"].items():
                print(f"    {old} -> {info['new']} ({info['count']} rows)")
            total_updated += stats["updated"]
        elif stats["unknown"]:
            print(f"  {db_path}: {stats['already_canonical']} already canonical, {stats['unknown']} unknown")
        else:
            print(f"  OK {db_path}: all {stats['already_canonical']} already canonical")

        total_already_canonical += stats["already_canonical"]
        total_unknown += stats["unknown"]

    print()
    print("Summary:")
    print(f"  Already canonical: {total_already_canonical}")
    print(f"  Updated: {total_updated}")
    if total_unknown:
        print(f"  Unknown values: {total_unknown}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
