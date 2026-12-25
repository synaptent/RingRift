#!/usr/bin/env python3
"""Report games that ended by timeout (move limit reached) on this computer. Changes nothing.

A legal win can occur exactly at the limit, so look at the games first; see
docs/runbooks/DATA_QUALITY.md. To keep games out of training without deleting them,
mark them with scripts/quarantine_bad_games.py, or leave them out of an export with
scripts/export_replay_dataset.py --require-completed.

Usage:
    python scripts/filter_timeout_games.py --local
    python scripts/filter_timeout_games.py --local --data-dir data/selfplay
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def is_timeout_game(termination_reason: object) -> bool:
    """Check if a game ended due to timeout."""
    return "timeout" in str(termination_reason or "").lower()


def count_in_database(path: Path) -> tuple[int, int, int]:
    """Return all games, the timeout games, and how many of these are already kept out of training."""
    if not path.stat().st_size:
        # SQLite would delete a -wal file beside it, which can hold games
        raise sqlite3.DatabaseError("empty file, not opened; a -wal file beside it can hold games")
    with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info(games)")}
        if "termination_reason" not in columns:
            return 0, 0, 0
        excluded = "excluded_from_training" if "excluded_from_training" in columns else "0"
        total, timeouts, marked = db.execute(
            "SELECT COUNT(*), SUM(t), SUM(t AND e) FROM ("
            f"SELECT COALESCE(termination_reason, '') LIKE '%timeout%' AS t, COALESCE({excluded}, 0) != 0 AS e"
            " FROM games)"
        ).fetchone()
    return total, timeouts or 0, marked or 0


def count_in_jsonl(path: Path) -> tuple[int, int, int]:
    """Return all lines with content, the timeout games, and 0."""
    total = timeouts = 0
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            try:
                game = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(game, dict):
                result = game.get("result")
                reason = game.get("termination_reason") or (
                    result.get("termination_reason") if isinstance(result, dict) else None
                )
                timeouts += is_timeout_game(reason)
    return total, timeouts, 0


def report_local_data(data_dir: Path) -> bool:
    """Print the timeout games below a folder, and return whether every file could be read."""
    files = timeouts = marked = 0
    complete = True
    for path in sorted(data_dir.rglob("*")):
        if path.suffix not in (".db", ".jsonl") or not path.is_file():
            continue
        try:
            total, found, excluded = (count_in_database if path.suffix == ".db" else count_in_jsonl)(path)
        except (OSError, sqlite3.Error) as e:
            print(f"  Can't read {path}: {e}")
            complete = False
            continue
        files += 1
        timeouts += found
        marked += excluded
        if found:
            print(f"  {path}: {found:,} of {total:,} games, {excluded:,} already kept out of training")
    print(f"\n{timeouts:,} timeout games in {files:,} files, {marked:,} already kept out of training.")
    print("Nothing was changed.")
    return complete


def main() -> int:
    parser = argparse.ArgumentParser(description="Report timeout games. Changes nothing.")
    parser.add_argument("--local", action="store_true", required=True, help="Report on this computer's data")
    parser.add_argument("--dry-run", action="store_true", help="Accepted for old calls; every run only reports")
    parser.add_argument("--data-dir", default="data/games", help="Local data directory")
    args = parser.parse_args()

    data_dir = ROOT / args.data_dir
    if not data_dir.is_dir():
        parser.error(f"{data_dir} is not a folder")
    return 0 if report_local_data(data_dir) else 1


if __name__ == "__main__":
    sys.exit(main())
