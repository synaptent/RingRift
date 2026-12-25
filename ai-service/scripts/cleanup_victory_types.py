#!/usr/bin/env python3
"""Report the victory types in game databases and JSONL files. Changes nothing.

For each value it says whether it is one of the canonical types (ring_elimination,
territory, timeout, lps, stalemate), an older name for one, or unknown. An unknown type is
no reason to delete a game: its moves may be fine. To keep games out of training without
deleting them, see scripts/quarantine_bad_games.py.

Usage:
    python scripts/cleanup_victory_types.py --scan
    python scripts/cleanup_victory_types.py --scan-jsonl data/games
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

# Add ai-service to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.utils.victory_type import normalize_victory_type

FIELDS = ("termination_reason", "victory_type", "result_type")


def count_in_database(path: Path) -> Counter:
    """Count the termination reasons in a database without changing it."""
    if not path.stat().st_size:
        # SQLite would delete a -wal file beside it, which can hold games
        raise sqlite3.DatabaseError("empty file, not opened; a -wal file beside it can hold games")
    with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info(games)")}
        if "termination_reason" not in columns:
            return Counter()
        return Counter(
            dict(db.execute("SELECT termination_reason, COUNT(*) FROM games GROUP BY termination_reason"))
        )


def count_in_jsonl(path: Path) -> Counter:
    """Count the first victory type field of each record in a JSONL file."""
    counts: Counter = Counter()
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                field = next((name for name in FIELDS if name in record), None)
                if field is not None:
                    counts[None if record[field] is None else str(record[field])] += 1
    return counts


def report(paths: list[str], suffix: str) -> bool:
    """Print the counts of every file, and return whether every one could be read."""
    totals: Counter = Counter()
    complete = True
    for given in map(Path, paths):
        if not given.exists():
            print(f"{given} doesn't exist")
            complete = False
        for path in [given] if given.is_file() else sorted(given.rglob(f"*{suffix}")):
            if path.suffix != suffix or not path.is_file():
                continue
            try:
                counts = count_in_database(path) if suffix == ".db" else count_in_jsonl(path)
            except (OSError, sqlite3.Error) as e:
                print(f"Can't read {path}: {e}")
                complete = False
                continue
            if counts:
                print(f"\n{path}: {sum(counts.values())} games")
            for reason, count in counts.most_common():
                canonical = normalize_victory_type(reason)
                if canonical is None:
                    status = "unknown"
                elif canonical == reason:
                    status = "canonical"
                else:
                    status = f"other name for {canonical}"
                totals[status if canonical in (None, reason) else "other name"] += count
                print(f"  {reason!r}: {count} ({status})")
    print(
        f"\n{sum(totals.values())} games: {totals['canonical']} canonical, "
        f"{totals['other name']} with another name, {totals['unknown']} unknown."
    )
    print("Nothing was changed.")
    return complete


def main() -> int:
    parser = argparse.ArgumentParser(description="Report victory types. Changes nothing.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scan", action="store_true", help="Report on databases")
    mode.add_argument("--scan-jsonl", action="store_true", help="Report on JSONL files")
    parser.add_argument("paths", nargs="*", default=["data/games", "data/training"], help="Files or folders")
    args = parser.parse_args()
    return 0 if report(args.paths, ".jsonl" if args.scan_jsonl else ".db") else 1


if __name__ == "__main__":
    sys.exit(main())
