#!/bin/bash
# Report selfplay data files that can't be used for training. Changes nothing.
#
# - Empty JSONL files (0 bytes)
# - Gzip-compressed files with the wrong .jsonl extension
# - SQLite DBs without move data, and DBs that can't be read
#
# None of this is a reason to delete a file: a program may be about to write to an empty
# one, results without moves may be the only record of a game, and a DB that can't be read
# may only be in use.
#
# Usage, from the ai-service directory:
#   ./scripts/cleanup_selfplay_data.sh

set -euo pipefail

# --dry-run is still accepted: every run only reports
if [ $# -gt 1 ] || { [ $# -eq 1 ] && [ "$1" != "--dry-run" ]; }; then
    echo "Usage: $0 [--dry-run]" >&2
    exit 2
fi

if [ ! -d "data/selfplay" ]; then
    echo "Error: Must run from ai-service directory" >&2
    exit 1
fi

exec python3 - data/selfplay <<'EOF'
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

found = {
    "Empty JSONL files": [],
    "Gzip files named .jsonl": [],
    "Databases without move data": [],
    "Files that can't be read": [],
}


def has_moves(path):
    with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=10)) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        columns = {row[1] for row in db.execute("PRAGMA table_info(games)")}
    return "game_moves" in tables or "moves" in columns


def unreadable(error):
    found["Files that can't be read"].append((error, 0))


for folder, _, names in os.walk(sys.argv[1], onerror=unreadable):
    for path in (Path(folder, name) for name in names):
        if path.suffix not in (".jsonl", ".db"):
            continue
        try:
            size = path.stat().st_size
            if path.suffix == ".db" and not size:
                # SQLite would delete a -wal file beside it, which can hold games
                raise sqlite3.DatabaseError("empty file, not opened; a -wal file beside it can hold games")
            if path.suffix == ".db":
                kind = None if has_moves(path) else "Databases without move data"
            elif not size:
                kind = "Empty JSONL files"
            else:
                with path.open("rb") as f:
                    kind = "Gzip files named .jsonl" if f.read(2) == b"\x1f\x8b" else None
        except (OSError, sqlite3.Error) as error:
            unreadable(f"{path}: {error}")
        else:
            if kind:
                found[kind].append((path, size))

for kind, files in found.items():
    print(f"\n{kind}: {len(files)} ({sum(size for _, size in files) / 1024 / 1024:.1f} MB)")
    for path, _ in sorted(files, key=str):
        print(f"  {path}")
print("\nNothing was changed.")
sys.exit(1 if found["Files that can't be read"] else 0)
EOF
