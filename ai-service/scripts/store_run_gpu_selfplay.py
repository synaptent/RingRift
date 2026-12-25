#!/usr/bin/env python
"""Run the GPU simulator and store its games in games.db, in the job's own folder.

The simulator writes its games to a JSONL file only. The training export reads
databases, and the games need the importer's translation first. This script does
both, and fails with a message if any game is missing from the database.

The simulator's file stays in the folder. A games.db that exists is never
changed: give every job a folder of its own.

The simulator runs in this process, so that stopping the job stops all of it.
The name of this script ends like the simulator's, so that the commands that
count or stop its processes by name find these too.

Usage (all other options go to run_gpu_selfplay.py):
    python scripts/store_run_gpu_selfplay.py --output-dir data/selfplay/my_job \
        --board square8 --num-players 2 --num-games 100
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.db.game_replay import GameReplayDB
from scripts import run_gpu_selfplay
from scripts.import_gpu_selfplay_to_db import import_game


def store_games(files: list[Path], database: Path) -> tuple[int, int]:
    """Store the files' games in a new database. Return how many were stored, and how many there are."""
    stored = total = 0
    database.touch(exist_ok=False)  # Fails if another job made it in the meantime
    # The importer prints why it can't store a game. The job queue reports only the error output.
    with contextlib.redirect_stdout(sys.stderr), GameReplayDB(str(database)) as db:
        for file in files:
            with file.open(encoding="utf-8") as lines:
                for line in lines:
                    total += 1
                    stored += import_game(db, json.loads(line), file.stem)
    return stored, total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    parser.add_argument("--output-dir", type=Path, required=True, help="Folder of this job alone")
    args, options = parser.parse_known_args()
    if "--continuous" in options:
        parser.error("--continuous never ends, so its games would never be stored")
    database = args.output_dir / "games.db"
    if database.exists():
        sys.exit(f"{database} exists already. Nothing was played: every job needs a folder of its own")

    earlier = set(args.output_dir.glob("games_*.jsonl"))
    sys.argv = [run_gpu_selfplay.__file__, "--output-dir", str(args.output_dir), *options]
    started = time.monotonic()
    run_gpu_selfplay.main()
    played = time.monotonic()

    files = sorted(set(args.output_dir.glob("games_*.jsonl")) - earlier)
    if not files:
        sys.exit(f"The simulator wrote no games to {args.output_dir}")
    stored, total = store_games(files, database)
    if stored < total:
        sys.exit(f"Only {stored} of {total} games could be stored in {database}. All are in {files[0]}")
    # Both count toward the job queue's time limit
    print(
        f"Stored {stored} games in {database}. "
        f"Playing took {played - started:.0f} s, storing {time.monotonic() - played:.0f} s"
    )


if __name__ == "__main__":
    main()
