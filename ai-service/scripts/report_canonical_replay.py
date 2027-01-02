#!/usr/bin/env python3
"""Tell how many games of the canonical databases have passed the replay check. Only reads.

Usage:
    python scripts/report_canonical_replay.py [DATABASE ...]     # all of data/games by default
    python scripts/report_canonical_replay.py --failed           # name the games that don't get in
    python scripts/report_canonical_replay.py --replay 500       # also check up to 500 games per database

Games from before the check, and those that generate_canonical_selfplay.py writes itself, are
"not checked". --replay replays such games and those checked by another version, and lists
what fails. It stores nothing. 1,000 games take from 1 minute (square8, 2 players) to about
half an hour (hexagonal).
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.coordination.canonical_replay_check import find_problem
from app.coordination.canonical_schema import _columns, _open_read_only
from app.training.replay_filter import REPLAY_FILTER_VERSION

_MAX_REPLAY_LIMIT = (1 << 63) - 1


def _check_replay_limit(limit: int) -> None:
    # SQLite treats a negative LIMIT as unlimited and binds signed 64-bit integers.
    if isinstance(limit, bool) or not isinstance(limit, int) or not 0 <= limit <= _MAX_REPLAY_LIMIT:
        raise ValueError(f"--replay must be an integer between 0 and {_MAX_REPLAY_LIMIT}")


def report(db_path: Path, show_failed: bool = False, replay: int = 0) -> None:
    """Print what is known about one database."""
    _check_replay_limit(replay)
    with _open_read_only(db_path) as conn:
        mark = "replay_filter_version" if "replay_filter_version" in _columns(conn, "games") else "NULL"
        marks = dict(conn.execute(f"SELECT {mark}, COUNT(*) FROM games GROUP BY 1").fetchall())
        current, unchecked = marks.pop(REPLAY_FILTER_VERSION, 0), marks.pop(None, 0)
        print(
            f"{db_path.name}: {current} games passed the check, {sum(marks.values())} passed another version of it, "
            f"{unchecked} not checked"
        )
        if _columns(conn, "replay_checks"):
            failed = conn.execute(
                "SELECT game_id, problem, source_db FROM replay_checks "
                "WHERE problem IS NOT NULL AND replay_filter_version = ? ORDER BY problem, game_id",
                (REPLAY_FILTER_VERSION,),
            ).fetchall()
            for problem, count in Counter(row[1] for row in failed).most_common():
                print(f"  left out, {problem}: {count}")
            if show_failed:
                for game_id, problem, source_db in failed:
                    print(f"    {game_id}: {problem}, seen in {source_db}")
        if replay:
            ids = conn.execute(
                f"SELECT game_id FROM games WHERE COALESCE({mark}, 0) != ? LIMIT ?", (REPLAY_FILTER_VERSION, replay)
            ).fetchall()
            failing = 0
            for (game_id,) in ids:
                if problem := find_problem(conn, game_id):
                    failing += 1
                    print(f"    {game_id}: {problem}")
            print(f"  replayed {len(ids)} games: {len(ids) - failing} pass, {failing} fail")


def _is_directory(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("databases", nargs="*", type=Path)
    parser.add_argument("--failed", action="store_true", help="name the games that were left out")
    parser.add_argument(
        "--replay", type=int, default=0, metavar="N", help="replay up to N games per database (0 disables replay)"
    )
    args = parser.parse_args(argv)
    try:
        _check_replay_limit(args.replay)
    except ValueError as exc:
        parser.error(str(exc))
    databases = args.databases or sorted(
        p for p in Path("data/games").glob("canonical_*.db") if not _is_directory(p)
    )
    if not databases:
        print("No canonical database found", file=sys.stderr)
        return 1
    unreadable = False
    for db_path in databases:
        try:
            report(db_path, args.failed, args.replay)
        except (sqlite3.Error, OSError, RuntimeError) as e:
            print(f"{db_path} can't be read: {e}", file=sys.stderr)
            unreadable = True
    return int(unreadable)


if __name__ == "__main__":
    sys.exit(main())
