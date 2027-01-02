#!/usr/bin/env python3
"""Read-only structural checks for training candidates in closed databases and JSONL.

A short game, an interrupted write or a missing winner may still be useful
for recovery and study. Never discard the source on a training filter.
A passing structural check does not establish canonical history or replay
parity. Both gates are required separately before training.
"""

import argparse
import gzip
import json
import os
import sqlite3
import stat
import sys
import zlib
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

READ_ONLY = "Training validation is read-only. Preserve source files and saved positions."


@dataclass
class ValidationStats:
    """Statistics from validating a database or JSONL file."""

    path: str
    total_games: int = 0
    valid_games: int = 0
    invalid_games: int = 0
    missing_moves: int = 0
    missing_initial_state: int = 0
    missing_snapshots: int = 0
    missing_winner: int = 0
    not_completed: int = 0
    too_short: int = 0
    missing_board_type: int = 0
    corrupt_json: int = 0
    empty_file: bool = False
    errors: list[str] = field(default_factory=list)

    @property
    def entirely_unusable(self) -> bool:
        """True only after a complete scan found no structural candidates."""
        return not self.errors and self.valid_games == 0 and self.invalid_games == self.total_games > 0

    @property
    def usability_pct(self) -> float:
        """Share of records passing this structural screen."""
        if self.total_games == 0:
            return 0.0
        return (self.valid_games / self.total_games) * 100


def _closed_file(path: Path, *, alias: Path | None = None) -> os.stat_result:
    """Immutable SQLite access requires a closed, unaliased file without pending writes."""
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise OSError("Expected a regular database with one link")
    bases = [path]
    if alias is not None and alias != path:
        bases.append(alias)
    for base in bases:
        for ext in ("-wal", "-shm", "-journal"):
            try:
                Path(f"{base}{ext}").lstat()
            except FileNotFoundError:
                continue
            raise OSError("Expected a closed database without SQLite sidecars")
    return info


def _scan_games(conn: sqlite3.Connection, stats: ValidationStats) -> None:
    conn.row_factory = sqlite3.Row
    tables = {row[0].lower() for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "games" not in tables:
        raise sqlite3.DatabaseError("Missing games table")

    def columns(table: str) -> set[str]:
        return {row[1].lower() for row in conn.execute(f"PRAGMA table_info({table})")} if table in tables else set()

    games = columns("games")
    game_id = "game_id" if "game_id" in games else "id"
    if game_id not in games:
        raise sqlite3.DatabaseError("Missing game identifier")
    snapshots = "state_json" in columns("game_state_snapshots")
    starts = "initial_state_json" in columns("game_initial_state")
    moves = {"move_number", "move_json"} <= columns("game_moves")
    stats.total_games = conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]
    if not stats.total_games:
        stats.empty_file = True
        stats.errors.append("No games in database")
        return

    for game in conn.execute("SELECT * FROM games"):
        key = (game[game_id],)
        valid = True
        if "game_status" not in games or game["game_status"] not in ("completed", "max_moves"):
            stats.not_completed += 1
            valid = False
        if "winner" not in games or game["winner"] is None:
            stats.missing_winner += 1
            valid = False
        count = game["total_moves"] if "total_moves" in games else None
        if type(count) is not int or count < 10:
            stats.too_short += 1
            valid = False
        if "board_type" not in games or not game["board_type"]:
            stats.missing_board_type += 1
            valid = False

        # Require the exact ID even if the child table declares a NOCASE collation.
        snapshot = (
            snapshots
            and conn.execute(
                "SELECT 1 FROM game_state_snapshots WHERE game_id=? COLLATE BINARY AND length(state_json)>0 LIMIT 1",
                key,
            ).fetchone()
        )
        if not snapshot:
            stats.missing_snapshots += 1
            if (
                not starts
                or not conn.execute(
                    "SELECT 1 FROM game_initial_state WHERE game_id=? COLLATE BINARY AND length(initial_state_json)>0 LIMIT 1",
                    key,
                ).fetchone()
            ):
                stats.missing_initial_state += 1
                valid = False
            # GameReplayDB stores normalized move numbers starting at zero.
            complete = (
                moves
                and conn.execute(
                    """SELECT COUNT(*) = ? AND COUNT(DISTINCT move_number) = ?
                       AND MIN(move_number) = 0 AND MAX(move_number) = ? - 1
                       AND SUM(CASE WHEN typeof(move_number)='integer' AND length(move_json)>0 THEN 1 ELSE 0 END) = ?
                       FROM game_moves WHERE game_id=? COLLATE BINARY""",
                    (count, count, count, count, *key),
                ).fetchone()[0]
            )
            if not complete:
                stats.missing_moves += 1
                valid = False

        if valid:
            stats.valid_games += 1
        else:
            stats.invalid_games += 1


def validate_sqlite_db(db_path: str, fix: bool = False) -> ValidationStats:
    """Inspect a closed file without creating a database, journal or shared memory."""
    stats = ValidationStats(path=db_path)
    if fix:
        stats.errors.append(READ_ONLY)
        return stats
    try:
        raw_path = Path(db_path)
        path = raw_path.resolve(strict=True)
        before = _closed_file(path, alias=raw_path)
        if before.st_size == 0:
            stats.empty_file = True
            stats.errors.append("Empty file")
            return stats
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True)) as conn:
            _scan_games(conn, stats)
        after = _closed_file(path, alias=raw_path)
        if not os.path.samestat(before, after) or (before.st_size, before.st_mtime_ns) != (
            after.st_size,
            after.st_mtime_ns,
        ):
            raise OSError("Database changed during scan")
    except (sqlite3.Error, OSError, RuntimeError) as exc:
        return ValidationStats(path=db_path, errors=[str(exc)])
    return stats


def validate_jsonl_file(jsonl_path: str, fix: bool = False) -> ValidationStats:
    """Validate a JSONL game file.

    Args:
        jsonl_path: Path to the JSONL file
        fix: Legacy option. Explicitly refused to preserve the source

    Returns:
        ValidationStats with results
    """
    stats = ValidationStats(path=jsonl_path)

    if fix:
        stats.errors.append(READ_ONLY)
        return stats
    try:
        opener = gzip.open if jsonl_path.endswith(".gz") else open
        with opener(jsonl_path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                stats.total_games += 1
                is_valid = True

                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    record = None
                if not isinstance(record, dict):
                    stats.corrupt_json += 1
                    stats.invalid_games += 1
                    continue

                game_status = record.get("game_status") or record.get("status")
                if game_status not in ("completed", "max_moves"):
                    stats.not_completed += 1
                    is_valid = False

                # Check winner
                winner = record.get("winner")
                if winner is None:
                    stats.missing_winner += 1
                    is_valid = False

                # Check moves
                moves = record.get("moves") or record.get("move_history") or record.get("moveHistory")
                if not isinstance(moves, list) or not moves:
                    stats.missing_moves += 1
                    is_valid = False
                else:
                    claimed = record.get("total_moves", record.get("totalMoves", len(moves)))
                    if type(claimed) is not int or claimed != len(moves):
                        stats.missing_moves += 1
                        is_valid = False
                    if len(moves) < 10:
                        stats.too_short += 1
                        is_valid = False

                # Check board type
                board_type = record.get("board_type") or record.get("boardType")
                if not board_type:
                    stats.missing_board_type += 1
                    is_valid = False

                # Check initial state
                initial_state = record.get("initial_state") or record.get("initialState")
                if not initial_state and not record.get("states") and not record.get("snapshots"):
                    stats.missing_initial_state += 1
                    is_valid = False

                if is_valid:
                    stats.valid_games += 1
                else:
                    stats.invalid_games += 1

        if stats.total_games == 0:
            stats.empty_file = True
            stats.errors.append("No records in file")

    except (OSError, EOFError, ValueError, zlib.error, RecursionError) as exc:
        return ValidationStats(path=jsonl_path, errors=[str(exc)])

    return stats


def find_data_files(directory: str, recursive: bool = True) -> tuple[list[str], list[str]]:
    """Find all DB and JSONL files in a directory.

    Returns:
        Tuple of (db_paths, jsonl_paths)
    """
    db_paths = []
    jsonl_paths = []

    if recursive:
        for root, _, files in os.walk(directory):
            for f in files:
                path = os.path.join(root, f)
                if f.endswith(".db"):
                    db_paths.append(path)
                elif f.endswith(".jsonl") or f.endswith(".jsonl.gz"):
                    jsonl_paths.append(path)
    else:
        for f in os.listdir(directory):
            path = os.path.join(directory, f)
            if os.path.isdir(path):
                continue
            if f.endswith(".db"):
                db_paths.append(path)
            elif f.endswith(".jsonl") or f.endswith(".jsonl.gz"):
                jsonl_paths.append(path)

    return sorted(db_paths), sorted(jsonl_paths)


def print_stats(stats: ValidationStats, verbose: bool = False) -> None:
    """Print validation statistics."""
    if stats.empty_file:
        status = "EMPTY"
    elif stats.errors:
        status = "ERROR"
    elif stats.entirely_unusable:
        status = "NO CANDIDATES"
    else:
        status = "PARTIAL" if stats.invalid_games else "OK"

    print(f"\n{stats.path}")
    print(f"  Status: {status}")
    print(f"  Total games: {stats.total_games}")
    print(f"  Structural candidates: {stats.valid_games} ({stats.usability_pct:.1f}%)")
    print(f"  Invalid games: {stats.invalid_games}")

    if verbose and stats.invalid_games > 0:
        if stats.missing_moves > 0:
            print(f"    - Missing moves: {stats.missing_moves}")
        if stats.missing_initial_state > 0:
            print(f"    - Missing initial state: {stats.missing_initial_state}")
        if stats.missing_snapshots > 0:
            print(f"    - Missing snapshots: {stats.missing_snapshots}")
        if stats.missing_winner > 0:
            print(f"    - Missing winner: {stats.missing_winner}")
        if stats.not_completed > 0:
            print(f"    - Not completed: {stats.not_completed}")
        if stats.too_short > 0:
            print(f"    - Too short (<10 moves): {stats.too_short}")
        if stats.missing_board_type > 0:
            print(f"    - Missing board type: {stats.missing_board_type}")
        if stats.corrupt_json > 0:
            print(f"    - Corrupt JSON: {stats.corrupt_json}")

    if stats.errors:
        for error in stats.errors:
            print(f"  ERROR: {error}")


def main():
    parser = argparse.ArgumentParser(description="Read-only structural checks for training candidates")
    parser.add_argument("paths", nargs="*", default=["."], help="Paths to validate (files or directories)")
    parser.add_argument("--fix", action="store_true", help="Retired. Source files are never rewritten")
    parser.add_argument("--delete-unusable", action="store_true", help="Retired. Source files are never deleted")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show detailed breakdown of issues")
    parser.add_argument("--no-recursive", action="store_true", help="Don't search directories recursively")
    parser.add_argument("--json", action="store_true", help="Output results as JSON")

    args = parser.parse_args()

    if args.fix or args.delete_unusable:
        print(READ_ONLY, file=sys.stderr)
        return 2

    all_stats = []

    for path in args.paths:
        if os.path.isfile(path):
            if path.endswith(".db"):
                stats = validate_sqlite_db(path)
                all_stats.append(stats)
            elif path.endswith(".jsonl") or path.endswith(".jsonl.gz"):
                stats = validate_jsonl_file(path)
                all_stats.append(stats)
            else:
                all_stats.append(
                    ValidationStats(
                        path=path,
                        errors=["Unsupported file type (expected .db, .jsonl, or .jsonl.gz)"],
                    )
                )
        elif os.path.isdir(path):
            db_paths, jsonl_paths = find_data_files(path, recursive=not args.no_recursive)

            for db_path in db_paths:
                stats = validate_sqlite_db(db_path)
                all_stats.append(stats)

            for jsonl_path in jsonl_paths:
                stats = validate_jsonl_file(jsonl_path)
                all_stats.append(stats)

        else:
            all_stats.append(ValidationStats(path=path, errors=["Path does not exist"]))

    files_with_issues = sum(bool(s.errors or s.invalid_games) for s in all_stats)
    # Output results
    if args.json:
        results = {
            "structural_only": True,
            "total_files": len(all_stats),
            "files_with_issues": files_with_issues,
            "entirely_unusable": sum(1 for s in all_stats if s.entirely_unusable),
            "empty_files": sum(1 for s in all_stats if s.empty_file),
            "total_games": sum(s.total_games for s in all_stats),
            "valid_games": sum(s.valid_games for s in all_stats),
            "invalid_games": sum(s.invalid_games for s in all_stats),
            "files_deleted": [],
            "details": [
                {
                    "path": s.path,
                    "total": s.total_games,
                    "valid": s.valid_games,
                    "invalid": s.invalid_games,
                    "usability_pct": s.usability_pct,
                    "entirely_unusable": s.entirely_unusable,
                    "empty": s.empty_file,
                    "errors": s.errors,
                }
                for s in all_stats
            ],
        }
        print(json.dumps(results, indent=2))
    else:
        print(f"\n{'=' * 60}")
        print("TRAINING DATA STRUCTURAL CHECK ONLY. Canonical history and replay parity remain required.")
        print(f"{'=' * 60}")

        for stats in all_stats:
            print_stats(stats, verbose=args.verbose)

        print(f"\n{'=' * 60}")
        print("SUMMARY")
        print(f"{'=' * 60}")
        print(f"Total files scanned: {len(all_stats)}")
        print(f"Files with issues: {files_with_issues}")
        print(f"Files with no candidates: {sum(1 for s in all_stats if s.entirely_unusable)}")
        print(f"Empty files: {sum(1 for s in all_stats if s.empty_file)}")
        print(f"Total games: {sum(s.total_games for s in all_stats)}")
        print(f"Structural candidates: {sum(s.valid_games for s in all_stats)}")
        print(f"Invalid games: {sum(s.invalid_games for s in all_stats)}")

    return 1 if not all_stats or any(s.errors or s.entirely_unusable or s.empty_file for s in all_stats) else 0


if __name__ == "__main__":
    sys.exit(main())
