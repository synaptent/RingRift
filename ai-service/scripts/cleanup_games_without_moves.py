#!/usr/bin/env python3
"""Clean up games without move data from databases.

Only completed games claiming moves but lacking any recorded play are candidates.
Use on closed, normalized databases. Keep unfinished games, inline moves, history,
snapshots and games whose starting position holds moves or pieces. Refuse unknown
layouts and damaged files. Changes are atomic per database.

Before a game is removed, its whole record is saved beside the database, in
<database>.removed-<time>.json, and read back. A stopped or failed run can leave
such a file too, so the file alone does not prove that its games were removed.

Usage:
    # Dry run - show what would be deleted
    python scripts/cleanup_games_without_moves.py --dry-run

    # Clean all canonical databases
    python scripts/cleanup_games_without_moves.py --execute

    # Clean specific database
    python scripts/cleanup_games_without_moves.py --db data/games/canonical_hex8.db --execute

    # List all databases with orphan games
    python scripts/cleanup_games_without_moves.py --list-orphans

December 2025: Created for move data integrity enforcement.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import logging
import os
import sqlite3
import sys
import zlib
from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("cleanup")


@dataclass
class OrphanGameInfo:
    """Information about an orphan game (game without move data)."""

    game_id: str
    board_type: str
    num_players: int
    total_moves: int  # Claimed moves in games table
    actual_moves: int  # Actual moves in game_moves table
    created_at: str
    game_status: str


@dataclass
class CleanupResult:
    """Result of cleanup operation."""

    db_path: str = ""
    orphan_games: list[OrphanGameInfo] = field(default_factory=list)
    games_deleted: int = 0
    related_records_deleted: dict[str, int] = field(default_factory=dict)
    dry_run: bool = True
    error: str | None = None
    total_games: int | None = None  # Before cleanup, in the candidate snapshot.
    saved_records: str | None = None  # File holding every removed record.


def find_canonical_databases(base_dir: Path) -> list[Path]:
    """Find all canonical game databases."""
    databases = []
    for pattern in ["canonical_*.db", "games/*.db", "**/canonical_*.db"]:
        databases.extend(base_dir.glob(pattern))
    # Filter out non-game databases
    databases = [db for db in databases if "jsonl" not in db.name and "sync" not in db.name and "elo" not in db.name]
    return list(set(databases))


# Rows in these tables are evidence of play, even if the normalized move
# table is empty. Only the two setup tables are candidates for cleanup.
_PLAY = ("game_moves", "game_history_entries", "game_choices", "game_state_snapshots", "game_nnue_features")
_SETUP = ("game_initial_state", "game_players")


def _connect(db_path: Path, *, dry_run: bool) -> sqlite3.Connection:
    uri = db_path.resolve().as_uri()
    if not dry_run:
        return sqlite3.connect(f"{uri}?mode=rw", uri=True)
    # For a closed database in WAL mode, the default for replays, a read-only connection
    # fails or leaves new -wal and -shm files behind, depending on the SQLite build. Read
    # the file by itself, but only when no other file can hold newer games.
    with open(db_path, "rb") as f:
        wal_mode = f.read(20)[18:] == b"\x02\x02"
    if wal_mode and not any(Path(f"{db_path.resolve()}{suffix}").exists() for suffix in ("-wal", "-journal")):
        return sqlite3.connect(f"{uri}?mode=ro&immutable=1", uri=True)
    return sqlite3.connect(f"{uri}?mode=ro", uri=True)


def _layout(conn: sqlite3.Connection) -> set[str]:
    """Check the normalized schema before trusting either the preview or a delete."""
    if sqlite3.sqlite_version_info < (3, 37, 0):
        raise sqlite3.DatabaseError("SQLite 3.37 or newer is required to check for ordinary tables")
    tables = {name.lower(): kind for schema, name, kind, *_ in conn.execute("PRAGMA table_list") if schema == "main"}
    if not {"games", "game_moves"} <= tables.keys():
        raise sqlite3.DatabaseError("Expected normalized games and game_moves tables")

    for table in ("games", *_PLAY, *_SETUP):
        if table not in tables:
            continue
        if tables[table] != "table":
            raise sqlite3.DatabaseError(f"Expected an ordinary table for {table}")
        info = conn.execute(f"PRAGMA table_xinfo({table})").fetchall()
        columns = {row[1].lower() for row in info}
        if "game_id" not in columns:
            raise sqlite3.DatabaseError(f"Missing {table}.game_id")
        if table == "games" and [row[1].lower() for row in info if row[5]] != ["game_id"]:
            raise sqlite3.DatabaseError("Expected games keyed by game_id")
        if table == "game_moves" and not {"move_number", "move_json"} <= columns:
            raise sqlite3.DatabaseError("Unrecognized game_moves layout")

    # Existing completion checks run on insert/update. Refuse triggers or
    # foreign keys that could make deletion affect more than the selected rows.
    for (table,) in conn.execute(
        "SELECT tbl_name FROM sqlite_master WHERE type='trigger' AND upper(sql) LIKE '%DELETE%'"
    ):
        if table.lower() in ("games", *_SETUP):
            raise sqlite3.DatabaseError(f"Unexpected delete trigger on {table}")
    for child, parent, source, target in conn.execute("""
        SELECT lower(m.name), lower(f."table"), lower(f."from"), lower(f."to")
        FROM sqlite_master m JOIN pragma_foreign_key_list(m.name) f
        WHERE m.type='table'
    """):
        if parent in _SETUP or (
            parent == "games" and (child not in (*_PLAY, *_SETUP) or source != "game_id" or target != "game_id")
        ):
            raise sqlite3.DatabaseError(f"Unexpected reference from {child} to {parent}")
    return set(tables)


def _candidates(conn: sqlite3.Connection, tables: set[str]) -> Iterator[OrphanGameInfo]:
    # The incremental writer creates active rows before writing their moves.
    # Migrated and aggregated databases can retain actions in a games column.
    # A non-NULL value may be the only surviving copy, even if truncated.
    query = """
        SELECT g.game_id, g.board_type, g.num_players, g.total_moves, 0, g.created_at, g.game_status
        FROM games g
        WHERE g.game_status IN ('completed', 'finished', 'complete')
          AND typeof(g.game_id) = 'text' AND length(g.game_id) > 0
          AND typeof(g.total_moves) = 'integer' AND g.total_moves > 0
    """
    columns = {row[1].lower() for row in conn.execute("PRAGMA table_xinfo(games)")}
    for column in sorted(columns - {"total_moves"}):
        if "moves" in column or "history" in column:
            query += f' AND g."{column}" IS NULL'
    if "metadata_json" in columns:
        # Imported games can hold their only moves here, for migrate_jsonl_moves.py to recover.
        for text in ('"moves', "history"):
            query += f" AND ifnull(CAST(g.metadata_json AS TEXT), '') NOT LIKE '%{text}%'"
    # SQLite uses the left column's collation. In mixed schemas either
    # direction can identify play that the other comparison misses.
    for table in _PLAY:
        if table in tables:
            query += f" AND NOT EXISTS (SELECT 1 FROM {table} p WHERE g.game_id = p.game_id)"
            query += f" AND NOT EXISTS (SELECT 1 FROM {table} p WHERE p.game_id = g.game_id)"
    for row in conn.execute(query):
        game = OrphanGameInfo(*row)
        for table in _SETUP:
            if table in tables:
                _check_setup_identity(conn, table, game.game_id)
        if "game_initial_state" not in tables or _starts_empty(conn, game.game_id):
            yield game


def _starts_empty(conn: sqlite3.Connection, game_id: str) -> bool:
    """Whether the starting position provably holds neither moves nor pieces."""
    cursor = conn.execute("SELECT * FROM game_initial_state WHERE game_id=?", (game_id,))
    names = [column[0].lower() for column in cursor.description]
    for values in cursor:
        row = dict(zip(names, values, strict=True))
        text, compressed = row.pop("initial_state_json", None), row.pop("compressed", None)
        del row["game_id"]
        if any(value is not None for value in row.values()):
            return False  # An unknown column may hold the only copy.
        if text is None:
            continue
        try:
            state = json.loads(gzip.decompress(text) if compressed else text)
            board = state["board"]
            pieces = [board.get(key) for key in ("stacks", "markers", "collapsedSpaces", "collapsed_spaces")]
            history = [value for key, value in state.items() if "history" in key.lower()]
        except (OSError, EOFError, ValueError, TypeError, KeyError, AttributeError, zlib.error):
            return False
        if any(pieces) or any(history):
            return False
    return True


def _check_setup_identity(conn: sqlite3.Connection, table: str, game_id: str) -> None:
    # A child key can match DELETE's bound ID through case folding or numeric
    # conversion. COUNT would agree with the same wrong deletion. Require exact
    # text for both those rows and any setup the parent considers its own.
    ambiguous = conn.execute(
        f"""
        SELECT 1 FROM games g JOIN {table} s ON (s.game_id = ?1 OR g.game_id = s.game_id)
        WHERE g.game_id = ?1 AND (typeof(s.game_id) != 'text' OR s.game_id COLLATE BINARY != ?1)
        LIMIT 1
        """,
        (game_id,),
    ).fetchone()
    if ambiguous:
        raise sqlite3.DatabaseError(f"Ambiguous game_id in {table}")


def _preview(db_path: Path) -> Iterator[OrphanGameInfo]:
    with closing(_connect(db_path, dry_run=True)) as conn, conn:
        conn.execute("BEGIN")
        yield from _candidates(conn, _layout(conn))


def find_orphan_games(db_path: Path) -> list[OrphanGameInfo]:
    """List candidates from one read-only snapshot. Surface scan errors to the caller."""
    return list(_preview(db_path))


def _save_records(conn: sqlite3.Connection, db_path: Path, tables: set[str], ids: list[tuple[str]]) -> Path:
    """Save every row about to be removed, and prove that the file can be read back."""
    saved = {"database": db_path.name, "tables": {}}
    for table in ("games", *_SETUP):
        if table not in tables:
            continue
        rows = []
        for key in ids:
            cursor = conn.execute(f"SELECT * FROM {table} WHERE game_id=?", key)
            rows += [
                [{"base64": base64.b64encode(v).decode()} if isinstance(v, bytes) else v for v in row] for row in cursor
            ]
        sql = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND lower(name)=?", (table,)).fetchone()
        saved["tables"][table] = {"sql": sql[0], "columns": [column[0] for column in cursor.description], "rows": rows}
    db_path = db_path.resolve()
    path = db_path.with_name(f"{db_path.name}.removed-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json")
    with open(path, "x", encoding="utf-8") as f:
        json.dump(saved, f)
        f.flush()
        os.fsync(f.fileno())
    if json.loads(path.read_text(encoding="utf-8")) != saved:
        raise OSError(f"Saved records differ from the database: {path}")
    return path


def cleanup_orphan_games(db_path: Path, dry_run: bool = True) -> CleanupResult:
    """Classify under the writer lock, never reusing a previous preview."""
    result = CleanupResult(db_path=str(db_path), dry_run=dry_run)
    try:
        with closing(_connect(db_path, dry_run=dry_run)) as conn, conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("BEGIN" if dry_run else "BEGIN IMMEDIATE")
            tables = _layout(conn)
            result.total_games = conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]
            candidates = list(_candidates(conn, tables))
            if not candidates:
                return result
            # A damaged index can hide moves that are still in their table.
            check = conn.execute("PRAGMA integrity_check(1)").fetchone()[0]
            if check != "ok":
                raise sqlite3.DatabaseError(f"Damaged database: {check}")
            ids = [(game.game_id,) for game in candidates]
            counts = {}
            for table in _SETUP:
                if table in tables:
                    counts[table] = sum(
                        conn.execute(f"SELECT COUNT(*) FROM {table} WHERE game_id=?", key).fetchone()[0] for key in ids
                    )
            if not dry_run:
                saved = _save_records(conn, db_path, tables, ids)
                logger.info("Saved %d records to %s before removing them", len(ids), saved)
                result.saved_records = str(saved)
                for table, expected in (*counts.items(), ("games", len(ids))):
                    before = conn.total_changes
                    deleted = conn.executemany(f"DELETE FROM {table} WHERE game_id=?", ids)
                    # total_changes also includes any cascading modifications.
                    if deleted.rowcount != expected or conn.total_changes - before != expected:
                        raise sqlite3.DatabaseError(f"Unexpected number of rows deleted from {table}")

        # Neither partial writes nor failed commits count as deletions.
        result.orphan_games = candidates
        result.games_deleted = len(ids)
        result.related_records_deleted = counts
    except (sqlite3.Error, OSError) as exc:
        result.total_games = None
        result.error = str(exc)
        logger.error("Cannot clean %s: %s", db_path, exc)
    return result


def list_orphans_by_config(db_path: Path) -> dict[str, int]:
    """Count the same candidates shown in the dry-run."""
    return dict(Counter(f"{game.board_type}_{game.num_players}p" for game in _preview(db_path)))


def main():
    parser = argparse.ArgumentParser(
        description="Clean up completed games without recorded play in closed, normalized databases",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--db", type=str, help="Specific database to clean (default: all canonical databases)")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(Path(__file__).parent.parent / "data" / "games"),
        help="Directory containing game databases",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Show what would be deleted without deleting")
    mode.add_argument("--execute", action="store_true", help="Actually delete orphan games (required to make changes)")
    mode.add_argument("--list-orphans", action="store_true", help="List all databases and their orphan game counts")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Determine which databases to process
    if args.db:
        databases = [Path(args.db)]
        if not databases[0].exists():
            logger.error(f"Database not found: {args.db}")
            sys.exit(1)
    else:
        data_dir = Path(args.data_dir)
        if not data_dir.exists():
            logger.error(f"Data directory not found: {data_dir}")
            sys.exit(1)
        databases = find_canonical_databases(data_dir)

    if not databases:
        logger.warning("No databases found to process")
        sys.exit(0)

    # List orphans mode
    if args.list_orphans:
        print("\n" + "=" * 70)
        print("ORPHAN GAMES BY DATABASE AND CONFIG")
        print("=" * 70)

        total_orphans = 0
        failed = []
        for db in sorted(databases):
            try:
                orphan_counts = list_orphans_by_config(db)
            except (sqlite3.Error, OSError) as exc:
                failed.append(db)
                logger.error("Cannot inspect %s: %s", db, exc)
                continue
            if orphan_counts:
                db_total = sum(orphan_counts.values())
                total_orphans += db_total
                print(f"\n{db.name}: {db_total} total orphans")
                for config, count in sorted(orphan_counts.items()):
                    print(f"  {config}: {count}")

        print(f"\n{'=' * 70}")
        if failed:
            print("Failed to inspect:", ", ".join(str(db) for db in failed))
            sys.exit(1)
        print(f"TOTAL ORPHAN GAMES: {total_orphans}")
        return

    dry_run = not args.execute

    if dry_run:
        print("\nDRY RUN - no changes will be made")
    else:
        print("\nEXECUTE MODE - orphan games will be deleted")

    # Process databases
    results = []
    total_deleted = 0

    for db in databases:
        result = cleanup_orphan_games(db, dry_run=dry_run)
        results.append(result)
        total_deleted += result.games_deleted

        if result.orphan_games and args.verbose:
            print(f"\n  Orphan games in {db.name}:")
            for orphan in result.orphan_games[:10]:  # Show first 10
                print(
                    f"    {orphan.game_id}: {orphan.board_type}_{orphan.num_players}p "
                    f"(claimed: {orphan.total_moves}, actual: {orphan.actual_moves})"
                )
            if len(result.orphan_games) > 10:
                print(f"    ... and {len(result.orphan_games) - 10} more")

    # Summary
    print("\n" + "=" * 60)
    print("CLEANUP SUMMARY")
    print("=" * 60)

    for r in results:
        if r.games_deleted > 0:
            db_name = Path(r.db_path).name
            action = "Would delete" if dry_run else "Deleted"
            print(f"  {db_name}: {action} {r.games_deleted} orphan games")
            if r.related_records_deleted:
                for table, count in r.related_records_deleted.items():
                    if count > 0:
                        print(f"    {table}: {count} records")

    print(f"\n{'Total games' if dry_run else 'Games'} {'to delete' if dry_run else 'deleted'}: {total_deleted}")

    failed = [r.db_path for r in results if r.error]
    if failed:
        print("Failed to process:", ", ".join(failed))
        sys.exit(1)

    if dry_run:
        print("\n(DRY RUN - use --execute to actually delete)")


if __name__ == "__main__":
    main()
