#!/usr/bin/env python3
"""Consolidate scattered selfplay games into canonical databases.

Usage:
    python scripts/consolidate_selfplay.py
"""
from __future__ import annotations

import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from app.coordination.canonical_schema import CREATE_MOVES_TRIGGER, DROP_MOVES_TRIGGER

_EXTRA_GAME_TABLES = ("game_initial_state", "game_state_snapshots", "game_players")


def _table_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    """Return column names in table definition order, or [] if the table does not exist."""
    return [row[1] for row in conn.execute(f'PRAGMA table_info("{table}")').fetchall()]


def _has_zero_byte_wal(db_path: Path) -> bool:
    """Return True if db_path is 0 bytes with a -wal sidecar (opening it would delete -wal)."""
    wal_path = db_path.with_name(f"{db_path.name}-wal")
    return db_path.stat().st_size == 0 and wal_path.exists()


def _copy_schema_from_sources(source_dbs: list[Path], dest_db: Path) -> bool:
    """Copy table schemas from the first usable source DB into dest_db.

    Skips 0-byte DBs with -wal sidecars without opening them.
    Returns True if schema was created, False if no usable source DB was found.
    """
    dest_db.parent.mkdir(parents=True, exist_ok=True)
    for src_path in source_dbs:
        try:
            if _has_zero_byte_wal(src_path):
                continue
        except OSError:
            continue

        try:
            with closing(sqlite3.connect(str(src_path))) as first_src:
                first_src.execute("PRAGMA query_only=ON")
                games_schema = first_src.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='games'"
                ).fetchone()
                moves_schema = first_src.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='game_moves'"
                ).fetchone()
                if not games_schema or not moves_schema:
                    continue

                extra_schemas: list[str] = []
                for extra_table in _EXTRA_GAME_TABLES:
                    row = first_src.execute(
                        "SELECT sql FROM sqlite_master WHERE type='table' AND name=?",
                        (extra_table,),
                    ).fetchone()
                    if row and row[0]:
                        extra_schemas.append(row[0])

                trigger_row = first_src.execute(
                    "SELECT sql FROM sqlite_master "
                    "WHERE type='trigger' AND name='enforce_moves_on_insert'"
                ).fetchone()
        except (sqlite3.Error, OSError):
            continue

        with closing(sqlite3.connect(str(dest_db))) as dest_conn:
            dest_conn.execute(games_schema[0])
            dest_conn.execute(moves_schema[0])
            for schema_sql in extra_schemas:
                dest_conn.execute(schema_sql)
            if trigger_row and trigger_row[0]:
                dest_conn.execute(trigger_row[0])
            dest_conn.commit()
        return True

    return False


def consolidate_config(
    config: str,
    base_dir: Path = Path("data/selfplay/p2p_hybrid"),
    dest_dir: Path = Path("data/games"),
) -> int | None:
    """Consolidate games for a single config.

    IMPORTANT: This function MERGES games into existing canonical DBs.
    It does NOT delete/replace existing data.

    Returns the final game count, or None if consolidation had any failure for this config.
    """
    source_dir = base_dir / config
    dest_db = dest_dir / f"canonical_{config}.db"
    wal_path = dest_db.with_name(f"{dest_db.name}-wal")

    if not source_dir.exists():
        print(f"No source directory for {config}")
        return 0

    # CRITICAL: Do NOT add dest_db.unlink() here!
    # See incident on Jan 2, 2026 where 235K+ games were lost.
    # This script MERGES games into existing canonical DBs.

    # Check if destination already exists and has data
    existing_count = 0
    needs_schema = False
    if dest_db.exists():
        try:
            dest_size = dest_db.stat().st_size
            has_wal = wal_path.exists()
        except OSError as e:
            print(
                f"ERROR: {config}: Cannot inspect existing DB {dest_db}: {e}; "
                "leaving database and any -wal/-shm files untouched and skipping import",
                file=sys.stderr,
            )
            return None

        if dest_size == 0 and not has_wal:
            needs_schema = True
            print(f"{config}: Existing DB is 0 bytes with no WAL, will initialize schema in place")
        elif dest_size == 0 and has_wal:
            print(
                f"ERROR: {config}: Existing DB {dest_db} is 0 bytes but {wal_path} exists; "
                "leaving database and any -wal/-shm files untouched and skipping import",
                file=sys.stderr,
            )
            return None
        else:
            existing_conn = None
            try:
                existing_conn = sqlite3.connect(f"{dest_db.resolve().as_uri()}?mode=ro", uri=True)
                existing_count = existing_conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]
                # Writing into a damaged database can destroy games that are still readable
                damage = existing_conn.execute("PRAGMA integrity_check(1)").fetchone()[0]
                if damage != "ok":
                    raise sqlite3.DatabaseError(f"it is damaged: {damage}")
                print(f"{config}: Existing DB has {existing_count} games, will merge new games")
            except (sqlite3.Error, OSError, TypeError, ValueError) as e:
                print(
                    f"ERROR: {config}: Failed to check existing DB {dest_db}: {e}; "
                    "leaving database and any -wal/-shm files untouched and skipping import",
                    file=sys.stderr,
                )
                return None
            finally:
                if existing_conn is not None:
                    existing_conn.close()
    else:
        if wal_path.exists():
            print(
                f"ERROR: {config}: Destination DB {dest_db} is missing but {wal_path} exists; "
                "leaving sidecar files untouched and skipping import",
                file=sys.stderr,
            )
            return None
        needs_schema = True

    # Find source DBs deterministically
    source_dbs = sorted(source_dir.rglob("games.db"))
    if not source_dbs:
        print(f"No source databases for {config}")
        return 0

    # Only create schema if dest didn't exist or was a 0-byte file with no WAL
    if needs_schema and not _copy_schema_from_sources(source_dbs, dest_db):
        for src_path in source_dbs:
            try:
                if _has_zero_byte_wal(src_path):
                    print(
                        f"ERROR: {config}: Skipping 0-byte source DB with -wal without opening: {src_path}",
                        file=sys.stderr,
                    )
            except OSError:
                pass
        print(
            f"ERROR: {config}: No usable source database found to initialize schema for {dest_db}",
            file=sys.stderr,
        )
        return None

    # Open dest for merging
    total_imported = 0
    total_skipped_no_moves = 0
    failed_games = 0
    skipped_wal_sources: list[Path] = []
    target_games_without_moves: list[str] = []
    min_moves_required = 3  # DATA QUALITY GATE: Require at least 3 moves per game

    with closing(sqlite3.connect(str(dest_db))) as dest_conn:
        # Fail here if another program is writing. Otherwise every insert below would
        # fail one by one, unnoticed, and the run would look like a success.
        dest_conn.execute("BEGIN IMMEDIATE")

        trigger_row = dest_conn.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE type='trigger' AND name='enforce_moves_on_insert'"
        ).fetchone()
        has_moves_trigger = trigger_row is not None
        trigger_sql = trigger_row[0] if (trigger_row and trigger_row[0]) else CREATE_MOVES_TRIGGER
        effective_min_moves = max(min_moves_required, 5) if has_moves_trigger else min_moves_required

        # GameReplayDB's enforce_moves_on_insert trigger requires moves before the games
        # row, while foreign keys require the games row first. Drop it for the duration
        # of this single transaction and restore it before committing.
        if has_moves_trigger:
            dest_conn.execute(DROP_MOVES_TRIGGER)

        dest_game_cols = set(_table_columns(dest_conn, "games"))
        dest_move_cols = set(_table_columns(dest_conn, "game_moves"))
        dest_extra_cols = {
            table: set(_table_columns(dest_conn, table)) for table in _EXTRA_GAME_TABLES
        }

        existing_game_ids = {
            row[0] for row in dest_conn.execute("SELECT game_id FROM games").fetchall()
        }
        existing_move_counts = {
            row[0]: int(row[1])
            for row in dest_conn.execute(
                "SELECT game_id, COUNT(*) FROM game_moves GROUP BY game_id"
            ).fetchall()
        }

        # Find all source DBs and import
        for db_path in source_dbs:
            try:
                if _has_zero_byte_wal(db_path):
                    print(
                        f"ERROR: {config}: Skipping 0-byte source DB with -wal without opening: {db_path}",
                        file=sys.stderr,
                    )
                    skipped_wal_sources.append(db_path)
                    continue
            except OSError as e:
                print(
                    f"ERROR: {config}: Cannot inspect source DB {db_path}: {e}",
                    file=sys.stderr,
                )
                skipped_wal_sources.append(db_path)
                continue

            try:
                with closing(sqlite3.connect(str(db_path))) as src_conn:
                    src_conn.execute("PRAGMA query_only=ON")

                    src_game_cols = _table_columns(src_conn, "games")
                    src_move_cols = _table_columns(src_conn, "game_moves")
                    if "game_id" not in src_game_cols or "game_id" not in src_move_cols:
                        print(
                            f"ERROR: {config}: Source DB {db_path} is missing games/game_moves tables",
                            file=sys.stderr,
                        )
                        continue

                    missing_game_cols = [c for c in src_game_cols if c not in dest_game_cols]
                    missing_move_cols = [c for c in src_move_cols if c not in dest_move_cols]

                    extra_table_cols: dict[str, list[str]] = {}
                    missing_extra_cols: dict[str, list[str]] = {}
                    for extra_table in _EXTRA_GAME_TABLES:
                        if not dest_extra_cols[extra_table]:
                            continue
                        s_cols = _table_columns(src_conn, extra_table)
                        if not s_cols or "game_id" not in s_cols:
                            continue
                        missing = [c for c in s_cols if c not in dest_extra_cols[extra_table]]
                        if missing:
                            missing_extra_cols[extra_table] = missing
                        else:
                            extra_table_cols[extra_table] = s_cols

                    qualified_game_cols = ", ".join(f'g."{c}"' for c in src_game_cols)
                    game_id_idx = src_game_cols.index("game_id")

                    # DATA QUALITY GATE: Only import games that HAVE move data
                    # Uses INNER JOIN to ensure moves exist before importing
                    games = src_conn.execute(
                        f"""
                        SELECT {qualified_game_cols}
                        FROM games g
                        INNER JOIN game_moves m ON g.game_id = m.game_id
                        WHERE g.game_status IN ('complete', 'completed')
                        GROUP BY g.game_id
                        HAVING COUNT(m.game_id) >= ?
                        """,
                        (effective_min_moves,),
                    ).fetchall()

                    named_game_cols = ", ".join(f'"{c}"' for c in src_game_cols)
                    game_placeholders = ", ".join("?" * len(src_game_cols))
                    named_move_cols = ", ".join(f'"{c}"' for c in src_move_cols)
                    move_placeholders = ", ".join("?" * len(src_move_cols))

                    for game in games:
                        game_id = game[game_id_idx]

                        if game_id in existing_game_ids:
                            if existing_move_counts.get(game_id, 0) == 0:
                                target_games_without_moves.append(game_id)
                                print(
                                    f"WARNING: {config}: Game {game_id} is already in {dest_db} "
                                    "without any moves (leaving untouched, not repairing here)",
                                    file=sys.stderr,
                                )
                            continue

                        if missing_game_cols or missing_move_cols or missing_extra_cols:
                            missing_parts: list[str] = []
                            if missing_game_cols:
                                missing_parts.append(
                                    f"games lacks column(s): {', '.join(missing_game_cols)}"
                                )
                            if missing_move_cols:
                                missing_parts.append(
                                    f"game_moves lacks column(s): {', '.join(missing_move_cols)}"
                                )
                            for tbl, cols in missing_extra_cols.items():
                                missing_parts.append(
                                    f"{tbl} lacks column(s): {', '.join(cols)}"
                                )
                            failed_games += 1
                            print(
                                f"ERROR: {config}: Failed to import game {game_id} from {db_path}: "
                                f"target schema mismatch ({'; '.join(missing_parts)})",
                                file=sys.stderr,
                            )
                            continue

                        dest_conn.execute("SAVEPOINT consolidate_game")
                        try:
                            dest_conn.execute(
                                f"INSERT INTO games ({named_game_cols}) VALUES ({game_placeholders})",
                                game,
                            )

                            # Copy moves for this game using named columns
                            moves = src_conn.execute(
                                f"SELECT {named_move_cols} FROM game_moves WHERE game_id = ?",
                                (game_id,),
                            ).fetchall()
                            if len(moves) < effective_min_moves:
                                raise sqlite3.IntegrityError(
                                    f"game {game_id} has only {len(moves)} moves "
                                    f"(need >= {effective_min_moves})"
                                )
                            for move in moves:
                                dest_conn.execute(
                                    f"INSERT INTO game_moves ({named_move_cols}) "
                                    f"VALUES ({move_placeholders})",
                                    move,
                                )

                            for extra_table, s_cols in extra_table_cols.items():
                                named_extra = ", ".join(f'"{c}"' for c in s_cols)
                                extra_rows = src_conn.execute(
                                    f'SELECT {named_extra} FROM "{extra_table}" WHERE game_id = ?',
                                    (game_id,),
                                ).fetchall()
                                if extra_rows:
                                    extra_placeholders = ", ".join("?" * len(s_cols))
                                    for extra_row in extra_rows:
                                        dest_conn.execute(
                                            f'INSERT INTO "{extra_table}" ({named_extra}) '
                                            f"VALUES ({extra_placeholders})",
                                            extra_row,
                                        )

                            dest_conn.execute("RELEASE SAVEPOINT consolidate_game")
                            existing_game_ids.add(game_id)
                            existing_move_counts[game_id] = len(moves)
                            total_imported += 1
                        except sqlite3.Error as e:
                            if not dest_conn.in_transaction:
                                raise
                            dest_conn.execute("ROLLBACK TO SAVEPOINT consolidate_game")
                            dest_conn.execute("RELEASE SAVEPOINT consolidate_game")
                            failed_games += 1
                            print(
                                f"ERROR: {config}: Failed to import game {game_id} from {db_path}: {e}",
                                file=sys.stderr,
                            )

                    # Track skipped games for reporting
                    skipped = src_conn.execute(
                        """
                        SELECT COUNT(*) FROM games g
                        WHERE g.game_status IN ('complete', 'completed')
                        AND g.game_id NOT IN (
                            SELECT DISTINCT game_id FROM game_moves
                            GROUP BY game_id
                            HAVING COUNT(*) >= ?
                        )
                        """,
                        (effective_min_moves,),
                    ).fetchone()[0]
                    total_skipped_no_moves += skipped
            except Exception as e:  # noqa: BLE001
                print(f"Error with {db_path}: {e}")

        if has_moves_trigger:
            dest_conn.execute(trigger_sql)

        dest_conn.commit()

        # Count final
        final_count = dest_conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]

    new_games = final_count - existing_count
    skipped_msg = (
        f", skipped {total_skipped_no_moves} without moves" if total_skipped_no_moves > 0 else ""
    )
    failed_msg = f", failed {failed_games}" if failed_games > 0 else ""
    print(
        f"{config}: Added {new_games} new games "
        f"(tried {total_imported}{skipped_msg}{failed_msg}), total now: {final_count}"
    )

    if failed_games > 0:
        print(
            f"ERROR: {config}: {failed_games} game(s) failed to consolidate into {dest_db}",
            file=sys.stderr,
        )
    if skipped_wal_sources or failed_games > 0:
        return None
    return final_count


def main(
    base_dir: Path = Path("data/selfplay/p2p_hybrid"),
    dest_dir: Path = Path("data/games"),
) -> int:
    configs = [
        "hex8_2p", "hex8_3p", "hex8_4p",
        "square8_2p", "square8_3p", "square8_4p",
        "square19_2p", "square19_3p", "square19_4p",
        "hexagonal_2p", "hexagonal_3p", "hexagonal_4p",
    ]

    total = 0
    failed_configs: list[str] = []
    for config in configs:
        try:
            count = consolidate_config(config, base_dir=base_dir, dest_dir=dest_dir)
        except (sqlite3.Error, OSError) as e:
            print(f"ERROR: {config}: Consolidation failed: {e}", file=sys.stderr)
            failed_configs.append(config)
            continue
        if count is None:
            failed_configs.append(config)
            continue
        total += count

    print(f"\nTotal games consolidated: {total}")
    if failed_configs:
        print(
            f"ERROR: Consolidation failed for {len(failed_configs)} config(s): "
            f"{', '.join(failed_configs)}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
