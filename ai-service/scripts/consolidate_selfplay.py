#!/usr/bin/env python3
"""Consolidate scattered selfplay games into canonical databases.

Usage:
    python scripts/consolidate_selfplay.py
"""
import sqlite3
import sys
from contextlib import closing
from pathlib import Path


def consolidate_config(
    config: str,
    base_dir: Path = Path("data/selfplay/p2p_hybrid"),
    dest_dir: Path = Path("data/games"),
) -> int | None:
    """Consolidate games for a single config.

    IMPORTANT: This function MERGES games into existing canonical DBs.
    It does NOT delete/replace existing data.

    Returns the final game count, or None if consolidation failed for this config.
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

    # Find first source DB to copy schema from
    source_dbs = list(source_dir.rglob("games.db"))
    if not source_dbs:
        print(f"No source databases for {config}")
        return 0

    # Only create schema if dest didn't exist or was a 0-byte file with no WAL
    if needs_schema:
        dest_db.parent.mkdir(parents=True, exist_ok=True)
        with (
            closing(sqlite3.connect(str(source_dbs[0]))) as first_src,
            closing(sqlite3.connect(str(dest_db))) as dest_conn,
        ):
            # Copy games table schema
            games_schema = first_src.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='games'"
            ).fetchone()
            if games_schema:
                dest_conn.execute(games_schema[0])

            # Copy game_moves table schema
            moves_schema = first_src.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='game_moves'"
            ).fetchone()
            if moves_schema:
                dest_conn.execute(moves_schema[0])

            dest_conn.commit()

    # Open dest for merging
    total_imported = 0
    total_skipped_no_moves = 0
    min_moves_required = 3  # DATA QUALITY GATE: Require at least 3 moves per game

    with closing(sqlite3.connect(str(dest_db))) as dest_conn:
        # Fail here if another program is writing. Otherwise every insert below would
        # fail one by one, unnoticed, and the run would look like a success.
        dest_conn.execute("BEGIN IMMEDIATE")

        # Find all source DBs and import
        for db_path in source_dbs:
            try:
                with closing(sqlite3.connect(str(db_path))) as src_conn:
                    # DATA QUALITY GATE: Only import games that HAVE move data
                    # Uses INNER JOIN to ensure moves exist before importing
                    games = src_conn.execute(
                        """
                        SELECT DISTINCT g.*
                        FROM games g
                        INNER JOIN game_moves m ON g.game_id = m.game_id
                        WHERE g.game_status IN ('complete', 'completed')
                        GROUP BY g.game_id
                        HAVING COUNT(m.game_id) >= ?
                        """,
                        (min_moves_required,),
                    ).fetchall()

                    for game in games:
                        game_id = game[0]  # First column is game_id
                        try:
                            # Build insert with available columns
                            placeholders = ",".join(["?"] * len(game))
                            dest_conn.execute(
                                f"INSERT OR IGNORE INTO games VALUES ({placeholders})", game
                            )

                            # Copy moves for this game (guaranteed to exist by INNER JOIN above)
                            moves = src_conn.execute(
                                "SELECT * FROM game_moves WHERE game_id = ?", (game_id,)
                            ).fetchall()
                            for move in moves:
                                placeholders = ",".join(["?"] * len(move))
                                dest_conn.execute(
                                    f"INSERT OR IGNORE INTO game_moves VALUES ({placeholders})",
                                    move,
                                )

                            total_imported += 1
                        except Exception:
                            pass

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
                        (min_moves_required,),
                    ).fetchone()[0]
                    total_skipped_no_moves += skipped
            except Exception as e:
                print(f"Error with {db_path}: {e}")

        dest_conn.commit()

        # Count final
        final_count = dest_conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]

    new_games = final_count - existing_count
    skipped_msg = (
        f", skipped {total_skipped_no_moves} without moves" if total_skipped_no_moves > 0 else ""
    )
    print(
        f"{config}: Added {new_games} new games (tried {total_imported}{skipped_msg}), total now: {final_count}"
    )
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
