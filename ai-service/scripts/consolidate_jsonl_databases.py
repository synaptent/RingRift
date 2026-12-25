#!/usr/bin/env python3
"""Consolidate jsonl_aggregated.db files into per-config canonical databases.

This script merges the scattered jsonl_aggregated.db files (44 files, 147GB total)
into per-config canonical databases for faster training data export.

Features:
- Deduplicates by game_id
- Validates game completeness before merging
- VALIDATES MOVE DATA PRESENCE - games without moves are rejected
- Updates existing canonical databases incrementally
- Tracks merge statistics

Usage:
    # Dry run - show what would be merged
    python scripts/consolidate_jsonl_databases.py --dry-run

    # Merge all configs
    python scripts/consolidate_jsonl_databases.py

    # Merge specific config
    python scripts/consolidate_jsonl_databases.py --config hex8_4p

    # Strict mode - fail on any data integrity issues
    python scripts/consolidate_jsonl_databases.py --strict

    # Custom paths
    python scripts/consolidate_jsonl_databases.py \
        --source-dir /path/to/jsonl_dbs \
        --dest-dir /path/to/canonical

December 2025: Created for database consolidation.
December 2025: Added move data validation (games without moves are rejected).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# Configuration
OWC_SELFPLAY_DIR = Path(os.getenv("OWC_SELFPLAY_DIR", "/Volumes/RingRift-Data/selfplay_repository"))
OWC_CANONICAL_DIR = Path(os.getenv("OWC_CANONICAL_DIR", "/Volumes/RingRift-Data/canonical_games"))
MIN_MOVES_FOR_VALID = 5

# All supported configs
ALL_CONFIGS = [
    ("hex8", 2), ("hex8", 3), ("hex8", 4),
    ("square8", 2), ("square8", 3), ("square8", 4),
    ("square19", 2), ("square19", 3), ("square19", 4),
    ("hexagonal", 2), ("hexagonal", 3), ("hexagonal", 4),
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("consolidate")


@dataclass
class SourceValidationResult:
    """Result of validating a source database."""
    db_path: str = ""
    has_games_table: bool = False
    has_moves_table: bool = False
    game_count: int = 0
    games_with_moves: int = 0
    games_without_moves: int = 0
    is_valid: bool = False
    error: str | None = None


@dataclass
class MergeStats:
    """Statistics for merge operation."""
    source_db: str = ""
    config: str = ""
    games_scanned: int = 0
    games_valid: int = 0
    games_merged: int = 0
    games_duplicate: int = 0
    games_invalid: int = 0
    games_no_moves: int = 0  # Games skipped because they lack move data
    errors: list = field(default_factory=list)


@dataclass
class ConsolidationResult:
    """Result of consolidation for a config."""
    config: str = ""
    source_dbs: int = 0
    total_games_before: int = 0
    total_games_after: int = 0
    games_added: int = 0
    merge_stats: list = field(default_factory=list)


def find_jsonl_databases(base_dir: Path) -> list[Path]:
    """Find all jsonl_aggregated.db files."""
    databases = []
    for pattern in ["**/jsonl_aggregated.db", "**/jsonl_*.db"]:
        databases.extend(base_dir.glob(pattern))
    return list(set(databases))


def validate_source_database(
    db_path: Path,
    board_type: str,
    num_players: int,
) -> SourceValidationResult:
    """Validate a source database has move data.

    This is a CRITICAL validation step to prevent importing games without moves.
    Games without move data are useless for training and pollute databases.

    Returns:
        SourceValidationResult with validation details
    """
    result = SourceValidationResult(db_path=str(db_path))

    if not db_path.exists():
        result.error = "Database file does not exist"
        return result

    try:
        conn = sqlite3.connect(str(db_path))

        # Check if games table exists
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='games'"
        )
        result.has_games_table = cursor.fetchone() is not None

        # Check if game_moves table exists
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='game_moves'"
        )
        result.has_moves_table = cursor.fetchone() is not None

        if not result.has_games_table:
            result.error = "Missing 'games' table"
            conn.close()
            return result

        # Count games for this config
        cursor = conn.execute("""
            SELECT COUNT(*) FROM games
            WHERE board_type = ? AND num_players = ?
            AND game_status IN ('completed', 'finished')
            AND total_moves >= ?
        """, (board_type, num_players, MIN_MOVES_FOR_VALID))
        result.game_count = cursor.fetchone()[0]

        if result.game_count == 0:
            result.is_valid = True  # Empty but valid
            conn.close()
            return result

        # Check how many games have move data
        if result.has_moves_table:
            cursor = conn.execute("""
                SELECT COUNT(DISTINCT g.game_id)
                FROM games g
                INNER JOIN game_moves m ON g.game_id = m.game_id
                WHERE g.board_type = ? AND g.num_players = ?
                AND g.game_status IN ('completed', 'finished')
                AND g.total_moves >= ?
            """, (board_type, num_players, MIN_MOVES_FOR_VALID))
            result.games_with_moves = cursor.fetchone()[0]
        else:
            result.games_with_moves = 0

        result.games_without_moves = result.game_count - result.games_with_moves
        result.is_valid = True

        conn.close()
        return result

    except sqlite3.Error as e:
        result.error = f"Database error: {e}"
        return result


def get_existing_game_ids(db_path: Path) -> set[str]:
    """Get set of existing game IDs in database."""
    if not db_path.exists():
        return set()

    try:
        conn = sqlite3.connect(str(db_path))
        cursor = conn.execute("SELECT game_id FROM games")
        game_ids = {row[0] for row in cursor.fetchall()}
        conn.close()
        return game_ids
    except sqlite3.Error as e:
        logger.warning(f"Could not read game IDs from {db_path}: {e}")
        return set()


def count_games_for_config(db_path: Path, board_type: str, num_players: int) -> int:
    """Count valid games for a specific config in a database."""
    try:
        conn = sqlite3.connect(str(db_path))
        cursor = conn.execute("""
            SELECT COUNT(*) FROM games
            WHERE board_type = ? AND num_players = ?
            AND game_status IN ('completed', 'finished')
            AND total_moves >= ?
        """, (board_type, num_players, MIN_MOVES_FOR_VALID))
        count = cursor.fetchone()[0]
        conn.close()
        return count
    except sqlite3.Error:
        return 0


def ensure_canonical_schema(db_path: Path, reference_db: Path = None) -> None:
    """Ensure the canonical database has the correct schema.

    Uses the normalized schema compatible with jsonl_aggregated databases.
    """
    conn = sqlite3.connect(str(db_path))

    # Use normalized schema matching jsonl_aggregated format
    conn.execute("""
        CREATE TABLE IF NOT EXISTS games (
            game_id TEXT PRIMARY KEY,
            board_type TEXT NOT NULL,
            num_players INTEGER NOT NULL,
            rng_seed INTEGER,
            created_at TEXT NOT NULL,
            completed_at TEXT,
            game_status TEXT NOT NULL,
            winner INTEGER,
            termination_reason TEXT,
            total_moves INTEGER NOT NULL,
            total_turns INTEGER NOT NULL,
            duration_ms INTEGER,
            source TEXT,
            schema_version INTEGER NOT NULL DEFAULT 5,
            time_control_type TEXT DEFAULT 'none',
            initial_time_ms INTEGER,
            time_increment_ms INTEGER,
            metadata_json TEXT,
            quality_score REAL,
            quality_category TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS game_moves (
            game_id TEXT NOT NULL,
            move_number INTEGER NOT NULL,
            player INTEGER NOT NULL,
            position_q INTEGER,
            position_r INTEGER,
            move_type TEXT,
            move_json TEXT,
            move_probs TEXT,
            PRIMARY KEY (game_id, move_number),
            FOREIGN KEY (game_id) REFERENCES games(game_id)
        )
    """)

    # Initial state table (must use initial_state_json to match TypeScript)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS game_initial_state (
            game_id TEXT PRIMARY KEY,
            initial_state_json TEXT NOT NULL,
            compressed INTEGER DEFAULT 0,
            FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS game_state_snapshots (
            game_id TEXT NOT NULL,
            move_number INTEGER NOT NULL,
            state_json TEXT NOT NULL,
            PRIMARY KEY (game_id, move_number),
            FOREIGN KEY (game_id) REFERENCES games(game_id)
        )
    """)

    # Players table (must match TypeScript schema in SelfPlayGameService)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS game_players (
            game_id TEXT NOT NULL,
            player_number INTEGER NOT NULL,
            player_type TEXT,
            ai_type TEXT,
            ai_difficulty INTEGER,
            ai_profile_id TEXT,
            final_eliminated_rings INTEGER,
            final_territory_spaces INTEGER,
            final_rings_in_hand INTEGER,
            model_version TEXT,
            PRIMARY KEY (game_id, player_number),
            FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
        )
    """)

    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_games_config
        ON games(board_type, num_players)
    """)

    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_games_status
        ON games(game_status)
    """)

    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_games_created
        ON games(created_at)
    """)

    conn.commit()
    conn.close()


def merge_games(
    source_db: Path,
    dest_db: Path,
    board_type: str,
    num_players: int,
    existing_ids: set[str],
    dry_run: bool = False,
    strict: bool = False,
) -> MergeStats:
    """Merge valid games from source to destination database.

    This handles the normalized schema with separate tables:
    - games: main game metadata
    - game_moves: individual moves
    - game_initial_state: initial board state
    - game_state_snapshots: state snapshots
    - game_players: player info

    CRITICAL: Only merges games that have corresponding move data.
    Games without moves are skipped and logged as warnings.

    Args:
        source_db: Source database path
        dest_db: Destination database path
        board_type: Board type to filter by
        num_players: Number of players to filter by
        existing_ids: Set of game IDs already in destination
        dry_run: If True, don't actually write to database
        strict: If True, raise error on any integrity issues
    """
    stats = MergeStats(
        source_db=str(source_db),
        config=f"{board_type}_{num_players}p",
    )

    # Related tables to copy along with games
    RELATED_TABLES = [
        "game_moves",
        "game_initial_state",
        "game_state_snapshots",
        "game_players",
        "game_choices",
        "game_history_entries",
    ]

    try:
        src_conn = sqlite3.connect(str(source_db))
        src_conn.row_factory = sqlite3.Row

        # Check if source has game_moves table
        cursor = src_conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='game_moves'"
        )
        has_moves_table = cursor.fetchone() is not None

        if not has_moves_table:
            logger.warning(
                f"  SKIPPING {source_db.parent.name}: no game_moves table - "
                f"cannot import games without move data"
            )
            stats.errors.append("No game_moves table in source database")
            src_conn.close()
            return stats

        # Get valid games that HAVE move data (INNER JOIN ensures moves exist)
        src_game_cols_info = src_conn.execute("PRAGMA table_info(games)").fetchall()
        src_game_col_names = {row[1] for row in src_game_cols_info}
        excluded_clause = (
            "AND COALESCE(g.excluded_from_training, 0) = 0"
            if "excluded_from_training" in src_game_col_names
            else ""
        )

        cursor = src_conn.execute(f"""
            SELECT DISTINCT g.*
            FROM games g
            INNER JOIN game_moves m ON g.game_id = m.game_id
            WHERE g.board_type = ? AND g.num_players = ?
            AND g.game_status IN ('completed', 'finished')
            AND g.total_moves >= ?
            {excluded_clause}
        """, (board_type, num_players, MIN_MOVES_FOR_VALID))

        games_to_merge = []
        game_ids_to_merge = []
        seen_in_batch: set[str] = set()

        for row in cursor:
            stats.games_scanned += 1
            game_id = row["game_id"]

            if game_id in existing_ids or game_id in seen_in_batch:
                stats.games_duplicate += 1
                continue

            # Convert row to dict for easier access
            row_dict = dict(row)
            stats.games_valid += 1
            games_to_merge.append(row_dict)
            game_ids_to_merge.append(game_id)
            seen_in_batch.add(game_id)

        # Also count games WITHOUT moves to report them
        cursor = src_conn.execute(f"""
            SELECT COUNT(g.game_id) as no_moves_count
            FROM games g
            LEFT JOIN game_moves m ON g.game_id = m.game_id
            WHERE g.board_type = ? AND g.num_players = ?
            AND g.game_status IN ('completed', 'finished')
            AND g.total_moves >= ?
            {excluded_clause}
            AND m.game_id IS NULL
        """, (board_type, num_players, MIN_MOVES_FOR_VALID))
        no_moves_count = cursor.fetchone()[0]
        stats.games_no_moves = no_moves_count

        if no_moves_count > 0:
            logger.warning(
                f"  SKIPPED {no_moves_count} games without move data in {source_db.parent.name}"
            )
            if strict:
                raise ValueError(
                    f"Found {no_moves_count} games without move data in {source_db}. "
                    f"Use --no-strict to skip these games instead of failing."
                )

        if dry_run:
            stats.games_merged = len(games_to_merge)
            logger.debug(f"  [DRY-RUN] Would merge {len(games_to_merge)} games from {source_db.parent.name}")
            src_conn.close()
            return stats

        if not games_to_merge:
            src_conn.close()
            return stats

        def _is_valid_pos(pos: Any) -> bool:
            return isinstance(pos, dict) and "x" in pos and "y" in pos

        def _validate_move_rows(move_rows: list[Any], move_json_idx: int | None) -> bool:
            if not move_rows:
                return False
            if move_json_idx is None:
                return True
            for row in move_rows:
                move_json = row[move_json_idx]
                if not move_json:
                    continue
                try:
                    move_data = json.loads(move_json)
                except (json.JSONDecodeError, TypeError):
                    return False
                if not isinstance(move_data, dict):
                    return False
                move_type = move_data.get("type")
                to_pos = move_data.get("to")
                from_pos = move_data.get("from") or move_data.get("from_pos")
                capture_target = move_data.get("captureTarget") or move_data.get("capture_target")

                if move_type == "place_ring" and not _is_valid_pos(to_pos):
                    return False
                if move_type in ("move_stack", "move_ring", "build_stack"):
                    if not _is_valid_pos(from_pos) or not _is_valid_pos(to_pos):
                        return False
                if move_type == "overtaking_capture":
                    if (
                        not _is_valid_pos(from_pos)
                        or not _is_valid_pos(to_pos)
                        or not _is_valid_pos(capture_target)
                    ):
                        return False
                if move_type == "continue_capture_segment" and not _is_valid_pos(to_pos):
                    return False
            return True

        # Insert games and related tables atomically per game using SAVEPOINT
        dest_conn = sqlite3.connect(str(dest_db))
        try:
            dest_game_cols = {
                row[1] for row in dest_conn.execute("PRAGMA table_info(games)").fetchall()
            }
            columns = [c for c in games_to_merge[0].keys() if c in dest_game_cols]
            placeholders = ", ".join(["?" for _ in columns])
            col_names = ", ".join(columns)
            insert_sql = f"INSERT INTO games ({col_names}) VALUES ({placeholders})"

            # Precompute common columns for each available related table
            related_meta: list[tuple[str, list[str], bool]] = []
            for table_name in RELATED_TABLES:
                src_exists = src_conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                    (table_name,),
                ).fetchone()
                dest_exists = dest_conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                    (table_name,),
                ).fetchone()
                if not src_exists or not dest_exists:
                    continue
                src_cols = [row[1] for row in src_conn.execute(f"PRAGMA table_info({table_name})").fetchall()]
                dest_cols = {row[1] for row in dest_conn.execute(f"PRAGMA table_info({table_name})").fetchall()}
                common_cols = [c for c in src_cols if c in dest_cols]
                if not common_cols or "game_id" not in common_cols:
                    continue
                has_src_move_json = table_name == "game_moves" and "move_json" in src_cols
                related_meta.append((table_name, common_cols, has_src_move_json))

            moves_meta = next((m for m in related_meta if m[0] == "game_moves"), None)
            if moves_meta is None:
                stats.errors.append("No compatible game_moves schema between source and destination")
                return stats

            _, move_cols, has_src_move_json = moves_meta
            move_num_idx = move_cols.index("move_number") if "move_number" in move_cols else None
            inserted_in_run: list[str] = []

            for idx, game in enumerate(games_to_merge):
                game_id = game["game_id"]
                sp_name = f"sp_game_{idx}"

                # Verify true destination duplicate BEFORE any insert or savepoint
                if (
                    dest_conn.execute(
                        "SELECT 1 FROM games WHERE game_id = ?",
                        (game_id,),
                    ).fetchone()
                    is not None
                ):
                    stats.games_duplicate += 1
                    existing_ids.add(game_id)
                    continue

                # Validate source move completeness and move_json BEFORE touching destination
                move_col_sql = ", ".join(move_cols)
                move_rows = src_conn.execute(
                    f"SELECT {move_col_sql} FROM game_moves WHERE game_id = ?",
                    (game_id,),
                ).fetchall()
                if not move_rows:
                    stats.games_invalid += 1
                    continue

                declared_moves = game.get("total_moves")
                if declared_moves is not None:
                    if (
                        isinstance(declared_moves, bool)
                        or not isinstance(declared_moves, int)
                        or declared_moves <= 0
                        or len(move_rows) != declared_moves
                    ):
                        logger.debug(
                            f"  Skipping game {game_id}: move count {len(move_rows)} != declared {declared_moves}"
                        )
                        stats.games_invalid += 1
                        continue

                if move_num_idx is not None:
                    move_nums = [r[move_num_idx] for r in move_rows]
                    if any(isinstance(n, bool) or not isinstance(n, int) for n in move_nums):
                        logger.debug(f"  Skipping game {game_id}: non-integer move_number")
                        stats.games_invalid += 1
                        continue
                    sorted_nums = sorted(move_nums)
                    n_moves = len(move_rows)
                    if sorted_nums != list(range(n_moves)) and sorted_nums != list(range(1, n_moves + 1)):
                        logger.debug(
                            f"  Skipping game {game_id}: non-contiguous move_number sequence"
                        )
                        stats.games_invalid += 1
                        continue

                if has_src_move_json:
                    src_move_json_rows = src_conn.execute(
                        "SELECT move_json FROM game_moves WHERE game_id = ?",
                        (game_id,),
                    ).fetchall()
                    if not _validate_move_rows(src_move_json_rows, 0):
                        logger.debug(f"  Skipping game {game_id}: failed move validation")
                        stats.games_invalid += 1
                        continue

                dest_conn.execute(f"SAVEPOINT {sp_name}")
                try:
                    values = [game.get(col) for col in columns]
                    cur = dest_conn.execute(insert_sql, values)
                    if cur.rowcount != 1:
                        # Only classify as duplicate if destination actually holds the parent row
                        actually_present = (
                            dest_conn.execute(
                                "SELECT 1 FROM games WHERE game_id = ?",
                                (game_id,),
                            ).fetchone()
                            is not None
                        )
                        dest_conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                        dest_conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                        if actually_present:
                            stats.games_duplicate += 1
                            existing_ids.add(game_id)
                        else:
                            stats.errors.append(
                                f"Insert error for {game_id}: parent row was not inserted"
                            )
                        continue

                    for table_name, common_cols, _ in related_meta:
                        col_sql = ", ".join(common_cols)
                        ph_sql = ", ".join(["?"] * len(common_cols))
                        if table_name == "game_moves":
                            rows = move_rows
                        else:
                            rows = src_conn.execute(
                                f"SELECT {col_sql} FROM {table_name} WHERE game_id = ?",
                                (game_id,),
                            ).fetchall()
                        for row in rows:
                            child_cur = dest_conn.execute(
                                f"INSERT INTO {table_name} ({col_sql}) VALUES ({ph_sql})",
                                tuple(row),
                            )
                            if child_cur.rowcount != 1:
                                raise sqlite3.IntegrityError(
                                    f"Row insert ignored for {table_name} (game_id={game_id})"
                                )

                    dest_move_count = dest_conn.execute(
                        "SELECT COUNT(*) FROM game_moves WHERE game_id = ?",
                        (game_id,),
                    ).fetchone()[0]
                    if dest_move_count != len(move_rows) or (
                        declared_moves is not None and dest_move_count != declared_moves
                    ):
                        raise sqlite3.IntegrityError(
                            f"Inserted move count {dest_move_count} != expected {len(move_rows)} for {game_id}"
                        )

                    dest_conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                    stats.games_merged += 1
                    existing_ids.add(game_id)
                    inserted_in_run.append(game_id)
                except sqlite3.Error as e:
                    dest_conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                    dest_conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                    stats.errors.append(f"Insert error for {game_id}: {e}")

            # Batched orphan check limited strictly to rows inserted in this run
            # (safe beyond SQLITE_MAX_VARIABLE_NUMBER; never touches pre-existing rows)
            orphan_games: list[str] = []
            for start in range(0, len(inserted_in_run), 500):
                batch = inserted_in_run[start : start + 500]
                ph = ",".join("?" * len(batch))
                rows = dest_conn.execute(
                    f"""
                    SELECT g.game_id FROM games g
                    LEFT JOIN game_moves m ON g.game_id = m.game_id
                    WHERE g.game_id IN ({ph})
                    GROUP BY g.game_id
                    HAVING COUNT(m.game_id) = 0
                    """,
                    tuple(batch),
                ).fetchall()
                orphan_games.extend(r[0] for r in rows)

            if orphan_games:
                logger.warning(
                    f"  Found {len(orphan_games)} games without moves - removing before commit"
                )
                for orphan_id in orphan_games:
                    dest_conn.execute("DELETE FROM games WHERE game_id = ?", (orphan_id,))
                    existing_ids.discard(orphan_id)
                    stats.games_merged = max(0, stats.games_merged - 1)
                stats.errors.append(f"Removed {len(orphan_games)} orphan games (no moves)")

            dest_conn.commit()
        finally:
            dest_conn.close()
        src_conn.close()

    except sqlite3.Error as e:
        stats.errors.append(f"Database error: {e}")
        logger.error(f"Error merging from {source_db}: {e}")

    return stats


def consolidate_config(
    board_type: str,
    num_players: int,
    source_dir: Path = OWC_SELFPLAY_DIR,
    dest_dir: Path = OWC_CANONICAL_DIR,
    dry_run: bool = False,
    strict: bool = False,
) -> ConsolidationResult:
    """Consolidate all jsonl databases for a specific config.

    Args:
        board_type: Board type (e.g., 'hex8', 'square8')
        num_players: Number of players (2, 3, or 4)
        source_dir: Directory containing source databases
        dest_dir: Directory to write canonical databases
        dry_run: If True, don't actually write to database
        strict: If True, fail on any data integrity issues (games without moves)
    """
    config = f"{board_type}_{num_players}p"
    result = ConsolidationResult(config=config)

    logger.info(f"Consolidating {config}...")

    # Find all source databases
    source_dbs = find_jsonl_databases(source_dir)
    result.source_dbs = len(source_dbs)

    if not source_dbs:
        logger.warning(f"  No source databases found in {source_dir}")
        return result

    # Setup destination database
    dest_db = dest_dir / f"canonical_{board_type}_{num_players}p.db"
    dest_dir.mkdir(parents=True, exist_ok=True)

    if not dry_run:
        ensure_canonical_schema(dest_db)

    # Get existing game IDs for deduplication
    existing_ids = get_existing_game_ids(dest_db)
    result.total_games_before = len(existing_ids)

    logger.info(f"  Destination: {dest_db}")
    logger.info(f"  Existing games: {result.total_games_before}")
    logger.info(f"  Scanning {len(source_dbs)} source databases...")

    # First pass: count games per source
    sources_with_data = []
    for db in source_dbs:
        count = count_games_for_config(db, board_type, num_players)
        if count > 0:
            sources_with_data.append((db, count))
            logger.info(f"    {db.parent.name}: {count} games")

    if not sources_with_data:
        logger.info(f"  No {config} games found in any source database")
        return result

    # Second pass: merge games
    for db, count in sources_with_data:
        stats = merge_games(db, dest_db, board_type, num_players, existing_ids, dry_run, strict)
        result.merge_stats.append(stats)
        result.games_added += stats.games_merged

        if stats.games_merged > 0:
            logger.info(
                f"    Merged {stats.games_merged}/{stats.games_scanned} from {db.parent.name} "
                f"({stats.games_duplicate} dups, {stats.games_invalid} invalid)"
            )

    # Final count
    if not dry_run:
        result.total_games_after = len(get_existing_game_ids(dest_db))
    else:
        result.total_games_after = result.total_games_before + result.games_added

    logger.info(
        f"  {config}: {result.total_games_before} -> {result.total_games_after} games "
        f"(+{result.games_added})"
    )

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Consolidate jsonl_aggregated databases into canonical databases",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dry-run", action="store_true", help="Show what would be done")
    parser.add_argument("--config", type=str, help="Specific config (e.g., hex8_4p)")
    parser.add_argument("--source-dir", type=str, default=str(OWC_SELFPLAY_DIR))
    parser.add_argument("--dest-dir", type=str, default=str(OWC_CANONICAL_DIR))
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on any data integrity issues (games without move data)"
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    source_dir = Path(args.source_dir)
    dest_dir = Path(args.dest_dir)

    if not source_dir.exists():
        logger.error(f"Source directory does not exist: {source_dir}")
        sys.exit(1)

    if args.dry_run:
        logger.info("DRY RUN - no changes will be made")

    if args.strict:
        logger.info("STRICT MODE - will fail on any data integrity issues")

    # Determine which configs to process
    if args.config:
        parts = args.config.split("_")
        if len(parts) == 2 and parts[1].endswith("p"):
            board_type = parts[0]
            num_players = int(parts[1].rstrip("p"))
            configs = [(board_type, num_players)]
        else:
            logger.error(f"Invalid config format: {args.config} (expected: hex8_2p)")
            sys.exit(1)
    else:
        configs = ALL_CONFIGS

    # Process each config
    results = []
    total_added = 0
    total_skipped_no_moves = 0

    for board_type, num_players in configs:
        result = consolidate_config(
            board_type, num_players,
            source_dir, dest_dir,
            args.dry_run,
            args.strict,
        )
        results.append(result)
        total_added += result.games_added
        # Sum games skipped due to no move data
        for stats in result.merge_stats:
            total_skipped_no_moves += stats.games_no_moves

    # Summary
    print("\n" + "=" * 60)
    print("CONSOLIDATION SUMMARY")
    print("=" * 60)
    for r in results:
        if r.games_added > 0 or r.total_games_after > 0:
            print(f"  {r.config}: {r.total_games_before} -> {r.total_games_after} (+{r.games_added})")
    print(f"\nTotal games added: {total_added}")
    if total_skipped_no_moves > 0:
        print(f"WARNING: Skipped {total_skipped_no_moves} games without move data")
    if args.dry_run:
        print("\n(DRY RUN - no changes were made)")


if __name__ == "__main__":
    main()
