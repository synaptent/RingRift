#!/usr/bin/env python3
"""Cleanup tool for corrupt game data in selfplay databases.

Identifies and removes games with corrupt move data:
- from_pos=None on move_stack moves (legacy corruption)
- to=None on place_ring moves (Dec 2025 bug - phase extracted from post-move state)

Usage:
    # Analyze corruption in a database
    python cleanup_corrupt_games.py analyze --db data/games/all_selfplay_v2.db

    # Delete corrupt games
    python cleanup_corrupt_games.py delete --db data/games/all_selfplay_v2.db --confirm

    # Export only valid games to new database
    python cleanup_corrupt_games.py export-valid --db data/games/all_selfplay_v2.db \
        --output data/games/all_selfplay_v2_clean.db
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

# Add ai-service to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Unified logging setup
from app.utils.sqlite_utils import sqlite_cantopen_error
from scripts.lib.logging_config import setup_script_logging

logger = setup_script_logging("cleanup_corrupt_games")


from enum import Enum

# Move type position requirements - defines which position fields are required
# for each move type. Move types not listed here don't require positions
# (e.g., swap_sides, forced_elimination, skip_placement, process_line).
POSITION_REQUIREMENTS = {
    "place_ring": {"to"},
    "move_stack": {"from_pos", "to"},
    "move_ring": {"from_pos", "to"},  # Legacy alias
    "build_stack": {"from_pos", "to"},  # Legacy alias
    "overtaking_capture": {"from_pos", "to", "capture_target"},
    "continue_capture_segment": {"to"},
}


def is_move_corrupted(move) -> bool:
    """Check if a move has corrupted data (missing required position fields).

    Corruption patterns covered:
    - place_ring with to=None
    - move_stack with from_pos=None or to=None
    - overtaking_capture with missing positions or capture_target
    - Any move type missing its required position fields

    Returns:
        True if move is corrupted, False otherwise.
    """
    move_type = getattr(move, "type", None)

    # Handle enum types
    if isinstance(move_type, Enum):
        move_type = move_type.value

    # Get required fields for this move type
    required = POSITION_REQUIREMENTS.get(move_type, set())

    # Check each required field
    if "to" in required and getattr(move, "to", None) is None:
        return True

    if "from_pos" in required and getattr(move, "from_pos", None) is None:
        return True

    if "capture_target" in required and getattr(move, "capture_target", None) is None:
        return True

    return False


def _reject_empty_db_with_wal(db_path: Path) -> None:
    """Refuse to open a 0-byte database beside a non-empty -wal, which SQLite would delete."""
    if db_path.exists() and db_path.stat().st_size == 0:
        wal = Path(f"{db_path}-wal")
        if wal.exists() and wal.stat().st_size > 0:
            raise sqlite_cantopen_error(f"{db_path} is empty beside a non-empty -wal file")


def _require_existing_db(db_path: str) -> Path:
    """Validate that db_path is an existing regular file instead of creating an empty DB."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"Database file not found: {db_path}")
    _reject_empty_db_with_wal(path)
    return path


def _close_wal(db_path: Path) -> None:
    """Write a database's -wal file back into it, so that the database can be moved or replaced."""
    _reject_empty_db_with_wal(db_path)
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode=DELETE")


def _reconstruct_final_state(source_db, game_id: str, meta: dict, initial_state, moves):
    """Reconstruct final GameState for store_game() without mutating source DB."""
    total_moves = meta.get("total_moves")
    if isinstance(total_moves, int) and total_moves > 0:
        try:
            state = source_db.get_state_at_move(game_id, total_moves - 1)
            if state is not None:
                return state
        except (sqlite3.Error, KeyError, ValueError, TypeError):
            pass

    from app.game_engine import GameEngine

    state = initial_state
    for move in moves:
        state = GameEngine.apply_move(state, move)
    return state


def analyze_move_corruption(db_path: str, sample_size: int = 1000) -> dict:
    """Analyze move data corruption in a database.

    Returns statistics about corrupt vs valid games.
    """
    _require_existing_db(db_path)
    from app.db import GameReplayDB
    from app.models import BoardType

    stats = {
        "total_games": 0,
        "games_with_moves": 0,
        "corrupt_games": 0,
        "valid_games": 0,
        "unreadable_games": 0,
        "corrupt_by_type": {},
        "sample_corrupt_ids": [],
        "sample_valid_ids": [],
    }

    # Include all board types including hex8
    board_types = [BoardType.SQUARE8, BoardType.SQUARE19, BoardType.HEXAGONAL, BoardType.HEX8]

    with GameReplayDB(db_path) as db:
        for board_type in board_types:
            for num_players in [2, 3, 4]:
                count = 0
                for meta, _initial_state, moves in db.iterate_games(
                    board_type=board_type,
                    num_players=num_players,
                    require_moves=True,
                ):
                    stats["total_games"] += 1
                    game_id = meta.get("game_id")

                    if not moves:
                        continue

                    stats["games_with_moves"] += 1
                    game_is_corrupt = False

                    # Check for any corrupted moves using unified checker
                    for m in moves:
                        if is_move_corrupted(m):
                            game_is_corrupt = True
                            break

                    if game_is_corrupt:
                        stats["corrupt_games"] += 1
                        key = f"{board_type.value}_{num_players}p"
                        stats["corrupt_by_type"][key] = stats["corrupt_by_type"].get(key, 0) + 1
                        if len(stats["sample_corrupt_ids"]) < 10:
                            stats["sample_corrupt_ids"].append(game_id)
                    else:
                        stats["valid_games"] += 1
                        if len(stats["sample_valid_ids"]) < 10:
                            stats["sample_valid_ids"].append(game_id)

                    count += 1
                    if count >= sample_size:
                        break

                if count > 0:
                    logger.info(f"  {board_type.value} {num_players}p: checked {count} games")

        stats["unreadable_games"] = len(db.unreadable_games)
    return stats


def delete_corrupt_games(db_path: str, dry_run: bool = True) -> int:
    """Delete games with corrupt move data.

    Args:
        db_path: Path to database
        dry_run: If True, only count games to delete without deleting

    Returns:
        Number of games deleted (or would be deleted in dry run)
    """
    _require_existing_db(db_path)
    from app.db import GameReplayDB
    from app.models import BoardType

    corrupt_ids: list[str] = []

    # Include all board types including hex8
    board_types = [BoardType.SQUARE8, BoardType.SQUARE19, BoardType.HEXAGONAL, BoardType.HEX8]

    logger.info("Scanning for corrupt games...")

    with GameReplayDB(db_path) as db:
        for board_type in board_types:
            for num_players in [2, 3, 4]:
                type_count = 0
                for meta, _initial_state, moves in db.iterate_games(
                    board_type=board_type,
                    num_players=num_players,
                    require_moves=True,
                    limit=sys.maxsize,  # without this, iterate_games() stops after 10,000 games
                ):
                    game_id = meta.get("game_id")
                    if not moves:
                        continue

                    # Check for any corrupted moves using unified checker
                    for m in moves:
                        if is_move_corrupted(m):
                            corrupt_ids.append(game_id)
                            type_count += 1
                            break

                if type_count > 0:
                    logger.info(f"  {board_type.value} {num_players}p: {type_count} corrupt games")

    logger.info(f"Total corrupt games: {len(corrupt_ids)}")

    if dry_run:
        logger.info("Dry run - no games deleted")
        return len(corrupt_ids)

    # Delete corrupt games
    logger.info("Deleting corrupt games...")
    conn = sqlite3.connect(db_path, timeout=60.0)
    deleted = 0
    batch_size = 100
    try:
        existing_tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        for i in range(0, len(corrupt_ids), batch_size):
            batch = corrupt_ids[i:i + batch_size]
            placeholders = ",".join("?" * len(batch))

            # Delete from all related tables
            tables = [
                "game_moves",
                "game_players",
                "game_initial_state",
                "game_state_snapshots",
                "game_choices",
                "game_history_entries",
                "games",
            ]

            with conn:
                for table in tables:
                    if table in existing_tables:
                        conn.execute(f"DELETE FROM {table} WHERE game_id IN ({placeholders})", batch)

            deleted += len(batch)

            if deleted % 1000 == 0:
                logger.info(f"  Deleted {deleted}/{len(corrupt_ids)} games")

        conn.execute("VACUUM")
        conn.commit()
    finally:
        conn.close()

    logger.info(f"Deleted {deleted} corrupt games")
    return deleted


def export_valid_games(
    db_path: str,
    output_path: str,
    board_type: str | None = None,
    num_players: int | None = None,
) -> int:
    """Export only valid games to a new database.

    Args:
        db_path: Source database path
        output_path: Destination database path
        board_type: Optional filter by board type
        num_players: Optional filter by player count

    Returns:
        Number of games exported
    """
    _require_existing_db(db_path)
    from app.db import GameReplayDB
    from app.models import BoardType

    out_path = Path(output_path)
    if out_path.exists() and out_path.samefile(db_path):
        raise ValueError("The output must be another file than the source database")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Include all board types including hex8
    board_types = [BoardType.SQUARE8, BoardType.SQUARE19, BoardType.HEXAGONAL, BoardType.HEX8]
    if board_type:
        board_type_map = {
            "square8": BoardType.SQUARE8,
            "square19": BoardType.SQUARE19,
            "hexagonal": BoardType.HEXAGONAL,
            "hex8": BoardType.HEX8,
        }
        board_types = [board_type_map[board_type]]

    player_counts = [2, 3, 4]
    if num_players:
        player_counts = [num_players]

    exported = 0
    skipped = 0

    with GameReplayDB(db_path) as source_db:
        # Build into a sibling temp DB and atomically replace output_path on success
        # so existing output_path is never destroyed on failure.
        fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp.db", dir=str(out_path.parent))
        os.close(fd)
        tmp_path = Path(tmp_name)
        tmp_path.unlink(missing_ok=True)
        dest_db = GameReplayDB(str(tmp_path))

        try:
            for bt in board_types:
                for np in player_counts:
                    type_exported = 0
                    type_skipped = 0

                    for meta, initial_state, moves in source_db.iterate_games(
                        board_type=bt,
                        num_players=np,
                        require_moves=True,
                        limit=sys.maxsize,  # without this, iterate_games() stops after 10,000 games
                    ):
                        if not moves:
                            continue

                        # Check for any corrupted moves using unified checker
                        game_is_corrupt = False
                        for m in moves:
                            if is_move_corrupted(m):
                                game_is_corrupt = True
                                break

                        if game_is_corrupt:
                            type_skipped += 1
                            skipped += 1
                            continue

                        # Export valid game via GameReplayDB.store_game()
                        game_id = meta.get("game_id")
                        if not game_id:
                            type_skipped += 1
                            skipped += 1
                            continue
                        try:
                            raw_meta = meta.get("metadata_json")
                            metadata: dict = {}
                            if raw_meta:
                                try:
                                    parsed = json.loads(raw_meta)
                                    if isinstance(parsed, dict):
                                        metadata = parsed
                                except (json.JSONDecodeError, TypeError):
                                    metadata = {}
                            metadata.setdefault("source", meta.get("source") or "export_valid")
                            metadata["board_type"] = bt.value
                            metadata["num_players"] = np
                            metadata["total_moves"] = len(moves)

                            final_state = _reconstruct_final_state(
                                source_db, game_id, meta, initial_state, moves
                            )
                            dest_db.store_game(
                                game_id=game_id,
                                initial_state=initial_state,
                                final_state=final_state,
                                moves=moves,
                                metadata=metadata,
                                store_history_entries=False,
                                compress_states=True,
                            )
                            exported += 1
                            type_exported += 1
                        except Exception as e:
                            logger.warning(f"Failed to export {game_id}: {e}")
                            type_skipped += 1
                            skipped += 1

                    if type_exported > 0 or type_skipped > 0:
                        logger.info(f"  {bt.value} {np}p: exported {type_exported}, skipped {type_skipped}")

            dest_db.close()
            _close_wal(tmp_path)
            # The SQLite on macOS leaves this file behind; the database no longer needs it.
            Path(f"{tmp_path}-shm").unlink(missing_ok=True)
            if exported:
                if out_path.exists():
                    _close_wal(out_path)
                os.replace(tmp_path, out_path)
            else:
                logger.error(f"No games exported, {out_path} is left as it was")
                tmp_path.unlink()
        except Exception:
            with contextlib.suppress(Exception):
                if hasattr(dest_db, "close"):
                    dest_db.close()
            for suffix in ("", "-wal", "-shm"):
                with contextlib.suppress(OSError):
                    Path(f"{tmp_path}{suffix}").unlink(missing_ok=True)
            raise

        skipped += len(source_db.unreadable_games)
    logger.info(f"Total: exported {exported}, skipped {skipped}")
    return exported


def main():
    parser = argparse.ArgumentParser(
        description="Cleanup corrupt game data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Command")

    # Analyze command
    analyze_parser = subparsers.add_parser("analyze", help="Analyze corruption")
    analyze_parser.add_argument("--db", required=True, help="Database path")
    analyze_parser.add_argument("--sample", type=int, default=1000, help="Games per type to sample")

    # Delete command
    delete_parser = subparsers.add_parser("delete", help="Delete corrupt games")
    delete_parser.add_argument("--db", required=True, help="Database path")
    delete_parser.add_argument("--confirm", action="store_true", help="Actually delete (not dry run)")

    # Export-valid command
    export_parser = subparsers.add_parser("export-valid", help="Export only valid games")
    export_parser.add_argument("--db", required=True, help="Source database path")
    export_parser.add_argument("--output", required=True, help="Destination database path")
    export_parser.add_argument("--board-type", choices=["square8", "square19", "hexagonal", "hex8"])
    export_parser.add_argument("--num-players", type=int, choices=[2, 3, 4])

    args = parser.parse_args()

    if args.command == "analyze":
        logger.info(f"Analyzing corruption in {args.db}...")
        stats = analyze_move_corruption(args.db, sample_size=args.sample)
        print("\n=== Corruption Analysis ===")
        print(f"Total games scanned: {stats['total_games']}")
        print(f"Games with moves: {stats['games_with_moves']}")
        print(f"Corrupt games: {stats['corrupt_games']}")
        print(f"Valid games: {stats['valid_games']}")
        print(f"Games whose moves can't be read: {stats['unreadable_games']}")
        if stats["corrupt_by_type"]:
            print("\nCorrupt by type:")
            for k, v in sorted(stats["corrupt_by_type"].items()):
                print(f"  {k}: {v}")
        if stats["sample_corrupt_ids"]:
            print(f"\nSample corrupt IDs: {stats['sample_corrupt_ids'][:5]}")
        if stats["sample_valid_ids"]:
            print(f"Sample valid IDs: {stats['sample_valid_ids'][:5]}")

    elif args.command == "delete":
        logger.info(f"{'Dry run: ' if not args.confirm else ''}Deleting corrupt games from {args.db}...")
        count = delete_corrupt_games(args.db, dry_run=not args.confirm)
        print(f"\n{'Would delete' if not args.confirm else 'Deleted'} {count} corrupt games")

    elif args.command == "export-valid":
        logger.info(f"Exporting valid games from {args.db} to {args.output}...")
        count = export_valid_games(
            args.db,
            args.output,
            board_type=args.board_type,
            num_players=args.num_players,
        )
        if not count:
            print(f"\nNo games exported, {args.output} was not written")
            return 1
        print(f"\nExported {count} valid games to {args.output}")

    else:
        parser.print_help()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
