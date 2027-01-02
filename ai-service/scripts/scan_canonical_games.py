#!/usr/bin/env python3
"""
Canonical Game Scanner & Migrator

Scans scattered selfplay databases, validates each game for canonical compliance,
and migrates qualifying games to per-config canonical databases.

Usage:
    # Full scan with TS parity (thorough, requires Node.js)
    PYTHONPATH=. python scripts/scan_canonical_games.py \
        --source-dirs /Volumes/RingRift-Data/selfplay_repository \
                      /Volumes/RingRift-Data/cluster_games \
        --target-dir /Volumes/RingRift-Data/canonical_games \
        --state-file /Volumes/RingRift-Data/scan_state.json

    # Fast mode (Python-only, skip TS parity)
    PYTHONPATH=. python scripts/scan_canonical_games.py \
        --source-dirs /Volumes/RingRift-Data/selfplay_repository \
        --target-dir /Volumes/RingRift-Data/canonical_games \
        --skip-ts-parity

    # Dry run (preview without migrating, and without the replay check)
    PYTHONPATH=. python scripts/scan_canonical_games.py \
        --source-dirs /Volumes/RingRift-Data/cluster_games \
        --target-dir /Volumes/RingRift-Data/canonical_games \
        --dry-run

A game is migrated only if it also passes the replay check, with or without TS parity. 1,000
games take from 1 minute (square8, 2 players) to about half an hour (hexagonal). A database
that was scanned to its end isn't looked at again with the same state file. After an error it
is, but then only the games without a result are.

December 28, 2025: Initial implementation for recovering canonical games.
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
import time
from contextlib import closing
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.coordination.canonical_replay_check import CHECK_FAILED, NO_LIMIT, CheckedGames, ReplayRound
from app.coordination.canonical_schema import LostMovesError, ensure_canonical_schema
from app.coordination.pulled_databases import _copy_new_games
from app.utils.file_utils import atomic_write
from app.utils.sqlite_utils import connect_safe, open_readonly_sqlite

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class ScanConfig:
    """Configuration for canonical game scanner."""
    source_dirs: list[Path]
    target_dir: Path
    state_file: Path
    batch_size: int = 100
    skip_ts_parity: bool = False
    dry_run: bool = False
    checkpoint_interval: int = 500


@dataclass
class GameInfo:
    """Basic game metadata for inventory."""
    game_id: str
    board_type: str
    num_players: int
    total_moves: int
    source: str | None
    parity_status: str | None
    source_db: Path


@dataclass
class ValidationResult:
    """Result of validating a single game."""
    game_id: str
    status: str  # "canonical", "invalid", "non_canonical_history", "parity_failed", "error"
    reason: str | None = None


@dataclass
class ScanState:
    """Persistent state for resumable scanning."""
    scanned_dbs: list[str] = field(default_factory=list)
    validated_games: dict[str, str] = field(default_factory=dict)  # game_id -> status
    migrated_count: int = 0
    error_count: int = 0
    last_checkpoint: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ScanState:
        if not isinstance(data, dict):
            raise ValueError(f"Expected scan state JSON object, got {type(data).__name__}")
        scanned_dbs = data.get("scanned_dbs", [])
        if not isinstance(scanned_dbs, list) or not all(isinstance(item, str) for item in scanned_dbs):
            raise ValueError("scanned_dbs must be a list of strings")
        validated_games = data.get("validated_games", {})
        if not isinstance(validated_games, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in validated_games.items()
        ):
            raise ValueError("validated_games must be a mapping of string game_id to status")
        migrated_count = data.get("migrated_count", 0)
        if type(migrated_count) is not int or migrated_count < 0:
            raise ValueError(f"migrated_count must be a non-negative integer, got {migrated_count!r}")
        error_count = data.get("error_count", 0)
        if type(error_count) is not int or error_count < 0:
            raise ValueError(f"error_count must be a non-negative integer, got {error_count!r}")
        last_checkpoint = data.get("last_checkpoint", "")
        if not isinstance(last_checkpoint, str):
            raise ValueError(f"last_checkpoint must be a string, got {type(last_checkpoint).__name__}")
        return cls(
            scanned_dbs=list(scanned_dbs),
            validated_games=dict(validated_games),
            migrated_count=migrated_count,
            error_count=error_count,
            last_checkpoint=last_checkpoint,
        )


@dataclass
class ScanSummary:
    """Summary statistics from scan."""
    total_source_dbs: int = 0
    total_games_inventoried: int = 0
    games_with_moves: int = 0
    games_already_canonical: int = 0
    candidates_fast_validated: int = 0
    candidates_invalid_structure: int = 0
    candidates_non_canonical_history: int = 0
    candidates_passed_ts_parity: int = 0
    candidates_failed_ts_parity: int = 0
    candidates_ts_error: int = 0
    games_failed_replay: int = 0
    games_migrated: int = 0
    games_already_in_target: int = 0
    errors: int = 0
    configs_updated: dict[str, int] = field(default_factory=dict)


# =============================================================================
# State Management
# =============================================================================

def save_state(state: ScanState, path: Path) -> None:
    """Save scan state to JSON file."""
    state.last_checkpoint = datetime.now().isoformat()
    with atomic_write(path, mode="w", encoding="utf-8") as f:
        json.dump(state.to_dict(), f, indent=2)
    logger.debug(f"State saved to {path}")


def load_state(path: Path) -> ScanState | None:
    """Load scan state from JSON file if it exists."""
    if not path.exists() or not path.is_file():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        state = ScanState.from_dict(data)
        logger.info(f"Resumed state from {path} (last checkpoint: {state.last_checkpoint})")
        return state
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as e:
        logger.warning(f"Failed to load state from {path}: {e}")
        return None


# =============================================================================
# Database Discovery
# =============================================================================

def discover_source_databases(source_dirs: list[Path]) -> list[Path]:
    """Find all .db files containing games tables."""
    databases = []

    for source_dir in source_dirs:
        if not source_dir.exists():
            logger.warning(f"Source directory does not exist: {source_dir}")
            continue

        # Find all .db files recursively
        for db_path in source_dir.rglob("*.db"):
            if db_path.is_dir():
                continue

            # Skip canonical DBs (they're targets, not sources)
            if db_path.name.startswith("canonical_"):
                continue

            # Skip known non-game databases
            skip_names = {"elo_registry.db", "model_registry.db", "coordination.db", "event_log.db"}
            if db_path.name in skip_names:
                continue

            # Validate it has games and game_moves tables
            if has_games_tables(db_path):
                databases.append(db_path)
            else:
                logger.debug(f"Skipping {db_path} - no games/game_moves tables")

    return sorted(databases)


def has_games_tables(db_path: Path) -> bool:
    """Check if database has both games and game_moves tables."""
    try:
        with closing(open_readonly_sqlite(db_path, recover_hot_journal=True)) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name IN ('games', 'game_moves')")
            tables = {row[0] for row in cursor.fetchall()}
        return "games" in tables and "game_moves" in tables
    except Exception:
        return False


# =============================================================================
# Game Inventory
# =============================================================================

def inventory_games(db_path: Path, state: ScanState) -> Iterator[GameInfo]:
    """Get all games with basic metadata from a database. Raises an error if it can't be read."""
    with closing(open_readonly_sqlite(db_path, recover_hot_journal=True)) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        # Check available columns
        cursor.execute("PRAGMA table_info(games)")
        columns = {row["name"] for row in cursor.fetchall()}

        # Build query based on available columns
        has_parity = "parity_status" in columns
        has_source = "source" in columns
        has_total_moves = "total_moves" in columns

        select_parts = ["game_id", "board_type", "num_players"]
        if has_total_moves:
            select_parts.append("total_moves")
        if has_source:
            select_parts.append("source")
        if has_parity:
            select_parts.append("parity_status")

        query = f"SELECT {', '.join(select_parts)} FROM games"

        cursor.execute(query)

        for row in cursor:
            game_id = row["game_id"]

            # Skip if already validated in this session
            if game_id in state.validated_games:
                continue

            # Get move count if not in games table
            if has_total_moves:
                total_moves = row["total_moves"] or 0
            else:
                # Not with cursor, as that would end the loop
                query = "SELECT COUNT(*) FROM game_moves WHERE game_id = ?"
                total_moves = conn.execute(query, (game_id,)).fetchone()[0]

            yield GameInfo(
                game_id=game_id,
                board_type=row["board_type"],
                num_players=row["num_players"],
                total_moves=total_moves,
                source=row["source"] if has_source else None,
                parity_status=row["parity_status"] if has_parity else None,
                source_db=db_path,
            )


# =============================================================================
# Fast Pre-Validation (Python-only)
# =============================================================================

def fast_validate_game(db_path: Path, game_id: str) -> ValidationResult:
    """
    Python-only validation (no TS required).

    Checks:
    1. Game structure is valid (can be replayed)
    2. Canonical history (phase-move alignment)
    """
    try:
        # Import validation functions
        from scripts.check_ts_python_replay_parity import (
            classify_game_structure,
            validate_canonical_history_for_game,
        )
        from app.db.game_replay import GameReplayDB

        with closing(GameReplayDB(str(db_path), enforce_canonical_history=False)) as db:
            # Check structure
            structure, reason = classify_game_structure(db, game_id)
            if structure not in ("good", "mid_snapshot"):
                return ValidationResult(
                    game_id=game_id,
                    status="invalid",
                    reason=f"Invalid structure: {structure} - {reason}",
                )

            # Check canonical history (phase-move alignment)
            canonical_report = validate_canonical_history_for_game(db, game_id)
            if not canonical_report.is_canonical:
                return ValidationResult(
                    game_id=game_id,
                    status="non_canonical_history",
                    reason=f"Non-canonical at move {canonical_report.first_violation_move}: {canonical_report.first_violation_reason}",
                )

            return ValidationResult(
                game_id=game_id,
                status="candidate",  # Passed fast validation, needs TS parity
                reason=None,
            )

    except Exception as e:
        return ValidationResult(
            game_id=game_id,
            status="error",
            reason=str(e),
        )


# =============================================================================
# Full TS Parity Validation
# =============================================================================

def full_validate_game(db_path: Path, game_id: str, timeout: int = 30) -> ValidationResult:
    """
    Full TS/Python parity check (requires npx).
    """
    try:
        from scripts.check_ts_python_replay_parity import check_game_parity

        result = check_game_parity(db_path, game_id)

        # Check if passed
        if result.diverged_at is None and result.structure in ("good", "mid_snapshot"):
            return ValidationResult(
                game_id=game_id,
                status="canonical",
                reason=None,
            )

        # Check structure issues
        if result.structure not in ("good", "mid_snapshot"):
            return ValidationResult(
                game_id=game_id,
                status="invalid",
                reason=f"Structure: {result.structure} - {result.structure_reason}",
            )

        # Divergence detected
        return ValidationResult(
            game_id=game_id,
            status="parity_failed",
            reason=f"Diverged at move {result.diverged_at}: {', '.join(result.mismatch_kinds)}",
        )

    except Exception as e:
        return ValidationResult(
            game_id=game_id,
            status="error",
            reason=str(e),
        )


# =============================================================================
# Game Migration
# =============================================================================

def get_target_db_path(target_dir: Path, board_type: str, num_players: int) -> Path:
    """Get path to canonical database for this config."""
    return target_dir / f"canonical_{board_type}_{num_players}p.db"


def get_existing_game_ids(db_path: Path) -> set[str]:
    """Get all game_ids already in target database."""
    if not db_path.exists():
        return set()

    try:
        with closing(open_readonly_sqlite(db_path, recover_hot_journal=True)) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT game_id FROM games")
            ids = {row[0] for row in cursor.fetchall()}
        return ids
    except Exception as e:
        logger.warning(f"Error reading existing IDs from {db_path}: {e}")
        return set()


def open_target(db_path: Path) -> ReplayRound:
    """Make or update a canonical database, and return its replay check. Raises an error if it is damaged."""
    from app.db.game_replay import GameReplayDB

    if db_path.exists():
        ensure_canonical_schema(db_path)  # Refuses a damaged one before anything is changed
    GameReplayDB(str(db_path)).close()  # Adds parity_status, which the training sources are chosen by
    ensure_canonical_schema(db_path)
    return ReplayRound(db_path, NO_LIMIT)


def migrate_games(source_db: Path, game_ids: list[str], replay: ReplayRound) -> CheckedGames:
    """Copy the games that pass the replay check into the canonical database of that check.

    Raises an error if the source or the target can't be used.
    """
    checked = replay.check(source_db, game_ids)
    _copy_new_games(source_db, replay.canonical_db, checked.passed)
    with connect_safe(replay.canonical_db, row_factory=None) as conn:
        marked = "SELECT 1 FROM games WHERE game_id = ? AND replay_filter_version IS NOT NULL"
        copied = {game_id for game_id in checked.passed if conn.execute(marked, (game_id,)).fetchone()}
        conn.executemany("UPDATE games SET parity_status = 'passed' WHERE game_id = ?", [(i,) for i in copied])
        conn.commit()
    for game_id in checked.passed.keys() - copied:
        logger.error(f"Error migrating game {game_id} from {source_db}: it couldn't be copied completely")
    checked.passed = {game_id: mark for game_id, mark in checked.passed.items() if game_id in copied}
    return checked


# =============================================================================
# Main Scanner
# =============================================================================

def run_scanner(config: ScanConfig) -> ScanSummary:
    """Run the canonical game scanner."""
    if type(config.batch_size) is not int or config.batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {config.batch_size!r}")
    if type(config.checkpoint_interval) is not int or config.checkpoint_interval < 1:
        raise ValueError(
            f"checkpoint_interval must be a positive integer, got {config.checkpoint_interval!r}"
        )
    summary = ScanSummary()

    # Load or create state
    state = load_state(config.state_file) or ScanState()

    # Discover source databases
    logger.info("Discovering source databases...")
    source_dbs = discover_source_databases(config.source_dirs)
    summary.total_source_dbs = len(source_dbs)
    logger.info(f"Found {len(source_dbs)} source databases")

    # Filter out already scanned DBs
    remaining_dbs = [db for db in source_dbs if str(db) not in state.scanned_dbs]
    logger.info(f"Remaining to scan: {len(remaining_dbs)} databases")

    # Cache of existing game IDs per target DB
    target_cache: dict[Path, set[str]] = {}

    def get_target_ids(target_path: Path) -> set[str]:
        if target_path not in target_cache:
            target_cache[target_path] = get_existing_game_ids(target_path)
        return target_cache[target_path]

    # One replay check per target DB
    replays: dict[Path, ReplayRound] = {}

    # Process each source database
    games_processed = 0
    saved_at = 0

    for db_idx, db_path in enumerate(remaining_dbs):
        logger.info(f"[{db_idx + 1}/{len(remaining_dbs)}] Processing {db_path.name}...")

        # Collect games from this DB
        games_in_db = []
        failed_to_migrate = False
        try:
            for game_info in inventory_games(db_path, state):
                summary.total_games_inventoried += 1

                # Skip games without moves
                if game_info.total_moves < 1:
                    continue
                summary.games_with_moves += 1

                # Skip already quarantined games
                if game_info.parity_status == "non_canonical_history":
                    continue

                # Skip already passed games (they're canonical)
                if game_info.parity_status == "passed":
                    summary.games_already_canonical += 1
                    continue

                games_in_db.append(game_info)
        except sqlite3.Error as e:
            logger.error(f"Error inventorying {db_path}: {e}")
            summary.errors += 1
            failed_to_migrate = True

        logger.info(f"  Found {len(games_in_db)} candidate games")

        # Process games in batches
        for batch_start in range(0, len(games_in_db), config.batch_size):
            batch = games_in_db[batch_start:batch_start + config.batch_size]

            to_migrate: dict[Path, list[GameInfo]] = {}
            for game_info in batch:
                games_processed += 1

                # Fast pre-validation
                result = fast_validate_game(game_info.source_db, game_info.game_id)

                if result.status == "invalid":
                    summary.candidates_invalid_structure += 1
                    state.validated_games[game_info.game_id] = result.status
                    continue

                if result.status == "non_canonical_history":
                    summary.candidates_non_canonical_history += 1
                    state.validated_games[game_info.game_id] = result.status
                    continue

                if result.status == "error":
                    logger.error(f"Error validating game {game_info.game_id} from {db_path}: {result.reason}")
                    summary.errors += 1
                    failed_to_migrate = True
                    continue

                summary.candidates_fast_validated += 1

                # Full TS parity (unless skipped)
                if not config.skip_ts_parity:
                    result = full_validate_game(game_info.source_db, game_info.game_id)

                    if result.status == "error":
                        logger.error(f"Error in the TS check of {game_info.game_id} from {db_path}: {result.reason}")
                        summary.candidates_ts_error += 1
                        failed_to_migrate = True
                        continue

                    if result.status == "parity_failed":
                        summary.candidates_failed_ts_parity += 1
                        state.validated_games[game_info.game_id] = result.status
                        continue

                    summary.candidates_passed_ts_parity += 1
                else:
                    # In skip mode, treat fast-validated as canonical
                    result = ValidationResult(
                        game_id=game_info.game_id,
                        status="canonical",
                        reason=None,
                    )

                # Migrate canonical game
                if result.status == "canonical":
                    target_path = get_target_db_path(
                        config.target_dir,
                        game_info.board_type,
                        game_info.num_players,
                    )

                    # Check if already in target
                    target_ids = get_target_ids(target_path)
                    if game_info.game_id in target_ids:
                        summary.games_already_in_target += 1
                        state.validated_games[game_info.game_id] = "already_migrated"
                        continue

                    to_migrate.setdefault(target_path, []).append(game_info)

            for target_path, games in to_migrate.items():
                ids = [game.game_id for game in games]
                if not config.dry_run:
                    try:
                        if target_path not in replays:
                            replays[target_path] = open_target(target_path)
                        checked = migrate_games(db_path, ids, replays[target_path])
                    except (sqlite3.Error, LostMovesError, OSError) as e:
                        logger.error(f"Error migrating {len(ids)} games from {db_path} to {target_path}: {e}")
                        summary.errors += len(ids)
                        failed_to_migrate = True
                        continue
                    # Not noted in the state, as another database may have a better record
                    summary.games_failed_replay += len(checked.failed)
                    not_copied = len(ids) - len(checked.failed) - len(checked.passed)
                    summary.errors += not_copied
                    if not_copied or CHECK_FAILED in checked.failed.values():
                        failed_to_migrate = True
                    ids = list(checked.passed)

                summary.games_migrated += len(ids)
                state.migrated_count += len(ids)
                if ids:
                    config_key = f"{games[0].board_type}_{games[0].num_players}p"
                    summary.configs_updated[config_key] = summary.configs_updated.get(config_key, 0) + len(ids)
                get_target_ids(target_path).update(ids)
                state.validated_games.update(dict.fromkeys(ids, "canonical"))

            # Checkpoint periodically
            if not config.dry_run and games_processed - saved_at >= config.checkpoint_interval:
                saved_at = games_processed
                save_state(state, config.state_file)
                logger.info(f"  Checkpoint: {games_processed} games processed, {summary.games_migrated} migrated")

        if failed_to_migrate:
            continue  # So that the next run looks at it again

        # Mark DB as scanned
        state.scanned_dbs.append(str(db_path))
        if not config.dry_run:
            save_state(state, config.state_file)

    # Final state save. Not after a dry run, or the real one would find nothing left to do
    state.error_count = summary.errors
    if not config.dry_run:
        save_state(state, config.state_file)

    return summary


def print_summary(summary: ScanSummary, config: ScanConfig) -> None:
    """Print scan summary."""
    print("\n" + "=" * 60)
    print("CANONICAL GAME SCANNER SUMMARY")
    print("=" * 60)

    print(f"\nSource databases: {summary.total_source_dbs}")
    print(f"Total games inventoried: {summary.total_games_inventoried}")
    print(f"Games with moves: {summary.games_with_moves}")
    print(f"Already canonical: {summary.games_already_canonical}")

    print(f"\nFast validation:")
    print(f"  - Passed (candidates): {summary.candidates_fast_validated}")
    print(f"  - Invalid structure: {summary.candidates_invalid_structure}")
    print(f"  - Non-canonical history: {summary.candidates_non_canonical_history}")

    if not config.skip_ts_parity:
        print(f"\nTS parity validation:")
        print(f"  - Passed: {summary.candidates_passed_ts_parity}")
        print(f"  - Failed: {summary.candidates_failed_ts_parity}")
        print(f"  - Errors: {summary.candidates_ts_error}")

    print(f"\nMigration:")
    print(f"  - Failed the replay check: {summary.games_failed_replay}")
    print(f"  - Games migrated: {summary.games_migrated}")
    print(f"  - Already in target: {summary.games_already_in_target}")
    print(f"  - Errors: {summary.errors}")

    if summary.configs_updated:
        print(f"\nPer-config additions:")
        for config_key, count in sorted(summary.configs_updated.items()):
            print(f"  - {config_key}: +{count} games")

    if config.dry_run:
        print(f"\n[DRY RUN - no games were actually migrated, and none was replayed]")

    print("=" * 60)


# =============================================================================
# CLI
# =============================================================================

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan scattered selfplay games and migrate canonical ones"
    )
    parser.add_argument(
        "--source-dirs",
        type=Path,
        nargs="+",
        required=True,
        help="Directories containing source databases to scan",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        required=True,
        help="Directory for canonical databases",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=Path("scan_state.json"),
        help="File to store scan state for resumability",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Number of games to process per batch",
    )
    parser.add_argument(
        "--skip-ts-parity",
        action="store_true",
        help="Skip TS parity validation (faster, less thorough)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview without actually migrating games",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=500,
        help="Save state every N games processed",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args(argv)

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.checkpoint_interval < 1:
        parser.error("--checkpoint-interval must be at least 1")
    if args.target_dir.exists() and not args.target_dir.is_dir():
        parser.error(f"--target-dir must be a directory, not a file: {args.target_dir}")
    if args.state_file.exists() and args.state_file.is_dir():
        parser.error(f"--state-file must be a file path, not a directory: {args.state_file}")

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Validate directories
    for source_dir in args.source_dirs:
        if not source_dir.exists():
            logger.warning(f"Source directory does not exist: {source_dir}")

    args.target_dir.mkdir(parents=True, exist_ok=True)

    config = ScanConfig(
        source_dirs=args.source_dirs,
        target_dir=args.target_dir,
        state_file=args.state_file,
        batch_size=args.batch_size,
        skip_ts_parity=args.skip_ts_parity,
        dry_run=args.dry_run,
        checkpoint_interval=args.checkpoint_interval,
    )

    logger.info("Starting canonical game scanner...")
    if config.dry_run:
        logger.info("[DRY RUN MODE - no changes will be made]")
    if config.skip_ts_parity:
        logger.info("[FAST MODE - skipping TS parity validation]")

    start_time = time.time()
    summary = run_scanner(config)
    elapsed = time.time() - start_time

    print_summary(summary, config)

    logger.info(f"Completed in {elapsed:.1f}s")
    if not config.dry_run:
        logger.info(f"State saved to {config.state_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
