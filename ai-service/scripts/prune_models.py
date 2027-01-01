#!/usr/bin/env python3
"""Automatic model pruning based on Elo ratings.

Removes low-performing models to save disk space and speed up tournaments.
Preserves:
- Models above Elo threshold
- Models with insufficient games (need more evaluation)
- Canonical/best models for each config
- Models younger than age threshold (give them time to be evaluated)

Usage:
    # Dry run - show what would be pruned
    python scripts/prune_models.py --dry-run

    # Prune models with Elo < 1400 and > 30 games
    python scripts/prune_models.py --min-elo 1400 --min-games 30

    # Prune and archive (move to archive dir instead of delete)
    python scripts/prune_models.py --archive

    # Show statistics only
    python scripts/prune_models.py --stats
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

# Add project root to path
SCRIPT_DIR = Path(__file__).parent
AI_SERVICE_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(AI_SERVICE_ROOT))

MODELS_DIR = AI_SERVICE_ROOT / "models"
ARCHIVE_DIR = AI_SERVICE_ROOT / "models" / "archive"
ELO_DB_PATH = AI_SERVICE_ROOT / "data" / "unified_elo.db"  # Canonical Elo database

from app.config.thresholds import ARCHIVE_ELO_THRESHOLD
from app.utils.sqlite_utils import open_readonly_sqlite

# Default thresholds
DEFAULT_MIN_ELO = ARCHIVE_ELO_THRESHOLD  # Prune models below this Elo
DEFAULT_MIN_GAMES = 30  # Only prune if model has played this many games
DEFAULT_MIN_AGE_DAYS = 7  # Don't prune models younger than this


@dataclass
class ModelStats:
    """Statistics for a model."""
    path: str
    filename: str
    elo: float
    games: int
    wins: int
    losses: int
    draws: int
    board_type: str
    num_players: int
    created_at: datetime | None
    is_canonical: bool
    size_mb: float


def _resolve_model_file(participant_id: str) -> tuple[str, Path] | None:
    """Resolve an Elo participant_id to an existing model filename and path."""
    if not participant_id:
        return None
    if participant_id.startswith("nn:"):
        filename = Path(participant_id[3:]).name
    else:
        filename = participant_id
    if not filename:
        return None

    full_path = MODELS_DIR / filename
    if not full_path.is_file():
        full_path = MODELS_DIR / f"{filename}.pth"
        if not full_path.is_file():
            return None
        filename = f"{filename}.pth"

    return filename, full_path


def get_model_elo_stats(db_path: Path) -> dict[str, ModelStats]:
    """Get Elo statistics for all models from the unified database."""
    if not db_path.exists():
        print(f"Warning: Elo database not found at {db_path}")
        return {}

    stats = {}

    try:
        with closing(open_readonly_sqlite(db_path, recover_hot_journal=True)) as conn:
            cursor = conn.cursor()
            # Get all NN model ratings from elo_ratings table
            # Schema: participant_id, board_type, num_players, rating, games_played, wins, losses, draws, last_update
            cursor.execute("""
                SELECT
                    participant_id,
                    board_type,
                    num_players,
                    rating,
                    games_played,
                    wins,
                    losses,
                    draws,
                    last_update
                FROM elo_ratings
                WHERE participant_id LIKE 'nn:%' OR participant_id LIKE '%.pth%'
                   OR participant_id LIKE 'ringrift_%' OR participant_id LIKE 'sq%'
                   OR participant_id LIKE 'hex%' OR participant_id LIKE 'v%'
            """)
            rows = cursor.fetchall()

        for row in rows:
            participant_id, board_type, num_players, elo, games, wins, losses, draws, _last_played = row

            resolved = _resolve_model_file(participant_id)
            if resolved is None:
                continue
            filename, full_path = resolved

            # Get file stats
            try:
                file_stat = full_path.stat()
                size_mb = file_stat.st_size / (1024 * 1024)
                created_at = datetime.fromtimestamp(file_stat.st_ctime)
            except OSError:
                size_mb = 0
                created_at = None

            stats[filename] = ModelStats(
                path=str(full_path),
                filename=filename,
                elo=elo or 1500,
                games=games or 0,
                wins=wins or 0,
                losses=losses or 0,
                draws=draws or 0,
                board_type=board_type,
                num_players=num_players,
                created_at=created_at,
                is_canonical=False,  # Will be updated below
                size_mb=size_mb,
            )

    except sqlite3.Error as e:
        print(f"Database error: {e}")

    return stats


def get_canonical_models() -> set[str]:
    """Get set of canonical model filenames that should never be pruned."""
    canonical = set()

    # Check for symlinks or known canonical names
    canonical_patterns = [
        "ringrift_best_*.pth",
        "*_canonical.pth",
        "*_production.pth",
    ]

    for pattern in canonical_patterns:
        for path in MODELS_DIR.glob(pattern):
            canonical.add(path.name)

    # Also check the unified Elo database for top-ranked models per config
    if ELO_DB_PATH.exists():
        with closing(open_readonly_sqlite(ELO_DB_PATH, recover_hot_journal=True)) as conn:
            cursor = conn.cursor()
            # Get top model for each board_type/num_players combo
            cursor.execute("""
                SELECT participant_id, board_type, num_players, rating as elo
                FROM elo_ratings
                WHERE games_played >= 10
                ORDER BY board_type, num_players, rating DESC
            """)
            rows = cursor.fetchall()

        seen_configs = set()
        for participant_id, board_type, num_players, elo in rows:
            config_key = f"{board_type}_{num_players}p"
            if config_key in seen_configs:
                continue
            resolved = _resolve_model_file(participant_id)
            if resolved is None:
                continue
            filename, _ = resolved
            seen_configs.add(config_key)
            canonical.add(filename)
            print(f"  Canonical for {config_key}: {filename} (Elo: {elo or 0:.0f})")

    return canonical


def get_models_to_prune(
    stats: dict[str, ModelStats],
    canonical: set[str],
    min_elo: float = DEFAULT_MIN_ELO,
    min_games: int = DEFAULT_MIN_GAMES,
    min_age_days: int = DEFAULT_MIN_AGE_DAYS,
) -> list[ModelStats]:
    """Determine which models should be pruned."""
    to_prune = []
    now = datetime.now()
    min_age = timedelta(days=min_age_days)

    for filename, model in stats.items():
        # Never prune canonical models
        if filename in canonical or model.is_canonical:
            continue

        # Don't prune models with insufficient games
        if model.games < min_games:
            continue

        # Don't prune young models
        if model.created_at and (now - model.created_at) < min_age:
            continue

        # Prune if below Elo threshold
        if model.elo < min_elo:
            to_prune.append(model)

    # Sort by Elo ascending (worst first)
    to_prune.sort(key=lambda m: m.elo)

    return to_prune


def prune_models(
    models: list[ModelStats],
    archive: bool = False,
    dry_run: bool = False,
) -> tuple[int, float]:
    """Prune the specified models.

    Returns (count_pruned, space_freed_mb).
    """
    if archive and not dry_run:
        ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    count = 0
    space_mb = 0.0

    for model in models:
        path = Path(model.path)
        if not path.exists():
            continue

        if dry_run:
            action = "Would archive" if archive else "Would delete"
            print(f"  {action}: {model.filename} (Elo: {model.elo:.0f}, games: {model.games}, size: {model.size_mb:.1f}MB)")
        else:
            if archive:
                dest = ARCHIVE_DIR / model.filename
                shutil.move(str(path), str(dest))
                print(f"  Archived: {model.filename}")
            else:
                path.unlink()
                print(f"  Deleted: {model.filename}")

        count += 1
        space_mb += model.size_mb

    return count, space_mb


def print_stats(stats: dict[str, ModelStats], canonical: set[str]):
    """Print model statistics."""
    if not stats:
        print("No model statistics available.")
        return

    total_models = len(stats)
    total_size = sum(m.size_mb for m in stats.values())
    total_games = sum(m.games for m in stats.values())

    # Elo distribution
    elos = [m.elo for m in stats.values() if m.games > 0]
    if elos:
        avg_elo = sum(elos) / len(elos)
        min_elo = min(elos)
        max_elo = max(elos)
    else:
        avg_elo = min_elo = max_elo = 1500

    print("\n" + "=" * 60)
    print("MODEL INVENTORY STATISTICS")
    print("=" * 60)
    print(f"\nTotal models: {total_models}")
    print(f"Total size: {total_size:.1f} MB ({total_size/1024:.2f} GB)")
    print(f"Total games played: {total_games}")
    print(f"Canonical models: {len(canonical)}")
    print("\nElo distribution:")
    print(f"  Min: {min_elo:.0f}")
    print(f"  Avg: {avg_elo:.0f}")
    print(f"  Max: {max_elo:.0f}")

    # Distribution by Elo bands
    bands = [
        (0, 1200, "< 1200 (weak)"),
        (1200, 1400, "1200-1400 (below avg)"),
        (1400, 1500, "1400-1500 (average)"),
        (1500, 1600, "1500-1600 (above avg)"),
        (1600, 1800, "1600-1800 (strong)"),
        (1800, 9999, "> 1800 (elite)"),
    ]

    print("\nElo bands:")
    for low, high, label in bands:
        count = sum(1 for m in stats.values() if low <= m.elo < high and m.games > 0)
        size = sum(m.size_mb for m in stats.values() if low <= m.elo < high and m.games > 0)
        print(f"  {label}: {count} models ({size:.1f} MB)")

    # Models needing evaluation
    unevaluated = sum(1 for m in stats.values() if m.games < 10)
    print(f"\nModels needing evaluation (< 10 games): {unevaluated}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prune low-performing models")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be pruned without doing it")
    parser.add_argument("--archive", action="store_true", help="Move to archive instead of deleting")
    parser.add_argument("--stats", action="store_true", help="Show statistics only")
    parser.add_argument("--min-elo", type=float, default=DEFAULT_MIN_ELO, help=f"Minimum Elo to keep (default: {DEFAULT_MIN_ELO})")
    parser.add_argument("--min-games", type=int, default=DEFAULT_MIN_GAMES, help=f"Minimum games before pruning (default: {DEFAULT_MIN_GAMES})")
    parser.add_argument("--min-age-days", type=int, default=DEFAULT_MIN_AGE_DAYS, help=f"Minimum age in days (default: {DEFAULT_MIN_AGE_DAYS})")
    parser.add_argument("--force", action="store_true", help="Skip confirmation prompt")

    args = parser.parse_args()

    print("Loading model statistics from Elo database...")
    stats = get_model_elo_stats(ELO_DB_PATH)

    # Also add models not in database
    for pth in MODELS_DIR.glob("*.pth"):
        if pth.name not in stats:
            try:
                file_stat = pth.stat()
                stats[pth.name] = ModelStats(
                    path=str(pth),
                    filename=pth.name,
                    elo=1500,  # Default
                    games=0,
                    wins=0,
                    losses=0,
                    draws=0,
                    board_type="unknown",
                    num_players=0,
                    created_at=datetime.fromtimestamp(file_stat.st_ctime),
                    is_canonical=False,
                    size_mb=file_stat.st_size / (1024 * 1024),
                )
            except OSError:
                pass

    print(f"Found {len(stats)} models")

    print("\nIdentifying canonical models...")
    try:
        canonical = get_canonical_models()
    except sqlite3.Error as e:
        print(
            f"Error: failed to query canonical models from {ELO_DB_PATH}: {e}. Refusing to prune.",
            file=sys.stderr,
        )
        return 1

    if args.stats:
        print_stats(stats, canonical)
        return 0

    print_stats(stats, canonical)

    # Determine what to prune
    print("\nPruning criteria:")
    print(f"  Min Elo: {args.min_elo}")
    print(f"  Min games: {args.min_games}")
    print(f"  Min age: {args.min_age_days} days")

    to_prune = get_models_to_prune(
        stats, canonical,
        min_elo=args.min_elo,
        min_games=args.min_games,
        min_age_days=args.min_age_days,
    )

    if not to_prune:
        print("\nNo models to prune.")
        return 0

    space_to_free = sum(m.size_mb for m in to_prune)
    print(f"\nModels to prune: {len(to_prune)} ({space_to_free:.1f} MB)")

    if args.dry_run:
        print("\n[DRY RUN]")
        prune_models(to_prune, archive=args.archive, dry_run=True)
        print(f"\nWould free {space_to_free:.1f} MB")
        return 0

    # Confirmation
    if not args.force:
        action = "archive" if args.archive else "DELETE"
        confirm = input(f"\n{action} {len(to_prune)} models? [y/N] ")
        if confirm.lower() != 'y':
            print("Cancelled.")
            return 0

    print(f"\n{'Archiving' if args.archive else 'Deleting'} models...")
    count, space = prune_models(to_prune, archive=args.archive, dry_run=False)
    print(f"\nPruned {count} models, freed {space:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
