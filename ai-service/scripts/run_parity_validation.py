#!/usr/bin/env python3
"""Parity validation script for game databases.

Validates that recorded games can be replayed identically by the canonical
TypeScript engine, ensuring no divergence between Python and TS game logic.

Usage:
    python scripts/run_parity_validation.py --databases data/games/*.db --mode canonical
    python scripts/run_parity_validation.py --databases data/games/square8_2p.db --output-json results.json
"""
from __future__ import annotations


import argparse
import json
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path
from typing import Any

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.db.game_replay import GameReplayDB
from app.db.parity_validator import compare_game_with_typescript
from app.utils.file_utils import atomic_write
from app.utils.sqlite_utils import open_readonly_sqlite


def validate_database(
    db_path: Path,
    mode: str = "canonical",
    progress_every: int = 100,
    max_games: int | None = None,
) -> dict[str, Any]:
    """Validate all games in a database.

    Args:
        db_path: Path to the game database
        mode: Validation mode ('canonical' or 'strict')
        progress_every: Print progress every N games
        max_games: Maximum number of games to validate (None = all)

    Returns:
        Dict with validation results. A game that couldn't be compared, for example because
        the TypeScript replay didn't run, is no success: it is in games_not_compared with the
        reason. error says why the database as a whole couldn't be read, or is None.
        A database without games, or without a table for them, is no error.
    """
    results = {
        "database": str(db_path),
        "total_games_checked": 0,
        "games_passed": 0,
        "games_with_semantic_divergence": 0,
        "games_with_replay_errors": 0,
        "divergence_details": [],
        "games_not_compared": [],
        "error": None,
    }

    try:
        if not db_path.exists():  # connect() would create it
            raise FileNotFoundError("no such file")
        with closing(open_readonly_sqlite(db_path, recover_hot_journal=True)) as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='games'").fetchone():
                # Other databases are in the same folder, such as those of the job queue
                print(f"  No games table in {db_path.name}")
                return results
            query = "SELECT game_id FROM games ORDER BY game_id"
            if max_games:
                query += f" LIMIT {max_games}"
            game_ids = [str(row[0]) for row in conn.execute(query)]
        if not game_ids:
            print(f"  No games found in {db_path.name}")
            return results
        replay_db = GameReplayDB(str(db_path))
    except Exception as e:  # noqa: BLE001 - reported, and fails the check
        results["error"] = _describe(e)
        print(f"  Error reading database {db_path}: {results['error']}")
        return results

    # Validate each game
    start_time = time.time()

    with replay_db:
        for i, game_id in enumerate(game_ids):
            results["total_games_checked"] += 1
            try:
                divergence = compare_game_with_typescript(replay_db, db_path, game_id)
            except Exception as e:  # noqa: BLE001 - reported, and fails the check
                results["games_with_replay_errors"] += 1
                results["games_not_compared"].append({"game_id": game_id, "reason": _describe(e)})
            else:
                if divergence:
                    results["games_with_semantic_divergence"] += 1
                    results["divergence_details"].append({
                        "game_id": game_id,
                        "diverged_at": divergence.diverged_at,
                        "mismatch_kinds": divergence.mismatch_kinds,
                    })
                else:
                    results["games_passed"] += 1

            # Progress update
            if progress_every > 0 and (i + 1) % progress_every == 0:
                elapsed = time.time() - start_time
                rate = (i + 1) / elapsed if elapsed > 0 else 0
                print(f"  Progress: {i + 1}/{len(game_ids)} games "
                      f"({rate:.1f}/s, passed={results['games_passed']}, "
                      f"failed={results['games_with_semantic_divergence']}, "
                      f"not compared={results['games_with_replay_errors']})")

    return results


def _why_it_failed(aggregate: dict) -> str:
    """Name the numbers and the first reason, in few words."""
    text = (
        f"{aggregate['games_with_semantic_divergence']} of {aggregate['total_games_checked']} games differ, "
        f"{aggregate['games_with_replay_errors']} weren't compared"
    )
    for database in aggregate["per_database"]:
        name = Path(database["database"]).name
        if database["error"]:
            return f"{text}. {name}: {database['error']}"
        for game in database["games_not_compared"]:
            return f"{text}. {name}, {game['game_id']}: {game['reason']}"
    return text


def _describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"[:500]


def main():
    parser = argparse.ArgumentParser(
        description="Validate game databases for parity with canonical TS engine"
    )
    parser.add_argument(
        "--databases", "-d",
        nargs="+",
        required=True,
        help="Path(s) to game database files"
    )
    parser.add_argument(
        "--mode", "-m",
        choices=["canonical", "strict"],
        default="canonical",
        help="Validation mode (default: canonical)"
    )
    parser.add_argument(
        "--output-json", "-o",
        help="Path to write JSON results"
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Print progress every N games (0 to disable)"
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=None,
        help="Maximum games to validate per database"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress output"
    )

    args = parser.parse_args()

    # Aggregate results across all databases
    aggregate = {
        "total_games_checked": 0,
        "games_passed": 0,
        "games_with_semantic_divergence": 0,
        "games_with_replay_errors": 0,
        "databases_processed": 0,
        "per_database": [],
    }

    # Process each database
    for db_arg in args.databases:
        db_path = Path(db_arg)

        # Handle glob patterns
        if "*" in str(db_path):
            db_files = list(db_path.parent.glob(db_path.name))
        else:
            db_files = [db_path]

        for db_file in db_files:
            if db_file.suffix != ".db":
                continue

            if not args.quiet:
                print(f"Validating {db_file.name}...")

            results = validate_database(
                db_file,
                mode=args.mode,
                progress_every=0 if args.quiet else args.progress_every,
                max_games=args.max_games,
            )

            # Aggregate
            aggregate["total_games_checked"] += results["total_games_checked"]
            aggregate["games_passed"] += results["games_passed"]
            aggregate["games_with_semantic_divergence"] += results["games_with_semantic_divergence"]
            aggregate["games_with_replay_errors"] += results["games_with_replay_errors"]
            aggregate["databases_processed"] += 1
            aggregate["per_database"].append({
                "database": str(db_file),
                "games_checked": results["total_games_checked"],
                "passed": results["games_passed"],
                "divergences": results["games_with_semantic_divergence"],
                "errors": results["games_with_replay_errors"],
                "games_not_compared": results["games_not_compared"],
                "error": results["error"],
            })

            if not args.quiet:
                print(f"  Done: {results['games_passed']}/{results['total_games_checked']} passed")

    # Calculate failure rate
    if aggregate["total_games_checked"] > 0:
        aggregate["failure_rate"] = (
            (aggregate["games_with_semantic_divergence"] + aggregate["games_with_replay_errors"]) /
            aggregate["total_games_checked"]
        )
    else:
        aggregate["failure_rate"] = 0.0

    # Pass with < 5% divergences, but only if there were games and every one was compared
    aggregate["passed"] = (
        aggregate["failure_rate"] < 0.05
        and aggregate["total_games_checked"] > 0
        and aggregate["games_with_replay_errors"] == 0
        and not any(database["error"] for database in aggregate["per_database"])
    )

    # Write output JSON
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_write(output_path, mode="w", encoding="utf-8") as f:
            json.dump(aggregate, f, indent=2)
        if not args.quiet:
            print(f"\nResults written to {args.output_json}")

    # Summary
    if not args.quiet:
        print(f"\n{'='*60}")
        print("PARITY VALIDATION SUMMARY")
        print(f"{'='*60}")
        print(f"Databases processed: {aggregate['databases_processed']}")
        print(f"Total games checked: {aggregate['total_games_checked']}")
        print(f"Games passed:        {aggregate['games_passed']}")
        print(f"Semantic divergence: {aggregate['games_with_semantic_divergence']}")
        print(f"Not compared:        {aggregate['games_with_replay_errors']}")
        for database in aggregate["per_database"]:
            if database["error"]:
                print(f"  {database['database']}: {database['error']}")
            for game in database["games_not_compared"]:
                print(f"  {database['database']}: {game['game_id']}: {game['reason']}")
        print(f"Failure rate:        {aggregate['failure_rate']:.2%}")
        print(f"{'='*60}")
        print(f"Result: {'PASSED' if aggregate['passed'] else 'FAILED'}")
        print(f"{'='*60}")

    # Whoever starts this program may show only its errors
    if not aggregate["passed"]:
        print(f"Parity validation failed: {_why_it_failed(aggregate)}", file=sys.stderr)

    # Exit with appropriate code
    sys.exit(0 if aggregate["passed"] else 1)


if __name__ == "__main__":
    main()
