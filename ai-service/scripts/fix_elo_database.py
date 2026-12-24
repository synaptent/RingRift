#!/usr/bin/env python3
"""Fix ELO database integrity issues.

This script addresses:
1. Duplicate matches (same game recorded multiple times)
2. Win/loss imbalance (ratings not recalculated after merge)
3. Missing game_ids

Usage:
    python scripts/fix_elo_database.py --analyze          # Show issues without fixing
    python scripts/fix_elo_database.py --deduplicate      # Remove duplicate matches
    python scripts/fix_elo_database.py --recalculate --dry-run  # List the ratings that would change
    python scripts/fix_elo_database.py --recalculate      # Recalculate all ratings
    python scripts/fix_elo_database.py --fix-all          # Do everything

--recalculate and --fix-all refuse, and change nothing, if a match does not say which model
played and one of its names has stood for several models (see app/training/elo_rebuild.py).
They also stop if results would be lost that are not in the match history, such as imported
ratings. --drop-unexplained accepts that.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import sqlite3
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

AI_SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI_SERVICE_ROOT))

from app.training.elo_rebuild import RebuildReport, copy_database, rebuild_ratings

DEFAULT_DB_PATH = AI_SERVICE_ROOT / "data" / "unified_elo.db"


def analyze_database(db_path: Path) -> dict:
    """Analyze database for integrity issues."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    issues = {
        "total_matches": 0,
        "null_game_ids": 0,
        "duplicate_matches": 0,
        "duplicate_groups": [],
        "win_loss_imbalance": 0,
        "zero_loss_high_win_models": [],
    }

    # Count total matches
    cur.execute("SELECT COUNT(*) FROM match_history")
    issues["total_matches"] = cur.fetchone()[0]

    # Count null game_ids
    cur.execute("SELECT COUNT(*) FROM match_history WHERE game_id IS NULL OR game_id = ''")
    issues["null_game_ids"] = cur.fetchone()[0]

    # Find duplicate matches (same participants, winner, within 1 second)
    cur.execute("""
        SELECT participant_a, participant_b, winner, board_type, num_players,
               COUNT(*) as cnt, MIN(timestamp), MAX(timestamp)
        FROM match_history
        GROUP BY participant_a, participant_b, winner, board_type, num_players
        HAVING cnt > 10
        ORDER BY cnt DESC
        LIMIT 20
    """)

    for row in cur.fetchall():
        issues["duplicate_groups"].append({
            "participant_a": row[0],
            "participant_b": row[1],
            "winner": row[2],
            "board_type": row[3],
            "num_players": row[4],
            "count": row[5],
        })
        issues["duplicate_matches"] += row[5] - 1  # All but one are duplicates

    # Check win/loss balance for 2-player games
    cur.execute("""
        SELECT SUM(wins), SUM(losses)
        FROM elo_ratings
        WHERE num_players = 2
    """)
    row = cur.fetchone()
    if row[0] and row[1]:
        issues["win_loss_imbalance"] = abs(row[0] - row[1])

    # Find models with 0 losses but many wins
    cur.execute("""
        SELECT participant_id, wins, losses, games_played
        FROM elo_ratings
        WHERE losses = 0 AND wins > 100 AND archived_at IS NULL
        ORDER BY wins DESC
        LIMIT 10
    """)
    issues["zero_loss_high_win_models"] = [
        {"id": r[0], "wins": r[1], "losses": r[2], "games": r[3]}
        for r in cur.fetchall()
    ]

    conn.close()
    return issues


def deduplicate_matches(db_path: Path, dry_run: bool = False) -> int:
    """Remove duplicate matches, keeping one representative per unique game.

    Uses a signature of (participant_a, participant_b, winner, board_type, num_players,
    rounded_timestamp) to identify duplicates.
    """
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    print("Analyzing matches for deduplication...")

    # Get all matches
    cur.execute("""
        SELECT id, participant_a, participant_b, winner, board_type, num_players,
               timestamp, game_id
        FROM match_history
        ORDER BY timestamp
    """)
    matches = cur.fetchall()

    # Group by signature
    signatures = defaultdict(list)
    for match in matches:
        match_id, p_a, p_b, winner, board, players, ts, _game_id = match
        # Round timestamp to nearest second for grouping
        # Handle both Unix timestamp (float) and ISO format (string)
        if ts:
            if isinstance(ts, str):
                # ISO format timestamp - extract seconds portion
                try:
                    from datetime import datetime
                    dt = datetime.fromisoformat(ts.replace('Z', '+00:00'))
                    rounded_ts = int(dt.timestamp())
                except (ValueError, TypeError):
                    rounded_ts = hash(ts) % 1000000000  # Fallback hash
            else:
                rounded_ts = int(ts)
        else:
            rounded_ts = 0
        sig = f"{p_a}|{p_b}|{winner}|{board}|{players}|{rounded_ts}"
        signatures[sig].append(match_id)

    # Find IDs to delete (keep first of each group)
    ids_to_delete = []
    for _sig, match_ids in signatures.items():
        if len(match_ids) > 1:
            # Keep the first one, delete the rest
            ids_to_delete.extend(match_ids[1:])

    print(f"Found {len(ids_to_delete)} duplicate matches to remove")

    if dry_run:
        print("DRY RUN - no changes made")
        conn.close()
        return len(ids_to_delete)

    # Delete duplicates in batches
    if ids_to_delete:
        batch_size = 1000
        for i in range(0, len(ids_to_delete), batch_size):
            batch = ids_to_delete[i:i+batch_size]
            placeholders = ",".join("?" * len(batch))
            cur.execute(f"DELETE FROM match_history WHERE id IN ({placeholders})", batch)
            print(f"Deleted batch {i//batch_size + 1}: {len(batch)} matches")

        conn.commit()

    conn.close()
    return len(ids_to_delete)


def add_game_ids(db_path: Path, dry_run: bool = False) -> int:
    """Add unique game_ids to matches that don't have one."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # Find matches without game_id
    cur.execute("""
        SELECT id, participant_a, participant_b, timestamp
        FROM match_history
        WHERE game_id IS NULL OR game_id = ''
    """)
    matches = cur.fetchall()

    print(f"Found {len(matches)} matches without game_id")

    if dry_run:
        print("DRY RUN - no changes made")
        conn.close()
        return len(matches)

    # Generate unique game_ids based on content hash
    updated = 0
    for match_id, p_a, p_b, ts in matches:
        # Create deterministic game_id from match content
        content = f"{p_a}|{p_b}|{ts}|{match_id}"
        game_id = hashlib.sha256(content.encode()).hexdigest()[:16]

        cur.execute(
            "UPDATE match_history SET game_id = ? WHERE id = ?",
            (game_id, match_id)
        )
        updated += 1

        if updated % 10000 == 0:
            conn.commit()
            print(f"Updated {updated} matches...")

    conn.commit()
    conn.close()
    return updated


def print_report(report: RebuildReport, unchanged: str) -> None:
    """Print what a recalculation does, or why it can't.

    Args:
        unchanged: What to say has stayed as it was if it can't.
    """
    if report.unrated:
        print(f"{report.unrated} matches of candidates not rated")
    if report.left_out:
        print(f"{report.left_out} matches left out: no result, players, board or time")
    if report.refusals:
        print(f"REFUSED, {unchanged}. {report.refused} matches do not say which model played:")
        for reason, count in report.refusals.most_common():
            print(f"  {count:6} x {reason}")
        return
    if not report.rated:
        print(f"No match can be rated, so {unchanged}")
        return

    def show(stats: tuple[float, int] | None) -> str:
        return "none" if stats is None else f"{stats[0]:.1f} ({stats[1]} games)"

    print(f"{report.rated} matches rated, {len(report.changes)} ratings change:")
    for (name, board, players), (old, new) in sorted(report.changes.items()):
        print(f"  {name} {board} {players}p: {show(old)} -> {show(new)}{'  DELETED' if new is None else ''}")
    if report.unexplained:
        print(f"{len(report.unexplained)} ratings come from more than the matches, and that would be lost:")
        for (name, board, players), reason in sorted(report.unexplained.items()):
            print(f"  {name} {board} {players}p: {reason}")


def is_accepted(report: RebuildReport, drop_unexplained: bool) -> bool:
    """Whether the ratings may be written."""
    return bool(report.rated) and not report.refusals and (drop_unexplained or not report.unexplained)


def try_out(db_path: Path, deduplicate: bool, game_ids: bool) -> RebuildReport:
    """Do everything on a temporary copy, so that a refusal comes before the first change."""
    with tempfile.TemporaryDirectory(prefix="fix_elo_") as folder:
        copy = Path(folder) / "trial.db"
        copy_database(db_path, copy)
        with contextlib.redirect_stdout(io.StringIO()):
            if deduplicate:
                deduplicate_matches(copy)
            if game_ids:
                add_game_ids(copy)
        return rebuild_ratings(copy)


def verify_integrity(db_path: Path) -> bool:
    """Verify database integrity after fixes."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    print("\n=== INTEGRITY CHECK ===")

    # Check 1: Win/loss conservation for 2-player games
    cur.execute("""
        SELECT SUM(wins), SUM(losses)
        FROM elo_ratings
        WHERE num_players = 2
    """)
    row = cur.fetchone()
    wins_2p = row[0] or 0
    losses_2p = row[1] or 0

    print(f"2-player wins: {wins_2p}, losses: {losses_2p}")
    if wins_2p != losses_2p:
        print(f"FAIL: Win/loss imbalance of {abs(wins_2p - losses_2p)}")
        return False
    print("PASS: Win/loss conservation")

    # Check 2: No duplicate game_ids
    cur.execute("""
        SELECT game_id, COUNT(*) as cnt
        FROM match_history
        WHERE game_id IS NOT NULL AND game_id != ''
        GROUP BY game_id
        HAVING cnt > 1
        LIMIT 5
    """)
    dups = cur.fetchall()
    if dups:
        print(f"FAIL: Found {len(dups)} duplicate game_ids")
        return False
    print("PASS: No duplicate game_ids")

    # Check 3: All matches have game_ids
    cur.execute("""
        SELECT COUNT(*) FROM match_history
        WHERE game_id IS NULL OR game_id = ''
    """)
    null_ids = cur.fetchone()[0]
    if null_ids > 0:
        print(f"WARN: {null_ids} matches still without game_id")
    else:
        print("PASS: All matches have game_ids")

    # Check 4: Random baselines pinned at 400
    cur.execute("""
        SELECT participant_id, rating
        FROM elo_ratings
        WHERE participant_id LIKE 'baseline_random%'
        AND rating != 400
    """)
    unpinned = cur.fetchall()
    if unpinned:
        print(f"WARN: {len(unpinned)} random baselines not at 400 ELO")
    else:
        print("PASS: Random baselines pinned at 400")

    conn.close()
    return True


def main():
    parser = argparse.ArgumentParser(description="Fix ELO database integrity issues")
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH),
                        help="Path to ELO database")
    parser.add_argument("--analyze", action="store_true",
                        help="Analyze database without making changes")
    parser.add_argument("--deduplicate", action="store_true",
                        help="Remove duplicate matches")
    parser.add_argument("--add-game-ids", action="store_true",
                        help="Add game_ids to matches without them")
    parser.add_argument("--recalculate", action="store_true",
                        help="Recalculate all ratings from match history")
    parser.add_argument("--verify", action="store_true",
                        help="Verify database integrity")
    parser.add_argument("--fix-all", action="store_true",
                        help="Apply all fixes")
    parser.add_argument("--drop-unexplained", action="store_true",
                        help="Recalculate even if that loses results that are not in the match history")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be done without making changes")

    args = parser.parse_args()
    db_path = Path(args.db)

    if not db_path.exists():
        print(f"Database not found: {db_path}")
        return 1

    if args.recalculate or args.fix_all:
        report = try_out(db_path, args.deduplicate or args.fix_all, args.add_game_ids or args.fix_all)
        accepted = is_accepted(report, args.drop_unexplained)
        if args.dry_run or not accepted:
            print_report(report, "nothing was changed")
        if not accepted:
            if report.unexplained:
                print("Nothing was changed. To lose these results, add --drop-unexplained")
            return 1

    # Backup before any changes. Recalculating makes its own.
    if (args.deduplicate or args.fix_all) and not args.dry_run:
        backup_path = db_path.with_suffix(f".db.backup_{int(time.time())}")
        print(f"Creating backup: {backup_path}")
        copy_database(db_path, backup_path)

    if args.analyze or args.fix_all:
        print("\n=== DATABASE ANALYSIS ===")
        issues = analyze_database(db_path)
        print(f"Total matches: {issues['total_matches']}")
        print(f"Null game_ids: {issues['null_game_ids']}")
        print(f"Estimated duplicates: {issues['duplicate_matches']}")
        print(f"Win/loss imbalance (2p): {issues['win_loss_imbalance']}")
        print(f"Zero-loss high-win models: {len(issues['zero_loss_high_win_models'])}")

        if issues['duplicate_groups']:
            print("\nTop duplicate groups:")
            for g in issues['duplicate_groups'][:5]:
                print(f"  {g['participant_a']} vs {g['participant_b']}: {g['count']} matches")

    if args.deduplicate or args.fix_all:
        print("\n=== DEDUPLICATION ===")
        removed = deduplicate_matches(db_path, dry_run=args.dry_run)
        print(f"Removed {removed} duplicate matches")

    if args.add_game_ids or args.fix_all:
        print("\n=== ADDING GAME IDS ===")
        added = add_game_ids(db_path, dry_run=args.dry_run)
        print(f"Added game_ids to {added} matches")

    if (args.recalculate or args.fix_all) and not args.dry_run:
        print("\n=== RECALCULATING RATINGS ===")
        report = rebuild_ratings(db_path, apply=True, drop_unexplained=args.drop_unexplained)
        print_report(report, "the ratings were not changed")
        if report.backup is None:
            print("A match that arrived meanwhile prevents it. The ratings were not changed.")
            return 1
        print(f"The database from before the recalculation is in {report.backup}")

    if args.verify or args.fix_all:
        success = verify_integrity(db_path)
        return 0 if success else 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
