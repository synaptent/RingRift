#!/usr/bin/env python3
"""
Weekly Elo report for RingRift AI models.

Prints the progress toward the Elo targets from the stored ratings. It can't
play games, because the gauntlet module it used doesn't exist. To test one
model against the random and the heuristic player, use baseline_gauntlet.py.

Usage:
    python scripts/weekly_gauntlet.py --report
"""

import argparse
import sys
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.thresholds import PRODUCTION_ELO_THRESHOLD
from app.utils.sqlite_utils import open_readonly_sqlite

NO_GAUNTLET = """\
weekly_gauntlet.py can't play games: the module app.gauntlet.runner doesn't exist.

To test one model against the random and the heuristic player (prints win rates, stores nothing):
    python scripts/baseline_gauntlet.py models/<model>.pth --games 30 --board hex8

To print the report from the stored ratings:
    python scripts/weekly_gauntlet.py --report"""

# Targets from improvement plan
ELO_TARGETS = {
    "square8_2p": 1900,
    "hex8_2p": 1750,
    "square19_2p": 1800,
    "hex8_3p": 1700,
    "square8_3p": 1700,
    "square19_3p": 1700,
    "hexagonal_2p": 1700,
    "hexagonal_3p": 1700,
    "hex8_4p": PRODUCTION_ELO_THRESHOLD,
    "square8_4p": PRODUCTION_ELO_THRESHOLD,
    "square19_4p": PRODUCTION_ELO_THRESHOLD,
    "hexagonal_4p": 1600,
}


def get_elo_data(db_path: Path) -> dict:
    """Get current Elo ratings from database."""
    if not db_path.exists():
        return {}

    with closing(open_readonly_sqlite(db_path, recover_hot_journal=True)) as conn:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                board_type || '_' || num_players || 'p' as config,
                MAX(rating) as best_rating,
                SUM(games_played) as total_games
            FROM elo_ratings
            WHERE participant_id LIKE 'canonical%' OR participant_id LIKE 'ringrift_best%'
            GROUP BY board_type, num_players
        """)

        results = {}
        for row in cursor.fetchall():
            config, rating, games = row
            results[config] = {"rating": rating or 1500, "games": games or 0}

    return results


def get_elo_history(db_path: Path, days: int = 7) -> dict:
    """Get Elo ratings from N days ago for comparison."""
    if not db_path.exists():
        return {}

    cutoff = (datetime.now() - timedelta(days=days)).timestamp()

    with closing(open_readonly_sqlite(db_path, recover_hot_journal=True)) as conn:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                board_type || '_' || num_players || 'p' as config,
                rating,
                games_played,
                last_update
            FROM elo_ratings
            WHERE (participant_id LIKE 'canonical%' OR participant_id LIKE 'ringrift_best%')
              AND last_update < ?
            ORDER BY last_update DESC
        """, (cutoff,))

        # Get earliest rating per config within window
        results = {}
        for row in cursor.fetchall():
            config, rating, games, _updated = row
            if config not in results:
                results[config] = {"rating": rating or 1500, "games": games or 0}

    return results


def generate_report(elo_data: dict, elo_history: dict) -> str:
    """Generate weekly progress report."""
    report = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    report.append("=" * 70)
    report.append(f"RingRift AI Weekly Progress Report - {now}")
    report.append("=" * 70)
    report.append("")

    # Summary stats
    at_target = sum(1 for c in ELO_TARGETS if elo_data.get(c, {}).get("rating", 1500) >= ELO_TARGETS[c])
    avg_gap = sum(elo_data.get(c, {}).get("rating", 1500) - ELO_TARGETS[c] for c in ELO_TARGETS) / len(ELO_TARGETS)

    report.append(f"Summary: {at_target}/12 configs at target | Avg gap: {avg_gap:+.0f} Elo")
    report.append("")

    # Detailed table
    report.append(f"{'Config':<15} {'Current':>8} {'Target':>8} {'Gap':>8} {'7d Change':>10} {'Games':>8}")
    report.append("-" * 70)

    configs = []
    for config, target in ELO_TARGETS.items():
        current = elo_data.get(config, {}).get("rating", 1500)
        games = elo_data.get(config, {}).get("games", 0)
        prev = elo_history.get(config, {}).get("rating", 1500)
        change = current - prev
        gap = current - target
        configs.append((config, current, target, gap, change, games))

    # Sort by gap
    configs.sort(key=lambda x: x[3])

    for config, current, target, gap, change, games in configs:
        change_str = f"{change:+.0f}" if change != 0 else "-"
        status = "" if current >= target else ""
        report.append(f"{config:<15} {current:>8.0f} {target:>8} {gap:>+8.0f} {change_str:>10} {games:>8}")

    report.append("")
    report.append("=" * 70)

    # Recommendations
    report.append("Recommendations:")
    critical = [c for c, _, _, g, _, gm in configs if g < -150 and gm < 500]
    if critical:
        report.append(f"  - CRITICAL: {', '.join(critical)} need more selfplay")

    slow = [c for c, _, _, _, ch, _ in configs if ch < 10]
    if slow:
        report.append(f"  - SLOW PROGRESS: {', '.join(slow[:3])} - consider architecture changes")

    report.append("")
    return "\n".join(report)


def main() -> int:
    parser = argparse.ArgumentParser(description="Weekly Elo report from the stored ratings")
    parser.add_argument("--report", action="store_true", help="Print the report (required)")
    parser.add_argument("--db", type=str, default="data/unified_elo.db", help="Elo database")
    # Accepted so that old calls reach the message below.
    for option in ("--config", "--games"):
        parser.add_argument(option, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if not args.report:
        print(NO_GAUNTLET, file=sys.stderr)
        return 2

    db_path = Path(args.db)
    if not db_path.is_absolute():
        db_path = Path(__file__).parent.parent / db_path

    elo_data = get_elo_data(db_path)
    elo_history = get_elo_history(db_path, days=7)

    print(generate_report(elo_data, elo_history))
    return 0


if __name__ == "__main__":
    sys.exit(main())
