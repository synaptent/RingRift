"""Game Balance Analysis for RingRift.

Analyzes game outcomes to identify balance issues such as:
- First-player advantage
- Position/start location advantage
- Win rate disparities
- Game length distribution
- Draw rates

Provides statistical analysis and visualization support.

Usage:
    from app.analysis.game_balance import GameBalanceAnalyzer

    analyzer = GameBalanceAnalyzer(db_path="data/games/selfplay.db")

    # Generate balance report
    report = analyzer.analyze()
    print(report.summary)

    # Check for significant imbalances
    issues = analyzer.find_balance_issues()
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from app.utils.datetime_utils import iso_now
from app.utils.file_utils import write_atomic
from app.utils.sqlite_utils import open_readonly_sqlite

logger = logging.getLogger(__name__)


@dataclass
class WinRateStats:
    """Win rate statistics for a category."""
    wins: int
    losses: int
    draws: int
    total_games: int
    win_rate: float  # 0-1
    confidence_interval: tuple[float, float]  # 95% CI
    expected_rate: float  # Expected under fair conditions
    is_significant: bool  # Statistically significant deviation

    @property
    def advantage(self) -> float:
        """Advantage over expected (positive = better than expected)."""
        return self.win_rate - self.expected_rate


@dataclass
class GameLengthStats:
    """Game length statistics."""
    mean: float
    median: float
    std: float
    min: int
    max: int
    percentiles: dict[int, float]  # 10, 25, 50, 75, 90


@dataclass
class BalanceIssue:
    """A detected balance issue."""
    category: str  # "first_player", "position", "board_type", etc.
    severity: str  # "minor", "moderate", "major"
    description: str
    affected_group: str
    win_rate: float
    expected_rate: float
    p_value: float
    confidence_interval: tuple[float, float]
    recommendation: str


@dataclass
class BalanceReport:
    """Complete game balance report. Player keys are zero-based in both formats."""
    # Metadata
    analysis_date: str
    total_games: int
    board_type: str
    num_players: int

    # Overall statistics
    draw_rate: float
    avg_game_length: float

    # Per-player statistics
    player_win_rates: dict[int, WinRateStats]

    # First-player analysis
    first_player_advantage: float
    first_player_stats: WinRateStats

    # Game length analysis
    game_length_stats: GameLengthStats

    # Detected issues
    balance_issues: list[BalanceIssue]

    # Summary
    summary: str
    is_balanced: bool

    # Raw data for visualization
    win_distribution: dict[int, int]  # player -> win count
    length_distribution: list[int]  # list of game lengths


@dataclass
class CrossConfigAnalysis:
    """Analysis across different configurations."""
    configs: list[dict[str, Any]]  # board_type, num_players combos
    per_config_stats: dict[str, BalanceReport]
    cross_config_issues: list[BalanceIssue]


class GameBalanceAnalyzer:
    """Analyzes game balance from historical data."""

    # Statistical thresholds
    SIGNIFICANCE_LEVEL = 0.05
    MINOR_DEVIATION = 0.05  # 5% deviation
    MODERATE_DEVIATION = 0.10  # 10% deviation
    MAJOR_DEVIATION = 0.15  # 15% deviation

    def __init__(
        self,
        db_path: Path,
        board_type: str | None = None,
        num_players: int | None = None,
    ):
        """Initialize analyzer.

        Args:
            db_path: Path to game database
            board_type: Optional filter by board type
            num_players: Optional filter by player count
        """
        self.db_path = Path(db_path)
        self.board_type = board_type
        self.num_players = num_players

    def _get_connection(self) -> sqlite3.Connection:
        """Get database connection."""
        conn = open_readonly_sqlite(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _load_games(
        self,
        board_type: str | None = None,
        num_players: int | None = None,
        limit: int | None = None,
        *,
        all_configs: bool = False,
    ) -> list[dict[str, Any]]:
        """Normalize both storage formats to zero-based report seats, newest first."""
        if limit is not None and limit < 0:
            raise ValueError("Game limit must be nonnegative")
        with closing(self._get_connection()) as conn:
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(games)")}
            if {"game_status", "total_moves"} <= columns:
                replay = True
                length, status = "total_moves", "game_status"
            elif {"status", "move_history"} <= columns:
                replay = False
                length, status = "move_history", "status"
            else:
                raise sqlite3.OperationalError("Unsupported games schema for balance analysis")

            date = "COALESCE(completed_at, created_at)" if "completed_at" in columns else "created_at"
            query = f"""
                SELECT game_id, board_type, num_players, winner,
                       {length}, created_at, {date} AS completed_at
                FROM games
                WHERE {status} IN ('completed', 'finished')
            """
            params: list[str | int] = []
            bt = board_type or self.board_type
            np_ = num_players if num_players is not None else self.num_players
            if not all_configs and bt:
                query += " AND board_type = ?"
                params.append(bt)
            if not all_configs and np_ is not None:
                query += " AND num_players = ?"
                params.append(np_)
            query += " ORDER BY completed_at DESC, game_id DESC"
            if limit is not None:
                query += " LIMIT ?"
                params.append(limit)

            games = []
            first_seat = 1 if replay else 0
            for row in conn.execute(query, params):
                game = dict(row)
                players, winner = game["num_players"], game["winner"]
                if not isinstance(players, int) or not 2 <= players <= 4:
                    raise ValueError("Invalid player count in completed game")
                # GameReplayDB numbers players 1..N. In the inline format
                # player zero actually won, even in an all-first-seat sample.
                if replay and winner == 0:
                    winner = None
                if winner is not None:
                    if not isinstance(winner, int) or winner not in range(first_seat, first_seat + players):
                        raise ValueError("Invalid winner in completed game")
                    winner -= first_seat
                game["winner"] = winner
                if replay:
                    if not isinstance(game["total_moves"], int) or game["total_moves"] < 0:
                        raise ValueError("Invalid move count in completed game")
                else:
                    try:
                        history = json.loads(game.pop("move_history"))
                    except (ValueError, TypeError):
                        history = None
                    game["total_moves"] = len(history) if isinstance(history, list) else None
                games.append(game)
        return games

    def _calculate_win_rate_stats(
        self,
        wins: int,
        losses: int,
        draws: int,
        expected_rate: float,
    ) -> WinRateStats:
        """Calculate win rate statistics with confidence interval."""
        total = wins + losses + draws
        if total == 0:
            return WinRateStats(
                wins=0, losses=0, draws=0, total_games=0,
                win_rate=0.0, confidence_interval=(0.0, 0.0),
                expected_rate=expected_rate, is_significant=False,
            )

        win_rate = wins / total

        # Wilson score interval for proportion
        z = 1.96  # 95% CI
        n = total
        p = win_rate

        denominator = 1 + z**2 / n
        center = (p + z**2 / (2 * n)) / denominator
        margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denominator

        ci = (max(0, center - margin), min(1, center + margin))

        # Statistical significance test (binomial test)
        # H0: win_rate = expected_rate
        # Use binomtest (binom_test was deprecated in scipy 1.7.0)
        result = stats.binomtest(wins, total, expected_rate, alternative='two-sided')
        p_value = result.pvalue
        is_significant = p_value < self.SIGNIFICANCE_LEVEL

        return WinRateStats(
            wins=wins,
            losses=losses,
            draws=draws,
            total_games=total,
            win_rate=win_rate,
            confidence_interval=ci,
            expected_rate=expected_rate,
            is_significant=is_significant,
        )

    def _calculate_game_length_stats(
        self,
        games: list[dict[str, Any]],
    ) -> GameLengthStats:
        """Calculate game length statistics."""
        return self._length_stats(self._game_lengths(games))

    @staticmethod
    def _game_lengths(games: list[dict[str, Any]]) -> list[int]:
        return [g["total_moves"] for g in games if g["total_moves"] is not None]

    @staticmethod
    def _length_stats(lengths: list[int]) -> GameLengthStats:
        if not lengths:
            return GameLengthStats(
                mean=0, median=0, std=0, min=0, max=0,
                percentiles={10: 0, 25: 0, 50: 0, 75: 0, 90: 0}
            )

        return GameLengthStats(
            mean=float(np.mean(lengths)),
            median=float(np.median(lengths)),
            std=float(np.std(lengths)),
            min=int(np.min(lengths)),
            max=int(np.max(lengths)),
            percentiles={
                10: float(np.percentile(lengths, 10)),
                25: float(np.percentile(lengths, 25)),
                50: float(np.percentile(lengths, 50)),
                75: float(np.percentile(lengths, 75)),
                90: float(np.percentile(lengths, 90)),
            }
        )

    def analyze(
        self,
        board_type: str | None = None,
        num_players: int | None = None,
    ) -> BalanceReport:
        """Perform comprehensive balance analysis.

        Args:
            board_type: Board type to analyze (uses instance default if None)
            num_players: Number of players (uses instance default if None)

        Returns:
            BalanceReport with detailed analysis
        """
        bt = board_type or self.board_type or "square8"
        np_ = num_players if num_players is not None else self.num_players
        if np_ is None:
            np_ = 2
        if not isinstance(np_, int) or not 2 <= np_ <= 4:
            raise ValueError("Invalid player count for balance analysis")

        return self._report_for_games(self._load_games(bt, np_), bt, np_)

    def _report_for_games(self, games: list[dict[str, Any]], bt: str, np_: int) -> BalanceReport:
        if not games:
            return BalanceReport(
                analysis_date=iso_now(),
                total_games=0,
                board_type=bt,
                num_players=np_,
                draw_rate=0.0,
                avg_game_length=0.0,
                player_win_rates={},
                first_player_advantage=0.0,
                first_player_stats=self._calculate_win_rate_stats(0, 0, 0, 1/np_),
                game_length_stats=self._calculate_game_length_stats([]),
                balance_issues=[],
                summary="No games available for analysis.",
                is_balanced=True,
                win_distribution={},
                length_distribution=[],
            )

        # Calculate basic statistics
        total_games = len(games)
        draws = sum(1 for g in games if g.get("winner") is None)
        draw_rate = draws / total_games

        # Win distribution per player
        win_distribution: dict[int, int] = dict.fromkeys(range(np_), 0)
        for game in games:
            winner = game.get("winner")
            if winner is not None and winner in win_distribution:
                win_distribution[winner] += 1

        # Expected win rate under fair conditions
        expected_rate = 1 / np_ if np_ > 0 else 0.5

        # Player win rates
        player_win_rates = {}
        for player in range(np_):
            wins = win_distribution.get(player, 0)
            losses = total_games - wins - draws
            player_win_rates[player] = self._calculate_win_rate_stats(
                wins, losses, draws, expected_rate
            )

        # First-player analysis (player 0)
        first_player_stats = player_win_rates[0]
        first_player_advantage = first_player_stats.advantage
        length_distribution = self._game_lengths(games)
        game_length_stats = self._length_stats(length_distribution)

        # Detect balance issues
        balance_issues = self._detect_balance_issues(
            player_win_rates, first_player_advantage, draw_rate,
            game_length_stats, np_
        )

        # Generate summary
        summary = self._generate_summary(
            total_games, bt, np_, player_win_rates,
            first_player_advantage, draw_rate, balance_issues
        )

        # Overall balance assessment
        is_balanced = len([i for i in balance_issues if i.severity != "minor"]) == 0

        return BalanceReport(
            analysis_date=iso_now(),
            total_games=total_games,
            board_type=bt,
            num_players=np_,
            draw_rate=draw_rate,
            avg_game_length=game_length_stats.mean,
            player_win_rates=player_win_rates,
            first_player_advantage=first_player_advantage,
            first_player_stats=first_player_stats,
            game_length_stats=game_length_stats,
            balance_issues=balance_issues,
            summary=summary,
            is_balanced=is_balanced,
            win_distribution=win_distribution,
            length_distribution=length_distribution,
        )

    def _detect_balance_issues(
        self,
        player_win_rates: dict[int, WinRateStats],
        first_player_advantage: float,
        draw_rate: float,
        game_length_stats: GameLengthStats,
        num_players: int,
    ) -> list[BalanceIssue]:
        """Detect potential balance issues."""
        issues = []

        # Check first-player advantage
        if abs(first_player_advantage) > self.MAJOR_DEVIATION:
            issues.append(BalanceIssue(
                category="first_player",
                severity="major",
                description=f"First player has {abs(first_player_advantage):.1%} {'advantage' if first_player_advantage > 0 else 'disadvantage'}",
                affected_group="Player 0 (first player)",
                win_rate=player_win_rates[0].win_rate,
                expected_rate=player_win_rates[0].expected_rate,
                p_value=0.0,  # Calculated from stats
                confidence_interval=player_win_rates[0].confidence_interval,
                recommendation="Consider alternating starting positions or implementing pie rule",
            ))
        elif abs(first_player_advantage) > self.MODERATE_DEVIATION:
            issues.append(BalanceIssue(
                category="first_player",
                severity="moderate",
                description=f"First player has {abs(first_player_advantage):.1%} {'advantage' if first_player_advantage > 0 else 'disadvantage'}",
                affected_group="Player 0 (first player)",
                win_rate=player_win_rates[0].win_rate,
                expected_rate=player_win_rates[0].expected_rate,
                p_value=0.0,
                confidence_interval=player_win_rates[0].confidence_interval,
                recommendation="Monitor trend; may need balancing adjustments",
            ))
        elif abs(first_player_advantage) > self.MINOR_DEVIATION:
            issues.append(BalanceIssue(
                category="first_player",
                severity="minor",
                description=f"First player has slight {abs(first_player_advantage):.1%} {'advantage' if first_player_advantage > 0 else 'disadvantage'}",
                affected_group="Player 0 (first player)",
                win_rate=player_win_rates[0].win_rate,
                expected_rate=player_win_rates[0].expected_rate,
                p_value=0.0,
                confidence_interval=player_win_rates[0].confidence_interval,
                recommendation="Within acceptable range; continue monitoring",
            ))

        # Check for significant player imbalances (other than first player)
        for player, player_stats in player_win_rates.items():
            if player == 0:
                continue  # Already checked

            deviation = abs(player_stats.advantage)
            if player_stats.is_significant and deviation > self.MODERATE_DEVIATION:
                issues.append(BalanceIssue(
                    category="player_position",
                    severity="moderate" if deviation < self.MAJOR_DEVIATION else "major",
                    description=f"Player {player} has {deviation:.1%} {'advantage' if player_stats.advantage > 0 else 'disadvantage'}",
                    affected_group=f"Player {player}",
                    win_rate=player_stats.win_rate,
                    expected_rate=player_stats.expected_rate,
                    p_value=0.0,
                    confidence_interval=player_stats.confidence_interval,
                    recommendation="Investigate position-specific advantages",
                ))

        # Check draw rate
        expected_draw_rate = 0.1  # Generally expect low draw rate
        if draw_rate > 0.3:
            issues.append(BalanceIssue(
                category="draw_rate",
                severity="moderate",
                description=f"High draw rate ({draw_rate:.1%})",
                affected_group="All players",
                win_rate=draw_rate,
                expected_rate=expected_draw_rate,
                p_value=0.0,
                confidence_interval=(0, 0),
                recommendation="Games may be too passive or lack decisive endgames",
            ))

        # Check game length variance
        if game_length_stats.std > game_length_stats.mean * 0.5:
            issues.append(BalanceIssue(
                category="game_length",
                severity="minor",
                description=f"High variance in game length (std={game_length_stats.std:.1f}, mean={game_length_stats.mean:.1f})",
                affected_group="All players",
                win_rate=0,
                expected_rate=0,
                p_value=0.0,
                confidence_interval=(0, 0),
                recommendation="Some games may be too short or too long",
            ))

        return issues

    def _generate_summary(
        self,
        total_games: int,
        board_type: str,
        num_players: int,
        player_win_rates: dict[int, WinRateStats],
        first_player_advantage: float,
        draw_rate: float,
        balance_issues: list[BalanceIssue],
    ) -> str:
        """Generate human-readable summary."""
        summary_parts = [
            f"Analysis of {total_games} games ({board_type}, {num_players} players)",
            "",
        ]

        # Win rates
        summary_parts.append("Win Rates:")
        for player, player_stats in sorted(player_win_rates.items()):
            marker = " *" if player_stats.is_significant else ""
            summary_parts.append(
                f"  Player {player}: {player_stats.win_rate:.1%} "
                f"(CI: {player_stats.confidence_interval[0]:.1%}-{player_stats.confidence_interval[1]:.1%}){marker}"
            )

        summary_parts.append("")
        summary_parts.append(f"Draw Rate: {draw_rate:.1%}")
        summary_parts.append(f"First Player Advantage: {first_player_advantage:+.1%}")

        # Issues
        if balance_issues:
            summary_parts.append("")
            summary_parts.append("Balance Issues Detected:")
            for issue in balance_issues:
                summary_parts.append(f"  [{issue.severity.upper()}] {issue.description}")
        else:
            summary_parts.append("")
            summary_parts.append("No significant balance issues detected.")

        return "\n".join(summary_parts)

    def find_balance_issues(
        self,
        board_type: str | None = None,
        num_players: int | None = None,
        severity_filter: str | None = None,
    ) -> list[BalanceIssue]:
        """Find balance issues matching criteria.

        Args:
            board_type: Board type to analyze
            num_players: Number of players
            severity_filter: Only return issues of this severity

        Returns:
            List of balance issues
        """
        report = self.analyze(board_type, num_players)

        if severity_filter:
            return [i for i in report.balance_issues if i.severity == severity_filter]

        return report.balance_issues

    def analyze_all_configs(self) -> CrossConfigAnalysis:
        """Analyze balance across all board/player configurations."""
        # Keep the historical empty report keys for consumers. Discover
        # additional configurations, including Hex8, in the same read.
        groups: dict[tuple[str, int], list[dict[str, Any]]] = {
            ("square8", 2): [],
            ("square8", 3): [],
            ("square8", 4): [],
            ("square19", 2): [],
            ("hexagonal", 2): [],
        }
        for game in self._load_games(all_configs=True):
            groups.setdefault((game["board_type"], game["num_players"]), []).append(game)
        configs = [{"board_type": board, "num_players": n} for board, n in groups]
        per_config_stats = {
            f"{board}_{n}p": self._report_for_games(games, board, n)
            for (board, n), games in groups.items()
        }
        cross_issues = []
        fpa_values = {k: r.first_player_advantage for k, r in per_config_stats.items() if r.total_games}
        if fpa_values:
            fpa_mean = np.mean(list(fpa_values.values()))
            fpa_std = np.std(list(fpa_values.values()))

            for config, fpa in fpa_values.items():
                if fpa_std > 0 and abs(fpa - fpa_mean) > 2 * fpa_std:
                    cross_issues.append(BalanceIssue(
                        category="cross_config",
                        severity="moderate",
                        description=f"{config} has unusual first-player advantage ({fpa:+.1%} vs avg {fpa_mean:+.1%})",
                        affected_group=config,
                        win_rate=per_config_stats[config].first_player_stats.win_rate,
                        expected_rate=per_config_stats[config].first_player_stats.expected_rate,
                        p_value=0.0,
                        confidence_interval=(0, 0),
                        recommendation="This configuration may need specific balancing",
                    ))

        return CrossConfigAnalysis(
            configs=configs,
            per_config_stats=per_config_stats,
            cross_config_issues=cross_issues,
        )

    def generate_report(
        self,
        output_path: Path | None = None,
        board_type: str | None = None,
        num_players: int | None = None,
    ) -> str:
        """Generate and optionally save a balance report.

        Args:
            output_path: Optional path to save report
            board_type: Board type to analyze
            num_players: Number of players

        Returns:
            Report as string
        """
        return self._render_report(self.analyze(board_type, num_players), output_path)

    def _render_report(self, report: BalanceReport, output_path: Path | None) -> str:
        # Build detailed report
        lines = [
            "=" * 70,
            "GAME BALANCE ANALYSIS REPORT",
            "=" * 70,
            "",
            f"Generated: {report.analysis_date}",
            f"Board Type: {report.board_type}",
            f"Players: {report.num_players}",
            f"Total Games: {report.total_games}",
            "",
            "-" * 70,
            "SUMMARY",
            "-" * 70,
            report.summary,
            "",
            "-" * 70,
            "GAME LENGTH STATISTICS",
            "-" * 70,
            f"Mean: {report.game_length_stats.mean:.1f} moves",
            f"Median: {report.game_length_stats.median:.1f} moves",
            f"Std Dev: {report.game_length_stats.std:.1f}",
            f"Range: {report.game_length_stats.min} - {report.game_length_stats.max} moves",
            "",
        ]

        if report.balance_issues:
            lines.extend([
                "-" * 70,
                "BALANCE ISSUES",
                "-" * 70,
            ])
            for issue in report.balance_issues:
                lines.extend([
                    f"\n[{issue.severity.upper()}] {issue.category}",
                    f"  Description: {issue.description}",
                    f"  Affected: {issue.affected_group}",
                    f"  Win Rate: {issue.win_rate:.1%} (expected: {issue.expected_rate:.1%})",
                    f"  Recommendation: {issue.recommendation}",
                ])

        lines.extend([
            "",
            "-" * 70,
            f"Overall Assessment: {'BALANCED' if report.is_balanced else 'IMBALANCED'}",
            "-" * 70,
        ])

        report_text = "\n".join(lines)

        if output_path:
            output = Path(output_path).resolve()
            source = self.db_path.resolve()
            for suffix in ("", "-wal", "-shm", "-journal"):
                protected = source.with_name(source.name + suffix)
                if output == protected or (output.exists() and protected.exists() and output.samefile(protected)):
                    raise ValueError("Report would replace the input database or a SQLite sidecar")
            write_atomic(output_path, report_text)
            logger.info(f"Saved balance report to {output_path}")

        return report_text

    def track_balance_over_time(
        self,
        window_size: int = 1000,
        step_size: int = 100,
    ) -> list[dict[str, Any]]:
        """Track balance metrics over time to detect trends.

        Args:
            window_size: Number of games per window
            step_size: Step between windows

        Returns:
            List of balance snapshots over time
        """
        if window_size <= 0 or step_size <= 0:
            raise ValueError("Window and step must be positive")
        games = self._load_games()
        games.reverse()  # From earliest completion to latest.

        snapshots = []
        n_games = len(games)

        for start in range(0, n_games - window_size + 1, step_size):
            window = games[start:start + window_size]

            # Calculate statistics for this window
            draws = sum(1 for g in window if g.get("winner") is None)
            draw_rate = draws / len(window)

            # First player wins
            first_player_wins = sum(1 for g in window if g.get("winner") == 0)
            expected_wins = sum(1 / game["num_players"] for game in window)
            fpa = (first_player_wins - expected_wins) / len(window)

            # Get timestamp
            first_game = window[0]
            last_game = window[-1]

            snapshots.append({
                "start_index": start,
                "end_index": start + window_size,
                "first_game_date": first_game["completed_at"],
                "last_game_date": last_game["completed_at"],
                "first_player_advantage": fpa,
                "draw_rate": draw_rate,
                "games_in_window": len(window),
            })

        return snapshots


def analyze_game_balance(
    db_path: Path,
    board_type: str = "square8",
    num_players: int = 2,
    output_path: Path | None = None,
) -> BalanceReport:
    """Convenience function to analyze game balance.

    Args:
        db_path: Path to game database
        board_type: Board type
        num_players: Number of players
        output_path: Optional path to save report

    Returns:
        BalanceReport
    """
    analyzer = GameBalanceAnalyzer(db_path, board_type, num_players)

    report = analyzer.analyze()
    if output_path:
        analyzer._render_report(report, output_path)
    return report
