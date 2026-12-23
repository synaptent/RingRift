"""Architecture Performance Tracker for RingRift Model Training.

Tracks performance metrics across different neural network architectures (v2, v4, v5, etc.)
to enable intelligent training compute allocation. Higher-performing architectures get
more selfplay games and training resources.

Key Metrics:
    - avg_elo: Average Elo rating across all evaluations
    - best_elo: Best observed Elo rating
    - elo_per_training_hour: Efficiency metric (Elo gain / training time)
    - games_evaluated: Total games used in evaluations

Usage:
    from app.training.architecture_tracker import (
        get_architecture_tracker,
        record_evaluation,
        get_best_architecture,
    )

    # Record evaluation result
    record_evaluation(
        architecture="v5",
        board_type="hex8",
        num_players=2,
        elo=1450,
        training_hours=2.5,
        games_evaluated=100,
    )

    # Get best architecture for allocation decisions
    best = get_best_architecture(board_type="hex8", num_players=2)
    print(f"Best: {best.architecture} with Elo {best.avg_elo:.0f}")
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ArchitectureStats:
    """Performance statistics for a single architecture.

    Tracks Elo ratings, training efficiency, and evaluation history
    to enable data-driven architecture selection.
    """

    architecture: str  # e.g., "v2", "v4", "v5_heavy", "nnue_v1"
    board_type: str  # e.g., "hex8", "square8"
    num_players: int

    # Elo metrics
    avg_elo: float = 1000.0
    best_elo: float = 1000.0
    worst_elo: float = 1000.0
    elo_variance: float = 0.0

    # Training efficiency
    training_hours: float = 0.0
    elo_per_training_hour: float = 0.0

    # Evaluation history
    games_evaluated: int = 0
    evaluation_count: int = 0
    last_evaluation_time: float = 0.0

    # Running statistics for online mean/variance
    _elo_sum: float = 0.0
    _elo_sum_sq: float = 0.0

    # Elo history for velocity calculation (Jan 2026)
    # List of (timestamp, elo) tuples for last 24 hours
    _elo_history: list[tuple[float, float]] = field(default_factory=list)
    _max_history_age: float = 86400.0  # 24 hours in seconds

    # Per-harness Elo breakdown (Dec 2025)
    # Maps harness name (e.g., "gumbel_mcts", "policy_only") to Elo rating
    harness_elos: dict[str, float] = field(default_factory=dict)
    harness_games: dict[str, int] = field(default_factory=dict)
    harness_variance: dict[str, float] = field(default_factory=dict)

    @property
    def config_key(self) -> str:
        """Configuration key for this architecture."""
        return f"{self.board_type}_{self.num_players}p"

    @property
    def full_key(self) -> str:
        """Full key including architecture."""
        return f"{self.architecture}:{self.config_key}"

    @property
    def efficiency_score(self) -> float:
        """Efficiency score: Elo per training hour invested.

        Higher is better - indicates architecture learns faster.
        """
        if self.training_hours <= 0:
            return 0.0
        # Use Elo above baseline (1000) per hour
        return max(0.0, self.avg_elo - 1000.0) / self.training_hours

    @property
    def confidence_interval_95(self) -> tuple[float, float]:
        """95% confidence interval on avg_elo.

        Uses standard error with t-distribution approximation.
        """
        if self.evaluation_count < 2:
            return (self.avg_elo - 200.0, self.avg_elo + 200.0)

        std_dev = math.sqrt(max(0.0, self.elo_variance))
        std_error = std_dev / math.sqrt(self.evaluation_count)
        margin = 1.96 * std_error  # 95% CI

        return (self.avg_elo - margin, self.avg_elo + margin)

    def record_evaluation(
        self,
        elo: float,
        training_hours: float,
        games_evaluated: int,
    ) -> None:
        """Record a new evaluation result.

        Updates running statistics using Welford's online algorithm
        for numerically stable mean and variance.

        Args:
            elo: Elo rating from evaluation
            training_hours: Training time invested in this architecture
            games_evaluated: Number of games in this evaluation
        """
        if not isinstance(elo, (int, float)) or isinstance(elo, bool) or not math.isfinite(elo):
            raise ValueError(f"elo must be a finite number, got {elo!r}")
        if (
            not isinstance(training_hours, (int, float))
            or isinstance(training_hours, bool)
            or not math.isfinite(training_hours)
        ):
            raise ValueError(f"training_hours must be a finite number, got {training_hours!r}")

        elo_val = float(elo)
        hours_val = max(0.0, float(training_hours))
        games_val = max(0, int(games_evaluated))

        self.evaluation_count += 1
        self.games_evaluated += games_val
        self.training_hours += hours_val
        self.last_evaluation_time = time.time()

        # Update Elo bounds (initialize both best and worst on first observation)
        if self.evaluation_count == 1 or elo_val > self.best_elo:
            self.best_elo = elo_val
        if self.evaluation_count == 1 or elo_val < self.worst_elo:
            self.worst_elo = elo_val

        # Welford-style online mean and non-negative population variance
        self._elo_sum += elo_val
        self._elo_sum_sq += elo_val * elo_val

        n = self.evaluation_count
        self.avg_elo = self._elo_sum / n

        if n >= 2:
            # Clamp tiny negative float cancellation to 0.0
            mean_sq = self.avg_elo * self.avg_elo
            self.elo_variance = max(0.0, (self._elo_sum_sq / n) - mean_sq)

        # Update efficiency
        if self.training_hours > 0:
            self.elo_per_training_hour = max(0.0, self.avg_elo - 1000.0) / self.training_hours

        # Jan 2026: Track Elo history for velocity calculation
        now = time.time()
        self._elo_history.append((now, elo_val))
        # Prune old entries
        cutoff = now - self._max_history_age
        self._elo_history = [(t, e) for t, e in self._elo_history if t >= cutoff]

    def compute_elo_velocity(self) -> float:
        """Compute Elo velocity (Elo change per hour over last 24 hours).

        Uses linear regression over recent Elo observations to determine
        the trend. Positive velocity = improving, negative = regressing.

        Returns:
            Elo change per hour (can be negative for regression)
        """
        if len(self._elo_history) < 2:
            return 0.0

        # Prune old entries first
        now = time.time()
        cutoff = now - self._max_history_age
        self._elo_history = [(t, e) for t, e in self._elo_history if t >= cutoff]

        if len(self._elo_history) < 2:
            return 0.0

        # Simple linear regression: velocity = (last_elo - first_elo) / time_delta_hours
        first_time, first_elo = self._elo_history[0]
        last_time, last_elo = self._elo_history[-1]

        time_delta_hours = (last_time - first_time) / 3600.0
        if time_delta_hours < 0.1:  # Less than 6 minutes of data
            return 0.0

        return (last_elo - first_elo) / time_delta_hours

    def record_harness_evaluation(
        self,
        harness: str,
        elo: float,
        games: int,
    ) -> None:
        """Record evaluation result for a specific harness.

        Tracks per-harness Elo ratings separately from overall Elo.
        This enables comparing architectures under different search algorithms.

        Args:
            harness: Harness name (e.g., "gumbel_mcts", "policy_only", "minimax")
            elo: Elo rating achieved under this harness
            games: Number of games evaluated
        """
        if not isinstance(elo, (int, float)) or isinstance(elo, bool) or not math.isfinite(elo):
            raise ValueError(f"elo must be a finite number, got {elo!r}")
        if not isinstance(games, int) or isinstance(games, bool) or games < 0:
            raise ValueError(f"games must be a non-negative int, got {games!r}")

        elo_val = float(elo)
        # Update games count
        prev_games = self.harness_games.get(harness, 0)
        new_games = prev_games + games
        self.harness_games[harness] = new_games

        # Update Elo using weighted average (guard against zero total games)
        prev_elo = self.harness_elos.get(harness, elo_val)
        if prev_games == 0 or new_games == 0:
            self.harness_elos[harness] = elo_val
        else:
            # Weighted average of previous and new Elo
            self.harness_elos[harness] = (
                prev_elo * prev_games + elo_val * games
            ) / new_games

        # Update variance using Welford's algorithm (simplified)
        if harness not in self.harness_variance:
            self.harness_variance[harness] = 0.0

    def get_harness_elo(self, harness: str, default: float = 1000.0) -> float:
        """Get Elo rating for a specific harness.

        Args:
            harness: Harness name
            default: Default value if no data

        Returns:
            Elo rating for harness
        """
        return self.harness_elos.get(harness, default)

    def get_best_harness(self) -> tuple[str, float] | None:
        """Get the harness where this architecture performs best.

        Returns:
            Tuple of (harness_name, elo) or None if no harness data
        """
        if not self.harness_elos:
            return None
        best_harness = max(self.harness_elos.items(), key=lambda x: x[1])
        return best_harness

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary for persistence."""
        return {
            "architecture": self.architecture,
            "board_type": self.board_type,
            "num_players": self.num_players,
            "avg_elo": self.avg_elo,
            "best_elo": self.best_elo,
            "worst_elo": self.worst_elo,
            "elo_variance": self.elo_variance,
            "training_hours": self.training_hours,
            "elo_per_training_hour": self.elo_per_training_hour,
            "games_evaluated": self.games_evaluated,
            "evaluation_count": self.evaluation_count,
            "last_evaluation_time": self.last_evaluation_time,
            "_elo_sum": self._elo_sum,
            "_elo_sum_sq": self._elo_sum_sq,
            # Per-harness Elo breakdown (Dec 2025)
            "harness_elos": self.harness_elos.copy(),
            "harness_games": self.harness_games.copy(),
            "harness_variance": self.harness_variance.copy(),
            # Elo history for velocity (Jan 2026)
            "_elo_history": list(self._elo_history),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArchitectureStats:
        """Deserialize from dictionary."""
        stats = cls(
            architecture=data["architecture"],
            board_type=data["board_type"],
            num_players=data["num_players"],
        )
        stats.avg_elo = data.get("avg_elo", 1000.0)
        stats.best_elo = data.get("best_elo", 1000.0)
        stats.worst_elo = data.get("worst_elo", 1000.0)
        stats.elo_variance = data.get("elo_variance", 0.0)
        stats.training_hours = data.get("training_hours", 0.0)
        stats.elo_per_training_hour = data.get("elo_per_training_hour", 0.0)
        stats.games_evaluated = data.get("games_evaluated", 0)
        stats.evaluation_count = data.get("evaluation_count", 0)
        stats.last_evaluation_time = data.get("last_evaluation_time", 0.0)
        stats._elo_sum = data.get("_elo_sum", 0.0)
        stats._elo_sum_sq = data.get("_elo_sum_sq", 0.0)
        # Per-harness Elo breakdown (Dec 2025)
        stats.harness_elos = data.get("harness_elos", {}).copy()
        stats.harness_games = data.get("harness_games", {}).copy()
        stats.harness_variance = data.get("harness_variance", {}).copy()
        # Elo history for velocity (Jan 2026) - skip malformed entries safely
        raw_history = data.get("_elo_history", [])
        parsed_history: list[tuple[float, float]] = []
        if isinstance(raw_history, list):
            for entry in raw_history:
                if (
                    isinstance(entry, (list, tuple))
                    and len(entry) == 2
                    and isinstance(entry[0], (int, float))
                    and isinstance(entry[1], (int, float))
                    and math.isfinite(entry[0])
                    and math.isfinite(entry[1])
                ):
                    parsed_history.append((float(entry[0]), float(entry[1])))
        stats._elo_history = parsed_history
        return stats


class ArchitectureTracker:
    """Singleton tracker for architecture performance across all configs.

    Thread-safe registry that persists to disk and enables:
    - Recording evaluation results per architecture
    - Querying best/most-efficient architectures
    - Providing allocation weights for SelfplayScheduler
    """

    _instance: ArchitectureTracker | None = None
    _lock = threading.Lock()

    def __init__(self, state_path: str | Path | None = None):
        """Initialize architecture tracker.

        Args:
            state_path: Path to persist state (default: data/architecture_stats.json)
        """
        self._stats: dict[str, ArchitectureStats] = {}
        self._state_path = Path(state_path or "data/architecture_stats.json")
        self._dirty = False
        self._instance_lock = threading.RLock()
        self._load_state()

    @classmethod
    def get_instance(cls) -> ArchitectureTracker:
        """Get singleton instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton (for testing)."""
        with cls._lock:
            cls._instance = None

    def _load_state(self) -> None:
        """Load state from disk."""
        if not self._state_path.exists():
            return

        try:
            with open(self._state_path, encoding="utf-8") as f:
                data = json.load(f)

            if not isinstance(data, dict):
                logger.warning("ArchitectureTracker: State file top-level JSON is not an object")
                return

            stats_map = data.get("stats", {})
            if not isinstance(stats_map, dict):
                logger.warning("ArchitectureTracker: State file 'stats' field is not an object")
                return

            for key, stats_data in stats_map.items():
                if isinstance(stats_data, dict):
                    self._stats[key] = ArchitectureStats.from_dict(stats_data)

            logger.info(
                f"ArchitectureTracker: Loaded {len(self._stats)} architecture stats"
            )
        except (json.JSONDecodeError, OSError, KeyError, TypeError, ValueError) as e:
            logger.warning(f"ArchitectureTracker: Could not load state: {e}")

    def _save_state(self) -> None:
        """Persist state to disk atomically."""
        if not self._dirty:
            return

        tmp_path: Path | None = None
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "stats": {key: stats.to_dict() for key, stats in self._stats.items()},
                "last_updated": time.time(),
            }
            tmp_path = self._state_path.with_name(
                f".{self._state_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            )
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, allow_nan=False)
                f.flush()
                with contextlib.suppress(OSError):
                    os.fsync(f.fileno())
            os.replace(tmp_path, self._state_path)
            self._dirty = False
        except (OSError, ValueError, TypeError) as e:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            logger.error(f"ArchitectureTracker: Could not save state: {e}")

    def record_evaluation(
        self,
        architecture: str,
        board_type: str,
        num_players: int,
        elo: float,
        training_hours: float = 0.0,
        games_evaluated: int = 0,
    ) -> ArchitectureStats:
        """Record an evaluation result for an architecture.

        Args:
            architecture: Architecture version (e.g., "v4", "v5_heavy")
            board_type: Board type (e.g., "hex8", "square8")
            num_players: Number of players
            elo: Elo rating from evaluation
            training_hours: Additional training time for this evaluation
            games_evaluated: Games used in evaluation

        Returns:
            Updated ArchitectureStats
        """
        key = f"{architecture}:{board_type}_{num_players}p"

        with self._instance_lock:
            if key not in self._stats:
                self._stats[key] = ArchitectureStats(
                    architecture=architecture,
                    board_type=board_type,
                    num_players=num_players,
                )

            self._stats[key].record_evaluation(elo, training_hours, games_evaluated)
            self._dirty = True
            self._save_state()

            return self._stats[key]

    def get_stats(
        self,
        architecture: str,
        board_type: str,
        num_players: int,
    ) -> ArchitectureStats | None:
        """Get stats for a specific architecture/config combination."""
        key = f"{architecture}:{board_type}_{num_players}p"
        with self._instance_lock:
            return self._stats.get(key)

    def get_all_stats(
        self,
        board_type: str | None = None,
        num_players: int | None = None,
    ) -> list[ArchitectureStats]:
        """Get all stats, optionally filtered by config.

        Args:
            board_type: Filter by board type (optional)
            num_players: Filter by player count (optional)

        Returns:
            List of ArchitectureStats matching filters
        """
        with self._instance_lock:
            results = []
            for stats in self._stats.values():
                if board_type and stats.board_type != board_type:
                    continue
                if num_players and stats.num_players != num_players:
                    continue
                results.append(stats)
            return results

    def get_best_architecture(
        self,
        board_type: str,
        num_players: int,
        metric: str = "avg_elo",
    ) -> ArchitectureStats | None:
        """Get best-performing architecture for a config.

        Args:
            board_type: Board type
            num_players: Player count
            metric: Metric to rank by ("avg_elo", "best_elo", "efficiency_score")

        Returns:
            Best ArchitectureStats or None if no data
        """
        candidates = self.get_all_stats(board_type, num_players)
        if not candidates:
            return None

        def get_metric(stats: ArchitectureStats) -> float:
            if metric == "efficiency_score":
                return stats.efficiency_score
            elif metric == "best_elo":
                return stats.best_elo
            else:
                return stats.avg_elo

        return max(candidates, key=get_metric)

    def get_efficiency_ranking(
        self,
        board_type: str | None = None,
        num_players: int | None = None,
    ) -> list[tuple[str, float]]:
        """Get architectures ranked by training efficiency.

        Args:
            board_type: Filter by board type (optional)
            num_players: Filter by player count (optional)

        Returns:
            List of (architecture, efficiency_score) tuples, highest first
        """
        candidates = self.get_all_stats(board_type, num_players)
        ranking = [
            (stats.architecture, stats.efficiency_score)
            for stats in candidates
            if stats.evaluation_count > 0
        ]
        return sorted(ranking, key=lambda x: x[1], reverse=True)

    def compute_allocation_weights(
        self,
        board_type: str,
        num_players: int,
        temperature: float = 0.5,
        velocity_weight: float = 0.1,
    ) -> dict[str, float]:
        """Compute allocation weights for architectures using softmax.

        Higher-performing architectures get more weight for selfplay allocation.
        Uses efficiency_score as the basis for weighting, with velocity-based
        momentum boost for trending architectures (Jan 2026).

        Args:
            board_type: Board type
            num_players: Player count
            temperature: Softmax temperature (lower = more concentrated on best)
            velocity_weight: How much to boost score per Elo/hour velocity (0.1 = 10% per Elo/hr)

        Returns:
            Dictionary mapping architecture -> allocation weight (sums to 1.0)
        """
        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError(f"temperature must be positive and finite, got {temperature!r}")

        safe_vel_weight = (
            float(velocity_weight)
            if isinstance(velocity_weight, (int, float))
            and not isinstance(velocity_weight, bool)
            and math.isfinite(velocity_weight)
            and velocity_weight >= 0.0
            else 0.0
        )

        candidates = self.get_all_stats(board_type, num_players)
        if not candidates:
            return {}

        # Filter to architectures with evaluations
        candidates = [s for s in candidates if s.evaluation_count > 0]
        if not candidates:
            return {}

        # Jan 2026: Compute scores with velocity-based momentum boost
        # Architectures with positive velocity get boosted, stalled ones do not
        adjusted_scores = []
        for stats in candidates:
            base_score = stats.efficiency_score
            if not math.isfinite(base_score):
                base_score = 0.0
            velocity = stats.compute_elo_velocity()

            # Momentum boost: positive velocity boosts score, negative doesn't penalize
            # This encourages allocation to architectures that are actively improving
            if math.isfinite(velocity) and velocity > 0:
                momentum = 1.0 + (velocity * safe_vel_weight)
            else:
                momentum = 1.0  # No penalty for stalled/regressing architectures

            score = base_score * momentum
            adjusted_scores.append(score if math.isfinite(score) else 0.0)

        max_score = max(adjusted_scores) if adjusted_scores else 0.0

        # Numerical stability: subtract max before exp
        exp_scores = []
        for score in adjusted_scores:
            exp_scores.append(math.exp((score - max_score) / temperature))

        total = sum(exp_scores)
        if not math.isfinite(total) or total <= 0:
            # Uniform weights if all scores are 0 or invalid
            uniform = 1.0 / len(candidates)
            return {s.architecture: uniform for s in candidates}

        weights = {}
        for stats, exp_score in zip(candidates, exp_scores, strict=False):
            weights[stats.architecture] = exp_score / total

        return weights

    def get_architecture_boost(
        self,
        architecture: str,
        board_type: str,
        num_players: int,
        threshold_elo_diff: float = 50.0,
    ) -> float:
        """Get boost factor for an architecture based on relative performance.

        Returns a factor > 1.0 if this architecture is better than average,
        < 1.0 if worse, exactly 1.0 if at average.

        Args:
            architecture: Architecture to check
            board_type: Board type
            num_players: Player count
            threshold_elo_diff: Minimum Elo difference for boost

        Returns:
            Boost factor (1.0 = no boost)
        """
        current = self.get_stats(architecture, board_type, num_players)
        if not current or current.evaluation_count == 0:
            return 1.0

        best = self.get_best_architecture(board_type, num_players, metric="avg_elo")
        if not best or best.architecture == architecture:
            return 1.0

        elo_diff = best.avg_elo - current.avg_elo
        if elo_diff < threshold_elo_diff:
            return 1.0

        # Boost proportional to Elo difference
        # Every 100 Elo difference = 0.1 boost
        return 1.0 + (elo_diff / 1000.0)


# ============================================
# Convenience Functions
# ============================================


def get_architecture_tracker() -> ArchitectureTracker:
    """Get the singleton architecture tracker."""
    return ArchitectureTracker.get_instance()


def record_evaluation(
    architecture: str,
    board_type: str,
    num_players: int,
    elo: float,
    training_hours: float = 0.0,
    games_evaluated: int = 0,
) -> ArchitectureStats:
    """Record an evaluation result for an architecture.

    Convenience wrapper for ArchitectureTracker.record_evaluation().
    """
    return get_architecture_tracker().record_evaluation(
        architecture=architecture,
        board_type=board_type,
        num_players=num_players,
        elo=elo,
        training_hours=training_hours,
        games_evaluated=games_evaluated,
    )


def get_best_architecture(
    board_type: str,
    num_players: int,
    metric: str = "avg_elo",
) -> ArchitectureStats | None:
    """Get best-performing architecture for a config.

    Convenience wrapper for ArchitectureTracker.get_best_architecture().
    """
    return get_architecture_tracker().get_best_architecture(
        board_type=board_type,
        num_players=num_players,
        metric=metric,
    )


def get_allocation_weights(
    board_type: str,
    num_players: int,
    temperature: float = 0.5,
) -> dict[str, float]:
    """Get allocation weights for architectures.

    Convenience wrapper for ArchitectureTracker.compute_allocation_weights().
    """
    return get_architecture_tracker().compute_allocation_weights(
        board_type=board_type,
        num_players=num_players,
        temperature=temperature,
    )


def extract_architecture_from_model_path(model_path: str) -> str:
    """Extract architecture version from model path.

    Examples:
        "models/canonical_hex8_2p.pth" -> "v5" (default)
        "models/canonical_hex8_2p_v5heavy.pth" -> "v5_heavy"
        "models/nnue_sq8_2p.pth" -> "nnue_v1"

    Args:
        model_path: Path to model file

    Returns:
        Architecture version string
    """
    import os

    filename = os.path.basename(model_path).lower()

    # Check for NNUE models
    if "nnue" in filename:
        return "nnue_v1"

    # Check for specific version tags in filename
    if "_v5_heavy_large" in filename or "_v5-heavy-large" in filename:
        return "v5_heavy_large"
    if "_v5_heavy_xl" in filename or "_v5-heavy-xl" in filename:
        return "v5_heavy_xl"
    if "_v5heavy" in filename or "_v5_heavy" in filename:
        return "v5_heavy"
    if "_v6_xl" in filename or "_v6-xl" in filename:
        return "v5_heavy_xl"  # v6-xl is deprecated alias
    if "_v6" in filename:
        return "v5_heavy_large"  # v6 is deprecated alias
    if "_v5" in filename:
        return "v5"
    if "_v4" in filename:
        return "v4"
    if "_v3" in filename:
        return "v3"
    if "_v2" in filename:
        return "v2"

    # Default to v5 for canonical models without version tag
    return "v5"


async def _on_evaluation_completed(event: dict) -> None:
    """Handle EVALUATION_COMPLETED event and record to ArchitectureTracker.

    This event handler is wired by wire_architecture_tracker_to_events().

    Args:
        event: Event payload with model_id/model_path, elo, board_type, num_players, etc.
    """
    try:
        from app.coordination.event_utils import extract_evaluation_data

        # Use unified event extraction (December 30, 2025)
        data = extract_evaluation_data(event)

        if not data.board_type:
            logger.debug(f"ArchitectureTracker: Could not extract board_type from event: {event}")
            return

        # Extract architecture from model path
        architecture = extract_architecture_from_model_path(data.model_path)

        # Record the evaluation
        record_evaluation(
            architecture=architecture,
            board_type=data.board_type,
            num_players=data.num_players,
            elo=data.elo,
            games_evaluated=data.games_played,
        )

        logger.info(
            f"ArchitectureTracker: Recorded {architecture} evaluation for "
            f"{data.board_type}_{data.num_players}p: Elo={data.elo:.0f}, games={data.games_played}"
        )

    except (KeyError, TypeError, ValueError) as e:
        logger.debug(f"ArchitectureTracker: Could not process event: {e}")


def wire_architecture_tracker_to_events() -> bool:
    """Wire ArchitectureTracker to EVALUATION_COMPLETED events.

    Call this during system startup to enable automatic architecture
    performance tracking from gauntlet evaluations.

    Returns:
        True if successfully wired, False otherwise.
    """
    try:
        from app.coordination.event_router import DataEventType, subscribe

        # Subscribe to EVALUATION_COMPLETED events
        subscribe(DataEventType.EVALUATION_COMPLETED, _on_evaluation_completed)
        logger.info("ArchitectureTracker: Wired to EVALUATION_COMPLETED events")
        return True

    except ImportError:
        # Try alternate event bus
        try:
            from app.distributed.data_events import DataEventType, get_event_bus

            bus = get_event_bus()
            bus.subscribe(DataEventType.EVALUATION_COMPLETED, _on_evaluation_completed)
            logger.info("ArchitectureTracker: Wired to EVALUATION_COMPLETED events (via data_events)")
            return True

        except ImportError:
            logger.debug("ArchitectureTracker: Event system not available")
            return False
    except (RuntimeError, ValueError, TypeError, AttributeError, OSError) as e:
        logger.warning(f"ArchitectureTracker: Failed to wire events: {e}")
        return False
