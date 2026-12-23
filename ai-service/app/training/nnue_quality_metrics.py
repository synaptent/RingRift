"""NNUE Quality Metrics for RingRift Training Pipeline.

.. deprecated:: Dec 2025
    This module is deprecated and will be consolidated into app.quality by Q2 2026.

    **Migration Guide:**
    - For game quality scoring: Use ``app.quality.GameQualityScorer`` which provides
      comprehensive quality metrics with configurable weights.
    - For phase-specific analysis: Use ``app.quality.scorers.game_scorer.GameQualityScorer``
      which includes phase balance scoring.
    - For dataset quality: Use ``app.quality.validators.NpzValidator`` for NPZ validation
      and ``app.quality.validators.DatabaseValidator`` for database validation.

    **Backward Compatibility:**
    This module will continue to work until Q2 2026. A deprecation warning is emitted
    on import to help track migration progress.

This module provides quality metrics for evaluating NNUE model performance
beyond simple loss values. These metrics help diagnose model weaknesses
and training data issues.

Key metrics:
- Phase-specific loss: Separate loss for early/mid/late game positions
- Win prediction accuracy: How often value sign matches actual outcome
- Calibration: Correlation between predicted values and actual win rates
- Move distribution: Statistics on training data phase coverage

Usage:
    from app.training.nnue_quality_metrics import NNUEQualityMetrics

    metrics = NNUEQualityMetrics()

    # During training
    for features, values, move_numbers in dataloader:
        preds = model(features)
        metrics.update(preds, values, move_numbers)

    # After epoch
    report = metrics.compute()
    print(report)
    metrics.reset()
"""

from __future__ import annotations

import logging
import warnings
from contextlib import closing
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Emit deprecation warning on import
warnings.warn(
    "app.training.nnue_quality_metrics is deprecated and will be consolidated into "
    "app.quality by Q2 2026. Use app.quality.GameQualityScorer for game quality scoring "
    "and app.quality.validators for data validation.",
    DeprecationWarning,
    stacklevel=2,
)

logger = logging.getLogger(__name__)


@dataclass
class PhaseConfig:
    """Configuration for game phase boundaries."""
    early_end: int = 40  # Moves 0-39 are early game
    mid_end: int = 80    # Moves 40-79 are mid game
    # Moves 80+ are late game

    def __post_init__(self) -> None:
        if self.early_end < 0:
            raise ValueError(f"early_end must be >= 0, got {self.early_end}")
        if self.mid_end < self.early_end:
            raise ValueError(
                f"mid_end ({self.mid_end}) must be >= early_end ({self.early_end})"
            )


@dataclass
class NNUEMetricsReport:
    """Report containing all NNUE quality metrics."""
    # Overall metrics
    total_samples: int = 0
    overall_loss: float = 0.0
    overall_accuracy: float = 0.0  # % where sign(pred) == sign(target)

    # Phase-specific metrics
    early_loss: float = 0.0
    early_accuracy: float = 0.0
    early_count: int = 0

    mid_loss: float = 0.0
    mid_accuracy: float = 0.0
    mid_count: int = 0

    late_loss: float = 0.0
    late_accuracy: float = 0.0
    late_count: int = 0

    # Calibration metrics
    calibration_error: float = 0.0  # Mean absolute difference between pred and actual win rate

    # Distribution stats
    phase_balance: dict[str, float] = field(default_factory=dict)
    value_histogram: dict[str, int] = field(default_factory=dict)
    phase_config: PhaseConfig = field(default_factory=PhaseConfig)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "total_samples": self.total_samples,
            "overall/loss": self.overall_loss,
            "overall/accuracy": self.overall_accuracy,
            "early/loss": self.early_loss,
            "early/accuracy": self.early_accuracy,
            "early/count": self.early_count,
            "mid/loss": self.mid_loss,
            "mid/accuracy": self.mid_accuracy,
            "mid/count": self.mid_count,
            "late/loss": self.late_loss,
            "late/accuracy": self.late_accuracy,
            "late/count": self.late_count,
            "calibration_error": self.calibration_error,
            "phase_balance": self.phase_balance,
            "value_histogram": dict(self.value_histogram),
        }

    def summary_string(self) -> str:
        """Human-readable summary."""
        early_end = self.phase_config.early_end
        mid_end = self.phase_config.mid_end
        early_label = f"0-{early_end - 1}" if early_end > 0 else "<0"
        mid_label = f"{early_end}-{mid_end - 1}" if mid_end > early_end else "empty"
        late_label = f"{mid_end}+"
        lines = [
            "=" * 60,
            "NNUE Quality Metrics Report",
            "=" * 60,
            f"Total samples: {self.total_samples:,}",
            f"Overall loss: {self.overall_loss:.4f}",
            f"Overall accuracy: {self.overall_accuracy:.1%}",
            "",
            "Phase Breakdown:",
            f"  Early ({early_label}):  loss={self.early_loss:.4f}, acc={self.early_accuracy:.1%}, n={self.early_count:,} ({self.phase_balance.get('early', 0):.1%})",
            f"  Mid ({mid_label}):   loss={self.mid_loss:.4f}, acc={self.mid_accuracy:.1%}, n={self.mid_count:,} ({self.phase_balance.get('mid', 0):.1%})",
            f"  Late ({late_label}):    loss={self.late_loss:.4f}, acc={self.late_accuracy:.1%}, n={self.late_count:,} ({self.phase_balance.get('late', 0):.1%})",
            "",
            f"Calibration error: {self.calibration_error:.4f}",
            "=" * 60,
        ]
        return "\n".join(lines)


class NNUEQualityMetrics:
    """Tracks quality metrics during NNUE training.

    This class accumulates predictions and targets during training,
    then computes comprehensive quality metrics at the end of each epoch.
    """

    def __init__(self, phase_config: PhaseConfig | None = None):
        """Initialize metrics tracker.

        Args:
            phase_config: Configuration for game phase boundaries
        """
        self.phase_config = phase_config or PhaseConfig()
        self.reset()

    def reset(self) -> None:
        """Reset all accumulated metrics."""
        # Accumulated data
        self._predictions: list[float] = []
        self._targets: list[float] = []
        self._move_numbers: list[int] = []
        self._losses: list[float] = []

    def update(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        move_numbers: np.ndarray | None = None,
        losses: np.ndarray | None = None,
    ) -> None:
        """Update metrics with a batch of predictions.

        Args:
            predictions: Model predictions (value estimates)
            targets: Ground truth values (+1 win, -1 loss, 0 draw)
            move_numbers: Move numbers for each sample (for phase analysis)
            losses: Per-sample losses (optional, will compute MSE if not provided)
        """
        # Flatten if needed (accept numpy arrays, lists, or scalars)
        preds = np.asarray(predictions, dtype=np.float64).reshape(-1)
        targs = np.asarray(targets, dtype=np.float64).reshape(-1)
        if len(preds) != len(targs):
            raise ValueError(
                f"predictions length ({len(preds)}) must match targets length ({len(targs)})"
            )
        if len(preds) == 0:
            return

        # Validate move_numbers before mutating accumulated state
        if move_numbers is not None:
            moves = np.asarray(move_numbers, dtype=np.float64).reshape(-1)
            if len(moves) != len(preds):
                raise ValueError(
                    f"move_numbers length ({len(moves)}) must match predictions length ({len(preds)})"
                )
            move_values = moves.tolist()
        else:
            # Default to late game based on configured phase boundaries
            move_values = [self.phase_config.mid_end] * len(preds)

        # Validate losses before mutating accumulated state
        if losses is not None:
            batch_losses = np.asarray(losses, dtype=np.float64).reshape(-1)
            if len(batch_losses) != len(preds):
                raise ValueError(
                    f"losses length ({len(batch_losses)}) must match predictions length ({len(preds)})"
                )
        else:
            # Compute MSE
            batch_losses = (preds - targs) ** 2

        self._predictions.extend(preds.tolist())
        self._targets.extend(targs.tolist())
        self._move_numbers.extend(move_values)
        self._losses.extend(batch_losses.tolist())

    def update_from_torch(
        self,
        predictions,  # torch.Tensor
        targets,  # torch.Tensor
        move_numbers=None,  # Optional torch.Tensor
        losses=None,  # Optional torch.Tensor
    ) -> None:
        """Update metrics from PyTorch tensors.

        Convenience method that handles detach/cpu/numpy conversion.
        """
        def _to_numpy(value: Any) -> np.ndarray:
            if hasattr(value, "detach"):
                tensor = value.detach().cpu()
                if hasattr(tensor, "float") and getattr(tensor, "is_floating_point", lambda: False)():
                    tensor = tensor.float()
                return tensor.numpy()
            return np.asarray(value)

        preds = _to_numpy(predictions)
        targs = _to_numpy(targets)
        moves = _to_numpy(move_numbers) if move_numbers is not None else None
        loss_arr = _to_numpy(losses) if losses is not None else None

        self.update(preds, targs, moves, loss_arr)

    def compute(self) -> NNUEMetricsReport:
        """Compute all quality metrics from accumulated data.

        Returns:
            NNUEMetricsReport with all computed metrics
        """
        if not self._predictions:
            return NNUEMetricsReport(phase_config=self.phase_config)

        preds = np.asarray(self._predictions, dtype=np.float64)
        targets = np.asarray(self._targets, dtype=np.float64)
        moves = np.asarray(self._move_numbers, dtype=np.float64)
        losses = np.asarray(self._losses, dtype=np.float64)

        # Drop any non-finite samples so NaN/Inf cannot poison epoch metrics
        finite_mask = (
            np.isfinite(preds)
            & np.isfinite(targets)
            & np.isfinite(moves)
            & np.isfinite(losses)
        )
        dropped = int(finite_mask.size - np.count_nonzero(finite_mask))
        if dropped:
            logger.warning(f"Ignoring {dropped} of {finite_mask.size} non-finite NNUE quality samples")
        if not np.any(finite_mask):
            return NNUEMetricsReport(phase_config=self.phase_config)

        preds = preds[finite_mask]
        targets = targets[finite_mask]
        moves = moves[finite_mask]
        losses = losses[finite_mask]

        report = NNUEMetricsReport(phase_config=self.phase_config)
        report.total_samples = len(preds)

        # Overall metrics
        report.overall_loss = float(np.mean(losses))
        report.overall_accuracy = self._compute_sign_accuracy(preds, targets)

        # Phase-specific metrics
        early_mask = moves < self.phase_config.early_end
        mid_mask = (moves >= self.phase_config.early_end) & (moves < self.phase_config.mid_end)
        late_mask = moves >= self.phase_config.mid_end

        # Early phase
        if np.any(early_mask):
            report.early_loss = float(np.mean(losses[early_mask]))
            report.early_accuracy = self._compute_sign_accuracy(
                preds[early_mask], targets[early_mask]
            )
            report.early_count = int(np.sum(early_mask))

        # Mid phase
        if np.any(mid_mask):
            report.mid_loss = float(np.mean(losses[mid_mask]))
            report.mid_accuracy = self._compute_sign_accuracy(
                preds[mid_mask], targets[mid_mask]
            )
            report.mid_count = int(np.sum(mid_mask))

        # Late phase
        if np.any(late_mask):
            report.late_loss = float(np.mean(losses[late_mask]))
            report.late_accuracy = self._compute_sign_accuracy(
                preds[late_mask], targets[late_mask]
            )
            report.late_count = int(np.sum(late_mask))

        # Phase balance
        total = len(preds)
        report.phase_balance = {
            "early": report.early_count / total if total > 0 else 0.0,
            "mid": report.mid_count / total if total > 0 else 0.0,
            "late": report.late_count / total if total > 0 else 0.0,
        }

        # Calibration error
        report.calibration_error = self._compute_calibration_error(preds, targets)

        # Value histogram
        report.value_histogram = self._compute_value_histogram(targets)

        return report

    def _compute_sign_accuracy(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
    ) -> float:
        """Compute accuracy of predicting win/loss direction.

        Returns fraction where sign(pred) == sign(target).
        Draws (target=0) are counted as correct if |pred| < 0.5.
        """
        if len(predictions) == 0:
            return 0.0

        valid = 0
        correct = 0
        for pred, target in zip(predictions, targets, strict=False):
            if not (np.isfinite(pred) and np.isfinite(target)):
                continue
            valid += 1
            if target > 0:
                # Win - prediction should be positive
                if pred > 0:
                    correct += 1
            elif target < 0:
                # Loss - prediction should be negative
                if pred < 0:
                    correct += 1
            else:
                # Draw - prediction should be near zero
                if abs(pred) < 0.5:
                    correct += 1

        return correct / valid if valid > 0 else 0.0

    def _compute_calibration_error(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        n_bins: int = 10,
    ) -> float:
        """Compute calibration error using binning.

        Bins predictions by value and compares mean prediction in each bin
        to actual win rate in that bin.
        """
        if n_bins < 1:
            raise ValueError(f"n_bins must be >= 1, got {n_bins}")

        finite = np.isfinite(predictions) & np.isfinite(targets)
        preds = predictions[finite]
        targs = targets[finite]
        if len(preds) < n_bins:
            return 0.0

        # Normalize predictions to [0, 1] range (0.5 = draw), clamping out-of-range values
        norm_preds = np.clip((preds + 1.0) / 2.0, 0.0, 1.0)  # [-1, 1] -> [0, 1]
        norm_targets = np.clip((targs + 1.0) / 2.0, 0.0, 1.0)

        # Bin predictions (final bin includes the upper boundary 1.0)
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        errors = []

        for i in range(n_bins):
            if i == n_bins - 1:
                mask = (norm_preds >= bin_edges[i]) & (norm_preds <= bin_edges[i + 1])
            else:
                mask = (norm_preds >= bin_edges[i]) & (norm_preds < bin_edges[i + 1])
            if np.sum(mask) > 0:
                mean_pred = np.mean(norm_preds[mask])
                mean_actual = np.mean(norm_targets[mask])
                errors.append(abs(mean_pred - mean_actual))

        return float(np.mean(errors)) if errors else 0.0

    def _compute_value_histogram(
        self,
        targets: np.ndarray,
    ) -> dict[str, int]:
        """Compute histogram of target values."""
        wins = int(np.sum(targets > 0))
        losses = int(np.sum(targets < 0))
        draws = int(np.sum(targets == 0))
        return {"wins": wins, "losses": losses, "draws": draws}


def log_nnue_metrics(
    metrics_logger,  # MetricsLogger instance
    report: NNUEMetricsReport,
    step: int,
    prefix: str = "nnue",
) -> None:
    """Log NNUE quality metrics to the training logger.

    Args:
        metrics_logger: MetricsLogger instance
        report: Computed metrics report
        step: Training step/epoch
        prefix: Prefix for metric names
    """
    # Log scalars
    metrics_logger.log_scalar(f"{prefix}/overall_loss", report.overall_loss, step)
    metrics_logger.log_scalar(f"{prefix}/overall_accuracy", report.overall_accuracy, step)

    # Phase-specific
    metrics_logger.log_scalars(f"{prefix}/loss_by_phase", {
        "early": report.early_loss,
        "mid": report.mid_loss,
        "late": report.late_loss,
    }, step)

    metrics_logger.log_scalars(f"{prefix}/accuracy_by_phase", {
        "early": report.early_accuracy,
        "mid": report.mid_accuracy,
        "late": report.late_accuracy,
    }, step)

    # Data balance
    metrics_logger.log_scalars(f"{prefix}/phase_balance", report.phase_balance, step)

    # Calibration
    metrics_logger.log_scalar(f"{prefix}/calibration_error", report.calibration_error, step)


def analyze_dataset_quality(
    db_path: str,
    board_type: str = "square8",
    num_players: int = 2,
) -> dict[str, Any]:
    """Analyze the quality and balance of an NNUE training dataset.

    Args:
        db_path: Path to SQLite game database
        board_type: Board type string
        num_players: Number of players

    Returns:
        Dictionary with dataset statistics
    """
    import sqlite3

    with closing(sqlite3.connect(db_path)) as conn:
        cursor = conn.cursor()

        # Count snapshots by move number range
        cursor.execute("""
        SELECT
            COALESCE(SUM(CASE WHEN s.move_number < 40 THEN 1 ELSE 0 END), 0) as early,
            COALESCE(SUM(CASE WHEN s.move_number >= 40 AND s.move_number < 80 THEN 1 ELSE 0 END), 0) as mid,
            COALESCE(SUM(CASE WHEN s.move_number >= 80 THEN 1 ELSE 0 END), 0) as late,
            COUNT(*) as total
        FROM games g
        JOIN game_state_snapshots s ON g.game_id = s.game_id
        WHERE g.game_status = 'completed'
          AND g.winner IS NOT NULL
          AND g.board_type = ?
          AND g.num_players = ?
        """, (board_type.lower(), num_players))

        row = cursor.fetchone()
        if row:
            early = int(row[0] or 0)
            mid = int(row[1] or 0)
            late = int(row[2] or 0)
            total = int(row[3] or 0)
        else:
            early = mid = late = total = 0

        # Count outcomes
        cursor.execute("""
            SELECT winner, COUNT(*)
            FROM games
            WHERE game_status = 'completed'
              AND board_type = ?
              AND num_players = ?
            GROUP BY winner
        """, (board_type.lower(), num_players))

        winner_dist = {str(r[0]): r[1] for r in cursor.fetchall()}

        # Average game length
        cursor.execute("""
            SELECT AVG(total_moves), MIN(total_moves), MAX(total_moves)
            FROM games
            WHERE game_status = 'completed'
              AND board_type = ?
              AND num_players = ?
        """, (board_type.lower(), num_players))

        length_row = cursor.fetchone()
        avg_moves, min_moves, max_moves = length_row if length_row else (None, None, None)

    return {
        "total_snapshots": total,
        "phase_distribution": {
            "early": early,
            "mid": mid,
            "late": late,
        },
        "phase_percentages": {
            "early": early / total * 100 if total > 0 else 0,
            "mid": mid / total * 100 if total > 0 else 0,
            "late": late / total * 100 if total > 0 else 0,
        },
        "winner_distribution": winner_dist,
        "game_length": {
            "avg": avg_moves,
            "min": min_moves,
            "max": max_moves,
        },
        "quality_warnings": _generate_quality_warnings(early, mid, late, total),
    }


def _generate_quality_warnings(
    early: int,
    mid: int,
    late: int,
    total: int,
) -> list[str]:
    """Generate warnings about dataset quality issues."""
    warnings = []

    if total == 0:
        return ["No training samples found"]

    early_pct = early / total * 100
    mid_pct = mid / total * 100
    late_pct = late / total * 100

    # Check phase balance
    if early_pct < 10:
        warnings.append(f"Early game underrepresented ({early_pct:.1f}% < 10%)")
    if mid_pct < 20:
        warnings.append(f"Mid game underrepresented ({mid_pct:.1f}% < 20%)")
    if late_pct > 70:
        warnings.append(f"Late game overrepresented ({late_pct:.1f}% > 70%)")

    # Check absolute counts
    if early < 1000:
        warnings.append(f"Very few early game samples ({early:,} < 1000)")
    if mid < 5000:
        warnings.append(f"Few mid game samples ({mid:,} < 5000)")

    return warnings


if __name__ == "__main__":
    # Test the module
    import argparse

    parser = argparse.ArgumentParser(description="Analyze NNUE training data quality")
    parser.add_argument("db_path", help="Path to game database")
    parser.add_argument("--board", default="square8", help="Board type")
    parser.add_argument("--players", type=int, default=2, help="Number of players")
    args = parser.parse_args()

    analysis = analyze_dataset_quality(args.db_path, args.board, args.players)

    print("\n" + "=" * 60)
    print("NNUE Training Data Quality Analysis")
    print("=" * 60)
    print(f"\nTotal snapshots: {analysis['total_snapshots']:,}")
    print("\nPhase Distribution:")
    for phase, count in analysis['phase_distribution'].items():
        pct = analysis['phase_percentages'][phase]
        print(f"  {phase.capitalize()}: {count:,} ({pct:.1f}%)")

    avg_len = analysis["game_length"]["avg"]
    avg_str = f"{avg_len:.1f}" if avg_len is not None else "N/A"
    print(f"\nGame Length: avg={avg_str}, "
          f"min={analysis['game_length']['min']}, max={analysis['game_length']['max']}")

    print("\nWinner Distribution:", analysis['winner_distribution'])

    if analysis['quality_warnings']:
        print("\nWarnings:")
        for w in analysis['quality_warnings']:
            print(f"  - {w}")
    else:
        print("\nNo quality warnings.")
    print("=" * 60)
