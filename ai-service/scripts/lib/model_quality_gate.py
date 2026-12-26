"""Model Quality Gate — behavioral diversity and value head health checks.

Runs during evaluation games in the minimal AlphaZero loop to detect mode
collapse, dead/biased value heads, and narrow move selection.  Produces a
PASS/WARN/CRITICAL verdict that can block promotion of degenerate candidates.

Usage from minimal_alphazero_loop.py:
    from scripts.lib.model_quality_gate import (
        QualityGateTracker, check_model_quality,
    )

    tracker = QualityGateTracker()
    tracker.set_selfplay_baseline({1: sp["p1_wins"], 2: sp["p2_wins"]})
    # inside each eval game, after every move by the candidate:
    tracker.record_move(game_idx, move_number, move, legal_moves, root_value)
    # after all games:
    verdict = check_model_quality(tracker)
    if verdict.critical:
        promoted = False
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional

from scipy.stats import chisquare

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class QualityGateVerdict:
    """Aggregated quality gate result."""

    passed: bool = True
    critical: bool = False
    warnings: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)

    @property
    def summary(self) -> str:
        parts: list[str] = []
        if self.critical:
            parts.append("CRITICAL")
        for w in self.warnings:
            parts.append(w)
        return "; ".join(parts) if parts else "quality gate passed"


# ---------------------------------------------------------------------------
# Move key helper
# ---------------------------------------------------------------------------

def _move_key(move: object) -> str:
    """Convert a Move object to a short string key for deduplication.

    Works with any object that has .type, .from_pos, .to attributes
    (matching the RingRift Move pydantic model).
    """
    mtype = getattr(move, "type", None)
    key = mtype.value if hasattr(mtype, "value") else str(mtype)
    from_pos = getattr(move, "from_pos", None)
    if from_pos is not None:
        key += f"_{getattr(from_pos, 'x', '?')},{getattr(from_pos, 'y', '?')}"
    to_pos = getattr(move, "to", None)
    if to_pos is not None:
        key += f"_{getattr(to_pos, 'x', '?')},{getattr(to_pos, 'y', '?')}"
    return key


# ---------------------------------------------------------------------------
# 1. Behavioral Diversity Tracker
# ---------------------------------------------------------------------------

OPENING_LENGTH = 5
MODE_COLLAPSE_THRESHOLD = 0.80
MIN_OPENINGS_FOR_COLLAPSE_CHECK = 10
MIN_OPENING_SAMPLE_COVERAGE = 0.80
LOW_DIVERSITY_THRESHOLD = 0.10


class QualityGateTracker:
    """Accumulates move and value data across evaluation games.

    Lightweight — adds negligible overhead per move (just dict/set updates).
    """

    def __init__(self) -> None:
        # Opening sequences: game_idx -> list of move keys for first N moves
        self._openings: dict[int, list[str]] = {}
        # All unique moves chosen by the candidate across all games
        self._unique_moves_chosen: set[str] = set()
        # All unique legal moves seen across all games
        self._unique_legal_moves_seen: set[str] = set()
        # Value head outputs
        self._values: list[float] = []
        self._nonfinite_value_samples: int = 0
        self._game_count: int = 0
        # Per-seat outcome tracking: seat (1..num_players) -> wins/games by candidate
        # when it played that seat.  Used to detect structural seat-fairness bugs
        # in multiplayer evaluation (e.g. the square8_3p 20-30% WR pattern where
        # the candidate consistently plays a disadvantaged seat).
        self._seat_wins: dict[int, int] = {}
        self._seat_games: dict[int, int] = {}
        # The same iteration's selfplay per-seat wins. This is the empirical
        # null for natural seat asymmetry on the current board/config.
        self._selfplay_seat_wins: dict[int, int] = {}
        self._move_tracking_complete = True
        self._move_tracking_partial_reason: str | None = None

    def mark_move_tracking_partial(self, reason: str) -> None:
        """Record that move/value samples cover only part of the eval."""
        self._move_tracking_complete = False
        self._move_tracking_partial_reason = reason

    def to_checkpoint(self) -> dict[str, Any]:
        """Serialize tracker state for staged-eval resume checkpoints."""
        return {
            "schema_version": 1,
            "openings": {str(k): list(v) for k, v in self._openings.items()},
            "unique_moves_chosen": sorted(self._unique_moves_chosen),
            "unique_legal_moves_seen": sorted(self._unique_legal_moves_seen),
            "values": list(self._values),
            "nonfinite_value_samples": self._nonfinite_value_samples,
            "game_count": self._game_count,
            "seat_wins": {str(k): v for k, v in self._seat_wins.items()},
            "seat_games": {str(k): v for k, v in self._seat_games.items()},
            "selfplay_seat_wins": {
                str(k): v for k, v in self._selfplay_seat_wins.items()
            },
            "move_tracking_complete": self._move_tracking_complete,
            "move_tracking_partial_reason": self._move_tracking_partial_reason,
        }

    def load_checkpoint(self, state: dict[str, Any]) -> None:
        """Restore tracker state saved by :meth:`to_checkpoint`."""
        if not isinstance(state, dict):
            raise ValueError("quality tracker checkpoint must be a dict")

        openings: dict[int, list[str]] = {}
        raw_openings = state.get("openings", {})
        if isinstance(raw_openings, dict):
            for raw_idx, raw_seq in raw_openings.items():
                try:
                    game_idx = int(raw_idx)
                except (TypeError, ValueError):
                    continue
                if isinstance(raw_seq, list):
                    openings[game_idx] = [str(item) for item in raw_seq]

        def _string_set(raw: Any) -> set[str]:
            if not isinstance(raw, list):
                return set()
            return {str(item) for item in raw}

        def _int_map(raw: Any) -> dict[int, int]:
            result: dict[int, int] = {}
            if not isinstance(raw, dict):
                return result
            for raw_key, raw_value in raw.items():
                try:
                    key = int(raw_key)
                    value = int(raw_value)
                except (TypeError, ValueError):
                    continue
                result[key] = value
            return result

        values: list[float] = []
        raw_values = state.get("values", [])
        if isinstance(raw_values, list):
            for raw_value in raw_values:
                try:
                    value = float(raw_value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    values.append(value)

        self._openings = openings
        self._unique_moves_chosen = _string_set(state.get("unique_moves_chosen", []))
        self._unique_legal_moves_seen = _string_set(
            state.get("unique_legal_moves_seen", [])
        )
        self._values = values
        try:
            self._nonfinite_value_samples = int(
                state.get("nonfinite_value_samples", 0)
            )
        except (TypeError, ValueError):
            self._nonfinite_value_samples = 0
        try:
            self._game_count = int(state.get("game_count", 0))
        except (TypeError, ValueError):
            self._game_count = 0
        self._seat_wins = _int_map(state.get("seat_wins", {}))
        self._seat_games = _int_map(state.get("seat_games", {}))
        self._selfplay_seat_wins = _int_map(state.get("selfplay_seat_wins", {}))
        self._move_tracking_complete = bool(
            state.get("move_tracking_complete", True)
        )
        reason = state.get("move_tracking_partial_reason")
        self._move_tracking_partial_reason = str(reason) if reason else None

    def record_move(
        self,
        game_idx: int,
        move_number: int,
        move: object,
        legal_moves: list,
        root_value: Optional[float] = None,
    ) -> None:
        """Record a single move made by the candidate model.

        Args:
            game_idx: Which evaluation game this move belongs to.
            move_number: 0-based move number within the game.
            move: The Move object chosen by the candidate.
            legal_moves: All legal moves at this position.
            root_value: Value head output at the root (if available).
        """
        mk = _move_key(move)

        # Track opening sequence
        if move_number < OPENING_LENGTH:
            self._openings.setdefault(game_idx, []).append(mk)

        # Track move diversity
        self._unique_moves_chosen.add(mk)
        for lm in legal_moves:
            self._unique_legal_moves_seen.add(_move_key(lm))

        # Track value head output
        if root_value is not None:
            try:
                value = float(root_value)
            except (TypeError, ValueError):
                self._nonfinite_value_samples += 1
            else:
                if math.isfinite(value):
                    self._values.append(value)
                else:
                    self._nonfinite_value_samples += 1

        # Auto-track game count from game_idx (finish_game is optional)
        self._game_count = max(self._game_count, game_idx + 1)

    def finish_game(self, game_idx: int) -> None:
        """Mark a game as finished (for game counting).

        Optional: game count is also auto-tracked by record_move.
        """
        self._game_count = max(self._game_count, game_idx + 1)

    def record_game_outcome(
        self,
        game_idx: int,
        candidate_seat: int,
        candidate_won: bool,
    ) -> None:
        """Record which seat the candidate played and whether it won.

        Args:
            game_idx: Which evaluation game this outcome belongs to.
            candidate_seat: The seat (player number, 1-indexed) the candidate
                played in this game.
            candidate_won: True if the candidate won, False otherwise (loss or
                draw).

        Used by the seat-fairness check to detect structural imbalance in
        multiplayer evaluation where the candidate performs very differently
        across seats even though seats are rotated fairly across games.
        """
        self._seat_games[candidate_seat] = self._seat_games.get(candidate_seat, 0) + 1
        if candidate_won:
            self._seat_wins[candidate_seat] = self._seat_wins.get(candidate_seat, 0) + 1
        # Game count also advances, in case this is the last signal for the game.
        self._game_count = max(self._game_count, game_idx + 1)

    def set_selfplay_baseline(self, seat_wins: dict[int, int]) -> None:
        """Store the iteration's selfplay seat-win distribution."""
        normalized: dict[int, int] = {}
        for raw_seat, raw_wins in seat_wins.items():
            try:
                seat = int(raw_seat)
                wins = int(raw_wins)
            except (TypeError, ValueError):
                continue
            if seat < 1 or wins < 0:
                continue
            normalized[seat] = wins
        self._selfplay_seat_wins = normalized


# ---------------------------------------------------------------------------
# 2. Behavioral Diversity Check
# ---------------------------------------------------------------------------

def _check_behavioral_diversity(
    tracker: QualityGateTracker,
) -> tuple[bool, list[str], dict]:
    """Check for mode collapse and narrow move selection.

    Returns (critical, warnings, details).
    """
    warnings: list[str] = []
    critical = False
    details: dict = {}

    n_games = tracker._game_count
    details["games_tracked"] = n_games
    details["move_tracking_complete"] = tracker._move_tracking_complete
    if tracker._move_tracking_partial_reason:
        details["move_tracking_partial_reason"] = (
            tracker._move_tracking_partial_reason
        )

    opening_strs: list[str] = []
    for gidx in sorted(tracker._openings.keys()):
        seq = tracker._openings[gidx]
        opening_strs.append("|".join(seq))
    opening_games_tracked = len(opening_strs)
    details["opening_games_tracked"] = opening_games_tracked
    details["opening_sample_coverage"] = (
        round(opening_games_tracked / n_games, 3) if n_games > 0 else 0.0
    )

    # --- Opening sequence repetition ---
    if opening_strs:
        from collections import Counter
        counts = Counter(opening_strs)
        _, most_common_count = counts.most_common(1)[0]
        repeat_rate = most_common_count / opening_games_tracked
        details["opening_repeat_rate"] = round(repeat_rate, 3)
        details["unique_openings"] = len(counts)

        skip_reason = None
        if not tracker._move_tracking_complete:
            skip_reason = "move tracking partial"
        elif opening_games_tracked < MIN_OPENINGS_FOR_COLLAPSE_CHECK:
            skip_reason = (
                f"opening sample {opening_games_tracked} < "
                f"{MIN_OPENINGS_FOR_COLLAPSE_CHECK}"
            )
        elif details["opening_sample_coverage"] < MIN_OPENING_SAMPLE_COVERAGE:
            skip_reason = (
                f"opening coverage {details['opening_sample_coverage']:.0%} < "
                f"{MIN_OPENING_SAMPLE_COVERAGE:.0%}"
            )

        if skip_reason:
            details["mode_collapse_check_skipped"] = skip_reason
        elif n_games >= 3 and repeat_rate > MODE_COLLAPSE_THRESHOLD:
            critical = True
            warnings.append(
                f"MODE_COLLAPSE: {repeat_rate:.0%} of games share the same "
                f"opening ({most_common_count}/{opening_games_tracked} games)"
            )

    # --- Move diversity ---
    n_chosen = len(tracker._unique_moves_chosen)
    n_legal = len(tracker._unique_legal_moves_seen)
    details["unique_moves_chosen"] = n_chosen
    details["unique_legal_moves_seen"] = n_legal

    if n_legal > 0:
        diversity_ratio = n_chosen / n_legal
        details["diversity_ratio"] = round(diversity_ratio, 3)
        if not tracker._move_tracking_complete:
            details["low_diversity_check_skipped"] = "move tracking partial"
        elif diversity_ratio < LOW_DIVERSITY_THRESHOLD:
            warnings.append(
                f"LOW_DIVERSITY: only {n_chosen}/{n_legal} legal moves ever "
                f"chosen ({diversity_ratio:.1%})"
            )

    return critical, warnings, details


# ---------------------------------------------------------------------------
# 3. Value Head Health Check
# ---------------------------------------------------------------------------

DEAD_VALUE_STD_THRESHOLD = 0.01
MIN_VALUES_FOR_CHECK = 5


def _check_value_head_health(
    tracker: QualityGateTracker,
) -> tuple[bool, list[str], dict]:
    """Check value head outputs for pathological patterns.

    Returns (critical, warnings, details).
    """
    warnings: list[str] = []
    critical = False
    details: dict = {}

    values = tracker._values
    n = len(values)
    details["value_samples"] = n
    details["nonfinite_value_samples"] = tracker._nonfinite_value_samples
    details["move_tracking_complete"] = tracker._move_tracking_complete
    if tracker._move_tracking_partial_reason:
        details["move_tracking_partial_reason"] = (
            tracker._move_tracking_partial_reason
        )

    if not tracker._move_tracking_complete:
        details["skipped"] = "move tracking partial"
        return False, [], details

    if tracker._nonfinite_value_samples > 0:
        critical = True
        warnings.append(
            f"NONFINITE_VALUE_HEAD: {tracker._nonfinite_value_samples} non-finite "
            f"value samples observed"
        )
        return critical, warnings, details

    if n < MIN_VALUES_FOR_CHECK:
        details["skipped"] = "too few value samples"
        return False, [], details

    mean_val = sum(values) / n
    var_val = sum((v - mean_val) ** 2 for v in values) / n
    std_val = var_val ** 0.5
    details["value_mean"] = round(mean_val, 4)
    details["value_std"] = round(std_val, 4)

    # Dead value head: near-zero variance
    if std_val < DEAD_VALUE_STD_THRESHOLD:
        critical = True
        warnings.append(
            f"DEAD_VALUE_HEAD: value std={std_val:.6f} < {DEAD_VALUE_STD_THRESHOLD} "
            f"across {n} positions (mean={mean_val:.4f})"
        )
        return critical, warnings, details

    # Biased value head: all values same sign
    all_positive = all(v > 0 for v in values)
    all_negative = all(v < 0 for v in values)
    details["all_positive"] = all_positive
    details["all_negative"] = all_negative

    if all_positive or all_negative:
        sign = "positive" if all_positive else "negative"
        warnings.append(
            f"BIASED_VALUE_HEAD: all {n} values are {sign} "
            f"(mean={mean_val:.4f}, std={std_val:.4f})"
        )

    return critical, warnings, details


# ---------------------------------------------------------------------------
# 4. Seat Fairness Check (multiplayer)
# ---------------------------------------------------------------------------

# Minimum games per seat before seat-fairness analysis runs. Stage-1 eval in
# 4p only gives ~12 games/seat, which is too little power for a stable test.
SEAT_FAIRNESS_MIN_GAMES_PER_SEAT = 25
SEAT_FAIRNESS_P_VALUE_THRESHOLD = 0.05


def _check_seat_fairness(
    tracker: QualityGateTracker,
) -> tuple[bool, list[str], dict]:
    """Check whether the candidate's win rate differs sharply across seats.

    For 3p/4p multiplayer this is the single most diagnostic signal for the
    "value head is seat-biased" failure mode observed on square8_3p (iters
    9-23 rejected at 20-30% WR).  Staged evaluation rotates the candidate
    through every seat, so a fair model should win at roughly the same rate
    from each seat.  Wildly different per-seat WRs indicate the value head
    has learned "seat N usually wins" instead of evaluating positions.

    Returns (critical, warnings, details).  Never critical today — this is a
    diagnostic signal; callers decide whether to act on it.
    """
    warnings: list[str] = []
    details: dict = {}

    seat_games = dict(tracker._seat_games)

    if not seat_games:
        details["skipped"] = "no seat outcomes recorded"
        return False, [], details

    # Compute per-seat WR
    observed_seat_wins: dict[int, int] = {}
    seat_wr: dict[int, float] = {}
    for seat, games in sorted(seat_games.items()):
        wins = tracker._seat_wins.get(seat, 0)
        observed_seat_wins[seat] = wins
        seat_wr[seat] = wins / games if games > 0 else 0.0
    details["seat_games"] = seat_games
    details["seat_wins"] = observed_seat_wins
    details["seat_wr"] = {s: round(wr, 3) for s, wr in seat_wr.items()}

    # Only analyze when every seat has enough samples.  With fewer than
    # SEAT_FAIRNESS_MIN_GAMES_PER_SEAT per seat, stage-1 multiplayer evals
    # become noisy false positives.
    min_games = min(seat_games.values())
    details["min_games_per_seat"] = min_games
    if min_games < SEAT_FAIRNESS_MIN_GAMES_PER_SEAT:
        details["skipped"] = (
            f"min {min_games} games/seat < {SEAT_FAIRNESS_MIN_GAMES_PER_SEAT}"
        )
        return False, [], details

    # Single-seat tracking (2p games where candidate played only one seat):
    # We can still report the WR but cannot run a seat-fairness test.
    if len(seat_wr) < 2:
        details["note"] = "only one seat observed, chi-square N/A"
        return False, [], details

    baseline_seat_wins = {
        seat: tracker._selfplay_seat_wins.get(seat, 0)
        for seat in sorted(seat_games)
    }
    details["selfplay_baseline_seat_wins"] = baseline_seat_wins
    total_baseline_wins = sum(baseline_seat_wins.values())
    if total_baseline_wins <= 0:
        details["skipped"] = "selfplay baseline missing or empty"
        return False, [], details

    baseline_seat_wr = {
        seat: wins / total_baseline_wins
        for seat, wins in baseline_seat_wins.items()
    }
    details["selfplay_baseline_seat_wr"] = {
        seat: round(wr, 3) for seat, wr in baseline_seat_wr.items()
    }

    total_observed_wins = sum(observed_seat_wins.values())
    details["total_observed_wins"] = total_observed_wins
    if total_observed_wins <= 0:
        details["skipped"] = "no candidate wins recorded"
        return False, [], details

    expected_seat_wins = {
        seat: total_observed_wins * baseline_seat_wr[seat]
        for seat in sorted(seat_games)
    }
    details["expected_seat_wins"] = {
        seat: round(expected, 3) for seat, expected in expected_seat_wins.items()
    }
    if any(expected <= 0 for expected in expected_seat_wins.values()):
        details["skipped"] = "selfplay baseline has zero expected wins for at least one seat"
        return False, [], details

    # Retain the legacy ratio as a descriptive field for dashboards, but do
    # not gate on it. Natural seat asymmetry can exceed the old 1.5 threshold.
    min_wr = min(seat_wr.values())
    max_wr = max(seat_wr.values())
    eff_min = max(min_wr, 1e-3)
    ratio = max_wr / eff_min
    details["wr_ratio"] = round(ratio, 3)

    observed = [observed_seat_wins[seat] for seat in sorted(seat_games)]
    expected = [expected_seat_wins[seat] for seat in sorted(seat_games)]
    chi_result = chisquare(observed, f_exp=expected)
    details["chi_square_stat"] = round(float(chi_result.statistic), 4)
    details["chi_square_p_value"] = round(float(chi_result.pvalue), 4)

    if chi_result.pvalue < SEAT_FAIRNESS_P_VALUE_THRESHOLD:
        seat_str = ", ".join(
            f"seat{s}={observed_seat_wins[s]}/{seat_games[s]} "
            f"(wr={seat_wr[s]:.0%}, null={baseline_seat_wr[s]:.0%})"
            for s in sorted(seat_wr)
        )
        warnings.append(
            f"SEAT_WR_IMBALANCE: per-seat wins deviate from selfplay baseline "
            f"(chi2={chi_result.statistic:.2f}, p={chi_result.pvalue:.3g}; {seat_str})"
        )

    return False, warnings, details


# ---------------------------------------------------------------------------
# 5. Quality Verdict
# ---------------------------------------------------------------------------

def check_model_quality(tracker: QualityGateTracker) -> QualityGateVerdict:
    """Aggregate behavioral diversity and value head health into a verdict.

    Returns QualityGateVerdict with passed/critical flags. Findings that aren't
    critical still pass. A check that crashes hasn't passed. It is critical if
    a finding of that check could be, because such a finding may be missing.
    """
    verdict = QualityGateVerdict()

    # Behavioral diversity
    try:
        crit, warns, details = _check_behavioral_diversity(tracker)
        verdict.details["behavioral_diversity"] = details
        if crit:
            verdict.critical = True
            verdict.passed = False
        verdict.warnings.extend(warns)
    except Exception as e:
        logger.warning("Behavioral diversity check error: %s", e)
        verdict.details["behavioral_diversity"] = {"error": str(e)}
        verdict.critical = True
        verdict.passed = False
        verdict.warnings.append(f"CHECK_FAILED: behavioral_diversity: {e!r}")

    # Value head health
    try:
        crit, warns, details = _check_value_head_health(tracker)
        verdict.details["value_head_health"] = details
        if crit:
            verdict.critical = True
            verdict.passed = False
        verdict.warnings.extend(warns)
    except Exception as e:
        logger.warning("Value head health check error: %s", e)
        verdict.details["value_head_health"] = {"error": str(e)}
        verdict.critical = True
        verdict.passed = False
        verdict.warnings.append(f"CHECK_FAILED: value_head_health: {e!r}")

    # Seat fairness (multiplayer diagnostic; never critical by itself)
    try:
        crit, warns, details = _check_seat_fairness(tracker)
        verdict.details["seat_fairness"] = details
        if crit:
            verdict.critical = True
            verdict.passed = False
        verdict.warnings.extend(warns)
    except Exception as e:
        logger.warning("Seat fairness check error: %s", e)
        verdict.details["seat_fairness"] = {"error": str(e)}
        verdict.passed = False
        verdict.warnings.append(f"CHECK_FAILED: seat_fairness: {e!r}")

    return verdict
