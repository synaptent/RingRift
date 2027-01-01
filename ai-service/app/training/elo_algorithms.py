"""Pure Elo calculation helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Callable


def is_random_participant(participant_id: str) -> bool:
    """Return True when a participant is a fixed random baseline."""
    pid_lower = participant_id.lower()
    if pid_lower.startswith("none:random"):
        return True
    if pid_lower in ("random", "baseline_random", "tier1_random"):
        return True
    if "random" in pid_lower and not any(
        token in pid_lower for token in ("heuristic", "minimax", "mcts", "descent", "neural")
    ):
        return True
    return False


def expected_scores(rating_a: float, rating_b: float) -> tuple[float, float]:
    """Compute pairwise expected scores."""
    exp_a = 1.0 / (1.0 + math.pow(10, (rating_b - rating_a) / 400))
    return exp_a, 1.0 - exp_a


def elo_diff_from_score(score: float, *, num_players: int, clamp: float = 0.01) -> float:
    """Convert the score of one seat against N - 1 equal opponents into an Elo difference.

    Under the generalized Bradley-Terry / Plackett-Luce Elo model with 1 seat
    of participant ``a`` against ``N - 1`` seats of participant ``b``:

        p = s_a / (s_a + (N - 1) * s_b) = 1 / (1 + (N - 1) * 10^(-dElo / 400))
        dElo = 400 * log10((N - 1) * p / (1 - p))

    Equal players score ``1 / N`` and get ``0.0``. For two players this is the
    usual ``400 * log10(p / (1 - p))``. The result only holds when the same
    opponent fills every other seat. ``num_players`` has no default because
    assuming two players rates equal players about 120 points too low with
    three players and 191 with four.

    Scores are clamped to ``[clamp, 1 - clamp]`` so that 0 and 1 stay finite;
    callers should keep the raw score alongside this value.
    """
    if num_players < 2:
        raise ValueError(f"num_players must be >= 2, got {num_players}")
    bounded = min(max(float(score), clamp), 1.0 - clamp)
    return 400.0 * math.log10((num_players - 1) * bounded / (1.0 - bounded))


def resolve_match_scores(
    participant_a: str,
    participant_b: str,
    winner: str | None,
) -> tuple[float, float]:
    """Convert a winner ID into pairwise scores."""
    if winner == participant_a:
        return 1.0, 0.0
    if winner == participant_b:
        return 0.0, 1.0
    return 0.5, 0.5


def adaptive_k_factor(games_a: int, games_b: int, base_k: float) -> float:
    """Scale K using the less-confident participant."""
    min_games = min(games_a, games_b)
    if min_games < 30:
        return base_k * 1.5
    if min_games < 100:
        return base_k * 1.25
    if min_games < 300:
        return base_k
    return base_k * 0.75


def pairwise_base_k(k_factor: float, num_players: int) -> float:
    """Share the K-factor of one game between the pairings of a player.

    In an N-player game each pairing carries 1/(N-1) of the rating information,
    so ratings move by a similar amount whatever the player count.
    """
    return k_factor / (num_players - 1) if num_players > 2 else k_factor


def pairwise_results(
    participant_ids: Sequence[str],
    rankings: Sequence[float],
) -> list[tuple[str, str, str | None]]:
    """Split a ranked game into (player, player, winner) pairings, best players first.

    The lower rank wins a pairing, and equal ranks draw it (winner None).
    """
    ordered = sorted(zip(participant_ids, rankings, strict=True), key=lambda entry: entry[1])
    return [
        (pid_a, pid_b, pid_a if rank_a < rank_b else None)
        for (pid_a, rank_a), (pid_b, rank_b) in combinations(ordered, 2)
    ]


@dataclass
class EloComputation:
    """Computed pairwise Elo update."""

    score_a: float
    score_b: float
    change_a: float
    change_b: float
    new_rating_a: float
    new_rating_b: float


def compute_elo_update(
    *,
    participant_a: str,
    participant_b: str,
    winner: str | None,
    rating_a: float,
    rating_b: float,
    games_a: int,
    games_b: int,
    base_k: float,
    get_pinned_baseline_rating_fn: Callable[[str], float | None],
) -> EloComputation:
    """Compute the new ratings for a single pairwise result."""
    exp_a, exp_b = expected_scores(rating_a, rating_b)
    score_a, score_b = resolve_match_scores(participant_a, participant_b, winner)
    k = adaptive_k_factor(games_a, games_b, base_k)
    change_a = k * (score_a - exp_a)
    change_b = k * (score_b - exp_b)
    new_rating_a = rating_a + change_a
    new_rating_b = rating_b + change_b

    pinned_a = get_pinned_baseline_rating_fn(participant_a)
    pinned_b = get_pinned_baseline_rating_fn(participant_b)
    if pinned_a is not None:
        new_rating_a = float(pinned_a)
        change_a = 0.0
    if pinned_b is not None:
        new_rating_b = float(pinned_b)
        change_b = 0.0

    return EloComputation(
        score_a=score_a,
        score_b=score_b,
        change_a=change_a,
        change_b=change_b,
        new_rating_a=new_rating_a,
        new_rating_b=new_rating_b,
    )


@dataclass(frozen=True)
class ResolvedEloUpdate:
    """Resolved primary-row rating delta plus any participating alias IDs."""

    target_id: str
    new_rating: float
    games_inc: int
    win_inc: int
    loss_inc: int
    draw_inc: int
    alias_ids: tuple[str, ...]


def build_resolved_elo_updates(
    *,
    participant_a: str,
    participant_b: str,
    resolved_a: str,
    resolved_b: str,
    rating_a: float,
    rating_b: float,
    computation: EloComputation,
    get_pinned_baseline_rating_fn: Callable[[str], float | None],
) -> tuple[list[ResolvedEloUpdate], dict[str, float], dict[str, float]]:
    """Build primary-row updates for a match, conserving Elo when both seats share a primary."""
    if resolved_a == resolved_b:
        pinned = get_pinned_baseline_rating_fn(resolved_a)
        combined = (
            float(pinned)
            if pinned is not None
            else rating_a + computation.change_a + computation.change_b
        )
        elo_after = {participant_a: combined, participant_b: combined}
        elo_changes = {participant_a: combined - rating_a, participant_b: combined - rating_b}
        updates = [
            ResolvedEloUpdate(
                target_id=resolved_a,
                new_rating=combined,
                games_inc=2,
                win_inc=int(computation.score_a == 1.0) + int(computation.score_b == 1.0),
                loss_inc=int(computation.score_a == 0.0) + int(computation.score_b == 0.0),
                draw_inc=int(computation.score_a == 0.5) + int(computation.score_b == 0.5),
                alias_ids=tuple(
                    pid for pid in dict.fromkeys((participant_a, participant_b)) if pid != resolved_a
                ),
            )
        ]
        return updates, elo_after, elo_changes

    elo_after = {participant_a: computation.new_rating_a, participant_b: computation.new_rating_b}
    elo_changes = {participant_a: computation.change_a, participant_b: computation.change_b}
    updates = [
        ResolvedEloUpdate(
            target_id=resolved_a,
            new_rating=computation.new_rating_a,
            games_inc=1,
            win_inc=int(computation.score_a == 1.0),
            loss_inc=int(computation.score_a == 0.0),
            draw_inc=int(computation.score_a == 0.5),
            alias_ids=(participant_a,) if participant_a != resolved_a else (),
        ),
        ResolvedEloUpdate(
            target_id=resolved_b,
            new_rating=computation.new_rating_b,
            games_inc=1,
            win_inc=int(computation.score_b == 1.0),
            loss_inc=int(computation.score_b == 0.0),
            draw_inc=int(computation.score_b == 0.5),
            alias_ids=(participant_b,) if participant_b != resolved_b else (),
        ),
    ]
    return updates, elo_after, elo_changes


__all__ = [
    "EloComputation",
    "ResolvedEloUpdate",
    "adaptive_k_factor",
    "build_resolved_elo_updates",
    "compute_elo_update",
    "elo_diff_from_score",
    "expected_scores",
    "is_random_participant",
    "pairwise_base_k",
    "pairwise_results",
    "resolve_match_scores",
]
