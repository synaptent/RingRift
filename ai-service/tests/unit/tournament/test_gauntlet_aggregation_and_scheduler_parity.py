"""Regression tests for gauntlet_aggregation and scheduler."""

from __future__ import annotations

import math

import pytest

from app.models import BoardType
from app.tournament.gauntlet_aggregation import (
    aggregate_by_algorithm,
    aggregate_by_nn,
    check_nn_ranking_consistency,
    update_algorithm_baselines,
)
from app.tournament.scheduler import (
    RoundRobinScheduler,
    SwissScheduler,
)

# ---------------------------------------------------------------------------
# gauntlet_aggregation tests (6)
# ---------------------------------------------------------------------------


def test_aggregate_by_nn_skips_nan_and_none_ratings_and_none_games(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeElo:
        def get_composite_leaderboard(self, **_kw):
            return [
                {"nn_model_id": "nn1", "ai_algorithm": "mcts", "rating": float("nan"), "games_played": 10},
                {"nn_model_id": "nn1", "ai_algorithm": "descent", "rating": 1600.0, "games_played": None},
                {"nn_model_id": "nn2", "ai_algorithm": "mcts", "rating": None, "games_played": 5},
                {"nn_model_id": "nn2", "ai_algorithm": "gumbel_mcts", "rating": 1700.0, "games_played": 8},
            ]

    monkeypatch.setattr("app.tournament.gauntlet_aggregation.get_elo_service", lambda: FakeElo())
    summaries = aggregate_by_nn()
    assert [s.nn_model_id for s in summaries] == ["nn2", "nn1"]
    assert all(math.isfinite(s.best_elo) and math.isfinite(s.avg_elo) for s in summaries)
    assert summaries[1].best_algorithm == "descent"
    assert summaries[1].total_games == 0


def test_aggregate_by_algorithm_ignores_nan_ratings_for_best_nn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeElo:
        def get_algorithm_rankings(self, **_kw):
            return [
                {
                    "ai_algorithm": "mcts",
                    "avg_elo": 1550.0,
                    "best_elo": 1650.0,
                    "worst_elo": 1450.0,
                    "elo_spread": 200.0,
                    "nn_count": 2,
                    "total_games": 20,
                }
            ]

        def get_composite_leaderboard(self, **_kw):
            return [
                {"nn_model_id": "nan_nn", "ai_algorithm": "mcts", "rating": float("nan")},
                {"nn_model_id": "good_nn", "ai_algorithm": "mcts", "rating": 1650.0},
            ]

    monkeypatch.setattr("app.tournament.gauntlet_aggregation.get_elo_service", lambda: FakeElo())
    summaries = aggregate_by_algorithm()
    assert len(summaries) == 1
    assert summaries[0].best_nn == "good_nn"
    assert "nan_nn" not in summaries[0].nn_ratings


def test_check_nn_ranking_consistency_does_not_flag_ties_as_violations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeElo:
        def get_composite_leaderboard(self, **_kw):
            # Under algo1, nn1 and nn2 are TIED (1500 == 1500).
            # Under algo2, nn1 > nn2 (1600 > 1500). A tie is NOT a ranking inversion!
            return [
                {"nn_model_id": "nn1", "ai_algorithm": "algo1", "rating": 1500.0},
                {"nn_model_id": "nn2", "ai_algorithm": "algo1", "rating": 1500.0},
                {"nn_model_id": "nn1", "ai_algorithm": "algo2", "rating": 1600.0},
                {"nn_model_id": "nn2", "ai_algorithm": "algo2", "rating": 1500.0},
            ]

    monkeypatch.setattr("app.tournament.gauntlet_aggregation.get_elo_service", lambda: FakeElo())
    report = check_nn_ranking_consistency(min_algorithms=2)
    assert report.rank_violations == []


def test_check_nn_ranking_consistency_skips_nan_entries_and_validates_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="num_players"):
        check_nn_ranking_consistency(num_players=1)
    with pytest.raises(ValueError, match="min_algorithms"):
        check_nn_ranking_consistency(min_algorithms=0)

    class FakeElo:
        def get_composite_leaderboard(self, **_kw):
            return [
                {"nn_model_id": "nn1", "ai_algorithm": "a1", "rating": float("nan")},
                {"nn_model_id": "nn1", "ai_algorithm": "a2", "rating": 1600.0},
                {"nn_model_id": "nn2", "ai_algorithm": "a1", "rating": 1500.0},
                {"nn_model_id": "nn2", "ai_algorithm": "a2", "rating": 1500.0},
            ]

    monkeypatch.setattr("app.tournament.gauntlet_aggregation.get_elo_service", lambda: FakeElo())
    report = check_nn_ranking_consistency(min_algorithms=2)
    # nn1 only has 1 finite algorithm after filtering NaN, so <2 qualified NNs
    assert report.nn_count == 1
    assert math.isfinite(report.avg_rank_correlation)


def test_update_algorithm_baselines_skips_non_finite_avg_elo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    updated_calls: list[tuple[str, float]] = []

    class FakeElo:
        def get_algorithm_rankings(self, **_kw):
            return [
                {"ai_algorithm": "broken", "avg_elo": float("nan"), "total_games": 30},
                {"ai_algorithm": "mcts", "avg_elo": 1620.0, "total_games": 30},
            ]

        def update_algorithm_baseline(self, *, ai_algorithm, baseline_elo, **_kw):
            updated_calls.append((ai_algorithm, baseline_elo))

    monkeypatch.setattr("app.tournament.gauntlet_aggregation.get_elo_service", lambda: FakeElo())
    res = update_algorithm_baselines()
    assert res == {"mcts": 1620.0}
    assert updated_calls == [("mcts", 1620.0)]


def test_aggregate_by_nn_validates_num_players_and_min_games() -> None:
    with pytest.raises(ValueError, match="num_players"):
        aggregate_by_nn(num_players=5)
    with pytest.raises(ValueError, match="min_games"):
        aggregate_by_nn(min_games=-1)


# ---------------------------------------------------------------------------
# scheduler tests (6)
# ---------------------------------------------------------------------------


def test_round_robin_validates_games_per_pairing_num_players_and_duplicates() -> None:
    with pytest.raises(ValueError, match="games_per_pairing"):
        RoundRobinScheduler(games_per_pairing=0)

    rr = RoundRobinScheduler(games_per_pairing=1)
    with pytest.raises(ValueError, match="num_players"):
        rr.generate_matches(["a", "b"], BoardType.SQUARE8, num_players=1)
    with pytest.raises(ValueError, match="duplicate"):
        rr.generate_matches(["a", "a", "b"], BoardType.SQUARE8, num_players=2)


def test_swiss_scheduler_validates_rounds_and_duplicates() -> None:
    with pytest.raises(ValueError, match="rounds"):
        SwissScheduler(rounds=0)

    swiss = SwissScheduler(rounds=3)
    with pytest.raises(ValueError, match="at least 2"):
        swiss.generate_matches(["solo"], BoardType.SQUARE8)
    with pytest.raises(ValueError, match="duplicate"):
        swiss.generate_matches(["a", "a"], BoardType.SQUARE8)


def test_swiss_update_scores_recognizes_agent_id_winners() -> None:
    swiss = SwissScheduler(rounds=2, seed=42)
    matches = swiss.generate_matches(["alice", "bob"], BoardType.SQUARE8)
    assert len(matches) == 1
    m = matches[0]
    winner_id = m.agent_ids[0]
    loser_id = m.agent_ids[1]

    swiss.mark_match_completed(m.match_id, {"winner": winner_id})
    standings = dict(swiss.get_standings())
    assert standings[winner_id] == 1.0
    assert standings[loser_id] == 0.0


def test_swiss_mark_match_completed_is_idempotent_for_scores() -> None:
    swiss = SwissScheduler(rounds=2, seed=42)
    matches = swiss.generate_matches(["alice", "bob"], BoardType.SQUARE8)
    m = matches[0]
    swiss.mark_match_completed(m.match_id, {"winner": 0})
    swiss.mark_match_completed(m.match_id, {"winner": 0})
    standings = dict(swiss.get_standings())
    assert standings[m.agent_ids[0]] == 1.0


def test_swiss_generate_next_round_works_without_explicit_args() -> None:
    swiss = SwissScheduler(rounds=2, seed=42)
    r1 = swiss.generate_matches(["a", "b", "c", "d"], BoardType.HEX8)
    for m in r1:
        swiss.mark_match_completed(m.match_id, {"winner": m.agent_ids[0]})
    r2 = swiss.generate_next_round()
    assert len(r2) == 2
    assert all(m.board_type == BoardType.HEX8 for m in r2)


def test_swiss_falls_back_to_least_played_opponent_after_two_pairings() -> None:
    swiss = SwissScheduler(rounds=4, seed=42)
    r1 = swiss.generate_matches(["a", "b"], BoardType.SQUARE8)
    assert len(r1) == 1
    r2 = swiss.generate_next_round()
    assert len(r2) == 1
    r3 = swiss.generate_next_round()
    assert len(r3) == 1
