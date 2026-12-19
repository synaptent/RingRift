"""Tests for the tournament Elo rating module.

Comprehensive tests for:
- EloRating dataclass and properties
- EloCalculator operations
- Expected score calculations
- Rating updates after games
"""

import math

import pytest


class TestEloRating:
    """Test EloRating dataclass."""

    def test_default_values(self):
        """Test EloRating default values."""
        from app.tournament.elo import EloRating

        rating = EloRating(agent_id="test_agent")

        assert rating.agent_id == "test_agent"
        assert rating.rating == 1500.0
        assert rating.games_played == 0
        assert rating.wins == 0
        assert rating.losses == 0
        assert rating.draws == 0

    def test_custom_values(self):
        """Test EloRating with custom values."""
        from app.tournament.elo import EloRating

        rating = EloRating(
            agent_id="custom_agent",
            rating=1650.0,
            games_played=50,
            wins=30,
            losses=15,
            draws=5,
        )

        assert rating.agent_id == "custom_agent"
        assert rating.rating == 1650.0
        assert rating.games_played == 50
        assert rating.wins == 30

    def test_win_rate_zero_games(self):
        """Test win rate with no games played."""
        from app.tournament.elo import EloRating

        rating = EloRating(agent_id="new_agent")

        assert rating.win_rate == 0.0

    def test_win_rate_calculation(self):
        """Test win rate calculation."""
        from app.tournament.elo import EloRating

        rating = EloRating(
            agent_id="agent",
            games_played=100,
            wins=60,
            losses=30,
            draws=10,
        )

        assert rating.win_rate == 0.6

    def test_expected_score_no_games(self):
        """Test expected score with no games."""
        from app.tournament.elo import EloRating

        rating = EloRating(agent_id="new_agent")

        assert rating.expected_score == 0.5

    def test_expected_score_calculation(self):
        """Test expected score calculation with draws."""
        from app.tournament.elo import EloRating

        rating = EloRating(
            agent_id="agent",
            games_played=100,
            wins=50,
            losses=40,
            draws=10,
        )

        # Expected score = (wins + 0.5 * draws) / games
        expected = (50 + 0.5 * 10) / 100
        assert rating.expected_score == expected

    def test_rating_deviation_new_player(self):
        """Test rating deviation for new player."""
        from app.tournament.elo import EloRating

        rating = EloRating(agent_id="new_agent")

        assert rating.rating_deviation == rating.INITIAL_RD

    def test_rating_deviation_decreases(self):
        """Test rating deviation decreases with games played."""
        from app.tournament.elo import EloRating

        new_rating = EloRating(agent_id="new", games_played=0)
        mid_rating = EloRating(agent_id="mid", games_played=50)
        exp_rating = EloRating(agent_id="exp", games_played=200)

        assert new_rating.rating_deviation > mid_rating.rating_deviation
        assert mid_rating.rating_deviation > exp_rating.rating_deviation

    def test_confidence_interval(self):
        """Test confidence interval calculation."""
        from app.tournament.elo import EloRating

        rating = EloRating(agent_id="agent", rating=1600, games_played=50)
        lower, upper = rating.confidence_interval(0.95)

        assert lower < 1600
        assert upper > 1600
        assert upper - lower > 0

    def test_ci_95_property(self):
        """Test ci_95 convenience property."""
        from app.tournament.elo import EloRating

        rating = EloRating(agent_id="agent", rating=1600, games_played=50)
        ci = rating.ci_95

        assert len(ci) == 2
        assert ci[0] < ci[1]

    def test_uncertainty_str(self):
        """Test uncertainty string format."""
        from app.tournament.elo import EloRating

        rating = EloRating(agent_id="agent", rating=1600, games_played=50)
        unc_str = rating.uncertainty_str

        assert "1600" in unc_str
        assert "±" in unc_str

    def test_to_dict(self):
        """Test EloRating serialization."""
        from app.tournament.elo import EloRating

        rating = EloRating(
            agent_id="agent",
            rating=1650.0,
            games_played=100,
            wins=60,
        )
        d = rating.to_dict()

        assert d["agent_id"] == "agent"
        assert d["rating"] == 1650.0
        assert d["games_played"] == 100
        assert "win_rate" in d
        assert "rating_deviation" in d
        assert "ci_95_lower" in d
        assert "ci_95_upper" in d


class TestEloCalculator:
    """Test EloCalculator class."""

    def test_calculator_creation(self):
        """Test EloCalculator instantiation."""
        from app.tournament.elo import EloCalculator

        calc = EloCalculator()

        assert calc is not None
        assert calc.initial_rating == 1500.0
        assert calc.k_factor == 32.0

    def test_custom_parameters(self):
        """Test EloCalculator with custom parameters."""
        from app.tournament.elo import EloCalculator

        calc = EloCalculator(
            initial_rating=1200.0,
            k_factor=24.0,
            k_factor_provisional=48.0,
        )

        assert calc.initial_rating == 1200.0
        assert calc.k_factor == 24.0
        assert calc.k_factor_provisional == 48.0

    def test_get_rating_new_agent(self):
        """Test getting rating for new agent."""
        from app.tournament.elo import EloCalculator

        calc = EloCalculator()
        rating = calc.get_rating("new_agent")

        assert rating.agent_id == "new_agent"
        assert rating.rating == 1500.0
        assert rating.games_played == 0

    def test_get_rating_caches(self):
        """Test that get_rating returns same object."""
        from app.tournament.elo import EloCalculator

        calc = EloCalculator()
        rating1 = calc.get_rating("agent")
        rating2 = calc.get_rating("agent")

        assert rating1 is rating2

    def test_k_factor_provisional(self):
        """Test K-factor for provisional player."""
        from app.tournament.elo import EloCalculator, EloRating

        calc = EloCalculator(provisional_games=30)
        rating = EloRating(agent_id="new", rating=1500, games_played=10)

        k = calc.get_k_factor(rating)

        assert k == calc.k_factor_provisional

    def test_k_factor_established(self):
        """Test K-factor for established player."""
        from app.tournament.elo import EloCalculator, EloRating

        calc = EloCalculator(provisional_games=30)
        rating = EloRating(agent_id="exp", rating=1800, games_played=50)

        k = calc.get_k_factor(rating)

        assert k == calc.k_factor

    def test_k_factor_high_rated(self):
        """Test K-factor for high-rated player."""
        from app.tournament.elo import EloCalculator, EloRating

        calc = EloCalculator(
            high_rated_threshold=2400.0,
            k_factor_high_rated=16.0,
        )
        rating = EloRating(agent_id="master", rating=2500, games_played=100)

        k = calc.get_k_factor(rating)

        assert k == calc.k_factor_high_rated


class TestExpectedScore:
    """Test expected score calculations."""

    def test_expected_score_equal_ratings(self):
        """Test expected score for equal ratings."""
        from app.tournament.elo import EloCalculator

        calc = EloCalculator()

        # Equal ratings should give 0.5 expected score
        expected = calc.expected_score(1500.0, 1500.0)

        assert expected == pytest.approx(0.5, abs=0.001)

    def test_expected_score_higher_rated(self):
        """Test expected score when player A is higher rated."""
        from app.tournament.elo import EloCalculator

        calc = EloCalculator()

        # Higher rated player should have >0.5 expected score
        expected = calc.expected_score(1700.0, 1500.0)

        assert expected > 0.5

    def test_expected_score_lower_rated(self):
        """Test expected score when player A is lower rated."""
        from app.tournament.elo import EloCalculator

        calc = EloCalculator()

        # Lower rated player should have <0.5 expected score
        expected = calc.expected_score(1300.0, 1500.0)

        assert expected < 0.5

    def test_expected_scores_sum_to_one(self):
        """Test that expected scores for both players sum to 1."""
        from app.tournament.elo import EloCalculator

        calc = EloCalculator()

        e_a = calc.expected_score(1600.0, 1450.0)
        e_b = calc.expected_score(1450.0, 1600.0)

        assert e_a + e_b == pytest.approx(1.0, abs=0.001)


class TestLeaderboard:
    """Test leaderboard functionality."""

    def test_get_leaderboard_empty(self):
        """Test leaderboard with no ratings."""
        from app.tournament.elo import EloCalculator

        calc = EloCalculator()
        leaderboard = calc.get_leaderboard()

        assert isinstance(leaderboard, list)
        assert len(leaderboard) == 0

    def test_get_leaderboard_sorted(self):
        """Test leaderboard is sorted by rating."""
        from app.tournament.elo import EloCalculator

        calc = EloCalculator()

        # Add ratings with different values
        calc.get_rating("low").rating = 1300
        calc.get_rating("mid").rating = 1500
        calc.get_rating("high").rating = 1700

        leaderboard = calc.get_leaderboard()

        assert len(leaderboard) == 3
        assert leaderboard[0].agent_id == "high"
        assert leaderboard[1].agent_id == "mid"
        assert leaderboard[2].agent_id == "low"

    def test_get_all_ratings(self):
        """Test getting all ratings as dict."""
        from app.tournament.elo import EloCalculator

        calc = EloCalculator()
        calc.get_rating("a")
        calc.get_rating("b")

        all_ratings = calc.get_all_ratings()

        assert "a" in all_ratings
        assert "b" in all_ratings

    def test_reset(self):
        """Test resetting calculator."""
        from app.tournament.elo import EloCalculator

        calc = EloCalculator()
        calc.get_rating("a")
        calc.get_rating("b")

        calc.reset()

        assert len(calc.get_all_ratings()) == 0


class TestMultiplayerRatings:
    """Tests for EloCalculator.update_multiplayer_ratings."""

    def test_fewer_than_two_players_raises(self):
        from app.tournament.elo import EloCalculator

        calc = EloCalculator()
        with pytest.raises(ValueError):
            calc.update_multiplayer_ratings(["a"])
        with pytest.raises(ValueError):
            calc.update_multiplayer_ratings([])

    def test_three_equal_players_first_gains_last_loses_middle_unchanged(self):
        from app.tournament.elo import EloCalculator

        calc = EloCalculator()
        start = calc.initial_rating
        k = calc.get_k_factor(calc.get_rating("a"))
        # Each pair: expected 0.5; k is divided by (n - 1) = 2.
        expected_gain = 2 * (k / 2) * 0.5

        new = calc.update_multiplayer_ratings(["a", "b", "c"])

        assert new["a"] - start == pytest.approx(expected_gain, abs=1e-9)
        assert new["b"] - start == pytest.approx(0.0, abs=1e-9)
        assert new["c"] - start == pytest.approx(-expected_gain, abs=1e-9)
        assert sum(new.values()) - 3 * start == pytest.approx(0.0, abs=1e-9)

    def test_games_played_wins_and_losses(self):
        from app.tournament.elo import EloCalculator

        calc = EloCalculator()
        calc.update_multiplayer_ratings(["a", "b", "c"])

        a, b, c = (calc.get_rating(x) for x in "abc")
        assert (a.games_played, b.games_played, c.games_played) == (1, 1, 1)
        assert (a.wins, a.losses) == (1, 0)
        # Middle finishers are neither a win nor a loss.
        assert (b.wins, b.losses, b.draws) == (0, 0, 0)
        assert (c.wins, c.losses) == (0, 1)
        assert len(a.rating_history) == 1

    def test_four_players(self):
        from app.tournament.elo import EloCalculator

        calc = EloCalculator()
        start = calc.initial_rating
        k = calc.get_k_factor(calc.get_rating("a"))
        # Each pair contributes (k / 3) * 0.5 to the winner and takes it from the loser.
        unit = (k / 3) * 0.5

        new = calc.update_multiplayer_ratings(["a", "b", "c", "d"])

        assert new["a"] - start == pytest.approx(3 * unit, abs=1e-9)
        assert new["b"] - start == pytest.approx(1 * unit, abs=1e-9)
        assert new["c"] - start == pytest.approx(-1 * unit, abs=1e-9)
        assert new["d"] - start == pytest.approx(-3 * unit, abs=1e-9)
        assert calc.get_rating("a").wins == 1
        assert calc.get_rating("d").losses == 1
        assert calc.get_rating("b").wins == calc.get_rating("b").losses == 0

    def test_return_value_matches_stored_ratings(self):
        from app.tournament.elo import EloCalculator

        calc = EloCalculator()
        new = calc.update_multiplayer_ratings(["a", "b", "c", "d"])

        assert set(new) == {"a", "b", "c", "d"}
        for agent_id, value in new.items():
            assert value == calc.get_rating(agent_id).rating

    def test_strong_player_finishing_last_loses_more(self):
        from app.tournament.elo import EloCalculator

        equal = EloCalculator()
        equal.update_multiplayer_ratings(["a", "b", "c"])
        equal_loss = equal.initial_rating - equal.get_rating("c").rating

        strong = EloCalculator()
        strong.get_rating("c").rating = 1800.0
        # Same provisional K-factor for everyone, so only the rating gap differs.
        assert strong.get_k_factor(strong.get_rating("c")) == strong.get_k_factor(
            strong.get_rating("a")
        )
        strong.update_multiplayer_ratings(["a", "b", "c"])
        strong_loss = 1800.0 - strong.get_rating("c").rating

        assert strong_loss > equal_loss > 0


class TestMultiplayerWithTies:
    """Tests for EloCalculator.update_multiplayer_with_ties."""

    def test_fewer_than_two_players_raises(self):
        from app.tournament.elo import EloCalculator

        calc = EloCalculator()
        with pytest.raises(ValueError):
            calc.update_multiplayer_with_ties([("a", 1)])

    def test_no_ties_matches_plain_multiplayer(self):
        from app.tournament.elo import EloCalculator

        plain = EloCalculator()
        plain.get_rating("b").rating = 1600.0
        tied = EloCalculator()
        tied.get_rating("b").rating = 1600.0

        expected = plain.update_multiplayer_ratings(["a", "b", "c"])
        actual = tied.update_multiplayer_with_ties([("a", 1), ("b", 2), ("c", 3)])

        for agent_id in "abc":
            assert actual[agent_id] == pytest.approx(expected[agent_id], abs=1e-9)

    def test_tied_leaders_each_win_and_last_loses(self):
        from app.tournament.elo import EloCalculator

        calc = EloCalculator()
        start = calc.initial_rating
        new = calc.update_multiplayer_with_ties([("a", 1), ("b", 1), ("c", 3)])

        assert new["a"] - start == pytest.approx(new["b"] - start, abs=1e-9)
        assert new["a"] > start
        assert new["c"] < start
        a, b, c = (calc.get_rating(x) for x in "abc")
        assert (a.wins, b.wins, c.wins) == (1, 1, 0)
        assert (a.losses, b.losses, c.losses) == (0, 0, 1)
        assert (a.draws, b.draws, c.draws) == (0, 0, 0)

    def test_all_tied_is_a_draw_for_everyone(self):
        from app.tournament.elo import EloCalculator

        calc = EloCalculator()
        start = calc.initial_rating
        new = calc.update_multiplayer_with_ties([("a", 1), ("b", 1), ("c", 1)])

        for agent_id in "abc":
            assert new[agent_id] == pytest.approx(start, abs=1e-9)
            r = calc.get_rating(agent_id)
            assert (r.wins, r.losses, r.draws) == (0, 0, 1)
            assert r.games_played == 1
            # NOTE: win_rate is wins / games_played and ignores draws, so a drawn
            # game reads 0.0 there; expected_score counts a draw as half a win.
            assert r.win_rate == 0.0
            assert r.expected_score == 0.5


class TestModuleExports:
    """Test that all expected exports are available."""

    def test_main_exports(self):
        """Test importing main exports from elo module."""
        from app.tournament.elo import (
            EloCalculator,
            EloRating,
        )

        assert EloRating is not None
        assert EloCalculator is not None


@pytest.mark.parametrize('score', [0.0, 0.5, 1.0])
def test_self_play_neither_creates_evidence_nor_changes_a_rating(score):
    from copy import deepcopy

    from app.tournament.elo import EloCalculator

    calc = EloCalculator(initial_rating=1470)
    assert calc.update_ratings('copy', 'copy', score) == (1470, 1470)
    assert calc.get_all_ratings() == {}
    calc.update_ratings('copy', 'opponent', 1.0)
    before = deepcopy(calc.get_all_ratings())
    value = calc.get_rating('copy').rating
    assert calc.update_ratings('copy', 'copy', score) == (value, value)
    assert calc.get_all_ratings() == before


@pytest.mark.parametrize('score', [float('nan'), float('inf'), -0.01, 1.01])
def test_invalid_match_score_is_rejected_before_registration(score):
    from app.tournament.elo import EloCalculator

    calc = EloCalculator()
    with pytest.raises(ValueError, match='score'):
        calc.update_ratings('one', 'two', score)
    assert calc.get_all_ratings() == {}
