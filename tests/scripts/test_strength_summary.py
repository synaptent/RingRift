import pytest

from scripts.strength_summary import summarize


def matchup(wins, losses, draws, passed):
    return {
        "passes": True,  # The CI policy may pass a skipped matchup.
        "gate": {"wins": wins, "losses": losses, "draws": draws, "passes": passed},
    }


def test_missing_pools_are_not_a_strength_pass():
    text, warn = summarize({
        "skipped_pools": {"square8_2p_core": "pool_file_missing"},
        "matchups": {"heuristic_vs_random": matchup(0, 0, 0, False)},
    })
    assert warn
    assert "AI strength not measured: 0 games" in text
    assert "heuristic_vs_random | 0 | 0 / 0 / 0 | not measured" in text
    assert "`square8_2p_core`: pool_file_missing" in text


def test_partial_coverage_reports_actual_counts_and_thresholds():
    text, warn = summarize({
        "skipped_pools": {"old_pool": "pool_empty"},
        "matchups": {
            "a": matchup(3, 1, 2, True),
            "b": matchup(1, 3, 0, False),
            "c": matchup(0, 0, 0, True),
        },
    })
    assert warn
    assert "10 games (partial pool coverage)" in text
    assert "a | 6 | 3 / 1 / 2 | met" in text
    assert "b | 4 | 1 / 3 / 0 | not met" in text
    assert "c | 0 | 0 / 0 / 0 | not measured" in text


def test_draws_are_games_but_not_decisive_evidence():
    text, warn = summarize({"skipped_pools": {}, "matchups": {"a": matchup(0, 0, 4, True)}})
    assert not warn
    assert "4 games" in text
    assert "no decisive games" in text


@pytest.mark.parametrize("invalid", [-1, True, 0.5])
def test_invalid_game_counts_are_not_reported(invalid):
    with pytest.raises(ValueError, match="Invalid game counts"):
        summarize({"skipped_pools": {}, "matchups": {"a": matchup(invalid, 0, 0, False)}})
