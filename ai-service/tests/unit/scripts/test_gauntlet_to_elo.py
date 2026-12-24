"""Tests for scripts/gauntlet_to_elo.py."""

import pytest

from app.tournament import EloDatabase
from scripts import gauntlet_to_elo


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("models/hex8_2p_iter5.pth", ("hex8", 2)),
        ("models/ringrift_v5_hex8_3p_best.pth", ("hex8", 3)),
        ("models/hexagonal_4p_v2.pth", ("hexagonal", 4)),
        ("models/sq8_2p_nn_baseline.pth", ("square8", 2)),
        ("models/square8_2player_v3.pth", ("square8", 2)),
    ],
)
def test_config_from_path(path, expected):
    assert gauntlet_to_elo.parse_config_from_path(path) == expected


def test_losing_every_game_is_not_the_same_as_playing_none():
    assert gauntlet_to_elo.calibrate_elo_from_gauntlet(None, None, None) == 1500
    assert gauntlet_to_elo.calibrate_elo_from_gauntlet(0.0, 0.0, None) < 500


def test_results_are_stored_with_their_wins_and_losses(tmp_path):
    db = EloDatabase(tmp_path / "elo.db")
    summary = gauntlet_to_elo.process_gauntlet_results(
        [
            # As baseline_gauntlet.py writes it: MCTS isn't played, and its rate is 0.0
            {"model_path": "a_hex8_2p.pth", "vs_random": 0.9, "vs_heuristic": 0.5, "vs_mcts": 0.0, "games_played": 20},
            {"model_path": "b_hex8_2p.pth", "vs_random": 0.0, "vs_heuristic": 0.0, "vs_mcts": 0.0, "games_played": 20},
            {"model_path": "c_hex8_2p.pth", "vs_random": 0.0, "vs_heuristic": 0.0, "vs_mcts": 0.0, "games_played": 0},
        ],
        db=db,
        dry_run=False,
    )

    assert (summary["processed"], summary["skipped"], summary["errors"]) == (2, 1, 0)
    a, b = (db.get_rating(f"model_{name}_hex8_2p", "hex8", 2) for name in "ab")
    assert (a.wins, a.losses, a.games_played) == (14, 6, 20)
    assert (b.wins, b.losses, b.games_played) == (0, 20, 20)
    assert a.rating == pytest.approx(gauntlet_to_elo.calibrate_elo_from_gauntlet(0.9, 0.5, None))
    assert b.rating < a.rating
