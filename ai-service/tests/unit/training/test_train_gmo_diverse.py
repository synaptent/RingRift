"""The mixed-opponent trainer of GMO plays its games to the end, from both seats."""

from __future__ import annotations

import pytest

pytest.importorskip("app.ai.gmo_ai")

from app.ai.random_ai import RandomAI
from app.game_engine import GameEngine
from app.models import AIConfig, GameStatus
from app.training.train_gmo_diverse import play_game


@pytest.mark.parametrize("rules", ["classic", "standard"])
@pytest.mark.parametrize("seat", [1, 2])
def test_a_game_is_played_to_the_end_from_either_seat(seat, rules):
    """As player 2 it looked for the moves of player 1, found none, and the game stopped as a draw."""
    learner, opponent = (RandomAI(player, AIConfig(difficulty=1, rng_seed=player)) for player in (1, 3 - seat))
    winner, states, moves = play_game(learner, opponent, gmo_player=seat, rules=rules)
    assert GameEngine.apply_move(states[-1], moves[-1]).game_status == GameStatus.COMPLETED
    assert winner in (1, 2)
    assert (states[0].rules_options or {}).get("scoring") == ("multiplier" if rules == "standard" else None)
