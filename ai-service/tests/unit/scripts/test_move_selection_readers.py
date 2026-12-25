"""The two programs that sort games by player believe what a game says about its own moves."""

import pytest

from scripts.analyze_game_statistics import infer_ai_type
from scripts.filter_training_data import analyze_game, filter_games


def _game(**entries):
    return {"game_id": "g", "players": ["a", "b"], "moves": [{}] * 20, **entries}


def _filter_type(game):
    return analyze_game(game, "games.jsonl", {}).ai_type


@pytest.mark.parametrize("name", ["center-random", "heuristic-weights", "policy-network"])
def test_the_stored_name_comes_before_every_other_hint(name):
    # _ai_type is what the statistics program guessed from engine_mode
    game = _game(engine_mode="nnue-guided", ai_type="nnue", _ai_type="nnue", metadata={"move_selection": name})
    assert _filter_type(game) == infer_ai_type(game) == name


@pytest.mark.parametrize("metadata", [None, {}, "text", {"move_selection": None}, {"move_selection": "unknown"}])
def test_games_without_a_name_are_read_as_before(metadata):
    game = _game(engine_mode="nnue-guided", metadata=metadata)
    assert _filter_type(game) == "nnue-guided"
    assert infer_ai_type(game) == "nnue"
    assert _filter_type(_game(_ai_type="heuristic-only", metadata=metadata)) == "heuristic-only"


def test_leaving_out_random_games_drops_every_game_with_chance_moves():
    names = ["center-random", "policy-network+center-random", "heuristic-weights", "policy-network"]
    games = [analyze_game(_game(metadata={"move_selection": name}), "games.jsonl", {}) for name in names]
    kept = filter_games(games, min_avg_elo=0, min_winner_elo=0, exclude_random=True)
    assert [game.ai_type for game in kept] == ["heuristic-weights", "policy-network"]
