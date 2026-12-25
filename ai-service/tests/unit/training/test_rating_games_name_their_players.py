"""A recorded rating game tells which network and which built-in player sat in which seat."""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

import app.training.background_eval as background_eval
import app.training.game_gauntlet as game_gauntlet
from app.db.unified_recording import RecordingConfig
from app.models import BoardType
from app.training.game_gauntlet import BaselineOpponent, create_baseline_ai, run_baseline_gauntlet


@pytest.fixture(autouse=True)
def short_games_without_a_network(monkeypatch):
    """The network's seat gets a random player: only the record matters here."""
    play = game_gauntlet.play_single_game
    monkeypatch.setattr("app.db.unified_recording.is_recording_enabled", lambda: True)
    monkeypatch.setattr(game_gauntlet, "play_single_game", lambda **options: play(**{**options, "max_moves": 4}))
    monkeypatch.setattr("app.training.elo_recording.record_gauntlet_match", lambda **_: None)
    monkeypatch.setattr(
        game_gauntlet, "create_neural_ai",
        lambda player, board_type, **_: create_baseline_ai(BaselineOpponent.RANDOM, player, board_type))


def seats(database):
    """(kind, name) of each seat, one list per game."""
    with sqlite3.connect(database) as connection:
        rows = connection.execute(
            "SELECT game_id, ai_type, ai_profile_id FROM game_players ORDER BY game_id, player_number").fetchall()
    games: dict[str, list] = {}
    for game, *seat in rows:
        games.setdefault(game, []).append(tuple(seat))
    return sorted(games.values())


def rate(database, players, **options):
    settings = RecordingConfig("square8", players, source="gauntlet", db_path=str(database))
    run_baseline_gauntlet(
        board_type=BoardType.SQUARE8, num_players=players, games_per_opponent=players, store_results=False,
        opponents=[BaselineOpponent.HEURISTIC], recording_config=settings, early_stopping=False, **options)
    assert settings.model_id is None  # The caller's settings stay as they were


@pytest.mark.parametrize("games_at_once", [1, 2])
@pytest.mark.parametrize("players", [2, 3, 4])
def test_every_seat_is_named(tmp_path, players, games_at_once):
    rate(tmp_path / "games.db", players, parallel_games=games_at_once, model_path="models/my_network.pth")
    network, built_in = ("random", "my_network"), ("heuristic", "heuristic")
    assert seats(tmp_path / "games.db") == sorted(
        [network if seat == own else built_in for seat in range(players)] for own in range(players))


def test_a_network_from_memory_is_named_by_its_training(tmp_path, monkeypatch):
    seen = {}

    def run(**options):
        seen.update(options)
        raise ValueError("enough")

    monkeypatch.setattr(game_gauntlet, "run_baseline_gauntlet", run)
    monkeypatch.setattr(background_eval, "HAS_GAME_DISCOVERY", False)
    config = background_eval.EvalConfig(checkpoint_dir=str(tmp_path / "run 7"))
    check = background_eval.BackgroundEvaluator(lambda: {"state_dict": {}}, config, BoardType.SQUARE8, use_real_games=True)
    with pytest.raises(RuntimeError, match="enough"):
        check._run_evaluation(1000)
    assert seen["network_name"] == f"{tmp_path / 'run 7'}, training step 1000"

    rate(tmp_path / "games.db", 2, parallel_games=1, model_getter=dict, network_name=seen["network_name"])
    assert ("random", seen["network_name"]) in seats(tmp_path / "games.db")[0]


def test_the_kind_is_the_search_that_plays():
    class NNUEMaxNAI:
        config = SimpleNamespace(ai_type=SimpleNamespace(value="heuristic"))

    class WithoutSettings:
        pass

    assert game_gauntlet._who_sat_where({1: NNUEMaxNAI(), 2: WithoutSettings()}, {1: "nnue_maxn_d3"}) == {
        "player_1_ai_type": "maxn", "player_1_profile_id": "nnue_maxn_d3", "player_2_ai_type": "WithoutSettings"}
