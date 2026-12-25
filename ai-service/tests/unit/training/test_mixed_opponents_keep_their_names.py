"""In a mixed game, the opponent named in the record is the one that played.

No real game is played: the states, the search and the opponents' moves are stand-ins.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.ai.harness import ModelType
from app.ai.inference_evidence import observe_search, record_fallback
from app.ai.policy_only_ai import PolicyOnlyAI
from app.models import GameStatus
from app.training.mixed_opponent_selfplay import MixedOpponentSelfplayRunner
from app.training.selfplay_config import SelfplayConfig


def _runner(*opponents: str) -> MixedOpponentSelfplayRunner:
    config = SelfplayConfig(board_type="hex8", num_players=2)
    return MixedOpponentSelfplayRunner(config, opponent_mix=dict.fromkeys(opponents, 1.0 / len(opponents)))


def _run(runner: MixedOpponentSelfplayRunner, model_path: str | None, **more):
    """Start a run whose games are counted, not played. Return the counter and the cleanup."""
    with (
        patch("app.training.selfplay_runner.SelfplayRunner.setup"),
        patch("app.training.selfplay_runner.SelfplayRunner.teardown") as teardown,
        patch("app.ai.factory.create_mcts", **more),
        patch.object(runner, "_get_model_path", return_value=model_path),
        patch.object(runner, "run_game") as run_game,
        pytest.raises(RuntimeError, match="can't") as refusal,
    ):
        runner.run()
    return run_game, teardown, str(refusal.value)


def test_a_network_does_not_keep_the_search_opponents_out():
    """They don't take a .pth network. It was passed to them, they failed, and the heuristic always played."""
    runner = _runner("minimax", "maxn", "brs")
    with (
        patch("app.training.selfplay_runner.SelfplayRunner.setup"),
        patch("app.ai.factory.create_mcts"),
        patch.object(runner, "_get_model_path", return_value="models/canonical_hex8_2p.pth"),
    ):
        runner.setup()
    for opponent in (runner._minimax_ai, runner._maxn_ai, runner._brs_ai):
        assert opponent.config.model_type is ModelType.HEURISTIC
        assert opponent._underlying_ai is not None


@pytest.mark.parametrize("name", ["policy_only", "descent"])
def test_no_game_starts_if_an_opponents_network_is_missing(name, tmp_path):
    run_game, teardown, message = _run(_runner(name, "heuristic"), str(tmp_path / "canonical_hex8_2p.pth"))
    assert name in message
    run_game.assert_not_called()
    teardown.assert_called_once()


def test_no_game_starts_if_player_1_has_random_weights():
    network = MagicMock(loaded_checkpoint_path=None)
    player = SimpleNamespace(neural_net=network)
    run_game, _, message = _run(_runner("heuristic"), None, return_value=player)
    assert "player 1" in message
    run_game.assert_not_called()


def _play(runner: MixedOpponentSelfplayRunner):
    """One game of two moves, one by each player."""
    first = SimpleNamespace(game_status=GameStatus.ACTIVE, current_player=1, winner=None)
    second = SimpleNamespace(game_status=GameStatus.ACTIVE, current_player=2, winner=None)
    end = SimpleNamespace(game_status=GameStatus.COMPLETED, current_player=1, winner=1)
    runner._engine = MagicMock()
    runner._engine.apply_move.side_effect = [second, end]
    if runner._player1_mcts is None:
        runner._player1_mcts = MagicMock()
        runner._player1_mcts.select_move.return_value = "m1"
        runner._player1_mcts.get_visit_distribution.return_value = (["m1"], [1.0])
    with (
        patch("app.training.initial_state.create_initial_state", return_value=first),
        patch("app.training.mcts_labeling.build_move_key", side_effect=str),
        patch.object(runner, "_get_pfsp_context", return_value=("current", "earlier")),
        patch.object(runner, "record_pfsp_result") as record,
    ):
        return runner.run_game(0), record


def _harness(network: object = "network", **evaluate) -> MagicMock:
    harness = MagicMock()
    harness._underlying_ai.neural_net = network
    harness.evaluate = MagicMock(**evaluate)
    return harness


def _stand_in(move: str = "stand-in") -> MagicMock:
    return MagicMock(select_move=MagicMock(return_value=move))


def test_an_opponent_that_plays_keeps_its_name():
    runner = _runner("policy_only")
    runner._policy_only_ai = _harness(return_value=("m2", None))
    result, record = _play(runner)
    assert result.metadata["opponent_type"] == "policy_only"
    assert result.metadata["move_origins"] == ["search", "search"]
    assert result.move_probs == [{"m1": 1.0}, None]
    record.assert_called_once()


def test_random_moves_are_called_random():
    runner = _runner("random")
    runner._random_ai = _stand_in()
    result, _ = _play(runner)
    assert result.metadata["opponent_type"] == "random"
    assert result.metadata["move_origins"] == ["search", "random"]


def test_stand_in_moves_are_marked_and_the_game_loses_the_opponents_name():
    runner = _runner("policy_only")
    runner._policy_only_ai = _harness(side_effect=RuntimeError("out of memory"))
    runner._heuristic_ais = {2: _stand_in()}
    result, record = _play(runner)
    assert result.move_objects == ["m1", "stand-in"]
    assert result.metadata["move_origins"] == ["search", "fallback"]
    assert result.metadata["opponent_type"] == "policy_only-with-fallback"
    record.assert_not_called()


def test_a_move_after_a_failed_network_is_marked_although_the_opponent_returns_one():
    def evaluate(*_):
        record_fallback()
        return "m2", None

    runner = _runner("policy_only")
    runner._policy_only_ai = _harness(side_effect=evaluate)
    result, _ = _play(runner)
    assert result.metadata["move_origins"] == ["search", "fallback"]


def test_descent_does_not_keep_its_name_once_its_network_is_lost():
    runner = _runner("descent")
    runner._descent_ai = _harness(network=None, return_value=("m2", None))
    result, _ = _play(runner)
    assert result.metadata["opponent_type"] == "descent-with-fallback"


def test_a_stand_in_for_player_1_is_marked_and_teaches_nothing():
    runner = _runner("random")
    runner._random_ai = _stand_in("m2")
    runner._heuristic_ais = {1: _stand_in()}
    runner._player1_mcts = MagicMock()
    runner._player1_mcts.select_move.side_effect = RuntimeError("out of memory")
    result, record = _play(runner)
    assert result.metadata["move_origins"] == ["fallback", "random"]
    assert result.metadata["opponent_type"] == "random"
    assert result.move_probs == [None, None]
    record.assert_not_called()


def test_a_game_that_nobody_can_go_on_with_fails():
    """It used to end there and was stored as a game without a winner."""
    runner = _runner("policy_only")
    runner._policy_only_ai = _harness(side_effect=RuntimeError("out of memory"))
    with pytest.raises(RuntimeError, match="stand in"):
        _play(runner)


def test_policy_only_reports_that_its_network_failed():
    player = object.__new__(PolicyOnlyAI)
    player.nnue_policy = None
    player.neural_net = MagicMock()
    player.neural_net._ensure_model_initialized.side_effect = RuntimeError("out of memory")
    with observe_search() as evidence:
        assert list(player._get_policy_scores(MagicMock(), ["a", "b"])) == [1.0, 1.0]
    assert evidence.failure
