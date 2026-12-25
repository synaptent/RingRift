"""In a mixed game, the opponent named in the record is the one that played.

No real game is played: the states, the search and the opponents' moves are stand-ins.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.ai.factory import create_mcts
from app.ai.harness import ModelType
from app.ai.inference_evidence import observe_search, record_fallback
from app.ai.policy_only_ai import PolicyOnlyAI
from app.models import GameStatus
from app.training.mixed_opponent_selfplay import MixedOpponentSelfplayRunner
from app.training.selfplay_config import SelfplayConfig


def _runner(*opponents: str) -> MixedOpponentSelfplayRunner:
    config = SelfplayConfig(board_type="hex8", num_players=2)
    return MixedOpponentSelfplayRunner(config, opponent_mix=dict.fromkeys(opponents, 1.0 / len(opponents)))


def _mcts(path: str | None = "models/some.pth", made_for: int = 2) -> SimpleNamespace:
    """A search player whose network came from this file and was made for so many players."""
    return SimpleNamespace(
        neural_net=MagicMock(loaded_checkpoint_path=path, model=SimpleNamespace(num_players=made_for))
    )


def _run(runner: MixedOpponentSelfplayRunner, model_path: str | None, player_1: object = None):
    """Start a run whose games are counted, not played. Return the counter and the cleanup."""
    with (
        patch("app.training.selfplay_runner.SelfplayRunner.setup"),
        patch("app.training.selfplay_runner.SelfplayRunner.teardown") as teardown,
        patch("app.ai.factory.create_mcts", return_value=player_1 or _mcts()),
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
        patch("app.ai.factory.create_mcts", return_value=_mcts()),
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
    run_game, _, message = _run(_runner("heuristic"), None, _mcts(path=None))
    assert "player 1" in message
    run_game.assert_not_called()


@pytest.mark.parametrize("made_for", [3, 4])
def test_no_game_starts_with_a_network_for_another_number_of_players(made_for):
    run_game, _, message = _run(_runner("heuristic"), None, _mcts("models/other.pth", made_for))
    assert f"models/other.pth has {made_for} value outputs, but the game has 2 players" in message
    run_game.assert_not_called()


def _load(runner: MixedOpponentSelfplayRunner):
    """Load the players. Return the networks that the MCTS players and the other opponents were asked to use."""
    opponent = MagicMock()
    opponent._create_underlying_ai.return_value = SimpleNamespace(neural_net=_mcts().neural_net)
    with (
        patch("app.training.selfplay_runner.SelfplayRunner.setup"),
        patch("app.ai.factory.create_mcts", return_value=_mcts()) as mcts,
        patch("app.ai.harness.create_harness", return_value=opponent) as harness,
    ):
        runner.setup()
    asked = {call.args[0].value: call.kwargs.get("model_path") for call in harness.call_args_list}
    return [call.kwargs["nn_model_id"] for call in mcts.call_args_list], asked


def test_a_named_network_is_the_one_that_plays(tmp_path):
    network = tmp_path / "chosen.pth"
    network.write_bytes(b"x")
    for named in (str(network), str(network.with_suffix(""))):
        runner = _runner("mcts", "policy_only", "descent", "minimax")
        runner.config.nn_model_id = named
        searching, others = _load(runner)
        assert searching == [str(network), str(network)]  # Player 1 and the mcts opponent
        assert others == {"policy_only": str(network), "descent": str(network), "minimax": None}


def test_without_a_named_network_the_search_finds_the_default_one():
    assert _load(_runner("mcts"))[0] == [None, None]


def test_no_game_starts_if_the_named_network_is_not_there(tmp_path):
    runner = _runner("heuristic")
    runner.config.nn_model_id = str(tmp_path / "missing.pth")
    with pytest.raises(RuntimeError, match=r"missing\.pth can't be found"):
        _load(runner)


def test_policy_only_does_not_take_its_nnue_instead_of_the_named_network():
    runner = _runner("policy_only")
    player = SimpleNamespace(nnue_policy=object(), neural_net=None)
    runner._require_network("policy_only", player, None)
    runner.config.nn_model_id = "chosen"
    with pytest.raises(RuntimeError, match="NNUE instead of chosen"):
        runner._require_network("policy_only", player, None)


def test_the_factory_hands_the_named_network_on_or_refuses_it():
    with patch("app.ai.gumbel_mcts_ai.GumbelMCTSAI") as player:
        create_mcts("hex8", nn_model_id="models/chosen.pth")
    assert player.call_args.args[1].nn_model_id == "models/chosen.pth"
    for ignored in ({"mode": "tensor"}, {"neural_net": object()}):
        with pytest.raises(ValueError, match="nn_model_id"):
            create_mcts("hex8", nn_model_id="models/chosen.pth", **ignored)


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
    assert result.metadata["move_origins"] == ["search", "drawn"]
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
