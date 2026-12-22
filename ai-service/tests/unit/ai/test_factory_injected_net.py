"""create_mcts(mode="standard") with an injected net must not run the eager load."""

from unittest.mock import MagicMock, patch

import pytest

from app.ai.factory import AIFactory
from app.models import BoardType

_LOADER = "app.ai.gumbel_mcts_ai.NeuralNetAI"


@pytest.mark.parametrize("board_type", ["hex8", "square8"])
@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_injected_net_skips_loader(board_type, num_players):
    net = MagicMock(name="injected_net")
    with patch(_LOADER, side_effect=AssertionError("loader called")) as loader:
        ai = AIFactory.create_mcts(
            board_type=board_type,
            num_players=num_players,
            mode="standard",
            neural_net=net,
        )
    loader.assert_not_called()
    assert ai.neural_net is net
    assert ai.config.use_neural_net is True
    assert ai.board_type == BoardType(board_type)
    assert ai.config.num_players == num_players


def test_injected_net_ignores_failing_loader_even_if_strict():
    net = MagicMock()
    with patch(_LOADER, side_effect=FileNotFoundError("no 3p checkpoint")):
        ai = AIFactory.create_mcts(
            board_type="hex8", num_players=3, mode="standard",
            neural_net=net, allow_fresh_weights=False,
        )
    assert ai.neural_net is net


def test_no_net_and_loader_failing_stays_strict():
    with patch(_LOADER, side_effect=FileNotFoundError("missing")):
        with pytest.raises(RuntimeError, match="requires a neural network but failed to load"):
            AIFactory.create_mcts(board_type="hex8", num_players=3, mode="standard")


def test_no_net_allow_fresh_weights_warns_and_continues(caplog):
    with patch(_LOADER, side_effect=FileNotFoundError("missing")):
        with caplog.at_level("WARNING"):
            ai = AIFactory.create_mcts(
                board_type="hex8", num_players=3, mode="standard",
                allow_fresh_weights=True,
            )
    assert ai.neural_net is None
    assert any("failed to load neural net" in r.getMessage() for r in caplog.records)


def test_no_net_loader_succeeds_is_unchanged():
    loaded = MagicMock()
    with patch(_LOADER, return_value=loaded) as loader:
        ai = AIFactory.create_mcts(board_type="square8", num_players=2, mode="standard")
    loader.assert_called_once()
    assert ai.neural_net is loaded
