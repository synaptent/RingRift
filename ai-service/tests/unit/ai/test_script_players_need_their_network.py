"""Players that only scripts build must stop without their network.

They used to play on with random weights, with the heuristic, or with the first
moves of the list, and matches, ratings and training games were stored under the
network's name. tests/unit/ai/test_checksum_failure_stops.py covers the others.
"""

from __future__ import annotations

import math
import os
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from app.ai.heuristic_ai import HeuristicAI
from app.ai.hybrid_gpu import HybridNNAI
from app.ai.improved_mcts_ai import ImprovedMCTSAI
from app.ai.minimax_ai import MinimaxAI
from app.ai.neural_net.hex_architectures import HexNeuralNet_v4
from app.ai.neural_net.v5_heavy import HexNeuralNet_v5_Heavy
from app.ai.nnue import RingRiftNNUE
from app.ai.nnue_policy import RingRiftNNUEWithPolicy
from app.ai.unified_loader import ModelArchitecture, UnifiedModelLoader
from app.ai.universal_ai import UniversalAI
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType
from app.training.event_driven_selfplay import EventDrivenSelfplay
from app.training.gpu_mcts_selfplay import GPUMCTSSelfplayConfig, GPUMCTSSelfplayRunner
from app.training.initial_state import create_initial_state
from app.utils.torch_utils import ModelCorruptionError

SQ8 = BoardType.SQUARE8


@pytest.fixture
def state():
    return create_initial_state(SQ8, num_players=2)


@pytest.fixture
def nnue(tmp_path):
    """A small complete network file."""
    path = tmp_path / "nnue_square8_2p.pt"
    torch.save({"model_state_dict": RingRiftNNUE(board_type=SQ8).state_dict()}, path)
    return path


def _universal(path):
    return UniversalAI.from_checkpoint(path, player_number=1, board_type=SQ8)


def _universal_direct(path):
    return UniversalAI(1, AIConfig(difficulty=5), checkpoint_path=path, board_type=SQ8)


@pytest.mark.parametrize("build", [_universal, _universal_direct])
class TestUniversalAIFile:
    def test_missing(self, build, tmp_path):
        with pytest.raises(FileNotFoundError):
            build(tmp_path / "missing.pth")

    def test_damaged(self, build, nnue):
        nnue.write_bytes(b"not a network")
        with pytest.raises(Exception, match="Invalid checkpoint format"):
            build(nnue)

    def test_wrong_checksum(self, build, nnue):
        nnue.with_name(nnue.name + ".sha256").write_text("0" * 64)
        with pytest.raises(ModelCorruptionError):
            build(nnue)

    def test_without_some_of_its_weights(self, build, nnue):
        weights = RingRiftNNUE(board_type=SQ8).state_dict()
        del weights["output.weight"]
        torch.save({"model_state_dict": weights}, nnue)
        with pytest.raises(RuntimeError, match=r"lacks 1 of .*: output\.weight$"):
            build(nnue)

    def test_a_complete_file_loads(self, build, nnue):
        assert build(nnue).loaded_model.architecture is ModelArchitecture.NNUE_VALUE_ONLY


def test_a_policy_network_chooses_the_move(state, tmp_path):
    """It was loaded with random hidden layers and then never asked; the heuristic played."""
    network = RingRiftNNUEWithPolicy(board_type=SQ8, hidden_dim=64, num_hidden_layers=3)
    with torch.no_grad():
        network.to_head.bias[8 * 5 + 2] = 1000.0  # x=2, y=5
        network.value_head.weight.zero_()
        network.value_head.bias.fill_(0.5)
    path = tmp_path / "nnue_policy_square8_2p.pt"
    torch.save({"model_state_dict": network.state_dict(), "architecture_version": "v1.1.0"}, path)

    player = _universal(path)
    loaded = player.loaded_model
    assert loaded.architecture is ModelArchitecture.NNUE_WITH_POLICY
    for name, weight in network.state_dict().items():
        assert torch.equal(loaded.model.state_dict()[name].cpu(), weight), name
    to = player.select_move(state).to
    assert (to.x, to.y) == (2, 5)
    assert player.evaluate_position(state) == pytest.approx(math.tanh(0.5))


@pytest.mark.parametrize("observe", [False, True])
@pytest.mark.parametrize(
    "architecture, network, channels",
    [
        (ModelArchitecture.HEX_V4, HexNeuralNet_v4, 64),
        (ModelArchitecture.HEX_V5_HEAVY, HexNeuralNet_v5_Heavy, 64),
        (ModelArchitecture.HEX_V5_HEAVY, HexNeuralNet_v5_Heavy, 40),
    ],
)
def test_new_hex_networks_get_the_input_they_were_trained_on(architecture, network, channels, observe, tmp_path):
    """They got 40 channels in place of 64, so each call failed and the heuristic played."""
    small = network(board_size=9, hex_radius=4, in_channels=channels, num_filters=32, num_players=2)
    path = tmp_path / "canonical_hex8_2p.pth"
    torch.save({"model_state_dict": small.state_dict()}, path)
    player = UniversalAI.from_checkpoint(path, player_number=1, board_type=BoardType.HEX8)
    assert player.loaded_model.architecture is architecture

    state = create_initial_state(BoardType.HEX8, num_players=2)
    if observe:
        player.observe_position(state)
        assert player._observed
    assert player.select_move(state) in player.get_valid_moves(state)
    assert -1 <= player.evaluate_position(state) <= 1


def test_the_network_also_orders_the_first_moves(state, nnue, monkeypatch):
    """The first of them is played when no search finishes in time. The heuristic ordered them."""
    seen = {}

    def out_of_time(self, game_state, moves):
        seen["policy"] = self._pending_policy_init
        self.start_time, self.time_limit = time.time(), 60.0
        seen["score"], move = self._score_and_sort_moves(game_state, moves[:5])[0]
        return move

    monkeypatch.setattr(MinimaxAI, "_select_move_incremental", out_of_time)
    player = _universal(nnue)
    monkeypatch.setattr(HeuristicAI, "evaluate_position", lambda *_: pytest.fail("the heuristic was asked"))
    move = player.select_move(state)
    after = GameEngine.apply_move(state, move)
    assert seen == {"policy": False, "score": pytest.approx(player.evaluate_position(after) * 10000)}


def test_a_policy_that_knows_no_legal_move_stops_the_player(tmp_path, monkeypatch):
    path = tmp_path / "canonical_hex8_2p.pth"
    network = HexNeuralNet_v4(board_size=9, hex_radius=4, in_channels=64, num_filters=32, num_players=2)
    torch.save({"model_state_dict": network.state_dict()}, path)
    player = UniversalAI.from_checkpoint(path, player_number=1, board_type=BoardType.HEX8)
    monkeypatch.setattr(player, "_encode_move", lambda *_: -1)
    with pytest.raises(RuntimeError, match="none of the legal moves"):
        player.select_move(create_initial_state(BoardType.HEX8, num_players=2))


def test_a_replaced_file_is_read_again(nnue):
    """The cache went by the name alone and returned the old network."""
    old = _universal(nnue).loaded_model
    assert _universal(nnue).loaded_model is old
    torch.save({"model_state_dict": RingRiftNNUE(board_type=SQ8).state_dict()}, nnue)
    os.utime(nnue, ns=(1, 1))
    assert _universal(nnue).loaded_model is not old
    nnue.unlink()
    with pytest.raises(FileNotFoundError):
        _universal(nnue)


def test_weights_that_the_network_does_not_use_are_an_error(nnue):
    weights = RingRiftNNUE(board_type=SQ8).state_dict()
    torch.save({"model_state_dict": weights | {"norm.running_mean": torch.zeros(4)}}, nnue)
    loader = UnifiedModelLoader()
    loader.load(nnue, board_type=SQ8, allow_fresh=True)  # must not stay in the cache
    with pytest.raises(RuntimeError, match=r"does not use: norm\.running_mean$"):
        loader.load(nnue, board_type=SQ8)


def test_an_incomplete_network_is_not_kept_for_the_next_player(nnue):
    weights = RingRiftNNUE(board_type=SQ8).state_dict()
    del weights["output.weight"]
    torch.save({"model_state_dict": weights}, nnue)
    loader = UnifiedModelLoader(device="cpu")
    loader.load(nnue, SQ8, allow_fresh=True)
    with pytest.raises(RuntimeError, match="lacks"):
        loader.load(nnue, SQ8)


class TestUniversalAIMove:
    def test_a_value_network_is_really_asked(self, nnue, state):
        """MinimaxAI searched with its own evaluation and never asked it."""
        ai = _universal(nnue)
        ai.config = ai.config.model_copy(update={"think_time": 200})
        calls = []
        ai.loaded_model.model.register_forward_hook(lambda *_: calls.append(1))

        assert ai.select_move(state) is not None
        assert calls

    def test_a_value_network_that_fails_stops_the_player(self, nnue, state):
        ai = _universal(nnue)
        ai.loaded_model.model = MagicMock(side_effect=ValueError("broken"))
        with pytest.raises(RuntimeError, match=r"failed to choose a move: .*broken$"):
            ai.select_move(state)

    @pytest.mark.parametrize("architecture", [ModelArchitecture.NNUE_WITH_POLICY, ModelArchitecture.CNN_V2])
    def test_a_policy_network_that_fails_stops_the_player(self, architecture, state):
        class Broken(torch.nn.Module):
            def forward(self, x, globals=None, return_policy=False):
                raise RuntimeError("broken")

        loaded = SimpleNamespace(
            model=Broken(),
            architecture=architecture,
            device=torch.device("cpu"),
            config=SimpleNamespace(feature_version=1, total_in_channels=56),
        )
        ai = UniversalAI(1, AIConfig(difficulty=5), loaded_model=loaded, board_type=SQ8)
        with pytest.raises(RuntimeError, match="failed to choose a move: broken"):
            ai.select_move(state)
        with pytest.raises(RuntimeError, match="failed to evaluate a position"):
            ai.evaluate_position(state)
        assert ai.move_count == 0

    def test_scores_that_are_not_numbers_stop_the_player(self):
        ai = UniversalAI(1, AIConfig(difficulty=5), board_type=SQ8)
        with pytest.raises(ValueError, match="finite"):
            ai._sample_move([object(), object()], [float("nan")] * 2)


def test_hybrid_nn_stops_without_a_network(state, tmp_path):
    with pytest.raises(FileNotFoundError):
        HybridNNAI(1, AIConfig(difficulty=7, nn_model_id=str(tmp_path / "missing.pth"))).select_move(state)


def test_improved_mcts_stops_when_it_should_use_a_network(state, monkeypatch, tmp_path):
    monkeypatch.setattr("app.ai.improved_mcts_ai.__file__", str(tmp_path / "app" / "ai" / "x.py"))
    with pytest.raises(FileNotFoundError, match="nnue_policy_square8_2p"):
        ImprovedMCTSAI(1, AIConfig(difficulty=1, use_neural_net=True)).select_move(state)


def test_gpu_mcts_games_stop_each_time_their_network_is_missing(tmp_path):
    config = GPUMCTSSelfplayConfig(board_type="square8", device="cpu", model_path=str(tmp_path / "missing.pth"))
    runner = GPUMCTSSelfplayRunner(config)
    for _ in range(2):  # the second call used to find everything set up
        with pytest.raises(FileNotFoundError):
            runner.run_batch(1)


@pytest.mark.asyncio
async def test_event_driven_games_stop_when_their_network_cannot_be_loaded(tmp_path):
    manager = EventDrivenSelfplay(board_type="square8", num_players=2)
    with pytest.raises(FileNotFoundError):
        await manager._load_neural_net(tmp_path / "missing.pth")
    damaged = tmp_path / "damaged.pth"
    damaged.write_bytes(b"not a network")
    with pytest.raises(RuntimeError, match="cannot be loaded"):
        await manager._load_neural_net(damaged)


@pytest.mark.asyncio
async def test_event_driven_games_load_the_network_they_name(tmp_path, monkeypatch):
    """The path was never passed on, and the call that followed does not exist."""
    built = MagicMock()
    monkeypatch.setattr("app.ai.neural_net.NeuralNetAI", built)
    path = tmp_path / "new.pth"
    path.touch()

    await EventDrivenSelfplay(board_type="square8", num_players=2)._load_neural_net(path)

    assert built.call_args.kwargs["config"].nn_model_id == str(path)
