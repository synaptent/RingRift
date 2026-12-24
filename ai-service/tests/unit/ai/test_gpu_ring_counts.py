"""The simulator's two elimination counts must survive loading and export (RR-CANON-R060).

``rings_caused_eliminated`` is the victory count, which the engine calls
``eliminated_rings``: rings a player removed, whoever owned them. The simulator's own
``eliminated_rings`` is the opposite view: rings a player lost.
"""

from __future__ import annotations

import pytest
import torch

from app.ai.gpu_batch_state import BatchGameState
from app.ai.gpu_minimax_ai import GPUMinimaxAI
from app.ai.gpu_parallel_games import ParallelGameRunner
from app.models import AIConfig, BoardType, RingStack
from app.training.encoding import HexStateEncoder
from app.training.initial_state import create_initial_state

CPU = torch.device("cpu")


def _near_ring_win(board: BoardType):
    """Player 1 has removed 17 rings, 3 of them its own. Player 2 has removed 2."""
    state = create_initial_state(board, 2)
    key = "0,0,0" if board == BoardType.HEX8 else "4,4"
    position = {"x": 0, "y": 0, "z": 0} if board == BoardType.HEX8 else {"x": 4, "y": 4}
    # Bottom to top: two rings of player 2 under one of player 1.
    state.board.stacks[key] = RingStack(
        position=position, rings=[2, 2, 1], stackHeight=3, capHeight=1, controllingPlayer=1
    )
    one, two = state.players
    state.players = [
        one.model_copy(update={"eliminated_rings": 17, "rings_in_hand": 12}),  # 18 - 12 - 1 = 5 lost
        two.model_copy(update={"eliminated_rings": 2, "rings_in_hand": 2}),  # 18 - 2 - 2 = 14 lost
    ]
    return state


@pytest.mark.parametrize("board", [BoardType.SQUARE8, BoardType.HEX8])
def test_loading_and_export_keep_both_counts(board):
    batch = BatchGameState.from_game_states([_near_ring_win(board)], device=CPU)

    assert batch.rings_caused_eliminated[0].tolist() == [0, 17, 2]
    assert batch.eliminated_rings[0].tolist() == [0, 5, 14]
    exported = batch.to_game_state(0)
    assert [p.eliminated_rings for p in exported.players] == [17, 2]
    assert exported.total_rings_eliminated == 19


def test_gpu_minimax_loads_the_victory_count():
    state = _near_ring_win(BoardType.SQUARE8)
    ai = GPUMinimaxAI(player_number=1, config=AIConfig(difficulty=4))
    batch = BatchGameState.create_batch(batch_size=1, board_size=8, num_players=2, device=CPU)

    ai._copy_state_to_batch(state, batch, 0, False, 8)

    assert batch.rings_caused_eliminated[0].tolist() == [0, 17, 2]


@pytest.mark.parametrize("player", [1, 2])
def test_hex_network_inputs_match_the_training_encoder(player):
    """The simulator's network must see the ring counts the network was trained on."""
    state = _near_ring_win(BoardType.HEX8).model_copy(update={"current_player": player})
    _, trained = HexStateEncoder(board_size=9, policy_size=4500).encode_state(state)

    _, simulated = BatchGameState.from_game_states([state], device=CPU).encode_for_nn(base_channels=10)

    assert simulated[0, 5:9].tolist() == pytest.approx(trained[5:9].tolist())


@pytest.mark.parametrize(("board", "size"), [("square8", 8), ("hex8", 9)])
def test_a_simulated_game_reloads_with_its_own_counts(board, size):
    runner = ParallelGameRunner(batch_size=8, board_size=size, num_players=2, device=CPU, board_type=board)
    torch.manual_seed(5)
    runner.run_games(max_moves=60)
    played = runner.state
    assert int(played.rings_caused_eliminated.sum()) > 0

    again = BatchGameState.from_game_states([played.to_game_state(g) for g in range(8)], device=CPU)

    assert torch.equal(again.rings_caused_eliminated, played.rings_caused_eliminated)
    # Per player the simulator books a mixed stack inside a region on its controller; the sum is exact.
    assert torch.equal(again.eliminated_rings.sum(dim=1), played.eliminated_rings.sum(dim=1))
