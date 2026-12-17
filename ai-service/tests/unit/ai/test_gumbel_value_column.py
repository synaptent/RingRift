"""Gumbel reads value column 0 with the side-to-move flip in 3-4 player games.

The production 3-4 player networks are trained like the 2-player ones
(column 0 = value for the side to move; other columns stay ~0). Reading
column (seat - 1) judged every position as even for seats 2-4 and missed
the flip for seat 1.
"""

from types import SimpleNamespace

from app.ai.gumbel_mcts_ai import GumbelMCTSAI
from app.models import BoardType
from app.training.initial_state import create_initial_state


def _bare_ai(player_number, neural_net):
    ai = GumbelMCTSAI.__new__(GumbelMCTSAI)
    ai.player_number = player_number
    ai.neural_net = neural_net
    return ai


def test_three_player_uses_column_zero_by_default():
    state = create_initial_state(board_type=BoardType.SQUARE8, num_players=3)
    for seat in (1, 2, 3):
        ai = _bare_ai(seat, SimpleNamespace(num_players=3))
        assert ai._get_value_head(state) is None


def test_seat_columns_only_when_network_says_they_are_trained():
    state = create_initial_state(board_type=BoardType.SQUARE8, num_players=4)
    ai = _bare_ai(3, SimpleNamespace(num_players=4, per_player_value_heads_trained=True))
    assert ai._get_value_head(state) == 2


def test_two_player_unchanged():
    state = create_initial_state(board_type=BoardType.HEX8, num_players=2)
    assert _bare_ai(2, SimpleNamespace(num_players=2))._get_value_head(state) is None


def test_player_count_comes_from_the_players_list():
    from app.ai.gumbel_mcts_ai import _infer_num_players

    for n in (2, 3, 4):
        state = create_initial_state(board_type=BoardType.SQUARE8, num_players=n)
        assert _infer_num_players(state) == n
