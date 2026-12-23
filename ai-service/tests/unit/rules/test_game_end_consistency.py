"""Every game ends by the rules with exactly one winner.

* The stalemate ladder (RR-CANON-R173) compares only the players still tied
  after the earlier rungs, so it always picks one winner and a player who is
  behind on an earlier rung can never win on a later one. Checked for both
  Python engines (the canonical GameEngine and MutableGameState).
* No host move cap can cut a legal game short: caps are floored at the
  proven maximum game length (app.rules.core.get_max_game_moves).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.game_engine import GameEngine
from app.models import BoardType, GameStatus
from app.rules.core import (
    BOARD_CONFIGS,
    MAX_BOOKKEEPING_RECORDS_PER_TURN,
    effective_move_cap,
    get_max_game_moves,
    max_game_moves_for_state,
)
from app.rules.mutable_state import MutableGameState
from app.training.env import RingRiftEnv, get_theoretical_max_moves
from app.training.initial_state import create_initial_state


def _bare_board_state(num_players: int):
    """A 3- or 4-player square8 position with no stacks and no rings in hand."""
    state = create_initial_state(BoardType.SQUARE8, num_players=num_players)
    state.board.stacks.clear()
    state.board.markers.clear()
    state.board.collapsed_spaces.clear()
    for p in state.players:
        p.rings_in_hand = 0
        p.eliminated_rings = 0
    state.victory_threshold = 1000
    state.territory_victory_threshold = 1000
    state.territory_victory_minimum = 1000
    state.move_history = []
    return state


def _collapse(state, owner: int, cells: list[str]) -> None:
    for key in cells:
        state.board.collapsed_spaces[key] = owner


def _mover(player: int):
    return SimpleNamespace(player=player, type=SimpleNamespace(value="move_stack"))


class TestStalemateLadderNarrows:
    def test_behind_on_territory_cannot_win_on_rings_legacy(self) -> None:
        state = _bare_board_state(3)
        _collapse(state, 1, ["0,0", "1,0", "2,0"])
        _collapse(state, 2, ["0,1", "1,1", "2,1"])
        _collapse(state, 3, ["0,2"])
        state.players[0].eliminated_rings = 5
        state.players[1].eliminated_rings = 4
        state.players[2].eliminated_rings = 10
        GameEngine._check_victory(state)
        assert state.game_status == GameStatus.COMPLETED
        assert state.winner == 1

    def test_behind_on_territory_cannot_win_on_rings_mutable(self) -> None:
        mutable = MutableGameState.from_immutable(create_initial_state(BoardType.SQUARE8, num_players=3))
        mutable._collapsed = {"0,0": 1, "1,0": 1, "0,1": 2, "1,1": 2, "0,2": 3}
        mutable._markers = {}
        for pn, elim in ((1, 5), (2, 4), (3, 10)):
            mutable._players[pn].eliminated_rings = elim
            mutable._players[pn].rings_in_hand = 0
        assert mutable._resolve_stalemate_tiebreak() == 1

    def test_last_actor_rung_only_counts_tied_players_mutable(self) -> None:
        mutable = MutableGameState.from_immutable(create_initial_state(BoardType.SQUARE8, num_players=3))
        mutable._collapsed = {"0,0": 1, "0,1": 2}
        mutable._markers = {}
        for pn in (1, 2, 3):
            mutable._players[pn].eliminated_rings = 0
            mutable._players[pn].rings_in_hand = 0
        # Player 3 moved last but is behind on territory; of the tied players
        # 1 and 2, player 2 moved more recently.
        mutable._move_history = [_mover(1), _mover(2), _mover(3)]
        assert mutable._resolve_stalemate_tiebreak() == 2

    def test_full_two_player_tie_goes_to_last_mover_mutable(self) -> None:
        mutable = MutableGameState.from_immutable(create_initial_state(BoardType.SQUARE8, num_players=2))
        mutable._collapsed = {}
        mutable._markers = {}
        for pn in (1, 2):
            mutable._players[pn].eliminated_rings = 0
            mutable._players[pn].rings_in_hand = 0
        mutable._move_history = [_mover(2), _mover(1)]
        assert mutable._resolve_stalemate_tiebreak() == 1


class TestMaxGameMoves:
    @pytest.mark.parametrize(
        ("board_type", "num_players", "expected"),
        [
            (BoardType.SQUARE8, 2, 2310),
            (BoardType.SQUARE8, 4, 5226),
            (BoardType.HEX8, 2, 2226),
            (BoardType.HEX8, 3, 3540),
            (BoardType.SQUARE19, 2, 12138),
            (BoardType.HEXAGONAL, 4, 34398),
        ],
    )
    def test_known_values(self, board_type: BoardType, num_players: int, expected: int) -> None:
        assert get_max_game_moves(board_type, num_players) == expected
        assert get_theoretical_max_moves(board_type, num_players) == expected

    def test_formula(self) -> None:
        cfg = BOARD_CONFIGS[BoardType.SQUARE8]
        phi_max = 2 * cfg.total_spaces + 3 * cfg.rings_per_player
        turns_max = 3 * (phi_max + 1)
        assert get_max_game_moves(BoardType.SQUARE8, 3) == (
            2 * phi_max + MAX_BOOKKEEPING_RECORDS_PER_TURN * turns_max + 2
        )

    def test_state_bound_matches_board_bound(self) -> None:
        state = create_initial_state(BoardType.HEX8, num_players=2)
        assert max_game_moves_for_state(state) == get_max_game_moves(BoardType.HEX8, 2)

    def test_effective_cap_never_below_bound(self) -> None:
        state = create_initial_state(BoardType.SQUARE8, num_players=2)
        assert effective_move_cap(50, state) == 2310
        assert effective_move_cap(None, state) == 2310
        assert effective_move_cap(10**6, state) == 10**6

    def test_effective_cap_accepts_mutable_state(self) -> None:
        state = create_initial_state(BoardType.HEX8, num_players=3)
        mutable = MutableGameState.from_immutable(state)
        assert effective_move_cap(50, mutable) == effective_move_cap(50, state) == 3540

    def test_env_floors_cap_unless_cutoff_requested(self) -> None:
        assert RingRiftEnv(BoardType.SQUARE8, max_moves=100).max_moves == 2310
        assert RingRiftEnv(BoardType.SQUARE8, max_moves=100, allow_early_cutoff=True).max_moves == 100
        assert RingRiftEnv(BoardType.SQUARE8, max_moves=10**5).max_moves == 10**5
