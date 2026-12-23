"""MutableGameState make/unmake follows the rules engine exactly.

Before this change ``make_move`` used a simplified phase model: it ended the
turn after any movement or capture (skipping capture, line and territory
phases), kept its own LPS counters and decided game end on its own. The
differential harness (scripts/mutable_state_parity.py) found 79% of actions
diverging from ``RulesEngine.apply_move``. These tests pin the exact mode and
the RR-CANON-R173 stalemate tie-break the user decided.
"""

from __future__ import annotations

import random

import pytest

from app.ai.mcts_tree import _move_key
from app.models import BoardType, GamePhase, GameStatus, Move, MoveType, Position
from app.rules.factory import get_rules_engine
from app.rules.mutable_state import MutableGameState, MutableMarker
from app.training.initial_state import create_initial_state


def _view(m: MutableGameState) -> dict:
    """Rules fields as the mutable view itself holds them (no cached state)."""
    s = m._build_immutable()
    return {
        "phase": s.current_phase,
        "player": s.current_player,
        "status": s.game_status,
        "winner": s.winner,
        "stacks": {k: tuple(v.rings) for k, v in s.board.stacks.items()},
        "markers": {k: v.player for k, v in s.board.markers.items()},
        "collapsed": dict(s.board.collapsed_spaces),
        "players": [(p.rings_in_hand, p.eliminated_rings, p.territory_spaces) for p in s.players],
        "chain": None if s.chain_capture_state is None else s.chain_capture_state.model_dump(),
        "must_move": s.must_move_from_stack_key,
        "pending": s.pending_line_reward_elimination,
        "lps": (
            s.lps_round_index,
            dict(s.lps_current_round_actor_mask),
            s.lps_current_round_first_player,
            s.lps_exclusive_player_for_completed_round,
            s.lps_consecutive_exclusive_rounds,
            s.lps_consecutive_exclusive_player,
        ),
        "history": len(s.move_history),
        "total_elim": s.total_rings_eliminated,
    }


def _engine_view(s) -> dict:
    m = MutableGameState.from_immutable(s)
    m._canonical = None
    return _view(m)


def _walk(board: BoardType, players: int, seed: int, plies: int):
    """Yield (state_before, move, state_after) along a seeded random game."""
    engine = get_rules_engine()
    rng = random.Random(seed)
    state = create_initial_state(board, players)
    for _ in range(plies):
        if state.game_status != GameStatus.ACTIVE:
            return
        move = rng.choice(engine.get_valid_moves(state, state.current_player))
        after = engine.apply_move(state, move)
        yield state, move, after
        state = after


@pytest.mark.parametrize(
    "board,players,seed",
    [(BoardType.SQUARE8, 2, 11), (BoardType.HEX8, 2, 12), (BoardType.SQUARE8, 3, 13)],
)
def test_make_unmake_matches_engine_along_a_game(board, players, seed):
    engine = get_rules_engine()
    walk = list(_walk(board, players, seed, 400))
    m = MutableGameState.from_immutable(walk[0][0])
    seen_types = set()
    for before, move, after in walk:
        seen_types.add(move.type)
        pre_view, pre_hash = _view(m), m.zobrist_hash
        undo = m.make_move(move)
        assert _view(m) == _engine_view(after)
        assert m.current_player == after.current_player
        assert m.current_phase == after.current_phase
        assert m.zobrist_hash == after.zobrist_hash
        assert m.is_game_over() == (after.game_status != GameStatus.ACTIVE)
        if after.game_status == GameStatus.ACTIVE:
            got = {_move_key(x) for x in engine.get_valid_moves(m._build_immutable(), m.current_player)}
            want = {_move_key(x) for x in engine.get_valid_moves(after, after.current_player)}
            assert got == want
        m.unmake_move(undo)
        assert _view(m) == pre_view
        assert m.zobrist_hash == pre_hash
        assert _engine_view(m.to_immutable()) == _engine_view(before)
        m.make_move(move)
    # The walk must exercise the phases the simplified model skipped.
    assert {MoveType.MOVE_STACK, MoveType.NO_LINE_ACTION, MoveType.NO_TERRITORY_ACTION} <= seen_types


def _first(board, players, seed, pred):
    for before, move, after in _walk(board, players, seed, 600):
        if pred(before, move, after):
            return before, move, after
    pytest.skip("pattern not reached in this seeded game")


def test_movement_continues_to_line_processing_not_next_turn():
    """A move_stack leads to the bookkeeping phases of the same turn."""
    before, move, after = _first(
        BoardType.SQUARE8, 2, 21,
        lambda b, m, a: m.type == MoveType.MOVE_STACK and a.current_player == m.player,
    )
    m = MutableGameState.from_immutable(before)
    m.make_move(move)
    assert m.current_player == move.player  # simplified model passed the turn here
    assert m.current_phase == after.current_phase != GamePhase.RING_PLACEMENT


def test_capture_chain_keeps_the_capturing_player():
    before, move, after = _first(
        BoardType.SQUARE8, 2, 22,
        lambda b, m, a: m.type == MoveType.OVERTAKING_CAPTURE and a.current_phase == GamePhase.CHAIN_CAPTURE,
    )
    m = MutableGameState.from_immutable(before)
    m.make_move(move)
    assert m.current_phase == GamePhase.CHAIN_CAPTURE
    assert m.current_player == move.player
    assert m.chain_capture_state == after.chain_capture_state


def test_territory_no_action_updates_lps_like_the_engine():
    before, move, after = _first(
        BoardType.SQUARE8, 2, 23, lambda b, m, a: m.type == MoveType.NO_TERRITORY_ACTION
    )
    m = MutableGameState.from_immutable(before)
    m.make_move(move)
    assert _view(m)["lps"] == _engine_view(after)["lps"]


def test_game_end_and_winner_follow_the_engine():
    walk = list(_walk(BoardType.SQUARE8, 2, 24, 2000))
    before, move, after = walk[-1]
    assert after.game_status != GameStatus.ACTIVE
    m = MutableGameState.from_immutable(before)
    assert not m.is_game_over()
    m.make_move(move)
    assert m.is_game_over()
    assert m.get_winner() == after.winner


def test_invalid_move_is_rejected_not_applied():
    state = create_initial_state(BoardType.SQUARE8, 2)
    m = MutableGameState.from_immutable(state)
    before = _view(m)
    bad = Move(id="x", type=MoveType.MOVE_STACK, player=1,
               from_pos=Position(x=0, y=0), to=Position(x=0, y=3))
    with pytest.raises((ValueError, RuntimeError)):
        m.make_move(bad)
    assert _view(m) == before
    assert m.to_immutable() is state


def test_copy_is_independent():
    walk = list(_walk(BoardType.HEX8, 2, 25, 30))
    m = MutableGameState.from_immutable(walk[0][0])
    clone = m.copy()
    clone.make_move(walk[0][1])
    assert m.to_immutable() is walk[0][0]
    assert _view(clone) == _engine_view(walk[0][2])


def test_simplified_mode_is_opt_in(monkeypatch):
    state = create_initial_state(BoardType.SQUARE8, 2)
    assert MutableGameState.from_immutable(state)._exact_rules is True
    monkeypatch.setenv("RINGRIFT_MUTABLE_SIMPLIFIED_SEARCH", "1")
    assert MutableGameState.from_immutable(state)._exact_rules is False


# --- RR-CANON-R173 stalemate tie-break (simplified-mode helper) -------------


def _bare_board(players: int, territory, eliminated, markers, hand=None, history=()):
    state = create_initial_state(BoardType.SQUARE8, players)
    m = MutableGameState.from_immutable(state)
    m._stacks.clear()
    m._markers.clear()
    m._collapsed.clear()
    cells = iter(f"{x},{y}" for y in range(8) for x in range(8))
    for pn, count in territory.items():
        for _ in range(count):
            m._collapsed[next(cells)] = pn
    for pn, count in markers.items():
        for _ in range(count):
            key = next(cells)
            x, y = map(int, key.split(","))
            m._markers[key] = MutableMarker(player=pn, position=Position(x=x, y=y))
    for pn, ps in m._players.items():
        ps.eliminated_rings = eliminated.get(pn, 0)
        ps.rings_in_hand = (hand or {}).get(pn, 0)
    m._move_history = list(history)
    return m


def _mv(t: MoveType, player: int) -> Move:
    return Move(id="h", type=t, player=player, to=Position(x=0, y=0))


def test_r173_compares_each_step_among_tied_players_only():
    # P1 and P2 tie on territory; P3 has far more eliminated rings but is
    # already out. Markers then decide between P1 and P2.
    m = _bare_board(3, territory={1: 2, 2: 2}, eliminated={1: 1, 2: 1, 3: 9},
                    markers={2: 1, 3: 5})
    assert m._resolve_stalemate_tiebreak(hand_counts_as_eliminated=False) == 2


def test_r173_rings_in_hand_count_only_when_converted():
    m = _bare_board(2, territory={}, eliminated={1: 3, 2: 2}, markers={}, hand={2: 2})
    assert m._resolve_stalemate_tiebreak(hand_counts_as_eliminated=False) == 1
    assert m._resolve_stalemate_tiebreak(hand_counts_as_eliminated=True) == 2


def test_r173_last_actor_is_the_latest_tied_player_with_a_turn_action():
    history = [
        _mv(MoveType.PLACE_RING, 1),
        _mv(MoveType.RECOVERY_SLIDE, 2),
        _mv(MoveType.NO_LINE_ACTION, 1),       # bookkeeping: does not count
        _mv(MoveType.SKIP_PLACEMENT, 1),       # voluntary skip: does not count
        _mv(MoveType.MOVE_STACK, 3),           # P3 is not tied
    ]
    m = _bare_board(3, territory={1: 1, 2: 1}, eliminated={}, markers={}, history=history)
    assert m._resolve_stalemate_tiebreak(hand_counts_as_eliminated=False) == 2


def test_r173_has_no_lowest_seat_fallback():
    m = _bare_board(2, territory={}, eliminated={}, markers={},
                    history=[_mv(MoveType.NO_PLACEMENT_ACTION, 1)])
    assert m._resolve_stalemate_tiebreak(hand_counts_as_eliminated=False) is None


def test_territory_victory_uses_the_states_own_minimum():
    state = create_initial_state(BoardType.SQUARE8, 2)
    state = state.model_copy(update={"territory_victory_minimum": 3})
    m = MutableGameState.from_immutable(state)
    for i in range(3):
        m._collapsed[f"{i},0"] = 1
    assert m._state_territory_minimum() == 3
    assert m._check_victory_conditions() is True
    assert m.winner == 1
