"""ExactMutableGameState make/unmake follows the rules engine exactly.

``MutableGameState`` ends the turn after any movement or capture and keeps its
own LPS counters; the differential harness (scripts/mutable_state_parity.py)
found 79% of its actions diverging from ``RulesEngine.apply_move``. Other AIs
still use it, so it must stay unchanged; these tests pin the exact variant.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from app.ai.mcts_tree import _move_key
from app.models import BoardType, GamePhase, GameStatus, Move, MoveType, Position
from app.rules.factory import get_rules_engine
from app.rules.exact_mutable_state import ExactMutableGameState
from app.training.initial_state import create_initial_state


def _view(m: ExactMutableGameState) -> dict:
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
    m = ExactMutableGameState.from_immutable(s)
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
    m = ExactMutableGameState.from_immutable(walk[0][0])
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
    m = ExactMutableGameState.from_immutable(before)
    m.make_move(move)
    assert m.current_player == move.player  # simplified model passed the turn here
    assert m.current_phase == after.current_phase != GamePhase.RING_PLACEMENT


def test_capture_chain_keeps_the_capturing_player():
    before, move, after = _first(
        BoardType.SQUARE8, 2, 22,
        lambda b, m, a: m.type == MoveType.OVERTAKING_CAPTURE and a.current_phase == GamePhase.CHAIN_CAPTURE,
    )
    m = ExactMutableGameState.from_immutable(before)
    m.make_move(move)
    assert m.current_phase == GamePhase.CHAIN_CAPTURE
    assert m.current_player == move.player
    assert m.chain_capture_state == after.chain_capture_state


def test_territory_no_action_updates_lps_like_the_engine():
    before, move, after = _first(
        BoardType.SQUARE8, 2, 23, lambda b, m, a: m.type == MoveType.NO_TERRITORY_ACTION
    )
    m = ExactMutableGameState.from_immutable(before)
    m.make_move(move)
    assert _view(m)["lps"] == _engine_view(after)["lps"]


def test_game_end_and_winner_follow_the_engine():
    walk = list(_walk(BoardType.SQUARE8, 2, 24, 2000))
    before, move, after = walk[-1]
    assert after.game_status != GameStatus.ACTIVE
    m = ExactMutableGameState.from_immutable(before)
    assert not m.is_game_over()
    m.make_move(move)
    assert m.is_game_over()
    assert m.get_winner() == after.winner


def test_invalid_move_is_rejected_not_applied():
    state = create_initial_state(BoardType.SQUARE8, 2)
    m = ExactMutableGameState.from_immutable(state)
    before = _view(m)
    bad = Move(id="x", type=MoveType.MOVE_STACK, player=1,
               from_pos=Position(x=0, y=0), to=Position(x=0, y=3))
    with pytest.raises((ValueError, RuntimeError)):
        m.make_move(bad)
    assert _view(m) == before
    assert m.to_immutable() is state


def test_copy_is_independent():
    walk = list(_walk(BoardType.HEX8, 2, 25, 30))
    m = ExactMutableGameState.from_immutable(walk[0][0])
    clone = m.copy()
    clone.make_move(walk[0][1])
    assert m.to_immutable() is walk[0][0]
    assert _view(clone) == _engine_view(walk[0][2])


def test_direct_lps_write_drops_the_cached_engine_state():
    state = create_initial_state(BoardType.SQUARE8, 2)
    m = ExactMutableGameState.from_immutable(state)
    m.lps_round_index = 7
    assert m.to_immutable().lps_round_index == 7
    assert state.lps_round_index != 7


def test_only_minimax_uses_the_exact_state():
    """Other AIs keep the simplified MutableGameState and its results."""
    app = Path(__file__).resolve().parents[3] / "app"
    users = {
        p.relative_to(app).as_posix()
        for p in app.rglob("*.py")
        if "exact_mutable_state" in p.read_text(encoding="utf-8", errors="ignore")
    }
    assert users == {"ai/minimax_ai.py"}
