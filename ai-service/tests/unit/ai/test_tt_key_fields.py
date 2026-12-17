"""The search's transposition key separates positions the Zobrist hash merges,
and both engines hash the phase the same way."""

from app.ai.tt_key import tt_key
from app.core.zobrist import ZobristHash
from app.models import BoardType, GamePhase
from app.rules.mutable_state import MutableGameState
from app.training.initial_state import create_initial_state


def _state():
    return create_initial_state(board_type=BoardType.SQUARE8, num_players=2)


def test_rings_in_hand_and_eliminations_change_the_key():
    a, b = _state(), _state()
    b.players[0].rings_in_hand -= 1
    b.players[1].eliminated_rings += 1
    h = ZobristHash().compute_initial_hash(a)
    assert ZobristHash().compute_initial_hash(b) == h  # the hash alone merges them
    assert tt_key(a, h) != tt_key(b, h)
    assert tt_key(a, h) == tt_key(_state(), h)


def test_mutable_and_immutable_states_give_the_same_key():
    s = _state()
    m = MutableGameState.from_immutable(s)
    assert tt_key(m, m.zobrist_hash) == tt_key(s, m.zobrist_hash)


def test_phase_hash_is_the_same_for_enum_and_value():
    z = ZobristHash()
    assert z.get_phase_hash(GamePhase.MOVEMENT) == z.get_phase_hash("movement")


def test_search_keys_separate_pending_costs_phase_and_terminal_context():
    from app.models import GameStatus

    base = _state()
    base.current_phase = GamePhase.LINE_PROCESSING
    h = ZobristHash().compute_initial_hash(base)
    for field, value in (
        ("pending_line_reward_elimination", True),
        ("current_player", 2),
        ("current_phase", GamePhase.TERRITORY_PROCESSING),
        ("lps_consecutive_exclusive_rounds", 2),
        ("lps_current_round_actor_mask", {1: True}),
        ("rules_options", {"swapRuleEnabled": True}),
        ("rules_options", {"analysis": {"nested": [1]}}),
        ("victory_threshold", 12),
        ("game_status", GameStatus.COMPLETED),
    ):
        other = base.model_copy(update={field: value})
        assert tt_key(other, h) != tt_key(base, h), field
        mutable = MutableGameState.from_immutable(other)
        assert tt_key(mutable, h) == tt_key(other, h), field
        assert tt_key(mutable.copy(), h) == tt_key(other, h), field
        assert tt_key(mutable.to_immutable(), h) == tt_key(other, h), field


def test_territory_ownership_is_spatial_even_when_totals_match():
    a, b = _state(), _state()
    a.board.collapsed_spaces = {"0,0": 1, "6,6": 2}
    b.board.collapsed_spaces = {"0,0": 2, "6,6": 1}
    h = ZobristHash().compute_initial_hash(a)
    assert h == ZobristHash().compute_initial_hash(b)
    assert tt_key(a, h) != tt_key(b, h)
    assert tt_key(MutableGameState.from_immutable(a), h) == tt_key(a, h)


def test_chain_origin_and_territory_payment_change_legal_continuations():
    from app.models import ChainCaptureState, Move, MoveType, Position

    s = _state()
    s.current_phase = GamePhase.CHAIN_CAPTURE
    start = Position(x=0, y=0)
    end = Position(x=4, y=4)
    chain = ChainCaptureState(
        playerNumber=1, startPosition=start, currentPosition=end,
        segments=[], availableMoves=[], visitedPositions=["0,0", "4,4"],
    )
    a = s.model_copy(update={"chain_capture_state": chain})
    b = s.model_copy(update={"chain_capture_state": chain.model_copy(update={"current_position": start})})
    h = ZobristHash().compute_initial_hash(a)
    assert tt_key(a, h) != tt_key(b, h)
    s.current_phase = GamePhase.TERRITORY_PROCESSING
    claim = Move(id="claim", type=MoveType.CHOOSE_TERRITORY_OPTION, player=1, to=start, move_number=3)
    skip = claim.model_copy(update={"type": MoveType.NO_LINE_ACTION})
    h = ZobristHash().compute_initial_hash(s)
    assert tt_key(s.model_copy(update={"move_history": [claim]}), h) != tt_key(
        s.model_copy(update={"move_history": [skip]}), h
    )
