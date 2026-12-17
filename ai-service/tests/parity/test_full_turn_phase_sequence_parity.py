"""R070/R075. Exercise the real Python turn engine, including forced records.

Build the test position before the turn starts. Use legal placement and
movement history for each optional capture and require exact phase order.
"""

import pytest

from app.game_engine import GameEngine
from app.models import GamePhase, GameState, MarkerInfo, MoveType, Position, RingStack
from app.rules.default_engine import DefaultRulesEngine
from app.rules.serialization import compute_s_invariant
from app.training.initial_state import create_initial_state


def position(*, chain: bool = False, line: bool = False) -> GameState:
    state = create_initial_state(num_players=4 if chain else 2)
    for seat, y in [(2, 4)] + ([(3, 6)] if chain else []):
        pos = Position(x=3, y=y)
        state.board.stacks[pos.to_key()] = RingStack(
            position=pos, rings=[seat], stackHeight=1, capHeight=1, controllingPlayer=seat
        )
        state.players[seat - 1].rings_in_hand -= 1
    if line:
        for x in range(3):
            pos = Position(x=x, y=3)
            state.board.markers[pos.to_key()] = MarkerInfo(player=1, position=pos, type="regular")
    return state


def take(state: GameState, kind: MoveType, y: int | None = None) -> GameState:
    assert state.current_player == 1
    moves = GameEngine.get_valid_moves(state, 1)
    if not moves:
        reason = GameEngine.get_phase_requirement(state, 1)
        assert reason is not None
        moves = [GameEngine.synthesize_bookkeeping_move(reason, state)]
    matches = [
        m
        for m in moves
        if m.type == kind
        and (y is None or m.to == Position(x=3, y=y))
        and (kind != MoveType.PLACE_RING or m.placement_count == 1)
    ]
    assert len(matches) == 1, (state.current_phase, kind, [(m.type, m.to) for m in moves][:10])
    move = matches[0]
    assert DefaultRulesEngine().validate_move(state, move)
    assert move.move_number == len(state.move_history) + 1
    after = GameEngine.apply_move(state, move)
    assert len(after.move_history) == move.move_number
    return after


def landing(**kwargs: bool) -> GameState:
    placed = take(position(**kwargs), MoveType.PLACE_RING, 1)
    assert placed.current_phase == GamePhase.MOVEMENT
    moved = take(placed, MoveType.MOVE_STACK, 3)
    assert moved.current_phase == GamePhase.CAPTURE
    return moved


class TestPhaseSequenceOrder:
    def test_movement_to_capture_transition(self) -> None:
        state = landing()
        options = GameEngine.get_valid_moves(state, 1)
        assert {m.type for m in options} == {MoveType.OVERTAKING_CAPTURE, MoveType.SKIP_CAPTURE}
        assert all(m.from_pos == Position(x=3, y=3) for m in options if m.capture_target)

    def test_capture_to_chain_or_next_phase_transition(self) -> None:
        first = take(landing(chain=True), MoveType.OVERTAKING_CAPTURE, 5)
        assert first.current_phase == GamePhase.CHAIN_CAPTURE
        second = take(first, MoveType.CONTINUE_CAPTURE_SEGMENT, 7)
        assert second.current_phase == GamePhase.LINE_PROCESSING
        assert second.board.stacks["3,7"].stack_height == 3

    def test_line_processing_to_territory_transition(self) -> None:
        state = take(landing(line=True), MoveType.OVERTAKING_CAPTURE, 5)
        assert state.current_phase == GamePhase.LINE_PROCESSING
        # Exactly four markers require process_line, then a one-ring payment.
        pending = take(state, MoveType.PROCESS_LINE)
        assert pending.current_phase == GamePhase.LINE_PROCESSING
        assert pending.pending_line_reward_elimination
        paid = take(pending, MoveType.ELIMINATE_RINGS_FROM_STACK)
        assert not paid.pending_line_reward_elimination
        assert paid.current_phase == GamePhase.LINE_PROCESSING
        assert take(paid, MoveType.NO_LINE_ACTION).current_phase == GamePhase.TERRITORY_PROCESSING
        assert paid.board.stacks["3,5"].stack_height == 1

    def test_cannot_move_through_a_stack_or_capture_from_placement(self) -> None:
        state = take(position(), MoveType.PLACE_RING, 1)
        move = next(
            m
            for m in GameEngine.get_valid_moves(state, 1)
            if m.type == MoveType.MOVE_STACK and m.to == Position(x=3, y=3)
        )
        with pytest.raises(ValueError, match="Invalid stack movement"):
            GameEngine.apply_move(state, move.model_copy(update={"to": Position(x=3, y=5)}))
        invalid = landing()
        invalid.move_history = invalid.move_history[:-1]
        capture = next(m for m in GameEngine.get_valid_moves(landing(), 1) if m.type == MoveType.OVERTAKING_CAPTURE)
        with pytest.raises(ValueError, match="Invalid capture segment"):
            GameEngine.apply_move(invalid, capture)


class TestMultiPhaseSequence:
    def test_capture_to_line_to_end_sequence(self) -> None:
        state = landing(line=True)
        sequence = [
            (MoveType.OVERTAKING_CAPTURE, 5, GamePhase.LINE_PROCESSING),
            (MoveType.PROCESS_LINE, None, GamePhase.LINE_PROCESSING),
            (MoveType.ELIMINATE_RINGS_FROM_STACK, None, GamePhase.LINE_PROCESSING),
            (MoveType.NO_LINE_ACTION, None, GamePhase.TERRITORY_PROCESSING),
            (MoveType.NO_TERRITORY_ACTION, None, GamePhase.RING_PLACEMENT),
        ]
        for kind, y, expected in sequence:
            state = take(state, kind, y)
            assert state.current_phase == expected
        assert state.current_player == 2
        assert state.players[0].territory_spaces == 4
        assert state.players[0].eliminated_rings == 1

    def test_phase_order_canonical_compliance(self) -> None:
        state = landing()
        state = take(state, MoveType.SKIP_CAPTURE)
        assert state.current_phase == GamePhase.LINE_PROCESSING
        state = take(state, MoveType.NO_LINE_ACTION)
        assert state.current_phase == GamePhase.TERRITORY_PROCESSING
        state = take(state, MoveType.NO_TERRITORY_ACTION)
        assert state.current_phase == GamePhase.RING_PLACEMENT
        assert state.current_player == 2
        assert [m.move_number for m in state.move_history] == list(range(1, 6))


class TestSMetricMonotonicity:
    def test_s_metric_non_decreasing_after_capture(self) -> None:
        state = landing()
        before = compute_s_invariant(state)
        captured = take(state, MoveType.OVERTAKING_CAPTURE, 5)
        assert compute_s_invariant(captured) == before + 1
        assert captured.board.stacks["3,5"].stack_height == 2
        assert captured.total_rings_eliminated == 0
