"""R075, R143–145 decision legality, using real two-region geometry."""

import pytest

from app.game_engine import GameEngine
from app.models import GamePhase, MarkerInfo, MoveType, Position, RingStack
from app.training.initial_state import create_initial_state


def options(state):
    return GameEngine._get_territory_processing_moves(state, 1)


@pytest.fixture
def corners():
    state = create_initial_state()
    state.current_phase = GamePhase.TERRITORY_PROCESSING
    for x, y, p, height in (
        (0, 0, 2, 1),
        (7, 7, 2, 1),
        (2, 3, 2, 1),
        (3, 3, 1, 2),
        (4, 4, 1, 1),
    ):
        pos = Position(x=x, y=y)
        state.board.stacks[pos.to_key()] = RingStack(
            position=pos,
            rings=[p] * height,
            controllingPlayer=p,
            capHeight=height,
            stackHeight=height,
        )
        state.players[p - 1].rings_in_hand -= height
    for x, y in ((1, 0), (0, 1), (6, 7), (7, 6)):
        pos = Position(x=x, y=y)
        state.board.markers[pos.to_key()] = MarkerInfo(
            position=pos, player=2, type="regular"
        )
    first, second, skip = options(state)
    pending = GameEngine.apply_move(state, first)
    pay = next(m for m in options(pending) if m.to.x == 3)
    return state, first, second, skip, pending, pay


def reject(state, move):
    before = state.model_dump()
    for trace in (False, True):
        with pytest.raises(ValueError, match=r"(?i)territory"):
            GameEngine.apply_move(state, move, trace_mode=trace)
    assert state.model_dump() == before


def test_two_paid_claims(corners):
    _, _, second, _, pending, pay = corners
    assert pending.players[0].territory_spaces == 3
    assert pay.eliminated_rings == ({"player": 1, "count": 2},)
    after = GameEngine.apply_move(pending, pay)
    assert "3,3" not in after.board.stacks
    assert [m.type for m in options(after)] == [
        MoveType.CHOOSE_TERRITORY_OPTION,
        MoveType.SKIP_TERRITORY_PROCESSING,
    ]
    last = GameEngine.apply_move(after, second)
    (final_payment,) = options(last)
    end = GameEngine.apply_move(last, final_payment)
    assert end.players[0].eliminated_rings == 5
    assert end.players[0].territory_spaces == 6
    assert end.current_player == 2


def test_claim_must_match_the_actual_region(corners):
    state, first, second, *_ = corners
    (region,) = first.disconnected_regions
    extended = region.model_copy(
        update={"spaces": [*region.spaces, Position(x=2, y=3)]}
    )
    for payload in [(extended,), (region, region), ()]:
        reject(state, first.model_copy(update={"disconnected_regions": payload}))
    reject(state, first.model_copy(update={"to": second.to}))
    state.board.markers.clear()
    reject(state, first)


def test_forced_no_action_vs_voluntary_skip(corners):
    state, _, _, skip, _, _ = corners
    none = skip.model_copy(update={"type": MoveType.NO_TERRITORY_ACTION})
    reject(state, none)
    GameEngine.apply_move(state, skip)
    state.board.markers.clear()
    reject(state, skip)
    GameEngine.apply_move(state, none)


def test_no_unearned_or_skipped_payment(corners):
    state, _, second, skip, pending, pay = corners
    reject(state, pay)
    for move in [
        second,
        skip,
        skip.model_copy(update={"type": MoveType.NO_TERRITORY_ACTION}),
    ]:
        reject(pending, move)


def test_exact_stack_context_and_cap_cost(corners):
    _, _, _, _, pending, pay = corners
    reject(pending, pay.model_copy(update={"to": Position(x=2, y=3)}))
    reject(pending, pay.model_copy(update={"elimination_context": "line"}))
    for player, count in [(1, 1), (2, 2)]:
        reject(
            pending,
            pay.model_copy(
                update={"eliminated_rings": ({"player": player, "count": count},)}
            ),
        )


def test_recovery_requires_one_buried_ring(corners):
    state, first, *_ = corners
    state.move_history = [first.model_copy(update={"type": MoveType.RECOVERY_SLIDE})]
    del state.board.stacks["4,4"]
    state.board.stacks["3,3"] = state.board.stacks["3,3"].model_copy(
        update={"rings": [1, 2], "cap_height": 1, "controlling_player": 2}
    )
    pending = GameEngine.apply_move(state, first)
    (pay,) = options(pending)
    assert pay.elimination_context == "recovery"
    reject(pending, pay.model_copy(update={"elimination_context": "territory"}))
    end = GameEngine.apply_move(pending, pay)
    assert end.board.stacks["3,3"].rings == [2]


def test_border_or_beneficiary_label_never_controls_award(corners):
    state, first, *_ = corners
    assert first.disconnected_regions[0].controlling_player == 2
    for label in (0, 1, 2, 3):
        move = first.model_copy(deep=True)
        move.disconnected_regions[0].controlling_player = label
        if label in (1, 2):
            result = GameEngine.apply_move(state, move)
            assert list(result.board.collapsed_spaces.values()) == [1, 1, 1]
        else:
            reject(state, move)
