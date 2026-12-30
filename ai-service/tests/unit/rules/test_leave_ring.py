"""``rulesOptions.leaveRing``: a stack may leave its top or bottom ring instead of a marker.

The positions are those of tests/unit/leaveRing.test.ts. Whole games are compared with
TypeScript by scripts/check_optional_rules_parity.py --leave-ring.
"""

from __future__ import annotations

import random

import pytest

from app.ai.mcts_tree import _move_key
from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, GameState, GameStatus, MarkerInfo, Move, MoveType, Position, RingStack
from app.models.game_record import MoveRecord, _generate_rrn, parse_rrn_move
from app.notation.algebraic import algebraic_to_move, move_to_algebraic
from app.rules.core import hash_game_state
from app.rules.default_engine import DefaultRulesEngine
from app.rules.mutable_state import MutableGameState
from app.rules.serialization import deserialize_move, serialize_move
from app.training.initial_state import create_initial_state

STEPS = (MoveType.MOVE_STACK, MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT)
EITHER = {"scoring": "multiplier", "pointsTarget": 1000, "leaveRing": "either"}


def _position(stacks, markers=(), rules=EITHER) -> GameState:
    """8x8, player 1 to move a stack. The rings of a stack from the top down, as TypeScript writes them."""
    state = create_initial_state(BoardType.SQUARE8, 2)
    state = GameState.model_validate(
        {**state.model_dump(by_alias=True), "rulesOptions": rules, "currentPhase": GamePhase.MOVEMENT}
    )
    for x, y, *rings in stacks:
        cap = next((i for i, ring in enumerate(rings) if ring != rings[0]), len(rings))
        state.board.stacks[f"{x},{y}"] = RingStack(
            position=Position(x=x, y=y), rings=rings[::-1], stackHeight=len(rings), capHeight=cap,
            controllingPlayer=rings[0],
        )
    for x, y, who in markers:
        at = Position(x=x, y=y)
        state.board.markers[at.to_key()] = MarkerInfo(player=who, position=at, type="regular")
    return state


def _step(state: GameState, start, end, leaves=None, over=None) -> Move:
    kinds = STEPS[1:] if over else STEPS[:1]
    return next(
        m for m in GameEngine.get_valid_moves(state, state.current_player)
        if m.type in kinds and m.from_pos.to_key() == start and m.to.to_key() == end and m.leaves == leaves
        and (not over or m.capture_target.to_key() == over)
    )


def _play(state: GameState, move: Move) -> GameState:
    """The next state. The light search state reaches the same board, and takes the move back."""
    light = MutableGameState.from_immutable(state)
    before = hash_game_state(light.to_immutable())
    undo = light.make_move(move)
    after = GameEngine.apply_move(state, move)
    assert _rings(light.to_immutable()) == _rings(after)
    light.unmake_move(undo)
    assert hash_game_state(light.to_immutable()) == before
    return after


def _rings(state: GameState):
    board = state.board
    return (
        {key: stack.rings[::-1] for key, stack in board.stacks.items()},
        {key: marker.player for key, marker in board.markers.items()},
        [p.eliminated_rings for p in state.players],
    )


def test_each_step_leaves_a_marker_or_a_ring():
    state = _position([(0, 0, 1, 2), (4, 4, 1, 1), (7, 0, 1), (3, 7, 2)])
    found: dict[str, set] = {}
    for move in GameEngine.get_valid_moves(state, 1):
        found.setdefault(move.from_pos.to_key(), set()).add(move.leaves)
    assert found == {"0,0": {None, "top", "bottom"}, "4,4": {None, "top"}, "7,0": {None}}


def test_without_the_option_only_markers_stay():
    state = _position([(0, 0, 1, 2), (3, 7, 2)], rules={"scoring": "multiplier"})
    assert {m.leaves for m in GameEngine.get_valid_moves(state, 1)} == {None}
    move = _step(state, "0,0", "0,2").model_copy(update={"leaves": "top"})
    assert not DefaultRulesEngine().validate_move(state, move)


@pytest.mark.parametrize(("leaves", "board", "markers"), [
    (None, {"0,3": [1, 2, 1]}, {"0,0": 1}),
    ("top", {"0,0": [1], "0,3": [2, 1]}, {}),
    ("bottom", {"0,0": [1], "0,3": [1, 2]}, {}),
])
def test_the_ring_that_stays_is_a_stack(leaves, board, markers):
    state = _position([(0, 0, 1, 2, 1), (7, 7, 2)])
    stacks, left, _ = _rings(_play(state, _step(state, "0,0", "0,3", leaves)))
    stacks.pop("7,7")
    assert (stacks, left) == (board, markers)


def test_distance_goes_by_the_height_at_the_start():
    state = _position([(0, 0, 1, 2, 1), (7, 7, 2)])
    assert not [m for m in GameEngine.get_valid_moves(state, 1) if m.to.to_key() in ("0,1", "0,2")]


@pytest.mark.parametrize(("leaves", "stays", "goes"), [(None, None, [2, 1]), ("top", [1], [1]), ("bottom", [1], [2])])
def test_a_marker_takes_the_ring_that_is_on_top_after_the_step(leaves, stays, goes):
    """The lost ring counts for the player who moved, also if it is the other player's."""
    state = _position([(0, 0, 1, 2, 1), (7, 7, 2)], markers=[(0, 3, 2)])
    stacks, _, out = _rings(_play(state, _step(state, "0,0", "0,3", leaves)))
    assert (stacks.get("0,0"), stacks["0,3"], out) == (stays, goes, [1, 0])


def test_a_jump_uses_the_cap_at_the_start_and_can_go_on():
    """Two rings of player 1 may take from a cap of two, even though one of them stays behind."""
    state = _position([(0, 0, 1, 1), (0, 2, 2, 2), (3, 4, 2), (7, 7, 2)])
    state = _play(state, _step(state, "0,0", "0,4", "top", over="0,2"))
    stacks, _, _ = _rings(state)
    assert (stacks["0,0"], stacks["0,2"], stacks["0,4"]) == ([1], [2], [1, 2])
    assert (state.current_phase, state.current_player) == (GamePhase.CHAIN_CAPTURE, 1)
    assert {m.leaves for m in GameEngine.get_valid_moves(state, 1)} == {None, "top", "bottom"}


def test_the_jumps_end_when_the_other_player_comes_to_the_top():
    state = _position([(0, 0, 1, 2), (0, 2, 2), (3, 4, 2), (7, 7, 2)])
    state = _play(state, _step(state, "0,0", "0,4", "top", over="0,2"))
    assert _rings(state)[0]["0,4"] == [2, 2]
    assert state.current_phase != GamePhase.CHAIN_CAPTURE


@pytest.mark.parametrize("step", STEPS)
def test_search_and_export_keep_all_three_choices(step):
    from types import SimpleNamespace

    from app.training.equal_games import game_key
    from app.training.search_policy import action_policy, search_key

    if step == MoveType.CONTINUE_CAPTURE_SEGMENT:
        state = _position([(0, 0, 1, 1), (0, 2, 2, 2), (3, 4, 2), (7, 7, 2)])
        state = _play(state, _step(state, "0,0", "0,4", "top", over="0,2"))
    else:
        state = _position([(0, 0, 1, 2), (0, 2, 2), (7, 7, 2)])
    legal = [m for m in GameEngine.get_valid_moves(state, 1) if m.type == step]
    options = [m for m in legal if m.to == legal[0].to and m.from_pos == legal[0].from_pos]
    assert {m.leaves for m in options} == {None, "top", "bottom"}
    policy = action_policy(SimpleNamespace(move=m, visit_count=i) for i, m in enumerate(options, 1))
    assert [policy[search_key(m)] for m in options] == pytest.approx([1 / 6, 2 / 6, 3 / 6])
    keys = {m.leaves: game_key(state, [m]) for m in options}
    assert len(set(keys.values())) == 3
    # Appending to a fresh marker-only record must still allow both ring choices.
    for m in options:
        assert game_key(state, [m], {keys[None]}) == keys[m.leaves]


def test_the_choice_is_kept_in_every_written_form():
    state = _position([(0, 0, 1, 2), (0, 2, 2), (7, 7, 2)])
    for move in (_step(state, "0,0", "2,0", "bottom"), _step(state, "0,0", "0,3", "top", over="0,2")):
        marker = move.model_copy(update={"leaves": None})
        assert _move_key(move) != _move_key(marker)
        assert deserialize_move(serialize_move(move)).leaves == move.leaves
        assert "leaves" not in serialize_move(marker)
        record = MoveRecord.from_move(move)
        assert record.leaves == move.leaves
        text = _generate_rrn(record, BoardType.SQUARE8)
        assert text == f"{_generate_rrn(MoveRecord.from_move(marker), BoardType.SQUARE8)}[{move.leaves}]"
        assert parse_rrn_move(text, BoardType.SQUARE8) == (move.type, move.from_pos, move.to)
        written = move_to_algebraic(move, BoardType.SQUARE8)
        assert algebraic_to_move(written, state, 1, 1).leaves == move.leaves


@pytest.mark.parametrize("seed", range(4))
def test_the_mutators_and_the_search_state_agree_with_the_engine(seed):
    state = create_initial_state(BoardType.SQUARE8, 2)
    state = GameState.model_validate({**state.model_dump(by_alias=True), "rulesOptions": EITHER})
    engine, choose = DefaultRulesEngine(), random.Random(seed)
    left = 0
    for _ in range(120):
        if state.game_status != GameStatus.ACTIVE:
            break
        moves = engine.get_valid_moves(state, state.current_player)
        rings = [m for m in moves if m.leaves]
        move = choose.choice(rings if rings and choose.random() < 0.6 else moves)
        left += bool(move.leaves)
        assert engine.validate_move(state, move)
        mutated = engine._apply_move_with_mutators(state, move)
        # The search state takes some later steps of a turn, such as a claim, differently.
        state = _play(state, move) if move.type in STEPS else GameEngine.apply_move(state, move)
        assert _rings(mutated) == _rings(state)
    assert left > 5
