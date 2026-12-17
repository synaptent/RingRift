"""A wide node cannot prove a forced outcome against the side still choosing."""

from types import SimpleNamespace

import pytest

from app.ai.descent_ai import DescentAI, NodeStatus
from app.ai.tt_key import tt_key
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, GameStatus
from app.rules.mutable_state import MutableGameState
from app.training.initial_state import create_initial_state


@pytest.mark.parametrize("mutable", [False, True])
@pytest.mark.parametrize("player", [1, 2])
@pytest.mark.parametrize("tail", ["saved", "discarded", "complete"])
def test_backing_up_known_children_requires_all_choices(monkeypatch, mutable, player, tail):
    state = create_initial_state(BoardType.SQUARE19, 2)
    ai = DescentAI(player, AIConfig(difficulty=6, use_neural_net=False, randomness=0, rngSeed=1))
    choices = GameEngine.get_valid_moves(state, 1)[:8 if tail == "complete" else 9]
    assert len(choices) >= 8
    if tail == "discarded":
        ai._pw_max_remaining_store = 0
    ai.rules_engine = SimpleNamespace(get_valid_moves=lambda *_: choices, apply_move=GameEngine.apply_move)
    monkeypatch.setattr(ai, "evaluate_position", lambda *_: 0.0)
    monkeypatch.setattr(ai, "_evaluate_mutable", lambda *_: 0.0)
    position = MutableGameState.from_immutable(state) if mutable else state
    search = ai._descent_iteration_mutable if mutable else ai._descent_iteration
    key = tt_key(position, position.zobrist_hash) if mutable else ai._get_state_key(state)

    # Give search actual child positions with controlled, already solved
    # subtrees. The first eight lose for seat 1. The ninth, if present, wins.
    for index, move in enumerate(choices):
        if mutable:
            undo = position.make_move(move)
            child = tt_key(position, position.zobrist_hash)
            position.unmake_move(undo)
        else:
            child = ai._get_state_key(GameEngine.apply_move(state, move))
        wins = (index == 8) == (player == 1)
        status = NodeStatus.PROVEN_WIN if wins else NodeStatus.PROVEN_LOSS
        ai.transposition_table.put(child, (1.0 if wins else -1.0, {}, status, [], 1))

    assert search(position) == 0
    for _ in range(8):
        value = search(position)
    entry = ai.transposition_table.get(key)
    assert len(entry[1]) == 8
    assert all(abs(child[1]) == 1 for child in entry[1].values())
    if tail == "complete":
        assert entry[2] == (NodeStatus.PROVEN_LOSS if player == 1 else NodeStatus.PROVEN_WIN)
        assert value == (-1 if player == 1 else 1)
        return

    assert entry[2] == NodeStatus.HEURISTIC
    assert -1 < value < 1
    if tail == "saved":
        for _ in range(14):
            value = search(position)
        entry = ai.transposition_table.get(key)
        assert len(entry[1]) == 9
        assert entry[2] == (NodeStatus.PROVEN_WIN if player == 1 else NodeStatus.PROVEN_LOSS)
        assert value == (1 if player == 1 else -1)


@pytest.mark.parametrize("mutable", [False, True])
@pytest.mark.parametrize("player", [1, 2])
def test_unexamined_move_prevents_terminal_extreme_at_initial_expansion(monkeypatch, mutable, player):
    state = create_initial_state(BoardType.SQUARE19, 2)
    ai = DescentAI(player, AIConfig(difficulty=6, use_neural_net=False, randomness=0, rngSeed=1))
    choices = GameEngine.get_valid_moves(state, 1)[:9]
    ai.rules_engine = SimpleNamespace(
        get_valid_moves=lambda *_: choices,
        apply_move=lambda *_: state.model_copy(update={"game_status": GameStatus.COMPLETED, "winner": 2}),
    )
    if mutable:
        position = MutableGameState.from_immutable(state)
        make_move = position.make_move

        def losing_child(move):
            undo = make_move(move)
            position._game_status = GameStatus.COMPLETED
            position._winner = 2
            return undo

        monkeypatch.setattr(position, "make_move", losing_child)
        value = ai._descent_iteration_mutable(position)
    else:
        value = ai._descent_iteration(state)
    assert -1 < value < 1
    assert (value < 0) == (player == 1)
