"""A configured random choice is distinct from a search that failed to choose."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import main
from app.ai import descent_ai, minimax_ai
from app.ai.descent_ai import DescentAI
from app.ai.inference_evidence import observe_search
from app.ai.mcts_ai import MCTSAI
from app.ai.mcts_tree import MCTSNode, MCTSNodeLite
from app.ai.minimax_ai import MinimaxAI
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType
from app.training.initial_state import create_initial_state


@pytest.fixture
def opening():
    state = create_initial_state(BoardType.SQUARE8, 2)
    moves = GameEngine.get_valid_moves(state, 1)
    return state, moves


def config():
    return AIConfig(difficulty=7, think_time=100, use_neural_net=False, randomness=0.0, rngSeed=1)


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize("fault", ["empty", "stale", "unvisited"])
def test_no_usable_mcts_search_is_reported(opening, incremental, fault):
    state, moves = opening
    ai = MCTSAI(1, config())
    move = moves[0].model_copy(update={"player": 2}) if fault == "stale" else moves[0]
    # The legacy win check follows real descendants and their untried actions.
    # Keep both variants faithful to the tree each search actually returns.
    root = MCTSNodeLite() if incremental else MCTSNode(state)
    if fault != "empty":
        if isinstance(root, MCTSNodeLite):
            child = MCTSNodeLite(parent=root, move=move)
        else:
            after = GameEngine.apply_move(state, moves[0], trace_mode=True)
            child = MCTSNode(after, parent=root, move=move)
        child.visits = 0 if fault == "unvisited" else 2
        root.children.append(child)
    with observe_search() as evidence:
        if isinstance(root, MCTSNodeLite):
            selected, _ = ai._select_best_move_incremental(root, moves, state)
        else:
            selected, _ = ai._select_best_move_legacy(root, moves, state)
    assert selected in moves
    assert evidence.failure == "search_incomplete"


@pytest.mark.parametrize("incremental", [False, True])
def test_descent_without_any_expansion_is_reported(opening, incremental, monkeypatch):
    state, moves = opening
    ai = DescentAI(1, config())
    clock = iter([0.0, 1.0])
    monkeypatch.setattr(descent_ai, "time", SimpleNamespace(time=lambda: next(clock, 1.0)))
    choose = ai._select_move_incremental if incremental else ai._select_move_legacy
    with observe_search() as evidence:
        selected = choose(state, moves)
    assert selected in moves
    assert evidence.failure == "search_incomplete"


@pytest.mark.parametrize("incremental", [False, True])
def test_minimax_expiry_before_first_depth_keeps_best_ordered_move(opening, incremental, monkeypatch):
    state, moves = opening
    ai = MinimaxAI(1, config())
    late = 0.1 + minimax_ai.FIRST_MOVE_EXTRA_SECONDS + 0.01
    clock = iter([0.0, late])
    monkeypatch.setattr(minimax_ai, "time", SimpleNamespace(time=lambda: next(clock, late)))
    ai._score_and_sort_moves = lambda *_: [(30.0, moves[1]), (5.0, moves[0])]
    choose = ai._select_move_incremental if incremental else ai._select_move_legacy
    with observe_search() as evidence:
        selected = choose(state, moves[:2])
    assert selected == moves[1]
    assert evidence.failure == "search_incomplete"


@pytest.mark.parametrize("kind", [MinimaxAI, DescentAI, MCTSAI])
def test_configured_exploration_is_not_a_fallback(opening, kind):
    state, moves = opening
    ai = kind(1, config())
    ai.should_pick_random_move = lambda: True
    with observe_search() as evidence:
        selected = ai.select_move(state)
    assert selected.type in {m.type for m in moves}
    assert evidence.failure is None


def test_service_refuses_to_attribute_empty_level7_search(opening, monkeypatch):
    state, _ = opening
    ai = MCTSAI(1, config())
    ai.should_pick_random_move = lambda: False
    ai._search_legacy = lambda s, moves: ai._select_best_move_legacy(SimpleNamespace(children=[]), moves, s)
    monkeypatch.setattr(main, "_create_ai_instance", lambda *a, **k: ai)
    payload = {"game_state": state.model_dump(mode="json", by_alias=True), "player_number": 1, "difficulty": 7}
    result = TestClient(main.app).post("/ai/move", json=payload).json()
    assert result["move"] is not None
    assert result["fallback_reason"] == "search_incomplete"
    assert result["model_id"] is None


@pytest.mark.parametrize("incremental", [False, True])
def test_minimax_orders_only_until_its_deadline(opening, incremental, monkeypatch):
    state, moves = opening
    ai = MinimaxAI(1, config())
    elapsed = 0.0
    calls = 0
    monkeypatch.setattr(minimax_ai, "time", SimpleNamespace(time=lambda: elapsed))
    monkeypatch.setattr(minimax_ai, "FIRST_MOVE_EXTRA_SECONDS", 0.0)

    def costly_eval(_):
        nonlocal elapsed, calls
        elapsed += 0.060
        calls += 1
        return float(calls)

    ai.evaluate_position = costly_eval
    choose = ai._select_move_incremental if incremental else ai._select_move_legacy
    with observe_search() as evidence:
        selected = choose(state, moves)
    assert calls == 2
    assert selected == moves[1]
    assert evidence.failure == "search_incomplete"


@pytest.mark.parametrize("incremental", [False, True])
def test_minimax_finishes_its_first_root_move_when_ordering_used_the_time(opening, incremental, monkeypatch):
    state, moves = opening
    ai = MinimaxAI(1, config())
    elapsed = 0.0
    monkeypatch.setattr(minimax_ai, "time", SimpleNamespace(time=lambda: elapsed))

    def order(*_):
        nonlocal elapsed
        elapsed = 0.15  # the think time is 0.1 s
        return [(30.0, moves[1]), (5.0, moves[0])]

    def evaluate(*_):
        nonlocal elapsed
        elapsed += 0.001
        return 0.0

    ai._score_and_sort_moves = order
    ai.evaluate_position = ai._evaluate_mutable = evaluate
    choose = ai._select_move_incremental if incremental else ai._select_move_legacy
    with observe_search() as evidence:
        selected = choose(state, moves[:2])
    assert evidence.failure is None
    assert selected == moves[1]  # and no second root move was started
    assert elapsed < 0.1 + minimax_ai.FIRST_MOVE_EXTRA_SECONDS
    assert ai.time_limit == pytest.approx(0.1)


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize("seconds_a_leaf, failure", [(0.03, None), (5.0, "search_incomplete")])
def test_minimax_first_root_move_too_wide_to_finish(opening, incremental, seconds_a_leaf, failure, monkeypatch):
    """Three rings on one stack open more ways to end the turn than fit in the time.

    The move is a searched one as soon as one of them was valued in time.
    """
    state, _ = opening
    player = state.current_player
    move = next(m for m in GameEngine.get_valid_moves(state, player) if m.placement_count == 3)
    other = next(m for m in GameEngine.get_valid_moves(state, player) if m.placement_count == 1)
    ai = MinimaxAI(player, config())
    elapsed = 0.0
    monkeypatch.setattr(minimax_ai, "time", SimpleNamespace(time=lambda: elapsed))
    monkeypatch.setattr(minimax_ai, "FIRST_MOVE_EXTRA_SECONDS", 0.0)
    ai._score_and_sort_moves = lambda *_: [(30.0, move), (5.0, other)]

    def evaluate(*_):
        nonlocal elapsed
        elapsed += seconds_a_leaf
        ai.nodes_visited = 99  # the clock is read every 100 nodes: the next one reads it
        return 0.0

    ai.evaluate_position = ai._evaluate_mutable = evaluate
    choose = ai._select_move_incremental if incremental else ai._select_move_legacy
    with observe_search() as evidence:
        selected = choose(state, [move, other])
    assert ai._search_aborted
    assert selected == move
    assert evidence.failure == failure
