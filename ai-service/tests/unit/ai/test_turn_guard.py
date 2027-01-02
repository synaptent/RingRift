"""turn_guard: first steps judged as GameEngine would, and any method held to them."""

from __future__ import annotations

import random

import pytest
from fastapi.testclient import TestClient

from app.ai import (
    fast_turn_search as fts,
    turn_guard,
)
from app.ai.base import BaseAI
from app.ai.descent_ai import DescentAI
from app.ai.mcts_tree import _move_key
from app.ai.random_ai import RandomAI
from app.ai.turn_tactics import _moves_for
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, GameStatus, Move, MoveType, TurnPoints
from app.rules.standard_rules import rules_for_new_game
from app.training.initial_state import create_initial_state
from tests.unit.ai import turn_search_compare as tsc
from tests.unit.ai.test_fast_turn_search import _load, core, use_core

ACTIVE = GameStatus.ACTIVE


class _TooLong(Exception):
    pass


def _endings(state, player, budget):
    """Every way to finish the turn, by GameEngine alone."""
    todo = [state]
    while todo:
        now = todo.pop()
        if now.game_status != ACTIVE or now.current_player != player:
            yield now
            continue
        for move in _moves_for(now):
            budget[0] -= 1
            if budget[0] < 0:
                raise _TooLong
            todo.append(GameEngine.apply_move(now, move))


def _by_engine(state, move, player, budget):
    """Can the turn after ``move`` end without the opponent winning next turn?"""
    for end in _endings(GameEngine.apply_move(state, move), player, budget):
        if end.game_status != ACTIVE:
            if end.winner in (None, player):
                return True
        elif not any(e.winner == end.current_player for e in _endings(end, end.current_player, budget)):
            return True
    return False


@pytest.mark.parametrize("board, ring", [
    (BoardType.SQUARE8, None), (BoardType.HEX8, None), (BoardType.SQUARE8, "either"), (BoardType.HEX8, "jumps"),
])
def test_first_steps_match_the_engine(use_core, board, ring):
    seen = {True: 0, False: 0}
    for seed in range(60):
        rng = random.Random(seed)
        state = tsc.random_board(board, rng, ring=ring)
        if state.game_status != ACTIVE:
            continue
        me = state.current_player
        # With rings left behind, a few made-up positions have turns without end: what is judged by then counts.
        judged = fts.judge_first_steps(state, me, 1 if ring else 60)
        if not judged:
            continue
        assert ring or all(verdict != fts.OPEN for _, verdict in judged)
        judged = [x for x in judged if x[1] != fts.OPEN]
        losing = [x for x in judged if x[1] == fts.LOSES]
        for move, verdict in rng.sample(judged, min(2, len(judged))) + losing[:1]:
            try:
                fine = _by_engine(state, move, me, [400])
            except (_TooLong, ValueError):  # ValueError: GameEngine itself refuses some made-up positions
                continue
            assert (verdict != fts.LOSES) == fine, (seed, move.type)
            seen[fine] += 1
    assert min(seen.values()) >= 5, seen


def _ai(state, guard, cls=RandomAI) -> BaseAI:
    return cls(state.current_player, AIConfig(difficulty=1, think_time=60000, rng_seed=3, turn_guard=guard))


def _play_turn(ai, state):
    me = state.current_player
    while state.game_status == ACTIVE and state.current_player == me:
        state = GameEngine.apply_move(state, turn_guard.select_move(ai, state))
    return state


@pytest.mark.parametrize("guard", ["win", "full"])
def test_a_win_this_turn_is_taken(use_core, guard):
    state = _load("square8_2p_whole_turn_win.json")
    end = _play_turn(_ai(state, guard), state)
    assert end.game_status != ACTIVE and end.winner == state.current_player


@pytest.mark.parametrize("board, target, edge, leave_ring", [
    (BoardType.SQUARE8, 48, 7, False), (BoardType.HEX8, 60, 4, False),
    (BoardType.SQUARE8, 72, 7, True), (BoardType.HEX8, 96, 4, True),
])
@pytest.mark.parametrize("level", [2, 3, 4, 10])
def test_served_opponent_takes_a_points_win(use_core, monkeypatch, board, target, edge, leave_ring, level):
    """The standard opponent, not the optional ladder, must spot a win after placement."""
    from app import main

    monkeypatch.delenv("RINGRIFT_NEW_LADDER", raising=False)
    monkeypatch.delenv("RINGRIFT_TURN_GUARD", raising=False)
    monkeypatch.setattr(main, "ai_instances", {})
    state = create_initial_state(board, 2, rules="standard")
    if not leave_ring:  # the starter rules, where stacks leave only markers
        state.rules_options = rules_for_new_game(board, 2, leave_ring=False)
    state.id = f"points-finish-{board.value}-{level}"

    assert state.rules_options["pointsTarget"] == target

    def place(before, x, count):
        move = next(
            m for m in _moves_for(before) if m.placement_count == count and (m.to.x, m.to.y) == (x, 0)
        )
        return GameEngine.apply_move(before, move)

    def finish(before, movement):
        after = GameEngine.apply_move(before, movement)
        for expected in (MoveType.NO_LINE_ACTION, MoveType.NO_TERRITORY_ACTION):
            (step,) = _moves_for(after)
            assert step.type == expected
            after = GameEngine.apply_move(after, step)
        return after

    # Leave a marker at (0, 0), with the first player's stack at the edge
    # where it cannot be jumped. Set only the score for the endgame puzzle.
    state = place(state, 0, 1)
    marker = state.move_history[-1].to
    away = next(m for m in _moves_for(state) if (m.to.x, m.to.y) == (0, edge))
    state = finish(state, away)
    assert state.current_player == 2
    state.turn_points = TurnPoints(points=(0, target - 1), rings_at_turn_start=0)
    state = place(state, 3, 3)
    legal = GameEngine.get_valid_moves(state, 2)
    assert len(legal) > 1

    response = TestClient(main.app).post("/ai/move", json={
        "game_state": state.model_dump(mode="json", by_alias=True),
        "player_number": 2, "difficulty": level, "seed": 1214,
    })
    assert response.status_code == 200, response.text
    reply = response.json()
    assert reply["difficulty"] == level
    assert reply["ai_type"] == ("heuristic" if level < 4 else "minimax")
    assert reply["fallback_reason"] is None and reply["use_neural_net"] is False
    assert reply["model_id"] is None and reply["model_sha256"] is None
    chosen = Move.model_validate(reply["move"])
    assert _move_key(chosen) in {_move_key(m) for m in legal}
    assert chosen.to == marker
    state = finish(state, chosen)
    assert state.turn_points.points == (0, target)
    assert state.game_status == GameStatus.COMPLETED and state.winner == 2


def _hands_over_a_win(state):
    return fts.search(state, state.current_player, float("inf"), 2**62)[0]


def test_only_the_full_guard_keeps_the_opponent_from_winning(use_core):
    state = _load("square8_2p_turn_safety.json")
    verdicts = {v for _, v in fts.judge_first_steps(state, state.current_player, 60)}
    assert {fts.LOSES, fts.SAFE} <= verdicts
    handed = {"win": 0, "full": 0}
    for guard in handed:
        ai = _ai(state, guard)
        for _ in range(8):
            handed[guard] += bool(_hands_over_a_win(_play_turn(ai, state)))
    assert handed["win"] and not handed["full"]
    assert ai.root_choice is None and ai.config.think_time == 60000


def test_a_method_that_ignores_the_limit_is_overruled(use_core):
    state = _load("square8_2p_turn_safety.json")
    bad = next(m for m, v in fts.judge_first_steps(state, state.current_player, 60) if v == fts.LOSES)

    class Stubborn(RandomAI):
        def select_move(self, game_state):
            return bad

    ai = _ai(state, "full", Stubborn)
    move = turn_guard.select_move(ai, state)
    assert ai.last_guard == "replaced"
    assert move != bad


def test_off_and_uncovered_positions_are_the_methods_own(use_core, monkeypatch):
    asked = []
    monkeypatch.setattr(RandomAI, "select_move", lambda self, s: asked.append(s))
    state = _load("square8_2p_whole_turn_win.json")
    turn_guard.select_move(_ai(state, None), state)
    big = create_initial_state(BoardType.SQUARE19, 2)
    turn_guard.select_move(_ai(big, "full"), big)
    monkeypatch.setattr(fts, "_core", None)
    turn_guard.select_move(_ai(state, "full"), state)
    assert asked == [state, big, state]


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize("kept", ["new", "whole", "part"])
def test_descent_searches_only_the_allowed_moves(incremental, kept, monkeypatch):
    """Its favourite move is ruled out: it must choose the best allowed one, not a random one."""
    state = _load("square8_2p_turn_safety.json")
    me = state.current_player
    ai = DescentAI(me, AIConfig(
        difficulty=6, think_time=1500, rng_seed=3, randomness=0.0,
        use_neural_net=False, use_incremental_search=incremental,
    ))
    favourite = ai.select_move(state)
    moves = ai.get_valid_moves(state)
    key = ai._last_root_state_key
    allowed = [m for m in moves if m != favourite and _move_key(m) != _move_key(favourite)]
    entry = ai.transposition_table.get(key)
    if kept == "new":
        ai.transposition_table.clear()
    elif kept == "part":  # only the favourite was looked at
        children = {k: v for k, v in entry[1].items() if _move_key(v[0]) == _move_key(favourite)}
        ai.transposition_table.put(key, (entry[0], children, entry[2], [], entry[4]))
    monkeypatch.setattr(ai, "get_random_element", lambda moves: pytest.fail("a random move"))
    ai.root_choice = (state, allowed)
    move = ai.select_move(state)
    children = ai.transposition_table.get(key)[1].values()
    searched = {_move_key(v[0]) for v in children}
    assert searched and searched <= {_move_key(m) for m in allowed}
    assert _move_key(move) == _move_key(max(children, key=lambda v: v[1])[0])
