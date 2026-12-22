"""Whole-turn win search and the Descent options that use it.

Positions come from square8 2-player ladder games of 17 Dec 2026
(network level 7 against level 4):

- whole_turn_win: player 2 to move; player 1 has no stacks, so placing
  a ring, sealing it in a corner and claiming the empty board wins.
- turn_safety: player 1 to move its one stack; 8 of the 13 moves let
  player 2 win in its next turn, 5 do not.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from app.ai import descent_ai
from app.ai.descent_ai import DescentAI
from app.ai.turn_tactics import attack_order, find_turn_win, opponent_can_win_next_turn, turn_end_verdict
from app.game_engine import GameEngine
from app.models import AIConfig, GameState, GameStatus

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


def _load(name: str) -> GameState:
    return GameState.model_validate(json.loads((FIXTURES / name).read_text()))


def _wins_this_turn(state: GameState, first_move) -> bool:
    """Does playing ``first_move`` and then the best rest of the turn win?"""
    player = state.current_player
    after = GameEngine.apply_move(state, first_move)
    if after.game_status != GameStatus.ACTIVE:
        return after.winner == player
    if after.current_player != player:
        return False
    rest = find_turn_win(after, player, time.time() + 60)
    return rest is not None


def _descent(player: int, think_ms: int = 800) -> DescentAI:
    cfg = AIConfig(difficulty=6, think_time=think_ms, randomness=0.0, rngSeed=3,
                   use_neural_net=False)
    return DescentAI(player, cfg)


def test_find_turn_win_finds_the_empty_board_claim():
    state = _load("square8_2p_whole_turn_win.json")
    move = find_turn_win(state, state.current_player, time.time() + 60)
    assert move is not None
    assert _wins_this_turn(state, move)


def test_opponent_win_check_splits_the_moves():
    state = _load("square8_2p_turn_safety.json")
    player = state.current_player
    verdicts = [
        opponent_can_win_next_turn(GameEngine.apply_move(state, m), player, time.time() + 60)
        for m in GameEngine.get_valid_moves(state, player)
    ]
    assert verdicts.count(True) == 8
    assert verdicts.count(False) == 5


def test_opponent_win_check_is_unknown_mid_turn():
    state = _load("square8_2p_whole_turn_win.json")
    player = state.current_player
    placement = GameEngine.get_valid_moves(state, player)[0]
    after = GameEngine.apply_move(state, placement)
    assert after.current_player == player
    assert opponent_can_win_next_turn(after, player, time.time() + 60) is None


def test_turn_tactics_are_off_by_default():
    ai = _descent(1)
    assert ai.turn_win_search is False
    assert ai.turn_safety_check is False


def test_descent_with_turn_win_plays_the_claim():
    state = _load("square8_2p_whole_turn_win.json")
    ai = _descent(state.current_player, think_ms=5000)
    ai.turn_win_search = True
    ai.turn_tactics_share = 0.9  # the search takes about 1.5 s here
    move = ai.select_move(state)
    assert move is not None
    assert _wins_this_turn(state, move)


def test_turn_safety_replaces_a_losing_move():
    state = _load("square8_2p_turn_safety.json")
    player = state.current_player
    legal = GameEngine.get_valid_moves(state, player)
    losing = [m for m in legal
              if opponent_can_win_next_turn(GameEngine.apply_move(state, m), player, time.time() + 60)]
    ai = _descent(player)
    ai.turn_safety_check = True
    ai._ranked_root_moves = lambda valid: list(valid)  # every move ranked
    chosen = ai._turn_safe_move(state, losing[0], legal, time.time() + 60)
    after = GameEngine.apply_move(state, chosen)
    assert opponent_can_win_next_turn(after, player, time.time() + 60) is False


def test_turn_safety_keeps_a_safe_move():
    state = _load("square8_2p_turn_safety.json")
    player = state.current_player
    legal = GameEngine.get_valid_moves(state, player)
    safe = [m for m in legal
            if opponent_can_win_next_turn(GameEngine.apply_move(state, m), player, time.time() + 60) is False]
    ai = _descent(player)
    ai.turn_safety_check = True
    assert ai._turn_safe_move(state, safe[0], legal, time.time() + 60) is safe[0]


def test_descent_with_turn_safety_avoids_the_loss():
    state = _load("square8_2p_turn_safety.json")
    player = state.current_player
    ai = _descent(player, think_ms=4000)
    ai.turn_safety_check = True
    ai.turn_safety_candidates = 13
    ai.turn_safety_share = 5.0  # time to judge every move, even on a busy machine
    move = ai.select_move(state)
    after = GameEngine.apply_move(state, move)
    assert opponent_can_win_next_turn(after, player, time.time() + 60) is False


@pytest.mark.parametrize("name", ["TURN_WIN_SEARCH", "TURN_SAFETY_CHECK"])
def test_module_defaults_off(name):
    assert getattr(descent_ai, name) is False


@pytest.mark.parametrize("value", [True, False])
def test_config_switch_sets_the_win_search_only(value):
    # With fair timing the safety check cost strength (18 Dec 2026), so
    # the ladder switch leaves it to RINGRIFT_DESCENT_TURN_SAFETY.
    cfg = AIConfig(difficulty=7, think_time=500, use_neural_net=False, turn_tactics=value)
    ai = DescentAI(1, cfg)
    assert ai.turn_win_search is value
    assert ai.turn_safety_check is False


def test_tactics_share_default_is_a_tenth():
    assert descent_ai.TURN_TACTICS_SHARE == pytest.approx(0.1)


def _search_limit_seen(ai: DescentAI, state: GameState, monkeypatch) -> float:
    """The search time limit select_move hands the search (search stubbed)."""
    seen: list[float] = []

    def fake_search(game_state, valid_moves):
        seen.append(ai._search_time_limit)
        return valid_moves[0]

    monkeypatch.setattr(ai, "_select_move_incremental", fake_search)
    monkeypatch.setattr(ai, "_select_move_legacy", fake_search)
    monkeypatch.setattr(ai, "_turn_safe_move", lambda gs, move, vm, deadline: move)
    ai.turn_win_search = False
    ai.turn_safety_check = True
    ai.select_move(state)
    return seen[0]


def test_turn_safety_reserve_skips_placement(monkeypatch):
    # A placement never ends the turn, so the safety check has nothing to
    # judge and the search keeps the whole move time.
    state = _load("square8_2p_whole_turn_win.json")
    assert state.current_phase.value == "ring_placement"
    ai = _descent(state.current_player, think_ms=4000)
    assert _search_limit_seen(ai, state, monkeypatch) > 3.9


def test_turn_safety_reserve_kept_when_the_turn_can_end(monkeypatch):
    state = _load("square8_2p_turn_safety.json")
    assert state.current_phase.value != "ring_placement"
    ai = _descent(state.current_player, think_ms=4000)
    limit = _search_limit_seen(ai, state, monkeypatch)
    assert limit == pytest.approx(4.0 * (1 - ai.turn_tactics_share), abs=0.05)


def test_turn_safety_reserve_in_placement_switch(monkeypatch):
    state = _load("square8_2p_whole_turn_win.json")
    ai = _descent(state.current_player, think_ms=4000)
    ai.turn_safety_reserve_in_placement = True
    limit = _search_limit_seen(ai, state, monkeypatch)
    assert limit == pytest.approx(4.0 * (1 - ai.turn_tactics_share), abs=0.05)


def test_turn_search_stops_at_once_after_the_deadline(monkeypatch):
    # The deadline is checked at every node, not every 32nd: one node can
    # take tens of milliseconds on the large boards.
    from app.ai import turn_tactics

    state = _load("square8_2p_whole_turn_win.json")
    applied = 0
    real_apply = GameEngine.apply_move

    def counting_apply(s, m):
        nonlocal applied
        applied += 1
        return real_apply(s, m)

    monkeypatch.setattr(GameEngine, "apply_move", staticmethod(counting_apply))
    found = turn_tactics.find_turn_win(state, state.current_player, time.time() - 1)
    assert found is None
    assert applied == 0


def test_turn_safety_check_ends_with_the_move_time(monkeypatch):
    # The safety check gets what is left of the move time, not a fresh
    # share of it after the search (moves took up to 1.3x their time).
    state = _load("square8_2p_turn_safety.json")
    ai = _descent(state.current_player, think_ms=1000)
    ai.turn_win_search = False
    ai.turn_safety_check = True
    deadlines: list[float] = []

    def slow_search(game_state, valid_moves):
        time.sleep(0.9)
        return valid_moves[0]

    monkeypatch.setattr(ai, "_select_move_incremental", slow_search)
    monkeypatch.setattr(ai, "_select_move_legacy", slow_search)

    def record(gs, move, vm, deadline):
        deadlines.append(deadline)
        return move

    monkeypatch.setattr(ai, "_turn_safe_move", record)
    started = time.time()
    ai.select_move(state)
    assert deadlines and deadlines[0] <= started + 1.0 + 0.05


def test_safety_share_defaults_to_the_tactics_share():
    assert descent_ai.TURN_SAFETY_SHARE == pytest.approx(descent_ai.TURN_TACTICS_SHARE)
    assert _descent(1).turn_safety_share == pytest.approx(descent_ai.TURN_TACTICS_SHARE)


def test_attack_order_keeps_every_move():
    for name in ("square8_2p_whole_turn_win.json", "square8_2p_turn_safety.json"):
        state = _load(name)
        moves = GameEngine.get_valid_moves(state, state.current_player)
        ordered = attack_order(state, state.current_player, moves)
        assert sorted(map(id, ordered)) == sorted(map(id, moves))


def test_turn_end_verdict_matches_the_finished_turn_check():
    # Every move here ends the turn, so both checks must agree (8 lose, 5 do not).
    state = _load("square8_2p_turn_safety.json")
    player = state.current_player
    verdicts = [
        turn_end_verdict(GameEngine.apply_move(state, m), player, time.time() + 120)
        for m in GameEngine.get_valid_moves(state, player)
    ]
    assert verdicts.count(True) == 8
    assert verdicts.count(False) == 5


def test_turn_end_verdict_finishes_our_own_turn():
    # Mid-turn the old check gives up (None); finishing the turn finds the
    # claim that wins for us, so the move is safe.
    state = _load("square8_2p_whole_turn_win.json")
    player = state.current_player
    for placement in GameEngine.get_valid_moves(state, player):
        after = GameEngine.apply_move(state, placement)
        if find_turn_win(after, player, time.time() + 60) is not None:
            break
    assert after.current_player == player
    assert turn_end_verdict(after, player, time.time() + 120) is False


def test_turn_safety_tries_unsearched_moves(monkeypatch):
    # With nothing ranked by the search every legal move is still a candidate.
    state = _load("square8_2p_turn_safety.json")
    player = state.current_player
    legal = GameEngine.get_valid_moves(state, player)
    losing = [m for m in legal
              if opponent_can_win_next_turn(GameEngine.apply_move(state, m), player, time.time() + 60)]
    ai = _descent(player)
    ai.turn_safety_check = True
    ai.turn_safety_candidates = len(legal)
    monkeypatch.setattr(ai, "_ranked_root_moves", lambda valid: [])
    chosen = ai._turn_safe_move(state, losing[0], legal, time.time() + 120)
    after = GameEngine.apply_move(state, chosen)
    assert opponent_can_win_next_turn(after, player, time.time() + 60) is False


def test_turn_end_verdict_judge_one_matches_when_the_turn_is_over():
    # Every move here ends the turn: judging the first way only changes nothing.
    state = _load("square8_2p_turn_safety.json")
    player = state.current_player
    verdicts = [
        turn_end_verdict(GameEngine.apply_move(state, m), player, time.time() + 120, judge=1)
        for m in GameEngine.get_valid_moves(state, player)
    ]
    assert verdicts.count(True) == 8
    assert verdicts.count(False) == 5


def test_turn_safety_judge_defaults_to_a_proof():
    assert _descent(1).turn_safety_judge is None
