"""Players that are programs of their own (BotProgramAI), with stand-ins that answer a prepared turn."""

import random
import time

import pytest

from app.ai import (
    bot_program,
    fast_turn_search as fts,
)
from app.ai.bot_program import BotProgramAI, _board_text, _cell, _points_text, position_line
from app.ai.native import build
from app.ai.turn_tactics import _moves_for
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, GameState, GameStatus
from app.training.initial_state import create_initial_state

RULES = {"ringsPerPlayer": 24, "scoring": "multiplier", "pointsTarget": 48, "territoryClaim": "keep-a-stack"}
BOARDS = (BoardType.SQUARE8, BoardType.HEX8)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    if build.find_compiler() is None:
        pytest.skip("no C++ compiler")
    return fts.Core(build.build(tmp_path_factory.mktemp("native") / "_turn_search.so"))


@pytest.fixture(autouse=True)
def core(built, monkeypatch):
    monkeypatch.delenv("RINGRIFT_FAST_TURN_SEARCH", raising=False)
    monkeypatch.setattr(fts, "_core", built)
    monkeypatch.setattr(fts, "_tried", True)


def start(board=BoardType.SQUARE8, **rules) -> GameState:
    state = create_initial_state(board, 2)
    full = {**state.model_dump(by_alias=True), "rulesOptions": {**RULES, **rules}}
    for seat in full["players"]:
        seat["ringsInHand"] = 24
    return GameState.model_validate(full)


def text_of(kind, move) -> str | None:
    def at(p):
        return _cell(kind, p.x, p.y)

    if move.type == "place_ring":
        return f"place {at(move.to)} x{move.placement_count or 1}"
    if move.type == "move_stack":
        return f"move {at(move.from_pos)}-{at(move.to)}"
    if move.capture_target is not None:
        return f"cap {at(move.from_pos)}x{at(move.capture_target)}-{at(move.to)}"
    if move.type == "recovery_slide":
        return f"slide {at(move.from_pos)}-{at(move.to)}"
    return "skip" if move.type in ("skip_placement", "no_placement_action") else None


def random_turn(state, rng):
    """The position after a random turn, and what a program would answer."""
    steps, first = [], True
    while state.game_status == GameStatus.ACTIVE and (first or state.current_phase != "ring_placement"):
        move, first = rng.choice(_moves_for(state)), False
        steps.append(text_of(state.board.type, move))
        state = GameEngine.apply_move(state, move)
    who = f"P{state.current_player}" if state.game_status == GameStatus.ACTIVE else f"W{state.winner}"
    return state, f"{who} {_board_text(state)} | {_points_text(state)} | {' ; '.join(s for s in steps if s)}\n"


def player(command, think_time=5000, number=1, **options) -> BotProgramAI:
    return BotProgramAI(number, AIConfig(difficulty=9, think_time=think_time), command=lambda seed: command,
                        **{"rules": RULES, **options})


@pytest.mark.parametrize("board", BOARDS)
@pytest.mark.parametrize("seed", range(3))
def test_every_turn_of_random_games_is_played_as_answered(tmp_path, board, seed):
    rng, state, answer, turns = random.Random(seed), start(board), tmp_path / "answer", 0
    ais = {n: player(["cat", str(answer)], number=n) for n in (1, 2)}
    while state.game_status == GameStatus.ACTIVE and turns < 40:
        me, turns = state.current_player, turns + 1
        after, text = random_turn(state, rng)
        answer.write_text(text)
        first = True
        if [m.type for m in _moves_for(state)] == ["no_placement_action"]:  # the host plays this step itself
            state, first = GameEngine.apply_move(state, _moves_for(state)[0]), False
        while state.game_status == GameStatus.ACTIVE and (first or state.current_phase != "ring_placement"):
            move, first = ais[me].covered_move(state), False
            assert move is not None, text
            state = GameEngine.apply_move(state, move)
        assert (state.game_status, state.winner) == (after.game_status, after.winner)
        if state.game_status == GameStatus.ACTIVE:  # a win is a win, whichever stack pays for it
            assert _board_text(state) == _board_text(after) and _points_text(state) == _points_text(after)
    assert turns > 10


def test_the_program_gets_the_position_and_its_header(tmp_path):
    seen, state = tmp_path / "seen", start()
    ai = player(["sh", "-c", f"cat > {seen}; exit 3"], header=lambda seed: "head\n")
    assert ai.covered_move(state) is None
    assert seen.read_text() == f"head\n{position_line(state)}\n"
    assert position_line(state) == "P1 - - - - - 24,24 0,0 | 0,0"


@pytest.mark.parametrize("command", [
    ["no-such-program"], ["false"], ["true"], ["echo", "nonsense"], ["echo", "a | b | c"],
    ["echo", "P2 a1:1 - - - - 23,24 0,0 | 0,0 | place a1 x1 ; move a1-h8"],
], ids=["missing", "fails", "silent", "nonsense", "bars", "illegal"])
def test_a_bad_program_leaves_the_move_to_the_caller(command):
    assert player(command).covered_move(start()) is None


def test_a_slow_program_is_ended_in_time():
    began = time.monotonic()
    assert player(["sleep", "20"], think_time=200).covered_move(start()) is None
    assert time.monotonic() - began < 3


@pytest.mark.parametrize("rules", [{"pointsTarget": 60}, {"ringsPerPlayer": 18}, {"territoryClaim": None}])
def test_other_rules_than_its_own_are_not_played(monkeypatch, rules):
    monkeypatch.setattr(bot_program.subprocess, "Popen", lambda *_, **__: pytest.fail("started"))
    assert player(["cat"]).covered_move(start(**rules)) is None
