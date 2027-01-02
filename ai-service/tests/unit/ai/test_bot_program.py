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
RINGS = ({}, {"pointsTarget": 72, "leaveRing": "either", "leftRings": "safe"})  # stacks leave markers only, or rings too


@pytest.fixture(scope="module")
def built(tmp_path_factory):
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

    left = f" leaves {move.leaves}" if move.leaves else ""
    if move.type == "place_ring":
        return f"place {at(move.to)} x{move.placement_count or 1}"
    if move.type == "move_stack":
        return f"move {at(move.from_pos)}-{at(move.to)}{left}"
    if move.capture_target is not None:
        return f"cap {at(move.from_pos)}x{at(move.capture_target)}-{at(move.to)}{left}"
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
@pytest.mark.parametrize("ring", RINGS, ids=["markers", "rings"])
def test_every_turn_of_random_games_is_played_as_answered(tmp_path, board, seed, ring):
    rng, state, answer, turns = random.Random(seed), start(board, **ring), tmp_path / "answer", 0
    ais, left = {n: player(["cat", str(answer)], number=n, rules={**RULES, **ring}) for n in (1, 2)}, set()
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
            left.add(move.leaves)
            state = GameEngine.apply_move(state, move)
        assert (state.game_status, state.winner) == (after.game_status, after.winner)
        if state.game_status == GameStatus.ACTIVE:  # a win is a win, whichever stack pays for it
            assert _board_text(state) == _board_text(after) and _points_text(state) == _points_text(after)
    assert turns > 10
    assert left == ({None, "top", "bottom"} if ring else {None})


def test_the_ring_left_must_be_the_one_in_the_answer(tmp_path):
    """Top, bottom and marker are three turns: an answer for one is never played as another."""
    state, answer = start(**RINGS[1]), tmp_path / "answer"
    place = next(m for m in _moves_for(state) if (m.to.x, m.to.y, m.placement_count) == (0, 0, 2))
    placed = GameEngine.apply_move(state, place)
    moves = [m for m in _moves_for(placed) if (m.to.x, m.to.y) == (0, 7)]
    assert [m.leaves for m in moves] == [None, "top"]
    for move in moves:
        after = GameEngine.apply_move(placed, move)
        while after.current_phase != "ring_placement":
            after = GameEngine.apply_move(after, _moves_for(after)[0])
        for step, fits in ((text_of(BoardType.SQUARE8, m), m is move) for m in moves):
            answer.write_text(f"P2 {_board_text(after)} | {_points_text(after)} | place a1 x2 ; {step}\n")
            ai = player(["cat", str(answer)], rules={**RULES, **RINGS[1]})
            assert (ai.covered_move(state) is not None) is fits
            if fits:
                assert ai.covered_move(placed).leaves == move.leaves


BOXED_IN = (  # player 1 can't place or move, and may claim f4 for the top rings of a6
    "a5:1,a6:11,a7:22,b6:2,c6:12",
    "a1,a2,a3,a4,b1,b2,c1,c2,c5,c7,e5,e6,e7,f5,f6,f7,g1,g2,g3,g4,g5,g6,g7,g8,h1,h2,h3,h4,h6,h7,h8",
    "a8,b3,b4,b5,b7,b8,c3,c4,c8,d1,d2,d3,d4,d5,d6,d7,d8,e1,e2,e3,e4,e8,f1,f2,f3,f8,h5",
)


def boxed_in() -> GameState:
    def key(cell):
        return f"{ord(cell[0]) - ord('a')},{int(cell[1]) - 1}"

    def place(cell):
        return dict(zip("xy", map(int, key(cell).split(",")), strict=True))

    full, stacks = start().model_dump(by_alias=True), {}
    for cell, rings in (part.split(":") for part in BOXED_IN[0].split(",")):
        rings = [int(r) for r in rings]
        cap = next((i for i, r in enumerate(reversed(rings)) if r != rings[-1]), len(rings))  # the top ring is last
        stacks[key(cell)] = {"position": place(cell), "rings": rings, "stackHeight": len(rings), "capHeight": cap,
                             "controllingPlayer": rings[-1]}
    full["board"] |= {"stacks": stacks, "collapsedSpaces": {key(c): p for p in (1, 2) for c in BOXED_IN[p].split(",")}}
    for seat, hand, out in zip(full["players"], (9, 10), (12, 4), strict=True):
        seat |= {"ringsInHand": hand, "eliminatedRings": out}
    return GameState.model_validate(full)


def test_a_turn_that_is_only_a_claim_is_played_after_the_empty_steps_of_the_host(tmp_path):
    state, answer = boxed_in(), tmp_path / "answer"
    after = state
    for _ in range(12):
        moves = _moves_for(after)
        after = GameEngine.apply_move(after, moves[0])
        if after.current_phase == "ring_placement" or after.game_status != GameStatus.ACTIVE:
            break
    who = f"P{after.current_player}" if after.game_status == GameStatus.ACTIVE else f"W{after.winner}"
    answer.write_text(f"{who} {_board_text(after)} | {_points_text(after)} | claim@f4 ; paycap a6\n")
    while (moves := _moves_for(state))[0].type in ("no_placement_action", "no_movement_action", "no_line_action"):
        state = GameEngine.apply_move(state, moves[0])
    assert state.current_phase == "territory_processing"
    ai, claimed = player(["cat", str(answer)]), []
    while state.game_status == GameStatus.ACTIVE and state.current_phase != "ring_placement":
        move = ai.covered_move(state)
        assert move is not None
        claimed.append(move.type)
        state = GameEngine.apply_move(state, move)
    assert claimed[0] == "choose_territory_option"
    assert _board_text(state) == _board_text(after)


def test_the_program_gets_the_position_and_its_header(tmp_path):
    seen, state = tmp_path / "seen", start()
    ai = player(["sh", "-c", f"cat > {seen}; exit 3"], header=lambda seed: "head\n")
    assert ai.covered_move(state) is None
    assert seen.read_text() == f"head\n{position_line(state)}\n"
    assert position_line(state) == "P1 - - - - - 24,24 0,0 | 0,0"
    assert position_line(start(**RINGS[1])) == "P1 - - - - - 24,24 0,0 | 0,0 | leave either"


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


@pytest.mark.parametrize("rules", [{"pointsTarget": 60}, {"ringsPerPlayer": 18}, {"territoryClaim": None}, *RINGS[1:]])
def test_other_rules_than_its_own_are_not_played(monkeypatch, rules):
    monkeypatch.setattr(bot_program.subprocess, "Popen", lambda *_, **__: pytest.fail("started"))
    assert player(["cat"]).covered_move(start(**rules)) is None
