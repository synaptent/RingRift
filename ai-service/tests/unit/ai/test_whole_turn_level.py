"""A level that the whole-turn player plays (LadderTierConfig.whole_turn_ms). No level does now."""

import random
import resource
import shutil
import struct
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fastapi.encoders import jsonable_encoder
from fastapi.testclient import TestClient

from app import main
from app.ai import (
    bot_program,
    easy_turn,
    fast_turn_search as fts,
    points_judgement,
)
from app.ai.easy_turn import EASY, EasyTurnAI, _gain
from app.ai.native import build, build_bots
from app.ai.points_judgement import NEW_LADDERS, level_of_today, points_level
from app.ai.turn_clock import TurnClock
from app.ai.turn_race import TurnRaceAI
from app.ai.turn_tactics import _moves_for
from app.config.ladder_config import get_ladder_tier_config, list_ladder_tiers
from app.game_engine import GameEngine
from app.models import (
    AIConfig,
    AIType,
    BoardType,
    GamePhase,
    GameStatus,
    MarkerInfo,
    Move,
    Position,
    RealMoveCount,
    RingStack,
    TurnPoints,
)
from app.rules.standard_rules import rules_for_new_game
from app.training.initial_state import create_initial_state

BOARDS = (BoardType.SQUARE8, BoardType.HEX8)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    if build.find_compiler() is None:
        pytest.skip("no C++ compiler")
    return fts.Core(build.build(tmp_path_factory.mktemp("native") / "_turn_search.so"))


@pytest.fixture
def core(built, monkeypatch):
    monkeypatch.delenv("RINGRIFT_FAST_TURN_SEARCH", raising=False)
    monkeypatch.setattr(fts, "_core", built)
    monkeypatch.setattr(fts, "_tried", True)
    return built


def as_the_site_sends(body):
    """The site sends no last-player counts, and of a chain capture only where it stands."""
    chain = body.pop("chainCaptureState")
    if chain:
        body["chainCapturePosition"] = chain["currentPosition"]
    return {k: v for k, v in body.items() if not k.startswith("lps") or k == "lpsRoundsRequired"}


@pytest.fixture
def service(monkeypatch):
    """Level 10 played by the whole-turn player; its own method is the heuristic, which needs no network."""
    changes = {"whole_turn_ms": 150, "ai_type": AIType.HEURISTIC, "use_neural_net": False, "model_id": None,
               "randomness": 0.0, "think_time_ms": 200, "turn_guard": None}
    tier = main.get_ladder_tier_config
    monkeypatch.setattr(main, "get_ladder_tier_config", lambda *key: replace(tier(*key), **changes))
    monkeypatch.setattr(main, "ai_instances", {})
    client = TestClient(main.app)

    def ask(state, **extra):
        body = state.model_dump(mode="json", by_alias=True)
        reply = client.post("/ai/move", json={
            "game_state": as_the_site_sends(body) if ask.like_the_site else body,
            "player_number": state.current_player, "difficulty": 10, "seed": 5, **extra,
        })
        assert reply.status_code == 200, reply.text
        assert reply.json()["fallback_reason"] is None
        return reply.json()

    ask.changes, ask.like_the_site = changes, False
    return ask


@pytest.fixture
def searches(core, monkeypatch):
    """The positions the core was asked to think about."""
    asked, think = [], fts.Core.think

    def watched(self, state, *args, **kwargs):
        asked.append(state)
        return think(self, state, *args, **kwargs)

    monkeypatch.setattr(fts.Core, "think", watched)
    return asked


def start(board, players=2, name="game"):
    state = create_initial_state(board, players)
    state.id = name
    return state


def after(state, reply):
    return GameEngine.apply_move(state, Move.model_validate(reply["move"]))


def test_no_level_uses_it():
    assert {c.whole_turn_ms for c in list_ladder_tiers()} == {None}


def test_a_level_without_it_never_builds_the_player(core, service, monkeypatch):
    service.changes["whole_turn_ms"] = None
    monkeypatch.setattr(TurnRaceAI, "__init__", lambda *_, **__: pytest.fail("built"))
    assert service(start(BoardType.SQUARE8))["ai_type"] == "heuristic"


@pytest.mark.parametrize("like_the_site", [False, True])
@pytest.mark.parametrize("board", BOARDS)
def test_it_searches_once_a_turn(service, searches, board, like_the_site):
    service.like_the_site = like_the_site
    state, turns, steps, last = start(board), 0, 0, None
    while state.game_status == GameStatus.ACTIVE and turns < 14:
        if state.current_player != last:
            turns, last = turns + 1, state.current_player
        before = len(searches)
        reply = service(state)
        assert reply["ai_type"] == "whole_turn" and reply["use_neural_net"] is False and reply["model_id"] is None
        assert isinstance(reply["evaluation"], float)
        state, steps = after(state, reply), steps + 1
        assert len(searches) - before <= 1
    assert len(searches) <= turns < steps
    assert len(main.ai_instances) == 2  # one player a seat


def test_another_step_than_the_planned_one_makes_it_think_again(service, searches):
    state = start(BoardType.SQUARE8)
    planned = after(state, service(state))
    other = next(s for m in GameEngine.get_valid_moves(state, 1)
                 if (s := GameEngine.apply_move(state, m)).current_player == 1 and s.board.stacks != planned.board.stacks)
    assert len(searches) == 1
    assert service(other)["ai_type"] == "whole_turn"
    assert len(searches) == 2


def test_games_at_the_same_position_keep_their_own_plans(service, searches):
    one, two = start(BoardType.SQUARE8, name="one"), start(BoardType.SQUARE8, name="two")
    one, two = after(one, service(one)), after(two, service(two))
    assert len(searches) == 2
    after(two, service(two))
    after(one, service(one))
    assert len(searches) == 2


def with_points(state, target=48):
    for seat in state.players:
        seat.rings_in_hand = 24
    state.rules_options = {"swapRuleEnabled": False, "ringsPerPlayer": 24, "scoring": "multiplier",
                           "pointsTarget": target, "territoryClaim": "keep-a-stack"}
    return state


@pytest.fixture
def network(tmp_path, monkeypatch):
    """A tiny network with random weights in the models folder."""
    monkeypatch.setattr(bot_program, "MODELS_DIR", tmp_path)
    c, layers, h, rng = 4, 1, 3, np.random.default_rng(1)
    count = 108 * c + c + 18 * c + layers * (9 * c * c + c) + (2 * c + 18) * h + h + h + 1
    (tmp_path / "tiny.bin").write_bytes(struct.pack("<3i", c, layers, h) + rng.normal(0, 0.3, count).astype(np.float32).tobytes())
    return "tiny.bin"


@pytest.mark.parametrize("board", BOARDS)
@pytest.mark.parametrize("style", ["best_first", "monte_carlo", "descent", "alpha_beta", "gumbel"])
def test_a_level_has_its_own_search_and_network(service, core, monkeypatch, network, board, style):
    used, think = [], fts.Core.think

    def watched(self, state, *args, **kwargs):
        used.append((kwargs["style"], kwargs["net"] and kwargs["net"].name))
        return think(self, state, *args, **kwargs)

    monkeypatch.setattr(fts.Core, "think", watched)
    service.changes |= {"whole_turn_style": style, "whole_turn_net": network}
    reply = service(with_points(start(board)))
    assert used == [(style, network)]
    assert (reply["ai_type"], reply["use_neural_net"], reply["model_id"]) == ("whole_turn", True, network)


def test_a_game_without_points_does_not_use_the_network(service, core, network):
    service.changes |= {"whole_turn_style": "gumbel", "whole_turn_net": network}
    reply = service(start(BoardType.SQUARE8))
    assert (reply["ai_type"], reply["use_neural_net"], reply["model_id"]) == ("whole_turn", False, None)


@pytest.mark.parametrize("broken", [False, True])
def test_without_its_network_the_level_plays_as_before(service, core, network, tmp_path, broken):
    if broken:
        (tmp_path / "other.bin").write_bytes(b"not a network")
    service.changes |= {"whole_turn_net": "other.bin"}
    state = with_points(start(BoardType.SQUARE8))
    assert same(service(state), own_move(service, state))


@pytest.fixture(scope="module")
def programs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("bots")
    build_bots.build_bots(folder)
    (folder / "weights").symlink_to(build_bots.SOURCES / "weights")
    return folder


@pytest.mark.parametrize("bot", bot_program.BOTS)
@pytest.mark.parametrize("board, target", [(BoardType.SQUARE8, 48), (BoardType.HEX8, 60), (BoardType.SQUARE8, 72), (BoardType.HEX8, 96)])
def test_a_level_can_be_a_bot_program(service, core, monkeypatch, programs, bot, board, target):
    monkeypatch.setattr(bot_program, "_BOTS", programs)
    service.changes |= {"whole_turn_bot": bot, "whole_turn_ms": 30000}
    state = with_points(start(board), target)
    if target in (72, 96):
        state.rules_options = rules_for_new_game(board, 2)
        assert state.rules_options["pointsTarget"] == target and state.rules_options["leaveRing"]
    while state.current_player == 1:
        reply = service(state)
        assert (reply["ai_type"], reply["use_neural_net"], reply["model_id"]) == ("whole_turn", False, None)
        state = after(state, reply)
    (ai,) = [entry.ai for entry in main.ai_instances.values()]
    assert isinstance(ai, bot_program.BotProgramAI) and len(ai.thoughts) == 1


@pytest.mark.parametrize("bot", bot_program.BOTS)
def test_a_bot_program_ends_a_game_counted_by_real_moves_as_the_rules_do(programs, bot):
    """RR-CANON-R174. Player 1 is in the third turn alone with real moves; without that, the other player's turn follows."""
    from app.ai.bot_program import position_line

    state = with_points(start(BoardType.SQUARE8))
    state.rules_options = {**state.rules_options, "realMoves": "played"}
    assert position_line(state).endswith("| 0,0 | real 0 0 0")
    state.real_moves = RealMoveCount(idle=(2,), solo=1, soloTurns=2)
    line = position_line(state)
    assert line.endswith("| 0,0 | real 2 1 2")
    ai = bot_program.bot_player(bot, 1, AIConfig(difficulty=6, think_time=20_000), state)
    program = ai.command(5)
    program[0] = str(programs / Path(program[0]).name)
    for solo_turns, over in ((2, False), (3, True)):
        text = line[:-1] + str(solo_turns) + "\n"
        answer = subprocess.run(program, input=text, capture_output=True, text=True, cwd=programs, check=True).stdout
        assert (answer == "OVER\n") is over


@pytest.mark.parametrize("bot", bot_program.BOTS)
@pytest.mark.parametrize("board", BOARDS)
def test_a_bot_programs_turns_in_a_standard_game_are_turns_of_the_rules(core, monkeypatch, programs, bot, board):
    """Stacks leave rings behind here, which the programs must do exactly as the rules."""
    monkeypatch.setattr(bot_program, "_BOTS", programs)
    settings = bot_program._TREE_SETTINGS
    if bot == "tree":
        monkeypatch.setitem(settings, bot, settings["tree_8"])  # the same program with fewer trial games
    state, left, turns = create_initial_state(board, 2, rules="standard"), set(), 0
    state.id = "standard"
    config = AIConfig(difficulty=5, think_time=60_000, rng_seed=7)
    ais = {p: bot_program.bot_player(bot, p, config, state) for p in (1, 2)}
    if bot == "styles":  # without the look two turns ahead, which takes seconds a turn
        for ai in ais.values():
            full = ai.command
            ai.command = lambda seed, full=full: [*full(seed)[:4], "3", *full(seed)[5:]]
    while state.game_status == GameStatus.ACTIVE and turns < 14:
        ai, moves = ais[state.current_player], _moves_for(state)
        thoughts = len(ai.thoughts)
        move = ai.covered_move(state) if len(moves) > 1 else moves[0]
        assert move is not None, bot_program.position_line(state)
        turns += len(ai.thoughts) - thoughts
        left.add(move.leaves)
        state = GameEngine.apply_move(state, move)
    assert left - {None}, "no ring was left behind"


@pytest.mark.parametrize("board", BOARDS)
def test_the_bot_programs_find_every_win_with_rings_left_behind(core, programs, board):
    """Two engines of their own, the programs' and the compiled search's, agree whether this turn can win."""
    wins, others = 0, 0
    for seed in range(60):
        rng = random.Random(seed)
        state = create_initial_state(board, 2, rules="standard")
        for _ in range(rng.randrange(8, 40)):
            if state.game_status == GameStatus.ACTIVE:
                state = GameEngine.apply_move(state, rng.choice(_moves_for(state)))
        while state.game_status == GameStatus.ACTIVE and state.current_phase != GamePhase.RING_PLACEMENT:
            state = GameEngine.apply_move(state, rng.choice(_moves_for(state)))
        if state.game_status != GameStatus.ACTIVE:
            continue
        me, target = state.current_player, state.rules_options["pointsTarget"]
        points = [0, 0]
        points[me - 1] = target - rng.choice((4, 9, 16, 60))
        state.turn_points = TurnPoints(points=tuple(points), rings_at_turn_start=state.players[me - 1].eliminated_rings)
        found = fts.search(state, me, float("inf"), 200_000)
        if found is None or found[0] is None:
            continue
        ai = bot_program.bot_player("greedy", me, AIConfig(difficulty=5), state)
        program = ai.command(1)
        program[0] = str(programs / Path(program[0]).name)
        line = bot_program.position_line(state) + "\n"
        answer = subprocess.run(program, input=line, capture_output=True, text=True, cwd=programs, check=True).stdout
        assert answer.startswith(f"W{me}") is found[0], line
        wins += found[0] and any(move.leaves for move in found[1])
        others += not found[0]
    assert wins >= 5 and others >= 3, (wins, others)


def put_on_the_board(state, player, board, points):
    """The position of a line of the bot programs, at the start of ``player``'s turn."""
    shift = bot_program._SHIFT[state.board.type]

    def at(cell):
        x, y = ord(cell[0]) - ord("a") - shift, int(cell[1:]) - 1 - shift
        return Position(x=x, y=y, z=-x - y if state.board.type == BoardType.HEX8 else None)

    def cells(part):
        return [] if part == "-" else part.split(",")

    stacks, *others, hand, removed = board.split()
    for cell, rings in (part.split(":") for part in cells(stacks)):
        rings, p = [int(c) for c in rings], at(cell)
        cap = len(rings) - max((i + 1 for i, ring in enumerate(rings) if ring != rings[-1]), default=0)
        state.board.stacks[p.to_key()] = RingStack(
            position=p, rings=rings, stack_height=len(rings), cap_height=cap, controlling_player=rings[-1])
    for i, part in enumerate(others):
        for p in map(at, cells(part)):
            if i < 2:
                state.board.markers[p.to_key()] = MarkerInfo(player=i + 1, position=p, type="regular")
            else:
                state.board.collapsed_spaces[p.to_key()] = i - 1
    for one, in_hand, out in zip(state.players, hand.split(","), removed.split(","), strict=True):
        one.rings_in_hand, one.eliminated_rings = int(in_hand), int(out)
        state.board.eliminated_rings[str(one.player_number)] = int(out)
        one.territory_spaces = list(state.board.collapsed_spaces.values()).count(one.player_number)
    state.total_rings_eliminated = sum(one.eliminated_rings for one in state.players)
    state.current_player = player
    state.turn_points = TurnPoints(points=tuple(map(int, points.split(","))),
                                   rings_at_turn_start=state.players[player - 1].eliminated_rings)


def test_a_turn_with_many_claims_is_found(programs, core):
    """Real turns. The claims of two can be made in so many orders that the lookup gave up, and an older player took over."""
    turns = [
        (2, "a4:1222,a5:1,b2:2,c2:12,c4:1111,h1:22112,h8:2 c3,e5,f7,f8,g2,h2 a1,b1,d1,f1,f3,g4,h5,h7 b4,d4 - 14,15 1,0", "2,0",
         "P1 a4:1222,a5:1,b2:2,c2:12,c4:1111,e5:2 c3,f7,f8 a1,b1,h7 b4,d4 d1,e1,f1,g1,h1,e2,f2,g2,h2,f3,g3,h3,g4,h4,h5 14,12 1,8", "2,32",
         "place e2 x3 ; move e2-e5 ; line d1/5 all ; pay1 e5 ; claim@g3 ; paycap h1 ; claim@e1 ; paycap h8"),
        (1, "a1:111,a2:2121111,a3:111,a4:2211,b1:2,b3:11,b5:222,h1:2 b6,d3,e2,g4 d1,e1,f2,h3 b7,c4,e4,e6,f8 "
            "a7,a8,b2,b8,c7,c8,d6,d7,d8,e7,e8,f5,f6,f7,g6,g7,g8,h5,h6,h7,h8 3,1 3,17", "11,30",
         "P2 a2:2121111,a4:2211,b1:2,b3:11,b5:222,d1:1 d3,b6 - e1,f1,g1,h1,e2,f2,g2,h2,f3,g3,h3,c4,e4,f4,g4,e6,b7,f8 "
         "b2,f5,h5,d6,f6,g6,h6,a7,c7,d7,e7,f7,g7,h7,a8,b8,c8,d8,e8,g8,h8 1,1 11,17", "43,30",
         "place f3 x2 ; move f3-d1 ; claim@f4 ; paycap a1 ; claim@f1 ; paycap a3"),
        # A recovery takes a buried ring, so a stack does not only lose rings from the top.
        (2, "a1:21,a3:111,h1:112111,h4:1 a4,e4 a8,c2,e3,e5,h8 c3,c6,d4,h3 - 9,17 5,5", "16,0",
         "P1 a1:1,a3:111,h1:11111,h4:1 a4,e4 e5,a8,h8 c3,h3,d4,c6 d2,d3,e3 9,17 5,7", "16,0",
         "slide c2-d2 ; extract a1 ; claim@d3 ; extract h1"),
    ]
    for me, board, points, after_turn, points_after, steps in turns:
        state = with_points(start(BoardType.SQUARE8))
        put_on_the_board(state, me, board, points)
        assert bot_program.position_line(state).split(" | ")[:2] == [f"P{me} {board}", points]
        turn = bot_program._Turn(state, after_turn, points_after, steps)
        assert turn.plan() and turn.tries < 1000


def test_a_win_with_a_jump_still_to_make_is_found(core):
    """A real turn. The program stops at the jump that takes the winning land; the rules (RR-CANON-R170) first ask for the last jump."""
    board = ("e1:121,e2:2221,f2:1,g4:1,h1:1,h3:2 a5,b5,d2,e5,h2 - c3,e3 a7,a8,a9,b7,b8,b9,c7,c8,c9,d6,d7,d8,d9,"
             "e6,e7,e8,e9,f6,f7,f8,g6,g7,h4,h5,h6,i1,i2,i3,i4,i5 11,11 2,13")
    won = ("W2 e1:121,e2:22,f1:2122,f2:1,g4:1,h1:1,h3:2 d2,h2,a5,e5 a6 c3,e3 i1,i2,i3,h4,i4,b5,h5,i5,d6,e6,f6,g6,h6,"
           "a7,b7,c7,d7,e7,f7,g7,a8,b8,c8,d8,e8,f8,a9,b9,c9,d9,e9 11,8 2,14")
    state = with_points(start(BoardType.HEX8), 60)
    put_on_the_board(state, 2, board, "10,28")
    assert bot_program.position_line(state) == f"P2 {board} | 10,28"
    plan = bot_program._Turn(state, won, "10,31", "place f1 x3 ; cap f1xe2-a6 ; cap a6xe2-f1").plan()
    for _, key in plan:
        state = GameEngine.apply_move(state, next(m for m in _moves_for(state) if fts.move_key(BoardType.HEX8, m) == key))
    assert (state.game_status, state.winner) == (GameStatus.COMPLETED, 2)
    assert [m.type.value for m in state.move_history[:4]] == [
        "place_ring", "overtaking_capture", "continue_capture_segment", "continue_capture_segment"]


@pytest.mark.parametrize("bot", ["tree", "styles"])
def test_a_bot_program_answers_with_what_it_has_when_its_time_on_the_clock_is_gone(core, monkeypatch, programs, bot):
    """As on a busy computer, where it gets little done in that time. Before, the older player took such turns."""
    monkeypatch.setattr(bot_program, "_BOTS", programs)
    state, used = with_points(start(BoardType.SQUARE8)), []
    command = bot_program.bot_player(bot, 1, AIConfig(difficulty=6, think_time=60_000), state).command(5)
    for clock in ("60", "0.05"):
        before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime
        ai = bot_program.BotProgramAI(1, AIConfig(difficulty=6, think_time=60_000), cwd=str(programs), rules={},
                                      command=lambda _, clock=clock: [*command[:-1], clock])
        assert ai.covered_move(state) is not None
        used.append(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime - before)
    assert used[1] < used[0] / 2


@pytest.mark.parametrize("bot", bot_program.BOTS)
@pytest.mark.parametrize("board, target, options", [
    (BoardType.SQUARE8, 36, {}), (BoardType.HEX8, 84, {"leaveRing": "either", "leftRings": "safe"}),
    (BoardType.SQUARE8, 54, {"leaveRing": "jumps", "leftRings": "safe"}),
])
def test_a_bot_program_plays_the_rules_of_the_game(core, monkeypatch, programs, bot, board, target, options):
    """Target and rings left come from the game, in any mix, not from the board."""
    monkeypatch.setattr(bot_program, "_BOTS", programs)
    state = with_points(start(board), target)
    state.rules_options |= options
    for _ in range(4):
        ai = bot_program.bot_player(bot, state.current_player, AIConfig(difficulty=5, think_time=60_000, rng_seed=3), state)
        # Half a second on the clock for its search is enough to see the rules; the long wait is for a slow computer.
        ai.command = lambda seed, full=ai.command: [*full(seed)[:-1], "0.5"]
        me = state.current_player
        while state.current_player == me and state.game_status == GameStatus.ACTIVE:
            moves = _moves_for(state)
            move = moves[0] if moves[0].type.value.startswith("no_") else ai.covered_move(state)
            assert move is not None, bot_program.position_line(state)
            state = GameEngine.apply_move(state, move)


@pytest.mark.parametrize("bot", bot_program.BOTS)
@pytest.mark.parametrize("options", [
    {"territoryClaim": None}, {"landTarget": "alone"}, {"landSpaces": 23}, {"claimStacks": "one-player"}, {"leftRings": None},
    {"leaveRing": "a later choice"}, {"aLaterSwitch": True}, {"ringsPerPlayer": 30}, {"pointsTarget": None},
], ids=lambda options: next(iter(options)))
def test_a_rule_the_bot_programs_do_not_know_is_left_to_the_level(core, monkeypatch, bot, options):
    monkeypatch.setattr(bot_program.subprocess, "Popen", lambda *_, **__: pytest.fail("started"))
    state = create_initial_state(BoardType.SQUARE8, 2, rules="standard")
    state.rules_options |= options
    assert bot_program.bot_player(bot, 1, AIConfig(difficulty=5), state).covered_move(state) is None


@pytest.mark.parametrize("target", [None, 36, 48])
def test_without_its_program_or_settings_a_bot_level_plays_as_before(service, core, monkeypatch, tmp_path, target):
    monkeypatch.setattr(bot_program, "_BOTS", tmp_path)  # nothing is built there
    service.changes["whole_turn_bot"] = "tree"
    state = start(BoardType.SQUARE8)
    if target:
        with_points(state, target)
    assert same(service(state), own_move(service, state))


def test_a_game_keeps_its_style_and_all_styles_are_drawn():
    def style(name):
        ai = bot_program.bot_player("styles", 1, AIConfig(difficulty=6), start(BoardType.HEX8, name=name))
        return ai.command(1)[3]

    assert len({style("game") for _ in range(5)}) == 1
    assert {style(f"game {i}") for i in range(60)} == set(map(str, bot_program.STYLES))


def own_move(service, state):
    """The level's own answer, as if the whole-turn player did not exist."""
    was, service.changes["whole_turn_ms"] = service.changes["whole_turn_ms"], None
    main.ai_instances.clear()
    reply = service(state)
    service.changes["whole_turn_ms"] = was
    main.ai_instances.clear()
    return reply


def same(a, b):
    keys = ("ai_type", "use_neural_net", "model_id", "heuristic_profile_id", "evaluation")
    move = ("type", "player", "from", "to", "placementCount")
    return [a[k] for k in keys] == [b[k] for k in keys] and [a["move"].get(k) for k in move] == [b["move"].get(k) for k in move]


def test_without_the_compiled_search_the_level_plays_as_before(core, service, monkeypatch):
    state = start(BoardType.SQUARE8)
    own = own_move(service, state)
    monkeypatch.setenv("RINGRIFT_FAST_TURN_SEARCH", "0")
    assert same(service(state), own)
    monkeypatch.delenv("RINGRIFT_FAST_TURN_SEARCH")
    monkeypatch.setattr(fts, "_core", None)  # as after a difference from GameEngine
    assert same(service(state), own)


@pytest.mark.parametrize("board, players", [(BoardType.SQUARE8, 3), (BoardType.SQUARE19, 2)])
def test_games_it_does_not_cover_are_played_as_before(core, service, board, players):
    state = start(board, players)
    assert same(service(state), own_move(service, state))


def offered_swap(board):
    """Player 2 may take over a strong first turn of player 1."""
    state = start(board)
    state.rules_options = {"swapRuleEnabled": True}
    middle = state.board.size // 2
    while state.current_player == 1:
        moves = _moves_for(state)
        state = GameEngine.apply_move(state, next((m for m in moves if m.to and (m.to.x, m.to.y) == (middle, middle)), moves[0]))
    return state


@pytest.mark.parametrize("board, on", [(BoardType.SQUARE8, False), (BoardType.SQUARE19, True)])
def test_a_swap_in_a_game_it_does_not_cover_is_answered_by_the_level(core, service, monkeypatch, board, on):
    state = offered_swap(board)
    own = own_move(service, state)
    assert (own["ai_type"], own["move"]["type"]) == ("heuristic", "swap_sides")
    if not on:
        monkeypatch.setattr(fts, "_core", None)
    assert same(service(state), own)


def test_it_answers_a_swap_in_a_game_it_covers(core, service):
    reply = service(offered_swap(BoardType.SQUARE8))
    assert (reply["ai_type"], reply["move"]["type"]) == ("whole_turn", "swap_sides")


@pytest.mark.parametrize("fault", ["raises", "no move", "illegal move"])
def test_a_fault_leaves_the_move_to_the_level(core, service, monkeypatch, fault):
    state = start(BoardType.SQUARE8)
    own, legal = own_move(service, state), GameEngine.get_valid_moves(state, 1)[0]

    def faulty(self, _):
        if fault == "raises":
            raise RuntimeError("test")
        return None if fault == "no move" else legal.model_copy(update={"player": 2})

    monkeypatch.setattr(TurnRaceAI, "covered_move", faulty)
    assert same(service(state), own)


def test_a_difference_from_the_rules_engine_stops_its_use(core, service, monkeypatch):
    state, think = start(BoardType.SQUARE8), fts.Core.think
    own = own_move(service, state)

    def wrong(self, *args, **kwargs):
        line, found, end = think(self, *args, **kwargs)
        end.hand[0] += 1
        return line, found, end

    monkeypatch.setattr(fts.Core, "think", wrong)
    assert same(service(state), own)
    assert fts.get_core() is None
    monkeypatch.setattr(fts.Core, "think", lambda *_, **__: pytest.fail("used again"))
    assert same(service(state), own)


def test_a_request_that_names_a_method_gets_it(core, service):
    assert service(start(BoardType.SQUARE8), ai_type="random")["ai_type"] == "random"


def test_a_finished_game_has_no_turn_to_limit():
    state = start(BoardType.SQUARE8)
    state = GameEngine.apply_move(state, GameEngine.get_valid_moves(state, 1)[0])  # so that there is a turn
    state.current_phase = GamePhase.GAME_OVER
    assert TurnClock().allowance(state, 1, 8000, 1.5) == 8000
    assert get_ladder_tier_config(5, BoardType.SQUARE8, 2).turn_limit == 1.5


NEW_NETWORKS = {fields["whole_turn_net"] for _, rows in NEW_LADDERS.values() for _, fields in rows if "whole_turn_net" in fields}


@pytest.fixture
def new_ladder(core, monkeypatch, network, programs, tmp_path):
    """The service with the new ladder switched on: asks a level for the next step."""
    for name in NEW_NETWORKS:
        shutil.copy(tmp_path / network, tmp_path / name)
    monkeypatch.setattr(bot_program, "_BOTS", programs)
    monkeypatch.setattr(main, "ai_instances", {})
    monkeypatch.setenv("RINGRIFT_NEW_LADDER", "1")
    client = TestClient(main.app)

    def ask(state, level):
        reply = client.post("/ai/move", json={"game_state": as_the_site_sends(state.model_dump(mode="json", by_alias=True)),
                                              "player_number": state.current_player, "difficulty": level, "seed": 5})
        assert reply.status_code == 200, reply.text
        return reply.json()

    return ask


NEW_PLAYERS = {BoardType.SQUARE8: ["random", *["whole_turn"] * 4, "heuristic", *["whole_turn"] * 4, "brs", "minimax"],  # then the mix
               BoardType.HEX8: ["random", *["whole_turn"] * 3, "heuristic", "whole_turn", "brs", *["minimax"] * 2]}
EVERY_NEW_LEVEL = [(board, level) for board, (_, rows) in NEW_LADDERS.items() for level in range(1, len(rows) + 1)]


@pytest.mark.parametrize("board, level", EVERY_NEW_LEVEL)
def test_every_level_of_the_new_ladder_plays_a_turn(new_ladder, board, level):
    target, rows = NEW_LADDERS[board]
    state = first = with_points(start(board), target)
    for _ in range(12):
        reply = new_ladder(state, level)
        mix = rows[level - 1][1].get("whole_turn_share") and reply["ai_type"] == "minimax"
        assert mix or reply["ai_type"] == (NEW_PLAYERS[board] + ["whole_turn"] * 5)[level - 1]
        assert reply["fallback_reason"] is None
        assert reply["model_id"] in (None, rows[level - 1][1].get("whole_turn_net"))
        assert reply["difficulty"] == level
        assert reply["use_neural_net"] == ("whole_turn_net" in rows[level - 1][1])
        state = GameEngine.apply_move(state, Move.model_validate(reply["move"]))
        if state.current_player != first.current_player:
            break
    else:
        pytest.fail("the turn did not end")


def test_the_service_names_the_missing_parts_at_its_start(new_ladder, monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(points_judgement, "MODELS_DIR", tmp_path)
    assert points_judgement.new_ladder_missing() == []
    monkeypatch.setattr(bot_program, "_BOTS", tmp_path / "none")
    (tmp_path / "other").mkdir()
    for name in NEW_NETWORKS:
        (tmp_path / "other" / name).write_bytes(b"not a network")
    monkeypatch.setattr(points_judgement, "MODELS_DIR", tmp_path / "other")
    assert [part.split(":")[0] for part in points_judgement.new_ladder_missing()] == [
        *(f"square8 level {d}" for d in (8, 9, 10, 13, 14, 17)), *(f"hex8 level {d}" for d in (6, 10, 13))]
    with TestClient(main.app):
        pass
    assert caplog.text.count("[New ladder] Missing") == 9
    monkeypatch.delenv("RINGRIFT_NEW_LADDER")
    caplog.clear()
    with TestClient(main.app):
        pass
    assert "[New ladder]" not in caplog.text


def levels_reported(**query):
    reply = TestClient(main.app).get("/internal/ladder/health", params={"board_type": "square8", "num_players": 2, **query})
    assert reply.status_code == 200, reply.text
    return {row["difficulty"]: row for row in reply.json()["tiers"]}, reply.json()["summary"]["missing_new_ladder_parts"]


def test_the_level_check_reports_the_new_players_and_what_they_lack(new_ladder, monkeypatch, tmp_path):
    monkeypatch.setattr(points_judgement, "MODELS_DIR", tmp_path)
    rows, missing = levels_reported()
    assert missing == 0
    assert all(rows[d]["availability"] == "available" for d in range(1, 18))  # no network of today's levels is asked for
    assert [rows[d]["ai_type"] for d in range(1, 13)] == [
        "random", *["easy"] * 4, "heuristic", "heuristic", *["whole_turn"] * 3, "brs", "minimax"]
    assert {rows[d]["ai_type"] for d in range(13, 18)} == {"whole_turn"}
    assert [d for d in rows if rows[d]["use_neural_net"]] == []
    assert levels_reported(difficulty=17)[0] == {17: rows[17]}
    assert [rows[d]["artifacts"]["new_ladder"]["player"] for d in (13, 14)] == ["minimax_or_styles", "styles"]
    assert rows[2]["artifacts"]["new_ladder"]["player"] == "best_of_3"
    # The picker names a level by its player, or by its method if the level has no more than that.
    square8, hex8 = [[row["artifacts"].get("new_ladder", row).get("player", row["ai_type"]) for row in board.values()]
                     for board in (rows, levels_reported(board_type="hex8")[0])]
    assert hex8[7:9] == ["minimax_brief", "minimax"]
    assert (len(set(square8)), len(set(hex8))) == (17, 13)
    assert rows[2]["rules"] == {"scoring": "multiplier", "pointsTarget": 48, "ringsPerPlayer": 24, "territoryClaim": "keep-a-stack"}

    monkeypatch.setattr(bot_program, "_BOTS", tmp_path / "none")
    monkeypatch.setattr(points_judgement, "MODELS_DIR", tmp_path / "none")
    lacking, missing = levels_reported()
    assert missing == 6
    assert [d for d in lacking if lacking[d]["artifacts"].get("new_ladder", {}).get("missing")] == [8, 9, 10, 13, 14, 17]
    monkeypatch.delenv("RINGRIFT_NEW_LADDER")
    off, missing = levels_reported()
    assert missing == 0 and list(off) == list(range(1, 11))
    for d, today in {8: 3, 9: 3, 10: 3, 13: 5, 14: 6, 17: 9}.items():  # as today's level behind it, but for the missing part
        assert lacking[d]["artifacts"].pop("new_ladder")["player"] is None
        assert lacking[d] == {**off[today], "difficulty": d}


def tiers(state, levels=10):
    return [points_level(get_ladder_tier_config(level_of_today(d, state), state.board.type, len(state.players)), state, d)
            for d in range(1, levels + 1)]


def test_the_new_ladder_is_off_and_only_for_the_settings_it_was_measured_with(monkeypatch):
    games = [with_points(start(BoardType.SQUARE8)), with_points(start(BoardType.SQUARE8), 36),
             with_points(start(BoardType.HEX8), 48), start(BoardType.HEX8), with_points(start(BoardType.HEX8), 60)]
    before = [tiers(g) for g in games]
    assert not any(t.whole_turn_ms for game in before for t in game)
    monkeypatch.setenv("RINGRIFT_NEW_LADDER", "1")
    new, *others, hex8 = [tiers(g, 17) for g in games]
    assert others == [[*game, *game[-1:] * 7] for game in before[1:-1]]  # above 10: level 10
    assert [new[0], new[5]] == before[0][:2] and [hex8[0], hex8[4]] == before[-1][:2]
    assert hex8[12:] == hex8[12:13] * 5  # 13 levels
    rings = with_points(start(BoardType.SQUARE8))
    rings.rules_options |= {"leaveRing": "either", "leftRings": "safe"}
    assert not any(t.whole_turn_ms for t in tiers(rings, 17))
    for ladder in (new, hex8[:13]):
        assert len({((t.ai_type, t.think_time_ms) if not t.whole_turn_ms else None, t.whole_turn_ms and (t.whole_turn_bot or t.whole_turn_style), t.whole_turn_share)
                    for t in ladder}) == len(ladder)


@pytest.mark.parametrize("board, target", [(BoardType.SQUARE8, 48), (BoardType.HEX8, 60)])
@pytest.mark.parametrize("name", EASY)
def test_an_easy_player_plays_the_turn_it_planned(core, name, board, target):
    player, state, plans = EasyTurnAI(1, AIConfig(difficulty=1, rng_seed=3), name), with_points(start(board), target), 0
    while state.game_status == GameStatus.ACTIVE and plans < 25:
        thought, me = len(player.thoughts), state.current_player
        player.player_number = me
        while state.game_status == GameStatus.ACTIVE and state.current_player == me:
            state = GameEngine.apply_move(state, player.covered_move(state))
        assert len(player.thoughts) - thought <= 1 and not player.plan
        plans += 1


def test_level_2_plays_its_share_of_an_easy_players_turns(core, monkeypatch):
    asked, state = [], with_points(start(BoardType.SQUARE8))
    monkeypatch.setattr(EasyTurnAI, "_heuristic_turn", lambda self, s: asked.append(1) or self._random_turn(s, 0.0))
    for name, share in EASY.items():
        asked.clear()
        player = EasyTurnAI(1, AIConfig(difficulty=1, rng_seed=1), name)
        for _ in range(100):
            player.plan = []
            player.covered_move(state)
        assert abs(len(asked) - 100 * (share if isinstance(share, float) else 0)) <= 12


def test_level_2_takes_its_win_in_an_easy_players_turns_too(core, monkeypatch):
    from app.ai import turn_guard

    asked, select = [], turn_guard.select_move
    monkeypatch.setattr(turn_guard, "select_move", lambda ai, state: asked.append(ai.config.turn_guard) or select(ai, state))
    EasyTurnAI(1, AIConfig(difficulty=1, rng_seed=1), "half")._heuristic_turn(with_points(start(BoardType.SQUARE8)))
    assert asked and set(asked) == {"win"}


def test_the_careful_player_leaves_a_turn_that_hands_over_a_win(core, monkeypatch):
    """It looks in half of its turns and then plays the first of its other turns that is safe."""
    state, seen = with_points(start(BoardType.SQUARE8)), []
    player = EasyTurnAI(1, AIConfig(difficulty=1, rng_seed=1), "careful")
    own, safe = player._random_turn(state, 0.0), player._random_turn(state, 0.0)
    assert own[0] != safe[0]
    monkeypatch.setattr(EasyTurnAI, "_heuristic_turn", lambda self, s: own)
    monkeypatch.setattr(EasyTurnAI, "_random_turn", lambda self, s, halt: safe)
    monkeypatch.setattr(easy_turn, "_hands_over_a_win", lambda s, after: seen.append(1) or after is own[1])
    turns = [player._new_plan(state, None) for _ in range(200)]
    assert 80 < turns.count(safe[0]) < 120 and turns.count(own[0]) + turns.count(safe[0]) == 200
    monkeypatch.setattr(easy_turn, "_hands_over_a_win", lambda s, after: True)
    assert all(player._new_plan(state, None) == own[0] for _ in range(20))  # nothing is safe


def test_the_best_of_six_turns_is_the_one_that_gains_most(core):
    state = with_points(start(BoardType.SQUARE8))
    state.board.markers = {f"{x},0": MarkerInfo(player=1, position=Position(x=x, y=0), type="regular") for x in range(3)}
    player = EasyTurnAI(1, AIConfig(difficulty=1, rng_seed=1), "best_of_6")
    offered, random_turn = [], player._random_turn
    player._random_turn = lambda s, halt: offered.append(random_turn(s, halt)) or offered[-1]
    steps = player._new_plan(state, None)
    assert len(offered) == 6
    best = max(_gain(state, after) for _, after in offered)
    assert steps in [plan for plan, after in offered if _gain(state, after) == best]


def test_the_mix_draws_its_player_once_a_turn(new_ladder):
    state, turns = with_points(start(BoardType.SQUARE8)), []
    for _ in range(80):
        if state.game_status != GameStatus.ACTIVE or len(turns) == 8:
            break
        me = state.current_player
        if not turns or turns[-1][0] != me:
            turns.append((me, set()))
        moves = GameEngine.get_valid_moves(state, me)
        if moves:
            reply = new_ladder(state, 13)
            assert reply["fallback_reason"] is None
            turns[-1][1].add(reply["ai_type"])
            state = GameEngine.apply_move(state, Move.model_validate(reply["move"]))
        else:
            needed = GameEngine.get_phase_requirement(state, me)
            state = GameEngine.apply_move(state, GameEngine.synthesize_bookkeeping_move(needed, state))
    assert all(len(players) == 1 for _, players in turns[:-1])
    assert set().union(*(players for _, players in turns)) == {"minimax", "whole_turn"}

    tier = replace(get_ladder_tier_config(5, BoardType.SQUARE8, 2), whole_turn_share=0.5)
    drawn = [bot_program.takes_turn(tier, start(BoardType.SQUARE8, name=f"game {n}")) for n in range(1000)]
    assert 450 < sum(drawn) < 550


@pytest.mark.parametrize("choice, options", [
    ("line_reward_option", ["option_2_min_collapse_no_elimination"]),
    ("ring_elimination", [{"stackPosition": {"x": 0, "y": 0}, "capHeight": 1, "totalHeight": 1}]),
    ("region_order", []),
    ("line_order", [{"lineId": "1", "markerPositions": [{"x": 0, "y": 0}]}]),
    ("capture_direction", [{"targetPosition": {"x": 1, "y": 0}, "landingPosition": {"x": 2, "y": 0}, "capturedCapHeight": 1}]),
])
def test_a_choice_can_be_asked_at_every_level(monkeypatch, choice, options):
    monkeypatch.setenv("RINGRIFT_NEW_LADDER", "1")
    client, state = TestClient(main.app), jsonable_encoder(with_points(start(BoardType.SQUARE8)), by_alias=True)

    def ask(level, **more):
        return client.post(f"/ai/choice/{choice}", json={"playerNumber": 1, "difficulty": level, "options": options, **more})

    assert ask(main.MOST_LEVELS + 1).status_code == 422
    for level in (1, 16, main.MOST_LEVELS):
        reply = ask(level)
        assert reply.status_code == 200, reply.text
        assert reply.json()["difficulty"] == level
    # Level 3 of the new ladder starts from today's level 1, level 3 without a game state is today's.
    assert ask(3, gameState=state).json()["aiType"] == "random" != ask(3).json()["aiType"]
