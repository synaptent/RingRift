"""The compiled turn search must agree with GameEngine exactly.

The comparison tests walk games and made-up positions and check, at every
node, the move list and the resulting states against GameEngine (see
turn_search_compare.py, which also runs longer comparisons). A failure here
after a rules change means app/ai/native/turn_search.cpp needs the same change.
"""

from __future__ import annotations

import json
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from app.ai import (
    fast_turn_search as fts,
    turn_tactics,
)
from app.ai.native import build
from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, GameState, GameStatus, MarkerInfo, Position, RingStack
from app.rules.standard_rules import RULES_LEVELS
from app.training.initial_state import create_initial_state
from tests.unit.ai import turn_search_compare as tsc

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
BOARDS = [BoardType.SQUARE8, BoardType.HEX8]


@pytest.fixture(scope="module")
def core(tmp_path_factory) -> fts.Core:
    if build.find_compiler() is None:
        pytest.skip("no C++ compiler")
    return fts.Core(build.build(tmp_path_factory.mktemp("native") / "_turn_search.so"))


@pytest.fixture
def use_core(core, monkeypatch):
    monkeypatch.delenv("RINGRIFT_FAST_TURN_SEARCH", raising=False)
    monkeypatch.setattr(fts, "_core", core)
    monkeypatch.setattr(fts, "_tried", True)
    monkeypatch.setattr(turn_tactics, "USE_FAST_SEARCH", True)
    return core


def test_levels_keep_the_python_search_by_default(monkeypatch):
    assert not turn_tactics.USE_FAST_SEARCH
    monkeypatch.setattr(fts, "search", lambda *_: pytest.fail("the compiled search was used"))
    state = _load("square8_2p_whole_turn_win.json")
    turn_tactics._search_turn(state, state.current_player, time.time() + 5, 50)


def _load(name: str) -> GameState:
    return GameState.model_validate(json.loads((FIXTURES / name).read_text()))


def _same(compare: tsc.Comparison) -> None:
    assert not compare.differences, [{k: v for k, v in d.items() if k != "state"} for d in compare.differences[:3]]


@pytest.mark.parametrize("board", BOARDS)
def test_games_match_the_engine(core, board):
    compare = tsc.Comparison(core)
    for seed in range(10):
        rng = random.Random(seed)
        tsc.play(compare, tsc.start(board, rng, explicit=seed % 5 == 4), rng, limit=6, steps=500)
    _same(compare)
    assert compare.count["nodes"] > 500
    assert not any("unsupported" in name for name in compare.count), compare.count


@pytest.mark.parametrize("board", BOARDS)
def test_made_up_positions_match_the_engine(core, board):
    compare = tsc.Comparison(core)
    for seed in range(700):
        rng = random.Random(seed)
        tsc.play(compare, tsc.random_board(board, rng, explicit=seed % 6 == 5), rng, limit=5, steps=8)
    _same(compare)
    # Rules random games rarely meet; one that never came up was not tested.
    for name in (
        "recovery line option 1", "recovery line option 2", "recovery fallback option None",
        "recovery stack_strike option None", "elimination for line", "elimination for territory",
        "elimination for recovery", "move choose_line_option", "move forced_elimination",
        "territory choice among several regions", "same player moves again", "ended by last player standing",
        "ended by sole survivor", "ended by elimination", "ended by territory",
        "ended by stalemate without hands: territory", "ended by stalemate without hands: eliminated",
        "ended by stalemate without hands: markers", "ended by stalemate without hands: last actor",
        "ended by stalemate with hands: territory", "ended by stalemate with hands: eliminated",
    ):
        assert compare.count[name], name


@pytest.mark.parametrize("board", BOARDS)
def test_points_and_the_claim_rule_match_the_engine(core, board):
    compare = tsc.Comparison(core)
    for seed in range(8):
        rng = random.Random(seed)
        tsc.play(compare, tsc.start(board, rng, explicit=seed % 5 == 4, points=True), rng, limit=6, steps=500)
    for seed in range(400):
        rng = random.Random(seed)
        tsc.play(compare, tsc.random_board(board, rng, explicit=seed % 6 == 5, points=True), rng, limit=5, steps=8)
    _same(compare)
    for name in ("ended by points", "ended by territory", "ended by last player standing", "move forced_elimination",
                 "elimination for territory", "elimination for recovery"):
        assert compare.count[name], name


@pytest.mark.parametrize("board", BOARDS)
def test_rounds_of_real_moves_match_the_engine(core, board):
    compare = tsc.Comparison(core)
    for seed in range(8):
        rng = random.Random(seed)
        state = tsc.start(board, rng, explicit=seed % 5 == 4, points=seed % 2 == 0, real=True)
        tsc.play(compare, state, rng, limit=6, steps=500)
    for seed in range(500):
        rng = random.Random(seed)
        state = tsc.random_board(board, rng, explicit=seed % 6 == 5, points=seed % 2 == 0, real=True)
        tsc.play(compare, state, rng, limit=5, steps=8)
    _same(compare)
    for name in ("ended by round without a real move", "ended by last player standing", "move forced_elimination",
                 "a ring lost", "a ring lost by choice"):
        assert compare.count[name], name


@pytest.mark.parametrize("ring", ["either", "jumps"])
@pytest.mark.parametrize("board", BOARDS)
def test_rings_left_behind_match_the_engine(core, board, ring):
    compare = tsc.Comparison(core)
    for seed in range(8):
        rng = random.Random(seed)
        state = tsc.start(board, rng, explicit=seed % 5 == 4, points=True, real=seed % 4 != 3, ring=ring)
        tsc.play(compare, state, rng, limit=8, steps=500)
    for seed in range(500):
        rng = random.Random(seed)
        state = tsc.random_board(board, rng, explicit=seed % 6 == 5, points=seed % 4 != 3, real=seed % 5 != 4, ring=ring)
        tsc.play(compare, state, rng, limit=7, steps=8)
    _same(compare)
    steps = ["overtaking_capture", "continue_capture_segment"] + ["move_stack"] * (ring == "either")
    for name in (*(f"{step} leaves {end}" for step in steps for end in ("top", "bottom")),
                 "a second ring left in one turn", "the other player's stack after leaving a ring"):
        assert compare.count[name], name
    assert compare.count["move_stack leaves top"] == 0 or ring == "either"


@pytest.mark.parametrize("board", BOARDS)
def test_games_with_rings_left_behind_match_the_engine(core, board):
    compare = tsc.Comparison(core)
    for seed in range(4):
        rng = random.Random(seed)
        tsc.play(compare, tsc.ring_game(board), rng, limit=8, steps=500)
    _same(compare)
    assert not any("unsupported" in name for name in compare.count), compare.count


@pytest.mark.parametrize("level", RULES_LEVELS)
@pytest.mark.parametrize("board", BOARDS)
def test_the_levels_of_a_new_game_are_left_to_the_engine(core, board, level):
    compare = tsc.Comparison(core)
    tsc.play(compare, create_initial_state(board, 2, rules=level), random.Random(1), limit=2, steps=5)
    assert any("unsupported" in name for name in compare.count), compare.count


@pytest.mark.parametrize("board", BOARDS)
def test_the_core_does_differ_when_it_is_not_told_the_options(core, board, monkeypatch):
    encode = fts.encode

    def without(option):
        def encoded(state):
            out = encode(state)
            setattr(out, option, 0)
            return out
        return encoded

    for option in ("points_target", "keep_stack", "real_moves", "leave_ring", "left_safe"):
        monkeypatch.setattr(fts, "encode", without(option))
        compare = tsc.Comparison(core)
        for seed in range(300):
            rng = random.Random(seed)
            tsc.play(compare, tsc.random_board(
                board, rng, points=True, real=option == "real_moves",
                ring="either" if option in ("leave_ring", "left_safe") else None), rng, limit=5, steps=8)
        assert compare.differences, option


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("name", ["square8_2p_whole_turn_win.json", "square8_2p_turn_safety.json"])
def test_whole_turn_verdicts_match_the_python_search(core, name, ordered):
    compare = tsc.Comparison(core)
    state = _load(name)
    compare.verdict(state, 700, ordered)
    for move in turn_tactics._moves_for(state)[::6]:
        # The other player's turn, as opponent_can_win_next_turn asks it.
        after = turn_tactics.finish_forced_steps(GameEngine.apply_move(state, move), state.current_player)
        if after is not None and after.game_status == GameStatus.ACTIVE:
            compare.verdict(after, 700, ordered)
    _same(compare)
    assert compare.count["verdict nodes"] > 500


def test_find_turn_win_uses_the_core(use_core, monkeypatch):
    state = _load("square8_2p_whole_turn_win.json")
    called = []
    monkeypatch.setattr(turn_tactics, "attack_order", lambda *a: called.append(1))
    found, line = turn_tactics._search_turn(state, state.current_player, time.time() + 60, 20000, ordered=True)
    assert found is True and not called  # the Python search was not entered
    for move in line:
        assert state.game_status == GameStatus.ACTIVE
        state = GameEngine.apply_move(state, move)
    assert state.winner == line[0].player


def test_running_out_is_unknown_not_no_win(use_core):
    state = _load("square8_2p_turn_safety.json")
    player = state.current_player
    assert fts.search(state, player, time.time() - 1, 20000) == (None, [], 0)
    found, line, nodes = fts.search(state, player, time.time() + 60, 5)
    assert (found, line) == (None, []) and nodes == 6
    assert fts.search(state, 3 - player, time.time() + 60, 20000) == (False, [], 0)


def test_a_win_the_engine_rejects_is_not_used(use_core, monkeypatch):
    state = _load("square8_2p_turn_safety.json")
    player = state.current_player
    first = use_core.generate(fts.encode(state))[0]

    class Wrong:
        def search(self, *args):
            return True, [first], 1

    monkeypatch.setattr(fts, "_core", Wrong())
    assert fts.search(state, player, time.time() + 60, 20000) is None
    assert fts.get_core() is None  # and not asked again


def test_no_library_or_a_stale_one_means_the_python_search(core, monkeypatch, tmp_path):
    with pytest.raises(OSError):
        fts.Core(tmp_path / "missing.so")
    other = tmp_path / "turn_search.cpp"
    shutil.copy(build.SOURCE, other)
    other.write_text(other.read_text() + "\n// changed\n")
    monkeypatch.setattr(fts, "SOURCE", other)
    with pytest.raises(OSError, match="another version"):
        fts.Core(core._lib._name)
    monkeypatch.setattr(fts, "_core", None)
    monkeypatch.setattr(fts, "_tried", True)
    state = _load("square8_2p_whole_turn_win.json")
    assert fts.search(state, state.current_player, time.time() + 60, 20000) is None
    assert turn_tactics.find_turn_win(state, state.current_player, time.time() + 60) is not None


def test_threads_share_the_core(core):
    states = [fts.encode(tsc.random_board(board, random.Random(i))) for board in BOARDS for i in range(20)]

    def verdict(s):
        try:
            found, line, nodes = core.search(s, s.player, 1e6, 3000, False)
        except fts.Unsupported:
            return None
        return found, [fts.core_key(m) for m in line], nodes

    alone = [verdict(s) for s in states]
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(verdict, states * 5)) == alone * 5


def _recovery(double: bool) -> GameState:
    """Player 1 has only markers and a buried ring; sliding to d4 completes one or two lines."""
    state = tsc.start(BoardType.SQUARE8)
    row = [(0, 3), (1, 3), (2, 3), (3, 4)]
    column = [(3, 0), (3, 1), (3, 2)]
    for x, y in row + (column if double else []):
        state.board.markers[f"{x},{y}"] = MarkerInfo(player=1, position=Position(x=x, y=y), type="regular")
    state.board.stacks["7,7"] = RingStack(position=Position(x=7, y=7), rings=[1, 2], stackHeight=2, capHeight=1,
                                          controllingPlayer=2)
    state.players[0].rings_in_hand = 0
    state.current_phase = GamePhase.MOVEMENT
    return state


def test_a_recovery_slide_completing_two_lines_is_declined(core):
    assert core.generate(fts.encode(_recovery(double=False)))
    with pytest.raises(fts.Unsupported):
        core.generate(fts.encode(_recovery(double=True)))


def _stack(rings, cap):
    return RingStack(position=Position(x=0, y=0), rings=rings, stackHeight=len(rings), capHeight=cap,
                     controllingPlayer=rings[-1])


@pytest.mark.parametrize("change", [
    lambda s: s.rules_options.update(boardEdges="torus"),
    lambda s: s.rules_options.update(departureProtocol="r185-v1"),
    lambda s: s.rules_options.update(somethingNew=True),
    lambda s: s.rules_options.update(leaveRing="always"),
    lambda s: s.rules_options.update(leaveRing="either", leftRings="jumpable"),
    lambda s: setattr(s.board, "left_rings", ("0,0",)),
    lambda s: setattr(s.board, "size", 9),
    lambda s: s.players.append(s.players[0].model_copy(update={"player_number": 3})),
    lambda s: s.board.stacks.update({"0,0": _stack([1, 2, 2], 1)}),
    lambda s: s.board.stacks.update({"1,0": _stack([1], 1)}),
    lambda s: s.board.stacks.update({"0,0": _stack([3], 1)}),
    lambda s: s.board.collapsed_spaces.update({"0,0": 0}),
    lambda s: setattr(s, "pending_line_reward_elimination", True),
    lambda s: setattr(s, "must_move_from_stack_key", "0,0"),
    lambda s: setattr(s, "current_phase", GamePhase.CAPTURE),
    lambda s: setattr(s, "current_phase", GamePhase.CHAIN_CAPTURE),
])
def test_states_outside_the_model_are_declined(change):
    state = tsc.start(BoardType.SQUARE8)
    fts.encode(state)
    change(state)
    with pytest.raises(fts.Unsupported):
        fts.encode(state)


def test_other_boards_and_the_pie_rule_are_declined(core):
    for board, players in ((BoardType.SQUARE19, 2), (BoardType.HEXAGONAL, 2), (BoardType.SQUARE8, 3)):
        with pytest.raises(fts.Unsupported):
            fts.encode(create_initial_state(board, players))
    state = tsc.start(BoardType.SQUARE8)
    state.rules_options = {"swapRuleEnabled": True}
    while state.current_player == 1:
        state = GameEngine.apply_move(state, turn_tactics._moves_for(state)[0])
    with pytest.raises(fts.Unsupported):
        core.generate(fts.encode(state))


@pytest.mark.parametrize("switch", ["SKIP_PHASE_INVARIANT", "STRICT_NO_MOVE_INVARIANT"])
def test_other_engine_switches_are_declined(switch, monkeypatch):
    from app import _game_engine_legacy

    monkeypatch.setattr(_game_engine_legacy, switch, True)
    with pytest.raises(fts.Unsupported):
        fts.encode(tsc.start(BoardType.SQUARE8))
