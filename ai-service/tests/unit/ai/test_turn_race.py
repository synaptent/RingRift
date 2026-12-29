"""The whole-turn list and the whole-turn player (app/ai/turn_race.py) against GameEngine."""

import os
import random
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from app.ai import fast_turn_search as fts
from app.ai.native import build
from app.ai.turn_budget import cancellation_signal, selection_deadline
from app.ai.turn_race import WEIGHTS, TurnRaceAI, position, static_value
from app.ai.turn_tactics import _moves_for
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, GamePhase, GameStatus
from app.training.initial_state import create_initial_state
from tests.unit.ai.turn_search_compare import random_board, start

BOARDS = (BoardType.SQUARE8, BoardType.HEX8)
PLACEMENT = 0


@pytest.fixture(scope="module")
def core(tmp_path_factory) -> fts.Core:
    if build.find_compiler() is None:
        pytest.skip("no C++ compiler")
    return fts.Core(build.build(tmp_path_factory.mktemp("native") / "_turn_search.so"))


@pytest.fixture(autouse=True)
def use_core(core, monkeypatch):
    monkeypatch.delenv("RINGRIFT_FAST_TURN_SEARCH", raising=False)
    monkeypatch.setattr(fts, "_core", core)
    monkeypatch.setattr(fts, "_tried", True)


def after_random_moves(board, seed, plies, turn=False):
    rng, state = random.Random(seed), start(board)
    while state.game_status == GameStatus.ACTIVE and (plies > 0 or (turn and state.current_phase != GamePhase.RING_PLACEMENT)):
        state, plies = GameEngine.apply_move(state, rng.choice(_moves_for(state))), plies - 1
    return state


def turn_ends(state, limit):
    """Every end of the turn by plain search through GameEngine, or None past ``limit`` moves."""
    me, seen, ends, todo, n = state.current_player, set(), {}, [state], 0
    while todo:
        now = todo.pop()
        for move in _moves_for(now):
            n += 1
            if n > limit:
                return None
            then = GameEngine.apply_move(now, move)
            key = position(fts.encode(then))
            if key in seen:
                continue
            seen.add(key)
            if then.game_status == GameStatus.ACTIVE and then.current_player == me and \
                    fts.encode(then).phase != PLACEMENT:
                todo.append(then)
            else:
                ends[key] = then
    return ends


def positions(board, seeds, limit):
    for seed in seeds:
        rng = random.Random(seed)
        state = random_board(board, rng) if seed % 2 else after_random_moves(board, seed, rng.randrange(20, 60))
        if state.game_status == GameStatus.ACTIVE:
            try:
                ends = turn_ends(state, limit)
            except ValueError:  # a made-up position where the engine refuses a move it lists
                continue
            if ends:
                yield state, ends


def played(state, line):
    for step in line:
        state = GameEngine.apply_move(
            state, next(m for m in _moves_for(state) if fts.move_key(state.board.type, m) == fts.core_key(step)))
    return state


def compare_ends(state, ends):
    """Problems found; the core must list the same positions, each once, with lines that lead there."""
    core, me, problems = fts.get_core(), state.current_player, []
    listed, complete = core.turns(fts.encode(state))
    reached = set()
    for end, line in listed:
        then = played(state, line)
        reached.add(position(fts.encode(then)))
        gain = [(p.eliminated_rings, p.territory_spaces) for s in (state, then) for p in s.players if p.player_number == me]
        if (end.rings, end.territory) != (gain[1][0] - gain[0][0], gain[1][1] - gain[0][1]):
            problems.append("gains")
        if (bool(end.completed), end.winner) != (then.game_status != GameStatus.ACTIVE, then.winner or 0):
            problems.append("result")
    if not complete or len(reached) != len(listed) or reached != set(ends):
        problems.append(f"{len(listed)} listed, {len(reached)} different, {len(ends)} by GameEngine")
    return problems


@pytest.mark.parametrize("board", BOARDS)
def test_lists_every_end_of_the_turn_once(board):
    checked = 0
    for state, ends in positions(board, range(40), 2500):
        assert compare_ends(state, ends) == []
        checked += 1
        if checked == 12:
            break
    assert checked == 12


@pytest.mark.parametrize("board", BOARDS)
def test_a_node_limit_gives_a_spread_sample(board):
    core, state = fts.get_core(), fts.encode(after_random_moves(board, 5, 40, turn=True))
    everything, complete = core.turns(state)
    assert complete
    some, complete = core.turns(state, node_limit=300, seed=3)
    assert not complete
    assert {e.key for e, _ in some} < {e.key for e, _ in everything}
    assert len({fts.core_key(line[0]) for _, line in some}) > 3


@pytest.mark.parametrize("board", BOARDS)
def test_plays_whole_turns_and_beats_random_moves(board):
    state, rng = after_random_moves(board, 1, 30), random.Random(2)
    ai = TurnRaceAI(1, AIConfig(difficulty=5, think_time=30, rngSeed=1))
    while state.game_status == GameStatus.ACTIVE:
        moves = _moves_for(state)
        move = ai.select_move(state) if state.current_player == 1 else rng.choice(moves)
        assert fts.move_key(board, move) in {fts.move_key(board, m) for m in moves}
        state = GameEngine.apply_move(state, move)
    assert state.winner == 1
    assert fts.get_core() is not None
    assert not any("fallback" in t for t in ai.thoughts)


@pytest.mark.parametrize("style", fts.THINK_STYLES[1:])
@pytest.mark.parametrize("board", BOARDS)
def test_the_other_searches_play_whole_turns_and_beat_random_moves(board, style):
    state, rng = after_random_moves(board, 1, 30), random.Random(2)
    ai = TurnRaceAI(1, AIConfig(difficulty=5, think_time=30, rngSeed=1), style=style)
    while state.game_status == GameStatus.ACTIVE:
        state = GameEngine.apply_move(state, ai.select_move(state) if state.current_player == 1 else rng.choice(_moves_for(state)))
    assert state.winner == 1
    assert fts.get_core() is not None
    assert not any("fallback" in t for t in ai.thoughts)


def test_an_unknown_search_is_refused(core):
    with pytest.raises(ValueError):
        core.think(fts.encode(start(BoardType.SQUARE8)), 1, WEIGHTS[BoardType.SQUARE8], style="other")


@pytest.mark.parametrize("board", BOARDS)
def test_out_of_time_it_still_plays_a_whole_turn(board):
    """The turn is chosen before its first step, so time can not run out between two steps."""
    state, rng = after_random_moves(board, 1, 30), random.Random(2)
    ai, whole = TurnRaceAI(1, AIConfig(difficulty=5, think_time=1, rngSeed=1)), 0
    for _ in range(12):
        while state.game_status == GameStatus.ACTIVE and state.current_player != 1:
            state = GameEngine.apply_move(state, rng.choice(_moves_for(state)))
        before = len(ai.thoughts)
        while state.game_status == GameStatus.ACTIVE and state.current_player == 1:
            move = ai.select_move(state)
            assert fts.move_key(board, move) in {fts.move_key(board, m) for m in _moves_for(state)}
            state = GameEngine.apply_move(state, move)
        thoughts = ai.thoughts[before:]
        # Too little time to find one whole turn: the hand-written player decides that step.
        searched = [t for t in thoughts if "fallback" not in t]
        assert len(searched) <= 1
        assert not searched or thoughts[-1] is searched[0]
        whole += len(searched)
    assert whole
    assert fts.get_core() is not None


@pytest.mark.parametrize("players", (3, 4))
def test_more_than_two_players_get_the_hand_written_player(players):
    state = create_initial_state(BoardType.SQUARE8, players)
    ai = TurnRaceAI(1, AIConfig(difficulty=5, think_time=30, rngSeed=1))
    assert ai.select_move(state) in _moves_for(state)
    assert ai.thoughts == [{"fallback": True}]
    assert static_value(state, 1) is None


@pytest.mark.parametrize("board", BOARDS)
def test_the_plan_holds_when_pieces_arrive_in_another_order(board):
    state, rng, longest = after_random_moves(board, 5, 30), random.Random(3), 0
    ai = TurnRaceAI(1, AIConfig(difficulty=5, think_time=30, rngSeed=1))
    for _ in range(8):
        before, steps = len(ai.thoughts), 0
        while state.game_status == GameStatus.ACTIVE and state.current_player == 1:
            state = state.model_copy(deep=True)
            for name in ("stacks", "markers"):
                pieces = list(getattr(state.board, name).items())
                rng.shuffle(pieces)
                setattr(state.board, name, dict(pieces))
            state, steps = GameEngine.apply_move(state, ai.select_move(state)), steps + 1
        assert len(ai.thoughts) - before <= 1
        longest = max(longest, steps)
        while state.game_status == GameStatus.ACTIVE and state.current_player != 1:
            state = GameEngine.apply_move(state, rng.choice(_moves_for(state)))
    assert longest > 1
    assert not any("fallback" in t for t in ai.thoughts)


def test_an_engine_error_switches_the_search_off(monkeypatch):
    state, right, calls = after_random_moves(BoardType.SQUARE8, 1, 30, turn=True), GameEngine.apply_move, []

    def fails_once(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("refused")
        return right(*args, **kwargs)

    monkeypatch.setattr(GameEngine, "apply_move", staticmethod(fails_once))
    ai = TurnRaceAI(state.current_player, AIConfig(difficulty=5, think_time=30, rngSeed=1))
    assert ai.select_move(state) in _moves_for(state)
    assert fts.get_core() is None
    assert ai.thoughts[-1] == {"fallback": True}


def test_a_state_that_cannot_be_read_is_not_covered(monkeypatch):
    state = after_random_moves(BoardType.SQUARE8, 1, 30, turn=True)

    def unreadable(_):
        raise KeyError("stacks")

    monkeypatch.setattr(fts, "encode", unreadable)
    ai = TurnRaceAI(state.current_player, AIConfig(difficulty=5, think_time=30, rngSeed=1))
    assert ai.select_move(state) in _moves_for(state)
    assert ai.thoughts == [{"fallback": True}]
    assert static_value(state, 1) is None
    assert fts.get_core() is not None


def test_it_keeps_to_a_budget_around_it_and_does_not_start_when_cancelled():
    state = after_random_moves(BoardType.SQUARE8, 1, 30, turn=True)
    ai = TurnRaceAI(state.current_player, AIConfig(difficulty=5, think_time=20_000, rngSeed=1))
    began = time.monotonic()
    with selection_deadline(200):
        ai.select_move(state)
    assert time.monotonic() - began < 5
    ai.plan = []
    with cancellation_signal() as stop, pytest.raises(TimeoutError):
        stop.set()
        ai.select_move(state)


@pytest.mark.parametrize("board", BOARDS)
@pytest.mark.parametrize(("after", "busy"), ((0.0, 0), (0.1, 0), (0.6, 0), (0.3, 2)))
def test_a_cancel_during_the_search_stops_it(board, after, busy):
    """Like the other players it then raises, and it can go on with the game afterwards."""
    state = after_random_moves(board, 1, 12, turn=True)
    ai = TurnRaceAI(state.current_player, AIConfig(difficulty=5, think_time=20_000, rngSeed=1))
    with cancellation_signal() as stop:
        def work():  # like another game's move: holds the interpreter lock
            while not stop.is_set():
                pass

        cancel = threading.Timer(after, stop.set)
        for _ in range(busy):
            threading.Thread(target=work, daemon=True).start()
        began = time.monotonic()
        cancel.start()
        with pytest.raises(TimeoutError, match="search was cancelled"):
            ai.select_move(state)
        assert time.monotonic() - began < after + 2
    assert not ai.plan
    assert fts.get_core() is not None
    ai.config = ai.config.model_copy(update={"think_time": 50})
    assert ai.select_move(state) in _moves_for(state)
    assert "fallback" not in ai.thoughts[-1]


def test_an_interrupt_during_the_search_is_not_lost(request):
    # A shell starts background jobs with SIGINT ignored.
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    request.addfinalizer(lambda: signal.signal(signal.SIGINT, before))
    state = after_random_moves(BoardType.SQUARE8, 1, 12, turn=True)
    ai = TurnRaceAI(state.current_player, AIConfig(difficulty=5, think_time=1000, rngSeed=1))
    returned = []
    with cancellation_signal(), pytest.raises(KeyboardInterrupt):
        threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGINT)).start()
        returned.append(ai.select_move(state))
        time.sleep(5)  # so that a late interrupt cannot end the test run
    assert not returned


def test_takes_a_win_and_leaves_none():
    core = fts.get_core()
    for board in BOARDS:
        for seed in range(1, 60, 2):
            state = fts.encode(random_board(board, random.Random(seed)))
            if state.completed:
                continue
            me = state.player
            try:
                ends, complete = core.turns(state, node_limit=20_000)
                if not ends or not complete:  # made up: no move at all, or a turn without a practical end
                    continue
                verdicts, _ = core.guard(state, me, 1e6)
                wins, _, _ = core.search(state, me, 1e6, 2**62, False)
            except fts.Unsupported:
                continue
            _, found, after = core.think(state, 1e6, WEIGHTS[board], max_expansions=40)
            assert (after.completed and after.winner == me) == wins
            if wins or after.completed or after.player == me:
                continue
            loses = core.search(after, 3 - me, 1e6, 2**62, True)[0]
            assert loses == (fts.SAFE not in verdicts)
            assert (found.exact and found.value == -998) == loses  # -996 and so on: a loss some turns later


def test_finds_a_safe_turn_among_many_that_lose():
    """Of about 30,000 turns here some 97 in 100 let the opponent win at once, all the best-looking ones among them."""
    from app.models import MarkerInfo, Position, RingStack

    core, state = fts.get_core(), start(BoardType.SQUARE8)
    for x, y, rings in ((2, 5, [1, 1, 2]), (4, 3, [1, 1, 2, 2, 1])):
        at = Position(x=x, y=y)
        state.board.stacks[at.to_key()] = RingStack(position=at, rings=rings, stackHeight=len(rings), capHeight=1,
                                                    controllingPlayer=rings[-1])
    for x, y, owner in ((2, 7, 1), (6, 6, 2), (2, 6, 2), (2, 0, 2), (6, 1, 1), (0, 3, 1), (4, 1, 1), (4, 7, 1)):
        at = Position(x=x, y=y)
        state.board.markers[at.to_key()] = MarkerInfo(player=owner, position=at, type="regular")
    state.current_player = 2
    for player, hand, gone in zip(state.players, (11, 15), (2, 0), strict=True):
        player.rings_in_hand, player.eliminated_rings = hand, gone
    encoded = fts.encode(state)
    for seed in range(3):
        _, found, after = core.think(encoded, 3.0, WEIGHTS[BoardType.SQUARE8], seed=seed)  # 1 s is enough on an idle machine
        assert found.root_turns > 25_000
        assert not core.search(after, 1, 60, 2**62, True)[0]


MEMORY = r"""
import random, re, resource, sys
from pathlib import Path
from app.ai import fast_turn_search as fts
from app.ai.turn_race import WEIGHTS
from app.models import BoardType
from tests.unit.ai.turn_search_compare import random_board
from tests.unit.ai.test_turn_race import after_random_moves

core, board = fts.Core(Path(sys.argv[1])), BoardType.SQUARE8
def peak():
    if sys.platform == "darwin":
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(re.search("VmHWM:\s*([0-9]+)", Path("/proc/self/status").read_text())[1]) * 1024  # ru_maxrss counts the parent's
endless = fts.encode(random_board(board, random.Random(21)))
usual = fts.encode(after_random_moves(board, 5, 12, turn=True))
core.think(usual, 0.1, WEIGHTS[board])
before = peak()
try:
    core.turns(endless, seconds=60, room=1)  # room=1: only the core's own memory counts
except fts.Unsupported:
    pass
listing = peak()
_, wide, _ = core.think(usual, 60, WEIGHTS[board])  # stops when the tree is full
print(listing - before, peak() - before, wide.bytes, wide.expansions)
"""


def test_memory_of_a_search_is_bounded(core):
    """The made-up position of seed 21 has a turn whose list once grew until the machine ran out of memory."""
    run = subprocess.run([sys.executable, "-c", MEMORY, core._lib._name], capture_output=True, text=True, check=True,
                         cwd=Path(__file__).parents[3], timeout=300)
    listing, both, held, expansions = map(int, run.stdout.split()[-4:])
    print(f"list {listing / 1e6:.0f} MB, list and tree {both / 1e6:.0f} MB, held {held / 1e6:.0f} MB, {expansions} expansions")
    assert 10e6 < listing < 150e6  # it did grow
    assert both < 150e6
    assert 50e6 < held < 150e6
