"""The live service frees a finished MCTS tree, and the moves stay the same."""

from __future__ import annotations

import gc
import itertools
import random
import threading
import weakref

import numpy as np
import pytest

from app import main
from app.ai import finished_trees, mcts_ai
from app.ai.canonical_move_encoding import encode_move_for_board, get_encoder_for_board
from app.ai.finished_trees import TreeCleaner, take_apart
from app.ai.mcts_ai import MCTSAI
from app.ai.mcts_tree import _move_key
from app.models import AIConfig, AIType, BoardType, MoveType
from app.rules.default_engine import DefaultRulesEngine
from app.training.initial_state import create_initial_state

ENGINE = DefaultRulesEngine()


class _Node:
    def __init__(self, parent=None) -> None:
        self.parent, self.children = parent, []
        if parent is not None:
            parent.children.append(self)


def _tree(depth: int, width: int = 3, parent=None) -> _Node:
    node = _Node(parent)
    for _ in range(width if depth else 0):
        _tree(depth - 1, width, node)
    return node


def _nodes(root) -> list:
    found = [root]
    for node in found:
        found.extend(node.children)
    return found


@pytest.fixture
def no_collection():
    """Only the cut links may free a node, not Python's garbage collection."""
    gc.collect()
    gc.disable()
    yield
    gc.enable()


def test_only_the_kept_branch_stays(no_collection) -> None:
    root = _tree(4)
    keep = root.children[1]
    keep.parent = None  # as a player leaves it
    kept, gone = _nodes(keep), [weakref.ref(n) for n in _nodes(root) if n not in _nodes(keep)]
    shape = [(id(n), [id(c) for c in n.children], id(n.parent)) for n in kept]
    assert take_apart([root], [keep, None]) == len(gone) == 121 - 40
    del root
    assert [ref() for ref in gone] == [None] * len(gone)
    assert [(id(n), [id(c) for c in n.children], id(n.parent)) for n in kept] == shape


def test_a_very_deep_tree_is_no_problem(no_collection) -> None:
    root = node = _Node()
    for _ in range(200_000):
        node = _Node(node)
    last = weakref.ref(node)
    del node
    roots = [root]
    del root
    take_apart(roots)
    roots.clear()
    assert last() is None


def test_the_same_tree_given_twice_is_fine() -> None:
    root = _tree(3)
    nodes = _nodes(root)
    take_apart([root, root.children[0], None], [])
    assert not any(n.children or n.parent for n in nodes)


def test_a_broken_tree_does_not_stop_the_cleaner() -> None:
    cleaner = TreeCleaner()
    cleaner.add([object()], [])
    root = _tree(2)
    cleaner.add([root], [])
    assert cleaner.wait(10)
    assert root.children == []


def test_giving_a_tree_away_does_not_wait(monkeypatch) -> None:
    started, go = threading.Event(), threading.Event()

    def slow(roots, keep, rest):
        started.set()
        go.wait(10)

    monkeypatch.setattr(finished_trees, "take_apart", slow)
    cleaner = TreeCleaner()
    cleaner.add([_Node()], [])  # returns although the work cannot finish
    assert started.wait(10)
    assert not cleaner.wait(0)
    go.set()
    assert cleaner.wait(10)


def test_the_cleaner_lets_the_reply_leave_and_rests_in_between(monkeypatch) -> None:
    """Without this, answers on large boards came up to half a second late."""
    slept = []
    clock = itertools.count()
    monkeypatch.setattr(finished_trees.time, "sleep", slept.append)
    monkeypatch.setattr(finished_trees.time, "perf_counter", lambda: next(clock) * finished_trees.WORK_SECONDS)
    cleaner = TreeCleaner()
    cleaner.add([_tree(3)], [])
    assert cleaner.wait(10)
    assert slept[0] == finished_trees.REPLY_FIRST_SECONDS
    assert slept[1:].count(finished_trees.REST_SECONDS) == len(slept) - 1 > 10


# -- whole searches ----------------------------------------------------------


class _Network:
    """Every position is worth the same and a few moves stand out, so searches go deep and
    the players find each other's replies: the next search goes on from a large branch.
    ``during`` runs in the middle of a search.
    """

    def __init__(self, during=None) -> None:
        self.during = during

    def evaluate_batch(self, states, value_head=None):
        if self.during is not None:
            self.during()
        rows = [np.random.default_rng([len(s.move_history), abs(s.zobrist_hash)])
                .random(get_encoder_for_board(s.board.type).policy_size, dtype=np.float32) ** 400 + 1e-9
                for s in states]
        return [0.25] * len(states), [row / row.sum() for row in rows]

    @staticmethod
    def encode_move(move, board):
        return encode_move_for_board(move, board)


class _MidSearchCleaner:
    """Takes a tree apart in the middle of a later search, the worst moment for a mistake."""

    def __init__(self) -> None:
        self.jobs: list = []
        self.done = 0

    def add(self, roots, keep) -> None:
        self.jobs.append((roots, keep))

    def step(self) -> None:
        if self.jobs:
            self.done += take_apart(*self.jobs.pop(0))


def _play(monkeypatch, *, players, incremental, network, live, processes=1, turns=8):
    """Searched choices of one game (the move, the visits of every root move and the branch
    kept) and how many nodes searches took over from earlier ones."""
    clock = itertools.count()
    monkeypatch.setattr(mcts_ai.time, "monotonic", lambda: next(clock) * 0.01)
    chosen, seats, reused = [], {}, 0
    # From the middle of a game, where a position has few enough moves to search several deep.
    state, rng, process = create_initial_state(BoardType.SQUARE8, players), random.Random(5), random.Random(2)
    seen, branch = {}, None
    select = MCTSAI._select_best_move_legacy if not incremental else None

    def note(self, root, *args):
        seen["root"] = [(_move_key(c.move), c.visits) for c in root.children]
        return select(self, root, *args)

    if select is not None:
        monkeypatch.setattr(MCTSAI, "_select_best_move_legacy", note)
    while len(chosen) < turns:
        seat = state.current_player
        moves = ENGINE.get_valid_moves(state, seat)
        if len(moves) == 1 or len(state.move_history) < 40 or seat != 1:
            # The others play what the search expected of them, so its branch can be used again.
            likely = sorted(branch.children if branch else [], key=lambda c: -c.visits)
            branch = next((c for c in likely if any(_move_key(c.move) == _move_key(m) for m in moves)), None)
            move = branch.move if branch else rng.choice(moves)
            state = ENGINE.apply_move(state, move)
            continue
        key = (seat, process.randrange(processes))
        if key not in seats:
            config = AIConfig(difficulty=6, think_time=2000, randomness=0, rngSeed=3, use_neural_net=False,
                              use_incremental_search=incremental)
            seats[key] = MCTSAI(seat, config)
            seats[key].nnue_policy_model, seats[key].neural_net = None, network
            seats[key].keep_finished_tree = not live
        player = seats[key]
        before = player.last_root or player.last_root_lite
        old = {id(n) for n in _nodes(before)} if before else set()
        move = player.select_move(state)
        if not live:
            root = player._training_root or player._training_root_lite
            reused += sum(id(n) in old for n in _nodes(root))
        branch = player.last_root or player.last_root_lite
        chosen.append((_move_key(move), seen.get("root"), branch.visits, len(_nodes(branch))))
        assert (player._training_root is None and player._training_root_lite is None) == live
        state = ENGINE.apply_move(state, move)
    if select is not None:
        monkeypatch.setattr(MCTSAI, "_select_best_move_legacy", select)
    return chosen, reused


def _assert_moves_and_visits_are_the_same(
    monkeypatch,
    *,
    players: int,
    incremental: bool,
    processes: int,
) -> None:
    """``processes``: the game's requests reach either of two players for the same seat."""
    game = {"players": players, "incremental": incremental, "processes": processes}
    training, reused = _play(monkeypatch, network=_Network(), live=False, **game)
    cleaner = _MidSearchCleaner()
    monkeypatch.setattr(mcts_ai, "tree_cleaner", cleaner)
    live, _ = _play(monkeypatch, network=_Network(cleaner.step), live=True, **game)
    assert live == training
    assert incremental or reused > 20  # the other mode hardly ever can in a real game: see the next test
    assert cleaner.done > 300


@pytest.mark.parametrize("players", [2, 3, 4])
@pytest.mark.parametrize("incremental", [False, True])
def test_moves_and_visits_are_the_same(monkeypatch, players, incremental) -> None:
    """Single-process searches stay identical when the live service frees finished trees.

    The two-process matrix lives in ``test_finished_trees_two_processes.py`` so each
    file stays well below the per-file CI timeout.
    """
    _assert_moves_and_visits_are_the_same(
        monkeypatch,
        players=players,
        incremental=incremental,
        processes=1,
    )


@pytest.mark.parametrize("incremental", [False, True])
def test_the_branch_for_the_next_move_is_left_exactly_as_it_was(monkeypatch, incremental) -> None:
    cleaner = _MidSearchCleaner()
    monkeypatch.setattr(mcts_ai, "tree_cleaner", cleaner)
    clock = itertools.count()
    monkeypatch.setattr(mcts_ai.time, "monotonic", lambda: next(clock) * 0.01)
    state, rng = create_initial_state(BoardType.SQUARE8, 2), random.Random(5)
    while len(state.move_history) < 40 or len(ENGINE.get_valid_moves(state, state.current_player)) < 2:
        state = ENGINE.apply_move(state, rng.choice(ENGINE.get_valid_moves(state, state.current_player)))
    player = MCTSAI(state.current_player, AIConfig(difficulty=6, think_time=4000, randomness=0, rngSeed=3,
                                                   use_neural_net=False, use_incremental_search=incremental))
    player.nnue_policy_model, player.neural_net, player.keep_finished_tree = None, _Network(), False
    player.select_move(state)

    def picture():
        return [(id(n), id(n.parent), [id(c) for c in n.children], n.visits, n.wins, len(n.untried_moves))
                for n in _nodes(player.last_root or player.last_root_lite)]

    before = picture()
    assert len(before) > 1
    assert not cleaner.done
    cleaner.step()
    assert cleaner.done > 10
    assert picture() == before


@pytest.mark.parametrize("incremental", [False, True])
def test_after_a_move_only_the_branch_of_that_move_stays(monkeypatch, no_collection, incremental) -> None:
    cleaner = TreeCleaner()
    monkeypatch.setattr(mcts_ai, "tree_cleaner", cleaner)
    made = weakref.WeakSet() if not incremental else None
    if made is not None:
        init = mcts_ai.MCTSNode.__init__

        def count(self, *args, **kwargs):
            init(self, *args, **kwargs)
            made.add(self)

        monkeypatch.setattr(mcts_ai.MCTSNode, "__init__", count)
    player = MCTSAI(1, AIConfig(difficulty=5, think_time=300, randomness=0, rngSeed=3, use_neural_net=False,
                                use_incremental_search=incremental))
    player.keep_finished_tree = False
    player.select_move(create_initial_state(BoardType.SQUARE8, 2))
    assert cleaner.wait(30)
    branch = player.last_root or player.last_root_lite
    assert branch.parent is None
    assert player.get_visit_distribution() == ([], [])
    if made is not None:
        assert set(made) == set(_nodes(branch))


def test_a_swap_frees_everything(monkeypatch) -> None:
    cleaner = TreeCleaner()
    monkeypatch.setattr(mcts_ai, "tree_cleaner", cleaner)
    player = MCTSAI(2, AIConfig(difficulty=5, think_time=100, randomness=0, rngSeed=3, use_neural_net=False))
    player.keep_finished_tree = False
    state = create_initial_state(BoardType.SQUARE8, 2)
    state = ENGINE.apply_move(state, ENGINE.get_valid_moves(state, 1)[0])
    while state.current_player == 1:
        state = ENGINE.apply_move(state, ENGINE.get_valid_moves(state, 1)[0])
    player.select_move(state)
    branch = player.last_root
    assert branch is not None
    swap = ENGINE.get_valid_moves(state, 2)[0].model_copy(update={"type": MoveType.SWAP_SIDES})
    monkeypatch.setattr(player, "maybe_select_swap_move", lambda *a: swap)
    assert player.select_move(state) is swap
    assert cleaner.wait(30)
    assert player.last_root is None
    assert branch.children == []


def test_training_code_still_gets_the_finished_tree() -> None:
    player = MCTSAI(1, AIConfig(difficulty=5, think_time=100, randomness=0, rngSeed=3, use_neural_net=False))
    assert player.keep_finished_tree
    player.select_move(create_initial_state(BoardType.SQUARE8, 2))
    assert player.get_last_search_root().children
    moves, shares = player.get_visit_distribution()
    assert moves
    assert sum(shares) == pytest.approx(1)


def test_only_a_live_move_frees_its_tree() -> None:
    config = AIConfig(difficulty=5, use_neural_net=False)
    assert main._create_ai_instance(AIType.MCTS, 1, config).keep_finished_tree
    assert not main._create_ai_for_request(AIType.MCTS, 1, config, BoardType.SQUARE8).keep_finished_tree
