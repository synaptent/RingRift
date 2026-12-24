"""The stored move lists stay within a memory limit, whatever the size of the board."""

from __future__ import annotations

import enum
import gc
import random
import sys
import threading
import types

import pytest

from app.ai import move_cache
from app.ai.move_cache import MoveCache
from app.models import BoardType
from app.rules.default_engine import DefaultRulesEngine
from app.training.initial_state import create_initial_state

ENGINE = DefaultRulesEngine()
MB = 2**20


def _positions(board: BoardType, count: int, players: int = 2, seed: int = 1):
    """Positions of a random game with the move lists of the player to move."""
    state, rng, found = create_initial_state(board, players), random.Random(seed), []
    while len(found) < count:
        moves = ENGINE.get_valid_moves(state, state.current_player)
        if not moves:
            break
        found.append((state, moves))
        state = ENGINE.apply_move(state, rng.choice(moves))
    return found


def _real_bytes(root) -> int:
    seen, todo, size = set(), [root], 0
    while todo:
        item = todo.pop()
        if id(item) in seen or isinstance(item, (type, types.ModuleType, types.FunctionType, enum.Enum)):
            continue
        seen.add(id(item))
        size += sys.getsizeof(item)
        todo.extend(gc.get_referents(item))
    return size


@pytest.mark.parametrize("board", list(BoardType))
def test_the_estimate_is_close_to_the_real_size(board) -> None:
    for state, moves in _positions(board, 30, players=4)[::6]:
        if len(moves) < 20:
            continue
        cache = MoveCache(max_bytes=100 * MB)
        cache.put(state, state.current_player, moves)
        if cache.stats()["size"]:
            assert cache._bytes == pytest.approx(_real_bytes(list(cache._cache.items())), rel=0.35)


def test_a_large_board_stays_within_the_limit() -> None:
    cache = MoveCache(max_bytes=10 * MB)
    positions = _positions(BoardType.SQUARE19, 40)
    for state, moves in positions:
        cache.put(state, state.current_player, moves)
        assert cache._bytes <= 10 * MB
    kept = cache.stats()["size"]
    assert 3 <= kept < 30
    assert cache.stats()["estimated_mb"] <= 10
    # The newest lists are the ones kept, complete and in the same order.
    answers = [cache.get(state, state.current_player) for state, _ in positions]
    eligible = [i for i, (state, _) in enumerate(positions) if cache._eligible(state, state.current_player)]
    assert [i for i, answer in enumerate(answers) if answer is not None] == eligible[-kept:]
    for i in eligible[-kept:]:
        assert answers[i] == positions[i][1]


def test_the_count_stays_exact_when_lists_are_replaced_and_dropped() -> None:
    positions = _positions(BoardType.SQUARE8, 60)
    rng, cache = random.Random(4), MoveCache(max_size=12, max_bytes=2 * MB)
    for _ in range(500):
        state, moves = rng.choice(positions)
        cache.put(state, state.current_player, moves[: rng.randint(1, len(moves))])
        assert cache._bytes == sum(move_cache._estimated_bytes(*entry) for entry in cache._cache.items())
        assert len(cache._cache) <= 12
        assert cache._bytes <= 2 * MB
    cache.clear()
    assert (cache._bytes, cache.stats()["size"]) == (0, 0)


def test_the_number_of_lists_still_counts_too() -> None:
    cache = MoveCache(5)
    for state, moves in _positions(BoardType.SQUARE8, 30):
        cache.put(state, state.current_player, moves)
    assert cache.stats()["size"] == 5


@pytest.mark.parametrize("limit", [0, 1000])
def test_a_limit_too_small_for_any_list_stores_none(limit) -> None:
    cache = MoveCache(max_bytes=limit)
    state, moves = _positions(BoardType.SQUARE8, 1)[0]
    cache.put(state, state.current_player, moves)
    assert cache.get(state, state.current_player) is None
    assert (cache._bytes, cache.stats()["size"]) == (0, 0)


def test_every_request_gets_a_list_of_its_own() -> None:
    cache = MoveCache()
    state, moves = _positions(BoardType.SQUARE8, 1)[0]
    before = list(moves)
    cache.put(state, state.current_player, moves)
    first, second = (cache.get(state, state.current_player) for _ in range(2))
    assert first is not second
    assert first is not moves
    first.clear()
    moves.clear()
    assert second == cache.get(state, state.current_player) == before
    with pytest.raises(Exception, match="frozen"):  # nor can the moves in it be changed
        second[0].player = 9


def test_other_games_never_get_a_list_of_this_game() -> None:
    cache = MoveCache()
    state, moves = _positions(BoardType.SQUARE8, 1)[0]
    cache.put(state.model_copy(update={"id": "one"}), state.current_player, moves)
    assert cache.get(state.model_copy(update={"id": "two"}), state.current_player) is None


def test_many_games_at_once_get_their_own_moves_and_keep_the_limit() -> None:
    cache, wrong = MoveCache(max_bytes=3 * MB), []
    games = [
        [(s.model_copy(update={"id": f"game {g}"}), m) for s, m in _positions(BoardType.SQUARE8, 40, seed=g)]
        for g in range(6)
    ]

    def play(game) -> None:
        for _ in range(5):
            for state, moves in game:
                cache.put(state, state.current_player, moves)
                answer = cache.get(state, state.current_player)
                if answer is not None and answer != moves:
                    wrong.append(state.id)

    threads = [threading.Thread(target=play, args=(game,)) for game in games]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not wrong
    assert cache._bytes == sum(move_cache._estimated_bytes(*entry) for entry in cache._cache.items()) <= 3 * MB


def test_the_default_limits() -> None:
    cache = MoveCache()
    assert cache.max_size == move_cache.MOVE_CACHE_SIZE == 1000
    assert cache.max_bytes == move_cache.MOVE_CACHE_BYTES == 100 * MB
