"""The MCTS result tables of one process stay under one real byte limit."""

from __future__ import annotations

import copy
import gc
import itertools
import random
import threading

import numpy as np
import pytest

from app.ai import (
    bounded_transposition_table as tables,
    mcts_ai,
)
from app.ai.bounded_transposition_table import (
    BoundedTranspositionTable,
    ProcessTableLimit,
    SharedLimitTable,
    entry_bytes,
)
from app.ai.canonical_move_encoding import encode_move_for_board, get_encoder_for_board
from app.ai.mcts_ai import MCTSAI
from app.ai.mcts_tree import _move_key
from app.models import AIConfig, BoardType
from app.rules.default_engine import DefaultRulesEngine
from app.training.initial_state import create_initial_state

POLICY = 7000  # moves in a square8 policy for 4 players: 27 KB
NO_OWN_LIMIT = 10**12


def result(value: float = 0.5, size: int = POLICY) -> tuple[float, np.ndarray]:
    return value, np.zeros(size, dtype=np.float32)


ENTRY = entry_bytes(result())


def test_an_entry_counts_its_whole_policy() -> None:
    assert 4 * POLICY < ENTRY < 4 * POLICY + 1024


def test_memory_stops_growing_over_many_games() -> None:
    limit = ProcessTableLimit(20 * ENTRY)
    kept = []  # the service keeps the players of finished games too
    for game in range(30):
        table = SharedLimitTable(NO_OWN_LIMIT, limit)
        kept.append(table)
        for i in range(15):
            table.put((game, i), result())
            held = sum(entry[0][1].nbytes for t in kept for entry in t._table.values())
            assert held <= limit.limit_bytes
            assert limit.used_bytes() == sum(len(t) for t in kept) * ENTRY <= limit.limit_bytes
    assert sum(len(t) for t in kept) == 20
    assert len(kept[-1]) == 15  # the game being played keeps all it stored


def test_the_entry_unused_for_longest_goes_first_whichever_table_holds_it() -> None:
    limit = ProcessTableLimit(3 * ENTRY)
    first, second = SharedLimitTable(NO_OWN_LIMIT, limit), SharedLimitTable(NO_OWN_LIMIT, limit)
    first.put("a", result(1.0))
    second.put("b", result(2.0))
    first.put("c", result(3.0))
    assert first.get("a")[0] == 1.0
    second.put("d", result(4.0))
    assert second.get("b") is None
    assert [first.get("a")[0], first.get("c")[0], second.get("d")[0]] == [1.0, 3.0, 4.0]
    assert (first.evictions, second.evictions) == (0, 1)


def test_one_table_also_keeps_its_own_limit() -> None:
    table = SharedLimitTable(4 * ENTRY, ProcessTableLimit(NO_OWN_LIMIT))
    for i in range(10):
        table.put(i, result())
    assert list(table._table) == [6, 7, 8, 9]
    assert table.used_bytes == 4 * ENTRY


def test_an_entry_larger_than_the_limit_is_still_usable() -> None:
    limit = ProcessTableLimit(10)
    table = SharedLimitTable(10, limit)
    table.put("a", result(1.0))
    table.put("b", result(2.0))
    assert table.get("a") is None
    assert table.get("b")[0] == 2.0


def test_replacing_dropping_and_clearing_give_the_bytes_back() -> None:
    limit = ProcessTableLimit(NO_OWN_LIMIT)
    table = SharedLimitTable(NO_OWN_LIMIT, limit)
    table.put("a", result(size=100))
    table.put("a", result())
    table.put("b", result())
    assert limit.used_bytes() == 2 * ENTRY
    assert table.stats()["estimated_memory_mb"] == pytest.approx(2 * ENTRY / 2**20)
    table.discard("a")
    table.discard("a")
    assert limit.used_bytes() == ENTRY
    table.clear()
    assert (limit.used_bytes(), len(table)) == (0, 0)


def test_a_dropped_player_no_longer_counts() -> None:
    limit = ProcessTableLimit(NO_OWN_LIMIT)
    kept, dropped = SharedLimitTable(NO_OWN_LIMIT, limit), SharedLimitTable(NO_OWN_LIMIT, limit)
    kept.put("a", result())
    dropped.put("a", result())
    del dropped
    gc.collect()
    assert limit.used_bytes() == ENTRY


def test_below_the_limit_it_answers_like_the_plain_table() -> None:
    rng = np.random.default_rng(1)
    plain = BoundedTranspositionTable(10**6)
    limited = SharedLimitTable(NO_OWN_LIMIT, ProcessTableLimit(NO_OWN_LIMIT))
    for i in range(2000):
        key = int(rng.integers(300))
        if rng.random() < 0.5:
            assert limited.get(key) is plain.get(key)
        else:
            stored = result(float(i), 10)
            plain.put(key, stored)
            limited.put(key, stored)
        assert (key in limited, len(limited)) == (key in plain, len(plain))
    assert (limited.hits, limited.misses, limited.evictions) == (plain.hits, plain.misses, 0)


def test_searches_in_several_threads_share_the_limit() -> None:
    limit = ProcessTableLimit(5 * ENTRY)
    errors: list[Exception] = []

    def search(seed: int) -> None:
        rng = np.random.default_rng(seed)
        table = SharedLimitTable(NO_OWN_LIMIT, limit)
        held.append(table)
        try:
            for _ in range(400):
                key = int(rng.integers(10))
                if table.get(key) is None:
                    table.put(key, result())
        except Exception as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    held: list[SharedLimitTable] = []
    threads = [threading.Thread(target=search, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert limit.used_bytes() == sum(len(t) for t in held) * ENTRY <= limit.limit_bytes


def test_a_copied_table_counts_too() -> None:
    limit = ProcessTableLimit(5 * ENTRY)
    table = SharedLimitTable(NO_OWN_LIMIT, limit)
    table.put("a", result())
    table.put("b", result())
    twin = copy.deepcopy(table)
    assert twin in limit.tables
    assert limit.used_bytes() == 4 * ENTRY
    for i in range(10):
        twin.put(i, result())
        assert limit.used_bytes() == (len(table) + len(twin)) * ENTRY <= limit.limit_bytes


def test_copying_at_the_limit_makes_room() -> None:
    limit = ProcessTableLimit(3 * ENTRY)
    table = SharedLimitTable(NO_OWN_LIMIT, limit)
    for i in range(3):
        table.put(i, result())
    twin = copy.deepcopy(table)
    assert limit.used_bytes() == (len(table) + len(twin)) * ENTRY <= limit.limit_bytes


@pytest.mark.parametrize(("raw", "megabytes"), [("", 1024), ("300", 300), ("0", 1024), ("-5", 1024), ("1.5g", 1024)])
def test_the_setting_is_a_whole_number_of_megabytes(monkeypatch, raw, megabytes) -> None:
    monkeypatch.setenv("RINGRIFT_MCTS_TABLE_MB", raw)
    assert tables._mcts_table_limit_bytes() == megabytes * 2**20


def test_every_mcts_player_uses_the_process_limit() -> None:
    players = [MCTSAI(seat, AIConfig(difficulty=4, use_neural_net=False)) for seat in (1, 2)]
    for player in players:
        assert isinstance(player.transposition_table, SharedLimitTable)
        assert player.transposition_table._shared is tables.MCTS_TABLES
        assert player.transposition_table in tables.MCTS_TABLES.tables


class _Network:
    """The same answer for the same position, and a count of what it was asked."""

    asked = 0

    def evaluate_batch(self, states, value_head=None):
        self.asked += len(states)
        rngs = [np.random.default_rng([len(s.move_history), abs(s.zobrist_hash)]) for s in states]
        rows = [rng.random(get_encoder_for_board(s.board.type).policy_size, dtype=np.float32)
                for rng, s in zip(rngs, states, strict=True)]
        return [float(rng.uniform(-1, 1)) for rng in rngs], [row / row.sum() for row in rows]

    @staticmethod
    def encode_move(move, board):
        return encode_move_for_board(move, board)


def _play(monkeypatch, table_for) -> tuple[list, int, int]:
    """Six searched turns with a fixed number of searches each: choices, network positions, drops."""
    clock = itertools.count()
    monkeypatch.setattr(mcts_ai.time, "monotonic", lambda: next(clock) * 0.02)
    network, players, chosen, engine = _Network(), {}, [], DefaultRulesEngine()
    state, rng = create_initial_state(BoardType.SQUARE8, 2), random.Random(5)
    while len(chosen) < 6:
        seat = state.current_player
        moves = engine.get_valid_moves(state, seat)
        if len(moves) == 1 or len(state.move_history) < 6:
            state = engine.apply_move(state, rng.choice(moves))
            continue
        if seat not in players:
            player = MCTSAI(seat, AIConfig(difficulty=6, think_time=2000, randomness=0, rngSeed=3, use_neural_net=False))
            player.nnue_policy_model, player.neural_net = None, network
            player.transposition_table = table_for()
            players[seat] = player
        move = players[seat].select_move(state)
        root = players[seat]._training_root_lite or players[seat]._training_root
        chosen.append((_move_key(move), [(_move_key(c.move), c.visits) for c in root.children]))
        state = engine.apply_move(state, move)
    return chosen, network.asked, sum(p.transposition_table.evictions for p in players.values())


def test_moves_are_the_same_with_the_limit(monkeypatch) -> None:
    """A dropped result is asked for again; it never changes the search."""
    def limited(entries: int):
        shared = ProcessTableLimit(entries * ENTRY)
        return lambda: SharedLimitTable(NO_OWN_LIMIT, shared)

    before = _play(monkeypatch, lambda: BoundedTranspositionTable(10**6))
    roomy = _play(monkeypatch, limited(10**6))
    tight = _play(monkeypatch, limited(3))
    assert before[1] > 100
    assert roomy == before
    assert tight[0] == before[0]
    assert tight[1] >= before[1]
    assert tight[2] > 0
