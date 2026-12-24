"""RED->GREEN parity, thread-safety & performance tests for Wave 23 AI search infra.

Covers:
- app.ai.bounded_transposition_table
- app.ai.tree_reuse
- app.ai.move_cache
- app.ai.canonical_move_encoding
- app.ai.model_cache
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone

import pytest
import torch.nn as nn

from app.ai import model_cache
from app.ai.bounded_transposition_table import BoundedTranspositionTable
from app.ai.canonical_move_encoding import encode_move_for_board, get_encoder_for_board
from app.ai.move_cache import MoveCache
from app.ai.neural_net.constants import INVALID_MOVE_INDEX
from app.ai.tree_reuse import (
    TranspositionCache,
    TreeReuseConfig,
    apply_value_decay,
    get_tree_reuse_config,
)
from app.models import (
    BoardState,
    BoardType,
    GamePhase,
    GameState,
    GameStatus,
    Move,
    MoveType,
    Player,
    Position,
    TimeControl,
)
from app.rules.mutable_state import MutableGameState
from app.training.initial_state import create_initial_state


def _make_2p_swap_state(
    *,
    max_players: int = 4,
    move_history: list[Move],
) -> GameState:
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    board = BoardState(type=BoardType.SQUARE8, size=8)
    players = [
        Player(
            id=f"p{i}",
            username=f"P{i}",
            type="ai",
            playerNumber=i,
            isReady=True,
            timeRemaining=600,
            aiDifficulty=None,
            ringsInHand=18,
            eliminatedRings=0,
            territorySpaces=0,
        )
        for i in (1, 2)
    ]
    return GameState(
        id="swap-cache-test",
        boardType=BoardType.SQUARE8,
        rngSeed=None,
        board=board,
        players=players,
        currentPhase=GamePhase.RING_PLACEMENT,
        currentPlayer=2,
        moveHistory=move_history,
        timeControl=TimeControl(initialTime=600, increment=0, type="blitz"),
        spectators=[],
        gameStatus=GameStatus.ACTIVE,
        winner=None,
        createdAt=now,
        lastMoveAt=now,
        isRated=False,
        maxPlayers=max_players,
        totalRingsInPlay=36,
        totalRingsEliminated=0,
        victoryThreshold=18,
        territoryVictoryThreshold=33,
        rulesOptions={"swapRuleEnabled": True},
    )


def test_bounded_tt_zero_capacity_and_invalid_entry_size():
    """BoundedTranspositionTable(0) must disable caching cleanly; from_memory_limit rejects <=0 entry size."""
    tt = BoundedTranspositionTable(max_entries=0)
    tt.put("k", 123)
    assert len(tt) == 0
    assert tt.get("k") is None
    assert tt.evictions == 0

    with pytest.raises(ValueError, match="entry_size_estimate"):
        BoundedTranspositionTable.from_memory_limit(1024 * 1024, entry_size_estimate=0)


def test_tree_reuse_preset_isolation_and_negative_age_decay():
    """get_tree_reuse_config must not expose shared mutable presets; negative age must not amplify."""
    cfg1 = get_tree_reuse_config("tournament")
    original_depth = cfg1.max_reuse_depth
    cfg1.enable = False
    cfg1.max_reuse_depth = 1

    cfg2 = get_tree_reuse_config("tournament")
    assert cfg2.enable is True
    assert cfg2.max_reuse_depth == original_depth

    decay_cfg = TreeReuseConfig(enable=True, value_decay=0.9)
    assert apply_value_decay(0.5, -3, decay_cfg) == pytest.approx(0.5)
    assert apply_value_decay(0.5, 0, decay_cfg) == pytest.approx(0.5)
    assert apply_value_decay(0.5, 2, decay_cfg) == pytest.approx(0.5 * 0.81)


def test_transposition_cache_refresh_at_capacity_and_zero_max_size():
    """Updating an existing key at capacity must not evict another key; max_size=0 must not crash."""
    cache = TranspositionCache(max_size=2)
    cache.put(1, 0.1, [1.0])
    cache.put(2, 0.2, [0.5, 0.5])
    # Refresh existing key 2 at capacity -> key 1 must remain cached!
    cache.put(2, 0.25, [0.6, 0.4])
    assert len(cache) == 2
    assert cache.get(1) == (0.1, [1.0])
    assert cache.get(2) == (0.25, [0.6, 0.4])

    # Subsequent insert should evict LRU (key 1 was accessed before key 2)
    cache.put(3, 0.3, [0.0, 1.0])
    assert len(cache) == 2
    assert cache.get(1) is None
    assert cache.get(2) == (0.25, [0.6, 0.4])
    assert cache.get(3) == (0.3, [0.0, 1.0])

    # Zero capacity disables caching cleanly without IndexError
    zero_cache = TranspositionCache(max_size=0)
    zero_cache.put(42, 0.5, [1.0])
    assert len(zero_cache) == 0
    assert zero_cache.get(42) is None


def test_move_cache_swap_sig_uses_active_player_count_not_max_players():
    """Swap eligibility depends on len(state.players)==2, even when max_players!=2."""
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    p1_move = Move(
        id="m1",
        type=MoveType.PLACE_RING,
        player=1,
        to=Position(x=3, y=3),
        timestamp=now,
        thinkTime=0,
        moveNumber=1,
    )
    p2_move = Move(
        id="m2",
        type=MoveType.PLACE_RING,
        player=2,
        to=Position(x=4, y=4),
        timestamp=now,
        thinkTime=0,
        moveNumber=2,
    )
    tail_move = Move(
        id="m3",
        type=MoveType.NO_TERRITORY_ACTION,
        player=1,
        to=Position(x=0, y=0),
        timestamp=now,
        thinkTime=0,
        moveNumber=3,
    )

    # Same history_len (3), same last_move_sig (tail_move), same board, max_players=4,
    # len(players)==2: state_a has NO prior P2 move (swap legal), state_b HAS a P2 move (swap illegal).
    state_a = _make_2p_swap_state(max_players=4, move_history=[p1_move, p1_move, tail_move])
    state_b = _make_2p_swap_state(max_players=4, move_history=[p1_move, p2_move, tail_move])

    cache = MoveCache(max_size=16)
    cache.put(state_a, 2, ["with_swap"])
    assert cache.get(state_a, 2) == ["with_swap"]
    assert cache.get(state_b, 2) is None


def test_canonical_move_encoding_supports_mutable_state_and_none_guard():
    """encode_move_for_board must accept MutableGameState across all board types and guard None."""
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for board_type, pos in (
        (BoardType.SQUARE8, Position(x=3, y=4)),
        (BoardType.SQUARE19, Position(x=9, y=9)),
        (BoardType.HEX8, Position(x=0, y=0, z=0)),
        (BoardType.HEXAGONAL, Position(x=0, y=0, z=0)),
    ):
        gs = create_initial_state(board_type)
        ms = MutableGameState.from_immutable(gs)
        mv = Move(
            id="p1",
            type=MoveType.PLACE_RING,
            player=1,
            to=pos,
            timestamp=now,
            thinkTime=0,
            moveNumber=1,
        )
        expected = encode_move_for_board(mv, gs)
        assert expected >= 0
        assert encode_move_for_board(mv, ms) == expected
        assert get_encoder_for_board(board_type) is not None

    dummy_move = Move(
        id="p0",
        type=MoveType.PLACE_RING,
        player=1,
        to=Position(x=0, y=0),
        timestamp=now,
        thinkTime=0,
        moveNumber=1,
    )
    assert encode_move_for_board(dummy_move, None) == INVALID_MOVE_INDEX  # type: ignore[arg-type]


def test_model_cache_rejects_nonpositive_tournament_size():
    """set_tournament_mode rejects max_models<=0."""
    saved_max = model_cache.MODEL_CACHE_MAX_SIZE
    try:
        with pytest.raises(ValueError, match="max_models"):
            model_cache.set_tournament_mode(True, max_models=0)
        with pytest.raises(ValueError, match="max_models"):
            model_cache.set_tournament_mode(True, max_models=-5)
    finally:
        model_cache.MODEL_CACHE_MAX_SIZE = saved_max


def test_model_cache_eviction_handles_concurrent_mutation(monkeypatch):
    """evict_stale_models must tolerate concurrent dict mutations without RuntimeError/KeyError."""
    ref = model_cache.get_cache_ref()
    saved_entries = dict(ref)
    try:
        ref.clear()
        monkeypatch.setattr(model_cache, "MODEL_CACHE_MAX_SIZE", 5)

        errors: list[Exception] = []
        stop = threading.Event()

        def writer() -> None:
            idx = 0
            while not stop.is_set():
                now = time.time()
                key = ("arch", "cpu", f"m{idx % 40}", None, "sq8")
                ts = now - model_cache.MODEL_CACHE_TTL_SECONDS - 10 if idx % 2 == 0 else now
                ref[key] = (nn.Linear(2, 1), ts, ts)
                ref.pop(("arch", "cpu", f"m{(idx + 1) % 40}", None, "sq8"), None)
                idx += 1

        t = threading.Thread(target=writer)
        t.start()
        try:
            for _ in range(300):
                try:
                    model_cache.evict_stale_models()
                except (RuntimeError, KeyError) as exc:  # pragma: no cover - red reproduction
                    errors.append(exc)
                    break
        finally:
            stop.set()
            t.join(timeout=2.0)

        assert errors == []
    finally:
        ref.clear()
        ref.update(saved_entries)
