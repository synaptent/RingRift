"""Unit tests for opt-in DescentAI search efficiency optimizations."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from app.ai.descent_ai import DescentAI, NodeStatus
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType
from app.rules.mutable_state import MutableGameState
from app.training.initial_state import create_initial_state


def _make_fake_nn(policy_size: int = 128, value: float = 0.25):
    calls: list[int] = []

    def evaluate_batch(game_states, value_head=None):
        n = len(game_states)
        calls.append(n)
        policy = np.full((n, policy_size), 1.0 / policy_size, dtype=np.float32)
        return [value] * n, policy

    nn = SimpleNamespace(
        model=SimpleNamespace(policy_size=policy_size),
        device="cpu",
        evaluate_batch=evaluate_batch,
        encode_move=lambda m, b: abs(hash(str(m))) % policy_size,
    )
    return nn, calls


def _make_ai(board_type: BoardType = BoardType.SQUARE8, *, think_time: int = 200) -> tuple[DescentAI, list[int]]:
    cfg = AIConfig(
        difficulty=6,
        think_time=think_time,
        randomness=0.0,
        rng_seed=42,
        use_neural_net=False,
    )
    ai = DescentAI(player_number=1, config=cfg)
    ai.use_incremental_search = False
    ai.nn_batcher = None
    nn, calls = _make_fake_nn()
    ai.neural_net = nn
    return ai, calls


def test_default_flags_are_off_and_preserve_baseline_parity() -> None:
    ai_a, _ = _make_ai(BoardType.SQUARE8, think_time=100)
    ai_b, _ = _make_ai(BoardType.SQUARE8, think_time=100)

    assert ai_a.use_tt_leaf_reuse is False
    assert ai_a.skip_unused_policy_eval is False
    assert ai_a.use_small_board_pw is False
    assert ai_a.use_transition_cache is False

    state = create_initial_state(BoardType.SQUARE8, 2)
    val_a = ai_a._descent_iteration(state, depth=0, deadline=None)
    val_b = ai_b._descent_iteration(state, depth=0, deadline=None)
    assert val_a == pytest.approx(val_b)


def test_skip_unused_policy_eval_eliminates_batch1_nn_calls_on_small_boards() -> None:
    state = create_initial_state(BoardType.SQUARE8, 2)
    legal = GameEngine.get_valid_moves(state, 1)[:6]

    # Default (off): makes a batch-1 policy call + batch-6 child eval call.
    ai_default, calls_default = _make_ai()
    ai_default.rules_engine = SimpleNamespace(
        get_valid_moves=lambda *a: legal,
        apply_move=GameEngine.apply_move,
    )
    ai_default._descent_iteration(state, depth=0, deadline=None)
    assert calls_default.count(1) == 1
    assert calls_default.count(len(legal)) == 1

    # Opt-in (on): skips the unused batch-1 policy call completely.
    ai_opt, calls_opt = _make_ai()
    ai_opt.skip_unused_policy_eval = True
    ai_opt.rules_engine = SimpleNamespace(
        get_valid_moves=lambda *a: legal,
        apply_move=GameEngine.apply_move,
    )
    ai_opt._descent_iteration(state, depth=0, deadline=None)
    assert calls_opt.count(1) == 0
    assert calls_opt.count(len(legal)) == 1
    assert ai_opt.last_search_stats["policy_evals_skipped"] == 1

    # Single-move forced node skips policy eval even when small-board PW is enabled.
    ai_forced, calls_forced = _make_ai()
    ai_forced.skip_unused_policy_eval = True
    ai_forced.use_small_board_pw = True
    ai_forced.rules_engine = SimpleNamespace(
        get_valid_moves=lambda *a: legal[:1],
        apply_move=GameEngine.apply_move,
    )
    ai_forced._descent_iteration(state, depth=0, deadline=None)
    assert calls_forced == [1]  # Only the 1 child value eval, not parent policy + child
    assert ai_forced.last_search_stats["policy_evals_skipped"] == 1


@pytest.mark.parametrize("incremental", [False, True])
def test_tt_leaf_reuse_skips_nn_eval_for_transpositions_and_cached_leaves(incremental: bool) -> None:
    state = create_initial_state(BoardType.SQUARE8, 2)
    legal = GameEngine.get_valid_moves(state, 1)[:5]

    ai, calls = _make_ai()
    ai.use_incremental_search = incremental
    ai.use_tt_leaf_reuse = True
    ai.skip_unused_policy_eval = True
    ai.rules_engine = SimpleNamespace(
        get_valid_moves=lambda *a: legal,
        apply_move=GameEngine.apply_move,
    )

    if incremental:
        mstate = MutableGameState.from_immutable(state)
        u0 = mstate.make_move(legal[0])
        from app.ai.tt_key import tt_key

        key0 = tt_key(mstate, mstate.zobrist_hash)
        mstate.unmake_move(u0)
        u1 = mstate.make_move(legal[1])
        key1 = tt_key(mstate, mstate.zobrist_hash)
        mstate.unmake_move(u1)
    else:
        child0 = GameEngine.apply_move(state, legal[0])
        child1 = GameEngine.apply_move(state, legal[1])
        key0 = ai._get_state_key(child0)
        key1 = ai._get_state_key(child1)

    # Seed TT for child 0 (deeper backed-up value 0.77) and leaf cache for child 1 (0.33).
    ai.transposition_table.put(key0, (0.77, {}, NodeStatus.HEURISTIC, [], 5, 1))
    ai._leaf_eval_cache[key1] = 0.33

    if incremental:
        root_mstate = MutableGameState.from_immutable(state)
        root_key = tt_key(root_mstate, root_mstate.zobrist_hash)
        val = ai._descent_iteration_mutable(root_mstate, depth=0, deadline=None)
    else:
        val = ai._descent_iteration(state, depth=0, deadline=None)
        root_key = ai._get_state_key(state)

    # Only the 3 uncached children should be sent to evaluate_batch.
    assert calls == [3]
    assert val == pytest.approx(0.77)
    assert ai.last_search_stats["tt_leaf_hits"] == 1
    assert ai.last_search_stats["leaf_cache_hits"] == 1

    entry = ai.transposition_table.get(root_key)
    assert entry is not None
    _, children_values, _, _, _ = ai._unpack_tt_entry(entry)
    assert children_values[str(legal[0])][1] == pytest.approx(0.77)
    assert children_values[str(legal[1])][1] == pytest.approx(0.33)


def test_small_board_progressive_widening_caps_initial_expansion_and_widens() -> None:
    state = create_initial_state(BoardType.SQUARE8, 2)
    legal = GameEngine.get_valid_moves(state, 1)
    assert len(legal) >= 32

    ai, calls = _make_ai()
    ai.use_small_board_pw = True
    ai.small_board_pw_min_children = 8

    ai._descent_iteration(state, depth=0, deadline=None)
    # 1 batch-1 policy eval + 1 batch-8 child eval (instead of all 64+ legal moves!)
    assert calls == [1, 8]

    root_key = ai._get_state_key(state)
    entry = ai.transposition_table.get(root_key)
    assert entry is not None
    _, children_values, status, remaining_moves, _ = ai._unpack_tt_entry(entry)
    assert len(children_values) == 8
    assert len(remaining_moves) > 0
    assert status == NodeStatus.HEURISTIC
    assert ai._max_children_allowed(25, BoardType.SQUARE8) > 8


def test_transition_cache_reuses_pv_states_and_clears_after_select_move() -> None:
    state = create_initial_state(BoardType.SQUARE8, 2)
    legal = GameEngine.get_valid_moves(state, 1)[:4]

    def _run(use_cache: bool) -> tuple[float, int, DescentAI]:
        ai, _ = _make_ai(think_time=100)
        ai.use_transition_cache = use_cache
        ai.skip_unused_policy_eval = True
        apply_calls = 0

        def counted_apply(st, mv):
            nonlocal apply_calls
            apply_calls += 1
            return GameEngine.apply_move(st, mv)

        ai.rules_engine = SimpleNamespace(
            get_valid_moves=lambda st, p: GameEngine.get_valid_moves(st, p)[:4],
            apply_move=counted_apply,
        )
        v1 = ai._descent_iteration(state, depth=0, deadline=None)
        v2 = ai._descent_iteration(state, depth=0, deadline=None)
        v3 = ai._descent_iteration(state, depth=0, deadline=None)
        return (v1, v2, v3), apply_calls, ai

    vals_off, calls_off, _ = _run(False)
    vals_on, calls_on, ai_on = _run(True)

    assert vals_on == pytest.approx(vals_off)
    assert calls_on < calls_off
    assert ai_on.last_search_stats["transition_cache_hits"] >= 2

    # select_move must clear per-search caches on exit (0 cross-move memory retention).
    ai_sel, _ = _make_ai(think_time=30)
    ai_sel.use_transition_cache = True
    ai_sel.use_tt_leaf_reuse = True
    ai_sel.skip_unused_policy_eval = True
    ai_sel.rules_engine = SimpleNamespace(
        get_valid_moves=lambda st, p: legal if st is state else GameEngine.get_valid_moves(st, p)[:4],
        apply_move=GameEngine.apply_move,
    )
    move = ai_sel.select_move(state)
    assert move is not None
    assert len(ai_sel._transition_cache) == 0
    assert len(ai_sel._leaf_eval_cache) == 0
    assert ai_sel.last_search_stats["iterations"] >= 1


@pytest.mark.parametrize("board_type", [BoardType.SQUARE8, BoardType.HEX8])
def test_env_flags_enable_opt_in_modes_and_return_legal_moves(monkeypatch, board_type: BoardType) -> None:
    monkeypatch.setenv("RINGRIFT_DESCENT_TT_LEAF_REUSE", "1")
    monkeypatch.setenv("RINGRIFT_DESCENT_SKIP_UNUSED_POLICY", "1")
    monkeypatch.setenv("RINGRIFT_DESCENT_SMALL_BOARD_PW", "1")
    monkeypatch.setenv("RINGRIFT_DESCENT_SMALL_BOARD_PW_K", "10")
    monkeypatch.setenv("RINGRIFT_DESCENT_TRANSITION_CACHE", "1")

    ai, _ = _make_ai(board_type, think_time=60)
    assert ai.use_tt_leaf_reuse is True
    assert ai.skip_unused_policy_eval is True
    assert ai.use_small_board_pw is True
    assert ai.small_board_pw_min_children == 10
    assert ai.use_transition_cache is True

    state = create_initial_state(board_type, 2)
    legal = GameEngine.get_valid_moves(state, 1)
    move = ai.select_move(state)
    assert move is not None
    assert any(
        m.type == move.type and m.to == move.to and m.from_pos == move.from_pos
        for m in legal
    )
    assert ai.last_search_stats["iterations"] >= 1
    assert ai.last_search_stats["nodes_expanded"] >= 1
