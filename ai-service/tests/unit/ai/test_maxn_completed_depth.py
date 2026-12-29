"""Tests for MaxN iterative deepening: completed-depth flag and the MoveType import fix.

- RINGRIFT_MAXN_COMPLETED_DEPTH off (default): a depth iteration cut off by the time
  limit replaces the previous depth's move, but it starts with that move, so it can only
  prefer another one that it searched as deep.
- on: a depth's move is adopted only if every root move was searched at that depth, and
  root moves at depth d are tried in order of the depth d-1 scores (stable).
- MaxN / BRS with max_branching_factor set must not crash (import of MoveType).
"""

import pytest

from app.models import AIConfig, BoardType
from app.training.env import RingRiftEnv

import app.ai.maxn_ai as maxn_mod


class _FakeClock:
    now = 0.0


class _TimeShim:
    @staticmethod
    def time():
        return _FakeClock.now


def _start_state(num_players=3):
    env = RingRiftEnv(BoardType.SQUARE8, num_players=num_players)
    return env.reset(seed=7), env


def _make_ai(monkeypatch, flag, difficulty, think_time_s, scores_by_depth):
    """MaxNAI whose _maxn_search is replaced by a scripted one.

    Each call advances a fake clock by 1 s. The k-th call of a depth iteration with
    remaining depth d returns scores_by_depth[d][k] for our player.
    """
    if flag:
        monkeypatch.setenv("RINGRIFT_MAXN_COMPLETED_DEPTH", "1")
        # these tests script _maxn_search by depth: keep the 024 shape (max depth from
        # difficulty, every root move searched at depth 2)
        monkeypatch.setenv("RINGRIFT_MAXN_PLY_MAXD", "1")
        monkeypatch.setenv("RINGRIFT_MAXN_PLY_R2", "0")
    else:
        monkeypatch.delenv("RINGRIFT_MAXN_COMPLETED_DEPTH", raising=False)
    monkeypatch.setenv("RINGRIFT_GPU_MAXN_DISABLE", "1")
    state, _ = _start_state()
    cfg = AIConfig(
        difficulty=difficulty,
        randomness=0.0,
        think_time=int(think_time_s * 1000),
        rng_seed=1,
        use_neural_net=False,
        num_players=3,
        board_type=BoardType.SQUARE8,
    )
    ai = maxn_mod.MaxNAI(state.current_player, cfg)
    ai._gpu_enabled = False
    _FakeClock.now = 0.0
    monkeypatch.setattr(maxn_mod, "time", _TimeShim)
    counters: dict[int, int] = {}

    def scripted(self, st, depth):
        k = counters.get(depth, 0)
        counters[depth] = k + 1
        _FakeClock.now += 1.0
        table = scores_by_depth[depth]
        return {p: float(table[k]) for p in (1, 2, 3)}

    monkeypatch.setattr(maxn_mod.MaxNAI, "_maxn_search", scripted)
    ai._root_trace = []
    return ai, state


def _n_root(state):
    env_ai = maxn_mod.MaxNAI(state.current_player, AIConfig(difficulty=3))
    return len(env_ai.get_valid_moves(state))


class TestCompletedDepth:
    def _scripts(self, n, depth2_first):
        d1 = [0.0] * n
        d1[7] = 10.0  # depth 1 prefers root move 7
        d2 = list(depth2_first) + [0.0] * (n - len(depth2_first))
        return {0: d1, 1: d2}

    @pytest.mark.parametrize("depth2, chosen", [([1, 2, 3, 4], 3), ([4, 1, 2, 3], 0)])
    def test_flag_off_adopts_a_partial_depth_searched_best_first(self, monkeypatch, depth2, chosen):
        state, _ = _start_state()
        n = _n_root(state)
        assert n > 8
        # limit = n + 3 calls -> depth 2 gets 4 of n root moves, the best of depth 1 first.
        # A placement leaves the turn with its player, so it keeps the depth (keys 1 and 2).
        d1, d2 = self._scripts(n, depth2).values()
        ai, state = _make_ai(monkeypatch, False, 5, n + 3, {1: d1, 2: d2})
        moves = ai.get_valid_moves(state)
        move = ai.select_move(state)
        depth2_order = [idx for (d, idx, *_rest) in ai._root_trace if d == 2]
        assert move == moves[depth2_order[chosen]]
        st = ai.last_search_stats
        assert st["deepest_complete"] == 1
        assert st["last_started_depth"] == 2
        assert st["root_searched_at_last_depth"] == 4

    def test_flag_on_keeps_last_completed_depth_move(self, monkeypatch):
        state, _ = _start_state()
        n = _n_root(state)
        ai, state = _make_ai(monkeypatch, True, 5, n + 3, self._scripts(n, [1, 2, 3, 4]))
        moves = ai.get_valid_moves(state)
        move = ai.select_move(state)
        assert move == moves[7]  # depth-1 best, not the partial depth-2 best
        st = ai.last_search_stats
        assert st["deepest_complete"] == 1
        assert st["root_searched_at_last_depth"] == 4

    def test_flag_on_orders_by_previous_depth_stable(self, monkeypatch):
        state, _ = _start_state()
        n = _n_root(state)
        d1 = [0.0] * n
        d1[7] = 10.0
        d1[2] = 5.0
        d1[4] = 5.0  # tie with 2: original order must be kept
        ai, state = _make_ai(monkeypatch, True, 5, n + 5, {0: d1, 1: [0.0] * n})
        ai.select_move(state)
        d2_order = [idx for (d, idx, *_rest) in ai._root_trace if d == 2]
        assert d2_order[:6] == [7, 2, 4, 0, 1, 3]

    def test_flag_off_starts_a_depth_with_the_best_of_the_last_one(self, monkeypatch):
        state, _ = _start_state()
        n = _n_root(state)
        d1 = [0.0] * n
        d1[7] = 10.0
        ai, state = _make_ai(monkeypatch, False, 5, n + 5, {1: d1, 2: [0.0] * n})
        ai.select_move(state)
        d1_order = [idx for (d, idx, *_rest) in ai._root_trace if d == 1]
        d2_order = [idx for (d, idx, *_rest) in ai._root_trace if d == 2]
        assert d2_order[0] == d1_order[7]
        assert len(d2_order) == 6

    def test_flag_on_adopts_completed_depth(self, monkeypatch):
        state, _ = _start_state()
        n = _n_root(state)
        d1 = [0.0] * n
        d1[7] = 10.0
        d2 = [0.0] * n
        d2[4] = 9.0  # depth-2 order is [7, 0, 1, 2, 3, ...]: position 4 is root move 3
        # difficulty 5 -> max depth 2; plenty of time, so depth 2 completes
        ai, state = _make_ai(monkeypatch, True, 5, 10 * n, {0: d1, 1: d2})
        moves = ai.get_valid_moves(state)
        assert ai.select_move(state) == moves[3]
        assert ai.last_search_stats["deepest_complete"] == 2
        assert ai.last_search_stats["root_searched_at_last_depth"] == n

    def test_flag_on_depth_one_partial_still_used(self, monkeypatch):
        # nothing completed at all: a partial depth 1 beats "first legal move"
        state, _ = _start_state()
        n = _n_root(state)
        d1 = [0.0] * n
        d1[2] = 3.0
        ai, state = _make_ai(monkeypatch, True, 5, 5, {0: d1, 1: [0.0] * n})
        moves = ai.get_valid_moves(state)
        assert ai.select_move(state) == moves[2]
        assert ai.last_search_stats["deepest_complete"] == 0


class TestMoveTypeImportFix:
    @pytest.mark.parametrize("cls_name", ["MaxNAI", "BRSAI"])
    def test_max_branching_factor_returns_legal_move_3p(self, monkeypatch, cls_name):
        monkeypatch.setenv("RINGRIFT_GPU_MAXN_DISABLE", "1")
        state, _ = _start_state(3)
        cfg = AIConfig(
            difficulty=5,
            randomness=0.0,
            think_time=400,
            rng_seed=3,
            use_neural_net=False,
            num_players=3,
            board_type=BoardType.SQUARE8,
            max_branching_factor=20,
        )
        ai = getattr(maxn_mod, cls_name)(state.current_player, cfg)
        legal = ai.get_valid_moves(state)
        assert len(legal) > 20
        move = ai.select_move(state)
        assert move is not None and move in legal

    def test_order_helpers_import_movetype(self, monkeypatch):
        monkeypatch.setenv("RINGRIFT_GPU_MAXN_DISABLE", "1")
        state, _ = _start_state(3)
        cfg = AIConfig(difficulty=5, num_players=3, board_type=BoardType.SQUARE8)
        ai = maxn_mod.MaxNAI(state.current_player, cfg)
        legal = ai.get_valid_moves(state)
        assert len(ai._order_moves_for_branching(legal, 20)) == 20
        brs = maxn_mod.BRSAI(state.current_player, cfg)
        assert len(brs._order_moves_for_sampling(legal, None, 20)) == 20
