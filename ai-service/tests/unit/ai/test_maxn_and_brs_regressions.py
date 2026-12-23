"""Regression tests for MaxNAI and BRSAI search safety and neural evaluation."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from app.ai import maxn_ai as maxn_mod
from app.ai.maxn_ai import BRSAI, MaxNAI
from app.models import AIConfig


class _CyclicSamePlayerState:
    """Fake mutable state where every move keeps current_player unchanged (tests recursion cap)."""

    def __init__(self, current_player: int = 1) -> None:
        self.current_player = current_player
        self.zobrist_hash = 0
        self.depth_stack: list[int] = []
        self._step = 0

    def is_game_over(self) -> bool:
        return False

    def get_winner(self) -> int | None:
        return None

    def to_immutable(self):
        return SimpleNamespace(zobrist_hash=self.zobrist_hash, current_player=self.current_player)

    def make_move(self, move):
        prev = self.zobrist_hash
        self._step += 1
        # Unique hash per step so TT cannot short-circuit the same-player chain
        self.zobrist_hash = prev * 131 + move + 1 + self._step * 1000
        self.depth_stack.append(move)
        return prev

    def unmake_move(self, undo):
        self.zobrist_hash = undo
        self.depth_stack.pop()


class _FakeRulesEngine:
    def __init__(self, moves: list[int]) -> None:
        self._moves = moves

    def get_valid_moves(self, _immutable, _player: int):
        return list(self._moves)


class TestMaxNAIRegressions:
    def test_turn_based_same_player_chain_is_bounded_and_does_not_recurse_forever(self, monkeypatch):
        """Multi-move same-player chains with turn_based_depth=True must not hit RecursionError."""
        monkeypatch.setenv("RINGRIFT_GPU_MAXN_DISABLE", "1")
        monkeypatch.setattr(maxn_mod, "tt_key", lambda _s, h: h)
        cfg = AIConfig(difficulty=4, think_time=5000, use_neural_net=False)
        ai = MaxNAI(player_number=1, config=cfg)
        ai._gpu_enabled = False
        ai._gpu_available = False
        ai._num_players = 3
        ai.start_time = 1e18  # Never time out; must terminate via extension cap
        ai.time_limit = 1e18
        ai.rules_engine = _FakeRulesEngine([1, 2])
        ai._evaluate_all_players = lambda _s: {1: 1.0, 2: 0.0, 3: 0.0}  # type: ignore[method-assign]

        state = _CyclicSamePlayerState(current_player=1)
        scores = ai._maxn_search(state, depth=1)
        assert scores[1] == pytest.approx(1.0)
        assert state.depth_stack == []

    def test_negative_depth_terminates_immediately(self, monkeypatch):
        """Calling _maxn_search or _maxn_search_ply with depth < 0 must evaluate and return."""
        monkeypatch.setenv("RINGRIFT_GPU_MAXN_DISABLE", "1")
        monkeypatch.setattr(maxn_mod, "tt_key", lambda _s, h: h)
        ai = MaxNAI(player_number=1, config=AIConfig(difficulty=4, use_neural_net=False))
        ai._gpu_enabled = False
        ai._gpu_available = False
        ai._num_players = 2
        ai.start_time = 1e18
        ai.time_limit = 1e18
        ai._evaluate_all_players = lambda _s: {1: 5.0, 2: -5.0}  # type: ignore[method-assign]

        state = _CyclicSamePlayerState(current_player=1)
        assert ai._maxn_search(state, depth=-1) == {1: 5.0, 2: -5.0}
        assert ai._maxn_search_ply(state, depth=-2) == {1: 5.0, 2: -5.0}

    def test_unmake_move_runs_in_finally_when_search_raises(self, monkeypatch):
        """If recursive search raises, mutable state must still be unmade cleanly."""
        monkeypatch.setenv("RINGRIFT_GPU_MAXN_DISABLE", "1")
        monkeypatch.setattr(maxn_mod, "tt_key", lambda _s, h: h)
        ai = MaxNAI(player_number=1, config=AIConfig(difficulty=4, use_neural_net=False))
        ai._gpu_enabled = False
        ai._gpu_available = False
        ai._num_players = 2
        ai.start_time = 1e18
        ai.time_limit = 1e18
        ai.rules_engine = _FakeRulesEngine([1])  # Forced single move path

        orig_search = ai._maxn_search
        calls = {"n": 0}

        def failing_recursive(st, depth):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("boom inside forced extension")
            return orig_search(st, depth)

        ai._maxn_search = failing_recursive  # type: ignore[method-assign]
        state = _CyclicSamePlayerState(current_player=1)
        with pytest.raises(RuntimeError, match="boom inside forced extension"):
            ai._maxn_search(state, depth=1)

        assert state.depth_stack == []
        assert state.zobrist_hash == 0

    def test_max_branching_factor_zero_does_not_discard_all_moves(self, monkeypatch):
        """max_branching_factor <= 0 must not slice valid_moves[:0] into empty list."""
        monkeypatch.setenv("RINGRIFT_GPU_MAXN_DISABLE", "1")
        monkeypatch.setattr(maxn_mod, "tt_key", lambda _s, h: h)
        ai = MaxNAI(player_number=1, config=AIConfig(difficulty=4, use_neural_net=False))
        ai._gpu_enabled = False
        ai._gpu_available = False
        ai._num_players = 2
        ai.max_branching_factor = 0
        ai.start_time = 1e18
        ai.time_limit = 1e18
        ai.rules_engine = _FakeRulesEngine([1, 2])
        # Leaf returns 42.0 for player 1 when a move was actually explored, vs -99.0 at root
        ai._evaluate_all_players = lambda s: {1: 42.0 if s.depth_stack else -99.0, 2: 0.0}  # type: ignore[method-assign]

        state = _CyclicSamePlayerState(current_player=1)
        ai.turn_based_depth = False
        scores = ai._maxn_search(state, depth=1)
        assert scores[1] == pytest.approx(42.0)

    def test_evaluate_all_players_nn_handles_0d_tensor_and_nan_fallback(self, monkeypatch):
        """0-d torch scalar must not crash len(val); NaN NN output must fall back (return None)."""
        monkeypatch.setenv("RINGRIFT_GPU_MAXN_DISABLE", "1")
        ai = MaxNAI(player_number=1, config=AIConfig(difficulty=4, use_neural_net=True))
        ai._nn_initialized = True
        ai._num_players = 2
        ai._neural_net = MagicMock()

        state = _CyclicSamePlayerState(current_player=1)

        # 0-d torch.Tensor scalar must work cleanly
        ai._neural_net.evaluate_batch.return_value = ([torch.tensor(0.5)], None)
        scores = ai._evaluate_all_players_nn(state)
        assert scores == {1: pytest.approx(50.0), 2: pytest.approx(-50.0)}

        # NaN NN output must return None so caller falls back to heuristic
        ai._neural_net.evaluate_batch.return_value = ([torch.tensor([float("nan"), 0.2])], None)
        assert ai._evaluate_all_players_nn(state) is None

        # num_players == 1 must not raise ZeroDivisionError
        ai._num_players = 1
        ai._neural_net.evaluate_batch.return_value = ([0.25], None)
        scores_1p = ai._evaluate_all_players_nn(state)
        assert scores_1p == {1: pytest.approx(25.0)}


class TestBRSAIRegressions:
    def test_simulate_brs_rounds_caps_same_player_chain_and_negative_rounds(self, monkeypatch):
        """BRS must terminate on negative rounds and cap unbounded same-player chains."""
        ai = BRSAI(player_number=1, config=AIConfig(difficulty=4, use_neural_net=False))
        ai._num_players = 3
        ai.start_time = 1e18
        ai.time_limit = 1e18
        ai.rules_engine = _FakeRulesEngine([1, 2])
        ai._evaluate_for_me = lambda _s: 7.5  # type: ignore[method-assign]

        state = _CyclicSamePlayerState(current_player=1)
        assert ai._simulate_brs_rounds(state, remaining_rounds=-1) == pytest.approx(7.5)
        assert ai._simulate_brs_rounds(state, remaining_rounds=1) == pytest.approx(7.5)
        assert state.depth_stack == []

    def test_brs_evaluate_for_me_nn_handles_0d_tensor_short_vector_and_nan(self):
        """BRS NN eval must handle 0-d tensor, short vector (< player_number), and NaN cleanly."""
        ai = BRSAI(player_number=3, config=AIConfig(difficulty=4, use_neural_net=True))
        ai._nn_initialized = True
        ai._num_players = 4
        ai._neural_net = MagicMock()
        state = _CyclicSamePlayerState(current_player=3)

        # 0-d torch scalar
        ai._neural_net.evaluate_batch.return_value = ([torch.tensor(0.4)], None)
        assert ai._evaluate_for_me_nn(state) == pytest.approx(40.0)

        # Short vector (2-player head on 4-player game) must return None, not raise TypeError
        ai._neural_net.evaluate_batch.return_value = ([[0.2, -0.2]], None)
        assert ai._evaluate_for_me_nn(state) is None

        # NaN vector must return None for heuristic fallback
        ai._neural_net.evaluate_batch.return_value = ([[0.1, 0.2, float("nan"), 0.4]], None)
        assert ai._evaluate_for_me_nn(state) is None

    def test_brs_unmake_move_runs_in_finally_on_exception(self):
        """BRS must unmake_move even if recursive _simulate_brs_rounds raises."""
        ai = BRSAI(player_number=1, config=AIConfig(difficulty=4, use_neural_net=False))
        ai._num_players = 2
        ai.start_time = 1e18
        ai.time_limit = 1e18
        ai.rules_engine = _FakeRulesEngine([1])  # Forced single move path

        orig_sim = ai._simulate_brs_rounds
        calls = {"n": 0}

        def boom(st, remaining_rounds):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("brs boom")
            return orig_sim(st, remaining_rounds)

        ai._simulate_brs_rounds = boom  # type: ignore[method-assign]
        state = _CyclicSamePlayerState(current_player=1)
        with pytest.raises(RuntimeError, match="brs boom"):
            ai._simulate_brs_rounds(state, remaining_rounds=1)

        assert state.depth_stack == []
        assert state.zobrist_hash == 0

    def test_brs_max_branching_factor_zero_does_not_discard_all_moves(self):
        """max_branching_factor <= 0 in BRS must not slice moves[:0] to empty."""
        ai = BRSAI(player_number=1, config=AIConfig(difficulty=4, use_neural_net=False))
        ai._num_players = 2
        ai.max_branching_factor = 0
        ai.start_time = 1e18
        ai.time_limit = 1e18
        ai.rules_engine = _FakeRulesEngine([1, 2])
        evaluated_moves: list[int] = []

        def eval_fn(st):
            if st.depth_stack:
                evaluated_moves.append(st.depth_stack[-1])
                return float(st.depth_stack[-1]) * 10.0
            return -100.0

        ai._evaluate_for_me = eval_fn  # type: ignore[method-assign]

        class _SwitchPlayerState(_CyclicSamePlayerState):
            def make_move(self, move):
                undo = (super().make_move(move), self.current_player)
                self.current_player = 2 if self.current_player == 1 else 1
                return undo

            def unmake_move(self, undo):
                prev_hash, prev_player = undo
                self.current_player = prev_player
                super().unmake_move(prev_hash)

        state = _SwitchPlayerState(current_player=1)
        score = ai._simulate_brs_rounds(state, remaining_rounds=1)
        assert score == pytest.approx(20.0)
        assert set(evaluated_moves) == {1, 2}
