"""Unit tests for HybridTreePolicyAI correctness regressions."""

from __future__ import annotations

import pytest
import torch

from app.ai.hybrid_tree_policy_ai import HybridTreePolicyAI, create_hybrid_ai
from app.models import AIConfig, BoardType, Move, MoveType, Position
from app.rules.mutable_state import MutableGameState
from app.training.env import RingRiftEnv


def _make_state(board_type: BoardType = BoardType.SQUARE8, num_players: int = 2, seed: int = 1):
    env = RingRiftEnv(board_type=board_type, num_players=num_players, default_seed=seed)
    return env.reset(seed=seed)


class TestHybridTreePolicyAICorrectnessRegressions:
    """Regression tests for negamax sign-flip, hex indexing, time-abort, and factory bugs."""

    def test_same_player_phase_transition_does_not_negate_score(self, monkeypatch):
        """After place_ring (same player moves next in movement phase), score must NOT be negated."""
        state = _make_state(BoardType.SQUARE8, 2)
        ai = HybridTreePolicyAI(
            player_number=1,
            config=AIConfig(difficulty=5, think_time=2000),
            top_k=2,
            search_depth=1,
        )
        ai._gpu_available = False
        ai._model_loaded = True  # skip disk lookup
        monkeypatch.setattr(ai, "_get_top_k_moves", lambda _state, moves: moves)

        moves = ai.rules_engine.get_valid_moves(state, 1)
        # Pick 2 placements at distinct cells (both keep current_player == 1 in movement phase)
        m_good = next(m for m in moves if m.to and (m.to.x, m.to.y) == (3, 3) and m.placement_count == 1)
        m_bad = next(m for m in moves if m.to and (m.to.x, m.to.y) == (0, 0) and m.placement_count == 1)

        monkeypatch.setattr(ai, "get_valid_moves", lambda gs: [m_bad, m_good])

        def fake_eval(mstate: MutableGameState) -> float:
            # Verify placement at (3,3) is scored +100 for current_player (still P1), (0,0) is -100
            return 100.0 if "3,3" in mstate.stacks else -100.0

        monkeypatch.setattr(ai, "_evaluate_position", fake_eval)
        chosen = ai.select_move(state)
        assert chosen == m_good, f"Expected m_good (+100) on same-player transition, got {chosen}"

    def test_get_top_k_moves_hex8_uses_center_offset_not_zero_clamp(self):
        """HEX8 negative coordinates must use pos_to_flat_index instead of clamping to index 0."""
        state = _make_state(BoardType.HEX8, 2)
        ai = HybridTreePolicyAI(player_number=1, config=AIConfig(difficulty=5), top_k=1)
        ai._detect_board_config(state)
        ai._device = torch.device("cpu")

        class _FakeHexPolicy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.zeros(1))

            def forward(self, features, return_policy=True):
                logits = torch.zeros((1, 81), dtype=torch.float32)
                # (-4, 0) on hex8 (board_size=9, radius=4) -> cx=0, cy=4 -> idx = 4*9 + 0 = 36
                logits[0, 36] = 50.0
                # (0, 0) -> cx=4, cy=4 -> idx = 40
                logits[0, 40] = 5.0
                # Index 0 (wrong clamped target) has low score
                logits[0, 0] = -10.0
                return torch.zeros((1, 1)), torch.zeros((1, 81)), logits

        ai.policy_model = _FakeHexPolicy()
        m_origin = Move(id="m0", type=MoveType.PLACE_RING, player=1, to=Position(x=0, y=0, z=0), placement_count=1)
        m_neg = Move(id="m1", type=MoveType.PLACE_RING, player=1, to=Position(x=-4, y=0, z=4), placement_count=1)

        top = ai._get_top_k_moves(state, [m_origin, m_neg])
        assert top == [m_neg], f"Expected (-4,0,4) at idx 36 to win over (0,0,0), got {top}"

    def test_negamax_immediate_time_abort_does_not_return_neg_inf(self, monkeypatch):
        """Aborting before evaluating any move must return static eval, not -inf (which parent negates to +inf)."""
        state = _make_state(BoardType.SQUARE8, 2)
        ai = HybridTreePolicyAI(player_number=1, config=AIConfig(difficulty=5), top_k=2, search_depth=2)
        ai._gpu_available = False
        ai.start_time = 0.0
        ai.time_limit = -1.0  # Already expired before first move
        monkeypatch.setattr(ai, "_evaluate_position", lambda s: 12.5)

        mstate = MutableGameState.from_immutable(state)
        score = ai._negamax(mstate, depth=1, alpha=float("-inf"), beta=float("inf"))
        assert score == pytest.approx(12.5)

    def test_negamax_handles_non_positive_depth_without_infinite_recursion(self, monkeypatch):
        """depth <= 0 must return static evaluation immediately instead of recursing to -2, -3, ..."""
        state = _make_state(BoardType.SQUARE8, 2)
        ai = HybridTreePolicyAI(player_number=1, config=AIConfig(difficulty=5), search_depth=0)
        ai._gpu_available = False
        ai.start_time = 1e18
        ai.time_limit = 10.0
        monkeypatch.setattr(ai, "_evaluate_position", lambda s: 7.0)

        mstate = MutableGameState.from_immutable(state)
        assert ai._negamax(mstate, depth=-1, alpha=float("-inf"), beta=float("inf")) == pytest.approx(7.0)

    def test_create_hybrid_ai_sets_board_size_for_non_square8(self, monkeypatch):
        """create_hybrid_ai must populate _board_size for square19/hex8/hexagonal."""
        monkeypatch.setattr(HybridTreePolicyAI, "load_policy_model", lambda self, path=None: None)
        ai_sq19 = create_hybrid_ai(1, board_type="square19", num_players=2, model_path="/nonexistent/model.pt")
        assert ai_sq19._board_type == BoardType.SQUARE19
        assert ai_sq19._board_size == 19

        ai_hex8 = create_hybrid_ai(1, board_type="hex8", num_players=2, model_path="/nonexistent/model.pt")
        assert ai_hex8._board_type == BoardType.HEX8
        assert ai_hex8._board_size == 9

    def test_no_move_without_the_policy_network(self):
        """It used to search the first moves of the list, in list order."""
        state = _make_state(BoardType.SQUARE8, 2)
        ai = HybridTreePolicyAI(player_number=1, config=AIConfig(difficulty=5, think_time=50), top_k=2, search_depth=1)

        with pytest.raises(FileNotFoundError):
            ai.load_policy_model("/nonexistent/definitely_missing_model.pt")
        ai._model_loaded = True
        with pytest.raises(RuntimeError, match="no policy network"):
            ai.select_move(state)
        with pytest.raises(FileNotFoundError):
            create_hybrid_ai(1, board_type="hex8", num_players=2, model_path="/nonexistent/model.pt")
