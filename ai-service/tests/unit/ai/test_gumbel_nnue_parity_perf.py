"""RED->GREEN correctness, parity, and performance tests for Gumbel MCTS & TensorGumbelTree.

Covers:
1. gumbel_mcts_ai.py: _shadow_validate_batch AttributeError on GameState.move_count
2. gumbel_mcts_ai.py: GumbelMCTSAI.__repr__ AttributeError when _gpu_available=True and _gpu_device=None
3. gumbel_mcts_ai.py: create_gumbel_mcts(..., neural_net=net) eagerly constructs throwaway NeuralNetAI
4. gumbel_mcts_ai.py: _simulate_actions_batched NaN/Inf silent corruption + 3p/4p fallback bias + 16x duplicate NN evals
5. gumbel_mcts_ai.py: validate_move_parity leaks _gpu_available on exception
6. tensor_gumbel_tree.py: search / search_with_stats IndexError before bounds check on out-of-range best_action_idx
7. tensor_gumbel_tree.py: SWAP_SIDES falsely rejected by RING_PLACEMENT phase check in search/search_with_stats/_find_phase_valid_move
8. tensor_gumbel_tree.py: _evaluate_position omits value_head for trained 3p/4p multi-head models;
   _policy_only_search u==1.0 inf/NaN guard; _parallel_sequential_halving extra=-1 unauthorized simulation
"""

from __future__ import annotations

from datetime import datetime
from unittest.mock import patch

import numpy as np
import pytest
import torch

from app.ai.gumbel_mcts_ai import GumbelAction, GumbelMCTSAI, create_gumbel_mcts
from app.ai.tensor_gumbel_tree import (
    GPUGumbelMCTS,
    GPUGumbelMCTSConfig,
    MultiTreeMCTS,
    MultiTreeMCTSConfig,
)
from app.models import AIConfig, AIType, BoardType, GamePhase, Move, MoveType, Position
from app.rules.default_engine import DefaultRulesEngine
from app.training.initial_state import create_initial_state


class _StubNN:
    def __init__(self, value: float = 0.25, per_player_trained: bool = False):
        self.value = value
        self.per_player_value_heads_trained = per_player_trained
        self.calls: list[tuple[int, int | None]] = []

    def evaluate_batch(self, states, value_head=None):
        self.calls.append((len(states), value_head))
        n = len(states)
        val = self.value if value_head is None else (0.1 * (value_head + 1))
        return [val] * n, [np.ones(64, dtype=np.float32) / 64.0 for _ in range(n)]

    def encode_move(self, move, board):
        return (hash((move.type.value, move.to.x if move.to else 0, move.to.y if move.to else 0)) % 64)


def _make_ai(player: int = 1, nn=None, board_type: BoardType = BoardType.SQUARE8) -> GumbelMCTSAI:
    cfg = AIConfig(
        ai_type=AIType.GUMBEL_MCTS,
        difficulty=7,
        gumbel_num_sampled_actions=8,
        gumbel_simulation_budget=64,
        allow_fresh_weights=True,
        use_gpu_tree=False,
    )
    return GumbelMCTSAI(player, cfg, board_type=board_type, neural_net=nn)


# ---------------------------------------------------------------------------
# Bug 1: _shadow_validate_batch crashes on GameState.move_count
# ---------------------------------------------------------------------------


def test_shadow_validate_batch_does_not_crash_on_divergence() -> None:
    """Logging a divergence in _shadow_validate_batch must not access nonexistent state.move_count."""
    nn = _StubNN(value=0.9)
    ai = _make_ai(player=1, nn=nn)
    state = create_initial_state(BoardType.SQUARE8, 2)

    # Batch value 0.1 vs seq value 0.9 triggers divergence logging (count <= 3)
    with patch("random.random", return_value=0.0):
        ai._shadow_validate_batch([(0, state, False)], [0.1])

    stats = ai.get_shadow_validation_stats()
    assert stats["total_checks"] == 1
    assert stats["divergences"] == 1


# ---------------------------------------------------------------------------
# Bug 2: GumbelMCTSAI.__repr__ crashes when _gpu_available=True, _gpu_device=None
# ---------------------------------------------------------------------------


def test_gumbel_mcts_repr_handles_none_gpu_device() -> None:
    """repr(ai) must not raise AttributeError when _gpu_available=True and _gpu_device=None."""
    ai = _make_ai(player=1, nn=_StubNN())
    ai._gpu_available = True
    ai._gpu_device = None

    text = repr(ai)
    assert "GumbelMCTSAI(" in text


# ---------------------------------------------------------------------------
# Bug 3: create_gumbel_mcts(..., neural_net=net) must NOT construct throwaway NeuralNetAI
# ---------------------------------------------------------------------------


def test_create_gumbel_mcts_forwards_preloaded_neural_net() -> None:
    """When neural_net is passed to create_gumbel_mcts, NeuralNetAI must NOT be instantiated."""
    stub = _StubNN()
    with patch("app.ai.gumbel_mcts_ai.NeuralNetAI", side_effect=AssertionError("eager NeuralNetAI init!")):
        ai = create_gumbel_mcts(
            board_type=BoardType.SQUARE8,
            num_players=2,
            neural_net=stub,
        )
    assert ai.neural_net is stub


# ---------------------------------------------------------------------------
# Bug 4: _simulate_actions_batched NaN guard + 3p fallback bias + dedup
# ---------------------------------------------------------------------------


def test_simulate_actions_batched_rejects_nan_and_avoids_3p_fallback_bias() -> None:
    """Failed or NaN batch evals must fall back to root-neutral 0.0 without applying _mp_value_ref."""
    class _FailingNN(_StubNN):
        def evaluate_batch(self, states, value_head=None):
            raise RuntimeError("synthetic nn failure")

    class _NaNNN(_StubNN):
        def evaluate_batch(self, states, value_head=None):
            return [float("nan")] * len(states), None

    state_3p = create_initial_state(BoardType.SQUARE8, 3)
    moves = DefaultRulesEngine().get_valid_moves(state_3p, 1)[:2]

    # Case A: failure in 3p with non-zero _mp_value_ref must stay 0.0 (not biased by reference)
    ai_fail = _make_ai(player=1, nn=_FailingNN())
    ai_fail._mp_value_ref = 0.8
    actions = [GumbelAction(move=m, policy_logit=0.0, gumbel_noise=0.0, perturbed_value=0.0) for m in moves]
    ai_fail._simulate_actions_batched(state_3p, actions, sims_per_action=4)
    for a in actions:
        assert a.visit_count == 4
        assert a.total_value == 0.0

    # Case B: NaN return must not poison total_value with NaN
    ai_nan = _make_ai(player=1, nn=_NaNNN())
    ai_nan._mp_value_ref = 0.5
    actions_nan = [GumbelAction(move=m, policy_logit=0.0, gumbel_noise=0.0, perturbed_value=0.0) for m in moves]
    ai_nan._simulate_actions_batched(state_3p, actions_nan, sims_per_action=4)
    for a in actions_nan:
        assert a.visit_count == 4
        assert np.isfinite(a.total_value)
        assert a.total_value == 0.0


def test_simulate_actions_batched_deduplicates_identical_1ply_states() -> None:
    """_simulate_actions_batched must evaluate each action's 1-ply state once, not sims_per_action times."""
    nn = _StubNN(value=0.3)
    ai = _make_ai(player=1, nn=nn)
    state = create_initial_state(BoardType.SQUARE8, 2)
    moves = DefaultRulesEngine().get_valid_moves(state, 1)[:4]
    actions = [GumbelAction(move=m, policy_logit=0.0, gumbel_noise=0.0, perturbed_value=0.0) for m in moves]

    ai._simulate_actions_batched(state, actions, sims_per_action=8)

    total_states_evaluated = sum(count for count, _ in nn.calls)
    assert total_states_evaluated == 4
    for a in actions:
        assert a.visit_count == 8
        assert a.total_value == pytest.approx(8 * 0.3, abs=1e-6)


# ---------------------------------------------------------------------------
# Bug 5: validate_move_parity must restore _gpu_available on exception
# ---------------------------------------------------------------------------


def test_validate_move_parity_restores_gpu_available_on_exception() -> None:
    """validate_move_parity must restore _gpu_available even when search raises."""
    ai = _make_ai(player=1, nn=_StubNN())
    ai._gpu_available = False
    state = create_initial_state(BoardType.SQUARE8, 2)
    moves = DefaultRulesEngine().get_valid_moves(state, 1)[:4]

    with (
        patch.object(ai, "_sequential_halving", side_effect=RuntimeError("boom")),
        pytest.raises(RuntimeError, match="boom"),
    ):
        ai.validate_move_parity(state, moves)

    assert ai._gpu_available is False


# ---------------------------------------------------------------------------
# Bug 6: GPUGumbelMCTS.search / search_with_stats bounds check BEFORE indexing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["search", "search_with_stats"])
def test_gpu_gumbel_mcts_out_of_range_action_idx_falls_back_cleanly(method: str) -> None:
    """Out-of-range best_action_idx must trigger defensive fallback instead of IndexError."""
    cfg = GPUGumbelMCTSConfig(
        num_sampled_actions=4,
        simulation_budget=16,
        eval_mode="heuristic",
        device="cpu",
        use_root_noise=False,
    )
    searcher = GPUGumbelMCTS(cfg)
    state = create_initial_state(BoardType.SQUARE8, 2)
    moves = DefaultRulesEngine().get_valid_moves(state, 1)[:4]

    with patch.object(searcher, "_sequential_halving_gpu", return_value=999):
        res = getattr(searcher, method)(state, None, moves)
    best_move = res[0]
    assert best_move == moves[0]


# ---------------------------------------------------------------------------
# Bug 7: GPUGumbelMCTS must accept SWAP_SIDES in RING_PLACEMENT phase
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["search", "search_with_stats"])
def test_gpu_gumbel_mcts_accepts_swap_sides_in_ring_placement(method: str) -> None:
    """Pie-rule SWAP_SIDES is valid in RING_PLACEMENT and must not be overwritten as mismatch."""
    cfg = GPUGumbelMCTSConfig(
        num_sampled_actions=2,
        simulation_budget=8,
        eval_mode="heuristic",
        device="cpu",
        use_root_noise=False,
    )
    searcher = GPUGumbelMCTS(cfg)
    state = create_initial_state(BoardType.SQUARE8, 2)
    state.current_phase = GamePhase.RING_PLACEMENT
    state.current_player = 2

    swap_move = Move(
        id="swap-1",
        type=MoveType.SWAP_SIDES,
        player=2,
        timestamp=datetime(2026, 12, 21, 21, 0, 0),
        thinkTime=0,
        moveNumber=2,
    )
    place_move = Move(
        id="place-1",
        type=MoveType.PLACE_RING,
        player=2,
        to=Position(x=3, y=3),
        placement_count=1,
        timestamp=datetime(2026, 12, 21, 21, 0, 0),
        thinkTime=0,
        moveNumber=2,
    )
    moves = [swap_move, place_move]

    # Force _sequential_halving_gpu to pick whichever index holds swap_move
    def _pick_swap(_root, top_k_moves, _top_k_idx, _nn):
        for idx, m in enumerate(top_k_moves):
            if m.type == MoveType.SWAP_SIDES:
                return idx
        return 0

    with patch.object(searcher, "_sequential_halving_gpu", side_effect=_pick_swap):
        res = getattr(searcher, method)(state, None, moves)

    assert res[0].type == MoveType.SWAP_SIDES
    assert searcher._find_phase_valid_move(state, [swap_move]) == swap_move


# ---------------------------------------------------------------------------
# Bug 8a/8b/8c: 3p value_head in _evaluate_position, u==1.0 guard, extra=-1 guard
# ---------------------------------------------------------------------------


def test_gpu_gumbel_evaluate_position_passes_value_head_for_trained_3p_net() -> None:
    """_evaluate_position must pass value_head=current_player-1 for trained 3p/4p value heads."""
    nn = _StubNN(per_player_trained=True)
    cfg = GPUGumbelMCTSConfig(eval_mode="nn", device="cpu", use_root_noise=False)
    searcher = GPUGumbelMCTS(cfg)
    state = create_initial_state(BoardType.SQUARE8, 3)
    state.current_player = 3
    moves = DefaultRulesEngine().get_valid_moves(state, 3)[:4]

    _, root_value = searcher._evaluate_position(state, nn, moves)
    assert nn.calls == [(1, 2)]  # player 3 -> 0-indexed value_head=2
    assert root_value == pytest.approx(0.3, abs=1e-6)


def test_multi_tree_policy_only_clamps_upper_uniform_against_inf() -> None:
    """_policy_only_search must clamp u below 1.0 so -log(-log(u)) never yields +inf and drowns priors."""
    class _PeakedNN(_StubNN):
        def evaluate_batch(self, states, value_head=None):
            pol = np.full(64, 1e-4, dtype=np.float32)
            pol[2] = 0.99
            return [0.0] * len(states), [pol for _ in states]

        def encode_move(self, move, board):
            return move._test_idx

    cfg = MultiTreeMCTSConfig(simulation_budget=1, gumbel_scale=1.0, device="cpu")
    mt = MultiTreeMCTS(cfg)
    state = create_initial_state(BoardType.SQUARE8, 2)
    moves = DefaultRulesEngine().get_valid_moves(state, 1)[:4]
    for i, m in enumerate(moves):
        object.__setattr__(m, "_test_idx", i)

    # When u == 1.0 uniformly, finite Gumbel noise is equal across all moves so
    # the peaked prior at moves[2] MUST still win (without upper clamp, all logits
    # become +inf and argmax collapses to moves[0]!).
    with patch("torch.rand", return_value=torch.ones(len(moves), dtype=torch.float32)):
        chosen, policies = mt._policy_only_search([state], _PeakedNN(), DefaultRulesEngine(), [moves])

    assert chosen[0] == moves[2]
    assert sum(policies[0].values()) == pytest.approx(1.0, abs=1e-5)


def test_parallel_sequential_halving_zero_budget_does_not_run_negative_extra_sim() -> None:
    """When budget < k so phase-0 visits == 0, extra = visits - 1 (-1) must NOT run _tree_phase."""
    cfg = MultiTreeMCTSConfig(
        num_sampled_actions=4,
        simulation_budget=0,
        eval_mode="heuristic",
        device="cpu",
        use_root_noise=False,
    )
    mt = MultiTreeMCTS(cfg)
    state = create_initial_state(BoardType.SQUARE8, 2)
    moves = DefaultRulesEngine().get_valid_moves(state, 1)[:4]

    from app.ai.tensor_gumbel_tree import TensorGumbelTree, _BatchLeafSearch

    mt.tree = TensorGumbelTree.create(batch_size=1, max_nodes=1, num_actions=4, device="cpu")
    top_k = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)

    with patch.object(_BatchLeafSearch, "_tree_phase", side_effect=AssertionError("unauthorized sim!")):
        best_indices = mt._parallel_sequential_halving([state], [moves], top_k, None)

    assert len(best_indices) == 1
    assert 0 <= best_indices[0] < 4
