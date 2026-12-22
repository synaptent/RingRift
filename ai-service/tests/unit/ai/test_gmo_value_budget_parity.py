"""RED->GREEN parity, perspective, NaN/hex & deadline tests for Wave 26 Python AI modules.

Covers:
- app.ai.multiplayer_value
- app.ai.turn_budget
- app.ai.gmo_shared
- app.ai.gmo_gumbel_hybrid
- app.ai.gmo_mcts_hybrid
"""

from __future__ import annotations

import math
import warnings
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from app.ai.gmo_shared import (
    NoveltyTracker,
    create_position_index,
    estimate_uncertainty,
    project_to_legal_move,
)
from app.ai.multiplayer_value import root_value_from_mover_value
from app.ai.turn_budget import TurnBudget, active_deadline, selection_deadline
from app.models import AIConfig, BoardType, GamePhase, GameStatus, Move, MoveType, Position
from app.training.initial_state import create_initial_state


class _ConstantValueNet(nn.Module):
    def __init__(self, fail: bool = False) -> None:
        super().__init__()
        self.fail = fail

    def forward(
        self, state_embed: torch.Tensor, move_embed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.fail:
            raise RuntimeError("boom")
        batch = state_embed.shape[0]
        return torch.full((batch,), 0.25), torch.zeros((batch,))


def test_multiplayer_value_does_not_turn_nan_into_fake_win():
    """NaN network outputs in 3p/4p must return 0.0, NEVER +1.0/-1.0 or NaN."""
    for num_players in (2, 3, 4):
        for mover_is_root in (True, False):
            val = root_value_from_mover_value(float("nan"), mover_is_root, num_players, reference=0.5)
            assert math.isfinite(val)
            assert val == 0.0

    # Non-finite reference in 3p/4p falls back to reference=0.0 instead of +1.0
    val_bad_ref = root_value_from_mover_value(0.4, True, 3, reference=float("nan"))
    assert val_bad_ref == pytest.approx(0.2)


def test_turn_budget_rejects_bool_accepts_str_phase_and_respects_outer_deadline():
    """TurnBudget must reject bool ms, accept string phases, and never extend an outer selection_deadline."""
    state = SimpleNamespace(id="g1", current_player=1, current_phase="ring_placement")

    with pytest.raises(ValueError):
        TurnBudget(state, True)  # type: ignore[arg-type]

    # String current_phase works without AttributeError
    now = [100.0]
    clock = TurnBudget(state, 2000, now=lambda: now[0])
    cfg = SimpleNamespace(think_time=5000)
    with clock.decision(state, cfg):
        assert cfg.think_time == 900

    # TurnBudget.decision must NOT extend a tighter surrounding selection_deadline
    real_clock = TurnBudget(state, 5000)
    with selection_deadline(20):
        outer = active_deadline()
        assert outer is not None
        with real_clock.decision(state, cfg):
            inner = active_deadline()
            assert inner is not None
            assert inner <= outer + 1e-9


def test_gmo_shared_uncertainty_single_sample_exception_restore_and_hex_position_index():
    """estimate_uncertainty(n_samples=1) must not return NaN and must restore eval mode on error;
    create_position_index must handle negative hex8 coordinates cleanly; project_to_legal_move guards empty."""
    net = _ConstantValueNet()
    net.eval()
    s = torch.zeros((2, 8))
    m = torch.zeros((2, 8))

    mean_val, unc = estimate_uncertainty(net, s, m, n_samples=1, mode="variance")
    assert torch.isfinite(mean_val).all()
    assert torch.isfinite(unc).all()
    assert torch.allclose(unc, torch.zeros_like(unc))
    assert net.training is False

    # Exception during forward must still restore training=False
    bad_net = _ConstantValueNet(fail=True)
    bad_net.eval()
    with pytest.raises(RuntimeError, match="boom"):
        estimate_uncertainty(bad_net, s, m, n_samples=2)
    assert bad_net.training is False

    # Negative hex8 axial coordinates must map into [0, board_size**2) instead of negative index
    hex_pos = Position(x=-4, y=-4, z=8)
    idx = create_position_index(hex_pos, board_size=9)
    assert 0 <= idx < 9 * 9

    # Empty legal_move_embeds raises clean ValueError
    with pytest.raises(ValueError, match="empty"):
        project_to_legal_move(torch.zeros(8), torch.empty((0, 8)))

    # NoveltyTracker returns plain Python float and guards non-positive embed_dim
    tracker = NoveltyTracker(memory_size=4, embed_dim=4)
    tracker.add(np.zeros(4, dtype=np.float32))
    nov = tracker.compute_novelty(np.ones(4, dtype=np.float32))
    assert type(nov) is float
    assert nov == pytest.approx(1.0)


def test_gmo_gumbel_hybrid_sanitizes_nan_logits_and_guards_k_zero():
    """GumbelMCTSGMOAI must sanitize NaN logits and handle num_sampled_actions=0 / empty valid_moves."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from app.ai.gmo_gumbel_hybrid import GMOGumbelConfig, GumbelMCTSGMOAI

    ai = GumbelMCTSGMOAI(
        player_number=1,
        config=AIConfig(difficulty=8, rng_seed=42),
        gumbel_config=GMOGumbelConfig(num_sampled_actions=0, simulation_budget=4),
    )
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    moves = [
        Move(id=f"m{i}", type=MoveType.PLACE_RING, player=1, to=Position(x=i, y=0), timestamp=now, thinkTime=0, moveNumber=1)
        for i in range(3)
    ]

    # Empty valid_moves returns []
    assert ai._gumbel_top_k_sample([], np.array([])) == []

    # k=0 previously did argsort[-0:] == argsort[0:] returning ALL moves! Must clamp k>=1 (1 move).
    sampled = ai._gumbel_top_k_sample(moves, np.array([float("nan"), 0.5, -0.5], dtype=np.float32))
    assert len(sampled) == 1
    assert math.isfinite(sampled[0].policy_logit)
    assert math.isfinite(sampled[0].perturbed_value)


def test_gmo_mcts_hybrid_unique_move_keys_multiphase_backprop_and_terminal_eval():
    """GMOMCTSHybrid must distinguish placement_count in _move_key, preserve value sign across same-player phases,
    and evaluate terminal states accurately without NaN on zero simulations."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from app.ai.gmo_mcts_hybrid import GMOMCTSConfig, GMOMCTSHybrid, MCTSNode

    ai = GMOMCTSHybrid(
        player_number=1,
        config=AIConfig(difficulty=7, rng_seed=7),
        hybrid_config=GMOMCTSConfig(num_simulations=0, use_gmo_prior=False, temperature=1.0),
    )
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    m1 = Move(id="a", type=MoveType.PLACE_RING, player=1, to=Position(x=3, y=3), placementCount=1, timestamp=now, thinkTime=0, moveNumber=1)
    m2 = Move(id="b", type=MoveType.PLACE_RING, player=1, to=Position(x=3, y=3), placementCount=2, timestamp=now, thinkTime=0, moveNumber=1)
    assert ai._move_key(m1) != ai._move_key(m2)

    # Same-player multi-phase backprop: Root (P1, ring_placement) -> Child (P1, movement) -> Leaf (P1 won!)
    root_state = create_initial_state(BoardType.SQUARE8)
    mid_state = root_state.model_copy(update={"current_phase": GamePhase.MOVEMENT, "current_player": 1})
    win_state = root_state.model_copy(
        update={"current_phase": GamePhase.GAME_OVER, "game_status": GameStatus.COMPLETED, "winner": 1}
    )
    root = MCTSNode(state=root_state)
    child = MCTSNode(state=mid_state, parent=root, move=m1)
    leaf = MCTSNode(state=win_state, parent=child, move=m2)

    # Leaf is a win for P1 (+1.0 from P1's view). Both child (chosen by P1) and leaf (chosen by P1)
    # must record POSITIVE Q-value for P1 instead of flipping sign at every phase hop!
    ai._backpropagate(leaf, 1.0, perspective_player=1)
    assert leaf.q_value == pytest.approx(1.0)
    assert child.q_value == pytest.approx(1.0)

    # Terminal evaluate_position must return +1.0 for winner and -1.0 for loser
    assert ai.evaluate_position(win_state) == 1.0
    loss_state = win_state.model_copy(update={"winner": 2})
    assert ai.evaluate_position(loss_state) == -1.0

    # Zero simulations with temperature=1.0 must not crash with NaN probabilities
    chosen = ai.select_move(root_state)
    assert chosen is not None
