"""MCTS (legacy search) defects that weakened difficulty 7.

- Children without a policy prior (all nodes without a network) had no
  exploration term: selection was greedy on the mean value.
- Without a network, leaves were never given legal moves, so the tree never
  grew below the root's children.
- Heuristic rollout values (hundreds, +-100000 at game end) were not squashed
  into the [-1, 1] range of the exploration term.
- Batched selection had no virtual loss and queued the same leaf repeatedly.
- With a network on square8/hex8, the root never got network priors.
"""
import math
import random

import numpy as np
import pytest

from app.ai.mcts_ai import MCTSAI
from app.ai.mcts_tree import MCTSNode
from app.ai.neural_net import INVALID_MOVE_INDEX
from app.models import AIConfig, BoardType
from app.training.env import RingRiftEnv


def _state(plies: int = 0, seed: int = 1):
    env = RingRiftEnv(board_type=BoardType.SQUARE8, num_players=2, default_seed=seed)
    state = env.reset(seed=seed)
    rng = random.Random(seed)
    ai = MCTSAI(1, AIConfig(difficulty=7, think_time=10, randomness=0.0, rngSeed=1, use_neural_net=False))
    for _ in range(plies):
        moves = ai.rules_engine.get_valid_moves(state, state.current_player)
        state = ai.rules_engine.apply_move(state, rng.choice(moves))
    return state


def _l7_ai(player: int, think_time: int = 10) -> MCTSAI:
    ai = MCTSAI(
        player,
        AIConfig(difficulty=7, think_time=think_time, randomness=0.0, rngSeed=1, use_neural_net=False),
    )
    ai.nnue_policy_model = None
    ai._pending_nnue_policy_init = False
    return ai


def test_child_without_prior_still_gets_exploration():
    state = _state()
    root = MCTSNode(state)
    a = MCTSNode(state, parent=root)
    b = MCTSNode(state, parent=root)
    root.children = [a, b]
    a.visits, a.wins = 100, 20.0  # mean 0.2, well explored
    b.visits, b.wins = 1, 0.1  # mean 0.1, barely explored
    root.visits = 101
    assert root.uct_select_child(c_puct=1.0, rave_k=0.0) is b


def test_heuristic_rollout_value_is_squashed(monkeypatch):
    state = _state()
    ai = _l7_ai(state.current_player)
    monkeypatch.setattr(ai, "evaluate_position", lambda s: 250.0)
    assert ai._heuristic_rollout_legacy(state) == pytest.approx(math.tanh(0.25))
    monkeypatch.setattr(ai, "evaluate_position", lambda s: -100000.0)
    assert -1.0 <= ai._heuristic_rollout_legacy(state) < -0.99


def test_no_network_leaf_gets_moves_so_the_tree_can_grow(monkeypatch):
    state = _state()
    ai = _l7_ai(state.current_player)
    monkeypatch.setattr(ai, "_heuristic_rollout_legacy", lambda s: 0.0)
    move = ai.rules_engine.get_valid_moves(state, state.current_player)[0]
    root = MCTSNode(state)
    root.untried_moves = [move]
    child_state = ai.rules_engine.apply_move(state, move)
    child = root.add_child(move, child_state)

    ai._evaluate_leaves_legacy([(child, child_state, [move])], root)

    legal = ai.rules_engine.get_valid_moves(child_state, child_state.current_player)
    assert len(legal) > 0
    assert len(child.untried_moves) == len(legal)


def test_batch_never_queues_the_same_leaf_twice(monkeypatch):
    state = _state()
    ai = _l7_ai(state.current_player, think_time=150)
    root_moves = ai.rules_engine.get_valid_moves(state, state.current_player)[:3]
    # Children have no legal moves, so they stay leaves for the whole search.
    monkeypatch.setattr(ai.rules_engine, "get_valid_moves", lambda s, p: [])
    monkeypatch.setattr(ai, "_heuristic_rollout_legacy", lambda s: 0.0)
    batches: list[list[int]] = []
    original = ai._evaluate_leaves_legacy

    def record(leaves, root):
        batches.append([id(node) for node, _, _ in leaves])
        return original(leaves, root)

    monkeypatch.setattr(ai, "_evaluate_leaves_legacy", record)
    ai._search_legacy(state, root_moves)

    assert len(batches) > 1
    for ids in batches:
        assert len(ids) == len(set(ids))
    root = ai._training_root
    evaluated = sum(len(ids) for ids in batches)
    # Virtual losses are fully undone: only real evaluations remain.
    assert root.visits == evaluated
    assert sum(c.visits for c in root.children) == evaluated
    assert all(c.wins == 0.0 for c in root.children)


@pytest.mark.parametrize("same_side", [True, False])
def test_virtual_loss_lowers_the_path_for_the_choosing_side(same_side):
    state = _state()
    ai = _l7_ai(state.current_player)
    root = MCTSNode(state)
    root.to_move_is_root = True
    children = []
    for _ in range(2):
        c = MCTSNode(state, parent=root)
        c.to_move_is_root = same_side
        c.visits, c.wins = 1, 0.0
        c.prior = 0.5
        children.append(c)
    root.children = children
    root.visits = 2
    first = root.uct_select_child(c_puct=1.0, rave_k=0.0)
    vl: list = []
    ai._add_virtual_loss_legacy(first, vl)
    second = root.uct_select_child(c_puct=1.0, rave_k=0.0)
    assert second is not first


class _StubNN:
    device = "cpu"

    def __init__(self, index, probs):
        self._index = index
        self._probs = probs

    def evaluate_batch(self, states, value_head=None):
        return [0.0 for _ in states], np.array([self._probs for _ in states], dtype=np.float32)

    def encode_move(self, move, board):
        return self._index.get(str(move), INVALID_MOVE_INDEX)


def test_network_root_priors_are_seeded_on_square8():
    state = _state()
    ai = _l7_ai(state.current_player)
    moves = ai.rules_engine.get_valid_moves(state, state.current_player)
    index = {str(m): i for i, m in enumerate(moves)}
    probs = np.full(len(moves), 0.5 / (len(moves) - 1), dtype=np.float32)
    favourite = len(moves) - 1
    probs[favourite] = 0.5
    ai.neural_net = _StubNN(index, probs)
    root = MCTSNode(state)
    root.untried_moves = list(moves)

    ai._maybe_seed_root_priors(root, state)

    assert len(root.policy_map) == len(moves)
    assert str(root.untried_moves[0]) == str(moves[favourite])


class TestMCTSAICorrectnessRegressions:
    """Regression tests for MCTSAI config, NNUE policy, global features, and tree-state bugs."""

    def test_root_noise_fraction_zero_is_preserved(self):
        """Explicit root_noise_fraction=0.0 must not be overwritten to 0.25."""
        cfg = AIConfig(
            difficulty=7,
            think_time=10,
            randomness=0.0,
            rngSeed=1,
            use_neural_net=False,
            root_noise_fraction=0.0,
        )
        ai = MCTSAI(1, cfg)
        assert ai.root_noise_fraction == 0.0

    def test_compute_nnue_policy_zero_temperature_is_greedy_without_div0(self):
        """policy_temperature <= 0 must not raise ZeroDivisionError."""
        import torch

        state = _state()
        ai = _l7_ai(state.current_player)
        ai.policy_temperature = 0.0
        ai.prior_uniform_mix = 0.0
        all_moves = ai.rules_engine.get_valid_moves(state, state.current_player)
        seen_to = set()
        moves = []
        for m in all_moves:
            key = (m.to.x, m.to.y) if m.to else None
            if key not in seen_to:
                seen_to.add(key)
                moves.append(m)
            if len(moves) == 3:
                break

        class _FakePolicyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.dummy = torch.nn.Parameter(torch.zeros(1))

            def forward(self, features, return_policy=True):
                logits = torch.arange(64, dtype=torch.float32).unsqueeze(0)
                return torch.zeros((1, 1)), logits, logits

        ai.nnue_policy_model = _FakePolicyModel()
        priors = ai._compute_nnue_policy(moves, state)
        assert len(priors) == len(moves)
        assert sum(priors.values()) == pytest.approx(1.0, abs=1e-5)
        assert max(priors.values()) == pytest.approx(1.0, abs=1e-5)

    def test_extract_global_features_reads_player_rings_and_normalizes_current_player(self):
        """_extract_global_features must read state.players[*].rings_in_hand and normalize player to [0,1]."""
        state = _state(plies=1)  # player 2 to move in 2p game
        ai = _l7_ai(1)
        feats = ai._extract_global_features(state)
        assert feats[0] == pytest.approx(state.players[0].rings_in_hand / 10.0)
        assert feats[1] == pytest.approx(state.players[1].rings_in_hand / 10.0)
        assert 0.0 <= feats[16] <= 1.0
        expected_cp = (state.current_player - 1) / (len(state.players) - 1)
        assert feats[16] == pytest.approx(expected_cp)

    def test_select_best_move_incremental_returns_current_legal_move_object(self):
        """_select_best_move_incremental must return the current legal move, not a stale reused move."""
        from app.ai.mcts_tree import MCTSNodeLite

        state = _state()
        ai = _l7_ai(state.current_player)
        legal_moves = ai.rules_engine.get_valid_moves(state, state.current_player)[:2]
        stale_move = legal_moves[0].model_copy(update={"id": "stale-from-previous-turn"})

        root = MCTSNodeLite()
        child = MCTSNodeLite(move=stale_move, parent=root)
        child.visits = 10
        root.children = [child]

        selected, policy = ai._select_best_move_incremental(root, legal_moves, state)
        assert selected is legal_moves[0]
        assert str(legal_moves[0]) in policy

    def test_single_move_bypass_clears_stale_training_root_and_increments_move_count(self, monkeypatch):
        """Forced single-move bypass must not expose prior turn's _training_root or skip move_count."""
        state = _state()
        ai = _l7_ai(state.current_player)
        moves = ai.rules_engine.get_valid_moves(state, state.current_player)
        stale_root = MCTSNode(state)
        stale_child = MCTSNode(state, move=moves[-1], parent=stale_root)
        stale_child.visits = 5
        stale_root.children = [stale_child]
        ai._training_root = stale_root
        before_count = ai.move_count

        monkeypatch.setattr(ai, "get_valid_moves", lambda gs: [moves[0]])
        chosen, policy = ai.select_move_and_policy(state)
        assert chosen is moves[0]
        assert policy == {str(moves[0]): 1.0}
        assert ai.move_count == before_count + 1
        assert ai.get_visit_distribution() == ([], [])

    def test_select_best_move_empty_valid_children_clears_stale_last_root(self):
        """Falling back when no tree children match valid_moves must discard stale last_root."""
        from app.ai.mcts_tree import MCTSNodeLite

        state = _state()
        ai = _l7_ai(state.current_player)
        legal_moves = ai.rules_engine.get_valid_moves(state, state.current_player)[:2]

        ai.last_root = MCTSNode(state)
        ai._select_best_move_legacy(MCTSNode(state), legal_moves, state)
        assert ai.last_root is None

        ai.last_root_lite = MCTSNodeLite()
        ai._select_best_move_incremental(MCTSNodeLite(), legal_moves, state)
        assert ai.last_root_lite is None
