"""Batched search must preserve each game's legal set, budget and perspective."""

import numpy as np
import pytest
import torch

from app.ai.tensor_gumbel_tree import (
    MultiTreeMCTS,
    MultiTreeMCTSConfig,
    TensorGumbelTree,
    _halving_phases,
)
from app.models import BoardType, GameStatus
from app.rules.default_engine import DefaultRulesEngine
from app.training.initial_state import create_initial_state


def tree(n):
    return TensorGumbelTree.create(batch_size=1, max_nodes=4, num_actions=n, device="cpu")


def batch(**kwargs):
    return MultiTreeMCTS(MultiTreeMCTSConfig(
        device="cpu", use_root_noise=False, gumbel_scale=0,
        max_nodes=4, max_actions=32, **kwargs,
    ))


def test_noise_cannot_unmask_padding(monkeypatch):
    # Force most of the noise onto the two padding cells.
    monkeypatch.setattr(np.random, "dirichlet", lambda *a, **kw: np.array([[.01, .01, .2, .78]]))
    t = tree(4)
    picked = t.initialize_root(
        torch.tensor([[1., 0., -torch.inf, -torch.inf]]), 2, gumbel_scale=0,
        use_root_noise=True, dirichlet_epsilon=.99,
    )
    assert set(picked[0].tolist()) == {0, 1}
    assert torch.isneginf(t.prior_logits[0, 0, 2:]).all()
    assert torch.exp(t.prior_logits[0, 0, :2]).sum().item() == pytest.approx(1.)


@pytest.mark.parametrize("n", [3, 4, 15, 16])
def test_tied_actions_pruned_exactly_once_with_prior_as_tiebreak(n):
    t = tree(n)
    t.initialize_root(torch.arange(n).float()[None], n, gumbel_scale=0, use_root_noise=False)
    t.action_visits[0].fill_(1)
    t.action_values[0, 0] = .001  # strictly better than even the highest prior
    t.prune_actions()
    assert t.get_remaining_action_indices().tolist() == [0, *range(n // 2 + 1, n)]


@pytest.mark.parametrize("budget,width", [(2000, 15), (16, 16), (3, 7), (31, 13), (0, 3)])
def test_no_budget_overspend(budget, width):
    phases = tree(width).compute_sequential_halving_budget(budget, width)
    assert phases == _halving_phases(budget, width)
    assert sum(active * per_action for active, per_action in phases) <= budget
    assert phases[0][0] == width
    for (a, _), (b, _) in zip(phases, phases[1:]):
        assert (a + 1) // 2 == b


@pytest.mark.parametrize("with_terminal", [False, True])
def test_mixed_widths_keep_results_attached_to_source_games(monkeypatch, with_terminal):
    states = [
        create_initial_state(board, players) for board, players in [
            (BoardType.HEX8, 2), (BoardType.SQUARE8, 2), (BoardType.HEX8, 2),
            (BoardType.HEX8, 3), (BoardType.HEX8, 2),
        ]
    ]
    engine = DefaultRulesEngine()
    widths = [4, 1, 2, 5, 6]
    if with_terminal:
        states.append(states[0].model_copy(update={"game_status": GameStatus.COMPLETED}))
        widths.append(0)
    by_id = {id(s): engine.get_valid_moves(s, 1)[:n] for s, n in zip(states, widths)}
    monkeypatch.setattr(DefaultRulesEngine, "get_valid_moves", lambda self, s, p: by_id[id(s)])
    search = batch(simulation_budget=3, num_sampled_actions=5)
    expected = {id(s): by_id[id(s)][0] if by_id[id(s)] else None for s in states}
    seen = []

    def inspect(group, candidates, indices, nn):
        assert len({(s.board.type, len(s.players)) for s in group}) == 1
        for s, moves, slots in zip(group, candidates, indices.tolist(), strict=True):
            seen.append(id(s))
            valid = by_id[id(s)]
            assert len(valid) > 1
            assert len(moves) == min(len(valid), 3)
            assert len(set(slots)) == len(slots)
            assert moves == [valid[i] for i in slots]
            expected[id(s)] = moves[-1]
        return [len(row) - 1 for row in candidates]

    monkeypatch.setattr(search, "_parallel_sequential_halving", inspect)
    results, policies = search.search_batch(states, None)
    assert sorted(seen) == sorted(id(s) for s in states if len(by_id[id(s)]) > 1)
    assert results == [expected[id(s)] for s in states]
    assert len(policies) == len(states)
    for s, policy in zip(states, policies, strict=True):
        assert set(policy) == {search._move_to_key(m) for m in by_id[id(s)]}
        assert sum(policy.values()) == pytest.approx(float(bool(by_id[id(s)])))


def movement(board, players=2):
    engine = DefaultRulesEngine()
    initial = create_initial_state(board, players)
    return engine.apply_move(initial, engine.get_valid_moves(initial, 1)[0])


def uniform_roots(monkeypatch, search):
    from app.ai.legal_priors import uniform_prior
    monkeypatch.setattr(
        search, "_batch_priors",
        lambda states, moves, nn: [uniform_prior(len(row)) for row in moves],
    )


class Recorder:
    def __init__(self, value):
        self.seen = []
        self.heads = []
        self.value = value

    def evaluate_batch(self, states, value_head=None):
        self.seen.extend(states)
        self.heads.append(value_head)
        return [self.value] * len(states), None


@pytest.mark.parametrize("board", [BoardType.SQUARE8, BoardType.HEX8])
def test_real_child_history_and_distinct_replies(monkeypatch, board):
    root = movement(board)
    original = root.model_dump()
    net = Recorder(.75)
    search = batch(simulation_budget=8, num_sampled_actions=2, eval_mode="nn")
    uniform_roots(monkeypatch, search)
    result, policies = search.search_batch([root], net)
    assert root.model_dump() == original
    assert len(net.seen) == 8
    assert sorted(len(s.move_history) for s in net.seen) == [4, 4, 5, 5, 5, 5, 5, 5]
    assert all(s.current_player == 2 for s in net.seen)
    assert len({tuple((m.type, str(m.to), m.placement_count) for m in s.move_history)
                for s in net.seen}) == 8
    assert search.tree.action_visits.sum().item() == 8
    assert search.tree.action_values.sum().item() == pytest.approx(-6.)
    assert result[0].player == root.current_player
    assert sum(policies[0].values()) == pytest.approx(1.)


@pytest.mark.parametrize("players,heads,expected", [(2, False, -.75), (3, True, .75), (4, False, 0.)])
def test_nn_scores_root_not_next_player(monkeypatch, players, heads, expected):
    root = movement(BoardType.HEX8, players)
    net = Recorder(.75)
    net.per_player_value_heads_trained = heads
    search = batch(simulation_budget=2, num_sampled_actions=2, eval_mode="nn")
    uniform_roots(monkeypatch, search)
    search.search_batch([root], net)
    assert net.heads[-1] == (0 if heads else None)
    assert search.tree.action_values.sum().item() == pytest.approx(2 * expected)


@pytest.mark.parametrize("board", [BoardType.SQUARE8, BoardType.HEX8])
def test_heuristic_reads_root_seat_column(monkeypatch, board):
    from app.ai import gpu_heuristic

    root = movement(board)

    def scores(states, weights):
        assert states.current_player.tolist() == [2, 2]
        return torch.tensor([[0., 125., -375.]] * 2)

    monkeypatch.setattr(gpu_heuristic, "evaluate_positions_batch", scores)
    search = batch(simulation_budget=2, num_sampled_actions=2)
    search.search_batch([root], None)
    assert search.tree.action_values.sum().item() == pytest.approx(2 * np.tanh(.125))


def test_finish_is_exact_and_has_no_leaf_inference(monkeypatch):
    engine = DefaultRulesEngine()
    root = movement(BoardType.SQUARE8)
    options = engine.get_valid_moves(root, 1)[:3]
    monkeypatch.setattr(DefaultRulesEngine, "get_valid_moves", lambda self, s, p: options)
    outcomes = [2, None, 1]
    apply = DefaultRulesEngine.apply_move

    def finish(self, state, move):
        return apply(self, state, move).model_copy(update={
            "game_status": GameStatus.COMPLETED, "winner": outcomes[options.index(move)],
        })

    monkeypatch.setattr(DefaultRulesEngine, "apply_move", finish)
    net = Recorder(.75)
    search = batch(simulation_budget=23, num_sampled_actions=3, eval_mode="nn")
    uniform_roots(monkeypatch, search)
    moves, _ = search.search_batch([root], net)
    assert not net.seen
    assert moves == [options[2]]
    visits = search.tree.action_visits[0, :3]
    assert 0 < visits.sum() <= 23
    assert (search.tree.action_values[0, :3] / visits).tolist() == [-1., 0., 1.]


def test_invalid_values_fail_visibly_and_stay_finite(monkeypatch):
    from app.ai.inference_evidence import observe_search

    root = movement(BoardType.SQUARE8)
    search = batch(simulation_budget=2, num_sampled_actions=2, eval_mode="nn")
    uniform_roots(monkeypatch, search)
    with observe_search() as evidence:
        search.search_batch([root], Recorder(float("nan")))
    assert torch.isfinite(search.tree.action_values).all()
    assert evidence.failure == "neural_inference_failed"


def test_cancel_during_root_build_skips_remaining_candidates_and_network(monkeypatch):
    from app.ai.turn_budget import cancellation_signal

    root = movement(BoardType.HEX8)
    net = Recorder(.1)
    search = batch(simulation_budget=64, num_sampled_actions=8, eval_mode="nn")
    uniform_roots(monkeypatch, search)
    apply = DefaultRulesEngine.apply_move
    applied = []

    with cancellation_signal() as stop:
        def cancel(self, state, move):
            applied.append(move)
            result = apply(self, state, move)
            stop.set()
            return result

        monkeypatch.setattr(DefaultRulesEngine, "apply_move", cancel)
        with pytest.raises(TimeoutError):
            search.search_batch([root], net)
    assert len(applied) == 1
    assert not net.seen
