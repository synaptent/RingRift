"""Search methods that hand their work to an inner engine or tree obey turn_guard.

turn_guard limits a method through ``root_choice`` (read by get_valid_moves) and
``config.think_time``. A method that lists the moves itself, or whose inner engine
keeps its own config, would search moves the guard rules out and have its choice
replaced by a quick evaluation, or think past the time that is left.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pytest
import torch

import app.ai.nnue_search_ai as nsa
from app.ai import turn_guard
from app.ai.improved_mcts_ai import ImprovedMCTSAI, RingRiftNNAdapter
from app.ai.mcts_tree import _move_key
from app.ai.neural_net import get_policy_size_for_board
from app.ai.nnue import RingRiftNNUE
from app.ai.turn_budget import selection_deadline
from app.mcts import MCTSConfig
from app.models import AIConfig, BoardType
from tests.unit.ai.test_fast_turn_search import _load, core, use_core

NNUE = {
    "nnue gumbel": (nsa.NNUEGumbelAI, "_gumbel_ai"),
    "nnue mcts": (nsa.NNUEMCTSAI, "_mcts_ai"),
    "nnue brs": (nsa.NNUEBRSAI, "_brs_ai"),
    "nnue maxn": (nsa.NNUEMaxNAI, "_maxn_ai"),
}
METHODS = ["improved mcts", "gmo gumbel", "hybrid cnn-gnn", "hybrid nn", *NNUE]


@pytest.fixture
def state():
    return _load("square8_2p_turn_safety.json")


@pytest.fixture
def make(monkeypatch, state):
    """Build a method without model files (they are not in the repository)."""
    torch.manual_seed(0)
    network = RingRiftNNUE(board_type=BoardType.SQUARE8).eval()
    monkeypatch.setattr(nsa, "_resolve_model_path", lambda *_: "nnue.pt")
    monkeypatch.setattr(nsa, "_load_verified_nnue", lambda *_: network)

    def build(name, **config):
        config = AIConfig(**{"difficulty": 5, "think_time": 400, "rng_seed": 3, "randomness": 0.0, **config})
        me = state.current_player
        if name in NNUE:
            return NNUE[name][0](me, config)
        if name == "improved mcts":
            return ImprovedMCTSAI(me, config, mcts_config=MCTSConfig(num_simulations=30))
        if name == "gmo gumbel":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                from app.ai.gmo_gumbel_hybrid import GMOGumbelConfig, GumbelMCTSGMOAI
            return GumbelMCTSGMOAI(me, config, GMOGumbelConfig(simulation_budget=16))
        if name == "hybrid cnn-gnn":
            from app.ai.hybrid_ai import HybridAI

            ai = HybridAI(me, config)
            scores = torch.linspace(3.0, 0.0, get_policy_size_for_board(BoardType.SQUARE8)).unsqueeze(0)
            ai.model = lambda *_: (scores, torch.zeros((1, 2)))
            monkeypatch.setattr(ai, "_encode_state", lambda _: (np.zeros((40, 9, 9)), np.zeros(20)))
            return ai
        import app.ai.neural_net as nets
        from app.ai.hybrid_gpu import HybridNNAI

        class EvenNetwork:
            per_player_value_heads_trained = False

            def __init__(self, *_, **__):
                pass

            def evaluate_batch(self, states, value_head=None):
                return [0.1 * i for i in range(len(states))], None

        monkeypatch.setattr(nets, "NeuralNetAI", EvenNetwork)
        return HybridNNAI(me, config)

    return build


@pytest.mark.parametrize("name", METHODS)
def test_only_the_allowed_moves_are_searched(make, state, name):
    ai = make(name)
    favourite = _move_key(ai.select_move(state))
    others = [m for m in ai.get_valid_moves(state) if _move_key(m) != favourite]
    assert len(others) > 10
    allowed = others[-2:]
    for player in (ai, make(name)):  # with what it kept from the first search, and new
        player.root_choice = (state, allowed)
        assert _move_key(player.select_move(state)) in {_move_key(m) for m in allowed}
        player.root_choice = None


@pytest.mark.parametrize("name", METHODS)
def test_the_guard_does_not_have_to_replace_the_choice(use_core, make, state, name, monkeypatch):
    monkeypatch.setattr(turn_guard, "_best_by_evaluation", lambda *_: pytest.fail("the choice was replaced"))
    ai = make(name, turn_guard="full", think_time=20000 if name not in NNUE else 5000)
    assert turn_guard.select_move(ai, state) is not None
    assert ai.last_guard == "limited"
    assert ai.root_choice is None


@pytest.mark.parametrize("name", NNUE)
def test_the_inner_engine_gets_the_time_that_is_left(make, state, name, monkeypatch):
    ai, attr = make(name, think_time=5000), NNUE[name][1]
    ai._ensure_initialized(state)
    engine = getattr(ai, attr)
    built_with, seen = engine.config, []
    monkeypatch.setattr(engine, "select_move", lambda _: seen.append(engine.config))
    ai.config = ai.config.model_copy(update={"think_time": 70})  # as turn_guard does
    ai.select_move(state)
    assert 0 < seen[0].think_time <= 70
    assert engine.config is built_with and engine.root_choice is None
    if name == "nnue gumbel":
        assert 0 < seen[0].hard_deadline_ms <= 70
        with selection_deadline(20):
            ai.select_move(state)
        assert 0 < seen[1].hard_deadline_ms <= 20
        ai.config = ai.config.model_copy(update={"think_time": None})
        ai.select_move(state)
        assert seen[2].hard_deadline_ms is None  # evaluation games: by simulations, as before


def _slow(monkeypatch, cls, method, seconds, calls):
    original = getattr(cls, method)

    def slow(self, *args, **kwargs):
        calls.append(method)
        time.sleep(seconds)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(cls, method, slow)


@pytest.mark.parametrize("name", ["improved mcts", "gmo gumbel", "nnue gumbel"])
def test_a_method_that_counts_simulations_stops_on_time(make, state, name, monkeypatch):
    """Each would run for over 10 s here if only its simulations were counted."""
    ai, calls = make(name, think_time=300), []
    if name == "improved mcts":
        ai._mcts_config.num_simulations = 2000
        ai._mcts_config.use_transposition_table = False
        _slow(monkeypatch, RingRiftNNAdapter, "evaluate", 0.02, calls)
    elif name == "gmo gumbel":
        ai.gumbel_config.simulation_budget = 2000
        _slow(monkeypatch, type(ai), "_simulate_action", 0.02, calls)
    else:
        ai._ensure_initialized(state)
        ai._gumbel_ai._gpu_available = False  # one leaf at a time, as on the server
        _slow(monkeypatch, nsa._NNUEValueAdapter, "evaluate_batch", 0.2, calls)
    started = time.monotonic()
    assert ai.select_move(state) is not None
    assert calls and time.monotonic() - started < 5


def test_without_a_think_time_every_simulation_runs(make, state):
    ai = make("improved mcts", think_time=None)
    ai.select_move(state)
    assert ai._mcts.root.visit_count == 30
    ai = make("gmo gumbel", think_time=None)
    ai.select_move(state)
    assert sum(a.visit_count for a in ai._last_search_actions) >= 16  # rounded up per phase
