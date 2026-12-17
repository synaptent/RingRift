"""Gumbel, MaxN, BRS and GPU minimax must follow the host rules on every ply."""

from __future__ import annotations

import inspect
import random

import pytest

from app.ai import gpu_minimax_ai, gumbel_mcts_ai, maxn_ai
from app.ai.search_state import RulesSearchState
from app.models import AIConfig, BoardType
from app.rules.factory import get_rules_engine
from app.rules.mutable_state import MutableGameState
from app.training.initial_state import create_initial_state


def _random_game(seed: int, plies: int, n: int = 3):
    engine = get_rules_engine()
    rng = random.Random(seed)
    state = create_initial_state(BoardType.SQUARE8, n)
    path = []
    for _ in range(plies):
        if state.game_status == "completed":
            break
        moves = engine.get_valid_moves(state, state.current_player)
        if not moves:
            break
        move = rng.choice(moves)
        path.append((state, move))
        state = engine.apply_move(state, move)
    return engine, path, state


def test_make_and_unmake_follow_the_rules_engine():
    engine, path, final = _random_game(seed=7, plies=120)
    s = RulesSearchState.from_immutable(path[0][0], engine)
    tokens = []
    for state, move in path:
        assert s.current_player == state.current_player
        tokens.append(s.make_move(move))
    assert s.to_immutable() == final
    assert s.is_game_over() == (final.game_status == "completed")
    for token, (state, _move) in zip(reversed(tokens), reversed(path)):
        s.unmake_move(token)
        assert s.to_immutable() == state
    # Other attributes come from a MutableGameState of the current position.
    assert s.zobrist_hash == MutableGameState.from_immutable(path[0][0]).zobrist_hash


def test_the_simplified_make_move_is_no_longer_used():
    for module in (gumbel_mcts_ai, maxn_ai, gpu_minimax_ai):
        assert "MutableGameState.from_immutable(" not in inspect.getsource(module), module


@pytest.mark.parametrize("cls", [maxn_ai.MaxNAI, maxn_ai.BRSAI])
def test_maxn_and_brs_play_without_the_simplified_rules(cls, monkeypatch):
    def _forbidden(self, move):
        raise AssertionError("simplified make_move used")

    monkeypatch.setattr(MutableGameState, "make_move", _forbidden)
    _engine, path, state = _random_game(seed=3, plies=40)
    assert state.game_status != "completed"
    ai = cls(state.current_player, AIConfig(difficulty=4, think_time=300, randomness=0.0,
                                            rngSeed=1, use_neural_net=False))
    move = ai.select_move(state)
    legal = get_rules_engine().get_valid_moves(state, state.current_player)
    assert move in legal


def test_gumbel_unavailable_cannot_silently_downgrade(monkeypatch):
    # The host needs to offer a weaker opponent before the player opts in.
    from app import main
    from app.models import AIType

    def _no_network(*_a, **_k):
        raise RuntimeError("GumbelMCTSAI requires a neural network but failed to load: missing")

    monkeypatch.delenv("RINGRIFT_REQUIRE_NEURAL_NET", raising=False)
    monkeypatch.setattr(gumbel_mcts_ai, "GumbelMCTSAI", _no_network)
    with pytest.raises(RuntimeError):
        main._create_ai_instance(
            AIType.GUMBEL_MCTS, 1, AIConfig(difficulty=9, think_time=100, use_neural_net=False),
            board_type=BoardType.SQUARE8,
        )
