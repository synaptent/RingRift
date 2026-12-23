"""Unit tests for app.ai.nnue_search_ai.

Regression tests covering:
- NNUEGumbelAI.select_move_with_details (GumbelMCTSAI lacks that method)
- _NNUESearchBase.evaluate_position with numpy ndarray values
- _NNUEValueAdapter._derive_policies with non-positive temperature & value_head
- NNUEScorer.scores([]) empty player list handling
- _as_board_type whitespace and "hex" alias normalization
- _make_nnue_brs / _make_nnue_maxn heuristic fallback disabling use_neural_net
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from app.ai.nnue_search_ai import (
    NNUEBRSAI,
    NNUEGumbelAI,
    NNUEMaxNAI,
    NNUEScorer,
    _as_board_type,
    _make_nnue_brs,
    _make_nnue_maxn,
    _NNUEValueAdapter,
)
from app.models import (
    AIConfig,
    BoardState,
    BoardType,
    GamePhase,
    GameState,
    GameStatus,
    Move,
    MoveType,
    Player,
    Position,
    TimeControl,
)


def _make_state(board_type: BoardType = BoardType.SQUARE8, num_players: int = 2) -> GameState:
    size = {
        BoardType.SQUARE8: 8,
        BoardType.SQUARE19: 19,
        BoardType.HEX8: 9,
        BoardType.HEXAGONAL: 25,
    }[board_type]
    players = [
        Player(
            id=f"p{i}",
            username=f"P{i}",
            type="ai",
            playerNumber=i,
            isReady=True,
            timeRemaining=600,
            ringsInHand=18,
            eliminatedRings=0,
            territorySpaces=0,
        )
        for i in range(1, num_players + 1)
    ]
    return GameState(
        id="nnue-search-test",
        boardType=board_type,
        board=BoardState(type=board_type, size=size),
        players=players,
        currentPhase=GamePhase.RING_PLACEMENT,
        currentPlayer=1,
        timeControl=TimeControl(initialTime=600, increment=0, type="rapid"),
        gameStatus=GameStatus.ACTIVE,
        createdAt="2026-01-01T00:00:00Z",
        lastMoveAt="2026-01-01T00:00:00Z",
        isRated=False,
        maxPlayers=num_players,
        totalRingsInPlay=18 * num_players,
        totalRingsEliminated=0,
        victoryThreshold=18,
        territoryVictoryThreshold=31,
        territoryVictoryMinimum=33,
    )


class _DummyNNUEAdapter:
    def __init__(self, values):
        self._values = values

    def evaluate_batch(self, states, value_head=None):
        return self._values, np.zeros((len(states), 1), dtype=np.float32)


def test_nnue_gumbel_select_move_with_details_works_without_inner_method():
    """NNUEGumbelAI.select_move_with_details must not crash with AttributeError on GumbelMCTSAI."""
    state = _make_state(BoardType.SQUARE8, num_players=2)
    adapter = _DummyNNUEAdapter(values=[0.35])
    dummy_move = Move(
        id="m1",
        type=MoveType.PLACE_RING,
        player=1,
        to=Position(x=3, y=3),
        timestamp="2026-01-01T00:00:00Z",
        thinkTime=0,
        moveNumber=1,
    )

    with patch("app.ai.nnue_search_ai.get_nnue_adapter", return_value=adapter):
        ai = NNUEGumbelAI(player_number=1, config=AIConfig(difficulty=5))
        ai._ensure_initialized(state)
        # An inner search that offers only select_move, as older ones did.
        ai._gumbel_ai = SimpleNamespace(select_move=lambda _state: dummy_move)
        move, details = ai.select_move_with_details(state)
        assert move is dummy_move
        assert details["fallback"] is False
        assert details["has_nnue"] is True
        assert details["board_type"] == "square8"


def test_evaluate_position_handles_multi_element_ndarray():
    """_NNUESearchBase.evaluate_position must not raise ValueError on ndarray returns."""
    state = _make_state(BoardType.SQUARE8, num_players=2)
    adapter = _DummyNNUEAdapter(values=np.asarray([0.42, -0.42], dtype=np.float32))

    with patch("app.ai.nnue_search_ai.get_nnue_adapter", return_value=adapter):
        ai = NNUEGumbelAI(player_number=1, config=AIConfig(difficulty=5))
        val = ai.evaluate_position(state)
        assert isinstance(val, float)
        assert val == pytest.approx(0.42, abs=1e-5)


def test_derive_policies_handles_zero_and_negative_temperature():
    """_NNUEValueAdapter._derive_policies must not produce NaN or ZeroDivisionError when temperature <= 0."""
    state = _make_state(BoardType.SQUARE8, num_players=2)
    move1 = Move(
        id="m1",
        type=MoveType.PLACE_RING,
        player=1,
        to=Position(x=0, y=0),
        timestamp="2026-01-01T00:00:00Z",
        thinkTime=0,
        moveNumber=1,
    )
    move2 = Move(
        id="m2",
        type=MoveType.PLACE_RING,
        player=1,
        to=Position(x=1, y=1),
        timestamp="2026-01-01T00:00:00Z",
        thinkTime=0,
        moveNumber=1,
    )

    adapter = object.__new__(_NNUEValueAdapter)
    adapter.config = SimpleNamespace(temperature=0.0, min_logit=-10.0, max_logit=10.0)
    adapter._policy_size = 16
    adapter._action_encoder = SimpleNamespace(encode_move=lambda m, b: m.to.x)
    adapter._legal_moves = lambda s: [move1, move2]
    adapter._evaluate_values = lambda states, vh: [0.2, 0.5]

    with patch("app.game_engine.GameEngine.apply_move", side_effect=lambda s, m: s):
        policies = adapter._derive_policies([state], [0.1], value_head=1)
        assert np.all(np.isfinite(policies))
        assert float(policies[0].sum()) == pytest.approx(1.0, abs=1e-5)
        assert policies[0, 1] > policies[0, 0]


def test_nnue_scorer_scores_empty_players_returns_empty_dict():
    """NNUEScorer.scores(state, []) must return {} rather than crashing in np.stack."""
    scorer = object.__new__(NNUEScorer)
    scorer.forward_calls = 0
    scorer.rows_scored = 0
    state = _make_state(BoardType.SQUARE8, num_players=2)
    assert scorer.scores(state, []) == {}
    assert scorer.forward_calls == 0


def test_as_board_type_strips_whitespace_and_supports_hex_alias():
    """_as_board_type should handle surrounding whitespace and the 'hex' alias."""
    assert _as_board_type("  square8  ") == BoardType.SQUARE8
    assert _as_board_type("hex") == BoardType.HEXAGONAL
    assert _as_board_type(" HEX8 ") == BoardType.HEX8


def test_brs_and_maxn_heuristic_fallback_disables_use_neural_net():
    """Fallback BRS/MaxN engines must set use_neural_net=False even if caller config enabled it."""
    cfg = AIConfig(difficulty=5, use_neural_net=True)
    brs = _make_nnue_brs(1, cfg, None)
    maxn = _make_nnue_maxn(1, cfg, None)
    assert brs.use_neural_net is False
    assert maxn.use_neural_net is False
