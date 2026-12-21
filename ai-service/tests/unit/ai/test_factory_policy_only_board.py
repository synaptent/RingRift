"""Factory-built PolicyOnlyAI must get the requested board type and seat count.

Before: ``AIFactory.create`` called ``ai_class(player_number, config)`` so
PolicyOnlyAI defaulted to SQUARE8; on hex boards its network mismatch was
swallowed and it played a uniform policy. All tests are checkpoint-free
(the network loader is mocked).
"""

from unittest.mock import patch

import pytest

from app.ai.factory import AIFactory
from app.ai.neural_net import NeuralNetAI
from app.ai.policy_only_ai import PolicyOnlyAI
from app.models import AIConfig, AIType, BoardType


@pytest.fixture(autouse=True)
def _no_nnue_override(monkeypatch):
    """Isolate from RINGRIFT_POLICY_ONLY_USE_NNUE in the caller's environment."""
    monkeypatch.delenv("RINGRIFT_POLICY_ONLY_USE_NNUE", raising=False)


def _build(fn):
    seen = []

    def fake_ensure(self, board_type, num_players=None):
        seen.append((board_type, num_players))

    def fail_nnue(self, config):
        raise AssertionError("_load_nnue_policy called with NNUE override off")

    with patch.object(NeuralNetAI, "_ensure_model_initialized", fake_ensure), patch.object(
        PolicyOnlyAI, "_load_nnue_policy", fail_nnue
    ):
        ai = fn()
    return ai, seen


@pytest.mark.parametrize(
    "board,n",
    [("square8", 2), ("hex8", 2), ("hexagonal", 2), ("square8", 3), ("hex8", 3)],
)
def test_create_from_difficulty_level3_board_and_players(board, n):
    ai, seen = _build(
        lambda: AIFactory.create_from_difficulty(
            3, 1, num_players=n, board_type=board, rng_seed=1
        )
    )
    assert isinstance(ai, PolicyOnlyAI)
    assert ai.board_type == BoardType(board)
    assert ai.config.num_players == n
    assert seen and all(s == (BoardType(board), n) for s in seen)


@pytest.mark.parametrize("bt_arg", ["hex8", BoardType.HEX8])
def test_create_policy_only_accepts_string_or_enum(bt_arg):
    cfg = AIConfig(difficulty=3, num_players=2)
    ai, _ = _build(lambda: AIFactory.create(AIType.POLICY_ONLY, 1, cfg, board_type=bt_arg))
    assert ai.board_type == BoardType.HEX8


def test_create_policy_only_without_board_type_keeps_square8():
    cfg = AIConfig(difficulty=3)
    ai, _ = _build(lambda: AIFactory.create(AIType.POLICY_ONLY, 1, cfg))
    assert ai.board_type == BoardType.SQUARE8


@pytest.mark.parametrize("n", [2, 3])
def test_create_for_tournament_policy_only_passes_players(n):
    ai, seen = _build(
        lambda: AIFactory.create_for_tournament(
            "policy_only", 1, board_type="hex8", num_players=n
        )
    )
    assert isinstance(ai, PolicyOnlyAI)
    assert ai.board_type == BoardType.HEX8
    assert ai.config.num_players == n
    assert seen and all(s == (BoardType.HEX8, n) for s in seen)
