"""create_from_difficulty must pass the requested seat count into AIConfig.

Codex review RR-127-REVIEW-1220: D11 selects Gumbel MCTS for 3-4 players, and
Gumbel hands its AIConfig to the eager NeuralNetAI loader. A config without
``num_players`` defaulted to 2, so 3p/4p requests looked up the 2p checkpoint.
All tests are checkpoint-free (the network loader is mocked).

NOTE: ``AIConfig.difficulty`` is capped at 10 in app/models/core.py, so
``create_from_difficulty(11, ...)`` raises ValidationError before and after this
change; D8-10 are MaxN at 3-4p. The multiplayer Gumbel path that is reachable
today is ``create_mcts(mode="standard")``, covered below.
"""

from unittest.mock import patch

import pytest

from app.ai.factory import AIFactory
from app.ai.gumbel_mcts_ai import GumbelMCTSAI
from app.ai.neural_net import NeuralNetAI
from app.models import AIConfig, AIType, BoardType


@pytest.mark.parametrize("board", ["hex8", "square8"])
@pytest.mark.parametrize("n", [2, 3, 4])
def test_create_mcts_gumbel_loader_gets_requested_count(board, n):
    seen = []

    def fake_ensure(self, board_type, num_players=None):
        seen.append((board_type, num_players))

    with patch.object(NeuralNetAI, "_ensure_model_initialized", fake_ensure):
        ai = AIFactory.create_mcts(
            board, num_players=n, player_number=1, mode="standard", device="cpu",
            simulation_budget=16, allow_fresh_weights=True,
        )
    assert isinstance(ai, GumbelMCTSAI)
    assert ai.config.num_players == n
    assert seen == [(BoardType(board), n)]


def test_d8_two_player_gumbel_config_unchanged():
    captured = {}

    class _FakeNN:
        def __init__(self, player_number, config, board_type=None):
            captured["config"] = config

    with patch("app.ai.gumbel_mcts_ai.NeuralNetAI", _FakeNN):
        ai = AIFactory.create_from_difficulty(
            8, 1, num_players=2, board_type="square8", think_time_override=1, rng_seed=1
        )
    assert isinstance(ai, GumbelMCTSAI)
    cfg = captured["config"]
    assert cfg.num_players == 2
    expected = AIConfig(
        difficulty=8, think_time=1, randomness=cfg.randomness, rng_seed=1,
        heuristic_profile_id=None, nn_model_id=None, use_neural_net=cfg.use_neural_net,
    )
    assert cfg == expected  # identical to the pre-change config (default 2)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_other_ai_types_carry_count_without_tier_change(n):
    captured = {}
    real_create = AIFactory.create.__func__

    def spy(cls, ai_type, player_number, config, **kw):
        captured["type"], captured["config"] = ai_type, config
        raise RuntimeError("stop")

    with patch.object(AIFactory, "create", classmethod(spy)):
        with pytest.raises(RuntimeError):
            AIFactory.create_from_difficulty(5, 1, num_players=n, board_type="square8")
    assert captured["type"] == (AIType.MINIMAX if n == 2 else AIType.MAXN)
    assert captured["config"].num_players == n
