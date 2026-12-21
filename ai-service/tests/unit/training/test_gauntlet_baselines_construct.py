"""Every gauntlet BaselineOpponent must construct and return a legal move on CPU
(square8, 2p, tiny think time), or fail with an intentional, descriptive error.

Regression: descent_nn / policy_only_nn / policy_only_nnue used the
nonexistent ``AIType.NEURAL_NET`` and DescentAI got ``board_type`` as its
``memory_config`` argument; descent_nnue imported a class that never existed.
"""

from __future__ import annotations

import pytest

from app.models import AIType, BoardType
from app.rules.default_engine import DefaultRulesEngine
from app.training.game_gauntlet import BaselineOpponent, create_baseline_ai
from app.training.initial_state import create_initial_state

# Baselines that need a trained checkpoint/NNUE model that may be absent on a
# dev machine: a clear model-missing error is an intended outcome for these.
_NEEDS_MODEL = {
    BaselineOpponent.NNUE_MINIMAX_D4,
    BaselineOpponent.NNUE_MAXN_D3,
    BaselineOpponent.NNUE_BRS_D3,
    BaselineOpponent.POLICY_ONLY_NN,
    BaselineOpponent.POLICY_ONLY_NNUE,
    BaselineOpponent.GUMBEL_B64,
    BaselineOpponent.GUMBEL_B200,
    BaselineOpponent.GUMBEL_NNUE,
    BaselineOpponent.DESCENT_NN,
    BaselineOpponent.GPU_GUMBEL,
}
_INTENDED_MESSAGES = ("no nnue", "no neural", "model", "checkpoint", "weights", "nnue")


def test_no_neural_net_aitype_exists():
    assert not hasattr(AIType, "NEURAL_NET")


def test_descent_nnue_fails_clearly():
    with pytest.raises(NotImplementedError, match="descent_nnue"):
        create_baseline_ai(BaselineOpponent.DESCENT_NNUE, 1, BoardType.SQUARE8)


@pytest.mark.parametrize("baseline", list(BaselineOpponent), ids=lambda b: b.value)
def test_baseline_constructs_and_moves(baseline):
    if baseline == BaselineOpponent.DESCENT_NNUE:
        pytest.skip("covered by test_descent_nnue_fails_clearly")
    state = create_initial_state(BoardType.SQUARE8, 2)
    try:
        ai = create_baseline_ai(baseline, 1, BoardType.SQUARE8, difficulty=1, num_players=2)
        if hasattr(ai, "config"):
            ai.config.think_time = 300  # type: ignore[misc]
        move = ai.select_move(state)
    except ImportError as exc:
        if baseline == BaselineOpponent.GUMBEL_NNUE and "find_canonical_model_path" in str(exc):
            pytest.xfail("nnue_search_ai imports a missing discovery helper (PR #137 owns it)")
        raise
    except (AttributeError, TypeError, NameError):
        raise  # the bugs this test guards against must never be tolerated
    except Exception as exc:  # noqa: BLE001 - intended, descriptive errors only
        if baseline in _NEEDS_MODEL and any(m in str(exc).lower() for m in _INTENDED_MESSAGES):
            pytest.skip(f"model not available locally: {exc}")
        raise
    legal = DefaultRulesEngine().get_valid_moves(state, state.current_player)
    assert move is not None
    assert move.model_dump(mode="json") in [m.model_dump(mode="json") for m in legal] or any(
        move.type == m.type and move.to == m.to and move.from_pos == m.from_pos for m in legal
    )


def test_policy_only_nnue_uses_config_not_env(monkeypatch):
    import os

    from app.ai import policy_only_ai

    seen = {}

    def fake_init(self, player, config, board_type=None):
        seen["flag"] = getattr(config, "use_nnue_policy", False)
        seen["n"] = getattr(config, "num_players", None)
        seen["env"] = os.environ.get("RINGRIFT_POLICY_ONLY_USE_NNUE")
        self.nnue_policy = object()

    monkeypatch.delenv("RINGRIFT_POLICY_ONLY_USE_NNUE", raising=False)
    monkeypatch.setattr(policy_only_ai.PolicyOnlyAI, "__init__", fake_init)
    create_baseline_ai(BaselineOpponent.POLICY_ONLY_NNUE, 1, BoardType.SQUARE8, num_players=3)
    assert seen == {"flag": True, "n": 3, "env": None}
