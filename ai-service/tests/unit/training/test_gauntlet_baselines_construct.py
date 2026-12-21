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


# --- RR-138-REVIEW-1220: seat count, explicit backend, Gumbel budgets ---------

_ENV = "RINGRIFT_POLICY_ONLY_USE_NNUE"


@pytest.mark.parametrize("env", [None, "1"])
@pytest.mark.parametrize("seats", [2, 3, 4])
def test_policy_only_nn_gets_full_nn_for_seats_regardless_of_env(monkeypatch, env, seats):
    from app.ai import policy_only_ai

    built = []

    class FakeNN:
        def __init__(self, player, config, board_type=None):
            built.append(config.num_players)

    def fail_nnue(self, config):
        raise AssertionError("NNUE policy must not be loaded for policy_only_nn")

    if env is None:
        monkeypatch.delenv(_ENV, raising=False)
    else:
        monkeypatch.setenv(_ENV, env)
    monkeypatch.setattr(policy_only_ai, "NeuralNetAI", FakeNN)
    monkeypatch.setattr(policy_only_ai.PolicyOnlyAI, "_load_nnue_policy", fail_nnue)
    ai = create_baseline_ai(BaselineOpponent.POLICY_ONLY_NN, 1, BoardType.SQUARE8, num_players=seats)
    assert ai.use_nnue_policy is False
    assert ai.nnue_policy is None and ai.neural_net is not None
    assert built == [seats]


@pytest.mark.parametrize("env", [None, "1"])
@pytest.mark.parametrize("seats", [2, 3, 4])
def test_policy_only_nnue_always_nnue_for_seats(monkeypatch, env, seats):
    from app.ai import policy_only_ai

    loaded = []

    def fake_load(self, config):
        loaded.append(config.num_players)
        self.nnue_policy = object()

    class FakeNN:
        def __init__(self, *a, **k):
            raise AssertionError("Full NN must not be built for policy_only_nnue")

    if env is None:
        monkeypatch.delenv(_ENV, raising=False)
    else:
        monkeypatch.setenv(_ENV, env)
    monkeypatch.setattr(policy_only_ai, "NeuralNetAI", FakeNN)
    monkeypatch.setattr(policy_only_ai.PolicyOnlyAI, "_load_nnue_policy", fake_load)
    ai = create_baseline_ai(BaselineOpponent.POLICY_ONLY_NNUE, 1, BoardType.SQUARE8, num_players=seats)
    assert ai.use_nnue_policy is True and ai.neural_net is None
    assert loaded == [seats]


@pytest.mark.parametrize("env", [None, "0", "1"])
@pytest.mark.parametrize(
    "attr,expected_by_env",
    [("absent", {None: False, "0": False, "1": True}), (True, None), (False, None)],
)
def test_policy_only_ai_explicit_flag_beats_env(monkeypatch, env, attr, expected_by_env):
    from app.ai import policy_only_ai
    from app.models import AIConfig

    class FakeNN:
        def __init__(self, *a, **k):
            pass

    if env is None:
        monkeypatch.delenv(_ENV, raising=False)
    else:
        monkeypatch.setenv(_ENV, env)
    monkeypatch.setattr(policy_only_ai, "NeuralNetAI", FakeNN)
    monkeypatch.setattr(policy_only_ai.PolicyOnlyAI, "_load_nnue_policy", lambda self, c: None)
    cfg = AIConfig(ai_type=AIType.POLICY_ONLY, board_type=BoardType.SQUARE8, difficulty=5)
    if attr != "absent":
        cfg = cfg.model_copy(update={"use_nnue_policy": attr})
    ai = policy_only_ai.PolicyOnlyAI(1, cfg, BoardType.SQUARE8)
    expected = expected_by_env[env] if expected_by_env else attr
    assert ai.use_nnue_policy is expected


@pytest.mark.parametrize("seats", [2, 3, 4])
@pytest.mark.parametrize(
    "baseline,budget",
    [(BaselineOpponent.GUMBEL_B64, 64), (BaselineOpponent.GUMBEL_B200, 200)],
)
def test_gumbel_baselines_budget_and_seats(monkeypatch, baseline, budget, seats):
    from app.ai import gumbel_mcts_ai

    built = []

    class FakeNN:
        def __init__(self, player, config, board_type=None):
            built.append(config.num_players)

    monkeypatch.setattr(gumbel_mcts_ai, "NeuralNetAI", FakeNN)
    ai = create_baseline_ai(baseline, 1, BoardType.SQUARE8, num_players=seats)
    assert ai.config.gumbel_simulation_budget == budget
    assert ai.config.num_players == seats
    assert ai.simulation_budget == budget
    assert built == [seats]


@pytest.mark.parametrize("seats", [2, 3, 4])
@pytest.mark.parametrize(
    "baseline",
    [
        BaselineOpponent.MCTS_LIGHT,
        BaselineOpponent.MCTS_MEDIUM,
        BaselineOpponent.MCTS_STRONG,
        BaselineOpponent.MCTS_MASTER,
        BaselineOpponent.MCTS_GRANDMASTER,
    ],
    ids=lambda b: b.value,
)
def test_mcts_baselines_eager_nn_gets_seat_count(monkeypatch, baseline, seats):
    import app.ai.neural_net as nnmod
    from app.training import game_gauntlet

    # Bind the real modules (policy_only_ai, gumbel_mcts_ai, ...) BEFORE patching, so
    # their ``from .neural_net import NeuralNetAI`` never captures the fake.
    game_gauntlet._ensure_game_modules()
    import app.ai.gumbel_mcts_ai  # noqa: F401
    import app.ai.mcts_ai  # noqa: F401
    import app.ai.policy_only_ai  # noqa: F401

    monkeypatch.delenv("RINGRIFT_DISABLE_NEURAL_NET", raising=False)
    seen = []

    class FakeNN:
        def __init__(self, player, config, board_type=None, **kw):
            seen.append(config.num_players)

    monkeypatch.setattr(nnmod, "NeuralNetAI", FakeNN)
    ai = create_baseline_ai(baseline, 1, BoardType.SQUARE8, num_players=seats)
    assert ai.config.num_players == seats
    if baseline != BaselineOpponent.MCTS_LIGHT:
        assert seen, "expected an eager NeuralNetAI build"
    assert all(n == seats for n in seen)
