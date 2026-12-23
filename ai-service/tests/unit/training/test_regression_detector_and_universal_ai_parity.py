"""Regression tests for RegressionDetector and UniversalAI parity & safety."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from app.ai.unified_loader import ModelArchitecture
from app.ai.universal_ai import UniversalAI
from app.models import AIConfig, BoardType
from app.training.regression_detector import (
    RegressionConfig,
    RegressionDetector,
    RegressionSeverity,
)


class _DummyPolicyModel(torch.nn.Module):
    def __init__(self, value: float = 0.25):
        super().__init__()
        self._value = value

    def forward(self, x: torch.Tensor, g: torch.Tensor | None = None):
        return torch.tensor([[self._value]], dtype=torch.float32), torch.zeros((1, 4))


# ---------------------------------------------------------------------------
# RegressionDetector tests (6)
# ---------------------------------------------------------------------------


def test_regression_config_validates_bounds_and_ordering() -> None:
    with pytest.raises(ValueError, match="min_games_for_detection"):
        RegressionConfig(min_games_for_detection=-1)

    with pytest.raises(ValueError, match="cooldown_seconds"):
        RegressionConfig(cooldown_seconds=-5.0)

    with pytest.raises(ValueError, match="elo_drop"):
        RegressionConfig(elo_drop_minor=80.0, elo_drop_critical=40.0)

    with pytest.raises(ValueError, match="error_rate_threshold"):
        RegressionConfig(error_rate_threshold=float("nan"))


def test_regression_detector_rejects_non_finite_metrics_instead_of_clearing_regression() -> None:
    cfg = RegressionConfig(min_games_for_detection=10, cooldown_seconds=0.0)
    detector = RegressionDetector(config=cfg)
    detector.set_baseline("square8_2p_v1", elo=1500.0, win_rate=0.55, games=50)

    # First record a genuine regression
    ev = detector.check_regression("square8_2p_v1", current_elo=1440.0, games_played=20)
    assert ev is not None
    assert detector.get_status("square8_2p_v1")["consecutive_regressions"] == 1

    # Passing NaN Elo must NOT silently decrement consecutive count or clear regression
    with pytest.raises(ValueError, match="finite"):
        detector.check_regression("square8_2p_v1", current_elo=float("nan"), games_played=20)
    assert detector.get_status("square8_2p_v1")["consecutive_regressions"] == 1

    # set_baseline must also reject NaN Elo
    with pytest.raises(ValueError, match="finite"):
        detector.set_baseline("square8_2p_v1", elo=float("nan"))


def test_regression_detector_exact_error_rate_threshold_reason_not_unknown() -> None:
    cfg = RegressionConfig(min_games_for_detection=10, cooldown_seconds=0.0, error_rate_threshold=0.05)
    detector = RegressionDetector(config=cfg)
    detector.set_baseline("square8_2p_v2", elo=1500.0)

    ev = detector.check_regression(
        "square8_2p_v2",
        current_elo=1500.0,
        error_rate=0.05,
        games_played=20,
    )
    assert ev is not None
    assert ev.severity == RegressionSeverity.SEVERE
    assert "Error rate at 5.0%" in ev.reason
    assert ev.reason != "Unknown regression"


def test_regression_detector_listener_mutation_during_notify_does_not_skip_siblings() -> None:
    cfg = RegressionConfig(min_games_for_detection=10, cooldown_seconds=0.0)
    detector = RegressionDetector(config=cfg)
    detector.set_baseline("square8_2p_v3", elo=1500.0)

    calls: list[str] = []

    class SelfRemovingListener:
        def on_regression(self, _event) -> None:
            calls.append("first")
            detector.remove_listener(self)

    class SecondListener:
        def on_regression(self, _event) -> None:
            calls.append("second")

    detector.add_listener(SelfRemovingListener())
    detector.add_listener(SecondListener())

    ev = detector.check_regression("square8_2p_v3", current_elo=1440.0, games_played=20)
    assert ev is not None
    assert calls == ["first", "second"]


def test_regression_detector_handles_backward_clock_skew_in_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = RegressionConfig(min_games_for_detection=10, cooldown_seconds=60.0)
    detector = RegressionDetector(config=cfg)
    detector.set_baseline("square8_2p_v4", elo=1500.0)

    now = [10_000.0]
    monkeypatch.setattr("app.training.regression_detector.time.time", lambda: now[0])

    ev1 = detector.check_regression("square8_2p_v4", current_elo=1440.0, games_played=20)
    assert ev1 is not None

    # Simulate backward wall-clock jump (e.g., NTP correction)
    now[0] = 5_000.0
    ev2 = detector.check_regression("square8_2p_v4", current_elo=1430.0, games_played=20)
    assert ev2 is not None
    assert ev2.consecutive_count == 2


def test_regression_detector_exposes_listeners_snapshot_and_caps_history() -> None:
    cfg = RegressionConfig(min_games_for_detection=1, cooldown_seconds=0.0)
    detector = RegressionDetector(config=cfg)
    detector.set_baseline("square8_2p_v5", elo=1500.0)

    listener = MagicMock()
    detector.add_listener(listener)
    assert detector.listeners == (listener,)

    # Emitting > 1000 events must remain bounded instead of leaking memory unboundedly
    for _ in range(1050):
        detector.check_regression("square8_2p_v5", current_elo=1440.0, games_played=5)
    assert len(detector._event_history) <= 1000


# ---------------------------------------------------------------------------
# UniversalAI tests (6)
# ---------------------------------------------------------------------------


def _make_universal_ai(
    value: float = 0.25,
    policy_temperature: float = 0.0,
    board_type: BoardType = BoardType.SQUARE8,
) -> UniversalAI:
    model = _DummyPolicyModel(value=value)
    loaded = SimpleNamespace(
        model=model,
        architecture=ModelArchitecture.CNN_V2,
        device=torch.device("cpu"),
    )
    return UniversalAI(
        player_number=1,
        config=AIConfig(difficulty=5, board_type=board_type),
        loaded_model=loaded,
        board_type=board_type,
        num_players=2,
        policy_temperature=policy_temperature,
    )


def test_universal_ai_validates_init_arguments() -> None:
    cfg = AIConfig(difficulty=5, board_type=BoardType.SQUARE8)
    with pytest.raises(ValueError, match="num_players"):
        UniversalAI(player_number=1, config=cfg, num_players=5)

    with pytest.raises(ValueError, match="mcts_simulations"):
        UniversalAI(player_number=1, config=cfg, mcts_simulations=0)

    with pytest.raises(ValueError, match="policy_temperature"):
        UniversalAI(player_number=1, config=cfg, policy_temperature=-0.5)

    with pytest.raises(ValueError, match="policy_temperature"):
        UniversalAI(player_number=1, config=cfg, policy_temperature=float("nan"))


def test_universal_ai_sample_move_greedy_ignores_nan_scores() -> None:
    ai = _make_universal_ai(policy_temperature=0.0)
    moves = [SimpleNamespace(id="bad_nan"), SimpleNamespace(id="good"), SimpleNamespace(id="ok")]
    chosen = ai._sample_move(moves, np.array([np.nan, 3.5, 1.0], dtype=np.float64))
    assert chosen is not None
    assert chosen.id == "good"


def test_universal_ai_sample_move_softmax_handles_pos_inf_and_nan() -> None:
    ai = _make_universal_ai(policy_temperature=1.0)
    moves = [SimpleNamespace(id="nan_m"), SimpleNamespace(id="best_inf"), SimpleNamespace(id="low")]
    for _ in range(20):
        chosen = ai._sample_move(moves, np.array([np.nan, np.inf, 1.0], dtype=np.float64))
        assert chosen is not None
        assert chosen.id == "best_inf"


def test_universal_ai_evaluate_position_falls_back_on_nan_model_output() -> None:
    ai = _make_universal_ai(value=float("nan"))
    ai._encoder = SimpleNamespace(
        encode=lambda _state: (np.zeros((4, 8, 8), dtype=np.float32), np.zeros(20, dtype=np.float32))
    )
    ai._fallback_ai.evaluate_position = MagicMock(return_value=42.0)

    val = ai.evaluate_position(SimpleNamespace(current_player=1))
    assert math.isfinite(val)
    assert val == 42.0
    ai._fallback_ai.evaluate_position.assert_called_once()


def test_universal_ai_pos_to_idx_rejects_out_of_bounds_row_col() -> None:
    ai = _make_universal_ai(board_type=BoardType.SQUARE8)
    assert ai._pos_to_idx(SimpleNamespace(row=-1, col=0)) == -1
    assert ai._pos_to_idx(SimpleNamespace(row=8, col=0)) == -1
    assert ai._pos_to_idx(SimpleNamespace(row=0, col=8)) == -1
    assert ai._pos_to_idx(SimpleNamespace(row=2, col=3)) == 19


def test_universal_ai_select_move_increments_move_count_when_model_is_none() -> None:
    cfg = AIConfig(difficulty=5, board_type=BoardType.SQUARE8)
    ai = UniversalAI(player_number=1, config=cfg, loaded_model=None)
    sentinel_move = SimpleNamespace(id="fallback-move")
    ai._fallback_ai.select_move = MagicMock(return_value=sentinel_move)

    chosen = ai.select_move(SimpleNamespace())
    assert chosen is sentinel_move
    assert ai.move_count == 1
