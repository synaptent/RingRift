"""Regression tests for TrainingAnomalyDetector, TrainingLossAnomalyHandler, and encoder_registry."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from app.models import BoardType
from app.training.anomaly_detection import (
    TrainingAnomalyDetector,
    TrainingLossAnomalyHandler,
)
from app.training.encoder_registry import (
    EncoderVersionError,
    detect_model_version_from_channels,
    get_encoder_config,
    get_encoder_for_model,
)

# ---------------------------------------------------------------------------
# anomaly_detection tests (6)
# ---------------------------------------------------------------------------


def test_anomaly_detector_validates_init_parameters() -> None:
    with pytest.raises(ValueError, match="loss_spike_threshold"):
        TrainingAnomalyDetector(loss_spike_threshold=0.0)

    with pytest.raises(ValueError, match="gradient_norm_threshold"):
        TrainingAnomalyDetector(gradient_norm_threshold=float("nan"))

    with pytest.raises(ValueError, match="loss_window_size"):
        TrainingAnomalyDetector(loss_window_size=0)

    with pytest.raises(ValueError, match="max_consecutive_anomalies"):
        TrainingAnomalyDetector(max_consecutive_anomalies=0)


def test_anomaly_detector_sets_is_halted_true_on_halt_on_nan_spike_and_grad() -> None:
    d_nan = TrainingAnomalyDetector(halt_on_nan=True, adaptive_thresholds=False)
    with pytest.raises(RuntimeError, match="NaN"):
        d_nan.check_loss(float("nan"), step=1)
    assert d_nan.is_halted is True

    d_grad = TrainingAnomalyDetector(
        gradient_norm_threshold=5.0,
        halt_on_gradient_explosion=True,
        adaptive_thresholds=False,
    )
    with pytest.raises(RuntimeError, match="Gradient explosion"):
        d_grad.check_gradient_norm(10.0, step=2)
    assert d_grad.is_halted is True


def test_anomaly_detector_caps_event_history_with_max_events() -> None:
    detector = TrainingAnomalyDetector(
        halt_on_nan=False,
        max_consecutive_anomalies=2000,
        adaptive_thresholds=False,
    )
    for step in range(1050):
        detector.check_loss(float("nan"), step=step)
    assert detector.total_anomalies == 1050
    assert len(detector.get_events()) <= 1000


def test_loss_anomaly_handler_validates_init_params() -> None:
    with pytest.raises(ValueError, match="anomaly_threshold"):
        TrainingLossAnomalyHandler("hex8_2p", anomaly_threshold=-1.0)

    with pytest.raises(ValueError, match="cooldown_seconds"):
        TrainingLossAnomalyHandler("hex8_2p", cooldown_seconds=float("nan"))


def test_loss_anomaly_handler_tolerates_none_loss_and_backward_clock_skew(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handler = TrainingLossAnomalyHandler("hex8_2p", cooldown_seconds=60.0)
    now = [10_000.0]
    monkeypatch.setattr("app.training.anomaly_detection.time.time", lambda: now[0])

    # None / string loss values in event payload must not crash formatting with TypeError
    handler._handle_anomaly({"loss": None, "average_loss": "bad", "epoch": 3})
    assert handler.get_stats()["anomaly_count"] == 1
    assert handler.get_stats()["last_trigger_time"] == 10_000.0

    # Backward wall-clock jump must not lock out future triggers in cooldown
    now[0] = 5_000.0
    handler._handle_anomaly({"loss": 2.5, "average_loss": 1.0, "epoch": 4})
    assert handler.get_stats()["anomaly_count"] == 2
    assert handler.get_stats()["last_trigger_time"] == 5_000.0


def test_anomaly_detector_rejects_negative_loss_spike_setter() -> None:
    detector = TrainingAnomalyDetector(adaptive_thresholds=False)
    with pytest.raises(ValueError, match="loss_spike_threshold"):
        detector.loss_spike_threshold = -2.0
    with pytest.raises(ValueError, match="gradient_norm_threshold"):
        detector.gradient_norm_threshold = float("inf")


# ---------------------------------------------------------------------------
# encoder_registry tests (6)
# ---------------------------------------------------------------------------


def test_get_encoder_config_preserves_metadata_on_custom_history_length() -> None:
    cfg = get_encoder_config("HEX8", "v5-heavy-large", history_length=5)
    assert cfg.in_channels == 16 * 6
    assert cfg.requires_heuristics is True
    assert cfg.min_heuristic_features == 49
    assert cfg.encoder_version == "5.2"


def test_get_encoder_config_rejects_negative_history_length_and_normalizes_whitespace() -> None:
    with pytest.raises(ValueError, match="history_length"):
        get_encoder_config("square8", "v2", history_length=-1)

    cfg = get_encoder_config("  square8  ", "  V2  ")
    assert cfg.encoder_type == "square"
    assert cfg.in_channels == 56


def test_detect_model_version_from_channels_square_v5_heavy() -> None:
    assert (
        detect_model_version_from_channels(
            56,
            "square8",
            has_heuristic_metadata=True,
        )
        == "v5-heavy"
    )
    assert detect_model_version_from_channels(56, "square8") == "v2"


def test_get_encoder_for_model_handles_uppercase_board_type_and_corrupt_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_ckpt = tmp_path / "corrupt.pth"
    torch.save(["not", "a", "dict"], bad_ckpt)
    with pytest.raises(EncoderVersionError, match=r"mapping|dict"):
        get_encoder_for_model(bad_ckpt)

    good_ckpt = tmp_path / "square8_v2.pth"
    torch.save(
        {
            "_versioning_metadata": {
                "config": {
                    "board_type": "SQUARE8",
                    "in_channels": 56,
                    "feature_version": 1,
                }
            }
        },
        good_ckpt,
    )

    captured: dict[str, object] = {}

    def fake_get_encoder(board_type, version, feature_version):
        captured["board_type"] = board_type
        captured["version"] = version
        captured["feature_version"] = feature_version
        return SimpleNamespace(tag="ok")

    monkeypatch.setattr("app.training.encoding.get_encoder_for_board_type", fake_get_encoder)
    enc = get_encoder_for_model(good_ckpt)
    assert enc.tag == "ok"
    assert captured["board_type"] == BoardType.SQUARE8
    assert captured["version"] == "v2"


def test_get_encoder_for_model_accepts_uppercase_board_type_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt = tmp_path / "model.pth"
    torch.save({"_versioning_metadata": {"config": {"in_channels": 40}}}, ckpt)

    captured: dict[str, object] = {}

    def fake_get_encoder(board_type, version, feature_version):
        captured["board_type"] = board_type
        captured["version"] = version
        return SimpleNamespace(tag="hex8-v2")

    monkeypatch.setattr("app.training.encoding.get_encoder_for_board_type", fake_get_encoder)
    enc = get_encoder_for_model(ckpt, board_type="HEX8")
    assert enc.tag == "hex8-v2"
    assert captured["board_type"] == BoardType.HEX8
    assert captured["version"] == "v2"


def test_get_encoder_config_returns_defensive_board_types_copy() -> None:
    cfg1 = get_encoder_config("HEX8", "v2", history_length=4)
    cfg1.board_types.append("MUTATED")
    cfg2 = get_encoder_config("HEX8", "v2")
    assert "MUTATED" not in cfg2.board_types
