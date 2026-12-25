"""Regression tests for uncertainty_calibration and metrics_integration."""

from __future__ import annotations

import math

import pytest

from app.training import metrics_integration as mi
from app.training.metrics_integration import TrainingMetrics, time_training_epoch
from app.training.uncertainty_calibration import (
    CalibrationSample,
    compute_calibration_metrics,
    find_optimal_temperature,
    run_calibration_study,
    run_temperature_calibration,
)

# ---------------------------------------------------------------------------
# uncertainty_calibration tests (6)
# ---------------------------------------------------------------------------


def test_compute_calibration_metrics_handles_small_sample_count_without_nan() -> None:
    samples = [
        CalibrationSample(0.5, 0.25, 1.0, 0, 0),
        CalibrationSample(-0.2, 0.16, -1.0, 1, 0),
        CalibrationSample(0.8, 0.09, 1.0, 2, 0),
    ]
    metrics = compute_calibration_metrics(samples)
    assert metrics.num_samples == 3
    assert math.isfinite(metrics.calibration_error)
    assert len(metrics.uncertainty_bins) == 3
    for std_dev, var, err in metrics.uncertainty_bins:
        assert math.isfinite(std_dev)
        assert math.isfinite(var)
        assert math.isfinite(err)


def test_compute_calibration_metrics_clamps_negative_variance_without_nan() -> None:
    samples = [
        CalibrationSample(0.2, -0.05, 1.0, i, 0) for i in range(12)
    ]
    metrics = compute_calibration_metrics(samples)
    assert math.isfinite(metrics.calibration_error)
    assert math.isfinite(metrics.coverage_1_sigma)
    for std_dev, _var, err in metrics.uncertainty_bins:
        assert math.isfinite(std_dev)
        assert math.isfinite(err)


def test_compute_calibration_metrics_rejects_non_finite_samples() -> None:
    samples = [
        CalibrationSample(float("nan"), 0.1, 1.0, 0, 0),
        CalibrationSample(0.5, 0.2, 1.0, 1, 0),
    ]
    with pytest.raises(ValueError, match="finite"):
        compute_calibration_metrics(samples)


def test_find_optimal_temperature_validates_samples_and_temperatures() -> None:
    with pytest.raises(ValueError, match="No samples"):
        find_optimal_temperature([])

    sample = [CalibrationSample(0.5, 0.25, 1.0, 0, 0)]
    with pytest.raises(ValueError, match="temperatures"):
        find_optimal_temperature(sample, temperatures=[])
    with pytest.raises(ValueError, match="temperatures"):
        find_optimal_temperature(sample, temperatures=[1.0, -2.0])
    with pytest.raises(ValueError, match="temperatures"):
        find_optimal_temperature(sample, temperatures=[float("nan")])


def test_run_calibration_study_validates_num_games() -> None:
    with pytest.raises(ValueError, match="num_games"):
        run_calibration_study(num_games=0)


def test_run_temperature_calibration_rejects_unknown_opponent_type() -> None:
    with pytest.raises(ValueError, match=r"opponent_type|Unknown opponent"):
        run_temperature_calibration(num_games=1, opponent_type="invalid_bot")


# ---------------------------------------------------------------------------
# metrics_integration tests (6)
# ---------------------------------------------------------------------------


def _capture_publishers(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[tuple]]:
    calls: dict[str, list[tuple]] = {"counter": [], "gauge": [], "histogram": []}
    monkeypatch.setattr(
        mi,
        "publish_counter",
        lambda name, val=1, **labels: calls["counter"].append((name, val, labels)),
    )
    monkeypatch.setattr(
        mi,
        "publish_gauge",
        lambda name, val, **labels: calls["gauge"].append((name, val, labels)),
    )
    monkeypatch.setattr(
        mi,
        "publish_histogram",
        lambda name, val, **labels: calls["histogram"].append((name, val, labels)),
    )
    return calls


def test_training_metrics_skips_non_finite_gauges_counters_and_histograms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _capture_publishers(monkeypatch)

    TrainingMetrics.step(
        config_key="hex8_2p",
        step=1,
        loss=float("nan"),
        learning_rate=float("inf"),
        samples_per_second=float("nan"),
    )
    TrainingMetrics.evaluation(
        config_key="hex8_2p",
        elo=float("nan"),
        win_rate=float("inf"),
        duration_seconds=float("nan"),
    )
    TrainingMetrics.elo_update("hex8_2p", float("nan"), float("-inf"))

    assert all(math.isfinite(val) for _, val, _ in calls["gauge"])
    assert all(math.isfinite(val) for _, val, _ in calls["counter"])
    assert all(math.isfinite(val) for _, val, _ in calls["histogram"])
    gauge_names = [name for name, _, _ in calls["gauge"]]
    assert "training_loss" not in gauge_names
    assert "model_elo" not in gauge_names
    assert "eval_win_rate" not in gauge_names


def test_training_metrics_rejects_negative_counters_and_latencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _capture_publishers(monkeypatch)

    TrainingMetrics.selfplay("hex8_2p", games_generated=-5, duration_seconds=2.0)
    TrainingMetrics.data_load("hex8_2p", batch_size=-16, duration_seconds=-1.0)
    TrainingMetrics.inference_latency(-0.25, model_name="m1")

    assert calls["counter"] == []
    assert all(val >= 0 for _, val, _ in calls["histogram"])
    assert "inference_latency_seconds" not in [n for n, _, _ in calls["histogram"]]


def test_training_metrics_buffer_status_publishes_zero_games_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _capture_publishers(monkeypatch)

    TrainingMetrics.buffer_status("hex8_2p", buffer_size=0, games_count=0)
    gauge_map = {name: val for name, val, _ in calls["gauge"]}
    assert gauge_map.get("data_buffer_size") == 0
    assert gauge_map.get("games_in_buffer") == 0


def test_training_metrics_clamps_epoch_progress_and_win_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _capture_publishers(monkeypatch)

    TrainingMetrics.epoch("hex8_2p", epoch=15, total_epochs=10, train_loss=0.2)
    TrainingMetrics.epoch("hex8_2p", epoch=-2, total_epochs=10, train_loss=0.3)
    TrainingMetrics.evaluation("hex8_2p", elo=1500.0, win_rate=1.5)
    TrainingMetrics.evaluation("hex8_2p", elo=1500.0, win_rate=-0.2)

    progress_vals = [val for name, val, _ in calls["gauge"] if name == "training_epoch_progress"]
    win_rate_vals = [val for name, val, _ in calls["gauge"] if name == "eval_win_rate"]
    assert progress_vals == [1.0, 0.0]
    assert win_rate_vals == [1.0, 0.0]


def test_training_metrics_canonical_labels_override_extra_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _capture_publishers(monkeypatch)

    TrainingMetrics.step("hex8_2p", step=1, loss=0.5, config="spoofed")
    TrainingMetrics.promotion("hex8_2p", from_state="a", to_state="b", config="spoofed", to_state_extra="ok")
    TrainingMetrics.inference_latency(0.1, model_name="canonical_model", model="spoofed")

    assert calls["counter"][0][2]["config"] == "hex8_2p"
    assert calls["counter"][1][2]["config"] == "hex8_2p"
    assert calls["histogram"][0][2]["model"] == "canonical_model"


def test_time_training_epoch_immune_to_backward_wall_clock_jump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _capture_publishers(monkeypatch)
    wall = iter([2000.0, 1500.0])
    monkeypatch.setattr("app.training.metrics_integration.time.time", lambda: next(wall))

    with time_training_epoch("hex8_2p", epoch=1):
        pass

    assert len(calls["histogram"]) == 1
    _name, duration, labels = calls["histogram"][0]
    assert duration >= 0.0
    assert labels["config"] == "hex8_2p"
