"""Focused parity and edge-case tests for exception_integration & nnue_quality_metrics."""

from __future__ import annotations

import functools
import logging
import sqlite3
import warnings
from unittest.mock import patch

import numpy as np
import pytest

from app.errors import FatalError
from app.training.exception_integration import (
    CheckpointError,
    EvaluationError,
    TrainingError,
    TrainingErrorAggregator,
    TrainingRetryPolicies,
    checkpoint_error_context,
    evaluation_error_context,
    safe_checkpoint_save,
    safe_training_step,
    training_error_context,
)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from app.training.nnue_quality_metrics import (
        NNUEQualityMetrics,
        PhaseConfig,
        analyze_dataset_quality,
    )


# ---------------------------------------------------------------------------
# exception_integration.py tests
# ---------------------------------------------------------------------------


def test_safe_wrappers_reraise_fatal_error():
    def fatal_step():
        raise FatalError("unrecoverable corruption")

    with pytest.raises(FatalError, match="unrecoverable corruption"):
        safe_training_step(fatal_step, default=-1, log_errors=False)

    with pytest.raises(FatalError, match="unrecoverable corruption"):
        safe_checkpoint_save(fatal_step, log_errors=False)


def test_safe_wrappers_handle_callables_without_dunder_name():
    def boom(tag: str) -> None:
        raise RuntimeError(f"out of memory in {tag}")

    partial_step = functools.partial(boom, "batch-1")
    assert safe_training_step(partial_step, default="fallback", log_errors=True) == "fallback"

    class CallableSaver:
        def __call__(self) -> None:
            raise OSError("disk full")

    assert safe_checkpoint_save(CallableSaver(), log_errors=True) is False


def test_retry_policies_accept_list_of_exceptions_and_jitter():
    calls = 0

    with patch("time.sleep") as mock_sleep:
        @TrainingRetryPolicies.checkpoint_save(exceptions=[OSError, CheckpointError])
        def flaky():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise CheckpointError("transient io")
            return "ok"

        assert flaky() == "ok"
        assert calls == 2
        assert mock_sleep.call_count == 1


def test_training_error_aggregator_validation_and_fatal_abort():
    with pytest.raises(ValueError, match="max_errors_before_abort"):
        TrainingErrorAggregator("epoch", max_errors_before_abort=0)

    agg = TrainingErrorAggregator("epoch", max_errors_before_abort=10)
    agg.add(FatalError("corrupt model"))
    assert agg.has_fatal_error() is True
    assert agg.should_abort() is True


def test_training_error_context_normalizes_and_validates_log_level(caplog):
    with (
        caplog.at_level(logging.WARNING, logger="app.training.exception_integration"),
        training_error_context("step", reraise=False, log_level="WARNING"),
    ):
        raise ValueError("uppercase level")
    assert any(
        r.levelno == logging.WARNING and "uppercase level" in r.message
        for r in caplog.records
    )

    caplog.clear()
    # "level" is a non-callable int attribute on logging.Logger
    with (
        caplog.at_level(logging.ERROR, logger="app.training.exception_integration"),
        training_error_context("step", reraise=False, log_level="level"),
    ):
        raise ValueError("non-callable attr")
    assert any(
        r.levelno == logging.ERROR and "non-callable attr" in r.message
        for r in caplog.records
    )


def test_error_contexts_preserve_fatal_and_avoid_double_wrapping():
    with pytest.raises(FatalError, match="stop now"), checkpoint_error_context("/tmp/a.pt", reraise=False):
        raise FatalError("stop now")

    with pytest.raises(FatalError, match="eval fatal"), evaluation_error_context("hex8_2p", reraise=False):
        raise FatalError("eval fatal")

    orig_ckpt = CheckpointError("inner ckpt err")
    with pytest.raises(CheckpointError) as exc_ckpt, checkpoint_error_context("/tmp/a.pt", reraise=True):
        raise orig_ckpt
    assert exc_ckpt.value is orig_ckpt

    orig_eval = EvaluationError("inner eval err")
    with pytest.raises(EvaluationError) as exc_eval, evaluation_error_context("hex8_2p", reraise=True):
        raise orig_eval
    assert exc_eval.value is orig_eval

    orig_train = TrainingError("inner train err")
    with pytest.raises(TrainingError) as exc_train, training_error_context("epoch", reraise=True):
        raise orig_train
    assert exc_train.value is orig_train


# ---------------------------------------------------------------------------
# nnue_quality_metrics.py tests
# ---------------------------------------------------------------------------


def test_calibration_error_includes_exact_plus_one_predictions():
    metrics = NNUEQualityMetrics()
    preds = np.ones(20, dtype=np.float64)
    targets = -np.ones(20, dtype=np.float64)
    metrics.update(preds, targets)
    report = metrics.compute()
    assert report.calibration_error == pytest.approx(1.0)


def test_update_validates_lengths_and_accepts_python_lists():
    metrics = NNUEQualityMetrics()
    metrics.update([0.8, -0.7], [1.0, -1.0], [10, 90])
    report = metrics.compute()
    assert report.total_samples == 2
    assert report.overall_accuracy == pytest.approx(1.0)

    with pytest.raises(ValueError, match="length"):
        metrics.update([0.1, 0.2], [1.0])

    with pytest.raises(ValueError, match="move_numbers"):
        metrics.update([0.1, 0.2], [1.0, -1.0], move_numbers=[5])

    with pytest.raises(ValueError, match="losses"):
        metrics.update([0.1, 0.2], [1.0, -1.0], losses=[0.5])


def test_sign_accuracy_and_compute_ignore_non_finite_samples():
    metrics = NNUEQualityMetrics()
    preds = np.array([0.8, 0.0, float("nan"), 0.5, float("inf")])
    targets = np.array([1.0, float("nan"), 1.0, -1.0, 1.0])
    moves = np.array([10, 10, 10, 50, 90])
    metrics.update(preds, targets, moves)

    report = metrics.compute()
    # Only indices 0 (0.8 vs 1.0, correct) and 3 (0.5 vs -1.0, wrong) are finite
    assert report.total_samples == 2
    assert report.overall_accuracy == pytest.approx(0.5)
    assert np.isfinite(report.overall_loss)
    assert np.isfinite(report.early_loss)
    assert np.isfinite(report.calibration_error)


def test_phase_config_validation_and_default_late_move_number():
    with pytest.raises(ValueError, match="early_end"):
        PhaseConfig(early_end=-1, mid_end=80)
    with pytest.raises(ValueError, match="mid_end"):
        PhaseConfig(early_end=80, mid_end=40)

    cfg = PhaseConfig(early_end=50, mid_end=150)
    metrics = NNUEQualityMetrics(phase_config=cfg)
    metrics.update(np.array([0.6, -0.6]), np.array([1.0, -1.0]))
    report = metrics.compute()
    assert report.late_count == 2
    assert report.mid_count == 0
    assert report.early_count == 0


def test_report_to_dict_includes_value_histogram_and_summary_uses_phase_config():
    cfg = PhaseConfig(early_end=25, mid_end=60)
    metrics = NNUEQualityMetrics(phase_config=cfg)
    metrics.update(
        np.array([0.8, -0.7, 0.1]),
        np.array([1.0, -1.0, 0.0]),
        np.array([10, 35, 75]),
    )
    report = metrics.compute()
    d = report.to_dict()
    assert d["value_histogram"] == {"wins": 1, "losses": 1, "draws": 1}

    summary = report.summary_string()
    assert "(0-24)" in summary
    assert "(25-59)" in summary
    assert "(60+)" in summary


def test_analyze_dataset_quality_handles_empty_db_and_closes_connection(tmp_path):
    db_file = tmp_path / "empty_games.db"
    conn = sqlite3.connect(db_file)
    try:
        conn.execute(
            "CREATE TABLE games (game_id TEXT, game_status TEXT, winner INTEGER, "
            "board_type TEXT, num_players INTEGER, total_moves INTEGER)"
        )
        conn.execute(
            "CREATE TABLE game_state_snapshots (game_id TEXT, move_number INTEGER)"
        )
        conn.commit()
    finally:
        conn.close()

    closed_flags: list[bool] = []
    real_connect = sqlite3.connect

    class TrackingConnection:
        def __init__(self, inner):
            self._inner = inner

        def cursor(self):
            return self._inner.cursor()

        def close(self):
            closed_flags.append(True)
            return self._inner.close()

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

    with patch("sqlite3.connect", side_effect=lambda *a, **kw: TrackingConnection(real_connect(*a, **kw))):
        result = analyze_dataset_quality(str(db_file), board_type="square8", num_players=2)

    assert result["total_snapshots"] == 0
    assert result["phase_distribution"] == {"early": 0, "mid": 0, "late": 0}
    assert result["phase_percentages"] == {"early": 0.0, "mid": 0.0, "late": 0.0}
    assert result["quality_warnings"] == ["No training samples found"]
    assert closed_flags == [True]
