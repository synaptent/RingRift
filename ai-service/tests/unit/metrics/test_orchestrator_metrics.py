"""Tests for metrics/orchestrator (Prometheus metrics for pipeline).

Tests cover:
- Metric definitions exist
- Helper functions for recording metrics
- Pipeline state constants
"""

from unittest.mock import patch

import pytest


def _counter_value(metric, *labels: str) -> float:
    child = metric.labels(*labels) if labels else metric
    return child._value.get()


def _histogram_sum(metric, *labels: str) -> float:
    child = metric.labels(*labels) if labels else metric
    return child._sum.get()

# =============================================================================
# Test Metric Definitions
# =============================================================================

class TestSelfplayMetrics:
    """Tests for selfplay metric definitions."""

    def test_selfplay_games_total_exists(self):
        """Test SELFPLAY_GAMES_TOTAL metric exists."""
        from app.metrics.orchestrator import SELFPLAY_GAMES_TOTAL
        assert SELFPLAY_GAMES_TOTAL is not None

    def test_selfplay_games_per_second_exists(self):
        """Test SELFPLAY_GAMES_PER_SECOND metric exists."""
        from app.metrics.orchestrator import SELFPLAY_GAMES_PER_SECOND
        assert SELFPLAY_GAMES_PER_SECOND is not None

    def test_selfplay_batch_duration_exists(self):
        """Test SELFPLAY_BATCH_DURATION metric exists."""
        from app.metrics.orchestrator import SELFPLAY_BATCH_DURATION
        assert SELFPLAY_BATCH_DURATION is not None

    def test_selfplay_errors_total_exists(self):
        """Test SELFPLAY_ERRORS_TOTAL metric exists."""
        from app.metrics.orchestrator import SELFPLAY_ERRORS_TOTAL
        assert SELFPLAY_ERRORS_TOTAL is not None

    def test_selfplay_queue_size_exists(self):
        """Test SELFPLAY_QUEUE_SIZE metric exists."""
        from app.metrics.orchestrator import SELFPLAY_QUEUE_SIZE
        assert SELFPLAY_QUEUE_SIZE is not None


class TestTrainingMetrics:
    """Tests for training metric definitions."""

    def test_training_runs_total_exists(self):
        """Test TRAINING_RUNS_TOTAL metric exists."""
        from app.metrics.orchestrator import TRAINING_RUNS_TOTAL
        assert TRAINING_RUNS_TOTAL is not None

    def test_training_run_duration_exists(self):
        """Test TRAINING_RUN_DURATION metric exists."""
        from app.metrics.orchestrator import TRAINING_RUN_DURATION
        assert TRAINING_RUN_DURATION is not None

    def test_training_loss_exists(self):
        """Test TRAINING_LOSS metric exists."""
        from app.metrics.orchestrator import TRAINING_LOSS
        assert TRAINING_LOSS is not None

    def test_training_accuracy_exists(self):
        """Test TRAINING_ACCURACY metric exists."""
        from app.metrics.orchestrator import TRAINING_ACCURACY
        assert TRAINING_ACCURACY is not None

    def test_training_samples_processed_exists(self):
        """Test TRAINING_SAMPLES_PROCESSED metric exists."""
        from app.metrics.orchestrator import TRAINING_SAMPLES_PROCESSED
        assert TRAINING_SAMPLES_PROCESSED is not None


class TestEvaluationMetrics:
    """Tests for evaluation metric definitions."""

    def test_evaluation_games_total_exists(self):
        """Test EVALUATION_GAMES_TOTAL metric exists."""
        from app.metrics.orchestrator import EVALUATION_GAMES_TOTAL
        assert EVALUATION_GAMES_TOTAL is not None

    def test_evaluation_elo_delta_exists(self):
        """Test EVALUATION_ELO_DELTA metric exists."""
        from app.metrics.orchestrator import EVALUATION_ELO_DELTA
        assert EVALUATION_ELO_DELTA is not None

    def test_evaluation_win_rate_exists(self):
        """Test EVALUATION_WIN_RATE metric exists."""
        from app.metrics.orchestrator import EVALUATION_WIN_RATE
        assert EVALUATION_WIN_RATE is not None


class TestModelPromotionMetrics:
    """Tests for model promotion metric definitions."""

    def test_model_promotions_total_exists(self):
        """Test MODEL_PROMOTIONS_TOTAL metric exists."""
        from app.metrics.orchestrator import MODEL_PROMOTIONS_TOTAL
        assert MODEL_PROMOTIONS_TOTAL is not None

    def test_model_promotion_elo_gain_exists(self):
        """Test MODEL_PROMOTION_ELO_GAIN metric exists."""
        from app.metrics.orchestrator import MODEL_PROMOTION_ELO_GAIN
        assert MODEL_PROMOTION_ELO_GAIN is not None

    def test_current_model_elo_exists(self):
        """Test CURRENT_MODEL_ELO metric exists."""
        from app.metrics.orchestrator import CURRENT_MODEL_ELO
        assert CURRENT_MODEL_ELO is not None


class TestPipelineMetrics:
    """Tests for pipeline metric definitions."""

    def test_pipeline_stage_duration_exists(self):
        """Test PIPELINE_STAGE_DURATION metric exists."""
        from app.metrics.orchestrator import PIPELINE_STAGE_DURATION
        assert PIPELINE_STAGE_DURATION is not None

    def test_pipeline_iterations_total_exists(self):
        """Test PIPELINE_ITERATIONS_TOTAL metric exists."""
        from app.metrics.orchestrator import PIPELINE_ITERATIONS_TOTAL
        assert PIPELINE_ITERATIONS_TOTAL is not None

    def test_pipeline_state_exists(self):
        """Test PIPELINE_STATE metric exists."""
        from app.metrics.orchestrator import PIPELINE_STATE
        assert PIPELINE_STATE is not None


class TestSyncMetrics:
    """Tests for sync metric definitions."""

    def test_data_sync_duration_exists(self):
        """Test DATA_SYNC_DURATION metric exists."""
        from app.metrics.orchestrator import DATA_SYNC_DURATION
        assert DATA_SYNC_DURATION is not None

    def test_data_sync_games_exists(self):
        """Test DATA_SYNC_GAMES metric exists."""
        from app.metrics.orchestrator import DATA_SYNC_GAMES
        assert DATA_SYNC_GAMES is not None

    def test_model_sync_duration_exists(self):
        """Test MODEL_SYNC_DURATION metric exists."""
        from app.metrics.orchestrator import MODEL_SYNC_DURATION
        assert MODEL_SYNC_DURATION is not None

    def test_sync_coordinator_ops_exists(self):
        """Test SYNC_COORDINATOR_OPS metric exists."""
        from app.metrics.orchestrator import SYNC_COORDINATOR_OPS
        assert SYNC_COORDINATOR_OPS is not None


class TestQualityMetrics:
    """Tests for training data quality metrics."""

    def test_training_data_quality_score_exists(self):
        """Test TRAINING_DATA_QUALITY_SCORE metric exists."""
        from app.metrics.orchestrator import TRAINING_DATA_QUALITY_SCORE
        assert TRAINING_DATA_QUALITY_SCORE is not None

    def test_training_data_high_quality_count_exists(self):
        """Test TRAINING_DATA_HIGH_QUALITY_COUNT metric exists."""
        from app.metrics.orchestrator import TRAINING_DATA_HIGH_QUALITY_COUNT
        assert TRAINING_DATA_HIGH_QUALITY_COUNT is not None


# =============================================================================
# Test Helper Functions
# =============================================================================

class TestRecordSelfplayBatch:
    """Tests for record_selfplay_batch function."""

    def test_record_selfplay_batch(self):
        """Test recording selfplay batch metrics updates counter, rate gauge, and duration."""
        from app.metrics.orchestrator import (
            SELFPLAY_BATCH_DURATION,
            SELFPLAY_ERRORS_TOTAL,
            SELFPLAY_GAMES_PER_SECOND,
            SELFPLAY_GAMES_TOTAL,
            record_selfplay_batch,
        )

        games_before = _counter_value(SELFPLAY_GAMES_TOTAL, "square8", "2", "unified_ai_loop")
        errors_before = _counter_value(SELFPLAY_ERRORS_TOTAL, "square8", "2", "batch_error")
        dur_before = _histogram_sum(SELFPLAY_BATCH_DURATION, "square8", "2")

        record_selfplay_batch(
            board_type="square8",
            num_players=2,
            games=100,
            duration_seconds=60.5,
            errors=0,
        )

        assert _counter_value(SELFPLAY_GAMES_TOTAL, "square8", "2", "unified_ai_loop") == games_before + 100
        assert _counter_value(SELFPLAY_ERRORS_TOTAL, "square8", "2", "batch_error") == errors_before
        assert _histogram_sum(SELFPLAY_BATCH_DURATION, "square8", "2") == pytest.approx(dur_before + 60.5)
        assert _counter_value(SELFPLAY_GAMES_PER_SECOND, "square8", "2") == pytest.approx(100 / 60.5)

    def test_record_selfplay_batch_with_errors(self):
        """Test recording selfplay batch increments both games and batch errors."""
        from app.metrics.orchestrator import (
            SELFPLAY_ERRORS_TOTAL,
            SELFPLAY_GAMES_TOTAL,
            record_selfplay_batch,
        )

        games_before = _counter_value(SELFPLAY_GAMES_TOTAL, "hex6", "3", "unified_ai_loop")
        errors_before = _counter_value(SELFPLAY_ERRORS_TOTAL, "hex6", "3", "batch_error")

        record_selfplay_batch(
            board_type="hex6",
            num_players=3,
            games=50,
            duration_seconds=30.0,
            errors=5,
        )

        assert _counter_value(SELFPLAY_GAMES_TOTAL, "hex6", "3", "unified_ai_loop") == games_before + 50
        assert _counter_value(SELFPLAY_ERRORS_TOTAL, "hex6", "3", "batch_error") == errors_before + 5

    def test_record_selfplay_batch_zero_duration(self):
        """Test recording batch with zero duration increments games without dividing by zero."""
        from app.metrics.orchestrator import (
            SELFPLAY_GAMES_PER_SECOND,
            SELFPLAY_GAMES_TOTAL,
            record_selfplay_batch,
        )

        SELFPLAY_GAMES_PER_SECOND.labels("square8", "2").set(4.25)
        games_before = _counter_value(SELFPLAY_GAMES_TOTAL, "square8", "2", "unified_ai_loop")

        record_selfplay_batch(
            board_type="square8",
            num_players=2,
            games=10,
            duration_seconds=0,
        )

        assert _counter_value(SELFPLAY_GAMES_TOTAL, "square8", "2", "unified_ai_loop") == games_before + 10
        # Zero duration leaves throughput gauge untouched rather than setting inf/nan
        assert _counter_value(SELFPLAY_GAMES_PER_SECOND, "square8", "2") == pytest.approx(4.25)


class TestRecordTrainingRun:
    """Tests for record_training_run function."""

    def test_record_training_run(self):
        """Test recording training run metrics updates runs, duration, loss, accuracy, and samples."""
        from app.metrics.orchestrator import (
            TRAINING_ACCURACY,
            TRAINING_LOSS,
            TRAINING_RUN_DURATION,
            TRAINING_RUNS_TOTAL,
            TRAINING_SAMPLES_PROCESSED,
            record_training_run,
        )

        runs_before = _counter_value(TRAINING_RUNS_TOTAL, "square8", "2", "nnue")
        samples_before = _counter_value(TRAINING_SAMPLES_PROCESSED, "square8", "2")
        dur_before = _histogram_sum(TRAINING_RUN_DURATION, "square8", "2")

        record_training_run(
            board_type="square8",
            num_players=2,
            duration_seconds=3600,
            final_loss=0.25,
            final_accuracy=0.85,
            samples=10000,
        )

        assert _counter_value(TRAINING_RUNS_TOTAL, "square8", "2", "nnue") == runs_before + 1
        assert _counter_value(TRAINING_SAMPLES_PROCESSED, "square8", "2") == samples_before + 10000
        assert _histogram_sum(TRAINING_RUN_DURATION, "square8", "2") == pytest.approx(dur_before + 3600)
        assert _counter_value(TRAINING_LOSS, "square8", "2", "final") == pytest.approx(0.25)
        assert _counter_value(TRAINING_ACCURACY, "square8", "2", "final") == pytest.approx(0.85)

    def test_record_training_run_minimal(self):
        """Test recording training run with minimal fields leaves accuracy unchanged."""
        from app.metrics.orchestrator import (
            TRAINING_ACCURACY,
            TRAINING_LOSS,
            TRAINING_RUNS_TOTAL,
            record_training_run,
        )

        TRAINING_ACCURACY.labels("square8", "2", "final").set(0.77)
        runs_before = _counter_value(TRAINING_RUNS_TOTAL, "square8", "2", "nnue")

        record_training_run(
            board_type="square8",
            num_players=2,
            duration_seconds=1800,
            final_loss=0.30,
        )

        assert _counter_value(TRAINING_RUNS_TOTAL, "square8", "2", "nnue") == runs_before + 1
        assert _counter_value(TRAINING_LOSS, "square8", "2", "final") == pytest.approx(0.30)
        assert _counter_value(TRAINING_ACCURACY, "square8", "2", "final") == pytest.approx(0.77)


class TestRecordEvaluation:
    """Tests for record_evaluation function."""

    def test_record_evaluation(self):
        """Test recording evaluation metrics updates games, Elo delta, win rate, and duration."""
        from app.metrics.orchestrator import (
            EVALUATION_DURATION,
            EVALUATION_ELO_DELTA,
            EVALUATION_GAMES_TOTAL,
            EVALUATION_WIN_RATE,
            record_evaluation,
        )

        games_before = _counter_value(EVALUATION_GAMES_TOTAL, "square8", "2", "shadow")
        dur_before = _histogram_sum(EVALUATION_DURATION, "square8", "2", "shadow")

        record_evaluation(
            board_type="square8",
            num_players=2,
            games=100,
            elo_delta=30.0,
            win_rate=0.58,
            duration_seconds=300,
        )

        assert _counter_value(EVALUATION_GAMES_TOTAL, "square8", "2", "shadow") == games_before + 100
        assert _counter_value(EVALUATION_ELO_DELTA, "square8", "2", "candidate") == pytest.approx(30.0)
        assert _counter_value(EVALUATION_WIN_RATE, "square8", "2", "candidate", "baseline") == pytest.approx(0.58)
        assert _histogram_sum(EVALUATION_DURATION, "square8", "2", "shadow") == pytest.approx(dur_before + 300)

    def test_record_evaluation_minimal(self):
        """Test recording evaluation with minimal fields updates games and Elo delta."""
        from app.metrics.orchestrator import (
            EVALUATION_DURATION,
            EVALUATION_ELO_DELTA,
            EVALUATION_GAMES_TOTAL,
            record_evaluation,
        )

        games_before = _counter_value(EVALUATION_GAMES_TOTAL, "hex6", "3", "shadow")
        dur_before = _histogram_sum(EVALUATION_DURATION, "hex6", "3", "shadow")

        record_evaluation(
            board_type="hex6",
            num_players=3,
            games=50,
            elo_delta=15.0,
        )

        assert _counter_value(EVALUATION_GAMES_TOTAL, "hex6", "3", "shadow") == games_before + 50
        assert _counter_value(EVALUATION_ELO_DELTA, "hex6", "3", "candidate") == pytest.approx(15.0)
        assert _histogram_sum(EVALUATION_DURATION, "hex6", "3", "shadow") == pytest.approx(dur_before)


class TestRecordModelPromotion:
    """Tests for record_model_promotion function."""

    def test_record_model_promotion(self):
        """Test recording model promotion metrics updates counter, Elo gain, and current Elo."""
        from app.metrics.orchestrator import (
            CURRENT_MODEL_ELO,
            MODEL_PROMOTION_ELO_GAIN,
            MODEL_PROMOTIONS_TOTAL,
            record_model_promotion,
        )

        promos_before = _counter_value(MODEL_PROMOTIONS_TOTAL, "square8", "2", "automatic")
        gain_before = _histogram_sum(MODEL_PROMOTION_ELO_GAIN, "square8", "2")

        record_model_promotion(
            board_type="square8",
            num_players=2,
            elo_gain=25.0,
            new_elo=1625.0,
        )

        assert _counter_value(MODEL_PROMOTIONS_TOTAL, "square8", "2", "automatic") == promos_before + 1
        assert _histogram_sum(MODEL_PROMOTION_ELO_GAIN, "square8", "2") == pytest.approx(gain_before + 25.0)
        assert _counter_value(CURRENT_MODEL_ELO, "square8", "2") == pytest.approx(1625.0)

    def test_record_promotion_rejection(self):
        """Test recording promotion rejection increments the rejection counter."""
        from app.metrics.orchestrator import (
            MODEL_PROMOTION_REJECTIONS,
            record_promotion_rejection,
        )

        before = _counter_value(MODEL_PROMOTION_REJECTIONS, "square8", "2", "insufficient_elo_gain")

        record_promotion_rejection(
            board_type="square8",
            num_players=2,
            reason="insufficient_elo_gain",
        )

        assert _counter_value(MODEL_PROMOTION_REJECTIONS, "square8", "2", "insufficient_elo_gain") == before + 1


class TestRecordPipelineStage:
    """Tests for record_pipeline_stage function."""

    def test_record_pipeline_stage_success(self):
        """Test recording successful pipeline stage observes duration without incrementing errors."""
        from app.metrics.orchestrator import (
            PIPELINE_ERRORS_TOTAL,
            PIPELINE_STAGE_DURATION,
            record_pipeline_stage,
        )

        dur_before = _histogram_sum(PIPELINE_STAGE_DURATION, "selfplay")
        err_before = _counter_value(PIPELINE_ERRORS_TOTAL, "selfplay", "unknown")

        record_pipeline_stage(
            stage="selfplay",
            duration_seconds=300,
            success=True,
        )

        assert _histogram_sum(PIPELINE_STAGE_DURATION, "selfplay") == pytest.approx(dur_before + 300)
        assert _counter_value(PIPELINE_ERRORS_TOTAL, "selfplay", "unknown") == err_before

    def test_record_pipeline_stage_failure(self):
        """Test recording failed pipeline stage observes duration and increments error counter."""
        from app.metrics.orchestrator import (
            PIPELINE_ERRORS_TOTAL,
            PIPELINE_STAGE_DURATION,
            record_pipeline_stage,
        )

        dur_before = _histogram_sum(PIPELINE_STAGE_DURATION, "training")
        err_before = _counter_value(PIPELINE_ERRORS_TOTAL, "training", "OutOfMemoryError")

        record_pipeline_stage(
            stage="training",
            duration_seconds=100,
            success=False,
            error_type="OutOfMemoryError",
        )

        assert _histogram_sum(PIPELINE_STAGE_DURATION, "training") == pytest.approx(dur_before + 100)
        assert _counter_value(PIPELINE_ERRORS_TOTAL, "training", "OutOfMemoryError") == err_before + 1


class TestRecordDataSync:
    """Tests for record_data_sync function."""

    def test_record_data_sync_success(self):
        """Test recording successful data sync increments games and observes duration."""
        from app.metrics.orchestrator import (
            DATA_SYNC_DURATION,
            DATA_SYNC_ERRORS,
            DATA_SYNC_GAMES,
            record_data_sync,
        )

        games_before = _counter_value(DATA_SYNC_GAMES, "gh200-a", "h100-1")
        dur_before = _histogram_sum(DATA_SYNC_DURATION, "gh200-a", "h100-1")
        err_before = _counter_value(DATA_SYNC_ERRORS, "gh200-a", "h100-1", "unknown")

        record_data_sync(
            source="gh200-a",
            destination="h100-1",
            games=500,
            duration_seconds=30,
            success=True,
        )

        assert _counter_value(DATA_SYNC_GAMES, "gh200-a", "h100-1") == games_before + 500
        assert _histogram_sum(DATA_SYNC_DURATION, "gh200-a", "h100-1") == pytest.approx(dur_before + 30)
        assert _counter_value(DATA_SYNC_ERRORS, "gh200-a", "h100-1", "unknown") == err_before

    def test_record_data_sync_failure(self):
        """Test recording failed data sync increments error counter and leaves games unchanged."""
        from app.metrics.orchestrator import (
            DATA_SYNC_DURATION,
            DATA_SYNC_ERRORS,
            DATA_SYNC_GAMES,
            record_data_sync,
        )

        games_before = _counter_value(DATA_SYNC_GAMES, "gh200-a", "h100-1")
        dur_before = _histogram_sum(DATA_SYNC_DURATION, "gh200-a", "h100-1")
        err_before = _counter_value(DATA_SYNC_ERRORS, "gh200-a", "h100-1", "ConnectionError")

        record_data_sync(
            source="gh200-a",
            destination="h100-1",
            games=0,
            duration_seconds=5,
            success=False,
            error_type="ConnectionError",
        )

        assert _counter_value(DATA_SYNC_GAMES, "gh200-a", "h100-1") == games_before
        assert _histogram_sum(DATA_SYNC_DURATION, "gh200-a", "h100-1") == pytest.approx(dur_before + 5)
        assert _counter_value(DATA_SYNC_ERRORS, "gh200-a", "h100-1", "ConnectionError") == err_before + 1


class TestRecordModelSync:
    """Tests for record_model_sync function."""

    def test_record_model_sync(self):
        """Test recording model sync increments total counter and observes duration."""
        from app.metrics.orchestrator import (
            MODEL_SYNC_DURATION,
            MODEL_SYNC_TOTAL,
            record_model_sync,
        )

        total_before = _counter_value(MODEL_SYNC_TOTAL, "nnue", "push")
        dur_before = _histogram_sum(MODEL_SYNC_DURATION, "nnue")

        record_model_sync(
            model_type="nnue",
            duration_seconds=15.5,
            direction="push",
        )

        assert _counter_value(MODEL_SYNC_TOTAL, "nnue", "push") == total_before + 1
        assert _histogram_sum(MODEL_SYNC_DURATION, "nnue") == pytest.approx(dur_before + 15.5)


class TestRecordSyncCoordinatorOp:
    """Tests for record_sync_coordinator_op function."""

    def test_record_sync_coordinator_op(self):
        """Test recording sync coordinator operation updates ops, files, bytes, and duration."""
        from app.metrics.orchestrator import (
            SYNC_COORDINATOR_BYTES,
            SYNC_COORDINATOR_DURATION,
            SYNC_COORDINATOR_FILES,
            SYNC_COORDINATOR_OPS,
            record_sync_coordinator_op,
        )

        ops_before = _counter_value(SYNC_COORDINATOR_OPS, "games", "aria2")
        files_before = _counter_value(SYNC_COORDINATOR_FILES, "games", "aria2")
        bytes_before = _counter_value(SYNC_COORDINATOR_BYTES, "games", "aria2", "download")
        dur_before = _histogram_sum(SYNC_COORDINATOR_DURATION, "games", "aria2")

        record_sync_coordinator_op(
            category="games",
            transport="aria2",
            files_synced=10,
            bytes_transferred=1024 * 1024,
            duration_seconds=5.0,
            success=True,
        )

        assert _counter_value(SYNC_COORDINATOR_OPS, "games", "aria2") == ops_before + 1
        assert _counter_value(SYNC_COORDINATOR_FILES, "games", "aria2") == files_before + 10
        assert _counter_value(SYNC_COORDINATOR_BYTES, "games", "aria2", "download") == bytes_before + (1024 * 1024)
        assert _histogram_sum(SYNC_COORDINATOR_DURATION, "games", "aria2") == pytest.approx(dur_before + 5.0)


# =============================================================================
# Test Pipeline State
# =============================================================================

class TestPipelineState:
    """Tests for pipeline state functions and constants."""

    def test_pipeline_state_constants(self):
        """Test pipeline state constants exist."""
        from app.metrics.orchestrator import (
            PIPELINE_EVALUATION,
            PIPELINE_IDLE,
            PIPELINE_PROMOTION,
            PIPELINE_SELFPLAY,
            PIPELINE_TRAINING,
        )

        assert PIPELINE_IDLE == 0
        assert PIPELINE_SELFPLAY == 1
        assert PIPELINE_TRAINING == 2
        assert PIPELINE_EVALUATION == 3
        assert PIPELINE_PROMOTION == 4

    def test_set_pipeline_state(self):
        """Test set_pipeline_state updates the PIPELINE_STATE gauge."""
        from app.metrics.orchestrator import (
            PIPELINE_STATE,
            PIPELINE_TRAINING,
            set_pipeline_state,
        )

        set_pipeline_state("unified_ai_loop", PIPELINE_TRAINING)

        assert _counter_value(PIPELINE_STATE, "unified_ai_loop") == PIPELINE_TRAINING


class TestTimePipelineStage:
    """Tests for time_pipeline_stage context manager."""

    def test_time_pipeline_stage_success(self):
        """Test timing successful pipeline stage records success and non-negative duration."""
        from app.metrics.orchestrator import time_pipeline_stage

        with (
            patch("app.metrics.orchestrator.record_pipeline_stage") as mock_record,
            time_pipeline_stage("test_stage"),
        ):
            pass

        mock_record.assert_called_once()
        stage, duration, success, error_type = mock_record.call_args.args
        assert stage == "test_stage"
        assert duration >= 0.0
        assert success is True
        assert error_type is None

    def test_time_pipeline_stage_failure(self):
        """Test timing failed pipeline stage records failure and exception class name."""
        from app.metrics.orchestrator import time_pipeline_stage

        with (
            patch("app.metrics.orchestrator.record_pipeline_stage") as mock_record,
            pytest.raises(ValueError),
            time_pipeline_stage("test_stage"),
        ):
            raise ValueError("Test error")

        mock_record.assert_called_once()
        stage, duration, success, error_type = mock_record.call_args.args
        assert stage == "test_stage"
        assert duration >= 0.0
        assert success is False
        assert error_type == "ValueError"


# =============================================================================
# Test Queue/Iteration Tracking
# =============================================================================

class TestQueueTracking:
    """Tests for queue and iteration tracking."""

    def test_update_selfplay_queue_size(self):
        """Test updating selfplay queue size sets the gauge value."""
        from app.metrics.orchestrator import (
            SELFPLAY_QUEUE_SIZE,
            update_selfplay_queue_size,
        )

        update_selfplay_queue_size(queue_size=10)

        assert _counter_value(SELFPLAY_QUEUE_SIZE, "unified_ai_loop") == 10.0

    def test_record_pipeline_iteration(self):
        """Test recording pipeline iteration increments the counter."""
        from app.metrics.orchestrator import (
            PIPELINE_ITERATIONS_TOTAL,
            record_pipeline_iteration,
        )

        before = _counter_value(PIPELINE_ITERATIONS_TOTAL, "unified_ai_loop")

        record_pipeline_iteration()

        assert _counter_value(PIPELINE_ITERATIONS_TOTAL, "unified_ai_loop") == before + 1

    def test_get_selfplay_queue_size(self):
        """Test getting selfplay queue size returns the updated gauge value."""
        from app.metrics.orchestrator import (
            get_selfplay_queue_size,
            update_selfplay_queue_size,
        )

        update_selfplay_queue_size(5)
        size = get_selfplay_queue_size()
        assert size == 5.0


# =============================================================================
# Test Quality Metrics Functions
# =============================================================================

class TestQualityMetricsFunctions:
    """Tests for training data quality metric functions."""

    def test_record_training_data_quality(self):
        """Test recording training data quality metrics sets all quality, Elo, and count gauges."""
        from app.metrics.orchestrator import (
            TRAINING_DATA_DECISIVE_RATIO,
            TRAINING_DATA_ELO,
            TRAINING_DATA_GAMES_TOTAL,
            TRAINING_DATA_HIGH_QUALITY_COUNT,
            TRAINING_DATA_QUALITY_SCORE,
            record_training_data_quality,
        )

        record_training_data_quality(
            board_type="square8",
            num_players=2,
            avg_quality=0.75,
            min_quality=0.3,
            max_quality=0.95,
            high_quality_count=500,
            total_games=1000,
            avg_elo=1550.0,
            decisive_ratio=0.65,
        )

        assert _counter_value(TRAINING_DATA_QUALITY_SCORE, "square8", "2", "avg") == pytest.approx(0.75)
        assert _counter_value(TRAINING_DATA_QUALITY_SCORE, "square8", "2", "min") == pytest.approx(0.3)
        assert _counter_value(TRAINING_DATA_QUALITY_SCORE, "square8", "2", "max") == pytest.approx(0.95)
        assert _counter_value(TRAINING_DATA_HIGH_QUALITY_COUNT, "square8", "2") == 500.0
        assert _counter_value(TRAINING_DATA_GAMES_TOTAL, "square8", "2") == 1000.0
        assert _counter_value(TRAINING_DATA_ELO, "square8", "2", "avg") == pytest.approx(1550.0)
        assert _counter_value(TRAINING_DATA_DECISIVE_RATIO, "square8", "2") == pytest.approx(0.65)

    def test_update_quality_bridge_status(self):
        """Test updating quality bridge status sets all four bridge gauges."""
        from app.metrics.orchestrator import (
            QUALITY_BRIDGE_STATUS,
            update_quality_bridge_status,
        )

        update_quality_bridge_status(
            quality_lookup_size=1000,
            elo_lookup_size=800,
            refresh_age_seconds=60.0,
            avg_quality=0.72,
        )

        assert _counter_value(QUALITY_BRIDGE_STATUS, "quality_lookup_size") == 1000.0
        assert _counter_value(QUALITY_BRIDGE_STATUS, "elo_lookup_size") == 800.0
        assert _counter_value(QUALITY_BRIDGE_STATUS, "refresh_age_seconds") == pytest.approx(60.0)
        assert _counter_value(QUALITY_BRIDGE_STATUS, "avg_quality") == pytest.approx(0.72)

    def test_record_high_quality_sync(self):
        """Test recording high quality sync increments transport counter."""
        from app.metrics.orchestrator import (
            QUALITY_SYNC_STATS,
            record_high_quality_sync,
        )

        before = _counter_value(QUALITY_SYNC_STATS, "aria2")

        record_high_quality_sync(games_synced=50, transport="aria2")

        assert _counter_value(QUALITY_SYNC_STATS, "aria2") == before + 50

    def test_update_data_server_status(self):
        """Test updating data server status toggles gauge between 1 and 0."""
        from app.metrics.orchestrator import (
            DATA_SERVER_STATUS,
            update_data_server_status,
        )

        update_data_server_status(port=6800, running=True)
        assert _counter_value(DATA_SERVER_STATUS, "6800") == 1.0

        update_data_server_status(port=6800, running=False)
        assert _counter_value(DATA_SERVER_STATUS, "6800") == 0.0

    def test_update_sync_sources_count(self):
        """Test updating sync sources count sets the unlabeled gauge."""
        from app.metrics.orchestrator import (
            SYNC_SOURCES_DISCOVERED,
            update_sync_sources_count,
        )

        update_sync_sources_count(count=3)

        assert _counter_value(SYNC_SOURCES_DISCOVERED) == 3.0

    def test_record_nfs_skip(self):
        """Test recording NFS skip increments the category counter."""
        from app.metrics.orchestrator import (
            SYNC_NFS_SKIP,
            record_nfs_skip,
        )

        before = _counter_value(SYNC_NFS_SKIP, "games")

        record_nfs_skip(category="games")

        assert _counter_value(SYNC_NFS_SKIP, "games") == before + 1


# =============================================================================
# Integration Tests
# =============================================================================

class TestMetricsIntegration:
    """Integration tests for orchestrator metrics."""

    def test_all_record_functions_callable(self):
        """Test all record functions are callable."""
        from app.metrics import orchestrator

        assert callable(orchestrator.record_selfplay_batch)
        assert callable(orchestrator.record_training_run)
        assert callable(orchestrator.record_evaluation)
        assert callable(orchestrator.record_model_promotion)
        assert callable(orchestrator.record_pipeline_stage)
        assert callable(orchestrator.record_data_sync)
        assert callable(orchestrator.record_model_sync)

    def test_full_pipeline_metrics_flow(self):
        """Test recording metrics across a full pipeline transitions state and updates counters."""
        from app.metrics.orchestrator import (
            CURRENT_MODEL_ELO,
            EVALUATION_GAMES_TOTAL,
            MODEL_PROMOTIONS_TOTAL,
            PIPELINE_EVALUATION,
            PIPELINE_IDLE,
            PIPELINE_PROMOTION,
            PIPELINE_SELFPLAY,
            PIPELINE_STATE,
            PIPELINE_TRAINING,
            SELFPLAY_GAMES_TOTAL,
            TRAINING_RUNS_TOTAL,
            record_evaluation,
            record_model_promotion,
            record_selfplay_batch,
            record_training_run,
            set_pipeline_state,
        )

        sp_before = _counter_value(SELFPLAY_GAMES_TOTAL, "square8", "2", "unified_ai_loop")
        tr_before = _counter_value(TRAINING_RUNS_TOTAL, "square8", "2", "nnue")
        ev_before = _counter_value(EVALUATION_GAMES_TOTAL, "square8", "2", "shadow")
        pr_before = _counter_value(MODEL_PROMOTIONS_TOTAL, "square8", "2", "automatic")

        # Selfplay
        set_pipeline_state("test", PIPELINE_SELFPLAY)
        assert _counter_value(PIPELINE_STATE, "test") == PIPELINE_SELFPLAY
        record_selfplay_batch("square8", 2, 100, 60.0)

        # Training
        set_pipeline_state("test", PIPELINE_TRAINING)
        assert _counter_value(PIPELINE_STATE, "test") == PIPELINE_TRAINING
        record_training_run("square8", 2, 3600, 0.25)

        # Evaluation
        set_pipeline_state("test", PIPELINE_EVALUATION)
        assert _counter_value(PIPELINE_STATE, "test") == PIPELINE_EVALUATION
        record_evaluation("square8", 2, 100, 30.0)

        # Promotion
        set_pipeline_state("test", PIPELINE_PROMOTION)
        assert _counter_value(PIPELINE_STATE, "test") == PIPELINE_PROMOTION
        record_model_promotion("square8", 2, 30.0, 1630.0)

        # Idle
        set_pipeline_state("test", PIPELINE_IDLE)
        assert _counter_value(PIPELINE_STATE, "test") == PIPELINE_IDLE

        assert _counter_value(SELFPLAY_GAMES_TOTAL, "square8", "2", "unified_ai_loop") == sp_before + 100
        assert _counter_value(TRAINING_RUNS_TOTAL, "square8", "2", "nnue") == tr_before + 1
        assert _counter_value(EVALUATION_GAMES_TOTAL, "square8", "2", "shadow") == ev_before + 100
        assert _counter_value(MODEL_PROMOTIONS_TOTAL, "square8", "2", "automatic") == pr_before + 1
        assert _counter_value(CURRENT_MODEL_ELO, "square8", "2") == pytest.approx(1630.0)
