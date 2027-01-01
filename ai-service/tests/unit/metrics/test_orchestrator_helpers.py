"""Tests for app/metrics/orchestrator.py helper functions.

Tests cover:
- record_selfplay_batch
- record_training_run
- record_evaluation
- record_model_promotion
- record_pipeline_stage / time_pipeline_stage
- set_pipeline_state
- Queue and iteration tracking helpers
"""

from unittest.mock import patch

import pytest

from app.metrics.orchestrator import (
    CURRENT_MODEL_ELO,
    EVALUATION_DURATION,
    EVALUATION_ELO_DELTA,
    EVALUATION_GAMES_TOTAL,
    EVALUATION_WIN_RATE,
    MODEL_PROMOTION_ELO_GAIN,
    MODEL_PROMOTION_REJECTIONS,
    MODEL_PROMOTIONS_TOTAL,
    PIPELINE_EVALUATION,
    # State constants
    PIPELINE_IDLE,
    PIPELINE_PROMOTION,
    PIPELINE_SELFPLAY,
    PIPELINE_STAGE_DURATION,
    PIPELINE_STATE,
    PIPELINE_TRAINING,
    SELFPLAY_BATCH_DURATION,
    SELFPLAY_GAMES_PER_SECOND,
    SELFPLAY_GAMES_TOTAL,
    TRAINING_ACCURACY,
    TRAINING_EPOCHS_TOTAL,
    TRAINING_LOSS,
    TRAINING_RUN_DURATION,
    TRAINING_RUNS_TOTAL,
    TRAINING_SAMPLES_PROCESSED,
    get_pipeline_iterations,
    get_selfplay_queue_size,
    record_evaluation,
    record_model_promotion,
    record_pipeline_iteration,
    record_pipeline_stage,
    record_promotion_rejection,
    # Helper functions
    record_selfplay_batch,
    record_training_run,
    set_pipeline_state,
    time_pipeline_stage,
    # Queue and iteration tracking
    update_selfplay_queue_size,
)


def _metric_value(metric, *labels: str) -> float:
    return metric.labels(*labels)._value.get()


def _histogram_sum(metric, *labels: str) -> float:
    return metric.labels(*labels)._sum.get()


class TestRecordSelfplayBatch:
    """Tests for record_selfplay_batch helper."""

    def test_records_games_total(self):
        """Test that games total counter and throughput gauge are updated."""
        before = _metric_value(SELFPLAY_GAMES_TOTAL, "square8", "2", "unified_ai_loop")

        record_selfplay_batch(
            board_type="square8",
            num_players=2,
            games=100,
            duration_seconds=60.0,
        )

        assert _metric_value(SELFPLAY_GAMES_TOTAL, "square8", "2", "unified_ai_loop") == before + 100
        assert _metric_value(SELFPLAY_GAMES_PER_SECOND, "square8", "2") == pytest.approx(100 / 60.0)

    def test_records_batch_duration(self):
        """Test that batch duration histogram is observed."""
        dur_before = _histogram_sum(SELFPLAY_BATCH_DURATION, "hex7", "3")

        record_selfplay_batch(
            board_type="hex7",
            num_players=3,
            games=50,
            duration_seconds=120.0,
        )

        assert _histogram_sum(SELFPLAY_BATCH_DURATION, "hex7", "3") == pytest.approx(dur_before + 120.0)

    def test_custom_orchestrator_label(self):
        """Test using custom orchestrator label increments only that label."""
        before = _metric_value(SELFPLAY_GAMES_TOTAL, "square8", "2", "test_orchestrator")

        record_selfplay_batch(
            board_type="square8",
            num_players=2,
            games=10,
            duration_seconds=10.0,
            orchestrator="test_orchestrator",
        )

        assert _metric_value(SELFPLAY_GAMES_TOTAL, "square8", "2", "test_orchestrator") == before + 10


class TestRecordTrainingRun:
    """Tests for record_training_run helper."""

    def test_basic_training_run(self):
        """Test recording a basic training run increments runs and records duration and loss."""
        runs_before = _metric_value(TRAINING_RUNS_TOTAL, "square8", "2", "nnue")
        dur_before = _histogram_sum(TRAINING_RUN_DURATION, "square8", "2")

        record_training_run(
            board_type="square8",
            num_players=2,
            duration_seconds=3600.0,
            final_loss=0.5,
        )

        assert _metric_value(TRAINING_RUNS_TOTAL, "square8", "2", "nnue") == runs_before + 1
        assert _histogram_sum(TRAINING_RUN_DURATION, "square8", "2") == pytest.approx(dur_before + 3600.0)
        assert _metric_value(TRAINING_LOSS, "square8", "2", "final") == pytest.approx(0.5)

    def test_training_run_with_accuracy(self):
        """Test recording training run with accuracy sets TRAINING_ACCURACY."""
        record_training_run(
            board_type="hex7",
            num_players=2,
            duration_seconds=1800.0,
            final_loss=0.3,
            final_accuracy=0.85,
        )

        assert _metric_value(TRAINING_LOSS, "hex7", "2", "final") == pytest.approx(0.3)
        assert _metric_value(TRAINING_ACCURACY, "hex7", "2", "final") == pytest.approx(0.85)

    def test_training_run_with_samples(self):
        """Test recording training run increments sample counter."""
        before = _metric_value(TRAINING_SAMPLES_PROCESSED, "square8", "2")

        record_training_run(
            board_type="square8",
            num_players=2,
            duration_seconds=7200.0,
            final_loss=0.25,
            samples=100000,
        )

        assert _metric_value(TRAINING_SAMPLES_PROCESSED, "square8", "2") == before + 100000

    def test_training_run_with_epochs(self):
        """Test recording training run increments epoch counter."""
        before = _metric_value(TRAINING_EPOCHS_TOTAL, "square8", "4")

        record_training_run(
            board_type="square8",
            num_players=4,
            duration_seconds=5400.0,
            final_loss=0.4,
            epochs=10,
        )

        assert _metric_value(TRAINING_EPOCHS_TOTAL, "square8", "4") == before + 10


class TestRecordEvaluation:
    """Tests for record_evaluation helper."""

    def test_basic_evaluation(self):
        """Test recording a basic evaluation updates games, Elo delta, win rate, and duration."""
        games_before = _metric_value(EVALUATION_GAMES_TOTAL, "square8", "2", "shadow")
        dur_before = _histogram_sum(EVALUATION_DURATION, "square8", "2", "shadow")

        record_evaluation(
            board_type="square8",
            num_players=2,
            games=100,
            elo_delta=50.0,
            win_rate=0.65,
            duration_seconds=600.0,
        )

        assert _metric_value(EVALUATION_GAMES_TOTAL, "square8", "2", "shadow") == games_before + 100
        assert _metric_value(EVALUATION_ELO_DELTA, "square8", "2", "candidate") == pytest.approx(50.0)
        assert _metric_value(EVALUATION_WIN_RATE, "square8", "2", "candidate", "baseline") == pytest.approx(0.65)
        assert _histogram_sum(EVALUATION_DURATION, "square8", "2", "shadow") == pytest.approx(dur_before + 600.0)

    def test_evaluation_negative_elo(self):
        """Test recording evaluation stores negative Elo delta accurately."""
        games_before = _metric_value(EVALUATION_GAMES_TOTAL, "hex7", "2", "shadow")

        record_evaluation(
            board_type="hex7",
            num_players=2,
            games=100,
            elo_delta=-30.0,
            win_rate=0.45,
            duration_seconds=300.0,
        )

        assert _metric_value(EVALUATION_GAMES_TOTAL, "hex7", "2", "shadow") == games_before + 100
        assert _metric_value(EVALUATION_ELO_DELTA, "hex7", "2", "candidate") == pytest.approx(-30.0)
        assert _metric_value(EVALUATION_WIN_RATE, "hex7", "2", "candidate", "baseline") == pytest.approx(0.45)


class TestRecordModelPromotion:
    """Tests for record_model_promotion helper."""

    def test_basic_promotion(self):
        """Test recording a basic promotion updates counter, Elo gain, and current Elo."""
        before = _metric_value(MODEL_PROMOTIONS_TOTAL, "square8", "2", "automatic")
        gain_before = _histogram_sum(MODEL_PROMOTION_ELO_GAIN, "square8", "2")

        record_model_promotion(
            board_type="square8",
            num_players=2,
            elo_gain=100.0,
            new_elo=1600.0,
        )

        assert _metric_value(MODEL_PROMOTIONS_TOTAL, "square8", "2", "automatic") == before + 1
        assert _histogram_sum(MODEL_PROMOTION_ELO_GAIN, "square8", "2") == pytest.approx(gain_before + 100.0)
        assert _metric_value(CURRENT_MODEL_ELO, "square8", "2") == pytest.approx(1600.0)

    def test_promotion_with_promotion_type(self):
        """Test recording promotion with custom promotion type increments that label."""
        before = _metric_value(MODEL_PROMOTIONS_TOTAL, "hex7", "3", "manual")

        record_model_promotion(
            board_type="hex7",
            num_players=3,
            elo_gain=50.0,
            new_elo=1550.0,
            promotion_type="manual",
        )

        assert _metric_value(MODEL_PROMOTIONS_TOTAL, "hex7", "3", "manual") == before + 1
        assert _metric_value(CURRENT_MODEL_ELO, "hex7", "3") == pytest.approx(1550.0)


class TestRecordPromotionRejection:
    """Tests for record_promotion_rejection helper."""

    def test_basic_rejection(self):
        """Test recording a basic rejection increments rejection counter."""
        before = _metric_value(MODEL_PROMOTION_REJECTIONS, "square8", "2", "elo_insufficient")

        record_promotion_rejection(
            board_type="square8",
            num_players=2,
            reason="elo_insufficient",
        )

        assert _metric_value(MODEL_PROMOTION_REJECTIONS, "square8", "2", "elo_insufficient") == before + 1

    def test_rejection_with_details(self):
        """Test recording rejection increments each distinct reason counter."""
        reasons = [
            "elo_regression",
            "significance_failed",
            "parity_check_failed",
            "win_rate_too_low",
        ]
        before = {
            reason: _metric_value(MODEL_PROMOTION_REJECTIONS, "square8", "2", reason)
            for reason in reasons
        }

        for reason in reasons:
            record_promotion_rejection(
                board_type="square8",
                num_players=2,
                reason=reason,
            )

        for reason in reasons:
            assert (
                _metric_value(MODEL_PROMOTION_REJECTIONS, "square8", "2", reason)
                == before[reason] + 1
            )


class TestPipelineStageMetrics:
    """Tests for pipeline stage recording."""

    def test_record_pipeline_stage(self):
        """Test recording a pipeline stage observes duration in histogram."""
        dur_before = _histogram_sum(PIPELINE_STAGE_DURATION, "selfplay")

        record_pipeline_stage(
            stage="selfplay",
            duration_seconds=300.0,
        )

        assert _histogram_sum(PIPELINE_STAGE_DURATION, "selfplay") == pytest.approx(dur_before + 300.0)

    def test_record_multiple_stages(self):
        """Test recording multiple pipeline stages observes each stage independently."""
        stages = ["selfplay", "training", "evaluation", "promotion"]
        before = {stage: _histogram_sum(PIPELINE_STAGE_DURATION, stage) for stage in stages}

        for stage in stages:
            record_pipeline_stage(
                stage=stage,
                duration_seconds=100.0,
            )

        for stage in stages:
            assert _histogram_sum(PIPELINE_STAGE_DURATION, stage) == pytest.approx(before[stage] + 100.0)

    def test_time_pipeline_stage_context_manager(self):
        """Test time_pipeline_stage records elapsed monotonic duration on exit."""
        dur_before = _histogram_sum(PIPELINE_STAGE_DURATION, "test_stage")

        with patch("app.metrics.orchestrator.time.monotonic", side_effect=[100.0, 100.25]), \
             time_pipeline_stage("test_stage"):
            pass

        assert _histogram_sum(PIPELINE_STAGE_DURATION, "test_stage") == pytest.approx(dur_before + 0.25)

    def test_time_pipeline_stage_timing(self):
        """Test that time_pipeline_stage measures elapsed monotonic time accurately."""
        dur_before = _histogram_sum(PIPELINE_STAGE_DURATION, "timing_test")

        with patch("app.metrics.orchestrator.time.monotonic", side_effect=[200.0, 200.05]), \
             time_pipeline_stage("timing_test"):
            pass

        assert _histogram_sum(PIPELINE_STAGE_DURATION, "timing_test") == pytest.approx(dur_before + 0.05)


class TestSetPipelineState:
    """Tests for set_pipeline_state helper."""

    def test_set_idle(self):
        """Test setting pipeline to idle sets gauge to PIPELINE_IDLE."""
        set_pipeline_state("test_orch", PIPELINE_IDLE)
        assert _metric_value(PIPELINE_STATE, "test_orch") == PIPELINE_IDLE

    def test_set_selfplay(self):
        """Test setting pipeline to selfplay sets gauge to PIPELINE_SELFPLAY."""
        set_pipeline_state("test_orch", PIPELINE_SELFPLAY)
        assert _metric_value(PIPELINE_STATE, "test_orch") == PIPELINE_SELFPLAY

    def test_set_training(self):
        """Test setting pipeline to training sets gauge to PIPELINE_TRAINING."""
        set_pipeline_state("test_orch", PIPELINE_TRAINING)
        assert _metric_value(PIPELINE_STATE, "test_orch") == PIPELINE_TRAINING

    def test_set_evaluation(self):
        """Test setting pipeline to evaluation sets gauge to PIPELINE_EVALUATION."""
        set_pipeline_state("test_orch", PIPELINE_EVALUATION)
        assert _metric_value(PIPELINE_STATE, "test_orch") == PIPELINE_EVALUATION

    def test_set_promotion(self):
        """Test setting pipeline to promotion sets gauge to PIPELINE_PROMOTION."""
        set_pipeline_state("test_orch", PIPELINE_PROMOTION)
        assert _metric_value(PIPELINE_STATE, "test_orch") == PIPELINE_PROMOTION


class TestStateConstants:
    """Tests for pipeline state constants."""

    def test_state_values(self):
        """Test state constants have expected values."""
        assert PIPELINE_IDLE == 0
        assert PIPELINE_SELFPLAY == 1
        assert PIPELINE_TRAINING == 2
        assert PIPELINE_EVALUATION == 3
        assert PIPELINE_PROMOTION == 4


class TestQueueSizeTracking:
    """Tests for selfplay queue size tracking."""

    def test_update_queue_size(self):
        """Test updating queue size."""
        update_selfplay_queue_size(10)

        # Should be able to get it back
        size = get_selfplay_queue_size()
        assert size == 10.0

    def test_update_queue_size_zero(self):
        """Test setting queue size to zero."""
        update_selfplay_queue_size(0)

        size = get_selfplay_queue_size()
        assert size == 0.0

    def test_update_queue_size_with_orchestrator(self):
        """Test setting queue size with custom orchestrator."""
        update_selfplay_queue_size(5, orchestrator="test_orch")

        size = get_selfplay_queue_size(orchestrator="test_orch")
        assert size == 5.0


class TestPipelineIterationTracking:
    """Tests for pipeline iteration tracking."""

    def test_record_iteration(self):
        """Test recording a pipeline iteration."""
        initial = get_pipeline_iterations()

        record_pipeline_iteration()

        after = get_pipeline_iterations()
        assert after == initial + 1

    def test_record_multiple_iterations(self):
        """Test recording multiple iterations."""
        initial = get_pipeline_iterations()

        for _ in range(5):
            record_pipeline_iteration()

        after = get_pipeline_iterations()
        assert after == initial + 5

    def test_iteration_with_orchestrator(self):
        """Test iteration tracking with custom orchestrator."""
        initial = get_pipeline_iterations(orchestrator="test_iter_orch")

        record_pipeline_iteration(orchestrator="test_iter_orch")

        after = get_pipeline_iterations(orchestrator="test_iter_orch")
        assert after == initial + 1
