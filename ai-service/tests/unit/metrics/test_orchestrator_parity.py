"""Regression tests for app.metrics.orchestrator.

Covers:
- Negative counter increments guarded against ValueError crashes
- NaN/Inf protection across Counters, Gauges, and Histograms
- Subnormal duration protection against +Inf selfplay throughput
- Monotonic clock usage and BaseException (KeyboardInterrupt/CancelledError) tracking
  in time_pipeline_stage and time_event_handler
- Default 'unknown' error_type when success=False and error_type is omitted
- SyncCoordinator byte direction ('upload' vs 'download') support
- QualityBridge and DataManifest collectors: None-field coercion, RuntimeError safety,
  and guaranteed DataManifest.close() resource cleanup
- quality_scores histogram skipping None/NaN elements
- Range clamping on P2P, GPU, and count gauges
"""

from __future__ import annotations

import asyncio
import math
from unittest.mock import MagicMock, patch

import pytest

from app.metrics.orchestrator import (
    CURRENT_MODEL_ELO,
    DATA_SYNC_ERRORS,
    EVALUATION_ELO_DELTA,
    EVENT_HANDLER_DURATION,
    EVENT_HANDLER_ERRORS,
    EVENT_QUEUE_SIZE,
    GPU_MEMORY_USED_GB,
    GPU_UTILIZATION_PERCENT,
    P2P_PACKET_LOSS_RATE,
    P2P_PEER_COUNT,
    P2P_RTT_SECONDS,
    P2P_TRANSPORT_HEALTH,
    PIPELINE_ERRORS_TOTAL,
    PIPELINE_STAGE_DURATION,
    SELFPLAY_GAMES_PER_SECOND,
    STARVED_CONFIG_COUNT,
    SYNC_COORDINATOR_BYTES,
    SYNC_COORDINATOR_ERRORS,
    SYNC_SOURCES_DISCOVERED,
    TRAINING_ACTIVE_COUNT,
    TRAINING_DATA_HIGH_QUALITY_COUNT,
    TRAINING_DATA_QUALITY_HISTOGRAM,
    TRAINING_LOSS,
    TRAINING_QUEUE_DEPTH,
    collect_quality_metrics_from_bridge,
    collect_quality_metrics_from_manifest,
    get_selfplay_queue_size,
    record_data_sync,
    record_evaluation,
    record_gpu_metrics,
    record_high_quality_sync,
    record_model_promotion,
    record_p2p_packet_loss,
    record_p2p_rtt,
    record_p2p_transport_health,
    record_pipeline_stage,
    record_selfplay_batch,
    record_sync_coordinator_op,
    record_training_data_quality,
    record_training_run,
    time_event_handler,
    time_pipeline_stage,
    update_event_queue_size,
    update_p2p_peer_counts,
    update_selfplay_queue_size,
    update_starved_config_count,
    update_sync_sources_count,
    update_training_counts,
)


class TestMetricsOrchestratorParity:
    """Parity and correctness regressions for app.metrics.orchestrator."""

    def test_negative_counter_increments_do_not_crash(self) -> None:
        """Negative counter amounts must be safely ignored instead of crashing with ValueError."""
        before_bytes = SYNC_COORDINATOR_BYTES.labels("games", "aria2", "download")._value.get()

        record_selfplay_batch("parity_neg", 2, games=-5, duration_seconds=10.0, errors=-1)
        record_evaluation("parity_neg", 2, games=-3, elo_delta=10.0)
        record_data_sync("src_neg", "dst_neg", games=-2, duration_seconds=1.0)
        record_sync_coordinator_op(
            "games", "aria2", files_synced=-1, bytes_transferred=-100, duration_seconds=1.0
        )
        record_high_quality_sync(games_synced=-4, transport="aria2_neg")

        after_bytes = SYNC_COORDINATOR_BYTES.labels("games", "aria2", "download")._value.get()
        assert after_bytes == before_bytes

    def test_nan_and_inf_never_poison_gauges_or_histograms(self) -> None:
        """NaN/Inf inputs must be ignored so Prometheus gauges and histograms never become NaN."""
        record_training_run("parity_nan", 2, duration_seconds=10.0, final_loss=0.4)
        record_training_run(
            "parity_nan",
            2,
            duration_seconds=float("nan"),
            final_loss=float("nan"),
            final_accuracy=float("inf"),
        )
        assert TRAINING_LOSS.labels("parity_nan", "2", "final")._value.get() == pytest.approx(0.4)

        record_evaluation("parity_nan", 2, games=5, elo_delta=25.0, candidate_model="c_nan")
        record_evaluation("parity_nan", 2, games=5, elo_delta=float("nan"), candidate_model="c_nan")
        assert EVALUATION_ELO_DELTA.labels("parity_nan", "2", "c_nan")._value.get() == pytest.approx(25.0)

        record_model_promotion("parity_nan", 2, elo_gain=20.0, new_elo=1600.0)
        record_model_promotion("parity_nan", 2, elo_gain=float("nan"), new_elo=float("nan"))
        assert CURRENT_MODEL_ELO.labels("parity_nan", "2")._value.get() == pytest.approx(1600.0)

    def test_selfplay_batch_subnormal_duration_does_not_set_inf_rate(self) -> None:
        """Tiny subnormal duration must not set SELFPLAY_GAMES_PER_SECOND to +inf."""
        record_selfplay_batch("parity_sub", 2, games=10, duration_seconds=2.0)
        record_selfplay_batch("parity_sub", 2, games=100, duration_seconds=1e-320)
        rate = SELFPLAY_GAMES_PER_SECOND.labels("parity_sub", "2")._value.get()
        assert math.isfinite(rate)
        assert rate == pytest.approx(5.0)

    def test_time_pipeline_stage_uses_monotonic_and_tracks_base_exception(self) -> None:
        """time_pipeline_stage must use monotonic time and record KeyboardInterrupt failures."""
        stage = "parity_stage_mono"
        sum_before = PIPELINE_STAGE_DURATION.labels(stage)._sum.get()
        err_before = PIPELINE_ERRORS_TOTAL.labels(stage, "KeyboardInterrupt")._value.get()

        # Simulate wall clock jumping backwards by 1000s while monotonic advances +0.25s
        wall_times = iter([2000.0, 1000.0])
        mono_times = iter([100.0, 100.25])
        with (
            patch("app.metrics.orchestrator.time.time", side_effect=lambda: next(wall_times)),
            patch("app.metrics.orchestrator.time.monotonic", side_effect=lambda: next(mono_times)),
            pytest.raises(KeyboardInterrupt),
            time_pipeline_stage(stage),
        ):
            raise KeyboardInterrupt("stop")

        assert PIPELINE_STAGE_DURATION.labels(stage)._sum.get() - sum_before == pytest.approx(0.25)
        assert PIPELINE_ERRORS_TOTAL.labels(stage, "KeyboardInterrupt")._value.get() == err_before + 1.0

    def test_time_event_handler_uses_monotonic_and_tracks_cancelled_error(self) -> None:
        """time_event_handler must use monotonic time and record asyncio.CancelledError."""
        ev = "PARITY_EV_MONO"
        handler = "ParityHandler"
        sum_before = EVENT_HANDLER_DURATION.labels(ev, handler)._sum.get()
        err_before = EVENT_HANDLER_ERRORS.labels(ev, handler, "CancelledError")._value.get()

        wall_times = iter([5000.0, 4000.0])
        mono_times = iter([50.0, 50.5])
        with (
            patch("app.metrics.orchestrator.time.time", side_effect=lambda: next(wall_times)),
            patch("app.metrics.orchestrator.time.monotonic", side_effect=lambda: next(mono_times)),
            pytest.raises(asyncio.CancelledError),
            time_event_handler(ev, handler),
        ):
            raise asyncio.CancelledError()

        assert EVENT_HANDLER_DURATION.labels(ev, handler)._sum.get() - sum_before == pytest.approx(0.5)
        assert EVENT_HANDLER_ERRORS.labels(ev, handler, "CancelledError")._value.get() == err_before + 1.0

    def test_failure_helpers_increment_error_counter_when_error_type_omitted(self) -> None:
        """success=False with error_type=None must increment error counters under 'unknown'."""
        p_before = PIPELINE_ERRORS_TOTAL.labels("parity_fail_stage", "unknown")._value.get()
        record_pipeline_stage("parity_fail_stage", 1.0, success=False)
        assert PIPELINE_ERRORS_TOTAL.labels("parity_fail_stage", "unknown")._value.get() == p_before + 1.0

        d_before = DATA_SYNC_ERRORS.labels("s_fail", "d_fail", "unknown")._value.get()
        record_data_sync("s_fail", "d_fail", games=0, duration_seconds=1.0, success=False)
        assert DATA_SYNC_ERRORS.labels("s_fail", "d_fail", "unknown")._value.get() == d_before + 1.0

        sc_before = SYNC_COORDINATOR_ERRORS.labels("games", "ssh", "unknown")._value.get()
        record_sync_coordinator_op("games", "ssh", 0, 0, 1.0, success=False)
        assert SYNC_COORDINATOR_ERRORS.labels("games", "ssh", "unknown")._value.get() == sc_before + 1.0

    def test_record_sync_coordinator_op_supports_direction_param(self) -> None:
        """record_sync_coordinator_op must support direction='upload' for transferred bytes."""
        before = SYNC_COORDINATOR_BYTES.labels("models", "ssh", "upload")._value.get()
        record_sync_coordinator_op(
            category="models",
            transport="ssh",
            files_synced=1,
            bytes_transferred=2048,
            duration_seconds=0.5,
            direction="upload",
        )
        assert SYNC_COORDINATOR_BYTES.labels("models", "ssh", "upload")._value.get() == before + 2048.0

    def test_collect_quality_metrics_from_bridge_handles_none_fields_and_runtime_error(
        self,
    ) -> None:
        """Bridge collector must coerce None fields cleanly and catch RuntimeError without crashing."""
        fake_bridge = MagicMock()
        fake_bridge.get_status.return_value = {
            "quality_lookup_size": None,
            "elo_lookup_size": 50,
            "last_refresh_age_seconds": None,
            "avg_quality_score": 0.8,
        }
        with patch("app.training.quality_bridge.get_quality_bridge", return_value=fake_bridge):
            assert collect_quality_metrics_from_bridge() is True

        fake_bridge.get_status.side_effect = RuntimeError("bridge unavailable")
        with patch("app.training.quality_bridge.get_quality_bridge", return_value=fake_bridge):
            assert collect_quality_metrics_from_bridge() is False

    def test_collect_quality_metrics_from_manifest_closes_handle_and_handles_none_stats(
        self,
    ) -> None:
        """Manifest collector must close DataManifest in finally and coerce None stats safely."""
        fake_manifest = MagicMock()
        fake_manifest.get_quality_distribution.return_value = {
            "avg_quality_score": None,
            "min_quality_score": None,
            "max_quality_score": None,
            "high_quality_count": 42,
            "total_games": 100,
            "avg_player_elo": None,
            "decisive_rate": None,
        }
        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("app.distributed.unified_manifest.DataManifest", return_value=fake_manifest),
        ):
            assert collect_quality_metrics_from_manifest("parity_manifest", 2) is True

        fake_manifest.close.assert_called_once()
        assert TRAINING_DATA_HIGH_QUALITY_COUNT.labels("parity_manifest", "2")._value.get() == 42.0

        # Also verify close() runs when get_quality_distribution raises
        fake_manifest2 = MagicMock()
        fake_manifest2.get_quality_distribution.side_effect = RuntimeError("db error")
        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("app.distributed.unified_manifest.DataManifest", return_value=fake_manifest2),
        ):
            assert collect_quality_metrics_from_manifest("parity_manifest", 2) is False
        fake_manifest2.close.assert_called_once()

    def test_record_training_data_quality_skips_nan_and_none_scores_in_histogram(self) -> None:
        """quality_scores with None/NaN entries must not crash or poison histogram _sum."""
        bt = "parity_q_hist"
        count_before = TRAINING_DATA_QUALITY_HISTOGRAM.labels(bt, "2")._sum.get()
        record_training_data_quality(
            board_type=bt,
            num_players=2,
            avg_quality=0.6,
            quality_scores=[0.4, float("nan"), None, 0.8],
        )
        sum_after = TRAINING_DATA_QUALITY_HISTOGRAM.labels(bt, "2")._sum.get()
        assert math.isfinite(sum_after)
        assert sum_after - count_before == pytest.approx(1.2)

    def test_p2p_and_gpu_metrics_clamp_ranges_and_skip_nan(self) -> None:
        """P2P rates/health/RTT and GPU utilization/memory must clamp bounds and ignore NaN."""
        record_p2p_packet_loss("peer_clamp", 1.8)
        assert P2P_PACKET_LOSS_RATE.labels("peer_clamp")._value.get() == 1.0
        record_p2p_packet_loss("peer_clamp", float("nan"))
        assert P2P_PACKET_LOSS_RATE.labels("peer_clamp")._value.get() == 1.0

        record_p2p_transport_health("peer_clamp", "ssh", -0.5)
        assert P2P_TRANSPORT_HEALTH.labels("peer_clamp", "ssh")._value.get() == 0.0

        record_p2p_rtt("peer_clamp", "ssh", -1.5)
        assert P2P_RTT_SECONDS.labels("peer_clamp", "ssh")._value.get() == 0.0

        record_gpu_metrics("node_clamp", 0, utilization_percent=150.0, memory_used_gb=-2.0)
        assert GPU_UTILIZATION_PERCENT.labels("node_clamp", "0")._value.get() == 100.0
        assert GPU_MEMORY_USED_GB.labels("node_clamp", "0")._value.get() == 0.0

    def test_count_gauges_clamp_negative_counts_to_zero(self) -> None:
        """Negative count gauges must be clamped to 0."""
        update_selfplay_queue_size(-5, orchestrator="orch_neg_clamp")
        assert get_selfplay_queue_size("orch_neg_clamp") == 0.0

        update_sync_sources_count(-3)
        assert SYNC_SOURCES_DISCOVERED._value.get() == 0.0

        update_event_queue_size("queue_neg_clamp", -2)
        assert EVENT_QUEUE_SIZE.labels("queue_neg_clamp")._value.get() == 0.0

        update_p2p_peer_counts(-1, -2, -3)
        assert P2P_PEER_COUNT.labels("alive")._value.get() == 0.0
        assert P2P_PEER_COUNT.labels("dead")._value.get() == 0.0
        assert P2P_PEER_COUNT.labels("unknown")._value.get() == 0.0

        update_starved_config_count(-4)
        assert STARVED_CONFIG_COUNT._value.get() == 0.0

        update_training_counts(-1, -2)
        assert TRAINING_ACTIVE_COUNT._value.get() == 0.0
        assert TRAINING_QUEUE_DEPTH._value.get() == 0.0
