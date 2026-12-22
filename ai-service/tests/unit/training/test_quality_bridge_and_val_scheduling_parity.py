"""Regression tests for QualityBridge and validation_scheduling parity/correctness."""

from __future__ import annotations

import math
import warnings
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, IterableDataset, TensorDataset

from app.training.validation_scheduling import (
    EnhancedEarlyStopping,
    ValidationIntervalManager,
)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from app.training.quality_bridge import QualityBridge, QualityBridgeConfig


# =============================================================================
# QualityBridge Regression Tests
# =============================================================================


class TestQualityBridgeParity:
    """Parity and correctness regressions for app.training.quality_bridge."""

    def setup_method(self) -> None:
        QualityBridge.reset_instance()

    def teardown_method(self) -> None:
        QualityBridge.reset_instance()

    def test_quality_bridge_config_rejects_invalid_bounds(self) -> None:
        """Invalid numeric bounds or NaN in QualityBridgeConfig must raise ValueError."""
        with pytest.raises(ValueError, match="refresh_interval_seconds"):
            QualityBridgeConfig(refresh_interval_seconds=-1.0)

        with pytest.raises(ValueError, match="refresh_interval_seconds"):
            QualityBridgeConfig(refresh_interval_seconds=float("nan"))

        with pytest.raises(ValueError, match="max_lookup_size"):
            QualityBridgeConfig(max_lookup_size=0)

        with pytest.raises(ValueError, match="quality_weight_in_sampling"):
            QualityBridgeConfig(quality_weight_in_sampling=1.5)

        with pytest.raises(ValueError, match="min_quality_threshold"):
            QualityBridgeConfig(min_quality_threshold=float("nan"))

        with pytest.raises(ValueError, match="min_elo_threshold"):
            QualityBridgeConfig(min_elo_threshold=float("inf"))

    def test_quality_bridge_disabled_skips_refresh_and_sources(self) -> None:
        """enable_quality_scoring=False must skip SyncCoordinator and manifest queries."""
        cfg = QualityBridgeConfig(enable_quality_scoring=False)
        bridge = QualityBridge(config=cfg)
        coordinator = MagicMock()
        coordinator.get_quality_lookup.return_value = {"g1": 0.9}
        coordinator.get_elo_lookup.return_value = {"g1": 1600.0}
        bridge._sync_coordinator = coordinator

        count = bridge.refresh(force=True)
        assert count == 0
        coordinator.get_quality_lookup.assert_not_called()
        coordinator.get_elo_lookup.assert_not_called()

    def test_quality_bridge_refresh_atomic_on_elo_failure_and_sanitizes_values(self) -> None:
        """Partial SyncCoordinator failure must not corrupt cache; NaN/None values sanitized."""
        cfg = QualityBridgeConfig(max_lookup_size=2)
        bridge = QualityBridge(config=cfg)
        bridge._quality_lookup = {"prev": 0.5}
        bridge._elo_lookup = {"prev": 1500.0}

        failing_coord = MagicMock()
        failing_coord.get_quality_lookup.return_value = {"new": 0.9}
        failing_coord.get_elo_lookup.side_effect = RuntimeError("elo fetch failed")
        bridge._sync_coordinator = failing_coord
        bridge._manifest = None

        with patch.object(bridge, "_get_manifest", return_value=None):
            bridge.refresh(force=True)

        # Previous cache must remain intact (atomic swap on success only)
        assert bridge._quality_lookup == {"prev": 0.5}
        assert bridge._elo_lookup == {"prev": 1500.0}

        # Now return mixed valid + NaN/Inf/None entries exceeding max_lookup_size=2
        coord = MagicMock()
        coord.get_quality_lookup.return_value = {
            "g_nan": float("nan"),
            "g_inf": float("inf"),
            "g_none": None,
            "g_low": 0.2,
            "g_mid": 0.6,
            "g_high": 0.95,
        }
        coord.get_elo_lookup.return_value = {
            "g_high": 1700.0,
            "g_mid": float("nan"),
            "g_low": None,
        }
        bridge._sync_coordinator = coord
        count = bridge.refresh(force=True)

        assert count == 2
        lookup = bridge.get_quality_lookup(auto_refresh=False)
        assert set(lookup.keys()) == {"g_high", "g_mid"}
        assert all(math.isfinite(v) for v in lookup.values())
        elo_lookup = bridge.get_elo_lookup(auto_refresh=False)
        assert elo_lookup == {"g_high": 1700.0}

    def test_quality_bridge_update_stats_resets_when_lookup_clears_and_returns_copy(self) -> None:
        """Stats must reset to 0 when lookups clear, and get_stats() must return a copy."""
        bridge = QualityBridge()
        coord = MagicMock()
        coord.get_quality_lookup.return_value = {"g1": 0.9, "g2": 0.8}
        coord.get_elo_lookup.return_value = {"g1": 1650.0, "g2": 1550.0}
        bridge._sync_coordinator = coord

        bridge.refresh(force=True)
        stats_copy = bridge.get_stats()
        assert stats_copy.high_quality_count == 2
        assert stats_copy.avg_elo == pytest.approx(1600.0)
        stats_copy.high_quality_count = 999
        assert bridge.get_stats().high_quality_count == 2

        # Subsequent refresh returns empty lookups
        coord.get_quality_lookup.return_value = {}
        coord.get_elo_lookup.return_value = {}
        bridge.refresh(force=True)

        cleared = bridge.get_stats()
        assert cleared.quality_lookup_size == 0
        assert cleared.elo_lookup_size == 0
        assert cleared.avg_quality_score == 0.0
        assert cleared.avg_elo == 0.0
        assert cleared.high_quality_count == 0

    def test_quality_bridge_get_high_quality_game_ids_bounds_nan_and_tiebreak(self) -> None:
        """get_high_quality_game_ids validates limit/NaN, guards None Elo, tiebreaks deterministically."""
        bridge = QualityBridge()
        bridge._quality_lookup = {"g_b": 0.8, "g_a": 0.8, "g_c": 0.9}
        elo_with_none: Any = {"g_b": 1600.0, "g_a": 1600.0, "g_c": None}
        bridge._elo_lookup = elo_with_none
        bridge._last_refresh = 1e18  # Prevent refresh

        with pytest.raises(ValueError, match="limit"):
            bridge.get_high_quality_game_ids(limit=-1)

        with pytest.raises(ValueError, match="min_quality"):
            bridge.get_high_quality_game_ids(min_quality=float("nan"))

        with pytest.raises(ValueError, match="min_elo"):
            bridge.get_high_quality_game_ids(min_elo=float("nan"))

        assert bridge.get_high_quality_game_ids(limit=0) == []
        ids = bridge.get_high_quality_game_ids(min_quality=0.5, min_elo=1500.0, limit=10)
        assert ids == ["g_a", "g_b"]

    def test_quality_bridge_configure_passes_copies_and_handles_none_return(self) -> None:
        """configure_* must pass defensive dict copies and return int when buffer setter returns None."""
        bridge = QualityBridge()
        bridge._quality_lookup = {"g1": 0.85}
        bridge._elo_lookup = {"g1": 1600.0}
        bridge._last_refresh = 1e18

        pipeline = MagicMock()
        pipeline.config = SimpleNamespace(quality_weight=0.1)

        def mutate_pipeline(quality_lookup, elo_lookup):
            quality_lookup["hacked"] = 0.0
            elo_lookup.clear()

        pipeline.set_quality_lookup.side_effect = mutate_pipeline
        configured_pipeline = bridge.configure_streaming_pipeline(pipeline)
        assert configured_pipeline == 1
        assert bridge._quality_lookup == {"g1": 0.85}
        assert bridge._elo_lookup == {"g1": 1600.0}

        buffer = MagicMock()

        def mutate_buffer(quality_lookup, elo_lookup):
            quality_lookup.clear()
            return None  # Setter returns None

        buffer.set_quality_lookup.side_effect = mutate_buffer
        configured_buffer = bridge.configure_hot_data_buffer(buffer)
        assert configured_buffer == 1
        assert isinstance(configured_buffer, int)
        assert bridge._quality_lookup == {"g1": 0.85}

    def test_quality_bridge_auto_calibrate_validates_percentile_and_handles_none_threshold(
        self,
    ) -> None:
        """auto_calibrate_hot_buffer rejects bad percentiles and handles None low_threshold."""
        bridge = QualityBridge()
        bridge._last_refresh = 1e18
        buffer = MagicMock()
        buffer.set_quality_lookup.return_value = 0

        with pytest.raises(ValueError, match="min_quality_percentile"):
            bridge.auto_calibrate_hot_buffer(buffer, min_quality_percentile=-0.1)

        with pytest.raises(ValueError, match="min_quality_percentile"):
            bridge.auto_calibrate_hot_buffer(buffer, min_quality_percentile=float("nan"))

        buffer.auto_calibrate_and_filter.return_value = {
            "distribution": {"count": 10},
            "calibration": {"calibrated": True, "low_threshold": None},
            "evicted": 3,
        }
        with patch("app.training.quality_bridge.logger") as mock_logger:
            result = bridge.auto_calibrate_hot_buffer(buffer, min_quality_percentile=0.1)
            assert result["evicted"] == 3
            assert result["calibration"]["calibrated"] is True
            # Must not trigger warning from TypeError formatting None:.2f
            assert not any(
                "Failed to auto-calibrate" in str(call)
                for call in mock_logger.warning.call_args_list
            )


# =============================================================================
# Validation Scheduling & EnhancedEarlyStopping Regression Tests
# =============================================================================


class TestValidationSchedulingParity:
    """Parity and correctness regressions for app.training.validation_scheduling."""

    def test_validation_interval_manager_rejects_invalid_config(self) -> None:
        """ValidationIntervalManager must reject non-positive intervals, inverted bounds, NaN."""
        with pytest.raises(ValueError, match="interval_steps"):
            ValidationIntervalManager(interval_steps=0)

        with pytest.raises(ValueError, match="interval_epochs"):
            ValidationIntervalManager(interval_epochs=0.0)

        with pytest.raises(ValueError, match="interval_epochs"):
            ValidationIntervalManager(interval_epochs=float("nan"))

        with pytest.raises(ValueError, match="subset_size"):
            ValidationIntervalManager(subset_size=float("nan"))

        with pytest.raises(ValueError, match="min_interval_steps"):
            ValidationIntervalManager(min_interval_steps=0)

        with pytest.raises(ValueError, match="max_interval_steps"):
            ValidationIntervalManager(min_interval_steps=500, max_interval_steps=100)

        with pytest.raises(ValueError, match="warmup_steps"):
            ValidationIntervalManager(warmup_steps=-1)

    def test_validation_interval_manager_epoch_interval_and_fraction_tracking(self) -> None:
        """Epoch intervals > 1 allow immediate first validation; fractional epochs track fraction."""
        model = nn.Linear(4, 1)

        mgr_multi = ValidationIntervalManager(
            validation_fn=lambda _m: (0.5, {"samples": 10}),
            interval_epochs=2.0,
        )
        assert mgr_multi.should_validate(step=0, epoch=0) is True
        mgr_multi.validate(model, step=0, epoch=0)
        assert mgr_multi.should_validate(step=10, epoch=1) is False
        assert mgr_multi.should_validate(step=20, epoch=2) is True

        mgr_frac = ValidationIntervalManager(
            validation_fn=lambda _m: (0.4, {"samples": 10}),
            interval_epochs=0.5,
        )
        assert mgr_frac.should_validate(step=50, epoch=0, epoch_fraction=0.5) is True
        mgr_frac.validate(model, step=50, epoch=0, epoch_fraction=0.5)
        # Immediately after validating at 0.5, 0.51 must NOT re-trigger validation
        assert mgr_frac.should_validate(step=51, epoch=0, epoch_fraction=0.51) is False
        assert mgr_frac.should_validate(step=100, epoch=1, epoch_fraction=0.0) is True

    def test_validation_interval_manager_non_finite_loss_and_small_interval_adapt(self) -> None:
        """Non-finite losses must never poison best_loss/history; small intervals must adapt upward."""
        model = nn.Linear(4, 1)
        losses = iter([0.5, float("-inf"), float("nan"), 0.5, 0.5])
        mgr = ValidationIntervalManager(
            validation_fn=lambda _m: (next(losses), {"samples": 4}),
            interval_steps=4,
            adaptive_interval=True,
            min_interval_steps=2,
            max_interval_steps=20,
        )

        r1 = mgr.validate(model, step=0)
        assert r1.is_improvement is True
        assert mgr.get_best() == (0.5, 0)

        r_neg_inf = mgr.validate(model, step=4)
        assert r_neg_inf.is_improvement is False
        assert mgr.get_best() == (0.5, 0)

        r_nan = mgr.validate(model, step=8)
        assert r_nan.is_improvement is False
        assert mgr.get_best() == (0.5, 0)

        # Two more finite losses of 0.5 -> 3 finite losses with CV=0.0 < 0.02
        mgr.validate(model, step=12)
        mgr.validate(model, step=16)

        summary = mgr.get_summary()
        assert math.isfinite(summary["mean_loss"])
        assert summary["mean_loss"] == pytest.approx(0.5)
        # Interval 4 with CV < 0.02 must strictly increase (not stall at int(4*1.2)==4)
        assert summary["current_interval"] > 4

    def test_validation_interval_manager_default_validate_edge_cases(self) -> None:
        """_default_validate handles parameterless models, mode restore, empty loader, IterableDataset."""

        class NoParamModel(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x * 0.0

        # 1. Parameterless model + preserves eval mode
        no_param = NoParamModel()
        no_param.eval()
        ds = TensorDataset(torch.ones(4, 2), torch.zeros(4, 2))
        loader = DataLoader(ds, batch_size=2)
        mgr = ValidationIntervalManager(interval_steps=1)
        res = mgr.validate(no_param, step=0, val_loader=loader)
        assert res.val_loss == pytest.approx(0.0)
        assert no_param.training is False  # Preserved eval mode

        # 2. Empty val_loader must NOT record 0.0 as new best loss
        empty_ds = TensorDataset(torch.empty(0, 2), torch.empty(0, 2))
        empty_loader = DataLoader(empty_ds, batch_size=2)
        mgr_empty = ValidationIntervalManager(interval_steps=1)
        res_empty = mgr_empty.validate(no_param, step=0, val_loader=empty_loader)
        assert res_empty.is_improvement is False
        assert math.isinf(res_empty.val_loss)
        assert math.isinf(mgr_empty.get_best()[0])

        # 3. IterableDataset without __len__ must not crash with TypeError
        class StreamDS(IterableDataset):
            def __iter__(self):
                for _ in range(3):
                    yield torch.ones(2), torch.zeros(2)

        stream_loader = DataLoader(StreamDS(), batch_size=2)
        mgr_stream = ValidationIntervalManager(interval_steps=1)
        res_stream = mgr_stream.validate(no_param, step=0, val_loader=stream_loader)
        assert res_stream.samples_validated == 3

        # 4. Exception during validation must still restore training mode
        class ExplodingModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = nn.Parameter(torch.ones(1))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                raise RuntimeError("boom")

        exploding = ExplodingModel()
        exploding.train()
        with pytest.raises(RuntimeError, match="boom"):
            mgr.validate(exploding, step=1, val_loader=loader)
        assert exploding.training is True

    def test_enhanced_early_stopping_init_validation_and_zero_elo_patience(self) -> None:
        """EnhancedEarlyStopping validates mode, patience, elo_patience=0, min_delta, threshold."""
        with pytest.raises(ValueError, match="mode"):
            EnhancedEarlyStopping(mode="minimize")

        with pytest.raises(ValueError, match="patience"):
            EnhancedEarlyStopping(patience=0)

        with pytest.raises(ValueError, match="elo_patience"):
            EnhancedEarlyStopping(patience=5, elo_patience=0)

        with pytest.raises(ValueError, match="min_delta"):
            EnhancedEarlyStopping(min_delta=-0.1)

        with pytest.raises(ValueError, match="min_epochs"):
            EnhancedEarlyStopping(min_epochs=-1)

        with pytest.raises(ValueError, match="plateau_warning_threshold"):
            EnhancedEarlyStopping(plateau_warning_threshold=1.5)

    def test_enhanced_early_stopping_rejects_non_finite_metrics(self) -> None:
        """Non-finite val_loss or current_elo must never poison best_loss/best_elo/best_state."""
        model = nn.Linear(2, 1)
        with torch.no_grad():
            model.weight.fill_(1.0)

        es = EnhancedEarlyStopping(patience=3, min_epochs=0, emit_events=False)
        es.should_stop(val_loss=1.0, current_elo=1500.0, model=model, epoch=0)
        assert es.best_loss == 1.0
        assert es.best_elo == 1500.0

        with torch.no_grad():
            model.weight.fill_(999.0)

        # -inf loss and +inf Elo must NOT be treated as improvements
        es.should_stop(
            val_loss=float("-inf"),
            current_elo=float("inf"),
            model=model,
            epoch=1,
        )
        assert es.best_loss == 1.0
        assert es.best_elo == 1500.0
        assert es.loss_counter == 1
        assert es.elo_counter == 1
        assert es.best_state is not None
        assert torch.allclose(es.best_state["weight"], torch.ones_like(model.weight))

        # NaN loss/Elo also increments counters without corrupting state
        es.should_stop(
            val_loss=float("nan"),
            current_elo=float("nan"),
            model=model,
            epoch=2,
        )
        assert es.best_loss == 1.0
        assert es.best_elo == 1500.0
        assert es.loss_counter == 2
        assert es.elo_counter == 2

    def test_enhanced_early_stopping_best_epoch_and_independent_plateau_flags_without_model(
        self,
    ) -> None:
        """best_epoch & plateau flags must update even when model=None and remain independent."""
        es = EnhancedEarlyStopping(
            patience=4,
            elo_patience=4,
            min_epochs=0,
            plateau_warning_threshold=0.5,
            emit_events=True,
            config_name="hex8_2p",
        )
        emitted: list[str] = []

        with patch.object(
            es,
            "_emit_plateau_event",
            side_effect=lambda plateau_type, **_kw: emitted.append(plateau_type),
        ):
            # Epoch 0: establish baseline (model=None!)
            es.should_stop(val_loss=1.0, current_elo=1500.0, epoch=0)
            assert es.best_epoch == 0

            # Epochs 1-2: both stagnate -> reaches threshold=2 -> both emit once
            es.should_stop(val_loss=1.0, current_elo=1500.0, epoch=1)
            es.should_stop(val_loss=1.0, current_elo=1500.0, epoch=2)
            assert emitted == ["loss", "elo"]

            # Epoch 3: ONLY loss improves (model=None!) -> best_epoch updates to 3,
            # loss plateau flag resets, Elo plateau flag must NOT reset (no duplicate elo event!)
            es.should_stop(val_loss=0.5, current_elo=1500.0, epoch=3)
            assert es.best_epoch == 3
            assert emitted == ["loss", "elo"]

            # Epochs 4-5: loss stagnates again -> loss plateau must emit a second time,
            # Elo still must NOT re-emit since Elo never improved
            es.should_stop(val_loss=0.5, current_elo=1500.0, epoch=4)
            es.should_stop(val_loss=0.5, current_elo=1500.0, epoch=5)
            assert emitted == ["loss", "elo", "loss"]
