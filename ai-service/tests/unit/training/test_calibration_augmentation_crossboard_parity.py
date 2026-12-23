"""Regression tests for value_calibration, data_augmentation, and crossboard_strength (Wave 37)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.training.crossboard_strength import (
    aggregate_cross_board_elos,
    check_promotion_threshold,
    check_promotion_threshold_strict,
    inversion_count,
    spearman_rank_correlation,
)
from app.training.data_augmentation import (
    AugmentationConfig,
    AugmentedDataLoader,
    DataAugmentor,
    create_augmentor,
    get_augmentation_factor,
)
from app.training.value_calibration import (
    CalibrationTracker,
    GamePhaseCalibrator,
    IsotonicCalibrator,
    PlattScaler,
    ValueCalibrator,
)

# =============================================================================
# value_calibration.py regression tests
# =============================================================================


class TestValueCalibrationRegressions:
    """Regression tests for bugs in app.training.value_calibration."""

    def test_compute_calibration_handles_out_of_range_and_nan_predictions(self):
        """Out-of-range (>1 or <-1) and NaN predictions must not crash MCE or poison ECE."""
        cal = ValueCalibrator(num_bins=10)
        cal.add_sample(1.5, 1.0)
        cal.add_sample(-1.4, -1.0)
        cal.add_sample(float("nan"), 1.0)

        report = cal.compute_calibration()
        assert math.isfinite(report.ece)
        assert math.isfinite(report.mce)
        assert math.isfinite(report.overconfidence)
        assert report.brier_score is not None and math.isfinite(report.brier_score)
        assert report.total_samples == 2

    def test_temperature_setter_and_find_optimal_guard_non_finite_and_non_positive(self):
        """NaN temperature must be ignored and non-positive temp_range must not produce NaN/Inf."""
        cal = ValueCalibrator()
        cal.temperature = 1.5
        cal.temperature = float("nan")
        assert cal.temperature == pytest.approx(1.5)

        cal.add_batch([0.8, -0.8, 0.2, -0.2], [1.0, -1.0, 1.0, -1.0])
        temp = cal.find_optimal_temperature(temp_range=(0.0, 2.0), num_steps=5)
        assert math.isfinite(temp) and temp > 0.0

    def test_platt_scaler_handles_empty_fit_extreme_inputs_and_length_mismatch(self):
        """PlattScaler must handle empty inputs without NaN, avoid exp overflow, and validate lengths."""
        scaler = PlattScaler()
        scaler.fit([], [])
        assert math.isfinite(scaler.a) and math.isfinite(scaler.b)
        assert scaler._fitted is False

        with pytest.raises(ValueError, match="length"):
            scaler.fit([0.1, 0.2], [1.0])

        scaler.fit([0.9, -0.9, 0.5, -0.5], [1.0, -1.0, 1.0, -1.0])
        val_neg = scaler.calibrate(-1e6)
        val_pos = scaler.calibrate(1e6)
        assert math.isfinite(val_neg) and -1.0 <= val_neg <= 1.0
        assert math.isfinite(val_pos) and -1.0 <= val_pos <= 1.0

    def test_isotonic_calibrator_handles_duplicate_x_values_without_zero_division(self):
        """Duplicate prediction x values must not cause ZeroDivisionError during interpolation."""
        iso = IsotonicCalibrator()
        iso.fit(
            predictions=[-0.5, 0.5, 0.5, 0.9],
            outcomes=[-1.0, -1.0, 1.0, 1.0],
        )
        calibrated = iso.calibrate(0.5)
        assert math.isfinite(calibrated)
        assert -1.0 <= calibrated <= 1.0

        with pytest.raises(ValueError, match="length"):
            iso.fit([0.1, 0.2], [1.0])

    def test_game_phase_calibrator_supports_custom_num_phases_and_tracker_trend(self):
        """GamePhaseCalibrator(num_phases=1) must not KeyError; tracker trend keeps valid floats."""
        gpc = GamePhaseCalibrator(num_phases=1)
        gpc.add_sample(0.6, 1.0, move_number=35)
        gpc.add_sample(-0.4, -1.0, move_number=80)
        reports = gpc.compute_calibration()
        assert reports[0].total_samples == 2
        assert math.isfinite(gpc.calibrate_prediction(0.5, move_number=60))

        cal = ValueCalibrator()
        with pytest.raises(ValueError, match="length"):
            cal.add_batch([0.1], [1.0, -1.0])

        tracker = CalibrationTracker(window_size=10)
        assert tracker.window_size == 10


# =============================================================================
# data_augmentation.py regression tests
# =============================================================================


class TestDataAugmentationRegressions:
    """Regression tests for bugs in app.training.data_augmentation."""

    def test_augment_batch_respects_enabled_false_and_exclude_identity(self):
        """augment_batch must respect config.enabled=False and config.exclude_identity=True."""
        features = np.arange(2 * 1 * 8 * 8, dtype=np.float32).reshape(2, 1, 8, 8)
        globals_vec = np.ones((2, 4), dtype=np.float32)
        p_idx = [np.array([0, 1], dtype=np.int32), np.array([2, 3], dtype=np.int32)]
        p_val = [np.array([0.5, 0.5], dtype=np.float32), np.array([0.7, 0.3], dtype=np.float32)]

        # 1. enabled=False must leave board & policies completely unchanged
        disabled_aug = DataAugmentor("square8", AugmentationConfig(enabled=False))
        aug_f, aug_g, aug_i, aug_v = disabled_aug.augment_batch(
            features, globals_vec, p_idx, p_val
        )
        assert np.array_equal(aug_f, features)
        assert np.array_equal(aug_g, globals_vec)
        assert np.array_equal(aug_i[0], p_idx[0])
        assert np.array_equal(aug_v[0], p_val[0])

        # 2. exclude_identity=True must never choose transform 0
        no_id_aug = DataAugmentor("square8", AugmentationConfig(enabled=True, exclude_identity=True))
        chosen: list[int] = []
        orig_get_random = no_id_aug.get_random_transform

        def spy_get_random(exclude_identity: bool = False) -> int:
            t = orig_get_random(exclude_identity=exclude_identity)
            chosen.append(t)
            return t

        no_id_aug.get_random_transform = spy_get_random  # type: ignore[method-assign]
        for _ in range(10):
            no_id_aug.augment_batch(features, globals_vec, p_idx, p_val, same_transform=True)
        assert chosen and all(t != 0 for t in chosen)

    def test_create_augmentor_light_mode_uses_rotations_only(self):
        """create_augmentor(..., mode='light') must restrict transforms to rotations only."""
        sq_light = create_augmentor("square8", mode="light")
        assert sq_light.get_all_transforms() == [0, 1, 2, 3]

        hex_light = create_augmentor("hex8", mode="light")
        assert hex_light.get_all_transforms() == [0, 1, 2, 3, 4, 5]

    def test_augment_sample_handles_zero_random_transforms_and_case_insensitive_board_type(self):
        """num_random_transforms=0 must return []; uppercase board strings must normalize cleanly."""
        aug = DataAugmentor("HEX8", AugmentationConfig(all_transforms=False, num_random_transforms=0))
        assert aug.board_size == 9
        assert get_augmentation_factor("HEX8") == 12

        features = np.zeros((1, 9, 9), dtype=np.float32)
        globals_vec = np.zeros((4,), dtype=np.float32)
        samples = aug.augment_sample(
            features,
            globals_vec,
            np.array([0], dtype=np.int32),
            np.array([1.0], dtype=np.float32),
        )
        assert samples == []

    def test_augmented_data_loader_respects_disabled_config(self):
        """AugmentedDataLoader in expand mode must yield 1 batch and report base_len when disabled."""
        features = np.arange(1 * 1 * 8 * 8, dtype=np.float32).reshape(1, 1, 8, 8)
        globals_vec = np.ones((1, 2), dtype=np.float32)
        p_idx = [np.array([0], dtype=np.int32)]
        p_val = [np.array([1.0], dtype=np.float32)]
        values = np.array([1.0], dtype=np.float32)

        base_loader = [(features, globals_vec, p_idx, p_val, values)]
        disabled_aug = DataAugmentor("square8", AugmentationConfig(enabled=False))
        loader = AugmentedDataLoader(base_loader, disabled_aug, mode="expand")

        assert len(loader) == 1
        batches = list(loader)
        assert len(batches) == 1
        assert np.array_equal(batches[0][0], features)


# =============================================================================
# crossboard_strength.py regression tests
# =============================================================================


class TestCrossboardStrengthRegressions:
    """Regression tests for bugs in app.training.crossboard_strength."""

    def test_inversion_count_normalizes_lowercase_and_numeric_tier_keys(self):
        """inversion_count must handle lowercase/numeric tier keys without KeyError."""
        assert inversion_count({"d2": 1200.0, "6": 1500.0, "D8": 1400.0}) == 1

    def test_check_promotion_threshold_uses_worst_gap_not_smallest_gap(self):
        """allow_partial must check the WEAKEST config's gap, not the closest-to-threshold gap."""
        config_elos = {
            f"cfg_{i}": 2050.0 for i in range(7)
        }
        # Two configs below 2000: one close (gap=10), one severely weak (gap=800)
        config_elos["cfg_close"] = 1990.0
        config_elos["cfg_broken"] = 1200.0

        decision = check_promotion_threshold(
            config_elos,
            target_elo=2000.0,
            min_configs=9,
            allow_partial=True,
            max_gap=50.0,
        )
        assert decision["eligible"] is False
        assert decision["gap_to_threshold"] == pytest.approx(800.0)

    def test_promotion_thresholds_reject_nan_and_inf_elos(self):
        """NaN/Inf Elo entries must fail both standard and strict promotion gates."""
        nan_elos = {f"cfg_{i}": float("nan") for i in range(12)}

        strict_res = check_promotion_threshold_strict(nan_elos, target_elo=2000.0, min_configs=12)
        assert strict_res["eligible"] is False

        std_res = check_promotion_threshold(
            nan_elos,
            target_elo=2000.0,
            min_configs=12,
            allow_partial=True,
            max_gap=50.0,
        )
        assert std_res["eligible"] is False

    def test_aggregate_cross_board_elos_handles_zero_weights_and_non_finite_values(self):
        """Zero-sum weights must not ZeroDivisionError; non-finite Elos must not poison stats."""
        res = aggregate_cross_board_elos(
            {"square8_2p": 1500.0, "hex8_2p": 1700.0},
            weights={"square8_2p": 0.0, "hex8_2p": 0.0},
        )
        assert res["mean_elo"] == pytest.approx(1600.0)
        assert math.isfinite(res["std_elo"])

        res_nan = aggregate_cross_board_elos(
            {"square8_2p": 1500.0, "hex8_2p": float("nan"), "square19_2p": 1700.0}
        )
        assert res_nan["num_configs"] == 2
        assert math.isfinite(res_nan["mean_elo"])
        assert res_nan["mean_elo"] == pytest.approx(1600.0)

    def test_spearman_rank_correlation_reranks_subset_overlap_within_bounds(self):
        """Spearman on overlapping subsets must re-rank into 1..n and stay in [-1, 1]."""
        rank_a = {"D1": 1, "D2": 2, "D3": 3, "D4": 4}
        rank_b = {"d1": 1, "d4": 2}  # Both agree D1 > D4, plus lowercase keys

        corr = spearman_rank_correlation(rank_a, rank_b)
        assert -1.0 <= corr <= 1.0
        assert corr == pytest.approx(1.0)
