"""Regression tests for significance.py, game_split.py, and tier_promotion_registry.py."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from app.models import BoardType
from app.training.game_split import (
    build_train_val_subsets,
    dataset_row_game_ids,
    split_indices_by_game,
    weighted_value_loss,
)
from app.training.significance import _z_for_confidence, wilson_lower_bound, wilson_score_interval
from app.training.tier_promotion_registry import (
    _board_str_to_enum,
    get_current_ladder_model_for_config_tier,
    load_config_registry,
    save_config_registry,
)


class TestSignificanceRegressions:
    def test_z_for_confidence_handles_nan_and_inf_without_statistics_error(self):
        """NaN/Inf confidence must not crash NormalDist.inv_cdf with StatisticsError."""
        z_nan = _z_for_confidence(float("nan"))
        assert math.isfinite(z_nan) and z_nan > 0.0
        assert _z_for_confidence(float("-inf")) == 0.0
        z_inf = _z_for_confidence(float("inf"))
        assert math.isfinite(z_inf) and z_inf > 0.0

    def test_wilson_score_interval_rejects_out_of_range_wins(self):
        """wins < 0 or wins > total must raise ValueError instead of math domain error."""
        with pytest.raises(ValueError, match="wins"):
            wilson_score_interval(-1, 10)
        with pytest.raises(ValueError, match="wins"):
            wilson_score_interval(15, 10)
        assert wilson_lower_bound(0, 10) == 0.0
        assert 0.0 < wilson_lower_bound(10, 10) <= 1.0


class TestGameSplitRegressions:
    def test_split_indices_and_build_subsets_validate_val_fraction(self):
        """split_indices_by_game and build_train_val_subsets must reject invalid val_fraction."""
        for bad in (0.0, 1.0, -0.2, 1.5, float("nan")):
            with pytest.raises(ValueError, match="val_fraction"):
                split_indices_by_game(["g1", "g2", "g3", "g4"], val_fraction=bad)

        ds = TensorDataset(torch.zeros((4, 2)))
        with pytest.raises(ValueError, match="val_fraction"):
            build_train_val_subsets(ds, None, val_fraction=float("nan"))

    def test_dataset_row_game_ids_rejects_negative_valid_indices(self, tmp_path):
        """Negative valid_indices must not silently wrap around via NumPy negative indexing."""
        npz_path = tmp_path / "g.npz"
        np.savez(npz_path, game_ids=np.array(["g0", "g1", "g2"]))

        class _BadDataset:
            valid_indices = np.array([-1, 0])

            def __len__(self):
                return 2

        assert dataset_row_game_ids(_BadDataset(), str(npz_path)) is None

    def test_weighted_value_loss_validates_weight_length_matches_batch(self):
        """Mismatched weights length must raise ValueError instead of silently broadcasting."""
        pred = torch.tensor([[0.5], [-0.5], [0.2], [-0.2]])
        target = torch.tensor([1.0, -1.0, 0.0, 0.0])
        bad_weights = torch.tensor([1.0])  # length 1 != batch size 4

        with pytest.raises(ValueError, match="weights"):
            weighted_value_loss(pred, target, bad_weights)


class TestTierPromotionRegistryRegressions:
    def test_board_str_to_enum_maps_hex8_to_board_type_hex8(self):
        """hex8 must map to BoardType.HEX8, not silently fall back to BoardType.SQUARE8."""
        assert _board_str_to_enum("hex8") == BoardType.HEX8
        assert _board_str_to_enum("HEX8") == BoardType.HEX8
        assert _board_str_to_enum(" hex8 ") == BoardType.HEX8

        summary = get_current_ladder_model_for_config_tier("D2", "hex8", 2)
        assert summary["board_type"] == BoardType.HEX8.value

    def test_save_config_registry_is_atomic_and_rejects_nan(self, tmp_path):
        """Failed save must preserve prior registry on disk and reject NaN JSON values."""
        reg_path = tmp_path / "tier_candidate_registry.hex8_2p.json"
        original = {"board": "hex8", "num_players": 2, "tiers": {"D2": {"candidates": []}}}
        save_config_registry(original, "hex8", 2, path=str(reg_path))

        with pytest.raises(ValueError):
            save_config_registry(
                {"board": "hex8", "num_players": 2, "tiers": {"D2": {"elo": float("nan")}}},
                "hex8",
                2,
                path=str(reg_path),
            )

        # Original file must remain intact and valid JSON
        assert json.loads(reg_path.read_text(encoding="utf-8")) == original

    def test_load_config_registry_rejects_non_dict_json(self, tmp_path):
        """Corrupt non-dict JSON registry must raise ValueError rather than failing later."""
        reg_path = tmp_path / "bad_registry.json"
        reg_path.write_text('["not", "a", "dict"]', encoding="utf-8")

        with pytest.raises(ValueError, match=r"object|dict"):
            load_config_registry("hex8", 2, path=str(reg_path))

    def test_registry_replace_preserves_existing_read_permissions_and_link(self, tmp_path):
        from app.training.tier_promotion_registry import _atomic_write_json

        target = tmp_path / "shared.json"
        target.write_text("{}")
        target.chmod(0o640)
        alias = tmp_path / "registry.json"
        alias.symlink_to(target)
        _atomic_write_json(str(alias), {"tier": 7})
        assert alias.is_symlink()
        assert json.loads(target.read_text()) == {"tier": 7}
        assert target.stat().st_mode & 0o777 == 0o640


@pytest.mark.parametrize("total", [True, math.nan, math.inf])
def test_nonfinite_or_boolean_wilson_denominators_are_invalid(total):
    with pytest.raises(ValueError):
        wilson_score_interval(1, total)
