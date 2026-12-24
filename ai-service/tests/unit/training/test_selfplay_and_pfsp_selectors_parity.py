"""Regression tests for selfplay_model_selector.py and pfsp_opponent_selector.py."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.training import selfplay_model_selector as sms_mod
from app.training.pfsp_opponent_selector import (
    MatchupRecord,
    PFSPConfig,
    PFSPOpponentSelector,
    bootstrap_pfsp_opponents,
    get_pfsp_selector,
    reset_pfsp_selector,
    wire_pfsp_events,
)
from app.training.selfplay_model_selector import (
    SelfplayModelSelector,
    _on_model_promoted,
    list_available_models,
)

# =============================================================================
# SelfplayModelSelector tests
# =============================================================================


class TestSelfplayModelSelectorBugs:
    """Tests for architecture matching, cache staleness, NNUE 3p/4p, weights, and listing."""

    def test_v5_heavy_does_not_load_v5_heavy_large_and_v2_does_not_load_v4(
        self, tmp_path: Path
    ) -> None:
        """Substring matching previously let v5-heavy load v5_heavy_large and v2 load v4."""
        large_model = tmp_path / "canonical_hex8_2p_v5_heavy_large.pth"
        v4_model = tmp_path / "canonical_hex8_2p_v4.pth"
        large_model.write_bytes(b"large")
        v4_model.write_bytes(b"v4")

        selector = SelfplayModelSelector("hex8", num_players=2, search_cluster=False)
        with (
            patch.object(sms_mod, "_MODELS_DIR", tmp_path),
            patch.object(sms_mod, "_NFS_MODELS_DIR", tmp_path / "nonexistent_nfs"),
        ):
            assert selector._find_model_for_architecture("v5-heavy") is None
            assert selector._find_model_for_architecture("v2") is None
            assert selector._find_model_for_architecture("v5-heavy-large") == large_model
            assert selector._find_model_for_architecture("v4") == v4_model

    def test_nnue_fallback_does_not_load_legacy_2p_model_for_3p_or_4p(
        self, tmp_path: Path
    ) -> None:
        """Legacy nnue_{board}.pt is 2p-only and must not be returned for 3p/4p configs."""
        legacy_2p = tmp_path / "nnue_square8.pt"
        legacy_2p.write_bytes(b"2p")

        with (
            patch.object(sms_mod, "_NNUE_MODELS_DIR", tmp_path),
            patch.object(sms_mod, "_MODELS_DIR", tmp_path),
            patch.object(sms_mod, "_NFS_MODELS_DIR", tmp_path / "nonexistent_nfs"),
        ):
            sel_2p = SelfplayModelSelector("square8", num_players=2, search_cluster=False)
            sel_3p = SelfplayModelSelector("square8", num_players=3, search_cluster=False)
            sel_4p = SelfplayModelSelector("square8", num_players=4, search_cluster=False)

            assert sel_2p._get_nnue_model() == legacy_2p
            assert sel_3p._get_nnue_model() is None
            assert sel_4p._get_nnue_model() is None

    def test_cached_model_deleted_on_disk_invalidates_cache_before_ttl(
        self, tmp_path: Path
    ) -> None:
        """get_current_model() must not return a deleted cached path even within cache_ttl."""
        model_file = tmp_path / "canonical_hex8_2p.pth"
        model_file.write_bytes(b"weights")

        selector = SelfplayModelSelector(
            "hex8", num_players=2, cache_ttl=600.0, search_cluster=False
        )
        with (
            patch.object(sms_mod, "_MODELS_DIR", tmp_path),
            patch.object(sms_mod, "_CHECKPOINTS_DIR", tmp_path / "no_ckpt"),
            patch.object(sms_mod, "_NNUE_MODELS_DIR", tmp_path / "no_nnue"),
            patch.object(sms_mod, "_NFS_MODELS_DIR", tmp_path / "no_nfs"),
            patch.object(selector, "_get_production_model", return_value=None),
            patch.object(selector, "_get_latest_checkpoint", return_value=None),
        ):
            assert selector.get_current_model() == model_file

            # Delete file on disk while still inside 600s cache TTL
            model_file.unlink()
            assert selector.get_current_model() is None

    def test_architecture_weights_handles_zero_and_nan_weights_without_crash(
        self, tmp_path: Path
    ) -> None:
        """All-zero or NaN architecture weights must not raise ValueError in random.choices."""
        v4_model = tmp_path / "canonical_hex8_2p_v4.pth"
        v4_model.write_bytes(b"v4")

        selector = SelfplayModelSelector("hex8", num_players=2, search_cluster=False)
        with (
            patch.object(sms_mod, "_MODELS_DIR", tmp_path),
            patch.object(sms_mod, "_NFS_MODELS_DIR", tmp_path / "no_nfs"),
            patch(
                "app.training.architecture_tracker.get_allocation_weights",
                return_value={"v4": 0.0, "v2": float("nan")},
            ),
        ):
            path, arch = selector.get_model_with_architecture_weights()
            assert path == v4_model
            assert arch == "v4"

    def test_on_model_promoted_matches_exact_config_not_prefix_collision(
        self, tmp_path: Path
    ) -> None:
        """MODEL_PROMOTED for hex_2p must NOT invalidate hex8_2p selectors."""
        sel_hex = SelfplayModelSelector("hex", num_players=2, search_cluster=False)
        sel_hex8 = SelfplayModelSelector("hex8", num_players=2, search_cluster=False)
        sel_hex.notify_update = MagicMock()
        sel_hex8.notify_update = MagicMock()

        old_selectors = dict(sms_mod._selectors)
        try:
            sms_mod._selectors.clear()
            sms_mod._selectors["hex_2p_False"] = sel_hex
            sms_mod._selectors["hex8_2p_False"] = sel_hex8

            event = SimpleNamespace(
                payload={
                    "board_type": "hex",
                    "num_players": 2,
                    "model_path": str(tmp_path / "canonical_hex_2p.pth"),
                }
            )
            _on_model_promoted(event)

            sel_hex.notify_update.assert_called_once()
            sel_hex8.notify_update.assert_not_called()
        finally:
            sms_mod._selectors.clear()
            sms_mod._selectors.update(old_selectors)

    def test_list_available_models_deduplicates_nnue_and_filters_unmatched_and_exact_board(
        self, tmp_path: Path
    ) -> None:
        """list_available_models must not duplicate models/nnue, must filter unknown names, and match exact board."""
        nnue_dir = tmp_path / "nnue"
        nnue_dir.mkdir()
        (nnue_dir / "nnue_hex8_2p.pt").write_bytes(b"nnue")
        (tmp_path / "canonical_hex8_2p.pth").write_bytes(b"hex8")
        (tmp_path / "canonical_hexagonal_2p.pth").write_bytes(b"hexagonal")
        (tmp_path / "misc_weights.pth").write_bytes(b"misc")
        # Directory with .pt suffix must not crash or be listed
        (tmp_path / "not_a_file.pt").mkdir()

        with (
            patch.object(sms_mod, "_MODELS_DIR", tmp_path),
            patch.object(sms_mod, "_NNUE_MODELS_DIR", nnue_dir),
            patch.object(sms_mod, "_NFS_MODELS_DIR", tmp_path / "no_nfs"),
        ):
            all_models = list_available_models()
            all_names = [m["name"] for m in all_models]
            # nnue_hex8_2p.pt must appear exactly once, not twice
            assert all_names.count("nnue_hex8_2p.pt") == 1
            assert "not_a_file.pt" not in all_names

            hex8_models = list_available_models(board_type="hex8")
            hex8_names = {m["name"] for m in hex8_models}
            assert hex8_names == {"canonical_hex8_2p.pth", "nnue_hex8_2p.pt"}
            assert "misc_weights.pth" not in hex8_names
            assert "canonical_hexagonal_2p.pth" not in hex8_names

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"board_type": "square8", "num_players": 1},
            {"board_type": "square8", "num_players": 5},
            {"board_type": "square8", "cache_ttl": -1.0},
            {"board_type": "square8", "cache_ttl": float("nan")},
        ],
    )
    def test_selector_validates_init_params(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            SelfplayModelSelector(**kwargs)  # type: ignore[arg-type]


# =============================================================================
# PFSPOpponentSelector tests
# =============================================================================


class TestPFSPOpponentSelectorBugs:
    """Tests for draw credit, decayed win rate, Elo overflow/NaN, config validation, events, and bootstrap."""

    def test_matchup_record_win_rate_credits_draws_half_consistent_with_weighted(self) -> None:
        """20 draws should report 0.5 win_rate (matching weighted_win_rate), not 0.0."""
        rec = MatchupRecord(wins=0, losses=0, draws=20, weighted_wins=10.0, weighted_games=20.0)
        assert rec.win_rate == pytest.approx(0.5)
        assert rec.weighted_win_rate == pytest.approx(0.5)

    def test_weighted_win_rate_does_not_reset_to_half_after_decay_below_one(self) -> None:
        """A 100%-win matchup decayed to weighted_games=0.8 must keep 1.0 win rate, not jump to 0.5."""
        rec = MatchupRecord(wins=10, losses=0, draws=0, weighted_wins=0.8, weighted_games=0.8)
        assert rec.weighted_win_rate == pytest.approx(1.0)

    def test_elo_overflow_and_nan_rejected_without_poisoning_priorities(self) -> None:
        """Extreme Elo diffs must not raise OverflowError; NaN/Inf Elo must be rejected."""
        selector = PFSPOpponentSelector(PFSPConfig(exploration_epsilon=0.0))
        with pytest.raises(ValueError):
            selector.register_model("bad_nan", "hex8_2p", elo=float("nan"))
        with pytest.raises(ValueError):
            selector.register_model("bad_inf", "hex8_2p", elo=float("inf"))

        selector.register_model("extreme_low", "hex8_2p", elo=-200000.0)
        selector.register_model("extreme_high", "hex8_2p", elo=200000.0)

        expected = selector._estimate_from_elo("extreme_low", "extreme_high")
        assert 0.0 <= expected <= 1.0

        chosen = selector.select_opponent("extreme_low", ["extreme_low", "extreme_high"])
        assert chosen in {"extreme_low", "extreme_high"}

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"target_win_rate": -0.1},
            {"target_win_rate": 1.1},
            {"target_win_rate": float("nan")},
            {"priority_sharpness": 0.0},
            {"priority_sharpness": -0.5},
            {"min_priority": -0.1},
            {"min_games_for_estimate": 0},
            {"decay_factor": 0.0},
            {"decay_factor": 1.5},
            {"max_opponents_tracked": 0},
            {"max_games_per_matchup": 0},
            {"exploration_epsilon": -0.1},
            {"exploration_epsilon": 1.1},
            {"zpd_elo_offset": float("nan")},
        ],
    )
    def test_pfsp_config_rejects_invalid_values(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            PFSPConfig(**kwargs)  # type: ignore[arg-type]

    def test_eviction_from_one_config_preserves_shared_model_elo_in_other_config(self) -> None:
        """Evicting a model from config A must not delete its Elo while still registered in config B."""
        selector = PFSPOpponentSelector(PFSPConfig(max_opponents_tracked=1))
        selector.register_model("shared_v1", "cfg_a", elo=1750.0)
        selector.register_model("shared_v1", "cfg_b", elo=1750.0)
        # Evict shared_v1 from cfg_a
        selector.register_model("newer_v2", "cfg_a", elo=1800.0)

        assert "shared_v1" in selector.get_available_opponents("cfg_b")
        assert selector._model_elos["shared_v1"] == pytest.approx(1750.0)

    def test_wire_pfsp_events_handles_config_key_none_elo_and_idempotency(self) -> None:
        """Event handlers must accept config_key, handle elo=None safely, and not duplicate subscriptions."""
        reset_pfsp_selector()
        subscribed: list[tuple[object, object]] = []
        fake_bus = MagicMock()
        fake_bus.subscribe.side_effect = lambda ev, fn: subscribed.append((ev, fn))

        with patch("app.coordination.event_router.get_event_bus", return_value=fake_bus):
            assert wire_pfsp_events() is True
            assert wire_pfsp_events() is True  # Second call must be idempotent

        # Only 2 subscriptions (MODEL_PROMOTED + EVALUATION_COMPLETED), not 4
        assert len(subscribed) == 2

        on_promoted = subscribed[0][1]
        on_eval = subscribed[1][1]

        # Payload uses config_key (like train.py) and elo=None
        on_promoted(
            SimpleNamespace(
                payload={"model_id": "hex8_2p_v9", "config_key": "hex8_2p", "elo": None}
            )
        )
        sel = get_pfsp_selector()
        assert "hex8_2p_v9" in sel.get_available_opponents("hex8_2p")
        assert sel._model_elos["hex8_2p_v9"] == pytest.approx(1500.0)

        # EVALUATION_COMPLETED with elo=None or NaN must not crash or overwrite Elo
        on_eval(SimpleNamespace(payload={"model_id": "hex8_2p_v9", "elo": None}))
        on_eval(SimpleNamespace(payload={"model_id": "hex8_2p_v9", "elo": float("nan")}))
        assert sel._model_elos["hex8_2p_v9"] == pytest.approx(1500.0)

    def test_bootstrap_pfsp_opponents_rejects_non_numeric_p_suffix_and_accepts_models_dir(
        self, tmp_path: Path
    ) -> None:
        """canonical_square8_temp.pth ends with 'p' but is NOT a player count and must be ignored."""
        reset_pfsp_selector()
        (tmp_path / "canonical_hex8_2p.pth").write_bytes(b"ok")
        (tmp_path / "canonical_square8_temp.pth").write_bytes(b"bad")

        count = bootstrap_pfsp_opponents(models_dir=tmp_path)
        sel = get_pfsp_selector()

        assert count == 1
        assert sel.get_available_opponents("hex8_2p") == ["canonical_hex8_2p"]
        assert sel.get_available_opponents("square8_temp") == []
