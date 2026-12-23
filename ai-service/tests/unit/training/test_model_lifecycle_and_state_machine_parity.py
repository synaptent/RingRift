"""Regression tests for model_lifecycle.py and model_state_machine.py parity/integrity fixes."""

from __future__ import annotations

import math
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.training import model_lifecycle as ml
from app.training.model_lifecycle import ModelRetentionManager, RetentionPolicy
from app.training.model_state_machine import (
    ModelLifecycleStateMachine,
    ModelState,
    PromotionControllerIntegration,
)


class TestModelLifecycleParityFixes:
    """Regression tests covering live bugs in app/training/model_lifecycle.py."""

    def test_health_check_succeeds_and_tracks_maintenance_count(self, tmp_path: Path) -> None:
        """health_check() must not fail with AttributeError on missing _maintenance_count."""
        policy = RetentionPolicy(cooldown_hours=0.0)
        manager = ModelRetentionManager(
            model_dir=tmp_path / "models",
            elo_db_path=tmp_path / "elo.db",
            policy=policy,
        )

        hc0 = manager.health_check()
        assert hc0.healthy is True, f"Expected healthy=True, got: {hc0.message}"
        assert hc0.details["maintenance_count"] == 0

        manager.check_config("square8_2p", force=True)
        hc1 = manager.health_check()
        assert hc1.healthy is True
        assert hc1.details["maintenance_count"] == 1

    def test_archive_model_normalizes_alias_prevents_traversal_and_overwrite(
        self, tmp_path: Path
    ) -> None:
        """archive_model must normalize alias keys, reject traversal, and never overwrite existing archives."""
        manager = ModelRetentionManager(
            model_dir=tmp_path / "models",
            elo_db_path=tmp_path / "elo.db",
        )

        # Archiving via alias 'sq8_2p' must land under canonical 'square8_2p'
        m1 = manager.model_dir / "dup_model.pth"
        m1.write_bytes(b"version-1")
        assert manager.archive_model(m1, "sq8_2p", reason="first") is True

        # Archiving a second file with the same filename must NOT clobber version-1
        m2 = manager.model_dir / "dup_model.pth"
        m2.write_bytes(b"version-2")
        assert manager.archive_model(m2, "square8_2p", reason="second") is True

        archived = manager.get_archived_models("square8_2p")
        assert len(archived) == 2
        contents = {p.read_bytes() for p in archived}
        assert contents == {b"version-1", b"version-2"}

        # Path traversal config_key must be rejected without writing outside archived/
        m3 = manager.model_dir / "escape.pth"
        m3.write_bytes(b"secret")
        assert manager.archive_model(m3, "../../escaped", reason="attack") is False
        assert m3.exists()
        assert not (tmp_path / "escaped" / "escape.pth").exists()

    def test_delete_archived_model_refuses_files_outside_archive_dir(
        self, tmp_path: Path
    ) -> None:
        """delete_archived_model must refuse to delete active/external files outside archived/."""
        manager = ModelRetentionManager(
            model_dir=tmp_path / "models",
            elo_db_path=tmp_path / "elo.db",
        )
        active_model = manager.model_dir / "canonical_square8_2p.pth"
        active_model.write_bytes(b"production-weights")

        assert manager.delete_archived_model(active_model) is False
        assert active_model.exists()

    def test_get_models_for_config_avoids_substring_player_collision_and_directories(
        self, tmp_path: Path
    ) -> None:
        """get_models_for_config must ignore directories and 12p false positives for 2p."""
        manager = ModelRetentionManager(
            model_dir=tmp_path / "models",
            elo_db_path=tmp_path / "elo.db",
        )
        real_2p = manager.model_dir / "canonical_square8_2p.pth"
        real_2p.write_bytes(b"ok")
        fake_12p = manager.model_dir / "model_square8_12p.pth"
        fake_12p.write_bytes(b"wrong-players")
        fake_dir = manager.model_dir / "dir_square8_2p.pth"
        fake_dir.mkdir()

        found = manager.get_models_for_config("square8_2p")
        assert found == [real_2p]

    def test_retention_policy_validates_bounds_and_culler_clamps_keep_fraction(
        self, tmp_path: Path
    ) -> None:
        """RetentionPolicy must reject invalid limits/NaN and _get_culler must clamp keep_fraction <= 1.0."""
        with pytest.raises(ValueError, match="max_models_per_config"):
            RetentionPolicy(max_models_per_config=0)
        with pytest.raises(ValueError, match="cooldown_hours"):
            RetentionPolicy(cooldown_hours=-1.0)
        with pytest.raises(ValueError, match="archive_after_days"):
            RetentionPolicy(archive_after_days=-1)
        with pytest.raises(ValueError, match="min_elo_for_retention"):
            RetentionPolicy(min_elo_for_retention=float("nan"))

        policy = RetentionPolicy(max_models_per_config=10, keep_top_by_elo=25)
        manager = ModelRetentionManager(
            model_dir=tmp_path / "models",
            elo_db_path=tmp_path / "elo.db",
            policy=policy,
        )
        with patch("app.tournament.model_culling.ModelCullingController") as mock_ctrl:
            manager._get_culler()
            mock_ctrl.assert_called_once()
            keep_frac = mock_ctrl.call_args.kwargs["keep_fraction"]
            assert 0.0 <= keep_frac <= 1.0

    def test_validate_model_robustness_fails_closed_on_exception_and_nan(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Validation errors or NaN robustness scores must fail closed (passed=False)."""
        manager = ModelRetentionManager(
            model_dir=tmp_path / "models",
            elo_db_path=tmp_path / "elo.db",
        )
        model_file = manager.model_dir / "canonical_square8_2p.pth"
        model_file.write_bytes(b"weights")

        with pytest.raises(ValueError, match="num_positions"):
            manager.validate_model_robustness(model_file, "square8_2p", num_positions=0)
        with pytest.raises(ValueError, match="min_robustness"):
            manager.validate_model_robustness(model_file, "square8_2p", min_robustness=float("nan"))

        monkeypatch.setattr(ml, "HAS_ADVERSARIAL_VALIDATION", True)
        monkeypatch.setattr(ml, "AdversarialConfig", MagicMock())
        monkeypatch.setattr(ml, "AdversarialStrategy", MagicMock())

        # Case 1: Generator raises runtime error -> must fail closed!
        exploding_gen = MagicMock(side_effect=RuntimeError("boom"))
        monkeypatch.setattr(ml, "AdversarialGenerator", exploding_gen)
        res_err = manager.validate_model_robustness(model_file, "square8_2p")
        assert res_err["passed"] is False
        assert res_err["robustness_score"] == 0.0

        # Case 2: Generator returns NaN robustness -> must fail closed with finite score!
        nan_gen_instance = MagicMock()
        nan_gen_instance.generate.return_value = [object()]
        nan_gen_instance.evaluate_model_robustness.return_value = {
            "robustness": float("nan"),
            "avg_uncertainty": float("inf"),
        }
        monkeypatch.setattr(ml, "AdversarialGenerator", MagicMock(return_value=nan_gen_instance))
        res_nan = manager.validate_model_robustness(model_file, "square8_2p")
        assert res_nan["passed"] is False
        assert math.isfinite(res_nan["robustness_score"])
        assert math.isfinite(res_nan["avg_uncertainty"])

    def test_archive_model_rejects_directory_path(self, tmp_path: Path) -> None:
        """archive_model must reject directory paths rather than moving whole directories."""
        manager = ModelRetentionManager(
            model_dir=tmp_path / "models",
            elo_db_path=tmp_path / "elo.db",
        )
        subdir = manager.model_dir / "not_a_file"
        subdir.mkdir()

        assert manager.archive_model(subdir, "square8_2p") is False
        assert subdir.exists()


class TestModelStateMachineParityFixes:
    """Regression tests covering live bugs in app/training/model_state_machine.py."""

    def test_rollback_is_atomic_when_target_missing_and_rejects_self_rollback(self) -> None:
        """Failed rollback must NOT demote current production model; self-rollback returns False."""
        lc = ModelLifecycleStateMachine()
        lc.register_model("model_v42", initial_state=ModelState.PRODUCTION)

        # Missing target must return False AND leave model_v42 safely in PRODUCTION
        assert lc.rollback("model_v42", "nonexistent_target", reason="bad") is False
        assert lc.get_state("model_v42") == ModelState.PRODUCTION
        assert lc.get_model_history("model_v42") == []

        # Self-rollback must be a no-op returning False
        assert lc.rollback("model_v42", "model_v42", reason="self") is False
        assert lc.get_state("model_v42") == ModelState.PRODUCTION
        assert lc.get_model_history("model_v42") == []

    def test_rollback_notifies_transition_listeners_for_restored_model(self) -> None:
        """Rollback must notify transition listeners for both demoted and restored models."""
        lc = ModelLifecycleStateMachine()
        lc.register_model("model_v41", initial_state=ModelState.ARCHIVED)
        lc.register_model("model_v42", initial_state=ModelState.PRODUCTION)

        events: list[tuple[str, ModelState, ModelState]] = []
        lc.add_transition_listener(lambda mid, f, t, _r: events.append((mid, f, t)))

        assert lc.rollback("model_v42", "model_v41", reason="regression") is True
        assert ("model_v42", ModelState.PRODUCTION, ModelState.ROLLED_BACK) in events
        assert ("model_v41", ModelState.ARCHIVED, ModelState.PRODUCTION) in events

    def test_get_model_history_handles_zero_and_negative_limit_and_returns_copies(self) -> None:
        """limit=0 must return []; negative limit raises ValueError; returned dicts must be copies."""
        lc = ModelLifecycleStateMachine()
        lc.register_model("m1")
        lc.transition("m1", ModelState.TRAINED, reason="done")

        assert lc.get_model_history("m1", limit=0) == []
        with pytest.raises(ValueError, match="limit"):
            lc.get_model_history("m1", limit=-1)

        hist = lc.get_model_history("m1", limit=10)
        assert len(hist) == 1
        hist[0]["reason"] = "tampered"
        assert lc.get_model_history("m1", limit=10)[0]["reason"] == "done"

    def test_to_dict_and_register_model_do_not_alias_mutable_state(self) -> None:
        """Mutating caller metadata or to_dict() output must not corrupt internal record state."""
        lc = ModelLifecycleStateMachine()
        meta = {"elo": 1600}
        rec = lc.register_model("m1", metadata=meta)
        meta["elo"] = 9999
        assert rec.metadata["elo"] == 1600

        lc.transition("m1", ModelState.TRAINED, reason="ok")
        d = rec.to_dict()
        d["history"].clear()
        d["metadata"]["elo"] = 0
        assert len(rec.history) == 1
        assert rec.metadata["elo"] == 1600

    def test_register_model_validates_id_and_state_without_poisoning_registry(self) -> None:
        """Invalid model_id or non-ModelState raises ValueError without leaving poisoned records."""
        lc = ModelLifecycleStateMachine()
        with pytest.raises(ValueError, match="model_id"):
            lc.register_model("")
        with pytest.raises(ValueError, match="model_id"):
            lc.register_model("   ")

        with pytest.raises(ValueError, match="ModelState"):
            lc.register_model("poisoned", initial_state="training")  # type: ignore[arg-type]
        assert lc.get_record("poisoned") is None

        lc.register_model("m1")
        with pytest.raises(ValueError, match="ModelState"):
            lc.transition("m1", "trained")  # type: ignore[arg-type]

    def test_add_transition_listener_deduplicates_and_snapshots_during_notify(self) -> None:
        """Duplicate listeners are ignored; adding a listener inside a callback must not re-fire."""
        lc = ModelLifecycleStateMachine()
        lc.register_model("m1")

        calls: list[str] = []

        def late_listener(mid: str, _f: ModelState, _t: ModelState, _r: str) -> None:
            calls.append(f"late:{mid}")

        def primary_listener(mid: str, _f: ModelState, _t: ModelState, _r: str) -> None:
            calls.append(f"primary:{mid}")
            lc.add_transition_listener(late_listener)

        lc.add_transition_listener(primary_listener)
        lc.add_transition_listener(primary_listener)  # Duplicate

        lc.transition("m1", ModelState.TRAINED)
        assert calls == ["primary:m1"]

    def test_wire_promotion_controller_is_idempotent_and_get_production_returns_latest(self) -> None:
        """Double-wiring must not double-trigger updates; get_production_model returns latest promoted."""
        lc = ModelLifecycleStateMachine()
        integration = PromotionControllerIntegration(lifecycle=lc)

        controller = MagicMock()
        controller.execute_promotion = lambda decision, dry_run=False: True

        integration.wire_promotion_controller(controller)
        integration.wire_promotion_controller(controller)  # Second wire must be idempotent

        with patch.object(integration, "_update_state_from_decision") as mock_update:
            decision = MagicMock(model_id="m_new")
            assert controller.execute_promotion(decision) is True
            mock_update.assert_called_once_with(decision)

        # Most recently updated PRODUCTION model must be returned by get_production_model()
        r1 = lc.register_model("old_prod", initial_state=ModelState.PRODUCTION)
        r1.updated_at = time.time() - 100.0
        r2 = lc.register_model("new_prod", initial_state=ModelState.PRODUCTION)
        r2.updated_at = time.time()
        assert lc.get_production_model() == "new_prod"
