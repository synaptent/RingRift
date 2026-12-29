"""Regression tests for train_validation.py and unified_model_store.py parity/integrity fixes."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from app.training.model_registry import ModelStage
from app.training.train_validation import (
    _validate_single_file,
    validate_data_checksums,
    validate_npz_structure_files,
    validate_training_data,
    validate_training_data_files,
    validate_training_data_freshness,
)
from app.training.unified_model_store import (
    ModelStoreStage,
    ModelStoreType,
    UnifiedModelStore,
    _parse_config_from_name,
)


class TestUnifiedModelStoreParityFixes:
    """End-to-end tests covering live ModelRegistry contract bugs in unified_model_store.py."""

    def test_register_and_get_end_to_end_with_real_model_registry(self, tmp_path: Path) -> None:
        """register() and get() must work end-to-end against real ModelRegistry."""
        model_file = tmp_path / "hex8_2p_v1.pth"
        torch.save({"w": torch.ones(2)}, model_file)

        store = UnifiedModelStore(registry_dir=tmp_path / "registry")
        with patch.object(store, "_register_composite_participant"):
            model_id, version = store.register(
                name="hex8_2p_v1",
                model_path=model_file,
                model_type=ModelStoreType.POLICY_VALUE,
                elo=1620.0,
                win_rate=0.65,
            )

        assert version == 1
        info = store.get(model_id, version)
        assert info is not None
        assert info.model_id == model_id
        assert info.version == 1
        assert info.stage == ModelStoreStage.DEVELOPMENT
        assert info.model_path != ""
        assert Path(info.model_path).exists()
        assert info.elo == pytest.approx(1620.0)
        assert info.win_rate == pytest.approx(0.65)
        assert isinstance(info.created_at, str)

    def test_promote_end_to_end_with_real_model_registry_and_latest_version(
        self, tmp_path: Path
    ) -> None:
        """promote() must resolve latest version when version=None and invoke real registry.promote()."""
        model_file = tmp_path / "sq8_2p_v1.pth"
        torch.save({"w": torch.ones(2)}, model_file)

        store = UnifiedModelStore(registry_dir=tmp_path / "registry")
        with patch.object(store, "_register_composite_participant"):
            model_id, _ = store.register(name="sq8_2p_v1", model_path=model_file, elo=1550.0)

        assert store.promote(model_id, "staging") is True
        staging_info = store.get(model_id)
        assert staging_info is not None
        assert staging_info.stage == ModelStoreStage.STAGING

        assert store.promote(model_id, ModelStoreStage.PRODUCTION) is True
        prod_info = store.get(model_id)
        assert prod_info is not None
        assert prod_info.stage == ModelStoreStage.PRODUCTION
        assert store.get_stats()["models_promoted"] == 2

    def test_list_models_end_to_end_with_real_model_registry_and_limit(
        self, tmp_path: Path
    ) -> None:
        """list_models() must parse dict entries returned by real ModelRegistry.list_models()."""
        f1 = tmp_path / "m1.pth"
        f2 = tmp_path / "m2.pth"
        torch.save({"w": torch.ones(1)}, f1)
        torch.save({"w": torch.zeros(1)}, f2)

        store = UnifiedModelStore(registry_dir=tmp_path / "registry")
        with patch.object(store, "_register_composite_participant"):
            store.register(name="hex8_2p_a", model_path=f1, elo=1510.0, win_rate=0.55)
            store.register(name="hex8_2p_b", model_path=f2, elo=1610.0, win_rate=0.70)

        listed = store.list_models(stage=ModelStoreStage.DEVELOPMENT)
        assert len(listed) == 2
        names = {m.name for m in listed}
        assert names == {"hex8_2p_a", "hex8_2p_b"}
        assert all(m.model_path for m in listed)
        assert all(m.elo is not None for m in listed)

        assert store.list_models(limit=0) == []
        assert store.list_models(limit=-5) == []

    def test_get_production_respects_config_key_filter_with_real_registry(
        self, tmp_path: Path
    ) -> None:
        """get_production(config_key=...) must filter production models by config_key."""
        f_hex = tmp_path / "hex8_4p_v1.pth"
        torch.save({"w": torch.ones(1)}, f_hex)

        store = UnifiedModelStore(registry_dir=tmp_path / "registry")
        with patch.object(store, "_register_composite_participant"):
            mid, ver = store.register(name="hex8_4p_v1", model_path=f_hex, elo=1700.0)
        assert store.promote(mid, "staging", ver) is True
        assert store.promote(mid, "production", ver) is True

        # Matching config_key returns the production model
        matched = store.get_production("hex8_4p")
        assert matched is not None
        assert matched.model_id == mid

        # Non-matching config_key must return None (NOT the hex8_4p model!)
        assert store.get_production("square8_2p") is None

    def test_register_preserves_zero_metrics_and_rejects_nan(self, tmp_path: Path) -> None:
        """register() must preserve elo=0.0 and win_rate=0.0 and reject NaN/Inf metrics."""
        f_zero = tmp_path / "zero_metrics.pth"
        torch.save({"w": torch.ones(1)}, f_zero)

        store = UnifiedModelStore(registry_dir=tmp_path / "registry")
        with patch.object(store, "_register_composite_participant"):
            mid, ver = store.register(
                name="sq8_2p_zero",
                model_path=f_zero,
                elo=0.0,
                win_rate=0.0,
            )

        info = store.get(mid, ver)
        assert info is not None
        assert info.elo == 0.0
        assert info.win_rate == 0.0

        with pytest.raises(ValueError, match="elo"):
            store.register(name="sq8_2p_nan", model_path=f_zero, elo=float("nan"))
        with pytest.raises(ValueError, match="win_rate"):
            store.register(name="sq8_2p_nan_wr", model_path=f_zero, win_rate=float("nan"))

    @staticmethod
    def _register_copy(store: UnifiedModelStore, source: Path) -> tuple[str, int]:
        with patch.object(store, "_emit_model_event"), patch.object(store, "_register_composite_participant"):
            return store.register("synthetic", source)

    def test_load_registered_version_or_latest_from_storage(self, tmp_path: Path) -> None:
        store = UnifiedModelStore(tmp_path / "registry")
        source = tmp_path / "weights.pt"
        for value in (1, 2):
            torch.save({"w": torch.tensor([value])}, source)
            mid, version = self._register_copy(store, source)
            assert version == value

        # The registry owns copies. Neither selection should consult the original.
        torch.save({"w": torch.tensor([3])}, source)
        reader = UnifiedModelStore(tmp_path / "registry")
        first = reader.load_model(mid, version=1)
        latest = reader.load_model(mid, device="cpu")
        assert first is not None and latest is not None
        assert first["w"].item() == 1
        assert latest["w"].item() == 2
        assert latest["w"].device.type == "cpu"
        assert reader.load_model(mid, version=3) is None
        assert reader.load_model("missing") is None
        assert reader.load_model(mid, version=1, device="not-a-device") is None
        assert reader.get_stats()["models_loaded"] == 2
        assert reader.get_stats()["loader_available"] is True
        assert store.get_stats()["models_loaded"] == 0

    def test_load_production_version_with_matching_sidecar(self, tmp_path: Path) -> None:
        from app.utils.torch_utils import write_checksum_file

        store = UnifiedModelStore(tmp_path / "registry")
        source = tmp_path / "weights.pt"
        torch.save({"w": torch.ones(1)}, source)
        mid, first = self._register_copy(store, source)
        with patch.object(store, "_emit_model_event"):
            assert store.promote(mid, "staging", first)
            assert store.promote(mid, "production", first)
        torch.save({"w": torch.zeros(1)}, source)
        self._register_copy(store, source)

        production = store.get_production()
        assert production is not None and production.version == first
        write_checksum_file(production.model_path)
        weights = store.load_model(production.model_id, production.version)
        assert weights is not None and weights["w"].item() == 1

    def test_skip_model_loader_without_torch(self, tmp_path: Path) -> None:
        with patch("app.training.unified_model_store.HAS_TORCH", False):
            store = UnifiedModelStore(tmp_path / "registry")
            assert store.load_model("synthetic") is None
            assert store.get_stats()["loader_available"] is False
            assert store.get_stats()["registry_available"] is False

    @pytest.mark.parametrize("version", [True, 2**63])
    def test_load_rejects_invalid_version(self, tmp_path: Path, version: int) -> None:
        store = UnifiedModelStore(tmp_path / "registry")
        source = tmp_path / "weights.pt"
        torch.save({"w": torch.ones(1)}, source)
        mid, _ = self._register_copy(store, source)
        assert store.load_model(mid, version) is None
        assert store.get_stats()["models_loaded"] == 0

    @pytest.mark.parametrize("problem", ["replaced", "missing", "sidecar", "pickled", "null"])
    def test_bad_registered_copy_is_not_counted(self, tmp_path: Path, problem: str) -> None:
        store = UnifiedModelStore(tmp_path / "registry")
        source = tmp_path / "weights.pth"
        if problem == "pickled":
            torch.save({"model": torch.nn.Linear(1, 1)}, source)
        else:
            torch.save(None if problem == "null" else {"w": torch.ones(1)}, source)
        mid, version = self._register_copy(store, source)

        info = store.get(mid, version)
        assert info is not None
        stored = Path(info.model_path)
        if problem == "replaced":
            torch.save({"w": torch.zeros(1)}, stored)
        elif problem == "missing":
            stored.rename(stored.with_suffix(".moved"))
        elif problem == "sidecar":
            Path(f"{stored}.sha256").write_text("0" * 64)

        assert store.load_model(mid, version) is None
        assert store.get_stats()["models_loaded"] == 0

    def test_load_model_does_not_increment_counter_on_failed_direct_load(
        self, tmp_path: Path
    ) -> None:
        """Failed direct checkpoint load must NOT increment models_loaded counter."""
        bad_file = tmp_path / "corrupt.pth"
        bad_file.write_bytes(b"not a valid torch checkpoint")

        store = UnifiedModelStore(registry_dir=tmp_path / "registry")
        with patch.object(store, "_register_composite_participant"):
            mid, ver = store.register(name="sq8_2p_bad", model_path=bad_file)

        loaded = store.load_model(mid, ver)

        assert loaded is None
        assert store.get_stats()["models_loaded"] == 0

    def test_map_stage_maps_all_model_stages_without_rollback_crash(self, tmp_path: Path) -> None:
        """_map_stage must accurately map STAGING/PRODUCTION/ARCHIVED instead of crashing on ROLLBACK."""
        store = UnifiedModelStore(registry_dir=tmp_path / "registry")
        assert store._map_stage(ModelStage.STAGING) == ModelStoreStage.STAGING
        assert store._map_stage(ModelStage.PRODUCTION) == ModelStoreStage.PRODUCTION
        assert store._map_stage(ModelStage.ARCHIVED) == ModelStoreStage.ARCHIVED

    def test_parse_config_from_name_rejects_invalid_player_counts(self) -> None:
        """_parse_config_from_name must accept only valid RingRift player counts 2, 3, or 4."""
        assert _parse_config_from_name("hex8_2p_v1") == ("hex8", 2)
        assert _parse_config_from_name("sq19_4p_best") == ("square19", 4)
        assert _parse_config_from_name("sq8_1p_invalid") is None
        assert _parse_config_from_name("hex8_9p_invalid") is None
        assert _parse_config_from_name("hex8_0p_invalid") is None

    def test_register_and_promote_rollback_stage_graceful(self, tmp_path: Path) -> None:
        """ModelStoreStage.ROLLBACK must map safely to ARCHIVED without crashing on missing enum."""
        f = tmp_path / "rb.pth"
        torch.save({"w": torch.ones(1)}, f)

        store = UnifiedModelStore(registry_dir=tmp_path / "registry")
        with patch.object(store, "_register_composite_participant"):
            mid, ver = store.register(
                name="sq8_2p_rb",
                model_path=f,
                initial_stage=ModelStoreStage.DEVELOPMENT,
            )
        assert store.promote(mid, ModelStoreStage.ROLLBACK, ver) is True


class TestTrainValidationParityFixes:
    """Tests covering live bugs in app/training/train_validation.py."""

    def test_validate_training_data_files_flags_missing_files(self, tmp_path: Path) -> None:
        """Missing files must be reported as invalid and raise ValueError when fail_on_invalid=True."""
        missing = str(tmp_path / "does_not_exist.npz")

        results = validate_training_data_files([missing], fail_on_invalid=False)
        assert len(results) == 1
        assert results[0].valid is False
        assert any("not found" in msg.lower() for msg in results[0].issues)

        with pytest.raises(ValueError, match="validation failed"):
            validate_training_data_files([missing], fail_on_invalid=True)

    def test_validate_training_data_flags_missing_files_as_invalid(self, tmp_path: Path) -> None:
        """validate_training_data must NOT report all_valid=True when input paths do not exist."""
        missing = str(tmp_path / "missing_dataset.npz")

        res = validate_training_data(
            data_paths=[missing],
            check_freshness=False,
            fail_on_invalid=False,
        )
        assert res.all_valid is False
        assert len(res.errors) >= 1

        with pytest.raises(ValueError, match="validation failed"):
            validate_training_data(
                data_paths=[missing],
                check_freshness=False,
                fail_on_invalid=True,
            )

    def test_validate_single_file_returns_string_issues(self, tmp_path: Path) -> None:
        """_validate_single_file must convert ValidationIssue objects to strings for ValidationResult.issues."""
        bad_npz = tmp_path / "bad_values.npz"
        np.savez_compressed(bad_npz, values=np.array([0.5, 9.9, -5.0], dtype=np.float32))

        _, vr = _validate_single_file(str(bad_npz))
        assert vr.valid is False
        assert len(vr.issues) >= 1
        assert all(isinstance(issue, str) for issue in vr.issues)

    def test_validate_training_data_freshness_rejects_invalid_max_age(self) -> None:
        """validate_training_data_freshness must reject non-positive or non-finite max_age_hours."""
        with pytest.raises(ValueError, match="max_age_hours"):
            validate_training_data_freshness("square8", 2, max_age_hours=0.0)
        with pytest.raises(ValueError, match="max_age_hours"):
            validate_training_data_freshness("square8", 2, max_age_hours=-2.0)
        with pytest.raises(ValueError, match="max_age_hours"):
            validate_training_data_freshness("square8", 2, max_age_hours=float("nan"))

    def test_validate_structure_and_checksums_flag_missing_files(self, tmp_path: Path) -> None:
        """Structure and checksum validators must report missing paths as invalid when enabled."""
        missing = str(tmp_path / "missing.npz")

        struct_res = validate_npz_structure_files([missing], fail_on_invalid=False)
        assert missing in struct_res
        assert struct_res[missing].valid is False
        with pytest.raises(ValueError, match="structure validation FAILED"):
            validate_npz_structure_files([missing], fail_on_invalid=True)

        csum_res = validate_data_checksums([missing], fail_on_mismatch=False)
        assert missing in csum_res
        assert csum_res[missing][0] is False
        with pytest.raises(ValueError, match="checksum verification failed"):
            validate_data_checksums([missing], fail_on_mismatch=True)
