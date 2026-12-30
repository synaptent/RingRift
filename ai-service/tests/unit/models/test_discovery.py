"""Tests for app.models.discovery module.

Tests model discovery functionality including board type detection,
sidecar file handling, and model enumeration.
"""

import json
import tempfile
from pathlib import Path

import pytest

from app.models.discovery import (
    ModelInfo,
    detect_board_type_from_name,
    discover_models,
    find_canonical_models,
    generate_all_sidecars,
    get_model_info,
    read_model_sidecar,
    write_model_sidecar,
)


class TestDetectBoardTypeFromName:
    """Tests for detect_board_type_from_name function."""

    def test_detect_square8_variants(self):
        """Test detection of square8 board type."""
        test_cases = [
            "model_sq8_2p.pth",
            "ringrift_square8_v1.pth",
            "canonical_8x8_model.pth",
            "model_square_8_2p.pth",
            "square-8_4p.pth",
            "sq8_production.pth",
        ]
        for name in test_cases:
            board_type, _ = detect_board_type_from_name(name)
            assert board_type == "square8", f"Failed for {name}"

    def test_detect_square19_variants(self):
        """Test detection of square19 board type."""
        test_cases = [
            "model_sq19_2p.pth",
            "ringrift_square19_v2.pth",
            "canonical_19x19_model.pth",
            "model_square_19_3p.pth",
            "square-19_2p.pth",
        ]
        for name in test_cases:
            board_type, _ = detect_board_type_from_name(name)
            assert board_type == "square19", f"Failed for {name}"

    def test_detect_hexagonal_variants(self):
        """Test detection of hexagonal board type."""
        test_cases = [
            "model_hex_2p.pth",
            "hexagonal_v1.pth",
            "hex24_production.pth",
            "fullhex_3p.pth",
        ]
        for name in test_cases:
            board_type, _ = detect_board_type_from_name(name)
            assert board_type == "hexagonal", f"Failed for {name}"

    @pytest.mark.parametrize("alias", ["hex8", "hex_8", "hex-8", "smallhex", "small_hex", "HEX8"])
    def test_detect_small_hex_variants(self, alias):
        assert detect_board_type_from_name(f"{alias}_production.pth") == ("hex8", 2)
        assert detect_board_type_from_name(f"nnue_{alias}_4p.pt") == ("hex8", 4)

    def test_detect_num_players(self):
        """Test detection of number of players."""
        test_cases = [
            ("model_sq8_2p.pth", 2),
            ("model_sq8_3p.pth", 3),
            ("model_sq8_4p.pth", 4),
            ("2p_model.pth", 2),
            ("3p_model.pth", 3),
            ("4p_model.pth", 4),
        ]
        for name, expected in test_cases:
            _, num_players = detect_board_type_from_name(name)
            assert num_players == expected, f"Failed for {name}"

    def test_default_num_players(self):
        """Test that unknown patterns default to 2 players."""
        _, num_players = detect_board_type_from_name("unknown_model.pth")
        assert num_players == 2

    def test_legacy_ringrift_model(self):
        """Test legacy ringrift_v* models default to square8."""
        board_type, _ = detect_board_type_from_name("ringrift_v3.pth")
        assert board_type == "square8"


class TestModelEnumeration:
    @pytest.mark.parametrize(("kind", "suffix"), [("nn", ".pth"), ("nnue", ".pt")])
    def test_board_filters_and_sidecars_agree_for_both_hex_boards(self, tmp_path, kind, suffix):
        folder = tmp_path if kind == "nn" else tmp_path / "nnue"
        folder.mkdir(exist_ok=True)
        small = folder / f"canonical_hex8_3p{suffix}"
        full = folder / f"canonical_hexagonal_3p{suffix}"
        other = folder / f"ringrift_hex8_4p_v9{suffix}"
        for path in (small, full, other, folder / f".hidden_hex8_3p{suffix}"):
            path.write_bytes(b"weights")

        found = discover_models(tmp_path, board_type="hex8", num_players=3, generate_sidecars=True)
        assert [(m.path, m.model_type, m.source) for m in found] == [(str(small), kind, "sidecar")]
        assert read_model_sidecar(small)["board_type"] == "hex8"
        assert read_model_sidecar(full) is None
        assert read_model_sidecar(other) is None
        assert generate_all_sidecars(tmp_path) == 2
        assert generate_all_sidecars(tmp_path) == 0
        assert read_model_sidecar(full)["board_type"] == "hexagonal"
        assert read_model_sidecar(other)["num_players"] == 4
        assert [m.path for m in discover_models(tmp_path, board_type="hexagonal")] == [str(full)]
        assert {m.path for m in discover_models(tmp_path, model_type=kind)} == {
            str(small), str(full), str(other),
        }

    def test_discovery_matches_canonical_inventory_without_sidecars(self, tmp_path):
        from app.coordination.config_key import get_all_config_keys

        for key in get_all_config_keys():
            (tmp_path / f"canonical_{key}.pth").write_bytes(b"synthetic")

        found = discover_models(tmp_path)
        expected = find_canonical_models(tmp_path)
        assert len(found) == len(expected) == 12
        assert {(m.board_type, m.num_players): Path(m.path) for m in found} == expected
        assert not list(tmp_path.glob("*.json"))

    def test_explicit_sidecar_takes_priority_and_partial_sidecars_are_kept(self, tmp_path):
        explicit = tmp_path / "model_hex8_2p.pth"
        partial = tmp_path / "model_hex8_4p.pth"
        for path in (explicit, partial):
            path.write_bytes(b"weights")
        write_model_sidecar(explicit, board_type="square19", num_players=3)
        metadata = Path(f"{partial}.json")
        original = b'{"elo": 1540, "note": "manual"}'
        metadata.write_bytes(original)

        by_path = {Path(m.path): m for m in discover_models(tmp_path, generate_sidecars=True)}
        assert (by_path[explicit].board_type, by_path[explicit].num_players) == ("square19", 3)
        assert metadata.read_bytes() == original
        assert (by_path[partial].board_type, by_path[partial].elo) == ("hex8", 1540)
        assert by_path[partial].source == "filename"

    def test_broken_sidecar_links_are_never_replaced_by_automatic_generation(self, tmp_path):
        path = tmp_path / "canonical_hex8_2p.pth"
        path.write_bytes(b"weights")
        metadata = Path(f"{path}.json")
        metadata.symlink_to(tmp_path / "unmounted.json")
        assert generate_all_sidecars(tmp_path) == 0
        info, = discover_models(tmp_path, generate_sidecars=True)
        assert (info.source, info.board_type) == ("filename", "hex8")
        assert metadata.is_symlink()

    def test_partial_sidecar_keeps_explicit_fields_and_fills_gaps(self, tmp_path):
        for index, (metadata, expected) in enumerate([
            ({"num_players": 3}, ("hex8", 3)),
            ({"board_type": "square19"}, ("square19", 4)),
        ]):
            path = tmp_path / f"model{index}_hex8_4p.pth"
            path.write_bytes(b"weights")
            Path(f"{path}.json").write_text(json.dumps(metadata))
            info = get_model_info(path)
            assert (info.board_type, info.num_players) == expected

    def test_checkpoint_fallback_keeps_explicit_player_and_version_metadata(self, tmp_path, monkeypatch):
        path = tmp_path / "unlabelled_4p.pth"
        path.write_bytes(b"weights")
        monkeypatch.setattr(
            "app.models.discovery.extract_metadata_from_checkpoint",
            lambda _: {"board_type": "hex8", "architecture_version": "older"},
        )
        info = get_model_info(path)
        assert (info.source, info.board_type, info.num_players) == ("checkpoint", "hex8", 4)
        Path(f"{path}.json").write_text('{"num_players": 3, "architecture_version": "v5"}')
        info = get_model_info(path)
        assert (info.board_type, info.num_players, info.architecture_version) == ("hex8", 3, "v5")

    def test_model_family_filters_hidden_files_and_unknown_fallback(self, tmp_path, monkeypatch):
        monkeypatch.setattr("app.models.discovery.extract_metadata_from_checkpoint", lambda _: None)
        folder = tmp_path / "nnue"
        folder.mkdir()
        normal = tmp_path / "canonical_hex8_2p.pth"
        unknown = folder / "mystery.pt"
        for path in (normal, unknown, folder / ".staging.pt", tmp_path / "ignored.pt"):
            path.write_bytes(b"weights")
        assert [m.path for m in discover_models(tmp_path, model_type="nn")] == [str(normal)]
        assert discover_models(tmp_path, model_type="nnue") == []
        found = discover_models(tmp_path, model_type="nnue", include_unknown=True, generate_sidecars=True)
        assert [(m.path, m.board_type) for m in found] == [(str(unknown), "unknown")]
        assert read_model_sidecar(unknown) is None
        assert discover_models(tmp_path, model_type="nnue") == []
        assert discover_models(tmp_path, model_type="unsupported") == []


class TestModelInfo:
    """Tests for ModelInfo dataclass."""

    def test_to_dict(self):
        """Test ModelInfo serialization to dict."""
        info = ModelInfo(
            path="/path/to/model.pth",
            name="model",
            model_type="nn",
            board_type="square8",
            num_players=2,
            elo=1500.0,
        )
        d = info.to_dict()
        assert d["path"] == "/path/to/model.pth"
        assert d["board_type"] == "square8"
        assert d["elo"] == 1500.0

    def test_from_dict(self):
        """Test ModelInfo deserialization from dict."""
        data = {
            "path": "/path/to/model.pth",
            "name": "model",
            "model_type": "nn",
            "board_type": "square8",
            "num_players": 2,
        }
        info = ModelInfo.from_dict(data)
        assert info.path == "/path/to/model.pth"
        assert info.board_type == "square8"

    def test_from_dict_ignores_extra_fields(self):
        """Test that from_dict ignores unknown fields."""
        data = {
            "path": "/path/to/model.pth",
            "name": "model",
            "model_type": "nn",
            "board_type": "square8",
            "unknown_field": "ignored",
        }
        info = ModelInfo.from_dict(data)
        assert info.board_type == "square8"
        assert not hasattr(info, "unknown_field")


class TestSidecarFiles:
    """Tests for sidecar file reading and writing."""

    def test_write_sidecar(self):
        """Test writing a model sidecar file."""
        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
            model_path = Path(f.name)

        try:
            sidecar_path = write_model_sidecar(
                model_path,
                board_type="square8",
                num_players=2,
                elo=1500.0,
                architecture_version="v2",
            )

            assert sidecar_path.exists()
            with open(sidecar_path) as f:
                data = json.load(f)

            assert data["board_type"] == "square8"
            assert data["num_players"] == 2
            assert data["elo"] == 1500.0
            assert data["architecture_version"] == "v2"
            assert "created_at" in data
        finally:
            model_path.unlink(missing_ok=True)
            sidecar_path.unlink(missing_ok=True)

    def test_read_sidecar(self):
        """Test reading a model sidecar file."""
        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
            model_path = Path(f.name)
        sidecar_path = Path(str(model_path) + ".json")

        try:
            # Write sidecar manually
            sidecar_data = {
                "board_type": "hexagonal",
                "num_players": 4,
                "elo": 1600.0,
            }
            with open(sidecar_path, "w") as f:
                json.dump(sidecar_data, f)

            # Read it back
            data = read_model_sidecar(model_path)
            assert data is not None
            assert data["board_type"] == "hexagonal"
            assert data["num_players"] == 4
        finally:
            model_path.unlink(missing_ok=True)
            sidecar_path.unlink(missing_ok=True)

    def test_read_missing_sidecar(self):
        """Test reading sidecar that doesn't exist returns None."""
        data = read_model_sidecar(Path("/nonexistent/model.pth"))
        assert data is None

    def test_write_sidecar_with_extra_metadata(self):
        """Test writing sidecar with extra metadata."""
        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
            model_path = Path(f.name)

        try:
            sidecar_path = write_model_sidecar(
                model_path,
                board_type="square8",
                num_players=2,
                extra_metadata={
                    "training_epochs": 100,
                    "dataset_size": 50000,
                },
            )

            with open(sidecar_path) as f:
                data = json.load(f)

            assert data["training_epochs"] == 100
            assert data["dataset_size"] == 50000
        finally:
            model_path.unlink(missing_ok=True)
            sidecar_path.unlink(missing_ok=True)
