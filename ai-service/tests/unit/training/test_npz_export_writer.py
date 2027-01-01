"""The package writer publishes only completed exports, as the replay CLI does."""

from pathlib import Path

import numpy as np
import pytest

from app.training.data_quality import verify_npz_checksums
from app.training.export import NPZExportWriter
from app.utils.npz_publication import _publication_lock


def rows(value=1):
    return {
        "features": np.full((3, 8, 8), value, dtype=np.float32),
        "values": np.ones(3, dtype=np.float32),
        "policy_logits": np.ones((3, 64), dtype=np.float32),
    }


@pytest.mark.parametrize("archive", [True, False])
@pytest.mark.parametrize("failure", ["mismatch", "scalar", "reject", "partial", "busy"])
def test_failure_keeps_the_live_file(tmp_path, monkeypatch, failure, archive):
    target = tmp_path / "experimental_rows.npz"
    np.savez(target, **rows())
    before = target.read_bytes()
    writer = NPZExportWriter(target, archive_existing=archive)
    batch = rows(2)
    if failure == "mismatch":
        batch["values"] = batch["values"][:2]
    elif failure == "scalar":
        batch["values"] = np.asarray(0)
    elif failure == "reject":
        monkeypatch.setattr(writer, "_validate_npz", lambda _: {"valid": False})
    elif failure == "partial":
        def interrupted(file, **kwargs):
            if hasattr(file, "write"):
                file.write(b"partial")
            else:
                Path(file).write_bytes(b"partial")
            raise OSError("interrupted")

        monkeypatch.setattr(np, "savez_compressed", interrupted)

    if failure == "busy":
        with _publication_lock(target):
            result = writer.write(batch)
    else:
        result = writer.write(batch)
    assert not result.success and not result.validation_passed and result.errors
    assert target.read_bytes() == before
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("name", ["rows", "rows.NPZ", "rows.npz"])
def test_numpy_destination_and_distinct_archives(tmp_path, name, monkeypatch):
    monkeypatch.setattr("app.utils.npz_publication.time.strftime", lambda *args: "same")
    requested = tmp_path / name
    target = requested if name.endswith(".npz") else tmp_path / f"{name}.npz"
    if target != requested:
        requested.write_bytes(b"unrelated")
    writer = NPZExportWriter(requested)
    for value in (1, 2, 3):
        batch = rows(value)
        result = writer.write(batch, metadata={"board_type": "square8", "values": 0})
        assert result.success and result.validation_passed and result.path == target
        assert result.file_size_bytes == target.stat().st_size > 0
        assert result.sample_count == writer.validate().sample_count == 3
        assert result.array_shapes["features"] == (3, 8, 8)
        assert verify_npz_checksums(target)[0]
        with np.load(target) as data:
            assert data["board_type"].item() == "square8"
            np.testing.assert_array_equal(data["features"], batch["features"])
            np.testing.assert_array_equal(data["values"], batch["values"])
    if target != requested:
        assert requested.read_bytes() == b"unrelated"
    backups = []
    for path in tmp_path.glob(f"{target.name}.archived_*"):
        with np.load(path) as data:
            backups.append(data["features"][0, 0, 0])
    assert sorted(backups) == [1, 2]
    assert list(tmp_path.glob("*.npz")) == [target]


@pytest.mark.parametrize("field", ["values", "features"])
def test_fallback_keeps_new_destination_absent_on_invalid_input(tmp_path, monkeypatch, field):
    writer = NPZExportWriter(tmp_path / "rows.npz")
    monkeypatch.setattr(writer, "_validate_npz", writer._basic_validate_npz)
    batch = rows()
    batch[field] = batch[field][:1]
    result = writer.write(batch)
    assert not result.success and "Inconsistent sample counts" in result.errors[0]
    assert not list(tmp_path.iterdir())


def test_validation_and_archive_opt_out(tmp_path):
    target = tmp_path / "nested" / "experimental_rows.npz"
    writer = NPZExportWriter(target, archive_existing=False, validate_after_write=False, embed_checksums=False)
    for count in (2, 3):
        result = writer.write({"values": np.ones(count)})
        assert result.success and not result.validation_passed and result.sample_count == count
        assert list(target.parent.iterdir()) == [target]
        with np.load(target) as data:
            assert data.files == ["values"] and len(data["values"]) == count
