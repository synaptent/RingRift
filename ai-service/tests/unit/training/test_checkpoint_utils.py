"""Checkpoint writers must not consume another writer's temporary file."""

import pytest
import torch

from app.training import checkpoint_utils as checkpoints


@pytest.mark.parametrize("suffix", [".tmp", ".in-progress"])
def test_no_output_cannot_publish_a_stale_file(tmp_path, suffix):
    target = tmp_path / "epoch.pt"
    target.write_bytes(b"previous")
    other = tmp_path / ("epoch.pt" + suffix)
    other.write_bytes(b"not this save")
    with pytest.raises(RuntimeError, match="Failed to save"):
        checkpoints.atomic_save(lambda path: None, target, temp_suffix=suffix, sync_to_disk=False)
    assert target.read_bytes() == b"previous"
    assert other.read_bytes() == b"not this save"
    assert set(tmp_path.iterdir()) == {target, other}


@pytest.mark.parametrize("suffix", ["", ".tmp"])
def test_failed_write_cannot_remove_the_target_or_a_sibling(tmp_path, suffix):
    target = tmp_path / "epoch.pt"
    target.write_bytes(b"previous")
    other = tmp_path / "epoch.pt.tmp"
    other.write_bytes(b"other")

    def interrupt(path):
        path.write_bytes(b"partial")
        raise OSError("out of space")

    with pytest.raises(RuntimeError, match="out of space"):
        checkpoints.atomic_save(interrupt, target, temp_suffix=suffix)
    assert target.read_bytes() == b"previous"
    assert other.read_bytes() == b"other"
    assert set(tmp_path.iterdir()) == {target, other}


def test_interleaved_saves_publish_their_own_bytes(tmp_path):
    target = tmp_path / "nested" / "latest.pt"
    staged = []

    def write_inner(path):
        staged.append(path)
        path.write_bytes(b"inner")

    def write_outer(path):
        staged.append(path)
        path.write_bytes(b"outer")
        checkpoints.atomic_save(write_inner, target)
        assert target.read_bytes() == b"inner"

    checkpoints.atomic_save(write_outer, target)
    assert target.read_bytes() == b"outer"
    assert staged[0] != staged[1]
    assert all(path.name == "latest.pt.tmp" for path in staged)
    assert list(target.parent.iterdir()) == [target]


def test_failed_verification_keeps_previous_checkpoint(tmp_path, monkeypatch):
    target = tmp_path / "best.pt"
    target.write_bytes(b"good")

    def unreadable(path):
        raise OSError("read failed")

    monkeypatch.setattr(checkpoints, "compute_file_hash", unreadable)
    with pytest.raises(RuntimeError, match="read failed"):
        checkpoints.atomic_torch_save({"epoch": 3}, target, verify_hash=True)
    assert target.read_bytes() == b"good"
    assert list(tmp_path.iterdir()) == [target]


def test_tensor_save_preserves_existing_temp_file(tmp_path):
    target = tmp_path / "epoch.pt"
    sibling = tmp_path / "epoch.pt.tmp"
    sibling.write_bytes(b"keep")
    data = {"weights": torch.tensor([2, 5])}
    assert checkpoints.atomic_torch_save(data, target) is None
    torch.testing.assert_close(torch.load(target, weights_only=True)["weights"], data["weights"])
    assert sibling.read_bytes() == b"keep"
    assert set(tmp_path.iterdir()) == {target, sibling}
