"""Synthetic saves through the deprecated training API, with no training loop."""

import threading
from pathlib import Path

import pytest
import torch
from torch import nn

from app.training import train_checkpointing as legacy


@pytest.mark.parametrize("background", [False, True])
def test_bare_filename_round_trip(tmp_path, monkeypatch, background):
    monkeypatch.chdir(tmp_path)
    model = nn.Linear(2, 1)
    writer = legacy.AsyncCheckpointer() if background else None
    legacy.save_checkpoint("epoch_3.pt", model, epoch=3, async_checkpointer=writer)
    if writer:
        writer.wait_all()
    assert Path("epoch_3.pt").is_file()
    target = nn.Linear(2, 1)
    saved = legacy.load_checkpoint("epoch_3.pt", target)
    assert saved.epoch == 3
    torch.testing.assert_close(target.weight, model.weight)


@pytest.mark.parametrize("background", [False, True])
def test_partial_save_preserves_previous_file_and_unrelated_temp(tmp_path, monkeypatch, background):
    path = tmp_path / "best.pt"
    path.write_bytes(b"previous")
    scratch = tmp_path / "best.pt.tmp"
    scratch.write_bytes(b"unrelated")

    def fail(data, output):
        if hasattr(output, "write"):
            output.write(b"partial")
        else:
            Path(output).write_bytes(b"partial")
        raise OSError("full")

    monkeypatch.setattr(torch, "save", fail)
    if background:
        callback = threading.Event()
        writer = legacy.AsyncCheckpointer()
        writer.save_async({"epoch": 4}, str(path), callback.set)
        writer.wait_all()
        assert not callback.is_set()
    else:
        with pytest.raises(OSError, match="full"):
            legacy.save_checkpoint(str(path), nn.Linear(1, 1))
    assert path.read_bytes() == b"previous"
    assert scratch.read_bytes() == b"unrelated"
    assert set(tmp_path.iterdir()) == {path, scratch}


def test_async_snapshot_precedes_mutations(tmp_path, monkeypatch):
    model = nn.Linear(1, 1)
    before = model.weight.detach().clone()
    config = {"names": ["original"]}
    ready = threading.Event()
    resume = threading.Event()
    original = torch.save

    def held_save(data, output):
        ready.set()
        assert resume.wait(10)
        original(data, output)

    monkeypatch.setattr(torch, "save", held_save)
    writer = legacy.AsyncCheckpointer()
    path = tmp_path / "run" / "epoch_1.pt"
    try:
        legacy.save_checkpoint(str(path), model, training_config=config, async_checkpointer=writer)
        assert ready.wait(10)
        with torch.no_grad():
            model.weight.add_(10)
        config["names"].append("later")
    finally:
        resume.set()
        writer.wait_all()
    saved = legacy.load_checkpoint(str(path), nn.Linear(1, 1))
    torch.testing.assert_close(saved.model_state_dict["weight"], before)
    assert saved.training_config == {"names": ["original"]}


@pytest.fixture
def blocked_first_save(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    original = torch.save

    def held_save(data, output):
        if data["epoch"] == 1:
            started.set()
            assert release.wait(10)
        original(data, output)

    monkeypatch.setattr(torch, "save", held_save)
    return started, release


def test_reused_path_publishes_in_submission_order(tmp_path, blocked_first_save):
    writer = legacy.AsyncCheckpointer(max_pending=2)
    path = tmp_path / "latest.pt"
    started, release = blocked_first_save
    saved = []

    def observe():
        saved.append(torch.load(path, weights_only=True)["epoch"])

    try:
        writer.save_async({"epoch": 1}, str(path), observe)
        assert started.wait(10)
        writer.save_async({"epoch": 2}, str(path), observe)
    finally:
        release.set()
        writer.wait_all()
    assert saved == [1, 2]
    assert torch.load(path, weights_only=True)["epoch"] == 2
    writer.save_async({"epoch": 3}, str(path), observe)
    writer.wait_all()
    assert saved == [1, 2, 3]


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_backlog_is_rejected(limit):
    with pytest.raises(ValueError, match="max_pending"):
        legacy.AsyncCheckpointer(limit)


def test_independent_paths_can_save_while_an_earlier_save_is_blocked(tmp_path, blocked_first_save):
    writer = legacy.AsyncCheckpointer(max_pending=2)
    entered, release = blocked_first_save
    completed = threading.Event()
    try:
        writer.save_async({"epoch": 1}, str(tmp_path / "one.pt"), None)
        assert entered.wait(10)
        writer.save_async({"epoch": 2}, str(tmp_path / "two.pt"), completed.set)
        assert completed.wait(5)
    finally:
        release.set()
        writer.wait_all()
    assert torch.load(tmp_path / "one.pt", weights_only=True)["epoch"] == 1
    assert torch.load(tmp_path / "two.pt", weights_only=True)["epoch"] == 2


def test_discovery_and_cleanup_only_match_numbered_checkpoint_files(tmp_path):
    # A repeated suffix used to turn an unrelated file into the newest checkpoint,
    # which also caused cleanup to discard the real latest save.
    untouched = {"run.8.pt.pt", "run.1.pt2.pt", "run.7.pt.tmp", "best_model.pt", "epoch_4.pt"}
    for name in untouched | {"run.0002.pt", "run.10.pt"}:
        (tmp_path / name).write_bytes(name.encode())
    (tmp_path / "run.100.pt").mkdir()
    latest = legacy.get_latest_checkpoint(str(tmp_path), prefix="run.")
    assert latest == str(tmp_path / "run.10.pt")
    assert legacy.cleanup_old_checkpoints(str(tmp_path), keep_last=1, prefix="run.") == 1
    assert {entry.name for entry in tmp_path.iterdir()} == untouched | {"run.10.pt", "run.100.pt"}
    assert legacy.get_latest_checkpoint(str(tmp_path)) == str(tmp_path / "epoch_4.pt")


def test_malformed_names_never_displace_a_valid_save(tmp_path):
    good = tmp_path / "epoch_1.pt"
    other = tmp_path / "epoch_99.pt.pt"
    good.write_bytes(b"real checkpoint")
    other.write_bytes(b"other")
    assert legacy.cleanup_old_checkpoints(str(tmp_path), keep_last=1) == 0
    assert good.read_bytes() == b"real checkpoint"
    assert other.read_bytes() == b"other"


def test_negative_retention_cannot_prune_any_checkpoints(tmp_path):
    path = tmp_path / "epoch_1.pt"
    path.write_bytes(b"keep")
    with pytest.raises(ValueError, match="keep_last"):
        legacy.cleanup_old_checkpoints(str(tmp_path), keep_last=-1)
    assert path.read_bytes() == b"keep"


def test_numbered_link_does_not_consume_the_last_file_slot(tmp_path):
    path = tmp_path / "epoch_2.pt"
    path.write_bytes(b"real checkpoint")
    link = tmp_path / "epoch_3.pt"
    link.symlink_to(path)
    assert legacy.get_latest_checkpoint(str(tmp_path)) == str(link)
    assert legacy.cleanup_old_checkpoints(str(tmp_path), keep_last=1) == 0
    assert link.read_bytes() == b"real checkpoint"


@pytest.mark.parametrize("alias", ["best_model.pt", "epoch_8.pt"])
def test_cleanup_keeps_destinations_of_saved_links(tmp_path, alias):
    target = tmp_path / "epoch_1.pt"
    target.write_bytes(b"selected")
    (tmp_path / "epoch_2.pt").write_bytes(b"spare")
    (tmp_path / "epoch_3.pt").write_bytes(b"recent")
    link = tmp_path / alias
    link.symlink_to(target.name)
    assert legacy.cleanup_old_checkpoints(str(tmp_path), keep_last=1) == 1
    assert link.read_bytes() == b"selected"
    assert not (tmp_path / "epoch_2.pt").exists()
    assert (tmp_path / "epoch_3.pt").read_bytes() == b"recent"
