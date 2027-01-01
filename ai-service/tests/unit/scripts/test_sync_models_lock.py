"""Only one sync_models.py may run at a time. Nothing is synced here."""

import fcntl
import os
import sys

import pytest

from scripts import sync_models


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """What each run of the script does instead of syncing; returns the list of runs."""
    done = []
    monkeypatch.setattr(sync_models, "LOCK_FILE", tmp_path / "sync_models.lock")
    monkeypatch.setattr(sys, "argv", ["sync_models.py"])
    monkeypatch.setattr(sync_models, "_main_impl", lambda args: done.append("ran") or 0)
    return done


def test_a_second_run_leaves_while_the_first_one_works(runs, monkeypatch):
    def first(args):
        monkeypatch.setattr(sync_models, "_main_impl", lambda args: runs.append("second") or 0)
        assert sync_models.main() == 0
        runs.append("first")
        return 0

    monkeypatch.setattr(sync_models, "_main_impl", first)
    assert sync_models.main() == 0
    assert runs == ["first"]

    assert sync_models.main() == 0  # The lock is free again
    assert runs == ["first", "second"]


def test_a_process_that_opened_the_file_during_a_run_keeps_others_out(runs, monkeypatch):
    opened = []

    def first(args):
        opened.append(os.open(sync_models.LOCK_FILE, os.O_RDWR))
        return 0

    with monkeypatch.context() as patch:
        patch.setattr(sync_models, "_main_impl", first)
        assert sync_models.main() == 0

    try:
        fcntl.flock(opened[0], fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert sync_models.main() == 0
        assert runs == []
    finally:
        os.close(opened[0])
    assert sync_models.main() == 0
    assert runs == ["ran"]
