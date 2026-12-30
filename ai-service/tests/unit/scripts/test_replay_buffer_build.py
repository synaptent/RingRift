"""Exercise the offline replay builder on temporary synthetic inputs only."""

from __future__ import annotations

import pickle
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import prioritized_replay as replay


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "synthetic #1.db"
    conn = sqlite3.connect(path)
    try:
        conn.executescript(
            """
            CREATE TABLE games (
                game_id TEXT, board_type TEXT, num_players INTEGER, status TEXT,
                winner INTEGER, move_history TEXT
            );
            INSERT INTO games VALUES ('test', 'square8', 2, 'completed', 2,
                '[{"player":1,"action_idx":0},{"player":2,"action_idx":27}]');
            """
        )
        conn.commit()
    finally:
        conn.close()
    return path


def build(monkeypatch, db, output, *args):
    monkeypatch.setattr(
        sys,
        "argv",
        ["prioritized_replay", "--build", "--capacity", "4", "--db", str(db), "--output", str(output), *args],
    )
    return replay.main()


def test_build_cannot_replace_its_input_or_an_existing_buffer(db, tmp_path, monkeypatch):
    before = db.read_bytes()
    copy = tmp_path / "second.db"
    copy.write_bytes(before)
    assert build(monkeypatch, copy, copy) != 0
    assert copy.read_bytes() == before
    output = tmp_path / "saved.pkl"
    assert build(monkeypatch, db, output) == 0
    saved = output.read_bytes()
    assert build(monkeypatch, db, output, "--alpha", "0") != 0
    assert output.read_bytes() == saved
    assert db.read_bytes() == before


def test_build_never_publishes_empty_buffers(db, tmp_path, monkeypatch):
    output = tmp_path / "out.pkl"
    missing = tmp_path / "missing.db"
    assert build(monkeypatch, missing, output) != 0
    assert not missing.exists() and not output.exists()
    assert build(monkeypatch, db, output, "--board", "hex8") != 0
    assert not output.exists()


def test_concurrent_publication_wins(db, tmp_path, monkeypatch):
    output = tmp_path / "winner.pkl"
    dump = pickle.dump

    def publish_first(*args, **kwargs):
        dump(*args, **kwargs)
        output.write_bytes(b"already published")

    monkeypatch.setattr(pickle, "dump", publish_first)
    assert build(monkeypatch, db, output) != 0
    assert output.read_bytes() == b"already published"
    assert not list(tmp_path.glob(".*.tmp"))


def test_cleanup_failure_after_publication_does_not_report_a_failed_build(db, tmp_path, monkeypatch):
    output = tmp_path / "published.pkl"
    unlink = replay.os.unlink

    def fail_temp_cleanup(path, *args, **kwargs):
        if str(path).endswith(".tmp"):
            raise PermissionError("simulated cleanup error")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(replay.os, "unlink", fail_temp_cleanup)
        assert build(monkeypatch, db, output) == 0
    assert len(replay.PrioritizedReplayBuffer.load(output)) == 2


@pytest.mark.parametrize(
    ("option", "value"),
    [("--alpha", "-1"), ("--beta", "1.5"), ("--alpha", "inf"), ("--beta", "nan")],
)
def test_invalid_exponents_cannot_publish(db, tmp_path, monkeypatch, option, value):
    output = tmp_path / "bad.pkl"
    assert build(monkeypatch, db, output, option, value) != 0
    assert not output.exists()


def test_build_honours_explicit_zero_and_still_allows_priority_updates(db, tmp_path, monkeypatch):
    path = tmp_path / "uniform.pkl"
    assert build(monkeypatch, db, path, "--alpha", "0", "--beta", "0") == 0
    buffer = replay.PrioritizedReplayBuffer.load(path)
    assert buffer.alpha == buffer.beta == 0
    monkeypatch.setattr(
        sys, "argv", ["prioritized_replay", "--update", "--buffer", str(path), "--indices", "3", "--priorities", "5"]
    )
    assert replay.main() == 0
    assert replay.PrioritizedReplayBuffer.load(path).tree.tree[3] == 1


def test_script_output_round_trips_through_the_imported_api(db, tmp_path):
    output = tmp_path / "cli.pkl"
    subprocess.run(
        [
            sys.executable,
            str(Path(replay.__file__).resolve()),
            "--build",
            "--db",
            str(db),
            "--output",
            str(output),
            "--capacity",
            "8",
            "--alpha",
            "0.25",
            "--beta",
            "0.75",
        ],
        cwd=tmp_path,
        check=True,
        timeout=30,
    )
    buffer = replay.PrioritizedReplayBuffer.load(output)
    assert (buffer.alpha, buffer.beta) == (0.25, 0.75)
    assert len(buffer) == 2
    assert [item.value_target for item in buffer.tree.data[:2]] == [0.0, 1.0]
    assert [item.action for item in buffer.tree.data[:2]] == [0, 27]
    assert isinstance(buffer.tree, replay.SumTree)
    assert isinstance(buffer.tree.data[0], replay.ReplayExperience)


def test_older_script_buffers_are_still_readable(db, tmp_path, monkeypatch):
    output = tmp_path / "old-cli.pkl"
    buffer = replay.build_buffer_from_database(db, capacity=4)
    with monkeypatch.context() as old:
        for cls in (replay.SumTree, replay.ReplayExperience):
            old.setattr(sys.modules["__main__"], cls.__name__, cls, raising=False)
            old.setattr(cls, "__module__", "__main__")
        buffer.save(output)
    restored = replay.PrioritizedReplayBuffer.load(output)
    assert (restored.alpha, restored.beta) == (replay.DEFAULT_ALPHA, replay.DEFAULT_BETA)
    assert restored.tree.data[1].value_target == 1.0
