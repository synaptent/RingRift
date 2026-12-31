"""Bounded parity selection with synthetic rows. No game or subprocess runs."""

import subprocess
import sys
from pathlib import Path

import pytest

from app.db import GameReplayDB
from scripts import (
    check_ts_python_replay_parity as parity,
    generate_canonical_selfplay as generator,
)


def unexpected_work(*args, **kwargs):
    pytest.fail("Invalid limit reached discovery, storage or a child process")


@pytest.mark.parametrize("option", ["--limit-games-per-db", "--trace-max-k"])
def test_negative_checker_limit_fails_before_discovery(option, monkeypatch, capsys):
    monkeypatch.setattr(parity, "find_dbs", unexpected_work)
    monkeypatch.setattr(sys, "argv", ["checker", option, "-1"])
    with pytest.raises(SystemExit) as error:
        parity.main()
    assert error.value.code == 2
    assert option in capsys.readouterr().err


def test_generator_rejects_negative_limit_before_reset_or_work(tmp_path, monkeypatch, capsys):
    db = tmp_path / "synthetic.db"
    db.touch()
    monkeypatch.setenv("RINGRIFT_SKIP_SELFPLAY_CONFIG", "1")
    monkeypatch.setattr(generator, "archive_db_in_place", unexpected_work)
    monkeypatch.setattr(generator, "_run_cmd", unexpected_work)
    with pytest.raises(SystemExit) as error:
        generator.main(["--board", "square8", "--db", str(db), "--reset-db", "--parity-limit-games-per-db", "-1"])
    assert error.value.code == 2
    assert "--parity-limit-games-per-db" in capsys.readouterr().err


@pytest.mark.parametrize("limit", [-1, 0.5, False])
def test_direct_limits_cannot_expand_to_a_sweep(tmp_path, monkeypatch, limit):
    db = tmp_path / "synthetic.db"
    db.touch()
    monkeypatch.setattr(parity, "GameReplayDB", unexpected_work)
    with pytest.raises(ValueError, match="non-negative"):
        parity.trace_game(db, "one", max_k=limit)


@pytest.mark.parametrize("limit", [-1, 0.5, False])
def test_direct_generator_limit_is_checked_before_reading(tmp_path, monkeypatch, limit):
    db = tmp_path / "synthetic.db"
    db.touch()
    monkeypatch.setattr(generator, "_count_games_in_db_ro", unexpected_work)
    monkeypatch.setattr(generator, "_run_cmd", unexpected_work)
    with pytest.raises(ValueError, match="non-negative"):
        generator.run_selfplay_and_parity(
            board_type="square8", num_players=2, db_path=db, num_games=0, parity_limit_games_per_db=limit
        )


def test_only_zero_is_an_unlimited_id_query(tmp_path):
    with GameReplayDB(str(tmp_path / "synthetic.db")) as db:
        with db._get_conn() as conn:
            conn.executemany(
                """INSERT INTO games (game_id, board_type, num_players, created_at, game_status,
                total_moves, total_turns, schema_version) VALUES (?, 'square8', 2, ?, 'active', 0, 0, 18)""",
                [("first", "1"), ("second", "2")],
            )
            conn.commit()
        assert db.query_replay_ids(limit=0) == ["second", "first"]
        assert db.query_replay_ids(limit=1) == ["second"]
        for limit in (-1, 0.5, False):
            with pytest.raises(ValueError, match="non-negative"):
                db.query_replay_ids(limit=limit)


@pytest.mark.parametrize("limit", [0, 2])
def test_generator_forwards_only_positive_caps(tmp_path, monkeypatch, limit):
    db = tmp_path / "synthetic.db"
    db.touch()
    commands = []

    def fake_child(cmd, **kwargs):
        commands.append(cmd)
        Path(cmd[cmd.index("--summary-json") + 1]).write_text('{"passed_canonical_parity_gate": true}')
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(generator, "_count_games_in_db_ro", lambda _: 4)
    monkeypatch.setattr(generator, "_run_cmd", fake_child)
    generator.run_selfplay_and_parity(
        board_type="square8", num_players=2, db_path=db, num_games=0, parity_limit_games_per_db=limit
    )
    [cmd] = commands
    if limit:
        assert cmd[cmd.index("--limit-games-per-db") + 1] == str(limit)
    else:
        assert "--limit-games-per-db" not in cmd
