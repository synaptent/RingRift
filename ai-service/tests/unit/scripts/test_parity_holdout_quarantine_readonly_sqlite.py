"""Regression tests for read-only SQLite opens and WAL preservation in parity/holdout/quarantine scripts."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import holdout_validation, quarantine_non_canonical_games, tag_games_parity_status


def _make_empty_db_with_wal(path: Path) -> tuple[Path, Path, bytes]:
    path.write_bytes(b"")
    wal = Path(f"{path}-wal")
    payload = b"UNCOMMITTED-WAL-DATA-PRESERVE" * 8
    wal.write_bytes(payload)
    return path, wal, payload


def test_tag_games_parity_status_preserves_wal_and_selects_valid_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_db, wal_path, wal_bytes = _make_empty_db_with_wal(tmp_path / "a_empty_parity.db")

    with pytest.raises(sqlite3.OperationalError):
        tag_games_parity_status.get_games_to_check(str(empty_db))
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    assert tag_games_parity_status.add_parity_status_column(str(empty_db)) is False
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    # Positive control: valid DB returns expected games and skips non_canonical_history
    valid_db = tmp_path / "z_valid_parity.db"
    with sqlite3.connect(valid_db) as conn:
        conn.execute(
            "CREATE TABLE games (game_id TEXT PRIMARY KEY, created_at TEXT, parity_status TEXT)"
        )
        conn.execute("INSERT INTO games VALUES ('g-1', '2026-12-31T01:00:00Z', 'pending')")
        conn.execute("INSERT INTO games VALUES ('g-2', '2026-12-31T02:00:00Z', 'non_canonical_history')")
        conn.execute("INSERT INTO games VALUES ('g-3', '2026-12-31T03:00:00Z', NULL)")
        conn.commit()

    game_ids, skipped = tag_games_parity_status.get_games_to_check(str(valid_db))
    assert game_ids == ["g-3", "g-1"]
    assert skipped == 1

    # Multi-DB --all --dry-run continues past an unreadable empty DB sorted before a good DB and exits non-zero
    checked_games: list[str] = []

    def _fake_check(_replay_db, _db_path: str, gid: str):
        checked_games.append(gid)
        return tag_games_parity_status.TagResult(game_id=gid, status="passed", duration_ms=1)

    monkeypatch.setattr(
        sys, "argv", ["tag_games_parity_status.py", "--all", "--dry-run", "--data-dir", str(tmp_path)]
    )
    with (
        patch.object(tag_games_parity_status, "GameReplayDB"),
        patch.object(tag_games_parity_status, "check_game_parity", side_effect=_fake_check),
    ):
        rc = tag_games_parity_status.main()

    assert rc == 1
    assert checked_games == ["g-3", "g-1"]
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes


def test_holdout_validation_preserves_wal_and_reserves_valid_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    games_dir = tmp_path / "games"
    games_dir.mkdir()
    holdout_db = tmp_path / "holdout.db"
    monkeypatch.setattr(holdout_validation, "HOLDOUT_DB_PATH", holdout_db)
    monkeypatch.setattr(holdout_validation, "GAMES_DIR", games_dir)

    damaged_db = games_dir / "a_damaged_source.db"
    damaged_db.write_bytes(b"NOT-A-VALID-SQLITE-DATABASE" * 4)
    empty_db, wal_path, wal_bytes = _make_empty_db_with_wal(games_dir / "b_empty_source.db")

    # Direct reserve_games_from_db raises without deleting pending -wal
    with pytest.raises(sqlite3.OperationalError):
        holdout_validation.reserve_games_from_db(empty_db, holdout_percent=100, dry_run=True)
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    valid_db = games_dir / "z_valid_source.db"
    with sqlite3.connect(valid_db) as conn:
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT,
                num_players INTEGER,
                total_moves INTEGER
            )
            """
        )
        conn.execute("INSERT INTO games VALUES ('game-alpha', 'hex8', 2, 18)")
        conn.commit()

    # Run through main(--reserve) with both a damaged DB and an empty-with-WAL DB sorted before the good DB
    monkeypatch.setattr(sys, "argv", ["holdout_validation.py", "--reserve", "--percent", "100"])
    with pytest.raises(SystemExit) as exc_info:
        holdout_validation.main()

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "z_valid_source.db: 1 games reserved" in captured.out
    assert "Total games reserved: 1" in captured.out
    assert "Unreadable source databases: 2" in captured.out
    assert "a_damaged_source.db" in captured.err
    assert "b_empty_source.db" in captured.err
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    with sqlite3.connect(holdout_db) as conn:
        rows = conn.execute(
            "SELECT game_id, board_type, num_players, num_positions FROM holdout_games"
        ).fetchall()
    assert rows == [("game-alpha", "hex8", 2, 18)]

    # Positive control: when only valid DBs are present, main(--reserve --dry-run) exits cleanly (0)
    damaged_db.unlink()
    empty_db.unlink()
    wal_path.unlink()
    holdout_db.unlink()
    monkeypatch.setattr(
        sys, "argv", ["holdout_validation.py", "--reserve", "--percent", "100", "--dry-run"]
    )
    holdout_validation.main()
    ok_captured = capsys.readouterr()
    assert "Total games reserved: 1" in ok_captured.out
    assert "Unreadable source databases" not in ok_captured.out


def test_quarantine_non_canonical_dry_run_and_commit_preserve_wal_and_analyze_valid_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_db, wal_path, wal_bytes = _make_empty_db_with_wal(tmp_path / "empty_quarantine.db")

    monkeypatch.setattr(sys, "argv", ["quarantine_non_canonical_games.py", "--db", str(empty_db)])
    with pytest.raises(sqlite3.OperationalError):
        quarantine_non_canonical_games.main()
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    monkeypatch.setattr(
        sys, "argv", ["quarantine_non_canonical_games.py", "--db", str(empty_db), "--commit"]
    )
    with pytest.raises(sqlite3.OperationalError):
        quarantine_non_canonical_games.main()
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    # Positive control: valid DB runs dry-run cleanly and classifies canonical vs non-canonical
    valid_db = tmp_path / "valid_quarantine.db"
    with sqlite3.connect(valid_db) as conn:
        conn.execute(
            "CREATE TABLE games (game_id TEXT PRIMARY KEY, source TEXT, parity_status TEXT)"
        )
        conn.execute("CREATE TABLE game_moves (game_id TEXT, move_index INTEGER)")
        conn.execute("INSERT INTO games VALUES ('g-canon', 'canonical_hex8', 'passed')")
        conn.execute("INSERT INTO games VALUES ('g-old', 'p2p_gpu', 'pending')")
        conn.execute("INSERT INTO game_moves VALUES ('g-canon', 0)")
        conn.execute("INSERT INTO game_moves VALUES ('g-old', 0)")
        conn.commit()

    captured = []
    real_quarantine = quarantine_non_canonical_games.quarantine_games

    def _capture_quarantine(conn, dry_run=True):
        res = real_quarantine(conn, dry_run=dry_run)
        captured.append((dry_run, res))
        return res

    monkeypatch.setattr(sys, "argv", ["quarantine_non_canonical_games.py", "--db", str(valid_db)])
    with patch.object(quarantine_non_canonical_games, "quarantine_games", side_effect=_capture_quarantine):
        quarantine_non_canonical_games.main()

    assert len(captured) == 1
    dry_run_flag, res = captured[0]
    assert dry_run_flag is True
    assert res.total_games == 2
    assert res.canonical_games == 1
    assert res.non_canonical_games == 1
    assert res.games_without_moves == 0
