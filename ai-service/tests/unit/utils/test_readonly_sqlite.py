"""Tests for shared safe read-only SQLite opening and its four callers."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from app.coordination.integrity_check_daemon import IntegrityCheckConfig, IntegrityCheckDaemon
from app.training.canonical_sources import check_database_parity_status, validate_canonical_sources
from app.training.data_quality import DatabaseQualityChecker, validate_database_for_export
from app.utils.game_discovery import GameDiscovery
from app.utils.sqlite_utils import open_readonly_sqlite
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def _restrict_to_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


def _make_wal_db_without_wal(tmp_path: Path, target: Path, *, with_orphan: bool = False) -> Path:
    """Create a closed WAL-mode DB copied alone (without -wal/-shm)."""
    source = tmp_path / f"_src_{target.name}"
    with closing(sqlite3.connect(str(source))) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                winner INTEGER,
                total_moves INTEGER NOT NULL,
                game_status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                parity_status TEXT DEFAULT 'passed'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE game_moves (
                game_id TEXT NOT NULL,
                move_number INTEGER NOT NULL,
                move_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO games VALUES ('g1', 'hex8', 2, 1, 20, 'completed', '2026-12-24T00:00:00Z', 'passed')"
        )
        conn.execute(
            "INSERT INTO games VALUES ('g2', 'hex8', 2, 2, 22, 'completed', '2026-12-24T00:01:00Z', 'passed')"
        )
        for gid in ("g1", "g2"):
            for i in range(1, 21):
                conn.execute(
                    "INSERT INTO game_moves VALUES (?, ?, ?)",
                    (gid, i, '{"type":"place_ring","to":{"x":0,"y":0}}'),
                )
        if with_orphan:
            conn.execute(
                "INSERT INTO games VALUES ('orphan1', 'hex8', 2, 1, 10, 'completed', '2026-12-24T00:02:00Z', 'passed')"
            )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())
    assert target.read_bytes()[18:20] == b"\x02\x02"  # WAL mode header
    assert not target.with_name(target.name + "-wal").exists()
    return target


def _make_empty_db_with_wal(path: Path) -> tuple[Path, Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    wal = path.with_name(path.name + "-wal")
    wal.write_bytes(b"unsaved games in wal")
    return path, wal


class TestOpenReadonlySqlite:
    """Shared read-only opener handles WAL-without-wal and empty-with-wal safely."""

    def test_wal_db_without_wal_opens_readonly(self, tmp_path: Path) -> None:
        db = _make_wal_db_without_wal(tmp_path, tmp_path / "alone.db")
        with closing(open_readonly_sqlite(db, timeout=3.5)) as conn:
            assert conn.execute("SELECT COUNT(*) FROM games").fetchone() == (2,)
            with pytest.raises(sqlite3.OperationalError):
                conn.execute("DELETE FROM games")

    def test_empty_db_beside_wal_raises_before_sqlite_and_names_wal(self, tmp_path: Path) -> None:
        db, wal = _make_empty_db_with_wal(tmp_path / "empty.db")
        with (
            patch("app.utils.sqlite_utils.sqlite3.connect") as mock_connect,
            pytest.raises(sqlite3.OperationalError) as exc_info,
        ):
            open_readonly_sqlite(db, timeout=5.0)

        mock_connect.assert_not_called()
        assert exc_info.value.sqlite_errorcode == sqlite3.SQLITE_CANTOPEN
        assert "empty.db-wal" in str(exc_info.value)
        assert wal.read_bytes() == b"unsaved games in wal"

    def test_empty_db_without_wal_raises_cantopen_before_sqlite(self, tmp_path: Path) -> None:
        db = tmp_path / "bare_empty.db"
        db.touch()
        with (
            patch("app.utils.sqlite_utils.sqlite3.connect") as mock_connect,
            pytest.raises(sqlite3.OperationalError) as exc_info,
        ):
            open_readonly_sqlite(db)

        mock_connect.assert_not_called()
        assert exc_info.value.sqlite_errorcode == sqlite3.SQLITE_CANTOPEN

    def test_timeout_is_forwarded(self, tmp_path: Path) -> None:
        db = _make_wal_db_without_wal(tmp_path, tmp_path / "t.db")
        seen_timeouts: list[float] = []
        real_connect = sqlite3.connect

        def spy_connect(*args, **kwargs):
            seen_timeouts.append(kwargs["timeout"])
            return real_connect(*args, **kwargs)

        with (
            patch("app.utils.sqlite_utils.sqlite3.connect", side_effect=spy_connect),
            closing(open_readonly_sqlite(db, timeout=7.25)) as conn,
        ):
            assert conn.execute("SELECT COUNT(*) FROM games").fetchone() == (2,)
        assert seen_timeouts and all(t == 7.25 for t in seen_timeouts)

    def test_python310_without_sqlite_cantopen_constant_or_errorcode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fallback works on Python 3.10 where SQLITE_CANTOPEN and sqlite_errorcode do not exist."""
        monkeypatch.delattr(sqlite3, "SQLITE_CANTOPEN", raising=False)

        # Empty DB beside -wal raises OperationalError (code 14), never AttributeError.
        empty_db, wal = _make_empty_db_with_wal(tmp_path / "py310_empty.db")
        with pytest.raises(sqlite3.OperationalError) as exc_info:
            open_readonly_sqlite(empty_db)
        assert getattr(exc_info.value, "sqlite_errorcode", None) == 14
        assert wal.read_bytes() == b"unsaved games in wal"

        # Closed WAL DB without -wal reopens with mode=rw even when OperationalError lacks sqlite_errorcode.
        closed_wal = _make_wal_db_without_wal(tmp_path, tmp_path / "py310_closed_wal.db")
        real_connect = sqlite3.connect

        class _Py310FailingRoConn:
            def __init__(self, msg: str) -> None:
                self._msg = msg
                self.closed = False

            def execute(self, *_args, **_kwargs):
                raise sqlite3.OperationalError(self._msg)

            def close(self) -> None:
                self.closed = True

        def _py310_connect(database, *args, **kwargs):
            if isinstance(database, str) and "mode=ro" in database:
                return _Py310FailingRoConn("unable to open database file")
            return real_connect(database, *args, **kwargs)

        monkeypatch.setattr("app.utils.sqlite_utils.sqlite3.connect", _py310_connect)
        with closing(open_readonly_sqlite(closed_wal)) as conn:
            assert conn.execute("SELECT COUNT(*) FROM games").fetchone() == (2,)
            with pytest.raises(sqlite3.OperationalError):
                conn.execute("DELETE FROM games")

        # Non-cantopen OperationalError without sqlite_errorcode is re-raised, not reopened mode=rw.
        def _locked_connect(database, *args, **kwargs):
            if isinstance(database, str) and "mode=ro" in database:
                return _Py310FailingRoConn("database is locked")
            raise AssertionError("must not fall back to mode=rw on non-cantopen error")

        monkeypatch.setattr("app.utils.sqlite_utils.sqlite3.connect", _locked_connect)
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            open_readonly_sqlite(closed_wal)

    @pytest.mark.parametrize("bad_timeout", [0, -1.0, float("nan"), float("inf"), True])
    def test_invalid_timeout_rejected_before_connect(
        self, tmp_path: Path, bad_timeout: object
    ) -> None:
        db = _make_wal_db_without_wal(tmp_path, tmp_path / "bad_timeout.db")
        with (
            patch("app.utils.sqlite_utils.sqlite3.connect") as mock_connect,
            pytest.raises(ValueError, match="timeout"),
        ):
            open_readonly_sqlite(db, timeout=bad_timeout)  # type: ignore[arg-type]
        mock_connect.assert_not_called()

    def test_cyclic_symlink_raises_sqlite_cantopen(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from app.utils.sqlite_utils import is_sqlite_cantopen

        link_a = tmp_path / "loop_a.db"
        link_b = tmp_path / "loop_b.db"
        link_a.symlink_to(link_b)
        link_b.symlink_to(link_a)

        with (
            patch("app.utils.sqlite_utils.sqlite3.connect") as mock_connect,
            pytest.raises(sqlite3.OperationalError) as exc_info,
        ):
            open_readonly_sqlite(link_a)
        mock_connect.assert_not_called()
        assert is_sqlite_cantopen(exc_info.value)

        # Also cover Python 3.10 where Path.resolve() raises RuntimeError on symlink loops.
        def _py310_resolve(self, strict: bool = False):
            raise RuntimeError(f"Symlink loop from {self}")

        monkeypatch.setattr(Path, "resolve", _py310_resolve)
        with (
            patch("app.utils.sqlite_utils.sqlite3.connect") as mock_connect,
            pytest.raises(sqlite3.OperationalError) as py310_exc,
        ):
            open_readonly_sqlite(tmp_path / "any.db")
        mock_connect.assert_not_called()
        assert is_sqlite_cantopen(py310_exc.value)


class TestReadonlyCallers:
    """All four callers read WAL-without-wal DBs and leave empty DB WAL sidecars intact."""

    def test_game_discovery_reads_wal_without_wal_and_preserves_empty_wal(
        self, tmp_path: Path
    ) -> None:
        db = _make_wal_db_without_wal(
            tmp_path, tmp_path / "data" / "games" / "synced" / "node-1" / "selfplay-1234.db"
        )
        empty, wal = _make_empty_db_with_wal(tmp_path / "data" / "games" / "empty.db")

        discovery = GameDiscovery(root_path=tmp_path)
        assert discovery._count_games_in_db(db, "hex8", 2) == 2
        assert discovery._count_all_games(db) == 2
        assert discovery._get_config_counts_dict(db) == {("hex8", 2): 2}
        found = discovery.find_databases_for_config("hex8", 2, use_cache=False)
        assert [info.path for info in found] == [db]
        assert found[0].game_count == 2

        assert discovery._count_games_in_db(empty, "hex8", 2) == 0
        assert discovery._count_all_games(empty) == 0
        assert discovery._get_config_counts_dict(empty) == {}
        assert wal.read_bytes() == b"unsaved games in wal"

    def test_data_quality_reads_wal_without_wal_and_preserves_empty_wal(
        self, tmp_path: Path
    ) -> None:
        db = _make_wal_db_without_wal(tmp_path, tmp_path / "quality.db")
        empty, wal = _make_empty_db_with_wal(tmp_path / "empty_q.db")

        checker = DatabaseQualityChecker()
        assert checker.check_schema_consistency(db) is True
        assert checker.check_data_integrity(db) is True
        assert checker.check_game_quality(db) is True
        moves_ok, moves_stats = checker.check_games_with_moves(db)
        assert moves_ok is True
        assert moves_stats["games_with_moves"] == 2
        report = checker._generate_full_report(db)
        assert report.total_games == 2
        assert report.valid_games == 2
        ok, msg = validate_database_for_export(db, board_type="hex8", num_players=2)
        assert ok is True, msg

        assert checker.check_schema_consistency(empty) is False
        assert checker.check_data_integrity(empty) is False
        assert checker.check_game_quality(empty) is False
        empty_moves_ok, _ = checker.check_games_with_moves(empty)
        assert empty_moves_ok is False
        empty_export_ok, _ = validate_database_for_export(empty, board_type="hex8", num_players=2)
        assert empty_export_ok is False
        assert wal.exists()
        assert wal.read_bytes() == b"unsaved games in wal"

    def test_canonical_sources_reads_wal_without_wal_and_preserves_empty_wal(
        self, tmp_path: Path
    ) -> None:
        db = _make_wal_db_without_wal(tmp_path, tmp_path / "canonical_hex8_2p.db")
        empty, wal = _make_empty_db_with_wal(tmp_path / "empty_canon.db")

        passed, reason = check_database_parity_status(db)
        assert passed is True, reason

        # Full validate_canonical_sources counts games and hashes the closed WAL snapshot
        sha = hashlib.sha256(db.read_bytes()).hexdigest()
        gate_path = tmp_path / "gate_hex8_2p.json"
        gate_path.write_text(
            json.dumps(
                {
                    "canonical_ok": True,
                    "board_type": "hex8",
                    "num_players": 2,
                    "db_sha256": sha,
                    "parity_gate": {
                        "passed_canonical_parity_gate": True,
                        "total_games_checked": 2,
                    },
                    "canonical_config": {"games_checked": 2, "non_canonical_games": 0},
                    "canonical_history": {"games_checked": 2, "non_canonical_games": 0},
                }
            ),
            encoding="utf-8",
        )
        registry = tmp_path / "TRAINING_DATA_REGISTRY.md"
        registry.write_text(
            "| DB | Board | Players | Status | Gate | Notes |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| `canonical_hex8_2p.db` | hex8 | 2 | canonical | gate_hex8_2p.json | ok |\n",
            encoding="utf-8",
        )
        res = validate_canonical_sources(registry, [db])
        assert res["ok"] is True, res

        # Empty DB beside -wal fails without touching the -wal
        empty_passed, empty_reason = check_database_parity_status(empty)
        assert empty_passed is False
        assert "empty_canon.db-wal" in empty_reason
        assert wal.read_bytes() == b"unsaved games in wal"

    def test_integrity_check_daemon_reads_wal_without_wal_and_preserves_empty_wal(
        self, tmp_path: Path
    ) -> None:
        db = _make_wal_db_without_wal(tmp_path, tmp_path / "scan.db", with_orphan=True)
        empty, wal = _make_empty_db_with_wal(tmp_path / "empty_scan.db")

        daemon = IntegrityCheckDaemon(IntegrityCheckConfig(data_dir=str(tmp_path)))
        orphans = asyncio.run(daemon._check_database(db))
        assert [o.game_id for o in orphans] == ["orphan1"]

        with pytest.raises(sqlite3.OperationalError, match=r"empty_scan\.db-wal"):
            asyncio.run(daemon._check_database(empty))
        assert wal.read_bytes() == b"unsaved games in wal"
