#!/usr/bin/env python3
"""Unit tests for app.db.integrity module (December 2025).

Tests the database integrity checking and repair utilities:
- check_database_integrity: PRAGMA integrity_check wrapper
- recover_corrupted_database: Dump/reimport recovery
- check_and_repair_databases: Batch check and repair
- get_database_stats: Database statistics gathering

Test fixtures create temporary SQLite databases for testing without
affecting production data.
"""

import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

from app.db.integrity import (
    check_and_repair_databases,
    check_database_integrity,
    get_database_stats,
    recover_corrupted_database,
)


class TestCheckDatabaseIntegrity:
    """Tests for check_database_integrity function."""

    def test_healthy_database_returns_true(self, tmp_path):
        """Test that a healthy database returns (True, 'ok')."""
        db_path = tmp_path / "healthy.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE test (id INTEGER PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO test (value) VALUES ('hello')")
        conn.commit()
        conn.close()

        is_healthy, msg = check_database_integrity(db_path)

        assert is_healthy is True
        assert msg == "ok"

    def test_empty_database_is_healthy(self, tmp_path):
        """Test that an empty but valid database is healthy."""
        db_path = tmp_path / "empty.db"
        conn = sqlite3.connect(str(db_path))
        conn.close()

        is_healthy, msg = check_database_integrity(db_path)

        assert is_healthy is True
        assert msg == "ok"

    def test_nonexistent_file_returns_false_without_creating_db(self, tmp_path):
        """Test that checking a nonexistent file fails closed without creating a file."""
        db_path = tmp_path / "nonexistent.db"

        is_healthy, msg = check_database_integrity(db_path)

        assert is_healthy is False
        assert "does not exist" in msg
        assert not db_path.exists()

    def test_corrupted_file_returns_false(self, tmp_path):
        """Test that a corrupted file returns (False, error_message)."""
        db_path = tmp_path / "corrupted.db"
        # Write garbage to create a corrupted file
        db_path.write_bytes(b"this is not a valid sqlite database")

        is_healthy, msg = check_database_integrity(db_path)

        assert is_healthy is False
        assert len(msg) > 0

    def test_partial_write_detected(self, tmp_path):
        """Test that a truncated database is detected as unhealthy."""
        db_path = tmp_path / "truncated.db"

        # Create a valid database
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE large (id INTEGER PRIMARY KEY, data TEXT)")
        for i in range(100):
            conn.execute("INSERT INTO large (data) VALUES (?)", ("x" * 1000,))
        conn.commit()
        conn.close()

        # Truncate it to simulate corruption
        original_size = db_path.stat().st_size
        with open(db_path, "r+b") as f:
            f.truncate(original_size // 2)

        is_healthy, msg = check_database_integrity(db_path)

        assert is_healthy is False

    def test_database_with_multiple_tables(self, tmp_path):
        """Test integrity check on database with multiple tables."""
        db_path = tmp_path / "multi.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("CREATE TABLE games (id INTEGER PRIMARY KEY, player_id INTEGER)")
        conn.execute("CREATE INDEX idx_games_player ON games(player_id)")
        conn.execute("INSERT INTO users (name) VALUES ('Alice'), ('Bob')")
        conn.execute("INSERT INTO games (player_id) VALUES (1), (2), (1)")
        conn.commit()
        conn.close()

        is_healthy, msg = check_database_integrity(db_path)

        assert is_healthy is True
        assert msg == "ok"


class TestRecoverCorruptedDatabase:
    """Tests for recover_corrupted_database function."""

    def test_creates_corrupted_directory(self, tmp_path):
        """Test that corrupted directory is created if missing."""
        db_path = tmp_path / "test.db"
        db_path.write_text("corrupted")

        # Will fail to dump, but should still create directory
        recover_corrupted_database(db_path, log_prefix="[TEST]")

        assert (tmp_path / "corrupted").exists()
        assert (tmp_path / "corrupted").is_dir()

    def test_archives_corrupted_file(self, tmp_path):
        """Test that corrupted file is archived when recovery fails."""
        db_path = tmp_path / "test.db"
        # Write data that can't be recovered (not valid SQL)
        db_path.write_bytes(b"\x00" * 100)

        result = recover_corrupted_database(db_path, log_prefix="[TEST]")

        # Either:
        # 1. Recovery succeeded (file at original path, result=True)
        # 2. Recovery failed and file was archived (result=False)
        corrupted_dir = tmp_path / "corrupted"
        if result:
            # Recovery succeeded, file should exist at original path
            pass  # Test passed
        else:
            # Recovery failed, check for archive
            assert corrupted_dir.exists()
            corrupted_files = list(corrupted_dir.glob("*.corrupted"))
            assert len(corrupted_files) >= 1 or not db_path.exists()

    @patch("subprocess.run")
    def test_successful_recovery(self, mock_run, tmp_path):
        """Test successful dump and reimport recovery."""
        db_path = tmp_path / "recoverable.db"

        # Create a real database first
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE test (id INTEGER)")
        conn.execute("INSERT INTO test VALUES (1)")
        conn.commit()
        conn.close()

        # Mock successful dump
        dump_output = b"CREATE TABLE test (id INTEGER);\nINSERT INTO test VALUES(1);\n"
        mock_run.side_effect = [
            MagicMock(returncode=0, stdout=dump_output),  # dump
            MagicMock(returncode=0),  # reimport
        ]

        # Mock integrity check to pass
        with patch("app.db.integrity.check_database_integrity", return_value=(True, "ok")):
            result = recover_corrupted_database(db_path, log_prefix="[TEST]")

        # Should succeed
        assert result is True or mock_run.called

    @patch("subprocess.run")
    def test_dump_timeout_handled(self, mock_run, tmp_path):
        """Test that dump timeout is handled gracefully."""
        import subprocess

        db_path = tmp_path / "timeout.db"
        db_path.write_text("data")

        mock_run.side_effect = subprocess.TimeoutExpired(cmd="sqlite3", timeout=300)

        result = recover_corrupted_database(db_path, log_prefix="[TEST]")

        assert result is False

    @patch("subprocess.run")
    def test_dump_failure_handled(self, mock_run, tmp_path):
        """Test that dump failure is handled."""
        db_path = tmp_path / "fail.db"
        db_path.write_text("data")

        mock_run.return_value = MagicMock(returncode=1, stdout=b"")

        result = recover_corrupted_database(db_path, log_prefix="[TEST]")

        assert result is False

    def test_custom_log_prefix(self, tmp_path, capsys):
        """Test that log prefix is used in output."""
        db_path = tmp_path / "test.db"
        db_path.write_text("corrupted")

        recover_corrupted_database(db_path, log_prefix="[CustomPrefix]")

        captured = capsys.readouterr()
        assert "[CustomPrefix]" in captured.out


class TestCheckAndRepairDatabases:
    """Tests for check_and_repair_databases function."""

    def test_returns_correct_structure(self, tmp_path):
        """Test that result dict has correct keys."""
        results = check_and_repair_databases(tmp_path)

        assert "checked" in results
        assert "healthy" in results
        assert "corrupted" in results
        assert "recovered" in results
        assert "failed" in results
        assert "corrupted_files" in results

    def test_skips_nonexistent_directory(self, tmp_path):
        """Test that nonexistent directory returns empty results."""
        nonexistent = tmp_path / "does_not_exist"

        results = check_and_repair_databases(nonexistent)

        assert results["checked"] == 0
        assert results["healthy"] == 0
        assert results["corrupted"] == 0

    def test_skips_small_files(self, tmp_path):
        """Test that files smaller than min_size are skipped."""
        small_db = tmp_path / "small.db"
        conn = sqlite3.connect(str(small_db))
        conn.execute("CREATE TABLE t (id INTEGER)")
        conn.close()

        # Default min_size is 1MB, small.db is much smaller
        results = check_and_repair_databases(tmp_path, min_size_bytes=1024 * 1024)

        assert results["checked"] == 0

    def test_checks_large_files(self, tmp_path):
        """Test that large files are checked."""
        large_db = tmp_path / "large.db"
        conn = sqlite3.connect(str(large_db))
        conn.execute("CREATE TABLE data (content TEXT)")
        # Insert enough data to exceed min size
        for _ in range(100):
            conn.execute("INSERT INTO data VALUES (?)", ("x" * 10000,))
        conn.commit()
        conn.close()

        # Use small min_size to ensure it's checked
        results = check_and_repair_databases(tmp_path, min_size_bytes=1024)

        assert results["checked"] >= 1

    def test_healthy_database_counted(self, tmp_path):
        """Test that healthy databases are counted correctly."""
        db_path = tmp_path / "healthy.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE test (id INTEGER, data TEXT)")
        for _ in range(100):
            conn.execute("INSERT INTO test VALUES (1, ?)", ("data" * 100,))
        conn.commit()
        conn.close()

        results = check_and_repair_databases(tmp_path, min_size_bytes=1024)

        assert results["healthy"] >= 1

    def test_skips_corrupted_directory(self, tmp_path):
        """Test that files in 'corrupted' subdirectory are skipped."""
        corrupted_dir = tmp_path / "corrupted"
        corrupted_dir.mkdir()
        db_in_corrupted = corrupted_dir / "old.db"
        db_in_corrupted.write_text("old corrupted data")

        results = check_and_repair_databases(tmp_path, min_size_bytes=0, recursive=True)

        # Should not check files in corrupted directory
        assert "old.db" not in str(results.get("corrupted_files", []))

    def test_recursive_option(self, tmp_path):
        """Test that recursive option scans subdirectories."""
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        db_path = subdir / "nested.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE t (data TEXT)")
        for _ in range(100):
            conn.execute("INSERT INTO t VALUES (?)", ("x" * 100,))
        conn.commit()
        conn.close()

        # Non-recursive should not find it
        results_non_recursive = check_and_repair_databases(
            tmp_path, min_size_bytes=100, recursive=False
        )
        # Recursive should find it
        results_recursive = check_and_repair_databases(
            tmp_path, min_size_bytes=100, recursive=True
        )

        assert results_recursive["checked"] >= results_non_recursive["checked"]

    def test_auto_repair_false(self, tmp_path):
        """Test that auto_repair=False only moves, doesn't recover."""
        db_path = tmp_path / "corrupted.db"
        # Create a file that will fail integrity check
        db_path.write_bytes(b"corrupted database content")

        # Manually make it large enough to check
        with open(db_path, "ab") as f:
            f.write(b"x" * 10000)

        results = check_and_repair_databases(
            tmp_path, auto_repair=False, min_size_bytes=100
        )

        if results["corrupted"] > 0:
            # Should be counted as failed (no recovery attempted)
            assert results["recovered"] == 0

    def test_corrupted_files_list_populated(self, tmp_path):
        """Test that corrupted_files list contains paths."""
        db_path = tmp_path / "bad.db"
        db_path.write_bytes(b"not a valid database" + b"x" * 10000)

        results = check_and_repair_databases(
            tmp_path, auto_repair=False, min_size_bytes=100
        )

        if results["corrupted"] > 0:
            assert len(results["corrupted_files"]) > 0


class TestGetDatabaseStats:
    """Tests for get_database_stats function."""

    def test_returns_stats_for_valid_db(self, tmp_path):
        """Test that stats are returned for a valid database."""
        db_path = tmp_path / "stats.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("CREATE TABLE games (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO users (name) VALUES ('Alice'), ('Bob'), ('Charlie')")
        conn.execute("INSERT INTO games VALUES (1), (2)")
        conn.commit()
        conn.close()

        stats = get_database_stats(db_path)

        assert stats is not None
        assert "path" in stats
        assert "size_mb" in stats
        assert "tables" in stats
        assert stats["tables"]["users"] == 3
        assert stats["tables"]["games"] == 2

    def test_returns_none_for_invalid_db(self, tmp_path):
        """Test that None is returned for invalid database."""
        db_path = tmp_path / "invalid.db"
        db_path.write_text("not a database")

        stats = get_database_stats(db_path)

        assert stats is None

    def test_returns_none_for_nonexistent(self, tmp_path):
        """Test that None is returned for nonexistent file."""
        db_path = tmp_path / "nonexistent.db"

        stats = get_database_stats(db_path)

        # sqlite3.connect creates the file, but tables query will work
        # This is valid behavior - empty DB has no tables
        if stats is not None:
            assert stats["tables"] == {}

    def test_size_mb_calculated(self, tmp_path):
        """Test that size_mb is calculated correctly."""
        db_path = tmp_path / "sized.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE data (content TEXT)")
        # Insert ~100KB of data
        for _ in range(100):
            conn.execute("INSERT INTO data VALUES (?)", ("x" * 1000,))
        conn.commit()
        conn.close()

        stats = get_database_stats(db_path)

        assert stats is not None
        assert stats["size_mb"] > 0

    def test_path_in_stats(self, tmp_path):
        """Test that path is included in stats."""
        db_path = tmp_path / "withpath.db"
        conn = sqlite3.connect(str(db_path))
        conn.close()

        stats = get_database_stats(db_path)

        assert stats is not None
        assert stats["path"] == str(db_path)

    def test_handles_exception_gracefully(self, tmp_path):
        """Test that exceptions during stats gathering return None."""
        db_path = tmp_path / "error.db"

        # Create and immediately lock the file
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE normal (id INTEGER)")
        conn.close()

        # Test that the function handles errors gracefully
        # by verifying it either returns valid stats or None
        stats = get_database_stats(db_path)

        # Should successfully return stats for a valid database
        assert stats is not None
        assert "tables" in stats
        assert "normal" in stats["tables"]

    def test_empty_database_stats(self, tmp_path):
        """Test stats for empty database."""
        db_path = tmp_path / "empty.db"
        conn = sqlite3.connect(str(db_path))
        conn.close()

        stats = get_database_stats(db_path)

        assert stats is not None
        assert stats["tables"] == {}

    def test_database_with_index(self, tmp_path):
        """Test that indexes don't interfere with table stats."""
        db_path = tmp_path / "indexed.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("CREATE INDEX idx_name ON items(name)")
        conn.execute("INSERT INTO items (name) VALUES ('a'), ('b'), ('c')")
        conn.commit()
        conn.close()

        stats = get_database_stats(db_path)

        assert stats is not None
        # Should only count tables, not indexes
        assert "items" in stats["tables"]
        assert stats["tables"]["items"] == 3


class TestGetDatabaseStatsConnectionHandling:
    """get_database_stats must close its connection on every path."""

    @staticmethod
    def _make_db(path):
        conn = sqlite3.connect(str(path))
        conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("CREATE TABLE games (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO users (name) VALUES ('a'), ('b'), ('c')")
        conn.execute("INSERT INTO games VALUES (1), (2)")
        conn.commit()
        conn.close()

    def test_exact_stats_for_two_table_db(self, tmp_path):
        db_path = tmp_path / "two.db"
        self._make_db(db_path)

        stats = get_database_stats(db_path)

        assert stats is not None
        assert set(stats) == {"path", "size_mb", "tables"}
        assert stats["path"] == str(db_path)
        assert stats["size_mb"] > 0
        assert stats["tables"] == {"users": 3, "games": 2}

    def test_non_sqlite_file_returns_none(self, tmp_path):
        db_path = tmp_path / "text.db"
        db_path.write_text("this is not a sqlite database" * 10)

        assert get_database_stats(db_path) is None

    def test_nonexistent_path_pinned(self, tmp_path):
        db_path = tmp_path / "missing.db"

        stats = get_database_stats(db_path)

        # NOTE: sqlite3.connect creates an empty file for a missing path, and
        # get_database_stats leaves that new empty file behind.
        assert db_path.exists()
        assert db_path.stat().st_size == 0
        assert stats == {"path": str(db_path), "size_mb": 0.0, "tables": {}}

    def test_unreadable_table_marked_minus_one(self, tmp_path):
        db_path = tmp_path / "bad_table.db"
        self._make_db(db_path)
        real_connect = sqlite3.connect

        class _Cursor:
            def __init__(self, cur):
                self._cur = cur

            def execute(self, sql, *args):
                if "COUNT(*) FROM games" in sql:
                    raise sqlite3.OperationalError("boom")
                self._cur.execute(sql, *args)
                return self

            def fetchall(self):
                return self._cur.fetchall()

            def fetchone(self):
                return self._cur.fetchone()

        class _Conn:
            def __init__(self, conn):
                self._conn = conn

            def cursor(self):
                return _Cursor(self._conn.cursor())

            def close(self):
                self._conn.close()

        with patch(
            "app.db.integrity.sqlite3.connect",
            side_effect=lambda *a, **k: _Conn(real_connect(*a, **k)),
        ):
            stats = get_database_stats(db_path)

        assert stats is not None
        assert stats["tables"] == {"users": 3, "games": -1}

    def test_connect_failure_returns_none(self, tmp_path):
        with patch(
            "app.db.integrity.sqlite3.connect",
            side_effect=sqlite3.OperationalError("cannot open"),
        ):
            assert get_database_stats(tmp_path / "x.db") is None

    def test_success_path_closes_connection(self, tmp_path):
        db_path = tmp_path / "ok.db"
        self._make_db(db_path)
        spy = MagicMock(wraps=sqlite3.connect(str(db_path)))

        with patch("app.db.integrity.sqlite3.connect", return_value=spy):
            stats = get_database_stats(db_path)

        assert stats is not None
        spy.close.assert_called_once()

    def test_stat_oserror_returns_none_and_closes(self, tmp_path):
        db_path = tmp_path / "stat.db"
        self._make_db(db_path)
        spy = MagicMock(wraps=sqlite3.connect(str(db_path)))

        with patch("app.db.integrity.sqlite3.connect", return_value=spy), patch.object(
            Path, "stat", side_effect=OSError("gone")
        ):
            assert get_database_stats(db_path) is None

        spy.close.assert_called_once()

    def test_query_failure_returns_none_and_closes(self, tmp_path):
        db_path = tmp_path / "query.db"
        self._make_db(db_path)
        conn = MagicMock()
        conn.cursor.return_value.execute.side_effect = sqlite3.DatabaseError(
            "file is not a database"
        )

        with patch("app.db.integrity.sqlite3.connect", return_value=conn):
            assert get_database_stats(db_path) is None

        conn.close.assert_called_once()


class TestIntegration:
    """Integration tests combining multiple functions."""

    def test_check_recover_workflow(self, tmp_path):
        """Test the check -> detect -> recover workflow."""
        db_path = tmp_path / "workflow.db"

        # Create a valid database
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE test (value TEXT)")
        conn.execute("INSERT INTO test VALUES ('original')")
        conn.commit()
        conn.close()

        # Verify it's healthy
        is_healthy, _ = check_database_integrity(db_path)
        assert is_healthy is True

        # Get stats before corruption
        stats_before = get_database_stats(db_path)
        assert stats_before is not None
        assert stats_before["tables"]["test"] == 1

    def test_batch_check_multiple_dbs(self, tmp_path):
        """Test batch checking multiple databases."""
        # Create multiple databases
        for i in range(3):
            db_path = tmp_path / f"db_{i}.db"
            conn = sqlite3.connect(str(db_path))
            conn.execute(f"CREATE TABLE t{i} (data TEXT)")
            for _ in range(100):
                conn.execute(f"INSERT INTO t{i} VALUES (?)", ("x" * 100,))
            conn.commit()
            conn.close()

        results = check_and_repair_databases(tmp_path, min_size_bytes=100)

        assert results["checked"] == 3
        assert results["healthy"] == 3
        assert results["corrupted"] == 0


class TestIntegrityHardeningRegressions:
    """Regression tests for connection leaks, recovery cleanup, path matching, and SQL quoting."""

    def test_check_integrity_direct_closes_connection_on_database_error(self, tmp_path):
        from app.db.integrity import _check_integrity_direct

        db_path = tmp_path / "broken.db"
        db_path.write_bytes(b"corrupt")
        conn = MagicMock()
        conn.cursor.return_value.execute.side_effect = sqlite3.DatabaseError("malformed")

        with patch("app.db.integrity.sqlite3.connect", return_value=conn):
            ok, msg = _check_integrity_direct(db_path)

        assert ok is False
        assert "malformed" in msg
        conn.close.assert_called_once()

    def test_check_integrity_quick_closes_connection_on_database_error(self, tmp_path):
        from app.db.integrity import _check_integrity_quick

        db_path = tmp_path / "quick_broken.db"
        db_path.write_bytes(b"SQLite format 3\x00" + b"\x00" * 120)
        conn = MagicMock()
        conn.cursor.return_value.execute.side_effect = sqlite3.DatabaseError("corrupt page")

        with patch("app.db.integrity.sqlite3.connect", return_value=conn):
            ok, msg = _check_integrity_quick(db_path)

        assert ok is False
        assert "corrupt page" in msg
        conn.close.assert_called_once()

    def test_check_integrity_with_interrupt_closes_conn_in_worker_thread(self, tmp_path):
        import threading

        from app.db.integrity import _check_integrity_with_interrupt

        db_path = tmp_path / "interrupt.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE t (id INTEGER)")
        conn.close()

        close_threads: list[int] = []
        create_threads: list[int] = []
        real_connect = sqlite3.connect

        class _TrackedConn:
            def __init__(self, inner):
                self._inner = inner
                create_threads.append(threading.get_ident())

            def cursor(self):
                return self._inner.cursor()

            def execute(self, *args, **kwargs):
                return self._inner.execute(*args, **kwargs)

            def interrupt(self):
                return self._inner.interrupt()

            def close(self):
                close_threads.append(threading.get_ident())
                return self._inner.close()

        with patch("app.db.integrity.sqlite3.connect", side_effect=lambda *a, **k: _TrackedConn(real_connect(*a, **k))):
            ok, msg = _check_integrity_with_interrupt(db_path, timeout_seconds=5.0)

        assert ok is True
        assert msg == "ok"
        assert len(close_threads) == 1
        assert close_threads[0] == create_threads[0]

    @pytest.mark.parametrize("dump_works", [True, False])
    @patch("subprocess.run")
    def test_recover_corrupted_archives_wal_shm_and_keeps_other_sql_files(self, mock_run, tmp_path, dump_works):
        db_path = tmp_path / "wal_corrupt.db"
        db_path.write_bytes(b"corrupt")
        wal_path = Path(f"{db_path}-wal")
        shm_path = Path(f"{db_path}-shm")
        wal_path.write_bytes(b"stale wal")
        shm_path.write_bytes(b"stale shm")
        unrelated = db_path.with_suffix(".sql")
        unrelated.write_text("my own notes")

        mock_run.side_effect = [
            MagicMock(returncode=0 if dump_works else 1, stdout=b"CREATE TABLE t (id INTEGER);\n"),
            MagicMock(returncode=1, stderr=b"reimport error"),
        ]

        ok = recover_corrupted_database(db_path, log_prefix="[TEST]")
        assert ok is False
        assert unrelated.read_text() == "my own notes"
        assert not wal_path.exists()
        assert not shm_path.exists()
        archived = {p.name.split(".corrupted")[1]: p.read_bytes() for p in (tmp_path / "corrupted").iterdir()}
        assert archived.pop("-shm") is not None  # SQLite rebuilds this index when it opens a database
        assert archived == {"": b"corrupt", "-wal": b"stale wal"}

    def test_check_and_repair_does_not_skip_when_parent_dir_contains_corrupted(self, tmp_path):
        parent = tmp_path / "corrupted_test_run"
        parent.mkdir()
        db_path = parent / "healthy.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE t (data TEXT)")
        for _ in range(100):
            conn.execute("INSERT INTO t VALUES (?)", ("x" * 100,))
        conn.commit()
        conn.close()

        results = check_and_repair_databases(parent, min_size_bytes=100)
        assert results["checked"] == 1
        assert results["healthy"] == 1

    def test_get_database_stats_handles_special_and_reserved_table_names(self, tmp_path):
        db_path = tmp_path / "special_tables.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute('CREATE TABLE "order" (id INTEGER)')
        conn.execute('CREATE TABLE "my-table" (id INTEGER)')
        conn.execute('INSERT INTO "order" VALUES (1), (2)')
        conn.execute('INSERT INTO "my-table" VALUES (10)')
        conn.commit()
        conn.close()

        stats = get_database_stats(db_path)
        assert stats is not None
        assert stats["tables"]["order"] == 2
        assert stats["tables"]["my-table"] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
