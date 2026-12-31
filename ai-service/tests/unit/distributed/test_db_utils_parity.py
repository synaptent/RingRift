"""Parity and correctness regression tests for app.distributed.db_utils."""

from __future__ import annotations

import json
import sqlite3
import threading
from unittest.mock import patch

import pytest

from app.distributed import db_utils
from app.distributed.db_utils import (
    DatabaseRegistry,
    SQLiteConnectionLimiter,
    ThreadLocalConnectionPool,
    TransactionManager,
    apply_pragmas,
    exclusive_db_lock,
    get_db_connection,
    load_state_safely,
    safe_transaction,
    set_query_timeout,
    timed_query,
)


def _init_items_table(db_path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
        conn.commit()
    finally:
        conn.close()


def _fresh_limiter(max_connections: int = 2, warn_threshold: int = 1) -> SQLiteConnectionLimiter:
    """Create an isolated SQLiteConnectionLimiter instance without mutating the global singleton."""
    limiter = object.__new__(SQLiteConnectionLimiter)
    limiter._initialized = False
    limiter.MAX_CONNECTIONS = max_connections
    limiter.WARN_THRESHOLD = warn_threshold
    limiter._disabled = False
    limiter.__init__()
    return limiter


def _fresh_registry(base_path) -> DatabaseRegistry:
    """Create an isolated DatabaseRegistry instance without mutating the global singleton."""
    reg = object.__new__(DatabaseRegistry)
    reg._initialized = False
    reg.__init__()
    reg.set_base_path(base_path)
    return reg


def test_registry_connection_rolls_back_pooled_conn_on_non_sqlite_exception(tmp_path) -> None:
    """DatabaseRegistry.connection(new_connection=False) must rollback on non-sqlite errors.

    Without rollback, the pooled connection stays in_transaction=True and leaks the
    failed write into the next caller's commit.
    """
    reg = _fresh_registry(tmp_path)
    db_path = reg.get_path("elo")
    _init_items_table(db_path)

    try:
        with pytest.raises(ValueError, match="failed"), reg.connection("elo", new_connection=False) as conn:
            conn.execute("INSERT INTO items (name) VALUES (?)", ("leaked",))
            raise ValueError("failed")

        # Next caller commits an unrelated write; the failed row must NOT be persisted.
        with reg.connection("elo", new_connection=False) as conn:
            assert not conn.in_transaction
            conn.execute("INSERT INTO items (name) VALUES (?)", ("valid",))

        with reg.connection("elo", new_connection=True) as conn:
            names = [r["name"] for r in conn.execute("SELECT name FROM items").fetchall()]
        assert names == ["valid"]
    finally:
        reg.close_all()


def test_registry_get_connection_is_thread_safe_per_thread(tmp_path) -> None:
    """DatabaseRegistry.get_connection must not share check_same_thread=True connections across threads."""
    reg = _fresh_registry(tmp_path)
    try:
        main_conn = reg.get_connection("elo")
        main_conn.execute("CREATE TABLE t (x INTEGER)")
        main_conn.commit()

        errors: list[BaseException] = []

        def worker() -> None:
            try:
                worker_conn = reg.get_connection("elo")
                assert worker_conn.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 0
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        t = threading.Thread(target=worker)
        t.start()
        t.join(timeout=5.0)
        assert not errors, f"Worker thread failed with cross-thread connection error: {errors}"
    finally:
        reg.close_all()


def test_registry_get_connection_reconnects_externally_closed_conn(tmp_path) -> None:
    """DatabaseRegistry.get_connection must transparently reconnect if a pooled connection was closed."""
    reg = _fresh_registry(tmp_path)
    try:
        conn1 = reg.get_connection("elo")
        conn1.execute("CREATE TABLE t (x INTEGER)")
        conn1.commit()
        conn1.close()

        conn2 = reg.get_connection("elo")
        assert conn2 is not conn1
        assert conn2.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 0
    finally:
        reg.close_all()


def test_registry_literal_path_creates_dirs_and_schema_version_isolated_by_path(tmp_path) -> None:
    """get_path() must honor create_dirs=True for literal paths, and schema version cache must
    not leak across set_base_path() switches.
    """
    base_a = tmp_path / "base_a"
    base_b = tmp_path / "base_b"
    reg = _fresh_registry(base_a)
    try:
        literal_db = tmp_path / "nested" / "sub" / "custom.db"
        resolved = reg.get_path(str(literal_db), create_dirs=True)
        assert resolved == literal_db
        assert literal_db.parent.is_dir()

        reg.set_schema_version("elo", 7)
        assert reg.get_schema_version("elo") == 7

        # Switching base path must NOT return base_a's cached schema version
        reg.set_base_path(base_b)
        assert reg.get_schema_version("elo") == 0
    finally:
        reg.close_all()


def test_apply_pragmas_rejects_unsafe_pragma_values(tmp_path) -> None:
    """apply_pragmas must reject SQL-injection or malformed PRAGMA values instead of executing/crashing."""
    db_path = tmp_path / "pragmas.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE keep_me (id INTEGER)")
        conn.commit()

        apply_pragmas(
            conn,
            profile="minimal",
            custom_pragmas={
                "cache_size": "-2000; DROP TABLE keep_me; --",
                "busy_timeout": float("nan"),
                "foreign_keys": True,
            },
        )
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM keep_me").fetchone()[0] == 0
    finally:
        conn.close()


def test_connection_limiter_event_emission_does_not_deadlock() -> None:
    """Warning/backpressure events must be emitted OUTSIDE self._condition so subscribers
    calling get_stats() do not deadlock.
    """
    limiter = _fresh_limiter(max_connections=2, warn_threshold=1)
    observed_stats: list[dict] = []

    def reentrant_warning(current_count: int) -> None:
        observed_stats.append(limiter.get_stats())

    def reentrant_backpressure(db_path: str, wait_time: float) -> None:
        observed_stats.append(limiter.get_stats())

    limiter._emit_warning_event = reentrant_warning  # type: ignore[method-assign]
    limiter._emit_backpressure_event = reentrant_backpressure  # type: ignore[method-assign]

    done = threading.Event()
    errors: list[BaseException] = []

    def run_acquire() -> None:
        try:
            assert limiter.acquire("a.db", timeout=0.05) is True
            assert limiter.acquire("b.db", timeout=0.05) is True
            assert limiter.acquire("c.db", timeout=0.01) is False
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            limiter.release()
            limiter.release()
            done.set()

    t = threading.Thread(target=run_acquire, daemon=True)
    t.start()
    finished = done.wait(timeout=2.0)
    assert finished, "SQLiteConnectionLimiter deadlocked while emitting event under lock"
    assert not errors
    assert len(observed_stats) == 2


def test_connection_limiter_validates_timeout_and_uses_monotonic_clock() -> None:
    """SQLiteConnectionLimiter must validate timeout (rejecting NaN/negative/Inf/bool)
    and use monotonic time immune to backward wall-clock jumps.
    """
    limiter = _fresh_limiter(max_connections=1, warn_threshold=1)
    for bad in (float("nan"), float("inf"), -1.0, True):
        with pytest.raises(ValueError, match="timeout"):
            limiter.acquire("a.db", timeout=bad)

    assert limiter.acquire("held.db", timeout=0.1) is True
    try:
        wall_values = iter([1000.0, 900.0, 800.0, 700.0])
        with patch.object(db_utils.time, "time", side_effect=lambda: next(wall_values, 500.0)):
            assert limiter.acquire("blocked.db", timeout=0.02) is False
    finally:
        limiter.release()


def test_connection_limiter_zero_max_connections_stats_no_zero_division() -> None:
    """SQLiteConnectionLimiter.get_stats() must not divide by zero when MAX_CONNECTIONS == 0."""
    zero_limiter = _fresh_limiter(max_connections=0, warn_threshold=0)
    stats = zero_limiter.get_stats()
    assert stats["utilization_pct"] == 0.0


def test_thread_local_pool_creates_parent_dirs_and_reconnects_closed_conn(tmp_path) -> None:
    """ThreadLocalConnectionPool must create missing parent directories and reconnect
    if the cached thread-local connection was closed externally.
    """
    nested_db = tmp_path / "deep" / "dir" / "pool.db"
    pool = ThreadLocalConnectionPool(nested_db)
    try:
        conn = pool.get_connection()
        conn.execute("CREATE TABLE t (v INTEGER)")
        conn.execute("INSERT INTO t VALUES (42)")
        conn.commit()

        conn.close()

        conn2 = pool.get_connection()
        assert conn2 is not conn
        assert conn2.execute("SELECT v FROM t").fetchone()[0] == 42
    finally:
        pool.close_connection()


def test_transaction_manager_execute_with_retry_returns_usable_rows(tmp_path) -> None:
    """TransactionManager.execute_with_retry must return fetched rows rather than a closed cursor."""
    db_path = tmp_path / "tx_mgr.db"
    _init_items_table(db_path)

    mgr = TransactionManager(db_path, max_retries=2, retry_delay=0.01)
    mgr.execute_with_retry("INSERT INTO items (name) VALUES (?)", ("alpha",))
    rows = mgr.execute_with_retry("SELECT name FROM items")
    assert [r["name"] for r in rows] == ["alpha"]


def test_transaction_manager_validates_retry_parameters(tmp_path) -> None:
    """TransactionManager must validate max_retries and retry_delay at construction."""
    db_path = tmp_path / "tx_mgr_args.db"
    for bad_retries in (-1, True):
        with pytest.raises(ValueError, match="max_retries"):
            TransactionManager(db_path, max_retries=bad_retries)
    for bad_delay in (float("nan"), float("inf"), -0.5, True):
        with pytest.raises(ValueError, match="retry_delay"):
            TransactionManager(db_path, retry_delay=bad_delay)


def test_set_query_timeout_and_timed_query_validate_inputs_and_use_monotonic() -> None:
    """set_query_timeout and timed_query must reject NaN/non-positive timeout and invalid
    check_interval, and use time.monotonic() so wall-clock jumps cannot disable timeouts.
    """
    conn = sqlite3.connect(":memory:")
    try:
        with pytest.raises(ValueError, match="timeout_seconds"):
            set_query_timeout(conn, timeout_seconds=float("nan"))
        with pytest.raises(ValueError, match="timeout_seconds"):
            set_query_timeout(conn, timeout_seconds=0.0)
        with pytest.raises(ValueError, match="check_interval"):
            set_query_timeout(conn, timeout_seconds=1.0, check_interval=0)
        with pytest.raises(ValueError, match="check_interval"):
            set_query_timeout(conn, timeout_seconds=1.0, check_interval=True)

        mono_calls = iter([100.0, 105.0, 110.0])
        with (
            patch.object(db_utils.time, "time", side_effect=[1000.0, 500.0, 100.0]),
            patch.object(db_utils.time, "monotonic", side_effect=lambda: next(mono_calls, 200.0)),
            pytest.raises(sqlite3.OperationalError, match="interrupted"),
            timed_query(conn, timeout_seconds=1.0, check_interval=1),
        ):
            conn.execute(
                "WITH RECURSIVE cnt(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM cnt WHERE x<100000) "
                "SELECT COUNT(*) FROM cnt"
            ).fetchall()
    finally:
        conn.close()


def test_timed_query_handles_connection_closed_inside_context() -> None:
    """timed_query must not raise ProgrammingError in finally if conn was closed inside the block."""
    conn = sqlite3.connect(":memory:")
    with timed_query(conn, timeout_seconds=5.0):
        row = conn.execute("SELECT 1").fetchone()
        conn.close()
    assert row == (1,)
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


def test_load_state_safely_rejects_non_dict_json_and_copies_default(tmp_path) -> None:
    """load_state_safely must fall back to a copy of default when JSON contains a non-dict."""
    default = {"count": 0}
    for payload in ("null", "[1, 2, 3]", '"plain string"', "42"):
        state_file = tmp_path / f"state_{abs(hash(payload))}.json"
        state_file.write_text(payload, encoding="utf-8")
        result = load_state_safely(state_file, default=default)
        assert result == {"count": 0}
        result["count"] = 99
        assert default == {"count": 0}, "Caller's default dict must not be aliased/mutated"

    missing_res = load_state_safely(tmp_path / "missing.json", default=default)
    missing_res["count"] = 123
    assert default == {"count": 0}

    valid_file = tmp_path / "valid.json"
    valid_file.write_text(json.dumps({"k": "v", "n": 3}), encoding="utf-8")
    assert load_state_safely(valid_file, default={"k": "default"}) == {"k": "v", "n": 3}


def test_connection_helpers_validate_timeout(tmp_path) -> None:
    """get_db_connection, safe_transaction, and exclusive_db_lock must reject invalid timeouts."""
    db_path = tmp_path / "conn_timeout.db"
    for bad in (float("nan"), float("inf"), -1.0, True):
        with pytest.raises(ValueError, match="timeout"):
            get_db_connection(db_path, timeout=bad)
        with pytest.raises(ValueError, match="timeout"), safe_transaction(db_path, timeout=bad):
            pass
        with pytest.raises(ValueError, match="timeout"), exclusive_db_lock(db_path, timeout=bad):
            pass

    conn = get_db_connection(db_path, timeout=0.0)
    try:
        assert conn.execute("SELECT 1").fetchone()[0] == 1
    finally:
        conn.close()
