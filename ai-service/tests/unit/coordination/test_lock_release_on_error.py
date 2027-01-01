"""Regression tests ensuring acquired locks are released on error in training_protocol and gossip_protocol."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest


class _FakeDistributedLock:
    def __init__(self) -> None:
        self.acquired = 0
        self.released = 0

    def acquire(self, timeout: float = 30.0, blocking: bool = True) -> bool:
        self.acquired += 1
        return True

    def release(self) -> None:
        self.released += 1


def test_training_protocol_releases_lock_if_lock_acquired_event_raises(
    monkeypatch, tmp_path: Path
) -> None:
    from app.coordination import training_protocol as mod
    from app.coordination.training_coordinator import TrainingCoordinator

    fake_lock = _FakeDistributedLock()
    monkeypatch.setattr(mod, "_create_distributed_lock", lambda _name: fake_lock)

    monkeypatch.setattr(TrainingCoordinator, "_get_db_path", lambda _self: tmp_path / "training.db")
    coord = TrainingCoordinator(use_nfs=False)
    try:
        def boom(*_args, **_kwargs) -> None:
            raise RuntimeError("event bus crashed")

        monkeypatch.setattr(coord, "_emit_training_event", boom)

        with pytest.raises(RuntimeError, match="event bus crashed"):
            coord.start_training("hex8", 2)

        assert fake_lock.acquired == 1
        assert fake_lock.released == 1
    finally:
        coord.close()


def test_training_protocol_releases_lock_on_sqlite_interface_error(
    monkeypatch, tmp_path: Path
) -> None:
    from app.coordination import training_protocol as mod
    from app.coordination.training_coordinator import TrainingCoordinator

    fake_lock = _FakeDistributedLock()
    monkeypatch.setattr(mod, "_create_distributed_lock", lambda _name: fake_lock)

    monkeypatch.setattr(TrainingCoordinator, "_get_db_path", lambda _self: tmp_path / "training_prog.db")
    coord = TrainingCoordinator(use_nfs=False)
    try:
        monkeypatch.setattr(coord, "_emit_training_event", lambda *_a, **_kw: None)
        monkeypatch.setattr(coord, "can_start_training", lambda *_a, **_kw: True)

        class _BrokenConn:
            def __init__(self) -> None:
                self.rolled_back = False

            def execute(self, *_a, **_kw):
                raise sqlite3.InterfaceError("Error binding parameter")

            def rollback(self) -> None:
                self.rolled_back = True

        broken = _BrokenConn()
        monkeypatch.setattr(coord, "_get_connection", lambda: broken)

        with pytest.raises(sqlite3.InterfaceError):
            coord.start_training("hex8", 2)

        assert fake_lock.acquired == 1
        assert fake_lock.released == 1
        assert broken.rolled_back is True
    finally:
        coord.close()


def test_training_protocol_rolls_back_if_cleanup_stale_jobs_fails_after_insert(
    monkeypatch, tmp_path: Path
) -> None:
    from app.coordination import training_protocol as mod
    from app.coordination.training_coordinator import TrainingCoordinator

    fake_lock = _FakeDistributedLock()
    monkeypatch.setattr(mod, "_create_distributed_lock", lambda _name: fake_lock)
    monkeypatch.setattr(
        TrainingCoordinator,
        "_get_db_path",
        lambda _self: tmp_path / "training_cleanup_fail.db",
    )

    coord = TrainingCoordinator(use_nfs=False)
    try:
        monkeypatch.setattr(coord, "_emit_training_event", lambda *_a, **_kw: None)
        conn = coord._get_connection()
        # Insert a stale running job so _cleanup_stale_jobs() executes INSERT INTO training_history
        # followed by DELETE FROM training_jobs.
        conn.execute(
            """INSERT INTO training_jobs
               (job_id, board_type, num_players, node_name, node_ip, pid,
                started_at, last_heartbeat, status, model_version, before_elo, metadata)
               VALUES ('stale-job', 'hex8', 2, 'host-1', '192.0.2.10', 1234,
                       1.0, 1.0, 'running', 'v2', 1500.0, '{}')"""
        )
        conn.execute(
            "CREATE TRIGGER fail_stale_delete BEFORE DELETE ON training_jobs "
            "BEGIN SELECT RAISE(ABORT, 'simulated cleanup delete failure'); END"
        )
        conn.commit()

        result = coord.start_training("hex8", 2)

        assert result is None
        assert conn.in_transaction is False
        assert fake_lock.acquired == 1
        assert fake_lock.released == 1
        # The partial INSERT into training_history before the failed DELETE must be rolled back.
        assert conn.execute("SELECT COUNT(*) FROM training_history").fetchone()[0] == 0
    finally:
        coord.close()


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: RuntimeError("contention check failed"),
        lambda: asyncio.TimeoutError("cleanup timed out"),
    ],
)
def test_gossip_with_peer_lock_releases_lock_if_post_acquire_hook_raises(
    exc_factory,
) -> None:
    import threading

    from scripts.p2p.gossip_protocol import GossipProtocolMixin

    class _DummyGossip(GossipProtocolMixin):
        def __init__(self) -> None:
            self._per_peer_locks = {}
            self._per_peer_locks_rlock = threading.RLock()
            self._lock_sharding_enabled = False
            self._lock_wait_times = []

        def _log_warning(self, _msg: str) -> None:
            pass

        async def _check_lock_contention(self, _timeout: float) -> None:
            raise exc_factory()

        async def _periodic_lock_cleanup(self) -> None:
            pass

    gossip = _DummyGossip()

    async def _run() -> None:
        if isinstance(exc_factory(), asyncio.TimeoutError):
            result = await gossip._with_peer_lock("peer-1", timeout=1.0)
            assert result is False
        else:
            with pytest.raises(RuntimeError, match="contention check failed"):
                await gossip._with_peer_lock("peer-1", timeout=1.0)

        # Lock MUST NOT remain permanently held after failure/timeout
        lock = gossip._get_peer_lock("peer-1")
        assert lock.locked() is False

    asyncio.run(_run())
