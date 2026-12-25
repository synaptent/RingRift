from __future__ import annotations

import time

from app.coordination.circuit_breaker_base import (
    CircuitBreakerBase,
    CircuitConfig,
    CircuitDataBase,
    CircuitState,
    CircuitStatusBase,
    OperationCircuitBreaker,
)


class _TestBreaker(CircuitBreakerBase):
    def _create_circuit_data(self) -> CircuitDataBase:
        return CircuitDataBase()

    def _create_status(self, target: str, circuit: CircuitDataBase) -> CircuitStatusBase:
        return CircuitStatusBase(
            target=target,
            state=circuit.state,
            failure_count=circuit.failure_count,
            success_count=circuit.success_count,
            last_failure_time=circuit.last_failure_time,
            last_success_time=circuit.last_success_time,
            opened_at=circuit.opened_at,
            half_open_at=circuit.half_open_at,
            recovery_timeout=self._compute_jittered_timeout(circuit),
            consecutive_opens=circuit.consecutive_opens,
        )


def test_half_open_resets_prior_closed_success_count() -> None:
    """Prior CLOSED successes must not carry into HALF_OPEN and prematurely close the circuit."""
    cfg = CircuitConfig(
        failure_threshold=2,
        recovery_timeout=0.05,
        success_threshold=3,
        half_open_max_calls=3,
        backoff_multiplier=1.0,
        jitter_factor=0.0,
    )
    cb = _TestBreaker(config=cfg)

    # Accumulate 5 successes while CLOSED
    for _ in range(5):
        cb.record_success("n1")

    # Open the circuit
    cb.record_failure("n1")
    cb.record_failure("n1")
    assert cb.get_state("n1") == CircuitState.OPEN

    # Transition to HALF_OPEN
    cb._circuits["n1"].opened_at = time.time() - 1.0
    assert cb.can_execute("n1") is True
    assert cb.get_state("n1") == CircuitState.HALF_OPEN

    # Only 1 success in HALF_OPEN must NOT satisfy success_threshold=3!
    cb.record_success("n1")
    assert cb.get_state("n1") == CircuitState.HALF_OPEN
    cb.record_success("n1")
    assert cb.get_state("n1") == CircuitState.HALF_OPEN
    cb.record_success("n1")
    assert cb.get_state("n1") == CircuitState.CLOSED


def test_state_change_callbacks_run_outside_internal_lock() -> None:
    """Callbacks from reset/force_open/force_close/force_reset/decay must run without holding _lock."""
    lock_held_during_cb: list[bool] = []
    cb_holder: list[_TestBreaker] = []

    def check_lock(_target: str, _old: CircuitState, _new: CircuitState) -> None:
        # From another perspective, acquire(blocking=False) on a non-owning thread would fail if held;
        # we check from a helper thread!
        import threading

        acquired = [False]

        def probe() -> None:
            got = cb_holder[0]._lock.acquire(blocking=False)
            acquired[0] = got
            if got:
                cb_holder[0]._lock.release()

        t = threading.Thread(target=probe)
        t.start()
        t.join()
        lock_held_during_cb.append(not acquired[0])

    cb = _TestBreaker(config=CircuitConfig(failure_threshold=1, jitter_factor=0.0), on_state_change=check_lock)
    cb_holder.append(cb)

    cb.force_open("n1")
    cb.force_close("n1")
    cb.force_open("n1")
    cb.force_reset("n1")
    cb.force_open("n1")
    cb._circuits["n1"].opened_at = time.time() - 7200.0
    cb.decay_old_circuits(ttl_seconds=3600.0)

    cb.force_open("n1")
    cb.reset("n1")
    cb.force_open("n1")
    cb.reset_all()
    assert len(lock_held_during_cb) == 10
    assert any(lock_held_during_cb) is False


def test_try_active_recovery_no_probe_noop_and_concurrent_close_race() -> None:
    """try_active_recovery must not stamp last_probe_at when probe_func=None or overwrite CLOSED."""
    cfg = CircuitConfig(failure_threshold=1, emit_events=False, jitter_factor=0.0)
    cb = OperationCircuitBreaker(config=cfg)
    cb.record_failure("n1")
    data = cb._circuits["n1"]
    assert data.last_probe_at is None

    # No probe function -> must NOT burn last_probe_at
    assert cb.try_active_recovery("n1", probe_func=None) is False
    assert data.last_probe_at is None

    # Concurrent force_close while probe_func is running -> must stay CLOSED, not regress to HALF_OPEN
    def probe_while_closing(target: str) -> bool:
        cb.force_close(target)
        return True

    assert cb.try_active_recovery("n1", probe_func=probe_while_closing) is True
    assert cb.get_state("n1") == CircuitState.CLOSED


def test_stale_probe_cannot_modify_replacement_circuit():
    cb = OperationCircuitBreaker(config=CircuitConfig(failure_threshold=1, emit_events=False))
    cb.record_failure("worker")

    def replace(target):
        cb.reset(target)
        cb.force_open(target)
        return True

    assert not cb.try_active_recovery("worker", replace)
    assert cb.get_state("worker") is CircuitState.OPEN


def test_closed_interval_counts_once_when_reopened(monkeypatch):
    now = [120.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    cb = _TestBreaker(
        config=CircuitConfig(
            failure_threshold=1,
            recovery_timeout=1.0,
            jitter_factor=0.0,
            backoff_decay_interval=10.0,
            emit_events=False,
        )
    )
    cb.record_success("worker")
    data = cb._circuits["worker"]
    data.last_closed_at = 100.0
    data.consecutive_opens = 8
    cb.record_failure("worker")
    # Two ten-second intervals halve 8 to 2 and this failure increments to 3.
    assert data.consecutive_opens == 3
    assert cb.get_status("worker").recovery_timeout == 8.0
    now[0] += 3.0
    assert cb.get_state("worker") == CircuitState.OPEN
    now[0] += 5.0
    assert cb.get_state("worker") == CircuitState.HALF_OPEN
