"""Regression & parity tests for circuit_breaker_base.py.

Covers HALF_OPEN success_count reset, OPEN->HALF_OPEN notifications,
lock-free callback dispatch, exponential backoff overflow, NaN/Inf config
validation, escalation reset on force_reset/force_close, OperationCircuitBreaker
TTL decay, try_active_recovery race & no-op probe guard, registry singleton
reset, decay_all_circuit_breakers accounting, and tier/timestamp edge cases.
"""

from __future__ import annotations

import logging
import math
import time
from unittest.mock import MagicMock

import pytest

import app.coordination.circuit_breaker_base as cb_mod
from app.coordination.circuit_breaker_base import (
    CircuitBreakerBase,
    CircuitConfig,
    CircuitDataBase,
    CircuitState,
    CircuitStatusBase,
    OperationCircuitBreaker,
    OperationCircuitBreakerRegistry,
    decay_all_circuit_breakers,
    get_operation_circuit_breaker,
    get_operation_circuit_registry,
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


def test_timeout_recovery_notifies_open_to_half_open_transition() -> None:
    """Natural timeout transition OPEN -> HALF_OPEN must invoke on_state_change callback."""
    events: list[tuple[str, CircuitState, CircuitState]] = []
    cfg = CircuitConfig(
        failure_threshold=1,
        recovery_timeout=0.05,
        backoff_multiplier=1.0,
        jitter_factor=0.0,
    )
    cb = _TestBreaker(config=cfg, on_state_change=lambda t, o, n: events.append((t, o, n)))

    cb.record_failure("n1")
    assert events == [("n1", CircuitState.CLOSED, CircuitState.OPEN)]

    cb._circuits["n1"].opened_at = time.time() - 1.0
    assert cb.can_execute("n1") is True
    assert events[-1] == ("n1", CircuitState.OPEN, CircuitState.HALF_OPEN)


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

    assert len(lock_held_during_cb) == 6
    assert any(lock_held_during_cb) is False


def test_exponential_backoff_does_not_overflow_for_large_consecutive_opens() -> None:
    """Very large consecutive_opens must cap cleanly at max_backoff without OverflowError."""
    cfg = CircuitConfig(
        recovery_timeout=60.0,
        backoff_multiplier=2.0,
        max_backoff=300.0,
        jitter_factor=0.0,
    )
    cb = _TestBreaker(config=cfg)
    cb._circuits["n1"] = CircuitDataBase(
        state=CircuitState.OPEN,
        consecutive_opens=2000,
        opened_at=time.time(),
    )
    assert cb.get_status("n1").recovery_timeout == pytest.approx(300.0)


def test_config_and_operation_breaker_reject_nan_inf_and_invalid_bounds() -> None:
    """CircuitConfig and OperationCircuitBreaker must reject NaN/Inf/invalid numeric parameters."""
    with pytest.raises(ValueError, match="recovery_timeout"):
        CircuitConfig(recovery_timeout=math.nan)
    with pytest.raises(ValueError, match="max_backoff"):
        CircuitConfig(max_backoff=math.inf)
    with pytest.raises(ValueError, match="backoff_multiplier"):
        CircuitConfig(backoff_multiplier=math.nan)
    with pytest.raises(ValueError, match="backoff_decay_interval"):
        CircuitConfig(backoff_decay_interval=-1.0)
    with pytest.raises(ValueError, match="backoff_decay_interval"):
        CircuitConfig(backoff_decay_interval=math.nan)
    with pytest.raises(ValueError, match="max_consecutive_opens"):
        OperationCircuitBreaker(max_consecutive_opens=0)


def test_force_reset_and_force_close_clear_operation_escalation_state() -> None:
    """force_reset and force_close must clear OperationCircuitData escalation state and half_open_calls."""
    cfg = CircuitConfig(failure_threshold=1, emit_events=False, jitter_factor=0.0)
    cb = OperationCircuitBreaker(config=cfg, max_consecutive_opens=2)

    # Escalate circuit to tier >= 1
    cb._circuits["n1"] = cb._create_circuit_data()
    data = cb._circuits["n1"]
    data.state = CircuitState.OPEN
    data.consecutive_opens = 10
    data.escalation_tier = 2
    data.escalation_entered_at = time.time() - 10.0
    data.last_probe_at = time.time() - 5.0
    data.consecutive_successful_probes = 2
    data.half_open_calls = 1

    cb.force_reset("n1")
    st = cb.get_status("n1")
    assert st.escalation_tier == 0
    assert st.is_escalated is False
    assert data.escalation_entered_at is None
    assert data.last_probe_at is None
    assert data.half_open_calls == 0

    # Also test force_close
    data.state = CircuitState.OPEN
    data.escalation_tier = 2
    data.escalation_entered_at = time.time()
    data.half_open_calls = 1
    cb.force_close("n1")
    st2 = cb.get_status("n1")
    assert st2.escalation_tier == 0
    assert st2.is_escalated is False
    assert data.half_open_calls == 0


def test_operation_breaker_applies_backoff_ttl_decay_on_reopen_and_tracks_last_closed() -> None:
    """OperationCircuitBreaker must decay consecutive_opens after sustained CLOSED time."""
    cfg = CircuitConfig(
        failure_threshold=1,
        recovery_timeout=0.05,
        backoff_multiplier=2.0,
        backoff_decay_interval=100.0,
        emit_events=False,
        jitter_factor=0.0,
    )
    cb = OperationCircuitBreaker(config=cfg)

    # Simulate circuit that had 8 opens, then closed 350s ago (3 decay periods -> 8 >> 3 = 1)
    cb._circuits["n1"] = cb._create_circuit_data()
    data = cb._circuits["n1"]
    data.state = CircuitState.CLOSED
    data.consecutive_opens = 8
    data.last_closed_at = time.time() - 350.0

    cb.record_failure("n1")
    # Decayed from 8 -> 1, then +1 = 2 (NOT 9!)
    assert data.consecutive_opens == 2

    # Closing via HALF_OPEN -> record_success must stamp last_closed_at
    data.opened_at = time.time() - 1000.0
    assert cb.can_execute("n1") is True
    cb.record_success("n1")
    assert data.last_closed_at is not None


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


def test_registry_reset_instance_clears_module_singleton() -> None:
    """OperationCircuitBreakerRegistry.reset_instance() must also clear get_operation_circuit_registry()."""
    OperationCircuitBreakerRegistry.reset_instance()
    r1 = get_operation_circuit_registry()
    b1 = get_operation_circuit_breaker("ssh")
    b1.force_open("host-a")

    OperationCircuitBreakerRegistry.reset_instance()
    r2 = get_operation_circuit_registry()
    assert r2 is not r1
    assert get_operation_circuit_breaker("ssh").get_state("host-a") == CircuitState.CLOSED


def test_decay_all_circuit_breakers_counts_operation_registry_decays_and_validates_ttl(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """decay_all_circuit_breakers must count operation_registry decays properly and reject bad TTL."""
    OperationCircuitBreakerRegistry.reset_instance()
    breaker = get_operation_circuit_breaker("http")
    breaker.force_open("stale-host")
    breaker._circuits["stale-host"].opened_at = time.time() - 7200.0

    with pytest.raises(ValueError, match="ttl_seconds"):
        breaker.decay_old_circuits(ttl_seconds=-1.0)
    with pytest.raises(ValueError, match="ttl_seconds"):
        breaker.decay_old_circuits(ttl_seconds=math.nan)

    with caplog.at_level(logging.INFO):
        res = decay_all_circuit_breakers(ttl_seconds=3600.0)

    assert res["operation_registry"]["total_decayed"] == 1
    assert res["total_decayed"] >= 1
    assert any("Total TTL decay: 1 circuits reset" in rec.message for rec in caplog.records)
    OperationCircuitBreakerRegistry.reset_instance()


def test_negative_tier_index_and_zero_opened_at_timestamp() -> None:
    """_get_tier_config(-1) must clamp to tier 0; opened_at=0.0 must not be treated as None."""
    cb = OperationCircuitBreaker(config=CircuitConfig(emit_events=False))
    assert cb._get_tier_config(-1) == cb._get_tier_config(0)

    status = CircuitStatusBase(
        target="epoch-node",
        state=CircuitState.OPEN,
        failure_count=1,
        success_count=0,
        last_failure_time=0.0,
        last_success_time=None,
        opened_at=0.0,
        half_open_at=None,
        recovery_timeout=60.0,
    )
    assert status.time_since_open is not None
    assert status.time_since_open > 0.0

    # Future opened_at (clock skew) must clamp to >= 0.0
    future_status = CircuitStatusBase(
        target="skew-node",
        state=CircuitState.OPEN,
        failure_count=1,
        success_count=0,
        last_failure_time=None,
        last_success_time=None,
        opened_at=time.time() + 100.0,
        half_open_at=None,
        recovery_timeout=60.0,
    )
    assert future_status.time_since_open == 0.0


def test_get_summary_single_pass_and_get_all_open_circuits_single_query() -> None:
    """get_summary must compute open_count and open_targets consistently in one pass; get_all_open_circuits calls once."""
    cfg = CircuitConfig(failure_threshold=1, recovery_timeout=60.0, jitter_factor=0.0)
    cb = _TestBreaker(config=cfg)
    cb.record_failure("n1")
    cb.record_failure("n2")

    # Patch get_open_circuits to fail if get_summary calls it a second time
    cb.get_open_circuits = MagicMock(side_effect=AssertionError("get_summary should not re-scan"))  # type: ignore[method-assign]
    summary = cb.get_summary()
    assert summary["open"] == 2
    assert set(summary["open_targets"]) == {"n1", "n2"}

    # Verify get_all_open_circuits calls breaker.get_open_circuits() exactly once
    reg = OperationCircuitBreakerRegistry()
    b = reg.get_breaker("ssh")
    b.force_open("host-x")
    spy = MagicMock(wraps=b.get_open_circuits)
    b.get_open_circuits = spy  # type: ignore[method-assign]
    all_open = reg.get_all_open_circuits()
    assert all_open == {"ssh": ["host-x"]}
    assert spy.call_count == 1
    assert hasattr(cb_mod.OperationCircuitBreaker, "_prometheus_lock")
