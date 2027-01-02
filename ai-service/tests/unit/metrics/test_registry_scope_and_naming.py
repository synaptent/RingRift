"""Regression tests for custom registry, registry=None, and namespace/subsystem/unit handling in app/metrics/registry.py."""

from __future__ import annotations

from prometheus_client import REGISTRY, CollectorRegistry, Counter, Gauge, Histogram

from app.metrics.registry import (
    get_all_prometheus_metrics,
    get_metric,
    is_metric_registered,
    safe_counter,
    safe_gauge,
    safe_histogram,
    safe_metric,
)


def test_safe_metric_uses_custom_registry_and_isolates_from_global_registry() -> None:
    """Passing registry=custom must deduplicate inside custom without leaking or colliding with REGISTRY."""
    reg_a = CollectorRegistry()
    reg_b = CollectorRegistry()
    name = "test_custom_reg_isolation_total"

    # Register in global REGISTRY first, then verify custom registries get their own collectors.
    global_c = safe_counter(name, "Global counter")
    a1 = safe_counter(name, "Custom A", registry=reg_a)
    a2 = safe_counter(name, "Custom A repeat", registry=reg_a)
    b1 = safe_counter(name, "Custom B", registry=reg_b)

    assert a1 is a2
    assert a1 is not global_c
    assert b1 is not a1
    assert is_metric_registered(name, registry=reg_a) is True
    assert get_metric(name, registry=reg_a) is a1
    assert name in get_all_prometheus_metrics(registry=reg_a)


def test_safe_metric_with_registry_none_returns_fresh_unregistered_metric() -> None:
    """Explicit registry=None must create an unregistered metric rather than returning one from REGISTRY."""
    name = "test_explicit_registry_none_gauge"
    global_g = safe_gauge(name, "Global gauge")
    unreg_g = safe_gauge(name, "Unregistered gauge", registry=None)

    assert unreg_g is not global_g
    assert get_metric(name) is global_g


def test_safe_metric_deduplicates_namespace_subsystem_and_unit_metrics() -> None:
    """Repeated calls with namespace, subsystem, or unit must return the existing collector instead of crashing."""
    reg = CollectorRegistry()

    c1 = safe_metric(
        Counter,
        "requests_total",
        "Namespaced requests",
        namespace="ringrift_ns_test",
        subsystem="ai",
        registry=reg,
    )
    c2 = safe_metric(
        Counter,
        "requests_total",
        "Namespaced requests repeat",
        namespace="ringrift_ns_test",
        subsystem="ai",
        registry=reg,
    )
    assert c1 is c2

    h1 = safe_histogram(
        "eval_latency",
        "Latency",
        unit="seconds",
        registry=reg,
    )
    h2 = safe_histogram(
        "eval_latency",
        "Latency repeat",
        unit="seconds",
        registry=reg,
    )
    assert h1 is h2

    # Counter with _total and unit on same custom registry deduplicates cleanly too.
    cu1 = safe_counter("bytes_total", "Bytes", unit="bytes", registry=reg)
    cu2 = safe_counter("bytes_total", "Bytes repeat", unit="bytes", registry=reg)
    assert cu1 is cu2

    # Negative control: global REGISTRY is untouched by custom-registry registrations.
    assert get_metric("ringrift_ns_test_ai_requests_total") is None
    assert get_metric("eval_latency_seconds") is None
    assert REGISTRY is not reg
