"""Regression tests for custom registry, registry=None, and namespace/subsystem/unit handling in app/metrics/registry.py."""

from __future__ import annotations

import pytest
from prometheus_client import REGISTRY, CollectorRegistry, Counter, Gauge, Histogram, Info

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


def test_safe_metric_rejects_cross_type_name_collisions() -> None:
    """Registering a different metric class under a conflicting name must raise TypeError."""
    reg = CollectorRegistry()

    # Gauge("x") vs Counter("x_total") and Counter("x")
    g = safe_gauge("conflict_a", "Gauge A", registry=reg)
    with pytest.raises(TypeError, match="already registered as Gauge, not Counter"):
        safe_counter("conflict_a_total", "Counter A", registry=reg)
    with pytest.raises(TypeError, match="already registered as Gauge, not Counter"):
        safe_counter("conflict_a", "Counter A bare", registry=reg)
    assert get_metric("conflict_a", registry=reg) is g

    # Counter("b_total") vs Gauge("b") and Gauge("b_total")
    c = safe_counter("conflict_b_total", "Counter B", registry=reg)
    with pytest.raises(TypeError, match="already registered as Counter, not Gauge"):
        safe_gauge("conflict_b", "Gauge B", registry=reg)
    with pytest.raises(TypeError, match="already registered as Counter, not Gauge"):
        safe_gauge("conflict_b_total", "Gauge B total", registry=reg)
    assert get_metric("conflict_b", registry=reg) is c

    # Gauge("c_total") vs Counter("c_total") and Counter("c")
    safe_gauge("conflict_c_total", "Gauge C total", registry=reg)
    with pytest.raises(TypeError, match="already registered as Gauge, not Counter"):
        safe_counter("conflict_c_total", "Counter C total", registry=reg)
    with pytest.raises(TypeError, match="already registered as Gauge, not Counter"):
        safe_counter("conflict_c", "Counter C bare", registry=reg)

    # Histogram vs Gauge (base name and derived _bucket suffix)
    safe_histogram("conflict_h", "Hist H", registry=reg)
    with pytest.raises(TypeError, match="already registered as Histogram, not Gauge"):
        safe_gauge("conflict_h", "Gauge H", registry=reg)
    with pytest.raises(TypeError, match="already registered as Histogram, not Gauge"):
        safe_gauge("conflict_h_bucket", "Gauge H bucket", registry=reg)

    # Info vs Gauge (derived _info suffix in both registration orders)
    safe_metric(Info, "conflict_i", "Info I", registry=reg)
    with pytest.raises(TypeError, match="already registered as Info, not Gauge"):
        safe_gauge("conflict_i_info", "Gauge I info", registry=reg)

    safe_gauge("conflict_j_info", "Gauge J info", registry=reg)
    with pytest.raises(TypeError, match="already registered as Gauge, not Info"):
        safe_metric(Info, "conflict_j", "Info J", registry=reg)

    # Namespaced cross-type collision
    safe_metric(Counter, "ns_reqs_total", "NS counter", namespace="rr", subsystem="ai", registry=reg)
    with pytest.raises(TypeError, match="already registered as Counter, not Gauge"):
        safe_metric(Gauge, "ns_reqs", "NS gauge", namespace="rr", subsystem="ai", registry=reg)


def test_safe_metric_same_type_dedup_and_derived_suffix_collision() -> None:
    """Same-type aliases (Counter x vs x_total) deduplicate; distinct derived suffixes reject."""
    reg = CollectorRegistry()

    c1 = safe_counter("same_type_total", "Counter with _total", registry=reg)
    c2 = safe_counter("same_type", "Counter without _total", registry=reg)
    assert c1 is c2

    # Same class, but "same_type_created" is a derived series of "same_type", not the same Counter.
    with pytest.raises(ValueError, match="collides with existing Counter"):
        safe_counter("same_type_created", "Distinct counter on derived name", registry=reg)
