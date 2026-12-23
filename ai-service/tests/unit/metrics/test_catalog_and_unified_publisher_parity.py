"""Focused parity and edge-case tests for app.metrics.catalog & app.metrics.unified_publisher."""

from __future__ import annotations

import math
from unittest.mock import patch

import pytest

from app.metrics.catalog import (
    MetricCatalog,
    MetricCategory,
    MetricInfo,
    MetricType,
)
from app.metrics.unified_publisher import (
    EventBusBackend,
    LoggingBackend,
    MetricConfig,
    MetricsBackend,
    MetricsPublisher,
    MetricTimer,
    PrometheusBackend,
    reset_metrics_publisher,
)

# ---------------------------------------------------------------------------
# app.metrics.catalog tests
# ---------------------------------------------------------------------------


def test_catalog_register_category_reassignment_cleans_old_category():
    catalog = MetricCatalog()
    catalog.register(
        MetricInfo(
            name="ringrift_test_reassigned",
            description="v1",
            metric_type=MetricType.GAUGE,
            category=MetricCategory.TRAINING,
        )
    )
    catalog.register(
        MetricInfo(
            name="ringrift_test_reassigned",
            description="v2",
            metric_type=MetricType.GAUGE,
            category=MetricCategory.EVALUATION,
        )
    )
    training_names = [m.name for m in catalog.get_by_category(MetricCategory.TRAINING)]
    eval_names = [m.name for m in catalog.get_by_category(MetricCategory.EVALUATION)]
    assert "ringrift_test_reassigned" not in training_names
    assert "ringrift_test_reassigned" in eval_names


def test_catalog_register_rejects_empty_or_whitespace_name():
    catalog = MetricCatalog()
    with pytest.raises(ValueError, match="name"):
        catalog.register(
            MetricInfo(
                name="   ",
                description="bad",
                metric_type=MetricType.COUNTER,
                category=MetricCategory.AI,
            )
        )


def test_catalog_get_by_category_returns_deterministic_sorted_order():
    catalog = MetricCatalog()
    for name in ("ringrift_z_metric", "ringrift_a_metric", "ringrift_m_metric"):
        catalog.register(
            MetricInfo(
                name=name,
                description=name,
                metric_type=MetricType.COUNTER,
                category=MetricCategory.CACHE,
            )
        )
    names = [m.name for m in catalog.get_by_category(MetricCategory.CACHE)]
    assert names == sorted(names)


def test_catalog_register_all_sets_initialized_only_after_population():
    catalog = MetricCatalog()
    saw_initialized_during_register = []
    orig_register = catalog.register

    def spy_register(info: MetricInfo) -> None:
        saw_initialized_during_register.append(catalog._initialized)
        orig_register(info)

    with patch.object(catalog, "register", side_effect=spy_register):
        catalog._register_all_metrics()

    assert len(saw_initialized_during_register) > 0
    # _initialized MUST remain False until all built-in metrics are registered
    assert all(flag is False for flag in saw_initialized_during_register)
    assert catalog._initialized is True


def test_catalog_search_is_deterministic_and_register_metric_forwards_buckets_and_module():
    from app.metrics.catalog import get_metric_catalog, register_metric

    MetricCatalog.reset_instance()
    try:
        info = register_metric(
            name="ringrift_test_hist_seconds",
            description="hist",
            metric_type=MetricType.HISTOGRAM,
            category=MetricCategory.EVALUATION,
            labels=["board"],
            unit="seconds",
            buckets=[0.1, 1.0],
            module="app.test",
        )
        assert info.buckets == [0.1, 1.0]
        assert info.module == "app.test"
        matches = get_metric_catalog().search("ringrift_")
        assert [m.name for m in matches] == sorted(m.name for m in matches)
    finally:
        MetricCatalog.reset_instance()


# ---------------------------------------------------------------------------
# app.metrics.unified_publisher tests
# ---------------------------------------------------------------------------


def test_prometheus_backend_handles_unlabeled_counter_gauge_and_histogram():
    backend = PrometheusBackend(prefix="ringrift_ut_unlabeled", histogram_buckets=(0.1, 1.0))

    backend.counter("req_total", 3.0, {})
    backend.gauge("active_workers", 7.0, {})
    backend.histogram("latency_sec", 0.25, {})

    c = backend._counters[("ringrift_ut_unlabeled_req_total", ())]
    g = backend._gauges[("ringrift_ut_unlabeled_active_workers", ())]
    h = backend._histograms[("ringrift_ut_unlabeled_latency_sec", ())]

    assert c._value.get() == pytest.approx(3.0)
    assert g._value.get() == pytest.approx(7.0)
    assert h._sum.get() == pytest.approx(0.25)


def test_publisher_rejects_non_finite_and_negative_counter_values():
    class RecordingBackend(MetricsBackend):
        def __init__(self):
            self.calls: list[tuple[str, str, float, dict[str, str]]] = []

        def counter(self, name, value, labels):
            self.calls.append(("counter", name, value, labels))

        def gauge(self, name, value, labels):
            self.calls.append(("gauge", name, value, labels))

        def histogram(self, name, value, labels):
            self.calls.append(("histogram", name, value, labels))

    pub = MetricsPublisher(MetricConfig(enable_prometheus=False, enable_event_bus=False, enable_logging=False))
    rec = RecordingBackend()
    pub._backends.append(rec)

    pub.counter("bad_neg", -5.0)
    pub.counter("bad_nan", float("nan"))
    pub.gauge("bad_inf", float("inf"))
    pub.histogram("bad_nan_h", float("nan"))
    pub.histogram("bad_neg_h", -1.0)
    assert rec.calls == []

    pub.counter("good_c", 2.0)
    pub.gauge("good_g", -10.5)  # gauges CAN be negative (e.g., Elo delta)
    pub.histogram("good_h", 0.5)
    assert len(rec.calls) == 3


def test_publisher_coerces_non_string_label_values_to_strings():
    pub = MetricsPublisher(
        MetricConfig(
            enable_prometheus=False,
            enable_event_bus=False,
            enable_logging=False,
            default_labels={"env": "test"},
        )
    )
    merged = pub._merge_labels({"num_players": 4, "active": True})
    assert merged == {"env": "test", "num_players": "4", "active": "True"}


def test_metric_timer_uses_monotonic_perf_counter_immune_to_wall_clock_jumps():
    recorded: list[float] = []

    class DummyPub:
        def histogram(self, name, value, labels=None):
            recorded.append(value)

    # Simulate wall-clock time.time() jumping backwards by 100s while perf_counter advances 0.25s
    with (
        patch("app.metrics.unified_publisher.time.time", side_effect=[1000.0, 900.0]),
        patch("app.metrics.unified_publisher.time.perf_counter", side_effect=[10.0, 10.25]),
        MetricTimer(DummyPub(), "step_latency"),
    ):
        pass

    assert len(recorded) == 1
    assert recorded[0] == pytest.approx(0.25)
    assert recorded[0] >= 0.0


def test_prometheus_and_event_bus_avoid_double_prefixing():
    backend = PrometheusBackend(prefix="ringrift", histogram_buckets=(0.1, 1.0))
    assert backend._full_name("ringrift_ut_noprefix_dup") == "ringrift_ut_noprefix_dup"
    assert backend._full_name("ut_needs_prefix") == "ringrift_ut_needs_prefix"

    eb = EventBusBackend(prefix="ringrift")
    assert eb._full_name("ringrift_ut_noprefix_dup") == "ringrift_ut_noprefix_dup"

    lb = LoggingBackend(prefix="ringrift")
    assert lb._full_name("ringrift_ut_noprefix_dup") == "ringrift_ut_noprefix_dup"


def test_prometheus_backend_rejects_invalid_values_directly():
    backend = PrometheusBackend(prefix="ringrift_ut_direct", histogram_buckets=(0.1, 1.0))
    backend.counter("c", -1.0, {})
    backend.gauge("g", float("nan"), {})
    backend.histogram("h", -0.5, {})
    assert backend._counters == {}
    assert backend._gauges == {}
    assert backend._histograms == {}


def test_publisher_singleton_reset_and_thread_lock_present():
    from app.metrics import unified_publisher as up

    reset_metrics_publisher()
    assert hasattr(up, "_publisher_lock")
    pub1 = up.get_metrics_publisher(MetricConfig(enable_prometheus=False, enable_event_bus=False))
    pub2 = up.get_metrics_publisher()
    assert pub1 is pub2
    assert math.isfinite(0.0)
    reset_metrics_publisher()
