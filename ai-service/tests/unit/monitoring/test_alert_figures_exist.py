"""An alert on a figure that nothing exports can never fire."""

import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[4]
RULE_FILES = ["alerts.yml", "alerting-rules.yaml", "staging-alerts.yml"]
SOURCES = ["src/server", "ai-service/app", "ai-service/scripts"]
# This module writes alert rules itself, so a name in it proves nothing.
NOT_AN_EXPORTER = {"p2p_monitoring.py"}
# Prometheus itself, prom-client's defaults, cAdvisor and postgres_exporter.
FROM_OTHERS = {
    "up",
    "nodejs_active_handles_total",
    "nodejs_eventloop_lag_seconds",
    "process_resident_memory_bytes",
    "container_memory_usage_bytes",
    "pg_stat_activity_count",
}
NAME = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b|\bup\b")
FUNCTIONS = {"histogram_quantile", "max_over_time", "stddev_over_time"}


def figures(expr: str) -> set:
    without_labels = re.sub(r"\{[^}]*\}", "", expr)
    without_grouping = re.sub(r"\b(?:by|without|on|ignoring)\s*\([^)]*\)", "", without_labels)
    return set(NAME.findall(without_grouping)) - FUNCTIONS


@pytest.fixture(scope="module")
def names_in_the_code() -> set:
    names = set()
    for folder in SOURCES:
        for path in (REPO / folder).rglob("*"):
            if path.suffix in {".py", ".ts"} and path.name not in NOT_AN_EXPORTER:
                names.update(NAME.findall(path.read_text(encoding="utf-8", errors="ignore")))
    return names


@pytest.mark.parametrize("rule_file", RULE_FILES)
def test_every_figure_in_an_alert_is_exported(rule_file, names_in_the_code):
    groups = yaml.safe_load((REPO / "monitoring/prometheus" / rule_file).read_text(encoding="utf-8"))["groups"]
    missing = {}
    for rule in (rule for group in groups for rule in group["rules"]):
        for name in figures(rule["expr"]):
            # A histogram is defined under its name without the ending.
            base = re.sub(r"_(?:bucket|count|sum)$", "", name)
            if name not in FROM_OTHERS and not {name, base} & names_in_the_code:
                missing.setdefault(name, []).append(rule["alert"])
    assert missing == {}


def test_figures_are_found_in_an_expression():
    expr = 'sum(rate(a_total{x="b_c"}[5m])) by (le_x) / up{job="j"} > max_over_time(d_e[5m])'
    assert figures(expr) == {"a_total", "up", "d_e"}
