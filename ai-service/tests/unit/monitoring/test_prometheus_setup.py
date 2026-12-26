"""The Prometheus setup watches the services that the Docker setups start."""

import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[4]
SETTINGS = REPO / "monitoring/prometheus/prometheus.yml"
EXAMPLE = REPO / "monitoring/prometheus.yml.example"
COMPOSE_FILES = ["docker-compose.yml", "docker-compose.staging.yml", "docker-compose.production.yml"]
WATCHED = {"ringrift-app": "app", "ringrift-ai-service": "ai-service"}


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _jobs(path: Path) -> dict:
    return {job["job_name"]: job for job in _load(path)["scrape_configs"]}


def _targets(job: dict) -> list:
    return [target for group in job["static_configs"] for target in group["targets"]]


@pytest.mark.parametrize("compose_file", COMPOSE_FILES)
@pytest.mark.parametrize(("job", "service"), WATCHED.items())
def test_both_services_are_watched_under_their_compose_name(compose_file, job, service):
    compose = _load(REPO / compose_file)
    mounts = compose["services"]["prometheus"]["volumes"]
    assert any(mount.startswith("./monitoring/prometheus/prometheus.yml:") for mount in mounts)
    assert service in compose["services"]

    (target,) = _targets(_jobs(SETTINGS)[job])
    assert target.split(":")[0] == service


def test_the_ports_are_the_ones_the_services_listen_on():
    jobs = _jobs(SETTINGS)
    production = _load(REPO / "docker-compose.production.yml")["services"]["app"]["environment"]
    assert _targets(jobs["ringrift-app"]) == ["app:3000"]
    assert "PORT=3000" in production
    assert _targets(jobs["ringrift-ai-service"]) == ["ai-service:8001"]
    assert "AI_SERVICE_URL=http://ai-service:8001" in production


def test_an_alert_reports_each_watched_service_that_is_down():
    rules = [r for g in _load(REPO / "monitoring/prometheus/alerts.yml")["groups"] for r in g["rules"]]
    for job in WATCHED:
        assert any(f'up{{job="{job}"}} == 0' in rule["expr"] for rule in rules), job


@pytest.mark.parametrize("path", [SETTINGS, EXAMPLE], ids=["settings", "example"])
def test_no_real_addresses_and_labels_prometheus_accepts(path):
    for name, job in _jobs(path).items():
        for group in job["static_configs"]:
            labels = group.get("labels", {})
            assert isinstance(labels, dict), name
            assert all(isinstance(value, str) for value in labels.values()), name
        for target in _targets(job):
            assert not re.match(r"\d+\.\d+\.\d+\.\d+", target), f"{name}: {target}"


def _rules(name: str) -> list:
    return [rule for group in _load(REPO / "monitoring/prometheus" / name)["groups"] for rule in group["rules"]]


@pytest.mark.parametrize("compose_file", COMPOSE_FILES)
def test_only_the_staging_setup_loads_the_staging_alerts(compose_file):
    mounts = _load(REPO / compose_file)["services"]["prometheus"]["volumes"]
    targets = [mount.split(":")[1] for mount in mounts if "staging-alerts.yml" in mount]
    if compose_file == "docker-compose.staging.yml":
        assert targets == ["/etc/prometheus/staging/alerts.yml"]
        assert "/etc/prometheus/staging/*.yml" in _load(SETTINGS)["rule_files"]
    else:
        assert targets == []


def test_staging_alerts_are_not_in_the_lists_for_every_setup():
    for name in ("alerts.yml", "alerting-rules.yaml"):
        for rule in _rules(name):
            assert "staging" not in rule["alert"].lower()
            assert rule.get("labels", {}).get("environment") != "staging"
    assert _rules("staging-alerts.yml")


def test_memory_alerts_name_the_program_they_describe():
    alerts = [rule for rule in _rules("alerts.yml") if "process_resident_memory_bytes" in rule["expr"]]
    assert len(alerts) == 2
    assert all('process_resident_memory_bytes{job="ringrift-app"}' in rule["expr"] for rule in alerts)
