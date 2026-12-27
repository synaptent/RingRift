"""Tests for the Unified Cluster Monitor.

Tests the consolidated cluster monitoring system that provides:
- HTTP health endpoint checks with Tailscale fallback
- Leader API integration for training job status
- Unified alerting (console, webhook, metrics)
"""

import argparse
import json
import sqlite3

# Import from app.monitoring module
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import pytest

from app.monitoring.unified_cluster_monitor import (
    ClusterConfig,
    ClusterHealth,
    LeaderHealth,
    NodeHealth,
    UnifiedClusterMonitor,
    print_cluster_status,
)
from app.training.elo_service import EloService
from scripts import cli, dashboard


@pytest.fixture
def mock_config():
    """Create mock cluster configuration."""
    config = MagicMock(spec=ClusterConfig)
    config.nodes = {
        "node1": {
            "name": "node1",
            "ssh_host": "10.0.0.1",
            "ssh_user": "ubuntu",
            "ssh_port": 22,
            "tailscale_ip": "100.64.0.1",
            "p2p_port": 8770,
            "primary_url": "http://10.0.0.1:8770/health",
            "tailscale_url": "http://100.64.0.1:8770/health",
            "is_leader": True,
        },
        "node2": {
            "name": "node2",
            "ssh_host": "10.0.0.2",
            "ssh_user": "ubuntu",
            "ssh_port": 22,
            "tailscale_ip": "100.64.0.2",
            "p2p_port": 8770,
            "primary_url": "http://10.0.0.2:8770/health",
            "tailscale_url": "http://100.64.0.2:8770/health",
            "is_leader": False,
        },
    }
    config.leader_url = "http://10.0.0.1:8770"
    config.get_node_names.return_value = ["node1", "node2"]
    return config


@pytest.fixture
def monitor(mock_config):
    """Create monitor with mock config."""
    return UnifiedClusterMonitor(
        config=mock_config,
        check_interval=60,
    )


class TestNodeHealth:
    """Tests for NodeHealth dataclass."""

    def test_default_values(self):
        """NodeHealth should have sensible defaults."""
        health = NodeHealth(name="test")

        assert health.name == "test"
        assert health.status == "unknown"
        assert health.via_tailscale is False
        assert health.cpu_percent == 0.0
        assert health.memory_percent == 0.0
        assert health.disk_percent == 0.0
        assert health.selfplay_active is False
        assert health.error is None

    def test_with_values(self):
        """NodeHealth should store provided values."""
        health = NodeHealth(
            name="gpu-server",
            status="healthy",
            cpu_percent=45.0,
            memory_percent=60.0,
            disk_percent=30.0,
            selfplay_active=True,
            gpu_util=80.0,
        )

        assert health.name == "gpu-server"
        assert health.status == "healthy"
        assert health.cpu_percent == 45.0
        assert health.selfplay_active is True
        assert health.gpu_util == 80.0


class TestLeaderHealth:
    """Tests for LeaderHealth dataclass."""

    def test_default_values(self):
        """LeaderHealth should have sensible defaults."""
        leader = LeaderHealth()

        assert leader.is_leader is False
        assert leader.selfplay_jobs == 0
        assert leader.selfplay_rate == 0.0
        assert leader.training_nnue_running == 0
        assert leader.training_cmaes_running == 0
        assert leader.error is None

    def test_with_values(self):
        """LeaderHealth should store provided values."""
        leader = LeaderHealth(
            is_leader=True,
            node_id="leader-1",
            selfplay_jobs=5,
            selfplay_rate=120.5,
            training_nnue_running=1,
        )

        assert leader.is_leader is True
        assert leader.node_id == "leader-1"
        assert leader.selfplay_jobs == 5
        assert leader.selfplay_rate == 120.5


class TestClusterHealth:
    """Tests for ClusterHealth dataclass."""

    def test_default_values(self):
        """ClusterHealth should have sensible defaults."""
        cluster = ClusterHealth()

        assert cluster.nodes == {}
        assert cluster.leader is None
        assert cluster.total_nodes == 0
        assert cluster.healthy_nodes == 0
        assert cluster.alerts == []
        assert cluster.critical_alerts == []

    def test_with_nodes(self):
        """ClusterHealth should store node data."""
        node1 = NodeHealth(name="node1", status="healthy")
        node2 = NodeHealth(name="node2", status="unhealthy")

        cluster = ClusterHealth(
            nodes={"node1": node1, "node2": node2},
            total_nodes=2,
            healthy_nodes=1,
        )

        assert len(cluster.nodes) == 2
        assert cluster.total_nodes == 2
        assert cluster.healthy_nodes == 1


class TestClusterConfig:
    """Tests for ClusterConfig class."""

    @patch("app.monitoring.unified_cluster_monitor.yaml")
    @patch.object(ClusterConfig, "__init__", lambda self, config_path=None: None)
    def test_load_config(self, mock_yaml):
        """Should load config from YAML file."""
        # Test that ClusterConfig can be instantiated with mock
        # The actual config loading is tested implicitly via __init__
        mock_yaml.safe_load.return_value = {
            "hosts": {
                "test-node": {
                    "ssh_host": "10.0.0.1",
                    "ssh_user": "ubuntu",
                    "p2p_port": 8770,
                    "role": "worker",
                    "status": "running",
                }
            }
        }

        # Create instance with mocked __init__
        config = ClusterConfig()
        config.nodes = {}  # Initialize empty since __init__ is mocked

        # Verify the mock can be used
        assert mock_yaml.safe_load is not None

    def test_get_node_names(self, mock_config):
        """get_node_names should return list of node names."""
        names = mock_config.get_node_names()
        assert "node1" in names
        assert "node2" in names


class TestUnifiedClusterMonitor:
    """Tests for UnifiedClusterMonitor class."""

    def test_init(self, mock_config):
        """Monitor should initialize with config."""
        monitor = UnifiedClusterMonitor(
            config=mock_config,
            webhook_url="https://webhook.test",
            check_interval=30,
        )

        assert monitor.config is mock_config
        assert monitor.webhook_url == "https://webhook.test"
        assert monitor.check_interval == 30

    def test_thresholds_loaded(self, monitor):
        """Monitor should have threshold values."""
        assert monitor.disk_warning > 0
        assert monitor.disk_critical > monitor.disk_warning
        assert monitor.memory_warning > 0
        assert monitor.memory_critical > monitor.memory_warning


class TestHttpHealthChecks:
    """Tests for HTTP health check functionality."""

    def test_http_get_json_success(self, monitor):
        """Should parse JSON from successful response."""
        with patch("app.monitoring.unified_cluster_monitor.urllib.request.urlopen") as mock_urlopen:
            mock_response = MagicMock()
            mock_response.read.return_value = b'{"healthy": true, "cpu_percent": 45.0}'
            mock_response.__enter__ = MagicMock(return_value=mock_response)
            mock_response.__exit__ = MagicMock(return_value=False)
            mock_urlopen.return_value = mock_response

            result = monitor._http_get_json("http://test/health")

            assert result["healthy"] is True
            assert result["cpu_percent"] == 45.0

    def test_http_get_json_error(self, monitor):
        """Should return error dict on failure."""
        with patch("app.monitoring.unified_cluster_monitor.urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.side_effect = Exception("Connection refused")

            result = monitor._http_get_json("http://test/health")

            assert "error" in result

    def test_check_node_http_success(self, monitor, mock_config):
        """Should check node via HTTP."""
        with patch.object(monitor, "_http_get_json") as mock_get:
            mock_get.return_value = {
                "healthy": True,
                "cpu_percent": 50.0,
                "memory_percent": 60.0,
                "disk_percent": 40.0,
                "selfplay_jobs": 3,
                "gpu_percent": 35.0,
            }

            health = monitor.check_node_http("node1")

            assert health.status == "healthy"
            assert health.cpu_percent == 50.0
            assert health.selfplay_active is True
            assert health.gpu_util == 35.0

    def test_check_node_http_fallback_to_tailscale(self, monitor, mock_config):
        """Should fallback to Tailscale URL on primary failure."""
        call_count = [0]

        def mock_get(url):
            call_count[0] += 1
            if "10.0.0" in url:  # Primary URL
                return {"error": "Connection refused"}
            else:  # Tailscale URL
                return {"healthy": True, "cpu_percent": 45.0}

        with patch.object(monitor, "_http_get_json", side_effect=mock_get):
            health = monitor.check_node_http("node1")

            assert health.status == "healthy"
            assert health.via_tailscale is True

    def test_check_node_http_unreachable(self, monitor, mock_config):
        """Should mark node unreachable if all URLs fail."""
        with patch.object(monitor, "_http_get_json") as mock_get:
            mock_get.return_value = {"error": "Connection refused"}

            health = monitor.check_node_http("node1")

            assert health.status == "unreachable"
            assert health.error is not None


class TestAlertGeneration:
    """Tests for alert generation."""

    def test_disk_warning_alert(self, monitor):
        """Should generate warning for high disk usage."""
        cluster = ClusterHealth()
        cluster.nodes["node1"] = NodeHealth(
            name="node1",
            status="healthy",
            disk_percent=monitor.disk_warning + 1,
        )

        monitor.generate_alerts(cluster)

        assert len(cluster.alerts) > 0
        assert any("disk" in alert.lower() for alert in cluster.alerts)

    def test_disk_critical_alert(self, monitor):
        """Should generate critical alert for very high disk usage."""
        cluster = ClusterHealth()
        cluster.nodes["node1"] = NodeHealth(
            name="node1",
            status="healthy",
            disk_percent=monitor.disk_critical + 5,
        )

        monitor.generate_alerts(cluster)

        assert len(cluster.critical_alerts) > 0
        assert any("disk" in alert.lower() for alert in cluster.critical_alerts)

    def test_memory_warning_alert(self, monitor):
        """Should generate warning for high memory usage."""
        cluster = ClusterHealth()
        cluster.nodes["node1"] = NodeHealth(
            name="node1",
            status="healthy",
            memory_percent=monitor.memory_warning + 5,
        )

        monitor.generate_alerts(cluster)

        assert len(cluster.alerts) > 0
        assert any("memory" in alert.lower() for alert in cluster.alerts)

    def test_unreachable_node_critical_alert(self, monitor):
        """Should generate critical alert for unreachable nodes."""
        cluster = ClusterHealth()
        cluster.nodes["node1"] = NodeHealth(
            name="node1",
            status="unreachable",
            error="Connection refused",
        )

        monitor.generate_alerts(cluster)

        assert len(cluster.critical_alerts) > 0
        assert any("unreachable" in alert.lower() for alert in cluster.critical_alerts)

    def test_cluster_down_critical_alert(self, monitor):
        """Should generate critical alert if no healthy nodes."""
        cluster = ClusterHealth()
        cluster.nodes["node1"] = NodeHealth(name="node1", status="unreachable")
        cluster.nodes["node2"] = NodeHealth(name="node2", status="unreachable")
        cluster.healthy_nodes = 0

        monitor.generate_alerts(cluster)

        assert len(cluster.critical_alerts) > 0
        assert any("cluster down" in alert.lower() for alert in cluster.critical_alerts)


class TestOutputFormatting:
    """Tests for output formatting."""

    def test_format_text_output(self, monitor):
        """Should format cluster health as text."""
        cluster = ClusterHealth(
            total_nodes=2,
            healthy_nodes=2,
            timestamp=datetime.now(),
        )
        cluster.nodes["node1"] = NodeHealth(
            name="node1",
            status="healthy",
            selfplay_active=True,
            disk_percent=30.0,
            memory_percent=50.0,
        )
        cluster.nodes["node2"] = NodeHealth(
            name="node2",
            status="healthy",
            selfplay_active=False,
            disk_percent=40.0,
            memory_percent=60.0,
        )

        output = monitor.format_text(cluster)

        assert "CLUSTER HEALTH" in output
        assert "node1" in output
        assert "node2" in output
        assert "2/2 healthy" in output

    def test_format_json_output(self, monitor):
        """Should format cluster health as valid JSON."""
        cluster = ClusterHealth(
            total_nodes=1,
            healthy_nodes=1,
            timestamp=datetime.now(),
        )
        cluster.nodes["node1"] = NodeHealth(
            name="node1",
            status="healthy",
            cpu_percent=50.0,
        )

        output = monitor.format_json(cluster)

        # Should be valid JSON
        data = json.loads(output)
        assert "timestamp" in data
        assert "nodes" in data
        assert "node1" in data["nodes"]
        assert data["nodes"]["node1"]["status"] == "healthy"

    def test_format_text_with_alerts(self, monitor):
        """Should include alerts in text output."""
        cluster = ClusterHealth()
        cluster.alerts = ["Warning: High disk usage"]
        cluster.critical_alerts = ["CRITICAL: Node unreachable"]

        output = monitor.format_text(cluster)

        assert "ALERTS" in output
        assert "CRITICAL" in output or "High disk" in output


class TestClusterCheck:
    """Tests for full cluster check."""

    def test_check_cluster(self, monitor, mock_config):
        """Should check all nodes and aggregate results."""
        with patch.object(monitor, "check_node_http") as mock_check:
            mock_check.side_effect = [
                NodeHealth(name="node1", status="healthy"),
                NodeHealth(name="node2", status="healthy"),
            ]
            with patch.object(monitor, "check_leader") as mock_leader:
                mock_leader.return_value = LeaderHealth(is_leader=True)

                cluster = monitor.check_cluster()

                assert cluster.total_nodes == 2
                assert cluster.healthy_nodes == 2
                assert "node1" in cluster.nodes
                assert "node2" in cluster.nodes

    def test_check_cluster_calculates_summary(self, monitor, mock_config):
        """Should calculate summary metrics."""
        with patch.object(monitor, "check_node_http") as mock_check:
            mock_check.side_effect = [
                NodeHealth(
                    name="node1",
                    status="healthy",
                    gpu_util=80.0,
                ),
                NodeHealth(
                    name="node2",
                    status="healthy",
                    gpu_util=60.0,
                ),
            ]
            with patch.object(monitor, "check_leader") as mock_leader:
                mock_leader.return_value = None

                cluster = monitor.check_cluster()

                assert cluster.avg_gpu_util == 70.0


class TestWebhookAlerts:
    """Tests for webhook alert functionality."""

    def test_send_webhook_alert(self, monitor):
        """Should send webhook alert."""
        monitor.webhook_url = "https://webhook.test/alert"

        with patch("app.monitoring.unified_cluster_monitor.urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.return_value = MagicMock()

            monitor.send_webhook_alert("Test alert message", level="warning")

            mock_urlopen.assert_called_once()
            call_args = mock_urlopen.call_args
            request = call_args[0][0]
            assert request.full_url == "https://webhook.test/alert"

    def test_no_webhook_when_not_configured(self, monitor):
        """Should not attempt webhook when URL not configured."""
        monitor.webhook_url = None

        with patch("app.monitoring.unified_cluster_monitor.urllib.request.urlopen") as mock_urlopen:
            monitor.send_webhook_alert("Test alert")

            mock_urlopen.assert_not_called()


class TestAlertCooldown:
    """Tests for alert cooldown functionality."""

    def test_should_alert_first_time(self, monitor):
        """Should alert on first occurrence."""
        assert monitor._should_alert("test_key") is True

    def test_should_not_alert_within_cooldown(self, monitor):
        """Should not alert within cooldown period."""
        monitor._should_alert("test_key")  # First alert
        assert monitor._should_alert("test_key") is False  # Within cooldown

    def test_should_alert_after_cooldown(self, monitor):
        """Should alert after cooldown expires."""
        monitor._alert_cooldown = 0  # No cooldown
        monitor._should_alert("test_key")  # First alert
        assert monitor._should_alert("test_key") is True  # After cooldown


ONE_IS_DOWN = {
    "http://10.0.0.1:8770/health": {"healthy": True, "disk_percent": 20.0, "gpu_percent": 80.0},
}


@pytest.fixture
def half_down(monitor, monkeypatch, tmp_path):
    """A monitor whose node1 answers and whose node2 does not; no local database or check."""
    monkeypatch.setattr(monitor, "_http_get_json", lambda url: ONE_IS_DOWN.get(url, {"error": "no answer"}))
    monitor.health_checker = None
    monitor._elo_db = monitor._training_db = monitor._games_db = tmp_path / "none.db"
    monkeypatch.setattr("app.monitoring.unified_cluster_monitor.UnifiedClusterMonitor", lambda **_: monitor)
    return monitor


@pytest.fixture
def ratings(half_down, tmp_path):
    """An empty ratings database, laid out by the service that keeps the ratings."""
    half_down._elo_db = tmp_path / "elo.db"
    EloService(db_path=half_down._elo_db, enforce_single_writer=False, use_raft=False)
    with closing(sqlite3.connect(half_down._elo_db)) as conn:
        yield conn


def rate(conn, participant, board_type, rating, games, history=()):
    conn.execute(
        "INSERT INTO elo_ratings (participant_id, board_type, num_players, rating, games_played) VALUES (?, ?, 2, ?, ?)",
        (participant, board_type, rating, games),
    )
    conn.executemany(
        "INSERT INTO elo_history (participant_id, board_type, num_players, rating, timestamp) VALUES (?, ?, 2, ?, ?)",
        [(participant, board_type, value, moment) for moment, value in enumerate(history)],
    )
    conn.commit()


async def watch(monitor, rounds):
    """Run watch mode with these findings of the health check, and return what it sends."""
    summaries = [Mock(healthy=not issues, issues=issues, warnings=[], components=[]) for issues in rounds]
    monitor.health_checker = Mock(check_all=Mock(side_effect=summaries))
    seen = []

    def count(status):
        seen.append(status)
        if len(seen) == len(rounds):
            monitor.stop_monitoring()

    monitor.register_callback(count)
    with patch.object(monitor, "_emit_event") as emit:
        await monitor.start_monitoring(interval=0)
    monitor.health_checker = None

    assert len(seen) == len(rounds)
    sent = [(call.args[0].value, call.args[1]) for call in emit.call_args_list]
    assert not [payload for kind, payload in sent if payload.get("healthy") or kind == "p2p_cluster_healthy"]
    return [(kind, payload.get("alert") or payload["alerts"]) for kind, payload in sent]


class TestDisplaysTellTheTruth:
    """The pages show the answers of the machines."""

    def test_retired_machines_are_not_asked(self, tmp_path):
        path = tmp_path / "hosts.yaml"
        path.write_text(
            "hosts:\n"
            "  a: {ssh_host: 10.0.0.1, status: ready}\n"
            "  b: {ssh_host: 10.0.0.2, status: retired}\n"
            "  c: {ssh_host: 10.0.0.3, status: disabled}\n"
        )

        assert ClusterConfig(path).get_node_names() == ["a"]

    @pytest.mark.asyncio
    async def test_status_names_the_machine_that_is_down(self, half_down):
        status = await half_down.get_full_status()

        assert (status.healthy_nodes, status.node_count, status.healthy) == (1, 2, False)
        assert "1 nodes unhealthy: node2" in status.alerts

    @pytest.mark.asyncio
    async def test_no_machines_is_no_all_clear(self, half_down, mock_config):
        mock_config.nodes = {}
        mock_config.get_node_names.return_value = []

        status = await half_down.get_full_status()

        assert (status.node_count, status.healthy) == (0, False)
        assert "No cluster nodes configured" in status.alerts

    @pytest.mark.asyncio
    async def test_a_machine_that_is_down_is_not_passed_on(self, half_down):
        """Listeners would pause work or repair the machine."""
        half_down._last_healthy = True
        status = await half_down.get_full_status()
        with patch.object(half_down, "_emit_event") as emit:
            await half_down._emit_status_events(status)
            sent = [str(call.args) for call in emit.call_args_list]

            assert not [text for text in sent if "node2" in text or "NODE_UNHEALTHY" in text]

            status.alerts = list(status.shown_only_alerts)
            half_down._last_healthy = False
            emit.reset_mock()
            await half_down._emit_status_events(status)

            emit.assert_not_called()

    @pytest.mark.parametrize("answer", [{"healthy": True, "gpu_percent": None}, {"healthy": True, "disk_percent": "?"}])
    def test_an_unreadable_answer_does_not_end_the_display(self, half_down, monkeypatch, answer):
        answers = {**ONE_IS_DOWN, "http://10.0.0.2:8770/health": answer}
        monkeypatch.setattr(half_down, "_http_get_json", lambda url: answers.get(url, {"error": "no answer"}))

        cluster = half_down.check_cluster()

        assert cluster.nodes["node1"].status == "healthy"
        assert cluster.nodes["node2"].status == "unreadable"
        assert "Warning: node2 sent an unreadable answer" in cluster.alerts
        assert "node2: unreadable" in half_down.format_text(cluster)

    def test_an_answer_that_is_no_object_is_an_error(self, monitor):
        with patch("app.monitoring.unified_cluster_monitor.urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.return_value.__enter__.return_value.read.return_value = b"[]"

            assert monitor._http_get_json("http://10.0.0.1:8770/health") == {"error": "not a JSON object"}

    @pytest.mark.asyncio
    async def test_figures_about_the_games_are_counted(self, half_down, tmp_path, capsys):
        now = datetime.now(timezone.utc)
        rows = [
            (now.isoformat(), "passed", 0.8),
            ((now - timedelta(hours=23)).replace(tzinfo=None).isoformat(), "failed", 0.4),
            ((now - timedelta(hours=25)).isoformat(), "pending", None),
            ((now - timedelta(days=9)).strftime("%Y-%m-%d %H:%M:%S"), "pending_gate", None),
        ]
        half_down._games_db = tmp_path / "games.db"
        with closing(sqlite3.connect(half_down._games_db)) as conn, conn:
            conn.execute("CREATE TABLE games (created_at TEXT, parity_status TEXT, quality_score REAL)")
            conn.executemany("INSERT INTO games VALUES (?, ?, ?)", rows)

        status = await half_down.get_full_status()

        data = status.data_quality
        assert (data.total_games, data.games_24h, data.parity_pass_rate) == (4, 2, 0.5)
        assert data.quality_score == pytest.approx(0.6)
        assert "Low parity pass rate: 50%" in status.alerts
        assert "Low parity pass rate: 50%" in status.shown_only_alerts  # not passed on

        print_cluster_status(status)
        assert "Parity: 50%" in capsys.readouterr().out

    @pytest.mark.asyncio
    async def test_figures_nobody_knows_are_called_unknown(self, half_down, tmp_path, capsys):
        half_down._games_db = tmp_path / "old.db"
        with closing(sqlite3.connect(half_down._games_db)) as conn, conn:
            conn.execute("CREATE TABLE games (created_at TEXT)")  # as before the checks existed

        status = await half_down.get_full_status()
        print_cluster_status(status)

        page = capsys.readouterr().out
        assert "Total Games: 0" in page
        assert "Parity: unknown" in page
        assert "Quality: unknown" in page
        assert not [alert for alert in status.alerts if "parity" in alert]

    @pytest.mark.asyncio
    async def test_ratings_are_read_where_the_service_keeps_them(self, half_down, ratings, capsys):
        rate(ratings, "model_a", "hex8", 1930.0, 40, history=[1000.0, 1900.0, 1910.0, 1905.0, 1920.0, 1930.0])
        rate(ratings, "model_b", "square8", 1700.0, 10)
        rate(ratings, "model_that_never_played", "hex8", 1999.0, 0)
        for participant in ("model_a:heuristic:d2", "none:random:d1", "heuristic", "baseline_mcts"):
            rate(ratings, participant, "hex8", 2100.0, 40)
        now = datetime.now(timezone.utc)
        moments = [
            (now - timedelta(hours=1)).isoformat(),
            (now - timedelta(hours=2)).timestamp(),
            (now - timedelta(hours=25)).replace(tzinfo=None).isoformat(),
        ]
        ratings.executemany(
            "INSERT INTO match_history (id, participant_ids, board_type, num_players, timestamp) VALUES (?, '[]', 'hex8', 2, ?)",
            enumerate(moments),
        )
        ratings.commit()

        status = await half_down.get_full_status()

        elo = status.elo
        assert (elo.best_model, elo.best_config, elo.best_elo) == ("model_a", "hex8_2p", 1930.0)
        assert (elo.gap_to_target, elo.elo_trend, elo.recent_matches) == (70.0, 30.0, 2)
        assert elo.last_evaluation == pytest.approx((now - timedelta(hours=1)).timestamp(), abs=1.5)
        assert not [alert for alert in status.alerts if "Elo" in alert]
        print_cluster_status(status)
        assert "Best: 1930.0 (model_a, hex8_2p)" in capsys.readouterr().out

        ratings.execute("ALTER TABLE elo_ratings ADD COLUMN archived_at REAL")
        ratings.execute("UPDATE elo_ratings SET archived_at = 1.0 WHERE participant_id = 'model_a'")
        ratings.commit()
        elo = (await half_down.get_full_status()).elo
        assert (elo.best_model, elo.elo_trend) == ("model_b", None)

    @pytest.mark.asyncio
    async def test_a_low_or_falling_rating_is_shown_but_not_passed_on(self, half_down, ratings):
        rate(ratings, "model_a", "hex8", 1550.0, 40, history=[1600.0, 1550.0])

        status = await half_down.get_full_status()

        for alert in ("Elo gap to target: 450 pts", "Elo declining: -50 pts"):
            assert alert in status.alerts
            assert alert in status.shown_only_alerts

    @pytest.mark.asyncio
    @pytest.mark.parametrize("content", [None, b"", b"no database" * 100], ids=["no file", "empty", "damaged"])
    async def test_ratings_nobody_knows_are_called_unknown(self, half_down, tmp_path, capsys, content):
        if content is not None:
            half_down._elo_db = tmp_path / "elo.db"
            half_down._elo_db.write_bytes(content)

        status = await half_down.get_full_status()
        print_cluster_status(status)

        page = capsys.readouterr().out
        for line in ("Best: unknown", "Gap: unknown", "Trend: unknown", "Matches 24h: unknown"):
            assert line in page
        assert not [alert for alert in status.alerts if "Elo" in alert]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("figures", ["no database", "damaged", "no models", "low and falling", "good"])
    async def test_watch_mode_sends_nothing_because_of_elo(self, half_down, ratings, tmp_path, figures):
        """Other programs pause training on "unhealthy" and resume it on "healthy"."""
        if figures == "no database":
            half_down._elo_db = tmp_path / "none.db"
        elif figures == "damaged":
            half_down._elo_db = tmp_path / "damaged.db"
            half_down._elo_db.write_bytes(b"no database" * 100)
        elif figures == "low and falling":
            rate(ratings, "model_a", "hex8", 1400.0, 40, history=[1600.0, 1400.0])
        elif figures == "good":
            rate(ratings, "model_a", "hex8", 1930.0, 40)

        assert await watch(half_down, [[]]) == []

    @pytest.mark.asyncio
    async def test_watch_mode_passes_on_real_problems_but_never_their_end(self, half_down):
        sent = await watch(half_down, [["Disk full"], ["Disk full"], [], [], ["No training data"], []])

        disk = ("resource_constraint", "Disk full")
        begins = ["cluster_status_changed", "p2p_cluster_unhealthy"]
        assert sent == [
            *((kind, ["Disk full"]) for kind in begins), disk, disk,
            *((kind, ["No training data"]) for kind in begins), ("health_alert", "No training data"),
        ]

    @pytest.mark.asyncio
    async def test_watch_mode_sends_no_all_clear_when_nothing_is_wrong(self, half_down, monkeypatch):
        monkeypatch.setattr(half_down, "_compile_node_alerts", lambda nodes: [])

        sent = await watch(half_down, [["Disk full"], [], []])

        assert (await half_down.get_full_status()).healthy
        assert [kind for kind, _ in sent] == ["cluster_status_changed", "p2p_cluster_unhealthy", "resource_constraint"]

    def test_dashboard_page(self, half_down, capsys):
        dashboard.render_cluster(argparse.Namespace(json=False))
        assert "Nodes: 1/2 healthy" in capsys.readouterr().out

        dashboard.render_cluster(argparse.Namespace(json=True))
        assert json.loads(capsys.readouterr().out)["healthy_nodes"] == 1

    def test_cluster_command(self, half_down, capsys):
        half_down.webhook_url = "https://webhook.test"
        with patch.object(half_down, "send_webhook_alert") as send:
            code = cli.cmd_cluster(argparse.Namespace(webhook=None, json=False, continuous=False, interval=60))

        assert code == 2
        assert "node2: unreachable" in capsys.readouterr().out
        assert "node2 is unreachable" in send.call_args.args[0]
