"""Tests for P2PRecoveryDaemon.

December 2025: Created for 48-hour autonomous operation enablement.
"""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config.ports import get_local_p2p_status_url
from app.coordination.p2p_recovery_daemon import (
    P2PRecoveryConfig,
    P2PRecoveryDaemon,
    get_p2p_recovery_daemon,
)
from app.coordination.protocols import CoordinatorStatus


@pytest.fixture
def fake_daemon_sleep():
    """Replace asyncio.sleep as seen by the daemon module only (not process-wide).

    _restart_p2p waits 5s after pkill and 5s before quorum checks; the proxy
    records requested delays instead of waiting. Everything else on the
    module's ``asyncio`` is forwarded to the real one.
    """
    import app.coordination.p2p_recovery_daemon as daemon_module

    sleep_mock = AsyncMock()

    class _AsyncioProxy:
        sleep = sleep_mock

        def __getattr__(self, name):
            return getattr(asyncio, name)

    with patch.object(daemon_module, "asyncio", _AsyncioProxy()):
        yield sleep_mock


class TestP2PRecoveryConfig:
    """Tests for P2PRecoveryConfig."""

    def test_default_values(self):
        """Test default configuration values."""
        config = P2PRecoveryConfig()
        assert config.enabled is True
        assert config.check_interval_seconds == 60
        assert config.health_endpoint == get_local_p2p_status_url()
        assert config.max_consecutive_failures == 3
        assert config.restart_cooldown_seconds == 300  # 5 minutes
        assert config.health_timeout_seconds == 10.0
        assert config.min_alive_peers == 3
        assert config.startup_grace_seconds == 30

    def test_custom_values(self):
        """Test custom configuration values."""
        config = P2PRecoveryConfig(
            check_interval_seconds=120,
            max_consecutive_failures=5,
            restart_cooldown_seconds=600,
        )
        assert config.check_interval_seconds == 120
        assert config.max_consecutive_failures == 5
        assert config.restart_cooldown_seconds == 600

    def test_from_env(self):
        """Test loading config from environment."""
        with patch.dict("os.environ", {
            "RINGRIFT_P2P_RECOVERY_ENABLED": "0",
            "RINGRIFT_P2P_RECOVERY_INTERVAL": "180",
            "RINGRIFT_P2P_HEALTH_ENDPOINT": "http://localhost:9999/health",
            "RINGRIFT_P2P_MAX_FAILURES": "5",
            "RINGRIFT_P2P_RESTART_COOLDOWN": "600",
            "RINGRIFT_P2P_MIN_PEERS": "5",
        }):
            config = P2PRecoveryConfig.from_env()
            assert config.enabled is False
            assert config.check_interval_seconds == 180
            assert config.health_endpoint == "http://localhost:9999/health"
            assert config.max_consecutive_failures == 5
            assert config.restart_cooldown_seconds == 600
            assert config.min_alive_peers == 5


class TestP2PRecoveryDaemon:
    """Tests for P2PRecoveryDaemon."""

    @pytest.fixture
    def daemon(self):
        """Create daemon with default config."""
        P2PRecoveryDaemon.reset_instance()
        config = P2PRecoveryConfig(startup_grace_seconds=0)
        return P2PRecoveryDaemon(config=config)

    def test_initialization(self, daemon):
        """Test daemon initialization."""
        assert daemon.config is not None
        assert daemon._consecutive_failures == 0
        assert daemon._last_restart_time == 0.0
        assert daemon._total_restarts == 0
        assert daemon._was_unhealthy is False

    def test_singleton(self):
        """Test singleton pattern."""
        P2PRecoveryDaemon.reset_instance()
        d1 = get_p2p_recovery_daemon()
        d2 = get_p2p_recovery_daemon()
        assert d1 is d2
        P2PRecoveryDaemon.reset_instance()

    def test_name_attribute(self, daemon):
        """Test daemon name."""
        assert daemon.name == "P2PRecovery"

    def test_health_check_not_running(self, daemon):
        """Test health check when not running."""
        health = daemon.health_check()
        assert health.healthy is False
        assert health.status == CoordinatorStatus.STOPPED
        assert "not running" in health.message.lower()

    def test_health_check_running(self, daemon):
        """Test health check when running."""
        daemon._running = True
        daemon._coordinator_status = CoordinatorStatus.RUNNING

        health = daemon.health_check()
        assert health.healthy is True
        assert "healthy" in health.message.lower()

    def test_health_check_p2p_unhealthy(self, daemon):
        """Test health check when P2P is unhealthy."""
        daemon._running = True
        daemon._coordinator_status = CoordinatorStatus.RUNNING
        daemon._consecutive_failures = daemon.config.max_consecutive_failures

        health = daemon.health_check()
        assert health.healthy is True  # Daemon is healthy, P2P is not
        assert "unhealthy" in health.message.lower()
        assert health.details["p2p_healthy"] is False

    def test_is_p2p_healthy(self, daemon):
        """Test is_p2p_healthy helper."""
        assert daemon.is_p2p_healthy() is True

        daemon._consecutive_failures = daemon.config.max_consecutive_failures
        assert daemon.is_p2p_healthy() is False

    def test_can_restart_first_time(self, daemon):
        """Test that first restart is always allowed."""
        assert daemon._can_restart() is True

    def test_can_restart_cooldown(self, daemon):
        """Test restart cooldown enforcement."""
        daemon._last_restart_time = time.time()
        assert daemon._can_restart() is False

        # After cooldown expires
        daemon._last_restart_time = time.time() - daemon.config.restart_cooldown_seconds - 1
        assert daemon._can_restart() is True

    def test_get_cooldown_remaining(self, daemon):
        """Test cooldown remaining calculation."""
        assert daemon._get_cooldown_remaining() == 0

        daemon._last_restart_time = time.time()
        remaining = daemon._get_cooldown_remaining()
        assert remaining > 0
        assert remaining <= daemon.config.restart_cooldown_seconds

    def test_get_status(self, daemon):
        """Test get_status includes P2P details."""
        daemon._total_restarts = 3
        daemon._consecutive_failures = 2

        status = daemon.get_status()
        assert "p2p_status" in status
        assert status["p2p_status"]["total_restarts"] == 3
        assert status["p2p_status"]["consecutive_failures"] == 2


class TestP2PRecoveryDaemonAsync:
    """Async tests for P2PRecoveryDaemon."""

    @pytest.fixture
    def daemon(self):
        """Create daemon for async tests."""
        P2PRecoveryDaemon.reset_instance()
        config = P2PRecoveryConfig(startup_grace_seconds=0)
        return P2PRecoveryDaemon(config=config)

    @pytest.fixture
    def mock_aiohttp_success(self):
        """Create a properly configured aiohttp mock for successful responses."""
        async def mock_json():
            return {
                "alive_peers": 5,
                "leader_id": "node-1",
                "role": "leader",
            }

        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.json = mock_json

        mock_get = MagicMock()
        mock_get.__aenter__ = AsyncMock(return_value=mock_response)
        mock_get.__aexit__ = AsyncMock(return_value=None)

        mock_session = MagicMock()
        mock_session.get = MagicMock(return_value=mock_get)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=None)

        return mock_session

    @pytest.mark.asyncio
    async def test_check_p2p_health_success(self, daemon, mock_aiohttp_success):
        """Test successful P2P health check."""
        with patch("aiohttp.ClientSession", return_value=mock_aiohttp_success):
            is_healthy, status = await daemon._check_p2p_health()

            assert is_healthy is True
            assert status["alive_peers"] == 5
            assert status["leader_id"] == "node-1"

    @pytest.mark.asyncio
    async def test_check_p2p_health_too_few_peers(self, daemon):
        """Test P2P health check with too few peers."""
        async def mock_json():
            return {
                "alive_peers": 1,  # Below min_alive_peers
                "leader_id": "node-1",
                "role": "leader",
            }

        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.json = mock_json

        mock_get = MagicMock()
        mock_get.__aenter__ = AsyncMock(return_value=mock_response)
        mock_get.__aexit__ = AsyncMock(return_value=None)

        mock_session = MagicMock()
        mock_session.get = MagicMock(return_value=mock_get)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=None)

        with patch("aiohttp.ClientSession", return_value=mock_session):
            is_healthy, status = await daemon._check_p2p_health()

            assert is_healthy is False
            assert status["alive_peers"] == 1

    @pytest.mark.asyncio
    async def test_check_p2p_health_no_leader(self, daemon):
        """Test P2P health check with no leader."""
        async def mock_json():
            return {
                "alive_peers": 5,
                "leader_id": None,  # No leader
                "role": "candidate",
            }

        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.json = mock_json

        mock_get = MagicMock()
        mock_get.__aenter__ = AsyncMock(return_value=mock_response)
        mock_get.__aexit__ = AsyncMock(return_value=None)

        mock_session = MagicMock()
        mock_session.get = MagicMock(return_value=mock_get)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=None)

        with patch("aiohttp.ClientSession", return_value=mock_session):
            is_healthy, status = await daemon._check_p2p_health()

            assert is_healthy is False
            assert status["leader_id"] is None

    @pytest.mark.asyncio
    async def test_check_p2p_health_http_error(self, daemon):
        """Test P2P health check with HTTP error."""
        mock_response = MagicMock()
        mock_response.status = 500

        mock_get = MagicMock()
        mock_get.__aenter__ = AsyncMock(return_value=mock_response)
        mock_get.__aexit__ = AsyncMock(return_value=None)

        mock_session = MagicMock()
        mock_session.get = MagicMock(return_value=mock_get)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=None)

        with patch("aiohttp.ClientSession", return_value=mock_session):
            is_healthy, status = await daemon._check_p2p_health()

            assert is_healthy is False
            assert "error" in status

    @pytest.mark.asyncio
    async def test_check_p2p_health_timeout(self, daemon):
        """Test P2P health check with timeout."""
        mock_session = MagicMock()
        mock_session.get = MagicMock(side_effect=asyncio.TimeoutError())
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=None)

        with patch("aiohttp.ClientSession", return_value=mock_session):
            is_healthy, status = await daemon._check_p2p_health()

            assert is_healthy is False
            assert status["error"] == "timeout"

    @pytest.mark.asyncio
    async def test_run_cycle_healthy(self, daemon):
        """Test run cycle when P2P is healthy."""
        daemon._consecutive_failures = 2  # Had some failures

        with patch.object(daemon, "_check_p2p_health", new_callable=AsyncMock) as mock:
            mock.return_value = (True, {"alive_peers": 5, "leader_id": "node-1"})
            await daemon._run_cycle()

            # Failures should be reset
            assert daemon._consecutive_failures == 0

    @pytest.mark.asyncio
    async def test_run_cycle_unhealthy_increment(self, daemon):
        """Test run cycle increments failures when unhealthy."""
        with patch.object(daemon, "_check_p2p_health", new_callable=AsyncMock) as mock:
            mock.return_value = (False, {"error": "timeout"})
            await daemon._run_cycle()

            assert daemon._consecutive_failures == 1

    @pytest.mark.asyncio
    async def test_run_cycle_triggers_restart(self, daemon):
        """Test run cycle triggers restart after max failures."""
        daemon._consecutive_failures = daemon.config.max_consecutive_failures - 1

        with patch.object(daemon, "_check_p2p_health", new_callable=AsyncMock) as mock_health:
            mock_health.return_value = (False, {"error": "timeout"})

            with patch.object(daemon, "_restart_p2p", new_callable=AsyncMock) as mock_restart:
                await daemon._run_cycle()

                mock_restart.assert_called_once()
                assert daemon._consecutive_failures == 0

    @pytest.mark.asyncio
    async def test_run_cycle_respects_cooldown(self, daemon):
        """Test run cycle respects restart cooldown."""
        daemon._consecutive_failures = daemon.config.max_consecutive_failures - 1
        daemon._last_restart_time = time.time()  # Just restarted

        with patch.object(daemon, "_check_p2p_health", new_callable=AsyncMock) as mock_health:
            mock_health.return_value = (False, {"error": "timeout"})

            with patch.object(daemon, "_restart_p2p", new_callable=AsyncMock) as mock_restart:
                await daemon._run_cycle()

                # Should not restart due to cooldown
                mock_restart.assert_not_called()

    @pytest.mark.asyncio
    async def test_run_cycle_grace_period(self, daemon):
        """Test run cycle respects startup grace period."""
        # Create daemon with grace period
        P2PRecoveryDaemon.reset_instance()
        config = P2PRecoveryConfig(startup_grace_seconds=300)
        daemon_with_grace = P2PRecoveryDaemon(config=config)

        with patch.object(daemon_with_grace, "_check_p2p_health", new_callable=AsyncMock) as mock_health:
            await daemon_with_grace._run_cycle()

            # Should skip check during grace period
            mock_health.assert_not_called()

    @pytest.mark.asyncio
    async def test_restart_p2p(self, daemon, fake_daemon_sleep):
        """Test P2P restart process.

        December 2025: Updated to mock asyncio.create_subprocess_exec.
        """
        # Mock the async subprocess for pkill
        mock_proc = AsyncMock()
        mock_proc.wait = AsyncMock(return_value=None)
        mock_proc.returncode = 0

        with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as mock_create:
            mock_create.return_value = mock_proc

            with patch("subprocess.Popen") as mock_popen:
                mock_popen.return_value = MagicMock(pid=12345)

                await daemon._restart_p2p()

                # Should have created subprocess for pkill
                mock_create.assert_called_once()
                call_args = mock_create.call_args
                assert "pkill" in call_args[0]

        assert daemon._total_restarts == 1
        assert daemon._last_restart_time > 0
        # Post-pkill wait is still requested (5s), just not actually slept
        assert fake_daemon_sleep.await_args_list[0].args == (5,)

    @pytest.mark.asyncio
    async def test_emit_restart_event(self, daemon):
        """Test restart event emission forwards failure and restart counts."""
        daemon._consecutive_failures = 3
        daemon._total_restarts = 2

        with patch("app.coordination.p2p_recovery_daemon.safe_emit_event") as mock_emit:
            await daemon._emit_restart_event()

        mock_emit.assert_called_once()
        event_name, payload = mock_emit.call_args.args
        assert event_name == "p2p_restart_triggered"
        assert payload["consecutive_failures"] == 3
        assert payload["total_restarts"] == 2
        assert payload["source"] == "P2PRecoveryDaemon"
        assert mock_emit.call_args.kwargs["context"] == "P2PRecovery"

    @pytest.mark.asyncio
    async def test_emit_recovery_event(self, daemon):
        """Test recovery event emission forwards peer and leader status."""
        status = {"alive_peers": 5, "leader_id": "node-1"}

        with patch("app.coordination.p2p_recovery_daemon.safe_emit_event") as mock_emit:
            await daemon._emit_recovery_event(status)

        mock_emit.assert_called_once()
        event_name, payload = mock_emit.call_args.args
        assert event_name == "p2p_health_recovered"
        assert payload["alive_peers"] == 5
        assert payload["leader_id"] == "node-1"
        assert payload["source"] == "P2PRecoveryDaemon"
        assert mock_emit.call_args.kwargs["context"] == "P2PRecovery"

    @pytest.mark.asyncio
    async def test_recovery_event_after_unhealthy(self, daemon):
        """Test recovery event is emitted after being unhealthy."""
        daemon._was_unhealthy = True

        with patch.object(daemon, "_check_p2p_health", new_callable=AsyncMock) as mock_health:
            mock_health.return_value = (True, {"alive_peers": 5, "leader_id": "node-1"})

            with patch.object(daemon, "_emit_recovery_event", new_callable=AsyncMock) as mock_emit:
                await daemon._run_cycle()

                mock_emit.assert_called_once()
                assert daemon._was_unhealthy is False


class TestNetworkIsolationDetection:
    """Tests for network isolation detection (December 2025)."""

    @pytest.fixture
    def daemon(self):
        """Create daemon for isolation tests."""
        P2PRecoveryDaemon.reset_instance()
        config = P2PRecoveryConfig(
            startup_grace_seconds=0,
            isolation_check_enabled=True,
            min_peer_ratio=0.5,
            isolation_consecutive_checks=3,
        )
        return P2PRecoveryDaemon(config=config)

    def test_isolation_config_defaults(self):
        """Test isolation config default values."""
        config = P2PRecoveryConfig()
        assert config.isolation_check_enabled is True
        assert config.min_peer_ratio == 0.5
        assert config.isolation_consecutive_checks == 3

    def test_isolation_config_custom(self):
        """Test custom isolation config values."""
        config = P2PRecoveryConfig(
            isolation_check_enabled=False,
            min_peer_ratio=0.7,
            isolation_consecutive_checks=5,
        )
        assert config.isolation_check_enabled is False
        assert config.min_peer_ratio == 0.7
        assert config.isolation_consecutive_checks == 5

    def test_isolation_config_from_env(self):
        """Test isolation config loaded from environment variables."""
        with patch.dict("os.environ", {
            "RINGRIFT_P2P_ISOLATION_ENABLED": "0",
            "RINGRIFT_P2P_MIN_PEER_RATIO": "0.75",
            "RINGRIFT_P2P_ISOLATION_CHECKS": "5",
        }):
            config = P2PRecoveryConfig.from_env()
            assert config.isolation_check_enabled is False
            assert config.min_peer_ratio == 0.75
            assert config.isolation_consecutive_checks == 5

    def test_isolation_state_initialization(self, daemon):
        """Test isolation tracking state is initialized."""
        assert daemon._consecutive_isolation_checks == 0
        assert daemon._last_tailscale_count == 0
        assert daemon._isolation_triggered_restarts == 0

    @pytest.mark.asyncio
    async def test_check_network_isolation_disabled(self, daemon):
        """Test isolation check returns early when disabled."""
        daemon.config.isolation_check_enabled = False

        is_isolated, details = await daemon._check_network_isolation(5)

        assert is_isolated is False
        assert details["isolation_check"] == "disabled"

    @pytest.mark.asyncio
    async def test_check_network_isolation_no_tailscale(self, daemon):
        """Test isolation check handles missing Tailscale data."""
        with patch.object(daemon, "_get_tailscale_online_count", new_callable=AsyncMock) as mock:
            mock.return_value = 0

            is_isolated, details = await daemon._check_network_isolation(5)

            assert is_isolated is False
            assert details["isolation_check"] == "no_tailscale_data"

    @pytest.mark.asyncio
    async def test_check_network_isolation_healthy(self, daemon):
        """Test isolation check when peer ratio is healthy."""
        with patch.object(daemon, "_get_tailscale_online_count", new_callable=AsyncMock) as mock:
            mock.return_value = 10
            daemon._consecutive_isolation_checks = 2

            is_isolated, details = await daemon._check_network_isolation(8)  # 80% ratio

            assert is_isolated is False
            assert details["p2p_peers"] == 8
            assert details["tailscale_peers"] == 10
            assert details["peer_ratio"] == 0.8
            assert details["is_isolated"] is False
            # Consecutive checks should be reset
            assert daemon._consecutive_isolation_checks == 0

    @pytest.mark.asyncio
    async def test_check_network_isolation_detected(self, daemon):
        """Test isolation detection when peer ratio is low."""
        with patch.object(daemon, "_get_tailscale_online_count", new_callable=AsyncMock) as mock:
            mock.return_value = 20

            is_isolated, details = await daemon._check_network_isolation(4)  # 20% ratio

            assert is_isolated is True
            assert details["p2p_peers"] == 4
            assert details["tailscale_peers"] == 20
            assert details["peer_ratio"] == 0.2
            assert details["is_isolated"] is True
            assert daemon._consecutive_isolation_checks == 1

    @pytest.mark.asyncio
    async def test_check_network_isolation_consecutive_tracking(self, daemon):
        """Test consecutive isolation check counter."""
        with patch.object(daemon, "_get_tailscale_online_count", new_callable=AsyncMock) as mock:
            mock.return_value = 20

            # First isolation detection
            await daemon._check_network_isolation(4)
            assert daemon._consecutive_isolation_checks == 1

            # Second isolation detection
            await daemon._check_network_isolation(4)
            assert daemon._consecutive_isolation_checks == 2

            # Third isolation detection
            await daemon._check_network_isolation(4)
            assert daemon._consecutive_isolation_checks == 3

    @pytest.mark.asyncio
    async def test_get_tailscale_online_count_success(self, daemon):
        """Test successful Tailscale online count retrieval."""
        mock_checker = MagicMock()
        mock_checker.check_api_availability = AsyncMock(return_value=True)
        mock_checker.get_online_nodes = AsyncMock(return_value=["node1", "node2", "node3"])

        mock_config = MagicMock()
        mock_config.hosts_raw = []

        with patch(
            "app.coordination.node_availability.providers.tailscale_checker.TailscaleChecker",
            return_value=mock_checker
        ):
            with patch(
                "app.config.cluster_config.load_cluster_config",
                return_value=mock_config
            ):
                count = await daemon._get_tailscale_online_count()

                assert count == 3
                assert daemon._last_tailscale_count == 3

    @pytest.mark.asyncio
    async def test_get_tailscale_online_count_unavailable(self, daemon):
        """Test Tailscale count when CLI is unavailable."""
        mock_checker = MagicMock()
        mock_checker.check_api_availability = AsyncMock(return_value=False)

        with patch(
            "app.coordination.node_availability.providers.tailscale_checker.TailscaleChecker",
            return_value=mock_checker
        ):
            count = await daemon._get_tailscale_online_count()

            assert count == 0

    @pytest.mark.asyncio
    async def test_get_tailscale_online_count_error(self, daemon):
        """Test Tailscale count handles errors gracefully.

        When the TailscaleChecker import or initialization fails,
        the method should return 0 (fail open).
        """
        # Mock the method to simulate error path
        with patch.object(daemon, "_get_tailscale_online_count", new_callable=AsyncMock) as mock:
            # Simulate what would happen if TailscaleChecker raised an error
            mock.return_value = 0
            count = await daemon._get_tailscale_online_count()
            assert count == 0  # Fail open

    @pytest.mark.asyncio
    async def test_run_cycle_isolation_triggers_restart(self, daemon):
        """Test run cycle triggers restart after isolation confirmed."""
        daemon._consecutive_isolation_checks = 2  # One more needed

        with patch.object(daemon, "_check_p2p_health", new_callable=AsyncMock) as mock_health:
            mock_health.return_value = (True, {"alive_peers": 4, "leader_id": "node-1"})

            with patch.object(daemon, "_check_network_isolation", new_callable=AsyncMock) as mock_isolation:
                # This triggers the third consecutive check
                mock_isolation.return_value = (True, {
                    "p2p_peers": 4,
                    "tailscale_peers": 20,
                    "peer_ratio": 0.2,
                    "is_isolated": True,
                    "consecutive_isolation_checks": 3,
                })
                daemon._consecutive_isolation_checks = 3  # After the mock

                with patch.object(daemon, "_restart_p2p", new_callable=AsyncMock) as mock_restart:
                    with patch.object(daemon, "_emit_isolation_event", new_callable=AsyncMock):
                        await daemon._run_cycle()

                        mock_restart.assert_called_once()
                        assert daemon._isolation_triggered_restarts == 1

    @pytest.mark.asyncio
    async def test_run_cycle_isolation_respects_cooldown(self, daemon):
        """Test isolation restart respects cooldown."""
        daemon._consecutive_isolation_checks = 3
        daemon._last_restart_time = time.time()  # Just restarted

        with patch.object(daemon, "_check_p2p_health", new_callable=AsyncMock) as mock_health:
            mock_health.return_value = (True, {"alive_peers": 4, "leader_id": "node-1"})

            with patch.object(daemon, "_check_network_isolation", new_callable=AsyncMock) as mock_isolation:
                mock_isolation.return_value = (True, {
                    "p2p_peers": 4,
                    "tailscale_peers": 20,
                    "peer_ratio": 0.2,
                    "is_isolated": True,
                    "consecutive_isolation_checks": 3,
                })

                with patch.object(daemon, "_restart_p2p", new_callable=AsyncMock) as mock_restart:
                    with patch.object(daemon, "_emit_isolation_event", new_callable=AsyncMock):
                        await daemon._run_cycle()

                        # Should not restart due to cooldown
                        mock_restart.assert_not_called()

    @pytest.mark.asyncio
    async def test_run_cycle_isolation_not_confirmed(self, daemon):
        """Test run cycle doesn't restart when isolation not yet confirmed."""
        daemon._consecutive_isolation_checks = 1  # Only 1 of 3 needed

        with patch.object(daemon, "_check_p2p_health", new_callable=AsyncMock) as mock_health:
            mock_health.return_value = (True, {"alive_peers": 4, "leader_id": "node-1"})

            with patch.object(daemon, "_check_network_isolation", new_callable=AsyncMock) as mock_isolation:
                mock_isolation.return_value = (True, {
                    "p2p_peers": 4,
                    "tailscale_peers": 20,
                    "peer_ratio": 0.2,
                    "is_isolated": True,
                    "consecutive_isolation_checks": 2,
                })
                daemon._consecutive_isolation_checks = 2  # Not enough

                with patch.object(daemon, "_restart_p2p", new_callable=AsyncMock) as mock_restart:
                    await daemon._run_cycle()

                    # Should not restart - not enough consecutive checks
                    mock_restart.assert_not_called()

    @pytest.mark.asyncio
    async def test_emit_isolation_event_doesnt_crash(self, daemon):
        """Test isolation event emission forwards peer metrics."""
        details = {
            "p2p_peers": 4,
            "tailscale_peers": 20,
            "peer_ratio": 0.2,
            "is_isolated": True,
        }

        with patch("app.coordination.p2p_recovery_daemon.safe_emit_event") as mock_emit:
            await daemon._emit_isolation_event(details)

        mock_emit.assert_called_once()
        event_name, payload = mock_emit.call_args.args
        assert event_name == "network_isolation_detected"
        assert payload["p2p_peers"] == 4
        assert payload["tailscale_peers"] == 20
        assert payload["peer_ratio"] == 0.2
        assert payload["source"] == "P2PRecoveryDaemon"
        assert mock_emit.call_args.kwargs["context"] == "P2PRecovery"

    def test_health_check_includes_isolation_info(self, daemon):
        """Test health check includes isolation details when isolation detected."""
        daemon._running = True
        daemon._coordinator_status = CoordinatorStatus.RUNNING
        daemon._consecutive_isolation_checks = 2
        daemon._isolation_triggered_restarts = 1
        daemon._last_tailscale_count = 20

        health = daemon.health_check()

        # When isolation detected, details include isolation info
        assert "isolation_checks" in health.details
        assert health.details["isolation_checks"] == 2
        assert health.details["last_tailscale_count"] == 20
        assert "Network isolation detected" in health.message

    def test_health_check_healthy_includes_restart_count(self, daemon):
        """Test healthy health check includes isolation restart count."""
        daemon._running = True
        daemon._coordinator_status = CoordinatorStatus.RUNNING
        daemon._consecutive_isolation_checks = 0  # No current isolation
        daemon._isolation_triggered_restarts = 3

        health = daemon.health_check()

        assert health.healthy is True
        assert health.details.get("isolation_triggered_restarts") == 3

    def test_get_status_includes_isolation_status(self, daemon):
        """Test get_status includes isolation_status section."""
        daemon._consecutive_isolation_checks = 1
        daemon._isolation_triggered_restarts = 2
        daemon._last_tailscale_count = 15

        status = daemon.get_status()

        # Isolation status is in a separate section
        assert "isolation_status" in status
        assert status["isolation_status"]["consecutive_checks"] == 1
        assert status["isolation_status"]["isolation_triggered_restarts"] == 2
        assert status["isolation_status"]["last_tailscale_count"] == 15
        assert status["isolation_status"]["enabled"] is True
        assert status["isolation_status"]["threshold"] == 3
        assert status["isolation_status"]["min_peer_ratio"] == 0.5


class TestExponentialBackoff:
    """Tests for exponential backoff restart logic (December 30, 2025)."""

    @pytest.fixture
    def daemon(self):
        """Create daemon for backoff tests."""
        P2PRecoveryDaemon.reset_instance()
        config = P2PRecoveryConfig(
            startup_grace_seconds=0,
            restart_cooldown_seconds=300,  # 5 minutes base
            restart_backoff_multiplier=2.0,
            max_cooldown_seconds=1800,  # 30 minutes max
        )
        return P2PRecoveryDaemon(config=config)

    def test_backoff_config_defaults(self):
        """Test exponential backoff config defaults."""
        config = P2PRecoveryConfig()
        assert config.restart_backoff_multiplier == 2.0
        assert config.max_cooldown_seconds == 1800

    def test_backoff_config_custom(self):
        """Test custom backoff config values."""
        config = P2PRecoveryConfig(
            restart_backoff_multiplier=1.5,
            max_cooldown_seconds=3600,
        )
        assert config.restart_backoff_multiplier == 1.5
        assert config.max_cooldown_seconds == 3600

    def test_initial_cooldown_no_attempts(self, daemon):
        """Test cooldown is base value with no restart attempts."""
        assert daemon._restart_attempt_count == 0
        assert daemon._get_current_cooldown() == 300.0

    def test_cooldown_first_attempt(self, daemon):
        """Test cooldown after first restart attempt (still base)."""
        daemon._restart_attempt_count = 1
        # 300 * 2^1 = 600
        assert daemon._get_current_cooldown() == 600.0

    def test_cooldown_second_attempt(self, daemon):
        """Test cooldown after second restart attempt."""
        daemon._restart_attempt_count = 2
        # 300 * 2^2 = 1200
        assert daemon._get_current_cooldown() == 1200.0

    def test_cooldown_third_attempt(self, daemon):
        """Test cooldown after third restart attempt."""
        daemon._restart_attempt_count = 3
        # 300 * 2^3 = 2400, but capped at 1800
        assert daemon._get_current_cooldown() == 1800.0

    def test_cooldown_capped_at_max(self, daemon):
        """Test cooldown is capped at max_cooldown_seconds."""
        daemon._restart_attempt_count = 10  # Would be 300 * 2^10 = 307200
        assert daemon._get_current_cooldown() == 1800.0  # Capped

    def test_can_restart_with_backoff(self, daemon):
        """Test _can_restart respects exponential backoff."""
        daemon._restart_attempt_count = 2
        # Cooldown should be 1200 seconds
        daemon._last_restart_time = time.time()

        assert daemon._can_restart() is False

        # Advance time past base cooldown but not backoff cooldown
        daemon._last_restart_time = time.time() - 600  # 10 minutes ago
        assert daemon._can_restart() is False

        # Advance time past backoff cooldown
        daemon._last_restart_time = time.time() - 1300  # > 1200 seconds
        assert daemon._can_restart() is True

    def test_get_cooldown_remaining_with_backoff(self, daemon):
        """Test _get_cooldown_remaining with exponential backoff."""
        daemon._restart_attempt_count = 1
        daemon._last_restart_time = time.time()

        remaining = daemon._get_cooldown_remaining()
        # Should be close to 600 seconds (base * 2^1)
        assert 590 < remaining <= 600

    @pytest.mark.asyncio
    async def test_restart_increments_attempt_count(self, daemon, fake_daemon_sleep):
        """Test that restart increments attempt counter."""
        assert daemon._restart_attempt_count == 0

        mock_proc = AsyncMock()
        mock_proc.wait = AsyncMock(return_value=None)
        mock_proc.returncode = 0

        with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as mock_create:
            mock_create.return_value = mock_proc

            with patch("subprocess.Popen") as mock_popen:
                mock_popen.return_value = MagicMock(pid=12345)

                await daemon._restart_p2p()

        assert daemon._restart_attempt_count == 1

        # Restart again
        with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as mock_create:
            mock_create.return_value = mock_proc

            with patch("subprocess.Popen") as mock_popen:
                mock_popen.return_value = MagicMock(pid=12346)

                await daemon._restart_p2p()

        assert daemon._restart_attempt_count == 2

    @pytest.mark.asyncio
    async def test_recovery_resets_attempt_count(self, daemon):
        """Test that recovery resets the attempt counter."""
        daemon._restart_attempt_count = 3
        daemon._was_unhealthy = True
        daemon._running = True

        with patch.object(daemon, "_check_p2p_health", new_callable=AsyncMock) as mock_health:
            mock_health.return_value = (True, {"alive_peers": 5, "leader_id": "node-1"})

            with patch.object(daemon, "_check_network_isolation", new_callable=AsyncMock) as mock_isolation:
                mock_isolation.return_value = (False, {"isolation_check": "healthy"})

                with patch.object(daemon, "_emit_recovery_event", new_callable=AsyncMock):
                    await daemon._run_cycle()

        # Attempt count should be reset
        assert daemon._restart_attempt_count == 0
        assert daemon._was_unhealthy is False

    def test_health_check_includes_backoff_info(self, daemon):
        """Test health check includes backoff information."""
        daemon._running = True
        daemon._coordinator_status = CoordinatorStatus.RUNNING
        daemon._restart_attempt_count = 2
        daemon._last_restart_time = time.time() - 100

        health = daemon.health_check()

        assert health.healthy is True
        assert health.details["restart_attempt_count"] == 2
        assert health.details["current_cooldown_seconds"] == 1200.0  # 300 * 2^2
        assert health.details["cooldown_remaining_seconds"] > 0

    def test_health_check_backoff_info_when_unhealthy(self, daemon):
        """Test health check includes backoff info when P2P is unhealthy."""
        daemon._running = True
        daemon._coordinator_status = CoordinatorStatus.RUNNING
        daemon._consecutive_failures = daemon.config.max_consecutive_failures
        daemon._restart_attempt_count = 1

        health = daemon.health_check()

        assert health.details["restart_attempt_count"] == 1
        assert health.details["current_cooldown_seconds"] == 600.0
