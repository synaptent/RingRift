#!/usr/bin/env python3
"""Transport Base Class for Unified Transport Operations.

Provides a unified base class for all cluster transport operations,
consolidating common patterns:
- Circuit breaker management (can_attempt, record_success, record_failure)
- Timeout handling (execute_with_timeout)
- State persistence (_load_state, _save_state)
- Health check interface

Usage:
    from app.coordination.transport_base import TransportBase, TransportResult

    class MyTransport(TransportBase):
        async def transfer(self, source, destination, target):
            if not self.can_attempt(target):
                return TransportResult(success=False, error="Circuit open")

            try:
                result = await self.execute_with_timeout(
                    self._do_transfer(source, destination),
                    timeout=self.operation_timeout,
                )
                self.record_success(target)
                return result
            except Exception as e:
                self.record_failure(target, e)
                return TransportResult(success=False, error=str(e))

December 2025: Consolidates patterns from:
- cluster_transport.py (794 LOC)
- sync_base.py (438 LOC)
- handler_resilience.py (448 LOC)
- database_sync_manager.py (669 LOC)
"""

from __future__ import annotations

import asyncio
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, TypeVar

# Import HealthCheckResult for runtime use (not just type hints)
from app.coordination.contracts import HealthCheckResult
from app.config.coordination_defaults import CircuitBreakerDefaults
from app.utils.retry import RetryConfig

logger = logging.getLogger(__name__)

# Type variable for generic transfer result
T = TypeVar("T")


# =============================================================================
# SSH Error Classifier (Dec 30, 2025)
# =============================================================================


class SSHErrorType:
    """Classification of SSH error types for retry decisions."""

    AUTH = "auth"  # Authentication failures - don't retry
    NETWORK = "network"  # Network failures - safe to retry
    UNKNOWN = "unknown"  # Unknown errors - default to retry


class SSHErrorClassifier:
    """Classifier for SSH/SCP/rsync errors to enable smart retry decisions.

    Auth failures (Permission denied, Host key verification) should NOT be retried
    as they will fail indefinitely. Network failures (Connection reset, timed out)
    are transient and SHOULD be retried.

    December 30, 2025: Added for 48-hour autonomous operation reliability.
    Prevents wasted time retrying auth failures, enables faster recovery from
    network issues.

    Usage:
        stderr = "Permission denied (publickey)"
        if SSHErrorClassifier.should_retry(stderr):
            await retry_transfer()
        else:
            logger.error(f"Auth failure, not retrying: {stderr}")
    """

    # Auth failure patterns - these won't succeed on retry
    AUTH_PATTERNS: set[str] = {
        "Permission denied",
        "publickey",
        "Host key verification failed",
        "Host key verification",
        "Too many authentication failures",
        "Authentication failed",
        "no mutual signature algorithm",
        "Unable to negotiate",
        "no matching key exchange method",
        "no matching host key type",
        "REMOTE HOST IDENTIFICATION HAS CHANGED",
    }

    # Network failure patterns - transient, safe to retry
    NETWORK_PATTERNS: set[str] = {
        "Connection reset",
        "Connection refused",
        "Connection timed out",
        "timed out",
        "Network is unreachable",
        "unreachable",
        "No route to host",
        "Temporary failure in name resolution",
        "Could not resolve hostname",
        "Connection closed",
        "unexpectedly closed",  # rsync-specific
        "Broken pipe",
        "Operation timed out",
        "ssh_exchange_identification",
        "kex_exchange_identification",
        "read: Connection reset by peer",
        "Write failed: Broken pipe",
        "packet_write_wait",
        "client_loop: send disconnect",
    }

    @classmethod
    def classify(cls, stderr: str) -> str:
        """Classify SSH error as auth, network, or unknown.

        Args:
            stderr: The stderr output from SSH/SCP/rsync command

        Returns:
            'auth' for authentication failures (don't retry)
            'network' for network failures (safe to retry)
            'unknown' for unclassified errors (default to retry)
        """
        if not stderr:
            return SSHErrorType.UNKNOWN

        stderr_lower = stderr.lower()
        stderr_normalized = stderr  # Keep original for case-sensitive patterns

        # Check auth patterns first (more specific)
        for pattern in cls.AUTH_PATTERNS:
            if pattern.lower() in stderr_lower:
                return SSHErrorType.AUTH

        # Check network patterns
        for pattern in cls.NETWORK_PATTERNS:
            if pattern.lower() in stderr_lower:
                return SSHErrorType.NETWORK

        # Unknown - log for future pattern collection
        logger.debug(f"Unclassified SSH error: {stderr[:200]}")
        return SSHErrorType.UNKNOWN

    @classmethod
    def should_retry(cls, stderr: str) -> bool:
        """Determine if an SSH operation should be retried based on error.

        Args:
            stderr: The stderr output from SSH/SCP/rsync command

        Returns:
            True if the error is retryable (network/unknown)
            False if the error is permanent (auth)
        """
        error_type = cls.classify(stderr)
        return error_type != SSHErrorType.AUTH

    @classmethod
    def is_auth_failure(cls, stderr: str) -> bool:
        """Check if error is specifically an authentication failure.

        Args:
            stderr: The stderr output from SSH/SCP/rsync command

        Returns:
            True if this is an auth failure
        """
        return cls.classify(stderr) == SSHErrorType.AUTH

    @classmethod
    def is_network_failure(cls, stderr: str) -> bool:
        """Check if error is specifically a network failure.

        Args:
            stderr: The stderr output from SSH/SCP/rsync command

        Returns:
            True if this is a network failure
        """
        return cls.classify(stderr) == SSHErrorType.NETWORK

    @classmethod
    def get_retry_recommendation(cls, stderr: str) -> tuple[bool, str]:
        """Get retry recommendation with human-readable reason.

        Args:
            stderr: The stderr output from SSH/SCP/rsync command

        Returns:
            Tuple of (should_retry, reason_message)
        """
        error_type = cls.classify(stderr)

        if error_type == SSHErrorType.AUTH:
            return False, "Authentication failure - check SSH keys/permissions"
        elif error_type == SSHErrorType.NETWORK:
            return True, "Network failure - transient, will retry"
        else:
            return True, "Unknown error - will retry (may be transient)"


# =============================================================================
# Data Classes
# =============================================================================


class TransportState(Enum):
    """State of a transport target's circuit breaker."""

    CLOSED = "closed"  # Operating normally
    OPEN = "open"  # Blocked due to failures
    HALF_OPEN = "half_open"  # Testing recovery


@dataclass
class TransportResult:
    """Result of a transport operation.

    Unified result type for all transport operations to provide
    consistent return values and error handling.

    December 28, 2025: Consolidated from transport_base.py and cluster_transport.py.
    Added `data` field and `to_dict()` method from cluster_transport.py.
    """

    success: bool
    transport_used: str = ""
    error: str | None = None
    latency_ms: float = 0.0
    bytes_transferred: int = 0
    data: Any | None = None  # Result data from operation (e.g., API response)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Ensure success=False has an error message."""
        if not self.success and not self.error:
            self.error = "Unknown error"

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "success": self.success,
            "transport_used": self.transport_used,
            "error": self.error,
            "latency_ms": self.latency_ms,
            "bytes_transferred": self.bytes_transferred,
            "data": self.data,
            "metadata": self.metadata,
        }


@dataclass
class TransportError(Exception):
    """Exception raised by transport operations.

    December 28, 2025: Canonical location for transport errors.
    Subclasses RetryableTransportError and PermanentTransportError
    added from cluster_transport.py for retry classification.
    """

    message: str
    transport: str = ""
    target: str = ""
    cause: Exception | None = None

    def __str__(self) -> str:
        parts = [self.message]
        if self.transport:
            parts.append(f"transport={self.transport}")
        if self.target:
            parts.append(f"target={self.target}")
        return " | ".join(parts)


class RetryableTransportError(TransportError):
    """Temporary transport error - safe to retry.

    Used for transient failures like network timeouts, connection refused,
    or temporary node unavailability.

    December 28, 2025: Moved from cluster_transport.py during consolidation.
    """

    pass


class PermanentTransportError(TransportError):
    """Permanent transport error - don't retry.

    Used for configuration errors, authentication failures, or
    when the target is definitively unreachable.

    December 28, 2025: Moved from cluster_transport.py during consolidation.
    """

    pass


@dataclass
class CircuitBreakerConfig:
    """Configuration for circuit breaker behavior.

    Dec 2025: Updated defaults for P2P cluster stability:
    - Increased failure_threshold from 3 to 5 to tolerate network blips
    - Reduced recovery_timeout from 300s to 60s for faster recovery
    - Added backoff parameters for exponential backoff with jitter

    Jan 2, 2026: Consolidated to use CircuitBreakerDefaults from coordination_defaults.py
    for consistent configuration across all circuit breaker implementations.
    """

    # Use centralized defaults from coordination_defaults.py
    failure_threshold: int = CircuitBreakerDefaults.FAILURE_THRESHOLD
    recovery_timeout: float = CircuitBreakerDefaults.RECOVERY_TIMEOUT
    half_open_max_calls: int = CircuitBreakerDefaults.HALF_OPEN_MAX_CALLS
    backoff_multiplier: float = 2.0  # Exponential backoff multiplier
    max_backoff: float = CircuitBreakerDefaults.MAX_BACKOFF
    jitter_factor: float = 0.1  # Randomization factor (±10%)

    @classmethod
    def aggressive(cls) -> CircuitBreakerConfig:
        """Quick-failing configuration for unreliable targets."""
        return cls(failure_threshold=2, recovery_timeout=30.0)

    @classmethod
    def patient(cls) -> CircuitBreakerConfig:
        """Tolerant configuration for occasionally-failing targets."""
        return cls(failure_threshold=10, recovery_timeout=120.0)

    @classmethod
    def for_transport(cls, transport_type: str) -> CircuitBreakerConfig:
        """Get config tuned for a specific transport type.

        Args:
            transport_type: One of 'ssh', 'http', 'p2p', 'aria2', 'rsync'

        Returns:
            CircuitBreakerConfig with transport-specific thresholds
        """
        from app.config.coordination_defaults import get_circuit_breaker_configs

        configs = get_circuit_breaker_configs()
        if transport_type in configs:
            cfg = configs[transport_type]
            return cls(
                failure_threshold=cfg["failure_threshold"],
                recovery_timeout=cfg["recovery_timeout"],
            )
        return cls()  # Default config

    @classmethod
    def for_provider(cls, provider: str) -> CircuitBreakerConfig:
        """Get config tuned for a specific cloud provider.

        Args:
            provider: One of 'vast', 'runpod', 'lambda', 'nebius', 'vultr', 'hetzner'

        Returns:
            CircuitBreakerConfig with provider-specific thresholds
        """
        from app.config.coordination_defaults import get_circuit_breaker_for_provider

        cfg = get_circuit_breaker_for_provider(provider)
        return cls(
            failure_threshold=cfg["failure_threshold"],
            recovery_timeout=cfg["recovery_timeout"],
        )


@dataclass
class TimeoutConfig:
    """Configuration for transport timeouts."""

    connect_timeout: int = 30  # Seconds to establish connection
    operation_timeout: int = 180  # Seconds for operation to complete
    http_timeout: int = 30  # Seconds for HTTP requests

    @classmethod
    def fast(cls) -> TimeoutConfig:
        """Quick timeout for responsive targets."""
        return cls(connect_timeout=10, operation_timeout=60, http_timeout=15)

    @classmethod
    def slow(cls) -> TimeoutConfig:
        """Extended timeout for slow networks/large transfers."""
        return cls(connect_timeout=60, operation_timeout=600, http_timeout=120)


@dataclass
class TargetStatus:
    """Status of a transport target."""

    state: TransportState = TransportState.CLOSED
    failure_count: int = 0
    success_count: int = 0
    last_failure_time: float = 0.0
    last_success_time: float = 0.0
    last_error: str | None = None


# =============================================================================
# Transport Base Class
# =============================================================================


class TransportBase(ABC):
    """Base class for all cluster transport operations.

    Provides unified circuit breaker, timeout, state persistence,
    and health check patterns for transport implementations.

    Attributes:
        name: Human-readable transport name
        connect_timeout: Seconds to establish connection
        operation_timeout: Seconds for operations to complete
        circuit_breaker_config: Circuit breaker settings
    """

    # Default configurations (subclasses can override)
    # Jan 2, 2026: Use centralized CircuitBreakerDefaults for consistency
    DEFAULT_CONNECT_TIMEOUT: int = 30
    DEFAULT_OPERATION_TIMEOUT: int = 180
    DEFAULT_FAILURE_THRESHOLD: int = CircuitBreakerDefaults.FAILURE_THRESHOLD
    DEFAULT_RECOVERY_TIMEOUT: float = CircuitBreakerDefaults.RECOVERY_TIMEOUT

    def __init__(
        self,
        name: str | None = None,
        timeout_config: TimeoutConfig | None = None,
        circuit_breaker_config: CircuitBreakerConfig | None = None,
        state_path: Path | None = None,
    ):
        """Initialize the transport base.

        Args:
            name: Transport name (defaults to class name)
            timeout_config: Timeout configuration
            circuit_breaker_config: Circuit breaker configuration
            state_path: Path for state persistence (optional)
        """
        self._name = name or self.__class__.__name__

        # Timeout configuration
        timeout_cfg = timeout_config or TimeoutConfig()
        self.connect_timeout = timeout_cfg.connect_timeout
        self.operation_timeout = timeout_cfg.operation_timeout
        self.http_timeout = timeout_cfg.http_timeout

        # Circuit breaker configuration
        cb_cfg = circuit_breaker_config or CircuitBreakerConfig()
        self._failure_threshold = cb_cfg.failure_threshold
        self._recovery_timeout = cb_cfg.recovery_timeout
        self._half_open_max_calls = cb_cfg.half_open_max_calls

        # Per-target circuit breaker state
        self._target_status: dict[str, TargetStatus] = {}

        # State persistence
        self._state_path = state_path

        # Metrics
        self._total_operations = 0
        self._total_successes = 0
        self._total_failures = 0

    @property
    def name(self) -> str:
        """Transport name for logging and metrics."""
        return self._name

    # =========================================================================
    # Circuit Breaker Methods
    # =========================================================================

    def can_attempt(self, target: str) -> bool:
        """Check if operation can be attempted for target.

        Args:
            target: Target identifier (hostname, URL, etc.)

        Returns:
            True if circuit allows operation, False if blocked
        """
        status = self._get_or_create_status(target)

        if status.state == TransportState.CLOSED:
            return True

        if status.state == TransportState.OPEN:
            # Check if recovery timeout has passed
            import time

            elapsed = time.time() - status.last_failure_time
            if elapsed >= self._recovery_timeout:
                # Transition to half-open
                status.state = TransportState.HALF_OPEN
                logger.debug(f"[{self._name}] Circuit half-open for {target}")
                return True
            return False

        if status.state == TransportState.HALF_OPEN:
            # Allow limited calls in half-open state
            return True

        return False

    def record_success(self, target: str, latency_ms: float = 0.0) -> None:
        """Record successful operation for a target.

        Args:
            target: Target identifier
            latency_ms: Operation latency in milliseconds
        """
        import time

        status = self._get_or_create_status(target)
        status.success_count += 1
        status.last_success_time = time.time()
        status.failure_count = 0  # Reset on success
        status.state = TransportState.CLOSED
        status.last_error = None

        self._total_operations += 1
        self._total_successes += 1

        logger.debug(f"[{self._name}] Success for {target} ({latency_ms:.1f}ms)")

    def record_failure(self, target: str, error: Exception | str | None = None) -> None:
        """Record failed operation for a target.

        Args:
            target: Target identifier
            error: Error that caused the failure
        """
        import time

        status = self._get_or_create_status(target)
        status.failure_count += 1
        status.last_failure_time = time.time()

        if error:
            status.last_error = str(error)

        self._total_operations += 1
        self._total_failures += 1

        # Check if circuit should open
        if status.failure_count >= self._failure_threshold:
            if status.state != TransportState.OPEN:
                status.state = TransportState.OPEN
                logger.warning(
                    f"[{self._name}] Circuit opened for {target} "
                    f"(failures={status.failure_count})"
                )
        elif status.state == TransportState.HALF_OPEN:
            # Failed during half-open, go back to open
            status.state = TransportState.OPEN
            logger.debug(f"[{self._name}] Half-open test failed for {target}")

    def reset_circuit(self, target: str) -> None:
        """Reset circuit breaker for a target."""
        if target in self._target_status:
            self._target_status[target] = TargetStatus()
            logger.debug(f"[{self._name}] Circuit reset for {target}")

    def reset_all_circuits(self) -> None:
        """Reset all circuit breakers."""
        self._target_status.clear()
        logger.debug(f"[{self._name}] All circuits reset")

    def get_circuit_state(self, target: str) -> TransportState:
        """Get current circuit state for a target."""
        status = self._target_status.get(target)
        return status.state if status else TransportState.CLOSED

    def get_all_circuit_states(self) -> dict[str, TargetStatus]:
        """Get status of all known targets."""
        return dict(self._target_status)

    def _get_or_create_status(self, target: str) -> TargetStatus:
        """Get or create status for a target."""
        if target not in self._target_status:
            self._target_status[target] = TargetStatus()
        return self._target_status[target]

    # =========================================================================
    # Timeout Helpers
    # =========================================================================

    async def execute_with_timeout(
        self,
        coro,
        timeout: float | None = None,
        timeout_error_msg: str = "Operation timed out",
    ) -> Any:
        """Execute async operation with timeout handling.

        Args:
            coro: Coroutine to execute
            timeout: Timeout in seconds (defaults to operation_timeout)
            timeout_error_msg: Error message on timeout

        Returns:
            Result of the coroutine

        Raises:
            TransportError: On timeout
        """
        timeout_val = timeout or self.operation_timeout

        try:
            return await asyncio.wait_for(coro, timeout=timeout_val)
        except asyncio.TimeoutError:
            raise TransportError(
                message=timeout_error_msg,
                transport=self._name,
            ) from None

    async def execute_with_retry(
        self,
        operation: Callable[[], Any],
        target: str,
        max_retries: int = 3,
        backoff_base: float = 1.0,
        timeout: float | None = None,
        retry_config: RetryConfig | None = None,
    ) -> Any:
        """Execute operation with retry logic.

        December 30, 2025: Migrated to use centralized RetryConfig for consistency
        with other coordination modules. Accepts optional retry_config parameter
        for custom retry behavior, or falls back to max_retries/backoff_base params.

        Args:
            operation: Async callable to execute
            target: Target identifier for circuit breaker
            max_retries: Maximum retry attempts (deprecated, use retry_config)
            backoff_base: Base delay for exponential backoff (deprecated, use retry_config)
            timeout: Timeout per attempt
            retry_config: Optional RetryConfig for custom retry behavior

        Returns:
            Result of successful operation

        Raises:
            TransportError: If all retries fail
        """
        # Use provided config or create one from legacy parameters
        config = retry_config or RetryConfig(
            max_attempts=max_retries + 1,  # max_retries is retries, config needs total attempts
            base_delay=backoff_base,
            max_delay=300.0,  # Use CircuitBreakerConfig default
            exponential=True,
            jitter=0.1,  # Add 10% jitter for distributed systems
        )

        last_error: Exception | None = None

        for attempt in config.attempts():
            if not self.can_attempt(target):
                raise TransportError(
                    message="Circuit open",
                    transport=self._name,
                    target=target,
                )

            try:
                result = await self.execute_with_timeout(
                    operation(),
                    timeout=timeout,
                )
                self.record_success(target)
                return result

            except Exception as e:
                last_error = e
                self.record_failure(target, e)

                if attempt.should_retry:
                    logger.debug(
                        f"[{self._name}] Retry {attempt.number}/{config.max_attempts} "
                        f"for {target} in {attempt.delay:.1f}s"
                    )
                    await attempt.wait_async()

        raise TransportError(
            message=f"All {config.max_attempts} attempts failed",
            transport=self._name,
            target=target,
            cause=last_error,
        )

    # =========================================================================
    # State Persistence
    # =========================================================================

    def _load_state(self) -> dict[str, Any]:
        """Load persisted state from JSON.

        Returns:
            Loaded state dict, or empty dict on error
        """
        if not self._state_path:
            return {}

        try:
            if self._state_path.exists():
                with open(self._state_path) as f:
                    return json.load(f)
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as e:
            logger.warning(f"[{self._name}] Failed to load state: {e}")

        return {}

    def _save_state(self, data: dict[str, Any]) -> bool:
        """Save state to JSON file.

        Args:
            data: State data to persist

        Returns:
            True if saved successfully
        """
        if not self._state_path:
            return False

        try:
            from app.utils.file_utils import atomic_write

            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            with atomic_write(self._state_path) as f:
                json.dump(data, f, indent=2)
            return True
        except (OSError, TypeError) as e:
            logger.warning(f"[{self._name}] Failed to save state: {e}")
            return False

    # =========================================================================
    # Health Check
    # =========================================================================

    def health_check(self) -> "HealthCheckResult":
        """Check transport health for daemon monitoring.

        Returns:
            HealthCheckResult with transport health status.

        December 2025: Standardized to return HealthCheckResult instead of dict.
        """
        from app.coordination.contracts import HealthCheckResult

        all_states = self._target_status
        total_targets = len(all_states)
        open_circuits = sum(
            1 for s in all_states.values() if s.state == TransportState.OPEN
        )
        half_open = sum(
            1 for s in all_states.values() if s.state == TransportState.HALF_OPEN
        )

        # Calculate success rate
        success_rate = (
            self._total_successes / self._total_operations
            if self._total_operations > 0
            else 1.0
        )

        details = {
            "transport_name": self._name,
            "total_targets": total_targets,
            "open_circuits": open_circuits,
            "half_open_circuits": half_open,
            "closed_circuits": total_targets - open_circuits - half_open,
            "total_operations": self._total_operations,
            "total_successes": self._total_successes,
            "total_failures": self._total_failures,
            "success_rate": round(success_rate, 3),
        }

        # Determine health status
        if total_targets == 0:
            return HealthCheckResult.healthy("No targets tracked yet", **details)
        elif open_circuits == total_targets:
            return HealthCheckResult.unhealthy(f"All {total_targets} circuits open", **details)
        elif open_circuits > 0:
            return HealthCheckResult.degraded(f"{open_circuits}/{total_targets} circuits open", **details)
        else:
            return HealthCheckResult.healthy(f"All {total_targets} targets reachable", **details)

    # =========================================================================
    # Statistics
    # =========================================================================

    def get_statistics(self) -> dict[str, Any]:
        """Get transport statistics.

        Returns:
            Dict with operation counts and rates
        """
        return {
            "name": self._name,
            "total_operations": self._total_operations,
            "total_successes": self._total_successes,
            "total_failures": self._total_failures,
            "success_rate": (
                self._total_successes / self._total_operations
                if self._total_operations > 0
                else 0.0
            ),
            "targets_tracked": len(self._target_status),
            "circuits_open": sum(
                1
                for s in self._target_status.values()
                if s.state == TransportState.OPEN
            ),
        }

    # =========================================================================
    # Abstract Methods
    # =========================================================================

    @abstractmethod
    async def transfer(
        self,
        source: str | Path,
        destination: str | Path,
        target: str,
        **kwargs,
    ) -> TransportResult:
        """Perform transport operation.

        Must be implemented by subclasses.

        Args:
            source: Source path or URL
            destination: Destination path or URL
            target: Target identifier for circuit breaker
            **kwargs: Transport-specific options

        Returns:
            TransportResult with success status and metadata
        """
        pass


# =============================================================================
# Exports
# =============================================================================

__all__ = [
    # Base class
    "TransportBase",
    # Data classes
    "TransportResult",
    "TransportError",
    "TransportState",
    "TargetStatus",
    # Configuration
    "TimeoutConfig",
    "CircuitBreakerConfig",
    # SSH error classification (Dec 30, 2025)
    "SSHErrorClassifier",
    "SSHErrorType",
]
