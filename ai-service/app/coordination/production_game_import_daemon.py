"""Compatibility handler for the retired human-game training importer.

The historical runner is still registered in coordinator deployments. Keep
its lifecycle and health checks working without polling a review endpoint,
opening a staging database or publishing new-training-data events. Old sync
settings cannot confer dataset eligibility. See TRAINING_DATA_REGISTRY.md.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from app.coordination.contracts import CoordinatorStatus, HealthCheckResult
from app.coordination.handler_base import HandlerBase

__all__ = [
    "ProductionGameImportDaemon",
    "ProductionImportConfig",
    "get_production_game_import_daemon",
    "reset_production_game_import_daemon",
]


# ============================================================================
# Configuration
# ============================================================================

PRODUCTION_URL = os.getenv("RINGRIFT_PRODUCTION_URL", "https://ringrift.ai")


@dataclass
class ProductionImportConfig:
    """Configuration for Production Game Import daemon."""

    # Check interval (passed to HandlerBase as cycle_interval)
    check_interval_seconds: int = 900  # 15 minutes

    # Daemon control
    enabled: bool = False

    # Minimum games to trigger NEW_GAMES_AVAILABLE event
    min_games_for_event: int = 10

    # Maximum games to fetch per request
    fetch_limit: int = 500

    # Local staging directory for databases
    staging_dir: Path = field(default_factory=lambda: Path("data/games"))

    # Production connection
    production_url: str = PRODUCTION_URL

    # Request timeout
    request_timeout: int = 120  # 2 minutes for large responses

    @classmethod
    def from_env(cls) -> "ProductionImportConfig":
        """Load configuration from environment."""
        return cls(
            enabled=False,
            check_interval_seconds=int(
                os.getenv("RINGRIFT_PRODUCTION_SYNC_INTERVAL", "900")
            ),
            min_games_for_event=int(os.getenv("RINGRIFT_PRODUCTION_MIN_GAMES", "10")),
            production_url=os.getenv("RINGRIFT_PRODUCTION_URL", PRODUCTION_URL),
        )


class ProductionGameImportDaemon(HandlerBase):
    """Keep existing supervisor registrations idle, including explicit enable requests."""

    def __init__(self, config: ProductionImportConfig | None = None):
        settings = replace(config or ProductionImportConfig.from_env(), enabled=False)
        super().__init__(
            name="production_game_import",
            config=settings,
            cycle_interval=max(60.0, float(settings.check_interval_seconds)),
        )

    async def _run_cycle(self) -> None:
        """Human games remain evaluation holdouts."""

    def health_check(self) -> HealthCheckResult:
        return HealthCheckResult(
            healthy=True,
            status=CoordinatorStatus.STOPPED,
            message="Human games are excluded from training",
            details={"enabled": False, "total_games_imported": 0},
        )


_instance: ProductionGameImportDaemon | None = None


def get_production_game_import_daemon() -> ProductionGameImportDaemon:
    """Get or create the singleton daemon instance."""
    global _instance
    if _instance is None:
        _instance = ProductionGameImportDaemon()
    return _instance


def reset_production_game_import_daemon() -> None:
    """Reset the singleton instance (for testing)."""
    global _instance
    _instance = None
