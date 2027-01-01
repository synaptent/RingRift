"""Training Data Sync Daemon - Pre-training data synchronization.

This daemon ensures training nodes have access to the best available training
data before starting training jobs. It monitors for training activity and
proactively syncs data from remote sources (OWC drive, S3).

Features:
- Pre-training data sync: Downloads best training data before training starts
- Multi-source support: OWC external drive, S3, coordinator
- Config-aware: Only syncs data for the config being trained
- Resume support: Skips already-downloaded files
- Progress tracking: Emits events for sync progress

Usage:
    from app.coordination.training_data_sync_daemon import (
        TrainingDataSyncDaemon,
        get_training_data_sync_daemon,
        sync_training_data_for_config,
    )

    # Daemon mode (background sync)
    daemon = get_training_data_sync_daemon()
    await daemon.start()

    # One-shot sync for a specific config
    result = await sync_training_data_for_config("hex8_2p")
    print(f"Synced {result.bytes_transferred} bytes from {result.source}")
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shlex
import stat
import subprocess
import tempfile
import time
import zipfile
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config.s3_switch import S3_SWITCH, s3_enabled
from app.coordination.event_handler_utils import extract_config_key
from app.coordination.event_utils import make_config_key
from app.coordination.event_emission_helpers import safe_emit_event
from app.coordination.handler_base import HandlerBase, HealthCheckResult
from app.coordination.training_data_manifest import (
    DataSource,
    OWC_BASE_PATH,
    OWC_HOST,
    OWC_SSH_KEY,
    OWC_USER,
    S3_BUCKET,
    TrainingDataEntry,
    get_training_data_manifest,
)
from app.coordination.sync_policy import (
    is_pull_to_internal_allowed,
    should_backoff_internal_write,
)
from typing import Callable

logger = logging.getLogger(__name__)


# Local training data directory
LOCAL_TRAINING_DIR = Path(
    os.environ.get("RINGRIFT_TRAINING_DIR", "data/training")
)

# Minimum file size improvement to trigger re-sync (10% larger)
MIN_SIZE_IMPROVEMENT_RATIO = float(
    os.environ.get("RINGRIFT_DATA_SYNC_SIZE_RATIO", "1.1")
)

# Sync timeout in seconds
SYNC_TIMEOUT = int(os.environ.get("RINGRIFT_DATA_SYNC_TIMEOUT", "1800"))  # 30 min


async def _kill_and_reap(process: asyncio.subprocess.Process) -> None:
    """Kill a subprocess and await exit so timed-out or cancelled transfers leave no zombies."""
    with contextlib.suppress(ProcessLookupError, OSError):
        process.kill()
    with contextlib.suppress(OSError):
        await process.wait()


def _validate_and_promote_npz(staged_path: Path, local_path: Path) -> tuple[bool, int, str | None]:
    """Validate staged NPZ ZIP integrity, fsync, preserve mode, and atomically replace."""
    if not staged_path.is_file() or staged_path.stat().st_size == 0:
        return False, 0, "Downloaded NPZ file is missing or empty"
    try:
        with zipfile.ZipFile(staged_path, "r") as zf:
            if not zf.namelist() or zf.testzip() is not None:
                return False, 0, "Downloaded NPZ failed ZIP integrity check"
    except (
        zipfile.BadZipFile,
        zlib.error,
        EOFError,
        RuntimeError,
        NotImplementedError,
        OSError,
    ) as e:
        return False, 0, f"Downloaded NPZ failed ZIP integrity check: {e}"
    with contextlib.suppress(OSError), staged_path.open("rb") as f:
        os.fsync(f.fileno())
    try:
        existing_mode = stat.S_IMODE(local_path.stat().st_mode)
    except OSError:
        existing_mode = None
    if existing_mode is not None:
        with contextlib.suppress(OSError):
            os.chmod(staged_path, existing_mode)
    os.replace(staged_path, local_path)
    return True, local_path.stat().st_size, None


@dataclass
class TrainingDataSyncResult:
    """Result of a training data sync operation.

    December 2025: Renamed from SyncResult to avoid collision with
    app.coordination.sync_constants.SyncResult (canonical).
    """

    config_key: str
    success: bool
    source: DataSource | None = None
    source_path: str | None = None
    local_path: str | None = None
    bytes_transferred: int = 0
    duration_seconds: float = 0
    error: str | None = None
    skipped_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "config_key": self.config_key,
            "success": self.success,
            "source": self.source.value if self.source else None,
            "source_path": self.source_path,
            "local_path": self.local_path,
            "bytes_transferred": self.bytes_transferred,
            "duration_seconds": self.duration_seconds,
            "error": self.error,
            "skipped_reason": self.skipped_reason,
        }


# Backward compatibility alias
SyncResult = TrainingDataSyncResult


@dataclass
class TrainingDataSyncConfig:
    """Configuration for training data sync."""

    # Check interval for pending training
    check_interval_seconds: float = 60.0

    # Minimum size improvement to trigger re-sync
    min_size_improvement_ratio: float = 1.1

    # Sync timeout
    timeout_seconds: int = 1800

    # Preferred source order
    source_priority: list[DataSource] = field(
        default_factory=lambda: [DataSource.OWC, DataSource.S3, DataSource.LOCAL]
    )

    # Whether to emit events
    emit_events: bool = True

    # Maximum concurrent sync operations
    # Feb 2026: 5 → 1 to prevent OOM from parallel rsync processes
    max_concurrent_syncs: int = 1

    @classmethod
    def from_env(cls) -> "TrainingDataSyncConfig":
        """Create config from environment variables."""
        return cls(
            check_interval_seconds=float(
                os.environ.get("RINGRIFT_DATA_SYNC_INTERVAL", "60")
            ),
            min_size_improvement_ratio=float(
                os.environ.get("RINGRIFT_DATA_SYNC_SIZE_RATIO", "1.1")
            ),
            timeout_seconds=int(
                os.environ.get("RINGRIFT_DATA_SYNC_TIMEOUT", "1800")
            ),
            max_concurrent_syncs=int(
                os.environ.get("RINGRIFT_DATA_SYNC_MAX_CONCURRENT", "1")
            ),
        )


async def sync_from_owc(
    entry: TrainingDataEntry,
    local_path: Path,
    timeout: int = SYNC_TIMEOUT,
) -> SyncResult:
    """Sync training data from OWC drive.

    Args:
        entry: Training data entry with OWC path
        local_path: Local destination path
        timeout: Timeout in seconds

    Returns:
        SyncResult with transfer details
    """
    start_time = time.time()
    config_key = entry.config_key

    try:
        # Ensure parent directory exists
        if not is_pull_to_internal_allowed(
            local_path.name,
            family="training",
            consumer_signal=os.environ.get("RINGRIFT_TRAINING_SYNC_CONSUMER_SIGNAL"),
        ):
            return SyncResult(
                config_key=config_key,
                success=False,
                source=DataSource.OWC,
                source_path=entry.path,
                error="OWC->internal pull blocked by sync policy",
                duration_seconds=time.time() - start_time,
            )

        if should_backoff_internal_write(local_path):
            return SyncResult(
                config_key=config_key,
                success=False,
                source=DataSource.OWC,
                source_path=entry.path,
                error="OWC->internal pull backed off due to low free disk",
                duration_seconds=time.time() - start_time,
            )

        local_path.parent.mkdir(parents=True, exist_ok=True)

        # Build rsync command (stage in sibling temp dir; never overwrite live .npz in place)
        ssh_key_path = Path(OWC_SSH_KEY).expanduser()
        ssh_opts = f"ssh -i {shlex.quote(str(ssh_key_path))} -o ConnectTimeout=30"
        remote_path = f"{OWC_USER}@{OWC_HOST}:{entry.path}"

        with tempfile.TemporaryDirectory(
            dir=local_path.parent, prefix=f".{local_path.name}."
        ) as tmp_dir:
            staged_path = Path(tmp_dir) / local_path.name
            cmd = [
                "rsync",
                "-avz",
                "-e", ssh_opts,
                remote_path,
                str(staged_path),
            ]

            logger.info(f"Syncing {config_key} from OWC: {entry.path}")
            logger.debug(f"Command: {' '.join(cmd)}")

            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )

            try:
                _, stderr = await asyncio.wait_for(
                    process.communicate(), timeout=timeout
                )
            except asyncio.TimeoutError:
                await _kill_and_reap(process)
                return SyncResult(
                    config_key=config_key,
                    success=False,
                    source=DataSource.OWC,
                    source_path=entry.path,
                    error=f"Sync timed out after {timeout}s",
                    duration_seconds=time.time() - start_time,
                )
            except asyncio.CancelledError:
                await _kill_and_reap(process)
                raise

            if process.returncode != 0:
                error_msg = stderr.decode().strip() if stderr else "Unknown error"
                return SyncResult(
                    config_key=config_key,
                    success=False,
                    source=DataSource.OWC,
                    source_path=entry.path,
                    error=f"rsync failed: {error_msg}",
                    duration_seconds=time.time() - start_time,
                )

            ok, bytes_transferred, err = await asyncio.to_thread(
                _validate_and_promote_npz, staged_path, local_path
            )
            if not ok:
                return SyncResult(
                    config_key=config_key,
                    success=False,
                    source=DataSource.OWC,
                    source_path=entry.path,
                    error=err,
                    duration_seconds=time.time() - start_time,
                )

        return SyncResult(
            config_key=config_key,
            success=True,
            source=DataSource.OWC,
            source_path=entry.path,
            local_path=str(local_path),
            bytes_transferred=bytes_transferred,
            duration_seconds=time.time() - start_time,
        )

    except (OSError, IOError, subprocess.SubprocessError, PermissionError) as e:
        # File system, subprocess, or permission errors during sync
        return SyncResult(
            config_key=config_key,
            success=False,
            source=DataSource.OWC,
            source_path=entry.path,
            error=str(e),
            duration_seconds=time.time() - start_time,
        )


async def sync_from_s3(
    entry: TrainingDataEntry,
    local_path: Path,
    timeout: int = SYNC_TIMEOUT,
) -> SyncResult:
    """Sync training data from S3.

    Args:
        entry: Training data entry with S3 URI
        local_path: Local destination path
        timeout: Timeout in seconds

    Returns:
        SyncResult with transfer details
    """
    start_time = time.time()
    config_key = entry.config_key

    if not s3_enabled():
        return SyncResult(
            config_key=config_key,
            success=False,
            source=DataSource.S3,
            source_path=entry.path,
            error=f"{S3_SWITCH} is off",
        )

    try:
        # Ensure parent directory exists
        local_path.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(
            dir=local_path.parent, prefix=f".{local_path.name}."
        ) as tmp_dir:
            staged_path = Path(tmp_dir) / local_path.name
            # Build aws s3 cp command into private sibling staging dir
            cmd = [
                "aws", "s3", "cp",
                entry.path,  # S3 URI
                str(staged_path),
                "--only-show-errors",
            ]

            logger.info(f"Syncing {config_key} from S3: {entry.path}")
            logger.debug(f"Command: {' '.join(cmd)}")

            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(), timeout=timeout
                )
            except asyncio.TimeoutError:
                await _kill_and_reap(process)
                return SyncResult(
                    config_key=config_key,
                    success=False,
                    source=DataSource.S3,
                    source_path=entry.path,
                    error=f"S3 sync timed out after {timeout}s",
                    duration_seconds=time.time() - start_time,
                )
            except asyncio.CancelledError:
                await _kill_and_reap(process)
                raise

            if process.returncode != 0:
                error_msg = stderr.decode().strip() if stderr else "Unknown error"
                return SyncResult(
                    config_key=config_key,
                    success=False,
                    source=DataSource.S3,
                    source_path=entry.path,
                    error=f"aws s3 cp failed: {error_msg}",
                    duration_seconds=time.time() - start_time,
                )

            ok, bytes_transferred, err = await asyncio.to_thread(
                _validate_and_promote_npz, staged_path, local_path
            )
            if not ok:
                return SyncResult(
                    config_key=config_key,
                    success=False,
                    source=DataSource.S3,
                    source_path=entry.path,
                    error=err,
                    duration_seconds=time.time() - start_time,
                )

        return SyncResult(
            config_key=config_key,
            success=True,
            source=DataSource.S3,
            source_path=entry.path,
            local_path=str(local_path),
            bytes_transferred=bytes_transferred,
            duration_seconds=time.time() - start_time,
        )

    except (OSError, IOError, subprocess.SubprocessError, PermissionError) as e:
        # File system, subprocess, or permission errors during S3 sync
        return SyncResult(
            config_key=config_key,
            success=False,
            source=DataSource.S3,
            source_path=entry.path,
            error=str(e),
            duration_seconds=time.time() - start_time,
        )


async def sync_training_data_for_config(
    config_key: str,
    local_dir: Path | None = None,
    force: bool = False,
    config: TrainingDataSyncConfig | None = None,
) -> SyncResult:
    """Sync the best available training data for a config.

    This is the main entry point for pre-training data sync. It:
    1. Checks the manifest for available data
    2. Compares with local data
    3. Downloads better data if available

    Args:
        config_key: Config key (e.g., 'hex8_2p')
        local_dir: Local training data directory (default: data/training)
        force: Force re-download even if local file is larger
        config: Sync configuration

    Returns:
        SyncResult with transfer details
    """
    local_dir = local_dir or LOCAL_TRAINING_DIR
    config = config or TrainingDataSyncConfig.from_env()
    if (
        not config_key
        or "/" in config_key
        or "\\" in config_key
        or ".." in config_key
        or config_key in (".", "..")
    ):
        return SyncResult(
            config_key=config_key,
            success=False,
            error=f"Unsafe config_key: {config_key!r}",
        )
    filename = f"{config_key}.npz"
    local_path = local_dir / filename
    if local_path.parent.resolve() != local_dir.resolve() or local_path.name != filename:
        return SyncResult(
            config_key=config_key,
            success=False,
            error=f"Escaping target path for config_key: {config_key!r}",
        )

    # Get manifest
    manifest = await get_training_data_manifest()

    # Get best remote data
    best_remote = manifest.get_best_data(config_key, min_size_mb=1)
    if not best_remote:
        return SyncResult(
            config_key=config_key,
            success=False,
            error="No training data found in manifest",
        )

    # Skip if local source is the best
    if best_remote.source == DataSource.LOCAL:
        return SyncResult(
            config_key=config_key,
            success=True,
            source=DataSource.LOCAL,
            source_path=best_remote.path,
            local_path=best_remote.path,
            skipped_reason="Best data is already local",
        )

    # Check if local file exists and is good enough
    if local_path.exists() and not force:
        local_size = local_path.stat().st_size
        size_ratio = best_remote.size_bytes / local_size if local_size > 0 else float("inf")

        if size_ratio < config.min_size_improvement_ratio:
            return SyncResult(
                config_key=config_key,
                success=True,
                source=DataSource.LOCAL,
                local_path=str(local_path),
                bytes_transferred=0,
                skipped_reason=(
                    f"Local file ({local_size / 1024 / 1024:.1f}MB) is "
                    f"within {config.min_size_improvement_ratio}x of remote "
                    f"({best_remote.size_bytes / 1024 / 1024:.1f}MB)"
                ),
            )

    # Sync from remote source
    logger.info(
        f"Syncing {config_key} from {best_remote.source.value}: "
        f"{best_remote.size_mb:.1f}MB"
    )

    if best_remote.source == DataSource.OWC:
        return await sync_from_owc(
            best_remote, local_path, timeout=config.timeout_seconds
        )
    elif best_remote.source == DataSource.S3:
        return await sync_from_s3(
            best_remote, local_path, timeout=config.timeout_seconds
        )
    else:
        return SyncResult(
            config_key=config_key,
            success=False,
            error=f"Unsupported source: {best_remote.source}",
        )


async def trigger_local_refresh(
    config_key: str,
    max_age_hours: float = 1.0,
) -> bool:
    """Trigger local consolidation and export if data is stale.

    This kicks off:
    1. DataConsolidationDaemon to merge scattered selfplay games
    2. AutoExportDaemon to export fresh NPZ

    Args:
        config_key: Config key (e.g., 'hex8_2p')
        max_age_hours: Maximum acceptable data age in hours

    Returns:
        True if refresh was triggered, False if data is already fresh
    """
    manifest = await get_training_data_manifest()
    best = manifest.get_best_data(config_key)

    # Check if local data is fresh enough
    if best and best.source == DataSource.LOCAL:
        if best.age_hours is not None and best.age_hours <= max_age_hours:
            logger.info(
                f"{config_key}: Local data is fresh ({best.age_hours:.1f}h old)"
            )
            return False

    # Trigger consolidation and export
    logger.info(f"{config_key}: Triggering local refresh (stale or missing)")

    safe_emit_event(
        "sync_triggered",
        {
            "config_key": config_key,
            "reason": "stale_data_refresh",
            "max_age_hours": max_age_hours,
        },
        context="TrainingDataSync",
    )
    return True


async def sync_best_fresh_data(
    config_key: str,
    max_age_hours: float = 1.0,
    freshness_weight: float = 0.4,
    force: bool = False,
) -> SyncResult:
    """Sync the best fresh training data for a config.

    This is the main entry point for pre-training sync. It:
    1. Checks if local data is fresh enough
    2. If not, triggers local refresh (consolidation + export)
    3. If remote has fresher/larger data, syncs it

    Args:
        config_key: Config key (e.g., 'hex8_2p')
        max_age_hours: Maximum acceptable data age
        freshness_weight: Weight for freshness in scoring (0-1)
        force: Force re-sync even if local is acceptable

    Returns:
        SyncResult with transfer details
    """
    manifest = await get_training_data_manifest()

    # Get best data considering both size AND freshness
    best = manifest.get_best_data(
        config_key,
        min_size_mb=1,
        max_age_hours=max_age_hours if not force else None,
        freshness_weight=freshness_weight,
    )

    if not best:
        # No data available - trigger local refresh
        await trigger_local_refresh(config_key, max_age_hours)
        return SyncResult(
            config_key=config_key,
            success=False,
            error="No training data found, triggered local refresh",
        )

    # If best is local, check freshness
    if best.source == DataSource.LOCAL:
        if best.age_hours and best.age_hours > max_age_hours and not force:
            # Local data is stale, trigger refresh
            await trigger_local_refresh(config_key, max_age_hours)
            return SyncResult(
                config_key=config_key,
                success=True,
                source=DataSource.LOCAL,
                local_path=best.path,
                skipped_reason=(
                    f"Local data stale ({best.age_hours:.1f}h), triggered refresh"
                ),
            )
        return SyncResult(
            config_key=config_key,
            success=True,
            source=DataSource.LOCAL,
            local_path=best.path,
            skipped_reason="Best data is already local and fresh",
        )

    # Sync from remote (OWC or S3)
    return await sync_training_data_for_config(config_key, force=force)


class TrainingDataSyncDaemon(HandlerBase):
    """Daemon that proactively syncs training data.

    This daemon monitors for pending/active training jobs and ensures
    the best training data is available before training starts.

    January 2026: Migrated to HandlerBase for unified lifecycle management.
    """

    def __init__(
        self,
        config: TrainingDataSyncConfig | None = None,
    ):
        """Initialize the daemon.

        Args:
            config: Sync configuration. Uses env-based defaults if not provided.
        """
        self._daemon_config = config or TrainingDataSyncConfig.from_env()

        # Initialize HandlerBase with cycle_interval from config
        super().__init__(
            name="training_data_sync_daemon",
            config={"emit_events": self._daemon_config.emit_events},
            cycle_interval=self._daemon_config.check_interval_seconds,
        )

        # Daemon-specific stats
        self._syncs_completed = 0
        self._syncs_failed = 0
        self._bytes_transferred = 0
        self._manifest_refreshes = 0

        # Semaphore for parallel sync (January 5, 2026)
        # Limits concurrent sync operations to prevent network saturation
        self._sync_semaphore = asyncio.Semaphore(
            self._daemon_config.max_concurrent_syncs
        )

    @property
    def config(self) -> TrainingDataSyncConfig:
        """Backward-compatible config access."""
        return self._daemon_config

    @config.setter
    def config(self, value: TrainingDataSyncConfig) -> None:
        """Allow config update."""
        self._daemon_config = value

    def _get_event_subscriptions(self) -> dict[str, Callable]:
        """Return event subscriptions for HandlerBase.

        Returns:
            Dict mapping event names to handler methods.
        """
        return {
            "npz_export_complete": self._on_npz_export,
            "training_started": self._on_training_started,
        }

    async def _on_npz_export(self, event) -> None:
        """Handle NPZ export completion - refresh manifest."""
        # December 29, 2025: Fix 'RouterEvent' object has no attribute 'get' bug
        payload = event if isinstance(event, dict) else getattr(event, "payload", {})
        if not isinstance(payload, dict):
            payload = {}
        config_key = extract_config_key(payload)
        if config_key:
            logger.info(f"NPZ export completed for {config_key}, refreshing manifest")
            try:
                manifest = await get_training_data_manifest()
                await manifest.refresh_local()
                self._manifest_refreshes += 1
            except (OSError, IOError) as e:
                logger.warning(f"Failed to refresh manifest: {e}")

    async def _on_training_started(self, event) -> None:
        """Handle training start - ensure data is fresh."""
        # December 29, 2025: Fix 'RouterEvent' object has no attribute 'get' bug
        payload = event if isinstance(event, dict) else getattr(event, "payload", {})
        if not isinstance(payload, dict):
            payload = {}
        config_key = extract_config_key(payload)
        if config_key:
            logger.info(f"Training started for {config_key}, ensuring data freshness")
            result = await sync_best_fresh_data(config_key)
            if result.success:
                logger.info(
                    f"Data ready for {config_key}: {result.skipped_reason or 'synced'}"
                )
            else:
                logger.warning(f"Data sync issue for {config_key}: {result.error}")

    async def _on_stop(self) -> None:
        """Cleanup on shutdown (HandlerBase lifecycle hook)."""
        logger.info("TrainingDataSyncDaemon stopped")

    async def _sync_config_with_limit(
        self, config_key: str
    ) -> TrainingDataSyncResult | None:
        """Sync a single config with semaphore limiting.

        January 5, 2026: Added for parallel sync to reduce training latency.
        Uses semaphore to limit concurrent sync operations and prevent
        network saturation.

        Args:
            config_key: Config to sync (e.g., 'hex8_2p')

        Returns:
            SyncResult or None if daemon is stopping
        """
        if not self._running:
            return None

        async with self._sync_semaphore:
            if not self._running:
                return None

            return await sync_training_data_for_config(
                config_key, config=self._daemon_config
            )

    async def _run_cycle(self) -> None:
        """Main daemon cycle (HandlerBase lifecycle hook).

        January 5, 2026: Parallelized with asyncio.gather() for 80% latency reduction.
        Previously: Sequential sync took 5-30 min for multiple configs.
        Now: Parallel sync with semaphore limiting takes 2-5 min.

        Checks for pending training jobs and syncs data for each in parallel.
        """
        # Feb 2026: Skip training data sync on coordinator nodes to prevent
        # NPZ files from accumulating on local disk
        try:
            from app.config.env import env
            if env.is_coordinator:
                logger.debug("Training data sync disabled on coordinator node")
                return
        except ImportError:
            pass

        # Mar 6, 2026: Cross-process governor for S3 sync I/O
        _governor_slot = None
        try:
            from app.utils.coordinator_governor import get_governor, OperationType
            _governor_slot = get_governor().try_acquire(
                OperationType.S3_UPLOAD,
                description="training_data_sync",
            )
            if _governor_slot is None:
                logger.debug("Governor denied training data sync: system at capacity")
                return
        except Exception as _gov_err:
            logger.debug(f"Governor unavailable: {_gov_err}")

        try:
            # Check for pending training jobs
            pending = await self._get_pending_training_configs()

            if not pending:
                return

            # Parallel sync with semaphore limiting
            logger.info(
                f"Syncing {len(pending)} configs in parallel "
                f"(max {self._daemon_config.max_concurrent_syncs} concurrent)"
            )
            results = await asyncio.gather(
                *[self._sync_config_with_limit(config_key) for config_key in pending],
                return_exceptions=True,
            )

            # Process results
            for result in results:
                if result is None:
                    # Daemon stopped during sync
                    continue

                if isinstance(result, Exception):
                    # Exception from gather
                    self._syncs_failed += 1
                    logger.warning(f"Sync exception: {result}")
                    continue

                if result.success:
                    self._syncs_completed += 1
                    self._bytes_transferred += result.bytes_transferred
                    if result.bytes_transferred > 0:
                        logger.info(
                            f"Synced {result.config_key}: "
                            f"{result.bytes_transferred / 1024 / 1024:.1f}MB "
                            f"from {result.source.value}"
                        )
                else:
                    self._syncs_failed += 1
                    if result.error:
                        logger.warning(
                            f"Failed to sync {result.config_key}: {result.error}"
                        )

                # Emit event if configured
                if self._daemon_config.emit_events:
                    await self._emit_sync_event(result)

        except asyncio.CancelledError:
            raise
        except (OSError, IOError) as e:
            # File/network errors in sync cycle
            logger.exception(f"Error in sync cycle: {e}")
            self._record_error(f"Sync cycle error: {e}", e)
        finally:
            # Mar 6, 2026: Release governor slot
            if _governor_slot is not None:
                try:
                    from app.utils.coordinator_governor import get_governor
                    get_governor().release(_governor_slot)
                except Exception:
                    pass

    async def _get_pending_training_configs(self) -> list[str]:
        """Get configs with pending or active training jobs.

        This checks:
        1. Local training processes
        2. P2P work queue for training jobs
        """
        configs = set()

        # Check for local training processes (via thread pool to avoid blocking)
        try:
            result = await asyncio.to_thread(
                subprocess.run,
                ["pgrep", "-af", "python.*train"],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                for line in result.stdout.strip().split("\n"):
                    if "--board-type" in line:
                        # Extract board type and num players
                        parts = line.split()
                        for i, part in enumerate(parts):
                            if part == "--board-type" and i + 1 < len(parts):
                                board_type = parts[i + 1]
                                # Look for --num-players
                                for j, p2 in enumerate(parts):
                                    if p2 == "--num-players" and j + 1 < len(parts):
                                        num_players = parts[j + 1]
                                        configs.add(make_config_key(board_type, int(num_players)))
        except (OSError, subprocess.SubprocessError, FileNotFoundError):
            # pgrep may not exist or may fail on some systems
            pass

        # Check P2P work queue for training jobs
        try:
            from app.coordination.work_queue import get_work_queue

            queue = get_work_queue()
            for item in queue.get_pending_items():
                if item.job_type == "training" and item.config_key:
                    configs.add(item.config_key)
        except (ImportError, AttributeError, OSError):
            # Work queue module may not be available or DB may be inaccessible
            pass

        return list(configs)

    async def _emit_sync_event(self, result: SyncResult) -> None:
        """Emit sync event for coordination."""
        event_type = "data_sync_completed" if result.success else "data_sync_failed"
        safe_emit_event(
            event_type,
            {
                "config_key": result.config_key,
                "source": result.source.value if result.source else None,
                "bytes_transferred": result.bytes_transferred,
                "duration_seconds": result.duration_seconds,
                "error": result.error,
            },
            context="TrainingDataSync",
        )

    def health_check(self) -> HealthCheckResult:
        """Return health check status.

        Returns:
            HealthCheckResult for DaemonManager integration.
        """
        from app.coordination.contracts import CoordinatorStatus
        from app.coordination.health_check_helper import HealthCheckHelper

        if not self._running:
            return HealthCheckResult(
                healthy=False,
                status=CoordinatorStatus.STOPPED,
                message="TrainingDataSyncDaemon is not running",
                details=self._get_stats_dict(),
            )

        # Check error rate using HealthCheckHelper (degraded if >50% failure rate)
        total_syncs = self._syncs_completed + self._syncs_failed
        is_healthy, msg = HealthCheckHelper.check_error_rate(
            errors=self._syncs_failed,
            cycles=total_syncs,
            threshold=0.5,
        )
        error_rate = self._syncs_failed / max(total_syncs, 1)

        if not is_healthy:
            return HealthCheckResult(
                healthy=True,  # Still running but degraded
                status=CoordinatorStatus.DEGRADED,
                message=f"High sync {msg}",
                details=self._get_stats_dict(error_rate=error_rate),
            )

        return HealthCheckResult(
            healthy=True,
            status=CoordinatorStatus.RUNNING,
            message=f"TrainingDataSyncDaemon healthy: {self._syncs_completed} syncs, {self._bytes_transferred / 1024 / 1024:.1f}MB transferred",
            details=self._get_stats_dict(error_rate=error_rate),
        )

    def _get_stats_dict(self, error_rate: float = 0.0) -> dict[str, Any]:
        """Get stats as dictionary for health check details.

        Args:
            error_rate: Current error rate.

        Returns:
            Dictionary with all daemon stats.
        """
        return {
            "running": self._running,
            "error_rate": error_rate,
            "syncs_completed": self._syncs_completed,
            "syncs_failed": self._syncs_failed,
            "bytes_transferred": self._bytes_transferred,
            "manifest_refreshes": self._manifest_refreshes,
            "uptime_seconds": time.time() - self._stats.started_at if self._stats.started_at > 0 else 0,
            "cycles_completed": self._stats.cycles_completed,
            "errors_count": self._stats.errors_count,
        }


# Singleton instance
_daemon_instance: TrainingDataSyncDaemon | None = None


def get_training_data_sync_daemon() -> TrainingDataSyncDaemon:
    """Get or create the singleton daemon instance."""
    global _daemon_instance
    if _daemon_instance is None:
        _daemon_instance = TrainingDataSyncDaemon()
    return _daemon_instance


def reset_training_data_sync_daemon() -> None:
    """Reset the singleton instance (for testing)."""
    global _daemon_instance
    _daemon_instance = None
