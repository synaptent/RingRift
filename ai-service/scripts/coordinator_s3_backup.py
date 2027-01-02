#!/usr/bin/env python3
"""Coordinator S3 Backup Script.

This script runs on the coordinator (mac-studio) to backup all cluster data to S3.
It syncs data that has been collected from cluster nodes via rsync.

Architecture:
    Cluster Nodes ---(rsync)---> Coordinator (OWC Drive)
    Coordinator ----(aws s3)---> S3 Bucket

Usage:
    # Run once
    python scripts/coordinator_s3_backup.py

    # Run in daemon mode (hourly)
    python scripts/coordinator_s3_backup.py --daemon

    # Dry run
    python scripts/coordinator_s3_backup.py --dry-run

December 2025: Created for centralized S3 backup.
"""

import argparse
import asyncio
import email.utils
import json
import logging
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, closing, suppress
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config.s3_switch import S3_SWITCH, s3_enabled
from app.utils.sqlite_utils import (
    has_nonempty_sqlite_journal,
    open_readonly_sqlite,
    sqlite_effective_mtime,
    write_sqlite_snapshot_file,
)


def _parse_s3_last_modified(value: object) -> float | None:
    """Parse an S3 LastModified header (ISO-8601 or RFC-2822) into a POSIX timestamp."""
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        pass
    try:
        return email.utils.parsedate_to_datetime(value).timestamp()
    except (TypeError, ValueError, IndexError):
        return None


def _expected_upload_size(local_path: Path) -> int:
    """Return the byte size of *local_path* as uploaded (snapshot size for WAL DBs)."""
    if not has_nonempty_sqlite_journal(local_path):
        return local_path.stat().st_size
    with closing(open_readonly_sqlite(local_path, recover_hot_journal=True)) as conn:
        page_count = conn.execute("PRAGMA page_count").fetchone()[0]
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    logical_size = int(page_count) * int(page_size)
    return logical_size if logical_size > 0 else local_path.stat().st_size


async def _reap_subprocess(process: asyncio.subprocess.Process | None) -> None:
    if process is None:
        return
    with suppress(ProcessLookupError, OSError):
        process.kill()
    with suppress(ProcessLookupError, OSError):
        await process.wait()


@dataclass
class S3BackupConfig:
    """Configuration for S3 backup."""

    s3_bucket: str = field(
        default_factory=lambda: os.getenv("RINGRIFT_S3_BUCKET", "ringrift-models-20251214")
    )
    aws_region: str = field(
        default_factory=lambda: os.getenv("AWS_REGION", "us-east-1")
    )

    # Paths
    owc_base: Path = Path("/Volumes/RingRift-Data")
    local_models: Path = ROOT / "models"
    local_games: Path = ROOT / "data" / "games"
    local_training: Path = ROOT / "data" / "training"

    # Sync interval for daemon mode
    sync_interval_seconds: float = 3600.0  # 1 hour


@dataclass
class BackupResult:
    """Result of a backup operation."""

    success: bool
    models_uploaded: int = 0
    databases_uploaded: int = 0
    npz_uploaded: int = 0
    bytes_transferred: int = 0
    duration_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)


class CoordinatorS3Backup:
    """Coordinator-based S3 backup for the entire cluster."""

    def __init__(self, config: S3BackupConfig | None = None):
        self.config = config or S3BackupConfig()
        self._last_backup: float = 0.0

    async def run_backup(self, dry_run: bool = False) -> BackupResult:
        """Run a full backup to S3."""
        start_time = time.time()
        result = BackupResult(success=True)

        logger.info(f"Starting S3 backup to s3://{self.config.s3_bucket}/")

        # 1. Backup models (highest priority)
        models_result = await self._backup_models(dry_run)
        result.models_uploaded = models_result["uploaded"]
        result.bytes_transferred += models_result["bytes"]
        result.errors.extend(models_result["errors"])

        # 2. Backup canonical databases
        dbs_result = await self._backup_databases(dry_run)
        result.databases_uploaded = dbs_result["uploaded"]
        result.bytes_transferred += dbs_result["bytes"]
        result.errors.extend(dbs_result["errors"])

        # 3. Backup training NPZ files
        npz_result = await self._backup_npz(dry_run)
        result.npz_uploaded = npz_result["uploaded"]
        result.bytes_transferred += npz_result["bytes"]
        result.errors.extend(npz_result["errors"])

        # 4. Update manifest
        if not dry_run:
            await self._update_manifest(result)

        result.duration_seconds = time.time() - start_time
        result.success = len(result.errors) == 0

        self._last_backup = time.time()

        logger.info(
            f"Backup complete: {result.models_uploaded} models, "
            f"{result.databases_uploaded} DBs, {result.npz_uploaded} NPZ files "
            f"({result.bytes_transferred / 1024 / 1024:.1f}MB) in {result.duration_seconds:.1f}s"
        )

        if result.errors:
            logger.warning(f"Backup had {len(result.errors)} errors")

        return result

    async def _backup_models(self, dry_run: bool) -> dict[str, Any]:
        """Backup model checkpoints."""
        result = {"uploaded": 0, "bytes": 0, "errors": []}

        # Find all canonical models
        model_dirs = [
            self.config.local_models,
        ]

        # Add OWC models if available
        owc_models = self.config.owc_base / "canonical_models"
        if owc_models.exists():
            model_dirs.append(owc_models)

        for model_dir in model_dirs:
            if not model_dir.exists():
                continue

            for model_file in model_dir.glob("canonical_*.pth"):
                if model_file.is_symlink():
                    continue

                s3_path = f"consolidated/models/{model_file.name}"

                try:
                    uploaded = await self._s3_sync_file(model_file, s3_path, dry_run)
                    if uploaded:
                        result["uploaded"] += 1
                        result["bytes"] += model_file.stat().st_size
                except Exception as e:
                    result["errors"].append(f"Model {model_file.name}: {e}")

        return result

    async def _backup_databases(self, dry_run: bool) -> dict[str, Any]:
        """Backup canonical game databases."""
        result = {"uploaded": 0, "bytes": 0, "errors": []}

        db_dirs = [
            self.config.local_games,
        ]

        # Add OWC databases if available
        owc_games = self.config.owc_base / "selfplay_repository" / "synced"
        if owc_games.exists():
            db_dirs.append(owc_games)

        for db_dir in db_dirs:
            if not db_dir.exists():
                continue

            for db_file in db_dir.glob("canonical_*.db"):
                s3_path = f"consolidated/databases/{db_file.name}"

                try:
                    expected_size = await asyncio.to_thread(_expected_upload_size, db_file)
                    if expected_size < 10000:  # Skip tiny DBs
                        continue

                    uploaded = await self._s3_sync_file(db_file, s3_path, dry_run)
                    if uploaded:
                        result["uploaded"] += 1
                        result["bytes"] += expected_size
                except Exception as e:
                    result["errors"].append(f"Database {db_file.name}: {e}")

        return result

    async def _backup_npz(self, dry_run: bool) -> dict[str, Any]:
        """Backup training NPZ files."""
        result = {"uploaded": 0, "bytes": 0, "errors": []}

        npz_dirs = [
            self.config.local_training,
        ]

        # Add OWC training data if available
        owc_training = self.config.owc_base / "canonical_data"
        if owc_training.exists():
            npz_dirs.append(owc_training)

        for npz_dir in npz_dirs:
            if not npz_dir.exists():
                continue

            for npz_file in npz_dir.glob("*.npz"):
                s3_path = f"consolidated/training/{npz_file.name}"

                try:
                    uploaded = await self._s3_sync_file(npz_file, s3_path, dry_run)
                    if uploaded:
                        result["uploaded"] += 1
                        result["bytes"] += npz_file.stat().st_size
                except Exception as e:
                    result["errors"].append(f"NPZ {npz_file.name}: {e}")

        return result

    async def _s3_sync_file(
        self, local_path: Path, s3_path: str, dry_run: bool
    ) -> bool:
        """Sync a file to S3 if needed, using WAL-complete snapshots for SQLite DBs."""
        s3_uri = f"s3://{self.config.s3_bucket}/{s3_path}"

        needs_snapshot = has_nonempty_sqlite_journal(local_path)
        local_size = await asyncio.to_thread(_expected_upload_size, local_path)
        local_mtime = sqlite_effective_mtime(local_path)

        head_proc: asyncio.subprocess.Process | None = None
        try:
            # Get S3 object size and modification time
            cmd = [
                "aws", "s3api", "head-object",
                "--bucket", self.config.s3_bucket,
                "--key", s3_path,
            ]

            head_proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await asyncio.wait_for(head_proc.communicate(), timeout=30.0)

            if head_proc.returncode == 0:
                response = json.loads(stdout.decode())
                s3_size = response.get("ContentLength", 0)
                remote_ts = _parse_s3_last_modified(response.get("LastModified"))

                if local_size == s3_size and (remote_ts is None or remote_ts >= local_mtime):
                    # Unchanged, skip upload
                    return False

        except asyncio.CancelledError:
            await _reap_subprocess(head_proc)
            raise
        except Exception:
            await _reap_subprocess(head_proc)

        if dry_run:
            logger.info(f"[DRY RUN] Would upload: {local_path.name}")
            return True

        with ExitStack() as stack:
            upload_path = local_path
            if needs_snapshot:
                tmp_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="coord-s3-snap-"))
                upload_path = Path(tmp_dir) / local_path.name
                local_size = await asyncio.to_thread(
                    write_sqlite_snapshot_file, local_path, upload_path
                )

            # Upload file
            cmd = ["aws", "s3", "cp", str(upload_path), s3_uri, "--only-show-errors"]

            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            try:
                _, stderr = await asyncio.wait_for(
                    process.communicate(),
                    timeout=600.0,  # 10 minute timeout for large files
                )
            except (asyncio.CancelledError, asyncio.TimeoutError):
                await _reap_subprocess(process)
                raise

            if process.returncode != 0:
                raise RuntimeError(f"S3 upload failed: {stderr.decode()}")

        logger.info(f"Uploaded: {local_path.name} ({local_size / 1024 / 1024:.1f}MB)")
        return True

    async def _update_manifest(self, result: BackupResult) -> None:
        """Update the consolidated manifest in S3."""
        manifest = {
            "timestamp": time.time(),
            "timestamp_iso": datetime.now().isoformat(),
            "source": "coordinator",
            "backup_result": {
                "models_uploaded": result.models_uploaded,
                "databases_uploaded": result.databases_uploaded,
                "npz_uploaded": result.npz_uploaded,
                "bytes_transferred": result.bytes_transferred,
                "duration_seconds": result.duration_seconds,
                "success": result.success,
            },
        }

        with tempfile.TemporaryDirectory(prefix="coord-s3-manifest-") as tmp_dir:
            temp_path = Path(tmp_dir) / "manifest.json"
            temp_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            cmd = [
                "aws", "s3", "cp", str(temp_path),
                f"s3://{self.config.s3_bucket}/consolidated/manifest.json",
                "--only-show-errors",
            ]

            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                await asyncio.wait_for(process.communicate(), timeout=60.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                await _reap_subprocess(process)
                raise


async def run_daemon(backup: CoordinatorS3Backup, config: S3BackupConfig) -> None:
    """Run backup in daemon mode."""
    logger.info(f"Starting S3 backup daemon (interval: {config.sync_interval_seconds}s)")

    while True:
        try:
            await backup.run_backup()
        except Exception as e:
            logger.error(f"Backup failed: {e}")

        await asyncio.sleep(config.sync_interval_seconds)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Coordinator S3 Backup")
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Run in daemon mode (continuous)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be uploaded without uploading",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=3600.0,
        help="Sync interval in seconds (daemon mode)",
    )

    args = parser.parse_args()

    if not s3_enabled() and (args.daemon or not args.dry_run):
        logger.error(f"Nothing done, as {S3_SWITCH} is off")
        sys.exit(1)

    config = S3BackupConfig()
    config.sync_interval_seconds = args.interval

    backup = CoordinatorS3Backup(config)

    if args.daemon:
        await run_daemon(backup, config)
    else:
        result = await backup.run_backup(dry_run=args.dry_run)
        sys.exit(0 if result.success else 1)


if __name__ == "__main__":
    asyncio.run(main())
