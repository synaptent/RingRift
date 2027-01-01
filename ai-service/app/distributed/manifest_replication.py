"""Manifest Replication - Distributed data manifest for fault tolerance.

This module provides replicated data manifest storage to prevent data loss
when the streaming collector crashes or is restarted. Key features:

1. Replicate manifest DB to multiple hosts after each sync cycle
2. Recover manifest from replicas on startup if local is stale/missing
3. SHA256 checksum verification for integrity
4. Async replication to avoid blocking the sync loop

Usage:
    replicator = ManifestReplicator(
        local_manifest_path=Path("data/data_manifest.db"),
        replica_hosts=["gh200_a", "gh200_b", "lambda_h100"],
    )

    # After each sync cycle
    await replicator.replicate_async()

    # On startup
    recovered = await replicator.recover_if_needed()
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import shlex
import shutil
import sqlite3
import tempfile
import time
from contextlib import closing, suppress
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from app.utils.async_utils import communicate_or_kill
from app.utils.checksum_utils import LARGE_CHUNK_SIZE, compute_file_checksum
from app.utils.file_utils import atomic_output_path, prepare_staged_file
from app.utils.remote_database import quote_remote_path
from app.utils.sqlite_utils import (
    SQLITE_SIDECAR_SUFFIXES,
    backup_sqlite,
    open_readonly_sqlite,
    write_sqlite_snapshot,
)
from app.utils.yaml_utils import safe_load_yaml

logger = logging.getLogger(__name__)

# Import bandwidth limiting from cluster_config (December 2025)
try:
    from app.config.cluster_config import get_node_bandwidth_kbs
    HAS_BANDWIDTH_CONFIG = True
except ImportError:
    HAS_BANDWIDTH_CONFIG = False
    get_node_bandwidth_kbs = None

# Dec 30, 2025: Centralized SSH configuration
try:
    from app.config.coordination_defaults import build_ssh_options
    HAS_SSH_CONFIG = True
except ImportError:
    HAS_SSH_CONFIG = False
    build_ssh_options = None  # type: ignore


@dataclass
class ReplicaHost:
    """Configuration for a manifest replica host."""
    name: str
    ssh_host: str
    ssh_user: str = "ubuntu"
    ssh_port: int = 22
    remote_path: str = "~/ringrift/ai-service/data/data_manifest.db"
    enabled: bool = True
    last_replicated: float = 0.0
    last_checksum: str = ""


@dataclass
class ReplicationStatus:
    """Status of manifest replication."""
    local_checksum: str
    local_mtime: float
    local_size: int
    replicas: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_replication_time: float = 0.0
    replication_count: int = 0


def _remove_sqlite_sidecars(path: Path) -> None:
    """Remove stale SQLite WAL/SHM/journal sidecars beside *path*."""
    for suffix in SQLITE_SIDECAR_SUFFIXES:
        with suppress(OSError):
            Path(f"{path}{suffix}").unlink(missing_ok=True)


def _effective_sqlite_mtime(db_path: Path) -> float:
    """Return the newest mtime across *db_path* and a non-empty ``-wal`` sidecar."""
    mtime = db_path.stat().st_mtime
    wal_path = Path(f"{db_path}-wal")
    try:
        wal_stat = wal_path.stat()
    except OSError:
        wal_stat = None
    if wal_stat is not None and wal_stat.st_size > 0:
        mtime = max(mtime, wal_stat.st_mtime)
    return mtime


def _snapshot_sqlite_to(source: Path, destination: Path) -> None:
    """Write a standalone, WAL-complete, integrity-checked SQLite snapshot."""
    with (
        closing(open_readonly_sqlite(source, allow_empty=True)) as src_conn,
        closing(sqlite3.connect(str(destination))) as dst_conn,
    ):
        write_sqlite_snapshot(src_conn, dst_conn)


class ManifestReplicator:
    """Handles manifest replication across cluster hosts."""

    def __init__(
        self,
        local_manifest_path: Path,
        replica_hosts: list[ReplicaHost],
        min_replicas: int = 3,  # Increased from 2 for better resilience
        replication_interval_seconds: int = 300,
        ssh_timeout: int = 30,
        scp_timeout: int = 120,
        external_backup_path: Path | None = None,  # External drive backup
    ):
        """Initialize the manifest replicator.

        Args:
            local_manifest_path: Path to local manifest DB
            replica_hosts: List of hosts to replicate to
            min_replicas: Minimum successful replicas before considering safe (default: 3)
            replication_interval_seconds: Minimum time between replications
            ssh_timeout: SSH connection timeout
            scp_timeout: SCP transfer timeout
            external_backup_path: Optional path to external drive for local backup
        """
        self.local_path = local_manifest_path
        self.replica_hosts = {h.name: h for h in replica_hosts}
        self.min_replicas = min_replicas
        self.replication_interval = replication_interval_seconds
        self.ssh_timeout = ssh_timeout
        self.scp_timeout = scp_timeout
        self.external_backup_path = external_backup_path

        self._status = ReplicationStatus(
            local_checksum="",
            local_mtime=0.0,
            local_size=0,
        )
        self._replication_lock = asyncio.Lock()
        self._last_external_backup = 0.0

    def _compute_checksum(self, path: Path) -> str:
        """Compute SHA256 checksum of a file."""
        return compute_file_checksum(path, chunk_size=LARGE_CHUNK_SIZE)

    def _backup_existing_local_manifest(self) -> Path | None:
        """Save a WAL-safe backup of ``self.local_path`` before replacing it.

        Falls back to a non-overwriting raw copy if ``self.local_path`` is too
        corrupt to open with SQLite so recovery can still proceed.
        """
        if not self.local_path.exists():
            return None
        base_bak = self.local_path.with_suffix(".db.bak")
        try:
            return backup_sqlite(self.local_path, base_bak)
        except (sqlite3.Error, OSError):
            candidate = base_bak
            counter = 1
            while candidate.exists():
                candidate = Path(f"{base_bak}_{counter}")
                counter += 1
            shutil.copy2(self.local_path, candidate)
            return candidate

    def _install_validated_local_manifest(self, staged_db: Path) -> None:
        """Atomically replace ``self.local_path`` with *staged_db* and drop stale sidecars."""
        self.local_path.parent.mkdir(parents=True, exist_ok=True)
        backup_path = self._backup_existing_local_manifest()
        if backup_path is not None:
            logger.info(f"Backed up existing manifest to {backup_path}")
        prepare_staged_file(staged_db, self.local_path)
        os.replace(str(staged_db), str(self.local_path))
        _remove_sqlite_sidecars(self.local_path)

    def _get_local_manifest_info(self) -> tuple[str, float, int]:
        """Get local manifest checksum, effective mtime, and logical byte size.

        Includes committed rows in a non-empty ``-wal`` sidecar so mtime and
        size compare like with like against standalone replicated snapshots.
        """
        if not self.local_path.exists():
            return "", 0.0, 0
        stat = self.local_path.stat()
        mtime = stat.st_mtime
        size = stat.st_size
        wal_path = Path(f"{self.local_path}-wal")
        try:
            wal_stat = wal_path.stat()
        except OSError:
            wal_stat = None

        if wal_stat is not None and wal_stat.st_size > 0:
            mtime = max(mtime, wal_stat.st_mtime)
            hasher = hashlib.sha256()
            hasher.update(self._compute_checksum(self.local_path).encode("ascii"))
            hasher.update(b":wal:")
            hasher.update(self._compute_checksum(wal_path).encode("ascii"))
            checksum = hasher.hexdigest()
            if stat.st_size > 0:
                try:
                    with closing(open_readonly_sqlite(self.local_path)) as conn:
                        page_count = conn.execute("PRAGMA page_count").fetchone()[0]
                        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
                        size = max(size, int(page_count) * int(page_size))
                except (sqlite3.Error, OSError):
                    pass
        else:
            checksum = self._compute_checksum(self.local_path)

        return checksum, mtime, size

    def _build_ssh_args(self, host: ReplicaHost) -> str:
        """Build SSH arguments string.

        Dec 30, 2025: Uses centralized SSH config for consistent timeouts.
        """
        if HAS_SSH_CONFIG and build_ssh_options:
            # Use centralized config - returns "ssh -o ..." string
            ssh_opts = build_ssh_options(
                key_path=None,  # Use default key
                port=host.ssh_port if host.ssh_port != 22 else None,
                include_keepalive=False,  # Use batch mode for replication
            )
            # Extract just the options part (remove "ssh " prefix)
            return ssh_opts.replace("ssh ", "") + " -o BatchMode=yes"
        else:
            # Fallback
            args = [
                f"-o ConnectTimeout={self.ssh_timeout}",
                "-o StrictHostKeyChecking=no",
                "-o BatchMode=yes",
            ]
            if host.ssh_port != 22:
                args.append(f"-p {host.ssh_port}")
            return " ".join(args)

    def _ssh_argv(self, host: ReplicaHost) -> list[str]:
        """Build argv prefix for invoking ssh without a local shell."""
        return ["ssh", *shlex.split(self._build_ssh_args(host)), f"{host.ssh_user}@{host.ssh_host}"]

    async def _replicate_to_host(self, host: ReplicaHost) -> bool:
        """Replicate manifest to a single host.

        Returns True on success.
        """
        if not host.enabled:
            return False

        if not self.local_path.exists():
            logger.warning(f"Local manifest does not exist: {self.local_path}")
            return False

        q_remote = quote_remote_path(host.remote_path)
        ssh_prefix = self._ssh_argv(host)

        # Create remote directory if needed (no local shell; quoted remote path)
        try:
            process = await asyncio.create_subprocess_exec(
                *ssh_prefix,
                f"mkdir -p -- $(dirname {q_remote})",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await communicate_or_kill(process, timeout=self.ssh_timeout)
        except (asyncio.TimeoutError, OSError) as e:
            logger.warning(f"Failed to create remote dir on {host.name}: {e}")
            return False

        # December 2025: Use rsync instead of SCP for bandwidth limiting support
        # Build rsync command with bandwidth limiting
        bwlimit_arg = ""
        if HAS_BANDWIDTH_CONFIG and get_node_bandwidth_kbs:
            try:
                bwlimit_kbs = get_node_bandwidth_kbs(host.name)
                if bwlimit_kbs > 0:
                    bwlimit_arg = f"--bwlimit={bwlimit_kbs}"
            except (KeyError, ValueError):
                pass

        # Dec 30, 2025: Use centralized SSH config for rsync
        if HAS_SSH_CONFIG and build_ssh_options:
            ssh_opts = build_ssh_options(
                key_path=None,  # Use default key
                port=host.ssh_port if host.ssh_port != 22 else None,
                include_keepalive=False,  # rsync has its own timeout
            )
        else:
            ssh_port_opt = f"-p {host.ssh_port}" if host.ssh_port != 22 else ""
            ssh_opts = f"ssh {ssh_port_opt} -o ConnectTimeout={self.ssh_timeout} -o StrictHostKeyChecking=no"
        try:
            with tempfile.TemporaryDirectory(
                dir=self.local_path.parent,
                prefix=".manifest-replicate-",
            ) as tmp_dir:
                staged_snapshot = Path(tmp_dir) / self.local_path.name
                source_mtime = _effective_sqlite_mtime(self.local_path)
                _snapshot_sqlite_to(self.local_path, staged_snapshot)
                os.utime(staged_snapshot, (source_mtime, source_mtime))
                rsync_argv = [
                    "rsync",
                    "-az",
                    "-s",
                    f"--timeout={self.ssh_timeout}",
                    *([bwlimit_arg] if bwlimit_arg else []),
                    "-e",
                    ssh_opts,
                    str(staged_snapshot),
                    f"{host.ssh_user}@{host.ssh_host}:{host.remote_path}",
                ]

                process = await asyncio.create_subprocess_exec(
                    *rsync_argv,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout, stderr = await communicate_or_kill(
                    process,
                    timeout=self.scp_timeout,
                )

                if process.returncode != 0:
                    logger.warning(f"Rsync to {host.name} failed: {stderr.decode()}")
                    return False

                # Verify checksum on remote against the exact snapshot that was shipped
                # (supports both Linux sha256sum and macOS shasum -a 256).
                local_checksum = self._compute_checksum(staged_snapshot)
                verify_remote_cmd = (
                    f"{{ sha256sum < {q_remote} || shasum -a 256 < {q_remote}; }} "
                    "2>/dev/null | cut -d' ' -f1"
                )

                process = await asyncio.create_subprocess_exec(
                    *ssh_prefix,
                    verify_remote_cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout, stderr = await communicate_or_kill(
                    process,
                    timeout=self.ssh_timeout,
                )

                remote_checksum = stdout.decode().strip()
                if remote_checksum != local_checksum:
                    logger.warning(f"Checksum mismatch on {host.name}: local={local_checksum[:16]}... remote={remote_checksum[:16]}...")
                    return False

                # Update host state
                host.last_replicated = time.time()
                host.last_checksum = local_checksum

                logger.info(f"Replicated manifest to {host.name} (checksum: {local_checksum[:16]}...)")
                return True

        except asyncio.TimeoutError:
            logger.warning(f"SCP to {host.name} timed out")
            return False
        except (OSError, sqlite3.Error, ValueError) as e:
            logger.warning(f"Replication to {host.name} failed: {e}")
            return False

    async def replicate_async(self, force: bool = False) -> int:
        """Replicate manifest to all replica hosts.

        Args:
            force: Force replication even if interval hasn't elapsed

        Returns:
            Number of successful replications
        """
        async with self._replication_lock:
            # Check if replication is needed
            if not force:
                elapsed = time.time() - self._status.last_replication_time
                if elapsed < self.replication_interval:
                    return 0

            # Check if manifest has changed
            local_checksum, local_mtime, local_size = self._get_local_manifest_info()
            if local_checksum == self._status.local_checksum and not force:
                return 0

            # Update local status
            self._status.local_checksum = local_checksum
            self._status.local_mtime = local_mtime
            self._status.local_size = local_size

            # Replicate to all hosts in parallel
            tasks = [
                self._replicate_to_host(host)
                for host in self.replica_hosts.values()
                if host.enabled
            ]

            if not tasks:
                logger.warning("No replica hosts configured")
                return 0

            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Count successes
            success_count = sum(
                1 for r in results
                if isinstance(r, bool) and r
            )

            # Update status
            self._status.last_replication_time = time.time()
            self._status.replication_count += 1

            for host in self.replica_hosts.values():
                self._status.replicas[host.name] = {
                    "last_replicated": host.last_replicated,
                    "last_checksum": host.last_checksum,
                    "enabled": host.enabled,
                }

            if success_count >= self.min_replicas:
                logger.info(f"Manifest replicated to {success_count}/{len(tasks)} hosts")
            else:
                logger.warning(f"Only {success_count}/{len(tasks)} replicas succeeded (min: {self.min_replicas})")

            # Also backup to external drive if configured
            if self.external_backup_path:
                await self._backup_to_external_drive()

            return success_count

    async def _backup_to_external_drive(self) -> bool:
        """Backup manifest to external drive for additional resilience.

        Returns True on success.
        """
        if not self.external_backup_path:
            return False

        if not self.local_path.exists():
            return False

        # Rate limit external backups to every 15 minutes
        now = time.time()
        if now - self._last_external_backup < 900:  # 15 minutes
            return True  # Consider it success, just skipped

        try:
            # Check if external drive is mounted
            external_dir = self.external_backup_path.parent
            if not external_dir.exists():
                logger.warning(f"External drive not mounted: {external_dir}")
                return False

            # Create backup directory if needed
            self.external_backup_path.parent.mkdir(parents=True, exist_ok=True)

            # Take a WAL-complete, integrity-checked standalone SQLite snapshot
            # with a non-overwriting timestamped name.
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            versioned_target = self.external_backup_path.with_suffix(f".{timestamp}.db")
            versioned_path = backup_sqlite(self.local_path, versioned_target)
            snapshot_checksum = self._compute_checksum(versioned_path)

            # Stage the "latest" backup in a sibling temp directory, verify its checksum,
            # fsync, preserve existing permissions, and atomically replace.
            with atomic_output_path(
                self.external_backup_path,
                temp_suffix=".latest-tmp",
                staging_prefix=f".{self.external_backup_path.name}.latest-",
            ) as tmp_latest:
                shutil.copy2(versioned_path, tmp_latest)
                copied_checksum = self._compute_checksum(tmp_latest)
                if copied_checksum != snapshot_checksum:
                    logger.warning("External backup checksum mismatch")
                    raise OSError("External backup checksum mismatch")
                prepare_staged_file(tmp_latest, self.external_backup_path)
            _remove_sqlite_sidecars(self.external_backup_path)

            self._last_external_backup = now

            # Clean up old versioned backups (keep last 10)
            backup_dir = self.external_backup_path.parent
            pattern = self.external_backup_path.stem + ".*.db"
            old_backups = sorted(backup_dir.glob(pattern), key=lambda p: p.stat().st_mtime)
            for old_backup in old_backups[:-10]:  # Keep last 10
                try:
                    old_backup.unlink()
                except OSError as e:
                    logger.debug(f"Could not remove old backup {old_backup.name}: {e}")

            logger.info(f"Backed up manifest to external drive: {self.external_backup_path}")
            return True

        except Exception as e:
            logger.warning(f"External backup failed: {e}")
            return False

    async def recover_from_external_drive(self) -> bool:
        """Recover manifest from external drive backup.

        Returns True on success.
        """
        if not self.external_backup_path or not self.external_backup_path.exists():
            return False

        try:
            # Verify the external backup is valid BEFORE touching local_path.
            with closing(open_readonly_sqlite(self.external_backup_path)) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM synced_games")
                count = cursor.fetchone()[0]

            # Ensure local directory exists, stage a standalone snapshot, and
            # atomically replace local_path with stale-sidecar cleanup.
            self.local_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                dir=self.local_path.parent,
                prefix=".manifest-recover-",
            ) as tmp_dir:
                staged_db = Path(tmp_dir) / self.local_path.name
                _snapshot_sqlite_to(self.external_backup_path, staged_db)
                self._install_validated_local_manifest(staged_db)

            logger.info(f"Recovered manifest from external drive with {count} synced games")
            return True

        except Exception as e:
            logger.warning(f"Recovery from external drive failed: {e}")
            return False

    async def _get_remote_manifest_info(self, host: ReplicaHost) -> tuple[str, float, int] | None:
        """Get remote manifest checksum, mtime, and size.

        Returns None if remote manifest doesn't exist or is inaccessible.
        """
        q_remote = quote_remote_path(host.remote_path)
        remote_cmd = (
            f"if [ -f {q_remote} ]; then "
            f"echo -n 'CHECKSUM:' && {{ sha256sum < {q_remote} || shasum -a 256 < {q_remote}; }} 2>/dev/null | cut -d' ' -f1; "
            f"echo -n 'MTIME:' && (stat -c %Y {q_remote} 2>/dev/null || stat -f %m {q_remote}); "
            f"echo -n 'SIZE:' && (stat -c %s {q_remote} 2>/dev/null || stat -f %z {q_remote}); "
            "else echo 'NOTFOUND'; fi"
        )

        try:
            process = await asyncio.create_subprocess_exec(
                *self._ssh_argv(host),
                remote_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _stderr = await communicate_or_kill(
                process,
                timeout=self.ssh_timeout,
            )

            output = stdout.decode().strip()
            if "NOTFOUND" in output:
                return None

            # Parse output
            checksum = ""
            mtime = 0.0
            size = 0

            for line in output.split('\n'):
                line = line.strip()
                if line.startswith("CHECKSUM:"):
                    checksum = line.replace("CHECKSUM:", "").strip()
                elif line.startswith("MTIME:"):
                    mtime = float(line.replace("MTIME:", "").strip())
                elif line.startswith("SIZE:"):
                    size = int(line.replace("SIZE:", "").strip())

            if checksum:
                return checksum, mtime, size

            return None

        except Exception as e:
            logger.debug(f"Failed to get manifest info from {host.name}: {e}")
            return None

    async def _recover_from_host(self, host: ReplicaHost) -> bool:
        """Recover manifest from a remote host.

        Returns True on success.
        """
        # December 2025: Use rsync instead of SCP for bandwidth limiting support
        bwlimit_arg = ""
        if HAS_BANDWIDTH_CONFIG and get_node_bandwidth_kbs:
            try:
                bwlimit_kbs = get_node_bandwidth_kbs(host.name)
                if bwlimit_kbs > 0:
                    bwlimit_arg = f"--bwlimit={bwlimit_kbs}"
            except (KeyError, ValueError):
                pass

        # Dec 30, 2025: Use centralized SSH config for rsync
        if HAS_SSH_CONFIG and build_ssh_options:
            ssh_opts = build_ssh_options(
                key_path=None,  # Use default key
                port=host.ssh_port if host.ssh_port != 22 else None,
                include_keepalive=False,  # rsync has its own timeout
            )
        else:
            ssh_port_opt = f"-p {host.ssh_port}" if host.ssh_port != 22 else ""
            ssh_opts = f"ssh {ssh_port_opt} -o ConnectTimeout={self.ssh_timeout} -o StrictHostKeyChecking=no"

        try:
            # Ensure local directory exists and stage rsync into a sibling temp
            # directory so failed/corrupt transfers never touch self.local_path.
            self.local_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                dir=self.local_path.parent,
                prefix=".manifest-recover-",
            ) as tmp_dir:
                staged_db = Path(tmp_dir) / self.local_path.name
                rsync_argv = [
                    "rsync",
                    "-az",
                    "-s",
                    f"--timeout={self.ssh_timeout}",
                    *([bwlimit_arg] if bwlimit_arg else []),
                    "-e",
                    ssh_opts,
                    f"{host.ssh_user}@{host.ssh_host}:{host.remote_path}",
                    str(staged_db),
                ]

                process = await asyncio.create_subprocess_exec(
                    *rsync_argv,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                _stdout, stderr = await communicate_or_kill(
                    process,
                    timeout=self.scp_timeout,
                )

                if process.returncode != 0:
                    logger.warning(f"Recovery from {host.name} failed: {stderr.decode()}")
                    return False

                # Verify the staged DB is valid BEFORE touching local_path.
                with closing(open_readonly_sqlite(staged_db)) as conn:
                    cursor = conn.cursor()
                    check = cursor.execute("PRAGMA quick_check").fetchall()
                    if check != [("ok",)]:
                        raise sqlite3.DatabaseError(f"Integrity check failed: {check}")
                    cursor.execute("SELECT COUNT(*) FROM synced_games")
                    count = cursor.fetchone()[0]

                self._install_validated_local_manifest(staged_db)
                logger.info(f"Recovered manifest from {host.name} with {count} synced games")
                return True

        except Exception as e:
            logger.warning(f"Recovery from {host.name} failed: {e}")
            return False

    async def recover_if_needed(self) -> bool:
        """Recover manifest from replicas if local is missing or stale.

        Checks all replicas and recovers from the one with the most recent data.

        Returns True if recovery was performed successfully.
        """
        local_checksum, local_mtime, local_size = self._get_local_manifest_info()

        # If local exists and has data, check if replicas have newer versions
        local_game_count = 0
        if self.local_path.exists():
            try:
                with closing(
                    open_readonly_sqlite(self.local_path, recover_hot_journal=True)
                ) as conn:
                    cursor = conn.cursor()
                    cursor.execute("SELECT COUNT(*) FROM synced_games")
                    local_game_count = cursor.fetchone()[0]
                    page_count = cursor.execute("PRAGMA page_count").fetchone()[0]
                    page_size = cursor.execute("PRAGMA page_size").fetchone()[0]
                    local_size = max(local_size, int(page_count) * int(page_size))
            except (sqlite3.DatabaseError, OSError):
                local_game_count = 0

        # Get info from all replicas
        replica_infos: list[tuple[ReplicaHost, str, float, int]] = []

        tasks = [
            self._get_remote_manifest_info(host)
            for host in self.replica_hosts.values()
            if host.enabled
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        for host, result in zip(
            [h for h in self.replica_hosts.values() if h.enabled],
            results, strict=False,
        ):
            if isinstance(result, tuple) and len(result) == 3:
                checksum, mtime, size = result
                replica_infos.append((host, checksum, mtime, size))
                logger.debug(f"Replica {host.name}: mtime={mtime}, size={size}")

        if not replica_infos:
            logger.info("No replica manifests available")
            return False

        # Find the most recent replica (by mtime)
        best_replica = max(replica_infos, key=lambda x: x[2])
        best_host, best_checksum, best_mtime, best_size = best_replica

        # Decide if we need to recover
        should_recover = False
        reason = ""

        if not self.local_path.exists():
            should_recover = True
            reason = "local manifest missing"
        elif local_game_count == 0:
            should_recover = True
            reason = "local manifest empty"
        elif best_mtime > local_mtime + 60:  # 60s tolerance
            should_recover = True
            reason = f"replica {best_host.name} is newer (replica: {best_mtime}, local: {local_mtime})"
        elif best_checksum != local_checksum:
            # Check if replica has more data by size (crude heuristic)
            if best_size > local_size * 1.1:  # 10% larger
                should_recover = True
                reason = f"replica {best_host.name} has more data (replica: {best_size}, local: {local_size})"

        if not should_recover:
            logger.info("Local manifest is up-to-date, no recovery needed")
            return False

        logger.info(f"Recovering manifest: {reason}")
        success = await self._recover_from_host(best_host)

        if success:
            # Update local status
            self._status.local_checksum = best_checksum
            self._status.local_mtime = best_mtime
            self._status.local_size = best_size

        return success

    def get_status(self) -> dict[str, Any]:
        """Get replication status."""
        local_checksum, local_mtime, local_size = self._get_local_manifest_info()

        return {
            "local_checksum": local_checksum[:16] + "..." if local_checksum else "",
            "local_mtime": local_mtime,
            "local_size": local_size,
            "last_replication_time": self._status.last_replication_time,
            "replication_count": self._status.replication_count,
            "replicas": {
                name: {
                    "last_replicated": host.last_replicated,
                    "last_checksum": host.last_checksum[:16] + "..." if host.last_checksum else "",
                    "enabled": host.enabled,
                }
                for name, host in self.replica_hosts.items()
            },
            "healthy": len([
                h for h in self.replica_hosts.values()
                if h.last_replicated > time.time() - self.replication_interval * 2
            ]) >= self.min_replicas,
        }


def create_replicator_from_config(
    manifest_path: Path,
    hosts_config_path: Path,
    min_replicas: int = 3,  # Increased from 2 for better resilience
    external_backup_path: Path | None = None,
) -> ManifestReplicator:
    """Create a ManifestReplicator from configuration files.

    Args:
        manifest_path: Path to local manifest DB
        hosts_config_path: Path to distributed_hosts.yaml (legacy remote_hosts.yaml supported)
        min_replicas: Minimum replicas required for safety (default: 3)
        external_backup_path: Optional path for external drive backup

    Returns:
        Configured ManifestReplicator instance
    """
    replica_hosts = []
    hosts_data = safe_load_yaml(hosts_config_path, default={}, log_errors=True)

    if "hosts" in hosts_data:
        for name, host_data in hosts_data.get("hosts", {}).items():
            if not host_data.get("p2p_enabled", True):
                continue
            status = str(host_data.get("status", "")).lower()
            if status in {"terminated", "offline", "suspended", "archived"}:
                continue
            role = host_data.get("role", "")
            if "training" in role.lower() and "selfplay" not in role.lower():
                continue

            ringrift_path = host_data.get("ringrift_path", "~/ringrift/ai-service").rstrip("/")
            default_manifest = f"{ringrift_path}/data/data_manifest.db"
            ssh_host = host_data.get("tailscale_ip") or host_data.get("ssh_host", "")
            if not ssh_host:
                continue

            replica_hosts.append(ReplicaHost(
                name=name,
                ssh_host=ssh_host,
                ssh_user=host_data.get("ssh_user", "ubuntu"),
                ssh_port=host_data.get("ssh_port", 22),
                remote_path=host_data.get("data_manifest_path", default_manifest),
            ))
    else:
        # Legacy remote_hosts.yaml schema
        for name, host_data in hosts_data.get("standard_hosts", {}).items():
            role = host_data.get("role", "")
            if "training" in role.lower() and "selfplay" not in role.lower():
                continue

            replica_hosts.append(ReplicaHost(
                name=name,
                ssh_host=host_data.get("ssh_host", ""),
                ssh_user=host_data.get("ssh_user", "ubuntu"),
                ssh_port=host_data.get("ssh_port", 22),
                remote_path=host_data.get(
                    "data_manifest_path",
                    "~/ringrift/ai-service/data/data_manifest.db"
                ),
            ))

    # Limit to first N hosts to avoid excessive replication
    replica_hosts = replica_hosts[:5]

    # Default external backup path if on macOS with external drive
    if external_backup_path is None:
        default_external = Path("/Volumes/RingRift-Data/selfplay_repository/manifest_backup/data_manifest.db")
        if default_external.parent.parent.exists():  # Check if drive is mounted
            external_backup_path = default_external

    return ManifestReplicator(
        local_manifest_path=manifest_path,
        replica_hosts=replica_hosts,
        min_replicas=min_replicas,
        external_backup_path=external_backup_path,
    )
