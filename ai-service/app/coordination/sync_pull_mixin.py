"""PULL strategy operations mixin for AutoSyncDaemon.

December 2025: Extracted from auto_sync_daemon.py as part of mixin-based refactoring.
December 2025: Updated to inherit from SyncMixinBase for common functionality.

This mixin provides:
- Pull-based sync from cluster nodes to coordinator
- Remote database listing and discovery
- Rsync-based pull operations with checksum verification
- Database merging into canonical databases
"""

from __future__ import annotations

import asyncio
import logging
import re
import socket
import time
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from app.coordination.canonical_schema import import_version
from app.coordination.pulled_databases import (
    check_kept,
    delete_pulled,
    keep_pulled,
    kept_databases,
    merge_pulled,
    set_aside,
)
from app.coordination.sync_mixin_base import SyncMixinBase
from app.coordination.event_emission_helpers import safe_emit_event
from app.config.coordination_defaults import build_ssh_options, build_ssh_options_list
from app.utils.file_names import PULLED_FOLDER, SAFE_FILE_NAME
from app.utils.remote_database import quote_remote_path

# Threshold for using ResilientTransfer vs simple rsync
LARGE_FILE_THRESHOLD_BYTES = 50_000_000  # 50MB
# How often to try again to merge a kept copy that hasn't changed, before a restart
MAX_KEPT_MERGE_ATTEMPTS = 3
KEPT_CHECK_TIMEOUT_SECONDS = 600.0
_REMOTE_STAT_RE = re.compile(r"(\d+) (\d+(?:\.\d+)?)")

if TYPE_CHECKING:
    from app.coordination.sync_strategies import SyncStats
    from app.distributed.circuit_breaker import CircuitBreaker

logger = logging.getLogger(__name__)


async def _run_command(cmd: list[str], timeout: float) -> tuple[int | None, bytes, bytes]:
    """Run a command with a timeout, stopping it if it runs out of time or is cancelled."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except BaseException:  # Also if cancelled, or it would run on beside the fallback
        with suppress(ProcessLookupError):
            proc.kill()
        with suppress(OSError):
            await proc.wait()
        raise
    return proc.returncode, stdout, stderr


def _canonical_version(path: Path) -> tuple[int, ...] | None:
    """Return import_version(path), or None if the canonical file is missing or unreadable."""
    try:
        return import_version(path)
    except OSError:
        return None


def _parse_remote_listing(output: str) -> dict[str, tuple[str, str, str, str] | None]:
    """Parse paths and optional (db_size, db_mtime, wal_size, wal_mtime) stamps from listing output."""
    versions: dict[str, tuple[str, str, str, str] | None] = {}
    for line in output.splitlines():
        parts = line.split("\t")
        path = parts[0].strip().replace("//", "/").removeprefix("./")
        if not path.endswith(".db") or Path(path).name.startswith("."):
            continue
        version: tuple[str, str, str, str] | None = None
        if len(parts) == 3:
            db_match = _REMOTE_STAT_RE.fullmatch(parts[1].strip())
            wal_match = _REMOTE_STAT_RE.fullmatch(parts[2].strip())
            if db_match and wal_match:
                db_size, db_mtime = db_match.groups()
                wal_size, wal_mtime = wal_match.groups()
                if wal_size == "0":
                    wal_mtime = "0"  # An empty -wal holds no games
                version = (db_size, db_mtime, wal_size, wal_mtime)
        versions[path] = version
    return versions


class SyncPullMixin(SyncMixinBase):
    """Mixin providing PULL strategy operations for AutoSyncDaemon.

    Inherits from SyncMixinBase for common error handling and logging utilities.

    The PULL strategy is used for coordinator recovery - pulling data FROM
    cluster nodes TO the coordinator, which is the reverse of normal sync.
    """

    # Note: All common attributes (node_id, _stats, _circuit_breaker) are
    # inherited from SyncMixinBase

    async def _pull_from_cluster_nodes(self) -> int:
        """Pull data FROM cluster nodes TO coordinator (reverse sync).

        December 2025: Implements PULL strategy for coordinator recovery.
        This is the inverse of normal sync - coordinator pulls data from
        generating nodes rather than pushing to receivers.

        Used for:
        - Coordinator data recovery after restart
        - Backfilling missing data from cluster
        - Consolidating distributed game databases

        Returns:
            Number of games pulled and validated.
        """
        # Only coordinators should use PULL strategy
        # Check env.is_coordinator from centralized config
        try:
            from app.config.env import env
            is_coordinator = env.is_coordinator
        except ImportError:
            # Fallback to checking hostname
            is_coordinator = "mac-studio" in socket.gethostname().lower() or "coordinator" in socket.gethostname().lower()

        if not is_coordinator:
            logger.debug("[AutoSyncDaemon] PULL strategy requires coordinator role")
            return 0

        # Get sync sources from SyncRouter
        try:
            from app.coordination.sync_router import get_sync_router, DataType

            sync_router = get_sync_router()
            if not sync_router:
                logger.warning("[AutoSyncDaemon] SyncRouter not available for PULL")
                return 0

            # Refresh node capabilities before routing
            sync_router.refresh_from_cluster_config()

            sources = sync_router.get_sync_sources(
                data_type=DataType.GAME,
                target_node=self.node_id,
                max_sources=5,  # Limit to top 5 sources per cycle
            )

            if not sources:
                logger.debug("[AutoSyncDaemon] No sync sources available for PULL")
                return 0

            logger.info(
                f"[AutoSyncDaemon] PULL: Found {len(sources)} sources: "
                f"{[s.node_id for s in sources]}"
            )

        except ImportError as e:
            logger.warning(f"[AutoSyncDaemon] SyncRouter import failed: {e}")
            return 0

        # Pull from each source
        total_pulled = 0
        for source in sources:
            try:
                pulled = await self._pull_from_node(source.node_id)
                total_pulled += pulled
                if pulled > 0:
                    logger.info(
                        f"[AutoSyncDaemon] Pulled {pulled} games from {source.node_id}"
                    )
            except Exception as e:
                logger.warning(
                    f"[AutoSyncDaemon] Failed to pull from {source.node_id}: {e}"
                )
                # Record failure for circuit breaker
                if self._circuit_breaker:
                    self._circuit_breaker.record_failure(source.node_id)

        # Update stats
        # Dec 28, 2025: Fixed sync_cycles -> syncs_completed (correct field name)
        # January 2026: Use _sync_stats (SyncStats) not _stats (HandlerStats) for HandlerBase migration
        self._sync_stats.syncs_completed += 1
        self._sync_stats.games_synced += total_pulled

        # Emit sync completion event
        if total_pulled > 0:
            await self._emit_pull_sync_completed(total_pulled, len(sources))

        return total_pulled

    def _find_problem_in_kept(self, kept: Path) -> str | None:
        """Check a kept copy as a fresh pull is checked, but always completely, as it may have no checksum."""
        from app.coordination.sync_integrity import check_sqlite_integrity

        # First, as it doesn't open an empty database, which would delete its -wal file
        is_intact, errors = check_sqlite_integrity(kept, timeout_seconds=KEPT_CHECK_TIMEOUT_SECONDS)
        if not is_intact:
            return "; ".join(errors)
        is_valid, message = self._validate_database_completeness(kept)
        return None if is_valid else message

    async def _merge_kept_databases(self, source_node: str, node_dir: Path, games_dir: Path) -> int:
        """Try again to merge the copies of a node's databases that were kept earlier."""
        attempts: dict[Path, tuple[tuple[int, ...], int]] = self.__dict__.setdefault("_kept_merge_attempts", {})
        merged_games = 0
        for kept in kept_databases(node_dir):
            version = import_version(kept)
            tried_version, tries = attempts.get(kept, (version, 0))
            if tried_version != version:
                tries = 0
            if tries >= MAX_KEPT_MERGE_ATTEMPTS:
                continue
            # An interrupted download is among them, and no pull has checked that one
            problem = await asyncio.to_thread(self._find_problem_in_kept, kept)
            if problem:
                logger.warning(f"[AutoSyncDaemon] Not merging {kept}: {problem}")
                complete = False
            else:
                merged, complete = await self._merge_into_canonical(kept, source_node, games_dir=games_dir)
                merged_games += merged
            if complete:
                delete_pulled(kept)
                attempts.pop(kept, None)
            else:
                attempts[kept] = (version, tries + 1)
                logger.warning(
                    f"[AutoSyncDaemon] {kept} still has games that aren't merged "
                    f"(attempt {tries + 1} of {MAX_KEPT_MERGE_ATTEMPTS}). It stays there"
                )
        return merged_games

    async def _pull_from_node(
        self, source_node: str, base_dir: Path | None = None
    ) -> int:
        """Pull game databases from a specific cluster node.

        Args:
            source_node: Node ID to pull from
            base_dir: Optional repository ai-service root override (for tests)

        Returns:
            Number of games that canonical DBs didn't have before.
        """
        from app.coordination.sync_integrity import IntegrityStatus, check_sqlite_integrity

        # Its name becomes a folder below
        if not SAFE_FILE_NAME.fullmatch(source_node):
            logger.warning(f"[AutoSyncDaemon] Not pulling from node with unsafe name: {source_node!r}")
            return 0

        # Each node has its own folder, as many nodes use the same database names
        resolved_base = base_dir if base_dir is not None else Path(__file__).resolve().parent.parent.parent
        games_dir = resolved_base / "data" / "games"
        node_dir = games_dir / PULLED_FOLDER / source_node

        # First, as the node may be gone by now
        games_pulled = 0
        for kept_dir in (node_dir, *sorted(node_dir.glob("synced/*"))):
            games_pulled += await self._merge_kept_databases(source_node, kept_dir, games_dir)

        # Get node SSH config
        try:
            from app.config.cluster_config import get_cluster_nodes

            nodes = get_cluster_nodes()
            node = nodes.get(source_node)
            if not node:
                logger.warning(f"[AutoSyncDaemon] Node {source_node} not found in config")
                return games_pulled

            # Get SSH connection info
            ssh_host = node.best_ip
            ssh_user = node.ssh_user or "ubuntu"
            ssh_key = node.ssh_key or "~/.ssh/id_cluster"

            if not ssh_host:
                logger.warning(f"[AutoSyncDaemon] No SSH host for {source_node}")
                return games_pulled

        except ImportError as e:
            logger.warning(f"[AutoSyncDaemon] cluster_config import failed: {e}")
            return games_pulled

        import os
        ssh_key = os.path.expanduser(ssh_key)

        # List remote databases (with size and mtime of each .db and -wal read before any download)
        remote_games_path = self._get_remote_games_path(source_node)
        listed_versions = self.__dict__.setdefault("_listed_remote_versions", {})
        listed_versions.pop((ssh_host, remote_games_path), None)
        remote_dbs = await self._list_remote_databases(
            ssh_host, ssh_user, ssh_key, remote_games_path
        )
        remote_versions = listed_versions.pop((ssh_host, remote_games_path), {})

        if not remote_dbs:
            logger.debug(f"[AutoSyncDaemon] No databases found on {source_node}")
            return games_pulled

        logger.debug(
            f"[AutoSyncDaemon] Found {len(remote_dbs)} databases on {source_node}"
        )

        merged_versions: dict[
            tuple[str, str, Path], tuple[tuple[str, str, str, str], Path, tuple[int, ...]]
        ] = self.__dict__.setdefault("_merged_remote_versions", {})

        for remote_path in remote_dbs:
            try:
                *folders, remote_db = remote_path.split("/")
                is_known = not folders or (len(folders) == 2 and folders[0] == "synced")
                if not is_known or not all(map(SAFE_FILE_NAME.fullmatch, (*folders, remote_db))):
                    logger.warning(
                        f"[AutoSyncDaemon] Skipping unsafe remote database name from {source_node}: {remote_path!r}"
                    )
                    continue

                # synced/<sender>/x.db stays in a folder of its own here too
                local_dir = node_dir.joinpath(*folders)
                incoming_dir = local_dir / "incoming"

                remote_version = remote_versions.get(remote_path)
                merge_key = (source_node, remote_path, games_dir)
                seen = merged_versions.get(merge_key)
                if seen is not None and not (incoming_dir / remote_db).exists():
                    seen_remote, canonical_path, seen_canonical = seen
                    if (
                        remote_version is not None
                        and remote_version == seen_remote
                        and _canonical_version(canonical_path) == seen_canonical
                    ):
                        continue
                    merged_versions.pop(merge_key, None)

                incoming_dir.mkdir(parents=True, exist_ok=True)

                # If this name can't be kept now, each round would only add a copy
                await asyncio.to_thread(check_kept, local_dir / remote_db)

                # Left by a pull that was interrupted. The next one would replace it
                if (incoming_dir / remote_db).exists():
                    aside = await asyncio.to_thread(set_aside, incoming_dir / remote_db, local_dir)
                    logger.warning(f"[AutoSyncDaemon] An earlier pull was interrupted. Its file is now {aside}")
                    # That may have been the last one allowed, see above
                    await asyncio.to_thread(check_kept, local_dir / remote_db)

                # Pull database (December 2025: pass source_node for ResilientTransfer)
                local_path = await self._rsync_pull(
                    ssh_host, ssh_user, ssh_key,
                    "/".join((remote_games_path, *folders)), remote_db, incoming_dir,
                    source_node=source_node,
                )

                if not local_path or not local_path.exists():
                    # This pull started without a file here, so what is left is part of a download
                    delete_pulled(incoming_dir / remote_db)
                    continue

                # Validate completeness
                is_valid, msg = self._validate_database_completeness(local_path)
                if not is_valid:
                    logger.warning(
                        f"[AutoSyncDaemon] Skipping {remote_db} from {source_node}: {msg}"
                    )
                    delete_pulled(local_path)
                    continue

                # Check integrity with adaptive timeout for large databases
                # Dec 29, 2025: Use fast check for DBs >100MB to prevent timeouts
                db_size_mb = local_path.stat().st_size / (1024 * 1024)
                use_fast = db_size_mb > 100  # Fast check for DBs > 100MB
                integrity = check_sqlite_integrity(
                    local_path,
                    use_fast_check=use_fast,
                    timeout_seconds=15.0 if use_fast else 30.0,
                )
                if integrity.status == IntegrityStatus.NOT_CHECKED:
                    kept = await asyncio.to_thread(keep_pulled, local_path, local_dir)
                    logger.warning(
                        f"[AutoSyncDaemon] {remote_db} from {source_node} couldn't be checked, "
                        f"so it isn't merged yet: {integrity[1]}. It is kept as {kept}"
                    )
                    continue
                if not integrity[0]:
                    logger.warning(
                        f"[AutoSyncDaemon] {remote_db} from {source_node} failed integrity: {integrity[1]}"
                    )
                    delete_pulled(local_path)
                    continue

                # Delete the pulled copy only if canonical has every game of it
                merged, complete = await self._merge_into_canonical(local_path, source_node, games_dir=games_dir)
                games_pulled += merged
                if complete:
                    delete_pulled(local_path)
                    canonical_path = games_dir / self._get_canonical_name(remote_db)
                    canonical_ver = _canonical_version(canonical_path)
                    if remote_version is not None and canonical_ver is not None:
                        merged_versions[merge_key] = (remote_version, canonical_path, canonical_ver)
                else:
                    merged_versions.pop(merge_key, None)
                    kept = await asyncio.to_thread(keep_pulled, local_path, local_dir)
                    logger.warning(f"[AutoSyncDaemon] Kept the copy of {remote_db} from {source_node}: {kept}")

            except Exception as e:
                logger.warning(
                    f"[AutoSyncDaemon] Error pulling {remote_path} from {source_node}: {e}"
                )

        return games_pulled

    async def _list_remote_databases(
        self,
        ssh_host: str,
        ssh_user: str,
        ssh_key: str,
        remote_path: str,
    ) -> list[str]:
        """List a node's own databases, and those that rented nodes sent there.

        Returns:
            Their paths below remote_path: x.db, or synced/<sender>/x.db.
        """
        # Dec 30, 2025: Use centralized SSH config for consistent timeouts
        cmd = build_ssh_options_list(
            key_path=ssh_key,
            include_keepalive=False,  # Quick listing, no keepalive needed
        )
        remote_dir = quote_remote_path(remote_path)
        cmd.extend([
            f"{ssh_user}@{ssh_host}",
            f"cd {remote_dir} && {{ "
            "st() { stat -c'%s %.Y' \"$1\" 2>/dev/null || stat -f'%z %Fm' \"$1\" 2>/dev/null || stat -c'%s %Y' \"$1\" 2>/dev/null; }; "
            "{ find . -mindepth 1 -maxdepth 1 -name '*.db'; "
            "find synced/ -mindepth 2 -maxdepth 2 -name '*.db'; } 2>/dev/null | "
            "while IFS= read -r p; do "
            "w='0 0'; [ -e \"$p-wal\" ] && w=$(st \"$p-wal\"); "
            "printf '%s\\t%s\\t%s\\n' \"$p\" \"$(st \"$p\")\" \"$w\"; "
            "done; }",
        ])

        try:
            _, stdout, _ = await _run_command(cmd, 30.0)

            output = stdout.decode().strip()
            if not output:
                return []

            versions = _parse_remote_listing(output)
            if isinstance(getattr(self, "__dict__", None), dict):
                self.__dict__.setdefault("_listed_remote_versions", {})[(ssh_host, remote_path)] = versions
            return sorted(versions)

        except asyncio.TimeoutError:
            logger.warning(f"[AutoSyncDaemon] Timeout listing databases on {ssh_host}")
            return []
        except Exception as e:
            logger.debug(f"[AutoSyncDaemon] Error listing remote dbs: {e}")
            return []

    async def _resilient_pull(
        self,
        source_node: str,
        remote_path: str,
        db_name: str,
        local_dir: Path,
    ) -> Path | None:
        """Pull a file using ResilientTransfer for reliability.

        December 2025: Uses BitTorrent/aria2 for large files with piece-level
        verification. Falls back to rsync/base64/chunked for smaller files or
        when preferred transports are unavailable.

        Args:
            source_node: Node ID (matches distributed_hosts.yaml)
            remote_path: Remote directory path
            db_name: Database filename
            local_dir: Local directory to save to

        Returns:
            Local path to the pulled file, or None if failed.
        """
        try:
            from app.distributed.resilient_transfer import (
                ResilientTransfer,
                TransferRequest,
            )
        except ImportError:
            logger.debug("[AutoSyncDaemon] resilient_transfer not available, falling back to rsync")
            return None

        local_path = local_dir / db_name
        remote_file = f"{remote_path}/{db_name}"

        try:
            transfer = ResilientTransfer(
                prefer_bittorrent=True,
                verify_all=True,
                quarantine_on_failure=True,
            )

            request = TransferRequest(
                source_node=source_node,
                source_path=remote_file,
                target_path=local_path,
                file_type="db",  # SQLite validation
                priority="high",
            )

            result = await transfer.transfer(request)

            if result.success and result.verification_passed:
                logger.info(
                    f"[AutoSyncDaemon] Resilient pull succeeded: {db_name} via {result.transport_used} "
                    f"({result.bytes_transferred / 1024 / 1024:.1f}MB)"
                )
                self._sync_stats.databases_verified += 1
                return local_path
            else:
                logger.warning(
                    f"[AutoSyncDaemon] Resilient pull failed for {db_name}: {result.error}"
                )
                self._sync_stats.databases_verification_failed += 1
                return None

        except Exception as e:
            logger.warning(f"[AutoSyncDaemon] Resilient pull error for {db_name}: {e}")
            return None

    async def _rsync_pull(
        self,
        ssh_host: str,
        ssh_user: str,
        ssh_key: str,
        remote_path: str,
        db_name: str,
        local_dir: Path,
        verify_checksum: bool = True,
        source_node: str | None = None,
    ) -> Path | None:
        """Pull a single database file from a remote node.

        December 2025: Added checksum verification after pull.
        December 2025: Uses ResilientTransfer for large files (>50MB).

        Args:
            ssh_host: Remote host IP/hostname
            ssh_user: SSH username
            ssh_key: Path to SSH private key
            remote_path: Remote directory path
            db_name: Database filename
            local_dir: Local directory to save to
            verify_checksum: If True, verify checksum after pull (default: True)
            source_node: Node ID for ResilientTransfer (optional)

        Returns:
            Local path to the pulled file, or None if failed.
        """
        # The remote node chose this name. Checked here, before any transfer method,
        # because all of them put it into a remote command and a local path.
        if not SAFE_FILE_NAME.fullmatch(db_name):
            logger.warning(
                f"[AutoSyncDaemon] Not pulling file with unsafe name from {ssh_host}: {db_name!r}"
            )
            return None

        # Check if file is large enough to warrant ResilientTransfer
        if source_node:
            try:
                # Try to get remote file size
                # Dec 30, 2025: Use centralized SSH config for consistent timeouts
                size_cmd = build_ssh_options_list(
                    key_path=ssh_key,
                    include_keepalive=False,  # Quick size check, no keepalive needed
                )
                quoted_remote = quote_remote_path(f"{remote_path}/{db_name}")
                size_cmd.extend([
                    f"{ssh_user}@{ssh_host}",
                    f"stat -c%s {quoted_remote} 2>/dev/null || stat -f%z {quoted_remote} 2>/dev/null || echo 0",
                ])
                _, stdout, _ = await _run_command(size_cmd, 15.0)
                remote_size = int(stdout.decode().strip() or "0")

                if remote_size >= LARGE_FILE_THRESHOLD_BYTES:
                    logger.info(
                        f"[AutoSyncDaemon] Large file detected ({remote_size / 1024 / 1024:.1f}MB), "
                        f"using ResilientTransfer for {db_name}"
                    )
                    result = await self._resilient_pull(
                        source_node=source_node,
                        remote_path=remote_path,
                        db_name=db_name,
                        local_dir=local_dir,
                    )
                    if result:
                        return result
                    # Fall through to rsync if resilient pull fails
                    logger.info("[AutoSyncDaemon] Falling back to rsync after resilient pull failure")

            except Exception as e:
                logger.debug(f"[AutoSyncDaemon] Could not check remote size, using rsync: {e}")

        local_path = local_dir / db_name

        # Feb 2026: Memory-aware transfer - try aria2/HTTP if memory is high
        try:
            from app.coordination.rsync_command_builder import should_use_rsync, aria2_pull_file
            # The address below is of a file directly in the games folder
            if not should_use_rsync() and Path(remote_path).parent.name != "synced":
                http_url = f"http://{ssh_host}:8766/games/{db_name}"
                logger.info(
                    f"[AutoSyncDaemon] Memory-aware: using aria2 for {db_name} from {ssh_host}"
                )
                success, _bytes_dl, error = await aria2_pull_file(
                    http_url=http_url,
                    local_path=local_dir,
                    filename=db_name,
                )
                if success and (local_dir / db_name).exists():
                    return local_dir / db_name
                logger.info(f"[AutoSyncDaemon] aria2 fallback failed ({error}), using rsync")
        except ImportError:
            pass

        remote_full = f"{ssh_user}@{ssh_host}:{remote_path}/{db_name}"

        # Dec 30, 2025: Use centralized SSH config for rsync
        ssh_options = build_ssh_options(
            key_path=ssh_key,
            include_keepalive=False,  # rsync has its own timeout
        )
        cmd = [
            "rsync",
            "-az",
            "--timeout=60",
            "-e", ssh_options,
            remote_full,
            str(local_path),
        ]

        try:
            returncode, _, stderr = await _run_command(cmd, 120.0)

            if returncode == 0 and local_path.exists():
                # December 2025: Checksum verification after pull
                if verify_checksum:
                    try:
                        from app.coordination.sync_integrity import verify_sync_checksum

                        remote_file_path = f"{remote_path}/{db_name}"

                        async def verify() -> tuple[bool | None, str]:
                            """Compare the copy with its source. None if a checksum is missing."""
                            result = await verify_sync_checksum(
                                source_path=str(local_path),
                                dest_path=remote_file_path,
                                ssh_host=ssh_host,
                                ssh_user=ssh_user,
                                ssh_key=ssh_key,
                            )
                            return None if result.is_not_checked else result[0], result[1]

                        checksum_ok, error = await verify()
                        if checksum_ok is False:
                            logger.error(
                                f"[AutoSyncDaemon] Checksum mismatch after pull for {db_name} "
                                f"from {ssh_host}: {error}"
                            )
                            # Delete corrupted file and retry once
                            local_path.unlink(missing_ok=True)

                            # Retry the pull
                            try:
                                retry_rc, _, _ = await _run_command(cmd, 120.0)
                            except asyncio.TimeoutError:
                                local_path.unlink(missing_ok=True)
                                self._sync_stats.databases_verification_failed += 1
                                return None

                            if retry_rc != 0 or not local_path.exists():
                                local_path.unlink(missing_ok=True)
                                self._sync_stats.databases_verification_failed += 1
                                return None

                            checksum_ok, error = await verify()
                            if checksum_ok is False:
                                logger.error(
                                    f"[AutoSyncDaemon] Checksum still mismatched after "
                                    f"retry for {db_name}: {error}"
                                )
                                local_path.unlink(missing_ok=True)
                                self._sync_stats.databases_verification_failed += 1
                                return None

                        if checksum_ok:
                            self._sync_stats.databases_verified += 1
                            logger.debug(f"[AutoSyncDaemon] Pull checksum verified: {db_name}")
                        else:
                            # rsync finished, and the content is still checked before a merge
                            logger.warning(
                                f"[AutoSyncDaemon] Pull of {db_name} from {ssh_host} not verified: {error}"
                            )

                    except ImportError:
                        logger.debug("[AutoSyncDaemon] sync_integrity not available, skipping verification")
                    except Exception as e:
                        logger.warning(f"[AutoSyncDaemon] Checksum verification error: {e}")
                        # Don't fail the pull if verification fails - just log it

                return local_path
            else:
                if stderr:
                    logger.debug(f"[AutoSyncDaemon] Rsync pull error: {stderr.decode()}")
                return None

        except asyncio.TimeoutError:
            logger.warning(f"[AutoSyncDaemon] Rsync pull timeout for {db_name}, trying fallback")
            # December 2025: Use robust_pull fallback on timeout
            fallback_path = await self._robust_pull_fallback(
                ssh_host, ssh_user, ssh_key, remote_path, db_name, local_dir
            )
            return fallback_path
        except Exception as e:
            logger.warning(f"[AutoSyncDaemon] Rsync pull error: {e}, trying fallback")
            # December 2025: Use robust_pull fallback on error
            fallback_path = await self._robust_pull_fallback(
                ssh_host, ssh_user, ssh_key, remote_path, db_name, local_dir
            )
            return fallback_path

    async def _robust_pull_fallback(
        self,
        ssh_host: str,
        ssh_user: str,
        ssh_key: str,
        remote_path: str,
        db_name: str,
        local_dir: Path,
    ) -> Path | None:
        """Fallback to robust_pull when rsync fails.

        December 2025: Added for improved sync reliability.
        Uses multi-transport fallback: rsync → scp → base64 → http

        Args:
            ssh_host: Remote host IP/hostname
            ssh_user: SSH username
            ssh_key: Path to SSH private key
            remote_path: Remote directory path
            db_name: Database filename
            local_dir: Local directory to save to

        Returns:
            Local path to the pulled file, or None if failed.
        """
        try:
            from scripts.lib.transfer import robust_pull, TransferConfig

            config = TransferConfig(
                ssh_key=ssh_key,
                ssh_user=ssh_user,
                ssh_port=22,
                connect_timeout=10,
                transfer_timeout=300,
                max_retries=2,
                compress=True,
                verify_checksum=True,
            )

            local_path = local_dir / db_name
            remote_file = f"{remote_path}/{db_name}"

            # Run in thread pool since robust_pull is synchronous
            result = await asyncio.get_running_loop().run_in_executor(
                None,
                lambda: robust_pull(ssh_host, 22, remote_file, local_path, config),
            )

            if result.success and local_path.exists():
                logger.info(
                    f"[AutoSyncDaemon] Fallback pull succeeded via {result.method}: "
                    f"{db_name} from {ssh_host}"
                )
                return local_path
            else:
                logger.warning(
                    f"[AutoSyncDaemon] All fallback transports failed for {db_name}: "
                    f"{result.error}"
                )
                return None

        except ImportError:
            logger.debug("[AutoSyncDaemon] robust_pull not available")
            return None
        except Exception as e:
            logger.warning(f"[AutoSyncDaemon] Fallback pull error for {db_name}: {e}")
            return None

    async def _merge_into_canonical(
        self,
        pulled_db: Path,
        source_node: str,
        games_dir: Path | None = None,
    ) -> tuple[int, bool]:
        """Merge a pulled database into the appropriate canonical database.

        Args:
            pulled_db: Path to the pulled database file
            source_node: Source node for logging
            games_dir: Optional data/games directory override (for tests)

        Returns:
            The number of new games, and whether canonical now has every game of the pulled database.
        """
        # Determine canonical database from pulled db name
        # e.g., "selfplay_hex8_2p.db" -> "canonical_hex8_2p.db"
        canonical_name = self._get_canonical_name(pulled_db.name)
        if games_dir is None:
            games_dir = Path(__file__).resolve().parent.parent.parent / "data" / "games"

        merged, problem = await asyncio.to_thread(merge_pulled, pulled_db, games_dir / canonical_name)
        if merged:
            logger.info(f"[AutoSyncDaemon] Merged {merged} games from {source_node} into {canonical_name}")
        if problem:
            logger.warning(f"[AutoSyncDaemon] {pulled_db} isn't completely merged: {problem}")
        return merged, problem is None

    def _get_canonical_name(self, db_name: str) -> str:
        """Convert a database name to its canonical form.

        Examples:
            selfplay_hex8_2p.db -> canonical_hex8_2p.db
            games_square8_4p.db -> canonical_square8_4p.db
            hex8_2p_selfplay.db -> canonical_hex8_2p.db
            games-0123456789ab.db -> canonical_games.db
        """
        # sync_ephemeral_mixin adds this to the name, so that each database has its own copy
        db_name = re.sub(r"-[0-9a-f]{12}(?=\.db\Z)", "", db_name)

        # Extract board type and player count from name
        # Try common patterns
        patterns = [
            r"(hex8|square8|square19|hexagonal)_(\d)p",  # hex8_2p
            r"(\d)p_(hex8|square8|square19|hexagonal)",  # 2p_hex8
        ]

        for pattern in patterns:
            match = re.search(pattern, db_name)
            if match:
                groups = match.groups()
                if groups[0].isdigit():
                    # Pattern 2: 2p_hex8
                    board_type = groups[1]
                    num_players = groups[0]
                else:
                    # Pattern 1: hex8_2p
                    board_type = groups[0]
                    num_players = groups[1]
                return f"canonical_{board_type}_{num_players}p.db"

        # Fallback: just prefix with canonical_
        if db_name.startswith("canonical_"):
            return db_name
        return f"canonical_{db_name}"

    def _get_remote_games_path(self, node_id: str) -> str:
        """Get the remote games directory path for a node.

        Different providers have different paths.
        """
        # Check provider from config
        try:
            from app.config.cluster_config import get_host_provider

            provider = get_host_provider(node_id)
        except ImportError:
            provider = None

        # Common paths by provider
        if provider == "runpod":
            return "/workspace/ringrift/ai-service/data/games"
        elif provider == "vast":
            return "~/ringrift/ai-service/data/games"
        elif provider == "nebius":
            return "~/ringrift/ai-service/data/games"
        elif provider == "vultr":
            return "/root/ringrift/ai-service/data/games"
        else:
            return "~/ringrift/ai-service/data/games"

    async def _emit_pull_sync_completed(self, games_pulled: int, sources_count: int) -> None:
        """Emit event when PULL sync completes successfully."""
        safe_emit_event(
            "data_sync_completed",
            {
                "sync_type": "pull",
                "games_synced": games_pulled,
                "sources_count": sources_count,
                "node_id": self.node_id,
                "timestamp": time.time(),
            },
            context="SyncPullMixin",
        )

    # Note: _validate_database_completeness() is expected from main class
    # _emit_sync_failure() and _emit_sync_stalled() are inherited from SyncMixinBase
