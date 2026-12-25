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
import random
import re
import shutil
import socket
import tempfile
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from app.coordination.canonical_replay_check import ReplayRound, has_waiting_games, warn_about_failing_files
from app.coordination.canonical_schema import import_version
from app.coordination.pulled_databases import (
    PulledDatabaseError,
    check_kept,
    delete_pulled,
    keep_pulled,
    kept_databases,
    merge_pulled,
    note_problem,
    read_game_ids,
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
# Inside a node's folder: what comes from the folder that other nodes send to, if it is another one than its own
SENT_FOLDER = "sent"
KEPT_CHECK_TIMEOUT_SECONDS = 600.0
# After this time a merged file is fetched again, in case we noted something wrong about it
MERGED_FILE_MAX_AGE_SECONDS = 86_400.0
# Size and time of a remote database, then of its -wal file
_REMOTE_VERSION = re.compile(r"\d+ \d+(\.\d+)? \d+ \d+(\.\d+)?")

if TYPE_CHECKING:
    from app.coordination.sync_strategies import SyncStats
    from app.distributed.circuit_breaker import CircuitBreaker

logger = logging.getLogger(__name__)


async def _run_command(cmd: list[str], timeout: float | None) -> tuple[int | None, bytes, bytes]:
    """Run a command, and stop it if it takes too long or this task is cancelled."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except BaseException:
        # Not killed at once, as rsync has a second process, which could still finish the file
        with suppress(ProcessLookupError):
            proc.terminate()
            try:
                with suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
            finally:  # Also if we are cancelled again, as stop() does after 5 s
                if proc.returncode is None:
                    proc.kill()
        raise
    return proc.returncode, stdout, stderr


async def list_remote_databases(ssh: list[str], remote_path: str) -> dict[str, str | None]:
    """List a node's own databases, and those that rented nodes sent there.

    Args:
        ssh: The ssh command, ending with the node

    Returns:
        Their paths below remote_path: x.db, or synced/<sender>/x.db. The values change
        with the content, and are None if the node can't tell size and time.
    """
    returncode, stdout, stderr = await _run_command([
        *ssh,
        f"cd {quote_remote_path(remote_path)} && {{ find . -mindepth 1 -maxdepth 1 -name '*.db'; "
        "find synced/ -mindepth 2 -maxdepth 2 -name '*.db'; } 2>/dev/null | while IFS= read -r db; do "
        # The version. An empty -wal has no games. If the database is a link, its -wal is beside the file itself
        "real=$(readlink -f \"$db\" 2>/dev/null) || real=$db; "
        "printf '%s\\t' \"$db\"; for file in \"$db\" \"$real-wal\"; do "
        "if [ -s \"$file\" ]; then stat -L -c '%s %.Y' \"$file\" || stat -L -f '%z %Fm' \"$file\"; else echo 0 0; fi "
        "2>/dev/null; done | paste -sd ' ' -; done",
    ], 30.0)
    databases: dict[str, str | None] = {}
    for line in sorted(stdout.decode().strip().splitlines()):
        path, _, version = line.partition("\t")
        path = path.strip().replace("//", "/").removeprefix("./")
        if path.endswith(".db") and not Path(path).name.startswith("."):
            databases[path] = version if _REMOTE_VERSION.fullmatch(version) else None
    if returncode and not databases:
        raise OSError(stderr.decode("utf-8", errors="replace").strip()[:200] or f"exit code {returncode}")
    return databases


def _file_version(path: Path) -> tuple[int, ...] | None:
    return import_version(path) if path.exists() else None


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

        # Pull from each source. All of them share the time for the replay check
        self.__dict__["_replay_rounds"] = {}
        total_pulled = 0
        random.shuffle(sources)  # So that a node that takes up the time isn't always first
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

        warn_about_failing_files()

        # Update stats
        # Dec 28, 2025: Fixed sync_cycles -> syncs_completed (correct field name)
        # January 2026: Use _sync_stats (SyncStats) not _stats (HandlerStats) for HandlerBase migration
        self._sync_stats.syncs_completed += 1
        self._sync_stats.games_synced += total_pulled

        # Emit sync completion event
        if total_pulled > 0:
            await self._emit_pull_sync_completed(total_pulled, len(sources))

        return total_pulled

    def stopped_pulls(self) -> dict[str, str]:
        """Return the databases that aren't pulled until somebody has looked at their kept copies, with the reason."""
        return dict(self.__dict__.get("_stopped_pulls", {}))

    def _find_problem_in_kept(self, kept: Path) -> str | None:
        """Check a kept copy as a fresh pull is checked, but always completely, as it may have no checksum."""
        from app.coordination.sync_integrity import check_sqlite_integrity

        if kept.is_symlink():
            return "it is a link, not a copy"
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
                note_problem(kept, problem)
                logger.warning(f"[AutoSyncDaemon] Not merging {kept}: {problem}")
                complete = False
            else:
                merged, complete = await self._merge_into_canonical(kept, source_node, games_dir=games_dir)
                merged_games += merged
            if complete:
                delete_pulled(kept)
                attempts.pop(kept, None)
            else:
                if has_waiting_games(kept):  # It isn't stuck, only not finished
                    attempts[kept] = (version, tries)
                    continue
                attempts[kept] = (version, tries + 1)
                logger.warning(
                    f"[AutoSyncDaemon] {kept} still has games that aren't merged "
                    f"(attempt {tries + 1} of {MAX_KEPT_MERGE_ATTEMPTS}). It stays there"
                )
        return merged_games

    def _get_merge_state(self, canonical: Path) -> tuple[tuple[int, ...] | None, dict, frozenset[str]]:
        """Return canonical's version after our last merge, the merged files, and its game ids then."""
        return vars(self).setdefault("_merged_files", {}).get(canonical, (None, {}, frozenset()))

    def _get_merged(self, canonical: Path) -> dict[tuple[str, str], tuple[str, float]]:
        """Return the remote files whose games canonical has, with version and time of the merge.

        Empty if another program has changed canonical since our last merge, as games may be gone.
        """
        version, files, _ = self._get_merge_state(canonical)
        return files if version and version == _file_version(canonical) else {}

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
        sent_dir = node_dir / SENT_FOLDER
        for kept_dir in (node_dir, *sorted(node_dir.glob("synced/*")), sent_dir, *sorted(sent_dir.glob("synced/*"))):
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

        # List remote databases. Other nodes send theirs to the folder in the config, which may be another
        # one than where this node saves its own games. Outside its code folder, on an external drive for
        # example, may be old archives too, so only what was sent is taken from there
        own_folder = self._get_remote_games_path(source_node)
        sent_folder = node.get_storage_path("games").rstrip("/")
        remote_dbs: list[tuple[str, str, str | None]] = []
        for folder in dict.fromkeys((own_folder, sent_folder)):
            found = await self._list_remote_databases(ssh_host, ssh_user, ssh_key, folder)
            is_code_folder = folder == own_folder or folder.startswith(f"{node.ringrift_path}/")
            listed = {(path, version) for _, path, version in remote_dbs if version}
            remote_dbs += [
                (folder, path, version)
                for path, version in found.items()
                if (is_code_folder or path.startswith("synced/"))
                and (path, version) not in listed  # Both may be the same folder, such as ~/x and /root/x
            ]

        if not remote_dbs:
            logger.debug(f"[AutoSyncDaemon] No databases found on {source_node}")
            return games_pulled

        logger.debug(
            f"[AutoSyncDaemon] Found {len(remote_dbs)} databases on {source_node}"
        )

        stopped = self.__dict__.setdefault("_stopped_pulls", {})
        prefixes = {folder: f"{source_node}/{SENT_FOLDER}" for folder, _, _ in remote_dbs} | {own_folder: source_node}
        listed = {f"{prefixes[folder]}/{path}" for folder, path, _ in remote_dbs}
        for database in [name for name in stopped if name.startswith(f"{source_node}/") and name not in listed]:
            del stopped[database]  # The node doesn't have it any more

        for remote_games_path, remote_path, remote_version in remote_dbs:
            kept_name = f"{prefixes[remote_games_path]}/{remote_path}"
            try:
                *folders, remote_db = remote_path.split("/")
                is_known = not folders or (len(folders) == 2 and folders[0] == "synced")
                if not is_known or not all(map(SAFE_FILE_NAME.fullmatch, (*folders, remote_db))):
                    logger.warning(
                        f"[AutoSyncDaemon] Skipping unsafe remote database name from {source_node}: {remote_path!r}"
                    )
                    continue

                # synced/<sender>/x.db stays in a folder of its own here too. So does a file of the other
                # folder, as two different files of one name would set each other aside at every pull
                local_dir = (node_dir if remote_games_path == own_folder else sent_dir).joinpath(*folders)
                incoming_dir = local_dir / "incoming"
                incoming_dir.mkdir(parents=True, exist_ok=True)
                if (incoming_dir / remote_db).is_symlink():  # Left by a pull that was interrupted, see below
                    (incoming_dir / remote_db).unlink()
                was_interrupted = (incoming_dir / remote_db).exists()

                # If this name can't be kept now, each round would only add a copy
                await asyncio.to_thread(check_kept, local_dir / remote_db)

                # Left by a pull that was interrupted. The next one would replace it
                if (incoming_dir / remote_db).exists():
                    aside = await asyncio.to_thread(set_aside, incoming_dir / remote_db, local_dir)
                    logger.warning(f"[AutoSyncDaemon] An earlier pull was interrupted. Its file is now {aside}")
                    # That may have been the last one allowed, see above
                    await asyncio.to_thread(check_kept, local_dir / remote_db)
                stopped.pop(kept_name, None)

                # After check_kept, so that stopped_pulls stays right
                canonical = games_dir / self._get_canonical_name(remote_db)
                remote_key = (source_node, f"{remote_games_path}/{remote_path}")
                merged_version, merged_at = self._get_merged(canonical).get(remote_key, (None, 0.0))
                if (
                    remote_version
                    and merged_version == remote_version
                    and time.monotonic() - merged_at < MERGED_FILE_MAX_AGE_SECONDS
                    and not was_interrupted
                ):
                    continue

                # Pull database (December 2025: pass source_node for ResilientTransfer)
                local_path = await self._rsync_pull(
                    ssh_host, ssh_user, ssh_key,
                    "/".join((remote_games_path, *folders)), remote_db, incoming_dir,
                    source_node=source_node,
                )

                # A link would lead to a file of this computer, which then gets merged and changed
                if local_path and local_path.is_symlink():
                    logger.warning(f"[AutoSyncDaemon] Skipping {remote_path} from {source_node}: a link arrived")
                    local_path.unlink()
                    continue

                if not local_path or not local_path.exists():
                    # This pull started without a file here, so what is left is part of a download
                    delete_pulled(incoming_dir / remote_db)
                    continue

                # An HTTP server or an old torrent may have given us another file than the listed one
                is_listed = remote_version and local_path.stat().st_size == int(remote_version.split()[0])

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
                already_merged = self._get_merged(canonical)
                already_merged.pop(remote_key, None)
                if complete and is_listed:
                    already_merged[remote_key] = remote_version, time.monotonic()
                if complete:
                    delete_pulled(local_path)
                else:
                    kept = await asyncio.to_thread(keep_pulled, local_path, local_dir)
                    logger.warning(f"[AutoSyncDaemon] Kept the copy of {remote_db} from {source_node}: {kept}")

            except Exception as e:
                if isinstance(e, PulledDatabaseError):  # From check_kept, or keep_pulled after the download
                    stopped[kept_name] = str(e)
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
    ) -> dict[str, str | None]:
        """Do the same as list_remote_databases, but return nothing if that fails."""
        ssh = build_ssh_options_list(
            key_path=ssh_key,
            include_keepalive=False,  # Quick listing, no keepalive needed
        )
        try:
            return await list_remote_databases([*ssh, f"{ssh_user}@{ssh_host}"], remote_path)

        except asyncio.TimeoutError:
            logger.warning(f"[AutoSyncDaemon] Timeout listing databases on {ssh_host}")
            return {}
        except Exception as e:
            logger.debug(f"[AutoSyncDaemon] Error listing remote dbs: {e}")
            return {}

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
            )

            request = TransferRequest(
                source_node=source_node,
                source_path=remote_file,
                target_path=local_path,
                file_type="db",  # SQLite validation
                priority="high",
            )

            result = await transfer.transfer(request)

            if result.success:
                logger.info(
                    f"[AutoSyncDaemon] Resilient pull succeeded: {db_name} via {result.transport_used} "
                    f"({result.bytes_transferred / 1024 / 1024:.1f}MB)"
                )
                if result.verification_passed:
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
                    f"stat -L -c%s {quoted_remote} 2>/dev/null || stat -L -f%z {quoted_remote} 2>/dev/null || echo 0",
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
            "--copy-links",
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
                                retry_rc = None

                            if retry_rc != 0 or not local_path.exists():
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

            local_dir.mkdir(parents=True, exist_ok=True)
            local_path = local_dir / db_name
            remote_file = f"{remote_path}/{db_name}"
            folder = Path(tempfile.mkdtemp(prefix=f".{db_name}.", dir=local_dir))
            received = folder / db_name
            lock = threading.Lock()
            finished = False
            abandoned = False

            def pull() -> Any:
                nonlocal finished
                try:
                    return robust_pull(ssh_host, 22, remote_file, received, config)
                finally:
                    with lock:
                        finished = True
                        remove = abandoned
                    if remove:
                        shutil.rmtree(folder, ignore_errors=True)

            # Run in thread pool since robust_pull is synchronous. If cancelled while
            # running, the thread removes its temporary folder once it finishes so no
            # later fallback transport can recreate it or drop a late file in incoming/.
            try:
                result = await asyncio.get_running_loop().run_in_executor(None, pull)
            except BaseException:
                with lock:
                    abandoned = True
                    remove = finished
                if remove:
                    shutil.rmtree(folder, ignore_errors=True)
                raise

            try:
                if result.success and received.exists():
                    for suffix in ("-wal", "-shm", ""):
                        src = Path(f"{received}{suffix}")
                        dst = Path(f"{local_path}{suffix}")
                        if src.exists():
                            src.replace(dst)
                        elif suffix:
                            dst.unlink(missing_ok=True)
                    logger.info(
                        f"[AutoSyncDaemon] Fallback pull succeeded via {result.method}: "
                        f"{db_name} from {ssh_host}"
                    )
                    return local_path
                logger.warning(
                    f"[AutoSyncDaemon] All fallback transports failed for {db_name}: "
                    f"{result.error}"
                )
                return None
            finally:
                shutil.rmtree(folder, ignore_errors=True)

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

        canonical_path = games_dir / canonical_name
        already_merged = self._get_merged(canonical_path)
        earlier_games = self._get_merge_state(canonical_path)[2]
        rounds: dict[Path, ReplayRound] | None = self.__dict__.get("_replay_rounds")
        replay = None if rounds is None else rounds.setdefault(canonical_path, ReplayRound(canonical_path))
        merged, problem = await asyncio.to_thread(merge_pulled, pulled_db, canonical_path, replay)
        if merged:
            logger.info(f"[AutoSyncDaemon] Merged {merged} games from {source_node} into {canonical_name}")
        # Even a merge without new games changes the file. It only adds games, so if one is gone,
        # another program changed canonical too. The version comes first, or a later change is missed
        version = _file_version(canonical_path)
        games = await asyncio.to_thread(read_game_ids, canonical_path)
        if not earlier_games <= games:
            already_merged = {}
        if problem is None and not await asyncio.to_thread(read_game_ids, pulled_db) <= games:
            problem = "another program has removed a game of it from the canonical database"
        self._merged_files[canonical_path] = version, already_merged, games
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
