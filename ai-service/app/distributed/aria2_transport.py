"""Aria2 Transport - High-performance multi-connection download transport.

This module provides aria2-based data synchronization for the unified data sync
service. It uses aria2c for resilient, multi-connection downloads that work well
over unstable network connections.

Key features:
1. Multi-connection parallel downloads (16 connections per server by default)
2. Multi-source downloads when multiple peers have the same file
3. Auto-resume on connection drops
4. Metalink support for efficient multi-source coordination
5. Integration with the node inventory system

Usage:
    transport = Aria2Transport()

    # Sync from multiple sources
    result = await transport.sync_from_sources(
        sources=["http://node1:8766", "http://node2:8766"],
        local_dir=Path("data/games/synced"),
        patterns=["*.db"],
    )
"""

from __future__ import annotations

import asyncio
import fnmatch
import logging
import math
import os
import shutil
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from app.config.cluster_auth import cluster_auth_headers, may_receive_cluster_token
from app.utils.checksum_utils import (
    LARGE_CHUNK_SIZE,
    compute_file_checksum,
    verify_file_checksum,
)
from app.utils.sqlite_utils import SQLITE_SIDECAR_SUFFIXES

# Import torrent generator and cluster manifest for P2P sync
try:
    from app.distributed.cluster_manifest import get_cluster_manifest
    from app.distributed.torrent_generator import get_torrent_generator, usable_web_seeds
    HAS_TORRENT_SUPPORT = True
except ImportError:
    HAS_TORRENT_SUPPORT = False

logger = logging.getLogger(__name__)

# Import circuit breaker for fault tolerance
try:
    from app.distributed.circuit_breaker import (
        get_adaptive_timeout,
        get_operation_breaker,
    )
    HAS_CIRCUIT_BREAKER = True
except ImportError:
    HAS_CIRCUIT_BREAKER = False

# Maximum total timeout for batch operations (prevent hour-long stalls)
MAX_BATCH_TIMEOUT = 1800  # 30 minutes max for any batch operation
MAX_PER_FILE_TIMEOUT = 120  # 2 minutes per file max
STOP_GRACE = 60  # Seconds for aria2c to end by itself after --stop

DOWNLOADS_SWITCH = "RINGRIFT_ARIA2_DOWNLOADS_ENABLED"
DOWNLOADS_OFF = f"aria2 downloads are off, see {DOWNLOADS_SWITCH}"
BITTORRENT_OFF = "BitTorrent is off, as it would offer our files to a public network"


def downloads_enabled() -> bool:
    """Whether programs may fetch files with Aria2Transport. Off unless somebody switched it on."""
    return os.environ.get(DOWNLOADS_SWITCH, "").strip().lower() in ("1", "true", "yes", "on")


def _is_safe_filename(name: str) -> bool:
    """Return True if name is a safe single-component filename (no traversal or CLI flag injection)."""
    if not isinstance(name, str) or not name:
        return False
    if any(ch in name for ch in ("/", "\\", "\x00", "\r", "\n", "\t")):
        return False
    return name not in (".", "..") and not name.startswith("-")


def _cleanup_sqlite_sidecars(path: Path) -> None:
    """Remove stale SQLite WAL/SHM/journal sidecars after replacing a .db file."""
    if path.suffix.lower() != ".db":
        return
    for suffix in SQLITE_SIDECAR_SUFFIXES:
        with suppress(OSError):
            path.with_name(f"{path.name}{suffix}").unlink(missing_ok=True)


def is_safe_relative_path(path_str: str) -> bool:
    """Return True if path_str is a safe relative path with no traversal or control chars."""
    if not isinstance(path_str, str) or not path_str:
        return False
    if any(ch in path_str for ch in ("\\", "\x00", "\r", "\n", "\t")):
        return False
    cleaned = path_str.lstrip("/")
    if not cleaned:
        return False
    parts = Path(cleaned).parts
    return bool(parts) and all(part not in ("", ".", "..") for part in parts)


def _is_safe_url(url: str) -> bool:
    """Return True if url is a safe HTTP/HTTPS/FTP URL with no aria2 input-file control chars."""
    if not isinstance(url, str) or not url or url.startswith("-"):
        return False
    if any(ch in url for ch in ("\x00", "\r", "\n", "\t")):
        return False
    parsed = urlsplit(url)
    return parsed.scheme.lower() in ("http", "https", "ftp") and bool(parsed.netloc)


def data_server_headers(*urls: str) -> dict[str, str]:
    """Return the cluster token header for requests to these data servers.

    Empty if one of them must not receive the token.
    """
    return cluster_auth_headers(urls[0]) if urls and all(map(may_receive_cluster_token, urls)) else {}


def aria2_input_entry(
    urls: list[str],
    filename: str,
    directory: Path | None = None,
    headers: dict[str, str] | None = None,
) -> str:
    """Build one download for aria2c's input list.

    Feed the list to ``aria2c --input-file=-`` on standard input. That keeps the
    cluster token in the headers off the disk and out of the process list.

    Args:
        urls: mirrors of the same file. All of them get the headers.
        filename: name to save as
        directory: folder to save in, if not the one given with --dir
        headers: HTTP headers to send

    Raises:
        ValueError: if a value has a control character. The list is line-based,
            so a line break could add options.
    """
    options = [("dir", str(directory))] if directory else []
    options.append(("out", filename))
    options += [("header", f"{name}: {value}") for name, value in (headers or {}).items()]
    for value in (*urls, *(value for _, value in options)):
        if any(ch in value for ch in "\x00\r\n\t"):
            raise ValueError("control character in an aria2c download")
    lines = ["\t".join(urls), *(f"  {name}={value}" for name, value in options)]
    return "\n".join(lines) + "\n"


def _extract_host(source_url: str) -> str:
    """Extract hostname from URL cleanly, including IPv6 literals like http://[::1]:8766."""
    parsed = urlsplit(source_url if "://" in source_url else f"http://{source_url}")
    if parsed.hostname:
        return parsed.hostname
    return source_url.split("://")[-1].split(":")[0].split("/")[0]


def _extract_filename_from_url(url: str) -> str:
    """Extract filename from URL path, stripping query string and fragment."""
    return Path(unquote(urlsplit(url).path)).name


def _seed_time_minutes(duration_seconds: int | float) -> int:
    """Convert positive seed duration in seconds to aria2 minutes (>= 1 when positive)."""
    if duration_seconds <= 0:
        return 0
    return max(1, math.ceil(duration_seconds / 60))


def _decode_stderr(stderr: bytes | None, limit: int = 200) -> str:
    """Safely decode subprocess stderr bytes without raising UnicodeDecodeError."""
    if not stderr:
        return "Unknown error"
    return stderr.decode("utf-8", errors="replace")[:limit]


async def _reap_process(process: asyncio.subprocess.Process | None) -> None:
    """Kill and reap an active subprocess to prevent zombie/orphan leaks on timeout or cancel."""
    if process is None:
        return
    if process.returncode is None:
        with suppress(ProcessLookupError, OSError):
            process.kill()
    with suppress(ProcessLookupError, OSError):
        await process.wait()


@dataclass
class Aria2Config:
    """Configuration for aria2 transport."""
    # Programs that sync by themselves leave this alone. A command that a person starts sets it
    enabled: bool = field(default_factory=downloads_enabled)
    connections_per_server: int = 16
    split: int = 16  # Number of parallel segments per file
    min_split_size: str = "1M"  # Minimum size to split
    max_concurrent_downloads: int = 5
    connect_timeout: int = 10
    timeout: int = 300
    retry_wait: int = 3
    max_tries: int = 5
    continue_download: bool = True
    check_integrity: bool = True
    allow_overwrite: bool = True
    # Data server port (matches aria2_data_sync.py)
    data_server_port: int = 8766
    # Checksum verification after download
    verify_checksum: bool = True
    # Also offers our files to a public network, so nothing may set this by itself
    enable_bittorrent: bool = False
    bt_enable_dht: bool = True  # Distributed Hash Table for peer discovery (trackerless)
    bt_enable_lpd: bool = True  # Local Peer Discovery
    bt_enable_pex: bool = True  # Peer Exchange
    bt_max_peers: int = 55
    bt_tracker_timeout: int = 60
    bt_listen_port: int = 51413  # BitTorrent listen port
    bt_dht_listen_port: int = 6881  # DHT discovery port
    # Seed ratio (2.0 = seed until 2:1 upload ratio, helps cluster resilience)
    seed_ratio: float = 2.0
    # Minimum seed time in seconds (seed at least this long regardless of ratio)
    seed_time: int = 3600  # 1 hour
    # Cache directory for .torrent files
    torrent_cache_dir: str = "data/torrents"
    # DHT routing table persistence (enables faster peer discovery on restart)
    dht_file_path: str = ".dht.dat"
    # December 2025: Automatic BitTorrent preference for large files
    # Files above this threshold will prefer BitTorrent over HTTP (50MB default)
    # BitTorrent provides piece-level verification which prevents corruption
    # issues seen with rsync --partial on flaky connections
    prefer_torrent_for_large_files: bool = True
    large_file_threshold_bytes: int = 50_000_000  # 50MB - use BitTorrent above this


@dataclass
class FileInfo:
    """Information about a remote file."""
    name: str
    path: str
    size_bytes: int
    mtime: float
    category: str  # 'games', 'models', 'training', 'elo'
    checksum: str | None = None
    sources: list[str] = field(default_factory=list)


def _want(wanted: dict[str, FileInfo], found: FileInfo) -> None:
    """Add a file to those to fetch, or a further source of the same file.

    Files with the same name on two computers may differ, and aria2 would mix them.
    """
    known = wanted.get(found.name)
    if known is None:
        wanted[found.name] = replace(found, sources=list(found.sources))
        return
    if known.checksum and found.checksum:
        same = known.checksum == found.checksum
    else:
        same = known.mtime == found.mtime
    if same and known.size_bytes == found.size_bytes:
        known.sources += [source for source in found.sources if source not in known.sources]


@dataclass
class NodeInventory:
    """Inventory from a remote node."""
    url: str
    hostname: str = ""
    files: dict[str, FileInfo] = field(default_factory=dict)
    reachable: bool = False
    total_size_mb: float = 0


@dataclass
class Aria2SyncResult:
    """Result of an aria2 sync operation.

    Dec 2025: Renamed from SyncResult to avoid confusion with
    app.coordination.sync_constants.SyncResult (general-purpose sync result).
    """
    success: bool
    files_synced: int = 0
    files_failed: int = 0
    bytes_transferred: int = 0
    duration_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)
    method: str = "aria2"


# Backwards compatibility alias
SyncResult = Aria2SyncResult


def check_aria2_available() -> bool:
    """Check if aria2c is available."""
    return shutil.which("aria2c") is not None


class Aria2Transport:
    """High-performance aria2-based data transport."""

    def __init__(self, config: Aria2Config | None = None):
        self.config = config or Aria2Config()
        self._aria2_available: bool | None = None
        self._session: Any | None = None
        # (scheme, host, port) of the data servers that callers named
        self._data_servers: set[tuple[str, str | None, int | None]] = set()

    def is_available(self) -> bool:
        """Check if aria2 transport is available."""
        if self._aria2_available is None:
            self._aria2_available = check_aria2_available()
        return self._aria2_available

    def why_not(self, bittorrent: bool = False) -> str | None:
        """Say why this may not fetch or offer files, or return None if it may."""
        if not self.config.enabled:
            return DOWNLOADS_OFF
        if bittorrent and not self.config.enable_bittorrent:
            return BITTORRENT_OFF
        return None if self.is_available() else "aria2c not available"

    def _is_data_server(self, url: str) -> bool:
        """True if the URL leads to a cluster data server, which may see the token."""
        try:
            parsed = urlsplit(url)
            origin = (parsed.scheme, parsed.hostname, parsed.port)
        except ValueError:
            return False
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        return origin in self._data_servers or parsed.port == self.config.data_server_port

    def _auth_headers(self, *urls: str) -> dict[str, str]:
        """Return the cluster token header, unless a URL leads outside the cluster."""
        return data_server_headers(*urls) if all(map(self._is_data_server, urls)) else {}

    async def _get_session(self):
        """Get or create aiohttp session for inventory fetches."""
        if self._session is None or getattr(self._session, "closed", False):
            try:
                import aiohttp
                timeout = aiohttp.ClientTimeout(
                    total=self.config.timeout,
                    connect=self.config.connect_timeout,
                )
                self._session = aiohttp.ClientSession(timeout=timeout)
            except ImportError:
                logger.warning("aiohttp not available, using requests fallback")
                return None
        return self._session

    async def close(self):
        """Close the HTTP session."""
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    async def fetch_inventory(
        self,
        source_url: str,
        timeout: int = 10,
    ) -> NodeInventory | None:
        """Fetch inventory from a data server node.

        Args:
            source_url: Base URL of the data server (e.g., http://node1:8766)
            timeout: Request timeout in seconds

        Returns:
            NodeInventory if successful, None otherwise
        """
        # Extract host for circuit breaker tracking (handles IPv6 literals)
        host = _extract_host(source_url)

        # Circuit breaker check
        if HAS_CIRCUIT_BREAKER:
            breaker = get_operation_breaker("aria2")
            if not breaker.can_execute(host):
                logger.debug(f"Circuit breaker open for {host}, skipping inventory fetch")
                return None
            timeout = int(get_adaptive_timeout("aria2", host, float(timeout)))

        inventory_url = f"{source_url.rstrip('/')}/inventory.json"
        with suppress(ValueError):
            parsed = urlsplit(source_url)
            self._data_servers.add((parsed.scheme, parsed.hostname, parsed.port))
        headers = self._auth_headers(source_url)

        try:
            session = await self._get_session()
            if session:
                async with session.get(inventory_url, headers=headers, timeout=timeout) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        if isinstance(data, dict):
                            inventory = self._parse_inventory(source_url, data)
                            if HAS_CIRCUIT_BREAKER:
                                get_operation_breaker("aria2").record_success(host)
                            return inventory
            else:
                # Fallback to requests
                import requests
                resp = await asyncio.to_thread(
                    requests.get,
                    inventory_url,
                    headers=headers,
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, dict):
                        inventory = self._parse_inventory(source_url, data)
                        if HAS_CIRCUIT_BREAKER:
                            get_operation_breaker("aria2").record_success(host)
                        return inventory

            # Non-200 or malformed response is a failure
            if HAS_CIRCUIT_BREAKER:
                get_operation_breaker("aria2").record_failure(host)

        except Exception as e:  # noqa: BLE001
            logger.debug(f"Failed to fetch inventory from {source_url}: {e}")
            # Record failure
            if HAS_CIRCUIT_BREAKER:
                get_operation_breaker("aria2").record_failure(host, e)

        return None

    def _parse_inventory(self, source_url: str, data: dict) -> NodeInventory:
        """Parse inventory JSON into NodeInventory object."""
        if not isinstance(data, dict):
            return NodeInventory(url=source_url, reachable=False)

        files: dict[str, FileInfo] = {}
        total_size = 0
        base_url = source_url.rstrip("/")

        def add_file(path: str, file_data: Any, category_hint: str | None = None) -> None:
            nonlocal total_size
            if not isinstance(file_data, dict) or not is_safe_relative_path(path):
                return
            clean_path = path.lstrip("/")
            name = file_data.get("name") or Path(clean_path).name
            if not _is_safe_filename(name):
                return
            category = file_data.get("category") or category_hint or "unknown"
            raw_size = file_data.get("size_bytes", 0)
            size_bytes = int(raw_size) if isinstance(raw_size, (int, float)) and not isinstance(raw_size, bool) and math.isfinite(raw_size) and raw_size >= 0 else 0
            raw_mtime = file_data.get("mtime", 0)
            mtime = float(raw_mtime) if isinstance(raw_mtime, (int, float)) and not isinstance(raw_mtime, bool) and math.isfinite(raw_mtime) else 0.0
            file_info = FileInfo(
                name=name,
                path=clean_path,
                size_bytes=size_bytes,
                mtime=mtime,
                category=category,
                checksum=file_data.get("checksum"),
                sources=[f"{base_url}/{clean_path}"],
            )
            if clean_path not in files:
                files[clean_path] = file_info
                total_size += file_info.size_bytes

        files_map = data.get("files")
        if isinstance(files_map, dict):
            for path, file_data in files_map.items():
                if isinstance(path, str) and isinstance(file_data, dict):
                    add_file(path, file_data, file_data.get("category"))

        for category in ["games", "models", "training", "elo"]:
            entries = data.get(category)
            if not isinstance(entries, list):
                continue
            for file_data in entries:
                if not isinstance(file_data, dict):
                    continue
                path = file_data.get("path") or f"{category}/{file_data.get('name', '')}"
                if isinstance(path, str):
                    add_file(path, file_data, category)

        return NodeInventory(
            url=source_url,
            hostname=data.get("hostname", "") if isinstance(data.get("hostname"), str) else "",
            files=files,
            reachable=True,
            total_size_mb=total_size / (1024 * 1024),
        )

    async def discover_sources(
        self,
        source_urls: list[str],
        parallel: int = 10,
    ) -> tuple[list[NodeInventory], dict[str, list[str]]]:
        """Discover all available sources and aggregate file information.

        Returns:
            Tuple of (list of NodeInventory, dict mapping filename to list of source URLs)
        """
        semaphore = asyncio.Semaphore(max(1, int(parallel)))

        async def _bounded_fetch(url: str) -> NodeInventory | None:
            async with semaphore:
                return await self.fetch_inventory(url)

        # Fetch inventories with bounded concurrency
        tasks = [_bounded_fetch(url) for url in source_urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        inventories = []
        file_sources: dict[str, list[str]] = {}

        for result in results:
            if isinstance(result, NodeInventory) and result.reachable:
                inventories.append(result)
                for file_info in result.files.values():
                    bucket = file_sources.setdefault(file_info.name, [])
                    for src in file_info.sources:
                        if src not in bucket:
                            bucket.append(src)

        logger.info(
            f"Discovered {len(inventories)} reachable nodes with {len(file_sources)} unique files"
        )
        return inventories, file_sources

    def _build_aria2_command(
        self,
        output_dir: Path,
        url_file: Path | None = None,
        urls: list[str] | None = None,
        torrent_file: Path | None = None,
    ) -> list[str]:
        """Build aria2c command with optimal settings."""
        cmd = [
            "aria2c",
            f"--max-connection-per-server={self.config.connections_per_server}",
            f"--split={self.config.split}",
            f"--min-split-size={self.config.min_split_size}",
            f"--max-concurrent-downloads={self.config.max_concurrent_downloads}",
            f"--connect-timeout={self.config.connect_timeout}",
            f"--timeout={self.config.timeout}",
            f"--retry-wait={self.config.retry_wait}",
            f"--max-tries={self.config.max_tries}",
            f"--dir={output_dir}",
            "--file-allocation=falloc",
            "--console-log-level=warn",
            "--summary-interval=0",
        ]

        if self.config.continue_download:
            cmd.append("--continue=true")
        if self.config.allow_overwrite:
            cmd.append("--allow-overwrite=true")
        if self.config.check_integrity:
            cmd.append("--check-integrity=true")

        # BitTorrent options for P2P swarm downloads (resilient for flaky connections)
        if self.config.enable_bittorrent:
            if self.config.bt_enable_dht:
                cmd.append("--enable-dht=true")
                cmd.append(f"--dht-listen-port={self.config.bt_dht_listen_port}")
                # Persist DHT routing table for faster peer discovery on restart
                cmd.append(f"--dht-file-path={self.config.dht_file_path}")
            if self.config.bt_enable_lpd:
                cmd.append("--bt-enable-lpd=true")
            if self.config.bt_enable_pex:
                cmd.append("--enable-peer-exchange=true")
            cmd.append(f"--bt-max-peers={self.config.bt_max_peers}")
            cmd.append(f"--bt-tracker-timeout={self.config.bt_tracker_timeout}")
            cmd.append(f"--listen-port={self.config.bt_listen_port}")
            # Seeding configuration for cluster resilience
            cmd.append(f"--seed-ratio={self.config.seed_ratio}")
            if self.config.seed_time > 0:
                cmd.append(f"--seed-time={_seed_time_minutes(self.config.seed_time)}")  # aria2 uses minutes
        else:
            # Or aria2 starts BitTorrent for a downloaded .torrent file
            cmd += ["--follow-torrent=false", "--follow-metalink=false"]

        if torrent_file:
            cmd.append(str(torrent_file))
        elif url_file:
            cmd.append(f"--input-file={url_file}")
        elif urls:
            cmd.extend(urls)

        return cmd

    def _resolve_category_dir(self, local_dir: Path, category: str) -> Path:
        if local_dir.name == "synced" and local_dir.parent.name == category:
            return local_dir
        if category == "games" and local_dir.name in ("games", "selfplay"):
            return local_dir
        if category == "models" and local_dir.name == "models":
            return local_dir
        if category == "training" and local_dir.name in ("training", "training_data"):
            return local_dir
        if category == "elo" and local_dir.name == "elo":
            return local_dir
        return local_dir / category

    async def download_file(
        self,
        sources: list[str],
        output_dir: Path,
        filename: str | None = None,
        expected_checksum: str | None = None,
        expected_size: int | None = None,
    ) -> tuple[bool, int, str]:
        """Download a single file from multiple sources using aria2.

        It replaces a file with that name only when it is complete. If the server doesn't send the
        length, only expected_size or expected_checksum can show that.

        Args:
            sources: List of URLs to download from (aria2 will try all)
            output_dir: Directory to save the file
            filename: Optional filename override
            expected_checksum: Optional SHA256 checksum for verification
            expected_size: Optional size in bytes

        Returns:
            Tuple of (success, bytes_downloaded, error_message)
        """
        if reason := self.why_not():
            return False, 0, reason

        if not sources:
            return False, 0, "No sources provided"

        safe_sources = [src for src in sources if _is_safe_url(src)]
        if not safe_sources:
            return False, 0, "No valid download URLs provided"

        target_name = filename if filename is not None else _extract_filename_from_url(safe_sources[0])
        if not _is_safe_filename(target_name):
            return False, 0, f"Invalid filename: {target_name!r}"

        output_dir.mkdir(parents=True, exist_ok=True)
        # Not where the file belongs, as aria2 would continue a different file with that name
        with tempfile.TemporaryDirectory(dir=output_dir, prefix=".download.") as temporary:
            success, size, error = await self._fetch_file(
                safe_sources, Path(temporary), target_name, expected_checksum, expected_size
            )
            if success:
                target = output_dir / target_name
                Path(temporary, target_name).replace(target)
                _cleanup_sqlite_sidecars(target)
            return success, size, error

    async def _fetch_file(
        self,
        safe_sources: list[str],
        output_dir: Path,
        target_name: str,
        expected_checksum: str | None,
        expected_size: int | None = None,
    ) -> tuple[bool, int, str]:
        cmd = self._build_aria2_command(output_dir, url_file=Path("-"))
        entry = aria2_input_entry(
            safe_sources, target_name, headers=self._auth_headers(*safe_sources)
        )

        process: asyncio.subprocess.Process | None = None
        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _stdout, stderr = await asyncio.wait_for(
                process.communicate(input=entry.encode()),
                timeout=self.config.timeout,
            )

            if process.returncode == 0:
                filepath = output_dir / target_name

                if not filepath.exists():
                    return False, 0, f"Download completed but file not found: {filepath}"

                size = filepath.stat().st_size
                if expected_size and size != expected_size:
                    return False, 0, f"Incomplete download: {size} of {expected_size} bytes"

                # Verify checksum if provided and verification is enabled
                if expected_checksum and self.config.verify_checksum and not verify_file_checksum(filepath, expected_checksum):
                    actual = compute_file_checksum(filepath, chunk_size=LARGE_CHUNK_SIZE, truncate=len(expected_checksum))
                    logger.warning(
                        f"Checksum mismatch for {filepath.name}: "
                        f"expected {expected_checksum[:16]}..., got {actual[:16]}..."
                    )
                    # Delete corrupted file
                    filepath.unlink(missing_ok=True)
                    return False, 0, f"Checksum mismatch: expected {expected_checksum[:16]}, got {actual[:16]}"

                return True, size, ""
            else:
                error = _decode_stderr(stderr)
                return False, 0, error

        except asyncio.TimeoutError:
            await _reap_process(process)
            return False, 0, "Download timeout"
        except asyncio.CancelledError:
            await _reap_process(process)
            raise
        except Exception as e:  # noqa: BLE001
            await _reap_process(process)
            return False, 0, str(e)[:200]

    async def download_torrent(
        self,
        torrent_source: str | Path,
        output_dir: Path,
        seed_after: bool = True,
        timeout: int | None = None,
    ) -> tuple[bool, int, str]:
        """Download using BitTorrent with automatic seeding.

        BitTorrent is ideal for nodes with flaky connections because:
        - Downloads can resume from any peer
        - Multiple peers provide redundancy
        - DHT enables peer discovery without central tracker
        - Seeding helps other nodes in the cluster

        Args:
            torrent_source: Path to .torrent file or magnet:?xt=urn... URI
            output_dir: Directory to save downloaded files
            seed_after: Continue seeding after download (helps cluster resilience)
            timeout: Optional timeout override (default uses config.timeout)

        Returns:
            Tuple of (success, bytes_downloaded, error_message)
        """
        if reason := self.why_not(bittorrent=True):
            return False, 0, reason

        output_dir.mkdir(parents=True, exist_ok=True)

        # Determine if this is a magnet link or torrent file
        torrent_str = str(torrent_source)
        is_magnet = torrent_str.startswith("magnet:")

        # Build command with BitTorrent-specific settings
        cmd = [
            "aria2c",
            f"--dir={output_dir}",
            f"--max-concurrent-downloads={self.config.max_concurrent_downloads}",
            f"--bt-max-peers={self.config.bt_max_peers}",
            f"--bt-tracker-timeout={self.config.bt_tracker_timeout}",
            f"--listen-port={self.config.bt_listen_port}",
            "--file-allocation=falloc",
            "--console-log-level=warn",
            "--summary-interval=0",
        ]

        # DHT for trackerless peer discovery (critical for flaky connections)
        if self.config.bt_enable_dht:
            cmd.extend([
                "--enable-dht=true",
                f"--dht-listen-port={self.config.bt_dht_listen_port}",
                "--dht-file-path=data/torrents/dht.dat",  # Persist DHT state
            ])

        # Local Peer Discovery (find peers on local network)
        if self.config.bt_enable_lpd:
            cmd.append("--bt-enable-lpd=true")

        # Peer Exchange (learn about more peers from connected peers)
        if self.config.bt_enable_pex:
            cmd.append("--enable-peer-exchange=true")

        # Seeding configuration
        if seed_after:
            cmd.append(f"--seed-ratio={self.config.seed_ratio}")
            if self.config.seed_time > 0:
                cmd.append(f"--seed-time={_seed_time_minutes(self.config.seed_time)}")
        else:
            cmd.append("--seed-ratio=0.0")  # Don't seed

        # Allow continuing partial downloads
        if self.config.continue_download:
            cmd.append("--continue=true")
        if self.config.allow_overwrite:
            cmd.append("--allow-overwrite=true")

        # Add the torrent source
        if is_magnet:
            cmd.append(torrent_str)
        else:
            # Verify torrent file exists
            torrent_path = Path(torrent_source)
            if not torrent_path.exists():
                return False, 0, f"Torrent file not found: {torrent_path}"
            cmd.append(str(torrent_path))

        effective_timeout = self.config.timeout if timeout is None else timeout

        process: asyncio.subprocess.Process | None = None
        try:
            logger.info(f"Starting BitTorrent download: {torrent_str[:60]}...")
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _stdout, stderr = await asyncio.wait_for(
                process.communicate(),
                timeout=effective_timeout,
            )

            if process.returncode == 0:
                # Calculate total size of downloaded files
                total_size = sum(
                    f.stat().st_size for f in output_dir.rglob("*") if f.is_file()
                )
                logger.info(f"BitTorrent download complete: {total_size / 1024 / 1024:.1f} MB")
                return True, total_size, ""
            else:
                error = _decode_stderr(stderr)
                return False, 0, error

        except asyncio.TimeoutError:
            await _reap_process(process)
            return False, 0, f"BitTorrent download timeout after {effective_timeout}s"
        except asyncio.CancelledError:
            await _reap_process(process)
            raise
        except Exception as e:  # noqa: BLE001
            await _reap_process(process)
            return False, 0, str(e)[:200]

    async def download_with_torrent_fallback(
        self,
        file_path: str,
        output_dir: Path,
        fallback_urls: list[str] | None = None,
        min_seeders: int = 1,
        expected_checksum: str | None = None,
        expected_size: int | None = None,
        prefer_torrent: bool | None = None,
    ) -> tuple[bool, int, str]:
        """Download file using BitTorrent if available, HTTP fallback otherwise.

        This method provides resilient downloads by:
        1. Checking if a torrent exists for this file with active seeders
        2. Using BitTorrent swarm if seeders available (handles connection drops)
        3. Falling back to multi-connection HTTP if no torrent/seeders

        December 2025: Added prefer_torrent parameter and automatic preference
        for large files based on config.large_file_threshold_bytes. BitTorrent
        provides piece-level verification which prevents corruption issues seen
        with rsync --partial on flaky connections.

        Args:
            file_path: Path to the file (used to lookup torrent)
            output_dir: Directory to save the file
            fallback_urls: HTTP URLs to use if BitTorrent unavailable
            min_seeders: Minimum seeders required to use BitTorrent
            expected_checksum: Optional SHA256 checksum for verification
            expected_size: Optional expected file size in bytes
            prefer_torrent: Force BitTorrent preference (None=use config)

        Returns:
            Tuple of (success, bytes_downloaded, error_message)
        """
        if reason := self.why_not():
            return False, 0, reason

        # Determine if we should prefer BitTorrent based on file size
        # Large files (>50MB) benefit from piece-level verification
        use_torrent_preference = prefer_torrent
        if (
            use_torrent_preference is None
            and self.config.enable_bittorrent
            and self.config.prefer_torrent_for_large_files
            and expected_size
            and expected_size > self.config.large_file_threshold_bytes
        ):
            use_torrent_preference = True
            logger.info(
                f"Large file detected ({expected_size / 1024 / 1024:.1f}MB > "
                f"{self.config.large_file_threshold_bytes / 1024 / 1024:.0f}MB threshold), "
                f"preferring BitTorrent"
            )

        # Try BitTorrent first if torrent support available
        if (
            self.config.enable_bittorrent
            and HAS_TORRENT_SUPPORT
            and (use_torrent_preference or use_torrent_preference is None)
        ):
            try:
                manifest = get_cluster_manifest()
                torrent_meta = manifest.get_torrent_for_file(file_path)

                if torrent_meta and len(torrent_meta.seeders) >= min_seeders:
                    torrent_path = Path(torrent_meta.torrent_path)
                    if torrent_path.exists():
                        logger.info(
                            f"Using BitTorrent for {file_path} "
                            f"({len(torrent_meta.seeders)} seeders available)"
                        )
                        success, size, error = await self.download_torrent(
                            torrent_path,
                            output_dir,
                            seed_after=True,
                        )
                        if success:
                            downloaded_path = output_dir / Path(file_path).name
                            if (
                                expected_checksum
                                and self.config.verify_checksum
                                and downloaded_path.exists()
                                and not verify_file_checksum(downloaded_path, expected_checksum)
                            ):
                                logger.warning(
                                    f"BitTorrent checksum mismatch for {downloaded_path.name}, falling back to HTTP"
                                )
                                downloaded_path.unlink(missing_ok=True)
                            else:
                                # Register as seeder after successful download
                                await self._register_as_seeder(torrent_meta.info_hash)
                                return success, size, error
                        else:
                            logger.warning(
                                f"BitTorrent download failed, falling back to HTTP: {error}"
                            )
                    else:
                        logger.debug(
                            f"Torrent file not found locally: {torrent_path}, using HTTP"
                        )
                else:
                    if torrent_meta:
                        logger.debug(
                            f"Insufficient seeders ({len(torrent_meta.seeders)}) for {file_path}, using HTTP"
                        )
            except Exception as e:  # noqa: BLE001
                logger.debug(f"Error checking torrent availability: {e}")

        # Fall back to HTTP
        if not fallback_urls:
            return False, 0, "No fallback URLs and BitTorrent unavailable"

        filename = Path(file_path).name
        return await self.download_file(
            sources=fallback_urls,
            output_dir=output_dir,
            filename=filename,
            expected_checksum=expected_checksum,
            expected_size=expected_size,
        )

    async def _register_as_seeder(self, info_hash: str) -> None:
        """Register this node as a seeder for a torrent.

        Called after successful download to update ClusterManifest.
        """
        if not HAS_TORRENT_SUPPORT:
            return

        try:
            manifest = get_cluster_manifest()
            manifest.add_seeder(info_hash, manifest.node_id)
            logger.debug(f"Registered as seeder for {info_hash[:16]}...")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Failed to register as seeder: {e}")

    async def seed_file(
        self,
        file_path: Path,
        torrent_path: Path | None = None,
        duration_seconds: int | None = None,
    ) -> tuple[bool, str]:
        """Seed a file for P2P distribution.

        Creates torrent if needed and seeds for specified duration.

        Args:
            file_path: Path to the file to seed
            torrent_path: Optional path to existing .torrent file
            duration_seconds: How long to seed (default: config.seed_time)

        Returns:
            Tuple of (success, error_message)
        """
        if reason := self.why_not(bittorrent=True):
            return False, reason

        if not file_path.exists():
            return False, f"File not found: {file_path}"

        duration = duration_seconds or self.config.seed_time

        # Create torrent if needed
        if torrent_path is None and HAS_TORRENT_SUPPORT:
            try:
                generator = get_torrent_generator()
                torrent_path, info_hash = generator.create_torrent(file_path)

                # Register torrent in manifest
                manifest = get_cluster_manifest()
                file_size = file_path.stat().st_size
                manifest.register_torrent(
                    info_hash=info_hash,
                    file_path=str(file_path),
                    torrent_path=str(torrent_path),
                    file_size=file_size,
                )
            except Exception as e:  # noqa: BLE001
                return False, f"Failed to create torrent: {e}"

        if torrent_path is None or not torrent_path.exists():
            return False, "No torrent file available"

        # Seed the file
        seed_minutes = _seed_time_minutes(duration)
        cmd = [
            "aria2c",
            f"--dir={file_path.parent}",
            f"--seed-time={seed_minutes}",  # Convert to minutes
            "--seed-ratio=0.0",  # No ratio limit, use time limit
            "--bt-seed-unverified=true",  # Seed without re-verifying
            "--console-log-level=warn",
            "--summary-interval=0",
        ]

        if self.config.bt_enable_dht:
            cmd.extend([
                "--enable-dht=true",
                f"--dht-listen-port={self.config.bt_dht_listen_port}",
                f"--dht-file-path={self.config.dht_file_path}",
            ])

        if self.config.bt_enable_lpd:
            cmd.append("--bt-enable-lpd=true")

        if self.config.bt_enable_pex:
            cmd.append("--enable-peer-exchange=true")

        cmd.append(str(torrent_path))

        try:
            logger.info(f"Seeding {file_path.name} for {seed_minutes} minutes...")
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            # Don't wait for completion - let it run in background
            # The user can monitor via aria2 RPC or process list
            await asyncio.sleep(1)  # Let it start

            if process.returncode is not None and process.returncode != 0:
                stderr_bytes = await process.stderr.read() if process.stderr else b""
                stderr = _decode_stderr(stderr_bytes) if stderr_bytes else ""
                return False, f"Seeding failed to start: {stderr}"

            return True, ""

        except Exception as e:  # noqa: BLE001
            return False, str(e)[:200]

    async def create_and_register_torrent(
        self,
        file_path: Path,
        web_seeds: list[str] | None = None,
    ) -> tuple[Path | None, str | None, str]:
        """Create a torrent for a file and register it in ClusterManifest.

        This is the recommended way to prepare a file for P2P distribution.
        Call this after creating/downloading a large file to enable swarm sync.

        Args:
            file_path: Path to the file
            web_seeds: Optional HTTP URLs for hybrid HTTP+BT downloads

        Returns:
            Tuple of (torrent_path, info_hash, error_message)
        """
        if not HAS_TORRENT_SUPPORT:
            return None, None, "Torrent support not available"

        if not file_path.exists():
            return None, None, f"File not found: {file_path}"

        try:
            generator = get_torrent_generator()
            web_seeds = usable_web_seeds(web_seeds)
            torrent_path, info_hash = generator.create_torrent(
                file_path,
                web_seeds=web_seeds,
            )

            # Register in manifest
            manifest = get_cluster_manifest()
            file_size = file_path.stat().st_size
            piece_size = max(1, int(generator.piece_size or 262144))

            manifest.register_torrent(
                info_hash=info_hash,
                file_path=str(file_path),
                torrent_path=str(torrent_path),
                file_size=file_size,
                piece_size=piece_size,
                piece_count=(file_size + piece_size - 1) // piece_size,
                web_seeds=web_seeds,
            )

            logger.info(f"Created and registered torrent: {info_hash[:16]}... for {file_path.name}")
            return torrent_path, info_hash, ""

        except Exception as e:  # noqa: BLE001
            return None, None, str(e)

    async def download_batch(
        self,
        file_sources: dict[str, list[str]],
        output_dir: Path,
        category: str | None = "games",
        expected_checksums: dict[str, str] | None = None,
        expected_sizes: dict[str, int] | None = None,
    ) -> SyncResult:
        """Download multiple files using aria2 with a URL list file.

        Files that are already there stay as they are and count as failed. So does a file without a
        checksum or size to compare it with, as aria2 doesn't always notice that a download broke off.

        Args:
            file_sources: Dict mapping filenames to list of source URLs
            output_dir: Directory to save files
            category: Category subdirectory (games, models, training, elo)
            expected_checksums: Optional dict mapping filenames to SHA256 checksums
            expected_sizes: Optional dict mapping filenames to their size in bytes

        Returns:
            SyncResult with download statistics
        """
        if not file_sources:
            return SyncResult(success=True)

        if reason := self.why_not():
            return SyncResult(success=False, files_failed=len(file_sources), errors=[reason])

        start_time = time.time()
        category_dir = output_dir if not category else output_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)
        checksums, sizes = expected_checksums or {}, expected_sizes or {}

        # Validate filenames and URLs before building aria2 input file to prevent
        # path traversal and aria2 option-line injection (e.g. embedded newlines).
        valid_entries: dict[str, list[str]] = {}
        rejected_errors: list[str] = []
        rejected_count = 0
        for filename, sources in file_sources.items():
            if not _is_safe_filename(filename):
                rejected_count += 1
                rejected_errors.append(f"Rejected unsafe filename: {filename!r}")
                continue
            safe_urls = [src for src in sources if _is_safe_url(src)]
            if not safe_urls:
                rejected_count += 1
                rejected_errors.append(f"No valid URLs for: {filename}")
                continue
            valid_entries[filename] = safe_urls

        if not valid_entries:
            return SyncResult(
                success=False,
                files_failed=rejected_count,
                duration_seconds=time.time() - start_time,
                errors=rejected_errors,
                method="aria2",
            )

        # Mirrors of one file only get the token if all of them are data servers
        input_list = "".join(
            aria2_input_entry(sources, filename, headers=self._auth_headers(*sources))
            for filename, sources in valid_entries.items()
        )
        # Not where the files belong: aria2 would continue different files with the same names, and
        # only what is in this folder afterwards was really fetched
        with tempfile.TemporaryDirectory(dir=category_dir, prefix=".download.") as temporary:
            errors, ended = await self._fetch_batch(input_list, len(valid_entries), Path(temporary))
            files_synced = bytes_transferred = 0
            for filename in valid_entries:
                copy, target = Path(temporary, filename), category_dir / filename
                expected = checksums.get(filename) if self.config.verify_checksum else None
                expected_size = sizes.get(filename)
                if not copy.is_file():
                    errors.append(f"Failed to download: {filename}")
                elif Path(f"{copy}.aria2").exists() or not (ended or expected):
                    errors.append(f"Incomplete download: {filename}")
                elif not (expected or expected_size):
                    errors.append(f"Neither size nor checksum known: {filename}")
                elif expected_size and copy.stat().st_size != expected_size:
                    errors.append(f"Incomplete download: {filename}")
                elif expected and not verify_file_checksum(copy, expected):
                    logger.warning(f"Checksum mismatch for {filename}, expected {expected[:16]}...")
                    errors.append(f"Checksum mismatch: {filename}")
                elif target.exists():
                    errors.append(f"Already here, kept: {filename}")
                else:
                    size = copy.stat().st_size
                    copy.replace(target)
                    _cleanup_sqlite_sidecars(target)
                    files_synced += 1
                    bytes_transferred += size

        files_failed = len(file_sources) - files_synced
        return SyncResult(
            success=files_failed == 0,
            files_synced=files_synced,
            files_failed=files_failed,
            bytes_transferred=bytes_transferred,
            duration_seconds=time.time() - start_time,
            errors=[*rejected_errors, *errors],
        )

    async def _fetch_batch(self, input_list: str, count: int, directory: Path) -> tuple[list[str], bool]:
        """Run aria2c on an input list. Return what went wrong, and whether it ended by itself.

        If its time is up, it does too, and leaves a file ending in .aria2 beside each incomplete one.
        If it had to be killed, only a checksum can tell whether a file is complete.
        """
        process: asyncio.subprocess.Process | None = None
        try:
            # Base timeout + per-file overhead, capped to prevent hour-long stalls
            per_file_timeout = min(self.config.timeout, MAX_PER_FILE_TIMEOUT)
            total_timeout = min(self.config.timeout + (per_file_timeout * min(count, 50)), MAX_BATCH_TIMEOUT)

            started = time.monotonic()
            process = await asyncio.create_subprocess_exec(
                *self._build_aria2_command(directory, url_file=Path("-")),
                f"--stop={max(1, int(total_timeout))}",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _stdout, stderr = await asyncio.wait_for(
                process.communicate(input=input_list.encode()),
                timeout=total_timeout + STOP_GRACE,
            )
            if process.returncode and time.monotonic() - started >= total_timeout:
                return ["Batch download timeout"], True
            return ([_decode_stderr(stderr, 500)] if process.returncode else []), True
        except asyncio.CancelledError:
            await _reap_process(process)
            raise
        except Exception as e:  # noqa: BLE001
            await _reap_process(process)
            return ["Batch download timeout" if isinstance(e, asyncio.TimeoutError) else str(e)], False

    async def sync_games(
        self,
        source_urls: list[str],
        local_dir: Path,
        max_age_hours: float = 168,  # 1 week
        dry_run: bool = False,
    ) -> SyncResult:
        """Copy the game databases of each source into a folder of its own.

        Files with the same name on two computers are different databases, so they are never
        mixed. If a newer copy lacks games of the earlier one from that source, both stay.

        Args:
            source_urls: List of data server URLs
            local_dir: Local directory to sync to, with one folder for each source
            max_age_hours: Only sync files newer than this
            dry_run: If True, just report what would be synced

        Returns:
            SyncResult with sync statistics
        """
        start_time = time.time()

        # Discover all sources
        inventories, _file_sources = await self.discover_sources(source_urls)

        if not inventories:
            return SyncResult(
                success=False,
                errors=["No reachable sources found"],
                duration_seconds=time.time() - start_time,
            )

        # Here, as app.coordination imports this package
        from app.coordination.backup_databases import SECOND_FOLDER
        from app.coordination.database_downloads import INSTALL_ERRORS, address_folder, install_download

        # Filter to games category and by age
        cutoff_time = time.time() - (max_age_hours * 3600)
        category_dir = self._resolve_category_dir(local_dir, "games")
        games_to_sync: list[tuple[Path, dict[str, FileInfo]]] = []

        for inventory in inventories:
            address = urlsplit(inventory.url)
            source_dir = category_dir / address_folder(address.hostname or "", address.port)
            files = {}
            for file_info in inventory.files.values():
                if file_info.category != "games" or not file_info.name.endswith(".db"):
                    continue
                if file_info.mtime < cutoff_time or not _is_safe_filename(file_info.name):
                    continue

                # Check if we already have this file, or a copy that couldn't replace the earlier one
                copies = (source_dir / file_info.name, source_dir / SECOND_FOLDER / file_info.name)
                if any(copy.exists() and copy.stat().st_mtime >= file_info.mtime for copy in copies):
                    continue
                files[file_info.name] = file_info
            if files:
                games_to_sync.append((source_dir, files))

        found = sum(len(files) for _, files in games_to_sync)
        if not found:
            return SyncResult(
                success=True,
                duration_seconds=time.time() - start_time,
            )

        logger.info(f"Found {found} game files to sync")

        if dry_run:
            return SyncResult(
                success=True,
                files_synced=0,
                files_failed=found,  # Reported as "would sync"
                duration_seconds=time.time() - start_time,
            )

        synced = size = 0
        errors: list[str] = []
        for source_dir, files in games_to_sync:
            source_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=source_dir, prefix=".download.") as temporary:
                result = await self.download_batch(
                    {name: info.sources for name, info in files.items()},
                    Path(temporary),
                    None,
                    expected_checksums={name: info.checksum for name, info in files.items() if info.checksum},
                    expected_sizes={name: info.size_bytes for name, info in files.items()},
                )
                errors.extend(result.errors)
                for name in files:
                    copy = Path(temporary, name)
                    if not copy.is_file() or Path(f"{copy}.aria2").exists():  # Not or only partly there
                        continue
                    copy_size = copy.stat().st_size
                    try:
                        await install_download(copy, source_dir / name)
                    except INSTALL_ERRORS as e:
                        logger.error(f"Kept {source_dir / name}, the new copy isn't stored: {e}")
                        errors.append(f"Not stored: {name}: {e}")
                        continue
                    synced += 1
                    size += copy_size

        return SyncResult(
            success=synced == found,
            files_synced=synced,
            files_failed=found - synced,
            bytes_transferred=size,
            duration_seconds=time.time() - start_time,
            errors=errors,
        )

    async def sync_models(
        self,
        source_urls: list[str],
        local_dir: Path,
        patterns: list[str] | None = None,
        dry_run: bool = False,
    ) -> SyncResult:
        """Fetch the models that this computer doesn't have.

        It never replaces one of ours, and reports those that differ from a source.
        """
        start_time = time.time()

        inventories, _file_sources = await self.discover_sources(source_urls)

        if not inventories:
            return SyncResult(
                success=False,
                errors=["No reachable sources found"],
                duration_seconds=time.time() - start_time,
            )

        models_to_sync: dict[str, FileInfo] = {}
        kept: set[str] = set()

        category_dir = self._resolve_category_dir(local_dir, "models")

        for inventory in inventories:
            for file_info in inventory.files.values():
                if file_info.category != "models":
                    continue
                if patterns and not any(fnmatch.fnmatch(file_info.name, pattern) for pattern in patterns):
                    continue

                local_path = category_dir / file_info.name
                if local_path.exists():
                    # Check if remote is newer or different size
                    local_stat = local_path.stat()
                    same_size = file_info.size_bytes <= 0 or local_stat.st_size == file_info.size_bytes
                    if local_stat.st_mtime < file_info.mtime or not same_size:
                        kept.add(file_info.name)
                    continue

                _want(models_to_sync, file_info)

        # Before the rest, so that callers try their next way as long as downloads are off
        if (models_to_sync or kept) and not dry_run and (reason := self.why_not()):
            return SyncResult(
                success=False,
                files_failed=len(models_to_sync) + len(kept),
                errors=[reason],
                duration_seconds=time.time() - start_time,
            )

        notes = [f"Kept our {name}, a source has a different one" for name in sorted(kept)]
        for note in notes:
            logger.warning(note)

        if not models_to_sync:
            return SyncResult(
                success=True,
                errors=notes,
                duration_seconds=time.time() - start_time,
            )

        logger.info(f"Found {len(models_to_sync)} model files to sync")

        if dry_run:
            return SyncResult(
                success=True,
                files_failed=len(models_to_sync),
                duration_seconds=time.time() - start_time,
            )

        result = await self.download_batch(
            {name: info.sources for name, info in models_to_sync.items()},
            category_dir,
            None,
            expected_checksums={name: info.checksum for name, info in models_to_sync.items() if info.checksum},
            expected_sizes={name: info.size_bytes for name, info in models_to_sync.items()},
        )
        result.errors.extend(notes)
        return result

    async def sync_training_data(
        self,
        source_urls: list[str],
        local_dir: Path,
        max_age_hours: float = 24,
        dry_run: bool = False,
    ) -> SyncResult:
        """Sync training data batches from multiple sources."""
        start_time = time.time()

        inventories, _file_sources = await self.discover_sources(source_urls)

        if not inventories:
            return SyncResult(
                success=False,
                errors=["No reachable sources found"],
                duration_seconds=time.time() - start_time,
            )

        cutoff_time = time.time() - (max_age_hours * 3600)
        training_to_sync: dict[str, FileInfo] = {}

        category_dir = self._resolve_category_dir(local_dir, "training")

        for inventory in inventories:
            for file_info in inventory.files.values():
                if file_info.category != "training":
                    continue
                if file_info.mtime < cutoff_time:
                    continue

                local_path = category_dir / file_info.name
                if local_path.exists():
                    continue

                _want(training_to_sync, file_info)

        if not training_to_sync:
            return SyncResult(
                success=True,
                duration_seconds=time.time() - start_time,
            )

        logger.info(f"Found {len(training_to_sync)} training files to sync")

        if dry_run:
            return SyncResult(
                success=True,
                files_failed=len(training_to_sync),
                duration_seconds=time.time() - start_time,
            )

        return await self.download_batch(
            {name: info.sources for name, info in training_to_sync.items()},
            category_dir,
            None,
            expected_checksums={name: info.checksum for name, info in training_to_sync.items() if info.checksum},
            expected_sizes={name: info.size_bytes for name, info in training_to_sync.items()},
        )

    async def full_cluster_sync(
        self,
        source_urls: list[str],
        local_dir: Path,
        categories: list[str] | None = None,
        dry_run: bool = False,
    ) -> dict[str, SyncResult]:
        """Sync all data categories from cluster.

        Args:
            source_urls: List of data server URLs
            local_dir: Local base directory
            categories: Categories to sync (default: all)
            dry_run: If True, just report what would be synced

        Returns:
            Dict mapping category to SyncResult
        """
        if categories is None:
            categories = ["games", "models", "training"]

        results = {}

        if "games" in categories:
            results["games"] = await self.sync_games(
                source_urls, local_dir, dry_run=dry_run
            )

        if "models" in categories:
            results["models"] = await self.sync_models(
                source_urls, local_dir, dry_run=dry_run
            )

        if "training" in categories:
            results["training"] = await self.sync_training_data(
                source_urls, local_dir, dry_run=dry_run
            )

        return results


    async def download_with_range(
        self,
        url: str,
        output_path: Path,
        expected_size: int | None = None,
        expected_checksum: str | None = None,
        resume: bool = True,
    ) -> tuple[bool, int, str]:
        """Download file with HTTP Range request support for resumable downloads.

        Uses HTTP Range headers to resume interrupted downloads from where they
        left off. Ideal for large files over unreliable connections where BitTorrent
        peers are unavailable.

        Keywords for searchability:
        - HTTP Range request / partial download
        - resume interrupted download
        - byte range download
        - partial content / 206 response

        Args:
            url: URL to download from
            output_path: Local destination path
            expected_size: Expected file size (for progress tracking)
            expected_checksum: Optional SHA256 checksum for verification
            resume: Whether to resume from existing partial file

        Returns:
            Tuple of (success, bytes_downloaded, error_message)

        Example:
            transport = Aria2Transport()
            success, size, error = await transport.download_with_range(
                "http://node:8766/models/large_model.pth",
                Path("/data/models/large_model.pth"),
                expected_size=500_000_000,  # 500MB
                resume=True,
            )
        """
        if reason := self.why_not():
            return False, 0, reason

        if not _is_safe_url(url):
            return False, 0, f"Invalid download URL: {url!r}"

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Check for existing partial file
        start_byte = 0
        if resume and output_path.exists():
            start_byte = output_path.stat().st_size
            if expected_size and start_byte >= expected_size:
                # File already complete, verify checksum
                if expected_checksum:
                    if verify_file_checksum(output_path, expected_checksum):
                        return True, start_byte, ""
                    else:
                        # Checksum mismatch, re-download
                        logger.warning(
                            f"Existing file checksum mismatch, re-downloading: {output_path.name}"
                        )
                        output_path.unlink(missing_ok=True)
                        start_byte = 0
                elif start_byte == expected_size:
                    return True, start_byte, ""
                else:
                    output_path.unlink(missing_ok=True)
                    start_byte = 0
            elif start_byte > 0:
                logger.info(
                    f"Resuming download from byte {start_byte} "
                    f"({start_byte / 1024 / 1024:.1f}MB)"
                )

        # Build aria2c command with Range support
        cmd = [
            "aria2c",
            f"--max-connection-per-server={self.config.connections_per_server}",
            f"--split={self.config.split}",
            f"--min-split-size={self.config.min_split_size}",
            f"--connect-timeout={self.config.connect_timeout}",
            f"--timeout={self.config.timeout}",
            f"--retry-wait={self.config.retry_wait}",
            f"--max-tries={self.config.max_tries}",
            f"--dir={output_path.parent}",
            "--input-file=-",
            "--file-allocation=falloc",
            "--console-log-level=warn",
            "--summary-interval=0",
            "--continue=true" if resume else "--continue=false",
            "--auto-file-renaming=false",  # Don't rename on conflict
            "--follow-torrent=false",
            "--follow-metalink=false",
        ]
        if not resume:
            cmd.append("--allow-overwrite=true")

        # Add Range header if resuming
        headers = self._auth_headers(url)
        if resume and start_byte > 0:
            headers["Range"] = f"bytes={start_byte}-"

        entry = aria2_input_entry([url], output_path.name, headers=headers)

        process: asyncio.subprocess.Process | None = None
        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _stdout, stderr = await asyncio.wait_for(
                process.communicate(input=entry.encode()),
                timeout=self.config.timeout,
            )

            if process.returncode == 0 and output_path.exists():
                final_size = output_path.stat().st_size

                # Verify checksum if provided
                if expected_checksum and self.config.verify_checksum and not verify_file_checksum(output_path, expected_checksum):
                    actual = compute_file_checksum(
                        output_path, chunk_size=LARGE_CHUNK_SIZE, truncate=len(expected_checksum)
                    )
                    logger.warning(
                        f"Checksum mismatch for {output_path.name}: "
                        f"expected {expected_checksum[:16]}..., got {actual[:16]}..."
                    )
                    output_path.unlink(missing_ok=True)
                    return False, 0, "Checksum mismatch"

                if not resume:
                    _cleanup_sqlite_sidecars(output_path)
                return True, final_size, ""
            else:
                error = _decode_stderr(stderr)
                return False, 0, error

        except asyncio.TimeoutError:
            await _reap_process(process)
            # Save progress for resume
            if output_path.exists():
                current_size = output_path.stat().st_size
                return False, current_size, f"Download timeout (saved {current_size} bytes for resume)"
            return False, 0, "Download timeout"
        except asyncio.CancelledError:
            await _reap_process(process)
            raise
        except Exception as e:  # noqa: BLE001
            await _reap_process(process)
            return False, 0, str(e)[:200]

    async def check_range_support(self, url: str) -> bool:
        """Check if server supports HTTP Range requests.

        Args:
            url: URL to check

        Returns:
            True if server supports Range requests (returns 206 Partial Content)
        """
        try:
            session = await self._get_session()
            if session:
                headers = {"Range": "bytes=0-0", **self._auth_headers(url)}
                async with session.head(url, headers=headers, timeout=10) as resp:
                    # 206 = Partial Content (Range supported)
                    # 200 with Accept-Ranges header also indicates support
                    if resp.status == 206:
                        return True
                    accept_ranges = (resp.headers.get("Accept-Ranges") or "").strip().lower()
                    if resp.status == 200 and accept_ranges == "bytes":
                        return True
            return False
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Range support check failed for {url}: {e}")
            return False

    async def download_with_smart_resume(
        self,
        sources: list[str],
        output_path: Path,
        expected_size: int | None = None,
        expected_checksum: str | None = None,
    ) -> tuple[bool, int, str]:
        """Download with automatic method selection based on server capabilities.

        Checks for Range support, then uses the best available method:
        1. HTTP Range requests (if supported) - fastest for partial resume
        2. aria2 multi-connection download - parallel chunks
        3. BitTorrent (if available) - resilient for very large files

        Keywords for searchability:
        - smart download / intelligent resume
        - automatic method selection
        - adaptive download

        Args:
            sources: List of mirror URLs to try
            output_path: Local destination path
            expected_size: Expected file size
            expected_checksum: Optional SHA256 checksum

        Returns:
            Tuple of (success, bytes_downloaded, error_message)
        """
        # Before it removes a wrong file below
        if reason := self.why_not():
            return False, 0, reason

        output_path = Path(output_path)

        # Check existing partial download
        existing_size = 0
        if output_path.exists():
            existing_size = output_path.stat().st_size
            if expected_size and existing_size >= expected_size:
                if expected_checksum:
                    if verify_file_checksum(output_path, expected_checksum):
                        return True, existing_size, ""
                    # Oversized or corrupted file: remove so we don't send invalid Range past EOF
                    output_path.unlink(missing_ok=True)
                    existing_size = 0
                elif existing_size > expected_size:
                    output_path.unlink(missing_ok=True)
                    existing_size = 0

        # Try each source until success
        for url in sources:
            try:
                # Check if server supports Range requests
                supports_range = await self.check_range_support(url)

                if supports_range and existing_size > 0:
                    logger.info(f"Using HTTP Range resume for {output_path.name}")
                    success, size, error = await self.download_with_range(
                        url,
                        output_path,
                        expected_size=expected_size,
                        expected_checksum=expected_checksum,
                        resume=True,
                    )
                    if success:
                        return success, size, error
                else:
                    # Use standard aria2 multi-connection download
                    success, size, error = await self.download_file(
                        sources=[url],
                        output_dir=output_path.parent,
                        filename=output_path.name,
                        expected_checksum=expected_checksum,
                        expected_size=expected_size,
                    )
                    if success:
                        return success, size, error

            except Exception as e:  # noqa: BLE001
                logger.debug(f"Download from {url} failed: {e}")
                continue

        return False, 0, "All download sources failed"


# Factory function for integration with unified_data_sync
def create_aria2_transport(config: dict[str, Any] | None = None) -> Aria2Transport:
    """Create an Aria2Transport instance from config dict."""
    if config:
        aria2_config = Aria2Config(
            connections_per_server=config.get("connections_per_server", 16),
            split=config.get("split", 16),
            max_concurrent_downloads=config.get("max_concurrent_downloads", 5),
            timeout=config.get("timeout", 300),
            data_server_port=config.get("data_server_port", 8766),
        )
        return Aria2Transport(aria2_config)
    return Aria2Transport()
