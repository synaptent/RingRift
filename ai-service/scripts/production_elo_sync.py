#!/usr/bin/env python3
"""Pull Elo databases from cluster coordinator to production web server.

This script is designed to run on the production web server (ringrift.ai)
to sync Elo data from the training cluster coordinator (mac-studio).

The production server is NOT part of the P2P cluster, so it needs to
pull data via HTTP from the coordinator's P2P endpoints.

Usage:
    python scripts/production_elo_sync.py

    # With custom coordinator URL
    RINGRIFT_COORDINATOR_URL=http://100.107.168.125:8770 python scripts/production_elo_sync.py

Cron (every 5 minutes):
    */5 * * * * cd /home/ubuntu/ringrift/ai-service && /usr/bin/python3 scripts/production_elo_sync.py >> /home/ubuntu/ringrift/ai-service/logs/elo-sync.log 2>&1

Environment Variables:
    RINGRIFT_COORDINATOR_URL: Coordinator P2P URL (default: http://100.107.168.125:8770)
    RINGRIFT_ELO_SYNC_TIMEOUT: Request timeout in seconds (default: 30)

Databases Synced:
    - unified_elo.db: Master Elo ratings (~1-2 MB)
    - elo_progress.db: Progress snapshots over time (~40 KB)
"""

import asyncio
import os
import sqlite3
import sys
import tempfile
from contextlib import closing, suppress
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config.cluster_auth import cluster_auth_headers  # noqa: E402
from app.utils.sqlite_utils import SQLITE_SIDECAR_SUFFIXES  # noqa: E402

# Default coordinator URL (mac-studio Tailscale IP)
DEFAULT_COORDINATOR_URL = "http://100.107.168.125:8770"

# Sync timeout in seconds
DEFAULT_TIMEOUT = 30


def get_coordinator_url() -> str:
    """Get the coordinator URL from environment or default."""
    return os.environ.get("RINGRIFT_COORDINATOR_URL", DEFAULT_COORDINATOR_URL)


def get_timeout() -> int:
    """Get the sync timeout from environment or default."""
    try:
        return int(os.environ.get("RINGRIFT_ELO_SYNC_TIMEOUT", DEFAULT_TIMEOUT))
    except ValueError:
        return DEFAULT_TIMEOUT


def atomic_write(path: Path, content: bytes) -> None:
    """Atomically write verified content to a file using temp-dir staging + os.replace.

    For SQLite ``.db`` targets, verifies the SQLite header and ``PRAGMA quick_check``
    before replacing the live file, then removes stale SQLite sidecars so old WAL
    frames cannot replay over the newly synced database.
    Sets file permissions to 644 for readability by the web server.
    """
    is_sqlite = path.suffix.lower() == ".db"
    if is_sqlite and (len(content) < 100 or content[:16] != b"SQLite format 3\x00"):
        raise sqlite3.DatabaseError(f"Downloaded {path.name} is not a valid SQLite database")

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as tmp_dir:
        staged = Path(tmp_dir) / path.name
        with open(staged, "wb") as tmp:
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())

        if is_sqlite:
            with closing(
                sqlite3.connect(f"{staged.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
            ) as conn:
                check = conn.execute("PRAGMA quick_check").fetchall()
            if check != [("ok",)]:
                raise sqlite3.DatabaseError(f"{path.name} quick_check failed: {check}")

        # Set readable permissions before replace so web server can read it
        staged.chmod(0o644)
        os.replace(staged, path)

    if is_sqlite:
        for suffix in SQLITE_SIDECAR_SUFFIXES:
            with suppress(OSError):
                path.with_name(f"{path.name}{suffix}").unlink(missing_ok=True)


async def pull_database(
    session,
    coordinator_url: str,
    endpoint: str,
    local_path: Path,
    db_name: str,
) -> bool:
    """Pull a single database from the coordinator.

    Args:
        session: aiohttp ClientSession
        coordinator_url: Base URL of the coordinator
        endpoint: API endpoint for the database
        local_path: Local path to save the database
        db_name: Human-readable database name for logging

    Returns:
        True if sync succeeded, False otherwise
    """
    url = f"{coordinator_url}{endpoint}"
    try:
        async with session.get(url, headers=cluster_auth_headers(url)) as resp:
            if resp.status == 200:
                content = await resp.read()
                if content:
                    atomic_write(local_path, content)
                    print(f"[{datetime.now().isoformat()}] Synced {db_name}: {len(content):,} bytes")
                    return True
                else:
                    print(f"[{datetime.now().isoformat()}] WARNING: {db_name} returned empty content")
                    return False
            elif resp.status == 404:
                print(f"[{datetime.now().isoformat()}] INFO: {db_name} not found on coordinator (404)")
                return False
            else:
                print(f"[{datetime.now().isoformat()}] ERROR: Failed to sync {db_name}: HTTP {resp.status}")
                return False
    except Exception as e:
        print(f"[{datetime.now().isoformat()}] ERROR: Failed to sync {db_name}: {e}")
        return False


async def pull_elo_databases() -> tuple[bool, bool]:
    """Pull both Elo databases from the cluster coordinator.

    Returns:
        Tuple of (unified_elo_success, elo_progress_success)
    """
    try:
        import aiohttp
    except ImportError:
        print(f"[{datetime.now().isoformat()}] ERROR: aiohttp not installed. Run: pip install aiohttp")
        return False, False

    coordinator_url = get_coordinator_url()
    timeout = get_timeout()
    local_data_dir = Path("data")

    print(f"[{datetime.now().isoformat()}] Starting Elo sync from {coordinator_url}")

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=timeout)
    ) as session:
        # Pull unified_elo.db
        unified_success = await pull_database(
            session,
            coordinator_url,
            "/elo/sync/db",
            local_data_dir / "unified_elo.db",
            "unified_elo.db",
        )

        # Pull elo_progress.db
        progress_success = await pull_database(
            session,
            coordinator_url,
            "/elo/progress/db",
            local_data_dir / "elo_progress.db",
            "elo_progress.db",
        )

    # Summary
    if unified_success and progress_success:
        print(f"[{datetime.now().isoformat()}] Sync completed successfully")
    elif unified_success or progress_success:
        print(f"[{datetime.now().isoformat()}] Sync partially completed")
    else:
        print(f"[{datetime.now().isoformat()}] Sync failed")

    return unified_success, progress_success


def main() -> int:
    """Main entry point."""
    unified_success, progress_success = asyncio.run(pull_elo_databases())

    # Return exit code based on success
    if unified_success:
        return 0  # Success (unified_elo.db is critical)
    else:
        return 1  # Failure


if __name__ == "__main__":
    sys.exit(main())
