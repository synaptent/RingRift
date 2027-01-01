#!/usr/bin/env python3
"""
Elo Database Synchronization Service

Keeps unified_elo.db synchronized across all cluster nodes.
Matches and databases travel by HTTP.

Architecture:
- The coordinator (configured in distributed_hosts.yaml) is the authoritative Elo source
- Each node runs this script as a daemon to push new matches
- Coordinator adds the new matches and rates each one
- A node that pulls adds the coordinator's matches and takes over its ratings. Its own
  newer matches stay, and are rated on top

Usage:
    # Run as sync daemon (worker mode) - auto-discovers coordinator:
    python elo_db_sync.py --mode worker --interval 300

    # Run as coordinator (receives and merges):
    python elo_db_sync.py --mode coordinator --port 8766

    # One-time sync (pull latest from coordinator):
    python elo_db_sync.py --mode pull

    # One-time sync (push local changes to coordinator):
    python elo_db_sync.py --mode push

    # Cluster-wide sync (push to all reachable nodes):
    python elo_db_sync.py --mode cluster-sync

    # Check sync status across cluster:
    python elo_db_sync.py --mode status

The coordinator listens on loopback and Tailscale only. Everything except
GET /health needs the cluster token, which the other modes send; see
docs/infrastructure/P2P_ORCHESTRATOR_AUTH.md for where to put it.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import sqlite3
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import (
    ThreadPoolExecutor,
    TimeoutError as FuturesTimeoutError,
    as_completed,
)
from contextlib import closing, suppress
from datetime import datetime
from pathlib import Path
from typing import Any

# Add ai-service to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config.cluster_auth import load_cluster_auth_token
from app.config.cluster_listener import ClusterTokenHandler, serve_private_http
from app.distributed.aria2_transport import data_server_headers
from app.utils.file_utils import atomic_write
from app.utils.sqlite_utils import (
    SQLITE_SIDECAR_SUFFIXES,
    open_readonly_sqlite,
    write_sqlite_snapshot,
)
from app.training.elo_aliases import resolve_participant_alias
from app.training.elo_match_layout import iso_timestamp, normalize_match, table_columns
from app.training.elo_merge import merge_matches, take_in_database

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = ROOT / "data" / "unified_elo.db"
SYNC_STATE_FILE = ROOT / "data" / "elo_sync_state.json"
HOSTS_CONFIG = ROOT / "config" / "distributed_hosts.yaml"

# Default coordinator fallback (if config unavailable)
DEFAULT_COORDINATOR_HOST = "macbook-pro"
DEFAULT_PORT = 8766

# Transport timeouts
TAILSCALE_TIMEOUT = 10
HTTP_TIMEOUT = 30

# A match is stamped a little before it is saved, so each push looks back this
# far past the previous one. Matches sent twice are dropped by their id.
SYNC_OVERLAP_SEC = 60


# ============================================
# Host Configuration Loading
# ============================================

# Try to use unified hosts module
try:
    from scripts.lib.hosts import get_elo_sync_config, get_host, get_hosts
    USE_UNIFIED_HOSTS = True
except ImportError:
    USE_UNIFIED_HOSTS = False


def load_hosts_config() -> dict[str, Any]:
    """Load cluster hosts from distributed_hosts.yaml."""
    # Prefer unified hosts module
    if USE_UNIFIED_HOSTS:
        hosts = {}
        for h in get_hosts():
            hosts[h.name] = {
                'ssh_host': h.ssh_host,
                'tailscale_ip': h.tailscale_ip,
                'ssh_user': h.ssh_user,
                'status': h.status,
                'role': h.role,
            }
        return hosts

    # Fallback to direct YAML loading
    if not HOSTS_CONFIG.exists():
        return {}

    try:
        import yaml
        with open(HOSTS_CONFIG) as f:
            config = yaml.safe_load(f)
        return config.get('hosts', {})
    except ImportError:
        # Fallback: parse YAML manually for basic fields
        hosts = {}
        current_host = None
        with open(HOSTS_CONFIG) as f:
            for line in f:
                line = line.rstrip()
                if line.startswith('  ') and ':' in line and not line.startswith('    '):
                    # Host name line
                    current_host = line.strip().rstrip(':')
                    hosts[current_host] = {}
                elif current_host and line.startswith('    ') and ':' in line:
                    # Property line
                    key, _, value = line.strip().partition(':')
                    value = value.strip().strip('"\'')
                    if value.isdigit():
                        value = int(value)
                    hosts[current_host][key] = value
        return hosts
    except Exception as e:
        print(f"Warning: Could not load hosts config: {e}")
        return {}


def get_coordinator_address() -> tuple[str, int]:
    """Get coordinator address from config or use environment variable.

    Priority:
    1. Environment variable ELO_COORDINATOR_IP
    2. Unified hosts module (elo_sync config)
    3. Config file (elo_sync.coordinator)
    4. Error if none is set
    """
    # Check environment variable first
    env_ip = os.environ.get('ELO_COORDINATOR_IP')
    if env_ip:
        return env_ip, DEFAULT_PORT

    # Prefer unified hosts module
    if USE_UNIFIED_HOSTS:
        try:
            elo_config = get_elo_sync_config()
            if elo_config and elo_config.coordinator:
                coord_host = get_host(elo_config.coordinator)
                if coord_host:
                    ip = coord_host.tailscale_ip or coord_host.ssh_host
                    if ip:
                        return ip, elo_config.sync_port
        except Exception as e:
            print(f"[Script] Warning: Error getting coordinator from unified hosts: {e}")

    # Fallback to direct config loading
    hosts = load_hosts_config()
    if not hosts:
        print("[Script] Warning: No config found and ELO_COORDINATOR_IP not set")
        return None, DEFAULT_PORT

    # Get coordinator from config
    if not HOSTS_CONFIG.exists():
        print("[Script] Warning: Config file missing and ELO_COORDINATOR_IP not set")
        return None, DEFAULT_PORT

    try:
        import yaml
        with open(HOSTS_CONFIG) as f:
            config = yaml.safe_load(f) or {}

        coordinator_name = config.get('elo_sync', {}).get('coordinator')
        if not coordinator_name:
            print("[Script] Warning: No coordinator specified in config and ELO_COORDINATOR_IP not set")
            return None, DEFAULT_PORT

        # Get coordinator host info
        coord_host = hosts.get(coordinator_name)
        if not coord_host:
            print(f"[Script] Warning: Coordinator '{coordinator_name}' not found in hosts")
            return None, DEFAULT_PORT

        # Prefer Tailscale IP
        ip = coord_host.get('tailscale_ip') or coord_host.get('ssh_host')
        if not ip:
            print(f"[Script] Warning: No IP found for coordinator '{coordinator_name}'")
            return None, DEFAULT_PORT

        port = config.get('elo_sync', {}).get('sync_port', DEFAULT_PORT)
        return ip, port

    except Exception as e:
        print(f"[Script] Error loading coordinator from config: {e}")
        print("[Script] Set ELO_COORDINATOR_IP environment variable to override")
        return None, DEFAULT_PORT


def get_all_sync_targets() -> list[dict[str, Any]]:
    """Get all nodes that should receive Elo sync."""
    hosts = load_hosts_config()
    targets = []

    for name, config in hosts.items():
        if config.get('status') == 'terminated':
            continue

        # Get best IP (prefer Tailscale)
        ip = config.get('tailscale_ip') or config.get('ssh_host')
        if not ip:
            continue

        targets.append({
            'name': name,
            'ip': ip,
            'port': config.get('worker_port', DEFAULT_PORT),
            'tailscale_ip': config.get('tailscale_ip'),
            'ssh_host': config.get('ssh_host'),
        })

    return targets


def cluster_request(url: str, matches: list[dict] | None = None) -> urllib.request.Request:
    """Build a request that carries the cluster token, or a POST if there are matches to send.

    The token stays behind if the server redirects elsewhere, and is left out
    altogether if the address is not a private one.
    """
    request = urllib.request.Request(url)
    if matches is not None:
        request.data = json.dumps(matches).encode()
        request.add_header('Content-Type', 'application/json')
    for name, value in data_server_headers(url).items():
        request.add_unredirected_header(name, value)
    return request


def check_node_reachable(ip: str, port: int = DEFAULT_PORT, timeout: int = 5) -> bool:
    """Check if a node's sync endpoint is reachable."""
    try:
        request = cluster_request(f"http://{ip}:{port}/status")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status == 200
    except (ConnectionError, TimeoutError, urllib.error.URLError, OSError):
        return False


def get_db_hash(db_path: Path) -> str:
    """Get hash of match_history for change detection."""
    with closing(open_readonly_sqlite(db_path, recover_hot_journal=True)) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*), MAX(timestamp) FROM match_history")
        count, max_ts = cursor.fetchone()
    return hashlib.md5(f"{count}:{max_ts}".encode()).hexdigest()


def get_new_matches(db_path: Path, since_timestamp: float) -> list[dict]:
    """Get matches added since a timestamp, in the form that normalize_match() returns."""
    with closing(open_readonly_sqlite(db_path, recover_hot_journal=True)) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        # SQLite sorts all text after all numbers, so compare like with like
        cursor.execute("""
            SELECT * FROM match_history
            WHERE CASE typeof(timestamp) WHEN 'text' THEN timestamp > ? ELSE timestamp > ? END
            ORDER BY timestamp
        """, (iso_timestamp(since_timestamp), since_timestamp))
        return [normalize_match(dict(row)) for row in cursor.fetchall()]


def get_last_sync_timestamp() -> float:
    """Get timestamp of last sync."""
    if SYNC_STATE_FILE.exists():
        with open(SYNC_STATE_FILE) as f:
            state = json.load(f)
            return state.get('last_sync_timestamp', 0)
    return 0


def save_sync_timestamp(ts: float):
    """Save timestamp of last sync."""
    state = {'last_sync_timestamp': ts, 'synced_at': datetime.now().isoformat()}
    with atomic_write(SYNC_STATE_FILE, mode="w", encoding="utf-8") as f:
        json.dump(state, f)


def resolve_alias(cursor: sqlite3.Cursor, participant_id: str) -> str:
    """Follow EloService's participant_aliases to the primary id of the same model."""
    return resolve_participant_alias(cursor, participant_id)


def merge_matches_into_db(db_path: Path, new_matches: list[dict]) -> int:
    """Add the matches that the database lacks, rate them, and return how many were added."""
    try:
        return merge_matches(db_path, new_matches)[0]
    except Exception as e:
        print(f"Error merging matches, rolled back: {e}")
        raise


def push_to_coordinator(coordinator: str, db_path: Path, port: int = 8766):
    """Push new matches to coordinator."""
    started = time.time()
    last_sync = get_last_sync_timestamp()
    new_matches = get_new_matches(db_path, last_sync)

    if not new_matches:
        print("No new matches to push")
        return

    print(f"Pushing {len(new_matches)} new matches to {coordinator}")

    # Send matches via HTTP POST
    req = cluster_request(f"http://{coordinator}:{port}/sync", new_matches)

    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            result = json.loads(response.read().decode())
            print(f"Coordinator accepted {result.get('inserted', 0)} matches")
            save_sync_timestamp(started - SYNC_OVERLAP_SEC)
    except Exception as e:
        print(f"Push failed: {e}")


def _snapshot_sqlite_file(source: Path, destination: Path) -> None:
    """Write a standalone, WAL-complete, integrity-checked snapshot of *source* to *destination*."""
    with tempfile.TemporaryDirectory(
        dir=destination.parent,
        prefix=f".{destination.name}.snapshot-",
    ) as tmp_dir:
        staged = Path(tmp_dir) / destination.name
        with (
            closing(open_readonly_sqlite(source, recover_hot_journal=True)) as src_conn,
            closing(sqlite3.connect(str(staged))) as dst_conn,
        ):
            write_sqlite_snapshot(src_conn, dst_conn)
        os.replace(str(staged), str(destination))
        for suffix in SQLITE_SIDECAR_SUFFIXES:
            with suppress(OSError):
                Path(f"{destination}{suffix}").unlink(missing_ok=True)


def pull_from_coordinator(coordinator: str, db_path: Path, port: int = DEFAULT_PORT):
    """Take over the coordinator's ratings and matches, as a push from there does.

    Matches that the coordinator does not have yet stay, and are rated on top. The
    database from before is saved as *.backup. It is only downloaded from the
    coordinator, because the databases of other nodes differ from it.
    """
    started = time.time()
    received = None
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        # Beside the database, because it becomes the database if there is none yet
        with (
            urllib.request.urlopen(
                cluster_request(f"http://{coordinator}:{port}/db"), timeout=HTTP_TIMEOUT
            ) as response,
            tempfile.NamedTemporaryFile(
                dir=db_path.parent, prefix=f"{db_path.name}.", suffix=".incoming", delete=False
            ) as file,
        ):
            received = Path(file.name)
            file.write(response.read())
        if db_path.exists():
            _snapshot_sqlite_file(db_path, Path(f"{db_path}.backup"))
        result = take_in_database(db_path, received)
    except Exception as e:
        print(f"Pull failed, so {db_path} was not changed: {e}")
        return
    finally:
        if received is not None:
            for suffix in ("", "-wal", "-shm", "-journal"):
                Path(f"{received}{suffix}").unlink(missing_ok=True)

    print(f"Pulled {result['added']} new matches and the ratings from {coordinator}")
    if result.get("dropped"):
        print(f"{len(result['dropped'])} ratings were dropped or lost games: "
              f"{', '.join(result['dropped'])}. {db_path}.backup has them until the next pull")
    if result["only_here"]:
        print(f"{result['only_here']} matches are only here. The next push sends them")
        # Also if an earlier push reached other nodes, but not the coordinator
        save_sync_timestamp(min(get_last_sync_timestamp(), result["only_here_since"] - 1))
    else:
        save_sync_timestamp(started - SYNC_OVERLAP_SEC)


class SyncHandler(ClusterTokenHandler):
    """HTTP handler for coordinator sync endpoint.

    Everything except a plain ``GET /health`` needs the cluster token.
    """

    db_path = DEFAULT_DB_PATH
    # Requests run in threads: one merge at a time, and none while the file is read
    db_lock = threading.Lock()
    # Metrics counters
    sync_requests_total = 0
    sync_matches_total = 0
    sync_errors_total = 0
    last_sync_timestamp = 0

    def do_POST(self):
        if self.path == '/sync':
            content_length = int(self.headers['Content-Length'])
            data = self.rfile.read(content_length)
            matches = json.loads(data.decode())

            try:
                with self.db_lock:
                    inserted = merge_matches_into_db(self.db_path, matches)
                    SyncHandler.sync_requests_total += 1
                    SyncHandler.sync_matches_total += inserted
                    SyncHandler.last_sync_timestamp = time.time()

                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'inserted': inserted}).encode())
            except Exception as e:
                SyncHandler.sync_errors_total += 1
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'error': str(e)}).encode())
        else:
            self.send_response(404)
            self.end_headers()

    def do_GET(self):
        if self.path == '/db':
            # Build a standalone, WAL-complete, integrity-checked SQLite snapshot
            # so concurrent WAL readers/writers cannot cause stale or torn downloads.
            try:
                with self.db_lock:
                    with tempfile.TemporaryDirectory(
                        dir=self.db_path.parent,
                        prefix=f".{self.db_path.name}.serve-",
                    ) as tmp_dir:
                        snapshot = Path(tmp_dir) / self.db_path.name
                        with (
                            closing(
                                open_readonly_sqlite(self.db_path, recover_hot_journal=True)
                            ) as src_conn,
                            closing(sqlite3.connect(str(snapshot))) as dst_conn,
                        ):
                            write_sqlite_snapshot(src_conn, dst_conn)
                        data = snapshot.read_bytes()
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'error': str(e)}).encode())
                return
            self.send_response(200)
            self.send_header('Content-Type', 'application/octet-stream')
            self.send_header('Content-Length', len(data))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == '/status':
            with closing(open_readonly_sqlite(self.db_path, recover_hot_journal=True)) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM match_history")
                match_count = cursor.fetchone()[0]
                cursor.execute("SELECT COUNT(*) FROM elo_ratings")
                model_count = cursor.fetchone()[0]

            status = {
                'matches': match_count,
                'models': model_count,
                'db_hash': get_db_hash(self.db_path),
                'timestamp': time.time()
            }

            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(status).encode())
        elif self.path == '/metrics':
            # Prometheus metrics endpoint
            self._serve_metrics()
        elif self.path == '/health':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({'status': 'healthy'}).encode())
        else:
            self.send_response(404)
            self.end_headers()

    def _serve_metrics(self):
        """Serve Prometheus-format metrics."""
        with closing(open_readonly_sqlite(self.db_path, recover_hot_journal=True)) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM match_history")
            match_count = cursor.fetchone()[0]
            cursor.execute("SELECT COUNT(*) FROM elo_ratings")
            model_count = cursor.fetchone()[0]
            active_models = model_count
            if 'archived_at' in table_columns(cursor, 'elo_ratings'):  # Added once models are culled
                cursor.execute("SELECT COUNT(*) FROM elo_ratings WHERE archived_at IS NULL OR archived_at = 0")
                active_models = cursor.fetchone()[0]

        db_size = self.db_path.stat().st_size if self.db_path.exists() else 0

        metrics = f"""# HELP ringrift_elo_matches_total Total number of matches in Elo database
# TYPE ringrift_elo_matches_total gauge
ringrift_elo_matches_total {match_count}

# HELP ringrift_elo_models_total Total number of models in Elo database
# TYPE ringrift_elo_models_total gauge
ringrift_elo_models_total {model_count}

# HELP ringrift_elo_active_models Number of active (non-archived) models
# TYPE ringrift_elo_active_models gauge
ringrift_elo_active_models {active_models}

# HELP ringrift_elo_db_size_bytes Size of Elo database in bytes
# TYPE ringrift_elo_db_size_bytes gauge
ringrift_elo_db_size_bytes {db_size}

# HELP ringrift_elo_sync_requests_total Total sync requests received
# TYPE ringrift_elo_sync_requests_total counter
ringrift_elo_sync_requests_total {SyncHandler.sync_requests_total}

# HELP ringrift_elo_sync_matches_total Total matches synced
# TYPE ringrift_elo_sync_matches_total counter
ringrift_elo_sync_matches_total {SyncHandler.sync_matches_total}

# HELP ringrift_elo_sync_errors_total Total sync errors
# TYPE ringrift_elo_sync_errors_total counter
ringrift_elo_sync_errors_total {SyncHandler.sync_errors_total}

# HELP ringrift_elo_last_sync_timestamp Unix timestamp of last sync
# TYPE ringrift_elo_last_sync_timestamp gauge
ringrift_elo_last_sync_timestamp {SyncHandler.last_sync_timestamp}
"""

        self.send_response(200)
        self.send_header('Content-Type', 'text/plain; version=0.0.4')
        self.end_headers()
        self.wfile.write(metrics.encode())

    def log_message(self, format, *args):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {args[0]}")


def run_coordinator(port: int, db_path: Path):
    """Run the sync coordinator server on loopback and this node's Tailscale addresses."""
    SyncHandler.db_path = db_path

    def report(hosts: list[str]) -> None:
        print(f"Elo Sync Coordinator running on port {port} of {', '.join(hosts)}")
        print(f"Database: {db_path}")
        print("Endpoints:")
        print("  POST /sync - Submit new matches")
        print("  GET /db - Download full database")
        print("  GET /status - Get sync status")
        print("  GET /metrics - Prometheus metrics")
        print("  GET /health - Health check (the only one open without the cluster token)")

    try:
        asyncio.run(serve_private_http("Elo sync coordinator", port, SyncHandler, report))
    except KeyboardInterrupt:
        print("Coordinator stopped")


def run_worker(coordinator: str, interval: int, db_path: Path, port: int = DEFAULT_PORT):
    """Run as a sync worker, periodically pushing to coordinator."""
    print("Elo Sync Worker started")
    print(f"Coordinator: {coordinator}:{port}")
    print(f"Sync interval: {interval}s")
    print(f"Database: {db_path}")

    while True:
        try:
            push_to_coordinator(coordinator, db_path, port)
        except Exception as e:
            print(f"Sync error: {e}")

        time.sleep(interval)


# ============================================
# Cluster-Wide Operations
# ============================================

def get_node_status(target: dict[str, Any], timeout: int = 5) -> dict[str, Any]:
    """Get sync status from a single node."""
    ip = target['ip']
    port = target.get('port', DEFAULT_PORT)
    name = target['name']

    result = {
        'name': name,
        'ip': ip,
        'reachable': False,
        'matches': 0,
        'models': 0,
        'db_hash': None,
    }

    try:
        request = cluster_request(f"http://{ip}:{port}/status")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode())
            result['reachable'] = True
            result['matches'] = data.get('matches', 0)
            result['models'] = data.get('models', 0)
            result['db_hash'] = data.get('db_hash')
    except (ConnectionError, TimeoutError, urllib.error.URLError, json.JSONDecodeError, OSError):
        pass

    return result


def cluster_sync_status(db_path: Path) -> dict[str, Any]:
    """Get Elo sync status across all cluster nodes."""
    targets = get_all_sync_targets()

    # Get local status
    local_status = {
        'name': 'local',
        'reachable': True,
        'matches': 0,
        'models': 0,
        'db_hash': None,
    }

    if db_path.exists():
        try:
            with closing(open_readonly_sqlite(db_path, recover_hot_journal=True)) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM match_history")
                local_status['matches'] = cursor.fetchone()[0]
                cursor.execute("SELECT COUNT(*) FROM elo_ratings")
                local_status['models'] = cursor.fetchone()[0]
            local_status['db_hash'] = get_db_hash(db_path)
        except Exception as e:
            print(f"Error reading local db: {e}")

    # Get remote statuses in parallel
    results = [local_status]

    executor = ThreadPoolExecutor(max_workers=10)
    timed_out = False
    completed = set()
    try:
        futures = {executor.submit(get_node_status, t): t for t in targets}
        try:
            for future in as_completed(futures, timeout=15):
                try:
                    result = future.result()
                    results.append(result)
                    completed.add(future)
                except (ConnectionError, TimeoutError, FuturesTimeoutError, RuntimeError):
                    pass
        except (TimeoutError, FuturesTimeoutError):
            timed_out = True
        for future, target in futures.items():
            if future not in completed:
                results.append({
                    'name': target['name'],
                    'ip': target['ip'],
                    'reachable': False,
                    'matches': 0,
                    'models': 0,
                    'db_hash': None,
                })
    finally:
        executor.shutdown(wait=not timed_out, cancel_futures=timed_out)

    return {
        'local': local_status,
        'nodes': results,
        'timestamp': time.time(),
    }


def print_cluster_status(status: dict[str, Any]):
    """Print cluster sync status in a formatted table."""
    print("\n=== Elo Sync Cluster Status ===\n")

    local = status['local']
    print(f"Local: {local['matches']} matches, {local['models']} models")
    print(f"Hash: {local['db_hash']}\n")

    # Group by hash to identify divergence
    hash_groups: dict[str, list[str]] = {}
    reachable_count = 0

    for node in status['nodes']:
        if node['name'] == 'local':
            continue

        if node['reachable']:
            reachable_count += 1
            h = node['db_hash'] or 'unknown'
            if h not in hash_groups:
                hash_groups[h] = []
            hash_groups[h].append(f"{node['name']} ({node['matches']})")

    print(f"Reachable nodes: {reachable_count}/{len(status['nodes']) - 1}\n")

    if len(hash_groups) > 1:
        print("WARNING: Database divergence detected!\n")
        for h, nodes in hash_groups.items():
            print(f"  Hash {h[:8]}...: {', '.join(nodes)}")
    elif hash_groups:
        h = next(iter(hash_groups.keys()))
        print(f"All nodes in sync (hash: {h[:8]}...)")
        print(f"  Nodes: {', '.join(next(iter(hash_groups.values())))}")
    else:
        print("No reachable nodes found")


def cluster_sync_push(db_path: Path):
    """Push database to all reachable nodes in the cluster."""
    targets = get_all_sync_targets()
    started = time.time()
    last_sync = get_last_sync_timestamp()
    new_matches = get_new_matches(db_path, last_sync)

    if not new_matches:
        print("No new matches to sync")
        return

    print(f"Pushing {len(new_matches)} matches to cluster...")

    def push_to_node(target):
        ip = target['ip']
        port = target.get('port', DEFAULT_PORT)
        name = target['name']

        try:
            req = cluster_request(f"http://{ip}:{port}/sync", new_matches)
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as response:
                result = json.loads(response.read().decode())
                return name, True, result.get('inserted', 0)
        except Exception as e:
            return name, False, str(e)

    success_count = 0
    executor = ThreadPoolExecutor(max_workers=10)
    timed_out = False
    completed = set()
    try:
        futures = {executor.submit(push_to_node, t): t for t in targets}
        try:
            for future in as_completed(futures, timeout=60):
                completed.add(future)
                try:
                    name, ok, result = future.result()
                    if ok:
                        print(f"  {name}: synced {result} matches")
                        success_count += 1
                    else:
                        print(f"  {name}: failed - {result}")
                except Exception as e:
                    print(f"  Error: {e}")
        except (TimeoutError, FuturesTimeoutError):
            timed_out = True
            for future, target in futures.items():
                if future not in completed:
                    print(f"  {target['name']}: timed out")
    finally:
        executor.shutdown(wait=not timed_out, cancel_futures=timed_out)

    print(f"\nSynced to {success_count}/{len(targets)} nodes")
    if success_count > 0:
        save_sync_timestamp(started - SYNC_OVERLAP_SEC)


def main():
    parser = argparse.ArgumentParser(
        description="Elo Database Synchronization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  coordinator   Run as sync coordinator server (receives pushes)
  worker        Run as sync daemon, periodically pushing to coordinator
  push          One-time push local matches to coordinator
  pull          One-time merge of the coordinator's matches and ratings into this node
  cluster-sync  Push matches to all reachable nodes in cluster
  status        Show sync status across all cluster nodes

Examples:
  # Run coordinator on mac-studio (authority):
  python elo_db_sync.py --mode coordinator

  # Run worker daemon (auto-discovers coordinator):
  python elo_db_sync.py --mode worker --interval 300

  # Check cluster sync status:
  python elo_db_sync.py --mode status

  # Sync to entire cluster:
  python elo_db_sync.py --mode cluster-sync
        """
    )
    parser.add_argument('--mode', choices=['coordinator', 'worker', 'push', 'pull', 'cluster-sync', 'status'],
                       required=True, help='Operation mode')
    parser.add_argument('--coordinator', type=str, help='Coordinator hostname/IP (auto-discovered if not specified)')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT, help='Sync port')
    parser.add_argument('--interval', type=int, default=300, help='Sync interval in seconds (worker mode)')
    parser.add_argument('--db', type=Path, default=DEFAULT_DB_PATH, help='Database path')
    # Without effect: a pull no longer uses aria2. Older commands may still pass it
    parser.add_argument('--no-aria2', action='store_true', help=argparse.SUPPRESS)

    args = parser.parse_args()

    if args.mode != 'coordinator' and not load_cluster_auth_token():
        print("Warning: no cluster auth token configured, so other nodes will refuse requests")

    # Auto-discover coordinator if not specified
    coordinator = args.coordinator
    if not coordinator and args.mode in ('worker', 'push', 'pull'):
        coord_ip, coord_port = get_coordinator_address()
        if coord_ip:
            coordinator = coord_ip
            if args.port == DEFAULT_PORT:
                args.port = coord_port
            print(f"Auto-discovered coordinator: {coordinator}:{args.port}")
        else:
            print("[Script] Error: Could not determine coordinator address")
            print("[Script] Either:")
            print("[Script]   1. Set ELO_COORDINATOR_IP environment variable")
            print("[Script]   2. Configure elo_sync.coordinator in config/distributed_hosts.yaml")
            print("[Script]   3. Specify --coordinator argument")
            sys.exit(1)

    if args.mode == 'coordinator':
        run_coordinator(args.port, args.db)

    elif args.mode == 'worker':
        if not coordinator:
            print("Error: --coordinator required for worker mode")
            sys.exit(1)
        run_worker(coordinator, args.interval, args.db, args.port)

    elif args.mode == 'push':
        if not coordinator:
            print("Error: --coordinator required for push mode")
            sys.exit(1)
        push_to_coordinator(coordinator, args.db, args.port)

    elif args.mode == 'pull':
        if not coordinator:
            print("Error: --coordinator required for pull mode")
            sys.exit(1)
        pull_from_coordinator(coordinator, args.db, args.port)

    elif args.mode == 'cluster-sync':
        cluster_sync_push(args.db)

    elif args.mode == 'status':
        status = cluster_sync_status(args.db)
        print_cluster_status(status)


if __name__ == '__main__':
    main()
