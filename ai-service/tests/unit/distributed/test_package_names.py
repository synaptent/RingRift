"""The public names of app.distributed load on first use, each from its own file."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import app.distributed

AI_SERVICE = Path(__file__).resolve().parents[3]

# Written out on purpose: a list read from the package could not show that a name is gone.
PUBLIC_NAMES = {
    "circuit_breaker": """
        CircuitBreaker CircuitOpenError CircuitState CircuitStatus format_circuit_status get_host_breaker
        get_training_breaker
    """,
    "client": "DistributedEvaluator EvaluationStats QueueDistributedEvaluator WorkerClient",
    "content_deduplication": "ContentDeduplicator DeduplicationResult GameFingerprint create_deduplicator",
    "db_utils": """
        TransactionManager atomic_json_update atomic_write exclusive_db_lock load_state_safely
        safe_transaction save_state_atomically
    """,
    "discovery": """
        WorkerDiscovery WorkerInfo discover_workers filter_healthy_workers parse_manual_workers
        wait_for_workers
    """,
    "event_helpers": """
        create_event emit_elo_updated_safe emit_error_safe emit_evaluation_completed_safe emit_event_safe
        emit_model_promoted_safe emit_new_games_safe emit_sync emit_training_completed_safe
        emit_training_failed_safe emit_training_started_safe get_event_bus_safe get_event_types
        has_event_bus subscribe_safe
    """,
    "game_collector": "CollectedGame InMemoryGameCollector deserialize_game_data write_games_to_db",
    "health_checks": "ComponentHealth HealthChecker HealthSummary format_health_report get_health_summary",
    "hosts": """
        BOARD_MEMORY_REQUIREMENTS HostConfig HostMemoryInfo SSHExecutor clear_memory_cache
        detect_all_host_memory detect_host_memory get_eligible_hosts_for_board get_high_memory_hosts
        get_local_memory_gb get_remote_memory_gb get_ssh_executor load_remote_hosts
    """,
    "ingestion_wal": "IngestionWAL create_ingestion_wal",
    "manifest_replication": "ManifestReplicator ReplicaHost create_replicator_from_config",
    "memory": """
        MemoryProfile MemorySample MemoryTracker RemoteMemoryMonitor format_memory_profile
        get_current_rss_mb get_peak_rss_mb get_process_rss_mb profile_function write_memory_report
    """,
    "p2p_sync_client": "P2PFallbackSync P2PSyncClient",
    "queue": "EvalResult EvalTask GameReplayData RedisQueue SQSQueue TaskQueue get_task_queue",
    "storage_provider": """
        LambdaNFSProvider LocalStorageProvider StorageCapabilities StoragePaths StorageProvider
        StorageProviderType VastEphemeralProvider detect_storage_provider get_models_dir
        get_optimal_transport_config get_scratch_dir get_selfplay_dir get_storage_provider
        get_training_dir is_nfs_available should_sync_to_node
    """,
    "sync_coordinator": """
        ClusterSyncStats SyncCategory SyncCoordinator SyncStats full_cluster_sync sync_games sync_models
        sync_training_data
    """,
    "sync_orchestrator": """
        FullSyncResult SyncOrchestrator SyncOrchestratorConfig SyncOrchestratorState SyncResult
        get_sync_orchestrator reset_sync_orchestrator
    """,
    "sync_utils": "rsync_directory rsync_file rsync_push_file",
    "unified_data_sync": "SyncConfig UnifiedDataSyncService load_hosts_from_yaml",
    "unified_manifest": "DataManifest HostSyncState create_manifest",
    "unified_wal": "UnifiedWAL WALCheckpoint WALEntry WALEntryStatus WALEntryType WALStats get_unified_wal",
}


def _run(code: str) -> str:
    """Run the code in a new process, where nothing is loaded yet, and return its last line."""
    done = subprocess.run([sys.executable, "-c", code], cwd=AI_SERVICE, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.strip().splitlines()[-1]


def test_every_public_name_is_still_there_and_comes_from_its_own_file() -> None:
    names = [name for text in PUBLIC_NAMES.values() for name in text.split()]
    assert len(names) == len(set(names)) == 136
    assert sorted(app.distributed.__all__) == sorted(names)
    assert set(names) <= set(dir(app.distributed))
    code = f"""
import importlib, app.distributed as package
for home, names in {PUBLIC_NAMES!r}.items():
    for name in names.split():
        scope = {{}}
        exec(f"from app.distributed import {{name}}", scope)
        assert scope[name] is getattr(importlib.import_module("app.distributed." + home), name), name
        assert scope[name] is getattr(package, name), name
print("all there")
"""
    assert _run(code) == "all there"


def test_an_unknown_name_is_missing() -> None:
    assert not hasattr(app.distributed, "NoSuchName")
    with pytest.raises(ImportError, match="NoSuchName"):
        from app.distributed import NoSuchName


@pytest.mark.parametrize("name", ["db_utils", "health_registry"])
def test_the_files_behind_the_health_pages_load_no_other_cluster_code(name: str) -> None:
    code = (
        f"import json, sys, app.distributed.{name}; "
        "print(json.dumps([m for m in sys.modules if m.startswith(('app.coordination', 'app.distributed', 'app.p2p'))]))"
    )
    assert sorted(json.loads(_run(code))) == ["app.distributed", f"app.distributed.{name}"]


def test_a_failed_import_is_reported_each_time_until_the_file_is_repaired(tmp_path: Path) -> None:
    (tmp_path / "sync_coordinator.py").write_text("class SyncCoordinator: pass\nraise ImportError('part missing')\n")
    code = f"""
import sys, app.distributed
from importlib.machinery import PathFinder

class Broken:
    def find_spec(self, name, path=None, target=None):
        if name == "app.distributed.sync_coordinator":
            return PathFinder.find_spec(name, [{str(tmp_path)!r}])

sys.meta_path.insert(0, Broken())
errors = []
for use in ("app.distributed.SyncCoordinator", "from app.distributed import SyncCoordinator") * 2:
    try:
        exec(use)
    except ImportError as error:
        errors.append(str(error))
assert errors == ["part missing"] * 4, errors
assert "SyncCoordinator" not in vars(app.distributed)

del sys.meta_path[0]
from app.distributed import SyncCoordinator
print(SyncCoordinator.full_cluster_sync.__qualname__)
"""
    assert _run(code) == "SyncCoordinator.full_cluster_sync"


def test_first_use_in_many_threads_at_once() -> None:
    """Each thread starts at another name, and half of them import the files directly."""
    code = """
import importlib, sys, threading, warnings, app.distributed as package

filters = list(warnings.filters)
names = sorted(package.__all__)
together = threading.Barrier(16)
seen, errors = [], []

def use_all(number):
    order = names[8 * number:] + names[:8 * number]
    together.wait()
    try:
        if number % 2:
            for name in order:
                importlib.import_module("app.distributed." + package._MODULE_OF[name])
        seen.append({name: id(getattr(package, name)) for name in order})
    except BaseException as error:
        errors.append(repr(error))

sys.setswitchinterval(1e-5)
threads = [threading.Thread(target=use_all, args=(number,)) for number in range(16)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
assert not errors, errors
assert len(seen) == 16 and all(one == seen[0] for one in seen)
assert warnings.filters == filters
print("the same for all")
"""
    assert _run(code) == "the same for all"


@pytest.mark.parametrize("name", ["SyncOrchestrator", "UnifiedDataSyncService"])
def test_a_deprecated_file_stays_quiet_when_used_through_the_package(name: str) -> None:
    code = (
        "import warnings; warnings.simplefilter('error', DeprecationWarning); "
        "warnings.simplefilter('error', PendingDeprecationWarning); "
        f"from app.distributed import {name}; print({name}.__name__)"
    )
    assert _run(code) == name


def test_both_paths_of_the_singleton_helper_share_one_table() -> None:
    from app.coordination import singleton_mixin as old
    from app.utils import singleton_mixin as new

    assert sorted(old.__all__) == sorted(new.__all__)
    for name in new.__all__:
        assert getattr(old, name) is getattr(new, name)
