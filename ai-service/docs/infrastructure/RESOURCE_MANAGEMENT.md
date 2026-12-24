# Resource Management Architecture

This document describes the resource management system for RingRift AI, ensuring consistent utilization limits across all components.

## Overview

The resource management system prevents CPU, GPU, RAM, and disk overloading by enforcing consistent limits across the codebase. All long-running operations must check resource availability before proceeding.

## Resource Limits

| Resource | Max Utilization | Warning Threshold | Reason                                                   |
| -------- | --------------- | ----------------- | -------------------------------------------------------- |
| CPU      | 80%             | 70%               | Standard operating margin                                |
| Memory   | 90%             | 80%               | Higher limit to reduce false aborts under sustained load |
| GPU      | 80%             | 70%               | Standard operating margin                                |
| Disk     | 95%             | 90%               | Higher limit to avoid aborting long selfplay runs        |

## Core Module: `app/utils/resource_guard.py`

The unified resource guard provides all resource checking functionality:

```python
from app.utils.resource_guard import (
    # Simple checks
    check_disk_space,      # Check disk availability
    check_memory,          # Check RAM availability
    check_cpu,             # Check CPU load
    check_gpu_memory,      # Check GPU VRAM

    # Combined check
    can_proceed,           # Check all resources at once

    # Blocking wait
    wait_for_resources,    # Wait until resources available
    require_resources,     # Require resources or fail

    # Status reporting
    get_resource_status,   # Get full resource status dict
    print_resource_status, # Print formatted status

    # Context manager
    ResourceGuard,         # Context manager for resource-safe ops

    # Async support
    AsyncResourceLimiter,  # Async limiter with backoff

    # Decorator
    respect_resource_limits, # Decorator for resource-aware functions

    # Constants
    LIMITS,                # ResourceLimits dataclass
)
```

## Usage Patterns

### 1. Simple Check Before Operation

```python
from app.utils.resource_guard import check_disk_space, check_memory

def save_training_data():
    if not check_disk_space(required_gb=5.0):
        logger.warning("Insufficient disk space, skipping save")
        return

    if not check_memory(required_gb=2.0):
        logger.warning("Insufficient memory, skipping save")
        return

    # Proceed with save
    ...
```

### 2. Combined Check

```python
from app.utils.resource_guard import can_proceed

def run_selfplay():
    if not can_proceed(check_disk=True, check_mem=True, check_gpu=True):
        logger.warning("Resources not available")
        return

    # Proceed with selfplay
    ...
```

### 3. Wait for Resources

```python
from app.utils.resource_guard import wait_for_resources

def start_training():
    # Wait up to 5 minutes for resources
    if not wait_for_resources(timeout=300):
        raise RuntimeError("Resources not available after 5 minutes")

    # Proceed with training
    ...
```

### 4. Context Manager

```python
from app.utils.resource_guard import ResourceGuard

def process_games():
    with ResourceGuard(disk_required_gb=5.0, mem_required_gb=4.0) as guard:
        if not guard.ok:
            logger.warning("Resources not available")
            return

        # Proceed with processing
        ...
```

### 5. Async Support

```python
from app.utils.resource_guard import AsyncResourceLimiter

async def distributed_training():
    limiter = AsyncResourceLimiter(
        disk_required_gb=10.0,
        mem_required_gb=8.0,
        gpu_required_gb=4.0,
    )

    async with limiter.acquire("training"):
        # Resources guaranteed available
        await train_model()
```

### 6. Decorator

```python
from app.utils.resource_guard import respect_resource_limits

@respect_resource_limits(disk_gb=5.0, mem_gb=4.0, gpu_gb=2.0)
async def train_model():
    # Automatically waits for resources before executing
    ...
```

## Integration with Scripts

All major scripts should import and use resource_guard:

```python
# Unified resource guard - shared utilization limits
try:
    from app.utils.resource_guard import (
        can_proceed as resource_can_proceed,
        check_disk_space,
        check_memory,
        check_gpu_memory,
        require_resources,
        LIMITS as RESOURCE_LIMITS,
    )
    HAS_RESOURCE_GUARD = True
except ImportError:
    HAS_RESOURCE_GUARD = False
    resource_can_proceed = lambda **kwargs: True
    check_disk_space = lambda *args, **kwargs: True
    check_memory = lambda *args, **kwargs: True
    check_gpu_memory = lambda *args, **kwargs: True
    require_resources = lambda *args, **kwargs: True
    RESOURCE_LIMITS = None
```

## Related Modules

### `app/coordination/resource_targets.py`

Provides tier-specific utilization targets for different host types:

- HIGH_END (96GB+ RAM): Target 65% utilization
- MID_TIER (32-64GB): Target 60% utilization
- LOW_TIER (16-32GB): Target 55% utilization
- CPU_ONLY: Target 50% utilization

### `app/coordination/safeguards.py`

Provides circuit breakers and backpressure mechanisms:

- Circuit breaker: Prevents spawning after repeated failures
- Spawn rate tracking: Limits new process creation rate
- Resource thresholds: Enforces shared limits (see `LIMITS`)

### `app/coordination/load_forecaster.py`

Predicts near-term cluster load and throughput to inform scheduling windows:

- `LoadPrediction` for projected utilization
- `ThroughputForecast` for expected completions/failures
- `SchedulingWindow` for low-load windows and confidence

### `app/config/config_validator.py`

Validates configuration files and ensures resource limits are consistent:

- Validates unified_loop.yaml
- Checks resource limit consistency
- Reports warnings for unsafe configurations

## Testing

Tests are located in `tests/test_resource_guard.py`:

```bash
PYTHONPATH=. pytest tests/test_resource_guard.py -v
```

## Configuration Validation

Run validation to check resource limit consistency:

```bash
PYTHONPATH=. python -c "from app.config.config_validator import validate_all_configs; print(validate_all_configs())"
```

## Enforcement Date

Resource limits were unified and enforced starting 2025-12-16:

- CPU: 80% max
- Memory: 90% max
- GPU: 80% max
- Disk: 95% max

All scripts were updated to use the unified resource_guard module.

## Graceful Degradation

The resource management system supports graceful degradation to reduce workload under resource pressure instead of failing completely.

### Degradation Levels

| Level | Name     | Max Ratio | Behavior                                           |
| ----- | -------- | --------- | -------------------------------------------------- |
| 0     | Normal   | <70%      | Full operation                                     |
| 1     | Light    | 70-85%    | Log warning, continue                              |
| 2     | Moderate | 85-95%    | Reduce num_games by 50%                            |
| 3     | Heavy    | 95-100%   | Reduce num_games by 75%, block low-priority spawns |
| 4     | Critical | ≥100%     | Abort operations, block all spawns                 |

### Priority Levels

Operations have assigned priorities that determine if they can proceed during degradation:

```python
class OperationPriority:
    BACKGROUND = 0     # Optional cleanup, stats collection
    LOW = 1            # Extra selfplay, backfill tasks
    NORMAL = 2         # Regular selfplay, data generation
    HIGH = 3           # Training, model evaluation
    CRITICAL = 4       # Data sync, model promotion, health checks
```

### Usage in Selfplay Scripts

```python
from app.utils.resource_guard import (
    should_proceed_with_priority,
    OperationPriority,
    get_degradation_level,
)

# Check if operation should proceed
degradation = get_degradation_level()
if degradation >= 4:  # CRITICAL
    logger.error("Resources at critical levels, aborting")
    sys.exit(1)
elif degradation >= 3:  # HEAVY
    if not should_proceed_with_priority(OperationPriority.NORMAL):
        args.num_games = max(10, args.num_games // 4)  # 75% reduction
elif degradation >= 2:  # MODERATE
    if not should_proceed_with_priority(OperationPriority.NORMAL):
        args.num_games = max(10, args.num_games // 2)  # 50% reduction
```

### Prometheus Metrics

Graceful degradation exposes Prometheus metrics for monitoring:

- `ringrift_resource_degradation_level`: Current degradation level (0-4)
- `ringrift_resource_disk_used_percent`: Current disk usage
- `ringrift_resource_memory_used_percent`: Current memory usage
- `ringrift_resource_cpu_used_percent`: Current CPU usage
- `ringrift_resource_gpu_used_percent`: Current GPU usage

### Alerting Rules

Prometheus alerts are configured in `monitoring/prometheus/rules/utilization_alerts.yml`.
Alert thresholds are intentionally conservative compared to `resource_guard` limits.

| Alert                       | Threshold | Severity |
| --------------------------- | --------- | -------- |
| DiskApproachingLimit        | >65%      | warning  |
| DiskAtLimit                 | >70%      | critical |
| MemoryApproachingLimit      | >75%      | warning  |
| MemoryAtLimit               | >80%      | critical |
| GracefulDegradationActive   | level ≥2  | warning  |
| GracefulDegradationCritical | level ≥4  | critical |

### Recommendations

Get actionable recommendations based on current resource state:

```python
from app.utils.resource_guard import get_recommended_actions

actions = get_recommended_actions()
for action in actions:
    print(f"- {action}")
# Example output:
# - Disk at 72%: Archive old games or delete unused data
# - Memory OK at 65%
```

## Sync Tool Consolidation

The codebase has several data synchronization tools. To avoid confusion and reduce maintenance burden, some have been deprecated in favor of the canonical implementations.

### Active Sync Tools (Use These)

| Tool                                 | Purpose                       | When to Use                                            |
| ------------------------------------ | ----------------------------- | ------------------------------------------------------ |
| `scripts/unified_data_sync.py`       | Primary data sync service     | General game/training data sync                        |
| `scripts/sync_models.py`             | Model checkpoint distribution | Deploying models to cluster (`--use-sync-coordinator`) |
| `scripts/aria2_data_sync.py`         | High-speed parallel downloads | Large file transfers, resumable                        |
| `scripts/elo_db_sync.py`             | Elo database sync CLI         | Manual/daemon Elo sync                                 |
| `app/tournament/elo_sync_manager.py` | Elo sync library              | Programmatic Elo sync in Python                        |
| `app/p2p/gossip_sync.py`             | Decentralized P2P protocol    | NAT-traversing peer discovery                          |

### Deprecated/Removed Sync Tools (Do Not Use)

| Tool                                         | Replacement            | Reason                             |
| -------------------------------------------- | ---------------------- | ---------------------------------- |
| `cluster_sync_integration.py` (removed)      | `unified_data_sync.py` | Consolidated into unified sync     |
| `p2p_model_sync.py` (removed)                | `sync_models.py`       | Model sync is centralized          |
| `streaming_data_collector.py` (removed)      | `unified_data_sync.py` | Merged into unified service        |
| `collector_watchdog.py` (removed)            | `unified_data_sync.py` | Merged into unified service        |
| `sync_all_data.py` (removed)                 | `unified_data_sync.py` | Merged into unified service        |
| `external_drive_sync_daemon.py` (deprecated) | `unified_data_sync.py` | External storage sync consolidated |

### Migration Guide

If you're using deprecated tools:

1. **cluster_sync_integration.py** → Use `unified_data_sync.py --once` (data) + `sync_models.py --sync --use-sync-coordinator` (models)
2. **p2p_model_sync.py** → Use `sync_models.py --distribute` or `sync_models.py --sync`
3. **streaming_data_collector.py** → Use `unified_data_sync.py` (daemon) or `unified_data_sync.py --watchdog`

Note: `sync_models.py` supports `--use-sync-coordinator` to leverage the
distributed SyncCoordinator (aria2/SSH/P2P + NFS-aware) for model collection.

### Sync Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Sync Tool Hierarchy                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  unified_data_sync.py ─────────────┐                           │
│         ↓                          ├── Game/Training Data      │
│  aria2_data_sync.py ───────────────┘                           │
│                                                                 │
│  sync_models.py ─────────────────────── Model Checkpoints      │
│                                                                 │
│  elo_db_sync.py ─────────────────────── Elo Database           │
│  elo_sync_manager.py (library)                                  │
│                                                                 │
│  unified_data_sync.py ──────────────── External Storage        │
│                                                                 │
│  gossip_sync.py ─────────────────────── P2P Discovery          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Elo Database Sync

`EloSyncManager` brings matches together in both directions. `app/training/elo_merge.py` does the work. A node keeps the matches that were only recorded there. Only `scripts/production_elo_sync.py` still replaces a file: the copy on the web server.

- **Pull:** the coordinator adds the matches it does not have yet and rates each one once.
- **Push:** the coordinator sends a copy of its database to a separate file on the node (`unified_elo.db.incoming`). The node adds the matches it lacks, takes over the ratings and rates its own newer matches on top. Its Elo services can stay open. If anything fails, its database stays as it was.

**Update the nodes before pushing.** The node runs `python3 -m app.training.elo_merge` from its own checkout. A node with older code refuses the push: the coordinator logs a warning, and the node keeps its database and its old ratings until it is updated. The file that was sent stays there until the next push. The other way round, a coordinator with older code still replaces the database file of a newer node, which loses the matches recorded there since the last pull.

`scripts/elo_db_sync.py` does the same from the node's side:

- **`--mode push`** and **`--mode worker`** send new matches to the coordinator, which adds and rates them.
- **`--mode pull`** downloads the coordinator's database and does what a push does. It saves the node's database from before as `unified_elo.db.backup`, which lasts until the next pull. It says how many matches the coordinator does not have yet, and which ratings were dropped or lost games. Nodes with older code still replace their file. It downloads from the coordinator only.

`POST /elo/sync/upload` adds the matches of the database that is sent, and leaves other ratings alone.

After a push or a pull:

- A rating that the coordinator lacks is gone from the node, also one that was set by hand or imported there. Set ratings by hand on the coordinator only. Ratings of `candidate_*` names stay.
- Games that a gauntlet counted on the node without saving matches are gone too. Ratings that went or have fewer games than before are listed. A rating that was set by hand and has played matches since is not: it starts again at 1500 with the same number of games.
- If a name holds another model on the node, it shows the rating of that model. If the coordinator has no rating for that model, it shows the coordinator's rating for the name.
- A match that cannot be rated is kept, with the reason under `elo_unrated` in its `metadata`.

**Two models in one rating.** If a database has no model file or link for a name, all results under the name count for one rating, even if the matches say that different models played. The merge logs a warning with the name and the number of matches of each model, such as "champion has one rating for 2 models (12 and 3 matches)". Don't compare such a rating with others. To get one that can be trusted, register the model on the coordinator under a name of its own.

Consolidation enforced starting 2025-12-16.
