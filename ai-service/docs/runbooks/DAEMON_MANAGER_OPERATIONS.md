# Daemon Manager Operations Runbook

**Last Updated**: December 30, 2025
**Version**: Wave 7

## Overview

The `DaemonManager` coordinates the daemons of the RingRift training pipeline. It handles lifecycle management, health monitoring, and auto-restart with growing waiting times. For the full list, see `../DAEMON_REGISTRY.md`.

## Daemon Types

Daemons are organized by category:

### Core Infrastructure

| Daemon            | Purpose               | Health Check |
| ----------------- | --------------------- | ------------ |
| `EVENT_ROUTER`    | Central event bus     | Yes          |
| `DAEMON_WATCHDOG` | Health monitoring     | Yes          |
| `HEALTH_SERVER`   | HTTP health endpoints | Yes          |

### Synchronization

| Daemon               | Purpose                     | Health Check |
| -------------------- | --------------------------- | ------------ |
| `AUTO_SYNC`          | Automated P2P data sync     | Yes          |
| `MODEL_DISTRIBUTION` | Model distribution to nodes | Yes          |
| `ELO_SYNC`           | Elo rating synchronization  | Yes          |
| `NPZ_DISTRIBUTION`   | Training data distribution  | Yes          |
| `STALE_FALLBACK`     | Stale model fallback        | Yes          |

### Training Pipeline

| Daemon                  | Purpose                      | Health Check |
| ----------------------- | ---------------------------- | ------------ |
| `DATA_PIPELINE`         | Pipeline stage orchestration | Yes          |
| `SELFPLAY_COORDINATOR`  | Priority selfplay scheduling | Yes          |
| `TRAINING_NODE_WATCHER` | Training activity detection  | Yes          |
| `TRAINING_TRIGGER`      | Training initiation          | Yes          |

### Training Activity Config

The `TRAINING_NODE_WATCHER` daemon is backed by `TrainingActivityDaemon` and uses
the `RINGRIFT_TRAINING_ACTIVITY_*` env prefix (via `DaemonConfig.from_env`):

- `RINGRIFT_TRAINING_ACTIVITY_ENABLED` (default: `1`)
- `RINGRIFT_TRAINING_ACTIVITY_INTERVAL` (seconds, default: `30`)
- `RINGRIFT_TRAINING_ACTIVITY_HANDLE_SIGNALS` (default: `1`)
- `RINGRIFT_TRAINING_ACTIVITY_TRIGGER_SYNC` (default: `1`)

### Evaluation

| Daemon           | Purpose                      | Health Check |
| ---------------- | ---------------------------- | ------------ |
| `EVALUATION`     | Model evaluation             | Yes          |
| `AUTO_PROMOTION` | Automatic model promotion    | Yes          |
| `FEEDBACK_LOOP`  | Training feedback controller | Yes          |

### Resource Management

| Daemon             | Purpose            | Health Check |
| ------------------ | ------------------ | ------------ |
| `IDLE_RESOURCE`    | Idle GPU detection | Yes          |
| `NODE_RECOVERY`    | Node recovery      | Yes          |
| `CLUSTER_WATCHDOG` | Cluster health     | Yes          |
| `MEMORY_MONITOR`   | VRAM/RAM pressure  | Yes          |

## Daemon Lifecycle States

```
STARTING -> RUNNING -> STOPPING -> STOPPED
              |
              v
           FAILED -> RESTARTING -> RUNNING
```

| State           | Description                             |
| --------------- | --------------------------------------- |
| `STARTING`      | Daemon initializing                     |
| `RUNNING`       | Normal operation                        |
| `STOPPING`      | Graceful shutdown in progress           |
| `STOPPED`       | Cleanly stopped                         |
| `RESTARTING`    | Waiting for the next start              |
| `DEGRADED`      | Restarted too often, tried rarely       |
| `FAILED`        | Ended with an error                     |
| `IMPORT_FAILED` | A Python module is missing, not retried |

## Health Check Protocol

All daemons implement `health_check()` returning `HealthCheckResult`:

```python
from app.coordination.protocols import HealthCheckResult

result = HealthCheckResult(
    healthy=True,
    status="running",
    message="Last sync 30s ago",
    details={
        "files_synced": 42,
        "errors_count": 0,
    }
)
```

### Health Status Values

| Status      | Meaning                 |
| ----------- | ----------------------- |
| `healthy`   | Normal operation        |
| `degraded`  | Working but with issues |
| `unhealthy` | Not functioning         |
| `unknown`   | Cannot determine status |

## Auto-Restart Behavior

Failed daemons are started again by themselves, with a longer wait each time:

| Restarts in the last hour | Wait before the next one                                |
| ------------------------- | ------------------------------------------------------- |
| 1 to 5                    | 5, 10, 20, 40, 80 seconds                               |
| 6 to 10                   | 160 to 320 seconds                                      |
| more                      | Much longer: the daemon counts as `degraded`, see below |

A daemon that isn't critical is then tried again only every few hours, a critical one sooner. The counting starts again
after an hour without a failure. A daemon with the state `import_failed` isn't tried again: a Python module is missing.

## Profile-Based Startup

Different node roles start different sets of daemons.

- `launch_daemons.py --profile NAME`: the sets are in `DAEMON_PROFILES` in `app/coordination/daemon_manager.py`
  (`coordinator`, `training_node`, `ephemeral`, `selfplay`, `minimal`, `full`).
- `master_loop.py --profile NAME`: `minimal`, `lean`, `standard` or `full`.

## Operational Commands

### Check Daemon Status

```bash
curl -s http://localhost:8790/status \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" |
  jq -r '.daemons | to_entries[] | "\(.key): \(.value.state), \(.value.restart_count) restarts"'
```

`python scripts/launch_daemons.py --status` asks the same address. It ends with code 1 if nobody answers.

### Start All Daemons

```bash
python scripts/launch_daemons.py --all
```

### Start Specific Daemons

```bash
python scripts/launch_daemons.py \
  --daemon auto_sync --daemon data_pipeline --daemon feedback_loop
```

### Stop All Daemons

Press Ctrl-C in the program that runs them (`launch_daemons.py` or `master_loop.py`), or stop its service.
`launch_daemons.py --stop-all` doesn't reach daemons that another process runs.

### Health Check via HTTP

```bash
# Liveness probe (are daemons running?)
curl http://localhost:8790/health

# Readiness probe (are daemons ready to serve?)
curl http://localhost:8790/ready

# Detailed metrics
curl -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" http://localhost:8790/metrics
```

## Where the Log Is

The daemons have no log file of their own. They write to the output of the master loop:

| Started by                           | Log                            |
| ------------------------------------ | ------------------------------ |
| launchd (`com.ringrift.master-loop`) | `logs/master_loop.log`         |
| systemd (`master-loop.service`)      | `logs/unified_loop/daemon.log` |
| By hand                              | The window it was started in   |

The other pages name `logs/master_loop.log`; use the one that fits. Lines of the daemons start with the time and `[W]`
(warning), `[E]` (error) or `[C]` (critical). Their other messages are
only written if `RINGRIFT_LOG_LEVEL` is set to `INFO` or `DEBUG` before the start. Without it, a search without a result
means "no trouble reported", not "nothing happened".

## Programmatic Access

For code that runs inside the master loop. From outside, use the commands above.

```python
from app.coordination.daemon_manager import get_daemon_manager
from app.coordination.daemon_types import DaemonType

dm = get_daemon_manager()

# Start a daemon
await dm.start(DaemonType.AUTO_SYNC)

# State of one daemon
info = dm.get_daemon_info(DaemonType.AUTO_SYNC)
print(info.state, info.restart_count, info.last_error)

# All that failed
for daemon_type, error in dm.get_failed_daemons():
    print(daemon_type, error)
```

## Graceful Shutdown

Shutdown order is reverse of startup to respect dependencies:

1. Resource daemons (IDLE_RESOURCE, NODE_RECOVERY)
2. Evaluation daemons (EVALUATION, AUTO_PROMOTION)
3. Pipeline daemons (DATA_PIPELINE, TRAINING_TRIGGER)
4. Sync daemons (AUTO_SYNC, MODEL_DISTRIBUTION)
5. Core daemons (EVENT_ROUTER, DAEMON_WATCHDOG)

Each daemon gets 30 seconds to shut down gracefully.

## Common Issues

### 1. Daemon Stuck in STARTING

**Symptoms**: Daemon never reaches RUNNING state

**Diagnosis**:

```bash
curl -s http://localhost:8790/status \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" | jq '.daemons.auto_sync'
```

**Resolution**:

1. Check for import errors in daemon module
2. Verify dependencies are available
3. Check logs: `grep -i "auto_sync" logs/master_loop.log`

### 2. Daemon Keeps Crashing

**Symptoms**: High restart count, eventually FAILED

**Diagnosis**:

```bash
curl -s http://localhost:8790/status \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" | jq '.daemons.auto_sync'
```

**Resolution**:

1. Check the exception in the log
2. Verify configuration is valid
3. Check resource availability (disk, network)

### 3. Health Checks Failing

**Symptoms**: Daemon reports unhealthy

**Diagnosis**:

```bash
grep -iE "unhealthy|health check" logs/master_loop.log | tail -20
```

**Resolution**:

1. Check what the message names
2. Verify external dependencies (database, network)
3. Check disk space on data directories

## Daemon Registry

All daemon types are defined in `app/coordination/daemon_registry.py`:

```python
from app.coordination.daemon_registry import (
    DAEMON_REGISTRY,
    get_daemons_by_category,
    validate_registry,
)

# Get all sync daemons
sync_daemons = get_daemons_by_category("sync")

# Validate registry at startup
errors = validate_registry()
if errors:
    raise RuntimeError(f"Registry errors: {errors}")
```

## Environment Variables

| Variable                           | Default | Description                     |
| ---------------------------------- | ------- | ------------------------------- |
| `RINGRIFT_DAEMON_HEALTH_INTERVAL`  | 45      | Health check interval (sec)     |
| `RINGRIFT_DAEMON_SHUTDOWN_TIMEOUT` | 30      | Graceful shutdown timeout (sec) |

## See Also

- [P2P_ORCHESTRATOR_OPERATIONS.md](P2P_ORCHESTRATOR_OPERATIONS.md) - P2P cluster
- [COORDINATION_EVENT_SYSTEM.md](COORDINATION_EVENT_SYSTEM.md) - Event routing
