# AI Service Environment Variables Reference

This document covers environment variables specific to the Python AI service cluster operations, coordination, and training infrastructure. For TypeScript/server variables, see `../../docs/operations/ENVIRONMENT_VARIABLES.md`.

For internal/experimental AI-service flags discovered in code but not yet fully described,
see `../../docs/operations/ENVIRONMENT_VARIABLES_INTERNAL.md`.

For the curated cross-service overview (with defaults), see the "AI Service" and
"Python Training Flags" sections in `../../docs/operations/ENVIRONMENT_VARIABLES.md`.

## Table of Contents

- [Node Identity & Roles](#node-identity--roles)
- [Cluster Coordination](#cluster-coordination)
- [P2P Mesh Network](#p2p-mesh-network)
- [SSH & Connectivity](#ssh--connectivity)
- [Resource Management](#resource-management)
- [Process Management](#process-management)
- [Master Loop Settings](#master-loop-settings)
- [Training Pipeline](#training-pipeline)
- [Sync & Transfer](#sync--transfer)
- [Circuit Breakers & Timeouts](#circuit-breakers--timeouts)
- [Health & Recovery](#health--recovery)
- [Logging & Debug](#logging--debug)
- [Storage & Paths](#storage--paths)

---

## Node Identity & Roles

### `RINGRIFT_NODE_ID`

| Property | Default  | Description            |
| -------- | -------- | ---------------------- |
| Type     | `string` | `socket.gethostname()` |

Unique identifier for this node in the cluster. Used for:

- Registering databases in ClusterManifest
- Tracking job ownership
- Event source identification

### `RINGRIFT_IS_COORDINATOR`

| Property | Default            | Description            |
| -------- | ------------------ | ---------------------- |
| Type     | `boolean`          | Auto-detected          |
| Values   | `1`, `true`, `yes` | Force coordinator role |

When set, node acts as cluster coordinator (orchestrates training, runs daemons).

### `RINGRIFT_ORCHESTRATOR`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | `unknown`   |

Name of the orchestrator managing this node (for logging/identification).

### `RINGRIFT_BUILD_VERSION`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | `dev`       |

Build/deployment version for tracking in events and logs.

---

## Cluster Coordination

### `RINGRIFT_COORDINATOR_URL`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | Empty       |

URL of the cluster coordinator for centralized coordination.

### `RINGRIFT_CLUSTER_AUTH_TOKEN`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | None        |

Authentication token for P2P cluster communication.

### `RINGRIFT_CLUSTER_AUTH_TOKEN_FILE`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | None        |

Path to file containing auth token (alternative to inline token).

### `RINGRIFT_NFS_COORDINATION_PATH`

| Property | Default  | Description                         |
| -------- | -------- | ----------------------------------- |
| Type     | `string` | `/lambda/nfs/RingRift/coordination` |

Path to NFS-based coordination directory (Lambda GH200 nodes).

### `RINGRIFT_WORK_QUEUE_DB`

| Property | Default  | Description                       |
| -------- | -------- | --------------------------------- |
| Type     | `string` | `data/coordination/work_queue.db` |

Path to the work queue SQLite database.

### `RINGRIFT_COORDINATOR_DB`

| Property | Default  | Description                        |
| -------- | -------- | ---------------------------------- |
| Type     | `string` | `data/coordination/coordinator.db` |

Path to coordinator state database.

### `RINGRIFT_DLQ_PATH`

| Property | Default  | Description                              |
| -------- | -------- | ---------------------------------------- |
| Type     | `string` | `data/coordination/dead_letter_queue.db` |

Path to dead letter queue for failed events.

---

## P2P Mesh Network

### `RINGRIFT_P2P_SEEDS`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | None        |

Comma-separated list of P2P seed node URLs for mesh discovery.

Example: `http://node1:8770,http://node2:8770`

### `RINGRIFT_P2P_PORT`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `8770`      |

Port for P2P orchestrator HTTP endpoints.

### `RINGRIFT_P2P_LEADER_URL`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | None        |

Override URL for P2P leader node.

### `RINGRIFT_P2P_AGENT_MODE`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `false`     |

Enable P2P agent mode (worker node behavior).

### `RINGRIFT_P2P_AUTO_UPDATE`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `false`     |

Enable automatic P2P code updates from leader.

`config/systemd/ringrift-p2p.service` and `deploy/vast/onstart.sh` ask it too: only while it is on do they fetch the
newest code at every start. The Vast script then also discards changes made on that computer. The first clone doesn't
need the setting.

### `RINGRIFT_EXTRACTED_LOOPS`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `true`      |

Enable LoopManager-managed background loops (e.g., Elo sync, queue populator,
validation loop) in `scripts/p2p/loops`.

### `RINGRIFT_P2P_STARTUP_GRACE_PERIOD`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `120`       |

Seconds to wait during P2P startup before killing processes.

---

## SSH & Connectivity

### `RINGRIFT_SSH_USER`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | `ubuntu`    |

Default SSH username for cluster nodes. Some sync utilities default to `root`
when this value is unset.

### `RINGRIFT_SSH_KEY`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | None        |

Path to SSH private key for cluster connections. Some tools fall back to
`~/.ssh/id_cluster` when unset.

### `RINGRIFT_SSH_TIMEOUT`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `60`        |

Default SSH command timeout in seconds.

### `RINGRIFT_SSH_CONNECT_TIMEOUT`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `30`        |

SSH connection establishment timeout in seconds.

### `RINGRIFT_SSH_MAX_RETRIES`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `2`         |

Maximum SSH connection retry attempts.

### `RINGRIFT_SSH_RETRY_DELAY`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `1.0`       |

Delay between SSH retry attempts in seconds.

### `RINGRIFT_TCP_PROBE_TIMEOUT`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `3.0`       |

Timeout for TCP probe when selecting transport.

### `RINGRIFT_VAST_SSH_USER`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | `root`      |

SSH username for Vast.ai instances.

### `RINGRIFT_VAST_RESTART_STOPPED`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `false`     |

Let `scripts/vast_keepalive.py --auto` restart stopped Vast.ai instances, which cost money
while they run. While it is off, the log names the instances that it would have restarted.
`--restart-stopped`, which somebody runs by hand, doesn't need it.

---

## Resource Management

### `RINGRIFT_TARGET_UTIL_MIN`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `60`        |

Minimum target GPU utilization percentage.

### `RINGRIFT_TARGET_UTIL_MAX`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `80`        |

Maximum target GPU utilization percentage.

### `RINGRIFT_SCALE_UP_THRESHOLD`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `55`        |

Utilization threshold to scale up resources.

### `RINGRIFT_SCALE_DOWN_THRESHOLD`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `85`        |

Utilization threshold to scale down resources.

### `RINGRIFT_PID_KP` / `RINGRIFT_PID_KI` / `RINGRIFT_PID_KD`

| Property | Default | Description            |
| -------- | ------- | ---------------------- |
| Type     | `float` | `0.3` / `0.05` / `0.1` |

PID controller coefficients for resource allocation.

### `RINGRIFT_IDLE_CHECK_INTERVAL`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `60`        |

Interval in seconds between idle resource checks.

### `RINGRIFT_IDLE_THRESHOLD`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `10.0`      |

GPU utilization percentage below which resource is "idle".
Legacy alias: `RINGRIFT_IDLE_GPU_THRESHOLD` (percent). Not the same as
`RINGRIFT_GPU_IDLE_THRESHOLD` (seconds before killing stuck processes).

### `RINGRIFT_IDLE_DURATION`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `120`       |

Seconds resource must be idle before action.

### `RINGRIFT_IDLE_RESOURCE_ENABLED`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `1`         |

Enable idle resource detection daemon.

### `RINGRIFT_MIN_MEMORY_GB`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `64`        |

Minimum system memory in GB for training.

### `RINGRIFT_MAX_QUEUE_SIZE`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `1000`      |

Maximum work queue size.

### `RINGRIFT_MAX_SELFPLAY_CLUSTER`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `500`       |

Maximum concurrent selfplay jobs across cluster.

---

## Process Management

### `RINGRIFT_JOB_GRACE_PERIOD`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `60`        |

Seconds to wait after SIGTERM before SIGKILL.

### `RINGRIFT_GPU_IDLE_THRESHOLD`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `600`       |

Seconds of GPU idle before killing stuck processes.

### `RINGRIFT_RUNAWAY_SELFPLAY_PROCESS_THRESHOLD`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `128`       |

Maximum selfplay processes per node before cleanup.

---

## Master Loop Settings

### `RINGRIFT_MASTER_LOOP_INTERVAL`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `30`        |

Master loop tick interval in seconds (`scripts/master_loop.py`).

### `RINGRIFT_TRAINING_CHECK_INTERVAL`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `60`        |

Interval (seconds) between training readiness checks in the master loop.

### `RINGRIFT_ALLOCATION_CHECK_INTERVAL`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `120`       |

Interval (seconds) between allocation rebalance checks in the master loop.

### `RINGRIFT_MIN_GAMES_FOR_EXPORT`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `500`       |

Minimum number of new games before export triggers. Use per‑player thresholds
where applicable (see `get_min_games_for_export()` in the master loop helpers).

### `RINGRIFT_STATE_SAVE_INTERVAL`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `300`       |

Interval (seconds) between master loop state persistence saves.

### `RINGRIFT_MAX_DATA_STALENESS_HOURS`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `24.0`      |

Deprecated legacy staleness threshold. Active freshness enforcement uses
`RINGRIFT_MAX_DATA_AGE_HOURS` (see Sync & Transfer).

---

## Training Pipeline

### `RINGRIFT_TRAINING_THRESHOLD`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `500`       |

Minimum games before triggering training.

### `RINGRIFT_TRAINING_ENABLED`

| Property | Default   | Description   |
| -------- | --------- | ------------- |
| Type     | `boolean` | Auto-detected |

Enable training on this node.

### `RINGRIFT_SELFPLAY_ENABLED`

| Property | Default   | Description   |
| -------- | --------- | ------------- |
| Type     | `boolean` | Auto-detected |

Enable selfplay on this node.

### `RINGRIFT_SELFPLAY_AUTOSTART`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `false`     |

Let self-play start by itself. While it is off, no loop, daemon or queue worker starts
self-play: not the P2P program (leader or worker), the master loop, the idle resource
daemon, the cluster watchdog, the utilization optimizer, the node resilience service or
`vast_keepalive.py --auto`. Set it on every computer that runs one of them. For a job that
the leader sends to a node, the leader's setting decides, even if the node's own is off.

Workers don't claim queued self-play while the setting is off. The queue removes a job of any
type that waited longer than `RINGRIFT_QUEUE_MAX_PENDING_AGE_HOURS` (1.5 hours) for its first
or next try, and never hands it out. So switching the setting on doesn't start old jobs.

These boot services and scripts ask for it too, and need exactly `true`:
`config/systemd/ringrift-selfplay@.service`, `ringrift-selfplay-worker.service` and
`ringrift-training.service` read it from `/etc/ringrift/node.conf`; `cloud/aws/user-data.sh`
needs it in the user data of the AWS computer. Without it that script stops at once, but the
computer stays on and costs money until somebody ends it.

These don't ask for the setting, because somebody starts them to make games:

- requests by hand: `POST /selfplay/start`, `POST /start_job` and an improvement loop
- scripts that go on until they are stopped, such as `auto_start_idle_selfplay.py --daemon`,
  `ops/maintain_selfplay_load.sh`, `overnight_orchestrator.sh`, `cluster_activator.py --watch`,
  `run_continuous_training.py` and `minimal_alphazero_loop.py`

Evaluation games have a setting of their own, the next one.

### `RINGRIFT_TRAINING_AUTOSTART`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `false`     |

Let training, evaluation and tournaments start by themselves. Each program says once in its log that this is
off and how to switch it on. Self-play has its own setting (`RINGRIFT_SELFPLAY_AUTOSTART`). While this one is off:

- the P2P program starts no training, CMA-ES tuning, validation or tournament by itself. While the setting is on, its
  data loop trains only on files that name their board, one number of players and an input version it can train. The
  log says why it leaves out a file
- the queue filler adds self-play only, and no training, tournament or parameter sweep
- the master loop, the AI service with `RINGRIFT_ORCHESTRATION=true` and a new cluster leader leave out the
  programs listed in `app/config/training_autostart.py`. Two of them train nothing themselves:
  the recalculation of old training data after a promotion, and model distribution, which can't start without
  evaluation and promotion
- the data pipeline, the feedback loop and the model lifecycle ask for no training or evaluation
- `resource_aware_router.py` and `smart_work_router.py` stop and start nothing with `--rebalance` or `--daemon`
- `periodic_harvest.py` collects games but doesn't train, and `training_completion_watcher.py` plays no tournament
- `unified_promotion_daemon.py` evaluates and promotes nothing. `--dry-run` still evaluates

These boot services need exactly `true` in `/etc/ringrift/node.conf`: `config/systemd/ringrift-training.service`
(which needs the self-play setting too), `config/systemd/ringrift-evaluator.service` and
`systemd/ringrift-gauntlet.service`.

The setting counts where a job is created, not where it runs. Set it on every computer that runs one of these
programs. A worker takes any training, evaluation or tournament job that is in the queue, whatever its own setting
is, so what somebody starts by hand still works: `POST /training/start`, `POST /tournament/start`, jobs put into
the queue, and scripts, also `launch_daemons.py`. The checks that belong to a training still follow it.
`run_training_loop.py` and `python -m app.training.train --enable-pipeline-auto-trigger` switch the setting on for
their own run, because they train and evaluate through the data pipeline.

These don't ask either, also if cron or a service starts them:

- `regression_test_pipeline.py --quick`, which trains one epoch as a test. `install_coordinator_crons.sh` installs it
  every 6 hours
- scripts that go on until they are stopped, such as `hot_data_path.py --continuous` and
  `data_pipeline_coordinator.py daemon`

### `RINGRIFT_RECORD_SELFPLAY_GAMES`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `true`      |

When enabled, selfplay games are recorded to the replay database. When disabled,
selfplay runs skip DB writes (JSONL/log output can still be emitted).

### `RINGRIFT_SKIP_SHADOW_CONTRACTS`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `true`      |

Skip shadow contract validation in the rules engine. Use `false` when
debugging rules changes or parity mismatches.

### `RINGRIFT_PARITY_VALIDATION`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | `off`       |

On-the-fly parity validation mode for recorded games: `off`, `warn`, `strict`.

### `RINGRIFT_PARITY_BACKEND`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | `auto`      |

Parity backend selector: `auto` (prefer TS if `npx` available), `ts`,
`python_only`, `ts_hashes`, or `skip`.

### `RINGRIFT_SKIP_PARITY`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `false`     |

Skip parity validation entirely (overrides backend and mode).

### `RINGRIFT_GAUNTLET_ENABLED`

| Property | Default   | Description   |
| -------- | --------- | ------------- |
| Type     | `boolean` | Auto-detected |

Enable gauntlet evaluation on this node.

### `RINGRIFT_EXPORT_ENABLED`

| Property | Default   | Description   |
| -------- | --------- | ------------- |
| Type     | `boolean` | Auto-detected |

Enable NPZ export on this node.

### `RINGRIFT_ENCODING_CHUNK_SIZE`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `64`        |

ParallelEncoder chunk size used during NPZ export batching.

### `RINGRIFT_MAX_TRAINING_SAME_CONFIG`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `1`         |

Maximum concurrent training jobs for same board/player config.

### `RINGRIFT_MAX_TRAINING_TOTAL`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `3`         |

Maximum total concurrent training jobs.

### `RINGRIFT_TRAINING_TIMEOUT_HOURS`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `24.0`      |

Training job timeout in hours.

### `RINGRIFT_TRAINING_RETRY_SLEEP`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `2.0`       |

Pause between training retry attempts in seconds.

### `RINGRIFT_TRAINING_MIN_INTERVAL`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `1200`      |

Minimum seconds between training runs for same config.

### `RINGRIFT_TRAINING_LOCK_TIMEOUT`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `7200`      |

Training lock timeout in seconds (2 hours).

### Training Activity Detection

### `RINGRIFT_TRAINING_ACTIVITY_ENABLED`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `true`      |

Enable the TrainingActivityDaemon (TRAINING_NODE_WATCHER) that detects active
training jobs and triggers priority sync.

### `RINGRIFT_TRAINING_ACTIVITY_INTERVAL`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `30`        |

Training activity check interval in seconds.

### `RINGRIFT_TRAINING_ACTIVITY_HANDLE_SIGNALS`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `true`      |

Enable SIGTERM/SIGINT handling with a final priority sync on shutdown.

### `RINGRIFT_TRAINING_ACTIVITY_TRIGGER_SYNC`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `true`      |

Trigger a priority sync when training activity is detected.

### Data Export (DB Lock Retries)

### `RINGRIFT_DB_LOCK_MAX_RETRIES`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `5`         |

Max retries for locked database reads during export.

### `RINGRIFT_DB_LOCK_INITIAL_WAIT`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `0.5`       |

Initial wait between DB lock retries in seconds.

### `RINGRIFT_DB_LOCK_MAX_WAIT`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `30.0`      |

Maximum cumulative wait for DB lock retries in seconds.

---

## Sync & Transfer

### `RINGRIFT_DATA_SYNC_INTERVAL`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `120.0`     |

Interval between data sync cycles in seconds.

### `RINGRIFT_MODEL_SYNC_INTERVAL`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `600.0`     |

Interval between model sync cycles in seconds.

### `RINGRIFT_ELO_SYNC_INTERVAL`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `60.0`      |

Interval between Elo rating sync cycles in seconds.

### `RINGRIFT_REGISTRY_SYNC_INTERVAL`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `120.0`     |

Interval between registry sync cycles in seconds.

### `RINGRIFT_FAST_SYNC_INTERVAL`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `30.0`      |

Fast sync interval in seconds (high-priority syncs).

### `RINGRIFT_SYNC_FULL_INTERVAL`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `3600`      |

Full sync interval in seconds.

### `RINGRIFT_MIN_SYNC_INTERVAL`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `2.0`       |

Minimum seconds between AutoSyncDaemon sync cycles when not set in config.

### `RINGRIFT_MAX_DATA_AGE_HOURS`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `4.0`       |

Maximum acceptable age of training data before it is considered stale.

### `RINGRIFT_FRESHNESS_WARNING_HOURS`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `1.0`       |

Warning threshold (hours) for stale data alerts.

### `RINGRIFT_STRICT_DATA_FRESHNESS`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `false`     |

Fail immediately if training data is stale (no auto‑sync attempt).

### `RINGRIFT_FRESHNESS_ENFORCE_SYNC`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `true`      |

When true, trigger a sync attempt instead of rejecting on stale data.

### `RINGRIFT_FRESHNESS_SYNC_TIMEOUT`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `300.0`     |

Timeout (seconds) for freshness‑triggered sync operations.

### `RINGRIFT_AUTO_SYNC_MAX_CONCURRENT`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `6`         |

Maximum concurrent AutoSyncDaemon transfers.

### `RINGRIFT_SYNC_TIMEOUT`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `300`       |

Sync operation timeout in seconds.

### `RINGRIFT_MAX_SYNCS_PER_HOST`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `2`         |

Maximum concurrent syncs to single host.

### `RINGRIFT_MAX_SYNCS_CLUSTER`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `10`        |

Maximum concurrent syncs across cluster.

### `RINGRIFT_SYNC_LOCK_TIMEOUT`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `120`       |

Sync lock timeout in seconds.

### `RINGRIFT_ARIA2_DOWNLOADS_ENABLED`

| Property | Default | Description                      |
| -------- | ------- | -------------------------------- |
| Type     | `bool`  | Off (`1`, `true`, `yes` or `on`) |

Lets programs that sync by themselves fetch files with aria2. While it is off, their log says so, and most
try their next way, such as ssh. `scripts/aria2_data_sync.py` doesn't need it, as a person starts it.
BitTorrent stays off either way.

### `RINGRIFT_AUTO_ROLLBACK`

| Property | Default | Description                      |
| -------- | ------- | -------------------------------- |
| Type     | `bool`  | Off (`1`, `true`, `yes` or `on`) |

Lets programs return to an older network by themselves. While it is off, they propose or report
the return and change nothing. A return that a person asks for or approves doesn't need it:
`approve_pending_rollback()`, `model_registry_cli.py rollback`, `elo_reconciliation_cli.py rollback`,
`POST /rollback/execute` and `POST /rollback/auto`.

### `RINGRIFT_S3_ENABLED`

| Property | Default | Description                      |
| -------- | ------- | -------------------------------- |
| Type     | `bool`  | Off (`1`, `true`, `yes` or `on`) |

Lets P2P upload candidate models to S3: after a training, and at its start those that S3 doesn't
have yet. While it is off, they stay on the computer that trained them, and the log says so.

The S3 daemons, `scripts/s3_backup.py`, `coordinator_s3_backup.py`, `owc_s3_mirror.py`,
`data_aggregator.py` and the shell scripts for S3 need it too. Some other programs use S3 without
asking it. The daemons that upload databases also need their own setting, and that is off by default
as well:

| Daemon                                                     | Its own setting              |
| ---------------------------------------------------------- | ---------------------------- |
| `s3_push_daemon.py`                                        | `RINGRIFT_S3_PUSH_ENABLED`   |
| `s3_sync_daemon.py`                                        | `RINGRIFT_S3_SYNC_ENABLED`   |
| `s3_node_sync_daemon.py`                                   | `RINGRIFT_S3_NODE_SYNC`      |
| `unified_backup_daemon.py`, `unified_data_plane_daemon.py` | `RINGRIFT_S3_BACKUP_ENABLED` |
| `selfplay_upload_daemon.py`                                | `RINGRIFT_S3_UPLOAD_ENABLED` |

### `RINGRIFT_S3_BUCKET`

| Property | Default  | Description                |
| -------- | -------- | -------------------------- |
| Type     | `string` | `ringrift-models-20251214` |

S3 bucket for model backup.

### `RINGRIFT_STORAGE_PROVIDER`

| Property | Default  | Description   |
| -------- | -------- | ------------- |
| Type     | `string` | Auto-detected |

Storage provider type (for distributed storage).

---

## Circuit Breakers & Timeouts

### `RINGRIFT_CB_FAILURE_THRESHOLD`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `5`         |

Failures before circuit breaker opens.

### `RINGRIFT_CB_RECOVERY_TIMEOUT`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `60.0`      |

Circuit breaker recovery timeout in seconds.

### `RINGRIFT_CB_MAX_BACKOFF`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `180.0`     |

Maximum circuit breaker backoff in seconds.

### `RINGRIFT_CB_HALF_OPEN_MAX_CALLS`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `1`         |

Calls allowed in half-open state.

### `RINGRIFT_P2P_NODE_CIRCUIT_FAILURE_THRESHOLD`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `5`         |

Failures before opening the per-node health probe circuit.

### `RINGRIFT_P2P_NODE_CIRCUIT_RECOVERY_TIMEOUT`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `60.0`      |

Seconds before an open per-node circuit transitions to half-open.

### `RINGRIFT_CIRCUIT_BREAKER_RECOVERY`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `300`       |

General circuit breaker recovery time in seconds.

### `RINGRIFT_LOCK_TIMEOUT`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `3600`      |

General lock timeout in seconds.

### `RINGRIFT_LOCK_ACQUIRE_TIMEOUT`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `60`        |

Lock acquisition timeout in seconds.

### `RINGRIFT_LOCK_RETRY_INTERVAL`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `1.0`       |

Interval between lock acquisition retries.

### `RINGRIFT_CONNECT_TIMEOUT`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `45`        |

General connection timeout in seconds.

### `RINGRIFT_OPERATION_TIMEOUT`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `180`       |

General operation timeout in seconds.

### `RINGRIFT_HTTP_TIMEOUT`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `30`        |

HTTP request timeout in seconds.

### `RINGRIFT_EVENT_HANDLER_TIMEOUT`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `600.0`     |

Event handler timeout in seconds.

### `RINGRIFT_EVENT_VALIDATION_STRICT`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `bool`  | `false`     |

Reject unknown events instead of warning (used by event normalization).

---

## Health & Recovery

### `RINGRIFT_HEALTH_PORT`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `8790`      |

Port for health check HTTP endpoints.

### `RINGRIFT_HEALTH_CACHE_TTL`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `30`        |

Health check cache TTL in seconds.

### `RINGRIFT_HEALTH_SSH_TIMEOUT`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `5`         |

SSH timeout for health checks in seconds.

### `RINGRIFT_HEARTBEAT_INTERVAL`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `30`        |

Heartbeat interval in seconds.

### `RINGRIFT_HEARTBEAT_TIMEOUT`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `90`        |

Heartbeat timeout (node considered dead).

### `RINGRIFT_STALE_CLEANUP_INTERVAL`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `60`        |

Interval for stale resource cleanup in seconds.

### `RINGRIFT_NODE_RECOVERY_ENABLED`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | off         |

Lets the node recovery daemon check the cluster's computers and restart them. It is off by default, because it restarts
rented computers through the provider, which can cost money. While it is off, the daemon only counts failures.

### `RINGRIFT_PROVIDER_ACTIONS_ENABLED`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | off         |

Lets programs rent, restart or replace computers at a cloud provider by themselves. It is off by default, because this
can cost money or delete a computer's disk. Each program says in its log when it starts that this is off.

| Program                                                        | What it leaves out while the setting is off |
| -------------------------------------------------------------- | ------------------------------------------- |
| Availability provisioner                                       | Everything: it rents no computer            |
| Idle shutdown (`unified_idle_shutdown_daemon.py`)              | Everything, except a dry run                |
| Unified scheduler, when it cancels a job on a Vast computer    | Stopping the computer if that fails         |
| Recovery engine                                                | Rebooting and replacing a computer          |
| Recovery orchestrator, also in the unified node health service | Rebooting and replacing a computer          |
| `vast_autoscaler.py --auto`                                    | Everything: it rents and ends no computer   |
| `resource_aware_router.py`                                     | Switching on a stopped Hetzner server       |
| `vast_keepalive.py --auto`, `vast_orchestrator_cron.sh`        | The sign of life to running Vast computers  |
| `universal_keepalive.py`, on a Vast computer                   | The sign of life of that computer           |

`universal_keepalive.py` reads the setting on the Vast computer it runs on.
Without the sign of life, the provider may end a running computer as idle. `vast_keepalive.py --keepalive` still
sends it when somebody runs it by hand.

The two recovery programs still restart the P2P program and Tailscale, and the orchestrator still sends its alert.

Not covered: the node recovery daemon (`RINGRIFT_NODE_RECOVERY_ENABLED`), the P2P program's autoscaling
(`RINGRIFT_AUTOSCALING_ENABLED`, also off by default), and commands that somebody runs by hand, such as
`vast_autoscaler.py --scale` or `lambda_cli.py`.

### `RINGRIFT_NODE_RECOVERY_INTERVAL`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `300`       |

Node recovery check interval in seconds.

### `RINGRIFT_PREEMPTIVE_RECOVERY`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `1`         |

Enable preemptive node recovery.

### `RINGRIFT_EPHEMERAL_HEARTBEAT_TIMEOUT`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `120`       |

Heartbeat timeout for ephemeral nodes.

### `RINGRIFT_CHECKPOINT_INTERVAL`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `300`       |

Checkpoint save interval in seconds.

---

## Lambda Idle Management

### `RINGRIFT_LAMBDA_IDLE_ENABLED`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `1`         |

Enable Lambda idle detection daemon.

### `RINGRIFT_LAMBDA_IDLE_INTERVAL`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `300`       |

Lambda idle check interval in seconds.

### `RINGRIFT_LAMBDA_IDLE_THRESHOLD`

| Property | Default | Description |
| -------- | ------- | ----------- |
| Type     | `float` | `5.0`       |

Lambda GPU utilization threshold for idle.

### `RINGRIFT_LAMBDA_IDLE_DURATION`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `1800`      |

Lambda idle duration before shutdown (30 min).

### `RINGRIFT_LAMBDA_MIN_NODES`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `1`         |

Minimum Lambda nodes to retain.

---

## Logging & Debug

### `RINGRIFT_LOG_LEVEL`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | `INFO`      |

Log level (DEBUG, INFO, WARNING, ERROR) of a script and of the modules it uses. If it isn't set, the script itself logs from
INFO on and its modules, such as the daemons in the master loop, only from WARNING on.

### `RINGRIFT_LOG_FORMAT`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | `default`   |

Log format (default, compact, detailed, json).

### `RINGRIFT_LOG_JSON`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `false`     |

Enable JSON structured logging.

### `RINGRIFT_LOG_FILE`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | None        |

Path to log file.

### `RINGRIFT_TRACE_DEBUG`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `false`     |

Enable trace-level debug logging.

### `RINGRIFT_PARITY_DUMP_DIR`

| Property | Default  | Description       |
| -------- | -------- | ----------------- |
| Type     | `string` | `parity_failures` |

Directory where parity tooling writes failure bundles and dumps.

### `RINGRIFT_PARITY_PROGRESS_EVERY`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `250`       |

Progress logging interval (in moves) for parity replays.

### `RINGRIFT_REQUIRE_CRITICAL_IMPORTS`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `0`         |

Require critical imports at startup.

### `RINGRIFT_SKIP_MASTER_LOOP_CHECK`

| Property | Default   | Description |
| -------- | --------- | ----------- |
| Type     | `boolean` | `0`         |

Skip master loop guard check.

---

## Storage & Paths

### `RINGRIFT_AI_SERVICE_PATH`

| Property | Default  | Description   |
| -------- | -------- | ------------- |
| Type     | `string` | Auto-detected |

Path to ai-service directory.

### `RINGRIFT_AI_SERVICE_DIR`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | `.`         |

Alternative path specification.

### `RINGRIFT_DATA_DIR`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | `data`      |

Data directory path.

### `RINGRIFT_CONFIG_PATH`

| Property | Default  | Description   |
| -------- | -------- | ------------- |
| Type     | `string` | Auto-detected |

Configuration file path.

### `RINGRIFT_ELO_DB`

| Property | Default  | Description   |
| -------- | -------- | ------------- |
| Type     | `string` | Auto-detected |

Path to Elo database.

### `RINGRIFT_SELFPLAY_DB_PATH`

| Property | Default  | Description              |
| -------- | -------- | ------------------------ |
| Type     | `string` | `data/games/selfplay.db` |

Override path for the selfplay replay database when no explicit DB path is supplied.

### `RINGRIFT_SNAPSHOT_INTERVAL`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `20`        |

Snapshot interval (in moves) for replay DB snapshots.

### `RINGRIFT_NFS_PATH`

| Property | Default  | Description            |
| -------- | -------- | ---------------------- |
| Type     | `string` | `/lambda/nfs/RingRift` |

NFS mount path for shared storage.

### `RINGRIFT_WAL_DIR`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | `data/wal/` |

Write-ahead log directory.

---

## Transport Health

### `RINGRIFT_TRANSPORT_FAILURE_THRESHOLD`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `3`         |

Failures before transport is disabled.

### `RINGRIFT_TRANSPORT_DISABLE_DURATION`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `number` | `300`       |

Duration to disable failed transport.

---

## Replay & Debug

### `RINGRIFT_TS_REPLAY_DUMP_DIR`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | None        |

Directory for TypeScript replay dumps.

### `RINGRIFT_TS_REPLAY_DUMP_STATE_AT_K`

| Property | Default  | Description |
| -------- | -------- | ----------- |
| Type     | `string` | None        |

Comma-separated move numbers to dump state.

---

## Watchdog Configuration

Watchdog daemons use environment variable prefixes for configuration:

```bash
# Cluster watchdog
RINGRIFT_WATCHDOG_CHECK_INTERVAL=60
RINGRIFT_WATCHDOG_TIMEOUT=300

# Node recovery (off by default: it restarts rented computers)
RINGRIFT_NODE_RECOVERY_ENABLED=0
RINGRIFT_NODE_RECOVERY_INTERVAL=300
```

The `from_env()` factory method on config classes reads these automatically.

---

## See Also

- `../../docs/operations/ENVIRONMENT_VARIABLES.md` - Main TypeScript/server variables
- `DAEMON_REGISTRY.md` - Daemon documentation
- `app/config/env.py` - Centralized environment configuration
- `app/config/coordination_defaults.py` - Coordination default values
