# Orphan Games Detection and Recovery Runbook

This runbook covers detection and recovery of orphan games - games generated on cluster nodes that haven't been synchronized to canonical databases.

**Created**: December 28, 2025
**Version**: 1.0
**Severity**: High

---

## Overview

Orphan games occur when:

- Nodes generate games but sync fails before data reaches coordinator
- Ephemeral nodes (Vast.ai, RunPod) terminate before syncing
- Network partitions prevent P2P data replication
- Games exist in `jsonl_aggregated.db` but not in `canonical_*.db`

Orphan games represent lost training data that could improve model quality.

---

## Detection Methods

### Method 1: OrphanDetectionDaemon Events

The daemon looks for game databases on its own computer that aren't registered, and emits `ORPHAN_GAMES_DETECTED`
(`orphan_count`, `total_games`, `orphan_paths`) when it finds some:

```bash
# Orphan games found (kept for a day)
sqlite3 "file:/tmp/ringrift_coordination_$(id -u)/events.db?mode=ro" \
  "SELECT datetime(created_at, 'unixepoch', 'localtime'), event_type, source FROM events
   WHERE event_type LIKE 'orphan%' ORDER BY event_id DESC LIMIT 20"
```

### Method 2: Manual Discovery

```bash
# Find all jsonl_aggregated.db files
find data/games -name "jsonl_aggregated.db" -exec \
  sh -c 'echo "=== {} ===" && sqlite3 {} "SELECT COUNT(*) FROM games"' \;

# Compare counts with canonical databases
for config in hex8_2p hex8_3p hex8_4p square8_2p; do
  canonical=$(sqlite3 "data/games/canonical_${config}.db" "SELECT COUNT(*) FROM games" 2>/dev/null || echo 0)
  aggregated=$(find data -name "jsonl_aggregated.db" -exec sqlite3 {} \
    "SELECT COUNT(*) FROM games WHERE board_type||'_'||num_players||'p' = '${config}'" 2>/dev/null \; | \
    awk '{sum+=$1}END{print sum}')
  echo "$config: canonical=$canonical, aggregated=$aggregated, potential_orphans=$((aggregated - canonical))"
done
```

### Method 3: Cluster-Wide Discovery

See [Identify Orphan Sources](#identify-orphan-sources).

---

## Diagnosis

### Check Sync Status

```bash
curl -s http://localhost:8770/sync/status \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" | jq
```

### Identify Orphan Sources

```bash
# List the game files that some nodes don't have (ask the leader)
curl -s http://localhost:8770/cluster_data_manifest \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" | python3 -c '
import sys, json
answer = json.load(sys.stdin)
manifest = answer.get("cluster_manifest")
if not manifest:
    sys.exit("No manifest: " + str(answer.get("error")))
nodes = manifest["total_nodes"]
for path, missing in sorted(manifest["missing_from_nodes"].items()):
    if "games" in path or "selfplay" in path:
        print(f"{path}: on {nodes - len(missing)} of {nodes} nodes")
'
```

### Check Event Wiring

Verify orphan detection events are being emitted:

See [Method 1](#method-1-orphandetectiondaemon-events).

---

## Recovery Procedures

### Option 1: Start a Sync

For nodes that are still reachable:

```bash
curl -X POST http://localhost:8770/sync/start \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN"
```

### Option 2: Manual Rsync

For nodes with network issues:

```bash
# Identify orphan-containing node
NODE_IP="100.123.45.67"
NODE_USER="root"

# Sync game databases
rsync -avz --progress \
  -e "ssh -i ~/.ssh/id_cluster" \
  ${NODE_USER}@${NODE_IP}:/root/ringrift/ai-service/data/games/*.db \
  /Volumes/RingRift-Data/cluster_games/recovered/

# Consolidate into canonical databases. Look at the plan first, then run it without --dry-run
python scripts/consolidate_jsonl_databases.py \
  --source-dir /Volumes/RingRift-Data/cluster_games/recovered \
  --dest-dir data/games \
  --dry-run
```

### Option 3: Database Consolidation

Merge scattered databases into canonical databases:

```bash
# Run consolidation script
python scripts/consolidate_jsonl_databases.py \
  --dest-dir data/games \
  --strict

# Verify consolidation
for db in data/games/canonical_*.db; do
  echo "=== $db ==="
  sqlite3 "$db" "SELECT COUNT(*) AS games FROM games"
done
```

### Option 4: Recover from Terminating Node

For ephemeral nodes about to terminate:

```bash
# 1. Connect to node before termination
ssh -i ~/.ssh/id_cluster root@${NODE_IP}

# 2. On the node, check for unsynchronized data
sqlite3 data/games/jsonl_aggregated.db "SELECT COUNT(*) FROM games"

# 3. From coordinator, pull data immediately
rsync -avz --progress \
  -e "ssh -i ~/.ssh/id_cluster" \
  root@${NODE_IP}:/root/ringrift/ai-service/data/games/ \
  /Volumes/RingRift-Data/emergency_recovery/${NODE_NAME}/
```

---

## Automated Recovery

### OrphanDetectionDaemon

The master loop starts it with the profiles `standard` and `full`. `RINGRIFT_ORPHAN_SCAN_INTERVAL` (seconds, default 300)
sets how often it looks.

### Event-Driven Recovery Flow

The system automatically handles orphans when properly wired:

```
OrphanDetectionDaemon
    ↓ (emits ORPHAN_GAMES_DETECTED)
DataPipelineOrchestrator._on_orphan_games_detected()
    ↓ (triggers priority sync)
SyncFacade.trigger_priority_sync()
    ↓ (syncs data, emits DATA_SYNC_COMPLETED)
DataPipelineOrchestrator._on_sync_completed()
    ↓ (emits NEW_GAMES_AVAILABLE)
Training pipeline continues...
```

---

## Prevention

### 1. Ephemeral Node Sync

Configure aggressive sync for termination-prone hosts:

```yaml
# In distributed_hosts.yaml
vast-*:
  sync_priority: high
  sync_interval_seconds: 60
  sync_on_idle: true
```

### 2. Before a Rented Node Ends

Nothing syncs a node's games by itself at the moment it ends. Before you end one, copy its games as in
[Option 4](#option-4-recover-from-terminating-node).

### 3. Gossip Replication

Enable P2P gossip for faster data distribution via AutoSync config:

```yaml
# config/distributed_hosts.yaml
auto_sync:
  enabled: true
  strategy: hybrid
  gossip_interval_seconds: 15
```

---

## Metrics and Monitoring

### Key Metrics

| Metric                 | Alert Threshold | Source                |
| ---------------------- | --------------- | --------------------- |
| orphan_games_count     | > 1000          | OrphanDetectionDaemon |
| sync_failures_per_hour | > 5             | AutoSyncDaemon        |
| time_since_last_sync   | > 1 hour        | SyncFacade            |

---

## Related Documentation

- [CLUSTER_SYNCHRONIZATION.md](CLUSTER_SYNCHRONIZATION.md) - Sync procedures
- [GAME_DATA_CORRUPTION_RECOVERY.md](GAME_DATA_CORRUPTION_RECOVERY.md) - Data corruption
