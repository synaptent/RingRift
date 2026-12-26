# Runbook: Disk Space Management

**Severity**: High
**Expected Resolution Time**: 10-30 minutes
**Last Updated**: December 24, 2026

> **Older versions of this page were unsafe. Don't follow an old copy.** They deleted databases that looked
> empty and `-wal` files. A program can create a database before it saves its first game, and a `-wal` file can
> hold games that aren't in the `.db` file yet. They also deleted game files under `logs/`, where several programs
> save games. This page no longer deletes or moves game files.

---

## Symptoms

- `DISK_SPACE_LOW` events emitted
- Sync failures with "no space left on device"
- Training failing to save checkpoints
- Selfplay databases not writing

---

## Quick Diagnosis

```bash
# Check disk usage on local node
df -h /Users/armand/Development/RingRift/ai-service/data

# Check all cluster nodes
for node in nebius-h100-3 runpod-h100 vast-5090; do
  echo "=== $node ==="
  ssh $node 'df -h /workspace 2>/dev/null || df -h ~'
done

# Check largest files
du -sh /Users/armand/Development/RingRift/ai-service/data/* | sort -h | tail -20

# Check for runaway log files
find /Users/armand/Development/RingRift/ai-service/logs -name "*.log" -size +100M
```

---

## Thresholds

| Level     | Usage  | Action                        |
| --------- | ------ | ----------------------------- |
| Normal    | < 60%  | No action needed              |
| Warning   | 60-70% | Proactive cleanup recommended |
| Critical  | > 70%  | Immediate cleanup required    |
| Emergency | > 90%  | Data at risk, stop ingestion  |

---

## Common Causes & Fixes

### 1. Accumulated Game Databases

**Symptoms**: Many .db files in data/games/
**Check**:

```bash
du -sh data/games/*.db | sort -h | tail -20
ls -la data/games/*.db | wc -l
```

**Fix**: Consolidate, and list the databases without games

```bash
# Consolidate scattered databases into canonical
python scripts/consolidate_jsonl_databases.py

# List databases without games. Leave them: a program may be about to save its first game there
python -c "
import sqlite3
from pathlib import Path

for db_path in Path('data/games').glob('*.db'):
    if db_path.stat().st_size == 0:  # Opening it would delete its -wal file, which can hold games
        print(f'No games, or only in its -wal file: {db_path}')
        continue
    try:
        conn = sqlite3.connect(db_path)
        count = conn.execute('SELECT COUNT(*) FROM games').fetchone()[0]
        conn.close()
        if count == 0:
            print(f'No games: {db_path}')
    except Exception as e:
        print(f'Error checking {db_path}: {e}')
"
```

### 2. Large Training NPZ Files

**Symptoms**: NPZ files > 1GB each
**Check**:

```bash
ls -lh data/training/*.npz
```

**Fix**: Keep only recent versions

```bash
# Archive old NPZ files
mkdir -p data/training/archive
for f in data/training/*_old.npz data/training/*_backup.npz; do
  [ -f "$f" ] && mv "$f" data/training/archive/
done

# Compress archived files
gzip data/training/archive/*.npz 2>/dev/null || true
```

### 3. Log File Growth

**Symptoms**: Log files > 100MB
**Check**:

```bash
find logs/ -name "*.log" -size +50M -exec ls -lh {} \;
```

**Fix**: Rotate and compress. Some programs save games under `logs/`, for example `logs/selfplay/*.jsonl` and
`logs/cmaes/**/games.db`. The commands below leave those files alone, so keep the `! -name` parts.

```bash
# Rotate current logs
for log in logs/*.log; do
  if [ -f "$log" ] && [ $(stat -f%z "$log") -gt 52428800 ]; then
    mv "$log" "${log}.$(date +%Y%m%d)"
    touch "$log"
  fi
done

# Compress old logs
find logs -maxdepth 1 -type f -name "*.log.*" ! -name "*.gz" ! -name "*.jsonl*" ! -name "*.db*" ! -name "*.sqlite*" \
  -exec gzip {} +

# Delete logs older than 7 days
find logs -type f -name "*.log.*.gz" -mtime +7 ! -name "*.jsonl*" ! -name "*.db*" ! -name "*.sqlite*" -delete
```

### 4. Checkpoint Accumulation

**Symptoms**: Many checkpoint files per config
**Check**:

```bash
ls -la models/checkpoint_*.pth | wc -l
du -sh models/checkpoint_*.pth
```

**Fix**: Keep only recent checkpoints

```bash
# Keep last 5 checkpoints per config
python -c "
from pathlib import Path
import re
from collections import defaultdict

checkpoints = defaultdict(list)
for cp in Path('models').glob('checkpoint_*.pth'):
    # Extract config and epoch
    m = re.match(r'checkpoint_(.+?)_epoch(\d+)\.pth', cp.name)
    if m:
        config, epoch = m.groups()
        checkpoints[config].append((int(epoch), cp))

for config, cps in checkpoints.items():
    # Sort by epoch, keep last 5
    cps.sort(reverse=True)
    for _, path in cps[5:]:
        print(f'Deleting: {path}')
        path.unlink()
"
```

### 5. WAL/SHM Files

**Symptoms**: Large -wal and -shm files alongside databases
**Check**:

```bash
ls -lh data/games/*-wal data/games/*-shm 2>/dev/null
```

**Fix**: Checkpoint WAL files

```bash
python -c "
import sqlite3
from pathlib import Path

for db in Path('data/games').glob('*.db'):
    wal = db.with_suffix('.db-wal')
    # Opening an empty database would delete its -wal file
    if db.stat().st_size and wal.exists() and wal.stat().st_size > 100_000_000:
        print(f'Checkpointing: {db}')
        conn = sqlite3.connect(db)
        conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        conn.close()
"
```

---

## Automated Cleanup

### DiskSpaceManagerDaemon and CoordinatorDiskManager

**Don't start either of them, or trigger their cleanup, where the only copy of any game is stored, unless the
owner says so.** The only game databases they delete are old ones in `data/games/owc_imports` whose games are all in
the canonical databases. Older versions also deleted quarantined files, `.bak` files and databases that looked empty.
`scripts/launch_coordinator_disk_manager.py` starts the second one, a variant of the first for coordinator nodes.

```bash
# Check daemon status
python scripts/launch_daemons.py --status | grep DISK_SPACE
```

To copy games to the external drive, use [step 3](#step-3-copy-games-to-external-storage) below. An older version
of this page used plain `rsync`, which replaces a database of the same name on the drive, even one with more games.

---

## Emergency Cleanup

When disk is > 90% full:

### Step 1: Stop Data Ingestion

```bash
# End the selfplay jobs that run on this computer
curl -X POST http://localhost:8770/reduce_selfplay \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"target": 0, "reason": "disk_full"}'
```

New jobs start by themselves only where `RINGRIFT_SELFPLAY_AUTOSTART` is `true`. There, unset it and restart the
P2P orchestrator first, or they come back.

Then stop the program that runs the `auto_sync` daemon (`master_loop.py` or `launch_daemons.py`): Ctrl-C, or stop
its service. `launch_daemons.py --stop` doesn't reach daemons that another process runs.

### Step 2: Free Space Without Touching Games

```bash
# Delete old logs, but not the games that some programs save there
find logs -type f -name "*.log*" -mtime +3 ! -name "*.jsonl*" ! -name "*.db*" ! -name "*.sqlite*" -delete

# Shrink the WAL files. SQLite does this itself, so never delete a -wal or -shm file by hand.
# Opening an empty database would delete its -wal file, so those are skipped
for db in data/games/*.db; do
  [ -s "$db" ] || continue
  echo "$db: $(sqlite3 "$db" "PRAGMA wal_checkpoint(TRUNCATE)")"
done
```

A result that starts with `0` is fine. One that starts with `1` means a program is still using that database:
leave it.

### Step 3: Copy Games to External Storage

This copies databases to another disk and checks each copy. It never overwrites a file, and the originals stay.

```bash
ARCHIVE=/Volumes/RingRift-Data/archive/$(date +%Y%m%d_%H%M%S)
mkdir -p "$ARCHIVE"

find data/games -name "selfplay_*.db" -mtime +7 | while IFS= read -r db; do
  [ -s "$db" ] || { echo "EMPTY   $db (left alone)"; continue; }
  copy="$ARCHIVE/$db"
  mkdir -p "$(dirname "$copy")"
  sqlite3 "$db" ".backup '$copy'" </dev/null
  before=$(sqlite3 "$db" "SELECT COUNT(*) FROM games" </dev/null)
  after=$(sqlite3 "$copy" "PRAGMA integrity_check; SELECT COUNT(*) FROM games" </dev/null | tr '\n' ' ')
  if [ -n "$before" ] && [ "$after" = "ok $before " ]; then
    echo "COPIED  $db ($before games)"
  else
    echo "PROBLEM $db: $before games, copy says: $after"
  fi
done

# Move old NPZ files (training data made from the games)
find data/training -name "*.npz" -mtime +14 -exec mv -n {} "$ARCHIVE/" \;
```

Give the owner this output. Removing an original is their decision, also when it says `COPIED`. That word holds
only for the moment of copying: a program can still add games, and the date of the `.db` file doesn't show it.
Before anyone removes an original, stop every program that uses it and compare the number of games again.

If the disk is still too full, keep selfplay paused.

### Step 4: Resume Operations

Start the program that runs the sync again. If you unset `RINGRIFT_SELFPLAY_AUTOSTART`, set it back to `true` and
restart the P2P orchestrator. If you ran only the sync daemon:

```bash
python scripts/launch_daemons.py --daemon auto_sync
```

---

## Cluster-Wide Cleanup

Run cleanup across all nodes:

```bash
# Create cleanup script
cat > /tmp/cleanup_node.sh << 'EOF'
cd ~/ringrift/ai-service || exit 1
# Compress old logs and delete the oldest, but not the games that some programs save there
find logs -maxdepth 1 -type f -name "*.log.*" ! -name "*.gz" ! -name "*.jsonl*" ! -name "*.db*" ! -name "*.sqlite*" \
  -exec gzip {} +
find logs -type f -name "*.log.*.gz" -mtime +7 ! -name "*.jsonl*" ! -name "*.db*" ! -name "*.sqlite*" -delete
# Checkpoint WALs, except of empty databases: opening one deletes its -wal file
for db in data/games/*.db; do
  [ -s "$db" ] || continue
  sqlite3 "$db" "PRAGMA wal_checkpoint(TRUNCATE)" 2>/dev/null
done
# Report usage
df -h . | tail -1
EOF

# Run on all nodes
for node in nebius-h100-3 runpod-h100 vast-5090; do
  echo "=== $node ==="
  ssh $node 'bash -s' < /tmp/cleanup_node.sh
done
```

---

## Monitoring

### Check Disk Events

```bash
# Recent disk space events
python -c "
from app.coordination.event_router import get_router
import json

router = get_router()
events = router.get_recent_events('DISK_SPACE_LOW', limit=10)
for e in events:
    print(json.dumps(e, indent=2))
"
```

### Dashboard Metrics

Monitor via `/metrics` endpoint:

- `disk_usage_percent` - Current usage
- `disk_cleanup_runs` - Cleanup executions
- `disk_space_recovered_bytes` - Space freed

---

## Environment Variables

| Variable                             | Default    | Description               |
| ------------------------------------ | ---------- | ------------------------- |
| `RINGRIFT_DISK_CLEANUP_THRESHOLD`    | 70         | Trigger cleanup at this % |
| `RINGRIFT_DISK_TARGET_USAGE`         | 50         | Target % after cleanup    |
| `RINGRIFT_DISK_SPACE_CHECK_INTERVAL` | 1800       | Check interval (seconds)  |
| `RINGRIFT_COORDINATOR_REMOTE_HOST`   | mac-studio | Remote sync destination   |

---

## Prevention

1. **Set up external archival** to OWC drive
2. **Monitor DISK_SPACE_LOW events** in alerting
3. **Regular consolidation** of scattered databases

---

## Related Runbooks

- [DISASTER_RECOVERY.md](DISASTER_RECOVERY.md) - Major failures
- [CLUSTER_SYNCHRONIZATION.md](CLUSTER_SYNCHRONIZATION.md) - Sync issues
- [DAEMON_FAILURE_RECOVERY.md](DAEMON_FAILURE_RECOVERY.md) - Daemon issues
