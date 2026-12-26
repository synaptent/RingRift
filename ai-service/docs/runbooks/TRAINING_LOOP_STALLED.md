# Runbook: Training Loop Stalled

**Severity**: High
**Expected Resolution Time**: 15-30 minutes
**Last Updated**: December 28, 2025

---

## Symptoms

- Training jobs not progressing (no new checkpoint saves)
- `TRAINING_STARTED` events emitted but no `TRAINING_COMPLETED`
- Data pipeline shows "waiting_for_training" status indefinitely
- GPU utilization drops to 0% on training nodes

---

## Quick Diagnosis

```bash
# Check training jobs in P2P
curl -s http://localhost:8770/training/status \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" | jq

# Check for stuck training processes
ssh training-node 'ps aux | grep -E "train\.py|training" | grep -v grep'

# Check GPU memory usage
ssh training-node 'nvidia-smi --query-gpu=memory.used,memory.total --format=csv'

# Check training logs
ssh training-node 'tail -50 ~/ringrift/ai-service/logs/training.log 2>/dev/null || echo "No training log"'
```

---

## Common Causes & Fixes

### 1. GPU Out of Memory (OOM)

**Symptoms**: Training starts but crashes silently
**Check**:

```bash
ssh training-node 'dmesg | tail -20 | grep -i oom'
ssh training-node 'cat ~/ringrift/ai-service/logs/training.log | grep -i "cuda out of memory"'
```

**Fix**: Reduce batch size

```bash
# Restart with smaller batch
ssh training-node 'cd ~/ringrift/ai-service && python -m app.training.train \
  --board-type hex8 --num-players 2 \
  --batch-size 256 \  # Reduced from 512
  --data-path data/training/hex8_2p.npz'
```

### 2. Training Lock Not Released

**Symptoms**: Previous training crashed leaving lock held
**Check**:

```bash
# On the training node: who holds a lock? Line 1 is computer:process number, line 2 the start, line 3 the seconds it lasts
head -n 3 data/locks/training*.lock

# Does that process still run?
ps -p PROCESS_NUMBER
```

**Fix**: If the process runs but hangs, end it. If it is gone, do nothing: the next training takes the lock over. With
Redis as the lock store, the lock runs out by itself after its time (an hour unless set otherwise). Don't delete the lock
of a running training: two trainings would then write the same model.

### 3. Data Pipeline Not Ready

**Symptoms**: Insufficient training data
**Check**:

```bash
# Check game counts
python -c "
from app.utils.game_discovery import GameDiscovery
d = GameDiscovery()
for db in d.find_databases_for_config('hex8', 2):
    print(f'{db.path}: {db.game_count} games')
"

# Check NPZ file
python -c "
import numpy as np
data = np.load('data/training/hex8_2p.npz')
print(f'Samples: {len(data[\"features\"])}')
"
```

**Fix**: Export fresh training data

```bash
python scripts/export_replay_dataset.py \
  --use-discovery \
  --board-type hex8 --num-players 2 \
  --output data/training/hex8_2p.npz
```

### 4. TrainingCoordinator Cooldown Active

**Symptoms**: Training recently completed, cooldown preventing new run
**Check**:

```bash
# When did the last training start and end?
curl -s http://localhost:8770/training/status \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" | jq
```

**Fix**: Wait for cooldown (5 minutes to 2 hours, shorter when many games come in), or start training by hand as in [Step 4](#step-4-restart-training)

### 5. Event System Not Wired

**Symptoms**: TRAINING_COMPLETED events never emitted
**Check**:

```bash
# Which events of the training were sent? (kept for a day)
sqlite3 "file:/tmp/ringrift_coordination_$(id -u)/events.db?mode=ro" \
  "SELECT datetime(created_at, 'unixepoch', 'localtime'), event_type, source FROM events
   WHERE event_type LIKE 'training_%' ORDER BY event_id DESC LIMIT 20"
```

**Fix**: Restart the program that runs the daemons (`master_loop.py` or `launch_daemons.py`, or its service)

### 6. Model Checkpoint Corruption

**Symptoms**: Training loads corrupted checkpoint and fails
**Check**:

```bash
# Verify checkpoint loadability
python -c "
import torch
from app.utils.torch_utils import safe_load_checkpoint
try:
    cp = safe_load_checkpoint('models/checkpoint_hex8_2p.pth')
    print(f'Checkpoint OK: {cp.keys()}')
except Exception as e:
    print(f'Checkpoint corrupt: {e}')
"
```

**Fix**: Delete corrupted checkpoint and restart from last good

```bash
# Backup corrupt checkpoint
mv models/checkpoint_hex8_2p.pth models/checkpoint_hex8_2p.pth.corrupt

# Copy canonical model as starting point
cp models/canonical_hex8_2p.pth models/checkpoint_hex8_2p.pth
```

---

## Full Recovery Procedure

If quick fixes don't work:

### Step 1: Stop All Training

```bash
# List the training programs on the nodes
for node in nebius-h100-3 runpod-h100 lambda-gh200-b-new; do
  echo "== $node"
  ssh $node 'pgrep -af app.training.train'
done

# End those that belong to this problem, by their numbers
ssh NODE 'kill PID'
```

### Step 2: Clear Training State

```bash
# Set the job counts of a node to 0 (ask the leader; only after its jobs have ended)
curl -X POST http://localhost:8770/admin/reset_node_jobs \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"node_id": "nebius-h100-3"}'
```

### Step 3: Verify Data Ready

```bash
# Export fresh NPZ
python scripts/export_replay_dataset.py \
  --use-discovery \
  --board-type hex8 --num-players 2 \
  --output data/training/hex8_2p.npz

# Sync to training node
rsync -avz data/training/hex8_2p.npz \
  ubuntu@nebius-h100-3:~/ringrift/ai-service/data/training/
```

### Step 4: Restart Training

```bash
ssh nebius-h100-3 'cd ~/ringrift/ai-service && nohup python -m app.training.train \
  --board-type hex8 --num-players 2 \
  --data-path data/training/hex8_2p.npz \
  --batch-size 512 --epochs 50 \
  > logs/training.log 2>&1 &'
```

### Step 5: Monitor Progress

```bash
# Watch training log
ssh nebius-h100-3 'tail -f ~/ringrift/ai-service/logs/training.log'

# Check GPU utilization
watch -n 5 'ssh nebius-h100-3 "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv"'
```

---

## Prevention

1. **Enable health monitoring**: Ensure `FEEDBACK_LOOP` daemon is running
2. **Set appropriate batch sizes**: Use `--batch-size 256` for 8GB VRAM, `--batch-size 512` for 16GB+
3. **Monitor disk space**: Training needs ~10GB free for checkpoints
4. **Regular checkpoint cleanup**: Keep only last 5 checkpoints per config

---

## Related Events

| Event                | Emitter             | Subscribers                |
| -------------------- | ------------------- | -------------------------- |
| `TRAINING_STARTED`   | TrainingCoordinator | SyncRouter, IdleShutdown   |
| `TRAINING_COMPLETED` | TrainingCoordinator | FeedbackLoop, DataPipeline |
| `TRAINING_FAILED`    | TrainingCoordinator | AlertManager               |

---

## Related Runbooks

- [GPU_OOM_DEBUG.md](GPU_OOM_DEBUG.md) - GPU memory issues
- [DAEMON_FAILURE_RECOVERY.md](DAEMON_FAILURE_RECOVERY.md) - Daemon issues
- [CLUSTER_GPU_STUCK.md](CLUSTER_GPU_STUCK.md) - Stuck GPU processes
