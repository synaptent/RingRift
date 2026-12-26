# Troubleshooting Runbook

Quick reference for diagnosing and resolving common issues in the RingRift AI Service.

## Table of Contents

1. [Node Unreachable](#node-unreachable)
2. [Training Job Stuck](#training-job-stuck)
3. [Circuit Breaker Open](#circuit-breaker-open)
4. [Model Promotion Failed](#model-promotion-failed)
5. [Database Locked](#database-locked)
6. [Task Timeout](#task-timeout)
7. [DLQ Events Accumulating](#dlq-events-accumulating)

---

## Node Unreachable

### Symptoms

- Health checks failing for a node
- Tasks not being assigned to node
- Node shows as "evicted" in cluster status

### Diagnosis

```bash
# What does the cluster know about the node?
curl -s http://localhost:8770/status | jq '.all_peers["NODE_ID"]'

# Ask the node itself
curl -s --connect-timeout 5 http://<node-ip>:8770/health
```

### Resolution

1. **Check network connectivity:**

   ```bash
   ping <node-ip>
   ssh -i ~/.ssh/id_cluster ubuntu@<node-ip> "echo OK"
   ```

2. **Check if service is running:**

   ```bash
   ssh ubuntu@<node-ip> "systemctl status ringrift-p2p"
   ssh ubuntu@<node-ip> "curl -s localhost:8770/health"
   ```

3. **Restart service if needed:**

   ```bash
   ssh ubuntu@<node-ip> "sudo systemctl restart ringrift-p2p"
   ```

The node shows up again by itself once it answers. More in [CLUSTER_CONNECTIVITY.md](CLUSTER_CONNECTIVITY.md).

---

## Training Job Stuck

### Symptoms

- Training progress not updating
- GPU utilization at 0%
- No new checkpoints being saved

### Diagnosis

```bash
curl -s http://localhost:8770/training/status \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" | jq
```

### Resolution

1. **Check logs on training node:**

   ```bash
   ssh ubuntu@<node-ip> "tail -100 ~/ringrift/ai-service/logs/training.log"
   ```

2. **Check GPU status:**

   ```bash
   ssh ubuntu@<node-ip> "nvidia-smi"
   ```

3. **End the stuck training process by its number:**

   ```bash
   ssh ubuntu@<node-ip> "pgrep -af app.training.train"
   ssh ubuntu@<node-ip> "kill PID"
   ```

   Its checkpoints stay, so continue with `--resume`. Don't use `/restart_stuck_jobs` for this: it ends all selfplay
   programs of the node at once, and leaves training running.

More in [TRAINING_LOOP_STALLED.md](TRAINING_LOOP_STALLED.md).

---

## Circuit Breaker Open

### Symptoms

- Operations failing immediately without retry
- Logs showing "Circuit breaker open"
- Cascading failures across services

### Diagnosis

```bash
# Breakers of the P2P orchestrator
curl -s http://localhost:8770/circuit-breakers/status \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" | jq

# Breakers of the other programs
grep -i "circuit" logs/master_loop.log | tail -20
```

### Resolution

1. **Repair the service behind it.** The breaker only protects it from more requests.
2. **Then wait.** After its waiting time the breaker lets a request through (between 30 seconds and 2 minutes at first,
   longer after repeated failures) and closes if that works.

A breaker lives inside the process that uses it. A Python session you start yourself can't reset it; restarting the
program does.

---

## Model Promotion Failed

### Symptoms

- Gauntlet evaluation passed but model not promoted
- Old model still serving
- Promotion script errors

### Diagnosis

```bash
# Which check rejected the model, and why?
tail -n 5 data/promotion_rejections.jsonl

# Trouble with the promotion
grep -i "promot" logs/master_loop.log | tail -30
```

### Resolution

1. **Check gauntlet results:**

   ```bash
   python scripts/auto_promote.py --gauntlet --model <path> --board-type hex8 --num-players 2 --dry-run
   ```

2. **Evaluate, promote if it passes, and sync to cluster:**
   ```bash
   python scripts/auto_promote.py --gauntlet --model models/hex8_2p/best.pth --board-type hex8 --num-players 2 --sync-to-cluster
   ```

**Gauntlet progress events:**

If you are monitoring `EVALUATION_PROGRESS` events, the payload now includes
`config_key` and `board_type` so you can attribute progress to a specific
config:

```json
{
  "config_key": "square19_2p",
  "board_type": "square19",
  "baseline": "random",
  "games_completed": 10,
  "games_total": 100,
  "current_win_rate": 0.55
}
```

---

## Database Locked

### Symptoms

- "database is locked" errors
- SQLite timeout errors
- Slow database operations

### Diagnosis

```bash
# Check for processes holding locks
lsof data/games/*.db 2>/dev/null | head -20

# Check database integrity
sqlite3 data/games/selfplay.db "PRAGMA integrity_check;"
```

### Resolution

1. **Wait for lock to release** (usually resolves in <30s)

2. **If process is stuck, identify and kill:**

   ```bash
   lsof data/games/selfplay.db
   kill <pid>
   ```

3. **Run WAL checkpoint if needed:**

   ```bash
   sqlite3 data/games/selfplay.db "PRAGMA wal_checkpoint(TRUNCATE);"
   ```

4. **As last resort, work on a copy:**

   ```bash
   sqlite3 data/games/selfplay.db ".backup 'data/games/selfplay_copy.db'"
   ```

   Point the reading program at the copy. Don't move the copy over the original, as an older version of this
   page did: games that another program saves in the meantime would be lost.

---

## Task Timeout

### Symptoms

- Tasks marked as "timed_out"
- Long-running tasks cancelled
- Incomplete results

### Diagnosis

```bash
# Jobs that ended without a result
curl -s "http://localhost:8770/work/history" | jq

# Look at the log of the job on its node
ssh ubuntu@<node-ip> "tail -50 ~/ringrift/ai-service/logs/training.log"
```

### Resolution

1. **Check why the task is slow:**
   - GPU memory issues
   - Network bottleneck
   - Data loading problems

2. **Put it in the queue again** once the cause is gone, see [WORK_QUEUE_STALLS.md](WORK_QUEUE_STALLS.md).

---

## DLQ Events Accumulating

### Symptoms

- Dead letter queue growing
- Events not being processed
- Retry failures

### Diagnosis

```bash
python scripts/dlq_dashboard.py --pending --failed --limit 20
```

### Resolution

1. **Find the cause in the log and repair it:**

   ```bash
   grep "DLQ" logs/*.log | tail -50
   ```

2. **Try the events again:**

   ```bash
   python scripts/dlq_dashboard.py --retry --max-events 10
   ```

More in [COORDINATION_EVENT_SYSTEM.md](COORDINATION_EVENT_SYSTEM.md).

---

## General Debugging Tips

### Find the Log

See [Where the Log Is](DAEMON_MANAGER_OPERATIONS.md#where-the-log-is).

### Check System Resources

```bash
# Memory
free -h

# Disk
df -h /path/to/ai-service

# GPU
nvidia-smi

# Network
ss -tulpn | grep -E "8001|8770|8790"
```

### Restart All Services

Restart only the program that has the problem. Ending everything whose name contains "train" or "selfplay", as an older
version of this page did, also ends work that is fine, and games that aren't saved yet are lost.

| Program          | Port | Restart                                                      |
| ---------------- | ---- | ------------------------------------------------------------ |
| AI service       | 8001 | Its service, or stop it and run `python -m app.main`         |
| P2P orchestrator | 8770 | `sudo systemctl restart ringrift-p2p`                        |
| Master loop      | 8790 | See [DAEMON_FAILURE_RECOVERY.md](DAEMON_FAILURE_RECOVERY.md) |

### Contact

For issues not covered here, check:

- `logs/` directory for detailed error messages
- `data/coordination/` for state files
- GitHub issues for known problems
