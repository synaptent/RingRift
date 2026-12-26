# Work Queue Stalls Runbook

This runbook covers diagnosis and resolution of work queue stalls - when the distributed work queue stops processing jobs.

**Created**: December 28, 2025
**Version**: 2.0 (December 2026: every step uses the P2P orchestrator's addresses)
**Severity**: High

---

## Overview

The work queue system distributes:

- Selfplay jobs across GPU nodes
- Training jobs to high-memory nodes
- Evaluation jobs for gauntlet
- Tournament games

Work queue stalls prevent the cluster from generating new training data.

The queue lives in the P2P orchestrator of the leader. Run the commands below on the leader. To find it:

```bash
curl -s http://localhost:8770/status | jq -r '.leader_id'
```

---

## Detection Methods

### Method 1: Check Queue Status

```bash
curl -s http://localhost:8770/work/status | python3 -c '
import sys, json
data = json.load(sys.stdin)
print("Jobs by status:", data.get("by_status"))
print("Jobs by type:", data.get("by_type"))
print("Active workers:", len({job["claimed_by"] for job in data.get("running", [])}))
print("Over their time limit, just released:", len(data.get("timed_out_this_check", [])))
'
```

Asking for the status also ends the claim of every job that is over its time limit. Such a job is offered again, or
gets the status `timeout` when it has no tries left.

### Method 2: Watch the Queue

```bash
watch -n 10 'curl -s http://localhost:8770/work/status | jq .by_status'
```

### Method 3: Event Monitoring

```bash
# Queue events (kept for a day)
sqlite3 "file:/tmp/ringrift_coordination_$(id -u)/events.db?mode=ro" \
  "SELECT datetime(created_at, 'unixepoch', 'localtime'), event_type, source FROM events
   WHERE event_type LIKE 'work_%' ORDER BY event_id DESC LIMIT 20"

# What happened to the jobs lately?
curl -s http://localhost:8770/work/history | jq
```

---

## Stall Patterns

### Pattern 1: No Workers Claiming Jobs

**Symptom**: Jobs stay `pending`, none is `claimed` or `running`.

**Diagnosis**:

```bash
# Why the queue refuses to hand out jobs
curl -s http://localhost:8770/dispatch/stats \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" | jq

# On a worker node: does its worker loop run?
curl -s http://localhost:8770/loops/status \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" | jq '.loops.worker_pull'
```

**Common Causes**:

- All nodes offline
- Worker loop not running
- Job requirements don't match available nodes
- Selfplay jobs: nodes only take them where `RINGRIFT_SELFPLAY_AUTOSTART` is `true`

**Fix**:

```bash
# Check P2P cluster health
curl -s http://localhost:8770/status | jq '.alive_peers'

# On the worker node: start its worker loop again
curl -X POST http://localhost:8770/loops/restart/worker_pull \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN"
```

If that doesn't help, restart the P2P orchestrator on the node.

---

### Pattern 2: Jobs Stuck In Progress

**Symptom**: Many jobs are `claimed` or `running` and never complete.

**Diagnosis**:

```bash
curl -s http://localhost:8770/work/status | python3 -c '
import sys, json, time
for job in json.load(sys.stdin).get("running", []):
    hours = (time.time() - job["claimed_at"]) / 3600
    print(job["work_id"], job["work_type"], job["claimed_by"], "for %.1f hours" % hours)
'
```

**Common Causes**:

- Worker crashed without releasing job
- Job running longer than timeout
- Deadlock in job execution

**Fix**: A job that is over its time limit is released at the next status request, see Method 1. To give up on a job
earlier, cancel it:

```bash
curl -X POST http://localhost:8770/work/cancel \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"work_id": "WORK_ID"}'
```

A cancelled job isn't offered again. The process on the worker node isn't ended by this.

---

### Pattern 3: All Jobs Failing

**Symptom**: High failure rate, queue drains but nothing succeeds.

**Diagnosis**:

```bash
# The last 20 failures
curl -s "http://localhost:8770/work/history?status=failed&limit=20" |
  jq -r '.history[] | "\(.work_id) \(.work_type) \(.claimed_by): \(.error)"'
```

**Common Causes**:

- Model file missing on nodes
- Database connection issues
- GPU out of memory

**Fix**:

```bash
# For "model not found":
python scripts/sync_models.py --distribute

# For "CUDA OOM":
# Reduce batch size in selfplay config
```

---

### Pattern 4: Queue Populator Not Running

**Symptom**: Queue empties and never refills.

**Diagnosis**:

```bash
curl -s http://localhost:8770/work/populator \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" |
  jq '{enabled, message, all_targets_met, current_queue_depth, min_queue_depth, last_populate_time}'
```

When `all_targets_met` is `true`, the queue stays empty on purpose.

**Fix**:

```bash
curl -X POST http://localhost:8770/loops/restart/queue_populator \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN"
```

---

## Recovery Procedures

### Option 1: Clear Failed Jobs

Failed and timed-out jobs count towards the limit of waiting jobs, so many of them can keep new work out. This marks
them as cancelled:

```bash
curl -X POST http://localhost:8770/work/flush_stale \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN"
```

### Option 2: Restart All Stopped Loops

```bash
curl -X POST http://localhost:8770/loops/restart_stopped \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN"
```

### Option 3: Empty the Queue

For severe issues. This also cancels every job that is still waiting:

```bash
curl -X POST "http://localhost:8770/work/flush_stale?include_pending=true" \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN"
```

The queue populator fills the queue again in its next cycle.

---

## Job Reaper Loop

The `job_reaper` loop handles stuck jobs by itself:

```bash
curl -s http://localhost:8770/loops/status \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" | jq '.loops.job_reaper'
```

Its time limits are in `JobReaperConfig` in `scripts/p2p/loops/job_loops.py`.

---

## Key Metrics

| Metric                 | Look closer when    | Source                                   |
| ---------------------- | ------------------- | ---------------------------------------- |
| Waiting jobs           | > 1000 for > 1 hour | `/work/status`: `by_status.pending`      |
| Claimed for > 1 hour   | > 10                | `/work/status`: `running`, see Pattern 2 |
| Failed jobs            | > 50%               | `/work/status`: `by_status`              |
| Time since a completed | > 30 min            | `/work/history?status=completed&limit=1` |
| Queue refuses new jobs | at all              | `/work/status`: `backpressure`           |
| Stopped loops          | any                 | `/loops/status`: `stopped_enabled_loops` |

---

## Related Documentation

- [CLUSTER_GPU_STUCK.md](CLUSTER_GPU_STUCK.md) - GPU process issues
- [P2P_ORCHESTRATOR_OPERATIONS.md](P2P_ORCHESTRATOR_OPERATIONS.md) - P2P operations
- [DAEMON_FAILURE_RECOVERY.md](DAEMON_FAILURE_RECOVERY.md) - Daemon issues
