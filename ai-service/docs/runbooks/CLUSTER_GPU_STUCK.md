# GPU Node Stuck in Job

Runbook for diagnosing and resolving GPU nodes that appear stuck.

## Symptoms

- Node reports `selfplay_jobs > 0` in P2P `/status`
- GPU utilization shows 0% or < 5%
- No games being generated (database not growing)
- Node appears "busy" but not producing output

## Quick Commands

```bash
# Check P2P status for a specific node
curl -s http://leader:8770/status | jq '.peers["NODE_ID"]'

# Check all nodes with jobs but low GPU
curl -s http://leader:8770/status | jq '
  .peers | to_entries[] |
  select(.value.selfplay_jobs > 0 and .value.gpu_percent < 5) |
  {node: .key, jobs: .value.selfplay_jobs, gpu: .value.gpu_percent}
'

# End ALL selfplay programs of a node, stuck or not (see Option 1)
curl -X POST http://NODE_IP:8770/restart_stuck_jobs \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN"
```

## Diagnosis

### 1. Check P2P Status

```bash
curl -s http://localhost:8770/status | python3 -c '
import sys, json
d = json.load(sys.stdin)
for node_id, peer in d.get("peers", {}).items():
    jobs = peer.get("selfplay_jobs", 0)
    gpu = peer.get("gpu_percent", 0)
    if jobs > 0 and gpu < 5:
        print(f"ZOMBIE: {node_id} - jobs={jobs}, gpu={gpu}%")
'
```

### 2. SSH to Node and Check Processes

```bash
# Get SSH details from distributed_hosts.yaml
ssh -p PORT root@HOST

# Check for Python processes
ps aux | grep -E "python.*selfplay|python.*train"

# Check GPU usage
nvidia-smi

# Check for stuck processes (running > 2 hours with no GPU activity)
ps aux | grep python | awk '$10 > "2:00:00" {print $0}'
```

### 3. Check Database Growth

```bash
# On the node
ls -la data/games/*.db
# Check if file sizes are growing

# Check game count
sqlite3 data/games/selfplay.db "SELECT COUNT(*) FROM games"
```

## Resolution

### Option 1: Ask the Node's Orchestrator

This ends all selfplay programs on that node at once (SIGKILL), also those that work well and those the orchestrator
didn't start. Games that aren't saved yet are lost. Training isn't touched. If only one program is stuck, use option 2.

```bash
curl -X POST http://NODE_IP:8770/restart_stuck_jobs \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN"
```

New jobs start by themselves only where `RINGRIFT_SELFPLAY_AUTOSTART` is `true`.

### Option 2: Manual Process Cleanup

```bash
# SSH to the stuck node
ssh -p PORT root@HOST

# Find the stuck program and end it by its number
pgrep -af selfplay
kill PID

# Verify GPU is now idle
nvidia-smi
```

### Option 3: Reset Job Count on Leader

If processes are killed but P2P still shows inflated job count:

```bash
# Reset job count for specific node
curl -X POST http://leader:8770/admin/reset_node_jobs \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"node_id": "NODE_ID_HERE"}'
```

## Prevention

### Zombie Detection (Dec 2025)

The `IdleDetectionLoop` now automatically detects zombie nodes:

- Nodes with `selfplay_jobs > 0` AND `gpu_percent < 5%` for > 10 minutes
- The nodes it finds are named in the P2P log:

```bash
grep -i "zombie" logs/p2p.log | tail -20
```

## Related

- [DAEMON_FAILURE_RECOVERY.md](./DAEMON_FAILURE_RECOVERY.md) - Daemon restart procedures
- [P2P_LEADER_FAILOVER.md](./P2P_LEADER_FAILOVER.md) - Leader election issues
- [cluster_deployment.md](./cluster_deployment.md) - Game database health checks

## History

- Dec 2025: Added zombie detection to IdleDetectionLoop
- Dec 2025: Added `/admin/reset_node_jobs` endpoint
