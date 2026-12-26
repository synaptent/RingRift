# Cluster Connectivity Debugging Runbook

**Severity:** High
**Component:** Distributed Infrastructure
**Team:** AI Service

---

## 1. Description

Cluster connectivity issues affect the distributed training pipeline's ability to coordinate nodes, sync data, and distribute work. The RingRift AI cluster uses a P2P mesh network with Tailscale for secure connectivity.

Common symptoms:

- Nodes unreachable via SSH or HTTP
- P2P mesh partitioned
- Data sync failures
- Job distribution stalled

---

## 2. Impact

- **Training pipeline stalled** - Jobs can't be distributed
- **Data sync broken** - Training data not propagating
- **Model distribution failed** - New models not deployed
- **Cluster utilization drops** - Idle GPUs due to coordination failure

---

## 3. Diagnosis

### 3.1 Check P2P Cluster Status

```bash
# Quick cluster health (from any node with P2P running)
curl -s http://localhost:8770/status | python3 -c '
import sys, json
d = json.load(sys.stdin)
print("Leader:", d.get("leader_id"))
print("Alive peers:", d.get("alive_peers"))
print("Known peers:", len(d.get("all_peers", {})))
print("Enough voters:", d.get("voter_quorum_ok"))
'

# Full cluster monitor
python -m app.distributed.cluster_monitor --watch
```

### 3.2 Test Node Connectivity

```bash
# Test SSH connectivity to specific node
ssh -i ~/.ssh/id_cluster -o ConnectTimeout=5 ubuntu@<node-ip> "echo OK"

# Test HTTP health endpoint
curl -s --connect-timeout 5 http://<node-ip>:8765/health

# Test P2P port
curl -s --connect-timeout 5 http://<node-ip>:8770/status

# Batch test all nodes
for host in $(tailscale status --json | jq -r '.Peer[].TailscaleIPs[0]'); do
  echo -n "$host: "
  curl -s --connect-timeout 3 http://$host:8770/status > /dev/null && echo "OK" || echo "FAIL"
done
```

### 3.3 Check Tailscale Status

```bash
# On local machine
tailscale status

# Check if nodes are connected
tailscale status | grep -E "(online|offline)"

# Test Tailscale connectivity
tailscale ping <node-tailscale-ip>
```

### 3.4 Check Network Routing

```bash
# Trace route to node
traceroute <node-ip>

# Check if port is reachable
nc -vz <node-ip> 8770

# Check DNS resolution
dig <node-hostname>
```

### 3.5 Check Node Health

```bash
# SSH to node and check services
ssh ubuntu@<node-ip> << 'EOF'
  echo "=== System Status ==="
  uptime

  echo "=== Network Interfaces ==="
  ip addr show | grep -E "inet |tailscale"

  echo "=== P2P Process ==="
  ps aux | grep p2p

  echo "=== Recent Logs ==="
  tail -20 ~/ringrift/ai-service/logs/p2p.log 2>/dev/null || echo "No log file"

  echo "=== Port Status ==="
  ss -tulpn | grep -E "8765|8770"
EOF
```

---

## 4. Resolution

### 4.1 Restart P2P Daemon on Node

```bash
ssh ubuntu@<node-ip> "sudo systemctl restart ringrift-p2p"

# Wait a moment, then check
ssh ubuntu@<node-ip> "curl -s localhost:8770/status" | jq '.node_id, .leader_id, .alive_peers'
```

### 4.2 Fix Tailscale Connectivity

```bash
# On affected node
ssh ubuntu@<node-ip> << 'EOF'
  # Restart Tailscale
  sudo tailscale down
  sleep 2
  sudo tailscale up

  # Check status
  tailscale status
EOF
```

### 4.3 Force Leader Re-election

If the leader node is down:

```bash
# From any healthy node
curl -X POST http://localhost:8770/election/trigger \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN"
```

Or restart P2P on voter nodes to trigger election:

```bash
# One after the other, so that enough voters stay reachable. Names: p2p_voters in distributed_hosts.yaml
ssh ubuntu@<voter> "sudo systemctl restart ringrift-p2p"
```

### 4.4 Repair Data Sync

```bash
# Check sync status
curl -H "X-Admin-Key: $KEY" http://localhost:8001/admin/sync/status

# Manually trigger sync
curl -X POST -H "X-Admin-Key: $KEY" \
  "http://localhost:8001/admin/sync/trigger?categories=games&categories=models"
```

### 4.5 Recover Partitioned Node

If a node is partitioned from the cluster:

```bash
# On partitioned node
ssh ubuntu@<node-ip> << 'EOF'
  # Check if node can reach other nodes
  curl -s --connect-timeout 5 http://nebius-backbone-1:8770/status

  # Restart network stack if needed
  sudo systemctl restart systemd-networkd

  # Restart Tailscale
  sudo tailscale down && sudo tailscale up

  # Restart P2P daemon
  sudo systemctl restart ringrift-p2p
EOF
```

### 4.6 Update Hosts Configuration

If nodes have changed IPs:

```bash
# Edit distributed_hosts.yaml
vim config/distributed_hosts.yaml

# Validate configuration
python -c "
from app.config.cluster_config import get_cluster_nodes
nodes = get_cluster_nodes()
print(f'Loaded {len(nodes)} hosts')
for name, node in list(nodes.items())[:5]:
    print(f'  {name}: {node.best_ip}')
"
```

---

## 5. Prevention

### 5.1 Health Check Monitoring

Ensure health checks are configured:

```yaml
# In prometheus/prometheus.yml
- job_name: 'ringrift-cluster'
  static_configs:
    - targets:
        - 'node1:8770'
        - 'node2:8770'
      # ... all nodes
  metrics_path: /metrics
  scrape_interval: 30s
```

### 5.2 Automatic Recovery

The P2P mesh has built-in recovery. A node that answers again takes part again by itself. The times are in
`app/p2p/constants.py`:

| Variable                          | Default | Meaning                                           |
| --------------------------------- | ------- | ------------------------------------------------- |
| `RINGRIFT_P2P_HEARTBEAT_INTERVAL` | 15      | Seconds between two signs of life                 |
| `RINGRIFT_P2P_SUSPECT_TIMEOUT`    | 90      | After this the node gets no new work              |
| `RINGRIFT_P2P_PEER_TIMEOUT`       | 180     | After this it counts as gone, on some hosts later |

---

## 6. Escalation

### 6.1 When to Escalate

- More than 50% of nodes unreachable
- Leader election stuck (no leader for >5 minutes)
- Data sync completely stalled
- Provider-wide outage suspected

### 6.2 Information to Gather

1. `tailscale status` output from multiple nodes
2. P2P cluster status from healthy nodes
3. Network trace/ping results
4. Recent changes to network configuration
5. Provider status page (Vast.ai, RunPod, Nebius, Vultr; Lambda Labs is legacy/retired)

### 6.3 Escalation Path

1. Check provider status pages
2. Test connectivity from different network locations
3. Contact provider support if infrastructure issue
4. Consider failover to backup cluster

---

## 7. Quick Reference

```bash
# Check cluster health
curl -s http://localhost:8770/status | jq .

# Test all nodes quickly
for ip in $(tailscale status --json | jq -r '.Peer[].TailscaleIPs[0]'); do
  curl -s --connect-timeout 2 http://$ip:8770/status > /dev/null && echo "$ip: OK" || echo "$ip: FAIL"
done

# Restart P2P on single node
ssh ubuntu@<node> "sudo systemctl restart ringrift-p2p"

# Force sync
curl -X POST -H "X-Admin-Key: $KEY" http://localhost:8001/admin/sync/trigger

# Check node health
python -m app.distributed.cluster_monitor --watch --interval 5
```

---

## 8. Network Topology Reference

### Provider IP Ranges

| Provider             | IP Range                       | Notes      |
| -------------------- | ------------------------------ | ---------- |
| Lambda Labs (legacy) | 100.x.x.x                      | Retired    |
| RunPod               | 38.x.x.x, 104.x.x.x, 193.x.x.x | Public IPs |
| Vast.ai              | Variable                       | Ephemeral  |
| Nebius               | 89.169.x.x                     | Public IPs |
| Vultr                | 208.167.x.x                    | Public IPs |

### Critical Ports

| Port | Service   | Protocol |
| ---- | --------- | -------- |
| 22   | SSH       | TCP      |
| 8765 | HTTP API  | TCP      |
| 8770 | P2P Mesh  | TCP      |
| 8001 | Admin API | TCP      |

### Voter Nodes (Election Quorum)

Defined in `config/distributed_hosts.yaml`:

```yaml
p2p_voters:
  - nebius-backbone-1
  - nebius-h100-3
  - hetzner-cpu1
  - hetzner-cpu2
  - vultr-a100-20gb
```

---

**Last Updated:** December 2025
