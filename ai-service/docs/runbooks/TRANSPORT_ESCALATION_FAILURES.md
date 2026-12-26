# Transport Escalation Failures Runbook

This runbook covers diagnosis and resolution of transport escalation failures - when the sync system exhausts all transport options for a node.

**Created**: December 28, 2025
**Version**: 2.0 (December 2026: checked against the code)
**Severity**: High

---

## Overview

Two parts of the program choose another way when a copy fails:

- `ClusterTransport` (`app/coordination/cluster_transport.py`) copies files. It leaves out a way that failed twice for
  a node and tries it again after 60 seconds.
- `SyncRouter` (`app/coordination/sync_router.py`) decides which node gets data. For every stalled copy it notes the way
  that failed. When all ways in its list have failed, that node gets no more data of this kind.

Both keep this in the memory of their own process. A Python session you start yourself shows nothing of it, so look at
the logs and at the addresses of the P2P orchestrator.

---

## Transport Escalation Order

The order in `SyncRouter`:

| Order | Transport | Typical Failure            |
| ----- | --------- | -------------------------- |
| 1     | `p2p`     | Port blocked, node offline |
| 2     | `http`    | Port blocked, node offline |
| 3     | `rsync`   | SSH key issues, firewall   |
| 4     | `base64`  | Timeout on large files     |

After a failure `SyncRouter` reports the next way with the event `SYNC_RETRY_REQUESTED`. No program listens to that
event at the moment: the next try is the next regular copy.

---

## Detection Methods

### Method 1: Check the Logs

```bash
# A node that gets no more data after all ways failed
grep -hE "All transports failed to|after exhausting all transports" logs/*.log | tail -20

# A way failed, another one is left
grep -h "Sync stalled to" logs/*.log | tail -20
```

### Method 2: Ask the P2P Orchestrator

```bash
# Ways the orchestrator uses for each node, with their failures
curl -s http://localhost:8770/connectivity/transport_stats \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" | jq '.nodes'
```

### Method 3: Manual Transport Tests

```bash
NODE_IP="100.123.45.67"

# Test P2P HTTP (port 8770)
curl -s --connect-timeout 5 "http://${NODE_IP}:8770/health" && echo "P2P: OK" || echo "P2P: FAILED"

# Test SSH
ssh -o ConnectTimeout=5 -i ~/.ssh/id_cluster ubuntu@${NODE_IP} "echo SSH: OK" 2>/dev/null || echo "SSH: FAILED"

# Test rsync
rsync --dry-run -e "ssh -i ~/.ssh/id_cluster" /tmp/test.txt ubuntu@${NODE_IP}:/tmp/ && echo "Rsync: OK" || echo "Rsync: FAILED"
```

---

## Diagnosis

### Check One Node

```bash
# Put the name of the node, as /status shows it, in place of NODE_ID
curl -s "http://localhost:8770/connectivity/diagnose/NODE_ID" \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" | jq
```

The answer shows for each way whether the node can be reached (`probes`), and the best one (`best_transport`).

### Check for Network Issues

```bash
# Check Tailscale status
tailscale status | grep ${NODE_NAME}

# Check direct connectivity
ping -c 3 ${NODE_IP}

# Check port availability
nc -zv ${NODE_IP} 8770 2>&1 | grep -o "succeeded\|failed"
nc -zv ${NODE_IP} 22 2>&1 | grep -o "succeeded\|failed"
```

---

## Recovery Procedures

### Option 1: Let the Node Receive Data Again

First repair the connection. `SyncRouter` then allows the node again by itself when it is reported as online or
recovered, or after the event `SYNC_FAILURE_CRITICAL`. If that doesn't happen, restart the program that runs the sync.
It starts without any noted failures.

### Option 2: Copy a Model by Hand

```bash
rsync -av -e "ssh -i ~/.ssh/id_cluster" models/canonical_hex8_2p.pth \
  ubuntu@${NODE_IP}:~/ringrift/ai-service/models/
```

### Option 3: Copy a Database by Hand

Never write over a database on the other computer: it may hold games that exist nowhere else. Make a copy, send it
under a new name, and check it there.

```bash
sqlite3 data/games/canonical_hex8_2p.db ".backup '/tmp/canonical_hex8_2p.copy.db'"

# base64 works through most firewalls and proxies
base64 < /tmp/canonical_hex8_2p.copy.db | ssh -i ~/.ssh/id_cluster ubuntu@${NODE_IP} \
  'base64 -d > ~/ringrift/ai-service/data/games/canonical_hex8_2p.incoming.db'

# Must print "ok"
ssh -i ~/.ssh/id_cluster ubuntu@${NODE_IP} \
  'sqlite3 ~/ringrift/ai-service/data/games/canonical_hex8_2p.incoming.db "PRAGMA integrity_check"'
```

### Option 4: Fix Underlying Network Issue

```bash
# For Tailscale issues
sudo tailscale up --reset
tailscale ping ${NODE_NAME}

# For SSH key issues
ssh-copy-id -i ~/.ssh/id_cluster ubuntu@${NODE_IP}

# For firewall issues (on node)
ssh -i ~/.ssh/id_cluster ubuntu@${NODE_IP} "
  sudo ufw allow 8770/tcp
  sudo ufw allow 22/tcp
  sudo ufw reload
"
```

---

## Transport-Specific Troubleshooting

### P2P HTTP Failures

**Common Causes**:

- P2P orchestrator not running
- Port 8770 blocked by firewall
- NAT issues (Lambda Labs nodes)

**Fix**:

```bash
# On the node, check P2P status
ssh -i ~/.ssh/id_cluster ubuntu@${NODE_IP} "
  curl -s http://localhost:8770/status || echo 'P2P not running'

  # Restart if needed
  sudo systemctl restart ringrift-p2p
"
```

### SSH/Rsync Failures

**Common Causes**:

- SSH key not authorized
- Host key changed
- Connection timeout

**Fix**:

```bash
# Clear old host key
ssh-keygen -R ${NODE_IP}

# Test with verbose
ssh -vv -i ~/.ssh/id_cluster ubuntu@${NODE_IP} "echo OK"

# Check authorized_keys on node
ssh -i ~/.ssh/id_cluster ubuntu@${NODE_IP} "cat ~/.ssh/authorized_keys"
```

### Base64 Transfer Failures

**Common Causes**:

- File too large (>500MB slow)
- Connection reset during transfer
- Disk space on target

**Fix**:

```bash
# Check disk space on target
ssh -i ~/.ssh/id_cluster ubuntu@${NODE_IP} "df -h ~/ringrift"

# Large files: send a compressed copy. Always use a new name on the other computer
gzip -c /tmp/copy.db | base64 | ssh -i ~/.ssh/id_cluster ubuntu@${NODE_IP} \
  "base64 -d | gunzip > ~/ringrift/ai-service/data/games/copy.incoming.db"
```

---

## Monitoring

| What                       | Look closer when     | Where                                            |
| -------------------------- | -------------------- | ------------------------------------------------ |
| Failures per node and way  | > 5                  | `/connectivity/transport_stats`: `http_failures` |
| Nodes that get no data     | > 20% of the cluster | Logs, see Method 1                               |
| Nodes left out for a while | any stays so         | `/circuit-breakers/nodes`                        |

---

## Related Documentation

- [CLUSTER_CONNECTIVITY.md](CLUSTER_CONNECTIVITY.md) - Network issues
- [CLUSTER_SYNCHRONIZATION.md](CLUSTER_SYNCHRONIZATION.md) - Sync procedures
- [SYNC_HOST_CRITICAL.md](SYNC_HOST_CRITICAL.md) - Critical sync hosts
