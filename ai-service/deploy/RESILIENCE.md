# RingRift Cluster Resilience (P2P + Fallback)

## What Runs On Every Node

- `scripts/p2p_orchestrator.py` (HTTP P2P control plane, default port `8770`)
- `scripts/node_resilience.py` (keeps P2P up; runs fallback selfplay when disconnected; triggers disk cleanup)

## Linux (systemd + cron backup)

1. On the node (as root, or via `sudo`), run:
   - `ai-service/deploy/setup_node_resilience.sh <node-id> <coordinator-url>`
2. Start services:
   - `systemctl start ringrift-p2p`
   - `systemctl start ringrift-resilience`
3. Verify:
   - `curl http://localhost:8770/health`
   - `tail -f /var/log/ringrift/p2p.log`
   - `tail -f /var/log/ringrift/resilience.log`

Notes:

- `/etc/ringrift/node.conf` is the per-node config (includes `NODE_ID`, `COORDINATOR_URL`, `RINGRIFT_DIR`, `P2P_PORT`, `SSH_PORT`), with the settings that `ringrift-p2p.service` reads (`RINGRIFT_AI_PATH`, `P2P_SEEDS`, and `ADVERTISE_HOST` if you set `RINGRIFT_ADVERTISE_HOST`).
- Automatic code updates are off. `RINGRIFT_P2P_AUTO_UPDATE=1` turns them on at setup.
- If `SSH_PORT` isn’t provided, the setup script tries to infer it from `ai-service/config/distributed_hosts.yaml`.
- For hardened clusters, export `RINGRIFT_CLUSTER_AUTH_TOKEN` before running setup; it will be persisted into `node.conf` and used for authenticated requests.

## macOS (launchd)

1. On the Mac:
   - `ai-service/deploy/setup_node_resilience_macos.sh <node-id> <coordinator-url>`
2. Verify:
   - `curl http://localhost:8770/health`
   - `tail -f ~/Library/Logs/RingRift/p2p.log`
   - `tail -f ~/Library/Logs/RingRift/resilience.log`

## Data Sync + Cleanup

- Training sync (leader-only): `POST /sync/training`
- Cluster-wide sync (leader-only): `POST /sync/start`
- Cleanup (leader-triggered): `POST /cleanup` (local disk cleanup; `POST /cleanup/files` is kept for older callers and refuses game files)

`p2p_orchestrator.py` sync now pulls files over HTTP via `GET /sync/file` (served only from `ai-service/data/**` and requires auth when `RINGRIFT_CLUSTER_AUTH_TOKEN` is set).

## Training Loop Automation

- `scripts/p2p_orchestrator.py` exposes endpoints for training triggers (e.g. `POST /training/cmaes/start`; `POST /training/nnue/start` is blocked, see `app/config/nnue_cluster_training.py`) and includes an improvement-loop scaffold.
- `scripts/master_loop.py` is the canonical end-to-end automation daemon (selfplay → sync → training → eval → promote). Run it from a coordinator/training node once the cluster is stable.
  - _Legacy wrapper_: `scripts/unified_ai_loop.py` (requires `RINGRIFT_UNIFIED_LOOP_LEGACY=1`)
  - _Note: `pipeline_orchestrator.py` has been deprecated and moved to `scripts/archive/`_
