# P2P Orchestrator Auth

This note documents the security model for the peer-to-peer orchestrator
(`scripts/p2p_orchestrator.py`) so cluster deployments stay consistent and we
don’t accidentally run unauthenticated control planes on public hosts.

## Always required

The orchestrator can run jobs, accept files and update code. It does not start
without a token, and there is no option to turn that off. Every node must have
the same token.

## Where it listens

By default the orchestrator listens on `127.0.0.1` and on the node's Tailscale
addresses. It does not start if there is no Tailscale address; pass
`--host 127.0.0.1` to run for one machine only.

Any other address, `0.0.0.0` included, is refused unless
`RINGRIFT_P2P_ALLOW_PUBLIC_BIND=1` is set. Only do that behind a firewall.

## Auth model

- A single shared bearer token is used across the cluster.
- Nodes attach it to peer requests via:
  - `Authorization: Bearer <token>`
- `scripts/p2p/access_policy.py` decides which requests need it:

| Request                                                              | Token                                 |
| -------------------------------------------------------------------- | ------------------------------------- |
| Anything but GET/HEAD                                                | Required                              |
| Listed read-only status pages (`/status`, `/metrics`, `/dashboard`…) | Not needed on a direct connection     |
| Any other GET (`/files/*`, `/work/claim*`…)                          | Required, also from this machine      |
| `/health`                                                            | Not needed                            |
| Through a reverse proxy or tunnel                                    | Required for everything but `/health` |

- Raft messages (ports 4321 and 4322) are encrypted with the same token.
- A node sends the token only to a private address (loopback, Tailscale, local network), to a
  Tailscale or one-word machine name, or over HTTPS to a public host named in
  `RINGRIFT_CLUSTER_HTTPS_HOSTS` (host names without port, separated by commas; none by default).
  Over HTTPS a full Tailscale name counts as public, because anyone can publish one.
  For any other address it logs `Not sending the cluster token` once and sends the request without
  it, and the peer then answers 401. This also holds for nodes started with
  `RINGRIFT_P2P_ALLOW_PUBLIC_BIND=1`, and for a tunnel or relay with a public name.

## Other services that use the token

These listen on loopback and the node's Tailscale addresses only, with no
override except for a CMA-ES worker in a container (see below). Without Tailscale they listen on loopback until it comes up.

| Service                       | Port | Open without the token | Needs the token                 |
| ----------------------------- | ---- | ---------------------- | ------------------------------- |
| Daemon manager health server  | 8790 | `/health`, `/ready`    | `/status`, `/metrics`, `/event` |
| Unified data sync API         | 8772 | `/health`              | `/status`, `/hosts`, `/trigger` |
| Data server                   | 8766 | `GET /health`          | Everything else                 |
| Elo sync coordinator          | 8766 | `GET /health`          | Everything else                 |
| Model server                  | 8765 | `GET /health`          | Everything else                 |
| CMA-ES worker                 | 8765 | `GET /health`          | Everything else                 |
| GPU and unified CMA-ES worker | 8766 | `GET /health`          | Everything else                 |
| Gossip data sync              | 8771 | Nothing                | Every connection                |

If no token is configured, the HTTP services answer health checks only and
gossip sync does not start. A gossip connection proves that both sides hold the
token without sending it (`app/distributed/gossip_channel.py`). Nodes from before
this change cannot gossip with newer ones, so update them together.

The data server (`scripts/aria2_data_sync.py serve`) sends game databases, models,
prepared data sets and Elo databases to other nodes. It serves regular files in
those folders only. A link to a file outside its folder is neither listed nor
served. The clients in this repository send the token themselves, so update the
server and its clients together. Torrents cannot carry a token, so data servers
are not added to them as web seeds.

The same goes for the Elo sync coordinator (`scripts/elo_db_sync.py --mode
coordinator`) and the model server (`scripts/p2p_model_distribution.py serve`).
The coordinator shares its default port with the data server, so one machine
cannot run both on it. To collect the coordinator's `/metrics`, give the
Prometheus scrape job the token:

```yaml
authorization:
  credentials_file: /etc/ringrift/cluster_auth_token
```

Prometheus must be able to read that file.

The CMA-ES workers (`scripts/cluster_worker.py`, `scripts/run_distributed_gpu_cmaes.py
--mode worker` and `scripts/run_unified_cmaes.py --mode worker`) follow the same
rules. Their coordinators send the token to private addresses only, and stop at the
start if they have none. Name workers by their Tailscale address: they do not listen
on the local network, and auto-discovery ignores a worker that this machine does not
reach over Tailscale.

A container has no Tailscale address of its own. Mount the token as a file and set
`WORKER_CONTAINER=1`, and `cluster_worker.py` also listens on the container's own
address. `docker/Dockerfile.cmaes-worker` shows the command, and
`docker/docker-compose.gpu.yml` is set up this way.

## Token sources (priority order)

1. CLI: `--auth-token`
2. Env: `RINGRIFT_CLUSTER_AUTH_TOKEN`
3. Env file: `RINGRIFT_CLUSTER_AUTH_TOKEN_FILE` (preferred)
4. If no file is named: `/etc/ringrift/cluster_auth_token`, where
   `deploy/setup_node_resilience.sh` puts it

Startup fails unless a token is resolved from one of the sources above. In
Python, get the header from `app.config.cluster_auth.cluster_auth_headers(url)`, with
the address of the request.

## Recommended: token file

Use a file so the secret isn’t exposed in process listings or environment dumps.

Example:

```bash
sudo install -d -m 700 /etc/ringrift
sudo sh -c 'openssl rand -hex 32 > /etc/ringrift/cluster_auth_token'
sudo chmod 600 /etc/ringrift/cluster_auth_token
```

Then set:

```bash
export RINGRIFT_CLUSTER_AUTH_TOKEN_FILE=/etc/ringrift/cluster_auth_token
```

## Reverse proxy requirements

If you run the orchestrator behind nginx, the proxy must forward the auth
header:

```
proxy_set_header Authorization $http_authorization;
```

## Dashboard

- The orchestrator serves a dashboard at `GET /dashboard`.
- The page itself opens without the token, but some panels and all actions need it.
- The dashboard UI includes an “Auth token (Bearer)” field; paste the shared token there.
- If the public dashboard endpoint is backed by a follower, it proxies leader-only APIs to the current leader (so you don’t need DNS to track leader changes).
- Node build/version strings are surfaced in `/api/cluster/status` (default: `git branch@sha`, override via `RINGRIFT_BUILD_VERSION`).

## Service templates

- macOS (launchd): `ai-service/config/launchd/com.ringrift.p2p-orchestrator.plist`
- Linux (systemd): `ai-service/config/systemd/ringrift-p2p-orchestrator.service`
- Env example: `ai-service/config/p2p_orchestrator.env.example`

## Job Submission via REST

The P2P orchestrator accepts job requests over HTTP (see [P2P_ADMIN_API.md](P2P_ADMIN_API.md)).

```bash
# Submit a selfplay job to the current leader
export RINGRIFT_CLUSTER_AUTH_TOKEN="$(cat /etc/ringrift/cluster_auth_token)"

curl -X POST http://leader-host:8770/start_job \
  -H "Authorization: Bearer ${RINGRIFT_CLUSTER_AUTH_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{
    "job_id": "selfplay-sq8-2p-001",
    "job_type": "selfplay",
    "config": {
      "board_type": "square8",
      "num_players": 2
    }
  }'
```

Supported `job_type` values include `selfplay`, `gpu_selfplay`, `hybrid_selfplay`, `nnue`, and `cmaes`.
For a full endpoint list, see [P2P_ADMIN_API.md](P2P_ADMIN_API.md).

## CLI Arguments Reference

### Core Arguments

| Argument           | Description                      | Default      |
| ------------------ | -------------------------------- | ------------ |
| `--node-id`        | Unique node identifier           | hostname     |
| `--host`           | Address to listen on (see above) | auto         |
| `--port`           | HTTP API port                    | 8770         |
| `--advertise-host` | Host address advertised to peers | auto-detect  |
| `--advertise-port` | Port advertised to peers         | same as port |
| `--peers`          | Comma-separated peer URLs        | -            |
| `--ringrift-path`  | Path to RingRift installation    | auto-detect  |

### Authentication Arguments

| Argument         | Description          | Default |
| ---------------- | -------------------- | ------- |
| `--require-auth` | No effect; always on | -       |
| `--auth-token`   | Bearer token value   | -       |

### Network Resilience Arguments

| Argument        | Description                       | Default |
| --------------- | --------------------------------- | ------- |
| `--relay-peers` | Relay peers for NAT-blocked nodes | -       |

### Storage Arguments

| Argument                  | Description                          | Default |
| ------------------------- | ------------------------------------ | ------- |
| `--storage-type`          | Storage backend (disk/ramdrive/auto) | auto    |
| `--sync-to-disk-interval` | Ramdrive sync interval (seconds)     | 300     |

### Environment Variables

| Variable                           | Description           |
| ---------------------------------- | --------------------- |
| `RINGRIFT_CLUSTER_AUTH_TOKEN`      | Bearer token value    |
| `RINGRIFT_CLUSTER_AUTH_TOKEN_FILE` | Path to token file    |
| `RINGRIFT_P2P_ALLOW_PUBLIC_BIND`   | Allow other addresses |
| `RINGRIFT_CLUSTER_HTTPS_HOSTS`     | Public HTTPS hosts    |
| `RINGRIFT_BUILD_VERSION`           | Build version string  |
| `NAT_SYMMETRIC_DETECTION_ENABLED`  | Enable NAT detection  |
| `DYNAMIC_VOTER_ENABLED`            | Enable dynamic quorum |

## Network Resilience Features

### NAT Traversal with Relay Support

For nodes behind NAT that cannot receive direct connections:

```bash
PYTHONPATH=. venv/bin/python scripts/p2p_orchestrator.py \
  --node-id nat-node \
  --relay-peers http://relay1:8770,http://relay2:8770
```

Relay peers forward heartbeats and gossip to NAT-blocked nodes.

### Ramdrive Auto-Detection

The orchestrator automatically detects RAM disk availability:

```bash
# Auto-detect (default)
--storage-type auto

# Force disk storage
--storage-type disk

# Force ramdrive
--storage-type ramdrive
```

When using ramdrive, data is synced to disk periodically:

```bash
--sync-to-disk-interval 300  # Sync every 5 minutes
```

### Gossip Protocol

The P2P orchestrator uses a gossip protocol for:

- Peer discovery
- Data replication
- Health propagation

Gossip runs over the main HTTP API port.

## Related Documentation

- [CLUSTER_RESTART_CHECKLIST.md](../runbooks/CLUSTER_RESTART_CHECKLIST.md) - Starting the cluster again safely
- [VAST_P2P_ORCHESTRATION.md](VAST_P2P_ORCHESTRATION.md) - Vast.ai P2P setup
- [DISTRIBUTED_SELFPLAY.md](../training/DISTRIBUTED_SELFPLAY.md) - Cluster selfplay
- [TRAINING_PIPELINE.md](../training/TRAINING_PIPELINE.md) - Training workflow
