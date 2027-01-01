# Training Fleet Runbook

## Status: no fleet is running

The seven GH200 computers described here are no longer available, and no other
fleet has replaced them. Nothing below can be run against them. The steps are
kept for the case that computers are rented again.

- The loop itself, `ai-service/scripts/minimal_alphazero_loop.py`, needs only one
  machine with a GPU and a starting network. Start it with
  `scripts/run_proven_experiment.sh`, see
  [REPRODUCIBILITY.md](../REPRODUCIBILITY.md). How long it takes on an ordinary
  GPU has not been measured.
- Training supports only the classic rules, while new games are decided by
  points. See [Where the rules work](../rules/STANDARD_RULES.md#where-the-rules-work).
- The published ratings come from the old fleet. [RESULTS.md](../RESULTS.md)
  gives their dates.

Before using these steps with new computers, replace the old nodes in the places
below. They were found on January 1, 2027 by searching the programs this runbook
uses. The list may be incomplete, and other scripts contain old addresses too, so
search again before you start.

Deployment and checks:

- `NODES` in `ai-service/scripts/deploy_minimal_loops.sh` and in
  `ai-service/scripts/restart_dead_loops.sh`, which contain the same old addresses
- `SUPPORTED_NODES` in `ai-service/scripts/training_status.py`, also with old addresses
- `ai-service/config/node_roles.yaml` and `docs/data/training_fleet_manifest.json`
- the private `ai-service/config/distributed_hosts.yaml`

P2P service:

- `BOOTSTRAP_SEEDS` in `ai-service/scripts/p2p/managers/initialization_manager.py`:
  five fixed addresses that every node adds to the peers you name.
  `RINGRIFT_P2P_BOOTSTRAP_SEEDS` does not change this list, only the one of the same
  name in `ai-service/app/p2p/constants.py`, which also contains old addresses.
- the fallback addresses in `ai-service/scripts/p2p/loops/elo_sync_loop.py` and
  `ai-service/scripts/p2p/mixins/game_count_mixin.py`

On each new computer, `/etc/ringrift/node.conf`:

- The training, self-play worker and evaluator services cannot start without this
  file, and `deploy_training_service.sh` does not write it. The installer in the
  [restart checklist](../../ai-service/docs/runbooks/CLUSTER_RESTART_CHECKLIST.md#8-start-the-rest)
  writes some settings into it, but neither the two switches below nor `PEER_LIST`,
  from which the P2P unit in `ai-service/config/systemd` reads its peers.
- Trainers need both `RINGRIFT_SELFPLAY_AUTOSTART=true` and
  `RINGRIFT_TRAINING_AUTOSTART=true`. Self-play workers need only the first,
  evaluators only the second.
- `ai-service/config/node.conf.example` explains the settings. Its addresses are old.

## About this runbook

This runbook covers the checked-in operational path for RingRift training nodes.
It is intentionally read-only guidance: do not restart or redeploy live nodes
unless you are doing an explicit operational task.

Use this with:

- `docs/data/training_fleet_manifest.json` for the role/config map of April 16, 2026.
- `ai-service/config/node_roles.yaml` for checked-in workload roles.
- `ai-service/config/distributed_hosts.yaml` for the private runtime host
  inventory used by role-aware deployment.

## Preconditions

- Run commands from the repository root unless a command says `cd ai-service`.
- SSH access uses `~/.ssh/id_cluster`.
- The target nodes are expected to have `~/ringrift` checked out and a Python
  virtual environment under `~/ringrift/ai-service/venv`.
- The role-aware systemd deployment requires the private, untracked
  `ai-service/config/distributed_hosts.yaml`. The checked-in
  `distributed_hosts.yaml.example` and `distributed_hosts.template.yaml` files
  are templates, not live inventory.

## Local Preflight

Before deploying code or restarting a trainer, run the local preflight slice:

```bash
cd ai-service
PYTHONPATH=. python3 scripts/validate_training_fleet_docs.py
PYTHONPATH=. python3 -m pytest -q tests/unit/scripts/test_minimal_alphazero_loop.py
bash scripts/deploy_minimal_loops.sh --dry-run
```

If you are using the role-aware systemd path and have the private host inventory:

```bash
cd ai-service
bash scripts/deploy_training_service.sh --dry-run
```

Do not use `--skip-preflight` except for an explicit break-glass recovery where
the risk is understood and documented.

## Minimal-Loop Canary Deployment

`deploy_minimal_loops.sh` is the canary path for selected minimal AlphaZero
loops. It copies the minimal loop script, watchdog, and
supervisor to selected nodes, stops matching old processes for the same work
directory, then starts `minimal_loop_supervisor.sh` under `nohup`.

Examples:

```bash
cd ai-service
bash scripts/deploy_minimal_loops.sh --dry-run
bash scripts/deploy_minimal_loops.sh --only square8_2p
bash scripts/deploy_minimal_loops.sh --only hex8_2p
```

Status files on the remote node:

- `~/ringrift/ai-service/<work_dir>/progress.json`
- `~/ringrift/ai-service/<work_dir>/metrics.jsonl`
- `/tmp/minimal_alphazero_<config>.log`

Important reboot caveat: this path is not boot-persistent. It uses a remote
`nohup` supervisor, not an enabled systemd unit. After a node reboot, rerun the
deploy script for that config or migrate the node to the role-aware systemd
path.

## Role-Aware Systemd Deployment

`deploy_training_service.sh` reads `config/node_roles.yaml` plus the private
runtime inventory in `config/distributed_hosts.yaml`. It installs the right
systemd unit per node role:

- `ringrift-training.service` for trainer nodes.
- `ringrift-selfplay-worker.service` for self-play workers.
- `ringrift-evaluator.service` for evaluator nodes.
- `ringrift-p2p.service` for P2P sync/health.

Examples:

```bash
cd ai-service
bash scripts/deploy_training_service.sh --dry-run
bash scripts/deploy_training_service.sh --only gh200-9 --restart
bash scripts/deploy_training_service.sh --only square8_2p --restart
```

Systemd units include `Restart=always` and `[Install] WantedBy=multi-user.target`.
They are boot-persistent when installed and enabled by the deployment flow.

## Deployment Path Map (April 16, 2026)

State recorded on April 16, 2026, in `docs/data/training_fleet_manifest.json`:

| Node              | Config / Role   | Deployment path     | Notes                                |
| ----------------- | --------------- | ------------------- | ------------------------------------ |
| `gh200-8`         | `hex8_2p`       | minimal-loop canary | v4 plateau-break experiment target   |
| `gh200-9`         | `square8_2p`    | minimal-loop canary | current strongest square8_2p trainer |
| `gh200-12`        | `square8_3p`    | minimal-loop canary | seat-fair multiplayer revalidation   |
| `gh200-10`        | `hex8_3p`       | role-aware systemd  | private inventory resolves the host  |
| `gh200-11`        | selfplay worker | role-aware systemd  | feeds `gh200-8`                      |
| `gh200-13`        | selfplay worker | role-aware systemd  | feeds `gh200-9`                      |
| `gh200-14`        | `square19_2p`   | role-aware systemd  | large-board trainer                  |
| `vultr-a100-20gb` | evaluator       | role-aware systemd  | evaluation/calibration node          |

### Code Drift On Long-Running Nodes

Long-running trainers and workers may temporarily lag `origin/main` because the
outer repo HEAD only advances on that node when the service restarts. This is
normal.

- Do not restart a healthy node just to remove code drift.
- Let trainers pick up non-critical changes on their next natural restart or
  planned deploy boundary.
- Only force an out-of-band restart when the missing commit fixes something
  relevant to that node's active role or corrects a data-integrity issue.

## Canary-To-Systemd Migration

Use this path when a canary trainer has proven stable enough that reboot
persistence matters more than manual control.

1. Confirm the node appears in both `config/node_roles.yaml` and the private
   `config/distributed_hosts.yaml`.
2. Fill the host entry with `ssh_host` or `tailscale_ip`, `ssh_user`, `ssh_key`,
   `ringrift_path`, and `venv_activate`. See
   `config/distributed_hosts.yaml.example` for field meanings.
3. Run the local read-only checks:

   ```bash
   cd ai-service
   PYTHONPATH=. python3 scripts/validate_training_fleet_docs.py
   bash scripts/deploy_training_service.sh --dry-run --only <node-or-config>
   ```

4. Stop only the matching minimal-loop canary process for that config using the
   safe-stop command below. Do not delete the work directory or checkpoints.
5. Deploy the role-aware service:

   ```bash
   cd ai-service
   bash scripts/deploy_training_service.sh --only <node-or-config> --restart
   ```

6. Verify `systemctl status ringrift-training` and confirm the node resumes
   writing `<work-dir>/progress.json` and `<work-dir>/metrics.jsonl`.
7. Record the path change in `docs/data/training_fleet_manifest.json` in the
   same commit as any docs update. Do not change the manifest based only on an
   intended migration.

## Health Checks

Use read-only checks first:

```bash
cd ai-service
PYTHONPATH=. python3 scripts/autonomy_fleet_check.py
PYTHONPATH=. python3 scripts/fleet_health_check.py
PYTHONPATH=. python3 scripts/training_status.py
```

For a specific minimal-loop node, check process and progress state over SSH:

```bash
ssh -i ~/.ssh/id_cluster ubuntu@<host> \
  "pgrep -af 'minimal_loop_supervisor|minimal_alphazero_loop' || true"

ssh -i ~/.ssh/id_cluster ubuntu@<host> \
  "tail -n 40 ~/ringrift/ai-service/<work_dir>/metrics.jsonl 2>/dev/null || true"

ssh -i ~/.ssh/id_cluster ubuntu@<host> \
  "cat ~/ringrift/ai-service/<work_dir>/progress.json 2>/dev/null || true"
```

For systemd nodes:

```bash
ssh -i ~/.ssh/id_cluster ubuntu@<host> \
  "systemctl status ringrift-training ringrift-p2p --no-pager || true"

ssh -i ~/.ssh/id_cluster ubuntu@<host> \
  "journalctl -u ringrift-training -n 100 --no-pager || true"
```

## Reboot Behavior

- Minimal-loop canary deployment is not boot-persistent. Restart it manually
  with `deploy_minimal_loops.sh` after reboot.
- Role-aware systemd deployment is boot-persistent when units are installed and
  enabled. The training, self-play, evaluator, and P2P units use
  `Restart=always`.
- `ringrift-p2p.service` refreshes code on startup before launching the P2P
  service. Check its journal after a reboot because startup may fail if the node
  cannot reach GitHub or the working tree is unhealthy.

## Safe Stop And Rollback

For minimal-loop canaries, stop only the matching config/work directory:

```bash
ssh -i ~/.ssh/id_cluster ubuntu@<host> "
  pkill -f 'scripts/[m]inimal_loop_supervisor.sh.*<work_dir>' 2>/dev/null || true
  pkill -f 'scripts/[m]inimal_alphazero_loop.py.*--work-dir <work_dir>' 2>/dev/null || true
  pkill -f 'scripts/[p]ipeline_watchdog.py.*<work_dir>' 2>/dev/null || true
"
```

For systemd nodes:

```bash
ssh -i ~/.ssh/id_cluster ubuntu@<host> \
  "sudo systemctl stop ringrift-training ringrift-selfplay-worker ringrift-evaluator 2>/dev/null || true"
```

Rollback is a code deployment operation. Prefer reverting the offending commit
or checking out the previous known-good commit on the node, then restarting only
the affected service. Do not delete model checkpoints, replay data, or work
directories during rollback unless explicitly approved.

## Known Gaps

- The full role-aware deployment cannot be reproduced from a fresh clone alone
  because `config/distributed_hosts.yaml` is private runtime inventory.
- The minimal-loop canary path is reliable for live experiments but does not
  survive node reboot.
- `docs/data/training_fleet_manifest.json` is an orientation snapshot, not a
  live source of truth for node liveness or current iteration progress.
- Current result docs should be updated only after promotion evidence is checked
  in or otherwise captured durably.
