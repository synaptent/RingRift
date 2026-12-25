# Cluster Restart Checklist

Use this page to bring the RingRift training cluster back after it has been off, or to move it to
a new cluster password. Do the steps in order. Do not start the cluster from an older guide.

**Written:** December 24, 2026, by reading the code on `main` (`8165fea8d`). A few commands were
tried on one computer, but nothing here has been tried on a real cluster yet. That is what the
two-machine trial in step 7 is for.

**User** steps are for the owner of the accounts and the password. **Agent** steps can be done by
an AI agent or another helper. An agent asks for a yes before it stops, moves, deletes or starts
anything on a cluster machine.

| Step                                                                        | Who   |
| --------------------------------------------------------------------------- | ----- |
| [1. Find rented machines](#1-find-rented-machines)                          | User  |
| [2. List only the machines you will use](#2-list-only-the-machines-you-use) | Both  |
| [3. Turn everything off](#3-turn-everything-off)                            | Agent |
| [4. Put the same code on every machine](#4-put-the-same-code-everywhere)    | Agent |
| [5. Set a new cluster password](#5-set-a-new-cluster-password)              | User  |
| [6. Clear what the old cluster left](#6-clear-what-the-old-cluster-left)    | Agent |
| [7. Try it with two machines](#7-try-it-with-two-machines)                  | Agent |
| [8. Start the rest](#8-start-the-rest)                                      | Both  |
| [9. Rebuild the Aragora images](#9-rebuild-the-aragora-images)              | Agent |

[How to stop](#how-to-stop) is at the end. Read it before step 7.

Never put a password, a machine's address or the hosts file in a commit, a pull request, an issue
or a chat. This repository is public.

## Why the order matters

- **Old and new code cannot work together.** Pull requests
  [448](https://github.com/synaptent/RingRift/pull/448),
  [459](https://github.com/synaptent/RingRift/pull/459),
  [460](https://github.com/synaptent/RingRift/pull/460),
  [484](https://github.com/synaptent/RingRift/pull/484),
  [485](https://github.com/synaptent/RingRift/pull/485),
  [488](https://github.com/synaptent/RingRift/pull/488),
  [490](https://github.com/synaptent/RingRift/pull/490),
  [496](https://github.com/synaptent/RingRift/pull/496) and
  [503](https://github.com/synaptent/RingRift/pull/503) changed how machines prove who they are.
  New workers refuse older coordinators. So every machine is stopped, updated and started again
  together. A rolling update does not work for this change.
- **A starting machine sends the password to every peer it knows at a private address.** It uses
  plain HTTP. It withholds the password from public addresses and logs `Not sending the cluster
  token`, but it cannot tell whether a private address is still one of your machines. Peers come
  from `--peers`, the hosts file, peers saved from earlier runs, what other machines report, and a
  short list built into `scripts/p2p/managers/initialization_manager.py` that no setting turns
  off. Tailscale encrypts its own traffic, so this is safe only if every one of those addresses is
  a Tailscale address of a machine you still own. Steps 2 and 6 make that true.

## 1. Find rented machines

**User.** These need your sign-in.

- [ ] In the Lambda console, look for running instances and for storage that is still billed.
- [ ] In the Nebius console, do the same in every project.
- [ ] Decide for each machine: keep it for the cluster, or end the rental. Ending a rental
      deletes the machine's disk, so first copy off anything you still need.
- [ ] Turn off or delete provider API keys that nothing uses any more.

Programs rent, restart or replace machines by themselves only if one of these settings is on:
`RINGRIFT_AUTOSCALING_ENABLED`, `RINGRIFT_PROVIDER_ACTIONS_ENABLED` and `RINGRIFT_NODE_RECOVERY_ENABLED`.
Leave all three unset.

Two things have no setting. An AWS computer started with `cloud/aws/user-data.sh` stays on, and is billed, until you
terminate it. The P2P program is started by its own services, the keepalive services, `deploy/vast/onstart.sh`, the
cron line of `deploy/scripts/setup-cron-p2p.sh`, `vast_keepalive.py --auto` and `vast_orchestrator_cron.sh`: to keep
it off, disable or remove each of them.

## 2. List only the machines you use

**User**

- [ ] In the Tailscale admin console, remove every machine you do not recognise or no longer own.
      A removed machine can no longer be reached at its Tailscale address, which also covers the
      built-in list.

**Agent**

- [ ] On the machine you run the cluster from, open `ai-service/config/distributed_hosts.yaml`.
      It is not in git. If it is missing, copy `config/distributed_hosts.template.yaml`.
- [ ] Delete the entries of machines that are gone. Changing `status` is not enough: some code
      ignores it, and `scripts/start_p2p_cluster.py` starts every listed machine whose role is
      not `coordinator`.
- [ ] For each remaining machine set `tailscale_ip`, and use the same Tailscale address for
      `ssh_host`. Some requests that need the password fall back to `ssh_host`, and they fail if
      it is a public address.
- [ ] Set `p2p_voters`, and `raft_members` and `preferred_leader` if you use them, to machines
      that are still in the file.
- [ ] Look for matching names in `config/node_roles.yaml`. It is in git, it overrides the hosts
      file, and part of a name is enough to match.

## 3. Turn everything off

**Agent**, after the user's yes.

- [ ] Follow [How to stop](#how-to-stop) on every machine that ever ran RingRift, even if it
      looks idle. Start with the coordinator, because it restarts the others over SSH.

## 4. Put the same code everywhere

**Agent.** Run this from `ai-service/` on the machine that has the hosts file. These commands
connect to the machines over SSH, `--dry-run` included.

- [ ] See what would be updated:

  ```bash
  python scripts/update_all_nodes.py --include-coordinators --dry-run
  ```

- [ ] Look for uncommitted work on each machine. The update runs `git stash` there, which hides
      it:

  ```bash
  git status --short
  ```

- [ ] Update, and copy the hosts file to every machine:

  ```bash
  python scripts/update_all_nodes.py --include-coordinators --sync-config
  ```

  Do not add `--restart-p2p`. It updates and restarts machines a few at a time, so old and new
  code would run side by side.

- [ ] The script skips machines whose `status` is not `ready`, and it always pulls the newest
      `main`, whatever `--commit` says. Check that every machine prints the same commit:

  ```bash
  git rev-parse HEAD
  ```

- [ ] The script does not install Python packages. In each machine's `ai-service/` folder:

  ```bash
  venv/bin/python -m pip install -r requirements-dev.txt
  ```

## 5. Set a new cluster password

**User.** Do not reuse the old password, and type it only into a machine you trust. An agent must
not see it, so run these yourself and do not paste the output of the first block anywhere.

- [ ] On one machine, sign in as the account that will run the orchestrator, then make the
      password and save it in your password manager:

  ```bash
  sudo install -d -m 700 -o "$USER" /etc/ringrift
  (umask 077; openssl rand -hex 32 > /etc/ringrift/cluster_auth_token)
  cat /etc/ringrift/cluster_auth_token
  ```

- [ ] On every other machine, paste it in. Nothing appears while you paste:

  ```bash
  sudo install -d -m 700 -o "$USER" /etc/ringrift
  bash -c 'umask 077; read -rsp "Cluster password: " t && printf "%s\n" "$t" > /etc/ringrift/cluster_auth_token'
  ```

- [ ] If an old password file was already there, check that only you can read it now. If you get
      "Permission denied" above, the old file belongs to `root`: run
      `sudo rm /etc/ringrift/cluster_auth_token` and repeat.

  ```bash
  chmod 600 /etc/ringrift/cluster_auth_token
  ```

- [ ] Check that every machine prints the same fingerprint. This does not reveal the password:

  ```bash
  openssl dgst -sha256 /etc/ringrift/cluster_auth_token
  ```

- [ ] Remove old copies of the password. `RINGRIFT_CLUSTER_AUTH_TOKEN` wins over the file, so
      look for it in shell profiles, service files and `/etc/ringrift/node.conf`.

Macs set up with `deploy/setup_node_resilience_macos.sh` keep the password in
`~/Library/Application Support/RingRift/cluster_auth_token` instead. Where else the password is
looked up, and what needs it, is in
[P2P_ORCHESTRATOR_AUTH.md](../infrastructure/P2P_ORCHESTRATOR_AUTH.md). Prometheus and containers
that run CMA-ES workers need the new one too.

## 6. Clear what the old cluster left

**Agent.** Listing is safe. Ask before moving or deleting anything.

- [ ] In each machine's `ai-service/` folder, look for folders that are named like a database:

  ```bash
  python3 scripts/list_database_folders.py data/games
  ```

  An old bug, fixed in [488](https://github.com/synaptent/RingRift/pull/488), could copy `x.db`
  to `x.db/x.db`. Later copies of that database fail until the folder is gone, and other machines
  may have picked it up. If the script lists any folder, compare the file inside with the good
  copy elsewhere and ask the user which to keep before you remove the folder.
  - If the hosts file sets `storage_paths` → `games` for the machine, pass that folder instead.
  - The script does not look inside links. If `synced` is a link, pass the folder it points to.
  - Exit code 0 means none were found, 1 means some were, and 2 means a folder could not be read.
    On a new machine with no `data/games` yet, 2 is expected.

- [ ] Move aside the saved peers, jobs and votes of the old cluster. Otherwise a machine contacts
      its old peers, with the new password, and picks up old work. Skip any of these that do not
      exist:

  ```bash
  mkdir -p ../old-cluster-state
  mv p2p_state data/raft data/raft_work_queue.dump data/work_queue.db* ../old-cluster-state/
  ```

  `RINGRIFT_P2P_STATE_DIR`, `RINGRIFT_P2P_STORAGE_ROOT` and `RINGRIFT_WORK_QUEUE_DB` move these
  files. If one is set in `/etc/ringrift/node.conf` or a service file, look there as well.

## 7. Try it with two machines

**Agent**, after the user's yes to the two machines. Every other machine stays off.

Pick two machines that do nothing else. The orchestrator starts jobs by itself and can kill
programs whose names look like RingRift jobs.

**Prepare both machines**

- [ ] Clone the repository into a new folder, for example `~/ringrift-trial`, on the same commit,
      and install `requirements-dev.txt` into `ai-service/venv`. An empty clone has no games to
      damage and no saved peers.
- [ ] Give both clones the same `config/distributed_hosts.yaml`. List only these two machines,
      with `selfplay_enabled: false` and `training_enabled: false`, and name both under
      `p2p_voters`.
- [ ] On the second machine, make a file to copy:

  ```bash
  mkdir -p data && echo '{"trial": true}' > data/trial.json
  ```

**Start them by hand**, each in its own terminal, from `ai-service/` in the new clone. Do not use
the installer yet: it sets up jobs that restart the orchestrator. On both machines:

```bash
export RINGRIFT_CLUSTER_AUTH_TOKEN_FILE=/etc/ringrift/cluster_auth_token
export RINGRIFT_P2P_STATE_DIR="$PWD/p2p_state"
export RINGRIFT_P2P_AUTO_UPDATE=0
export RINGRIFT_AUTONOMOUS_QUEUE_ENABLED=false
export RINGRIFT_CLUSTER_HEALING_ENABLED=false
export RINGRIFT_REMOTE_P2P_RECOVERY_ENABLED=0
```

On the first machine only, so that it becomes the leader:

```bash
export RINGRIFT_IS_COORDINATOR=true
```

Then on each, with its own name from the hosts file and the other machine's Tailscale address:

```bash
PYTHONPATH=. venv/bin/python scripts/p2p_orchestrator.py \
  --node-id <this-machine> --peers http://<other-tailscale-address>:8770 \
  --ringrift-path "$PWD/.."
```

**Check.** Define this helper in a second `bash` or `zsh` terminal on the first machine. It sends
the password without showing it in the list of running programs:

```bash
rr() { curl -s --max-time 10 -K <(printf 'header = "Authorization: Bearer %s"\n' "$(cat /etc/ringrift/cluster_auth_token)") "$@"; }
```

- [ ] **It needs the password.** Before the real start, run the start command once on one machine
      with `RINGRIFT_CLUSTER_AUTH_TOKEN_FILE=/nonexistent` in front. It must stop with
      `no cluster auth token`.
- [ ] **It listens only where it should.** Every address shown must be `127.0.0.1`, `::1` or a
      Tailscale address. None may be `0.0.0.0`, `*`, `[::]` or a public address:

  ```bash
  sudo ss -ltnp | grep -E ':(4321|4322|8765|8766|8770|8771|8772|8790) '
  ```

- [ ] **It cannot be reached from outside.** From a computer that is not on your Tailscale
      network, this must fail to connect:

  ```bash
  curl --max-time 5 http://<public-address>:8770/health
  ```

- [ ] **It refuses strangers.** Against the second machine, the first command must print `401`
      and the second `200`:

  ```bash
  curl -s -o /dev/null -w '%{http_code}\n' http://<second-tailscale-address>:8770/files/list
  rr -o /dev/null -w '%{http_code}\n' http://<second-tailscale-address>:8770/files/list
  ```

- [ ] **They agree.** After about five minutes, run this on both. Both must show the same
      `leader_id`, `alive_peers` must count the other machine, and `voter_quorum_ok` must be
      `True`:

  ```bash
  curl -s http://127.0.0.1:8770/status | python3 -c 'import json,sys; d=json.load(sys.stdin); print({k: d.get(k) for k in ("node_id","role","leader_id","alive_peers","voter_quorum_ok","active_jobs")})'
  ```

- [ ] **The shared work queue works.** `is_ready` must be `true` under `work_queue` and under
      `job_assignments`, on both machines. They use ports 4321 and 4322. If one is not ready, note
      the error in the log and do not go on to step 8:

  ```bash
  curl -s http://127.0.0.1:8770/raft/status | python3 -m json.tool
  ```

  Do not rely on `raft_initialized`, which can be `true` when neither is ready.

- [ ] **A file arrives.** This must print `{"trial": true}`:

  ```bash
  rr http://<second-tailscale-address>:8770/files/data/trial.json
  ```

- [ ] **No surprises.** `active_jobs` stays `0`, and the logs name no machine or address outside
      the trial except the built-in list from step 2. If jobs start, stop the trial.
- [ ] **It stops and comes back.** Press Ctrl-C on the second machine. The first must stop
      counting it. Start it again, and both must agree again.
- [ ] Leave both running for a day, repeat the checks, then stop both with Ctrl-C.

**Stop the trial at once** if a check above fails, if a request without the password works, or if
a machine you did not start appears as a peer. If the password may have reached a machine you do
not own, go back to step 5 and make a new one.

## 8. Start the rest

**User:** give a yes with the trial's results in hand. **Agent:** then do the following.

- [ ] Repeat the checks in steps 4 to 6 if `main` has moved since. Every machine needs the same
      commit.
- [ ] On each Linux machine, run the installer from `ai-service/`, coordinator first:

  ```bash
  sudo env RINGRIFT_ADVERTISE_HOST=<this-machine's-tailscale-address> \
    ./deploy/setup_node_resilience.sh \
    <this-machine> http://<coordinator-tailscale-address>:8770
  ```

  It writes `/etc/ringrift/node.conf` with everything `ringrift-p2p.service` reads. Automatic
  updates stay off. Leave them off: machines would update at different times.

- [ ] On the coordinator, add `RINGRIFT_IS_COORDINATOR=true` to `/etc/ringrift/node.conf`
      **within five minutes**, because the installer also adds a cron job that starts the
      orchestrator. Do it again whenever you rerun the installer.

- [ ] Start it, then run the checks from step 7 on it:

  ```bash
  sudo systemctl restart ringrift-p2p ringrift-resilience
  ```

- [ ] Add one machine at a time. Wait until all of them agree on the leader before the next.
- [ ] Start other services only when you need them. The data server, Elo coordinator, model
      server and CMA-ES workers all need the password now. Name CMA-ES workers by Tailscale
      address. Machines without a `tailscale_ip` in the hosts file are left out of gossip.
- [ ] Before you push a database to a machine by hand, make sure nothing there has it open. A
      program that still has the old one open can delete the new one's side file and lose recent
      rows. On the receiving machine, this must print nothing:

  ```bash
  sudo lsof <path>/x.db*
  ```

  The automatic sync does not check this.

- [ ] If Kubernetes checks port 8790 with `httpGet`, change that to an `exec` check. The port no
      longer listens on the pod's own address.

With `config/systemd/ringrift-p2p.service`, leave `RINGRIFT_P2P_AUTO_UPDATE` off. While it is on, the
service pulls the newest code each time it starts, so one restart can leave machines on different
versions. A copy that was installed earlier does so in any case, so install the service again first.

## 9. Rebuild the Aragora images

**Agent**, with the user's yes to the deploy. This is a separate project and does not hold up the
steps above.

- [ ] Before Aragora is deployed again, build its images from clean, current code.
- [ ] Never deploy an image built between November 22 and December 17, 2026.

## How to stop

Other jobs restart the orchestrator, so turn those off first. Do the coordinator first: it
restarts missing machines over SSH.

For the trial, Ctrl-C in each terminal is enough. A second Ctrl-C forces it.

Stopping `ringrift-p2p` also kills every program on that machine whose command contains
`selfplay` or `gumbel_mcts`. Check that nothing else there uses those names.

**Linux**

1. Turn off the scheduled jobs, then look for others and remove their lines by hand:

   ```bash
   sudo mv /etc/cron.d/ringrift /etc/ringrift/cron.disabled
   crontab -l | grep -iE 'ringrift|p2p|watchdog'
   sudo crontab -l | grep -iE 'ringrift|p2p|watchdog'
   ```

2. Turn off the services, restarters first:

   ```bash
   for s in ringrift-keepalive ringrift-keepalive-vast ringrift-resilience \
     ringrift-improvement master-loop ringrift-p2p-orchestrator ringrift-p2p; do
     sudo systemctl disable --now "$s"
   done
   systemctl list-units 'ringrift*' --all
   ```

   "Unit not found" is fine.

3. On a rented container without systemd, also delete the block from
   `# BEGIN RINGRIFT RESILIENCE` to `# END RINGRIFT RESILIENCE` in `/root/onstart.sh`.

**macOS**

1. List the jobs:

   ```bash
   ls ~/Library/LaunchAgents/com.ringrift.*
   ```

2. Turn off each one that belongs to the cluster, `com.ringrift.keepalive` and
   `com.ringrift.resilience` first:

   ```bash
   launchctl unload -w ~/Library/LaunchAgents/<name>.plist
   ```

**Then on every machine**

1. See what is left. Look at each line before you stop it with `kill <number>`:

   ```bash
   pgrep -fl 'p2p_orchestrator|p2p_supervisor|p2p_keepalive|node_resilience|universal_keepalive|master_loop'
   pgrep -fl 'selfplay|train|cmaes|gauntlet'
   ```

   Jobs can outlive the orchestrator that started them.

2. This must fail to connect. Check again after ten minutes, because the scheduled jobs run every
   two to ten minutes:

   ```bash
   curl --max-time 5 http://127.0.0.1:8770/health
   ```

## Related pages

- [P2P_ORCHESTRATOR_AUTH.md](../infrastructure/P2P_ORCHESTRATOR_AUTH.md): who may connect, and where
  each service listens
- [P2P_ORCHESTRATOR_OPERATIONS.md](P2P_ORCHESTRATOR_OPERATIONS.md): running the orchestrator day
  to day
