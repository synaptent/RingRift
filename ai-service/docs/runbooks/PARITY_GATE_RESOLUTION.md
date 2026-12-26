# Parity Gate Resolution Guide

**Last Updated:** 2025-12-28
**Status:** Resolved - Permanent solution implemented

> **Older versions of this page were unsafe. Don't follow an old copy.** They copied databases between machines
> with plain `rsync`. That overwrites the database on the other side, including games that only it has, and leaves
> out games that are still in the `-wal` file. This page now sends checked copies to a folder of their own.

---

## Overview

The parity gate validates that Python-generated games replay identically in TypeScript. This is essential because **TypeScript is the source of truth** for game rules.

**Current Status:** ✅ **RESOLVED** - A permanent solution using pre-computed TypeScript reference hashes is now available. Cluster nodes can validate parity without Node.js.

---

## Permanent Solution (December 2025)

### How It Works

The permanent solution stores TypeScript state hashes in the database, enabling cluster nodes to validate parity without running TypeScript:

```
┌─────────────────────────────────────────────────────────────────┐
│ COORDINATOR (has Node.js)                                       │
│                                                                 │
│  1. Run TypeScript parity validation                            │
│  2. Store TS state hashes in ts_parity_hashes table             │
│  3. Sync databases to cluster nodes                             │
└───────────────────────────────┬─────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│ CLUSTER NODES (no Node.js needed)                               │
│                                                                 │
│  4. Receive synced database with ts_parity_hashes table         │
│  5. Validate Python replay against stored TS hashes             │
│  6. Full parity verification without TypeScript runtime         │
└─────────────────────────────────────────────────────────────────┘
```

### Quick Start

**On Coordinator (with Node.js):**

```bash
cd ~/Development/RingRift/ai-service

# Populate TS hashes for all canonical databases
python scripts/run_python_parity_gate.py --all --populate-ts-hashes

# Or for specific database
python scripts/run_python_parity_gate.py --db data/games/canonical_hex8_2p.db --populate-ts-hashes
```

**Send copies to the cluster:**

First make the copies and check them. `.backup` is safe while another program is writing, and the copies include
the `ts_parity_hashes` table.

```bash
COPIES=data/parity_copies/$(date +%Y%m%d_%H%M%S)
mkdir -p "$COPIES"

for db in data/games/canonical_*.db; do
  [ -s "$db" ] || { echo "EMPTY   $db (left alone)"; continue; }
  copy="$COPIES/$(basename "$db")"
  sqlite3 "$db" ".backup '$copy'"
  before=$(sqlite3 "$db" "SELECT COUNT(*) FROM games")
  after=$(sqlite3 "$copy" "PRAGMA integrity_check; SELECT COUNT(*) FROM games" | tr '\n' ' ')
  if [ -n "$before" ] && [ "$after" = "ok $before " ]; then
    echo "COPIED  $db ($before games)"
  else
    echo "PROBLEM $db: $before games, copy says: $after"
  fi
done
```

`PROBLEM` can also mean that a program saved a game between the copy and the count. Copy again when it is idle.

Send the folder only if every line says `COPIED`, or `EMPTY` for a database you don't need. It gets the same name
on the node. Use the same terminal, because `COPIES` is only set there. Keep the `:?` part: with an empty `COPIES`,
`rsync` would otherwise send the whole computer.

```bash
NODE=ubuntu@nebius-backbone-1
ssh "$NODE" "mkdir -p ~/ringrift/ai-service/${COPIES:?Make the copies first}"
rsync -avz --ignore-existing "${COPIES:?Make the copies first}/" "$NODE:~/ringrift/ai-service/$COPIES/"
echo "Folder on the node: $COPIES"
```

The databases in the node's own `data/games` stay as they are. They can hold games that the copy doesn't have, so
replacing one is the owner's decision.

**On Cluster Nodes (no Node.js):**

```bash
cd ~/ringrift/ai-service

# The folder you sent (change this example)
COPIES=data/parity_copies/20261224_120000

for db in "$COPIES"/*.db; do
  [ -s "$db" ] || { echo "No copies in $COPIES"; continue; }
  # Check TS hash status, then validate against the stored TS hashes
  python scripts/run_python_parity_gate.py --db "$db" --check-ts-hash-status
  python scripts/run_python_parity_gate.py --db "$db" --use-ts-hashes
done
```

### Database Schema

The solution adds a `ts_parity_hashes` table to store TypeScript reference hashes:

```sql
CREATE TABLE ts_parity_hashes (
    game_id TEXT NOT NULL,
    move_number INTEGER NOT NULL,  -- 0 = initial state, 1+ = after move N
    ts_state_hash TEXT NOT NULL,
    ts_current_player INTEGER,
    ts_current_phase TEXT,
    ts_game_status TEXT,
    validated_at TEXT NOT NULL,
    PRIMARY KEY (game_id, move_number),
    FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
);
```

### Key Files

| File                                | Purpose                        |
| ----------------------------------- | ------------------------------ |
| `app/db/parity_validator.py`        | Core validation infrastructure |
| `scripts/run_python_parity_gate.py` | CLI for all parity gate modes  |

### CLI Reference

```bash
# COORDINATOR MODE: Populate TS hashes (requires Node.js)
python scripts/run_python_parity_gate.py --all --populate-ts-hashes

# CLUSTER MODE: Validate against stored TS hashes (no Node.js)
python scripts/run_python_parity_gate.py --all --use-ts-hashes

# STATUS CHECK: See which databases have TS hashes
python scripts/run_python_parity_gate.py --all --check-ts-hash-status

# LEGACY MODE: Python-only replay (checks Python consistency, not TS parity).
# Games that replay get the status "pending_gate", never "passed"; stored verdicts stay.
python scripts/run_python_parity_gate.py --all
```

### Workflow for New Data

1. **Generate selfplay on cluster** → games stored in database
2. **Sync database to coordinator** → coordinator has Node.js
3. **Populate TS hashes** → `--populate-ts-hashes`
4. **Sync enriched database back to cluster** → includes ts_parity_hashes table
5. **Cluster validates** → `--use-ts-hashes` without Node.js

---

## Legacy Information

The sections below document the original problem and alternative approaches. The permanent solution above supersedes these.

---

## Understanding the Problem

### What is the Parity Gate?

The parity gate replays Python-generated selfplay games through the TypeScript game engine to verify:

1. Same moves produce same game states
2. Victory conditions match
3. Territory calculations are identical

```
Python Selfplay → GameReplayDB → TypeScript Replay → Validate Match
```

### Why It's Failing

**Root Cause:** Cluster nodes (Vast.ai, RunPod, Nebius containers) don't have Node.js installed.

```bash
# On cluster node:
$ which npx
# No output - npx not found

$ node --version
# bash: node: command not found
```

The parity script requires:

```bash
npx ts-node -T ../scripts/selfplay-db-ts-replay.ts --db <database>
```

### Affected Databases

All 12 canonical configurations:

| Database                    | Status       | Games   |
| --------------------------- | ------------ | ------- |
| `canonical_hex8_2p.db`      | pending_gate | ~50,000 |
| `canonical_hex8_3p.db`      | pending_gate | ~10,000 |
| `canonical_hex8_4p.db`      | pending_gate | ~3,000  |
| `canonical_square8_2p.db`   | pending_gate | ~80,000 |
| `canonical_square8_3p.db`   | pending_gate | ~15,000 |
| `canonical_square8_4p.db`   | pending_gate | ~20,000 |
| `canonical_square19_2p.db`  | pending_gate | ~5,000  |
| `canonical_square19_3p.db`  | pending_gate | ~2,000  |
| `canonical_square19_4p.db`  | pending_gate | ~1,500  |
| `canonical_hexagonal_2p.db` | pending_gate | ~3,000  |
| `canonical_hexagonal_3p.db` | pending_gate | ~1,500  |
| `canonical_hexagonal_4p.db` | pending_gate | ~1,000  |

---

## Resolution Options

### Option 1: Run Parity Gate Locally (Recommended)

Since the local development machine has Node.js, run validation there:

```bash
# On local machine with Node.js
cd ~/Development/RingRift/ai-service

# Make a copy on the node and fetch it. Your own data/games/canonical_hex8_2p.db stays as it is
NODE=ubuntu@nebius-backbone-1
COPIES=data/parity_copies/$(date +%Y%m%d_%H%M%S)
ssh "$NODE" "cd ~/ringrift/ai-service && [ -s data/games/canonical_hex8_2p.db ] && mkdir -p $COPIES &&
  sqlite3 data/games/canonical_hex8_2p.db \".backup '$COPIES/canonical_hex8_2p.db'\""
mkdir -p "$COPIES"
rsync -avz --ignore-existing "$NODE:~/ringrift/ai-service/${COPIES:?Make the copies first}/" "$COPIES/"

# Go on only if this prints "ok" and the expected number of games
DB=$COPIES/canonical_hex8_2p.db
sqlite3 "$DB" "PRAGMA integrity_check; SELECT COUNT(*) FROM games;"

# Run parity validation
python scripts/check_ts_python_replay_parity.py \
  --db "$DB" \
  --limit-games-per-db 1000

# If parity fails, emit a state bundle for debugging
python scripts/check_ts_python_replay_parity.py \
  --db "$DB" \
  --emit-state-bundles-dir parity_bundles

# Diff a bundle to locate the first divergence
python scripts/diff_state_bundle.py \
  --bundle parity_bundles/<bundle>.state_bundle.json

# Or run the canonical gate script
python scripts/run_canonical_selfplay_parity_gate.py --board-type hex8 --num-players 2
```

**After validation passes:** report the result, with the name of the copy and the number of games checked. Don't
copy the database back: the node may have saved more games since, and they would be lost.

### Option 2: Install Node.js on Coordinator

Install Node.js on one coordinator node (nebius-backbone-1):

```bash
ssh ubuntu@nebius-backbone-1

# Install Node.js via nvm
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.39.7/install.sh | bash
source ~/.bashrc
nvm install 24
nvm use 24

# Install TypeScript dependencies
cd ~/ringrift
npm install

# Verify
npx ts-node --version
```

Then run parity on the coordinator:

```bash
cd ~/ringrift/ai-service
python scripts/run_canonical_selfplay_parity_gate.py --board-type hex8 --num-players 2
```

### Option 3: Allow Pending Gate for Training (Workaround)

If you need to train urgently while parity is pending:

```bash
# Set environment variable to allow pending_gate databases
export RINGRIFT_ALLOW_PENDING_GATE=1

# Export training data
python scripts/export_replay_dataset.py \
  --use-discovery --board-type hex8 --num-players 2 \
  --output data/training/hex8_2p.npz

# Train
python -m app.training.train \
  --board-type hex8 --num-players 2 \
  --data-path data/training/hex8_2p.npz
```

**Warning:** Training on unvalidated data risks learning from buggy games.

---

## Step-by-Step Resolution

### Step 1: Identify Unvalidated Databases

```bash
# List all pending_gate databases
for db in data/games/canonical_*.db; do
  status=$(sqlite3 "$db" "SELECT value FROM metadata WHERE key='parity_gate_status'" 2>/dev/null)
  echo "$db: ${status:-not_set}"
done
```

### Step 2: Run Validation (Local)

```bash
# Validate one database
python scripts/check_ts_python_replay_parity.py \
  --db data/games/canonical_hex8_2p.db \
  --limit-games-per-db 1000 \
  --fail-on-divergence

# If all games pass, this prints 0
echo $?
```

### Step 3: Update Database Status

On validation pass:

```bash
sqlite3 data/games/canonical_hex8_2p.db <<EOF
INSERT OR REPLACE INTO metadata (key, value) VALUES ('parity_gate_status', 'passed');
INSERT OR REPLACE INTO metadata (key, value) VALUES ('parity_gate_timestamp', datetime('now'));
INSERT OR REPLACE INTO metadata (key, value) VALUES ('parity_gate_games_checked', '1000');
EOF
```

On validation fail:

```bash
sqlite3 data/games/canonical_hex8_2p.db <<EOF
INSERT OR REPLACE INTO metadata (key, value) VALUES ('parity_gate_status', 'failed');
INSERT OR REPLACE INTO metadata (key, value) VALUES ('parity_gate_error', 'Move 42 mismatch: expected PLACE at (3,5), got PLACE at (3,4)');
EOF
```

### Step 4: Send Copies to the Cluster

Make the copies as shown under [Quick Start](#quick-start), then send that folder to each node from the same
terminal:

```bash
# Send to all GPU nodes
for host in nebius-backbone-1 runpod-h100 vast-12345; do
  ssh "root@$host" "mkdir -p ~/ringrift/ai-service/${COPIES:?Make the copies first}"
  rsync -avz --ignore-existing "${COPIES:?Make the copies first}/" "root@$host:~/ringrift/ai-service/$COPIES/"
done
```

This never replaces a database that a node is using. Whether a node should use the copy is the owner's decision.

---

## Troubleshooting Parity Failures

### Common Failure Patterns

#### 1. Move Position Mismatch

```
Parity Error: Move 15 mismatch
  Python: PLACE_RING to=(3, 5)
  TypeScript: PLACE_RING to=(3, 4)
```

**Cause:** Position serialization or board-topology mismatch

**Fix:** Check `app/board_manager.py` and `app/rules/serialization.py` against `src/shared/types/game.ts`

#### 2. Phase Mismatch

```
Parity Error: Move 22 phase mismatch
  Python: ATTACK
  TypeScript: PLACE_RING
```

**Cause:** Different phase transition logic

**Fix:** Compare `app/rules/phase_machine.py` and `app/rules/fsm.py` with `src/shared/engine/orchestration/turnOrchestrator.ts` and `src/shared/engine/fsm/TurnStateMachine.ts`

#### 3. Territory Calculation Mismatch

```
Parity Error: Final score mismatch
  Python: P1=24, P2=18
  TypeScript: P1=23, P2=19
```

**Cause:** Territory detection, validation, or collapse difference

**Fix:** Compare `app/rules/generators/territory.py`, `app/rules/mutators/territory.py`, and `app/rules/validators/territory.py` with `src/shared/engine/territoryDetection.ts`, `src/shared/engine/territoryProcessing.ts`, and `src/shared/engine/aggregates/TerritoryAggregate.ts`

#### 4. Chain Capture FSM Mismatch

```
Parity Error: Move 45 capture failure
  Python: captured_positions=[...]
  TypeScript: captured_positions=[]
```

**Cause:** Capture application or chain-continuation difference

**Fix:** Compare `app/rules/generators/capture.py`, `app/rules/mutators/capture.py`, `app/rules/validators/capture.py`, and `app/rules/capture_chain.py` with `src/shared/engine/captureLogic.ts` and `src/shared/engine/aggregates/CaptureAggregate.ts`

### Debug Workflow

1. **Identify failing game:**

```bash
python scripts/check_ts_python_replay_parity.py \
  --db data/games/canonical_hex8_2p.db \
  --limit-games-per-db 100 --compact   # one line for each difference
```

2. **Dump state at failure:**

```bash
RINGRIFT_TS_REPLAY_DUMP_STATE_AT_K=42 \
  npx ts-node -T ../scripts/selfplay-db-ts-replay.ts \
    --db data/games/canonical_hex8_2p.db \
    --game <game_id>
```

3. **Compare Python state:**

```python
from app.db.game_replay import GameReplayDB

# Work on a copy: opening a database can bring its tables up to date
db = GameReplayDB("/tmp/copy_of_canonical_hex8_2p.db")
state = db.get_state_at_move("<game_id>", 42, auto_inject=False)
print(state)
```

---

## Automation

### Scheduled Parity Validation

Add to coordinator crontab:

```bash
# Check 100 games of every canonical database daily at 2 AM
0 2 * * * cd ~/ringrift/ai-service && for db in data/games/canonical_*.db; do python scripts/check_ts_python_replay_parity.py --db "$db" --limit-games-per-db 100 --fail-on-divergence || echo "FAILED $db"; done >> logs/parity_gate.log 2>&1
```

### CI/CD Integration

In `.github/workflows/parity.yml`:

```yaml
parity-check:
  runs-on: ubuntu-latest
  steps:
    - uses: actions/checkout@v4
    - uses: actions/setup-node@v4
      with:
        node-version-file: .nvmrc
    - run: npm install
    - run: |
        python scripts/check_ts_python_replay_parity.py \
          --db data/games/test_sample.db \
          --limit-games-per-db 100 --fail-on-divergence
```

---

## Prevention

### Ensure Parity Before Production

1. **Local validation first:** Always run parity locally before syncing to cluster
2. **Sample validation:** Run on 100-1000 games, not full database
3. **Continuous monitoring:** Add parity checks to selfplay pipeline

### Recommended Workflow

```bash
# 1. Generate games locally (small batch)
python scripts/selfplay.py --board hex8 --num-players 2 --num-games 100 \
  --output-dir data/games/test_hex8_2p

# 2. Run parity check
python scripts/check_ts_python_replay_parity.py \
  --db data/games/test_hex8_2p/games.db

# 3. If pass, run full selfplay on cluster
ssh nebius-backbone-1 "cd ~/ringrift/ai-service && python scripts/selfplay.py ..."
```

---

## See Also

- [PARITY_MISMATCH_DEBUG.md](./PARITY_MISMATCH_DEBUG.md) - Deep debugging guide
- [TRAINING_DATA_REGISTRY.md](../../TRAINING_DATA_REGISTRY.md) - Data quality tracking
- [DEVELOPER_GUIDE.md](../DEVELOPER_GUIDE.md) - Development setup
