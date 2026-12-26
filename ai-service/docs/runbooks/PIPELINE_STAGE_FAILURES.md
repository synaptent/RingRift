# Pipeline Stage Failures Runbook

This runbook covers diagnosis and resolution of failures in the RingRift training pipeline stages: export, train, evaluate, and promote.

**Created**: December 28, 2025
**Version**: 2.0 (December 2026: checked against the code)
**Severity**: High

---

## Overview

The training pipeline has 4 main stages:

```
Selfplay → Export → Train → Evaluate → Promote
```

Each stage can fail independently, blocking downstream stages. This runbook covers diagnosis and recovery for each.

---

## Pipeline Stage Detection

The programs that run the stages keep their state in the memory of the master loop. A Python session you start
yourself shows nothing of it. Ask the master loop, or look at its log.

### Check the Programs

```bash
curl -s http://localhost:8790/status \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" |
  jq '.daemons | {data_pipeline, training_trigger, evaluation, auto_promotion}'
```

Each entry shows the `state` and how often the program was restarted (`restart_count`).

### Check Stage Events

```bash
# Which stages began, ended or failed? (kept for a day)
sqlite3 "file:/tmp/ringrift_coordination_$(id -u)/events.db?mode=ro" \
  "SELECT datetime(created_at, 'unixepoch', 'localtime'), event_type, source FROM events
   WHERE event_type LIKE 'training_%' OR event_type LIKE 'evaluation_%' OR event_type LIKE '%promot%' ORDER BY event_id DESC LIMIT 20"
```

---

## Stage 1: Export Failures

### Detection

```bash
# When was the training file written last?
ls -l data/training/hex8_2p.npz

grep -i "export" logs/master_loop.log | tail -20
```

### Common Causes

| Symptom                    | Cause                  | Fix                          |
| -------------------------- | ---------------------- | ---------------------------- |
| "No games found"           | Empty/missing database | Run selfplay first           |
| "Parity validation failed" | Move replay mismatch   | See PARITY_MISMATCH_DEBUG.md |
| "Permission denied"        | NPZ write permission   | `chmod 755 data/training`    |
| "Out of memory"            | Large dataset          | Use `--max-samples` flag     |

### Recovery

```bash
# Manual export with debugging
python scripts/export_replay_dataset.py \
  --db data/games/canonical_hex8.db \
  --board-type hex8 --num-players 2 \
  --output data/training/hex8_2p.npz \
  --max-samples 100000
```

When the parity check blocks the export, see [PARITY_GATE_RESOLUTION.md](PARITY_GATE_RESOLUTION.md). Don't switch the
check off.

---

## Stage 2: Training Failures

### Detection

```bash
# Check for training errors
grep -i "training\|train" logs/training.log | tail -20

# Check GPU status
nvidia-smi
```

### Common Causes

| Symptom                  | Cause                   | Fix                      |
| ------------------------ | ----------------------- | ------------------------ |
| "CUDA out of memory"     | Batch size too large    | Reduce `--batch-size`    |
| "No training data"       | NPZ file missing        | Run export first         |
| "Loss is NaN"            | Learning rate too high  | Reduce `--learning-rate` |
| "Early stopping"         | Validation loss plateau | May need more data       |
| "Checkpoint load failed" | Corrupted checkpoint    | Use an earlier one       |

### Recovery

```bash
# Resume from last checkpoint
python -m app.training.train \
  --board-type hex8 --num-players 2 \
  --data-path data/training/hex8_2p.npz \
  --resume models/checkpoints/hex8_2p_epoch_10.pth

# Start fresh with smaller batch size
python -m app.training.train \
  --board-type hex8 --num-players 2 \
  --data-path data/training/hex8_2p.npz \
  --batch-size 256 \
  --epochs 50
```

### Training Appears Stuck

```bash
# Is a training process running on the node?
pgrep -fl app.training.train
nvidia-smi
```

If there is one that doesn't move on, end that process by its number. Its checkpoints stay, so continue with `--resume`.

---

## Stage 3: Evaluation Failures

### Detection

```bash
curl -s http://localhost:8790/status \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" |
  jq '.daemons.evaluation'

grep -i "evaluation" logs/master_loop.log | tail -20
```

### Common Causes

| Symptom              | Cause                        | Fix                 |
| -------------------- | ---------------------------- | ------------------- |
| "Model not found"    | Model path wrong             | Check symlinks      |
| "Opponent not found" | Missing heuristic AI         | Check imports       |
| "Game timeout"       | Slow inference               | Reduce simulations  |
| "All games crashed"  | Model produces invalid moves | Check model version |

### Recovery

```bash
# Manual gauntlet evaluation against the random and the heuristic player
python scripts/quick_gauntlet.py \
  --model models/canonical_hex8_2p.pth \
  --board-type hex8 --num-players 2 \
  --games 50
```

The evaluation program picks up a new model by itself after training. There is no command that puts a model in its
queue.

---

## Stage 4: Promotion Failures

### Detection

```bash
# Promotions and rejections (kept for a day)
sqlite3 "file:/tmp/ringrift_coordination_$(id -u)/events.db?mode=ro" \
  "SELECT datetime(created_at, 'unixepoch', 'localtime'), event_type, source FROM events
   WHERE event_type LIKE '%promot%' ORDER BY event_id DESC LIMIT 20"
```

### Common Causes

| Symptom               | Cause             | Fix                                       |
| --------------------- | ----------------- | ----------------------------------------- |
| "Below threshold"     | Win rate too low  | Train more or adjust threshold            |
| "Symlink failed"      | Permission issues | `chmod 755 models/`                       |
| "Distribution failed" | Network issues    | See MODEL_DISTRIBUTION_TROUBLESHOOTING.md |

### Recovery

```bash
# Evaluate the model again and promote it if it passes
python scripts/auto_promote.py --gauntlet \
  --model models/my_model.pth \
  --board-type hex8 --num-players 2

# Create symlinks manually
ln -sf canonical_hex8_2p.pth models/ringrift_best_hex8_2p.pth
```

Don't report a promotion by hand that didn't take place: other programs then send the model to every node.

---

## Circuit Breaker

After several failures the pipeline leaves out a configuration for a while, so that it doesn't fail again and again.

```bash
grep -i "circuit" logs/master_loop.log | tail -20
```

It tries again by itself after the waiting time. Repair the cause first. The state is part of the master loop, so there
is no command to reset it from outside.

---

## Monitoring

| What                        | Look closer when | Where                               |
| --------------------------- | ---------------- | ----------------------------------- |
| Failed stages               | > 3 per hour     | Log, see "Check Stage Events"       |
| Circuit breaker opens       | > 1 per day      | Log, see "Circuit Breaker"          |
| Time since the last stage   | > 2 hours        | Log, see "Check Stage Events"       |
| Restarts of a stage program | any              | `/status` on port 8790, see the top |

---

## Related Documentation

- [TRAINING_LOOP_STALLED.md](TRAINING_LOOP_STALLED.md) - Training loop issues
- [PARITY_MISMATCH_DEBUG.md](PARITY_MISMATCH_DEBUG.md) - Parity issues
- [MODEL_PROMOTION_WORKFLOW.md](MODEL_PROMOTION_WORKFLOW.md) - Promotion flow
