# Feedback Loop Troubleshooting Runbook

**Last Updated**: December 26, 2026 (checked against the code; includes the former `FEEDBACK_LOOP_DEGRADATION.md`)

## Overview

The feedback loops change what is played and trained next, based on earlier results. This runbook is for the case
that they no longer do so.

```
Selfplay → Games → Export → Training → Gauntlet → Promotion → Distribution
    ↑                                                              |
    +-------------------------- Curriculum Feedback ---------------+
```

| Loop                    | Program (daemon)         | Purpose                                                |
| ----------------------- | ------------------------ | ------------------------------------------------------ |
| **Training Feedback**   | `feedback_loop`          | Training intensity and exploration for each config     |
| **Gauntlet Feedback**   | `gauntlet_feedback`      | Reacts to evaluation results                           |
| **Curriculum Feedback** | `curriculum_integration` | Shifts the weights between configs                     |
| **Quality Feedback**    | `quality_monitor`        | Watches the quality of new games and reports it to all |

These programs run inside the master loop and keep their state in its memory. A Python session you start yourself
creates new, empty ones: it shows nothing of the running ones and can't change them. So use the address of the master
loop, its log, and the databases.

## Quick Diagnosis

```bash
# Do the programs run? How often were they restarted?
curl -s http://localhost:8790/status \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" |
  jq '.daemons | {feedback_loop, gauntlet_feedback, curriculum_integration, quality_monitor, evaluation}'

# What do they report?
grep -E "\[(FeedbackLoop|FeedbackLoopController|EvaluationFeedback|SelfplayFeedback|QualityFeedback)\]" \
  logs/coordination.log | tail -30

# Do the ratings still rise?
python scripts/elo_progress_report.py --days 7
```

A rating that no longer rises doesn't prove a fault in the feedback. A strong model improves more slowly.

## Common Issues & Fixes

### 1. A Program Doesn't Run

**Symptoms**: Its `state` isn't `running`, or it is missing from the list.

The log says why it ended:

```bash
grep -iE "feedback_loop|gauntlet_feedback|curriculum_integration|quality_monitor" logs/coordination.log |
  grep -i "error\|failed" | tail -20
```

**Fix**: Repair the cause, then restart the master loop. It starts these programs and connects them to the events. See
[DAEMON_MANAGER_OPERATIONS.md](DAEMON_MANAGER_OPERATIONS.md).

### 2. The Program Runs but Gets No Events

**Diagnosis**:

```bash
# Must appear after every start
grep -E "\[FeedbackLoopController\] (Subscribed to|Failed to subscribe)" logs/coordination.log | tail -5
```

**Fix**: Restart the master loop. The connection is only made at its start.

### 3. Training Ends but No Evaluation Follows

**Diagnosis**:

```bash
grep -iE "training_completed|evaluation_(completed|failed)" logs/coordination.log | tail -10
```

**Fix**: See stage 3 in [PIPELINE_STAGE_FAILURES.md](PIPELINE_STAGE_FAILURES.md). To evaluate a model by hand:

```bash
python scripts/quick_gauntlet.py \
  --model models/canonical_hex8_2p.pth \
  --board-type hex8 --num-players 2 \
  --games 50
```

### 4. Curriculum Weights Don't Change

**Symptoms**: Selfplay always runs the same configs despite poor results.

**Diagnosis**:

```bash
grep -iE "curriculum_rebalanced|curriculum" logs/coordination.log | tail -10
```

The weights depend on evaluation results. Without new evaluations, start with issue 3.

### 5. Low-Quality Games Are Used

**Diagnosis**:

```bash
# Quality of one database
python -m app.training.data_quality --db data/games/selfplay.db

grep -iE "quality_(degraded|check_failed|score_updated)" logs/coordination.log | tail -10
```

The limits are in `app/config/thresholds.py`. Change them there, in a pull request, not on one computer.

### 6. Event Handlers Take Too Long

**Symptoms**: `handler_timeout` in the log, and more and more events that failed.

**Diagnosis**:

```bash
grep -i "handler_timeout\|timed out" logs/coordination.log | tail -10

# Events that failed and wait for another try
python scripts/dlq_dashboard.py --pending
```

**Fix**: Find the slow handler in the log. To allow handlers more time, set `RINGRIFT_EVENT_HANDLER_TIMEOUT` (seconds)
for the master loop and restart it. The program `dlq_retry` of the master loop tries the failed events again.

## Don't Send Test Events

Don't publish an event such as `training_completed` or `model_promoted` by hand to try out the loop. The programs
can't tell it from a real one: they evaluate, promote or distribute a model that doesn't exist.

## Environment Variables

| Variable                             | Description                         |
| ------------------------------------ | ----------------------------------- |
| `RINGRIFT_EVENT_HANDLER_TIMEOUT`     | Event handler timeout (seconds)     |
| `RINGRIFT_CURRICULUM_CHECK_INTERVAL` | Curriculum check interval (seconds) |

## Related Runbooks

- [MODEL_PROMOTION_WORKFLOW.md](MODEL_PROMOTION_WORKFLOW.md) - Model promotion issues
- [COORDINATION_EVENT_SYSTEM.md](COORDINATION_EVENT_SYSTEM.md) - Event system reference
- [TRAINING_LOOP_STALLED.md](TRAINING_LOOP_STALLED.md) - Training issues
- [EVENT_WIRING_VERIFICATION.md](EVENT_WIRING_VERIFICATION.md) - Event subscription verification
- [DAEMON_MANAGER_OPERATIONS.md](DAEMON_MANAGER_OPERATIONS.md) - Daemon lifecycle
