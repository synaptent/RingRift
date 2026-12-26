# Daemon Failure Recovery Runbook

This runbook covers detection, diagnosis, and recovery procedures for daemon failures in the RingRift AI training infrastructure.

**Created**: December 27, 2025
**Version**: 2.0 (December 2026: checked against the code)

## Overview

The RingRift AI service runs its daemons inside one program, the master loop, managed by `DaemonManager`. This runbook covers:

1. How to detect daemon failures
2. Common failure patterns and causes
3. Restart patterns

A `DaemonManager` in a Python session you start yourself is a new one: it shows every daemon as stopped, and can't
reach the ones of the master loop. The same goes for `launch_daemons.py --status` and `--stop`. So ask the master loop.

---

## Detecting Daemon Failures

### Method 1: Health Server Endpoints

The DaemonManager exposes HTTP health endpoints on port 8790:

```bash
# Check liveness (all critical daemons running)
curl http://localhost:8790/health

# Check readiness (system ready for traffic)
curl http://localhost:8790/ready

# Get detailed metrics
curl -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" http://localhost:8790/metrics
```

### Method 2: State of Every Daemon

```bash
# All that aren't running
curl -s http://localhost:8790/status \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" |
  jq '.daemons | with_entries(select(.value.state != "running"))'
```

---

## Common Failure Patterns

### Pattern 1: Startup Failure

**Symptoms**: Daemon never enters RUNNING state

**Common Causes**:

- Missing dependencies (import errors)
- Configuration errors
- Port conflicts

**Diagnosis**:

```bash
# Check logs for import errors
grep -r "ImportError\|ModuleNotFound" logs/

# Check for configuration issues
grep -r "Config\|ValueError" logs/coordination.log
```

**Recovery**: Fix the underlying issue and restart the master loop.

---

### Pattern 2: Crash Loop

**Symptoms**: Daemon starts but crashes repeatedly

**Common Causes**:

- Database connection failures
- Network timeouts
- Resource exhaustion

**Diagnosis**:

```bash
curl -s http://localhost:8790/status \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" | jq '.daemons.auto_sync'

# The reason is in the log
grep -i "auto_sync" logs/coordination.log | grep -i "error\|failed\|restart" | tail -20
```

**Recovery**: Remove the cause. The daemon is then started again by itself, see [Restarts](#restarts).

---

### Pattern 3: Health Check Failure

**Symptoms**: Daemon running but health_check() returns unhealthy

**Common Causes**:

- High error rate
- Stale data
- Lost connections

**Diagnosis**:

```bash
grep -iE "unhealthy|health check" logs/coordination.log | tail -20
```

**Recovery**: Remove the cause the message names.

---

### Pattern 4: Event Subscription Loss

**Symptoms**: Daemon running but not processing events

**Common Causes**:

- EventRouter restarted without re-subscribing
- Subscription exception during startup

**Diagnosis**:

```bash
export RINGRIFT_LOG_LEVEL=DEBUG
# Check if events are being delivered
grep "Delivered to" logs/coordination.log | grep -v "YOUR_DAEMON"
```

**Recovery**: Restart the master loop. Daemons subscribe to their events when they start.

---

## Restarts

DaemonManager starts a failed daemon again by itself and waits longer each time:

| Restarts in the last hour | Wait before the next one                                |
| ------------------------- | ------------------------------------------------------- |
| 1 to 5                    | 5, 10, 20, 40, 80 seconds                               |
| 6 to 10                   | 160 to 320 seconds                                      |
| more                      | Much longer: the daemon counts as `degraded`, see below |

A daemon that isn't critical is then tried again only every few hours, a critical one sooner. The counting starts again
after an hour without a failure. A daemon with the state `import_failed` isn't tried again: a Python module is missing.

---

## Full System Recovery

If multiple daemons are failing, restart the master loop as a whole:

1. Stop the program that runs the daemons: Ctrl-C in its window, or stop its service. It ends its daemons in the right
   order.
2. Start it again. It starts them in the right order:

   ```bash
   python scripts/master_loop.py
   ```

---

## What to Watch

| What             | Look closer when | Where                  |
| ---------------- | ---------------- | ---------------------- |
| `restart_count`  | > 3 in 1 hour    | `/status` on port 8790 |
| `state`          | not `running`    | `/status` on port 8790 |
| Critical daemons | not ready        | `/ready` on port 8790  |

---

## Troubleshooting Checklist

1. **Check logs**: `grep "ERROR\|CRITICAL" logs/coordination.log`
2. **Check restart count**: Is daemon in crash loop?
3. **Check dependencies**: Are required services running (P2P, DB)?
4. **Check resources**: Disk space, memory, connections
5. **Check event subscriptions**: Is EventRouter healthy?
6. **Check startup order**: Did dependencies start first?

---

## Related Documentation

- [EVENT_SYSTEM_REFERENCE.md](../EVENT_SYSTEM_REFERENCE.md) - Event subscription order
- [CLUSTER_CONNECTIVITY.md](CLUSTER_CONNECTIVITY.md) - Network troubleshooting
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) - General troubleshooting
