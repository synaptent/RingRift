# Event System Runbook

**Last Updated**: December 26, 2026 (checked against the code; includes the former `EVENT_DEBUGGING.md` and
`EVENT_WIRING_VERIFICATION.md`)

## Overview

The programs of the training service tell each other what happened with events, for example "a training run ended".

```
Program that reports → UnifiedEventRouter → subscribers in the same process
                                         → stage events (pipeline stages)
                                         → queue in SQLite → other processes on this computer
```

| Part                     | Location                                          | Purpose                                 |
| ------------------------ | ------------------------------------------------- | --------------------------------------- |
| `DataEventType`          | `app/distributed/data_events/event_types.py`      | The names of all events                 |
| `UnifiedEventRouter`     | `app/coordination/event_router.py`                | Passes events on, drops duplicates      |
| `CrossProcessEventQueue` | `app/coordination/cross_process_events.py`        | Queue between processes                 |
| `DeadLetterQueue`        | `app/coordination/dead_letter_queue.py`           | Keeps events whose handler failed       |
| Delegated subscriptions  | `app/coordination/event_subscription_registry.py` | Who listens to what, wired at the start |

The subscriptions exist only in the process that made them. `get_router()` in a Python session you start yourself has
none of those of the master loop. To see what the running programs do, use the log and the two databases.

The names are defined in `app/distributed/data_events/event_types.py` and re-exported via `app.distributed.data_events`.
All events are listed in [EVENT_SYSTEM_REFERENCE.md](../EVENT_SYSTEM_REFERENCE.md).

## Quick Diagnosis

The log of the master loop shows only warnings and errors of the daemons, see
[Where the Log Is](DAEMON_MANAGER_OPERATIONS.md#where-the-log-is). An event that was sent without trouble isn't in it.
The events themselves are in the queue between processes.

```bash
# Does every important event have a subscriber in the code? Only reads files
python scripts/audit_event_wiring.py

# Queue between processes: events, subscribers, how far each one is
python -m app.coordination.cross_process_events --stats

# Events whose handler failed
python scripts/dlq_dashboard.py

# Did the P2P orchestrator subscribe to its events?
curl -s http://localhost:8770/status | jq '.event_subscriptions'
```

The numbers of the queue are per user: it lies in `$XDG_RUNTIME_DIR/ringrift_coordination`, or in
`/tmp/ringrift_coordination_<user number>`. Run the command as the user the programs run as.

## Common Issues

### 1. A Handler Isn't Called

```bash
# Was the event sent? (kept for a day)
sqlite3 "file:/tmp/ringrift_coordination_$(id -u)/events.db?mode=ro" \
  "SELECT datetime(created_at, 'unixepoch', 'localtime'), event_type, source FROM events
   WHERE event_type LIKE 'training%' ORDER BY event_id DESC LIMIT 20"
```

| Cause                                      | Fix                                                          |
| ------------------------------------------ | ------------------------------------------------------------ |
| The program with the handler isn't running | See [DAEMON_FAILURE_RECOVERY.md](DAEMON_FAILURE_RECOVERY.md) |
| It started after the event was sent        | Receivers must start first, see `DAEMON_STARTUP_ORDER`       |
| Misspelled event name                      | Use `DataEventType`, not a string                            |
| Same event sent twice within 30 seconds    | Intended: the second one with the same content is dropped    |
| The handler failed                         | See issue 3                                                  |

### 2. A Handler Takes Too Long

```bash
grep -i "handler_timeout\|timed out" logs/master_loop.log | tail -10
```

A handler that waits for a file, a database or the network must not block the others:

```python
# Blocks all other handlers
async def _on_event(self, event):
    result = slow_database_query()

# Better
async def _on_event(self, event):
    result = await asyncio.to_thread(slow_database_query)
```

`RINGRIFT_EVENT_HANDLER_TIMEOUT` (seconds, default 600) sets the limit.

### 3. More and More Failed Events

```bash
# Which events failed, and why
python scripts/dlq_dashboard.py --pending --limit 20

# After the cause is repaired: try them again
python scripts/dlq_dashboard.py --retry --max-events 10
```

The daemon `dlq_retry` also tries them again by itself. Don't delete failed events to make the number smaller: each one
is work that wasn't done.

### 4. Events Don't Reach Another Process

1. `python -m app.coordination.cross_process_events --stats` must show the receiving process as a subscriber.
2. Both processes must run as the same user, see above.
3. Only events in `DATA_TO_CROSS_PROCESS_MAP` (`app/coordination/event_mappings.py`) are passed on.

Don't empty the queue. What the other processes haven't read yet would be lost for them.

### 5. After a Restart of the Router

Subscriptions are made when a program starts. If they are lost, restart the master loop as a whole.

## Writing Code with Events

```python
from app.coordination.event_router import DataEventType, get_event_payload, publish, subscribe


async def on_training_completed(event):
    payload = get_event_payload(event)
    print(payload.get("config_key"))


subscribe(DataEventType.TRAINING_COMPLETED, on_training_completed)

await publish(
    DataEventType.TRAINING_COMPLETED,
    {"config_key": "hex8_2p", "model_path": "models/my_model.pth"},
    source="my_program",
)
```

Only send an event for something that really happened. The receivers can't tell a test from a real event, and
evaluate, promote or distribute models because of it. In tests, use a router of your own.

### Checklist for a New Event

- [ ] Add it to `DataEventType`
- [ ] Add the program that sends it and at least one that listens
- [ ] The listener starts first (`DAEMON_STARTUP_ORDER` in `app/coordination/daemon_types.py`)
- [ ] `python scripts/audit_event_wiring.py --verbose` doesn't list it as an orphan

## Environment Variables

| Variable                           | Default | Description                     |
| ---------------------------------- | ------- | ------------------------------- |
| `RINGRIFT_EVENT_HANDLER_TIMEOUT`   | 600     | Event handler timeout (seconds) |
| `RINGRIFT_EVENT_VALIDATION_STRICT` | false   | Reject unknown events           |

## See Also

- [P2P_ORCHESTRATOR_OPERATIONS.md](P2P_ORCHESTRATOR_OPERATIONS.md) - P2P cluster
- [DAEMON_MANAGER_OPERATIONS.md](DAEMON_MANAGER_OPERATIONS.md) - Daemon lifecycle
