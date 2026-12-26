# Game Data Corruption Recovery Runbook

This runbook covers detection, diagnosis, and recovery procedures for corrupted game data in the RingRift AI training infrastructure.

**Created**: December 28, 2025
**Version**: 2.0 (December 24, 2026)
**Severity**: Critical

> **Version 1.0 of this page was unsafe. Don't follow an old copy.** Its Option 1 could delete good games:
> it deleted every game listed in `orphaned_games`, the table where the IntegrityCheckDaemon also keeps its
> tags. Its Option 3 copied games without their moves. Nothing on this page deletes a game now.

---

## Overview

Game data corruption can occur due to:

- Phase tracking bugs (e.g., hex8_4p corruption Dec 2025)
- Interrupted database writes
- Network transfer failures
- Move serialization errors

Corrupted games have moves that can't be replayed, so they can't be used for training as they are. Keep them
anyway: a game whose moves are damaged or missing can often be rebuilt from its saved positions.

---

## Detection Methods

### Method 1: Parity Validation Script

```bash
# Check a specific database
python scripts/check_ts_python_replay_parity.py \
  --db data/games/canonical_hex8_4p.db

# Check all canonical databases
for db in data/games/canonical_*.db; do
  echo "=== Checking $db ==="
  python scripts/check_ts_python_replay_parity.py --db "$db" --limit-games-per-db 100
done
```

### Method 2: Data Quality Checker

```bash
# Check database structure and content
python -m app.training.data_quality --db data/games/my_games.db

# Check for games with zero moves
python -c "
import sqlite3
conn = sqlite3.connect('data/games/canonical_hex8_4p.db')
result = conn.execute('''
    SELECT game_id, total_moves FROM games
    WHERE game_status = 'completed' AND total_moves = 0
''').fetchall()
print(f'Games with 0 moves: {len(result)}')
"
```

### Method 3: Export Failure Detection

```bash
# Export will fail with corrupted games
python scripts/export_replay_dataset.py \
  --db data/games/canonical_hex8_4p.db \
  --board-type hex8 --num-players 4 \
  --output /tmp/test_export.npz

# Check for specific error patterns:
# - "Move to=None" - Phase tracking bug
# - "Invalid move" - Serialization error
# - "State mismatch" - Rule engine parity issue
```

---

## Diagnosis

### Identify Corruption Pattern

Work on a copy, never on the database itself. `.backup` is safe while another program is writing.

```bash
DB=data/games/canonical_hex8_4p.db
COPY=data/games/recovery/canonical_hex8_4p.$(date +%Y%m%d_%H%M%S).copy.db
mkdir -p data/games/recovery
[ -s "$DB" ] && sqlite3 "$DB" ".backup '$COPY'"
sqlite3 "$COPY" "PRAGMA integrity_check; SELECT COUNT(*) FROM games;"
```

Go on only if this prints `ok` and the expected number of games. Then list the games with a ring placement
that has no destination, or with a move that can't be read:

```bash
sqlite3 -csv -header "$COPY" "
SELECT game_id, MIN(move_number) AS first_bad_move, COUNT(*) AS bad_moves
FROM game_moves
WHERE CASE WHEN json_valid(move_json)
           THEN move_type = 'place_ring' AND json_extract(move_json, '\$.to') IS NULL
           ELSE 1 END
GROUP BY game_id"
```

Other moves, such as `skip_placement`, may have no destination and still be correct. A move that was stored as
JSON inside JSON is listed too, although it can be read.

Then list the games that have no moves at all. The query above can't see them:

```bash
sqlite3 -csv -header "$COPY" "
SELECT game_id, created_at FROM games
WHERE NOT EXISTS (SELECT 1 FROM game_moves WHERE game_moves.game_id = games.game_id)"
```

A game that had just started when you made the copy can be in this list. Two empty lists don't prove that the
database is fine: a move without an id is in neither, nor is a move that is only `null`, unless it is a ring
placement.

### Common Corruption Patterns

| Pattern               | Symptom                                | Root Cause                           |
| --------------------- | -------------------------------------- | ------------------------------------ |
| `to=None`             | PLACE_RING moves have null destination | Phase extracted from post-move state |
| `position=None`       | PLACE moves missing position           | Terminal game phase serialization    |
| `Invalid chain`       | Chain capture fails                    | FSM state mismatch                   |
| `Board hash mismatch` | Hash differs from expected             | State not properly cloned            |

---

## Recovery Procedures

### Option 1: List the Corrupted Games

Best for small numbers of corrupted games. This makes a list and stops there. The database is not changed.

1. Make the copy (`$COPY`) as shown under [Identify Corruption Pattern](#identify-corruption-pattern), and
   keep it.
2. Save the results of the two queries there, each to a file with a name of its own:

   ```bash
   LIST="${COPY%.copy.db}.corrupted_games.csv"
   sqlite3 -csv -header "$COPY" "
   SELECT game_id, MIN(move_number) AS first_bad_move, COUNT(*) AS bad_moves
   FROM game_moves
   WHERE CASE WHEN json_valid(move_json)
              THEN move_type = 'place_ring' AND json_extract(move_json, '\$.to') IS NULL
              ELSE 1 END
   GROUP BY game_id" > "$LIST"

   NO_MOVES="${COPY%.copy.db}.games_without_moves.csv"
   sqlite3 -csv -header "$COPY" "
   SELECT game_id, created_at FROM games
   WHERE NOT EXISTS (SELECT 1 FROM game_moves WHERE game_moves.game_id = games.game_id)" > "$NO_MOVES"

   wc -l "$LIST" "$NO_MOVES"  # a file with games has one line more than games, for the header
   ```

3. Stop. Give the owner the lists and the copy. What happens to these games is their decision.

Don't put the lists into `orphaned_games`, and never delete games because they are in that table. A game listed
there only had no rows in `game_moves` when it was scanned.

### Option 2: Regenerate Database

Best for heavily corrupted databases (>10% failure rate). Leave the old database where it is, and write the
new games to a folder of their own.

```bash
# 1. Create fresh games next to the old database
python scripts/selfplay.py \
  --board hex8 --num-players 4 \
  --num-games 1000 --engine heuristic \
  --output-dir data/games/hex8_4p_fresh

# 2. Dispatch cluster-wide regeneration
curl -X POST http://leader-ip:8770/dispatch_selfplay \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"board_type": "hex8", "num_players": 4, "num_games": 500, "engine_mode": "heuristic-only"}'
```

Check the new database with the steps under [Post-Recovery Validation](#post-recovery-validation). Replacing
the old one is the owner's decision. Before that, stop every program that uses the old database, and keep a
`.backup` copy of it. Never rename or move only the `.db` file: games that are still in its `-wal` file would
be lost.

### Option 3: Partial Recovery

There is no tested command for this yet. The older version copied only the rows of the `games` table, so the
new database had no moves and no saved positions. Make the list from Option 1 and keep the database.

---

## Prevention

### 1. Pre-Commit Validation

```python
# In GameWriter.finalize()
def finalize(self):
    # Validate all moves before committing
    for move in self.moves:
        if move.type == "PLACE_RING" and move.to is None:
            raise InvalidGameError(f"Move has null destination: {move}")

    self._commit()
```

### 2. Parity Gate

Run parity validation before training:

```bash
# Require parity pass before export
python scripts/check_ts_python_replay_parity.py \
  --db data/games/canonical_hex8_4p.db \
  --fail-on-divergence
```

### 3. IntegrityCheckDaemon

**Don't start this daemon on real databases yet.** It tags every game that has no rows in `game_moves`, and
deletes the tagged games after 7 days. That includes games still being played and games that can be rebuilt
from their saved positions. Before starting it, check that `_cleanup_quarantine` in
`app/coordination/integrity_check_daemon.py` deletes from `orphaned_games` only.

---

## Post-Recovery Validation

After recovery, verify data quality:

```bash
# 1. Check game count
sqlite3 data/games/canonical_hex8_4p.db "SELECT COUNT(*) FROM games"

# 2. Run parity check
python scripts/check_ts_python_replay_parity.py \
  --db data/games/canonical_hex8_4p.db

# 3. Test export
python scripts/export_replay_dataset.py \
  --db data/games/canonical_hex8_4p.db \
  --board-type hex8 --num-players 4 \
  --output /tmp/test_hex8_4p.npz

# 4. Validate training data
python -m app.training.data_quality --npz /tmp/test_hex8_4p.npz
```

---

## Related Documentation

- [PARITY_MISMATCH_DEBUG.md](PARITY_MISMATCH_DEBUG.md) - TS/Python parity issues
- [CLUSTER_SYNCHRONIZATION.md](CLUSTER_SYNCHRONIZATION.md) - Data sync procedures
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) - General debugging
- [DISK_SPACE_MANAGEMENT.md](DISK_SPACE_MANAGEMENT.md) - Freeing disk space without losing games
