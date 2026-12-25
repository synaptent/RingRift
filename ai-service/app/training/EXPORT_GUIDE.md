# Export Pipeline Guide

**Created**: December 2025
**Purpose**: Clarify export module roles and usage

## Current Architecture

| Module                  | Lines | Role                                                      |
| ----------------------- | ----- | --------------------------------------------------------- |
| `export_core.py`        | 536   | **Core utilities** - value computation, encoding, NPZ I/O |
| `export_cache.py`       | 396   | Caching layer for expensive computations                  |
| `dynamic_export.py`     | 294   | Feature version management                                |
| `incremental_export.py` | 494   | Streaming/incremental export                              |
| `game_record_export.py` | 191   | DB → game record extraction                               |

### Scripts

| Script                            | Lines | Role                                |
| --------------------------------- | ----- | ----------------------------------- |
| `export_replay_dataset.py`        | 1,312 | **Primary CLI** - full pipeline     |
| `export_gumbel_kl_dataset.py`     | 405   | Gumbel MCTS policy targets          |
| `export_training_from_cluster.py` | 133   | Lists databases; no longer exports  |
| `export_state_pool.py`            | 300   | State pool for distributed training |
| `export_canonical_to_jsonl.py`    | 192   | DB → JSONL conversion               |
| `export_from_metadata_json.py`    | 275   | Metadata-based export               |
| `export_heuristic_weights.py`     | 148   | Heuristic weight extraction         |

## Recommended Usage

### Standard Training Data Export

```bash
# Using GameDiscovery to find all databases
python scripts/export_replay_dataset.py \
    --use-discovery \
    --board-type hex8 \
    --num-players 2 \
    --output data/training/hex8_2p.npz

# From specific database
python scripts/export_replay_dataset.py \
    --db data/games/canonical_hex8_2p.db \
    --board-type hex8 \
    --num-players 2 \
    --output data/training/hex8_2p.npz
```

### Gumbel MCTS Training Data

```bash
# Export with KL-divergence policy targets from Gumbel MCTS
python scripts/export_gumbel_kl_dataset.py \
    --db data/games/gumbel_selfplay.db \
    --board-type square8 \
    --output data/training/sq8_gumbel.npz
```

### Which games are used

`export_replay_dataset.py` uses a stored game only if it replays completely under today's
rules and ends as recorded (`replay_filter.py`). Every move must be there, be legal, and be
made by the player to move. Saved positions must match, and the game must be over exactly
after its last move, with the recorded winner. Any other game is left out as a whole, and
so is a game in which a player resigned or ran out of time. No option switches this off,
and no game is changed or deleted.

The check looks at the moves, not at who played them: in games that
`run_self_play_soak.py` made in the modes `policy-only`, `diverse` and `diverse-cpu`, the
heuristic or a random network sometimes played under another player's name, and such games
pass (a normal training export leaves them out anyway, by their source, `soak_test` or `selfplay_soak`).

Each game is used only once, even if its copies have different ids (`equal_games.py`). Two
records are the same game if the starting position, the rule options and all moves are equal.
Of the copies that pass, the one with stored search probabilities for the most moves is used.
The order of the databases makes no difference. A game equal to one that is kept for
evaluation, or marked as excluded, in one of the databases given is left out of a normal
training export. Evaluation games that are in none of these databases can't be compared.

`--max-games` counts games that pass with one process, but games before the check with
several workers. Such an export can hold fewer games than asked for. All databases are read
in both cases, as a later one can hold a better copy of a game.

`--append` adds only games that the file doesn't have yet. It can't add to a file from
before this check. Make such a file again.

The export prints how many games and copies it left out and why. The training file holds the
same counts in `games_left_out` and `copies_left_out` (JSON) and the version of the check in
`replay_filter_version`. The reasons for copies are `same_id`, `other_id` (the game is used
under another id), `damaged` (fails the check, but another record of the game is used),
`equals_evaluation` and `in_file`.

### Training wants the mark

Training refuses a file that doesn't say its games passed this version of the check
(`checked_games.py`). Make the file again with `export_replay_dataset.py`, or from JSONL with
`jsonl_to_npz.py`, which runs the same check. The other JSONL converters don't. For an old file
that can't be made again, add `--allow-unchecked-games`. That is a person's decision: no program
may add it by itself. For HDF5, convert the new `.npz` file with
`scripts/convert_npz_to_hdf5.py`, which keeps the mark. For a joined file, make its parts again
and join them again.

- A file joined from several gets the mark only if all of them have it. The files say in
  `game_keys` which games they have. A game that an earlier file has is left out as a whole, also
  if it has another id there, and the log says how many and from which file. If a file doesn't say
  which games it has, or a new game in it has the same id as one that is left out, the joined file
  gets no mark, and the log says why. The search
  for files to join (`discover_and_combine_for_config`) leaves out those without the mark.
- If the parts were made with different `--learn-from` or policy target rules, the joined file says
  `mixed` and the log warns.
- If training looks for its file itself, it takes the newest one with the mark.
- The NNUE programs read databases instead. They use the games that a canonical database has as
  checked, check the others first and leave out those that fail. That takes from 1 minute (square8,
  2 players) to about half an hour (hexagonal) per 1,000 games. `--cache-path` saves doing it again.

## Module Roles

### export_core.py (Primary)

Core utilities used by all export scripts:

```python
from app.training.export_core import (
    # Value computation
    compute_value,           # (winner, perspective) → float
    value_from_final_winner, # GameState → value for 2p
    value_from_final_ranking,# GameState → values for N players
    compute_multi_player_values,  # Full multiplayer value vector

    # State encoding
    encode_state_with_history,  # GameState → numpy features

    # NPZ I/O
    NPZDatasetWriter,        # Streaming writer
    load_npz_dataset,        # Load for training
    validate_npz_dataset,    # Check integrity
)
```

### export_cache.py

Caches expensive computations (feature extraction, policy targets):

```python
from app.training.export_cache import ExportCache

cache = ExportCache(cache_dir="data/cache")
features = cache.get_or_compute(
    key=f"{game_id}_{move_idx}",
    compute_fn=lambda: encode_state_with_history(state, history),
)
```

### dynamic_export.py

Manages feature versions for compatibility:

```python
from app.training.dynamic_export import ExportSettings, get_feature_version

# Get current feature version
version = get_feature_version(board_type="hex8")

# Configure export settings
settings = ExportSettings(
    board_type="hex8",
    num_players=2,
    feature_version="v3",
    include_policy=True,
)
```

### incremental_export.py

Stream export for large datasets:

```python
from app.training.incremental_export import IncrementalExporter

exporter = IncrementalExporter(
    output_path="data/training/large_dataset.npz",
    chunk_size=10000,
)

for game_record in iterate_games(db_path):
    exporter.add_game(game_record)

exporter.finalize()
```

## Data Formats

### NPZ Format

Standard training data format:

```python
data = np.load("data/training/hex8_2p.npz")

# Features: [N, C, H, W] tensor
features = data["features"]  # Shape: (positions, channels, height, width)

# Policy targets: [N, policy_size] softmax distribution
policy = data["policy"]  # Shape: (positions, num_cells)

# Value targets: [N] for 2p, [N, num_players] for multiplayer
value = data["value"]  # Shape: (positions,) or (positions, num_players)

# Metadata
metadata = data["metadata"].item()  # Dict with board_type, num_players, etc.
```

### JSONL Format

Intermediate format for game records:

```json
{"game_id": "abc123", "board_type": "hex8", "num_players": 2, "winner": 1, "moves": [...]}
```

## Quality Checking

Always validate exported data before training:

```bash
# Validate NPZ file
python -m app.training.data_quality --npz data/training/hex8_2p.npz --detailed

# Validate database
python -m app.training.data_quality --db data/games/selfplay.db
```

## Migration Notes

### From Old Export Scripts

If using older export patterns:

```python
# Old: Multiple scattered scripts
python scripts/export_from_sqlite.py ...
python scripts/convert_to_npz.py ...

# New: Single unified script
python scripts/export_replay_dataset.py \
    --use-discovery \
    --board-type hex8 \
    --num-players 2 \
    --output data/training/hex8_2p.npz
```

### Feature Compatibility

When loading data with different feature versions:

```python
from app.training.dynamic_export import get_feature_adapter

# Adapt old features to new format
adapter = get_feature_adapter(from_version="v2", to_version="v3")
new_features = adapter.adapt(old_features)
```

## Files to Archive (future)

Once all users migrate to unified pipeline:

- `scripts/export_canonical_to_jsonl.py` → use `--format jsonl` flag
- `scripts/export_from_metadata_json.py` → use `--use-discovery`
