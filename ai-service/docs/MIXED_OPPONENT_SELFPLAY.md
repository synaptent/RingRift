# Mixed Opponent Selfplay Guide

## Overview

Mixed opponent selfplay enables training data generation against diverse opponent strengths, improving model robustness and generalization. Instead of always playing against the same engine, the model faces a mix of:

- **Random opponents** - Maximum exploration and position diversity
- **Heuristic opponents** - Fast tactical play and common patterns
- **MCTS opponents** - Strong strategic depth
- **Minimax, MaxN and BRS opponents** - Tree search with the hand-written evaluation
- **Policy-only and descent opponents** - The network without a tree, and with best-first search
- **Earlier networks** - Only those you name, [see below](#pfsp-prioritized-fictitious-self-play)

One player of every game is the network with Gumbel MCTS. Only its moves carry a policy target. It sits in seat 1 in the
first game, in seat 2 in the second and so on, so that it learns from every seat.

## Quick Start

### Command Line

Default mix, which depends on the board and the number of players (`get_opponent_mix_for_board`):

```bash
python scripts/selfplay.py --board hex8 --num-players 2 --num-games 1000 --mixed-opponents
```

Custom mix (50% random, 30% heuristic, 20% MCTS):

```bash
python scripts/selfplay.py --board square8 --num-players 2 --num-games 500 \
  --mixed-opponents --opponent-mix "random:0.5,heuristic:0.3,mcts:0.2"
```

The [rules that new games have had since 28 December 2026](../../docs/rules/STANDARD_RULES.md) (without `--rules` the games
are classic). By default these games go into files of their own, apart from the classic ones:

```bash
python scripts/selfplay.py --board hex8 --num-players 2 --num-games 1000 --mixed-opponents --rules standard
```

### Programmatic Usage

```python
from app.training.mixed_opponent_selfplay import MixedOpponentSelfplayRunner
from app.training.selfplay_config import SelfplayConfig

# Create configuration
config = SelfplayConfig(
    board_type="hex8",
    num_players=2,
    num_games=1000,
    mixed_opponents=True,
    opponent_mix={"random": 0.3, "heuristic": 0.4, "mcts": 0.3},
    record_db="data/games/hex8_2p_mixed.db"
)

# Run selfplay
runner = MixedOpponentSelfplayRunner(config)
stats = runner.run()

print(f"Generated {stats.games_completed} games")
print(f"Throughput: {stats.games_per_second:.2f} games/sec")
```

### Curriculum Training

Use the "robust_diverse" curriculum stage for automated configuration:

```python
from app.training.selfplay_config import get_curriculum_config

# Get pre-configured mixed opponent settings
config = get_curriculum_config("robust_diverse", board_type="hex8", num_players=2)

# This creates:
# - 600 games with MIXED engine
# - Temperature 1.0
# - 400 MCTS simulations (for MCTS opponents)
# - 1 random opening move
# - The default opponent mix of the board
```

## Configuration Options

### Opponent Mix

Customize the opponent distribution via `opponent_mix` dict or `--opponent-mix` flag:

```python
# Python
config.opponent_mix = {
    "random": 0.2,      # 20% random opponents
    "heuristic": 0.5,   # 50% heuristic opponents
    "mcts": 0.3         # 30% MCTS opponents
}
```

```bash
# CLI
--opponent-mix "random:0.2,heuristic:0.5,mcts:0.3"
```

**Note**: Probabilities must sum to ~1.0 (automatically normalized if not).

### Opponent Characteristics

| Opponent Type | Speed     | Strength | Use Case                         |
| ------------- | --------- | -------- | -------------------------------- |
| **Random**    | Very Fast | Weakest  | Exploration, opening diversity   |
| **Heuristic** | Fast      | Medium   | Tactical patterns, quick games   |
| **MCTS**      | Slower    | Strong   | Strategic depth, quality targets |

## Integration with Existing Features

### PFSP (Prioritized Fictitious Self-Play)

PFSP chooses among earlier networks and favours those that are hardest to beat. It can only choose networks that you name,
because only those are loaded:

```bash
python scripts/selfplay.py --board hex8 --num-players 2 --num-games 1000 --mixed-opponents \
  --earlier-networks models/week1.pth models/week2.pth
```

They get a quarter of the games, or the share of `earlier_network` in `--opponent-mix`. The game database names the one
that played in `opponent_model_id`. With `--disable-pfsp` they are drawn by lot. If a network is missing, or was made for
another number of players, no game is played.

### Temperature Scheduling

Elo-adaptive temperature scheduling works seamlessly:

```python
config = SelfplayConfig(
    board_type="hex8",
    num_players=2,
    mixed_opponents=True,
    model_elo=1650.0,  # Enables Elo-adaptive budget and temperature
)
```

### Pipeline Automation

Mixed opponent selfplay emits `SELFPLAY_COMPLETE` events for pipeline automation:

```bash
python scripts/selfplay.py --board hex8 --num-players 2 \
  --mixed-opponents --emit-pipeline-events
```

This triggers automatic export → train → evaluate → promote workflow.

## Statistics and Monitoring

The runner tracks and reports opponent usage distribution:

```
INFO:app.training.mixed_opponent_selfplay:Opponent usage distribution:
INFO:app.training.mixed_opponent_selfplay:  random: 305/1000 (30.5%, target: 30.0%)
INFO:app.training.mixed_opponent_selfplay:  heuristic: 398/1000 (39.8%, target: 40.0%)
INFO:app.training.mixed_opponent_selfplay:  mcts: 297/1000 (29.7%, target: 30.0%)
```

Opponent metadata is stored in the game database for analysis:

```python
# Query games by opponent type
import sqlite3
conn = sqlite3.connect("data/games/hex8_2p_mixed.db")
cursor = conn.execute("""
    SELECT opponent_type, COUNT(*)
    FROM games
    WHERE opponent_type IS NOT NULL
    GROUP BY opponent_type
""")
for opponent_type, count in cursor:
    print(f"{opponent_type}: {count} games")
```

For older schemas without the dedicated columns, read from `metadata_json`
instead (JSON1 extension required).

## Performance Considerations

### Speed

The network player searches in every game, so no mix is faster than its search allows. Random and heuristic opponents add
almost no time; the searching opponents and the earlier networks do.

### Quality vs. Throughput

Adjust mix based on training phase:

**Bootstrap phase** (need lots of data fast):

```python
opponent_mix = {"random": 0.6, "heuristic": 0.3, "mcts": 0.1}
```

**Refinement phase** (need quality targets):

```python
opponent_mix = {"random": 0.1, "heuristic": 0.3, "mcts": 0.6}
```

**Balanced training**:

```python
opponent_mix = {"random": 0.3, "heuristic": 0.4, "mcts": 0.3}
```

## Best Practices

1. **Start with the default mix** of the board
2. **Use during mid-training** - After bootstrap, before fine-tuning
3. **Monitor distribution** - Check actual vs target opponent percentages
4. **Name earlier networks** - PFSP then chooses among them
5. **Track metadata** - Store opponent_type for downstream analysis

## Troubleshooting

### Import Error

```python
from app.training.mixed_opponent_selfplay import MixedOpponentSelfplayRunner
# ImportError: No module named 'app.training.mixed_opponent_selfplay'
```

**Solution**: Ensure `PYTHONPATH=.` when running from ai-service directory.

### Opponent Mix Doesn't Sum to 1.0

```
WARNING: Opponent mix probabilities sum to 0.8, not 1.0. Normalizing...
```

**Solution**: Mix is automatically normalized. To avoid warning, ensure probabilities sum to 1.0:

```python
opponent_mix = {"random": 0.3, "heuristic": 0.4, "mcts": 0.3}  # Sums to 1.0
```

### Actual Distribution Differs from Target

```
random: 350/1000 (35.0%, target: 30.0%)
```

**Solution**: This is expected variance. Over 1000+ games, distribution converges to target. Small deviations (<5%) are normal for sample size.

## Examples

### Example 1: Bootstrap Training with High Random Mix

```bash
# Fast data generation for initial training
python scripts/selfplay.py \
  --board hex8 --num-players 2 --num-games 10000 \
  --mixed-opponents --opponent-mix "random:0.7,heuristic:0.2,mcts:0.1"
```

### Example 2: Quality Training with High MCTS Mix

```bash
# High-quality games for model refinement
python scripts/selfplay.py \
  --board square19 --num-players 2 --num-games 1000 \
  --mixed-opponents --opponent-mix "random:0.1,heuristic:0.2,mcts:0.7"
```

### Example 3: Balanced Multi-Player Training

```python
from app.training.mixed_opponent_selfplay import MixedOpponentSelfplayRunner
from app.training.selfplay_config import SelfplayConfig

# 4-player with balanced mix
config = SelfplayConfig(
    board_type="square8",
    num_players=4,
    num_games=5000,
    mixed_opponents=True,
    record_db="data/games/square8_4p_mixed.db"
)

runner = MixedOpponentSelfplayRunner(config)
stats = runner.run()
```

## See Also

- `ai-service/app/training/selfplay_config.py` - Configuration options
- `ai-service/app/training/selfplay_runner.py` - Base runner class
- `CLAUDE.md` - General RingRift documentation
