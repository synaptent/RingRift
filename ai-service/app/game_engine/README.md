# Game Engine Module

Canonical Python game-engine package for RingRift replay and rules semantics.

## Overview

This package is the stable public import surface for the Python game engine mirror used by replay, parity, and canonical rules enforcement.

- `GameEngine` remains the supported import path: `from app.game_engine import GameEngine`
- `PhaseRequirement` and `PhaseRequirementType` live in `phase_requirements.py` and describe the bookkeeping moves hosts must emit
- Direct imports from `app._game_engine_legacy` are deprecated compatibility only

## Key Components

### GameEngine

```python
from app.game_engine import GameEngine
from app.models import GameStatus
from app.training.initial_state import create_initial_state

state = create_initial_state(num_players=2, rules="standard")

# Real moves of a player. Empty when the host has to record a no-action move.
moves = GameEngine.get_valid_moves(state, state.current_player)

# Apply a move, or the record that the phase requires
if moves:
    state = GameEngine.apply_move(state, moves[0])
else:
    requirement = GameEngine.get_phase_requirement(state, state.current_player)
    move = GameEngine.synthesize_bookkeeping_move(requirement, state)
    state = GameEngine.apply_move(state, move)

# The end of the game
finished = state.game_status == GameStatus.COMPLETED
winner = state.winner
```

All methods are static; there is no engine object to create.

### PhaseRequirement

```python
from app.game_engine import PhaseRequirement, PhaseRequirementType

# Describe the bookkeeping move a host must emit
req = PhaseRequirement(
    type=PhaseRequirementType.NO_TERRITORY_ACTION_REQUIRED,
    player=2,
    eligible_positions=[],
)
```

Hosts should treat `PhaseRequirement` as a structural signal. When the engine surfaces one of these requirements, the host is responsible for constructing the corresponding canonical move and applying it.

## Compatibility Notes

- Import `GameEngine` from `app.game_engine`, not `app._game_engine_legacy`
- Use `app.board_manager` only for lower-level board helpers; it is not the supported replacement public facade for the game engine package
- `PhaseRequirementType` is the canonical enum for no-action and forced-elimination bookkeeping requirements

## See Also

- `app.game_engine.phase_requirements` - canonical phase-requirement types
- `app.board_manager` - lower-level board helpers used by rules and diagnostics
- `src/shared/engine/` - TypeScript source of truth
