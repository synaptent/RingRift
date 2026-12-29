# Rules Engine (Python)

Python copy of the RingRift rules, for AI, replay, parity checks and training.

- The rules themselves: [`RULES_CANONICAL_SPEC.md`](../../../RULES_CANONICAL_SPEC.md). What a new game plays: [`STANDARD_RULES.md`](../../../docs/rules/STANDARD_RULES.md).
- The source of truth in code is the shared TypeScript engine in `src/shared/engine/`. Change TypeScript first, then Python, then run the parity checks below.

## How it fits together

`DefaultRulesEngine` ([`default_engine.py`](default_engine.py)) is the interface that AI code uses. The result of a move always comes from `GameEngine` ([`app/game_engine`](../game_engine/README.md)). Validators answer whether a move is legal. Mutators repeat a move in small steps and can be compared with `GameEngine` ("shadow contracts").

```python
from app.rules import get_rules_engine
from app.training.initial_state import create_initial_state

engine = get_rules_engine()
state = create_initial_state(num_players=2, rules="standard")  # "classic" is the default here

moves = engine.get_valid_moves(state, state.current_player)
engine.validate_move(state, moves[0])  # True or False
state = engine.apply_move(state, moves[0])
```

`apply_move` returns a new state and leaves the old one as it is. When a player has no move in a phase, the host records the matching `no_*_action`. See [`app/game_engine`](../game_engine/README.md).

## Phases

The phases of a turn, in order (RR-CANON-R070, `GamePhase` in [`app/models/core.py`](../models/core.py)):

| Phase                  | Actions                                                                                                     |
| ---------------------- | ----------------------------------------------------------------------------------------------------------- |
| `ring_placement`       | `place_ring`, `skip_placement`, `no_placement_action`, `swap_sides` (two players, only if enabled)          |
| `movement`             | `move_stack`, `overtaking_capture`, `recovery_slide`, `skip_recovery`, `no_movement_action`                 |
| `capture`              | `overtaking_capture`, `skip_capture`                                                                        |
| `chain_capture`        | `continue_capture_segment`                                                                                  |
| `line_processing`      | `process_line`, `choose_line_option`, `eliminate_rings_from_stack`, `no_line_action`                        |
| `territory_processing` | `choose_territory_option`, `eliminate_rings_from_stack`, `skip_territory_processing`, `no_territory_action` |
| `forced_elimination`   | `forced_elimination`                                                                                        |
| `game_over`            | none                                                                                                        |

Older recordings use other names. `legacy/` translates them.

## Modules

| Module                                                              | What it holds                                               |
| ------------------------------------------------------------------- | ----------------------------------------------------------- |
| `core.py`                                                           | Board settings, line lengths, victory thresholds            |
| `standard_rules.py`                                                 | Rings, points and claims of a new game                      |
| `multiplier_scoring.py`                                             | Points (RR-CANON-R063)                                      |
| `generators/`, `validators/`, `mutators/`                           | Listing, checking and applying moves, by kind of move       |
| `placement.py`, `capture_chain.py`, `recovery.py`, `elimination.py` | Placement, chain captures, recovery and elimination         |
| `global_actions.py`, `lps_counts.py`                                | Whether a player can act at all, last player standing       |
| `final_ranking.py`                                                  | Places at the end of a game                                 |
| `phase_machine.py`, `fsm.py`                                        | Which phase comes next, and whether a move fits the phase   |
| `mutable_state.py`, `exact_mutable_state.py`                        | States that can be changed and restored quickly, for search |
| `serialization.py`                                                  | States and moves as JSON, contract vectors                  |
| `history_contract.py`, `history_validation.py`                      | Which records a history must contain                        |
| `geometry.py`                                                       | Board geometry                                              |
| `factory.py`, `interfaces.py`                                       | `get_rules_engine()` and the interfaces                     |

## Settings

| Variable                               | Meaning                                                          | Default  |
| -------------------------------------- | ---------------------------------------------------------------- | -------- |
| `RINGRIFT_SKIP_SHADOW_CONTRACTS`       | Do not compare mutators with `GameEngine`                        | `true`   |
| `RINGRIFT_RULES_MUTATOR_FIRST`         | Also run the full mutator path; needs the next setting           | off      |
| `RINGRIFT_SERVER_ENABLE_MUTATOR_FIRST` | Allows the mutator path in this environment                      | off      |
| `RINGRIFT_FORCE_BOOKKEEPING_MOVES`     | Check phase requirements even when other moves exist             | off      |
| `RINGRIFT_RECOVERY_STACK_STRIKE_V1`    | Recovery may slide onto an adjacent stack (RR-CANON-R112)        | on       |
| `RINGRIFT_FSM_VALIDATION_MODE`         | Whether a move that does not fit the phase is refused (`fsm.py`) | `active` |

## Checking against TypeScript

```bash
# Replay recorded games in both engines
python scripts/check_ts_python_replay_parity.py --db data/games/my_games.db

# Tests
pytest tests/contracts tests/parity
```
