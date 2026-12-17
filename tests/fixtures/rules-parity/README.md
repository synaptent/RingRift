# Two TypeScript replay paths

The v1 and v2 inputs and their original results describe the historical shared
action adapter. Its validator accepted some records that the live turn
orchestrator rejects. It could also rotate to a new player before recording
the remaining phases. Keep those historical inputs unchanged.

## Checking current play

From the repository root run
`node --import tsx tests/scripts/generate_current_turn_reference.ts --check`.
Omitting `--check` regenerates `turn-orchestrator.json`. Review any change
to accepted moves, hashes, phase, player, pending payment, movement origin,
capture position or winner. Jest recomputes the reference from the historical
inputs and the active single-action v2 contract vectors. The Python suite
checks source SHA-256 values before comparing the rules interface and HTTP
endpoint with that reference. No phase prefix or territory case is excluded
from the full state hash comparison for accepted moves.

Use `tests/unit/TraceFixtures.sharedEngineParity.test.ts` and
`ai-service/tests/parity/test_rules_parity_fixtures.py` together after an edit.
The contract suite separately drives complete chains and checks intermediate
states. The reference is a regression test and does not qualify archives
or authorize training.
