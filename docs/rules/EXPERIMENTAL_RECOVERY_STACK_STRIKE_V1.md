# Recovery Stack‑Strike v1

Status: **canonical** (RR‑CANON‑R112(b2)). This rule is now part of the
canonical recovery fallback semantics in `RULES_CANONICAL_SPEC.md`.

The environment flag `RINGRIFT_RECOVERY_STACK_STRIKE_V1=0` may still be used as
a **non‑canonical debug/ablation mode** for legacy comparisons, but disabling it
produces non‑canonical trajectories and must not be used for canonical replay
DB generation or training data.

## Rule Summary

When a player is eligible for recovery in the movement phase (RR‑CANON‑R110),
and **no line‑forming recovery slide exists** for them anywhere on the board
(RR‑CANON‑R112(a) is impossible), they may choose a fallback slide to an
empty space or a **stack‑strike** recovery slide:

- Slide a marker onto an **adjacent stack**.
- The sliding marker is **removed from play** (not placed at destination).
- The **top ring of the attacked stack** is eliminated and **credited to the
  recovering player**.
- The move still pays the normal recovery fallback cost:
  **one buried‑ring extraction** (RR‑CANON‑R113).

On the wire this is a normal `recovery_slide` move with
`recoveryMode: "stack_strike"`.

## Rationale

Historical (pre‑fix) large‑board self‑play showed extreme stalemate rates:

- `square19` 2P stalemate rate ≈ 97%.
- `hexagonal` 3P stalemate rate ≈ 86%.
- Recovery eligibility is common on large boards, but line‑forming recovery
  opportunities are comparatively scarce.

As of the current canonical recovery rules + turn-rotation fixes, recent
distributed selfplay shows stalemate rates are **materially lower** than the
historical baseline, but large‑board **2‑player** stalemates remain common and
are still a high‑leverage target; see `ai-service/docs/SELFPLAY_ANALYSIS_REPORT_2025_12_13.md`.

Allowing a low‑power stack strike aims to:

1. Convert otherwise “dead” recovery turns into measurable progress.
2. Reduce structural stalemates without making recovery a dominant win path.
3. Preserve LPS as a meaningful endgame option (recovery remains excluded from
   LPS “real action” detection in canonical rules).

## Implementation Notes

- **TS SSoT**: `src/shared/engine/aggregates/RecoveryAggregate.ts` adds
  `RecoveryMode = "stack_strike"` and enumerates/apply/validate (canonical).
- **Python mirror**: `ai-service/app/rules/recovery.py` matches TS semantics and
  emits `recoveryMode="stack_strike"` moves (canonical).
- **Debug/ablation flag (non-canonical)**:
  - TS reads via `isRecoveryStackStrikeV1Enabled()` in `src/shared/utils/envFlags.ts`.
  - Python reads via `os.getenv("RINGRIFT_RECOVERY_STACK_STRIKE_V1")`.

## Evaluation Plan

Run fresh distributed canonical self‑play + TS↔Python parity gates with the
canonical rules, then compare to baseline variants if needed:

- `square19` 2P
- `hexagonal` 3P

Primary metrics:

- Stalemate rate (goal: materially lower than baseline).
- LPS win rate (goal: does not collapse into trivial dominance).
- Territory vs elimination victory mix.
- Recovery usage frequency and per‑move net progress.

Driver (local):

`cd ai-service && PYTHONPATH=. RINGRIFT_RECOVERY_STACK_STRIKE_V1=1 python scripts/generate_canonical_selfplay.py ...`

Use the distributed host config and orchestration described in
`ai-service/docs/AI_TRAINING_PIPELINE_PLAN.md`. Store parity‑gate summaries
alongside generated DBs and only promote to canonical data if all gates pass.
