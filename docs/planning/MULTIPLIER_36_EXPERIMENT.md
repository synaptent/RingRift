# Experiment: points for rings × stacks, first to 36

**Status: experimental, off by default, not a RingRift rule.** The rules in `RULES_CANONICAL_SPEC.md`
are unchanged. Server games refuse the option; it exists for local play and for comparing scoring rules.

Turn it on for a two-player `square8` game with
`rulesOptions: { scoring: 'multiplier-36', ringsPerPlayer: 24, swapRuleEnabled: false }`.
The code is in `src/shared/engine/multiplierScoring.ts`.

## What changes

- Each player starts with 24 rings instead of 18.
- **Points for a turn = rings you eliminated during the turn × stacks you control when it ends.**
- 36 points win. The number of eliminated rings no longer wins by itself.
- Everything else stays: territory (33 spaces), last player standing, lines, claims, recovery.

## Details

| Question                              | Answer                                                                                                                   |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| When does the turn end?               | After movement, captures, lines, claims and the rings paid for them. Stacks are counted then, once.                      |
| Which rings count?                    | All rings credited to you in your turn, also those paid for lines and claims.                                            |
| Forced elimination                    | The rings count as eliminated, for 0 points.                                                                             |
| Recovery                              | Its payment counts like any other ring. It usually scores 0, because the player seldom controls a stack afterwards.      |
| No stack at the end                   | 0 points.                                                                                                                |
| Territory and points in the same turn | Territory comes first: it ends the game during the turn. The winner is the same player either way.                       |
| Last player standing                  | Checked at the start of the next turn, so after points.                                                                  |
| Stuck board                           | The usual tie-break: territory, then eliminated rings including rings in hand, markers, last actor. Points are not used. |
| Points and eliminated rings           | Kept apart. `players[].eliminatedRings` stays the true number of rings; points are in `turnPoints`.                      |

`scoreOfTurn(state)` gives the rings, stacks and points of the turn so far, for a preview.

## Checked against the test engine

1,219 finished computer games of the separate C++ test engine (20,180 turns) were replayed turn by turn:
same board, points, winner and way of ending. One difference is known and harmless: when territory wins,
the test engine counts the last turn's points before the ring payment for the claim and this engine after
it, so the final points shown can differ, never the winner.

The Python engine does not have this option.
