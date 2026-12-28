# Optional Square8 modes

**Status: optional, off by default, not RingRift's rules.** `RULES_CANONICAL_SPEC.md` is unchanged.
The modes are for two players on `square8`, in local games (the practice board, under "More options"). Server games refuse
them, games played with them are not saved, and the Python engine does not have them.

| `rulesOptions`                   | Meaning                                                           | Without it                  |
| -------------------------------- | ----------------------------------------------------------------- | --------------------------- |
| `scoring: 'multiplier'`          | Points for rings × stacks win, not the number of eliminated rings | Eliminated rings win        |
| `pointsTarget: 48`               | Points that win                                                   | 36                          |
| `territoryClaim: 'keep-a-stack'` | A claim must leave you a stack after paying                       | One stack outside is enough |
| `ringsPerPlayer: 24`             | Rings at the start                                                | 18                          |
| `boardEdges: 'joined'`           | Left joins right and top joins bottom                             | Edges end the board         |
| `territoryJoins: 'corners'`      | With joined edges: territory also connects over corners           | Over the 4 sides only       |

`src/shared/engine/square8Modes.ts` names the combinations that the practice board offers. The scoring is
in `multiplierScoring.ts`, the limit on claims in `claimLimits.ts`, the geometry of joined edges in `joinedEdges.ts`.

## Points

**Points for a turn = rings you eliminated during the turn × stacks you control when it ends.**
Everything else stays: territory (33 spaces), last player standing, lines, recovery.

The mode wins at 48, twice the 24 rings. With the limit on claims, five groups of computer players ended on average
45% of their games by territory, 41% by points and 14% otherwise at 48, and 33%, 59% and 8% at 42. The groups
differ more at 48; 42 is the tested fallback.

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

## The limit on claims

The normal rules let you claim a region when you control one stack outside it, and paying can remove that
stack. With `keep-a-stack` you need two stacks outside the region, so at least one is left after paying.
The check is made for each claim, so a turn with several claims stops when only one stack is left.
A claim in a recovery turn is not limited: it is paid with a buried ring, by a player who controls no stack.

## Joined edges

| Question                           | Answer                                                                                                     |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| How far does a move or jump go?    | At most 7 squares in one direction. The eighth would be the start. A stack never passes itself.            |
| Two ways lead to the same square?  | They are two moves. Each says its `direction`, and the practice board asks which one is meant.             |
| Lines                              | They go over the edge.                                                                                     |
| Eight markers all the way around   | One line of 8 without ends. It has eight pieces of four in a row to choose from.                           |
| Territory                          | Regions and the markers around them go over the edge. No square is off the board, and no edge is a border. |
| Rings, points, claims, last player | Unchanged.                                                                                                 |

The property belongs to the board: `BoardState.edges` and `BoardState.territoryJoins`, set from the rules when
the game starts and absent on every other board. States and moves name only the squares 0 to 7. A move that
travels (`move_stack`, `overtaking_capture`, `continue_capture_segment`) also has `direction: { x, y }`, each -1, 0
or 1. It is part of the move's identity, and without it the move is invalid. A recovery slide goes one square, so
it needs none. Rays are followed on a flat plane around the moving stack, on which the board repeats itself.

Limits: a game with any of these rules is not written as text notation (`gameNotation.ts` has no words for
them) and not offered for replay review. `heuristicEvaluation.ts` and the diagnostic capture search of the practice board
(`sandboxCaptureSearch.ts`) do not know joined edges. The arrow keys stop at the edge of the board.

## Checked against the test engine

The separate C++ test engine has the same options. `ringrift-watch-36/check/modes/both.ts` (not in this
repository) plays random turns with these rules and looks each one up in the engine's list of turns, and
replays random turns of the engine with these rules, comparing board, points and winner.

For joined edges `joined.ts` in the same folder does this on 27 December 2026 with 24 rings and 36 points. Most
positions are set up so that laps and regions over an edge are frequent; the others come from random games.
From each position 12 random turns went each way.

| Rules                    | Positions | Turns each way | Different | Laps of eight | Claims over an edge |
| ------------------------ | --------: | -------------: | --------: | ------------: | ------------------: |
| Sides                    |       416 |          4,992 |         0 |            29 |                 197 |
| Corners                  |       351 |          4,212 |         0 |            22 |                  72 |
| Sides, limit on claims   |       378 |          4,536 |         0 |            21 |                 118 |
| Corners, limit on claims |       349 |          4,188 |         0 |            15 |                  11 |
| Regular board            |       200 |          2,400 |         0 |             - |                   - |

A second run with new seeds after the last changes: 152 positions, five rule sets, 0 different (control 21).

Positions with more turns than the engine lists (150,000 search steps) were left out: 218 to 327 per row of joined
edges. As a control, corners against an engine with sides gave 199 differences in 76 positions, and joined edges
against an engine with the regular board 1,827 in 120. The turns of these rules include some that
ended the game by territory or as last player standing; those were played but not looked up.
