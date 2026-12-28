# The rules of a new game

**Decided by the project owner on 28 December 2026.** `RULES_CANONICAL_SPEC.md` has the rules themselves
(RR-CANON-R020, R063, R143, R170). This page says what a new game gets, what can be chosen, and what is still open.

- **Points** decide on every board: the rings you take out in a turn times the stacks you control when it ends.
- On **square boards a claim must leave you a stack**. The earlier claim rule is the option **"Sudden death"**.
- On **hex boards** the earlier claim rule stays the standard until it has been studied more. "Keep a stack" is the option.
- **"Classic"** is the whole set of earlier rules, with 18 rings on the small boards and without points.

| Board, players                      | Rings | Points that win | Claims             | State                   |
| ----------------------------------- | ----: | --------------: | ------------------ | ----------------------- |
| `square8`, 2                        |    24 |              48 | keep a stack       | decided                 |
| `square8`, 2, joined sides          |    24 |              36 | keep a stack       | decided, see below      |
| `square8`, 2, joined sides, corners |    24 |              60 | keep a stack       | decided, see below      |
| `square8`, 3 / 4                    |    18 |         48 / 60 | keep a stack       | target provisional      |
| `square19`, 2 / 3 / 4               |    72 | 144 / 192 / 240 | keep a stack       | target provisional      |
| `hex8`, 2                           |    24 |              56 | last stack may pay | claim rule open         |
| `hex8`, 3 / 4                       |    18 |         56 / 70 | last stack may pay | claim rule, target open |
| `hexagonal`, 2 / 3 / 4              |    96 | 384 / 512 / 640 | last stack may pay | claim rule, target open |

Joined edges: the claim rule is decided, and the targets come from the study games of December 2026.
Provisional means: set by proportion from the boards that were studied, not tested on this board with this
number of players. `src/shared/engine/standardRules.ts` is the source of the table.

## A game keeps its rules

A game stores its rules in `rulesOptions`. Without `scoring` it is a classic game, so every game, replay, fixture and
training record from before this change is read as before. Clients name a choice (`rulesChoice: { classic, claim }`) and
the server writes the options; single options from a client are refused.

| `rulesOptions`                   | Meaning                                                           | Without it                  |
| -------------------------------- | ----------------------------------------------------------------- | --------------------------- |
| `scoring: 'multiplier'`          | Points for rings × stacks win, not the number of eliminated rings | Eliminated rings win        |
| `pointsTarget: 48`               | Points that win                                                   | 36                          |
| `territoryClaim: 'keep-a-stack'` | A claim must leave you a stack after paying                       | One stack outside is enough |
| `ringsPerPlayer: 24`             | Rings at the start                                                | The classic number          |
| `boardEdges: 'joined'`           | Left joins right and top joins bottom                             | Edges end the board         |
| `territoryJoins: 'corners'`      | With joined edges: territory also connects over corners           | Over the 4 sides only       |

## Where the rules work

| Part                                  | Standard, sudden death, classic | Joined edges |
| ------------------------------------- | ------------------------------- | ------------ |
| Practice board and shared engine      | yes                             | yes          |
| Online games, rematches, saved games  | yes                             | no           |
| Text notation                         | yes                             | no           |
| Python rules and AI service           | yes, see the note               | no           |
| Training, self-play, published levels | classic only                    | no           |

The strength levels of the computer opponents were measured with the classic rules, and their networks were trained on them.
With the standard rules they play legal moves, but their strength is not known.

## What is known about the claim rule

Computer players of several strengths played the same openings with both claim rules (two players, 24 rings).

| Measure                                   | `square8` to 48 | Joined sides to 36 | `hex8` to 56 and 60 |
| ----------------------------------------- | --------------: | -----------------: | ------------------: |
| Turns that end without a stack            |        52 → 34% |           75 → 25% |            46 → 40% |
| The player with more stacks wins          |        44 → 62% |           65 → 45% |            46 → 60% |
| Games with one claim of 24 or more spaces |        68 → 33% |           32 → 18% |            65 → 29% |
| Endings other than territory and points   |        14 → 12% |           68 → 12% |            10 → 16% |

Each cell is sudden death → keep a stack, from 360 games a rule on `square8` and joined sides, and 200 a rule and target
on `hex8`, where only medium players have been compared. On `hex8` games of more than 40 turns rose from 14 to 30%.

What would decide it for hex boards: strong players on `hex8` with both rules, a target for each rule at which both
territory and points win a fair share, the first player's share, the length of games, whether one style of play is still
too strong, opinions of people and language-model players, and the same on a larger hex board.

One doubt remains on joined sides to 36: the first player wins 63 to 74% of games between strong computer players.

## Points

**Points for a turn = rings you eliminated during the turn × stacks you control when it ends.**
Everything else stays: territory, last player standing, lines, recovery.

`square8` is won at 48, twice the 24 rings. With the limit on claims, five groups of computer players ended on average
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

Without the limit you may claim a region when you control one stack outside it, and paying can remove that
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

Limits: a game with joined edges is not written as text notation, not saved and not played online. `heuristicEvaluation.ts` and the diagnostic capture search of the practice board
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
