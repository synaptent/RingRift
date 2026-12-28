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
| `square8`, 3 / 4                    |    18 |         30 / 30 | keep a stack       | target provisional      |
| `square19`, 2 / 3 / 4               |    72 |   144 / 96 / 96 | keep a stack       | target provisional      |
| `hex8`, 2                           |    24 |              56 | last stack may pay | claim rule open         |
| `hex8`, 3 / 4                       |    18 |         30 / 30 | last stack may pay | claim rule, target open |
| `hexagonal`, 2 / 3 / 4              |    96 | 384 / 240 / 240 | last stack may pay | claim rule, target open |

Joined edges: the claim rule is decided, and the targets come from the study games of December 2026.
Provisional means: not tested enough on this board with this number of players. 96 and 240 for three and
four players on the large boards follow from the small ones by proportion and were not tested. 30 for three and four players on the small boards comes from a first test, see
[below](#three-and-four-players). `src/shared/engine/standardRules.ts` is the source of the table.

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

Computer players played the same openings with both claim rules (two players, 24 rings). Each cell is
sudden death → keep a stack.

**Strong players**: three strengths, each with a judgement tuned under one claim rule and one tuned under the other.
Every cell averages the six groups; 760 games a rule and column. The openings are the same on `hex8`; 9% of those on `square8`
and 28% on joined sides differ between the rules, because openings that lose at once were left out.

| Measure                                  | `square8` to 48 | Joined sides to 36 | `hex8` to 56 | `hex8` to 60 |
| ---------------------------------------- | --------------: | -----------------: | -----------: | -----------: |
| Turns that end without a stack           |        18 → 10% |           45 → 40% |     18 → 12% |     19 → 13% |
| The player with more stacks wins         |        47 → 61% |           59 → 72% |     53 → 63% |     51 → 62% |
| Games with 24 or more spaces in one turn |        49 → 23% |            38 → 9% |     21 → 10% |     27 → 11% |
| Endings by territory                     |        75 → 56% |           52 → 25% |     75 → 70% |     82 → 70% |
| Endings by points                        |        16 → 26% |           15 → 26% |     10 → 11% |       5 → 8% |
| Other endings                            |         9 → 18% |           33 → 50% |     15 → 19% |     13 → 22% |
| Games of more than 40 turns              |          7 → 8% |           43 → 47% |     48 → 46% |     44 → 51% |

**Medium players** alone show a stronger effect: on `hex8` turns that gain 24 or more spaces fell from
61 to 23% of games, the player with more stacks won 67 instead of 44%, and games of more than 40 turns rose from 17 to 31%.

**Language models** played the computer and gave marks from 1 to 5 for wanting to play again. On `square8` to 48 they gave 1.3
with sudden death (6 games, all lost to a claim, four of them within 7 turns) and 3.0 with keep a stack (17 games). On
`hex8` to 60 they gave 2.5 (4 games) and 3.7 (12 games). These are few games.

What this says:

- Keeping a stack halves the giant territory gains on every board, or better.
- It makes keeping stacks pay on every board: the player with more of them wins 10 to 14 points more often.
- On `square8` it also moves endings from territory to points.
- It has a price everywhere: more games end with the last player standing or a stuck board.
- On `hex8` strong players make fewer giant gains under either rule, and territory still ends most games.
- On joined sides the answer depends on the players. Those tuned with keep a stack ended 8% of games in other ways,
  those tuned with sudden death 91%, by running out of rings.

### What would decide it for hex boards

1. **A target that works for each rule.** At 56 and 60 territory ends 70 to 82% of games between these strong players, with
   either rule. Compare the rules at the target that suits each one, from 36 upwards, and not at one shared target.
2. **Whether people and language models enjoy it more**: games lost to one sudden claim against games that end
   because someone runs out of moves. Reports so far are too few to decide.
3. **Which style wins**: whether spending down to one stack still beats keeping several.
4. **The first player's share and the length of games** at those targets.
5. **The joined `hex8` board and the large `hexagonal` board on their own.** The joined one has no target yet that gives a
   fair mix, and the large one has not been studied.

Keep a stack should become the standard on a hex board if, at its best target, it reduces giant claims without pushing
other endings above 15%, and players prefer it. Otherwise sudden death stays.

One doubt remains on joined sides to 36: in several groups of strong computer players the first player wins 60 to 74% of
games.

## Points

**Points for a turn = rings you eliminated during the turn × stacks you control when it ends.**
Everything else stays: territory, last player standing, lines, recovery.

`square8` is won at 48, twice the 24 rings. With the limit on claims, five groups of computer players ended on average
45% of their games by territory, 41% by points and 14% otherwise at 48, and 33%, 59% and 8% at 42. The groups
differ more at 48. Deep games at 45 were the steadiest: 35% territory, 59% points and 6% otherwise, and nearly the same
for three different groups. 45 is the tested fallback.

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

## Three and four players

With more players everyone starts with fewer rings, and fewer spaces win by territory (22 of 64 with three players, 17 with
four). So the points target has to fall, not grow. A weak computer player that picks the best of 24 random turns, on the shared
rules, 28 December 2026 (endings by territory / points / other):

| Board, players | First proposal    | 30 points   |
| -------------- | ----------------- | ----------- |
| `square8`, 3   | to 48: 43 / 1 / 0 | 17 / 20 / 0 |
| `square8`, 4   | to 60: 40 / 1 / 0 | 17 / 15 / 0 |
| `hex8`, 3      | to 56: 7 / 3 / 0  | 8 / 8 / 0   |
| `hex8`, 4      | to 70: 11 / 1 / 0 | 6 / 5 / 1   |

About a third of the `square8` games used a version that values points three times as much as territory. Games still going when
a test's time ran out are not counted. This only shows that the first proposal made points meaningless. Strong players have
not been tested, and with two players they need higher targets than weak ones, so 30 may still have to change.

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
