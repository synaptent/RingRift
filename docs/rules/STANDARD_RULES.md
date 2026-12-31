# The rules of a new game

**Decided by the project owner on 28 December 2026.** `RULES_CANONICAL_SPEC.md` has the rules themselves
(RR-CANON-R020, R063, R143, R170). This page says what a new game gets, what can be chosen, and what is still open.

- **Points** decide on every board: the rings you take out in a turn times the stacks you control when it ends.
- **A claim must leave you a stack**, on every board. The earlier claim rule is the option **"Sudden death"**.
- **The default games on the small boards** are for two players with ordinary edges: `square8` to 48 points and `hex8`
  to 60, both with 24 rings. The project owner confirmed them on 28 December 2026 after the last test games.
- **Three and four players**, since the decisions of 29 December 2026, have [a land target of their
  own](#three-and-four-players), and [a lost single ring](#a-lost-single-ring) is not a real move. On every board except `hexagonal`
  they also have [the claim rule](#three-and-four-players). Their points targets and the 18 rings on `hex8` go with these rules.
- **Two players** play as before, except on [joined sides](#joined-sides-to-51), where a stack may leave a ring behind and a
  lost single ring is not a real move. Elsewhere both are options in a local copy.
- **A tested option, for the practice board only:** [a 10x10 board](#a-tested-option-the-10x10-board).
- **"Classic"** is the whole set of earlier rules, with 18 rings on the small boards and without points.

| Board, players                      | Rings | Points that win | State                            |
| ----------------------------------- | ----: | --------------: | -------------------------------- |
| `square8`, 2                        |    24 |              48 | **default**, decided             |
| `square8`, 2, joined sides          |    24 |              51 | option, decided                  |
| `square8`, 2, joined sides, corners |    24 |              60 | option, target being tested      |
| `square8`, 3 / 4                    |    24 |         30 / 27 | decided                          |
| `square19`, 2                       |    72 |             120 | decided                          |
| `square19`, 3 / 4                   |    72 |       120 / 108 | decided                          |
| `hex8`, 2                           |    24 |              60 | **default**, decided             |
| `hex8`, 3 / 4                       |    18 |         36 / 36 | target provisional               |
| `hexagonal`, 2 / 3 / 4              |    96 | 336 / 240 / 168 | target provisional, being tested |

Provisional means that the target may still move after more test games.
[Below](#the-targets-in-test-games) is how test games end with these numbers. `src/shared/engine/standardRules.ts` is the source of the table.

## A game keeps its rules

A game stores its rules in `rulesOptions`. Without `scoring` it is a classic game, so every game, replay, fixture and
training record from before this change is read as before. Clients name a choice (`rulesChoice: { classic, claim }`) and
the server writes the options; single options from a client are refused.

| `rulesOptions`                   | Meaning                                                                                          | Without it                                      |
| -------------------------------- | ------------------------------------------------------------------------------------------------ | ----------------------------------------------- |
| `scoring: 'multiplier'`          | Points for rings × stacks win, not the number of eliminated rings                                | Eliminated rings win                            |
| `pointsTarget: 48`               | Points that win                                                                                  | 36                                              |
| `territoryClaim: 'keep-a-stack'` | A claim must leave you a stack after paying                                                      | One stack outside is enough                     |
| `ringsPerPlayer: 24`             | Rings at the start                                                                               | The classic number                              |
| `landTarget: 'alone'`            | [Land target](#three-and-four-players) for 3 and 4 players                                       | More land than all others together, too         |
| `claimStacks: 'one-player'`      | [Stricter claims](#three-and-four-players) for 3 and 4 players, not on `hexagonal`               | One player with rings must have no stack inside |
| `territoryRules: 'land-target'`  | Older name for the two options above together                                                    |                                                 |
| `realMoves: 'played'`            | [A lost single ring](#a-lost-single-ring) is no real move, and a round without one ends the game | Rounds count the moves you could make           |
| `boardEdges: 'joined'`           | Left joins right and top joins bottom                                                            | Edges end the board                             |
| `territoryJoins: 'corners'`      | With joined edges: territory also connects over corners                                          | Over the 4 sides only                           |
| `leaveRing: 'either'`            | [A stack may leave a ring](#an-option-leaving-a-ring-behind) instead of a marker                 | Every step leaves a marker                      |

## Where the rules work

| Part                                 | Standard, sudden death, classic | Joined edges |
| ------------------------------------ | ------------------------------- | ------------ |
| Practice board and shared engine     | yes                             | yes          |
| Online games, rematches, saved games | yes                             | no           |
| Text notation                        | yes                             | no           |
| Python rules and AI service          | yes, see the note               | no           |
| Self-play with mixed opponents       | yes, with `--rules`             | no           |
| Other self-play, published levels    | classic only                    | no           |
| Training of networks                 | classic only                    | no           |

The rules of three and four players work everywhere the standard rules do. The practice board of a local copy that is
started with `VITE_TRIAL_RULES=1` can also switch the claim rule on or off for three and four players, and offers
the rule for a lost single ring and the option to leave a ring to two. Online games refuse them.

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

### Why it is the standard on hex boards too

The first decision left hex boards with sudden death until more was known. Since then, on 28 December 2026:

- On `hex8` it fits as well on average (next section), and games of fewer than 15 turns fell from 60 to 11 of 1,200.
- On the large board with three and four players sudden death to 240 ended 87 and 96% of games by territory, after 9 and 5
  turns a player. Keeping a stack gives 27 and 22 turns, and the lead changes more often.
- Every board now has the same claim rule.

On joined sides to 36 the first player won 60 to 74% of games in several groups of strong computer players. In the
[later games to 40](#joined-sides-to-40) this did not show again.

## Points

**Points for a turn = rings you eliminated during the turn × stacks you control when it ends.**
Everything else stays: territory, last player standing, lines, recovery.

`square8` is won at 48, twice the 24 rings. With the limit on claims, five groups of computer players ended on average
45% of their games by territory, 41% by points and 14% otherwise at 48, and 33%, 59% and 8% at 42. The groups
differ more at 48. Deep games at 45 were the steadiest: 35% territory, 59% points and 6% otherwise, and nearly the same
for three different groups. 45 is the tested fallback.

| Question                              | Answer                                                                                                                           |
| ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| When does the turn end?               | After movement, captures, lines, claims and the rings paid for them. Stacks are counted then, once.                              |
| Which rings count?                    | All rings credited to you in your turn, also those paid for lines and claims.                                                    |
| Forced elimination                    | The rings count as eliminated, for 0 points.                                                                                     |
| Recovery                              | Its payment counts like any other ring. It usually scores 0, because the player seldom controls a stack afterwards.              |
| No stack at the end                   | 0 points.                                                                                                                        |
| Territory and points in the same turn | Territory comes first: it is checked after your last claim, before points are counted. The winner is the same player either way. |
| Last player standing                  | Checked at the start of the next turn, so after points.                                                                          |
| Stuck board                           | The usual tie-break: territory, then eliminated rings including rings in hand, markers, last actor. Points are not used.         |
| Points and eliminated rings           | Kept apart. `players[].eliminatedRings` stays the true number of rings; points are in `turnPoints`.                              |

`scoreOfTurn(state)` gives the rings, stacks and points of the turn so far, for a preview.

## The targets in test games

The aim is 30 to 60% of games ended by territory, 30 to 60% by points and at most 20% in other ways (fewer is better),
averaged over different kinds of computer player, because each kind plays differently. All games keep a stack. Shares are territory / points / other.
These are the targets for two players; those for [three and four](#three-and-four-players) are below:

| Board, players | Target | Endings      | Kinds of player       |
| -------------- | -----: | ------------ | --------------------- |
| `square8`, 2   |     48 | 48 / 36 / 16 | 5                     |
| `square19`, 2  |    120 | 54 / 46 / 0  | 4                     |
| `hex8`, 2      |     60 | 38 / 51 / 11 | 6; at 56: 30 / 64 / 7 |
| `hexagonal`, 2 |    336 | 31 / 63 / 6  | 4, 86 games           |

The two default games were counted again on 28 December 2026 from games in which the computer players chose every turn,
from an empty board. `hex8` to 60 stays within the aim when any one kind of player is left out. `square8` to 48 misses it
only without the learning bots, with 29% points. On joined edges the same count gave 48 / 33 / 20 at 36 with joined sides,
just within the aim, and 32 / 45 / 24 at 60 with corners, outside it. So the target with corners may still move.
Since then the rules for joined sides have changed, and they go to 51.

Single kinds of player can be far from the average. In particular, strong tree search ends more `hex8` games by territory, and learning bots end more by points.
With three or four players the seat after a much weaker player wins most games, at any target.

### Joined sides to 51

On 30 December 2026 the project owner decided that settings which test best, also with the learning bot, become the default.
On joined sides these are 24 rings, **51 points**, [leaving a ring behind](#an-option-leaving-a-ring-behind) at moves and jumps with
any number of rings a turn, and the rule for [a lost single ring](#a-lost-single-ring). Endings are territory / points / other in percent:

| Rules                                | Average over kinds of player | Learning bot             | Long games of strong players |
| ------------------------------------ | ---------------------------- | ------------------------ | ---------------------------- |
| **Leaving a ring, to 51 (new game)** | 37 / 51 / 13                 | 41 / 50 / 9, 35 / 60 / 5 | 32 / 61 / 8 (200 games)      |
| Leaving a ring, to 54                | 44 / 39 / 17                 | 51 / 33 / 16             | 45 / 44 / 11                 |
| Only markers, to 40 (before)         | 40 / 40 / 21                 | 47 / 34 / 19             |                              |

The aim is 30 to 60% by territory, 30 to 60% by points and few other endings. **51 is acceptable and provisional:** the long games end
1% too often by points. 54 is acceptable too, with more other endings on average. Players that only search end more games by points, 27 / 68 / 5.
A game started before keeps its rules and its target.

### Joined sides to 40, the rules before

The project owner chose 40 on 29 December 2026 for joined sides on which a stack always leaves a marker. Before that a new game went to 36.
Computer players played 1,272 games to each target, and AI language models 6. Endings are territory / points / other:

| Average of five groups of players | To 36        | To 40        | To 42        |
| --------------------------------- | ------------ | ------------ | ------------ |
| Each group counted once           | 28 / 58 / 14 | 35 / 49 / 17 | 33 / 45 / 22 |
| The two strong groups twice       | 29 / 59 / 12 | 35 / 50 / 15 | 35 / 46 / 20 |

- To 40 both averages are within the aim. To 36 too few games end by territory. To 42 other endings are at the limit or over it.
- **Casual styles** alone end about half of their games in other ways at any of these targets: 49, 54 and 56%. A target does not
  cure that.
- **The first player** wins 49 to 54% of the games to 40 in the four groups of computer players, and 51 to 53% of those to 36.

These games were played with the rule for [a lost single ring](#a-lost-single-ring). How games to 40 end without it was not
tested.

## The limit on claims

Without the limit you may claim a region when you control one stack outside it, and paying can remove that
stack. With `keep-a-stack` you need two stacks outside the region, so at least one is left after paying.
The check is made for each claim, so a turn with several claims stops when only one stack is left.
A claim in a recovery turn is not limited: it is paid with a buried ring, by a player who controls no stack.

## A lost single ring

The project owner decided this on 29 December 2026 (RR-CANON-R174), for every board. Every new game with three or four
players has it (`rulesOptions.realMoves: 'played'`), and since 30 December every new game on [joined sides](#joined-sides-to-51). It is
meant for all games of two players, but elsewhere it is still an option in a local copy. "Classic" keeps the earlier rules.

You may place one ring on an empty space and move it onto a marker. The ring is lost, and it still scores. **But that turn is not a real move**,
unless it also forms a line or claims a region.

- **The game ends after a full round in which nobody makes a real move.** The player with the most territory wins, then the
  usual tie-break. **A lost single ring counts toward this ending only if you had no real move.** If you had one, the count
  starts again. A forced elimination starts it again too.
- **Last player standing** counts the real moves that are played: you win at the start of your turn if you made a real move
  on each of your last three turns, nobody else has made one since the first of those three, and you can make another.

| Turn                                                           | Real move? | Counts toward ending the game? |
| -------------------------------------------------------------- | ---------- | ------------------------------ |
| Placing, moving or jumping                                     | yes        | no, the count starts again     |
| One ring placed and lost on a marker, and you had no real move | no         | **yes**                        |
| One ring placed and lost on a marker, and you had a real move  | no         | **no, the count starts again** |
| The same, but the turn forms a line or claims a region         | yes        | no, the count starts again     |
| Two or three rings placed, or a ring on a stack, onto a marker | yes        | no, the count starts again     |
| You could do nothing else, but claimed a region                | yes        | no, the count starts again     |
| Recovery, or nothing you can do                                | no         | yes                            |
| Forced elimination                                             | no         | no, the count starts again     |

Why: on a nearly full board players often only placed single rings and lost them, without changing anything. In test games
between computer players the rule made such endings rarer. Without "only if you had no real move", two players could end a
game early on an open board: one loses a ring, the other copies it, and the leader wins. In 290 test games on `hex8` to 60
between two players, 30% ended in other ways than territory or points without that condition, and 17% with it.

## Three and four players

The project owner decided on these two rules on 29 December 2026 (RR-CANON-R064 and R147). Each has its own option.

- **The land target**, `rulesOptions.landTarget: 'alone'`, is part of every new game with three or four players, together
  with the rule for a [lost single ring](#a-lost-single-ring).
- **The claim rule**, `rulesOptions.claimStacks: 'one-player'`, is part of new games with three or four players on
  **every board except `hexagonal`**. There it is still open and off by default.

"Classic" keeps the earlier rules. Games saved with the older `territoryRules: 'land-target'` keep both rules.

1. **Land target:** you win when you own **more than 2 / (players + 2) of the board**: 1/2 with two players, 2/5 with three,
   1/3 with four. You no longer need more than all others together.
2. **Claims:** a region can be claimed only if **at most one player has stacks in it**. Without it, it is enough that one
   player with rings on the board has none in it.

**With two players both change nothing.** In 264 pairs of computer games (`square8` to 48 and `hex8` to 60) every game
was the same with and without them.

These points targets go with the rules. No simple formula gives them, so each board has its own numbers:

| Board       |  Rings | Spaces, 2 / 3 / 4 players | Points, 3 / 4 players |
| ----------- | -----: | ------------------------- | --------------------- |
| `square8`   |     24 | 33 / 26 / 22              | 30 / 27               |
| `hex8`      | 18 (1) | 31 / 25 / 21              | 36 / 36               |
| `square19`  |     72 | 181 / 145 / 121           | 120 / 108             |
| `hexagonal` |     96 | 235 / 188 / 157           | 240 / 168 (2)         |

(1) With three and four players only. Two players keep 24 rings and 60 points. (2) The targets from before these rules,
until better ones are found.

How games end with these numbers, with and without the claim rule: territory / points / other in percent, from six kinds
of strong computer player, together with the land target and the rule for a lost single ring. All six come from one search
program, and none of them is a learning bot:

| Board, players | Points | With the claim rule | Without it   | Pairs of games |
| -------------- | -----: | ------------------- | ------------ | -------------- |
| `square8`, 3   |     30 | 43 / 44 / 14        | 55 / 34 / 11 | 468            |
| `square8`, 4   |     27 | 37 / 48 / 15        | 59 / 30 / 11 | 468            |
| `hex8`, 3      |     36 | 38 / 46 / 16        | 45 / 37 / 18 | 468            |
| `hex8`, 4      |     36 | 31 / 50 / 19        | 49 / 28 / 23 | 468            |
| `square10`, 3  |     48 | 45 / 39 / 16        | 59 / 28 / 13 | 294            |
| `square10`, 4  |     42 | 45 / 37 / 18        | 64 / 21 / 16 | 291            |
| `square19`, 3  |    120 | 46 / 51 / 3         | 77 / 19 / 4  | 63             |
| `square19`, 4  |    108 | 43 / 49 / 8         | 88 / 6 / 5   | 90             |

The claim rule moves endings from territory to points. It changes the other endings by a few percent at most, up or down.
Without it most games on `square19` end by territory.

On `square19` with four players and the claim rule, all games together gave 33 / 62 / 5 to 96 points (328 games) and
49 / 42 / 9 to 108 (264 games), strong players counted 1.5 times. The project owner chose 108. Those 264 games counted a
lost single ring slightly differently; the first 59 with the final wording gave 38 / 56 / 6. There are fewer pairs than on
the small boards. The six kinds played different numbers of games there, so the results are averaged by kind.

**Not settled:** whether `hexagonal` gets the claim rule, with which rings and points. On `hex8` no tested target with 24 rings fits three or four players, so they have 18 rings; other endings
then come close to the limit of 20%. The large hexagon has too few games. All these games come from one test program.

## A tested option: the 10x10 board

The project owner agreed on 29 December 2026 to offer it as an option, with these numbers. The practice board has it (`square10`), marked as still being tested. It is no default anywhere.

| Players | Rings | Spaces | Points | Endings      | State                                                                                                                    |
| ------- | ----: | -----: | -----: | ------------ | ------------------------------------------------------------------------------------------------------------------------ |
| 2       |    36 |     51 |     60 | 46 / 50 / 4  | 290 games, several kinds of player. To 72: 64 / 27 / 9, to 84: 60 / 12 / 28                                              |
| 3       |    36 |     41 |     48 | 44 / 40 / 16 | 468 games, the same six kinds of strong player. To 42: 38 / 57 / 5 in 264 games, several kinds of player, with 40 spaces |
| 4       |    36 |     34 |     42 | 47 / 38 / 15 | 468 games, the same six kinds of strong player. To 36: 39 / 56 / 5 in 264 games, several kinds of player                 |

100 spaces, moves in 8 directions, territory joined in 4. A line needs 4 markers with any number of players. A claim must
leave you a stack. The test games were played with both the land target and the claim rule [above](#three-and-four-players), and
with the rule for a [lost single ring](#a-lost-single-ring), and a new game with three or four players has all three.
[Above](#three-and-four-players) is how games end without the claim rule.

**What does not know this board:** online games, matchmaking and saved games (the database would need a new board type), the AI service
with its levels, every network (they need their own board encoding), the GPU engine and training. Each refuses it with a message. On the practice
board only the simple computer in the browser plays it, and games are not saved. Text notation works.

## An option: leaving a ring behind

`rulesOptions.leaveRing: 'either'`. New games on [joined sides](#joined-sides-to-51) have it, with **51 points** to win. For `square8`
with two players and normal edges it is not in the game yet and switched off, with **72 points** to win. Both have 24 rings each.
`rulesForNewGame` writes it for no other board.

When a stack of **two or more rings** moves or jumps, it leaves one of these on the space it goes from:

- its marker, as always,
- its **top ring**, or
- its **bottom ring**.

A ring that stays is a stack of one for the player of its colour. No marker is left then.

| Question                                   | Answer                                                                                                         |
| ------------------------------------------ | -------------------------------------------------------------------------------------------------------------- |
| How far does it go, and what may it jump?  | As the stack stood before the step, with all its rings and its whole cap                                       |
| All rings have one colour                  | Both ends are the same, so there is one choice, written `top`                                                  |
| Another player's ring is on top after that | The stack is theirs, and your jumps end                                                                        |
| It lands on a marker                       | The ring that is on top then is eliminated. It counts for the player who moved, also if it is another player's |
| A chain of jumps                           | Each jump chooses again and starts with a marker                                                               |
| A single ring                              | Always leaves a marker                                                                                         |
| With joined sides                          | A ring just left cannot be jumped again in the same turn, or a stack could go round for ever                   |
| With joined sides and corners              | Not offered there yet                                                                                          |

The choice is part of the move (`Move.leaves`, `'top'` or `'bottom'`). On the practice board, pressing the chosen stack goes
from marker to top ring to bottom ring and back. While a press still adds a ring, holding down on the stack does the
same. Holding Shift (top) or Option/Alt (bottom) while pressing the landing chooses for that step.

Limits: the computer opponent on the practice board is the simple one that runs on the device. It plays only legal moves
and sometimes leaves a ring on a move or a first jump, but it looks no further than one step and was not tuned for this
rule. The networks and the fast searches do not know the option.

**Not proven: that every game ends.** The proof in RR-CANON-R191 needs a marker from every step, and a step that leaves a ring
has none. A small search looked for positions that repeat within a chain of jumps, on boards from 4x4 to 8x8 with one stack
of up to 10, 7, 4 or 3 rings (4x4, 5x5, 7x7, 8x8) and in smaller cases with two and three stacks. It found none. That is
evidence, not a proof.

## Joined edges

| Question                          | Answer                                                                                                         |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| How far does a move or jump go?   | At most 7 squares in one direction. The eighth would be the start. A stack never passes itself.                |
| Two ways lead to the same square? | They are two moves. Each says its `direction`, and the practice board asks which one is meant.                 |
| Lines                             | They go over the edge.                                                                                         |
| Eight markers all the way around  | One line of 8 without ends. It has eight pieces of four in a row to choose from.                               |
| Territory                         | Regions and the markers around them go over the edge. No square is off the board, and no edge is a border.     |
| Leaving a ring                    | Joined sides only, and [a ring just left](#an-option-leaving-a-ring-behind) cannot be jumped in the same turn. |
| Rings, claims                     | Unchanged.                                                                                                     |

The property belongs to the board: `BoardState.edges` and `BoardState.territoryJoins`, set from the rules when
the game starts and absent on every other board. States and moves name only the squares 0 to 7. A move that
travels (`move_stack`, `overtaking_capture`, `continue_capture_segment`) also has `direction: { x, y }`, each -1, 0
or 1. It is part of the move's identity, and without it the move is invalid. A recovery slide goes one square, so
it needs none. Rays are followed on a flat plane around the moving stack, on which the board repeats itself.

`BoardState.leftRings` lists the spaces on which the stack of this turn has left a ring. It exists only while that stack may still
jump. A stack on one of them cannot be jumped, so each jump takes a ring from a stack that stood there before the turn, and a
chain ends.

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

On 30 December 2026 the rules for joined sides with leaving a ring were checked against the engine of the study that chose them. 87
random games, some to 51 points and some to 900 so that they end in other ways: 3,664 turns, with 40 endings
by points, 21 by territory or on a stuck board and 26 as last player. 8,359 lists of choices with 295,077 entries were compared too. Nothing differed. As a control, the engine without
the rule for a ring just left differed at once.
