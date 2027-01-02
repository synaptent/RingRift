# Computer opponents in games where stacks leave rings behind

> **Since 2 January 2027** new games on `square8` and `hex8` are [Simple, Skilled or Expert](../rules/STANDARD_RULES.md#the-three-rulesets). All three have a
> recovery rule, and two of them a claim rule, that the compiled search and the bot programs do not know yet. So **today every level answers with its own slower
> method in new games**, and the new ladder covers none of them. This page is about the games of 1 January 2027, which the fast parts still play. Before the
> three rulesets go live, the fast parts need the new rules and the levels have to be measured again.

State: 1 January 2027. For two players with the standard rules: `square8` to 72 points (rings stay at moves and jumps) and
`hex8` to 96 (jumps only). The rules are in [STANDARD_RULES.md](../rules/STANDARD_RULES.md#leaving-a-ring-behind).

## What knows the rule

| Part                                                      | Knows it | Used in standard games now                       |
| --------------------------------------------------------- | -------- | ------------------------------------------------ |
| Python and TypeScript rules engines                       | yes      | yes                                              |
| Compiled search: win and safety checks of levels 2 to 10  | yes      | yes                                              |
| Compiled search: the whole-turn players of the new ladder | yes      | no, the new ladder covers starter games only     |
| Bot programs of the new ladder (`native/bots`)            | yes      | no, same reason                                  |
| Networks                                                  | no       | no, levels 4 to 10 use minimax in points games   |
| Joined sides                                              | no       | The site lets only its simple opponent play them |

The tree program judges positions with weights fitted to starter games (the same file serves every target). They count
points and land as shares of the target, so they fit the new targets roughly, but nobody has tested them here.

**Rules come from the game, not from the board.** The points target, `leaveRing` and `leftRings` are read from `rulesOptions`, in any mix.
With an option or value they do not know (a land target, other claim rules, a later switch), the compiled search and the programs stand
back, and the level's own slower method answers. Both know only two players on `square8` and `hex8`; the programs also need 24 rings
each and the claim rule "keep a stack".

## Answer times

Measured 1 January 2027 on a busy MacBook with the service itself, each step asked separately. Seconds for one whole turn:
middle value, and the longest in brackets. 8 turns a cell from the middle and end of games; 3 to 6 for hex8 level 5 and for
levels 6 to 10. The turns differ between the two rule sets, so compare them only roughly.

**The ten usual levels (what the site uses).** They use the time they are given for each step, whatever the rules.

| Level | Time a step, square8 / hex8 | square8 standard | square8 starter | hex8 standard | hex8 starter |
| ----: | --------------------------: | ---------------: | --------------: | ------------: | -----------: |
|     1 |                        0.15 |        under 0.1 |             0.1 |     0.1 (0.2) |          0.1 |
|     2 |                         0.5 |        0.1 (0.2) |             0.1 |     0.1 (0.2) |          0.1 |
|     3 |                     3.5 / 1 |        1.8 (2.8) |       0.9 (1.4) |     0.2 (0.8) |    0.2 (0.5) |
|     4 |                     2.8 / 3 |         5.7 (11) |        5.7 (14) |        6 (21) |      12 (18) |
|     5 |                     5.5 / 5 |        7.2 (8.4) |       7.5 (8.1) |       12 (40) |      15 (30) |
|     6 |                     5.5 / 8 |          11 (11) |         11 (11) |       40 (64) |       8 (40) |
|     7 |                    9.6 / 10 |          12 (13) |         13 (13) |       50 (80) |      11 (50) |
|     8 |                   14.4 / 15 |          29 (29) |         29 (29) |      75 (120) |      16 (75) |
|     9 |                   19.2 / 20 |          39 (39) |         40 (58) |     100 (160) |     25 (100) |
|    10 |                   28.8 / 30 |          58 (58) |        58 (145) |     150 (240) |     36 (150) |

- No single step took longer than its level's time, apart from a fraction of a second. So **the rule doesn't make a step slower**.
- A turn has more steps when a stack jumps on, and every jump gets the full time again. Only levels 5 and 7 on `square8` have a limit
  for the whole turn (`turn_limit`). That is why a turn on `hex8` can take minutes at the top levels, with both rule sets.

**The new ladder (off; `RINGRIFT_NEW_LADDER=1`).** For this measurement only, a script made it play standard games too.

| square8 level  |  Standard |   Starter | hex8 level       |  Standard |   Starter |
| -------------- | --------: | --------: | ---------------- | --------: | --------: |
| 2 to 10        | 0.1 (0.3) | 0.1 (0.1) | 2 to 6           | 0.1 (0.4) | 0.1 (0.1) |
| 11 best reply  | 1.0 (1.0) | 0.9 (0.9) | 7 best reply     | 0.6 (1.2) | 0.5 (0.9) |
| 12 minimax     | 2.1 (5.1) | 2.0 (5.2) | 8 minimax, 0.3 s | 0.7 (1.9) | 0.7 (1.8) |
| 13 half styles | 6.4 (6.8) | 2.0 (3.7) | 9 minimax, 1 s   | 2.1 (5.1) | 3.1 (7.2) |
| 14 styles      | 6.6 (7.8) | 2.1 (3.9) | 10 styles        | 3.0 (7.1) | 3.7 (6.7) |
| 15 alpha-beta  | 2.7 (2.9) | 2.2 (2.5) | 11 alpha-beta    | 0.8 (0.8) | 0.8 (0.9) |
| 16 descent     | 0.9 (0.9) | 0.8 (0.8) | 12 descent       | 0.7 (1.2) | 0.6 (1.0) |
| 17 tree        | 6.1 (6.3) | 1.1 (1.4) | 13 gumbel        | 0.3 limit | 0.3 limit |

Every turn of the new ladder took under 8 seconds. On `square8` the styles are about three times slower than in starter games and the
tree six times, because there are more turns to look through. The styles then stop at their limit of 6 seconds of processor time.
Level 13 on `hex8` was not timed: its network file is not in the repository.

## The networks cannot tell which ring stays

Checked on 253 steps (163 on `square8`, 90 on `hex8`) that could leave a marker, the top ring or the bottom ring:

- **Move encoding:** both the convolutional networks (`encode_move_for_board`) and the NNUE policy (`policy_move_indices`) gave all
  three choices the same slot, in all 253 cases. They only encode from, to and distance. So a network can't prefer one of them.
- **Search:** the keys of the tree and of stored visit counts do separate the three, in all 253 cases. Training targets lose the
  difference only when they are turned into slots.
- **Position encoding:** the square, both hex and the NNUE inputs show the height of a stack and its top ring, but not who owns the
  bottom ring, nor which rings were just left and can't be jumped.

A network for these rules would need two more kinds of move, a plane for the bottom ring and one for the rings just left. That means
new training. Nothing was trained or changed here. The small turn networks of the new ladder judge whole positions, not steps, so
they are not hit by the first point. They were trained on starter games.

## Plan for measuring the strength

**None of this has started. The matches, the fit and any change of a level's player each need the project owner's own yes.**

Question: in which order, and how far apart, are the players under the new rules? Each player meets the one below it, in games with
both seats from the same new openings (2 to 6 random turns, no win at once for the player to move), through the service as on the
site. The same method ranked the new ladder in December.

- **A step is good** if the stronger player surely wins more than 60% (the lower end of the 95% range, counted by opening), and not
  more than about 75%. 400 games give a range of about ±5 points, 100 games about ±10.
- Also kept for each game: seconds a turn, how it ended, and whether the level's own player answered every step.
- These rules are fixed before the first game. A changed setting gets new openings.

Cost = games x turns in a game (25 on `square8`, 34 on `hex8`, the middle in the rule study) x processor seconds a turn. Turn times come
from few turns, so each number can be off by half.

| Part                                                                                | Games | Processor hours | With 20 free cores |
| ----------------------------------------------------------------------------------- | ----: | --------------: | -----------------: |
| **1. New ladder, first look:** 16 steps on square8, 12 on hex8, 100 games each      | 2,800 |        about 22 |           1 to 2 h |
| **2. New ladder, final:** the same steps up to 400 games each, where part 1 is fine | 8,400 |        about 65 |           3 to 4 h |
| **3. Link to the usual levels:** level 6 against the new ladder's best, 100 each    |   200 |        about 25 |           1 to 2 h |
| 4. Optional: the ten usual levels, each against the one below, 100 games each       | 1,800 |       about 410 |               21 h |
| 5. Optional, training: new weights for the tree program on square8                  | 4,400 |        about 15 |                1 h |

**Recommended: parts 1 to 3**, about 11,400 games and 110 processor hours, on the Mac Studio or the Linux computers, not on the
MacBook. Part 4 costs more than all others together and measures levels that are slow in any case. Part 5 is 4,000 games of the
program against itself at about 0.3 s a turn, then 400 games of new against old weights. If it is wanted it should come first, because
it changes the players that part 2 measures.

**After a good result**, still to build, with its own yes: the new ladder must accept standard games. `NEW_LADDERS` in
`ai-service/app/ai/points_judgement.py` holds one target a board, and the level list of the site (`offeredLevels` in
`src/client/utils/aiLevels.ts`) expects one rule set a board. Both need a second one. The new ladder itself must also be switched on.

**If nothing is measured first**, the site can still use the standard rules: the ten usual levels then play them with the same times
and the same win and safety checks as now, and their strength under these rules stays unknown.
