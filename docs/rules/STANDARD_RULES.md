# The rules of a new game

`RULES_CANONICAL_SPEC.md` has the rules themselves (RR-CANON-R020, R063, R143, R170). This page says what a new game
gets, what can be chosen, and how test games end. [RULE_VARIANTS.md](RULE_VARIANTS.md) lists every variant that was
considered, which of them fit together, and which combinations were tested.

**Decided by the project owner.** The scoring is from 28 December 2026, the rules for three and four players from 29 December,
the numbers of the large boards from 1 January 2027, and [the three rulesets](#the-three-rulesets) of the small boards from 2 January 2027.

- **Points** decide on every board: the rings you take out in a turn times the stacks you control when it ends.
- **`square8` and `hex8`** have three rulesets: **Simple**, **Skilled** and **Expert**. Each is the same on both boards and for
  two, three and four players; only the numbers differ.
- **The other boards** have one set of rules, called standard here, until the three rulesets are measured there.
- **[A lost single ring](#a-lost-single-ring)** is not a real move.
- **Three and four players** have [a land target of their own](#three-and-four-players), and on every board except
  `hexagonal` [the claim rule](#three-and-four-players).

## The three rulesets

| On `square8` and `hex8`        | Simple                                            | Skilled                                                                                        | Expert                                                                                                 |
| ------------------------------ | ------------------------------------------------- | ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| What a step leaves behind      | A marker                                          | A marker. A stack that **jumps** may [leave a ring](#leaving-a-ring-behind) instead            | A marker. A stack that **moves or jumps** may [leave a ring](#leaving-a-ring-behind) instead           |
| [Claims](#the-limit-on-claims) | You must still control a stack after paying       | Your last stack may pay, but you may claim only if you controlled a stack when your turn began | As Skilled. While one player is **far ahead**, everybody may claim, also without a stack at the start  |
| [Recovery](#recovery)          | When you control no stack and cannot place a ring | The same, and also with stacks once you have no rings left to place                            | When you control no stack, also instead of placing a ring, and with stacks once you have no rings left |
| A ring just left               |                                                   | Cannot be jumped again in the same turn                                                        | Cannot be jumped again in the same turn                                                                |

**Far ahead** means more than half of the points that win and more than twice the points of every other player, when the turn begins.

| Points that win, with 2 / 3 / 4 players | Simple       | Skilled      | Expert        | Rings        | Spaces that win |
| --------------------------------------- | ------------ | ------------ | ------------- | ------------ | --------------- |
| `square8`                               | 36 / 30 / 24 | 60 / 42 / 36 | 72 / 54 / 48  | 24 / 24 / 24 | 32 / 24 / 20    |
| `hex8`                                  | 60 / 27 / 30 | 96 / 48 / 48 | 120 / 60 / 60 | 24 / 15 / 15 | 31 / 23 / 19    |

The points may still go up if more test games ask for it; the rules stay. Rings you pay for a claim count as points.
A new game is **Skilled** unless the players choose, and the guided first game is **Simple**.

`src/shared/engine/standardRules.ts` is the only place for these numbers in TypeScript (`LEVEL_POINTS`), and
`ai-service/app/rules/standard_rules.py` mirrors it for Python. A test compares every new game of the two.

## What can be chosen

| Choice                        | What it is                                                                           | Where                               |
| ----------------------------- | ------------------------------------------------------------------------------------ | ----------------------------------- |
| **Simple, Skilled, Expert**   | [The three rulesets](#the-three-rulesets)                                            | `square8` and `hex8`                |
| **Standard**                  | Points, and a claim must leave you a stack                                           | The other boards, and joined edges  |
| **Sudden death**              | As standard, but your last stack may pay for a claim. Every step leaves a marker     | The other boards, and joined edges  |
| **Starter**                   | Every step leaves a marker, to 40 points                                             | Joined sides                        |
| **Classic**                   | The whole set of earlier rules, with 18 rings on the small boards and without points | Every board                         |
| **Joined sides, and corners** | Left joins right and top joins bottom                                                | `square8`, two, practice board only |

| Board, players                      | Rings | Spaces that win | Points that win | Leaving a ring  | How sure                                  |
| ----------------------------------- | ----: | --------------: | --------------: | --------------- | ----------------------------------------- |
| `square8`, 2, joined sides          |    24 |              32 |              54 | moves and jumps | acceptable, just short of optimal         |
| `square8`, 2, joined sides, corners |    24 |              32 |              60 | no              | no ring target passed                     |
| `square19`, 2                       |    72 |             181 |             192 | no              | optimal                                   |
| `square19`, 3 / 4                   |    72 |       136 / 109 |       144 / 108 | no              | optimal or acceptable                     |
| `hexagonal`, 2                      |   120 |             235 |             720 | no              | optimal                                   |
| `hexagonal`, 3 / 4                  |    96 |       149 / 141 |       360 / 240 | no              | optimal or acceptable, still being tested |

**Optimal** means that strong players end 30 to 60% of games by territory, 30 to 60% by points and fewer than 15% otherwise, and
that the average over all kinds of player does the same. **Acceptable** means more than 2/7 by territory, more than 2/7 by points
and fewer than 2/7 otherwise. Casual players may have more other endings. Learning bots that lean to points and bots that
only want territory count equally.

"No" under leaving a ring means not tested well enough there, not that it is known to fail. Only joined sides and corners were
tested and failed.

## A game keeps its rules

A game stores its rules in `rulesOptions`. Without `scoring` it is a classic game, so every game, replay, fixture and
training record from before this change is read as before. Clients name a choice (`rulesChoice: { level, classic, claim }`) and
the server writes the options; single options from a client are refused.

| `rulesOptions`                       | Meaning                                                                                                                      | Without it                                      |
| ------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| `scoring: 'multiplier'`              | Points for rings × stacks win, not the number of eliminated rings                                                            | Eliminated rings win                            |
| `pointsTarget: 72`                   | Points that win                                                                                                              | 36                                              |
| `territoryClaim: 'keep-a-stack'`     | A claim must leave you a stack after paying                                                                                  | One stack outside is enough                     |
| `territoryClaim: 'stack-at-start'`   | Your last stack may pay, but you may claim only if you controlled a stack when your turn began                               | One stack outside is enough                     |
| `territoryClaim: 'any-when-ahead'`   | The same, but while one player is far ahead on points everybody may claim                                                    | One stack outside is enough                     |
| `recovery: 'no-placement'`           | You may slide a marker when you control no stack and cannot place a ring                                                     | Whenever you control no stack                   |
| `recovery: 'empty-hand'`             | The same, and also with stacks once you have no rings left to place                                                          | Whenever you control no stack                   |
| `recovery: 'empty-hand-or-no-stack'` | With stacks once you have no rings left to place, and without a stack always                                                 | Whenever you control no stack                   |
| `ringsPerPlayer: 24`                 | Rings at the start                                                                                                           | The classic number                              |
| `landTarget: 'alone'`                | [Land target](#three-and-four-players) for 3 and 4 players                                                                   | More land than all others together, too         |
| `landSpaces: 23`                     | The spaces that win, where the board has its own number                                                                      | The formula of the land target                  |
| `claimStacks: 'one-player'`          | [Stricter claims](#three-and-four-players) for 3 and 4 players, not on `hexagonal`                                           | One player with rings must have no stack inside |
| `territoryRules: 'land-target'`      | Older name for the two options above together                                                                                |                                                 |
| `realMoves: 'played'`                | [A lost single ring](#a-lost-single-ring) is no real move, and a round without one ends the game                             | Rounds count the moves you could make           |
| `boardEdges: 'joined'`               | Left joins right and top joins bottom                                                                                        | Edges end the board                             |
| `territoryJoins: 'corners'`          | With joined edges: territory also connects over corners                                                                      | Over the 4 sides only                           |
| `leaveRing: 'either'`                | [A stack may leave a ring](#leaving-a-ring-behind) instead of a marker when it moves or jumps; `'jumps'`: only when it jumps | Every step leaves a marker                      |
| `leftRings: 'safe'`                  | A ring just left cannot be jumped again in the same turn. Joined edges always have this                                      | It can                                          |

[Far ahead](#the-three-rulesets) is explained above.
With any `recovery` option nobody may pass while they can place or move. Games of the three rulesets have these options.

## Where the rules work

| Part                                 | The three rulesets        | Standard, sudden death | Classic | Joined edges |
| ------------------------------------ | ------------------------- | ---------------------- | ------- | ------------ |
| Practice board and shared engine     | yes                       | yes                    | yes     | yes          |
| Online games, rematches, saved games | yes                       | yes                    | yes     | no           |
| Text notation                        | yes                       | yes                    | yes     | no           |
| Python rules and AI service          | yes, slower levels (note) | yes                    | yes     | no           |
| Self-play with mixed opponents       | yes, with `--rules`       | yes, with `--rules`    | yes     | no           |
| Other self-play, published levels    | no                        | no                     | yes     | no           |
| Training of networks                 | no                        | no                     | yes     | no           |

**Note on the computer opponents:** the ten usual levels play the three rulesets, but without their fast parts. The compiled search, the
bot programs and the GPU engine do not know `recovery`, `landSpaces` and the newer claim rules, so they stand back and the
level's own slower search answers. How strong the levels are with these rules was not measured. The optional new ladder (`RINGRIFT_NEW_LADDER`) covers
only the two-player games it was measured with (48 points on `square8`), so none of the three rulesets.
[RING_RULE_LEVELS.md](../ai/RING_RULE_LEVELS.md) has the answer times with the rules of 1 January 2027.

The practice board of a local copy that is started with `VITE_TRIAL_RULES=1` can also switch the claim rule for three and four
players. Online games refuse other mixes of these options.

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

**How 48 points worked** on `square8`, in games in which every step leaves a marker and claims are limited: five groups of computer players ended on average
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

## Recovery

With a marker on the board and a ring buried below the top of a stack you may slide a marker to come back (RR-CANON-R110 to R115). The three
rulesets differ in [when you may](#the-three-rulesets), and in all three nobody may pass while they can place or move: if you
skip placing in an Expert game to recover, you must slide.

- The slide costs one of your buried rings, as always, and is never a real move. If you had a real move, the count of rounds
  without one starts again.
- If you controlled a stack when your turn began, a claim after the slide has the usual rule and price. Otherwise it costs a
  buried ring and has no limit.

On the other boards, on joined edges and in classic games you may recover whenever you control no stack, and you may also pass.

## The targets in test games

These games are from before the three rulesets. The **standard** and **starter** rules of the small boards in this section were the rules of
new games until 2 January 2027. Games that were started with them keep them.

Shares are territory / points / other in percent. All games keep a stack and count [a lost single ring](#a-lost-single-ring) as no
real move. The targets for [three and four players](#three-and-four-players) are below.

| Two players                 | Rings | Points | Stacks may leave a ring | All kinds of player | Strong players | Grade                             |
| --------------------------- | ----: | -----: | ----------------------- | ------------------- | -------------- | --------------------------------- |
| `square8`, **standard**     |    24 |     72 | moves and jumps         | 44 / 42 / 14        | 40 / 48 / 13   | optimal                           |
| `square8`, starter          |    24 |     48 | no                      | 47 / 37 / 15        | 45 / 42 / 13   | optimal                           |
| Joined sides, **standard**  |    24 |     54 | moves and jumps         | 43 / 40 / 17        | 40 / 48 / 12   | acceptable, just short of optimal |
| `hex8`, **standard**        |    24 |     96 | jumps only              | 45 / 40 / 15        | 43 / 44 / 13   | acceptable                        |
| `hex8`, not chosen          |    24 |    108 | moves and jumps         |                     | 12 / 82 / 6    | fails                             |
| `hex8`, starter             |    24 |     60 | no                      |                     |                | acceptable, see below             |
| `square19`, **standard**    |    72 |    192 | no                      |                     |                | optimal; 120 was acceptable       |
| `hexagonal`, **standard**   |   120 |    720 | no                      | 52 / 37 / 11        | 45 / 45 / 10   | optimal; 96 rings and 336 failed  |
| `square10`, a tested option |    36 |     66 | no                      |                     |                | optimal                           |

- **`square8`:** to 72 a player who only wants territory has a hard time: 4 wins of 80 against the bot that leans to points, and 18 of
  80 with the starter rules.
- **`hex8`:** the starter rules pass only when both groups of bots are counted together. Each group alone fails. That is
  why the standard there is a jump that may leave a ring.
- **Every number here was found with the standard claim rule**, and with the rings you pay for a claim scoring points.
- Single kinds of player can be far from the average. With three or four players the seat after a much weaker player wins
  most games, at any target.

### Joined sides to 54

The project owner chose 54 points on 31 December 2026, for the more even mix of endings and because they like the number.
On joined sides a new game has 24 rings, **54 points**, [leaving a ring behind](#leaving-a-ring-behind) at moves and jumps with
any number of rings a turn, and the rule for [a lost single ring](#a-lost-single-ring). Endings are territory / points / other in percent:

| Rules                                | Average over kinds of player | Strong players |
| ------------------------------------ | ---------------------------- | -------------- |
| **Leaving a ring, to 54 (new game)** | 43 / 40 / 17                 | 40 / 48 / 12   |
| Leaving a ring, to 51                | 38 / 49 / 14                 | 34 / 59 / 7    |
| Only markers, to 40 (before)         | 40 / 40 / 21                 |                |

The aim is 30 to 60% by territory, 30 to 60% by points and few other endings. Both targets meet it. 51 has fewer other endings, and 54 is
more even between territory and points. The games to 40 are from an earlier study with another mix of players.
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
stack. With `keep-a-stack` (Simple, and the standard of the other boards) you need two stacks outside the region, so at least one is left after paying.
With `stack-at-start` (Skilled) your last stack may pay, but a player who began the turn without a stack cannot place a ring and give it up at once.
With `any-when-ahead` (Expert) even that is allowed while somebody is far ahead.
The check is made for each claim, so a turn with several claims stops when only one stack is left.
A claim in a recovery turn is not limited if you controlled no stack when it began: it is paid with a buried ring.

## A lost single ring

The project owner decided this on 29 December 2026 (RR-CANON-R174), for every board. Every new game has it
(`rulesOptions.realMoves: 'played'`) except joined sides with corners and "Classic", which keep the earlier rules.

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

1. **Land target:** on the small boards you win when you own **3/8 of the board with three players or 3/10 with four**, rounded up. You no
   longer need more than all others together. The other boards keep the numbers of their test games. The game stores its number in
   `rulesOptions.landSpaces` where it differs from the older formula, more than 2 / (players + 2) of the board.
   **Two players** need at least half of the board and more than the other player.
2. **Claims:** a region can be claimed only if **at most one player has stacks in it**. Without it, it is enough that one
   player with rings on the board has none in it.

**With two players the claim rule changes nothing.** In 264 pairs of computer games (`square8` to 48 and `hex8` to 60) every game
was the same with and without both rules.

No simple formula gives the best numbers, so each board has its own. All three rules belong together in these games, except
that `hexagonal` has no claim rule:

| Board       | Rings | Spaces, 3 / 4 players | Points, 3 / 4 players                 | Spaces by the formula |
| ----------- | ----: | --------------------- | ------------------------------------- | --------------------- |
| `square8`   |    24 | 24 / 20               | [three rulesets](#the-three-rulesets) | 26 / 22               |
| `hex8`      |    15 | 23 / 19               | [three rulesets](#the-three-rulesets) | 25 / 21               |
| `square10`  |    36 | 38 / 31               | 48 / 39                               | 41 / 34               |
| `square19`  |    72 | 136 / 109             | 144 / 108                             | 145 / 121             |
| `hexagonal` |    96 | 149 / 141             | 360 / 240                             | 188 / 157             |

On `hex8` test games to 30 points, before the three rulesets, ended territory / points / other 47 / 37 / 16 with three players (strong players 46 / 43 / 11) and 56 / 31 / 13
with four (strong 40 / 43 / 17). With four players 21 spaces and 30 points, and 17 and 29, also passed.

**Least sure is `hexagonal`.** It has the fewest games, and other targets for three players, 176 spaces with 336 to 384 points, are still
being played. The numbers before failed (four players to 168) or barely passed (three to 240).

**Leaving a ring behind** is part of Skilled and Expert games on the small boards with any number of players, and not of games on the large boards.

A game started before keeps the numbers it was started with.

### With and without the claim rule

These are older games, each to the target of 29 December 2026: territory / points / other in percent, from six kinds
of strong computer player, together with the land target and the rule for a lost single ring. All six come from one search
program, and none of them is a learning bot:

| Board, players | Points | With the claim rule | Without it   | Pairs of games |
| -------------- | -----: | ------------------- | ------------ | -------------- |
| `square8`, 3   |     30 | 43 / 44 / 14        | 55 / 34 / 11 | 468            |
| `square8`, 4   |     27 | 37 / 48 / 15        | 59 / 30 / 11 | 468            |
| `hex8`, 3 (1)  |     36 | 38 / 46 / 16        | 45 / 37 / 18 | 468            |
| `hex8`, 4 (1)  |     36 | 31 / 50 / 19        | 49 / 28 / 23 | 468            |
| `square10`, 3  |     48 | 45 / 39 / 16        | 59 / 28 / 13 | 294            |
| `square10`, 4  |     42 | 45 / 37 / 18        | 64 / 21 / 16 | 291            |
| `square19`, 3  |    120 | 46 / 51 / 3         | 77 / 19 / 4  | 63             |
| `square19`, 4  |    108 | 43 / 49 / 8         | 88 / 6 / 5   | 90             |

(1) With 18 rings, and 25 or 21 spaces.

The claim rule moves endings from territory to points. It changes the other endings by a few percent at most, up or down.
Without it most games on `square19` end by territory.

## A tested option: the 10x10 board

The project owner agreed on 29 December 2026 to offer it as an option, and on 1 January 2027 it got the best tested numbers. The practice board has it (`square10`), marked as still being tested. It is no default anywhere.

| Players | Rings | Spaces | Points |
| ------- | ----: | -----: | -----: |
| 2       |    36 |     50 |     66 |
| 3       |    36 |     38 |     48 |
| 4       |    36 |     31 |     39 |

100 spaces, moves in 8 directions, territory joined in 4. A line needs 4 markers with any number of players. A claim must
leave you a stack. The test games were played with both the land target and the claim rule [above](#three-and-four-players), and
with the rule for a [lost single ring](#a-lost-single-ring), and a new game with three or four players has all three.
[Above](#three-and-four-players) is how games end without the claim rule.

**What does not know this board:** online games, matchmaking and saved games (the database would need a new board type), the AI service
with its levels, every network (they need their own board encoding), the GPU engine and training. Each refuses it with a message. On the practice
board only the simple computer in the browser plays it, and games are not saved. Text notation works.

## Leaving a ring behind

| Game                        | `leaveRing` | When a stack may leave a ring |
| --------------------------- | ----------- | ----------------------------- |
| Skilled                     | `'jumps'`   | it jumps                      |
| Expert                      | `'either'`  | it moves or jumps             |
| Joined sides, standard      | `'either'`  | it moves or jumps             |
| Simple, and all other games |             | never                         |

It makes more stacks, so points come faster, and the targets are higher. A player may do it any number of times in a turn.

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
| The ring that was just left                | It cannot be jumped again in the same turn (`leftRings: 'safe'`)                                               |
| With joined sides and corners              | Not offered there yet                                                                                          |

The choice is part of the move (`Move.leaves`, `'top'` or `'bottom'`). On the practice board and online, pressing the chosen stack goes
from marker to top ring to bottom ring and back. While a press still adds a ring, holding down on the stack does the
same. Holding Shift (top) or Option/Alt (bottom) while pressing the landing chooses for that step.

Limits: the simple computer opponent that runs on the device plays only legal moves and sometimes leaves a ring on a move or a
first jump, but it looks no further than one step and was not tuned for this rule. The networks and the fast searches
of the AI service do not know it yet.

**Not proven: that every game ends.** The proof in RR-CANON-R191 needs a marker from every step, and a step that leaves a ring
has none. A small search looked for positions that repeat within a chain of jumps, on boards from 4x4 to 8x8 with one stack
of up to 10, 7, 4 or 3 rings (4x4, 5x5, 7x7, 8x8) and in smaller cases with two and three stacks. It found none. That is
evidence, not a proof. Since a ring just left cannot be jumped again in the same turn, each jump takes a ring from a stack
that stood there before the turn, so a chain of jumps always ends.

## Joined edges

| Question                          | Answer                                                                                                     |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| How far does a move or jump go?   | At most 7 squares in one direction. The eighth would be the start. A stack never passes itself.            |
| Two ways lead to the same square? | They are two moves. Each says its `direction`, and the practice board asks which one is meant.             |
| Lines                             | They go over the edge.                                                                                     |
| Eight markers all the way around  | One line of 8 without ends. It has eight pieces of four in a row to choose from.                           |
| Territory                         | Regions and the markers around them go over the edge. No square is off the board, and no edge is a border. |
| Leaving a ring                    | Joined sides only, and [a ring just left](#leaving-a-ring-behind) cannot be jumped in the same turn.       |
| Rings, claims                     | Unchanged.                                                                                                 |

The property belongs to the board: `BoardState.edges` and `BoardState.territoryJoins`, set from the rules when
the game starts and absent on every other board. States and moves name only the squares 0 to 7. A move that
travels (`move_stack`, `overtaking_capture`, `continue_capture_segment`) also has `direction: { x, y }`, each -1, 0
or 1. It is part of the move's identity, and without it the move is invalid. A recovery slide goes one square, so
it needs none. Rays are followed on a flat plane around the moving stack, on which the board repeats itself.

`BoardState.leftRings` lists the spaces on which the stack of this turn has left a ring, on joined edges and with
`leftRings: 'safe'`. It exists only while that stack may still jump. A stack on one of them cannot be jumped, so each jump takes a ring from a stack that stood there before the turn, and a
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
