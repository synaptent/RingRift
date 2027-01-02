# All rule variants: what fits together and what was tested

> **Since 2 January 2027** `square8` and `hex8` have three rulesets, made of choices on this page:
> [Simple, Skilled and Expert](STANDARD_RULES.md#the-three-rulesets). Skilled has **Advanced** claims. Expert has **selective sudden death A** on top of Advanced
> claims, so without any limit while one player is far ahead. Both have the **stronger recovery**. Land is half of the board with two players,
> 3/8 with three and 3/10 with four, rounded up. The states and numbers below are those of 1 January 2027.

Written on 1 January 2027. [STANDARD_RULES.md](STANDARD_RULES.md) says what a new game gets. This page lists every rule choice that
was considered, whether it is still worth pursuing, which choices fit together, and which combinations were really played.

All results are from computer players, unless language models are named. No games between people were used. **Shares are territory /
points / other endings in percent.** Strong players are in brackets where both are known. "Optimal" and "acceptable" are explained in
[STANDARD_RULES.md](STANDARD_RULES.md).

## 1. The choices

State: **default** = in every new game where it fits; **option** = in the game and can be chosen; **tested** = only in the test
programs; **open** = needs games before anyone can say; **closed** = decided against.

### What a step leaves behind (two players)

| Choice                                                  | State                                                                                       | What is known                                                                                                                                                  |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Always a marker                                         | default with 3 and 4 players and on large boards; **starter rules** on `square8` and `hex8` | `square8` to 48: 47/37/15 (45/42/13) on fresh starts, 53/33/15 on older ones, optimal on both. `hex8` to 60: acceptable only with both groups of bots together |
| A ring at **moves and jumps**, any number a turn        | **default** on `square8` and joined sides                                                   | `square8` to 72: 44/42/14 (40/48/13), optimal. Fails on `hex8` (to 108: 12/82/6)                                                                               |
| A ring at **jumps only**, any number a turn             | **default** on `hex8`                                                                       | `hex8` to 96: 45/40/15 (43/44/13), acceptable. Joined hex8 to 72: 41/52/8 (41/50/8), optimal                                                                   |
| At most **one** ring a turn                             | tested, the reserve                                                                         | Worse than any number on every two-player board tried except joined corners. Better on `square8` with 3 players: to 42, 40/46/14                               |
| A ring just left **cannot be jumped again** in the turn | default with the two above                                                                  | Every turn ends, also on joined boards                                                                                                                         |
| A ring just left can be jumped again                    | closed for new games; older games keep it                                                   | On joined boards a stack could go round for ever                                                                                                               |

Language models did not agree with each other over time. On 29 December three of them liked a ring at moves and jumps least (2.6 of 5 for playing
again, jumps only 3.6, always a marker 3.8). On 30 December they put any number of rings, to 96, first. In the newest games on `square8` they gave
3.25 to 72 (four games with Advanced and selective sudden death A) and 3.75 to 84 (two games). Several asked for a higher target or fewer rings left behind.

### Who may claim a region

| Choice                       | You need outside the region                                                     | State                      | What is known                                                                                                                                     |
| ---------------------------- | ------------------------------------------------------------------------------- | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Standard**                 | Two stacks: one pays, one stays                                                 | **default** on every board | Used for nearly every number on these pages                                                                                                       |
| **Advanced**                 | One stack, which may be used up, and a stack when the turn began                | tested, not built          | `square8` to 72: 52/42/7 (43/52/5), optimal. `hex8`, two players: the stronger bot wins 92 instead of 82%. Too much land on `hex8` with 4 players |
| **Sudden death**             | One stack, always                                                               | **option**                 | `square8` to 72: 69/28/3, and 38% of games under 15 turns: fails                                                                                  |
| **Selective sudden death A** | Sudden death for everyone while one player is **far ahead**; otherwise Standard | tested, not built          | `square8` to 72: 52/36/12 (43/46/12), optimal. `hex8` with 3 players optimal, with 4 players it fails                                             |
| **Selective sudden death B** | The same, but only for the players who are behind                               | tested, not built          | `square8` to 72: 56/29/15 (51/36/14), acceptable. `hex8` with 3 players optimal, with 4 acceptable                                                |

**Far ahead** means more than half of the points target and more than twice the points of every opponent. A claim in a recovery turn is the
same under all five.

### What the claim costs and scores

| Choice                                   | State       | What is known                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| ---------------------------------------- | ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Rings paid for a claim **score**         | **default** | AI players often complain about it: one claim of a single space was worth 36 points                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Rings paid for a claim **do not score**  | tested      | **With leaving a ring on `square8`, still to 72: strong bots end 49/41/10 instead of 33/62/4**, and games last 31 instead of 26 turns (160 games each on the same starts; to 60: 35/62/3). A hint, not a grade: no bot has learned with it. With a marker alone no board is clearly better, and the points target has to come down by 10 to 20%, on `square8` with two players from 48 to about 27 to 30 (a rough look with quick bots). Together with the stronger recovery it is good on three boards, see below |
| A limit on the size or points of a claim | closed      | The project owner wants big swings                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |

### Recovery

| Choice                                                                | State                | What is known                                                                                                                                                                                                                                                             |
| --------------------------------------------------------------------- | -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Only **without any stack** you control                                | **default**          | You need a marker and a buried ring                                                                                                                                                                                                                                       |
| **Also with an empty hand**, while you still have stacks              | tested               | The same slide, paid with one buried ring. A claim after it costs the normal price. It is not a real move. `hex8` with 4 players becomes optimal: 47/42/11 (32/56/12) instead of 56/31/13 (38/43/19). Forced eliminations fall from 249 to 130 in 736 games on two boards |
| The same, only when you would be **stuck**                            | tested               | A version of the above; no advantage seen                                                                                                                                                                                                                                 |
| A marker gives itself up to **open a collapsed space or hit a stack** | tested, a rough look | Fewer forced eliminations, but no better endings                                                                                                                                                                                                                          |

On `square8` with two players a hand is hardly ever empty while stacks are left, so the stronger recovery changes almost nothing there. In two
games of language models on `hex8` with three players it was never needed.
They asked for a land target of 26 there, but with the stronger recovery 26 spaces fail at 30, 33 and 36 points, so 23 stays.

### Winning

| Choice                                                 | State                                                                           | What is known                                                 |
| ------------------------------------------------------ | ------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| **Points** = rings out × stacks at the end of the turn | **default**                                                                     | Rewards keeping stacks                                        |
| Number of rings out                                    | option ("Classic")                                                              | The rules before 28 December                                  |
| Land: **more than half** with two players              | **default**, not to be lowered                                                  | Decided by the project owner                                  |
| Land: more than **2 / (players + 2)**, alone           | **default** with 3 and 4 players, as a formula                                  | 2/5 and 1/3                                                   |
| Land: an own number for the board                      | **default** on `hex8`, `square19`, `hexagonal`, `square10` with 3 and 4 players | Lower than the formula, mostly close to 3 / (2 × players + 2) |
| Land: more than all others together as well            | only in Classic                                                                 | Dropped on 29 December                                        |
| **A lost single ring** is not a real move              | **default**, not with the starter rules                                         | Fewer dead endings                                            |
| Giving up a stack to clear collapsed spaces            | closed                                                                          | It only led to clearing and claiming again                    |

### Regions, boards and the rest

| Choice                                                                | State                           | What is known                                                                                                                                                                                                                                                 |
| --------------------------------------------------------------------- | ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Claims only where **at most one player** has stacks (3 and 4 players) | **default**, not on `hexagonal` | Moves endings from land to points. On `hexagonal` the good settings are without it                                                                                                                                                                            |
| The same with up to half of the players                               | closed                          | Dropped on 29 December                                                                                                                                                                                                                                        |
| **Joined sides** of `square8`                                         | option, practice board          | To 54: 43/40/17 (40/48/12)                                                                                                                                                                                                                                    |
| **Joined sides and corners**                                          | option, practice board          | To 60, always a marker: 30/46/24 (27/56/16), acceptable. No target passed with leaving a ring                                                                                                                                                                 |
| **Joined hex8**                                                       | tested, not built               | Moves and jumps to 84: 46/41/13 (44/46/10), optimal. Jumps only to 72 also optimal                                                                                                                                                                            |
| **10x10**                                                             | option, practice board          | 36 rings to 66 / 48 / 39 with 2 / 3 / 4 players                                                                                                                                                                                                               |
| 9x9, 11x11, hexagon with 91 spaces                                    | tested, not built               | Two players: 24 rings to 44, 48 to 80, 30 to 84, all optimal. With 3 and 4 players the hexagon is best to lower targets: 24 spaces or 36 points with both, optimal on two sets of starts (39 points with 4 too). The table below was played to the older ones |
| **Swap sides** after the first turn (two players)                     | option                          | Independent of the other choices                                                                                                                                                                                                                              |
| **Play on** when a player leaves (3 and 4 players)                    | **default**                     | Independent of the other choices                                                                                                                                                                                                                              |

## 2. What fits together

Every choice above is a switch of its own, so nearly everything can be combined. These are the limits:

| Combination                                       | Possible?                                                                                              |
| ------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| Leaving a ring + any claim rule                   | Yes. New games with **sudden death** always leave a marker, because 72 points with sudden death failed |
| Leaving a ring + joined corners                   | Yes in the test program. No target passed, so the game does not offer it                               |
| Leaving a ring + 3 or 4 players, or a large board | Yes in the engines. New games do not write it, because no target is tested well enough                 |
| Two claim rules at once                           | No, exactly one of the five                                                                            |
| Selective sudden death + Classic                  | No. It needs points                                                                                    |
| Claim payment does not score + Classic            | It would have to be defined: Classic counts rings, not points                                          |
| Claim payment does not score + leaving a ring     | Yes. On `square8` the target of 72 seems to fit without a change                                       |
| Stronger recovery + any claim rule or scoring     | Yes. The price of a claim after such a slide follows the claim rule                                    |
| At most one player's stacks inside + two players  | Changes nothing: it is the same as the ordinary condition                                              |
| The land formula + two players                    | Changes nothing: it is half of the board                                                               |
| Joined edges + another board than `square8`       | Only joined hex8, and only in the test program                                                         |

**Each combination needs its own points target.** Leaving a ring raises it a lot (48 to 72, 60 to 96). Claims that do not score lower it with a marker, and perhaps not at all when stacks may leave a ring.

## 3. Which combinations were tested

✔ = enough games for a grade, ◐ = a first look, — = never played.

### Two players

| Board, what a step leaves, target                      | Standard         | Advanced         | Sudden death        | Selective A | Selective B  | Claims do not score       | Stronger recovery        |
| ------------------------------------------------------ | ---------------- | ---------------- | ------------------- | ----------- | ------------ | ------------------------- | ------------------------ |
| `square8`, marker, 48                                  | ✔ optimal        | —                | ✔ too much land (1) | —           | —            | ◐ target 27 to 30         | ◐ changes almost nothing |
| `square8`, moves and jumps, 72                         | ✔ optimal        | ✔ optimal        | ✔ fails             | ✔ optimal   | ✔ acceptable | ◐ **promising** to 72 (4) | —                        |
| Joined sides, moves and jumps, 54                      | ✔ acceptable     | ✔ too abrupt (2) | ✔ too abrupt (2)    | —           | —            | —                         | —                        |
| Joined corners, marker, 60                             | ✔ acceptable     | —                | ◐                   | —           | —            | —                         | —                        |
| `hex8`, marker, 60                                     | ✔ acceptable (3) | —                | ✔ (1)               | —           | —            | —                         | —                        |
| `hex8`, jumps only, 96                                 | ✔ acceptable     | ◐ best for skill | ◐                   | —           | —            | —                         | —                        |
| Joined hex8, moves and jumps, 84                       | ✔ optimal        | ◐ like Standard  | ◐                   | —           | —            | —                         | —                        |
| `square19` 192, `hexagonal` 720, `square10` 66, marker | ✔ optimal        | —                | —                   | —           | —            | ◐ (`square10`)            | —                        |

(1) Older games, before the newest learning bots. (2) 62 to 92% of search games end before turn 15. (3) Only with both groups of bots together.
(4) Strong bots only, and their look-ahead still counts the paid rings.

### Three and four players, always a marker

| Board, players, target (spaces / points) | Standard     | Advanced  | Selective A | Selective B  | Claims do not score      | Stronger recovery | Both of the last two              |
| ---------------------------------------- | ------------ | --------- | ----------- | ------------ | ------------------------ | ----------------- | --------------------------------- |
| `hex8`, 3, 23 / 30                       | ✔ optimal    | ✔ optimal | ✔ optimal   | ✔ optimal    | ◐ target 27              | ✔ optimal         | ✔ optimal, to 27                  |
| `hex8`, 4, 19 / 30                       | ✔ acceptable | ✔ fails   | ✔ fails     | ✔ acceptable | ◐ target 27              | ✔ **optimal**     | ✔ **optimal**, to 27              |
| Hexagon 91, 3, 33 / 42                   | ✔ (5)        | —         | —           | —            | ◐ target 36              | ✔ fails           | ✔ to 39: fails once, optimal once |
| Hexagon 91, 4, 28 / 42                   | ✔ acceptable | —         | —           | —            | ◐ target 36              | ✔ fails           | ✔ **optimal**, to 39              |
| `square8`, 3 / 4                         | ✔            | —         | —           | —            | ◐ target 24 to 27 with 3 | —                 | —                                 |
| `square10`, `square19`, `hexagonal`      | ✔            | —         | —           | —            | ◐ (`square10`)           | —                 | —                                 |

(5) Optimal once and acceptable once. 24 spaces and 36 points were optimal on both sets of starts.

### Leaving a ring with three and four players

First looks with search bots only, always with the Standard claim rule and a ring just left protected where it says so. None is settled:

| Board, players          | Best settings so far                                                                                  | Reading                     |
| ----------------------- | ----------------------------------------------------------------------------------------------------- | --------------------------- |
| `square8`, 3            | One ring a turn, jumps only, to 42: 40/46/14. Any number, moves and jumps, protected, to 60: 33/51/17 | Promising                   |
| `square8`, 4            | One ring, jumps only, to 40: 32/46/22. Any number, jumps only, protected, to 48: 38/43/19             | Many other endings          |
| `hex8`, 3 / 4           | One ring, jumps only, to 54: 29/54/17 and 35/42/23                                                    | No clear fit                |
| `square10`, 3           | One ring, moves and jumps, to 72: 38/56/6                                                             | Promising                   |
| `square10`, 4           | One ring, jumps only, to 54: 41/48/11                                                                 | Promising                   |
| `square19`, `hexagonal` | Nothing finished                                                                                      | Open, also with two players |

These games were played before the newest learning bots and the territory bot existed, and with the land targets of 29 December.

## 4. Never tested together

- **Leaving a ring + claims that do not score** on any board but `square8`. There it has no full grade with all kinds of player yet.
- **Leaving a ring + the stronger recovery**, on any board.
- **Selective sudden death + claims that do not score**, on any board.
- Selective sudden death on `hex8` with two players, on joined boards and on every board from 9x9 up.
- Advanced, sudden death and selective sudden death together with the stronger recovery.

## 5. Recommendation

**The Standard claim rule, with claim payments that score and today's recovery, stays the default for now.** It is the only set that was
graded on every board. The project owner leans towards selective sudden death and claims that do not score, and both have
something for them:

| Idea                     | For it                                                                                                                                                                                                    | Against it, or missing                                                                                                                                                                                                                     | Recommendation                                                                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Selective sudden death A | Optimal on `square8` to 72. It avoids short games (5% under 15 turns, sudden death 38%)                                                                                                                   | More comebacks were seen once (41 against 37%), but not on new starts (24 against 29%). More skill is likely but not proven (109 against 98 of 120). It fails on `hex8` with 4 players. In two games of language models it changed nothing | Build it as an **expert option** on `square8`. Default only if it also passes on `hex8` and joined sides                                                           |
| Claims do not score      | The most promising of all with leaving a ring on `square8`: at the same 72 points strong bots go from 33/62/4 to 49/41/10, and games get longer. It also answers the complaint heard most from AI players | One test with strong bots, which had not learned it. Nothing with leaving a ring on `hex8` and joined sides. With a marker it needs lower targets                                                                                          | **First candidate for a default on `square8`**, if the full grade with all kinds of player confirms it, at 66, 72 and 78. Then `hex8` to 96 and joined sides to 54 |
| Stronger recovery        | Best supported of the three: `hex8` with 4 players goes from acceptable to optimal, and far fewer forced eliminations                                                                                     | Fails on the hexagon with 91 spaces unless claims also stop scoring. Nearly no effect on `square8` with two players                                                                                                                        | First candidate for a default on **`hex8` with 4 players**. Then test `square8`, `square19` and `hexagonal`                                                        |
| Advanced                 | Fewest other endings on `square8`, best for skill on `hex8` with two players                                                                                                                              | Too abrupt on joined sides, too much land on `hex8` with 4 players                                                                                                                                                                         | The second expert option. With selective A there, one of the two is enough                                                                                         |

One rule book for every board is worth something too. If claims that do not score and the stronger recovery pass on `hex8` with three and four players **and** on `square8`, both together
(claims do not score, recovery with an empty hand) would be a better default than either alone: each repairs the other's weak side in the tests so far.

## Sources

The studies are not in this repository. They are in the project owner's folders `ringrift-best-ruleset-1227` (two players),
`ringrift-small-boards-1226` (three and four players, other boards, recovery and claim payments) and `ringrift-skill-tiers-1227` (skill, claim
rules). The figures are those of 1 January 2027, 02:30.
