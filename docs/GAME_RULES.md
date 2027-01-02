# RingRift Rules In 5 Minutes

RingRift is a deterministic strategy game for `2-4` players. You build stacks
of rings, leave markers behind as you move, turn marker lines into permanent
territory, and sometimes sacrifice your own rings to keep the board moving.

You can win in three different ways:

- score enough points for the rings you eliminate
- dominate the board with territory
- become the last player who still has real actions

## 1. Setup

Choose a board and give each player the matching ring supply:

| Board       | Spaces | Rings Per Player | Line Length                        |
| ----------- | -----: | ---------------: | ---------------------------------- |
| `square8`   |   `64` |             `24` | `4` in 2-player, `3` in 3-4 player |
| `hex8`      |   `61` |             `24` | `4` in 2-player, `3` in 3-4 player |
| `square19`  |  `361` |             `72` | `4`                                |
| `hexagonal` |  `469` |            `120` | `4`                                |

With three or four players, `hex8` starts with `15` rings each and `hexagonal` with `96`.

On `square8` and `hex8` you choose one of three sets of rules, for any number of
players:

- **Simple:** every move leaves a marker, and a claim must leave you a stack.
- **Skilled**, the usual game: a stack of two or more rings that **jumps** may leave its top or
  bottom ring behind instead of a marker, and your last stack may pay for a claim.
- **Expert:** a stack may also leave a ring when it **moves**, and claims and recovery are freer.

[Details](rules/STANDARD_RULES.md#the-three-rulesets).

Everyone starts with an empty board and their own rings in hand.

Important terms:

- A **stack** is one or more rings in one space.
- You control a stack if your color is on top.
- A **marker** is what you leave behind when a stack moves away.
- **Territory** is a collapsed area that permanently belongs to one player.

Some `2`-player games turn on the optional **swap sides** rule: after Player 1's
first full turn, Player 2 may take over Player 1's color, once. The second color
then moves next.

## 2. What You Do On A Turn

Every turn follows the same broad rhythm:

1. optional ring placement
2. movement
3. overtaking captures and any forced chain captures
4. line processing
5. territory processing
6. forced elimination, only if you were blocked
7. victory check

### Ring placement

If you still have rings in hand, you may place:

- `1-3` rings on an empty space
- `1` ring onto an existing stack, even an opponent's, which gives you control
  of it

You must place if you can and either control no stacks or have no stack that can
move or capture. (A player who can recover may do that instead; see section 5.)

You may not place a stack that would be immediately dead with no legal move or
capture.

### Movement

Choose a stack you control and move it in a straight line. If you placed rings
this turn, you must move the stack you placed them on. Moving is required
whenever you can.

- On square boards you can move in `8` directions.
- On hex boards you can move in `6` directions.
- The move distance must be at least the total stack height.
- You cannot move through other stacks or collapsed territory.
- You cannot land on collapsed territory.

When the stack leaves its starting space, it leaves one of your markers behind.

When you pass over markers, opponents' markers flip to your color, and your own
markers collapse into your permanent territory.

If you land on any marker, that marker is removed and the top ring of your stack
is eliminated immediately.

## 3. How Captures Work

RingRift's main tactical capture is an **overtaking capture**.

A capture can be your move, or an optional extra after a plain move, from the
space where that move landed. You may jump one stack in a straight line if:

- your **cap** (the rings of your color in a row from the top) is at least as
  tall as its cap
- the whole jump, from start to landing, is at least your stack's total height
- no other stack and no collapsed space is in the way

You may even jump your own stacks. When you land legally beyond it:

- you take one ring from the top of the overtaken stack
- that captured ring goes to the **bottom** of your moving stack
- the ring stays in play, but now it is buried inside your stack

Starting a capture is optional, unless it is the only thing you can do. Once you start, if another capture is available from the new landing point, you must
continue the chain until no further legal capture segment exists. You choose
among the available jumps, even one that ends the chain.

This means capture turns can change direction, swing back over earlier stacks,
and completely rewrite who controls which towers.

## 4. Lines And Territory

After movement and capture chains, the board resolves the larger structural
effects.

### Lines

A line is a straight run of your markers of at least the required length. You
must process every line you have.

When you process a line, you:

- collapse those marker spaces into your permanent territory
- pay a ring cost by eliminating one ring from the top of a stack you control

If the line is longer than required, you may instead collapse exactly the
required length, any part of the line you like, and pay nothing. That free choice
is the reward for a longer line. If you control no stack, there is no cost.

### Territory

After line collapse, the board may contain disconnected regions, walled off by
markers of one single color (any player's), collapsed spaces and board edges.
Stacks are never walls.

A region is eligible if at least one player with rings on the board controls no
stack inside it, and you control a stack outside it to pay with. In a Simple game, and
on the large boards, you need two, so that one is left after paying. For each eligible region, the acting player may:

- eliminate every stack inside that region
- claim every space in that region as permanent territory, together with the
  border markers that touch the region side-on (diagonal corners stay as markers)
- in return, eliminate the entire cap of one of their stacks outside the region

This is one of the game's signature ideas: the biggest territorial gain often
requires sacrificing some of your own material too.

In a **Skilled** game your last stack may pay, but you may claim only if you controlled a stack when your turn began. In an
**Expert** game that condition falls away while one player is **far ahead**: with more than half the
points that win and more than twice the points of everyone else. On the large boards **sudden death** is
an option: your last stack may always pay.

## 5. Special Rules That Matter

### Forced elimination

If you control stacks but have no legal placement, movement, or capture anywhere
on your turn, you are blocked.

Unless you claim a region that turn, you must eliminate the entire cap of one
stack you control instead of passing.

That keeps the game progressing and also means "having no move" is not always
safe.

### Recovery

If you control no stacks but still have a marker on the board and a ring buried
below the top of some stack, you may recover:

- **Simple:** only if you cannot place a ring.
- **Skilled:** the same, and also with stacks once you have no rings left to place.
- **Expert, the large boards and classic games:** even if you have rings in hand. In an Expert game
  also with stacks once you have none left.

Slide one of your markers to a neighboring space:

- if any slide can complete a line, only line-completing slides are allowed, and
  the line collapses into your territory
- otherwise, slide to an empty space, or into a neighboring stack: that uses up
  the marker and eliminates the stack's top ring for you

It costs one of your buried rings. A line longer than required can be partly
collapsed for free.

## 6. How You Win

Victory is checked at the end of each turn. The first player to satisfy any one
of these conditions wins.

### Points victory

At the end of your turn you score **the rings you eliminated in it times the
stacks you control**. Eliminate 3 rings and end with 4 stacks, and you score 12.
Without a stack you score nothing. The first to the target wins:

| Board              | 2-Player | 3-Player | 4-Player |
| ------------------ | -------: | -------: | -------: |
| `square8`, Simple  |     `36` |     `30` |     `24` |
| `square8`, Skilled |     `60` |     `42` |     `36` |
| `square8`, Expert  |     `72` |     `54` |     `48` |
| `hex8`, Simple     |     `60` |     `27` |     `30` |
| `hex8`, Skilled    |     `96` |     `48` |     `48` |
| `hex8`, Expert     |    `120` |     `60` |     `60` |
| `square19`         |    `192` |    `144` |    `108` |
| `hexagonal`        |    `720` |    `360` |    `240` |

Some targets are provisional. [STANDARD_RULES.md](rules/STANDARD_RULES.md)
says what is still being tested, and lists the options, such as joined edges.

Every ring counts you eliminated in the turn, your own or an opponent's:

- line costs
- territory costs
- clearing disconnected regions
- landing on markers
- recovery

Rings given up in a forced elimination score nothing. Rings you pay as a cost do
score, and that is deliberate: a sacrifice weakens you on the board, but it scores.

**Classic games** have no points. The number of rings you eliminated wins: 18, 24
or 30 on the small boards, 72, 96 or 120 on `square19`, 96, 128 or 160 on
`hexagonal`, for 2, 3 or 4 players, with 18 rings each on the small boards.

### Territory victory

With two players you win when you own at least half of the board and more than the other
player: 32 spaces on `square8`, 31 on `hex8`, 181 on `square19` and 235 on `hexagonal`.
Three or four players need 3/8 or 3/10 of a small board, 24 or 20 spaces on `square8` and 23 or 19
on `hex8`, 136 or 109 on `square19` and 149 or 141 on `hexagonal`, whatever the others hold. With three or four players, on every board except `hexagonal`, a region can be claimed only if at most one
player has stacks in it.
[Details](rules/STANDARD_RULES.md#three-and-four-players).

In a classic game you need at least `floor(total spaces / players) + 1` spaces and more
than all opponents together.

### Last player standing

This victory is about **real actions**, not merely surviving.

A real action means you can still place, move, or overtake-capture. Forced
elimination and recovery do not count.

If you are the only player who has a real action available for three consecutive
full rounds, and still are at the start of your next turn, you win by Last Player
Standing.

### Global stalemate

If nobody can do anything at all anymore, the game ends in a structured
stalemate. Territory breaks the tie first, then eliminated rings (rings left in hand count
as eliminated for their owner, which rewards holding some back), then markers,
then whichever tied player most recently completed a turn action (no-action
bookkeeping moves and skips do not count).

### A lost single ring

Placing one ring on an empty space and losing it on a
marker is legal and scores, but it is not a real move, unless the turn also forms a line
or claims a region.

- The game also ends after a full round in which nobody makes a real move. The
  tie-break above names the winner. **A lost ring counts toward that ending only if you
  had no real move.** If you had one, the count starts again.
- Last Player Standing counts the real moves that are played, not those that are
  possible.
  Classic games do not have this rule. [STANDARD_RULES.md](rules/STANDARD_RULES.md#a-lost-single-ring) has the details.

## 7. Why The Game Feels Different

RingRift is strategically interesting because the board never stays neutral.

- Most moves leave a marker, so movement also builds future structure.
- Captures steal rings into stacks instead of simply deleting them.
- Territory usually requires self-sacrifice, so "winning locally" can cost you.
- Buried rings and recovery actions make player elimination less final than it
  first appears.
- In multiplayer, temporary coalitions and board order matter a lot.

## 8. Why It Is Hard For AI

RingRift is difficult for AI for the same reasons it is interesting for people:

- branching factor is high because turns can include placement, movement,
  capture chains, line choices, and territory choices
- many rewards are delayed because markers only become valuable later
- material advantage is not everything; territory shape and buried-ring
  structure matter too
- `3-4` player games introduce coalition pressure and kingmaking-style dynamics
  that are harder than clean `1v1` search

If you want the formal rulebook after this overview, read
[rules/HUMAN_RULES.md](rules/HUMAN_RULES.md) and
[rules/COMPLETE_RULES.md](rules/COMPLETE_RULES.md).
