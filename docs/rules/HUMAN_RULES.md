# RingRift – Simple Human Rules (Canonical Summary)

> **Version:** 1.3 | **Last Updated:** 2026-12-23 | **Spec Alignment:** RR-CANON v1.0
>
> This document is an informal summary of the current RingRift rules. It never
> overrides the formal texts. If texts differ, this is the order that decides:
>
> 1. `RULES_CANONICAL_SPEC.md` – the formal, parameterised spec (RR‑CANON).
> 2. `COMPACT_RULES.md` – the short version for engine authors.
> 3. `COMPLETE_RULES.md` – the full rulebook, with examples.

Quick canonical reminders:

- On **8×8 and Hex8**, required line length is **4 for 2-player** and **3 for 3–4 player** games. On 19×19 and Hexagonal it is always **4**.
- Movement and capture landings may be on empty spaces or markers of **any** colour; if you land on a marker, remove it and eliminate the top ring of the landing stack.
- **Swap sides (pie rule)** is an option for **2-player** games and is off by default. After Player 1's first full turn, Player 2 may take over Player 1's colour, once. The second colour then moves next, now played by the person who made the opening move.
- In digital/engine play, forced steps are still explicit recorded moves (no silent “automatic” transitions).

---

## 1. What Kind of Game Is RingRift?

RingRift is a **perfect‑information, no‑randomness** strategy game for **2–4
players**. Each player controls rings of their own colour on a shared board.
During the game you:

- Build and move **stacks** of rings.
- Leave **markers** behind as you move.
- Form **lines** of markers and collapse them into permanent **territory**.
- Cause large **regions** of the board to disconnect and collapse.
- Sometimes must **sacrifice your own rings** (forced elimination) to keep
  the game moving.

You win by achieving **any one** of three victory conditions:

1. Scoring enough points for eliminated rings: in each turn, the rings you eliminated times the stacks you control when it ends.
2. Owning enough territory: more than 1/2 of the board with two players, 2/5 with three, 1/3 with four.
3. Becoming the **Last Player Standing** in terms of "real actions".

If nobody can move at all (including forced eliminations), the game ends in a
structured **stalemate** and tiebreakers determine the winner.

---

## 2. Boards, Pieces, and Basic Concepts

### 2.1 Board types

There are four standard boards:

- **8×8 square** (simplified version)
  - 64 spaces.
  - Each player has **24 rings**.
  - Territory victory: **33** (2p), **26** (3p), **22** (4p) spaces.
  - Lines: **4+** markers (2-player) or **3+** markers (3–4 player).

- **Hex8** (small hex, radius 4; 5 cells per side, 9 across the middle)
  - 61 spaces.
  - Each player has **24 rings** with two players, **15** with three or four.
  - Territory victory: **31** (2p), **23** (3p), **19** (4p) spaces.
  - Lines: **4+** markers (2-player) or **3+** markers (3–4 player).

- **19×19 square** (full version)
  - 361 spaces.
  - **72 rings** per player.
  - Territory victory: **181** (2p), **136** (3p), **109** (4p) spaces.
  - Lines: **4+** markers in a row.

- **Hexagonal** (radius 12; 13 cells per side, 25 across the middle)
  - 469 spaces.
  - **120 rings** per player with two players, **96** with three or four.
  - Territory victory: **235** (2p), **149** (3p), **141** (4p) spaces.
  - Lines: **4+** markers along hex directions.

These parameters (size, rings per player, line length, adjacency) come from
RR‑CANON‑R001 and are the base for all variants.

### 2.2 Stacks, caps, markers, and territory

- **Stack**
  - One or more rings in the same cell.
  - Rings are ordered from top to bottom.

- **Controlling player**
  - The colour of the **top ring** in a stack.
  - Only the controlling player may move or capture with that stack.

- **Cap**
  - The **cap height** is the number of consecutive rings, from the top
    downward, that match the controlling player's colour.
  - Example: Blue, Blue, Blue, Red → cap height for Blue is 3.
  - **Elimination costs vary by context:**
    - **Landing on a marker:** Eliminate the **top ring** of the stack that landed.
    - **Recovery:** Eliminate **one of your buried rings** (Section 3.5).
    - **Line processing:** Eliminate **one ring** from the top of any stack you control (including standalone rings).
    - **Territory processing:** Eliminate your **entire cap** from any stack you control—**including standalone rings (height 1)**. All controlled stacks are eligible per RR-CANON-R022/R145.
    - **Forced elimination:** Eliminate your **entire cap** from **any** stack you control—**including standalone rings**.

- **Marker**
  - When you move a stack, you leave a **marker** of your colour on the
    starting space.
  - Markers help form **lines** and also act as part of “walls” for territory
    detection.

- **Collapsed space (territory)**
  - Spaces become permanently collapsed territory for a player when a line or
    region is processed, or when that player's stack passes over one of their
    own markers.
  - Collapsed spaces:
    - Never revert.
    - Block movement and capture.
    - Count toward the **territory victory** threshold.

---

## 3. Turn Structure – What Happens on Your Turn

On your turn, with `currentPlayer = P`, the rules engine walks through
phases in this fixed order:

1. **Ring Placement** (optional while one of your stacks can move or capture).
2. **Movement** (required if any legal move/capture exists). The move may
   itself be a capture.
3. **Capture / Chain Capture** (after a plain move, optional to start, from the
   landing position only; once a capture is made, you must continue while legal
   segments exist).
4. **Line Processing** (mandatory for every completed line of yours).
5. **Territory Processing** (claim any eligible regions you want).
6. **Forced Elimination** (only if you were blocked and changed nothing on the
   board this turn).
7. **Victory / Termination Check**.

### 3.1 Ring placement

- If you have rings in hand, you may place:
  - **1–3 rings** on an **empty** space, or
  - **1 ring** onto an existing stack, yours or anyone else's. Your ring goes on
    top, so you take control of that stack.
- An empty space means no stack, no marker and no collapsed territory.
- **You must place** if a legal placement exists and either:
  - you control no stacks (unless you choose to recover instead, Section 3.5), or
  - none of your stacks can move or capture.
- Placement is limited by:
  - Your **own‑colour ring supply** (`ringsPerPlayer` cap); this is a cap on
    your own rings that can be in play (on board + in hand).
  - Rings you still hold in hand.
  - Local per‑spot limits (max 3 onto empties, 1 onto stacks).
- **No‑dead‑placement rule**:
  - You may not place a stack that will have **no legal movement or capture**
    immediately after placement.
  - This matters because you must move that stack in the same turn.

### 3.2 Movement

After (or instead of) placing, you **move** a stack you control:

- **If you placed rings this turn, you must move (or capture with) the stack you
  placed them on.** Otherwise choose any stack where the top ring is your colour.
- Move it in a straight line:
  - Square: 8 directions (orthogonal + diagonal).
  - Hex: 6 hex directions.
- The **distance travelled**:
  - Must be at least the stack’s total height.
- You cannot:
  - Move through other stacks or collapsed spaces.
  - Land on collapsed spaces, or on another stack.
- **Passing over markers**:
  - An opponent's marker **flips** to your colour.
  - Your own marker **collapses** into your territory.
- **Landing on markers**:
  - You may land on any marker (yours or an opponent's).
  - When you do, the marker is removed and the top ring of your stack
    is immediately eliminated (credited to you).
- As you leave a space, you leave a **marker** of your colour behind.
- **Leaving a ring instead** (Skilled and Expert games on 8×8 and Hex8): a
  stack of two or more rings may leave its **top** or **bottom** ring there in
  place of the marker. In Skilled games only a jump may do this. The ring is a
  stack of its own for the player of its colour, and nobody can jump it again
  in the same turn ([details](STANDARD_RULES.md#leaving-a-ring-behind)).

### 3.3 Overtaking captures and capture chains

If your stack jumps over another stack and lands beyond it on a legal space,
that is an **overtaking capture**. It can be your move for the turn, or an
optional follow-up from the space where a plain move landed.

It is legal only if:

- Your stack's **cap height is at least the cap height** of the stack you jump.
  Total height does not matter for this test.
- You move in a straight line and jump exactly **one** stack, with no other
  stack and no collapsed space on the way.
- The whole distance, from start to landing, is at least your stack's **total
  height**.
- You land on an empty space or a marker beyond the stack.

The stack you jump may belong to anyone, **including you**. Markers you pass or
land on are treated as in Section 3.2. When you capture:

- You take one ring from the top of the overtaken stack, (or the ring if it is a single ring).
- You add this overtaken ring to the **bottom** of your overtaking stack, where
  it stays in play. Unless you landed on a marker, your stack is now one ring taller, so its next jump must be
  at least that long.

**Capture chains**:

- Once you perform an overtaking capture, you enter a capture chain phase.
- While there is **any legal capture segment** from your current landing
  position, you are **required** to keep capturing.
- However, when there are multiple possible capture directions, you may
  choose which legal segment to take next.
- You may:
  - Change direction;
  - Jump 180° back over previously visited stacks;
  - Capture multiple times from the same stack (as it changes each time).

The chain ends only when **no further legal capture segment** is available.

### 3.4 Forced elimination when blocked

You are **blocked** on your turn if you control at least one stack but have **no
legal placements**, **no legal movements**, and **no legal overtaking captures**
anywhere.

- You may still claim an eligible region, if there is one (Section 4.2). If you
  do, nothing more is required.
- Otherwise, at the end of your turn, you must perform a **forced elimination**:
  - You must eliminate the **entire cap** of **one** stack you control.
  - All those rings are removed from play and added to your **eliminated
    rings** total.
  - Your turn then ends, even if this frees one of your stacks to move.

Forced elimination ensures that as long as any stacks exist on the board,
**someone** always has a legal action: either movement/capture, placement, or
forced elimination.

### 3.5 Recovery action

> **Key Mechanic:** Recovery actions let you stay in the game even after losing all your stacks! Keep some of your rings buried in opponents' stacks as "survival insurance."

If you control **no stacks** but have **markers on the board** and **buried rings**
(your rings anywhere below the top of a stack), you may perform a **recovery action**.
The three rulesets of 8×8 and Hex8 differ here ([details](STANDARD_RULES.md#the-three-rulesets)). In **Simple** and
**Skilled** games you must also be unable to place a ring. **Skilled** and **Expert** games let you recover with
stacks too, once you have no rings left to place. Everywhere else, and in **Expert** games, rings in hand do not
matter: you may skip placement and take recovery instead:

1. **Slide** one of your markers to an adjacent destination:
   - **Empty cell** (normal recovery slide), or
   - **Adjacent stack** (stack-strike, only in fallback-class recovery).
2. The slide is legal if **either**:
   - **(a) Line formation:** Completes a line of **at least** `lineLength` of your markers (3 on 8×8 and Hex8 with 3–4 players, otherwise 4).
   - **(b) Fallback-class recovery:** If no line-forming slide exists, one of the following adjacent recovery actions is permitted:
     - **(b1) Fallback repositioning:** Slide to an adjacent empty cell (including slides that cause territory disconnection).
     - **(b2) Stack-strike:** Slide onto an adjacent stack; your marker is removed and the stack's top ring is eliminated and credited to you.
3. **Skip option:** You may skip recovery entirely to save your buried rings,
   but only when at least one legal recovery slide exists, and on 8×8 and Hex8 only
   if you can neither place nor move. With no legal slide
   there is nothing to skip: you record "no movement" instead.
4. **Line recovery (a):** Overlength lines follow standard Option 1 / Option 2 semantics:
   - **Option 1:** Collapse all markers; pay one buried ring extraction.
   - **Option 2:** Collapse exactly `lineLength` consecutive markers of your choice, including the one that just moved; pay nothing.
   - If the slide completes several lines at once, you choose which one to collapse.
5. **Fallback-class recovery (b):** Costs one buried ring extraction and does not trigger line processing. In stack-strike (b2), the marker is sacrificed and the attacked stack's top ring is also eliminated.
6. **Pay the cost** by extracting your bottommost ring from any stack containing your buried rings:
   - That ring is permanently eliminated (credited to you).
   - The stack shrinks by 1 and keeps its top ring, so it stays under the same control.
7. **Territory disconnection:** If your recovery slide (line or fallback) results in
   claimable **disconnected regions**, you may claim them by extracting additional buried rings
   (one per region, from stacks outside each region).

Recovery actions allow temporarily eliminated players to strike back from
apparent defeat, turning buried rings into a strategic resource.

---

## 4. Post‑Movement Processing: Lines and Territory

Once placement, movement, and any capture chains are finished, you then
handle the following **global effects** in this strict order:

1. Resolve **lines** (marker formations).
2. Resolve **territory / disconnected regions**.
3. Check victory / termination.

### 4.1 Lines – forming and collapsing lines of markers

A **line** is a straight contiguous run of your **markers** of at least
a certain length for the board:

- 8×8 and Hex8: **4+** markers (2-player) or **3+** markers (3–4 player).
- 19×19 and Hexagonal: **4+** markers in a row.

Collapsing your lines is **mandatory**. You process them one at a time in an
order **you choose**:

1. **Lines of exactly required length**:
   - Replace all markers in that line with **collapsed spaces** of your
     colour.
   - You must **eliminate one ring** from the top of any stack you control (including height-1 standalone rings). Any controlled stack is an eligible target.
   - **Exception for recovery actions:** When a line is formed via recovery, you pay one buried ring extraction instead.
   - **Edge case: no controlled stacks.** If you form a line but control no stacks (for example, because the move that formed the line landed on a marker, causing your top ring to be eliminated and control to pass to a buried opponent ring), the elimination cost is simply waived. You still gain the territory from the collapsed markers—you just don't pay any ring cost.

2. **Overlength lines** :
   - If you form a line longer than the minimum required length, you choose between:
     - **Option 1 (full reward)**:
       - Collapse the **entire line** to your territory.
       - Eliminate **one ring** from the top of any stack you control (same rules as exact-length lines). If you have no controlled stacks, the elimination is waived as above.
       - **Exception for recovery actions:** When a line is formed via recovery, you pay one buried ring extraction instead.
     - **Option 2 (minimum collapse)**:
       - Collapse **exactly lineLength** consecutive markers of your choice
         within the line to your territory.
       - **No rings are eliminated**.
     - The free option is your reward for building a longer line.

After each line is processed, lines may still remain; you repeat until there are no more eligible lines.

### 4.2 Territory – disconnected regions

After lines, inspect the board for **disconnected regions**:

- Intuitively: areas cut off from other areas by markers of a specific color and collapsed spaces so
  that they cannot be reached by standard adjacency from outside.
- Spaces are connected **orthogonally** (4 neighbours) on square boards and to all 6 neighbours on hex boards. A diagonal gap in a border on a square board is therefore still closed.
- The border is made of board edges, collapsed spaces of any colour, and markers of **one** colour. That colour may be any player's, not only yours. A border that needs markers of two colours does not count.
- **Stacks are never part of a border.** A stack belongs to the region it stands in.
- Several disconnected regions can exist at the same time, and they can overlap when their borders use different marker colours.

You can only process a disconnected region if you can afford self elimination for it. A region is eligible for processing when it lacks representation from at least one active player (meaning at least one player with rings on the board controls no stack in that region). A player whose only rings are buried counts as active but controls nothing, so they are missing from every region. **Empty regions** (containing no stacks at all, only empty cells and/or markers) automatically lack representation from all players and are thus fully eligible for processing.

**With three or four players, on every board except the large hexagon,** you
can claim a region only if **at most one player** has stacks in it (RR-CANON-R147).
Classic games do not have this limit.

When you process a disconnected region:

1. **Eliminate all stacks inside the region**:
   - Every ring in those stacks, for all colours, is removed from the board.
   - These eliminations are credited to the **acting player** (the one whose
     turn it is).
   - For empty regions (no stacks), this step eliminates zero rings, but processing is still valid.

2. **Collapse the region**:
   - All spaces inside become **collapsed territory** for the acting player.
   - The border markers that touch the region side-on (orthogonally on square boards, any of the 6 neighbours on hex boards) also become your territory. Markers that touch the region only diagonally (such as the corners of a square ring of markers), markers further along a marker chain, and markers of other colours stay as they are.

3. **Mandatory self‑elimination**:
   - You must still have at least one stack cap **outside** the processed region under your control. In Simple games and on the large boards you need **two**, so that one stack is left after paying (**keep a stack**). In Skilled games your last stack may pay, but you may claim only if you controlled a stack when your turn began. In Expert games that condition falls away while one player is far ahead, and the option **sudden death** of the large boards always allows it. Then you must eliminate the **entire cap** (all consecutive top rings of your colour) from one of your controlled stacks outside the processed region.
   - **All controlled stacks outside the region are eligible** for cap elimination, including:
     - **(a) Mixed-colour stacks** with rings of other colours buried beneath your cap,
     - **(b) Single-colour stacks of height > 1** consisting entirely of your rings, AND
     - **(c) Height-1 standalone rings** (your single ring is the entire cap and is eliminated).
   - This is consistent with RR-CANON-R022/R145: any controlled stack is an eligible target.
   - **Exception for recovery actions:** When territory processing is triggered by a recovery action, the self-elimination cost is one buried ring extraction per region, not an entire cap.
   - These rings are also credited to you as eliminated rings counting toward victory.

4. **Repeat**:
   - New disconnected regions may appear after each collapse.
   - You may process **any subset** of eligible regions, one at a time, in any order you choose. You can stop early; any remaining eligible regions stay on the board.

Territory processing is often where massive swings in eliminated‑ring totals
and territory counts come from.

---

## 5. Victory Conditions – How You Win

RingRift has three main victory conditions plus a stalemate resolution. In
normal play, exactly one of these will apply first.

### 5.1 Points Victory

When your turn ends you score **the rings you eliminated in it times the stacks
you control**. Three rings and four stacks score 12. Without a stack you score
nothing. You win when your points reach the target:

- 8×8: **36 / 60 / 72** (2p, Simple / Skilled / Expert), **30 / 42 / 54** (3p), **24 / 36 / 48** (4p).
- Hex8: **60 / 96 / 120** (2p), **27 / 48 / 60** (3p), **30 / 48 / 60** (4p).
- 19×19: **192** (2p), **144** (3p), **108** (4p).
- Hexagonal: **720** (2p), **360** (3p), **240** (4p).

[STANDARD_RULES.md](STANDARD_RULES.md) says how sure each target is.

**Classic games** have no points. You win by eliminating a number of rings equal to
two thirds of your starting rings plus one third of your opponents' combined
starting rings: 18 / 24 / 30 on 8×8 and Hex8 (with 18 rings each), 72 / 96 / 120
on 19×19 and 96 / 128 / 160 on Hexagonal, for 2 / 3 / 4 players.

In both, the rings that count are:

- Rings you eliminate from:
  - Line costs,
  - Collapsing disconnected regions (all rings inside are credited to you),
  - Territory self‑elimination,
  - Landing on a marker (the top ring of your stack),
  - Forced elimination when blocked (in a classic game; it scores no points),
  - Recovery (the buried ring you pay, and the ring a stack-strike removes).

Your own rings count for you when you eliminate them, including every ring you
pay as a cost. That is a deliberate trade-off: paying weakens you on the board
but scores. If an opponent eliminates your rings, they
count for that opponent.

These do **not** count:

- Rings still on the board (even if buried in your stacks),
- Rings captured by overtaking but not eliminated.

Because only the acting player's score can increase on their turn and the game
ends at the end of the turn on which the target is reached,
**no two players can meet this condition simultaneously**.

### 5.2 Territory Victory

With two players you win when you own **at least half of the board** and more than
your opponent. With three or four it does not matter what the others hold
(RR-CANON-R064); on 8×8 and Hex8 you need 3/8 and 3/10 of the board. In spaces:

- 8×8 (64 spaces): 32 (2p), 24 (3p), 20 (4p)
- Hex8 (61 spaces): 31 (2p), 23 (3p), 19 (4p)
- 19×19 (361 spaces): 181 (2p), 136 (3p), 109 (4p)
- Hexagonal (469 spaces): 235 (2p), 149 (3p), 141 (4p)

Only the player on turn gains spaces and the game ends at once, so only one
player can reach this at a time.

**Classic games** need two things: at least floor(totalSpaces / numPlayers) + 1
spaces, and more than all opponents together. With two players that is the same.

### 5.3 Last Player Standing (LPS)

Last Player Standing is a third victory condition that depends on
**who can still really act** near the end of the game.

#### 5.3.1 Real actions (for LPS)

On your own turn, you have a **real action** if, at the start of your action,
you have at least one of:

- A legal ring **placement**.
- A legal non‑capture **movement**.
- A legal **overtaking capture**.

Having **only forced elimination** available **does not** count as having a
real action for LPS purposes.

Recovery actions also **do not** count as real actions for LPS purposes.

#### 5.3.2 Formal LPS condition

Player P wins by Last Player Standing if all of the following hold:

1. **Round 1:** Over one complete round of turns (each non‑eliminated
   player taking exactly one turn in order):
   - On P's turn in that round, P has **at least one real action** available.
   - On every other player's turns that round, those players have **no real
     actions** at the start of their turn (they may have only forced
     eliminations or no actions at all).

2. **Round 2:** After the first round completes (including all
   post-movement processing), on the following round:
   - P remains the **only player** who has any legal real action available
     at the start of their turn.

3. **Round 3:** After the second round completes (including all
   post-movement processing), on the following round:
   - P remains the **only player** who has any legal real action available
     at the start of their turn.

4. **Victory declared:** Victory is checked at the start of P's next turn
   after the third round completes (including all post-movement processing),
   once every other player has had a turn since P last acted. If P still has
   a real action available and no other player with material has one, P is
   declared the winner by Last Player Standing. This applies regardless of
   relative territory or rings eliminated. Checking at P's next turn, not at
   the end of the round, gives every other player a turn after P's final
   action, so an opponent whom that action re-enabled can show it.

A real action counts when it is **available**, whether or not P takes it:
LPS asks who can still play. For example, a recovery-eligible player who
could place but chooses to skip placement and recover still counts as able
to play.

#### 5.3.3 Temporarily inactive players and recovery

Some players may still have rings on the board but be **temporarily inactive**
for LPS purposes:

- They control no stacks and have no legal placements (no rings in hand, or
  every placement would be illegal), or
- They do control stacks but have **no** legal placements, no legal non‑capture
  moves, and no legal overtaking captures, so their only possible turn action
  is forced elimination.

These players do **not** count as having real actions during their turns, but
their rings may still be buried in mixed‑colour stacks and can become active
again later.

A temporarily inactive player can return to full activity if they regain a real
action, for example:

- Gaining control of a multi‑colour stack when its top ring becomes their
  colour; or
- Reducing the height of a stack they control so that it can move again.

If any temporarily inactive player regains a real action before **all three
rounds** in the LPS condition have been completed, the LPS condition is
not met and must be re‑established over fresh rounds.

**With three or four players** LPS counts the real moves that are **played**
(not in classic games). You win at the start of your turn if you made one on
each of your last three turns, nobody else has made one since the first of
them, and you can make another. Placing one ring on an empty space and losing
it on a marker is not a real move, unless the turn also forms a line or claims
a region. See the end of 5.4.

### 5.4 Global stalemate and tiebreakers

If no victory by rings, territory, or LPS has triggered, but the game reaches
a state where **no one can act at all**, it ends in a **global stalemate**
and tiebreakers pick the winner.

Global stalemate occurs when:

- For every player:
  - No legal placements,
  - No legal non‑capture moves,
  - No legal captures,
  - No legal forced elimination.
- In practice this means:
  - There are no stacks left on the board, and
  - There are no legal placements (for example because ring supplies are
    exhausted or placements would be illegal everywhere).

When this happens:

1. **Rings in hand** are converted into **eliminated rings** for their
   owners.

2. The **winner** is determined by the following ordered tiebreakers:
   1. Most collapsed spaces (territory).
   2. If tied: most eliminated rings (including hand‑to‑eliminated
      conversion). This rewards holding rings back.
   3. If still tied: most markers on the board.
   4. If still tied: the tied player who most recently completed a turn action
      (placement, movement, capture, recovery slide, line or territory
      processing, or ring elimination; no-action moves and skips do not count).

The game also ends after a full round in which
nobody makes a real move, with the same tiebreakers (RR-CANON-R174). If you
place one ring on an empty space and lose it on a marker, without forming a
line or claiming a region, that turn counts toward this ending **only if you
had no real move**. If you had one, the count starts again. It also starts
again after a forced elimination. Classic games do not have
this ending.

This ensures that even in a stalemate, there is a **single, well‑defined
winner**.

### 5.5 Final player rankings

After the game ends, all players are ranked from 1st to Nth place.

#### 5.5.1 Temporary vs permanent elimination

During the game, players can lose the ability to act in two different ways:

- **Temporarily eliminated**: A player who has no stacks on the board, no
  rings in hand, but still has rings **buried** in mixed‑colour stacks
  controlled by others. These players may regain activity if their buried
  rings surface later.

- **Permanently eliminated**: A player with **zero rings anywhere** in the
  game—none controlled, none buried, none in hand. This is irreversible.

The distinction matters for ranking: **only permanently eliminated players**
have an elimination turn, the turn on which they reach zero rings. Temporarily
eliminated players remain "in contention" until they either recover or the
game ends.

#### 5.5.2 Ranking algorithm

1. **Winner**: The player who triggered the victory condition (ring
   elimination, territory, or LPS) is ranked 1st. In stalemate, the
   tiebreaker winner is 1st. If everyone else left, the player who stayed
   is 1st.

2. **Remaining players**: All other players who did not leave the game are
   ranked by the following tiebreakers (in order):
   1. More collapsed spaces (territory).
   2. More eliminated rings credited.
   3. More markers on the board.
   4. Later permanent elimination turn (never eliminated beats any turn).

3. **Players who left**: Anyone who resigned, ran out of time or was removed
   comes below everyone else, whatever they had on the board. If several
   players left, the first to leave is last.

Players with identical values across all four share the same rank
(for example 1‑2‑2‑4). Only first place is never shared.

### 5.6 When a player leaves

A player leaves by resigning, by running out of time, or by being removed, for
example after staying disconnected.

In an online game a missing player is removed only while a human opponent is
connected; computer players do not count. If all the people are missing, the
game stays open and the clock keeps running, so the player to move can still
lose on time.

- **Two players:** the other player wins at once.
- **Three or four players:** the others play on.
  1. If it is the leaver's turn, they leave at once. If it is someone else's
     turn, that turn is finished first.
  2. All the leaver's rings come off the board and out of their hand, also the
     ones buried in other stacks. Nobody scores them. Whoever now has the top
     ring of a stack controls it.
  3. The leaver's markers and territory stay where they are. The targets for
     winning do not change.
  4. The leaver cannot win any more, and ends below everyone who stayed
     (Section 5.5.2).
  5. The three rounds for last player standing (Section 5.3) start again.

If only one player has not left, that player wins at once. A player who lost
all their rings but did not leave still counts as having stayed.

---

## 6. Progress and Guaranteed Termination (Intuition Only)

Internally, the rules are justified by a simple monotone progress measure:

- Let **M** = number of markers on the board.
- Let **C** = number of collapsed spaces.
- Let **E** = total eliminated rings.
- Define `S = M + C + E`.

Key facts:

- Every move or capture increases `S`: it leaves a marker behind, and landing
  on a marker trades that marker for an eliminated ring.
- Placement uses up rings in hand, which are never refilled.
- Collapses and territory keep `M + C` non‑decreasing.
- Eliminations never decrease.
- Forced elimination always increases `E`.

The total possible amount of progress is bounded by:

`S ≤ 2·(boardSpaces) + (totalRings)`.

(A free recovery line leaves `S` unchanged but still adds territory, which is
also limited.) So there can only be **finitely many** real actions in any game.
Eventually:

- Someone hits a ring‑elimination or territory threshold, or
- The LPS condition is satisfied, or
- No one can act at all and the stalemate tiebreakers apply.

In all cases, the game ends in **finite time** with a single winner.
