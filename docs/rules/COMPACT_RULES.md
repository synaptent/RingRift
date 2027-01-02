# RingRift Compact Rules (Engine / AI Implementation Spec)

> **Version:** 1.0 | **Last Updated:** 2026-12-23 | **Spec Alignment:** RR-CANON v1.0

**Purpose:** This document is a compact, implementation‑oriented specification of the RingRift rules. It is designed for engine/AI authors, not for teaching humans. It encodes the _minimum complete_ rule set needed to implement a correct engine for all supported versions.

- Full, narrative rules: `docs/rules/COMPLETE_RULES.md`
- This file: focuses on **state**, **version parameters**, and **transition rules**.
- Omitted here (see Complete Rules for these): flavour prose, extended strategy notes, FAQ-style walkthroughs, and long-form examples. If texts differ, `RULES_CANONICAL_SPEC.md` wins, then this file, then the Complete Rules.

---

## 1. Version Parameters & Board Model

### 1.1 Supported board types

`BoardType ∈ { square8, square19, hex8, hexagonal }`, and `square10` as a tested option on the practice board ([STANDARD_RULES.md](STANDARD_RULES.md#a-tested-option-the-10x10-board))

For each board type, define a static configuration:

| BoardType | size | totalSpaces | ringsPerPlayer | lineLength       | movementAdjacency | lineAdjacency | territoryAdjacency  | boardGeometry   |
| --------- | ---- | ----------- | -------------- | ---------------- | ----------------- | ------------- | ------------------- | --------------- |
| square8   | 8    | 64          | 18             | 4 (2p), 3 (3–4p) | Moore (8-dir)     | Moore         | Von Neumann (4-dir) | orthogonal grid |
| square10  | 10   | 100         | 36             | 4                | Moore             | Moore         | Von Neumann         | orthogonal grid |
| square19  | 19   | 361         | 72             | 4                | Moore             | Moore         | Von Neumann         | orthogonal grid |
| hex8      | 9    | 61          | 18             | 4 (2p), 3 (3–4p) | Hex (6-dir)       | Hex           | Hex                 | hex coordinates |
| hexagonal | 25   | 469         | 96             | 4                | Hex (6-dir)       | Hex           | Hex                 | hex coordinates |

`ringsPerPlayer` here is the number of a classic game. A standard game on square8 or hex8 uses 24, with any number of players (RR-CANON-R020), and stores that in `rulesOptions.ringsPerPlayer`.

- **Ring supply semantics:** For each player P, `ringsPerPlayer` is the maximum number of rings of P's own colour that may ever be in play: all of P's rings currently on the board in any stack (regardless of which player controls those stacks) plus all of P's rings in hand must never exceed this value. Rings of other colours that P has captured and that are buried in stacks P controls do **not** count against P's `ringsPerPlayer` cap; they remain, by colour, part of the original owner's supply for conservation and victory accounting.
  - Quick supply check: `ringsInHand[P] + ringsOfColorOnBoard[P] + eliminatedRingsOfColor[P] = ringsPerPlayer`. Here `eliminatedRingsOfColor[P]` counts rings **of P's colour** that anyone has eliminated. It is not `eliminatedRings[P]`, the score, which counts rings of any colour that **P** eliminated.

- **Coordinates**:
  - Square boards: integer `(x, y)` in `[0, size-1] × [0, size-1]`.
  - Hex board: cube coordinates `(x, y, z)` with `x + y + z = 0` and `max(|x|,|y|,|z|) ≤ radius`, where `radius = (size - 1) / 2` (so `size = 2 * radius + 1`).

- **2-player pie rule (swap sides, RR-CANON-R180):** Optional and off by default. In 2-player games only, after Player 1's first full turn, Player 2 may choose a one-time `swap_sides` at the start of their first turn. The two people exchange colours; the board and all counts stay with their colour. The second colour is still to move and now belongs to the person who made the opening move.

### 1.2 Adjacency relations

You must implement three adjacency notions, driven by config:

- **Movement & capture directions**
  - `movementAdjacency`:
    - Moore for square8/square10/square19: 8 directions (orthogonal + diagonal).
    - Hex for hex8/hexagonal: 6 cube directions.

- **Line adjacency**
  - Same as movement adjacency for each board type.

- **Territory adjacency**
  - square8/square10/square19: Von Neumann (4 orthogonals).
  - hex8/hexagonal: same 6 hex directions as movement.

You must also support **straight-line rays** along these directions for movement, capture, and line-detection.

### 1.3 Quick mini-scenarios (implementation sanity checks)

- **Chain capture continuation:** After an initial capture spawns multiple follow-ups, enter `chain_capture` and require continuation until no capture remains. Legal options must be enumerated explicitly; there is no free skip.
- **Territory disconnection:** After line resolution, recompute regions using board-type adjacency; any physically+color-disconnected region that the moving player chooses to process collapses (subject to the self-elimination prerequisite). All rings eliminated inside the processed region are credited to the moving player, regardless of original ownership or control.
- **Forced elimination entry:** Only enter `forced_elimination` when the current player controls ≥1 stack, had zero legal placements/movements/captures, and changed nothing on the board in line or territory processing. Record the FE move explicitly; never apply FE silently during territory exit.

### 1.4 Core state

At minimum, your engine must maintain:

- **BoardState**:
  - `stacks: Map<PosKey, RingStack>`
    - `RingStack = { position: Position; rings: PlayerId[]; stackHeight: number; capHeight: number; controllingPlayer: PlayerId }`
    - `rings` are top first in TypeScript and shared replay JSON, bottom first in Python and raw AI service payloads. Reverse once at the boundary. The top ring determines `controllingPlayer`.
  - `markers: Map<PosKey, MarkerInfo>`
    - `MarkerInfo = { player: PlayerId; position: Position; type: 'regular' }`
  - `collapsedSpaces: Map<PosKey, PlayerId>`
  - `territories: Map<RegionId, Territory>` (optional cache; engine can recompute)
  - `formedLines: LineInfo[]` (optional cache)
  - `eliminatedRings: { [player: PlayerId]: number }`
  - `size: number`
  - `type: BoardType`

- **GameState**:
  - `boardType: BoardType`
  - `board: BoardState`
  - `players: Player[]` with per-player fields including:
    - `ringsInHand: number`
    - `eliminatedRings: number`
    - `territorySpaces: number`
  - `currentPhase: GamePhase ∈ { ring_placement, movement, capture, chain_capture, line_processing, territory_processing, forced_elimination, game_over }`
  - `currentPlayer: PlayerId`
  - `moveHistory: Move[]`
  - Victory metadata:
    - `totalRingsInPlay` (initial total over all players, board type)
    - `totalRingsEliminated`
    - `rulesOptions.scoring`, `rulesOptions.pointsTarget` and `turnPoints` in standard games (RR-CANON-R063)
    - `victoryThreshold`, which decides classic games = round(ringsPerPlayer × (2/3 + 1/3 × (numPlayers - 1)))
    - `territoryVictoryMinimum` = floor(totalSpaces / numPlayers) + 1
    - `territoryVictoryThreshold` = floor(totalSpaces/2) + 1 _(legacy, kept for backward compat)_

- **Stacks, cap height, control**
  - `stackHeight = rings.length`
  - `controllingPlayer = rings[top]`
  - `capHeight = number of consecutive rings from the top that equal controllingPlayer`.
  - **Single-ring elimination (for line processing):** When rules require eliminating "one ring" for line processing, remove the top ring from any controlled stack (including height-1 standalone rings). Any controlled stack is an eligible target.
  - **Entire cap elimination (for territory processing):** When territory processing requires eliminating the "entire cap" or "stack cap", eliminate all `capHeight` rings from the top. **All controlled stacks outside the region are eligible**, including multicolour stacks, single-colour stacks of height > 1, and height-1 standalone rings. For mixed-color stacks, this exposes buried rings of other colors. For single-color stacks (any height), this eliminates all rings (removing the stack).
  - **Entire cap elimination (for forced elimination):** When forced elimination occurs (player had no valid actions but still controls stacks), eliminate all `capHeight` rings from the top of **any** controlled stack—**including height-1 standalone rings**. All controlled stacks are eligible targets for forced elimination.

You must maintain `capHeight` and `stackHeight` correctly after **placement**, **movement**, **overtaking**, and **elimination**.

---

## 2. Turn & Phase Structure

Each turn of `currentPlayer` is a deterministic state machine:

1. **Optional / conditional ring_placement**
2. **Mandatory movement** (if any legal movement or capture exists)
3. **Optional start of overtaking capture**, followed by **mandatory chain continuation** while legal
4. **Line processing** (zero or more lines)
5. **Territory disconnection processing** (zero or more regions)
6. **Forced elimination**, only if the player was blocked and changed nothing on the board this turn (Section 2.3)
7. **Victory/termination check**
8. Advance `currentPlayer` to the next player. All players always start their turn in `ring_placement` phase. Players with `ringsInHand == 0` emit `no_placement_action` and proceed to `movement`.

### 2.1 Ring placement legality

Let `P` be `currentPlayer`.

- Placement is **mandatory** if `P.ringsInHand > 0`, a legal placement exists, and either:
  - `P` controls **no stacks on the board** (exception: a recovery-eligible `P` may `skip_placement`, whether or not a slide is legal, Section 2.4), or
  - `P` has stacks on the board but **no legal movement or capture** is available from any stack.
- Placement is **optional** (may be skipped) if: `P.ringsInHand > 0` and `P` controls at least one stack with legal movement/capture.
- Placement is **forbidden** if: `P.ringsInHand == 0`.

Placement options (if allowed):

1. **On empty space**:
   - Choose a non-collapsed, empty cell.
   - Place **1–3 rings** forming a new stack, subject to:
     - You cannot exceed `ringsInHand`, and
     - After placement, the total number of rings of your colour that are in play (on the board in any stack, regardless of controlling player, plus in your hand) must not exceed the `boardConfig.ringsPerPlayer` own-colour supply cap for this board type. Captured opponent-colour rings in stacks you control do **not** count against this limit.
   - **Legality constraint (no-dead-placement):** After placement, there must exist at least one legal non-capture or capture move for this exact stack according to movement/capture rules. If not, this placement is illegal.

2. **On existing stack (any owner)**:
   - Choose a non-collapsed cell with a stack.
   - Place **exactly one ring** of `P` on top of that stack (**never more than one ring per placement action**).
   - New controllingPlayer becomes `P`.
   - **Legality constraint (no-dead-placement):** After this placement, that stack must have at least one legal move/capture.

> **Note:** Multi-ring placement is only ever allowed on **empty** spaces. When placing onto an existing stack, you may place at most **one** ring per placement action.

If `P` has rings in hand but no legal placement exists, the player records `no_placement_action` (forced no-op) and proceeds to movement / forced-elimination logic as below.

> **Important (ringsInHand == 0 scenario):** When placement is **forbidden** because `P.ringsInHand == 0`, the player still **enters `ring_placement`** at the start of their turn and records an explicit `no_placement_action` (forced no-op), then transitions to the **movement** phase to enumerate movement/capture (or later forced elimination if blocked). The `skip_placement` move type is only valid when `ringsInHand > 0` and a player voluntarily forgoes a legal placement.

### 2.2 Movement phase (required when possible)

After placement step, define the set of **controlled stacks** `S = { stacks where controllingPlayer = P }`.

- If `S` is empty:
  - If you are **recovery-eligible** (you have markers on the board AND at least one buried ring), you may perform a **recovery action** (Section 2.4) instead of a normal movement. Recovery eligibility is independent of rings in hand; a player with rings may reach recovery by voluntarily skipping placement (`skip_placement`).
  - Otherwise, you have no movement/capture actions; record `no_movement_action`, proceed to post‑movement processing (likely with no actions), then your turn ends and play passes to the next player.
- Otherwise (`S` non‑empty), compute all legal movement/capture moves from stacks in `S` (Section 3 & 4).
  - If **no legal moves or captures** existed before placement but a legal placement did, placement was mandatory (Section 2.1), and the no‑dead‑placement rule guarantees that the placed stack can move.
  - If **no legal moves/captures** and **no legal placements** exist, you are **blocked with stacks** and must go to forced elimination (Section 2.3).
  - If ≥1 legal move/capture exists:
    - Movement is **mandatory**.
    - If a placement occurred this turn, you **must move that specific stack**.
    - Otherwise, you may choose any controlled stack with a legal move/capture.

Movement may be **non-capturing** or an **overtaking capture** as its first segment.

### 2.3 Forced elimination when blocked

- If:
  - `P` controls at least one stack **on the board**, AND
  - There was **no legal placement, movement, or overtaking capture** for `P` this turn (taking the no‑dead‑placement rule into account), AND
  - `P` changed nothing on the board in line or territory processing (a blocked player may still claim a region; if they do, no forced elimination follows),
- Then, after territory processing, `P` must **eliminate one entire cap** from any one stack they control:
  - Remove the top `capHeight` rings from that stack.
  - Update `board.stacks` and `eliminatedRings` counters.
  - If that stack becomes empty, remove it.

`P`'s turn then ends, whatever the elimination opened up.

**Control-flip edge case:** If `P`'s only control over a stack was a cap of height 1 (a single ring of `P`'s colour on top of opponent rings), forced elimination removes that cap and flips stack control to the opponent. If this causes `P` to have **zero controlled stacks** and **zero rings in hand**, `P` becomes "temporarily inactive" (per Section 7.3) immediately. Temporarily inactive players are **not** skipped during turn rotation; only **permanently eliminated** players are removed from rotation.

However, as long as any stacks remain on the board, it is never legal for the game to remain in an `active` state with the current player having no legal action. In any situation where **no player** has any legal placement, movement, or capture but at least one stack still exists on the board, the controlling player of some stack on their turn must satisfy the condition above and perform a forced elimination. Successive forced eliminations continue (possibly cycling through multiple players) until **no stacks remain**; only then can the game reach a structurally terminal state that is resolved by the stalemate rules in Section 7.4.

### 2.4 Recovery action

A player who controls **zero stacks**, has **at least one marker**, and has **at least one buried ring** (their ring at a non-top position in some stack) may perform a recovery action during the movement phase. Recovery eligibility is independent of rings in hand, unless the game has `rulesOptions.recovery` (RR-CANON-R110), as every new game on square8 and hex8 does: Simple and Skilled players must also be unable to place a ring, Skilled and Expert players may recover with stacks once their hand is empty, and nobody may pass while they can place or move. Otherwise, even if you have rings in hand, you may skip placement and take recovery instead:

1. **Marker slide:** Select one of your markers and slide it to an adjacent destination:
   - **Empty cell** (no stack, no marker, not collapsed): normal recovery slide.
   - **Adjacent stack** (stack-strike, RR-CANON-R112(b2)): only in fallback-class recovery; the marker is sacrificed and does not occupy the destination.
2. **Success criteria:** Legal if **either**:
   - **(a) Line formation:** Completes a line of **at least** `lineLength` consecutive markers of your colour. The line must be uninterrupted—collapsed spaces, opponent markers, or stacks break the line and segments on either side do not count toward the length requirement.
   - **(b) Fallback-class recovery:** If no line-forming slide exists anywhere on the board for you, one of the following adjacent recovery actions is permitted:
     - **(b1) Fallback repositioning:** Slide to an adjacent empty cell (including slides that cause territory disconnection).
     - **(b2) Stack-strike:** Slide onto an adjacent stack, sacrificing the marker to eliminate that stack's top ring (credited to you).
3. **Skip option:** If a recovery slide is legal, you may skip recovery entirely, preserving buried rings for later. With no legal slide you record `no_movement_action` instead.
4. **Line recovery (condition a):** If the line exceeds `lineLength`:
   - **Option 1:** Collapse all markers and pay self-elimination (one buried ring extraction).
   - **Option 2:** Collapse exactly `lineLength` consecutive markers of your choice **without** paying self-elimination. They must include the marker that just moved.
   - **Several lines at once:** If the slide completes two or more lines, choose which one to collapse, whatever their lengths (as in Section 5.2). An exact-length line costs one buried ring; Options 1 and 2 apply to a longer one. Only the chosen line collapses.
5. **Fallback recovery (condition b):** Costs one buried ring extraction, no line processing (but it may still trigger territory processing if it disconnects regions).
6. **Buried ring extraction:** Extract your bottommost ring from any stack containing your buried rings:
   - Ring is permanently eliminated (credited to you).
   - Stack height decreases by 1. The top ring, and so control, does not change, unless a stack-strike has just exposed the ring being paid.
   - The stack that pays must already hold one of your buried rings before the slide. In a stack-strike the struck ring comes off first, then the payment.
7. **Cascade processing (territory disconnection):** If the recovery slide (line or fallback) results in disconnected territory regions, process normally. Each territory's self-elimination cost requires extracting another buried ring from a stack **outside** that region. If no buried rings remain outside claimable regions, those territories cannot be claimed.

Move types: `recovery_slide` (with `recoveryMode: 'line' | 'fallback' | 'stack_strike'`), `skip_recovery` (only when a slide is legal; otherwise `no_movement_action`).

---

## 3. Non-Capture Movement

### 3.1 Path and distance

Given a stack at `from` with `height = H` (stackHeight):

- Possible directions: movement directions per `movementAdjacency` for the board.
- A path is a sequence of positions along a straight line in one of these directions:
  - `from = p0, p1, p2, ..., pk`.

**Distance** for movement is the number of steps `d = k`.

**Legal path constraints** for non-capture movement:

1. `d ≥ H` (must move at least stack height).
2. All intermediate cells `p1..pk-1` must:
   - Not be collapsed spaces.
   - Not contain any stack (`board.stacks[pos] == undefined`).
   - May contain markers (any color).
3. Landing cell `pk` must:
   - Not be a collapsed space.
   - Not contain any stack.
   - May contain any marker (own or opponent). Landing on any marker is legal but costs the top ring of the moving stack (see Section 3.2).

### 3.2 Marker interaction (movement)

When moving along the path:

- At departure `from`: leave a marker of `P` (`MarkerInfo` of type `'regular'`). With `rulesOptions.leaveRing` a stack of two or more rings may leave its top or bottom ring there instead ([STANDARD_RULES](STANDARD_RULES.md#leaving-a-ring-behind)).
- For each intermediate cell `pi` with a marker:
  - If marker belongs to opponent `Q ≠ P`: **flip** it to `P`.
  - If marker belongs to `P`: **collapse** it to `collapsedSpaces[pos] = P` and remove marker.
- At landing cell `pk`:
  - If there is any marker (own or opponent), **remove** it (do not collapse); then place the stack and immediately eliminate its top ring, crediting it to `P` for victory-condition purposes. Control passes to the new top ring's owner; a one-ring stack is removed.

You are **not required** to stop at the first legal landing after markers; any landing `pk` satisfying distance and landing conditions is allowed.

---

## 4. Overtaking Capture Movement

### 4.1 Single capture segment

A single overtaking capture segment is defined by `(from, target, landing)`:

- `from`: current stack position with controllingPlayer `P`, height `H`, capHeight `CH`.
- `target`: position of a stack to be overtaken.
- `landing`: empty cell or any marker (own or opponent) beyond `target`. Landing on a marker removes it and immediately eliminates the top ring of the moving stack's cap (credited to the mover).

**Validation requirements**:

1. **Stacks/players**:
   - `from` contains a stack controlled by `P`.
   - `target` contains a stack `T` (any owner) with capHeight `CH_T`.
   - `CH ≥ CH_T`.
   - `T.controllingPlayer` may be `P` or opponent; capturing own stack is allowed.

2. **Geometry**:
   - `from`, `target`, `landing` lie on the same straight line direction allowed by `movementAdjacency`.
   - For hex, use cube-coordinate straight lines; for square, orthogonal or diagonal only.

3. **Path constraints**:
   - On `from → target` (excluding endpoints): no collapsed spaces, no stacks.
   - On `target → landing` (excluding endpoints): no collapsed spaces, no stacks.

4. **Distance constraints**:

- Let `segmentDistance = distance(from, landing)` (Chebyshev/king-move distance on square boards, cube distance on hex).
- `segmentDistance ≥ H`.
- `landing` must be strictly further from `from` than `target` is (i.e. beyond the target in same direction).

5. **Landing cell**:
   - Not a collapsed space.
   - Does not contain a stack.
   - May contain any marker (own or opponent). Landing on a marker costs the top ring of the capturing stack (see Section 4.2).

6. **Markers on path**:
   - Process as in non-capture movement:
     - flip opponent markers to `P`;
     - collapse `P` markers on intermediate cells;
     - if landing on any marker, remove it and eliminate the top ring of the attacking stack's cap.

If all conditions hold, the segment is legal.

### 4.2 Applying a capture segment

When a legal `(from, target, landing)` is executed:

1. Process markers along path as in movement (flip opponent markers, collapse own markers on intermediate cells).
2. Move the attacking stack from `from` to `landing` (update stacks map; `from` becomes empty).
3. Pop the **top ring** from the `target` stack and append it to the **bottom** of the attacking stack's `rings` array.
4. Recompute `stackHeight` and `capHeight` for the updated stack.
5. If the `target` stack becomes empty, remove it.
6. If landing on any marker (own or opponent), remove the marker and eliminate the top ring of the attacking stack. If that hands the stack to another player, `P` can no longer capture with it and the chain ends.

Capturing from your own stack is allowed; the ring changes vertical position but remains in play.

### 4.3 Chain overtaking rule (mandatory continuation)

Once any overtaking segment is performed in a turn:

- **Chain capturing is mandatory** as long as there exists at least one legal capture segment starting from the current stack position.
- At each step:
  - Generate all legal capture segments from current position.
  - If none exist → chain ends.
  - If one or more exist → **you must choose one** and execute it.
- You may choose a segment that leads to a state with **no further captures**, thereby ending the chain, even if other choices would allow more captures.
- Chains may:
  - Change direction between segments.
  - 180° reverse over previously captured stacks.
  - Recapture from the same target multiple times (as long as it still has rings and path constraints remain satisfied).

---

## 5. Lines & Graduated Line Rewards

### 5.1 Line detection

A **line** is a maximal sequence of positions `[p0, p1, ..., pk]` with all:

- Containing **markers** (not stacks) of the **same player** `P`;
- Consecutive along a single line-adjacency axis (Moore for square, 3 axes for hex);
- Not interrupted by empty cells, stacks, or collapsed spaces.

A line is **eligible** if `length ≥ lineLength` for the board type.

### 5.2 Line processing order

After a turn’s movement/captures:

1. Enumerate all eligible lines.
2. While any eligible line remains:
   - The moving player chooses **one** line to process next.
   - Apply collapse/elimination for that line (below).
   - Recompute lines (since collapses may break others).

### 5.3 Collapse & elimination logic

Let `L` be a chosen line of `len = |L|`, belonging to player `P`, with `requiredLen = lineLength` (3 or 4, depending on board type).

Two cases:

1. **Exact length: `len == requiredLen`**
   - Collapse **all markers in L** to `collapsedSpaces[pos] = P` and remove markers.
   - `P` must **eliminate one ring** from the top of any stack `P` controls (including height-1 standalone rings). Any controlled stack is an eligible target.
   - The eliminated ring updates `eliminatedRings` counters and victory totals.
   - **Edge case: no controlled stacks.** If `P` controls zero stacks at line processing time (e.g., the move that formed the line landed on a marker, eliminating `P`'s top ring and causing control to pass to a buried opponent ring), the elimination cost is waived. The line is still collapsed to territory; only the ring elimination is skipped.

2. **Overlength: `len > requiredLen`**
   - `P` chooses **Option 1** or **Option 2**:
     - **Option 1 (max territory):**
       - Collapse **all** `len` markers in `L` to `P`'s collapsed spaces.
       - Eliminate one ring from a controlled stack as above. If `P` controls zero stacks, the elimination is waived as in Case 1.
     - **Option 2 (ring preservation):**
       - Choose **any contiguous segment** of `requiredLen` positions within `L`.
       - Collapse exactly those `requiredLen` markers to `P`'s collapsed spaces.
       - **No rings are eliminated**.
     - The free option is a deliberate reward for building a longer line.

Collapsed spaces are permanent: they cannot hold stacks or markers and act as obstacles for movement and capture.

---

## 6. Territory Disconnection & Region Collapse

### 6.1 Region & border definitions

For territory processing, use `territoryAdjacency` (Von Neumann on square, hex adjacency on hex). Search once for each possible wall colour `B`: "no colour", and each player who has markers on the board.

- **Region** (for a given `B`): A maximal set of cells `R` such that:
  - Each cell in `R` is **not** collapsed and does **not** hold a marker of `B`. It may be empty or hold a stack or another colour's marker.
  - Cells in `R` are connected via `territoryAdjacency`.
  - The same set of cells found for more than one `B` is one region.

- **Border** of `R`: whatever adjoins `R` (via `territoryAdjacency`) without being in it. By construction this is only:
  - Board edge (off-board),
  - Collapsed spaces of any color,
  - Markers of `B`.
  - Stacks and empty cells are never walls.

A region `R` is **physically disconnected** when **all paths** from any cell in `R` to the rest of the board’s non-collapsed cells must cross:

- Collapsed spaces, and/or
- Board edges, and/or
- Markers of exactly **one single player** `B` (border color);
- i.e. the non-collapsed marker portions of the border belong to one player only.

### 6.2 Representation criterion

Let `ActiveColors` = set of players that currently have at least one ring on the board (in any stack, at any depth; rings in hand do not count).

For region `R`, define `RegionColors` = set of players that control at least one **stack** in `R` (top ring ownership). Markers and empties do **not** count.

`R` is **color-disconnected** if `RegionColors` is a **proper subset** of `ActiveColors`:

- At least one active player has no stack in `R`.

**Standard games with 3 or 4 players, on every board except `hexagonal` (RR-CANON-R147):** `|RegionColors| ≤ 1` is needed as well: at most one player may control stacks in `R`.

**Empty regions:** If a region contains no stacks at all (only empty cells and/or markers), then `RegionColors = {}` (empty set). Since the empty set is always a proper subset of any non-empty `ActiveColors` set, an empty region automatically satisfies the color-disconnection criterion. Such regions are fully eligible for processing, subject to physical disconnection (Section 6.1) and the self-elimination prerequisite (Section 6.3).

**Important rule:** If `RegionColors == ActiveColors` (all active players have representation in `R`), `R` is **never** disconnected, regardless of border.

### 6.3 Self-elimination prerequisite (per region)

For each candidate region `R` and moving player `P`:

- Consider a hypothetical state in which all rings in `R` have been eliminated.
- If in that hypothetical state `P` would still control at least one stack **outside R**, then `P` is allowed to process `R` and pay the mandatory self-elimination (eliminating the entire cap of that stack).
- Otherwise, `R` **cannot** be processed by `P` at this time.
- **Keep a stack** (`rulesOptions.territoryClaim = 'keep-a-stack'`; Simple, and the standard of the other boards): `P` needs **two** such stacks, so that one is left after paying. Without any limit the last stack may pay; that is the option "sudden death".
- **A stack at the start** (`'stack-at-start'`, Skilled): one is enough if `P` controlled a stack when the turn began. `'any-when-ahead'` (Expert): the same, but no limit while one player has more than half of `pointsTarget` and more than twice every other player's points.
- Claims in a recovery are not limited if `P` controlled no stack when the turn began.

Each stack cap outside the region can pay for **one** processed region only; after actually eliminating it, re-evaluate for remaining regions.

### 6.4 Processing disconnected regions

After all line processing is complete:

1. Discover all regions `R` that are both:
   - physically disconnected, and
   - color-disconnected.

2. In any order chosen by `P`, `P` may process **any subset** of such regions:
   - Check the self-elimination prerequisite.
   - If it fails, skip this region (it remains unchanged).
   - If it passes, process the region:

**Collapse and elimination steps for region `R`:**

1. **Collapse interior:**
   - For every cell in `R`, set `collapsedSpaces[pos] = P` and clear stacks/markers from these cells.

2. **Collapse border markers of the single border color:**
   - For all markers of the border color `B` that lie on the border and participate in the disconnection, collapse them as well to `P`’s color.
   - Concretely, these are the markers on cells territory-adjacent to `R` (Von Neumann on square boards, hex adjacency on hex boards), i.e. the border of `R` as defined in §6.1. Markers that touch the border only diagonally (e.g. the corners of a square marker ring), markers further along a marker chain, and markers of any other colour are not collapsed (RR-CANON-R145).

3. **Eliminate rings inside `R`:**
   - All rings from stacks originally inside the region are removed and counted as eliminated, contributing to `P`'s elimination total (they are attributed to `P` as the causing player).
   - For empty regions (containing no stacks), this step eliminates zero rings, but processing remains valid.

4. **Mandatory self-elimination:**
   - `P` must eliminate the **entire cap** (all consecutive top rings of `P`'s colour) from a `P`-controlled stack **outside** this region.
   - **Cap eligibility for territory processing:** **All controlled stacks outside the region are eligible** cap targets for `P`, including: (1) **multicolour stacks** (with other players' rings buried beneath `P`'s cap), (2) **single-colour stacks of height > 1** consisting entirely of `P`'s colour, and (3) **height-1 standalone rings**. For multicolour stacks (e.g., `[P, P, Q, P]`), eliminating the cap (top 2 rings) exposes buried rings. For single-colour stacks (any height), the entire stack is eliminated.
   - **Exception for recovery actions:** When territory processing is triggered by a recovery action, the self-elimination cost is one buried ring extraction per region, not an entire stack cap.

5. Update all ring/territory counters and derived stats.

6. After each region is processed, recompute regions again; new regions may have become disconnected.

All eliminated rings (from inside regions and self-eliminations) are credited to `P`: for the points of the turn, or in a classic game for the ring-elimination total.

**Optionality and recording (RR-CANON replay):** If one or more regions are processable but `P` chooses not to process any further regions this turn, record an explicit `skip_territory_processing` move (distinct from `no_territory_action`, which is used only when no region decisions are available).

---

## 7. Victory Conditions & Game End

The game ends immediately if **any** of these is true after a full turn (including post-movement processing):

### 7.1 Points victory (standard games) and ring-elimination victory (classic games)

**Standard games (RR-CANON-R063, R170).** When `P`'s turn is over, `P` scores the rings credited to `P` in that turn × the stacks `P` controls then. No stack and forced elimination score 0. If `P`'s points ≥ `pointsTarget`, `P` wins.

- Targets for 2 / 3 / 4 players: square8 36 / 30 / 24 (Simple), 60 / 42 / 36 (Skilled), 72 / 54 / 48 (Expert); hex8 60 / 27 / 30, 96 / 48 / 48, 120 / 60 / 60; square19 192 / 144 / 108; hexagonal 720 / 360 / 240. Rings: square8 24, hex8 24 (15 with 3 or 4 players), square19 72, hexagonal 120 (96). Some are provisional ([STANDARD_RULES.md](STANDARD_RULES.md)).

**Classic games** (without `rulesOptions.scoring`). For player `P`:

- Let `P.eliminatedRingsTotal` be the total number of rings credited to `P` as eliminated (through line costs, regions and their cost, landing on a marker, forced elimination, recovery costs, stack-strikes, and stalemate conversion of rings in hand).
- Rings `P` pays as a cost count too. This is deliberate: a sacrifice also moves `P` closer to this victory.
- If `P.eliminatedRingsTotal ≥ victoryThreshold`, `P` wins.
- `victoryThreshold` = round((2/3) × ringsPerPlayer + (1/3) × opponentsCombinedStartingRings)
  - Simplified: round(ringsPerPlayer × (2/3 + 1/3 × (numPlayers - 1)))
  - Note: Use `round()` to avoid floating-point precision errors.
- For standard board types with N players:
  - square8 and hex8 (18 rings/player): 2P = 18, 3P = 24, 4P = 30
  - square19 (72 rings/player): 2P = 72, 3P = 96, 4P = 120
  - hexagonal (96 rings/player): 2P = 96, 3P = 128, 4P = 160
- Two players cannot reach it together: only the player whose turn it is gains eliminated rings, and the game ends at the end of that turn.

### 7.2 Territory-control victory (RR-CANON-R062-v2, R064)

**Standard games with 3 or 4 players (RR-CANON-R064):** `P` wins with `territorySpaces[P] >= floor(2 * totalSpaces / (numPlayers + 2)) + 1`, or with the board's own number for 3 / 4 players, which such a game stores in `rulesOptions.landSpaces`: hex8 23 / 19, square19 136 / 109, hexagonal 149 / 141. Nothing else is needed.

**Classic games, and every game of two** (a new game of two stores half of the board, rounded up, as the minimum where that is less):

- Let `territorySpaces[P]` = number of cells where `collapsedSpaces[pos] == P`.
- Let `opponentTerritory` = sum of `territorySpaces[Q]` for all opponents Q ≠ P.
- `P` wins by territory when BOTH conditions are met:
  1. `territorySpaces[P] >= territoryVictoryMinimum` (i.e., `>= floor(totalSpaces / numPlayers) + 1`)
  2. `territorySpaces[P] > opponentTerritory` (strict dominance over all opponents combined)
- This dual-condition rule makes territory victory achievable in multiplayer games while requiring clear dominance.

### 7.3 Last-player-standing victory

Last-player-standing is a **third formal victory condition**, alongside ring-elimination (Section 7.1) and territory-control (Section 7.2).

For this rule, define a **real action** for a player `P` on their own turn as any legal:

- ring placement (Section 2.1),
- non-capture movement (Section 3),
- overtaking capture segment or chain (Section 4),

available at the start of their action. Having only forced elimination available (Section 2.3) does **not** count as having a real action for last-player-standing purposes. Recovery actions (Section 2.4) also do **not** count as real actions for LPS purposes.

A **full round of turns** is one contiguous cycle of turns in player order in which each non-eliminated player takes exactly one turn.

A player `P` wins by last-player-standing if all of the following hold:

- There exists a sequence of **three consecutive full rounds** of turns such that:
  - On each of `P`'s turns across those rounds, `P` has at least one legal real action available at the start of their action (taking it is not required); and
  - On every other player's turns in those same rounds, those players have **no** legal real action available at the start of their action (they may have only forced-elimination actions, recovery, or no legal actions at all).
- Victory is checked at the start of `P`'s next turn after the third round completes, once every other player has had a turn since `P` last acted: if `P` still has a real action available and no other player with material has one, `P` is declared the winner by last-player-standing.

A player is **temporarily inactive** (has no real actions on their own turn, but remains in the game) when:

- They have stacks but no legal non-capture moves or overtaking captures and cannot place any ring, OR
- They control no stacks on the board and cannot place any ring, BUT
- They still have rings on the board in stacks controlled by others.

Such a player can potentially become active again if capture or elimination expose one of their buried rings as the new top ring of a stack, thereby giving them a controlled stack on a later turn and restoring at least one real action.

If any temporarily inactive player regains a real action **before** the three-round condition above has been satisfied, the last-player-standing condition effectively resets and must be re-satisfied from that point.

"Temporarily inactive" describes what a player can do on their turn (it includes players who control stacks that cannot move). It is not the same as "temporarily eliminated" (Section 8.1.2), which describes what they own.

A player is **permanently eliminated** (removed from turn rotation) when:

- They have no stacks or rings anywhere on the board AND
- They have `ringsInHand == 0`

**Standard games (RR-CANON-R174):** last-player-standing counts real moves that are **played**: `P` wins at the start of a turn if `P` made a real move on each of the last three turns, nobody else has made one since the first of them, and `P` has one available. Placing one ring on an empty space and losing it on a marker is not a real move, unless the turn also forms a line or claims a region.

### 7.4 Stalemate resolution

If **no** player has any legal placement, movement, capture, or forced elimination available (global stalemate):

- In practice, this can only occur once **no stacks remain** anywhere on the board. Structural terminality with stacks still present is ruled out by the forced-elimination rule in Section 2.3, because any such situation must be resolved by successive forced eliminations until all stacks have been removed.

1. Convert any rings in hand for each player into **eliminated rings** for that player.
2. Compute the following ranking, in order:
   1. **Most collapsed spaces** controlled.
   2. If tied, **most eliminated rings** (including rings converted from hand in step 1). This deliberately rewards holding rings back.
   3. If still tied, **most markers** on the board.
   4. If still tied, the **tied player who most recently completed a turn action** (placement, movement, capture, recovery slide, line or Territory processing, or ring elimination; no-action bookkeeping moves and skips do not count).
3. Highest rank wins.

**Standard games (RR-CANON-R174):** a full round without a real move also ends the game by this ranking. A single ring placed and lost on a marker counts toward that ending only if the player had no real move available; otherwise the count starts again. A forced elimination starts it again too.

### 7.5 Players who leave

A player leaves by resigning, running out of time or being removed. A permanently eliminated player has nothing left to give up, so closing the game then is not a departure.

- **Staying disconnected:** a player who does not return in time is removed only while a human opponent still in the game is connected (computer players do not count). While none is, the game stays open and the clock keeps running.
- **Two players:** the other player wins at once.
- **Three or four players:** the others play on.
  1. On the leaver's own turn the departure takes effect at once, even mid-turn. On another player's turn it takes effect when that turn is complete, or at once if that player has not acted yet.
  2. Remove every ring of the leaver's colour, in hand and in every stack. Remaining rings keep their order. A stack belongs to the owner of its new top ring; an emptied stack is gone.
  3. The removed rings are **not** eliminated rings. They are credited to nobody.
  4. The leaver's markers and collapsed spaces stay, and the spaces still count in `opponentTerritory`. Victory thresholds do not change.
  5. The leaver takes no more turns and cannot win, not even a stalemate.
  6. After a departure on the leaver's own turn, the next player in seat order who has any rings starts a new turn.
  7. The three rounds of Section 7.3 are counted afresh from the next turn.
- When only one player has not left, that player wins at once. A player without rings who did not leave still counts as having stayed.

---

## 8. Final Player Rankings (Game End Standings)

When the game ends (by any victory condition), all players receive a **final rank** from 1st (winner) to Nth (last place). This section defines the canonical ranking algorithm used for:

- Leaderboards and statistics
- AI training targets (win/loss/rank rewards)
- Multiplayer tournament scoring

**Key principle:** The ranking algorithm is **victory-type independent**. The same tiebreaker cascade applies regardless of whether the game ended by ring-elimination, territory-control, last-player-standing, stalemate, or because everyone else left. Only the winner determination differs by victory type; all other players are ranked identically.

### 8.1 Definitions

#### 8.1.1 Turn-material

A player P has **turn-material** at a given game state if and only if:

- P controls at least one stack (there exists a stack whose top ring belongs to P), OR
- `ringsInHand[P] > 0`

Buried rings (rings not on top of a stack) do **not** grant turn-material to their owner.

#### 8.1.2 Temporarily eliminated player

A player P is **temporarily eliminated** at turn T if:

- At the **start** of turn T, P has no turn-material (no controlled stacks AND `ringsInHand[P] == 0`), BUT
- P still has at least one ring somewhere in the game (buried in another player's stack, for example).

Temporary elimination is **reversible**: if stack control changes later reveal P's buried ring on top of a stack, P regains turn-material and is no longer eliminated.

#### 8.1.3 Permanently eliminated player

A player P is **permanently eliminated** at turn T if P has **no ring material of any kind remaining anywhere in the game**:

- `ringsInHand[P] == 0`, AND
- P controls no stacks (no stack has P's ring on top), AND
- P has no rings buried in any stack on the board (no ring of P's colour exists anywhere in any stack).

Permanent elimination is **irreversible**: once a player has zero rings in the game, they cannot regain material.

#### 8.1.4 Elimination turn for ranking

The **elimination turn** `eliminationTurn[P]` is defined as:

- The turn number T when P was **permanently eliminated** (i.e., had zero rings anywhere in the game).
- `∞` (infinity / `NEVER_ELIMINATED`) if P still has rings in any form at game end.

**Key distinction:** Only permanent elimination counts for ranking purposes. A player who was temporarily eliminated but later regained turn-material (via buried rings resurfacing) has `eliminationTurn[P] = ∞` if they still have rings at game end.

#### 8.1.5 Markers on board

`markersOnBoard[P]` is the count of **markers owned by player P** currently on the board at game end. This counts only markers of P's colour, not all markers.

### 8.2 Winner determination (1st place)

The winner (rank 1) is determined by whichever victory condition triggered:

1. **Points or ring-elimination victory (Section 7.1):** The player who reached the points target, or in a classic game `eliminatedRingsTotal ≥ victoryThreshold`, is 1st.
2. **Territory-control victory (Section 7.2):** The player who satisfied both territory conditions (minimum threshold AND dominance) is 1st.
3. **Last-player-standing victory (Section 7.3):** The sole player with real actions for 3 consecutive rounds is 1st.
4. **Stalemate (Section 7.4):** The winner under the Section 7.4 tie-breakers is 1st.
5. **Everyone else left (Section 7.5):** The only player who has not left is 1st.

### 8.3 Ranking remaining players (2nd through Nth)

**Players who left come last.** A player who resigned, ran out of time or was removed from the game (Section 7.5) ranks below every player who did not, including players with no rings left. Among several such players, the one who left later ranks higher; players who left at the same moment share a rank.

For all other players except the winner, compute a **ranking score** using the following tiebreaker cascade. Players are sorted in descending order (higher values are better):

| Priority | Criterion                 | Description                                                                    | Comparison                             |
| -------- | ------------------------- | ------------------------------------------------------------------------------ | -------------------------------------- |
| 1        | `territorySpaces[P]`      | Collapsed spaces controlled by P                                               | More is better                         |
| 2        | `eliminatedRingsTotal[P]` | Rings credited to P as eliminated (including stalemate conversion)             | More is better                         |
| 3        | `markersOnBoard[P]`       | Markers of P's colour on the board at game end                                 | More is better                         |
| 4        | `eliminationTurn[P]`      | Turn when P was **permanently** eliminated (∞ if never permanently eliminated) | Later is better (∞ > any finite value) |

**Tie handling:** If two or more players are exactly equal on all four criteria, they share the same rank. For example, if Players 2 and 3 are tied for 2nd place, both receive rank 2, and the next player receives rank 4 (not 3).

**Note:** Player ID is explicitly **not** used as a tiebreaker. Ties on all criteria result in shared ranks.

### 8.4 Rank assignment algorithm

```typescript
/** Sentinel value representing "never eliminated" */
const NEVER_ELIMINATED = Infinity;

interface PlayerRankingData {
  id: PlayerId;
  territorySpaces: number; // Collapsed spaces controlled
  eliminatedRingsTotal: number; // Rings credited as eliminated
  markersOnBoard: number; // Markers of this player's colour on board
  eliminationTurn: number; // Turn **permanently** eliminated, or NEVER_ELIMINATED
  leftAt: number; // When the player left the game, or Infinity if they did not
}

/**
 * Compare two players for ranking. Returns:
 *   positive if a ranks higher than b
 *   negative if a ranks lower than b
 *   0 if tied on all criteria
 */
function compareRankingScore(a: PlayerRankingData, b: PlayerRankingData): number {
  // Players who left come last, the first to leave at the very bottom
  if (a.leftAt !== b.leftAt) return a.leftAt > b.leftAt ? 1 : -1;
  if (a.leftAt !== Infinity) return 0; // left at the same moment

  // Priority 1: Territory (more is better)
  if (a.territorySpaces !== b.territorySpaces) return a.territorySpaces - b.territorySpaces;

  // Priority 2: Eliminated rings (more is better)
  if (a.eliminatedRingsTotal !== b.eliminatedRingsTotal)
    return a.eliminatedRingsTotal - b.eliminatedRingsTotal;

  // Priority 3: Markers on board (more is better)
  if (a.markersOnBoard !== b.markersOnBoard) return a.markersOnBoard - b.markersOnBoard;

  // Priority 4: Elimination turn (later is better; never > any finite)
  // Handle infinity comparison explicitly
  const aElim = a.eliminationTurn;
  const bElim = b.eliminationTurn;
  if (aElim === NEVER_ELIMINATED && bElim !== NEVER_ELIMINATED) return 1; // a never eliminated, b was
  if (bElim === NEVER_ELIMINATED && aElim !== NEVER_ELIMINATED) return -1; // b never eliminated, a was
  if (aElim !== bElim) return aElim - bElim; // Both finite: later turn wins

  return 0; // Tied on all criteria
}

function computeFinalRanks(winner: PlayerId, players: PlayerRankingData[]): Map<PlayerId, number> {
  const ranks = new Map<PlayerId, number>();

  // Winner is always rank 1
  ranks.set(winner, 1);

  // Filter out winner and sort remaining by ranking score (descending)
  const remaining = players.filter((p) => p.id !== winner);
  remaining.sort((a, b) => compareRankingScore(b, a)); // descending

  // Assign ranks 2..N, handling ties
  let currentRank = 2;
  for (let i = 0; i < remaining.length; i++) {
    if (i > 0 && compareRankingScore(remaining[i], remaining[i - 1]) === 0) {
      // Tie: same rank as previous player
      ranks.set(remaining[i].id, ranks.get(remaining[i - 1].id)!);
    } else {
      ranks.set(remaining[i].id, currentRank);
    }
    currentRank++; // Always increment, even on ties (creates gaps)
  }

  return ranks;
}
```

### 8.5 Examples

#### Example 1: 2-player ring-elimination victory

- Player 1 reaches the target (72 points on square8, or 18 rings in a classic game) on turn 45.
- Result: Player 1 is 1st (winner), Player 2 is 2nd (sole loser).

#### Example 2: 3-player territory victory with tiebreaker (classic game)

- On turn 60, Player 2 has 30 territory on 64-space board: 30 >= floor(64/3)+1 = 22 (meets minimum), and 30 > 15+12 = 27 (dominates opponents combined).
- At game end: Player 1 has 15 territory, 10 eliminations; Player 3 has 12 territory, 14 eliminations.
- Ranking: Player 2 is 1st. Player 1 (15 territory) beats Player 3 (12 territory) on Priority 1.
- Result: Player 2 is 1st, Player 1 is 2nd, Player 3 is 3rd.

#### Example 3: 4-player LPS with permanent vs temporary elimination

- Player 3 wins by LPS on turn 80.
- Player 1 was **permanently eliminated** on turn 25 (lost all rings everywhere—none in hand, none controlled, none buried).
- Player 4 was **temporarily eliminated** on turn 40 (lost turn-material but still had 2 rings buried in P2's stacks).
- On turn 55, P2's capture revealed P4's ring on top → P4 regained turn-material and is no longer eliminated.
- At game end: Player 2 has 8 territory, Player 4 has 8 territory, both have 5 eliminations, 3 markers. P2 was never eliminated; P4 was only temporarily eliminated (now has rings again).
- Ranking: Both P2 and P4 have `eliminationTurn = ∞` (neither was permanently eliminated). Tied on all criteria.
- Result: Player 3 is 1st, Players 2 and 4 **share 2nd place**, Player 1 is 4th.

#### Example 4: Permanent elimination tracking

- Player 1 loses all controlled stacks on turn 30 but has 2 rings buried under Player 2's stacks → **temporarily eliminated** (no turn-material, but rings exist).
- On turn 45, Player 2's capture eliminates a ring from that stack, revealing Player 1's ring on top → Player 1 regains turn-material.
- Player 1 later loses all rings (none controlled, none buried, none in hand) on turn 60 → **permanently eliminated**.
- `eliminationTurn[P1] = 60` (the permanent elimination turn, not the temporary one at turn 30).

#### Example 5: Stalemate with no winner determined by victory condition

- Game reaches stalemate (no player has any legal action).
- All rings in hand are converted to eliminated rings.
- The winner (1st) is decided by Section 7.4: territory, then eliminated rings, then markers, then the tied player who most recently completed a turn action. There is no shared first place and no seat-number tie-break.
- Remaining players are ranked by the cascade in Section 8.3.

---

## 9. Progress & Termination Invariant (Implementation Note)

For engine and AI authors, it is useful to track a simple global progress measure over the course of a game:

- Let **M** = number of markers currently on the board.
- Let **C** = number of collapsed spaces currently on the board.
- Let **E** = total number of _eliminated_ rings credited to any player (from every source listed in Section 7.1).
- Define the **progress metric**:

  ```text
  S = M + C + E
  ```

Under the rules above:

- Any legal **movement** (non-capture or overtaking) always places at least one new marker on the departure space, and never removes collapsed spaces or resurrects eliminated rings. Landing on any marker removes that marker but immediately eliminates the top ring of the moving stack, keeping `M + E` unchanged at the landing cell. The departure marker therefore ensures **S strictly increases** on every move.
- **Collapsing markers to territory** (e.g., via lines or region processing) replaces markers with collapsed spaces one-for-one, so `M + C` remains unchanged by that operation alone.
- **Eliminations** (from lines, disconnected regions, forced elimination, or stalemate conversion of rings in hand) strictly increase `E` and never decrease markers or collapsed spaces.
- **Forced elimination when blocked** (Section 2.3) always eliminates at least one ring, so it strictly increases `E` even on turns where no movement is possible.
- No rule ever decreases the number of collapsed spaces or eliminated rings.

Two actions leave `S` unchanged. A **placement** does, but it uses up rings in hand, which are never refilled, and it is always followed by a move or capture in the same turn. A **free recovery line** (Option 2) turns markers into the same number of collapsed spaces without eliminating a ring, but it still raises `C`. So `S + C` strictly increases on every board-changing action except a placement, and that is the quantity to use in a termination proof. A turn may also change nothing at all, when a player has no legal placement, controls no stacks and does not recover.

Because the board has a finite number of spaces and a finite total number of rings, there is a finite upper bound on `S`:

```text
S + C ≤ (#boardSpaces) + (#boardSpaces) + (totalRingsInPlay) = 2·N + R_total.
```

Since `S + C` never decreases and is bounded, there can only be **finitely many** turns that change the board in any game. Eventually, no player can have any legal placement, movement, or capture without exceeding this bound. At that point the game is in a global no-moves state and must be resolved by the rules in Section 7 (victory thresholds, last-player-standing, or stalemate tiebreakers).

This invariant is primarily an implementation aid, but it justifies the expectation that:

- Every correctly implemented RingRift engine must see any legal game terminate in finite time.
- Any long-running simulation that fails to terminate within a large move cap either:
  - violates the rules’ accounting for markers, collapsed spaces, or eliminated rings, or
  - is using a move cap that is simply too small relative to the worst-case legal game length.

---

## 10. AI/Engine Notes (Implementation-Oriented)

> In the private explicit-v2 replay study, include the empty territory step before forced elimination and check §7.3 after each completed turn. Preserve the protocol and turn evidence in snapshots. An optional r185-v1 recording applies a departure when it takes effect. A departure or a swap restarts the three-round observation. Public play and older recordings keep their existing behavior.

- Treat the rules as a pure **state-transition system**:
  - State: `GameState`.
  - Inputs: `Move` proposals from players/AI.
  - Transitions: apply placement → movement/capture/recovery → lines → regions → forced elimination (if blocked) → victory checks.

- For AI search, useful derived functions:
  - `generateLegalPlacements(GameState, player)`
  - `generateLegalNonCaptureMoves(GameState, player)`
  - `generateLegalCaptureSegments(GameState, player)` and chain expansion from a given position.
  - `computeLines(BoardState)` returning candidate lines.
  - `computeDisconnectedRegions(BoardState)` with metadata about border colors and representation.

- Carefully respect **version parameters** (lineLength; adjacency type; ringsPerPlayer; thresholds) so that the same engine logic can run square8, square19, and hex.

This compact spec plus the full narrative rules and tests should suffice to produce a complete, correct implementation of RingRift’s rules for both server engines and AI agents.
