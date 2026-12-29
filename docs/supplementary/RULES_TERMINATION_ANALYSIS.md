# RingRift Rules Analysis: Termination & Tie-Breaking

**Date:** November 20, 2025
**Analyst:** Architect Mode

> **Purpose:** Supporting mathematical analysis of the RingRift rules, with a focus on the S‑invariant, termination, and tie‑breaking behaviour. This document explains _why_ the rules in [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md) guarantee finite games and unique winners, but it is not itself a canonical rules specification.
> **Audience:** Engine implementers, AI authors, and rules maintainers who need to reason about progress and termination.
> **Relationship to other docs:** For authoritative rules semantics, see [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md) (R191 for termination). For how specific rules/FAQ examples map into executable Jest suites, see [`RULES_SCENARIO_MATRIX.md`](../rules/RULES_SCENARIO_MATRIX.md).

## 1. Executive Summary

The RingRift rule set provides **strong mathematical guarantees** for both game termination and unique winner determination.

- **Termination** is guaranteed by a strictly increasing "Progress Metric" ($S$) bounded by finite board resources, coupled with a "No-Dead-Placement" rule that prevents infinite loops of non-progressive actions.
- **Tie-Breaking** is guaranteed to resolve to a unique winner through a hierarchical set of criteria, culminating in a temporal check ("the tied player who most recently completed a turn action") that cannot be tied in a sequential turn-based game.

---

## 2. Termination Analysis

### 2.1 The Progress Metric ($S$)

As defined in the rules, we track the scalar value:
$$S = M + C + E$$
Where:

- $M$ = Total Markers on board
- $C$ = Total Collapsed spaces
- $E$ = Total Eliminated rings (all players)

**Theorem:** Every valid turn that involves a board interaction increases $S$, except the narrow case of a recovery line Option 2 (which leaves $S$ unchanged but still consumes markers and increases collapsed spaces).

### 2.2 Proof by Move Type

| Action Type                  | Impact on $M$ | Impact on $C$ | Impact on $E$ | Net $\Delta S$ | Notes                                                                                                                                                  |
| :--------------------------- | :-----------: | :-----------: | :-----------: | :------------: | :----------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Placement**                |       0       |       0       |       0       |       0        | _See Section 2.3 below_                                                                                                                                |
| **Standard Move**            |      +1       |       0       |       0       |     **+1**     | Leaves marker at start.                                                                                                                                |
| **Move (Land on Marker)**    |       0       |       0       |      +1       |     **+1**     | Start: +1M. Land: -1M, +1E.                                                                                                                            |
| **Overtaking Capture**       |      +1       |       0       |       0       |     **+1**     | Leaves marker at start. Captured ring stays in play ($E$ unchanged).                                                                                   |
| **Capture (Land on Marker)** |       0       |       0       |      +1       |     **+1**     | Start: +1M. Land: -1M (marker removed), +1E (attacker cap top ring).                                                                                   |
| **Line Collapse**            |     -$k$      |     +$k$      |    +1 / 0     |   **+1 / 0**   | Markers convert to Collapsed ($\Delta M + \Delta C = 0$). Elimination is waived if no controlled stacks exist.                                         |
| **Territory Disconnection**  |     -$k$      |     +$k$      | +$r$ + $cap$  | **+$r$+$cap$** | Markers convert ($\Delta M + \Delta C = 0$). Rings inside ($r$) + the entire self-elimination cap eliminated (one buried ring after a recovery slide). |
| **Forced Elimination**       |       0       |       0       |    +$cap$     |   **+$cap$**   | At least 1 ring eliminated.                                                                                                                            |
| **Recovery (line mode)**     |     -$k$      |     +$k$      |    +1 / 0     |   **+1 / 0**   | No departure marker. Option 1 extracts a buried ring; Option 2 has no extraction but still collapses markers.                                          |
| **Recovery (fallback)**      |    0 / -1     |       0       |    +1 / +2    |     **+1**     | Repositioning keeps marker (+1E from extraction). Stack‑strike removes marker and also eliminates a target ring.                                       |

### 2.2.1 Recovery Action ($\Delta S$ Proof)

The **Recovery Action** (`RR-CANON-R110–R115`) is available when a player has:

- Zero stacks on board
- At least one marker AND at least one buried ring (opponent's stack over their ring)
- Rings in hand do **not** affect recovery eligibility (players may skip placement to recover)

A recovery slide moves a marker to an adjacent cell. This action:

- **Does not** leave a departure marker; the original cell becomes empty
- Is legal if it completes a line, or (if no line-forming slide exists anywhere) via fallback repositioning or stack‑strike

Recovery actions maintain the termination guarantee: Option 1 line recovery and all fallback recovery increase $E$, and Option 2 line recovery consumes markers (reducing future recovery capacity).

#### 2.2.1.1 Recovery Option 1 vs Option 2 ($\Delta S$ Analysis)

For **overlength lines** (lines longer than the minimum collapse length), the recovering player has a choice:

| Recovery Option                 | Line Collapse       | Ring Cost               | Net $\Delta M$ | Net $\Delta C$ | Net $\Delta E$ | Net $\Delta S$ |
| :------------------------------ | :------------------ | :---------------------- | :------------: | :------------: | :------------: | :------------: |
| **Option 1** (collapse all)     | Full line           | 1 buried ring extracted |       -k       |       +k       |       +1       |     **+1**     |
| **Option 2** (collapse minimum) | Minimum length only | Free (no extraction)    |     -min_k     |     +min_k     |       0        |     **0**      |

Option 1 raises $S$ by 1. Option 2 leaves $S$ unchanged but turns `lineLength` markers into collapsed spaces, so it can happen only finitely often. Termination therefore uses $S + C$, which rises in both cases (R191).

#### 2.2.1.2 Recovery Exhaustion Bound

Recovery actions are **self-limiting** because:

1. **Rings are finite:** Each paid recovery eliminates one of the player's rings, and a player has only `ringsPerPlayer` of them.
2. **Markers are consumed:** Each line collapse converts markers to collapsed spaces, and stack‑strike removes the marker entirely.
3. **Eligibility narrows:** Recovery ends once the player has no buried rings or no markers (rings in hand do not preserve recovery eligibility).

**Theorem:** A player can perform at most $B$ recovery actions using Option 1, where $B$ = `ringsPerPlayer`. Option 2 (free) recoveries do not increase $S$, but each adds at least `lineLength` collapsed spaces, so they are bounded by the size of the board.

This guarantees that recovery cannot extend games indefinitely. $\square$

### 2.3 The Placement Loophole Closure

Placement itself does not increase $S$. However, the rules prevent "infinite placement" or "placement without progress" through two constraints:

1.  **Finite Resource:** Placement consumes `ringsInHand`. This is a strictly decreasing resource.
2.  **No-Dead-Placement Rule:** A player cannot place a ring unless that specific stack can immediately make a legal move.
    - _Consequence:_ Every turn involving placement **must** also involve a movement.
    - Since Movement increases $S$ (see table), **every turn involving placement increases $S$.**

### 2.4 The "Pass" Condition

If a player has **no global legal actions** (no legal placement, movement/capture, recovery action, or forced elimination), their entire turn is a forced no-op.

- In canonical replay terms (RR‑CANON‑R075), this is recorded as the required `no_*_action` bookkeeping moves for each phase, not a single special “forfeit” action.

- $\Delta S = 0$.
- **Termination Condition:** If _all_ players have such no-op turns consecutively, the game is in **global stalemate** and ends (RR‑CANON‑R173).
- **Decided change, not implemented:** RR‑CANON‑R174 will end the game sooner, after a full round without a real move. It only adds an ending, so games still end in finite time.

### 2.5 Conclusion on Termination

Since $S$ is non‑decreasing for all active turns (and strictly increasing for all standard moves and all recovery moves except Option 2 line recovery) and bounded by $2 \times \text{Spaces} + \text{TotalRings}$, the number of active turns is finite. Recovery Option 2 adds collapsed spaces, which never revert, so it cannot repeat indefinitely. Since consecutive passes end the game, the game must terminate in finite time.

---

## 3. Tie-Breaking Analysis

In the event of a Global Stalemate (no legal moves for any player), the winner is determined by a strict hierarchy. We analyze this for uniqueness.

**Hierarchy:**

1.  **Most Collapsed Spaces** ($C_p$)
2.  **Most Eliminated Rings** ($E_p$) \*
    - _Note: Includes rings remaining in hand converted to eliminated._
3.  **Most Markers** ($M_p$)
4.  **The Tied Player Who Most Recently Completed a Turn Action** (no-action bookkeeping moves and skips do not count)

### 3.1 Uniqueness Proof

Criteria 1, 2, and 3 are state-based and can theoretically be tied (e.g., Player A and B both have 10 spaces, 5 eliminated, 2 markers).

**Criterion 4 is the "Sovereign Breaker":**

- The game is **sequential** and **turn-based**.
- Actions are discrete, so no two turn actions happen at the same time.
- Each tied player therefore has a single most recent turn action, and exactly one of these is the latest.
- The player who made the final action of the game may not be among the tied players. The comparison covers the tied players only, so it still picks exactly one of them.

**Edge Case: A Tied Player With No Turn Action?**

- From a standard start the board is empty and every player has rings, so each player's first turn includes a placement.
- Therefore, every player has at least one turn action before a stalemate can occur, and Criterion 4 is always defined.
- Only truncated or hand-built positions can lack one. The engines report an error there and never pick a seat.

### 3.2 Strategic Implications

The tie-breaking order reinforces the game's identity:

1.  **Territory First:** Controlling the board is the primary goal.
2.  **Attrition Second:** Eliminating enemies (and emptying your hand) is secondary.
3.  **Presence Third:** Having markers (potential territory) is tertiary.
4.  **Tempo Last:** Having acted more recently than the other tied players is the final resort.

## 4. Verification of Edge Cases

| Scenario              | Outcome                                                                                                                                                                                                                                                                                                                                                                                                                   | Consistent? |
| :-------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :---------: |
| **Cyclic Captures**   | Allowed, but bounded by **finite capturable rings**. See Section 4.1 for deep analysis. Each capture moves one ring from another stack into the attacker; the chain terminates when no more legal captures exist.                                                                                                                                                                                                         |     ✅      |
| **180° Reversals**    | Allowed, but bounded by the **same limit as cyclic captures** (see Section 4.1): the supply of capturable rings. Each reversal leaves a departure marker at each endpoint; landing on markers eliminates rings from attacker's cap until control changes or no legal capture remains.                                                                                                                                     |     ✅      |
| **"Do Nothing" Turn** | Nearly impossible. If you have stacks, you _must_ Move or Force Eliminate. If you have no stacks but have rings, you must either Place (and then Move) or, if recovery‑eligible, skip placement and may also skip Recovery (R110, R112). Some other player then controls the stack covering your ring, so play still progresses. The only other "Pass" is when you have NO options, which leads to game end if universal. |     ✅      |

### 4.1 Deep Analysis: Cyclic Capture and 180° Reversal Termination

This section provides rigorous analysis of why chain captures (including cyclic captures and 180° reversals) are always bounded, even when marker landings offset height gains. Both cyclic captures (returning to previously-visited positions via multi-leg paths) and 180° reversals (back-and-forth captures along a line) are governed by **the same limit**, the supply of rings that can be captured. Control change and board geometry usually end a chain sooner.

**The question arises:** Can a chain capture cycle indefinitely if marker landings offset height gains?

#### 4.1.1 The Zero Net Height Growth Scenario

Consider a capture where:

- Attacker captures 1 ring (added to BOTTOM of stack): $\Delta H_{\text{capture}} = +1$
- Attacker lands on a marker (TOP ring of cap eliminated): $\Delta H_{\text{marker}} = -1$
- Net height change: $\Delta H = 0$

This appears to allow indefinite cycling. However, **termination is still guaranteed** by the first mechanism below. The other two usually end a chain sooner:

#### 4.1.2 Termination Mechanism 1: Finite Capturable Rings

**Key insight:** Each capture segment takes exactly one ring, the top ring, from the target stack and adds it to the attacker (R102). The target stack stays on the board if it has rings left, so the same stack may be captured from more than once (R103).

- A captured ring never leaves the attacker for another stack during the chain; it can only be eliminated by a marker landing
- No ring is added to any other stack during the chain
- Therefore: maximum chain length ≤ number of rings in all other stacks when the chain starts

**Proof:** Let $T$ = number of rings in all other stacks at the start of the chain. Each segment lowers this number by exactly 1. After $T$ captures no targets remain. The chain must terminate. $\square$

#### 4.1.3 Termination Mechanism 2: Control Change (Mixed-Color Stacks)

When P's stack captures Q's rings and lands on markers:

**Stack composition after capture:**

```
[P's cap rings (top)] + [Q's captured rings (bottom)]
```

**Marker landing effect:**

- Eliminates the TOP ring of cap (one of P's rings)
- If all of P's cap rings are eliminated, Q's captured ring becomes the new top
- Stack control transfers to Q
- P can no longer attack with this stack

**Example trace:**

1. P's stack: `[P, P]` (height 2, controlled by P)
2. P captures Q's single ring at distance 2
3. Stack: `[P, P, Q]` (height 3, controlled by P)
4. Landing on marker: eliminate top P → `[P, Q]` (controlled by P)
5. P captures Q's single ring at distance 2
6. Stack: `[P, Q, Q]` (height 3, controlled by P)
7. Landing on marker: eliminate top P → `[Q, Q]` (controlled by Q!)
8. P's chain terminates — the stack is no longer P's to control

**Effect on length:** While P captures only other colours, P's original cap ring count bounds how many marker landings can occur before control changes. Capturing P's own rings can extend this, so it is not a general bound.

#### 4.1.4 Note: Stack Color Composition Is Irrelevant to Termination

**Q: Does stack color composition affect termination guarantees?**

**Answer: No.** Termination is guaranteed by mechanism 1 above (finite capturable rings), and it applies **regardless** of stack color composition.

**Key points:**

1. **Captures can target any stack (RR-CANON-R101).** The canonical rules explicitly allow capturing from stacks of "any owner", including same-color stacks. This is a legal and normal part of gameplay.

2. **Stack color does not affect the limit:**
   - Each capture takes one ring from the target stack, whatever its colour.

3. **No special reasoning required for same-color scenarios.** Whether the attacker's stack is same-color, mixed-color, or transitions between these states during a chain does not affect the termination bound of $T$ capture segments (Section 4.1.6).

**Conclusion:** Stack color composition is orthogonal to the termination proof and requires no special analysis beyond the limit already described.

#### 4.1.5 Path Geometry Constraints

Even with zero net height change, the **physical board constrains cyclic paths**:

1. **Departure markers accumulate:**
   - Each capture segment deposits a departure marker
   - These markers occupy cells along the path
   - Landing on these markers causes cap eliminations (either accelerating control change, or depleting the pool of rings in play)

2. **Movement direction constraints:**
   - Movement/capture must proceed in straight lines: orthogonal or diagonal on square boards, the six hex directions on hex boards
   - Returning to a previously-visited position can occur either via:
     - A 180° reversal (deposits marker at each endpoint, causing eliminations)
     - A complex multi-leg path (each leg deposits markers)

3. **Board size limit:**
   - Even if height stays constant, the stack cannot reach targets beyond `BoardDiagonal`
   - Either markers filling the board progressively reduce traversable paths that do not result in requirement to eliminate rings, or else eliminated rings due to landing on existing markers will deplete rings in play until no further capture segments are possible.

#### 4.1.6 Summary: Why Infinite Cycles Cannot Occur

| Factor             | Effect                                                                                   |
| ------------------ | ---------------------------------------------------------------------------------------- |
| **Finite rings**   | Chain length ≤ $T$, the number of rings in all other stacks at the start                 |
| **Cap depletion**  | Marker landings can pass control to another player, which ends the chain                 |
| **Growing height** | Each capture adds a ring, so the minimum jump grows until it no longer fits on the board |

**Theorem:** Every chain capture ends after at most $T$ segments. $T$ is finite, so **infinite cyclic captures are impossible**. $\square$

---

## 5. Final Verdict

The RingRift rule set is **robust**.

- **Infinite loops are impossible.**
- **Draws are impossible.**
- **Termination is guaranteed.**
