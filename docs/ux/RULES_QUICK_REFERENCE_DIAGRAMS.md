# RingRift Rules Quick Reference Diagrams

> **Purpose:** Visual quick-reference diagrams for the most commonly misunderstood rules.
> These diagrams are designed to be embedded in the game UI, tutorial, and documentation.

---

## 1. Marker Interactions

Understanding what happens when your stack interacts with markers during movement.

```
┌─────────────────────────────────────────────────────────────────┐
│                      MARKER INTERACTIONS                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. PASSING OVER OPPONENT'S MARKER → Flip to your color         │
│                                                                 │
│     [You] ───────→ (Their marker) ───────→ [Destination]        │
│                          ↓                                      │
│                    (Your marker)                                │
│                                                                 │
│     Result: Their marker becomes your marker                    │
│                                                                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  2. PASSING OVER YOUR OWN MARKER → Collapse to territory        │
│                                                                 │
│     [You] ───────→ (Your marker) ───────→ [Destination]         │
│                          ↓                                      │
│                   [Territory ■]                                 │
│                                                                 │
│     Result: Marker collapses into permanent territory space     │
│                                                                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  3. LANDING ON ANY MARKER → Marker removed + lose top ring      │
│                                                                 │
│     [Stack: 3 rings] ───────→ lands on (any marker)             │
│                                      ↓                          │
│     [Stack: 2 rings] + marker removed + 1 ring eliminated       │
│                                                                 │
│     Result: Marker destroyed, you pay with your top ring        │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**Key insight:** Passing OVER markers is beneficial; LANDING on them costs you a ring.

---

## 2. Line Processing Options

When you form a line of `lineLength+` markers in a row, you process it for territory.
(`lineLength` is 4 for 2-player 8×8/hex8 and for 19×19/Hex; 3 for 3–4 player 8×8/hex8.)

```
┌─────────────────────────────────────────────────────────────────┐
│           LINE PROCESSING (lineLength+ markers in a row)        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  EXACT LENGTH (exactly required length, e.g., 4 on 8×8 2p):     │
│  ─────────────────────────────────────────────────────────────  │
│                                                                 │
│     ○ ─ ○ ─ ○ ─ ○      (4 markers in a line)                    │
│           ↓                                                     │
│     ■ ─ ■ ─ ■ ─ ■      (All become territory)                   │
│                                                                 │
│     Cost: Eliminate ONE RING from any stack you control         │
│                                                                 │
│     NO CHOICE - you must resolve the line                       │
│                                                                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  OVERLENGTH (more than required, e.g., 5+ when lineLength=4):   │
│  ─────────────────────────────────────────────────────────────  │
│                                                                 │
│     ○ ─ ○ ─ ○ ─ ○ ─ ○      (5 markers in a line)                │
│                                                                 │
│     ┌────────────────────────┬────────────────────────┐         │
│     │       OPTION 1         │       OPTION 2         │         │
│     │    (Max Territory)     │    (Save Your Ring)    │         │
│     ├────────────────────────┼────────────────────────┤         │
│     │                        │                        │         │
│     │  ■ ─ ■ ─ ■ ─ ■ ─ ■    │  ■ ─ ■ ─ ■ ─ ■ ─ ○    │           │
│     │                        │                        │         │
│     │  Collapse ALL markers  │  Collapse only        │          │
│     │  (5 territory spaces)  │  required length      │          │
│     │                        │  (lineLength spaces)  │          │
│     │                        │                        │         │
│     │  Cost: 1 ring          │  Cost: NONE           │          │
│     │                        │                        │         │
│     └────────────────────────┴────────────────────────┘         │
│                                                                 │
│     CHOICE: More territory vs. keep your ring                   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**Key insight:** Overlength lines give you a choice - trade rings for territory or play conservatively.

---

## 3. Territory Disconnection

When a region becomes isolated, it can be processed for territory.

```
┌─────────────────────────────────────────────────────────────────┐
│                   TERRITORY DISCONNECTION                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  A region is DISCONNECTED when it's physically cut off from     │
│  the rest of the board by some combination of:                  │
│                                                                 │
│    • Board edges                                                │
│    • Already-collapsed territory spaces                         │
│    • Markers of a SINGLE color, whichever player's              │
│                                                                 │
│  AND at least one player with rings on the board has no stack   │
│  inside it. Stacks are never part of the border.                │
│                                                                 │
│  Example: Blue creates a disconnected region                    │
│  ─────────────────────────────────────────────                  │
│                                                                 │
│     ┌───┬───┬───┬───┬───┐                                       │
│     │ ■ │ ■ │ ■ │ ■ │   │   ■ = Collapsed territory (barrier)   │
│     ├───┼───┼───┼───┼───┤   ● = Blue markers (border)           │
│     │ ● │ · │ · │ ■ │   │   · = Empty cells (the region)        │
│     ├───┼───┼───┼───┼───┤   ▲ = Red stack (inside region)       │
│     │ ● │ · │ ▲ │ ● │   │                                       │
│     ├───┼───┼───┼───┼───┤   The 3 empty cells + Red stack       │
│     │   │ ● │ ● │ ● │   │   form a disconnected region          │
│     └───┴───┴───┴───┴───┘   bordered only by Blue               │
│                                                                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  WHO CAN PROCESS IT?                                            │
│  ─────────────────────                                          │
│                                                                 │
│  The player whose turn it is, whatever the color of the border  │
│  markers. Claiming is optional.                                 │
│                                                                 │
│  PROCESSING COST:                                               │
│  ────────────────                                               │
│                                                                 │
│  • All rings INSIDE the region are eliminated and count for you │
│  • The region becomes your territory, and so do the border      │
│    markers that touch it side-on (not diagonally)               │
│  • You must pay: eliminate your ENTIRE CAP from a stack         │
│    you control OUTSIDE the region                               │
│                                                                 │
│  IMPORTANT: You need TWO stacks outside: one pays, one stays.   │
│  In a sudden death or classic game one is enough.               │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**Key insight:** Territory disconnection is powerful but costs your entire cap from another stack.

---

## 4. Elimination Contexts Summary

Different situations require different elimination costs.

```
┌─────────────────────────────────────────────────────────────────┐
│                    ELIMINATION CONTEXTS                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Context              │ What You Lose    │ From Which Stack     │
│  ─────────────────────┼──────────────────┼──────────────────────│
│                       │                  │                      │
│  LINE PROCESSING      │ ONE ring         │ Any stack you        │
│  (forming a line)     │ from top         │ control              │
│                       │                  │                      │
│  ─────────────────────┼──────────────────┼──────────────────────│
│                       │                  │                      │
│  TERRITORY PROCESSING │ ENTIRE cap       │ Any stack you        │
│  (disconnected region)│ (all your top    │ control OUTSIDE      │
│                       │  rings)          │ the region           │
│                       │                  │                      │
│  ─────────────────────┼──────────────────┼──────────────────────│
│                       │                  │                      │
│  FORCED ELIMINATION   │ ENTIRE cap       │ Any stack you        │
│  (no other moves)     │                  │ control              │
│                       │                  │                      │
│  ─────────────────────┼──────────────────┼──────────────────────│
│                       │                  │                      │
│  MARKER LANDING       │ ONE ring         │ The stack that       │
│  (landing on marker)  │ from top         │ landed               │
│                       │                  │                      │
│  ─────────────────────┼──────────────────┼──────────────────────│
│                       │                  │                      │
│  RECOVERY             │ ONE buried ring  │ Any stack holding    │
│  (no stacks left)     │ of yours         │ one of your rings    │
│                       │                  │                      │
└─────────────────────────────────────────────────────────────────┘
```

**Key insight:** Line processing costs just one ring; territory processing costs your whole cap.

A line costs nothing if you collapse only the required part of a longer line, or if you control no stack.

---

## 5. Victory Conditions At-a-Glance

```
┌─────────────────────────────────────────────────────────────────┐
│                     VICTORY CONDITIONS                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  │
│  │     POINTS      │  │TERRITORY CONTROL│  │LAST PLAYER      │  │
│  │                 │  │                 │  │STANDING         │  │
│  ├─────────────────┤  ├─────────────────┤  ├─────────────────┤  │
│  │                 │  │                 │  │                 │  │
│  │ Reach the target│  │ Control at least│  │ Be the only     │  │
│  │ A turn scores   │  │ floor(spaces /  │  │ player able to  │  │
│  │ rings eliminated│  │ players) + 1    │  │ place, move or  │  │
│  │ × stacks you    │  │ spaces AND more │  │ capture for     │  │
│  │ control at the  │  │ than all others │  │ three rounds in │  │
│  │ end of it       │  │ combined        │  │ a row           │  │
│  │                 │  │                 │  │                 │  │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘  │
│                                                                 │
│  Checked at the end of each turn. ANY ONE of these wins.        │
│  Last player standing is declared at the start of the winner's  │
│  next turn.                                                     │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

In a classic game there are no points: eliminating enough rings wins instead (RR-CANON-R061).

Decided on 29 December 2026, not yet in the game: with three and four players more than 2/5 or 1/3 of the board will win by territory, without "more than all others combined", and a region can be claimed only if at most one player has stacks in it (RR-CANON-R064 and R147).

Decided on 29 December 2026, not yet in the game: a full round without a real move will also end the game, and the most territory wins. Placing one ring on an empty space and losing it on a marker is not a real move, unless the turn also forms a line or claims a region. It counts toward that ending only if you had no real move (RR-CANON-R174).

---

## Usage Notes

These diagrams can be:

1. Embedded in the tutorial mode
2. Shown as tooltips in the game UI
3. Linked from the teaching overlay
4. Printed as a quick reference card

For the interactive game UI, consider converting these to SVG or React components
for better presentation and potential animation.
