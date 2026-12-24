# Guided First Game Tutorial

This tutorial walks you through five basic steps in RingRift, teaching core mechanics step by step.

## Prerequisites

- Open the sandbox at [ringrift.ai](https://ringrift.ai) or run locally
- Select **8×8 board** with **2 players**
- Start with an empty board

---

## Step 1: Ring Placement

**Goal:** Place your first stack on the board

### What to Do

1. Click any empty cell
2. Place 1 ring of your color (up to 3 are allowed)

### What You Learn

- Rings start in your "hand" (18 total on 8×8)
- Place 1-3 rings on an empty cell, or 1 ring on top of any existing stack
- **Rule:** The stack you place on must be able to move or capture, because you must move it **in the same turn**

```
Place near the center for flexibility:

      1   2   3   4   5   6   7   8
    ┌───┬───┬───┬───┬───┬───┬───┬───┐
  4 │   │   │   │ R │   │   │   │   │  ← Place 1 ring here
    └───┴───┴───┴───┴───┴───┴───┴───┘
```

---

## Step 2: Movement & Markers

**Goal:** Move your stack and observe the marker

### What to Do

1. Still in the same turn, click the stack you just placed
2. Click a destination in a straight line, at least 1 cell away (your stack height)
3. Your opponent now takes a full turn (or play both sides in the sandbox)

### What You Learn

- Movement distance must be ≥ stack height
- A **marker** of your color is left at the starting cell
- Markers stay on the board and can form lines later
- Passing over an opponent's marker turns it into yours; passing over your own turns that cell into your territory

```
Move 1 cell (your stack height is 1):

BEFORE                         AFTER
      3   4   5                      3   4   5
    ┌───┬───┬───┐                  ┌───┬───┬───┐
  4 │   │ R │   │       ──►      4 │   │ ● │   │  ← marker left behind
    ├───┼───┼───┤                  ├───┼───┼───┤
  5 │   │   │   │                5 │   │ R │   │  ← stack moved here
    └───┴───┴───┘                  └───┴───┴───┘
```

---

## Step 3: Building Toward a Line

**Goal:** Continue moving to create a row of markers

### What to Do

1. On your next turn, skip placement and move the same stack 1 cell further in the same direction
2. Leave another marker, building toward 4 in a row

### What You Learn

- Placing is optional while one of your stacks can move or capture
- A line needs markers on neighboring cells, with no gaps, so short stacks build lines more easily than tall ones
- Each move extends your marker trail

```
Move 1 cell again:

      3   4   5
    ┌───┬───┬───┐
  4 │   │ ● │   │  ← first marker
    ├───┼───┼───┤
  5 │   │ ● │   │  ← second marker (new!)
    ├───┼───┼───┤
  6 │   │ R │   │  ← stack now here
    └───┴───┴───┘

You now have 2 markers in a row!
```

---

## Step 4: First Capture

**Goal:** Capture an opponent's ring

### Setup

Line your stack up with another stack, with a clear path and a valid landing space beyond it (empty or marker).

### What to Do

1. Click your stack
2. Click the cell **beyond** that stack
3. Watch your stack jump over and capture

### What You Learn

- Jump in a straight line over exactly one stack, yours or an opponent's. It need not be next to you
- Your cap (your rings in a row from the top) must be at least as tall as its cap
- You must land at least your stack's height from where you started
- Captured ring goes to **bottom** of your stack
- Your stack is now taller, so it must move farther (at least 3 cells here)
- If your stack can capture again from where it landed, it must

```
Your 2-stack at e5, opponent 1-stack at e6:

BEFORE                         AFTER
      4   5   6                      4   5   6
    ┌───┬───┬───┐                  ┌───┬───┬───┐
  5 │   │ R │   │       ──►      5 │   │ ● │   │  ← marker
    │   │ R │   │                  │   │   │   │
    ├───┼───┼───┤                  ├───┼───┼───┤
  6 │   │ B │   │ ← enemy        6 │   │   │   │  ← enemy stack gone (it had one ring)
    ├───┼───┼───┤                  ├───┼───┼───┤
  7 │   │   │   │                7 │   │ R │   │  ← your stack landed
    │   │   │   │                  │   │ R │   │
    │   │   │   │                  │   │ B │   │  ← captured ring at bottom!
    └───┴───┴───┘                  └───┴───┴───┘
```

---

## Step 5: Line Completion

**Goal:** Complete a line of 4 markers and claim territory

### Setup

Maneuver to complete a row/column/diagonal of 4+ markers

### What to Do

1. Move your stack to leave the 4th marker in a row
2. **Line processing triggers (forced)**
3. Choose which stack pays (any stack you control)
4. Watch markers collapse to territory

### What You Learn

- 4+ markers in a row = line (on 8×8 2-player)
- Lines collapse to permanent territory
- **Cost:** You must eliminate 1 ring from the top of any stack you control. Here another stack pays, because the single ring would be used up
- If the line is longer than 4, you may instead collapse any 4 in a row and pay nothing

```
Move from row 7 to row 8 and leave the 4th marker:

BEFORE (3 markers)              AFTER (line collapses!)
      3   4   5                      3   4   5
    ┌───┬───┬───┐                  ┌───┬───┬───┐
  4 │   │ ● │   │                4 │   │ ▓ │   │  ← territory!
    ├───┼───┼───┤                  ├───┼───┼───┤
  5 │   │ ● │   │     ──►        5 │   │ ▓ │   │  ← territory!
    ├───┼───┼───┤                  ├───┼───┼───┤
  6 │   │ ● │   │                6 │   │ ▓ │   │  ← territory!
    ├───┼───┼───┤                  ├───┼───┼───┤
  7 │   │ R │   │                7 │   │ ▓ │   │  ← territory!
    ├───┼───┼───┤                  ├───┼───┼───┤
  8 │   │   │   │                8 │   │ R │   │  ← stack moved here
    └───┴───┴───┘                  └───┴───┴───┘
```

---

## You've Learned the Core Game!

### Mechanics Covered

1. **Ring Placement** - Building your initial position
2. **Movement** - Moving stacks, leaving markers
3. **Markers** - Building patterns for lines
4. **Captures** - Overtaking opponent stacks
5. **Lines & Territory** - Converting markers to permanent control

### What's Next?

| Concept                | When It Happens                                                                                                                                                                                                        |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Chain Captures**     | After any capture, if your stack can capture again, it must. You choose which jump                                                                                                                                     |
| **Territory Regions**  | When markers of one color, territory and board edges enclose an area, and at least one player with rings on the board has no stack in it. You may claim it at the cost of the entire cap of one of your stacks outside |
| **Forced Elimination** | When you control stacks but cannot place, move or capture, you eliminate the entire cap of one of them                                                                                                                 |
| **Recovery**           | When you control no stacks but have a marker and a buried ring, you may slide a marker to fight back                                                                                                                   |
| **Victory**            | Reach the ring elimination or territory target, or be the only player able to play for three rounds in a row                                                                                                           |

---

## Practice Scenarios

Load these from the sandbox scenario menu:

1. **"First Capture Tutorial"** - Practice basic captures
2. **"Chain Capture Tutorial"** - Learn mandatory chain mechanics
3. **"Line Completion Tutorial"** - Practice line formation
4. **"Territory Disconnection"** - Learn region claiming

---

## Quick Reference

| Term         | Meaning                             |
| ------------ | ----------------------------------- |
| Stack height | Number of rings in the stack        |
| Cap height   | Consecutive top rings of same color |
| Marker       | Dot left when stack moves           |
| Line         | 4+ markers in a row (8×8 2p)        |
| Territory    | Collapsed permanent space           |

**Ready for a real game?** [Play at ringrift.ai](https://ringrift.ai)
