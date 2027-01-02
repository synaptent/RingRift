# Learn RingRift in 2 Minutes

> **TL;DR:** Place rings, move stacks, leave markers, form lines, claim territory. First to score enough points for eliminated rings or to control enough territory wins, or be the last player able to play.

---

## The 3 Core Concepts

### 1. Stacks & Control

```
     You control       Enemy controls
     ┌───┐             ┌───┐
     │ R │ ← top       │ B │ ← top
     │ R │             │ B │
     │ B │             │ R │ ← buried (yours!)
     └───┘             └───┘
```

- **Stacks** are piles of rings on one cell
- **You control** stacks where YOUR color is on top
- Move only stacks you control; buried rings can resurface later

### 2. Movement & Markers

```
BEFORE                    AFTER
  A     B     C            A     B     C
┌───┐ ┌───┐ ┌───┐       ┌───┐ ┌───┐ ┌───┐
│ R │ │   │ │   │  ──►  │ ● │ │   │ │ R │
│ R │ │   │ │   │       │   │ │   │ │ R │
└───┘ └───┘ └───┘       └───┘ └───┘ └───┘
                          ↑
                       marker left behind
```

- Move in a straight line (min distance = stack height)
- You **leave a marker** where you started
- **On 8×8 and Hex8:** in a **Skilled** game a stack of two or more rings that **jumps** may leave its **top or bottom ring** there instead, in an **Expert** game also when it moves. It is a stack of its own, for the player of its colour, and nobody can jump it again this turn. **Simple** games leave this out ([details](../rules/STANDARD_RULES.md#the-three-rulesets))
- Land on a marker? It's removed and your **top ring is eliminated**
- Pass over an opponent's marker: it becomes yours. Pass over your own: that space becomes your territory
- You can't cross stacks or territory
- Placed rings this turn? Move **that** stack

### 3. Lines & Territory

```
4 markers in a row = LINE! (8×8 2-player)     →    Collapses to TERRITORY
┌───┐ ┌───┐ ┌───┐ ┌───┐           ┌───┐ ┌───┐ ┌───┐ ┌───┐
│ ● │ │ ● │ │ ● │ │ ● │    ──►    │ ▓ │ │ ▓ │ │ ▓ │ │ ▓ │
└───┘ └───┘ └───┘ └───┘           └───┘ └───┘ └───┘ └───┘
                                   permanent, blocks movement
```

- **4+ markers in a row** = line (3+ in 3–4p on 8×8/hex8)
- Costs: you must **eliminate 1 ring** from the top of any stack you control
- Longer line? You may collapse just the required length and pay nothing
- Sealed-off region that some player has no stack in? You may claim it by eliminating **all your top rings** of one stack outside it. Another stack must be left
- Territory is **permanent** and counts toward victory

---

## Victory (Pick One)

| Path                  | What You Need                                                                                                                                                                                                                                                |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Points**            | Each turn scores the rings you eliminated × the stacks you control when it ends (on 8×8 2-player 36, 60, 72 win in a Simple, Skilled and Expert game)                                                                                                        |
| **Territory Control** | Own at least half the board with two players, and more than your opponent; 3/8 with three, 3/10 with four (32 on 8×8 2-player, then 24 and 20). Other boards with 3 or 4 players have [their own numbers](../rules/STANDARD_RULES.md#three-and-four-players) |
| **Last Standing**     | Be the only player who really places, moves or captures for three rounds in a row                                                                                                                                                                            |

With three or four players, on every board except the large hexagon, you can claim an area only if at most one player has stacks in it ([details](../rules/STANDARD_RULES.md#three-and-four-players)).

A full round in which nobody makes a real move ends the game, and the most territory wins. Placing one ring on an empty space and losing it on a marker is not a real move, unless the turn also forms a line or claims an area. Classic games do not have this ([details](../rules/STANDARD_RULES.md#a-lost-single-ring)).

---

## Captures (Bonus Mechanic)

```
Jump over a stack → take their top ring

BEFORE                      AFTER
  A     B     C               A     B     C
┌───┐ ┌───┐ ┌───┐          ┌───┐ ┌───┐ ┌───┐
│ R │ │ B │ │   │   ──►    │ ● │ │ B │ │ R │
│ R │ │ B │ │   │          │   │ │   │ │ R │
└───┘ └───┘ └───┘          └───┘ └───┘ │ B │ ← captured!
                                       └───┘
```

- **Overtake** = jump in a straight line over one stack, yours or an opponent's, near or far. Your cap must be at least as tall as its cap, and you must land at least your stack's height from where you started
- Captured ring goes to **bottom** of your stack (stays in play)
- **Chain captures** are mandatory once started

## If You Get Stuck

- **You have stacks but can't place, move or capture:** eliminate all your top rings of one of your stacks, unless you claim a sealed-off area this turn
- **You have no stacks:** if you have a marker and a ring buried in some stack, you may come back by sliding a marker

---

## Quick Reference Card

| Term          | Meaning                                     |
| ------------- | ------------------------------------------- |
| **Stack**     | Pile of rings; top ring = controller        |
| **Marker**    | Colored dot left when you move              |
| **Territory** | Collapsed space; permanent, blocks movement |
| **Cap**       | Consecutive top rings of same color         |
| **Overtake**  | Capture by jumping over a stack             |

---

## Ready to Play?

🎮 **[Play Now at ringrift.ai](https://ringrift.ai)**

📖 **[Full Rules](../rules/HUMAN_RULES.md)** for complete details

🎯 **Sandbox Mode** to practice without opponents
