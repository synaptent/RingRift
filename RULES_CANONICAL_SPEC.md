# RingRift Canonical Rules Specification

> **Version:** 1.0 | **Last Updated:** 2026-12-23 | **Status:** Active
>
> - This document is the **rules-level canonical spec** for RingRift semantics and the single source of truth for rules behaviour. It normalizes the narrative sources into precise, implementation-ready constraints.
> - It defines **RR-CANON-RXXX** rule IDs for core invariants, resources, turn/phase structure, line/territory semantics, and victory conditions.
> - It intentionally **does not** re-specify the engine API or Move/decision/WebSocket lifecycle. For those, see:
>   - [`docs/architecture/CANONICAL_ENGINE_API.md` §3.9–3.10](docs/architecture/CANONICAL_ENGINE_API.md) for `Move`, `PendingDecision`, `PlayerChoice*`, WebSocket payloads, and the orchestrator-backed decision loop.
>   - `src/shared/types/game.ts` and `src/shared/engine/orchestration/types.ts` for the canonical type definitions.
> - **Single Source of Truth (SSoT):** The canonical rules defined in this document are the **ultimate authority** for RingRift game semantics. All implementations—TypeScript shared engine, Python AI service, client sandbox, replay systems, and any future engines—must derive from and faithfully implement these canonical rules.
> - **Implementation hierarchy:**
>   - **This file** (`RULES_CANONICAL_SPEC.md`) is the _normative_ rules SSoT: when behaviour is in doubt, the RR‑CANON‑RXXX rules here win.
>   - **TS shared engine** (`src/shared/engine/**`) is the _primary executable derivation_ of this spec. If the TS engine and this document ever disagree, that is a bug and the TS engine code must be updated to match the canonical rules described here.
>   - **Python AI service** (`ai-service/app/**`) is a _host adapter_ that must mirror the canonical rules. If Python disagrees with the canonical rules or the validated TS engine behaviour, Python must be updated—never the other way around.
>   - **Client sandbox, replay, and other hosts** similarly derive from the canonical rules via the shared engine; they must not introduce independent rules semantics.
>
> **How to use this doc.** Start with the quick map below, then jump to the relevant section; keep the Compact Spec open for concise semantics and use the Complete Rules for narrative/examples.
> **Recording changes.** When rules change, edit the RR-CANON rule itself and keep its ID; the history is in version control.
>
> **Purpose.** This document is a normalization of the RingRift rules for engine/AI implementation and verification. It reconciles [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) ("Complete Rules") and [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) ("Compact Spec") into a single canonical, implementation-ready ruleset.

The canonical rules here are binding whenever the two source documents diverge. For each rule we provide:

- A stable rule identifier `RR-CANON-RXXX`.
- A precise statement of the rule.
- Applicability (all versions vs version-specific).
- References into the Complete and Compact docs.

**Quick navigation**

- §1–2 Components and game state
- §3 Resources and scoring thresholds
- §4 Turn/phase structure (with blocked players and forced elimination)
- §5 Placement, movement, capture and recovery
- §6 Lines
- §7 Territory
- §8 Victory, game end and ranking
- §9 Determinism and termination
- §10–12 Variants, relationship to the other documents, judgment calls

**Which document wins.** This document wins over every other rules text. If it is silent, the Compact Spec comes next, then the Complete Rules. `docs/rules/HUMAN_RULES.md`, `docs/GAME_RULES.md` and all in-app help are summaries: they never define or override a rule. Judgment calls are explained in Sections 11 and 12.

---

## 0. Conventions

- **Players.** 2–4 players; 3-player games are the default in all examples.
- **Board types.**
  - `square8`: 8×8 orthogonal grid (64 cells).
  - `square19`: 19×19 orthogonal grid (361 cells).
  - `hex8`: hex board with radius 4 (61 cells) - parallel to square8.
  - `hexagonal`: hex board with radius 12 (469 cells) - parallel to square19.
- **Notation.**
  - "Stack" = one or more rings in a single cell.
  - "Cap" = all consecutive rings from the top of a stack belonging to the controlling player.
  - "Eliminated ring" = ring permanently removed from the board and credited to a player.
  - "Collapsed space" = permanently claimed territory cell, impassable to movement and capture.
- **Version parameters.** Unless otherwise stated, all numeric length thresholds (line length, victory thresholds, etc.) come from the board-type configuration in RR-CANON-R001.
- **2-player balancing (pie rule).** In 2‑player games only, after Player 1’s first completed turn from the canonical empty starting position, Player 2 has a one-time option to **swap sides** (RR‑CANON‑R180). It is an optional rule and is off by default.

---

## 1. Entities and Components

### 1.1 Board types and geometry

- **[RR-CANON-R001] Board type configuration.**
  - For each `BoardType ∈ { square8, square19, hex8, hexagonal }`, define:
    - `size`, `totalSpaces`, `ringsPerPlayer`, `lineLength`, `movementAdjacency`, `lineAdjacency`, `territoryAdjacency`, `boardGeometry` exactly as in the table in the Compact Spec (§1.1).
  - **A tested option, not a default board:** `square10`, 10×10 with 100 spaces, 36 rings per player and line length 4 for any number of players. Movement and lines go in 8 directions, Territory connects in 4. It exists on the practice board only: [STANDARD_RULES](docs/rules/STANDARD_RULES.md#a-tested-option-the-10x10-board).
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §1.1; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§1.2.1, 16.10.

- **[RR-CANON-R002] Coordinate systems.**
  - Square boards use integer coordinates `(x,y)` with `0 ≤ x,y < size`.
  - Hex boards (`hex8`, `hexagonal`) use cube coordinates `(x,y,z)` with `x + y + z = 0` and `max(|x|,|y|,|z|) ≤ radius`.
    - `hex8`: radius = 4, bounding box = 9×9
    - `hexagonal`: radius = 12, bounding box = 25×25
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §1.1.

- **[RR-CANON-R003] Adjacency relations.**
  - Movement and line directions use `movementAdjacency` / `lineAdjacency` from RR-CANON-R001.
  - Territory connectivity uses `territoryAdjacency` from RR-CANON-R001.
  - Straight-line rays along these directions are used for movement, capture, and line detection.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §§1.2, 3, 4, 5; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§2.1, 3.1, 8, 11, 12, 16.9.4.1.

### 1.2 Players and identifiers

- **[RR-CANON-R010] Player identifiers.**
  - Each player has a unique `PlayerId`.
  - Exactly 2–4 players participate. Examples use 3 unless they say otherwise; the default games on the small boards have 2 (RR-CANON-R063).
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §1.4, §7; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§1.1, 1.2, 13, 15.1, 19×19/8×8 setup sections.

### 1.3 Rings, stacks, and control

- **[RR-CANON-R020] Rings per player (own-colour supply cap).**
  - Each player P has a fixed personal supply of rings of P's **own colour**. Standard games (RR-CANON-R063) use:
    - `square8`: 24 rings.
    - `square19`: 72 rings.
    - `hex8`: 24 rings with two players, 15 with three or four.
    - `hexagonal`: 120 rings with two players, 96 with three or four.
  - Classic games use 18 rings on `square8` and `hex8` with any number of players. The table in the Compact Spec (§1.1) lists these classic values. A game that differs from them stores its number in `rulesOptions.ringsPerPlayer`.
  - At all times, the total number of rings of P's colour that are **in play** (on the board in any stack, regardless of which player currently controls those stacks, plus in P's hand) must be ≤ this `ringsPerPlayer` value for the chosen board type.
  - Rings of other colours that P has captured and that are buried in stacks P controls **do not** count against P's `ringsPerPlayer` cap; they continue to belong, by colour, to their original owners for conservation, elimination, and victory accounting.
  - Eliminated rings of P's colour are permanently out of play and do not refresh or expand P's supply beyond `ringsPerPlayer`; they only change how much of that fixed supply is currently eliminated versus still in play.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §1.1, §7.1; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§1.2.1, 3.2.1, 16.3–16.4, 16.9.2.

- **[RR-CANON-R021] Stack definition.**
  - A stack is an ordered sequence of one or more rings on a single board cell.
  - Each stack has one physical order, with its controller at the top. TypeScript memory, shared contract vectors and shared replay JSON list rings **top first** (index 0). Python memory, native Python snapshots and raw AI service request bodies list rings **bottom first** (top at the last index). Reverse exactly once at the boundary. For example the same stack held by player 1 reads [1, 1, 2] in a TypeScript replay and [2, 1, 1] at the Python AI endpoint. The controller, height and cap must agree with the complete sequence.
  - A cell may contain **either** a stack, **or** a marker, **or** be empty, **or** be collapsed; never more than one of these simultaneously.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §1.4; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§5–7.

- **[RR-CANON-R022] Control and cap height.**
  - `controllingPlayer` of a stack is the color of its top ring.
  - `stackHeight = rings.length`.
  - `capHeight` is the number of consecutive rings from the top that belong to `controllingPlayer`.
  - **Invariant:** At the end of any turn or phase, `capHeight >= 1` for all existing stacks. A `capHeight` of 0 is only valid as a transient intermediate state during move application (e.g., during capture processing before ownership transfer completes). Once ownership transfers to a new controlling player, their `capHeight` is recomputed and must be >= 1.
  - **Single-ring elimination (for line processing):** When rules require eliminating "one ring" for line processing, P may choose **any** ring from **any** stack P controls—including a height-1 standalone ring. The ring is removed from the top of the chosen stack. If this empties the stack, the stack is removed; if buried rings remain, control transfers to the new top ring's owner.
  - **Entire cap elimination (for territory processing):** When territory processing requires eliminating the "entire cap" or "stack cap", this means eliminating all consecutive top rings of the controlling color. **All controlled stacks are eligible cap targets for territory processing**, including: (1) **multicolor stacks** (P's rings on top with other players' rings buried beneath), (2) **single-color stacks of height > 1** consisting entirely of P's colour, and (3) **height-1 standalone rings**. For multicolor stacks, eliminating the cap exposes the buried rings of other colours. For single-color stacks (any height), this eliminates all rings and removes the stack entirely.
  - **Entire cap elimination (for forced elimination):** When forced elimination occurs (player had no valid actions but still controls stacks), P must eliminate the entire cap from **any** controlled stack—**including height-1 standalone rings**. All controlled stacks are eligible targets for forced elimination, regardless of height or composition.
  - Control changes whenever the top ring changes color (due to overtaking or elimination).
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §1.4; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§5.1–5.3, 7.2, 15.4 Q16.

- **[RR-CANON-R023] Stack mutation operations.**
  - Legal stack mutations are limited to:
    - Adding rings at the **top** via placement.
    - Adding rings at the **bottom** via overtaking capture.
    - Removing the **top ring** of a stack via overtaking capture.
    - Removing **one ring** from the top of a controlled stack via line processing elimination (any controlled stack eligible, including standalone rings).
    - Removing an **entire cap** via territory processing (any controlled stack eligible, including standalone rings).
    - Removing an **entire cap** via forced elimination (any controlled stack eligible, including standalone rings).
    - Removing all rings in a region during territory collapse.
    - Removing the **top ring** of a stack that has just landed on a marker (RR-CANON-R092, R102).
    - Extracting a player's **bottommost buried ring** as a recovery cost (RR-CANON-R113, R114).
    - Removing the **top ring** of a stack hit by a stack-strike (RR-CANON-R112(b2)).
  - Stacks may **never** be split or reordered in any other way.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §§2–4, 5, 6; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§5–7, 9–12, 15.4 Q1.

### 1.4 Markers and collapsed spaces

- **[RR-CANON-R030] Marker definition.**
  - A marker is a color token occupying a cell that is not currently a stack or collapsed space.
  - Each marker belongs to exactly one player.
  - Markers are created only as departure markers from movement/capture (RR-CANON-R092, R102). A recovery slide moves an existing marker (RR-CANON-R111).
  - Markers may be flipped to another player or collapsed into Territory as movement/capture passes over them.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §§1.4, 3.2, 4.1; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§3.2.2, 8, 11, 12, 16.5–16.6.

- **[RR-CANON-R031] Collapsed spaces.**
  - A collapsed space is a cell permanently claimed as Territory by exactly one player.
  - Collapsed spaces may not contain stacks or markers, may not be moved through, and act as barriers for both movement and Territory connectivity.
  - Collapsed spaces are created only by:
    - A stack passing over one of its mover's own markers (RR-CANON-R092, R102).
    - Line processing (RR-CANON-R120–R122), including a line collapsed by a recovery slide (RR-CANON-R112).
    - Territory region processing (RR-CANON-R140–R145).
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §§1.4, 3–6; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§2.4, 3.1, 11–12, 16.8.

### 1.5 Regions and Territories

- **[RR-CANON-R040] Region for Territory processing.**
  - Regions are found once for each possible **wall colour** B: "no colour", and each player who has markers on the board.
  - For a given B, a **region** is a maximal set of cells, connected via `territoryAdjacency`, that are neither collapsed nor occupied by a marker of B. Collapsed spaces of any owner, board edges and B's markers are therefore its walls.
  - Regions may contain empty cells, markers of colours other than B, and stacks. Stacks never act as walls.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §6.1; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§12.1–12.2, 15.4 Q15.

- **[RR-CANON-R041] Territory counts.**
  - Each player `P` has an integer `territorySpaces[P]` = number of collapsed spaces whose owner is `P`.
  - This is used for Territory-victory and stalemate tiebreaks.
  - **Crediting rule:** Whenever any turn action causes a space to collapse (via marker path processing, line processing, or territory region processing), the acting player's `territorySpaces` must be incremented by the number of newly collapsed spaces.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §§1.4, 7.2, 7.4; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§11–13.2, 13.4.

---

## 2. Core Game State

- **[RR-CANON-R050] BoardState fields.**
  - Canonical `BoardState` must at minimum contain:
    - `stacks: Map<PosKey, RingStack>`.
    - `markers: Map<PosKey, MarkerInfo>`.
    - `collapsedSpaces: Map<PosKey, PlayerId>`.
    - Optionally cached: territories, formedLines, etc.
    - Board metadata: `size`, `type`.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §1.4; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§3–12.

- **[RR-CANON-R051] GameState fields.**
  - Canonical `GameState` must at minimum contain:
    - Board type and `BoardState`.
    - Per-player data:
      - `ringsInHand`.
      - `eliminatedRings` (credited to that player).
      - `territorySpaces`.
    - Turn/phase: `currentPlayer`, `currentPhase` ∈ { `ring_placement`, `movement`, `capture`, `chain_capture`, `line_processing`, `territory_processing`, `forced_elimination` } during active play, and `game_over` once victory/stalemate is reached. `game_over` is terminal-only and MUST NOT be used for move recording or phase traversal.
    - Victory metadata: `totalRingsInPlay`, `totalRingsEliminated`, `victoryThreshold`, `territoryVictoryMinimum` (and legacy `territoryVictoryThreshold` for backward compatibility).
    - History: `moveHistory` (implementation-defined structure).
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §1.4, §2, §7; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§4, 13, 15.2.

- **[RR-CANON-R052] State validity invariants.**
  - For any valid state:
    - Each cell is in exactly one of: empty, marker, stack, collapsed.
    - No ring appears in more than one place; ring counts across stacks, hands, and eliminated totals never exceed initial rings per player.
    - `stackHeight` and `capHeight` for every stack are consistent with the ring list and top ring.
    - `totalRingsInPlay` = initial sum of rings for all players.
    - For each player `P`,
      - `ringsInHand[P]` + (rings in stacks owned by `P` + rings belonging to `P` buried in others' stacks) + rings credited in `eliminatedRings` for all causing players = initial rings for `P`.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §§1, 2, 4, 6–7, 9; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§3–13, 15.4 Q6, Q10, Q16.

---

## 3. Resources and Scoring

- **[RR-CANON-R060] Ring-elimination accounting.**
  - When a ring is eliminated (via a line cost, a region collapse and its cost, landing on a marker, forced elimination, a recovery cost, a stack-strike, or stalemate conversion of rings in hand), it is:
    - Removed from the board or from `ringsInHand`.
    - Credited to a **causing player** `P` as part of `P.eliminatedRingsTotal`.
  - Eliminated rings from any color (including self-elimination) contribute to the causing player's elimination total. The causing player is always the player whose turn it is; stalemate conversion credits each player with their own hand.
  - **Rings you pay count for you.** Every ring P pays as a cost (line, region, marker landing, forced elimination or recovery) is credited to P. In a standard game it also scores (RR-CANON-R063), except in a forced elimination; in a classic game it moves P closer to an elimination victory. This is deliberate (Section 12.8).
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §§1.4, 5–7, 9; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§9.2, 11–13, 15.4 Q6, Q11–Q12.

- **[RR-CANON-R061] Ring-elimination victory threshold (classic games).**
  - This threshold decides classic games only: those without `rulesOptions.scoring`, which includes every game started before the standard rules of 28 December 2026. In standard games no number of eliminated rings wins by itself; points do (RR-CANON-R063).
  - `victoryThreshold = round((2/3) × ringsPerPlayer + (1/3) × opponentsCombinedStartingRings)`
  - Where:
    - `ringsPerPlayer` = starting rings in hand for this player (from board config)
    - `opponentsCombinedStartingRings` = `ringsPerPlayer × (numPlayers - 1)`
  - Simplified formula: `victoryThreshold = round(ringsPerPlayer × (2/3 + 1/3 × (numPlayers - 1)))`
  - **Implementation note**: Use `round()` instead of `floor()` to avoid floating-point precision errors (e.g., `18 × 5/3 = 29.999...` would incorrectly floor to 29).
  - For standard board configurations with N players:
    - `square8` (18 rings/player):
      - 2 players: `round(18 × (2/3 + 1/3 × 1)) = round(18 × 1) = 18`
      - 3 players: `round(18 × (2/3 + 1/3 × 2)) = round(18 × 4/3) = 24`
      - 4 players: `round(18 × (2/3 + 1/3 × 3)) = round(18 × 5/3) = 30`
    - `hex8` (18 rings/player): the same as `square8` (18, 24, 30).
    - `square19` (72 rings/player):
      - 2 players: `round(72 × 1) = 72`
      - 3 players: `round(72 × 4/3) = 96`
      - 4 players: `round(72 × 5/3) = 120`
    - `hexagonal` (96 rings/player):
      - 2 players: `round(96 × 1) = 96`
      - 3 players: `round(96 × 4/3) = 128`
      - 4 players: `round(96 × 5/3) = 160`
  - A player wins by elimination when their credited eliminated ring total reaches or exceeds `victoryThreshold`.
  - Rationale: In multi-player games, a player must eliminate more rings to win, proportional to the total rings controlled by opponents.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §1.4, §7.1; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§1.3, 13.1, 16.3, 16.9.4.5.

- **[RR-CANON-R062] Territory-control victory threshold (v2).**
  - `territoryVictoryMinimum = floor(totalSpaces / numPlayers) + 1`.
  - A player P wins by Territory when BOTH conditions are satisfied:
    1. `territorySpaces[P] >= territoryVictoryMinimum`
    2. `territorySpaces[P] > sum(territorySpaces[Q])` for all opponents Q ≠ P
  - This dual-condition rule makes territory victory achievable in multiplayer games (where >50% is impossible) while requiring clear dominance.
  - **This is the rule of classic games.** In standard games with three or four players RR-CANON-R064 replaces both conditions by one land target. With two players both conditions stay, and a new game stores half of the board, rounded up, as the minimum where that is less (RR-CANON-R064).
  - Legacy: The old `territoryVictoryThreshold = floor(totalSpaces / 2) + 1` is maintained for backward compatibility with 2-player serialized states but is not used for victory checks.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §1.4, §7.2; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§13.2, 16.2.

- **[RR-CANON-R064] Land target (standard games).**
  - **Status:** decided by the project owner on 29 December 2026 as an official rule for every board, to stay unless test games speak against it. Every new standard game with three or four players has it: `rulesOptions.landTarget = 'alone'`. The older `rulesOptions.territoryRules = 'land-target'` means this rule and RR-CANON-R147. Every game without either option, so also every classic game, follows RR-CANON-R062.
  - **New games on the small boards** (`square8`, `hex8`), decided on 2 January 2027: a player wins by Territory by owning **1/2 of all spaces with two players, 3/8 with three and 3/10 with four, rounded up**.
  - **The formula without a stored number** is older: more than 2 / (players + 2) of all spaces, in numbers `floor(2 × totalSpaces / (numPlayers + 2)) + 1`. A game whose number differs stores it in `rulesOptions.landSpaces`, so games started before keep theirs.
  - **Most boards have their own numbers** since 1 January 2027, chosen with their rings and points in test games: with three / four players `hex8` **23 / 19** spaces, `square19` **136 / 109** and `hexagonal` **149 / 141**. A game that differs from the formula stores its number in `rulesOptions.landSpaces`. A game without it follows the formula.
  - **Nothing else is needed.** Condition 2 of RR-CANON-R062 (more than all opponents together) is dropped.
  - **Two players:** half of the board rounded up is enough, on every board, if it is **more than the opponent owns** (condition 2 of RR-CANON-R062). With exactly half each nobody has won.
  - Spaces needed with 2 / 3 / 4 players: `square8` 32 / 24 / 20, `hex8` 31 / 23 / 19, `square19` 181 / 136 / 109, `hexagonal` 235 / 149 / 141. The older formula gives 33 / 26 / 22, 31 / 25 / 21, 181 / 145 / 121 and 235 / 188 / 157.
  - It has its own points targets for three and four players (RR-CANON-R063). How games end with and without RR-CANON-R147: [STANDARD_RULES](docs/rules/STANDARD_RULES.md#three-and-four-players).

- **[RR-CANON-R063] Points: rings times stacks (standard games).**
  - Every new game is a standard game unless the players choose otherwise. It stores `rulesOptions.scoring = 'multiplier'` and `rulesOptions.pointsTarget`.
  - **Points for a turn = rings credited to P during the turn (RR-CANON-R060) × stacks P controls when the turn ends.** The turn ends after movement, captures, lines, claims and every ring paid for them. Stacks are counted once, at that moment.
  - A turn that ends without a stack scores 0. A forced elimination (RR-CANON-R100) scores 0. A payment in a recovery counts like any other ring.
  - Points and eliminated rings are kept apart: `turnPoints` holds the points, `eliminatedRings` stays the true number of rings.
  - **Three rulesets** on `square8` and `hex8`, decided by the project owner on 2 January 2027, each for two, three and four players:

    | Ruleset     | Leaving a ring (R092, R102) | Claims (RR-CANON-R143)         | Recovery (RR-CANON-R110)   | `square8`, 2 / 3 / 4 players | `hex8`        |
    | ----------- | --------------------------- | ------------------------------ | -------------------------- | ---------------------------- | ------------- |
    | **Simple**  | never                       | keep a stack                   | `'no-placement'`           | 36 / 30 / 24                 | 60 / 27 / 30  |
    | **Skilled** | at jumps                    | a stack at the start           | `'empty-hand'`             | 60 / 42 / 36                 | 96 / 48 / 48  |
    | **Expert**  | at moves and jumps          | any when somebody is far ahead | `'empty-hand-or-no-stack'` | 72 / 54 / 48                 | 120 / 60 / 60 |

    Rings are those of RR-CANON-R020. The points may still be raised after more test games.

  - Points that win on the other boards, with a claim that must keep a stack:

    | Board                                                                    | Rings, 2 / 3 / 4 players | Points          | State                    |
    | ------------------------------------------------------------------------ | ------------------------ | --------------- | ------------------------ |
    | `square19`                                                               | 72                       | 192 / 144 / 108 | decided                  |
    | `hexagonal`                                                              | 120 / 96 / 96            | 720 / 360 / 240 | provisional with 3 and 4 |
    | `square8`, joined sides ([STANDARD_RULES](docs/rules/STANDARD_RULES.md)) | 24, two players          | 54              | decided                  |
    | `square8`, joined sides and corners                                      | 24, two players          | 60              | being tested             |

  - Games of three and four also have RR-CANON-R064 and R174, and R147 on every board except `hexagonal`.
  - The source of both tables is `src/shared/engine/standardRules.ts`. A game keeps the numbers it was started with.
  - References: [`docs/rules/STANDARD_RULES.md`](docs/rules/STANDARD_RULES.md); [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §7.1; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §13.1.

---

## 4. Turn / Phase / Step Structure

- **[RR-CANON-R070] Turn phases.**
  - A full turn for `currentPlayer = P` consists of the following ordered phases:
    1. Optional/conditional **ring placement**.
    2. Mandatory **movement** if any legal movement or capture exists.
    3. Optional start of **overtaking capture from the moved stack's landing position only** (see RR-CANON-R093), then mandatory chain continuation while legal.
    4. **Line processing** (zero or more lines).
    5. **Territory disconnection processing** (zero or more regions).
    6. **Forced elimination** (conditional): entered only if P is blocked (RR-CANON-R072), changed nothing on the board in the earlier phases of this turn, and still controls at least one stack. P must eliminate the entire cap of one controlled stack per RR-CANON-R100.
    7. **Victory / termination check**.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §2; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§4, 11–13, 15.2.

- **[RR-CANON-R071] Phase progression is deterministic.**
  - Phases always execute in the order of RR-CANON-R070.
  - Within line and Territory phases, player choices (which line/region to process next, and which self-elimination to apply) may affect future availability of lines/regions, but never the phase order.
  - References: same as RR-CANON-R070.

- **[RR-CANON-R072] Legal-action requirement and forced elimination entry.**
  - P is **blocked** if P controls at least one stack and has **no legal placement, no legal non-capture movement, and no legal overtaking capture**.
    - A blocked P still passes through line and territory processing. If P changes nothing on the board there (no line processed and no region claimed), P must then perform a **forced elimination** per RR-CANON-R100, in the `forced_elimination` phase. Declining an available region does not avoid it.
    - A blocked P who claims a region has acted, so no forced elimination follows on that turn.
    - This ensures that as long as any stacks exist on the board, some player always has a legal action (movement or forced elimination) on their turn.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §2.2–2.3; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§4.2–4.4, 13.4, 13.5, 15.4 Q24.

- **[RR-CANON-R073] Mandatory phase transitions for currentPhase.**
  - The `currentPhase` field in `GameState` must change at specific points during turn processing:
    - **ring_placement → movement:** After a `place_ring` or `skip_placement` move, `currentPhase` MUST change to `movement` for the same player.
    - **movement → capture:** After a non-capture movement (`move_stack`), if legal capture segments exist from the landing position per RR-CANON-R093, `currentPhase` MUST change to `capture`. If no such captures exist, proceed to `line_processing`.
    - **capture → chain_capture:** After executing an `overtaking_capture` segment, if additional legal capture segments exist from the new landing position per RR-CANON-R103, `currentPhase` MUST change to `chain_capture` and the chain must continue.
    - **chain_capture → line_processing:** After executing a `continue_capture_segment`, if no additional legal captures exist from the new position, `currentPhase` MUST change to `line_processing`.
    - **capture → line_processing:** After executing an `overtaking_capture` segment where no chain continuation is required (no further captures from landing), `currentPhase` MUST change to `line_processing`.
    - **movement → line_processing:** After a non-capture movement where no capture segments exist from the landing position, `currentPhase` MUST change to `line_processing`.
    - **line_processing → territory_processing:** After all lines for the current player are processed (or none existed), `currentPhase` MUST change to `territory_processing`.
    - **territory_processing → forced_elimination:** After all territory regions are processed (or none existed), if P made **no board state changes** during their turn (no ring placed, no stack moved/captured, no recovery slide, no line processed, no region claimed) but P still controls at least one stack, `currentPhase` MUST change to `forced_elimination`. **IMPORTANT:** Voluntary skips (`skip_placement`, `skip_territory_processing`, `skip_capture`) do NOT count as board state changes and do NOT prevent forced elimination—they are decisions to forgo actions, not actions themselves. Only moves that actually modify the board (placement, movement, capture, recovery slide, line, claimed region) satisfy the "board state change" criterion.
    - **territory_processing → ring_placement (next player):** After all territory regions are processed (or none existed), if P made at least one board state change during their turn (placement, movement, capture, recovery slide, line, or claimed region) OR P has no controlled stacks, the turn ends and the next player's `currentPhase` is set to `ring_placement`. Players with `ringsInHand == 0` will emit `no_placement_action` and proceed to `movement`. This ensures all phases are visited with explicit moves per RR-CANON-R075.
    - **forced_elimination → ring_placement (next player):** After P executes the `forced_elimination` move, victory checks are performed and the turn ends. The next player always starts in `ring_placement`.
  - These transitions are not optional; any engine implementation that does not perform them violates the canonical rules.
  - **CRITICAL INVARIANT: NO PHASE SKIPPING.** ALL players MUST enter `ring_placement` phase at the start of their turn without exception. The engine MUST NOT skip directly to `movement` phase based on `ringsInHand` count. Players with `ringsInHand == 0` will naturally emit `no_placement_action` which triggers the transition to `movement`. This explicit phase entry is required for:
    - Consistent move history recording
    - Replay parity between TS and Python engines
    - Proper FSM state tracking
    - Last-player-standing round tracking accuracy
  - Note: The `skip_capture` move type exists for cases where a player declines an optional capture opportunity; it explicitly transitions from `capture` to `line_processing` without executing a capture.
  - References: RR-CANON-R070, RR-CANON-R093, RR-CANON-R100, RR-CANON-R103; TS `turnOrchestrator.ts` `processPostMovePhases` and FSM in `src/shared/engine/fsm/` (canonical orchestrator).

- **[RR-CANON-R074] Explicit recording of all turn actions and voluntary skips.**
  - At the rules level, a **turn action** for player P is any state change that:
    - places one or more rings for P,
    - moves a stack controlled by P (capture or non-capture),
    - performs a recovery slide (RR-CANON-R110–R115),
    - processes a line owned by P (RR-CANON-R120–R122),
    - processes a Territory region or applies required self-elimination for P (RR-CANON-R140–R145), or
    - performs a forced elimination or explicit elimination decision (RR-CANON-R100, RR-CANON-R205).
  - A **voluntary forgo decision** is any choice by P to decline an otherwise legal action that the rules allow them to take at that point in the turn (for example, `skip_placement` when placements are legal, or `skip_capture` when a capture is optional).
  - Canonical constraint:
    - Whenever P performs a turn action **or** voluntarily forgoes an available action, that decision MUST be represented as an explicit, player-visible move or choice in the game record and engine APIs (e.g., `place_ring`, `move_stack`, `overtaking_capture`, `process_line`, `choose_line_option`, `choose_territory_option`, `eliminate_rings_from_stack`, `recovery_slide`, `skip_placement`, `skip_capture`, `skip_recovery`, `skip_territory_processing`).
    - Engines and hosts MUST NOT treat such actions or voluntary skips as implicit side effects of other moves or silently "assume" them without recording a corresponding decision.
    - Internal helper steps that are logically equivalent to a rules-level action (for example, auto-collapsing a single exact-length line, auto-processing a single Territory region, or auto-selecting a self-elimination target) are permitted **only** as UX conveniences when they also surface and persist a concrete move/choice in the canonical history.
  - This applies uniformly to:
    - Analogue play (each step is announced and agreed upon by players), and
    - Digital implementations, including AI self-play and parity/training harnesses, which must record every rules-level action and voluntary skip as an explicit move/choice for reproducibility and analysis.

- **[RR-CANON-R075] Canonical replay and between-move semantics.**
  - Canonical recordings (for example, GameReplayDBs used for AI training and TS↔Python parity) are sequences of explicit moves and decisions. For such recordings:
    - **Every phase must be visited and every phase transition must produce a recorded action.** When a turn advances through any phase (`ring_placement`, `movement`, `capture`, `line_processing`, `territory_processing`, `forced_elimination`), the canonical move history must contain an explicit move for that phase—even if no actions are possible. Phase transitions MUST NOT occur silently without a corresponding move in the canonical history.
    - **All players must visit all phases:** Every player still in turn rotation, also one who is temporarily eliminated or has no chance of making a turn action, must still traverse each phase and record the appropriate "no action" move. This ensures replay consistency and enables deterministic state reconstruction from move history alone.
    - **Recording requirements—distinguishing "no action possible" from "voluntary skip":**
      - **No actions possible (forced no-op):** When a player enters a phase with no possible actions (e.g., no regions eligible for processing in `territory_processing`, no lines formed in `line_processing`, no legal moves in `movement`), the canonical history must record a distinct "no action" move type such as `no_territory_action`, `no_line_action`, `no_movement_action`, etc. This semantically indicates the player had no choice.
      - **Voluntary skip when choices exist:** When a player has one or more available actions but chooses to skip (e.g., `skip_placement` when ring placement is legal, `skip_capture` when an optional capture exists, `skip_territory_processing` when regions could be processed), the voluntary skip must be recorded as a distinct "skip" move type. This semantically indicates the player made an active choice to forgo available actions.
      - **Single choice available:** When a player has exactly one legal action in a phase (e.g., one region to process, one line to collapse, one legal movement), that action must still be recorded as an explicit move in the canonical history. The presence of only one choice does not permit omitting the move record. UX conveniences that auto-select the only option are permitted **only if** they also emit the corresponding canonical move.
      - **No implicit phase advancement:** Silent advancement through phases without recording a move violates canonical replay semantics and will cause parity divergence between engine implementations.
    - **No additional line-processing, Territory-processing, or ring elimination may occur "between moves".** Every collapse, elimination, or region/line resolution step must be attributable to a specific, explicit move in the record:
      - `place_ring`, `skip_placement`,
      - `move_stack`,
      - `overtaking_capture`, `continue_capture_segment`,
      - `recovery_slide`,
      - `process_line`, `choose_line_option`,
      - `choose_territory_option`,
      - `eliminate_rings_from_stack`, or
      - a host-level `forced_elimination` action modelled as an explicit move.
    - Legacy alias names are non-canonical and only supported via legacy replay adapters.
    - Replay engines MUST NOT inject extra collapses, region resolutions, or forced eliminations solely as a consequence of "advancing phases" or "resolving ANM" when consuming a canonical recording; if such work is required by the rules, it must appear as explicit moves/choices in the recording itself.
  - Hosts are free to implement richer UX flows (for example, auto-processing a single exact-length line for a human player) **so long as** those flows still emit the corresponding canonical moves into history. Canonical replay and parity tooling must treat the move history as the sole source of truth for state changes.
  - **Training JSONL requirement:** Self-play generators that emit JSONL files for AI training MUST include all bookkeeping moves (`no_line_action`, `no_territory_action`, `no_placement_action`, etc.) in the move sequence. Training pipelines that consume this data must handle these moves correctly (applying them to advance state but not sampling from them as decision points). There is NO exemption for training data—canonical recording semantics apply uniformly across all formats.
  - **Phase coercion prohibition:** Any code that "auto-advances" through phases without applying explicit moves, or that silently skips phase transitions based on heuristics, is considered **phase coercion** and is strictly forbidden. Phase coercion:
    - Violates canonical replay semantics
    - Breaks TS↔Python parity
    - Creates training/inference divergence
    - MUST be removed wherever found, even at the cost of backward compatibility with older non-conformant data
    - Legacy data generated without proper bookkeeping moves is non-canonical and should be regenerated or filtered out

- **[RR-CANON-R076] Implementation architecture: core rules layer vs host layer.**
  - All implementations of the rules engine MUST separate concerns into two layers:
    - **Core Rules Layer** (shared engine, Python GameEngine, turn orchestrator):
      - MUST enforce strict no-skipping semantics for all phases per RR-CANON-R075.
      - MUST NOT auto-generate moves of any kind, including no-action moves.
      - When a phase has no available actions, MUST return a "pending decision" requiring an explicit no-action move (e.g., `no_line_action`, `no_territory_action`, `no_movement_action`).
      - Phase transitions occur ONLY in response to explicit moves applied via the public API.
      - This layer is the single source of truth for rules correctness and cross-engine parity.
    - **Host/Adapter Layer** (ClientSandboxEngine, backend game host, AI agents):
      - For **live play UX**: MAY auto-fill required no-action moves when the core layer returns `no_X_action_required` pending decisions. This is a UX convenience that streamlines gameplay by not requiring player input when no choices exist.
      - For **replay/trace mode**: MUST apply explicit moves from the recorded sequence without auto-filling. The recorded history is the authoritative move sequence.
      - Auto-generated moves MUST be added to the canonical history via the standard move-apply API so they are recorded and replayable.
  - This separation ensures:
    - **Parity**: Core rules implementations in TS and Python produce identical state transitions for identical move sequences.
    - **Testability**: Core rules can be tested in isolation without UX concerns.
    - **Correctness**: Silent phase skipping bugs cannot occur in the core layer.
  - Implementation references:
    - TS shared orchestrator: `src/shared/engine/orchestration/turnOrchestrator.ts` returns `PendingDecision` values, including `DecisionType` variants such as `'no_line_action_required'` / `'no_territory_action_required'` for decision phases. For these decision types, `PendingDecision.options` is intentionally empty and hosts must synthesize and apply the corresponding `no_*_action` bookkeeping moves via the public API. For interactive phases (`ring_placement` and `movement`), the orchestrator’s `getValidMoves` now returns **only interactive moves** (e.g., `place_ring`, `skip_placement`, `move_stack`, captures); when no such moves exist, it returns an empty list and hosts are responsible for constructing and applying explicit `no_placement_action` / `no_movement_action` moves. The core TS engine no longer fabricates these moves itself, fully satisfying the “no auto‑generation in core” requirement.
    - Python GameEngine: `ai-service/app/game_engine.py` exposes `get_valid_moves(state, player)` for **interactive-only** legal moves in the current phase, and a separate `get_phase_requirement(state, player)` / `synthesize_bookkeeping_move(requirement, state)` pair for required `NO_*_ACTION` / `FORCED_ELIMINATION` bookkeeping moves. This keeps the core rules layer free of move fabrication while still making canonical bookkeeping moves host-accessible.
    - Host layer: `src/client/sandbox/ClientSandboxEngine.ts`, `src/server/game/turn/TurnEngineAdapter.ts`, and `ai-service/app/training/env.py` consume these pending-decision / phase-requirement surfaces, auto-filling bookkeeping moves for live play and self-play while replay/trace paths apply only the recorded explicit moves.

---

## 4.5 Active-No-Moves & Forced Elimination Semantics (R2xx)

- **[RR-CANON-R200] Global legal actions for the current player.**
  - Let `state` be a valid `GameState` with `gameStatus == ACTIVE` and `currentPlayer = P`.
  - A **global legal action** for P in `state` is any of:
    - A legal **ring placement** move for P, as defined by RR-CANON-R080–R082, on the current board type. This is evaluated using the hypothetical effect of `place_ring` on `state` (respecting `ringsInHand[P]`, `ringsPerPlayer`, and the no-dead-placement rule), and does **not** depend on `currentPhase`; placements are considered globally available whenever they would be legal when P next enters `ring_placement`.
    - A legal **interactive move** for P in the current phase:
      - In `ring_placement`: any legal `place_ring` or explicit `skip_placement` move.
      - In `movement`: any legal non-capture movement under RR-CANON-R090–R092, overtaking capture segment/chain under RR-CANON-R101–R103, and (when recovery-eligible) any legal `recovery_slide` under RR-CANON-R110–R115. `skip_recovery` is offered only when at least one legal `recovery_slide` exists, so it is never the only choice and a recovery-eligible player with no slide has no action here.
      - In `capture` or `chain_capture`: any legal overtaking capture segment/chain under RR-CANON-R101–R103. The `capture` phase is entered only when the landing stack has a legal overtaking capture (RR-CANON-R073, R093), so it is never entered without a capture and there is no "no action" move for it; only a capture from the landing counts, not a move or capture from another stack, and `skip_capture` alone is not an action.
      - In `line_processing`: any legal `process_line` or `choose_line_option` decision for P under RR-CANON-R120–R122.
      - In `territory_processing`: any legal `choose_territory_option` or `eliminate_rings_from_stack` decision for P under RR-CANON-R140–R145.
    - A legal **forced-elimination** action for P under RR-CANON-R100 (see RR-CANON-R205).
  - Global legal actions are defined uniformly for all supported board types (`square8`, `square19`, `hex8`, `hexagonal`) and for all supported player counts (2–4 players).

- **[RR-CANON-R201] Turn-material, recovery-eligible players, and turn rotation.**
  - A player P has **turn-material** in a state if and only if either:
    - P controls at least one stack (there exists a stack whose top ring has P's colour); or
    - `ringsInHand[P] > 0`.
  - A player P is **recovery-eligible** in a state if P controls no stacks, owns at least one marker, and has at least one buried ring (their ring at a non-top position in any stack).
    - Recovery eligibility is independent of rings in hand.
    - A recovery-eligible player with `ringsInHand[P] > 0` may still reach `movement` without placing by voluntarily recording `skip_placement` in `ring_placement`, and may then attempt recovery in `movement`.
  - A player P is **permanently eliminated** if they have no rings anywhere: no controlled stacks, no rings in hand, and no buried rings. Permanently eliminated players are removed from turn rotation entirely.
  - **Turn rotation rule:** In any state with `gameStatus == ACTIVE`, the turn rotates to the next player in seat order who is not permanently eliminated. This includes:
    - Players with turn-material (who can place rings, move stacks, etc.);
    - Players who are recovery-eligible; AND
    - Players who have only buried rings and cannot recover. They take their turn and record the no-action moves.
  - **Recovery-eligible player turn flow:** When a recovery-eligible player receives their turn:
    - **Ring placement phase**:
      - If `ringsInHand[P] > 0` and at least one legal placement exists, P may `place_ring` or voluntarily `skip_placement`.
      - If placement is impossible (including `ringsInHand[P] == 0` or no legal placements), P records `no_placement_action`.
    - **Movement phase**:
      - If P still controls zero stacks and is recovery-eligible and at least one legal `recovery_slide` exists, P may `recovery_slide` (RR-CANON-R110–R114) or `skip_recovery`. `skip_recovery` is available only when at least one legal slide exists.
      - If no legal movement actions exist (including a recovery-eligible P with no legal slide), P records `no_movement_action`.
    - **Post-movement processing**:
      - Line processing for `recovery_slide` in `recoveryMode == 'line'` is bundled into the move effect per RR-CANON-R115.
      - If the recovery slide (line or fallback) causes territory disconnection, the resulting `territory_processing` uses the recovery self-elimination rule (buried ring extraction) per RR-CANON-R114–R115.
  - This ensures that players who meet recovery eligibility conditions can actually exercise recovery moves, rather than being skipped indefinitely until they are permanently eliminated.
  - Victory and stalemate conditions (RR-CANON-R170–R173) are evaluated at end of turn for all players.

- **[RR-CANON-R202] Active-no-moves (ANM) state.**
  - Given a valid `GameState` with `gameStatus == ACTIVE` and `currentPlayer = P`, define the predicate `ANM(state, P)` ("active-no-moves for P") as:
    - P has turn-material in `state` (RR-CANON-R201); and
    - P has **no** global legal action in `state` (RR-CANON-R200).
  - Intuitively, an ANM state is one in which the current player still has material but the rules would offer them no way to act, even allowing for placements and forced elimination.

- **[RR-CANON-R203] ANM avoidance and immediate resolution.**
  - From the standard initial setup and under the legal moves defined by RR-CANON-R080–R103, RR-CANON-R120–R122, and RR-CANON-R140–R145, the game may **never remain** in an ANM state for any player:
    - For every reachable state with `gameStatus == ACTIVE` and `currentPlayer = P`, either:
      - `ANM(state, P)` is false (P has at least one global legal action); or
      - The rules-mandated transition sequence from `state` (consisting of automatic phase exits, forced elimination under RR-CANON-R072/RR-CANON-R100, and victory/stalemate checks under RR-CANON-R170–R173) must immediately:
        - either terminate the game, or
        - rotate to a new ACTIVE state whose `currentPlayer` Q satisfies `ANM(nextState, Q) == false`.
  - In particular:
    - No non-terminal **movement**, **capture**, or **chain_capture** phase may leave the game in `gameStatus == ACTIVE` with `ANM(state, P) == true`; if P is blocked with stacks, RR-CANON-R072 and RR-CANON-R100 must apply forced elimination.
    - No non-terminal **line_processing** or **territory_processing** phase may leave the game in `gameStatus == ACTIVE` with `ANM(state, P) == true`; see RR-CANON-R204 for phase-exit requirements.
    - The only legal way for all players simultaneously to have no global legal actions is the global-stalemate shape of RR-CANON-R173, which is resolved immediately into a terminal state.

- **[RR-CANON-R204] Phase-local behaviour and decision-phase exits.**
  - In addition to RR-CANON-R070–R072, the following phase-specific rules must hold for the current player P in any `GameState` with `gameStatus == ACTIVE`:
    - **Line-processing exit.**
      - If `currentPhase == line_processing` and P has no legal line decisions (no `process_line` or `choose_line_option` moves), P records `no_line_action` and the engine advances to `territory_processing` (RR-CANON-R073, R075), whether or not any Territory decision exists there.
      - It is illegal to leave the game in `gameStatus == ACTIVE` and `currentPhase == line_processing` with `ANM(state, P) == true`.
    - **Territory-processing exit.**
      - If `currentPhase == territory_processing` and P has no legal Territory decisions (no `choose_territory_option` or `eliminate_rings_from_stack` moves), P records `no_territory_action` and the engine must:
        - transition to `forced_elimination` phase if P changed nothing on the board this turn but still controls at least one stack (RR-CANON-R072, R073); or
        - call end-of-turn, rotate `currentPlayer` to the next non-permanently-eliminated player per RR-CANON-R201, and evaluate victory per RR-CANON-R170–R173.
      - It is illegal to leave the game in `gameStatus == ACTIVE` and `currentPhase == territory_processing` with `ANM(state, P) == true`.
    - **Forced-elimination phase.**
      - Entered only when P is blocked, changed nothing on the board in the earlier phases of this turn, and still controls a stack (RR-CANON-R072).
      - P must execute a `forced_elimination` move that eliminates the entire cap of one controlled stack per RR-CANON-R100.
      - After the `forced_elimination` move, the engine evaluates victory and rotates to the next player.
    - **Other phases.**
      - For `ring_placement`, `movement`, `capture`, and `chain_capture`, ANM avoidance is already enforced by RR-CANON-R070–R072, RR-CANON-R080–R082, and RR-CANON-R090–R103:
        - If P has rings in hand but no legal placements, P records `no_placement_action` (not `skip_placement`) and proceeds to movement.
        - **If P has no rings in hand (`ringsInHand == 0`), placement is forbidden (RR-CANON-R080): P records `no_placement_action` and proceeds to the `movement` phase, where movement/capture moves are enumerated for P's controlled stacks.** This scenario commonly arises mid-game when a player has placed all their rings but still has board presence. `skip_placement` is never offered here (it requires a legal placement to decline).
        - If P controls stacks but has no legal placement, movement, or capture, forced elimination must be applied (RR-CANON-R072/RR-CANON-R100).
        - If P controls no stacks but is recovery-eligible (RR-CANON-R110), they may perform recovery actions in the movement phase per RR-CANON-R110–R114.
        - If P is permanently eliminated (no rings anywhere), they must not remain `currentPlayer` in an ACTIVE state (RR-CANON-R201).

- **[RR-CANON-R205] Forced-elimination action taxonomy.**
  - Forced elimination appears in two distinct but related forms:
    - **Phase-level forced elimination (`forced_elimination` phase).**
      - Triggered when player P is blocked and passes through all earlier phases without changing the board, but still controls at least one stack (RR-CANON-R072).
      - The engine transitions to the `forced_elimination` phase and P must execute a `forced_elimination` move that eliminates the entire cap of some P-controlled stack per RR-CANON-R100.
      - Phase-level forced elimination is treated as a **global legal action** for ANM purposes (RR-CANON-R200–R203) but is **not** a "real action" for Last-Player-Standing under RR-CANON-R172.
      - The `forced_elimination` phase is the canonical location for recording this action, ensuring clear phase semantics and replay consistency.
    - **Explicit elimination decisions (during other phases).**
      - During line processing (RR-CANON-R120–R123), elimination of a single ring as a line reward is represented as an explicit, **separate** `eliminate_rings_from_stack` decision following the `process_line` or `choose_line_option` move (see RR-CANON-R123). Any controlled stack (including height-1 standalone rings) is eligible.
      - During Territory processing (RR-CANON-R140–R145), mandatory self-elimination of an **entire stack cap** from an eligible stack outside the processed region is likewise represented as an explicit `eliminate_rings_from_stack` decision (separate move). All controlled stacks outside the region are eligible targets for territory processing, including height-1 standalone rings. Exception: recovery actions use buried ring extraction per RR-CANON-R114.
      - Both line and Territory elimination use separate `eliminate_rings_from_stack` moves, providing consistent interactive choice semantics across phases per RR-CANON-R206.
      - These elimination decisions are phase-local **interactive actions** for P and therefore count as global legal actions under RR-CANON-R200.
  - In all cases, any forced elimination or explicit elimination must remove at least one ring belonging to the acting player and must increase the global eliminated-ring count in RR-CANON-R060–R061 and RR-CANON-R191.

- **[RR-CANON-R206] Forced-elimination target choice (interactive choice + deterministic policies).**
  - When RR-CANON-R100 requires P to perform a forced elimination, the **rules-level requirement** is that P may choose **any** eligible elimination target they control, where an eligible target is either:
    - a standalone ring (a height‑1 stack whose top ring has colour P); or
    - the entire cap (all consecutive top rings of colour P) of a stack they control.
  - RR-CANON-R100 deliberately does **not** constrain which eligible target must be chosen; any such choice yields a rule-legal successor state. This applies uniformly to:
    - Analogue play, in which P explicitly chooses a stack or standalone ring; and
    - Digital implementations, in which the acting agent (human or AI) must be able to choose which eligible stack/ring to eliminate.
  - Canonical constraint for digital hosts:
    - Hosts must expose forced elimination as an **interactive decision** for the acting agent (for example, via an explicit "choose stack to eliminate from" choice surface) whenever more than one eligible target exists.
    - Hosts **must not** unilaterally apply a hidden deterministic tie-breaker (such as "smallest cap first" or "first in scan order") to select the target on behalf of a human player.
    - Deterministic policies are permitted only as part of an **agent’s own** decision-making (for example, an AI, bot, or invariant harness that always chooses the smallest cap), not as an invisible host-level rule that bypasses player choice.
    - When deterministic behaviour is desired for reproducibility (e.g., strict-invariant soaks or AI self-play), agents and harnesses should use **seeded RNG or stable policies** to select among eligible targets; the host’s role is to expose the full choice set and apply the selected `eliminate_rings_from_stack` move, not to override that selection.
  - Both engines offer every eligible stack as a separate choice. Automatic selection survives only in fallback code that normal play does not reach.

- **[RR-CANON-R207] Real actions, ANM, and progress.**
  - For Last-Player-Standing victory (RR-CANON-R172), a player's **real actions** are exactly those listed in RR-CANON-R172:
    - Ring placements (RR-CANON-R080–R082).
    - Non-capture movements (RR-CANON-R090–R092).
    - Overtaking capture segments and chains (RR-CANON-R101–R103).
    - Pure forced-elimination actions from RR-CANON-R100 do **not** count as real actions for the purposes of RR-CANON-R172.
    - Recovery actions (RR-CANON-R110–R115) do **not** count as real actions for LPS. Recovery is a survival mechanism, not an offensive play.
  - For ANM invariants and termination analysis:
    - Forced-elimination actions **do** count as global legal actions (RR-CANON-R200–R203); sequences in which forced elimination is the only available action are legal but must strictly increase the eliminated-ring component `E` of the progress metric `S = M + C + E` in RR-CANON-R191.
    - Because each forced elimination removes at least one ring from the acting player's cap and total rings are finite, any segment of play in which some player is repeatedly forced to eliminate caps must terminate in finitely many steps.
- The ANM semantics in RR-CANON-R200–R203, together with the progress invariant in RR-CANON-R191, therefore justify the `INV-ACTIVE-NO-MOVES`, `INV-PHASE-CONSISTENCY`, and `INV-TERMINATION` invariants described in [`docs/rules/INVARIANTS_AND_PARITY_FRAMEWORK.md`](docs/rules/INVARIANTS_AND_PARITY_FRAMEWORK.md).

- **[RR-CANON-R208] Multi-phase turn sequence for line→Territory turns.**
  - For any turn in which an interactive action by the current player P (placement, movement, capture, or chain-capture segment) creates at least one new line owned by P and/or disconnects a Territory region they control, the canonical sequence of phases is:
    1. **Interactive phase:** `ring_placement`, `movement`, or `capture` in which the triggering action occurs. A chain-capture may immediately follow per RR-CANON-R209.
    2. **Chain capture (if any):** zero or more `chain_capture` segments while additional overtaking segments remain from the current chain origin (RR-CANON-R103, RR-CANON-R209).
    3. **Line processing:** a single `line_processing` phase in which P may apply `process_line` / `choose_line_option` decisions for any eligible lines they own (RR-CANON-R120–R122).
    4. **Territory processing:** upon exiting `line_processing`, the `territory_processing` phase is always entered (RR-CANON-R073, R075). If any disconnected regions satisfy the self-elimination prerequisite (RR-CANON-R143), P decides which to claim; otherwise P records `no_territory_action`. Victory evaluation and turn rotation follow (RR-CANON-R170–R173).
  - Within a single turn, no other interactive phase may interleave between `line_processing` and `territory_processing`, and the engine must not re-enter `movement` or `capture` before the line+Territory consequences of the triggering action have been fully resolved. RR-CANON-R204’s phase-exit rules must be applied so that ANM states are never left pending between these phases.
  - References:
    - TS contract vectors `tests/fixtures/contract-vectors/v2/multi_phase_turn.vectors.json` (e.g. `multi_phase.placement_capture_line`, `multi_phase.full_sequence_with_territory` tagged `sequence:turn.line_then_territory.*`).
    - TS snapshot exporters and plateau/multi-region parity tests for combined line+Territory scenarios.
    - Python parity suite `ai-service/tests/parity/test_line_and_territory_scenario_parity.py` (line+Territory scenario and TS snapshot parity).

- **[RR-CANON-R209] Chain-capture phase boundaries.**
  - The dedicated `chain_capture` phase is an **interactive** phase that may only occur between the triggering movement/capture and the subsequent decision phases of RR-CANON-R208:
    - **Entry.**
      - After a legal `overtaking_capture` or `continue_capture_segment` by P, if the canonical capture aggregate reports that further capture segments are available from the landing position (`mustContinue == true` under the shared helpers), the engine must:
        - set `currentPhase` to `chain_capture`; and
        - record a chain state whose origin and owner define which `continue_capture_segment` moves are legal.
    - **During `chain_capture`.**
      - The only legal interactive moves for P are `continue_capture_segment` moves whose `from` matches the current chain origin and whose geometry is validated by the capture segment rules (RR-CANON-R101–R103).
      - It is illegal to accept any placement, non-capture movement, Territory decision, or line-processing decision for P while `currentPhase == chain_capture`.
    - **Exit.**
      - When the canonical capture aggregate reports that no further segments are available (`mustContinue == false`), the engine must immediately:
        - clear the internal chain-capture state; and
        - transition to `line_processing` (RR-CANON-R073), whether or not any lines for P exist.
      - It is illegal to leave the game in `gameStatus == ACTIVE` and `currentPhase == chain_capture` if P has no legal `continue_capture_segment` moves.
  - References:
    - Shared capture chain helpers and aggregates under `src/shared/engine/**`.
    - TS turn-orchestrator multi-phase vectors (`multi_phase_turn.vectors.json`) with `chain_capture` in their `expectedPhaseSequence`.
    - Python chain-capture handling in `ai-service/app/game_engine.py` and the multi-phase parity tests listed above.

> **Cross-references (non-normative but recommended):**
>
> - Scenario-level ANM and forced-elimination behaviour, including concrete examples for RR-CANON-R200–R207, is catalogued in [`docs/rules/ACTIVE_NO_MOVES_BEHAVIOUR.md`](docs/rules/ACTIVE_NO_MOVES_BEHAVIOUR.md).
> - Invariant and parity expectations for these rules are described in [`docs/rules/INVARIANTS_AND_PARITY_FRAMEWORK.md`](docs/rules/INVARIANTS_AND_PARITY_FRAMEWORK.md) under `INV-ACTIVE-NO-MOVES`, `INV-PHASE-CONSISTENCY`, `INV-TERMINATION`, and `PARITY-TS-PY-ACTIVE-NO-MOVES`.

---

## 5. Action Types and Legality

### 5.1 Ring placement

- **[RR-CANON-R080] Placement mandatory/optional/forbidden.**
  - Let P be current player.
  - Placement is **forbidden** if `P.ringsInHand == 0`.
  - Otherwise, if P has no legal placement (RR-CANON-R081, R082), P records `no_placement_action` and continues to movement.
  - If P has rings in hand and at least one legal placement, placement is **mandatory** when:
    - P controls **no stacks** on the board. Exception: a recovery-eligible P may record `skip_placement` (RR-CANON-R110, R201). Eligibility is enough: the skip does not require that a legal recovery slide exists; or
    - P controls at least one stack, but **no legal movement or capture** is available from any controlled stack.
  - Placement is **optional** (may be skipped) if P controls at least one stack with a legal movement or capture.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §2.1; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§4.1, 6.1, 15.2.

- **[RR-CANON-R081] Placement on empty cell.**
  - If placement is allowed:
    - P may choose a non-collapsed, empty cell and place **1–3 rings** there, forming a new stack.
    - P may not exceed `ringsInHand`, and after placement the total number of rings of P's colour that are in play (on the board in any stack, regardless of controlling player, plus in P's hand) must not exceed P's `ringsPerPlayer` own-colour supply cap for the board type (RR-CANON-R020). Captured opponent-colour rings in stacks P controls do **not** affect this check.
    - **No-dead-placement rule:** after hypothetical placement, that new stack must have at least one legal non-capture move or overtaking capture under the standard rules. Otherwise the placement is illegal.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §2.1; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§4.1, 6.2, 15.4 Q17.

- **[RR-CANON-R082] Placement on existing stack.**
  - P may choose a non-collapsed cell containing any stack (friendly or opponent).
  - P may place **exactly one** ring of their color on top of that stack.
  - The stack's controlling player becomes P; capHeight is recomputed.
  - No-dead-placement rule applies: after placement, the updated stack must have at least one legal move or capture; otherwise the placement is illegal.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §2.1; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§4.1, 6.3, 7.2.

### 5.2 Non-capture movement

- **[RR-CANON-R090] Movement availability.**
  - If P placed this turn, the **only** stack P may move or capture with is the stack P just placed on. RR-CANON-R081–R082 guarantee that it has a legal move or capture.
  - Otherwise, P may use any stack with `controllingPlayer = P`. If at least one such stack has a legal non-capture move (RR-CANON-R091) or capture (RR-CANON-R101), P **must** move or capture.
  - If P controls no stacks, P has no legal movement; P may recover if eligible (RR-CANON-R110) and otherwise records `no_movement_action`.
  - If P controls stacks but none can move or capture and P did not place, P is blocked (RR-CANON-R072).
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §§2.2, 3; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§4.2, 8, 16.5.1.

- **[RR-CANON-R091] Path and distance for non-capture movement.**
  - Let a controlled stack be at `from` with height `H ≥ 1`.
  - A candidate path is a straight-line sequence `from = p0, p1, ..., pk = landing` along one movement direction.
  - Distance is `d = k`.
  - Requirements:
    - `d ≥ H`.
    - For all intermediate cells `p1..pk-1`:
      - Not collapsed.
      - Contain no stack.
      - May contain markers.
    - Landing cell `pk`:
      - Not collapsed.
      - Contains no stack.
      - May contain any marker (own or opponent); landing on markers is always legal but costs the top ring of the moving stack per RR-CANON-R092.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §3.1; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§8.1–8.2, 16.9.4.1, 15.4 Q2.

- **[RR-CANON-R092] Marker interaction during non-capture movement.**
  - At departure `from`, place a regular marker of P (replacing any existing marker or empty cell; movement from collapsed spaces is illegal).
  - **Leaving a ring behind.** With `rulesOptions.leaveRing`, a stack of two or more rings may leave its top or bottom ring at `from` instead of the marker: when it moves or captures (`'either'`), or only when it captures (`'jumps'`). The ring is a stack of its own. Distance and capture strength are those of the whole stack before the step. With `leftRings: 'safe'` nobody can capture that stack in the same turn. Details: [STANDARD_RULES](docs/rules/STANDARD_RULES.md#leaving-a-ring-behind).
  - For each intermediate cell with a marker:
    - If marker belongs to opponent Q ≠ P, flip it to P.
    - If marker belongs to P, remove it and set that cell to a collapsed space owned by P.
  - At landing cell:
    - If there is any marker (own or opponent), remove that marker (do **not** collapse it).
    - Then place the moving stack.
    - If a marker was present (regardless of owner), immediately eliminate the top ring of the moving stack and credit it to P. Control passes to the new top ring's owner; a one-ring stack is removed.
  - P is **not required** to stop at the first legal landing after markers; any landing that satisfies RR-CANON-R091 is legal.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §3.2; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§4.2.1, 8.2, 8.3, 15.4 Q2.

- **[RR-CANON-R093] Post-movement capture eligibility (landing position constraint).**
  - After a non-capture movement (`move_stack`) by P, the **optional capture opportunity** described in RR-CANON-R070 phase 3 is evaluated **only** from the stack that just moved, at its landing position.
  - Specifically:
    - Let `landing` be the cell where the moving stack landed after the non-capture movement.
    - Enumerate all legal overtaking capture segments (per RR-CANON-R101) whose `from` equals `landing`.
    - If at least one such capture segment exists, P may optionally begin an overtaking capture from `landing`; once started, chain continuation rules (RR-CANON-R103) apply.
    - If no such capture segment exists from `landing`, the turn proceeds directly to line processing (RR-CANON-R070 phase 4).
  - Importantly: captures from **other** stacks controlled by P (stacks that were not the subject of the movement) are **not** available as the optional post-movement capture; they may only be used on a subsequent turn when those stacks are moved.
  - This constraint ensures that the "optional capture after movement" decision is tied to the stack that was moved, making the post-movement phase deterministic based on the landing position.
  - References: TS `turnOrchestrator.ts` `processPostMovePhases` (capture detection from landing position); Python `game_engine.py` `_update_phase`.

### 5.3 Overtaking capture

- **[RR-CANON-R100] Forced elimination when blocked.**
  - Condition: P is blocked and has changed nothing on the board by the end of territory processing (RR-CANON-R070, R072):
    - P controls at least one stack (some cell whose top ring belongs to P), and
    - There existed **no** legal placement, non-capture movement, or overtaking capture for P this turn.
  - Action:
    - P must choose one controlled stack and eliminate its entire cap (all consecutive top rings of P on that stack).
    - Those rings are credited to P as eliminated.
    - If the stack becomes empty, remove it.
  - P's turn then ends, whatever the elimination opened up: victory is checked and play passes to the next player.
  - Control-flip edge case: If P's only control over a stack was a cap of height 1 (a single ring of P on top of opponent rings), forced elimination removes that cap and flips stack control to the opponent. If this causes P to have **zero controlled stacks** and **zero rings in hand**, P becomes temporarily inactive (RR-CANON-R172) immediately.
    - Temporarily inactive players are **not** skipped during turn rotation; only permanently eliminated players are removed from rotation (RR-CANON-R201).
  - Note (canonical choice): text in the Complete Rules suggesting that caps might already be eliminated while stacks remain is treated as unreachable; the forced-elimination rule is always applicable whenever P controls any stack.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §2.3; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§4.4, 13.4, 13.5, 15.4 Q24.

- **[RR-CANON-R101] Single capture segment legality.**
  - A single overtaking capture segment is a triple (`from`, `target`, `landing`) where:
    - `from` contains a stack controlled by P with height H and capHeight CH.
    - `target` contains a stack T with capHeight CH_T (any owner).
      - Self-capture is legal: `target` may be owned by P.
    - `landing` is an empty cell or a cell with any marker (own or opponent), strictly beyond `target` along one movement direction.
  - Requirements:
    - CH ≥ CH_T.
    - from, target, landing lie on one straight-line movement direction.
    - On from→target (excluding endpoints): no stacks, no collapsed spaces.
    - On target→landing (excluding endpoints): no stacks, no collapsed spaces.
    - Distance `distance(from, landing) ≥ H`.
    - Landing cell not collapsed; may contain any marker (landing on a marker costs the top ring of the attacking stack per RR-CANON-R102).
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §4.1; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§9–10, 15.3, 15.4 Q2–Q5.

- **[RR-CANON-R102] Applying a capture segment.**
  - When executing a legal capture segment:
    - Process markers along the path exactly as in non-capture movement (RR-CANON-R092).
    - Move the attacking stack from `from` to `landing`.
    - Pop the top ring from the target stack and append it to the **bottom** of the attacking stack's ring list.
    - Recompute stackHeight and capHeight for both stacks.
    - If the target stack becomes empty, remove it.
    - If landing on any marker (own or opponent), remove the marker (do **not** collapse it), then land and immediately eliminate the top ring of the attacking stack, crediting it to P (before line/territory processing). The captured ring has already been added at the bottom, so the stack never becomes empty.
    - If that elimination hands control of the attacking stack to another player, P can no longer capture with it and the chain ends.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §4.2; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§9–10, 15.3, 15.4 Q4–Q6.

- **[RR-CANON-R103] Chain overtaking rule.**
  - Once P performs any legal overtaking capture segment in a turn, overtaking capture becomes a **chain**:
    - From the new position of the capturing stack, generate all legal capture segments per RR-CANON-R101.
    - If none exist, the chain ends.
    - If one or more exist, P **must** choose one and execute it.
    - P may choose a segment that leads to a position with no further legal captures, thereby ending the chain early, even if other available segments would allow more captures.
  - Chains may:
    - Change direction between segments.
    - Reverse 180° over previously targeted stacks.
    - Capture multiple rings from the same stack over multiple segments, as long as legality is preserved each time.
  - Line formation and Territory disconnection created mid-chain are **not processed** until the entire chain (and movement phase) ends.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §4.3; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§4.3, 10.3, 15.3, 15.4 Q5, Q9, Q12.

### 5.4 Recovery action

- **[RR-CANON-R110] Recovery action eligibility.**
  - A player P may perform a recovery action during the movement phase **if and only if** all of the following conditions are met:
    - P controls **zero stacks** (no cell has a top ring belonging to P).
    - P has **at least one marker** on the board.
    - P has **at least one buried ring**: a ring of P's colour that is **not** at the top position of any stack (i.e., it is underneath at least one other ring).
  - Recovery eligibility is independent of rings in hand.
    - A recovery-eligible player may reach recovery by voluntarily recording `skip_placement` in `ring_placement` when `ringsInHand[P] > 0`.
    - If `ringsInHand[P] == 0` (or no legal placements exist), the player records `no_placement_action` and proceeds to `movement` as usual.
  - A player meeting these conditions may use recovery to regain board control even if they still have rings in hand (by skipping placement).
  - **Games with `rulesOptions.recovery`** decide differently who may recover, and at least one marker and one buried ring of P are still needed:
    - `'no-placement'`: P controls no stack and cannot place a ring.
    - `'empty-hand'`: the same, and also P with stacks if P's hand was empty when the turn began. P then chooses between moving, capturing and recovering.
    - `'empty-hand-or-no-stack'`: P with stacks if P's hand was empty when the turn began, and P without a stack always, also instead of placing a ring.
    - With any of them nobody may pass: `skip_recovery` is legal only while P can neither place nor move nor capture, and a P without a stack may skip placement only to recover.
    - The slide is paid with a buried ring, as always. If P controlled a stack when the turn began, a claim after the slide has the rule and the price of a normal claim (RR-CANON-R143, R145).
    - A recovery by a player who had a real move starts the count of RR-CANON-R174 again.
  - Recovery action is **NOT** a real action for Last-Player-Standing purposes (RR-CANON-R172). Like forced elimination, recovery does not reset the LPS countdown. Only ring placements and stack movements/captures count as real actions.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §2.4; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §4.5.

- **[RR-CANON-R111] Recovery action marker slide.**
  - When P performs a recovery action:
    - P selects one of their existing markers on the board.
    - P slides that marker to an **adjacent destination cell**:
      - For square boards: Moore neighborhood (8 directions, including diagonals).
      - For hexagonal boards: hex-adjacency (6 directions).
    - The destination cell must be:
      - Not collapsed.
      - Not contain a marker.
      - If `recoveryMode ∈ {'line','fallback'}`: empty (no stack).
      - If `recoveryMode == 'stack_strike'`: contains a stack (see RR-CANON-R112(b2)).
    - The recovery move does **not** create a departure marker at the original position; the original cell becomes empty.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §2.4; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §4.5.2.

- **[RR-CANON-R112] Recovery action success criteria.**
  - A recovery marker slide is legal if **either** of these conditions is satisfied:
    - **(a) Line formation:** The resulting marker position completes a line of **at least `lineLength`** consecutive markers of P's colour (as defined by `lineAdjacency` for the board type).
    - **(b) Fallback-class recovery:** If no slide anywhere on the board satisfies condition (a), one of the following adjacent recovery actions is permitted:
      - **(b1) Fallback repositioning:** Slide a marker to an adjacent empty cell (including slides that cause territory disconnection).
      - **(b2) Stack-strike:** Slide a marker onto an adjacent stack; the marker is removed from play and the attacked stack's top ring is eliminated and credited to P.
  - The minimum required length for line formation is the ordinary one (RR-CANON-R120): 3 markers on `square8` and `hex8` with 3–4 players, 4 markers otherwise.
  - **Line recovery (condition a):** Overlength lines (longer than `lineLength`) are permitted. When an overlength line is formed:
    - **Option 1** (if chosen): Collapse all markers in the line to territory and pay the self-elimination cost (one buried ring extraction).
    - **Option 2** (if chosen): Collapse exactly `lineLength` consecutive markers of the player's choice to territory **without** paying any self-elimination cost. The chosen markers must include the one that just moved, on the cell where it landed. The remaining markers stay on the board.
    - This mirrors normal line reward semantics (RR-CANON-R122).
    - **Several lines at once:** If the slide completes two or more lines of at least `lineLength`, P chooses which one to collapse, whatever their lengths, as RR-CANON-R121 provides for ordinary moves. The choices above then apply to the chosen line: an exact-length line costs one buried ring; an overlength line is either collapsed whole at that cost or collapsed to `lineLength` for free. The recovery slide collapses only the chosen line.
  - **Fallback-class recovery (condition b):** If no line-forming slide exists, P may either:
    - **Fallback repositioning (b1):** Slide any marker to an adjacent empty cell (including slides that cause territory disconnection).
    - **Stack-strike (b2):** Slide any marker onto an adjacent stack, sacrificing the marker to eliminate that stack's top ring.
    - In both cases, P pays the recovery fallback cost (one buried ring extraction) and no line processing occurs.
  - **Skip option:** When at least one slide satisfies (a) or (b), P may elect to skip recovery entirely, preserving buried rings for a future turn.
  - If no slide satisfies (a) or (b), P has no legal recovery action, cannot skip, records `no_movement_action` (RR-CANON-R075), and remains temporarily eliminated.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §2.4; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §4.5.3.

- **[RR-CANON-R113] Recovery action buried ring extraction.**
  - To pay a recovery cost (a collapsed line under Option 1 or of exact length, a fallback slide, or a stack-strike), P must **extract a buried ring**. The stack that pays must already hold a buried ring of P's before the slide; a stack-strike removes the struck ring first, then the payment is taken:
    - P selects any stack (controlled by any player) that contains at least one buried ring of P's colour.
    - The **bottommost** ring belonging to P in that stack is removed.
    - That ring is credited to P as a self-eliminated ring (contributes to P's `eliminatedRingsTotal`).
    - The stack's height decreases by 1; all rings above the extracted position shift down.
    - Stack control is determined by the resulting top ring. Extracting a buried ring does not change the top ring, unless a stack-strike on the same stack has just exposed the ring being paid.
    - If the stack becomes empty after extraction, remove it from the board.
  - This extraction increases the global `E` (eliminated rings) component of the S-invariant, ensuring termination progress.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §2.4; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §4.5.4.

- **[RR-CANON-R114] Recovery action cascade processing.**
  - After the recovery slide (line or fallback), if it creates one or more **disconnected territory regions** that P could claim:
    - Each claimable region is processed per standard territory rules (RR-CANON-R140–R145).
    - Each territory claim requires its own self-elimination cost.
    - For recovery actions, **each territory self-elimination is paid by extracting one buried ring** from a stack **outside** the region being claimed.
    - If P has no buried rings in stacks outside a given region, that region cannot be claimed and remains unprocessed.
  - After all line and territory processing completes, victory conditions are evaluated per RR-CANON-R170–R173.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §2.4; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§4.5.5–4.5.7.

- **[RR-CANON-R115] Recovery action recording semantics.**
  - Recovery action recording follows the state machine patterns established in RR-CANON-R074–R076, with specific adaptations for the recovery context:
  - **Phase: `movement`**
    - The `recovery_slide` move is an interactive move available in the `movement` phase when recovery eligibility (RR-CANON-R110) is met.
    - Move payload structure:

      ```json
      {
        "type": "recovery_slide",
        "from": Position,                  // source marker position
        "to": Position,                    // adjacent destination
        "recoveryMode": "line" | "fallback" | "stack_strike",
        "recoveryOption": 1 | 2,           // line mode only (overlength); exact-length uses Option 1
        "collapsePositions": Position[],   // Option 2: exactly lineLength positions, including `to`. Option 1: the whole chosen line, only when the slide completes several lines
        "extractionStacks": PosKey[]       // 1 stack for Option 1/fallback/stack_strike; empty for Option 2
      }
      ```

    - The `skip_recovery` move allows P to pass without performing a recovery slide, and is available only when at least one legal recovery slide exists. With no legal slide P records `no_movement_action` instead (RR-CANON-R075). Older records that wrote `skip_recovery` with no legal slide still replay, as `no_movement_action`:

      ```json
      {
        "type": "skip_recovery"
      }
      ```

    - Effect of `recovery_slide` depends on `recoveryMode`:
      - **When `recoveryMode == 'line'`:**
        - Marker moves from `from` to `to`.
        - Original cell becomes empty (no departure marker).
        - Line of at least `lineLength` is detected and collapsed. If the slide completes several, `collapsePositions` names the one P chose (RR-CANON-R112).
        - Older records with `recoveryOption == 1` and no `collapsePositions` still replay as they were played: the engine collapses the first completed line in its own line-direction order. New records must name the line.
        - If `recoveryOption == 2` (overlength only):
          - Collapse exactly `lineLength` markers specified by `collapsePositions`.
          - No buried ring extraction occurs (`extractionStacks` is empty).
        - Otherwise (Option 1, including all exact-length lines):
          - Collapse all markers in the formed line (the chosen line, if there are several).
          - Extract one buried ring from the single stack in `extractionStacks` (self-elimination for the recovery line).
        - P's `territorySpaces` increases by the number of collapsed markers.
        - P's `eliminatedRingsTotal` increases by 1 exactly when a buried ring extraction occurs (Option 1).
      - **When `recoveryMode == 'fallback'`:**
        - Marker moves from `from` to `to`.
        - Original cell becomes empty (no departure marker).
        - No line processing occurs.
        - Buried ring extracted from the single stack in `extractionStacks` (self-elimination cost).
        - P's `eliminatedRingsTotal` increases by 1.
      - **When `recoveryMode == 'stack_strike'`:**
        - `to` must be an adjacent cell that contains a stack.
        - Marker at `from` is removed from play (it does not occupy `to`).
        - Eliminate the top ring of the attacked stack at `to` and credit it to P.
        - Buried ring extracted from the single stack in `extractionStacks` (recovery fallback cost).
        - No line processing occurs.
        - P's `eliminatedRingsTotal` increases by 2 (one attacked ring + one self-elimination ring).

  - **Line processing bundled into `recovery_slide` (line mode only):**
    - For `recoveryMode == 'line'`, the line collapse and self-elimination are bundled into the `recovery_slide` move effect.
    - This is analogous to how `move_stack` bundles marker interactions along the movement path.
    - After `recovery_slide`, the turn still proceeds to the canonical `line_processing` and `territory_processing` phases (RR-CANON-R073/R075). If no additional lines exist for P, an explicit `no_line_action` is recorded.
  - **Phase: `territory_processing` (if cascades exist)**
    - If the recovery slide (line or fallback) creates disconnected territory regions per RR-CANON-R140–R142, the engine enters `territory_processing` as usual.
    - P processes each claimable region via standard `choose_territory_option` decisions.
    - Self-elimination for each territory claim uses `eliminate_rings_from_stack`:
      - **Normal territory processing:** `eliminationContext: 'territory'` eliminates the entire cap (all consecutive top rings of P's colour) from an eligible P-controlled stack outside the region.
      - **Recovery context:** `eliminationContext: 'recovery'` extracts one buried ring of P from a stack outside the region (stack need not be controlled by P; it must contain a buried ring of P).

      ```json
      {
        "type": "eliminate_rings_from_stack",
        "targetStack": PosKey,
        "eliminationContext": "territory" | "recovery"
      }
      ```

    - If P has no valid elimination target (no eligible controlled stack outside region for normal, or no buried ring outside region for recovery), that region cannot be processed and `no_territory_action` is recorded for it.

  - **Turn completion:**
    - After all processing completes, victory checks per RR-CANON-R170–R173.
    - Turn rotates per RR-CANON-R201.
  - References: RR-CANON-R074–R076, RR-CANON-R121–R122, RR-CANON-R144–R145.

---

## 6. Lines and Graduated Line Rewards

- **[RR-CANON-R120] Line definition and detection.**
  - A line for player P is a maximal sequence of positions `[p0, ..., pk]` such that:
    - Each `pi` currently contains a **marker** of P (no stacks, no collapsed spaces).
    - Each `pi` is adjacent to `pi+1` along a single line axis (per `lineAdjacency`).
    - No empty cells, opponent markers, stacks, or collapsed spaces appear between positions in the sequence.
  - A line is **eligible** if `len = k+1 ≥ requiredLength`, where `requiredLength` is:
    - 4 for `square8` in 2-player games.
    - 3 for `square8` in 3-4 player games.
    - 4 for `hex8` in 2-player games.
    - 3 for `hex8` in 3-4 player games.
    - 4 for `square10`, `square19` and `hexagonal` (all player counts).
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §5.1; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§11.1, 15.3, 16.3, 16.9.4.3.

- **[RR-CANON-R121] Line processing order.**
  - After movement and any captures:
    - Compute all eligible lines in the current state.
    - While at least one eligible line remains:
      - Moving player P chooses one eligible line L to process. This choice is
        always represented as an explicit, player-visible line-processing
        decision in the `line_processing` phase (for example:
        - a `process_line` decision for every exact-length line, including
          the case where L is the **only** eligible line; and
        - a `process_line` decision followed by a `choose_line_option`
          decision for overlength lines when a reward choice is available).
      - Apply collapse/elimination for L per RR-CANON-R122 as a consequence
        of that explicit decision.
      - Recompute eligible lines; continue until none remain. Processing is mandatory, and it never stops for lack of a ring to pay with (see the waiver in RR-CANON-R122).
  - Engines and hosts MUST NOT auto-collapse lines as a silent side effect of
    movement or capture moves, even when there is only a single eligible line
    for P. Every processed line (exact-length or overlength) corresponds to
    at least one explicit decision move recorded in the game history.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §5.2; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§4.6, 11.2–11.3, 15.4 Q7.

- **[RR-CANON-R122] Line collapse and elimination.**
  - Let requiredLen be the effective threshold defined in RR-CANON-R120 (3 or 4).
  - For a chosen eligible line of length len:
    - **Case 1: len == requiredLen.**
      - Collapse **all** markers in the line to collapsed spaces owned by P.
      - P **must** eliminate **one ring** from the top of any stack P controls (including height-1 standalone rings). See RR-CANON-R022 for single-ring elimination semantics.
      - Any stack P controls is an eligible target for line elimination—there is no height or multicolor restriction.
    - **Case 2: len > requiredLen.**
      - P chooses Option 1 or Option 2:
        - **Option 1 (max Territory):** collapse **all len** markers in the line and then eliminate one ring from a controlled stack as above.
        - **Option 2 (ring preservation):** choose any contiguous subsegment of length requiredLen within the line; collapse exactly those requiredLen markers; eliminate **no** rings.
      - The free Option 2 is a deliberate reward for building a longer line than required, and gives P a real choice between territory and rings (Section 12.8).
      - This choice between Option 1 and Option 2 is always an explicit,
        player-visible decision (typically via `choose_line_option`); engines
        must not silently default to either option for overlength lines.
    - **No-controlled-stacks waiver:** If P controls zero stacks when an elimination would be required (exact-length lines or Option 1), the elimination cost is waived. The line still collapses, no `eliminate_rings_from_stack` move is recorded, and line processing continues.
  - After each processed line, update all counters and recompute lines.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §5.3; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§4.6, 11.2–11.3, 15.4 Q7, Q22.

- **[RR-CANON-R123] Line elimination requires a separate interactive decision (canonical clarification).**
  - The ring elimination cost for line processing (when required by RR-CANON-R122 and P controls at least one eligible stack) is represented as an **explicit, separate** `eliminate_rings_from_stack` move following the `process_line` or `choose_line_option` move.
  - **Rationale (human UX and consistency):**
    - Per RR-CANON-R206, "Hosts must expose forced elimination as an **interactive decision** for the acting agent...whenever more than one eligible target exists." The same principle applies to line elimination.
    - When a player has multiple controlled stacks, they should explicitly choose which stack to eliminate from—this is a meaningful strategic decision.
    - This provides consistency with territory processing which also uses separate `eliminate_rings_from_stack` moves.
    - Separate moves provide better debuggability with clear state at each decision point.
  - **Move sequence (when elimination is required):**
    1. `process_line` or `choose_line_option` - collapses the line markers to territory
    2. `eliminate_rings_from_stack` - eliminates one ring from the player's chosen controlled stack
  - **Pending elimination state:**
    - After applying `process_line` or `choose_line_option` (for Option 1/collapse-all), engines must set a pending elimination flag (e.g., `pendingLineRewardElimination: true`) **only if** at least one eligible controlled stack exists.
    - While this flag is set, `eliminate_rings_from_stack` moves are legal in the `line_processing` phase.
    - The `eliminate_rings_from_stack` move for line processing eliminates exactly **one ring** from the top of any controlled stack (not the entire cap, per RR-CANON-R022).
    - After the elimination move, the pending flag is cleared and normal line processing continues.
  - **Move enumeration:**
    - When `pendingLineRewardElimination` is true, engines must enumerate one `eliminate_rings_from_stack` move for each eligible controlled stack.
    - All controlled stacks with capHeight > 0 are eligible targets.
  - **AI self-play and deterministic policies:**
    - AI agents and self-play harnesses may use seeded RNG or stable policies to select among eligible elimination targets.
    - The engine's role is to enumerate all legal targets; the agent chooses one.
  - **Implementation note (parity enforcement):**
    - All engines (Python, GPU, TypeScript) must use the two-move sequence (collapse then eliminate).

  - References: RR-CANON-R022, RR-CANON-R075, RR-CANON-R206.

> **Example E1 – Exact-length line with elimination (8×8).**
>
> - Board: `square8`, 2-player.
> - Situation: Late game, Player 1 (P1) has just completed a non-capture movement that forms a single, exact-length line of their own markers and does **not** disconnect any Territory regions. P1 controls at least one stack.
> - Canonical sequence:
>   1. P1 plays their interactive move (e.g., a `move_stack`).
>   2. The engine detects one eligible line for P1. Even though it is the only line, P1 must process it via an explicit `process_line` decision:
>      - One `process_line` move is recorded, collapsing the line markers to territory.
>      - The engine sets `pendingLineRewardElimination: true`.
>   3. P1 must choose which stack to eliminate from via an explicit `eliminate_rings_from_stack` move:
>      - One `eliminate_rings_from_stack` move is recorded, eliminating one ring from the chosen stack.
>      - The engine clears `pendingLineRewardElimination`.
>   4. No other lines remain; the engine proceeds to territory_processing.
>   5. Because no Territory regions were disconnected, P1 records `no_territory_action`; victory checks and turn rotation follow.
> - Replay behaviour:
>   - A canonical GameReplayDB for this turn records:
>     - the original `move_stack` (or `overtaking_capture`),
>     - the explicit `process_line`, and
>     - the explicit `eliminate_rings_from_stack` (for exact-length and Option 1).
>   - Canonical replay must reach the post-line state **only** by applying those explicit moves in order; it may not inject additional collapses or eliminations between them.

---

## 7. Territory Disconnection and Region Processing

- **[RR-CANON-R140] Region discovery.**
  - Using `territoryAdjacency`, compute all regions for each wall colour B as in RR-CANON-R040. The same set of cells found for more than one B is one region.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §6.1; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§12.1–12.2, 16.8, 16.9.6.

- **[RR-CANON-R141] Physical disconnection criterion.**
  - A region R is **physically disconnected** if every adjacency path from any cell in R to any non-collapsed cell outside R must cross only:
    - Collapsed spaces (any color), and/or
    - Board edge (off-board), and/or
    - Markers belonging to exactly **one** player B (the border color).
  - All non-collapsed marker cells that participate in blocking paths must belong to B; if markers of multiple players are required to block all paths, R is not physically disconnected.
  - Every region of RR-CANON-R040 meets this test by construction, with B as its border colour (or no border colour, if it is enclosed only by collapsed spaces and board edges).
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §6.1; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§12.1–12.2, 15.4 Q15, Q20.

- **[RR-CANON-R142] Color-representation criterion.**
  - Let ActiveColors be the set of players that currently have at least one ring anywhere on the board (in any stack, at any depth; rings in hand do not count).
  - Let RegionColors be the set of players that control at least one stack (by top ring) whose cell lies in R.
  - R is **color-disconnected** if RegionColors is a **strict subset** of ActiveColors.
  - If RegionColors == ActiveColors, R is **never** treated as disconnected, regardless of physical barriers.
  - RR-CANON-R147, where a game has it, adds that at most one player may control stacks in R.
  - The two sets are measured differently on purpose. A player whose only rings on the board are buried counts as active but cannot represent themselves in any region, so while such a player exists every enclosed region is color-disconnected.
  - **Empty regions:** If a region contains no stacks at all (only empty cells and/or markers), then RegionColors = ∅ (empty set). Since the empty set is always a strict subset of any non-empty ActiveColors set, an empty region automatically satisfies the color-disconnection criterion. Such regions are fully eligible for processing, subject to physical disconnection (RR-CANON-R141) and the self-elimination prerequisite (RR-CANON-R143).
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §6.2; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§12.1–12.2, 15.4 Q10, Q15.

- **[RR-CANON-R147] At most one player's stacks in a claimed region (standard games on every board but one).**
  - **Status:** decided by the project owner on 29 December 2026. New standard games with three or four players have it on every board except `hexagonal`, where it is still open, and off by default. Both engines apply it to a game with `rulesOptions.claimStacks = 'one-player'`, or with the older `rulesOptions.territoryRules = 'land-target'`, which means RR-CANON-R064 as well. In every game without it, so also in every classic game, RR-CANON-R142 alone decides.
  - A region R may be claimed only if, besides RR-CANON-R141 and R142, **at most one player controls stacks in R** (`|RegionColors| ≤ 1`). It may be any player, also the one who claims. Markers and buried rings in R do not count.
  - It also applies to claims in a recovery action.
  - **Two players:** nothing changes. A region with stacks of both players never meets RR-CANON-R142.
  - RR-CANON-R142 still matters when only one player has rings on the board: a region with a stack of that player cannot be claimed.

- **[RR-CANON-R143] Self-elimination prerequisite.**
  - For each candidate region R and moving player P:
    - Consider the hypothetical state where all rings in R are eliminated.
    - If P would still control at least one stack **outside R** in that hypothetical state, then P may process R (subject to paying a self-elimination cost by eliminating an entire stack cap).
    - Otherwise, P is **not allowed** to process R at this time; R remains unchanged.
  - **Keep a stack (Simple, and the standard on the other boards).** With `rulesOptions.territoryClaim = 'keep-a-stack'`, P must control at least **two** stacks outside R in that hypothetical state, so that one is left after paying. The test is made for each region, so a turn with several claims stops when one stack is left.
  - Without that option P's last stack may pay for a claim. This is the optional **sudden death** rule.
  - **A stack at the start (Skilled).** With `rulesOptions.territoryClaim = 'stack-at-start'` one stack outside R is enough, so the last one may pay, but only if P controlled a stack when the turn began.
  - **Any claim when somebody is far ahead (Expert).** With `rulesOptions.territoryClaim = 'any-when-ahead'` the rule is the same, but while one player is **far ahead** that limit is off for every player. A player is far ahead with more than half of `pointsTarget` and more than twice the points of every other player, counted when the turn begins.
  - A claim in a recovery action is not limited by these options if P controlled no stack when the turn began: it is paid with a buried ring.
  - Each stack cap outside R can be used to pay for **one** region only. After processing a region, recompute the prerequisite for remaining regions.
  - **Exception for recovery actions:** When territory processing is triggered by a recovery action (RR-CANON-R114), the self-elimination cost is one buried ring extraction per region, not an entire stack cap.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §6.3; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§12.2, 12.3, 15.4 Q15, Q23.

- **[RR-CANON-R144] Region processing order.**
  - After all line processing completes:
    - Compute all regions R that are both physically disconnected and color-disconnected.
    - In any order chosen by P:
      - For each R, check the self-elimination prerequisite.
      - If it fails, P may not claim R; R remains unchanged.
      - If it passes, P **may** process R per RR-CANON-R145, or decline. Declining is recorded as `skip_territory_processing` (RR-CANON-R075); R stays as it is and may be claimed later, by any player who then qualifies on their own turn.
      - After processing each region, recompute candidate regions (new disconnections may appear).
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §6.4; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§12.2–12.3, 16.8–16.9.8.

- **[RR-CANON-R145] Region collapse and elimination.**
  - For a region R being processed for moving player P:
    1. **Collapse interior:**
       - For every cell in R, remove any stacks or markers and set the cell as a collapsed space owned by P.
    2. **Collapse border markers of the single border color B:**
       - Identify all markers of color B that lie on the border of R and are part of at least one blocking path used to establish physical disconnection.
       - Collapse those markers to P-owned collapsed spaces (they become part of P's Territory).
       - Concretely, these are the markers on cells adjacent to R under `territoryAdjacency` (the border of R as defined in Compact §6.1). Because R is a maximal region bounded only by collapsed spaces, board edges and B markers, every such marker is a B marker. Markers that touch the border only diagonally (e.g. the corners of a square marker ring), markers further along a marker chain, and markers of any other colour are not collapsed. This applies identically on `square8`, `square19`, `hex8` and `hexagonal`.
    3. **Eliminate internal rings:**
       - For every stack originally in R, remove all rings and credit them as eliminated to P.
       - For empty regions (containing no stacks), this step eliminates zero rings, but processing remains valid.
    4. **Mandatory self-elimination:**
       - Eliminate the **entire cap** (all consecutive top rings of P's colour) from a P-controlled stack that lies outside R.
       - **Cap definition:** The cap consists of all consecutive rings of P's colour counting from the top of the stack. **All controlled stacks outside the region are eligible** cap elimination targets for territory processing:
         - **(i) Mixed-colour stack:** For a stack where P controls (top rings are P's colour) but other players' rings are buried beneath (e.g., `[P, P, Q, P]` from top to bottom), the cap is the top consecutive P rings (2 in this example). Eliminating this cap removes P's control while preserving the buried rings.
         - **(ii) Single-colour stack of height > 1:** For a stack consisting entirely of P's rings with height > 1 (e.g., `[P, P, P]`), the entire stack is the cap and must be eliminated. This removes the stack from the board entirely.
         - **(iii) Height-1 standalone ring:** For a single ring of P's colour, the entire stack (the one ring) is eliminated. This is equivalent to removing the stack entirely.
       - **Exception for recovery actions:** When territory processing is triggered by a recovery action (RR-CANON-R114), the self-elimination cost is one buried ring extraction instead of an entire stack cap.
    5. Update all counts and recompute regions.
  - All eliminated rings from steps 3 and 4 are credited to P.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §6.4; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§12.2–12.3, 16.8–16.9.8.

---

## 8. Victory and Game End

- **[RR-CANON-R170] Points victory, or ring-elimination victory in a classic game.**
  - **Standard game:** when a turn is over and its points are added (RR-CANON-R063), a player with `points ≥ pointsTarget` wins immediately. Only the player whose turn it is gains points, so two players cannot get there together.
  - If one turn reaches both the territory victory and the points target, territory ends the game first. The winner is the same player.
  - Results still name this ending `ring_elimination`.
  - **Classic game:** After completing all phases of a player's turn (including line and Territory processing), if any player P has `P.eliminatedRingsTotal ≥ victoryThreshold`, that player wins immediately by elimination.
  - Two players cannot reach the threshold together: only the player whose turn it is gains eliminated rings, and the game ends at the end of the turn on which a player first reaches it.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §7.1; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§13.1, 16.9.4.5.

- **[RR-CANON-R171] Territory-control victory.**
  - Checked once a turn, when its last line and claim are settled and before its points are counted. If any player P satisfies BOTH conditions in RR-CANON-R062 (v2), that player wins immediately by Territory:
    1. `territorySpaces[P] >= territoryVictoryMinimum`
    2. `territorySpaces[P] > sum(territorySpaces[Q])` for all opponents Q
  - Multiple players cannot simultaneously satisfy this because condition 2 requires strict dominance over all opponents combined.
  - Standard games with three or four players need only the land target of RR-CANON-R064. Two players still cannot reach it together, because only the player on turn gains spaces and the game ends at once.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §7.2; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§13.2, 16.2.

- **[RR-CANON-R172] Last-player-standing victory.**
  - Last-player-standing is a third formal victory condition, alongside ring-elimination (RR-CANON-R170) and Territory-control (RR-CANON-R171).
  - For the purposes of this rule, a **real action** for a player P on their own turn means any legal:
    - ring placement (RR-CANON-R080–R082),
    - non-capture movement (RR-CANON-R090–R092),
    - overtaking capture segment or chain (RR-CANON-R101–R103),
      and **does not** include:
      - pure forced-elimination actions from RR-CANON-R100, or
      - recovery actions from RR-CANON-R110–R115.
  - A **full round of turns** is one contiguous cycle of turns in player order in which each player receives exactly one turn.
  - A player P wins by last-player-standing if all of the following hold:
    - **First round:** There exists at least one full round of turns such that:
      - On P's turn in that round, P has at least one legal real action available at the start of their action; and
      - On every other player's turns in that same round, those players have **no** legal real action available at the start of their action (they may have only forced-elimination actions, or no legal actions at all).
    - **Second round:** After the first round completes (including all line and Territory processing), on the following round P remains the only player who has any legal real action available at the start of their turn.
    - **Third round:** After the second round completes, on the following round P remains the only player who has any legal real action available at the start of their turn.
    - **Available, not taken:** last-player-standing asks who can still play, so a real action counts when it is available, whether or not P takes it. For example, a recovery-eligible player who could place but chooses `skip_placement` and recovers still counts as able to play.
    - **Victory declared:** Victory is checked at the start of P's next turn after the third round completes (including all post-movement processing). By then every other seat still in turn rotation (i.e., every non-permanently-eliminated player) has had its turn since P last acted and has recorded its required no-action or forced-elimination moves. P is declared the winner by last-player-standing if, at that point, P still has a legal real action available and no other player with material has one. Declaring at P's next turn, not at the end of the round, ensures every other player has had a turn after P's final action, so an opponent whom that action re-enabled can show it.
  - Players who still have rings on the board (including rings buried inside mixed-colour stacks) but whose only legal actions on their turns are forced eliminations, or who have no legal actions at all, are **temporarily inactive** for last-player-standing purposes. A player is temporarily inactive on their own turns when either:
    - they control no stacks on the board and have no legal placements (because they have no rings in hand or all placements would be illegal); or
    - they do control stacks but have no legal placements, no legal moves or overtaking captures, and no other legal turn actions at all, so their only possible turn action is forced elimination (RR-CANON-R100).
  - **Empty/temporarily inactive seats still take turns:** All non-permanently-eliminated seats, including those with no stacks and no rings in hand, must still traverse every phase of their turn and record the canonical no-action/FE moves required by RR-CANON-R075. Permanently eliminated players are removed from turn rotation (RR‑CANON‑R201) and do not participate in the full-round count.
  - Temporarily inactive players prevent an LPS victory until they have been continuously in this "no real actions" state on each of their turns throughout all three qualifying rounds above. A temporarily inactive player can return to full activity if they regain a real action, most commonly by gaining control of a multicolour stack whose top ring becomes their colour or by reduction of the height of a stack they control so that it can move again. If any such player regains a real action before all three rounds have been completed, the last-player-standing condition is not met and must be re-established from that point.
  - **Optional explicit-v2 rule set (not the default):** recordings and studies that set `turnProtocol: "explicit-v2"` follow the earlier wording of this rule. The win is declared at the end of the third round, before the next round's first seat acts, and real actions must actually be **taken** (the winner places, moves or captures in every round; a blocked seat must not act). The default rule above differs on both counts: it checks at the start of P's next turn, and counts real actions that are available. explicit-v2 also skips one forced-elimination shortcut at the end of line processing. No game mode, server default, AI or training configuration enables it by default; it is opted into per recording or study (for example `qualify_search.py --explicit-turns`).
  - In standard games RR-CANON-R174 counts real moves that are played, and a single ring placed and lost on a marker is not one.
  - References: [`docs/rules/HUMAN_RULES.md`](docs/rules/HUMAN_RULES.md) §5.3; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §13.3.

- **[RR-CANON-R173] Global stalemate and tiebreaks.**
  - If **no** player has any legal placement, movement, capture, or forced elimination available (global stalemate):
    - This can occur only once no stacks remain on the board; otherwise forced elimination would be available to someone.
    - Convert all rings in hand for each player into eliminated rings credited to that player.
    - Rank players by, in order:
      1. Most collapsed spaces (Territory).
      2. If tied, most eliminated rings (including converted rings in hand). Counting rings in hand is a deliberate reward for holding them back (Section 12.8).
      3. If still tied, most markers on the board.
      4. If still tied, the tied player who most recently completed a turn action (RR-CANON-R074, including `recovery_slide`; bookkeeping no-action moves and skips do not count).
    - Highest rank wins.
  - In standard games, under RR-CANON-R174, a full round without a real move also ends the game, by this same ladder.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §7.4; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §§13.4, 15.4 Q11.

- **[RR-CANON-R174] Round without a real move (standard games).**
  - **Status:** decided by the project owner on 29 December 2026. Since 1 January 2027 every new standard game has it: `rulesOptions.realMoves: 'played'`. The exception is joined sides with corners. Every game without that option follows RR-CANON-R172 and R173 as written above.
  - It is meant for every board and 2, 3 or 4 players. Classic games keep RR-CANON-R172 and R173 as they are.
  - **Real move.** A turn is a **real move** if the player places, moves or captures in it, or if a blocked player claims a region in it (RR-CANON-R072), with one exception, the **lost single ring**: the player places exactly **one** ring on an empty space, moves it onto a marker, and it is eliminated there (RR-CANON-R091, R092), and the turn forms no line and claims no region. Such a turn stays legal and its ring still scores, but it is not a real move. Placing two or three rings, or placing on a stack, is a real move, also when the stack lands on a marker. Recovery, forced elimination and turns without an action are not real moves.
  - **A round without a real move ends the game.** Count the turns in a row that were not real moves. When every player still in turn rotation has had such a turn in a row, the game ends and the ladder of RR-CANON-R173 names the winner, with rings in hand counted as eliminated. The count starts again after:
    - a real move,
    - a forced elimination, or
    - a lost single ring, if the player had a real move available at the start of that turn. **So a lost single ring counts toward ending the game only if the player had no real move.**
  - **When a player leaves** (RR-CANON-R185), both counts of this rule start again, as the rounds of RR-CANON-R172 do.
  - **Available** means: some placement, movement or capture would be a real move, judged without looking at lines and claims.
  - **Last player standing is counted by real moves played.** Where this rule applies, it replaces "available, not taken" in RR-CANON-R172. At the start of P's turn, P wins if P made a real move on each of P's last three turns, no other player has made one since the first of those three, and P has a real move available. A lost single ring is never a real move here, whether or not the player had another choice.
  - **Why.** At the end of many games players only placed single rings and lost them on markers, which changed nothing. The condition "only if the player had no real move" is needed because otherwise one player could lose a ring, the next could copy it, and the leader would win on a nearly open board.
  - References: [`docs/rules/STANDARD_RULES.md`](docs/rules/STANDARD_RULES.md#a-lost-single-ring); [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §13.4; [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §7.4; [`docs/rules/HUMAN_RULES.md`](docs/rules/HUMAN_RULES.md) §5.4.

### 8.4 Players Who Leave

- **[RR-CANON-R185] Leaving a game.**
  - A player **leaves** by resigning, by running out of time, or by being removed (for example after staying disconnected). Leaving is final. A player who is already permanently eliminated has no part left to give up, so closing the game then is not a departure.
  - **Staying disconnected.** A player who has lost the connection and not returned in time is removed only while a human opponent who is still in the game is connected. Computer players and spectators do not count. While no such opponent is connected, nobody is removed: the game stays open, the clock keeps running, and the player to move can run out of time. When a player returns to a game in which nobody was connected, the players still missing get the full time to return again, even if their earlier time had not ended yet. After a restart of the server, the same holds for a game that had already started: once a player is back, everyone still missing gets the full time to return. If the game had not changed for more than 48 hours, a player who has not reconnected since can lose only on time. This holds for rated and unrated games. (Decision of 24 December 2026.)
  - **Two players.** The game ends at once and the other player wins.
  - **Three or four players: the others play on.** (Decision of 23 December 2026.)
    1. **When it takes effect.** On the leaver's own turn, at once, even in the middle of the turn. What was already completed in that turn stands, and nothing further is processed for it. On another player's turn, as soon as that turn is complete, or at once if that player has not acted yet. If that turn ends the game, nobody has to leave it any more.
    2. **The leaver's rings come off.** Remove every ring of the leaver's colour from hand and from every stack, including rings buried under or lying between other rings. The remaining rings keep their order. A stack that still has rings belongs to the owner of its new top ring, and an emptied stack is gone.
    3. **Nobody is credited.** These rings are removed from the game, not eliminated. They count towards no player's victory and no player's score.
    4. **Everything else stays.** The leaver's markers and collapsed spaces remain on the board and keep their colour. The spaces still count as an opponent's Territory in RR-CANON-R171. The victory thresholds stay as they were at the start.
    5. **The leaver cannot win** under any victory condition, including the stalemate tiebreaks of RR-CANON-R173. They take no more turns.
    6. **Whose turn it is.** After a departure on the leaver's own turn, the next player in seat order with any rings in the game starts a new turn. After any other departure, the player whose turn was about to start still starts it.
    7. **Last-player-standing starts again.** The three rounds of RR-CANON-R172 are counted afresh from the next turn, because removing rings can free or block the players who remain.
  - **When only one player has not left,** that player wins at once. This is the only case in which leaving ends the game by itself. A player who did not leave but has no rings still counts as having stayed.
  - **When nobody who stayed has a legal action,** the game is decided by RR-CANON-R173 among the players who stayed.
  - **Ranking.** Players who left are ranked by the first step of RR-CANON-R177.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §7.5; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §13.7; [`docs/rules/HUMAN_RULES.md`](docs/rules/HUMAN_RULES.md) §5.6.

### 8.5 Player Ranking

- **[RR-CANON-R175] Turn-material, temporary elimination, and permanent elimination definitions.**
  - **Turn-material:** A player P has **turn-material** if and only if at least one of the following holds:
    - P controls at least one stack on the board (a stack whose top ring is P's colour); or
    - `P.ringsInHand > 0`.
  - Rings that are **buried** (not on top of a stack) do **not** grant turn-material to their owner.
  - **Temporarily eliminated:** A player P is **temporarily eliminated** at turn T if P lacks turn-material at the start of turn T but still has at least one ring somewhere in the game (buried in another player's stack, for example). Temporary elimination is reversible: if stack control changes later reveal P's buried ring on top, P regains turn-material and is no longer eliminated.
  - **Permanently eliminated:** A player P is **permanently eliminated** at turn T if P has **no ring material of any kind remaining anywhere in the game**:
    - `P.ringsInHand == 0`, AND
    - P controls no stacks (no stack has P's ring on top), AND
    - P has no rings buried in any stack on the board (no ring of P's colour exists anywhere in any stack).
  - Permanent elimination is **irreversible**: once a player has zero rings in the game, they cannot regain material.
  - **Elimination turn for ranking:** `eliminationTurn[P]` = the first turn number T at which player P was **permanently eliminated** (i.e., had zero rings anywhere). This is distinct from temporary elimination.
    - If P is never permanently eliminated (still has rings in any form at game end), `eliminationTurn[P] = NEVER_ELIMINATED` (∞).
    - A player who was temporarily eliminated but later regained turn-material (via buried rings resurfacing) has `eliminationTurn[P] = NEVER_ELIMINATED` if they still have rings at game end.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §8.1.

- **[RR-CANON-R176] Victory-type independence of ranking.**
  - The same tiebreaker cascade (RR-CANON-R177) applies to rank **all** players regardless of how the game ended:
    - Ring-elimination victory (RR-CANON-R170).
    - Territory-control victory (RR-CANON-R171).
    - Last-player-standing victory (RR-CANON-R172).
    - Global stalemate (RR-CANON-R173).
    - Everyone else left (RR-CANON-R185).
  - The winner is always the player who met the victory condition, in a global stalemate the player chosen by the RR-CANON-R173 tiebreaks, or the only player who has not left. The cascade orders only the **other** players. The two ladders share their first three steps. They differ in the fourth: R173 must name a single winner, so it uses the most recent turn action; R177 may leave players tied.
  - Leaving the game affects the ranking whoever wins: see the first step of RR-CANON-R177.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §8.2.

- **[RR-CANON-R177] Ranking tiebreaker cascade.**
  - **Players who left come last.** A player who resigned, ran out of time or was removed from the game ranks below every player who did not, including players with no rings left. Nothing they had on the board changes this. Among several such players, the one who left later ranks higher. Players who left at the same moment share a rank. (Decision of 23 December 2026: leaving must never give a better place than playing on.)
  - To rank the other players apart from the winner from best to worst, evaluate the following criteria in strict priority order:
    1. **Territory (collapsed spaces)**: More is better.
    2. **Eliminated rings total**: More is better. Includes rings converted from hand at game end (RR-CANON-R173).
    3. **Markers on board**: Count of markers belonging to player P specifically (not total markers). More is better.
    4. **Permanent elimination turn**: Later is better. A player who was never permanently eliminated (`eliminationTurn = NEVER_ELIMINATED`) ranks higher than any player who was permanently eliminated. Temporary elimination (loss of turn-material with buried rings remaining) does not affect this criterion.
  - If two players are tied on all four criteria, they share the same rank.
  - Player ID (seat number) is **not** a tiebreaker; ties are genuine and result in shared ranks.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §8.3.

- **[RR-CANON-R178] Rank assignment algorithm.**
  - Define the comparison function:

    ```text
    // leftAt = when the player left the game, or STAYED (later than any departure)
    compareRankingScore(A, B):
      if A.leftAt ≠ B.leftAt: return sign(A.leftAt − B.leftAt)
      if A.leftAt ≠ STAYED: return 0  // left at the same moment
      if A.territorySpaces ≠ B.territorySpaces: return sign(A.territorySpaces − B.territorySpaces)
      if A.eliminatedRingsTotal ≠ B.eliminatedRingsTotal: return sign(A.eliminatedRingsTotal − B.eliminatedRingsTotal)
      if A.markersOnBoard ≠ B.markersOnBoard: return sign(A.markersOnBoard − B.markersOnBoard)
      if A.eliminationTurn = NEVER_ELIMINATED and B.eliminationTurn ≠ NEVER_ELIMINATED: return +1
      if B.eliminationTurn = NEVER_ELIMINATED and A.eliminationTurn ≠ NEVER_ELIMINATED: return −1
      if A.eliminationTurn ≠ B.eliminationTurn: return sign(A.eliminationTurn − B.eliminationTurn)
      return 0  // tied on all criteria
    ```

  - The winner has rank 1, always alone. Sort the other players by `compareRankingScore` in descending order (highest score = rank 2).
  - Assign ranks using **standard competition ranking**:
    - Players with equal scores share the same rank.
    - The next distinct rank skips by the count of tied players.
    - Example: If players A and B share rank 2, the next player gets rank 4 (not rank 3).
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §8.4.

- **[RR-CANON-R179] Rank assignment examples.**
  - **Example 1 (Ring-elimination, 3 players):**
    - P1 reaches `victoryThreshold` eliminated rings → P1 wins (rank 1).
    - P2: territory=5, elimRings=10, markers=3, never permanently eliminated.
    - P3: territory=5, elimRings=10, markers=2, never permanently eliminated.
    - Cascade: P2 and P3 tie on territory and elimRings; P2 has more markers → P2 rank 2, P3 rank 3.
  - **Example 2 (LPS victory, 4 players):**
    - P2 wins by last-player-standing → P2 rank 1.
    - P1: territory=0, elimRings=5, markers=0, permanently eliminated turn 20 (zero rings anywhere).
    - P3: territory=0, elimRings=5, markers=0, permanently eliminated turn 15 (zero rings anywhere).
    - P4: territory=0, elimRings=5, markers=0, never permanently eliminated (still has buried rings).
    - Cascade: P4 never permanently eliminated → P4 rank 2. P1 permanently eliminated later than P3 → P1 rank 3, P3 rank 4.
  - **Example 3 (Territory victory with tie):**
    - P1 satisfies territory victory conditions (>= minimum AND > opponents combined) → P1 wins (rank 1).
    - P2: territory=10, elimRings=8, markers=4, never permanently eliminated.
    - P3: territory=10, elimRings=8, markers=4, never permanently eliminated.
    - Tied on all criteria → P2 and P3 share rank 2. Final: P1=1, P2=2, P3=2.
  - **Example 4 (Temporary vs permanent elimination):**
    - P1 loses all controlled stacks on turn 30 but has 2 rings buried under P2's stacks → **temporarily eliminated** (no turn-material, but rings exist).
    - On turn 45, P2's capture eliminates a ring from that stack, revealing P1's ring on top → P1 regains turn-material and is no longer eliminated.
    - P1 later loses all rings (none controlled, none buried, none in hand) on turn 60 → **permanently eliminated**.
    - `eliminationTurn[P1] = 60` (the permanent elimination turn, not the temporary one).
  - **Example 5 (Global stalemate):**
    - No stacks remain; rings in hand converted to eliminated rings.
    - P1: territory=12, elimRings=15, markers=6.
    - P2: territory=12, elimRings=15, markers=6.
    - Tied on territory, eliminated rings and markers → the winner is the tied player who most recently completed a turn action (RR-CANON-R074, including `recovery_slide`; bookkeeping no-action moves and skips do not count) (RR-CANON-R173). If that is P2, P2 ranks 1 and P1 ranks 2: no shared first place and no seat-number tie-break.
  - **Example 6 (A player leaves, 4 players):**
    - P3 runs out of time holding the most territory, and P1 is the winner.
    - P2: territory=2. P4: territory=0, permanently eliminated.
    - P3 left → P3 is last. Final: P1=1, P2=2, P4=3, P3=4.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §8.5.

---

## 9. Randomness and Determinism

- **[RR-CANON-R190] No randomness.**
  - RingRift is a perfect-information game with no chance elements. All state transitions are deterministic given:
    - The current `GameState`.
    - The player's choice of legal action and any required tie-breaking choices (e.g., which line/region to process next, which self-elimination to perform).
  - References: [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §1.1; [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) preamble, §8–9.

- **[RR-CANON-R191] Progress and termination invariant.**
  - Define global measure `S = M + C + E` where:
    - M = number of markers on the board.
    - C = number of collapsed spaces.
    - E = total eliminated rings credited to any player.
  - Under all legal moves and forced eliminations:
    - Any movement or capture increases S by at least 1.
    - Collapsing markers to Territory preserves M + C.
    - Any elimination strictly increases E.
    - Forced elimination strictly increases E.
    - No rule ever decreases C or E.
  - Two actions can leave S unchanged. A **placement** does, but it uses up rings in hand, which are never refilled, and it is always followed by a movement or capture in the same turn. A **free recovery line** (Option 2) turns markers into the same number of collapsed spaces without eliminating a ring; it still raises C, which never falls.
  - A **departure** (RR-CANON-R185) takes rings off without eliminating them, so it leaves S unchanged. It can happen at most once per player.
  - So `S + C` strictly increases on every board-changing action except a placement or a departure. It is bounded above by `2 * totalSpaces + totalRingsInPlay`, so only finitely many such actions are possible. Turns on which nobody can change the board lead to the global stalemate (RR-CANON-R173) or a last-player-standing win (RR-CANON-R172), so every legal game terminates in finite time.
  - **Not covered: the option to leave a ring behind** (`rulesOptions.leaveRing`, in new Skilled and Expert games). A step that leaves a ring leaves no marker, so S stays the same. If it lands on a marker, E still rises. If it lands on an empty space, nothing in this proof rises. A ring left in a turn cannot be jumped again in that turn, so every turn ends. Whether every game with that option ends is not proven: [STANDARD_RULES](docs/rules/STANDARD_RULES.md#leaving-a-ring-behind).
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §9; [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md) §13.5.

---

## 10. Optional / Variant Rules and Version Differences

> Private replay qualification uses the explicit-v2 protocol to test RR-CANON-R075, R172 and R204. A cycle can begin at any seat. Evaluate the completed cycle after its last required action, counting a real action actually taken in each qualifying round. Record an empty territory step before a forced elimination. An optional r185-v1 recording applies a departure when it takes effect. It ends the game as soon as only one player has rings, which RR-CANON-R185 does not. A departure or a swap restarts the three-round observation. Public play and older recordings keep their existing behavior.

The canonical ruleset is **parameterized** by board type: the board-type configuration (RR-CANON-R001) encodes all standard variants. Players may also choose **sudden death** claims (RR-CANON-R143) on the other boards, joined edges on `square8` ([STANDARD_RULES](docs/rules/STANDARD_RULES.md)) or a **classic** game (RR-CANON-R063). On `square8` and `hex8` they choose between the three rulesets **Simple**, **Skilled** and **Expert** (RR-CANON-R063), which differ in leaving a ring behind (`rulesOptions.leaveRing`; without it RR-CANON-R092 and R102 apply as written), claims (RR-CANON-R143) and recovery (RR-CANON-R110). The one optional rule that is not part of a preset is the pie rule:

- **[RR-CANON-R180] Pie rule (swap sides).**
  - Optional, 2-player games only, **off by default** (`rulesOptions.swapRuleEnabled`).
  - Player 2 may swap exactly once, at the start of their first turn, after Player 1's first completed turn and before Player 2 takes any other action.
  - Swapping exchanges which **person** plays which colour. The board, rings in hand, eliminated-ring counts, territory and clocks all stay with their colour.
  - Turn order by colour does not change: the second colour is still to move. That colour now belongs to the person who made the opening move. The person who swapped therefore owns the opening position and waits for the reply; nobody moves twice in a row.
  - References: [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md) §1.1; `src/shared/engine/swapSidesHelpers.ts`.

Key version-dependent parameters:

- Line length (`lineLength`):
  - `square8`: 4 (2-player), 3 (3–4 player).
  - `hex8`: 4 (2-player), 3 (3–4 player).
  - `square19`, `hexagonal`: 4.
- Adjacency:
  - Movement and lines use Moore for square boards, hex adjacency for hex.
  - Territory uses Von Neumann for square boards, hex adjacency for hex.
- Rings per player, total rings, points targets and derived victory thresholds follow RR-CANON-R020 and R061–R063.

Any localized prose that diverges from these parameterized values in the Complete Rules (e.g., examples that use "4 or 5" markers as the required line length) is treated as **non-canonical** in favor of the table in the Compact Spec and RR-CANON-R001.

---

## 11. Relationship Between Complete and Compact Rules

### 11.1 General relationship

- The Compact Spec restates these rules for engine and AI authors. The Complete Rules teach them with prose and examples. Neither may add or change a rule.
- If either differs from an RR-CANON rule here, the RR-CANON rule wins and the other text must be corrected.

### 11.2 Points that earlier texts stated differently

The Complete and Compact Rules now agree with this document on all of the points below. They are kept because older notes, tests and discussions may still use the earlier readings.

1. **Landing flexibility (movement + capture).**
   - Complete Rules: FAQ Q3 and simplified 8×8 / quick-comparison sections now align with the unified landing rule (landing on any marker is legal).
   - Compact Spec: §3.2 unifies the rule: **all** versions allow landing on any valid space beyond markers meeting the distance requirement; you are not required to stop at the first such space.
   - Category: **Resolved doc drift** (no remaining divergence).
   - Canonical: Follow the unified rule from the Compact Spec (RR-CANON-R091–R092).

2. **Line-length wording ("4 or 5" vs required length).**
   - Older text spoke of "lines of exactly the required length (4 or 5)".
   - Compact Spec: §5 uses parameterized `lineLength` (square8/hex8: 4 for 2-player, 3 for 3–4 player; square19/hexagonal: 4), and treats any len > lineLength as "overlength".
   - Category: **Simplification / correction**.
   - Canonical: Use parameterized `lineLength` only; RR-CANON-R120–R122 control.

3. **Graduated line rewards threshold on 8×8.**
   - Older text gave different starting lengths for the "graduated rewards" choice on 8×8.
   - Compact Spec: Treats any len > lineLength as overlength with Options 1 and 2 (i.e., >4 on 8×8 and hex8 in 2-player, >3 in 3–4 player).
   - Category: **Simplification** (compact version generalizes rule).
   - Canonical: Follow the general rule: any len > lineLength is overlength with Options 1 and 2 (RR-CANON-R122).

4. **Explicit line decisions vs auto-processing.**
   - Some early engine implementations and prose describe auto-collapsing a
     single exact-length line immediately after a movement/capture, without
     surfacing a separate line-processing decision.
   - RR-CANON-R121–R122 clarify that **all** line processing—both exact-length
     and overlength—must be expressed as explicit, player-visible decisions in
     the `line_processing` phase (`process_line` / `choose_line_option` +
     any required self-elimination decisions). Engines must not silently
     process lines as a side effect of other moves, even when there is only
     one eligible line.
   - Canonical: Treat line processing as purely decision-driven; any
     auto-processing behaviour is a non-canonical UX shortcut and must not
     affect the recorded game history or training data.

5. **Forced elimination impossibility edge case.**
   - Complete Rules: FAQ Q24 aligns with RR-CANON; there is no remaining drift.
   - Compact Spec: §2.3 assumes that if a player controls a stack, they always have at least one ring in the cap to eliminate.
   - Category: **Resolved doc drift** (no remaining divergence).
   - Canonical: Treat forced elimination as always applicable whenever a player controls any stack (RR-CANON-R100).

6. **Territory border marker collapse scope.**
   - Older text spoke of the markers that "actually form" the border, or of a "minimal blocking path", without defining either.
   - Category: **Resolved doc drift** (no remaining divergence).
   - Canonical: RR-CANON-R145. The markers that collapse are exactly the border-colour markers territory-adjacent to the region.

---

## 12. Ambiguities and Underspecified Behaviors

Sections 12.1–12.5 record questions the prose once left open and the canonical choice for each. Section 12.6 records a decision of 23 December 2026, Section 12.7 the known engine differences, and Section 12.8 choices that are deliberate.

### 12.1 Forced elimination reachability

- **Sources.** Complete FAQ Q24; Complete §4.4; Compact §2.3.
- **Ambiguity.** FAQ Q24 suggests a player might "control stacks but all caps have already been eliminated", making forced elimination impossible. Under the stack model, any controlled stack always has at least one top ring of the controlling color, hence capHeight ≥ 1.
- **Interpretation A.** Allow a hypothetical state where a player "controls" a ringless stack or a stack whose top ring is not of their color, blocking forced elimination and forcing a pass.
- **Interpretation B (canonical).** Stack control is always defined by the actual top ring; thus any controlled stack always has at least one ring of the controlling player, and forced elimination is always applicable when a player controls any stack and has no other legal actions.
- **Canonical choice.** Interpretation B, encoded in RR-CANON-R100. FAQ Q24's skip case is treated as non-realizable in a valid engine state.

### 12.2 Border-marker collapse extent

- **Sources.** Complete §12.2, §16.8; Compact §6.1–6.4.
- **Ambiguity.** When collapsing a disconnected region, do **all** markers of the single border color collapse, or only those that are part of the minimal enclosing barrier?
- **Interpretation A.** Collapse all markers of the border color that are orthogonally adjacent to the region, even if some are not necessary for disconnection.
- **Interpretation B.** Collapse only the markers on some minimal enclosing "border path".
- **Canonical choice.** Interpretation A, as stated in RR-CANON-R145 and Compact §6.4: exactly the border-colour markers territory-adjacent to the region (orthogonal on square boards, any of the 6 neighbours on hex boards). Diagonal corners and distant markers stay. Interpretation B gives the same result in most positions but needs a path search and is hard to check by eye.

### 12.3 Line processing when elimination is impossible

- **Sources.** Complete §11.2–11.3, FAQ Q7, Q8, Q22; Compact §5.2–5.3.
- **Ambiguity.** If a player forms a line but controls no stack to pay with (e.g., all rings are buried under opposing caps), is the line processed?
- **Canonical choice.** Yes. RR-CANON-R122 waives the cost, so exact-length lines and Option 1 collapse the line for free, and Option 2 never costs a ring in any case.

### 12.4 Simultaneous multi-region disconnections

- **Sources.** Complete §§12.2–12.3, 16.9.8; Compact §6.3–6.4.
- **Ambiguity.** When a single move simultaneously disconnects multiple regions, can the moving player choose any subset to process, or must they process all disconnectable regions if they can afford self-elimination?
- **Interpretation A.** Once a region qualifies and passes the self-elimination prerequisite, processing it is mandatory.
- **Interpretation B (canonical).** Disconnected regions are processed "in any order chosen by the moving player", and nothing requires processing all eligible regions; skipping a region is allowed.
- **Canonical choice.** Interpretation B. RR-CANON-R144 treats region processing as optional per-region, constrained only by the prerequisite. This matches the emphasis on player choice and strategic chain-reaction control in the Complete Rules examples.

### 12.5 Ownership of eliminated rings in chain reactions

- **Sources.** Complete §12.2–12.3, 16.9.7–16.9.8; Compact §6.4, §7.1.
- **Ambiguity.** When multiple regions collapse in a chain reaction across several turns, how are eliminated rings attributed if subsequent region collapses are "automatic" results of prior collapses?
- **Interpretation A.** Attribute each region's eliminated rings to the player whose move **directly** caused that region to become newly disconnected (may differ from the player who caused earlier collapses).
- **Interpretation B (canonical).** Attribute eliminated rings to the player whose turn is currently being processed and who chooses to process the region (i.e., who pays the self-elimination cost).
- **Canonical choice.** Interpretation B, encoded in RR-CANON-R145 and RR-CANON-R170, and consistent with Compact §6.4 / §7.1: the "moving player" who processes a region is always the credited cause.

### 12.6 Decided: the last player with any rings

- **Situation.** One player controls every stack on the board, and every other player has no rings anywhere (none in hand, none buried).
- **What the rules say.** The game goes on until a victory in RR-CANON-R170–R173 is reached. That is usually a last-player-standing win three rounds later. If the remaining player runs out of moves first, a stalemate follows, and an opponent with more territory can win it.
- **Decision (23 December 2026).** There is no immediate win. The remaining player needs the same three full rounds as anyone else under RR-CANON-R172.
- **What the engines do.** The TypeScript and Python engines follow this rule since 23 December 2026. Before that they ended the game at once and gave the win to the remaining player. Only games recorded with the optional explicit-v2 protocol still end that way.

### 12.7 Known differences between the engines and these rules

- **Territory phase before forced elimination (RR-CANON-R072, R204).** When a player is blocked, has changed nothing and has no region to process, both engines go from `line_processing` straight to `forced_elimination` and record no `no_territory_action`. Play is the same either way; only the phase record differs.
- **Final ranking (RR-CANON-R175–R179).** Implemented for games of three and four players that have a winner. Two limits remain:
  - The elimination turn is not part of the game state. It is found by replaying the moves, and only when a tie needs it. If the moves are missing or do not lead to the final position, the tied players share a place and the result says that their order is unknown.
  - Games that were cut off without a winner have no final ranking. Tools that still need an order for them use their own.
- **Leaving a game of three or four (RR-CANON-R185).** Online and local games follow the rule since 23 December 2026 and store `departureProtocol: "play-on-v1"` with the game. Before that the whole game ended at the first departure, and the first remaining player in seat order won whatever the position. Those older games keep the result they were given.

### 12.8 Deliberate trade-offs

These can look like oversights. They are intended, and engines must not "correct" them.

- **Rings you pay score for you (RR-CANON-R060, R061, R063).** Every cost paid in rings also counts for the payer: as rings in the turn's points, or towards the elimination victory of a classic game. Paying weakens you on the board, and in a standard game it can also cost the stack that multiplies your rings. A forced elimination scores no points.
- **A longer line can be taken for free (RR-CANON-R122).** The reward for building past the required length is a choice: all the territory for one ring, or the required length for nothing.
- **Rings in hand count at a stalemate (RR-CANON-R173).** Rings held back give up board presence during play. In return they count as eliminated rings if the game ends in a stalemate, ahead of markers in the tiebreak order.

---

## 13. Summary for Downstream Agents

- The **core, authoritative transition rules** are those encoded as RR-CANON rules in Sections 1–9.
- Board-type differences are fully captured by RR-CANON-R001 and the parameterized use of `lineLength`, adjacency, and ring counts.
- Victory, last-player-standing, and stalemate behavior follow RR-CANON-R170–R173. The rules define no other way for a game to end by play; Section 12.6 records an engine shortcut that was removed on 23 December 2026 and remains only in the optional explicit-v2 protocol.
- When discrepancies between prose sources arise, this document wins, then [`docs/rules/COMPACT_RULES.md`](docs/rules/COMPACT_RULES.md), then [`docs/rules/COMPLETE_RULES.md`](docs/rules/COMPLETE_RULES.md).
- The progress invariant RR-CANON-R191 guarantees finite termination and is useful for static and dynamic verification.

This canonical spec is intended to be stable; future rule changes should be expressed as additions or replacements of specific RR-CANON rule IDs, preserving traceability back to the original narrative and compact documents.
