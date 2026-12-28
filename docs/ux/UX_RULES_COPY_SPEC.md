# UX Rules Copy Spec (HUD & Sandbox)

> Canonical UX copy for RingRift client surfaces that explain rules in HUD, Sandbox, TeachingOverlay, Onboarding, and curated scenarios. This spec is semantics-first and must remain aligned with RR‑CANON and the current engine.

## 1. Purpose and scope

This document defines **canonical UX copy** for rules-related client surfaces. It is the single reference for:

- HUD victory conditions and ring/territory stats.
- Sandbox phase copy (movement, capture, chain, lines, territory).
- TeachingOverlay topics for movement, capture, chains, lines, territory, and victory.
- Onboarding victory summary.
- Curated sandbox scenarios' `rulesSnippet` text.

Semantics must always match:

- [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md)
- [`../rules/COMPLETE_RULES.md`](../rules/COMPLETE_RULES.md)
- [`../rules/COMPACT_RULES.md`](../rules/COMPACT_RULES.md)
- [`docs/ACTIVE_NO_MOVES_BEHAVIOUR.md`](../rules/ACTIVE_NO_MOVES_BEHAVIOUR.md)
- [`docs/supplementary/RULES_CONSISTENCY_EDGE_CASES.md`](../supplementary/RULES_CONSISTENCY_EDGE_CASES.md)

## 2. Terminology & invariants

**Rings vs markers vs territory**

- _Ring_ – a physical piece on a stack. Still “in play” unless eliminated.
- _Marker_ – a marker token on a space (used to form lines). Lines are **markers only**, never rings.
- _Territory space_ – a collapsed space you permanently own. Territory victory counts territory spaces.

**Elimination vs capture**

- _Captured ring_ – taken by overtaking capture and moved to the **bottom** of your stack. It **stays in play** and does **not** directly count toward elimination victory.
- _Eliminated ring_ – permanently removed from play and credited to the player who caused it (via movement onto markers, line rewards, territory processing, forced elimination, etc).

**Points (R063), the standard on every board**

- Points for a turn = rings eliminated in the turn × stacks controlled when it ends. Say "rings you took out" and "points", never "multiplier".
- Targets and the claim rule of each board: [STANDARD_RULES.md](../rules/STANDARD_RULES.md). Take the number from the game, never from the copy.
- The option where the last stack may pay for a claim is called **"Sudden death"**, the one where a stack must be left **"Keep a stack"**, and the earlier rules **"Classic"**.
- `"Rings out"` is the label of classic games only.

**Elimination threshold of classic games (R060–R061)**

- Per RR-CANON-R061, the victory threshold is calculated as: `round(ringsPerPlayer × (2/3 + 1/3 × (numPlayers - 1)))`.
- For 2-player games, threshold = `ringsPerPlayer`: 18 (8×8 and hex8), 72 (19×19), 96 (hexagonal).
- For 3-player games, threshold increases: 24 (8×8 and hex8), 96 (19×19), 128 (hexagonal).
- For 4-player games, threshold increases further: 30 (8×8 and hex8), 120 (19×19), 160 (hexagonal).
- A player wins by **Ring Elimination** when their credited eliminated rings reach or exceed this threshold.

**Territory threshold (R062-v2, R140–R145)**

- Let `totalSpaces` be the board's cell count.
- Territory victory requires BOTH conditions (RR-CANON-R062-v2):
  1. `territorySpaces >= floor(totalSpaces / numPlayers) + 1` (your "fair share" minimum), AND
  2. `territorySpaces > sum of all opponents' territory` (dominance over opponents)
- Territory victory uses **territory spaces**, not raw markers or stacks.

**Real moves vs forced elimination (R070–R072, R170–R173)**

- _Real moves_ are placements, movements, and captures.
- Forced elimination, recovery and automatic line/territory processing are **not** real moves for LPS.
- Last‑Player‑Standing is determined only by availability of real moves across three consecutive full rounds.

**Elimination cost distinctions (RR-CANON-R022)**

There are three distinct elimination contexts with different costs and eligible targets:

| Context                  | Cost            | Eligible Stacks                                                          |
| ------------------------ | --------------- | ------------------------------------------------------------------------ |
| **Line Processing**      | 1 ring from top | Any controlled stack (including standalone rings)                        |
| **Territory Processing** | Entire cap      | Any controlled stack (including standalone rings per RR-CANON-R022/R145) |
| **Forced Elimination**   | Entire cap      | Any controlled stack (including standalone rings)                        |

- _Line processing_ is the most permissive: any stack you control can lose one ring from the top.
- _Territory processing_ requires an "entire cap" from any controlled stack outside the region (including height-1 standalone rings per RR-CANON-R022/R145).
- _Forced elimination_ also removes entire caps and accepts any controlled stack, including standalone rings.

## 3. Victory conditions copy

This section defines the canonical labels and one‑liners used by:

- [`WaysToWin`](../../src/client/components/game/WaysToWin.tsx)
- Score rows in [`PlayerPanel`](../../src/client/components/game/PlayerPanel.tsx)
- Victory messaging in [`VictoryModal`](../../src/client/components/VictoryModal.tsx) and [`describeGameResult()`](../../src/client/utils/gameResultText.ts)

### 3.1 Points, or Ring Elimination in a classic game

**Standard game**

- Label: `"Points"`
- Text: `"Score 48 points. A turn scores the rings you took out times the stacks you control when it ends."` with the game's own target.

**HUD label (classic)**

- `"Ring Elimination"`

**HUD one‑liner (classic)**

- `"Win by eliminating enough rings to reach the victory threshold."`

**Tooltip (multi‑line)**

- Line 1: `"You win Ring Elimination when your eliminated rings reach or exceed the victory threshold."`
- Line 2: `"The threshold depends on player count: in 2-player games it equals your starting ring supply; in 3–4 player games it is higher (two thirds of your starting rings plus one third of your opponents’ combined starting rings)."`
- Line 3: `"Only *eliminated* rings count – captured rings you carry in stacks still remain in play."`
- Line 4: `"Eliminations can come from movement onto markers, line rewards, territory processing, or forced elimination."`

**TeachingOverlay victory topic – elimination**
Short description (used in [`TeachingOverlay.TEACHING_CONTENT.victory_elimination`](../../src/client/components/TeachingOverlay.tsx)):

- `"Every turn scores the rings you knocked out of the game, whatever their colour, times the stacks you control when the turn ends. Reach the target and you win."`

### 3.2 Territory Control

**HUD label**

- `"Territory Control"`

**HUD one‑liner**

- `"Win by dominating territory – control more than your fair share AND more than all opponents combined."`

**Tooltip (multi‑line)**

- Line 1: `"Territory spaces are collapsed cells you permanently own."`
- Line 2: `"Territory victory requires two conditions: (1) control at least floor(spaces ÷ players) + 1 spaces, AND (2) control more territory than all opponents combined."`
- Line 3: `"Claiming a region requires eliminating the entire cap of a stack you control outside that region (mandatory self‑elimination cost)."`

**TeachingOverlay victory topic – territory**
Description (used in [`TeachingOverlay.TEACHING_CONTENT.victory_territory`](../../src/client/components/TeachingOverlay.tsx)):

- `"Own enough of the board and you win. You need the target number of spaces, and more than all your rivals put together."`

### 3.3 Last Player Standing (LPS)

**HUD label**

- `"Last Player Standing"`

**HUD one‑liner**

- `"Win when, for three consecutive rounds, you are the only player with any real moves (placements, movements, or captures)."`

**Tooltip (multi‑line)**

- Line 1: `"Real moves are placements, movements, and captures – forced elimination and automatic line/territory processing do not count."`
- Line 2: `"Last Player Standing requires three consecutive full rounds in which you can take a real action and no other player can."`
- Line 3: `"If any other player regains a real move before all three rounds complete, the LPS condition resets and victory is not declared."`

**TeachingOverlay victory topic – stalemate / LPS**
Description (used in [`TeachingOverlay.TEACHING_CONTENT.victory_stalemate`](../../src/client/components/TeachingOverlay.tsx)):

- `"If you are the only player who can place, move or jump for three full rounds in a row, you win."`

## 4. Movement semantics

**Canonical rule (R090–R092)**

- A stack with height `H` moves in a straight line.
- It must move **at least** `H` spaces and may move farther if the path stays legal.
- The path cannot pass through other stacks or collapsed territory spaces; markers do not block movement.
- The landing cell must not contain a stack or collapsed territory; it may contain a marker.
- If you land on a marker, the top ring of your moving stack is eliminated and credited to you.
- Passing over an opponent’s marker flips it to your colour. Passing over your own marker collapses that space into your territory.

**TeachingOverlay – Stack Movement description**
Used in [`TeachingOverlay.TEACHING_CONTENT.stack_movement`](../../src/client/components/TeachingOverlay.tsx):

- `"Move any stack with your ring on top in a straight line, at least as many spaces as it has rings. It leaves one of your markers where it started."`

**Sandbox phase copy – Movement**
Used in [`SandboxGameHost.PHASE_COPY.movement.summary`](../../src/client/pages/SandboxGameHost.tsx):

- `"Pick a stack and move it in a straight line at least as far as its height, and farther if the path stays clear (stacks and territory block; markers do not)."`

## 5. Capture and chain capture semantics

**Basic overtaking capture (R101–R102)**

- Capture is always a **jump** over exactly one target stack (any owner, including your own) along a straight line to a landing cell.
- Your stack’s cap height must be ≥ the target stack’s cap height.
- The path from origin to landing may not cross other stacks or collapsed territory spaces (other than the single target stack). The whole distance must be at least your stack’s height.
- The landing cell must be empty or contain markers (no stack, no collapsed territory).
- You remove the **top ring** from the target stack and place it on the **bottom** of your stack: captured rings stay in play.

**Chain capture (R103)**

- Starting a capture is **optional**.
- Once you take a capture segment, chain continuation is **mandatory**: if another capture exists from your new position, you must keep capturing.
- When multiple capture directions are available, you choose which capture to take next.
- The chain ends only when no legal capture segments remain.

**TeachingOverlay – Capturing description**
Used in [`TeachingOverlay.TEACHING_CONTENT.capturing`](../../src/client/components/TeachingOverlay.tsx):

- `"Jump in a straight line over one stack to take its top ring. The ring goes to the bottom of your stack, so it stays in the game."`

**TeachingOverlay – Chain Capture description**
Used in [`TeachingOverlay.TEACHING_CONTENT.chain_capture`](../../src/client/components/TeachingOverlay.tsx):

- `"Starting to jump is your choice. Once you start, you have to keep jumping as long as you can."`

**Sandbox phase copy – Capture / Chain Capture**
Used in [`SandboxGameHost.PHASE_COPY.capture`](../../src/client/pages/SandboxGameHost.tsx) and [`SandboxGameHost.PHASE_COPY.chain_capture`](../../src/client/pages/SandboxGameHost.tsx):

- Capture phase label: `"Capture"`
- Capture summary: `"Start an overtaking capture by jumping in a straight line over a stack whose cap is no taller than yours, landing on an empty or marker space beyond it, at least your stack's height from where you started."`
- Chain Capture label: `"Chain Capture"`
- Chain Capture summary: `"Continue the capture chain: you must keep jumping while any capture exists, but you choose which capture direction to take next."`

## 6. Lines and rewards

**Core semantics (R120–R122)**

- Lines are formed by **markers**, not rings.
- A contiguous run of your markers of length ≥ the board's configured `lineLength` is a completed line.
- **Line elimination cost:** Eliminate **one ring** from the top of any stack you control (including height-1 standalone rings). Any controlled stack is an eligible target for line processing.
- **Exact‑length line:** all markers in the line must collapse into your territory, and you must pay the line elimination cost (one ring).
- **Overlength line:** you choose between:
  - (A) Collapse the whole line into territory **and** pay the line elimination cost (one ring), or
  - (B) Collapse only a contiguous segment of length `lineLength` into territory and **skip elimination**.

**TeachingOverlay – Lines description**
Used in [`TeachingOverlay.TEACHING_CONTENT.line_bonus`](../../src/client/components/TeachingOverlay.tsx):

- `"When enough of your markers stand in an unbroken straight row, those spaces become your territory. It costs you the top ring of any one of your stacks."`

**TeachingOverlay – Lines tips**
The cards say how long a line has to be in the game being played, what a longer line lets you choose, and that the ring you give up counts towards your rings out. See [`describeLineLengthRequirement`](../../src/client/components/TeachingOverlay.tsx). Never say that a ring returns to a player's hand.

**Curated scenarios – line‑focused rulesSnippet template**
For scenarios like `learn.lines.formation.Rules_11_2_Q7_Q20` in [`curated.json`](../../src/client/public/scenarios/curated.json):

- `"When a contiguous line of your markers reaches the minimum scoring length, it becomes a line to resolve after your move. A line of exactly that length collapses into permanent Territory and costs one ring from the top of any stack you control. For a longer line, you may instead collapse just the required length and pay nothing. Rings are never returned to hand as a line reward."`

## 7. Territory and disconnected regions

**Core semantics (R140–R145)**

- Territory processing examines **disconnected regions**: regions walled off by collapsed spaces, board edges and markers of one colour, in which at least one player with rings on the board has no stack.
- On your turn you may process any such region if you control a stack outside it:
  - All spaces in that region become your Territory spaces (collapsed).
  - All rings in the region are eliminated and credited to you.
  - You must pay the **territory elimination cost** from a stack you control **outside** the region.
- **Territory elimination cost:** Eliminate the **entire cap** from any controlled stack outside the region, including height-1 standalone rings. Per RR-CANON-R022/R145, all controlled stacks are eligible.
- Territory victory is checked at the end of the turn: you need the minimum number of spaces and more than all opponents combined.

**TeachingOverlay – Territory description**
Used in [`TeachingOverlay.TEACHING_CONTENT.territory`](../../src/client/components/TeachingOverlay.tsx):

- `"Territory is space you own for good. You get it by making lines, by passing over your own markers and by sealing off an area."`

**Sandbox phase copy – Territory Processing**
Used in [`SandboxGameHost.PHASE_COPY.territory_processing.summary`](../../src/client/pages/SandboxGameHost.tsx):

- `"Resolve disconnected regions into permanent Territory, eliminating rings in that region and paying any required self‑elimination cost from your other stacks."`

## 8. Sandbox phase‑copy summary (movement, capture, chains, lines, territory)

The canonical short summaries used in [`SandboxGameHost.PHASE_COPY`](../../src/client/pages/SandboxGameHost.tsx):

- **Ring Placement – label**: `"Ring Placement"`
  - summary: `"Place new rings or add to existing stacks. The stack you place on must be able to move, and you must move it this turn."`
- **Movement – label**: `"Movement"`
  - summary: `"Pick a stack and move it in a straight line at least as far as its height, and farther if the path stays clear (stacks and territory block; markers do not)."`
- **Capture – label**: `"Capture"`
  - summary: `"Start an overtaking capture by jumping in a straight line over a stack whose cap is no taller than yours, landing on an empty or marker space beyond it, at least your stack's height from where you started."`
- **Chain Capture – label**: `"Chain Capture"`
  - summary: `"Continue the capture chain: you must keep jumping while any capture exists, but you choose which capture direction to take next."`
- **Line Processing – label**: `"Line Completion"`
  - summary: `"Resolve completed marker lines into Territory and pay one ring for each. A longer line may be taken short to avoid the cost."`
- **Territory Processing – label**: `"Territory Claim"`
  - summary: `"Evaluate disconnected regions, collapse them into Territory, and pay any required self‑elimination cost; territory wins are checked here."`

## 9. Surface‑ID to component mapping

This section ties each text block in this spec to its implementation surface.

### 9.1 HUD & victory surfaces

- `hud.victory.ring_elimination.label` and `.tooltip` → [`WaysToWin`](../../src/client/components/game/WaysToWin.tsx), rings row.
- `hud.victory.territory.label` and `.tooltip` → same component, territory row.
- `hud.victory.lps.label` and `.tooltip` → same component, Last Player Standing row.
- `hud.stats.rings_eliminated.label` → [`PlayerPanel`](../../src/client/components/game/PlayerPanel.tsx) "Rings out" label.
- Result title and reason, in the end-of-game dialog and beside the board → [`describeGameResult()`](../../src/client/utils/gameResultText.ts), one branch per ending.
- End-of-game score table (`"Rings out"`, `"Territory"`) → [`FinalScores`](../../src/client/components/VictoryModal.tsx).

### 9.2 Teaching & onboarding surfaces

- `teaching.ring_placement` → [`TEACHING_CONTENT.ring_placement`](../../src/client/components/TeachingOverlay.tsx).
- `teaching.stack_movement` → [`TEACHING_CONTENT.stack_movement`](../../src/client/components/TeachingOverlay.tsx).
- `teaching.capturing` → [`TEACHING_CONTENT.capturing`](../../src/client/components/TeachingOverlay.tsx).
- `teaching.chain_capture` → [`TEACHING_CONTENT.chain_capture`](../../src/client/components/TeachingOverlay.tsx).
- `teaching.lines` → [`TEACHING_CONTENT.line_bonus`](../../src/client/components/TeachingOverlay.tsx).
- `teaching.territory` → [`TEACHING_CONTENT.territory`](../../src/client/components/TeachingOverlay.tsx).
- `teaching.active_no_moves` → [`TEACHING_CONTENT.active_no_moves`](../../src/client/components/TeachingOverlay.tsx).
- `teaching.forced_elimination` → [`TEACHING_CONTENT.forced_elimination`](../../src/client/components/TeachingOverlay.tsx).
- `teaching.victory_elimination` → [`TEACHING_CONTENT.victory_elimination`](../../src/client/components/TeachingOverlay.tsx).
- `teaching.victory_territory` → [`TEACHING_CONTENT.victory_territory`](../../src/client/components/TeachingOverlay.tsx).
- `teaching.victory_stalemate` → [`TEACHING_CONTENT.victory_stalemate`](../../src/client/components/TeachingOverlay.tsx).
- `onboarding.victory.elimination` → Ring Elimination card in [`OnboardingModal.VictoryStep`](../../src/client/components/OnboardingModal.tsx).

### 9.3 Sandbox & curated scenarios

- `sandbox.phase.movement.summary` → [`PHASE_COPY.movement.summary`](../../src/client/pages/SandboxGameHost.tsx).
- `sandbox.phase.capture.summary` → [`PHASE_COPY.capture.summary`](../../src/client/pages/SandboxGameHost.tsx).
- `sandbox.phase.chain_capture.summary` → [`PHASE_COPY.chain_capture.summary`](../../src/client/pages/SandboxGameHost.tsx).
- `sandbox.phase.line_processing.summary` → [`PHASE_COPY.line_processing.summary`](../../src/client/pages/SandboxGameHost.tsx).
- `sandbox.phase.territory_processing.summary` → [`PHASE_COPY.territory_processing.summary`](../../src/client/pages/SandboxGameHost.tsx).
- `scenario.learn.movement.basics.rulesSnippet` → `learn.movement.basics` in [`curated.json`](../../src/client/public/scenarios/curated.json).
- `scenario.learn.capture.chain.rulesSnippet` → `learn.capture.chain` in [`curated.json`](../../src/client/public/scenarios/curated.json).
- `scenario.learn.lines.formation.rulesSnippet` → `learn.lines.formation.Rules_11_2_Q7_Q20` in [`curated.json`](../../src/client/public/scenarios/curated.json).

**Curated sandbox rules‑concept mapping (`src/client/public/scenarios/curated.json`)**

Each curated sandbox scenario loaded by [`loadCuratedScenarios()`](../../src/client/sandbox/scenarioLoader.ts) declares a `rulesConcept` and optional `uxSpecAnchor`:

- `learning.empty.square8` → `rulesConcept: 'board_intro_square8'`
  - Intro to 8×8 board, basic placement and movement.
  - Anchors: §2 Terminology & invariants; §4 Movement semantics.
- `learning.empty.hexagonal` and `learning.fourplayer.start` → `rulesConcept: 'board_intro_hex'`
  - Hex board geometry and 6‑direction adjacency.
  - Anchors: [`RULES_CANONICAL_SPEC.md` board types](../../RULES_CANONICAL_SPEC.md); §4 Movement semantics.
- `learning.capture.setup` → `rulesConcept: 'capture_basic'`, `uxSpecAnchor: "capture.basic"`
  - Single‑segment overtaking capture; captured rings stay in play.
  - Anchors: §5 Capture and chain capture semantics.
- `learning.chain.capture` → `rulesConcept: 'chain_capture_mandatory'`, `uxSpecAnchor: "capture.chain_capture"`
  - Optional start / mandatory continuation chain captures with choice of direction.
  - Anchors: §5 Capture and chain capture semantics.
- `learning.line.almost` → `rulesConcept: 'lines_basic'`, `uxSpecAnchor: "lines.core"`
  - Exact‑length line completion and basic graduated rewards.
  - Anchors: §6 Lines and rewards.
- `learning.territory.disconnect` → `rulesConcept: 'territory_basic'`, `uxSpecAnchor: "territory.core"`
  - Disconnected‑region processing, ring elimination inside the region, and self‑elimination cost.
  - Anchors: §7 Territory and disconnected regions.
- `learning.advanced.multistack` → `rulesConcept: 'stack_height_mobility'`, `uxSpecAnchor: "movement.semantics"`
  - Stack height vs minimum movement distance and marker interaction.
  - Anchors: §4 Movement semantics.
- `learning.midgame.balanced` → `rulesConcept: 'movement_basic'`, `uxSpecAnchor: "movement.semantics"`
  - Standard non‑capture movement and basic tactics in a balanced midgame.
  - Anchors: §4 Movement semantics.
- `learning.endgame.elimination` → `rulesConcept: 'victory_ring_elimination'`, `uxSpecAnchor: "victory.elimination"`
  - Ring Elimination HUD and threshold behaviour.
  - Anchors: §3.1 Ring Elimination.
- `learning.near_victory.territory` → `rulesConcept: 'territory_near_victory'`, `uxSpecAnchor: "victory.territory"`
  - Territory Control victory threshold and immediate win during Territory processing.
  - Anchors: §3.2 Territory Control and §7 Territory and disconnected regions.
- `advanced.multi_phase_turn` → `rulesConcept: 'turn_multi_phase'`, `uxSpecAnchor: "turn.multi_phase.line_then_territory"`
  - Full movement/capture → chain_capture → line_processing → territory_processing turn sequence.
  - Anchors: §4 Turn / Phase / Step Structure and §4.5 Active‑No‑Moves & Forced Elimination Semantics.

All changes to HUD, TeachingOverlay, OnboardingModal, SandboxGameHost, and curated scenarios **must** remain consistent with this document and the canonical rules references in §0.

## 10. Weird States: Active‑No‑Moves, Forced Elimination & Structural Stalemate Banners

This section defines the canonical UX copy for the “weird state” banners and teaching topics that explain:

- Active‑No‑Moves (ANM) in different phases,
- Forced Elimination (FE) sequences,
- Structural stalemate / plateau endings.

These surfaces are **explanatory only** and must not redefine rules semantics; they mirror behaviour specified in:

- [`ACTIVE_NO_MOVES_BEHAVIOUR.md`](../rules/ACTIVE_NO_MOVES_BEHAVIOUR.md)
- [`RULES_DYNAMIC_VERIFICATION.md`](../../archive/RULES_DYNAMIC_VERIFICATION.md)
- [`RULES_CONSISTENCY_EDGE_CASES.md`](../supplementary/RULES_CONSISTENCY_EDGE_CASES.md)
- [`../rules/COMPLETE_RULES.md`](../rules/COMPLETE_RULES.md)

### 10.1 ANM banners (movement / line / territory)

#### Movement‑phase ANM (no real moves, stacks remain)

HUD banner text (used by [`HUDWeirdStateViewModel`](../../src/client/adapters/gameViewModels.ts) in [`TurnGuidePanel`](../../src/client/components/game/TurnGuidePanel.tsx)):

- **Title (local player)**
  `"You have no legal moves this turn"`
- **Title (other player)**
  `"<Name> has no legal moves"`
- **Body (both)**
  `"You have no legal placements, movements, or captures this turn. Choose one of your stacks. Its whole cap is eliminated."`

Semantics reference:

- This is an ANM state from [`isANMState()`](../../src/shared/engine/globalActions.ts) in the **movement family** of phases (including capture/chain, when applicable).
- “Real moves” are placements, movements, and captures; forced elimination and automatic processing are _not_ real moves for LPS (see §2 “Real moves vs forced elimination”).

#### Line‑processing ANM

HUD banner:

- **Title (local player)**
  `"No legal line actions available"`
- **Title (other player)**
  `"<Name> has no line actions"`
- **Body**
  `"No valid line actions are available. The game will auto-resolve this phase according to the rulebook."`

Semantics note:

- This reflects ANM in `line_processing` – engine has no interactive line-processing choices left and will auto‑resolve.

#### Territory‑processing ANM

HUD banner:

- **Title (local player)**
  `"No legal territory actions available"`
- **Title (other player)**
  `"<Name> has no territory actions"`
- **Body**
  `"No valid territory or self-elimination actions are available. The game will auto-resolve this phase according to the rulebook."`

Semantics note:

- This matches ANM in `territory_processing` – no remaining region‑order choices or self‑elimination moves; engine advances via its automatic territory logic.

### 10.2 Forced Elimination (FE) banners

HUD banner (movement‑family phases where FE is available but no real moves exist):

- **Badge label**
  `"Forced Elimination"`
- **Title**
  `"Forced Elimination"`
- **Body (local player)**
  `"You control stacks but have no legal placements, movements, or captures. You must choose one of your stacks and eliminate its whole cap."`
- **Body (other player)**
  `"<Name> controls stacks but has no legal placements, movements, or captures. They must choose one of their stacks and eliminate its whole cap."`

Semantics reference:

- FE availability matches the global summary used by invariants:
  - Player has turn material,
  - No legal placements or movement/capture,
  - At least one legal forced‑elimination action.
- Rings removed by FE are **eliminated rings** and count toward elimination victory (see §3.1).

### 10.3 Structural stalemate / plateau banners

HUD banner (when the game ends by plateau / structural stalemate):

- **Badge label**
  `"Structural stalemate"`
- **Title**
  `"Structural stalemate"`
- **Body**
  `"No legal placements, movements, captures, or forced eliminations remain for any player. The game ends by structural stalemate and the winner is chosen by the tiebreak ladder: 1) Territory spaces, 2) Eliminated rings (including rings in hand), 3) Markers, 4) The tied player who most recently completed a turn action."`

The result dialog and the text beside the board come from [`describeGameResult()`](../../src/client/utils/gameResultText.ts):

- **Title:** `"You won"`, `"You lost"`, or `"<name> won"` for watchers and shared screens.
- **Reason, decided on territory:** `"Nobody could play on, so the most territory wins. <winner> claimed <n> spaces."`
- **Reason, territory level:** `"Nobody could play on and territory was level. Rings out come next, then markers, then whoever moved last."`

A blocked game can carry the engine reason `territory_control`, `ring_elimination` or `last_player_standing`. Say that a target was reached only when the final score reached it. The full tiebreak ladder stays behind `"What happened?"`.

### 10.4 TeachingOverlay topics for weird states

Two dedicated topics explain weird states:

- `teaching.active_no_moves` → [`TEACHING_CONTENT.active_no_moves`](../../src/client/components/TeachingOverlay.tsx)
  - **Title**: `"When you cannot play"`
  - **Description** (canonical): `"Sometimes you cannot place, move or jump. You are still in the game, and a rival’s move can free you again."`
  - **Facts the tips must keep**:
    - Only placing, moving and jumping count for the last one moving. Giving up rings and settling lines or areas do not.
    - A player with stacks who cannot play has to give up the rings on top of one of them.
    - A player without stacks may still be able to slide a marker.

- `teaching.forced_elimination` → [`TEACHING_CONTENT.forced_elimination`](../../src/client/components/TeachingOverlay.tsx)
  - **Title**: `"Giving up rings when stuck"`
  - **Description** (canonical): `"If you have stacks but cannot place, move or jump, you have to give up rings. Pick one of your stacks: all the rings of your colour on top of it leave the game."`
  - **Facts the tips must keep**:
    - The reason is that the player cannot place, move or jump. It is never the number of rings.
    - The player picks the stack.
    - The rings leave the game for good and count towards the player's rings out.
    - Giving up rings does not count as playing for the last one moving.

HUD surfaces route weird-state banner help buttons to these topics:

- Every screen size: the help button in [`TurnGuidePanel`](../../src/client/components/game/TurnGuidePanel.tsx).

These mappings must remain stable when copy is updated so that context‑sensitive “?” help consistently opens the correct explanation for ANM, FE, or structural stalemate.
