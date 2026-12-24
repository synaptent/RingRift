> **Doc Status (2025-11-28): Active (supplementary, derived)**

> **Role:** Deep-dive analysis of rules interactions and edge cases across hosts (backend, sandbox, Python), sitting on top of the canonical rules semantics and implementation mapping.
>
> **SSoT alignment:** This report is a derived analytical view over the **Rules/invariants semantics SSoT**:
>
> - Canonical rules docs: `RULES_CANONICAL_SPEC.md`, `../rules/COMPLETE_RULES.md`, `../rules/COMPACT_RULES.md`.
> - Shared TypeScript rules engine helpers, aggregates, and orchestrator under `src/shared/engine/**` plus v2 contract vectors under `tests/fixtures/contract-vectors/v2/**` and their TS/Python runners.
> - Derived implementation and architecture docs: `RULES_ENGINE_ARCHITECTURE.md`, `RULES_IMPLEMENTATION_MAPPING.md`, `docs/rules/RULES_ENGINE_SURFACE_AUDIT.md`, `docs/MODULE_RESPONSIBILITIES.md`, and `docs/SHARED_ENGINE_CONSOLIDATION_PLAN.md`.
> - Historical parity/trace harnesses: selected superseded suites are archived under `archive/tests/**` (TS) and `ai-service/tests/archive/**` (Python) for diagnostic reference only; semantics are always taken from the shared engine, contracts, and the active `*.shared.test.ts` + RulesMatrix/FAQ suites.
>
> **Precedence:** This document is **not** a semantics SSoT. `RULES_CANONICAL_SPEC.md` alone decides the rules. If the engines, `COMPACT_RULES.md`, `COMPLETE_RULES.md` or this document disagree with it, they are what must change.
>
> **Update (2026-12-23):** This is a 2025 review. Its "observed behaviour" notes describe the code of that time. Findings that have since been settled (placement cap, last-player-standing, choice of forced-elimination stack, recovery) are marked **Resolved** below.

# RingRift Rules Consistency & Edge-Case Report

## 1. Overview & Methodology

This report analyses how the implemented rules behave when **different rule clusters interact**, when the game reaches **boundary / rare states**, and when hosts (backend, sandbox, Python) see **strange or invalid inputs**.

The focus is **not** to redo full static or dynamic verification, but to sit on top of:

- Canonical rules `RR‑CANON‑R001–R191` in [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md).
- Implementation mapping in [`RULES_IMPLEMENTATION_MAPPING.md`](../rules/RULES_IMPLEMENTATION_MAPPING.md).
- Static analysis in [`archive/RULES_STATIC_VERIFICATION.md`](../../archive/RULES_STATIC_VERIFICATION.md).
- Scenario and soak analysis in [`archive/RULES_DYNAMIC_VERIFICATION.md`](../../archive/RULES_DYNAMIC_VERIFICATION.md).

Code behaviour is inferred primarily from the shared engine and orchestration:

- Turn / phase / forced elimination via [`TypeScript.turnLogic.advanceTurnAndPhase()`](../../src/shared/engine/turnLogic.ts) and backend / sandbox delegates.
- Movement / capture / markers via [`TypeScript.core`](../../src/shared/engine/core.ts), [`TypeScript.movementLogic`](../../src/shared/engine/movementLogic.ts), and [`TypeScript.captureLogic`](../../src/shared/engine/captureLogic.ts).
- Lines via [`TypeScript.lineDecisionHelpers`](../../src/shared/engine/lineDecisionHelpers.ts).
- Territory via [`TypeScript.territoryDetection`](../../src/shared/engine/territoryDetection.ts), [`TypeScript.territoryProcessing`](../../src/shared/engine/territoryProcessing.ts), and [`TypeScript.territoryDecisionHelpers`](../../src/shared/engine/territoryDecisionHelpers.ts).
- Victory / stalemate via [`TypeScript.victoryLogic.evaluateVictory()`](../../src/shared/engine/aggregates/VictoryAggregate.ts).
- Board invariants and repairs via [`TypeScript.BoardManager`](../../src/server/game/BoardManager.ts).
- Sandbox turn orchestration via [`TypeScript.ClientSandboxEngine` turn helpers](../../src/client/sandbox/ClientSandboxEngine.ts) composed with [`TypeScript.turnLogic.advanceTurnAndPhase`](../../src/shared/engine/turnLogic.ts).

> **Note on legacy module references:** Throughout this report, some references point to historical modules such as `src/client/sandbox/ClientSandboxEngine.ts`, `sandboxMovementEngine.ts`, `sandboxLinesEngine.ts`, `sandboxTerritoryEngine.ts`, or backend helpers under `src/server/game/rules/*.ts` (e.g. `captureChainEngine.ts`). These files have been removed as part of the shared-engine consolidation and now exist only as historical anchors; their responsibilities live in the shared TS engine/orchestrator plus `ClientSandboxEngine.ts`, `SandboxOrchestratorAdapter.ts`, `GameEngine.ts`, `TurnEngineAdapter.ts`, and the Python rules/AI adapters described in the current architecture docs.

The main interaction domains covered are:

- Turn / phase structure and forced elimination.
- Movement / capture with markers, lines, and territory in sequence.
- Multi‑region territory and self‑elimination budget.
- Victory, last‑player‑standing, and stalemates.
- Board invariants, repair logic, and long‑running / soak behaviour.

Each finding below is classified twice:

- **Interaction fidelity** (per‑theme): `Faithful`, `Benign deviation`, `Design choice`, `Probable defect`.
- **Issue status** (per‑CCE entry, §4): `Design‑intent match`, `Intentional but under‑documented`, `Implementation compromise`, `Probable defect`.

## 2. Cross‑Rule Interaction Findings by Theme

Each subsection lists:

- Involved RR‑CANON rules.
- Primary implementation entry points.
- Intended interaction per RR‑CANON.
- Observed behaviour from code + tests.
- Interaction‑level classification and gameplay impact.

### 2.1 Turn / Phase / Forced Elimination Interactions

**RR‑CANON rules:** `R070–R072`, `R080–R082`, `R100`, `R170–R173` ([`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md)).  
**Key implementations:** [`TypeScript.turnLogic.advanceTurnAndPhase()`](../../src/shared/engine/turnLogic.ts), [`TypeScript.advanceGameForCurrentPlayer`](../../src/server/game/turn/TurnEngine.ts), [`TypeScript.RuleEngine`](../../src/server/game/RuleEngine.ts), [`TypeScript.ClientSandboxEngine.startTurnForCurrentPlayer`](../../src/client/sandbox/ClientSandboxEngine.ts), [`TypeScript.ClientSandboxEngine.maybeProcessForcedEliminationForCurrentPlayer`](../../src/client/sandbox/ClientSandboxEngine.ts), Python strict invariants (`ai-service/tests/invariants/**`).

#### 2.1.1 Intended interaction

- Phases execute in the strict order placement → movement / capture (including chains) → line processing → territory processing → forced elimination (only when required) → victory ([`RR‑CANON‑R070–R071`](../../RULES_CANONICAL_SPEC.md)).
- If a player controls a stack but has **no legal placement, movement, or capture** on their turn and changes nothing on the board, the turn ends with a forced elimination, in its own phase ([`RR‑CANON‑R072`](../../RULES_CANONICAL_SPEC.md), [`RR‑CANON‑R100`](../../RULES_CANONICAL_SPEC.md)).
- Placement is:
  - Mandatory when no controlled stack has a legal move/capture.
  - Optional (skippable) when some controlled stack can move/capture.
  - Forbidden when `ringsInHand == 0` ([`RR‑CANON‑R080`](../../RULES_CANONICAL_SPEC.md)).
- Pending line / territory decisions must **not** block entry into forced elimination or victory checks at the end of a full turn.

#### 2.1.2 Observed behaviour

- **Backend / shared engine**
  - [`TypeScript.turnLogic.advanceTurnAndPhase()`](../../src/shared/engine/turnLogic.ts) exactly enforces the phase ladder: `ring_placement → movement/capture/chain_capture → line_processing → territory_processing`, then rotates `currentPlayer` and (in this legacy helper) considers forced elimination for the next player. The current orchestrator applies it as the last phase of the blocked player’s own turn.
  - Forced elimination eligibility uses delegates `hasAnyPlacement`, `hasAnyMovement`, `hasAnyCapture`. Backend implementations in [`TypeScript.TurnEngine.hasValidPlacements`](../../src/server/game/turn/TurnEngine.ts) and siblings query [`TypeScript.RuleEngine.getValidMoves`](../../src/server/game/RuleEngine.ts), so “no actions” is defined in terms of actual move enumeration, including `skip_placement`.
  - If a player has stacks but `hasAnyPlacement == hasAnyMovement == hasAnyCapture == false`, `advanceTurnAndPhase` calls `applyForcedElimination`, which in backend is [`TypeScript.turn.processForcedElimination()`](../../src/server/game/turn/TurnEngine.ts) eliminating an entire cap from a chosen stack and then re‑running victory checks. This is consistent with [`RR‑CANON‑R100`](../../RULES_CANONICAL_SPEC.md).
  - Line and territory processing are always entered **after** movement / capture (including chains) and always completed **before** turn rotation. Forced elimination is only considered after `territory_processing`, so pending lines/regions never block it.
- **Sandbox (historical path; legacy `sandboxTurnEngine`, now removed)**
  - In pre‑consolidation builds, sandbox phase advancement used the shared sequencer via [`TypeScript.sandboxTurnEngine.advanceTurnAndPhaseForCurrentPlayerSandbox`](../../src/client/sandbox/ClientSandboxEngine.ts) but wrapped it with start‑of‑turn helpers.
  - At the beginning of a turn, [`TypeScript.sandboxTurnEngine.startTurnForCurrentPlayerSandbox`](../../src/client/sandbox/ClientSandboxEngine.ts) called [`TypeScript.sandboxTurnEngine.maybeProcessForcedEliminationForCurrentPlayerSandbox`](../../src/client/sandbox/ClientSandboxEngine.ts), which:
  - In the current architecture, the same semantics are implemented by [`TypeScript.ClientSandboxEngine` turn helpers](../../src/client/sandbox/ClientSandboxEngine.ts) composed with the shared [`TypeScript.turnLogic.advanceTurnAndPhase`](../../src/shared/engine/turnLogic.ts); sandbox no longer uses a separate consolidated `sandboxTurnEngine.ts` module.
    - Computes controlled stacks and approximated ring cap usage.
    - Uses `hooks.hasAnyLegalMoveOrCaptureFrom` and `hooks.enumerateLegalRingPlacements` (both wired back to shared helpers) to decide whether any move/capture/placement exists.
    - If no placements/movements/captures exist but stacks do, calls `forceEliminateCap` and immediately advances to the next player.
  - After forced‑elimination pre‑pass, sandbox chooses starting phase by `ringsInHand > 0 ? 'ring_placement' : 'movement'`, **without** re‑checking whether any legal placements actually exist. This can produce states where `currentPhase === 'ring_placement'` but the only legal action is effectively to skip and move.
- **Python**
  - Python’s `GameEngine` mirrors backend enumeration for placements/movements/captures, and exposes a FORCED_ELIMINATION move whenever stacks exist but no actions are legal.
  - A strict “no active player without a legal move or forced elimination” invariant (see [`archive/RULES_STATIC_VERIFICATION.md`](../../archive/RULES_STATIC_VERIFICATION.md)) ensures dynamically that every ACTIVE state offers at least one action to the `current_player`, including forced elimination.

#### 2.1.3 Classification & impact

- **Interaction classification:** `Faithful` for the backend and shared engine; `Benign deviation` for sandbox phase labelling / `skip_placement` representation.
- **Gameplay impact:**
  - Legal action sets (including forced elimination) are consistent across backend, sandbox, and Python for all known scenarios. No evidence of a player being denied a legal forced elimination when required.
  - Sandbox differences are **representation‑level** (no explicit `skip_placement` move, `currentPhase` sometimes remains `'ring_placement'` when only movement is possible). These primarily affect UX and trace/parity tooling rather than legality.
- **Linked CCE issues:** `CCE‑003`, `CCE‑007`.

### 2.2 Movement, Capture, Lines, and Territory in Sequence

**RR‑CANON rules:** `R090–R092`, `R100–R103`, `R120–R122`, `R140–R145` ([`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md)).  
**Key implementations:** [`TypeScript.core`](../../src/shared/engine/core.ts), [`TypeScript.movementLogic.enumerateSimpleMoveTargetsFromStack()`](../../src/shared/engine/movementLogic.ts), [`TypeScript.captureLogic.enumerateCaptureMoves()`](../../src/shared/engine/captureLogic.ts), backend and sandbox movement / capture application, [`TypeScript.lineDecisionHelpers`](../../src/shared/engine/lineDecisionHelpers.ts), [`TypeScript.territoryProcessing.applyTerritoryRegion()`](../../src/shared/engine/territoryProcessing.ts), [`TypeScript.territoryDecisionHelpers`](../../src/shared/engine/territoryDecisionHelpers.ts), [`TypeScript.turnLogic.advanceTurnAndPhase()`](../../src/shared/engine/turnLogic.ts).

#### 2.2.1 Intended interaction

- Movement and capture segments:
  - Apply marker path effects immediately (departure marker, intermediate flips/collapses, landing‑cell marker removal, whoever owns the marker, and top‑ring elimination) ([`RR‑CANON‑R092`](../../RULES_CANONICAL_SPEC.md), [`RR‑CANON‑R102`](../../RULES_CANONICAL_SPEC.md)).
  - Update stack geometry (captures moving rings to bottom) but **do not** yet process lines or territory.
- After **all** movement and any full capture chain:
  - Detect and process lines sequentially ([`RR‑CANON‑R120–R122`](../../RULES_CANONICAL_SPEC.md)).
  - Then detect and process disconnected regions ([`RR‑CANON‑R140–R145`](../../RULES_CANONICAL_SPEC.md)).
  - Then evaluate victory ([`RR‑CANON‑R170–R173`](../../RULES_CANONICAL_SPEC.md)).
- Line and territory processing can change both elimination totals and territory counts within the **same turn**, and those updated values must be seen by victory checks.

#### 2.2.2 Observed behaviour

- Movement and capture reachability and paths are centralised in [`TypeScript.core.hasAnyLegalMoveOrCaptureFromOnBoard()`](../../src/shared/engine/core.ts) and [`TypeScript.movementLogic.enumerateSimpleMoveTargetsFromStack()`](../../src/shared/engine/movementLogic.ts), which:
  - Use [`TypeScript.getMovementDirectionsForBoardType()`](../../src/shared/engine/core.ts) and [`TypeScript.getPathPositions()`](../../src/shared/engine/core.ts) to ensure straight‑line rays and distance ≥ stackHeight.
  - Treat stacks and collapsed spaces as blocking, with markers allowed along the path.
- Marker path effects for both movement and captures are applied via [`TypeScript.applyMarkerEffectsAlongPathOnBoard()`](../../src/shared/engine/core.ts) using host‑provided marker mutators (`setMarker`, `flipMarker`, `collapseMarker`).
- Landing on any marker and immediate top‑ring elimination are implemented in movement/capture mutators (backend GameEngine and sandbox movement engine) and are **completed before** any line detection.
- Phase transitions in [`TypeScript.turnLogic.advanceTurnAndPhase()`](../../src/shared/engine/turnLogic.ts) always move from `movement` / `capture` / `chain_capture` to `line_processing`, and from `line_processing` to `territory_processing`, before any turn rotation.
- Line decisions:
  - Detection via [`TypeScript.lineDetection.findAllLines`](../../src/shared/engine/lineDetection.ts).
  - Decision surfaces and state updates via [`TypeScript.lineDecisionHelpers.enumerateProcessLineMoves()`](../../src/shared/engine/lineDecisionHelpers.ts), [`TypeScript.lineDecisionHelpers.applyProcessLineDecision()`](../../src/shared/engine/lineDecisionHelpers.ts), and [`TypeScript.lineDecisionHelpers.applyChooseLineRewardDecision()`](../../src/shared/engine/lineDecisionHelpers.ts).
  - Exact‑length lines always set `pendingLineRewardElimination = true`; overlength lines set it only for “collapse all” choices, matching [`RR‑CANON‑R122`](../../RULES_CANONICAL_SPEC.md).
- Territory decisions:
  - Region detection via [`TypeScript.territoryDetection.findDisconnectedRegions`](../../src/shared/engine/territoryDetection.ts).
  - Self‑elimination gating plus per‑region processing via [`TypeScript.territoryProcessing`](../../src/shared/engine/territoryProcessing.ts) and [`TypeScript.territoryDecisionHelpers.applyProcessTerritoryRegionDecision()`](../../src/shared/engine/territoryDecisionHelpers.ts).
  - `applyProcessTerritoryRegionDecision` updates `players[*].territorySpaces`, `players[*].eliminatedRings`, and `totalRingsEliminated`, and sets `pendingSelfElimination = true`.
- Both backend and sandbox attach victory checks **after** line and territory decisions in their move / decision pipelines, ultimately funnelling into [`TypeScript.victoryLogic.evaluateVictory()`](../../src/shared/engine/aggregates/VictoryAggregate.ts).

#### 2.2.3 Classification & impact

- **Interaction classification:** `Faithful`.
- **Gameplay impact:** The intended ordering “movement / capture (with markers) → lines → territory → victory” is preserved exactly. All automatic consequences of a move are visible to victory evaluation before the next player’s turn, and dynamic scenarios (FAQ Q7, Q15, Q23, combined line+region examples) confirm that elimination and territory changes within a single turn are applied in the intended sequence.
- **Linked CCE issues:** `CCE‑008` (documenting this as a design‑intent match).

### 2.3 Multi‑Region Territory & Self‑Elimination Budget

**RR‑CANON rules:** `R140–R145` ([`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md)).  
**Key implementations:** [`TypeScript.territoryDetection.findDisconnectedRegions`](../../src/shared/engine/territoryDetection.ts), [`TypeScript.territoryProcessing.canProcessTerritoryRegion()`](../../src/shared/engine/territoryProcessing.ts), [`TypeScript.territoryProcessing.applyTerritoryRegion()`](../../src/shared/engine/territoryProcessing.ts), [`TypeScript.territoryDecisionHelpers.enumerateProcessTerritoryRegionMoves()`](../../src/shared/engine/territoryDecisionHelpers.ts), [`TypeScript.territoryDecisionHelpers.applyProcessTerritoryRegionDecision()`](../../src/shared/engine/territoryDecisionHelpers.ts), [`TypeScript.territoryDecisionHelpers.enumerateTerritoryEliminationMoves()`](../../src/shared/engine/territoryDecisionHelpers.ts).

#### 2.3.1 Intended interaction

- Regions are maximal sets of non‑collapsed cells connected by `territoryAdjacency` ([`RR‑CANON‑R040`](../../RULES_CANONICAL_SPEC.md), [`RR‑CANON‑R140`](../../RULES_CANONICAL_SPEC.md)).
- A region is “disconnected” only if it is both:
  - Physically isolated by collapsed spaces and/or markers of a **single** border colour ([`RR‑CANON‑R141`](../../RULES_CANONICAL_SPEC.md)).
  - Colour‑disconnected: its RegionColors are a strict subset of ActiveColors ([`RR‑CANON‑R142`](../../RULES_CANONICAL_SPEC.md)).
- For each region and moving player `P`:
  - `P` may process the region only if, in the hypothetical state where the region’s rings are removed, `P` still controls at least one stack **outside** the region ([`RR‑CANON‑R143`](../../RULES_CANONICAL_SPEC.md)).
  - Processing a region always requires **exactly one** self‑elimination: the entire cap of one controlled stack outside that region (one buried ring after a recovery slide) ([`RR‑CANON‑R145`](../../RULES_CANONICAL_SPEC.md)).
  - After processing a region and paying self‑elimination, subsequent regions must re‑check the prerequisite using the updated outside material; each outside cap can pay for at most one region.
- Region processing order is per‑region optional; players may process any subset of eligible regions in any order ([`RR‑CANON‑R144`](../../RULES_CANONICAL_SPEC.md)).

#### 2.3.2 Observed behaviour

- Disconnected regions are computed centrally by [`TypeScript.territoryDetection.findDisconnectedRegions`](../../src/shared/engine/territoryDetection.ts) and re‑used by backend and sandbox via [`TypeScript.BoardManager.findDisconnectedRegions`](../../src/server/game/BoardManager.ts) and sandbox adapters.
- Processability is determined by [`TypeScript.territoryProcessing.canProcessTerritoryRegion`](../../src/shared/engine/territoryProcessing.ts), which checks for at least one controlled stack **outside** the region.
- [`TypeScript.territoryDecisionHelpers.enumerateProcessTerritoryRegionMoves`](../../src/shared/engine/territoryDecisionHelpers.ts) filters disconnected regions through `canProcessTerritoryRegion` at enumeration time, and hosts re‑call it after each region/self‑elimination pair, naturally implementing the “one outside cap per region” budget.
- [`TypeScript.territoryDecisionHelpers.applyProcessTerritoryRegionDecision`](../../src/shared/engine/territoryDecisionHelpers.ts) calls [`TypeScript.territoryProcessing.applyTerritoryRegion`](../../src/shared/engine/territoryProcessing.ts) to:
  - Eliminate all stacks inside the region, crediting all eliminations to the moving player.
  - Collapse interior and border marker cells to territory for the moving player.
  - Update `players[*].territorySpaces`, `players[*].eliminatedRings`, and `totalRingsEliminated`.
  - Set `pendingSelfElimination: true` for the processed region.
- Self‑elimination is then expressed as an `eliminate_rings_from_stack` decision; [`TypeScript.territoryDecisionHelpers.enumerateTerritoryEliminationMoves`](../../src/shared/engine/territoryDecisionHelpers.ts):
  - Must be paid straight after each region, before another region may be processed (R143–R145). The contract vectors run region B, elimination, region A, elimination.
  - Enumerates candidate stacks purely by `controllingPlayer == player`, without tracking inside/outside relative to the processed region; however, interior stacks have already been removed by `applyTerritoryRegion`, so in practice only outside stacks remain.
- Multi‑region chains:
  - After each region + self‑elimination, engines re‑detect or re‑filter regions using current board state, so chain‑reaction regions (newly disconnected due to the collapse) are discovered and processed deterministically in whatever order the player chooses, matching [`RR‑CANON‑R144`](../../RULES_CANONICAL_SPEC.md).

#### 2.3.3 Classification & impact

- **Interaction classification:** `Faithful`, with a **minor design gap** around explicit “outside‑only” enforcement for self‑elimination.
- **Gameplay impact:**
  - Existing backend and sandbox flows only ever self‑eliminate from stacks that are outside already‑processed regions (interior stacks are removed first), so current behaviour is aligned with RR‑CANON for all known scenarios.
  - The separation between region processing and self‑elimination in shared helpers means that **future variants** could accidentally allow eliminations from inside a region if host code changes order; this should be guarded by tests and (ideally) by using `processedRegionId` in elimination enumeration.
- **Linked CCE issues:** `CCE‑005`.

### 2.4 Victory, Last‑Player‑Standing, and Stalemates

**RR‑CANON rules:** `R170–R173`, `R190–R191` ([`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md)).  
**Key implementations:** [`TypeScript.victoryLogic.evaluateVictory()`](../../src/shared/engine/aggregates/VictoryAggregate.ts), [`TypeScript.turnLogic`](../../src/shared/engine/turnLogic.ts), backend `RuleEngine.checkGameEnd`, sandbox victory wrappers, Python `GameEngine` and strict no‑move invariants (`ai-service/tests/invariants/**`).

#### 2.4.1 Intended interaction

- Elimination victory when a player’s credited eliminations reach `victoryThreshold` ([`RR‑CANON‑R170`](../../RULES_CANONICAL_SPEC.md)).
- Territory victory when a player holds at least `floor(totalSpaces / numPlayers) + 1` spaces **and** more than all opponents combined ([`RR‑CANON‑R062`, `RR‑CANON‑R171`](../../RULES_CANONICAL_SPEC.md)).
- Last‑player‑standing when, after **three consecutive full rounds** of turns:
  - One player (P) has at least one legal real action available on each of its turns, whether or not it takes it, and
  - All others have no legal placements, movements, or captures during those rounds (even if they own buried rings) ([`RR‑CANON‑R172`](../../RULES_CANONICAL_SPEC.md)).
- Global stalemate only when **no player** has any legal placement, movement, capture, or forced elimination, which can occur only after all stacks are gone; tie‑breaking ladder territory → eliminated rings (including converted rings in hand) → markers → last actor ([`RR‑CANON‑R173`](../../RULES_CANONICAL_SPEC.md)).
- S‑invariant `S = M + C + E` must be monotone and bounded under all **legal** moves; illegal states are outside the rules model ([`RR‑CANON‑R191`](../../RULES_CANONICAL_SPEC.md)).

#### 2.4.2 Observed behaviour

- [`TypeScript.victoryLogic.evaluateVictory()`](../../src/shared/engine/aggregates/VictoryAggregate.ts):
  - Implements ring‑elimination and territory victories exactly as specified, using pre‑computed thresholds.
  - Only considers stalemate and tie‑breaking on a **bare board** (`board.stacks.size === 0`):
    - If any player with rings in hand has a legal placement satisfying no‑dead‑placement, the game is **not** over.
    - Otherwise, treats all rings in hand as eliminated for tie‑breaking (`handCountsAsEliminated`), and walks the ladder territory → eliminated rings (including hand) → markers → last actor → `game_completed`.
  - The three‑round last‑player‑standing condition ([`RR‑CANON‑R172`](../../RULES_CANONICAL_SPEC.md)) is implemented separately, in [`TypeScript.lpsTracking`](../../src/shared/engine/lpsTracking.ts) and its Python mirror.
- Turn rotation in [`TypeScript.turnLogic`](../../src/shared/engine/turnLogic.ts) and Python strict invariants ensure that:
  - Only permanently eliminated players (no rings anywhere, buried rings included) are skipped when choosing the next active player (R201).
  - Any ACTIVE state must offer at least one move or forced elimination to the current player (Python enforces this; TS assumes it via sequencing).
- When one player controls every stack and no other player has a ring anywhere, both engines end the game at once in that player’s favour. The rules give no such win: that player still needs three full rounds, and the engines are to be changed; see `RULES_CANONICAL_SPEC.md` §12.6.
- Multi‑player stalemates (3–4 players) rely purely on the stalemate ladder; dynamic tests currently emphasise 2‑player cases, though the ladder is symmetric in player count.
- S‑invariant accounting is centralised in [`TypeScript.computeProgressSnapshot()`](../../src/shared/engine/core.ts) and is used extensively in backend / sandbox history and TS↔Python parity, as well as in Python self‑play soaks.

#### 2.4.3 Classification & impact

- **Interaction classification:**
  - `Faithful` for ring‑elimination, territory victories, last‑player‑standing, bare‑board stalemate, and S‑invariant progress.
- **Remaining differences:** the seat from which last‑player‑standing rounds are counted, and the immediate win described above (`RULES_CANONICAL_SPEC.md` §12.6–12.7).
- **Linked CCE issues:** `CCE‑006` (resolved).

### 2.5 Board Invariants, Repairs, and Long‑Running States

**RR‑CANON rules:** `R021–R023`, `R030–R031`, `R050–R052`, `R190–R191` ([`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md)).  
**Key implementations:** [`TypeScript.BoardManager.assertBoardInvariants()`](../../src/server/game/BoardManager.ts), marker / collapsed helpers in [`TypeScript.BoardManager`](../../src/server/game/BoardManager.ts), shared `BoardState` invariants in [`src/shared/types/game.ts`](../../src/shared/types/game.ts), S‑invariant helpers in [`TypeScript.core.computeProgressSnapshot()`](../../src/shared/engine/core.ts), sandbox `ClientSandboxEngine.assertBoardInvariants`.

#### 2.5.1 Intended interaction

- Each cell is in exactly one of: empty, stack, marker, collapsed territory ([`RR‑CANON‑R021`](../../RULES_CANONICAL_SPEC.md), [`RR‑CANON‑R030–R031`](../../RULES_CANONICAL_SPEC.md), [`RR‑CANON‑R052`](../../RULES_CANONICAL_SPEC.md)).
- Legal rules **never** create overlapping occupancy (stack+marker, marker+collapsed, stack+collapsed); such states are considered unreachable.
- S‑invariant `S = M + C + E` must be monotone and bounded under all **legal** moves; illegal states are outside the rules model.

#### 2.5.2 Observed behaviour

- [`TypeScript.BoardManager.assertBoardInvariants()`](../../src/server/game/BoardManager.ts) first performs a **repair pass**:
  - Deletes markers that share a key with a stack.
  - Deletes markers on collapsed spaces.
  - Logs diagnostics for both cases.
  - Only then checks invariants and throws in strict/test modes.
- Marker and collapsed helpers (`setMarker`, `collapseMarker`, `setCollapsedSpace`, `setStack`) all call `assertBoardInvariants` after updates, so any overlapping writes are immediately “fixed” by deleting markers and preserving stacks / collapsed spaces.
- Sandbox mirrors exclusivity semantics in [`TypeScript.ClientSandboxEngine`](../../src/client/sandbox/ClientSandboxEngine.ts), but its `assertBoardInvariants` helper in tests chooses to **throw** rather than repair; there is no marker‑deletion repair step there.
- Because repairs are only triggered by **already invalid** states, legal move sequences are not intended to invoke this behaviour; however, nothing in the production backend prevents such repairs from happening silently if a bug or external state mutation occurs.
- When a repair deletes a marker without an accompanying collapse or elimination, the S‑invariant `S = M + C + E` can **decrease**: `M` drops while `C` and `E` stay constant. This is acceptable for illegal states, but violates the monotonicity argument if such a state ever arose from a sequence of ostensibly legal moves.
- Python self‑play soaks and invariant tests have not reported any repairs being necessary; instead, they treat active‑no‑moves and similar anomalies as hard errors.

#### 2.5.3 Classification & impact

- **Interaction classification:** `Benign deviation` (defensive repair) under the assumption that repaired states are unreachable from legal play.
- **Gameplay impact:**
  - From a rules perspective, repairs are **not part of play** and should never be visible to players. If they trigger, they represent engine bugs or corrupted external inputs, not alternative legal states.
  - Silent repairs risk hiding the root cause of such bugs and could, in principle, cause S‑invariant decreases and loss of markers that would otherwise contribute to lines or borders.
  - Static and dynamic verification currently treat this as an **implementation safeguard**, but both recommend adding counters / metrics so any repair on a legal trajectory is a hard failure in CI.
- **Linked CCE issues:** `CCE‑001`.

## 3. Specific High‑Focus Issues

This section answers the five explicitly requested questions, with cross‑references to concrete `CCE‑00X` entries in §4.

### 3.1 Board repair behaviour (`CCE‑001`)

- **RR‑CANON:** Exclusivity of stack / marker / collapsed (`R021`, `R030–R031`, `R052`, `R191`) in [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md).
- **Code:** [`TypeScript.BoardManager.assertBoardInvariants()`](../../src/server/game/BoardManager.ts) and stack / marker / collapsed setters.
- **Assessment:**
  - Repairs (deleting overlapping markers) are a **purely defensive mechanism**, not part of RR‑CANON semantics.
  - Under legal rules, such overlaps should be unreachable; any repair indicates a bug or externally constructed malformed state.
  - In production, repairs can fire if:
    - A move application path mis‑orders stack / marker writes, or
    - External tools (tests, admin scripts, parity harnesses) write inconsistent board states.
  - When they do fire, they deterministically favour stacks / collapsed spaces over markers and can locally decrease the S‑invariant.
- **Classification:** `Implementation compromise` (coded behaviour deviates from the “no illegal states” ideal but is intentionally defensive).
- **Recommendation:** keep repairs as an emergency defence but:
  - Instrument them with counters / metrics so any repair on a trajectory starting from a legal initial state is a **hard CI failure**.
  - In long‑running production games, treat repeated repairs as a P0 incident and prefer failing fast over auto‑healing silently.

### 3.2 Placement cap approximation with mixed‑colour stacks (`CCE‑002`)

- **Status:** Resolved. The rule is that only rings of the player’s own colour count towards `ringsPerPlayer`; captured rings of other colours do not ([`R020`, `R081`](../../RULES_CANONICAL_SPEC.md)). The engines implement this. See `CCE‑002` in §4.

### 3.3 Sandbox phase / skip semantics vs backend (`CCE‑003`)

- **RR‑CANON:** Placement optionality and turn phases (`R070–R072`, `R080–R082`) in [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md).
- **Code:** Backend `skip_placement` moves in [`TypeScript.RuleEngine`](../../src/server/game/RuleEngine.ts) and backend turn logic, vs sandbox heuristics in [`TypeScript.ClientSandboxEngine.startTurnForCurrentPlayer`](../../src/client/sandbox/ClientSandboxEngine.ts) and [`TypeScript.ClientSandboxEngine.maybeProcessForcedEliminationForCurrentPlayer`](../../src/client/sandbox/ClientSandboxEngine.ts).
- **Assessment:**
  - Backend expresses optional placement explicitly via `skip_placement` moves; move logs and AI policies see a clear distinction between “chose not to place” and “could not place”.
  - Sandbox never surfaces `skip_placement` as a Move; it:
    - Uses shared placement validators for legality and no‑dead‑placement.
    - Starts turns in `ring_placement` whenever `ringsInHand > 0`, even if no legal placements exist, and then relies on movement / capture interaction paths to proceed.
  - For all known scenarios:
    - The **set of reachable board states per turn** is the same in sandbox and backend.
    - Forced elimination is triggered under the same preconditions.
  - The divergence is therefore in **phase labels and trace shape**, not in underlying legality.
- **Classification:** `Intentional but under‑documented`.
- **Recommendation:**
  - Document this asymmetry explicitly and add sandbox parity tests that assert backend and sandbox reach the same successor states even when sandbox does not emit a `skip_placement` move.
  - Longer term, consider introducing an internal sandbox `skip_placement` move type (even if not exposed in the UI) to simplify parity tooling.

### 3.4 Capture‑chain helpers vs active implementations (`CCE‑004`)

- **RR‑CANON:** Chain capture semantics (`R101–R103`) in [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md).
- **Code:** Shared stub [`TypeScript.captureChainHelpers.enumerateChainCaptureSegments()`](../../src/shared/engine/chainCaptureTracking.ts) and [`TypeScript.captureChainHelpers.getChainCaptureContinuationInfo()`](../../src/shared/engine/chainCaptureTracking.ts) vs live logic in:
  - Backend [`TypeScript.CaptureAggregate`](../../src/shared/engine/aggregates/CaptureAggregate.ts) and [`TypeScript.GameEngine`](../../src/server/game/GameEngine.ts).
  - Sandbox [`TypeScript.sandboxMovementEngine.performCaptureChainSandbox`](../../src/client/sandbox/sandboxMovement.ts).
- **Assessment:**
  - All **live** capture‑chain behaviour (mandatory continuation, 180° reversals, revisiting stacks under cap‑height constraints, elimination on landing on a marker) is implemented and tested at the backend / sandbox level (FAQ Q15 scenarios, cyclic captures, etc.).
  - The shared helper is an explicit **design‑time stub** which currently throws if called; no production path depends on it.
  - Future refactors that centralise chain logic into the shared helper must preserve:
    - Enumeration equivalence with [`TypeScript.captureLogic.enumerateCaptureMoves()`](../../src/shared/engine/captureLogic.ts).
    - Mandatory continuation while any capture exists.
    - Freedom of direction change and revisiting targets where cap legality allows.
    - Deferral of line / territory processing until after the entire chain completes.
- **Classification:** `Intentional but under‑documented` (the stub is clearly labelled, but there is no regression suite yet tying its future implementation to current host behaviour).
- **Recommendation:** before wiring hosts to the shared helper, add a dedicated `captureChainHelpers.shared` test suite that replays the FAQ Q15 patterns and asserts equality between helper‑produced segments and current backend / sandbox options.

### 3.5 Victory edge cases (`CCE‑006`)

- **Status:** Resolved. The three‑round last‑player‑standing rule ([`R172`](../../RULES_CANONICAL_SPEC.md)) is implemented in [`lpsTracking.ts`](../../src/shared/engine/lpsTracking.ts) and in Python. See `CCE‑006` in §4.

### 3.6 Territory self‑elimination outside vs inside processed region (`CCE‑005`)

- **RR‑CANON:** Self‑elimination prerequisite and processing order (`R143–R145`) in [`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md).
- **Code:** [`TypeScript.territoryProcessing.canProcessTerritoryRegion()`](../../src/shared/engine/territoryProcessing.ts), [`TypeScript.territoryProcessing.applyTerritoryRegion()`](../../src/shared/engine/territoryProcessing.ts), [`TypeScript.territoryDecisionHelpers`](../../src/shared/engine/territoryDecisionHelpers.ts).
- **Assessment:**
  - Enumeration and application correctly enforce “must have an outside stack before processing a region” and “one outside cap per region”.
  - Shared elimination helper [`TypeScript.territoryDecisionHelpers.enumerateTerritoryEliminationMoves`](../../src/shared/engine/territoryDecisionHelpers.ts) currently **ignores** `processedRegionId` and simply offers eliminations from any controlled stack.
  - In current flows this is safe because all interior stacks have already been removed by `applyTerritoryRegion`, so only outside stacks remain.
  - The rules, however, conceptually distinguish between “outside” and “inside” when paying the self‑elimination cost.
- **Classification:** `Design‑intent match` for current flows, with an **under‑specified hook** for future variants.
- **Recommendation:**
  - Clarify in documentation that, given current sequencing, all candidate stacks for self‑elimination are necessarily outside the processed region.
  - If future variants want to allow deferred or batched self‑elimination, extend the helper to enforce an explicit “outside only” constraint using `processedRegionId`.

## 4. Issue Catalogue (CCE‑00X)

Each entry below lists RR‑CANON references, code touchpoints, observed vs intended behaviour, classification, severity, scope, and recommended follow‑up.

### CCE‑001 – Backend board “repair” deletes overlapping markers

- **RR‑CANON rules:** `R021`, `R030–R031`, `R050–R052`, `R191` ([`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md)).
- **Code / tests:** [`TypeScript.BoardManager.assertBoardInvariants()`](../../src/server/game/BoardManager.ts), [`TypeScript.BoardManager.setMarker`](../../src/server/game/BoardManager.ts), [`TypeScript.BoardManager.setStack`](../../src/server/game/BoardManager.ts), sandbox invariant checks in `ClientSandboxEngine.assertBoardInvariants` and invariant soaks documented in [`docs/testing/STRICT_INVARIANT_SOAKS.md`](../testing/STRICT_INVARIANT_SOAKS.md).
- **Interaction / edge case:** Buggy or external writes create cells that simultaneously contain a stack plus marker or marker plus collapsed space.
- **Intended behaviour (RR‑CANON):** Such states are unreachable; if they occur, semantics are undefined and should be treated as hard errors, not silently corrected.
- **Observed behaviour:** Backend logs a diagnostic and **repairs** the state by deleting markers while keeping stacks / collapsed spaces, even in non‑test environments, then enforces invariants on the repaired board.
- **Classification:** `Implementation compromise`.
- **Severity:** `Medium` – does not affect legal trajectories under correct engines, but can hide real defects and violate S‑invariant monotonicity for repaired states.
- **Scope:** Backend only; sandbox treats overlaps as assertion failures in tests.
- **Recommendation:**
  - Add a repair counter (or metric) and assert in CI that it is zero on long seeded traces and parity runs.
  - Consider gating repair behaviour behind an explicit debug flag even in production, so that catastrophic corruption surfaces promptly rather than being silently patched.

### CCE‑002 – Placement cap approximation counts all rings in controlled stacks

- **RR‑CANON rules:** `R020–R023`, `R060–R062`, `R080–R082` ([`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md)).
- **Code / tests:** Shared placement validator and RuleEngine enumeration described in [`archive/RULES_STATIC_VERIFICATION.md`](../../archive/RULES_STATIC_VERIFICATION.md); sandbox `hasAnyPlacement` and forced‑elimination gating in [`TypeScript.sandboxTurnEngine`](../../src/client/sandbox/ClientSandboxEngine.ts); AI / Python parity tests around placement capacity in `ai-service/tests/**`.
- **Interaction / edge case:** Near‑cap states with tall mixed‑colour stacks, where total stack heights exceed `ringsPerPlayer` even though few own‑colour rings are on the board.
- **Status:** Resolved. Only own‑colour rings count towards the cap (R020, R081), and the engines count them that way. The 2025 engines counted the full height of controlled stacks, which could wrongly forbid a placement.

### CCE‑003 – Sandbox phase / skip semantics differ from backend

- **RR‑CANON rules:** `R070–R072`, `R080–R082` ([`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md)).
- **Code / tests:** Backend `skip_placement` handling in [`TypeScript.RuleEngine`](../../src/server/game/RuleEngine.ts), shared turn logic in [`TypeScript.turnLogic`](../../src/shared/engine/turnLogic.ts), sandbox start‑of‑turn helpers in [`TypeScript.sandboxTurnEngine.startTurnForCurrentPlayerSandbox`](../../src/client/sandbox/ClientSandboxEngine.ts) and [`TypeScript.sandboxTurnEngine.maybeProcessForcedEliminationForCurrentPlayerSandbox`](../../src/client/sandbox/ClientSandboxEngine.ts), parity tests in `tests/unit/ClientSandboxEngine.*.test.ts`.
- **Interaction / edge case:** Turns where placement is optional (legal placements **and** legal moves exist) or effectively impossible (rings in hand but no legal placements; only movement is available).
- **Intended behaviour (RR‑CANON):**
  - Optional placement should be representable as either “place N rings” or “skip placement, then move”.
  - When no legal placement exists, the player records `no_placement_action` and goes on to movement. `skip_placement` is only for declining a legal placement (R075).
- **Observed behaviour:**
  - Backend surfaces explicit `skip_placement` moves when a legal placement is declined, and `no_placement_action` when none exists.
  - Sandbox:
    - Never emits a `skip_placement` move.
    - Starts in `ring_placement` whenever `ringsInHand > 0`, even if no placements exist, and expects UI / AI to proceed directly to movement.
  - Despite this, all known scenarios reach the **same successor board states** in sandbox and backend; the divergence is in logs and in the value of `currentPhase`.
- **Classification:** `Intentional but under‑documented`.
- **Severity:** `Low–Medium` – safe for rules, but can confuse trace analysis and sandbox UX in rare “only skip is legal” positions.
- **Scope:** Sandbox only.
- **Recommendation:**
  - Add a dedicated parity test that asserts equality of reachable states between backend (with `skip_placement`) and sandbox (without) for edge scenarios.
  - Optionally add an internal sandbox `skip_placement` representation to reduce divergence for tooling.

### CCE‑004 – Shared `captureChainHelpers` unimplemented while hosts are live

- **RR‑CANON rules:** `R101–R103` ([`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md)).
- **Code / tests:** [`TypeScript.captureChainHelpers`](../../src/shared/engine/chainCaptureTracking.ts), backend [`TypeScript.CaptureAggregate`](../../src/shared/engine/aggregates/CaptureAggregate.ts), sandbox [`TypeScript.ClientSandboxEngine.performCaptureChainInternal`](../../src/client/sandbox/ClientSandboxEngine.ts), FAQ Q15 and cyclic capture tests in [`tests/scenarios/FAQ_Q15.test.ts`](../../tests/scenarios/FAQ_Q15.test.ts) and `tests/unit/GameEngine.cyclicCapture.*.test.ts`.
- **Interaction / edge case:** Complex capture chains (180° reversal, revisiting stacks, long cycles) where refactoring to shared helpers could subtly change continuation sets or mandatory‑continuation semantics.
- **Intended behaviour (RR‑CANON):** Chains must continue while any legal capture exists; direction changes and revisiting stacks are allowed as long as each segment is legal; lines and territory are deferred until the chain ends.
- **Observed behaviour:** Current engines obey these rules at the GameEngine / sandbox level. The shared `enumerateChainCaptureSegments` helper is a stub that throws, and is **not** used in production flows yet.
- **Classification:** `Intentional but under‑documented`.
- **Severity:** `Low` today (no runtime impact), `Medium` risk during future refactors if the helper is wired in without a strong regression suite.
- **Scope:** Future shared‑engine refactors; no effect on current gameplay.
- **Recommendation:** Before adopting the shared helper:
  - Write tests that compare its output against existing backend / sandbox chains on all FAQ Q15 and cyclic scenarios.
  - Only then switch hosts to call the helper, preserving behaviour.

### CCE‑005 – Territory self‑elimination locality is implicit, not enforced

- **RR‑CANON rules:** `R143–R145` ([`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md)).
- **Code / tests:** [`TypeScript.territoryProcessing`](../../src/shared/engine/territoryProcessing.ts), [`TypeScript.territoryDecisionHelpers`](../../src/shared/engine/territoryDecisionHelpers.ts), territory tests in [`tests/unit/territoryDecisionHelpers.shared.test.ts`](../../tests/unit/territoryDecisionHelpers.shared.test.ts) and [`tests/unit/BoardManager.territoryDisconnection.test.ts`](../../tests/unit/BoardManager.territoryDisconnection.test.ts).
- **Interaction / edge case:** Multi‑region turns where multiple disconnected regions exist and self‑elimination budget is tight; requirement that self‑elimination come from **outside** the processed region.
- **Intended behaviour (RR‑CANON):** Each processed region must be paid for by eliminating the entire cap of a stack **outside** that region; processing R1 may remove the only such cap, preventing immediate processing of R2.
- **Observed behaviour:**
  - Enumeration and `canProcessTerritoryRegion` enforce the outside‑stack prerequisite on the **pre‑region** board.
  - `applyTerritoryRegion` eliminates all interior stacks, so subsequent self‑elimination decisions by hosts necessarily come from outside.
  - Shared enumeration of self‑elimination moves (`enumerateTerritoryEliminationMoves`) currently does not encode inside/outside explicitly but is safe given current sequencing.
- **Classification:** `Design‑intent match` for current flows; potential **under‑specification** if future variants change the timing of self‑elimination.
- **Severity:** `Low`.
- **Scope:** All hosts, but only in the presence of complex multi‑region turns.
- **Recommendation:**
  - Keep current sequencing, and document clearly that all candidate self‑elimination stacks are outside processed regions by construction.
  - If a future rule variant allows deferred or batched self‑elimination, extend helpers to enforce explicit outside‑only constraints using `processedRegionId`.

### CCE‑006 – Non‑bare‑board last‑player‑standing (R172)

- **RR‑CANON rules:** `R170–R173` ([`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md)).
- **Interaction / edge case:** Games where exactly one player has any real action available while others are inactive but stacks remain on the board.
- **Intended behaviour (RR‑CANON):** The player wins once this has held for three consecutive full rounds, declared at the start of that player’s next turn. A real action only has to be available, not taken.
- **Status:** Resolved. Implemented in [`TypeScript.lpsTracking`](../../src/shared/engine/lpsTracking.ts) and in Python. The 2025 engines did not implement it.
- **Engines still to be changed:** they count rounds from a fixed seat, and they end the game at once when no other player has any ring left (`RULES_CANONICAL_SPEC.md` §12.6–12.7).

### CCE‑007 – Forced‑elimination stack‑selection heuristic

- **RR‑CANON rules:** `R072`, `R100` ([`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md)).
- **Code / tests:** [`TypeScript.turn.processForcedElimination`](../../src/server/game/turn/TurnEngine.ts), [`TypeScript.ClientSandboxEngine.forceEliminateCap`](../../src/client/sandbox/ClientSandboxEngine.ts), invariant tests in `ai-service/tests/invariants/test_active_no_moves_movement_forced_elimination_regression.py`.
- **Interaction / edge case:** Several stacks are eligible for forced elimination.
- **Intended behaviour (RR‑CANON):** The player chooses which controlled stack loses its entire cap (R206).
- **Status:** Resolved. Both engines offer every eligible stack as a separate choice. The smallest‑cap order remains only as an automatic default in fallback code.

### CCE‑008 – Movement / capture / lines / territory / victory ordering

- **RR‑CANON rules:** `R090–R092`, `R100–R103`, `R120–R122`, `R140–R145`, `R170–R173` ([`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md)).
- **Code / tests:** Movement / capture helpers in [`TypeScript.core`](../../src/shared/engine/core.ts), [`TypeScript.movementLogic`](../../src/shared/engine/movementLogic.ts), [`TypeScript.captureLogic`](../../src/shared/engine/captureLogic.ts); line and territory helpers in [`TypeScript.lineDecisionHelpers`](../../src/shared/engine/lineDecisionHelpers.ts) and [`TypeScript.territoryDecisionHelpers`](../../src/shared/engine/territoryDecisionHelpers.ts); turn sequencing in [`TypeScript.turnLogic`](../../src/shared/engine/turnLogic.ts); dynamic scenarios in [`tests/unit/GameEngine.lines.scenarios.test.ts`](../../tests/unit/GameEngine.lines.scenarios.test.ts), [`tests/unit/BoardManager.territoryDisconnection.test.ts`](../../tests/unit/BoardManager.territoryDisconnection.test.ts), and [`tests/scenarios/RulesMatrix.Territory.MiniRegion.test.ts`](../../tests/scenarios/RulesMatrix.Territory.MiniRegion.test.ts).
- **Interaction / edge case:** Combined turns where a movement or capture chain:
  - Produces markers and collapsed spaces,
  - Forms one or more lines,
  - Creates one or more disconnected regions,
  - And potentially crosses victory thresholds within a single turn.
- **Intended behaviour (RR‑CANON):** All marker and stack effects from movement / capture (including elimination on landing on a marker) complete before any line detection; all line processing completes before any territory processing; all such consequences are visible before victory evaluation.
- **Observed behaviour:** Shared helpers and turn logic enforce exactly this ordering; scenario tests (FAQ Q7, Q15, Q23, combined line+region cases) confirm that elimination and territory changes occur in the correct phase order and that victory evaluation sees the fully updated state.
- **Classification:** `Design‑intent match`.
- **Severity:** `Low`.
- **Scope:** All hosts and board types.
- **Recommendation:** Treat current behaviour as the reference ordering and keep future refactors pinned to the shared helpers, avoiding host‑specific shortcuts that bypass them.

### CCE‑009 – Recovery Action interactions with LPS, ANM, FE, and weird states

- **RR‑CANON rules:** `R110–R115` (Recovery Action), `R172` (Last Player Standing), `R200–R207` (Active No Moves), `R100` (Forced Elimination) ([`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md)).
- **Code / tests:** Recovery action detection in [`TypeScript.globalActions.canPerformRecoveryAction()`](../../src/shared/engine/globalActions.ts), [`TypeScript.globalActions.enumerateRecoverySlides()`](../../src/shared/engine/globalActions.ts); line processing via [`TypeScript.lineDecisionHelpers`](../../src/shared/engine/lineDecisionHelpers.ts); victory logic in [`TypeScript.victoryLogic.evaluateVictory()`](../../src/shared/engine/aggregates/VictoryAggregate.ts); ANM detection in shared engine helpers; weird state detection in [`TypeScript.gameStateWeirdness`](../../src/client/utils/gameStateWeirdness.ts).
- **Interaction / edge case:** A player controls no stacks, but has:
  - At least one marker, AND
  - At least one buried ring (one of their rings below the top of any stack).

  Rings in hand do not affect eligibility (R110). Such a player may perform a **recovery slide**. If any slide can complete a line, only line‑completing slides are allowed. Otherwise the marker may slide to an empty space, or into a neighbouring stack (stack‑strike), which removes the marker and that stack's top ring (R112). The cost is one buried ring, the bottommost of the player's colour in a stack they choose; it is free when only the required length of a longer line is collapsed (Option 2, R113).

- **Intended behaviour (RR‑CANON):**
  - **LPS (R172, R207):** Recovery is **not** a real action. Like forced elimination, it neither resets nor blocks the three‑round count.
  - **ANM (R200–R203):** Recovery **does** count as an available action, so a player with a legal slide is not in an active‑no‑moves state.
  - **Forced elimination (R100):** It needs a controlled stack and recovery needs none, so the two never apply to the same player at the same time.
  - UX should present a "recovery only" turn as a normal but rare state, with a short explanation of the limited choices.

- **Classification:** `Design‑intent match` for core mechanics; `Intentional but under‑documented` for UX/teaching coverage of recovery-only states.
- **Severity:** `Low` for rules correctness; `Medium` for UX completeness.
- **Scope:** All hosts (backend, sandbox, Python) where recovery action is implemented.
- **Recommendation:**
  - Document the interaction matrix (Recovery × LPS × ANM × FE) explicitly in `RULES_CANONICAL_SPEC.md` for clarity.
  - Add or extend teaching scenarios and weird-state banners for "recovery only" turns (player has no stacks/rings but can still act via marker slides).
  - Ensure Python AI service correctly enumerates and evaluates recovery moves in position evaluation.
  - Add targeted regression tests that confirm: (a) recovery and forced elimination never apply together, (b) recovery does not reset the LPS counter, (c) recovery prevents ANM classification.

### CCE‑010 – Capture and chain capture landing on markers

- **RR‑CANON rules:** `R091–R092` (movement landing), `R101–R102` (capture landing) ([`RULES_CANONICAL_SPEC.md`](../../RULES_CANONICAL_SPEC.md)).
- **Code / tests:** [`TypeScript.CaptureAggregate.mutateCapture()`](../../src/shared/engine/aggregates/CaptureAggregate.ts) section 5 (landing marker handling), [`Python.game_engine/__init__.py`](../../ai-service/app/game_engine/__init__.py) (parallel implementation), [`tests/unit/captureLogic.shared.test.ts`](../../tests/unit/captureLogic.shared.test.ts), [`tests/unit/CaptureAggregate.chainCapture.shared.test.ts`](../../tests/unit/CaptureAggregate.chainCapture.shared.test.ts).
- **Interaction / edge case:** During captures and chain captures, the attacker may land on any marker (own or opponent) as a valid landing position. This interaction triggers a 1-ring elimination cost.
- **Intended behaviour (RR‑CANON):**
  - Per [`RR‑CANON‑R091`](../../RULES_CANONICAL_SPEC.md): "Landing cell may contain any marker (own or opponent); landing on markers is always legal but incurs a cap‑elimination cost."
  - Per [`RR‑CANON‑R092`](../../RULES_CANONICAL_SPEC.md): "At landing cell: If there is any marker (own or opponent), remove that marker (do NOT collapse it), then place the moving stack. If a marker was present (regardless of owner), immediately eliminate the top ring of the moving stack's cap and credit it to P."
  - Per [`RR‑CANON‑R101`](../../RULES_CANONICAL_SPEC.md): "Landing is an empty cell or a cell with any marker (own or opponent)."
  - Per [`RR‑CANON‑R102`](../../RULES_CANONICAL_SPEC.md): "If landing on any marker (own or opponent), remove the marker (do NOT collapse it), then land and immediately eliminate the top ring of the attacking stack's cap, crediting it to P (before line/territory processing)."
- **Observed behaviour:**
  - **TypeScript:** `CaptureAggregate.mutateCapture()` checks for `landingMarker` after capture application. If present: removes marker from board (does NOT collapse), eliminates top ring of attacker's cap, updates `totalRingsEliminated` and per-player `eliminatedRings` counts.
  - **Python:** `GameEngine.apply_move()` contains parallel logic with `_eliminate_top_ring_at()` helper, removing marker and eliminating top ring with identical semantics.
  - Both implementations correctly handle this for:
    - Single capture segments landing on markers.
    - Chain capture intermediate landings on markers (each segment that lands on a marker incurs the 1-ring cost).
    - Chain capture final landings on markers.
- **S‑invariant impact:** Each capture landing on a marker causes:
  - ΔM = 0 (departure marker +1, landing marker removed -1)
  - ΔC = 0
  - ΔE = +1 (top ring of attacker eliminated)
  - **Net ΔS = +1** (progress preserved; documented in [`RULES_TERMINATION_ANALYSIS.md`](RULES_TERMINATION_ANALYSIS.md) Section 2.2).
- **Cyclic capture and 180° reversal termination:** Even when marker landings offset height gains (net ΔH = 0 per capture segment), infinite cyclic captures and 180° reversals are **impossible**. Both patterns are bounded by the **same three termination mechanisms**. See [`RULES_TERMINATION_ANALYSIS.md`](RULES_TERMINATION_ANALYSIS.md) Section 4.1 for deep analysis showing termination is guaranteed by:
  1. **Finite capturable targets** – each segment moves one ring from another stack into the attacker, so a chain has at most as many segments as there were rings in the other stacks when it started.
  2. **Control change via cap depletion** – marker landings eliminate top rings; eventually attacker loses control.
  3. **Board geometry** – path constraints and marker accumulation bound traversable paths.

  **180° reversals** (back-and-forth captures along a line) deposit markers at each endpoint. These markers cause cap eliminations on subsequent landings, accelerating control change. The same three bounds apply: captures use up the rings of other stacks, marker landings deplete cap rings, and board geometry limits traversable paths.

- **Classification:** `Design‑intent match`.
- **Severity:** `Low` – semantics are correctly implemented and preserve termination guarantees.
- **Scope:** All hosts (backend, sandbox, Python) for captures/chain captures landing on any marker.
- **Recommendation:**
  - Ensure test coverage for multi-segment chain captures where multiple intermediate landings occur on markers (cumulative elimination cost).
  - Document in teaching materials that landing on markers during captures is a strategic trade-off (valid positioning vs ring loss).

## 5. Coverage of High‑Risk Areas from Prior Reports

High‑risk themes identified in [`archive/RULES_STATIC_VERIFICATION.md`](../../archive/RULES_STATIC_VERIFICATION.md) and [`archive/RULES_DYNAMIC_VERIFICATION.md`](../../archive/RULES_DYNAMIC_VERIFICATION.md) are addressed as follows:

- **Board invariant repair (SCEN‑BOARD‑001):** Covered by `CCE‑001`. Classified as an `Implementation compromise` with Medium severity; recommendation is to instrument and treat repairs as test failures on legal traces.
- **Sandbox turn / placement semantics (SCEN‑TURN‑001/SCEN‑PLACEMENT‑002):** Covered by `CCE‑003`. Classified as `Intentional but under‑documented`, sandbox‑only, with recommendations for explicit parity tests and optional internal `skip_placement`.
- **Per‑player placement cap with many captured rings (SCEN‑PLACEMENT‑004):** Covered by `CCE‑002`. Resolved: only own‑colour rings count.
- **Shared capture‑chain helpers vs live engines (SCEN‑CAPTURE‑002/003/004):** Covered by `CCE‑004`. Current behaviour is correct at host level; risk is future refactor without regression tests.
- **Multi‑region territory with limited self‑elimination budget (SCEN‑TERRITORY‑002):** Covered by `CCE‑005`. Current sequencing enforces the budget correctly; recommendation is to add explicit tests and, if needed, strengthen helper‑level inside/outside constraints.
- **Victory edge cases (SCEN‑VICTORY‑001/002):** Covered by `CCE‑006`. Ring‑elimination / territory / stalemate ladders are correct; explicit last‑player‑standing is now implemented (resolved).
- **Forced‑elimination entry and stack‑selection heuristics:** Covered by `CCE‑007`. Resolved: the player chooses the stack.
- **Cross‑cluster sequencing (movement → lines → territory → victory):** Covered by `CCE‑008`. Current engines match RR‑CANON semantics; this should be preserved as the reference ordering.

Overall, the implementation handles **most cross‑rule interactions and edge cases faithfully**, with the remaining differences falling into three categories:

1. **Defensive measures** (board repair) that should be instrumented rather than relied on.
2. **Settled approximations** (placement cap) that have since been replaced by the exact rule.
3. **Representation / documentation gaps** (sandbox skip semantics, unimplemented shared helpers) that require either explicit design decisions or better tests and docs.

These CCE entries can now be used by:

- Documentation / UX agents to update public rules and UI explanations.
- Lead Integrator to decide where TS vs Python vs sandbox parity must be tightened.
- Code‑mode implementors to add tests, instrumentation, or refactors with a clear understanding of which behaviours are intentional and which are compromises.
