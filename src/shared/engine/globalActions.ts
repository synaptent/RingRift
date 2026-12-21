import type { GameState, GamePhase, BoardType, Position, Move } from '../types/game';
import { positionToString } from '../types/game';
import {
  MovementBoardView,
  hasAnyLegalMoveOrCaptureFromOnBoard,
  computeProgressSnapshot,
} from './core';
import { enumeratePlacementPositions } from './aggregates/PlacementAggregate';
import { isEligibleForRecovery } from './playerStateHelpers';
import { hasAnyRecoveryMove } from './aggregates/RecoveryAggregate';
import {
  enumerateAllCaptureMoves,
  getChainCaptureContinuationInfo,
} from './aggregates/CaptureAggregate';
import { enumerateProcessLineMoves } from './aggregates/LineAggregate';
import {
  enumerateProcessTerritoryRegionMoves,
  enumerateTerritoryEliminationMoves,
} from './aggregates/TerritoryAggregate';
import { applyEliminateRingsFromStackDecision } from './territoryDecisionHelpers';
import { isValidPosition } from './validators/utils';

/**
 * Summary of the global legal action surface G(state, P) for a player.
 *
 * This is a thin TS mirror of the RR-CANON R200–R203 definitions used by the
 * invariants framework:
 *
 * - hasTurnMaterial          – player is not fully eliminated (R201).
 * - hasGlobalPlacementAction – at least one legal ring placement exists,
 *                              ignoring currentPhase (R200).
 * - hasPhaseLocalInteractiveMove – at least one interactive move is legal in
 *                                  the current phase (placement/skip, movement/
 *                                  capture, line or territory decisions) (R200).
 * - hasForcedEliminationAction – R205/R072/R100 preconditions hold: player is
 *                                blocked with stacks, no placements or
 *                                movement/capture exist, and host-level forced
 *                                elimination is available.
 */
export interface GlobalLegalActionsSummary {
  hasTurnMaterial: boolean;
  hasGlobalPlacementAction: boolean;
  hasPhaseLocalInteractiveMove: boolean;
  hasForcedEliminationAction: boolean;
}

/**
 * True when the specified player still has turn-material in the sense of
 * RR-CANON-R201: at least one controlled stack or at least one ring in hand.
 */
export function hasTurnMaterial(state: GameState, player: number): boolean {
  const playerState = state.players.find((p) => p.playerNumber === player);
  if (!playerState) {
    return false;
  }

  if (playerState.ringsInHand > 0) {
    return true;
  }

  for (const stack of state.board.stacks.values()) {
    if (stack.controllingPlayer === player && stack.stackHeight > 0) {
      return true;
    }
  }

  return false;
}

/**
 * True when the specified player has at least one ring anywhere:
 * - Rings in controlled stacks (top ring is player's colour)
 * - Rings buried inside stacks controlled by other players
 * - Rings in hand (not yet placed)
 *
 * A player with no rings anywhere is permanently eliminated and should
 * be skipped in turn rotation (RR-CANON-R201). A player who has rings
 * (even if only buried) is NOT permanently eliminated - they may be
 * "recovery-eligible" and should receive turns.
 *
 * This is different from hasTurnMaterial():
 * - hasTurnMaterial: controlled stacks OR rings in hand
 * - playerHasAnyRings: any rings anywhere (including buried)
 */
export function playerHasAnyRings(state: GameState, player: number): boolean {
  const playerState = state.players.find((p) => p.playerNumber === player);
  if (!playerState) {
    return false;
  }

  // Check rings in hand
  if (playerState.ringsInHand > 0) {
    return true;
  }

  // Check all stacks for any ring belonging to this player
  // This includes both controlled stacks (player is on top) AND
  // buried rings (player's rings inside stacks controlled by others)
  for (const stack of state.board.stacks.values()) {
    if (stack.stackHeight <= 0) {
      continue;
    }
    // Check the rings array for any ring owned by this player
    // The rings array contains player numbers from top to bottom (rings[0] is top)
    if (stack.rings && stack.rings.includes(player)) {
      return true;
    }
  }

  return false;
}

/**
 * True when at least one legal ring placement exists for `player` in `state`,
 * respecting:
 *
 * - own-colour supply caps (ringsPerPlayer),
 * - ringsInHand,
 * - board geometry and collapsed spaces, and
 * - the no-dead-placement rule via validatePlacementOnBoard.
 *
 * This helper is **phase-agnostic**: it ignores state.currentPhase and can be
 * used from movement/territory/victory code as required by R200.
 */
export function hasGlobalPlacementAction(state: GameState, player: number): boolean {
  const playerState = state.players.find((p) => p.playerNumber === player);
  if (!playerState || playerState.ringsInHand <= 0) {
    return false;
  }
  const positions = enumeratePlacementPositions(state, player);
  return positions.length > 0;
}

/**
 * Internal helper: build a MovementBoardView over the current GameState so we
 * can reuse hasAnyLegalMoveOrCaptureFromOnBoard without duplicating geometry.
 */
function createMovementBoardView(state: GameState): MovementBoardView {
  const board = state.board;
  const boardType = board.type as BoardType;
  const size = board.size;

  return {
    isValidPosition: (pos: Position) => isValidPosition(pos, boardType, size),
    isCollapsedSpace: (pos: Position) => board.collapsedSpaces.has(positionToString(pos)),
    getStackAt: (pos: Position) => {
      const key = positionToString(pos);
      const stack = board.stacks.get(key);
      if (!stack) {
        return undefined;
      }
      return {
        controllingPlayer: stack.controllingPlayer,
        capHeight: stack.capHeight,
        stackHeight: stack.stackHeight,
      };
    },
    getMarkerOwner: (pos: Position) => {
      const key = positionToString(pos);
      const marker = board.markers.get(key);
      return marker?.player;
    },
  };
}

/**
 * Internal helper: true when **any** non-capture movement or overtaking
 * capture exists for `player` somewhere on the board, irrespective of
 * state.currentPhase. This is used when evaluating forced-elimination
 * preconditions (R072/R100/R205).
 *
 * When `state.mustMoveFromStackKey` is set (after a place_ring), only the
 * specified stack can move/capture this turn. This matches Python's
 * must_move_from_stack_key semantics for TS/Python parity.
 */
export function hasAnyGlobalMovementOrCapture(state: GameState, player: number): boolean {
  const playerState = state.players.find((p) => p.playerNumber === player);
  if (!playerState) {
    return false;
  }

  const boardType = state.board.type as BoardType;
  const view = createMovementBoardView(state);

  for (const stack of state.board.stacks.values()) {
    if (stack.controllingPlayer !== player || stack.stackHeight <= 0) {
      continue;
    }

    // When mustMoveFromStackKey is set, only that stack can move/capture.
    // This constraint is active after a place_ring until the turn ends.
    const stackKey = positionToString(stack.position);
    if (state.mustMoveFromStackKey && stackKey !== state.mustMoveFromStackKey) {
      continue;
    }

    if (hasAnyLegalMoveOrCaptureFromOnBoard(boardType, stack.position, player, view)) {
      return true;
    }
  }

  return false;
}

/**
 * The overtaking captures offered in the capture phase (R070 section 4.3,
 * R200): only captures from the last move's landing, never from other
 * stacks. Shared by getValidMoves and the ANM check so they cannot drift.
 */
export function enumerateCapturePhaseCaptures(state: GameState, player: number): Move[] {
  const lastMove =
    state.moveHistory.length > 0 ? state.moveHistory[state.moveHistory.length - 1] : null;
  const attackerPos = lastMove?.to;
  if (!attackerPos) {
    return [];
  }
  const attackerKey = positionToString(attackerPos);
  return enumerateAllCaptureMoves(state, player).filter(
    (m) => m.from && positionToString(m.from) === attackerKey
  );
}

/**
 * True when the **active** player has at least one phase-local interactive
 * move in the current phase (R200, R204):
 *
 * - ring_placement:
 *   - place_ring anywhere that validatePlacementOnBoard accepts, or
 *   - when no placement is legal (or no rings in hand), a movement/capture
 *     reachable after no_placement_action (or recovery when eligible).
 * - movement:
 *   - at least one legal non-capturing move or overtaking capture from any
 *     controlled stack, or (when recovery-eligible) a legal recovery_slide.
 * - capture:
 *   - at least one legal overtaking capture from the last move's landing
 *     (R200). skip_capture alone does not count.
 * - chain_capture:
 *   - at least one legal continuation from the chain position.
 * - line_processing:
 *   - at least one process_line or choose_line_option decision.
 * - territory_processing:
 *   - at least one choose_territory_option or eliminate_rings_from_stack
 *     decision.
 *
 * For non-active players this helper always returns false.
 */
export function hasPhaseLocalInteractiveMove(state: GameState, player: number): boolean {
  if (state.gameStatus !== 'active') {
    return false;
  }
  if (player !== state.currentPlayer) {
    return false;
  }

  const phase: GamePhase = state.currentPhase;

  switch (phase) {
    case 'ring_placement': {
      const playerState = state.players.find((p) => p.playerNumber === player);

      // RR-FIX-2026-01-10: When ringsInHand === 0, the player must execute
      // no_placement_action and then move. If they have movement/capture options,
      // they have a valid action sequence, so this is NOT an ANM state.
      if (!playerState || playerState.ringsInHand <= 0) {
        // Check if player has any movement or capture options
        return hasAnyGlobalMovementOrCapture(state, player);
      }

      if (hasGlobalPlacementAction(state, player)) {
        return true;
      }

      // Rings in hand but no legal placement: the player records
      // no_placement_action (R075) and then moves, so judge the position like
      // ringsInHand === 0. A recovery-eligible player (no stacks) still reaches
      // recovery in movement, so that also counts as an action.
      return hasAnyGlobalMovementOrCapture(state, player) || isEligibleForRecovery(state, player);
    }

    case 'movement': {
      // RR-CANON-R200: in movement a recovery-eligible player's legal
      // recovery_slide counts, matching Python's global_actions.py.
      return hasAnyGlobalMovementOrCapture(state, player) || hasAnyRecoveryMove(state, player);
    }

    case 'capture': {
      // R200: only a legal overtaking capture from the landing counts, the same
      // set getValidMoves offers. skip_capture alone is not an action.
      return enumerateCapturePhaseCaptures(state, player).length > 0;
    }

    case 'chain_capture': {
      // R200: only a legal continuation from the chain position counts, the same
      // set getValidMoves offers (chainCapturePosition, else the last move's landing).
      const chainPos =
        state.chainCapturePosition ?? state.moveHistory[state.moveHistory.length - 1]?.to;
      if (!chainPos) {
        return false;
      }
      return getChainCaptureContinuationInfo(state, player, chainPos).mustContinue;
    }

    case 'line_processing': {
      // RR-CANON-R123: When pendingLineRewardElimination is true, the player
      // must execute an eliminate_rings_from_stack move. This counts as an
      // interactive move for ANM calculation, matching Python's behavior.
      if (state.pendingLineRewardElimination) {
        // Player has controlled stacks -> elimination moves exist
        for (const stack of state.board.stacks.values()) {
          if (stack.controllingPlayer === player && stack.stackHeight > 0) {
            return true;
          }
        }
        // No controlled stacks means no elimination possible (edge case)
        return false;
      }

      const moves = enumerateProcessLineMoves(state, player, {
        detectionMode: 'detect_now',
      });
      return moves.length > 0;
    }

    case 'territory_processing': {
      const regionMoves = enumerateProcessTerritoryRegionMoves(state, player);
      const elimMoves = enumerateTerritoryEliminationMoves(state, player);
      return regionMoves.length > 0 || elimMoves.length > 0;
    }

    case 'forced_elimination': {
      // Forced elimination is the 7th phase entered when a player has stacks
      // but no legal placement, movement, or capture actions. The player
      // MUST eliminate from one of their controlled stacks - this is not
      // optional, so it's "interactive" only in the sense of choosing which
      // stack. Returns true if there are elimination options available.
      return hasForcedEliminationAction(state, player);
    }

    default:
      return false;
  }
}

/**
 * True when RR-CANON forced-elimination preconditions hold for `player` in
 * `state` (R072, R100, R205):
 *
 * - Game is ACTIVE.
 * - Player controls at least one stack (has material on board).
 * - Player has **no** legal placements (hasGlobalPlacementAction === false).
 * - Player has **no** legal non-capture movement or overtaking capture from
 *   any controlled stack (hasAnyGlobalMovementOrCapture === false).
 *
 * This predicate is intentionally phase-agnostic and may be used by hosts at
 * start-of-turn, during decision-phase exits, or by invariants/soaks.
 * It does **not** perform the elimination; hosts should call a shared
 * elimination helper to actually remove the chosen cap.
 */
export function hasForcedEliminationAction(state: GameState, player: number): boolean {
  if (state.gameStatus !== 'active') {
    return false;
  }

  const playerState = state.players.find((p) => p.playerNumber === player);
  if (!playerState) {
    return false;
  }

  // Must control at least one stack on the board.
  let hasStacks = false;
  for (const stack of state.board.stacks.values()) {
    if (stack.controllingPlayer === player && stack.stackHeight > 0) {
      hasStacks = true;
      break;
    }
  }
  if (!hasStacks) {
    return false;
  }

  const anyPlacement = hasGlobalPlacementAction(state, player);
  const anyMoveOrCapture = hasAnyGlobalMovementOrCapture(state, player);

  return !anyPlacement && !anyMoveOrCapture;
}

/**
 * Global action check used by termination guards:
 * - True if any placement OR any movement/capture OR forced elimination exists.
 *   (forced elimination follows RR-CANON-R072/R100 and does not depend on
 *   ringsInHand once the player is blocked).
 */
export function hasAnyGlobalActionZeroRingAware(state: GameState, player: number): boolean {
  const playerState = state.players.find((p) => p.playerNumber === player);
  if (!playerState) {
    return false;
  }

  return (
    hasGlobalPlacementAction(state, player) ||
    hasAnyGlobalMovementOrCapture(state, player) ||
    hasForcedEliminationAction(state, player)
  );
}

/**
 * A single stack that is eligible for forced elimination.
 */
export interface ForcedEliminationOption {
  /** Position of the stack. */
  position: Position;
  /** Height of the current player's cap on this stack. */
  capHeight: number;
  /** Total stack height. */
  stackHeight: number;
  /** Move ID for the corresponding eliminate_rings_from_stack move. */
  moveId: string;
}

/**
 * Enumerate all stacks that are eligible for forced elimination for a player.
 *
 * When a player is blocked (has stacks but no legal placement, movement, or
 * capture actions), they must eliminate a cap from one of their stacks. This
 * function returns all eligible stacks so hosts can present a choice to the
 * player (for human players) or auto-select (for AI).
 *
 * Returns an empty array if the player is not in a forced elimination state.
 */
export function enumerateForcedEliminationOptions(
  state: GameState,
  player: number
): ForcedEliminationOption[] {
  if (!hasForcedEliminationAction(state, player)) {
    return [];
  }

  const options: ForcedEliminationOption[] = [];

  for (const stack of state.board.stacks.values()) {
    if (stack.controllingPlayer !== player || stack.stackHeight <= 0) {
      continue;
    }
    const capHeight: number = typeof stack.capHeight === 'number' ? stack.capHeight : 0;

    options.push({
      position: stack.position,
      capHeight,
      stackHeight: stack.stackHeight,
      moveId: `forced-elim-${positionToString(stack.position)}`,
    });
  }

  return options;
}

/**
 * R205–206. The phase flag alone cannot establish that a player is
 * blocked or that the chosen stack can pay a full cap.
 */
export function isLegalForcedElimination(state: GameState, move: Move): boolean {
  if (
    state.currentPhase !== 'forced_elimination' ||
    state.currentPlayer !== move.player ||
    move.type !== 'forced_elimination' ||
    !move.to ||
    (move.eliminationContext != null && move.eliminationContext !== 'forced')
  )
    return false;
  const target = positionToString(move.to);
  const option = enumerateForcedEliminationOptions(state, move.player).find(
    (item) => positionToString(item.position) === target
  );
  if (!option) return false;
  const summary = move.eliminationFromStack;
  if (
    summary &&
    (!summary.position ||
      positionToString(summary.position) !== target ||
      summary.capHeight !== option.capHeight ||
      summary.totalHeight !== option.stackHeight)
  )
    return false;
  const cost = move.eliminatedRings;
  return (
    cost == null ||
    (cost.length === 1 &&
      cost[0].player === move.player &&
      cost[0].count === Math.max(1, option.capHeight))
  );
}

/**
 * Canonical host-level forced-elimination operator aligned with RR-CANON-R205.
 *
 * This helper is intentionally small and purely functional so that:
 * - turn/phase orchestrators (shared or host-specific) can invoke a single
 *   implementation when a player is blocked with stacks (R072/R100/R205), and
 * - invariant/soak harnesses can apply or simulate forced elimination without
 *   re-deriving stack-selection or elimination bookkeeping.
 *
 * Preconditions (mirroring hasForcedEliminationAction):
 * - state.gameStatus === 'active'
 * - player controls at least one stack on the board
 * - player has no legal placements and no legal movement/capture actions
 *
 * The implementation:
 * - If targetPosition is provided, uses that stack for elimination.
 * - Otherwise, selects a stack controlled by `player`, preferring the smallest
 *   positive capHeight and falling back to the first stack when no caps exist.
 * - Eliminates that stack's cap via applyEliminateRingsFromStackDecision; and
 * - Returns the updated GameState along with basic accounting metadata so
 *   callers can assert INV-ELIMINATION-MONOTONIC / INV-S-MONOTONIC.
 *
 * IMPORTANT - Auto-Selection Heuristic (December 2025 update):
 * When targetPosition is not provided, this function applies a deterministic
 * heuristic that differs from human-interactive rules semantics. Per RR-CANON-R100,
 * human players must explicitly choose which stack to eliminate. The auto-selection
 * heuristic (smallest cap first) is used for:
 * 1. AI player paths where automated decision-making is appropriate
 * 2. Diagnostic/soak harnesses where user interaction is not available
 * 3. Test fixtures that need deterministic forced elimination
 * 4. ANM resolution loops in turnOrchestrator (non-interactive processing)
 *
 * Interactive user-facing hosts MUST provide a targetPosition from an explicit
 * player choice (via elimination_target PendingDecision from the orchestrator).
 *
 * @param state - Current game state
 * @param player - Player who must eliminate
 * @param targetPosition - Stack position chosen by player. REQUIRED for
 *                         interactive paths. If not provided, uses legacy
 *                         auto-selection heuristic (smallest cap first).
 */
export interface ForcedEliminationOutcome {
  /** Updated state after applying forced elimination. */
  nextState: GameState;
  /** Player who paid the elimination cost (always `player`). */
  eliminatedPlayer: number;
  /** Position of the stack that was chosen for elimination, if any. */
  eliminatedFrom?: Position;
  /** Number of rings eliminated from the chosen stack. */
  eliminatedCount: number;
}

export function applyForcedEliminationForPlayer(
  state: GameState,
  player: number,
  targetPosition?: Position
): ForcedEliminationOutcome | undefined {
  if (!hasForcedEliminationAction(state, player)) {
    return undefined;
  }

  let chosenStack:
    | {
        position: Position;
        capHeight: number;
        stackHeight: number;
      }
    | undefined;

  // If a specific target position was provided (player made a choice), use it
  if (targetPosition) {
    const targetKey = positionToString(targetPosition);
    const stack = state.board.stacks.get(targetKey);
    if (stack && stack.controllingPlayer === player && stack.stackHeight > 0) {
      const capHeight: number = typeof stack.capHeight === 'number' ? stack.capHeight : 0;
      chosenStack = {
        position: stack.position,
        capHeight,
        stackHeight: stack.stackHeight,
      };
    }
  }

  // Auto-select if no target provided or target was invalid.
  // This heuristic (smallest cap first) is appropriate for AI players, soak tests,
  // and automated ANM resolution. Human-interactive paths should provide explicit
  // targetPosition from player choice.
  if (!chosenStack) {
    let smallestCap = Number.POSITIVE_INFINITY;

    for (const stack of state.board.stacks.values()) {
      if (stack.controllingPlayer !== player || stack.stackHeight <= 0) {
        continue;
      }
      const capHeight: number = typeof stack.capHeight === 'number' ? stack.capHeight : 0;

      if (capHeight > 0 && capHeight < smallestCap) {
        smallestCap = capHeight;
        chosenStack = {
          position: stack.position,
          capHeight,
          stackHeight: stack.stackHeight,
        };
      } else if (!chosenStack) {
        // Fallback: remember the first stack so that we always have a target
        // even when all caps are zero in legacy or degenerate states.
        chosenStack = {
          position: stack.position,
          capHeight,
          stackHeight: stack.stackHeight,
        };
      }
    }
  }

  if (!chosenStack) {
    return undefined;
  }

  const move: Move = {
    id: `forced-elim-${positionToString(chosenStack.position)}`,
    type: 'eliminate_rings_from_stack',
    player,
    to: chosenStack.position,
    eliminatedRings: [{ player, count: Math.max(1, chosenStack.capHeight || 0) }],
    eliminationFromStack: {
      position: chosenStack.position,
      capHeight: chosenStack.capHeight,
      totalHeight: chosenStack.stackHeight,
    },
    // CRITICAL: Use 'forced' context - allows any controlled stack (RR-CANON-R100)
    eliminationContext: 'forced',
    // Deterministic placeholders – callers should not rely on these fields.
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber: 0,
  } as Move;

  const beforeTotal =
    (state as GameState & { totalRingsEliminated?: number }).totalRingsEliminated ?? 0;

  const { nextState } = applyEliminateRingsFromStackDecision(state, move);

  const afterTotal =
    (nextState as GameState & { totalRingsEliminated?: number }).totalRingsEliminated ?? 0;

  const eliminatedDelta =
    afterTotal > beforeTotal ? afterTotal - beforeTotal : Math.max(1, chosenStack.capHeight || 0);

  return {
    nextState,
    eliminatedPlayer: player,
    eliminatedFrom: chosenStack.position,
    eliminatedCount: eliminatedDelta,
  };
}

/**
 * Compute the R200 global legal action summary for a given player.
 */
export function computeGlobalLegalActionsSummary(
  state: GameState,
  player: number
): GlobalLegalActionsSummary {
  const material = hasTurnMaterial(state, player);
  const placements = hasGlobalPlacementAction(state, player);
  const phaseMoves = hasPhaseLocalInteractiveMove(state, player);
  const forcedElim = hasForcedEliminationAction(state, player);

  return {
    hasTurnMaterial: material,
    hasGlobalPlacementAction: placements,
    hasPhaseLocalInteractiveMove: phaseMoves,
    hasForcedEliminationAction: forcedElim,
  };
}

/**
 * ANM(state) predicate for the active player, mirroring RR-CANON-R202/R203:
 *
 * ANM(state) holds iff:
 * - state.gameStatus === 'active', and
 * - currentPlayer has turn-material (R201), and
 * - G(state, currentPlayer) is empty:
 *   - no global placements,
 *   - no phase-local interactive moves, and
 *   - no forced-elimination action available.
 *
 * Hosts and invariant harnesses can use this helper to enforce
 * INV-ACTIVE-NO-MOVES and INV-ANM-TURN-MATERIAL-SKIP.
 */
export function isANMState(state: GameState): boolean {
  if (state.gameStatus !== 'active') {
    return false;
  }

  const player = state.currentPlayer;
  if (!hasTurnMaterial(state, player)) {
    return false;
  }

  const summary = computeGlobalLegalActionsSummary(state, player);

  return (
    !summary.hasGlobalPlacementAction &&
    !summary.hasPhaseLocalInteractiveMove &&
    !summary.hasForcedEliminationAction
  );
}

/**
 * Convenience wrappers for S/T-style progress metrics used by the
 * invariants framework. S matches computeProgressSnapshot(state).S; T is
 * currently defined as "collapsed + eliminated" so that:
 *
 * - S(state) = markers + collapsed + eliminated (INV-S-MONOTONIC), and
 * - T(state) = collapsed + eliminated (useful for decision-phase chains
 *   that may leave markers unchanged).
 *
 * These helpers are intentionally small so that invariant tests and soaks
 * do not have to re-derive metric definitions.
 */
export function computeSMetric(state: GameState): number {
  return computeProgressSnapshot(state).S;
}

export function computeTMetric(state: GameState): number {
  const snapshot = computeProgressSnapshot(state);
  return snapshot.collapsed + snapshot.eliminated;
}
