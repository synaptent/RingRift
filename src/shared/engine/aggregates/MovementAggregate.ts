/**
 * ═══════════════════════════════════════════════════════════════════════════
 * MovementAggregate - Consolidated Non-Capturing Movement Domain
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * This aggregate consolidates all non-capturing movement validation, mutation,
 * and enumeration logic from:
 *
 * - movementLogic.ts → target enumeration, constraints
 * - movementApplication.ts → state application
 * - validators/MovementValidator.ts → validation
 * - mutators/MovementMutator.ts → mutation
 *
 * Rule Reference: Section 8 - Movement
 *
 * Key Rules:
 * - RR-CANON-R091: Minimum move distance equal to stack height, no maximum on a clear path
 * - RR-CANON-R092: Marker left at the origin, effects on markers passed or landed on (via SharedCore)
 * - Path must be unobstructed along straight line
 * - Cannot land on occupied position (except for captures - different aggregate)
 *
 * Design principles:
 * - Pure functions: No side effects, return new state
 * - Type safety: Full TypeScript typing
 * - Backward compatibility: Source files continue to export their functions
 */

import type { GameState, BoardState, Position, Move, BoardType } from '../../types/game';
import { positionToString } from '../../types/game';

import type { GameState as ActionState, ValidationResult, MoveStackAction } from '../types';

import {
  getMovementDirectionsForBoardType,
  getPathOnBoard,
  calculateDistance,
  calculateCapHeight,
  applyMarkerEffectsAlongPathOnBoard,
  MovementBoardView,
  MarkerPathHelpers,
} from '../core';
import { enumerateSimpleMoveTargetsFromStack as enumerateSimpleMoveTargetsFromStackCore } from '../movementLogic';

import { alternatePosition, storedKey } from '../positionKeys';
import { createMovementBoardView, matchesStackKey } from '../movementBoardView';
import { directionId, pointOnRay } from '../joinedEdges';
import { keepRing, splitForStep, stepLeavesLegally } from '../leaveRing';
import { hasBoardCoordinates, isValidPosition } from '../validators/utils';

// ═══════════════════════════════════════════════════════════════════════════
// Types
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Represents a valid simple (non-capturing) move target.
 */
export interface SimpleMoveTarget {
  /** Origin position of the moving stack. */
  from: Position;
  /** Landing position for a simple (non-capturing) move. */
  to: Position;
  /** The way to it, on a board with joined edges. */
  direction?: Position;
}

/**
 * Adapter alias for the movement/capture reachability view used by the
 * shared core helpers. Callers typically construct this from a
 * GameState/BoardState using lightweight stack/marker projections.
 */
export type MovementBoardAdapters = MovementBoardView;

/**
 * Parameters for applying a simple (non-capturing) movement.
 */
export interface SimpleMovementParams {
  /** Origin of the moving stack. Must currently contain a stack. */
  from: Position;
  /** Landing position for the non-capturing move. */
  to: Position;
  /** The way to it, on a board with joined edges. */
  direction?: Position | undefined;
  /** Numeric player index expected to control the moving stack. */
  player: number;
  /**
   * When false, suppresses the default behaviour of leaving a departure
   * marker at `from`. This is mainly useful for hypothetical simulations
   * that want to reuse marker semantics but defer marker placement.
   *
   * Default: true.
   */
  leaveDepartureMarker?: boolean;
  /** The ring that stays at `from` instead of a marker (`rulesOptions.leaveRing`). */
  leaves?: Move['leaves'];
}

/**
 * Result of applying a simple movement mutation.
 */
export interface MovementApplicationOutcome {
  /**
   * Next GameState after applying the movement, including all stack,
   * marker, collapsed-space, and elimination bookkeeping.
   *
   * Implementations treat the input state as immutable and return a
   * shallow clone with cloned board/players/maps, matching the pattern used
   * by the existing shared mutators.
   */
  nextState: GameState;

  /**
   * Whether marker effects were applied during this move (flipping, collapsing).
   */
  markerEffectsApplied: boolean;

  /**
   * Per-player elimination deltas caused directly by this operation.
   * For simple non-capturing movement this is non-empty only when the move
   * lands on the mover's own marker and triggers top-ring elimination.
   * Empty object when no eliminations occurred.
   */
  eliminatedRingsByPlayer: { [player: number]: number };
}

/**
 * Result of validating a movement action.
 */
export type MovementValidationResult = ValidationResult;

/**
 * Result of applying a movement mutation.
 */
export type MovementMutationResult =
  { success: true; newState: GameState } | { success: false; reason: string };

// ═══════════════════════════════════════════════════════════════════════════
// Internal Helpers
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Create marker path helpers for board mutation.
 */
function createMarkerHelpers(onEffect?: () => void): MarkerPathHelpers {
  return {
    setMarker(position: Position, playerNumber: number, board: BoardState): void {
      const key = positionToString(position);
      board.markers.set(key, {
        player: playerNumber,
        position,
        type: 'regular',
      });
    },
    collapseMarker(position: Position, playerNumber: number, board: BoardState): void {
      const key = positionToString(position);
      board.markers.delete(key);
      board.collapsedSpaces.set(key, playerNumber);
      onEffect?.();
    },
    flipMarker(position: Position, playerNumber: number, board: BoardState): void {
      const key = positionToString(position);
      const existing = board.markers.get(key);
      if (existing) {
        board.markers.set(key, {
          ...existing,
          player: playerNumber,
        });
        onEffect?.();
      }
    },
  };
}

// ═══════════════════════════════════════════════════════════════════════════
// Validation Functions
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Validate a MOVE_STACK action against full GameState.
 *
 * Rule Reference: Section 8 - Movement
 *
 * Checks:
 * - Phase must be 'movement'
 * - Must be the player's turn
 * - From/to positions must be valid
 * - Player must control the stack at 'from'
 * - Cannot move to collapsed space
 * - Must move in a valid direction (8 for square, 6 for hex)
 * - Distance must be >= stack height
 * - Path must be clear of stacks and collapsed spaces
 * - Can land on any marker (own or opponent) with cap-elimination cost
 * - Cannot land on existing stack
 */
export function validateMovement(
  state: GameState | ActionState,
  action: MoveStackAction
): MovementValidationResult {
  // 1. Phase Check
  if (state.currentPhase !== 'movement') {
    return { valid: false, reason: 'Not in movement phase', code: 'INVALID_PHASE' };
  }

  // 2. Turn Check
  if (action.playerId !== state.currentPlayer) {
    return { valid: false, reason: 'Not your turn', code: 'NOT_YOUR_TURN' };
  }

  // 3. Position Validity
  if (
    !hasBoardCoordinates(action.from, state.board.type) ||
    !hasBoardCoordinates(action.to, state.board.type) ||
    !isValidPosition(action.from, state.board.type, state.board.size) ||
    !isValidPosition(action.to, state.board.type, state.board.size)
  ) {
    return { valid: false, reason: 'Position off board', code: 'INVALID_POSITION' };
  }

  if (
    state.mustMoveFromStackKey &&
    !matchesStackKey(action.from, state.mustMoveFromStackKey, state.board.type)
  ) {
    return { valid: false, reason: 'Must move the stack just placed', code: 'INVALID_MOVE' };
  }
  const view = createMovementBoardView(state.board);

  // 4. Stack Ownership
  const stack = view.getStackAt(action.from);
  if (!stack) {
    return { valid: false, reason: 'No stack at starting position', code: 'NO_STACK' };
  }
  if (stack.controllingPlayer !== action.playerId) {
    return { valid: false, reason: 'You do not control this stack', code: 'NOT_YOUR_STACK' };
  }

  if (!stepLeavesLegally(state, action)) {
    return { valid: false, reason: 'This stack cannot leave that ring', code: 'INVALID_MOVE' };
  }

  // 5. Collapsed Space Check
  if (view.isCollapsedSpace(action.to)) {
    return { valid: false, reason: 'Cannot move to collapsed space', code: 'COLLAPSED_SPACE' };
  }

  // 6. Direction Check
  const to = state.board.edges ? pointOnRay(action.from, action.to, action.direction) : action.to;
  if (!to) {
    return { valid: false, reason: 'Invalid movement direction', code: 'INVALID_DIRECTION' };
  }
  const dx = to.x - action.from.x;
  const dy = to.y - action.from.y;
  const dz = (to.z || 0) - (action.from.z || 0);

  const directions = getMovementDirectionsForBoardType(state.board.type);
  let validDirection = false;

  // Normalize direction vector to check against canonical directions
  for (const dir of directions) {
    // Check if (dx, dy, dz) is a positive scalar multiple of dir
    // We need to find k > 0 such that dx = k*dir.x, dy = k*dir.y, dz = k*dir.z

    let k = 0;
    if (dir.x !== 0) k = dx / dir.x;
    else if (dir.y !== 0) k = dy / dir.y;
    else if (dir.z !== undefined && dir.z !== 0) k = dz / dir.z;

    if (k > 0) {
      // Verify all components match
      const matchX = Math.abs(dx - k * dir.x) < 0.001;
      const matchY = Math.abs(dy - k * dir.y) < 0.001;
      const matchZ = dir.z !== undefined ? Math.abs(dz - k * dir.z) < 0.001 : true;

      if (matchX && matchY && matchZ) {
        validDirection = true;
        break;
      }
    }
  }

  if (!validDirection) {
    return { valid: false, reason: 'Invalid movement direction', code: 'INVALID_DIRECTION' };
  }

  // 7. Minimum Distance Check
  const distance = calculateDistance(state.board.type, action.from, to);
  if (distance < stack.stackHeight) {
    return {
      valid: false,
      reason: 'Move distance less than stack height',
      code: 'INSUFFICIENT_DISTANCE',
    };
  }

  // 8. Path Check (excluding start and end)
  const path = getPathOnBoard(state.board, action.from, action.to, action.direction);
  // Remove start and end
  const innerPath = path.slice(1, -1);

  for (const pos of innerPath) {
    // Cannot pass through collapsed spaces
    if (view.isCollapsedSpace(pos)) {
      return { valid: false, reason: 'Path blocked by collapsed space', code: 'PATH_BLOCKED' };
    }

    // Cannot pass through other stacks (unless capturing, which is a different action)
    const pathStack = view.getStackAt(pos);
    if (pathStack && pathStack.stackHeight > 0) {
      return { valid: false, reason: 'Path blocked by stack', code: 'PATH_BLOCKED' };
    }
  }

  // 9. Landing Check
  // Markers are legal landings. Occupied stacks are never legal landings.
  if (view.getStackAt(action.to)) {
    return { valid: false, reason: 'Cannot land on existing stack', code: 'INVALID_LANDING' };
  }
  return { valid: true };
}

// ═══════════════════════════════════════════════════════════════════════════
// Enumeration Functions
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Enumerate all legal simple (non-capturing) movement targets for the
 * stack controlled by `player` at `from` on a given board.
 *
 * This aggregate-level helper is a thin wrapper around the shared
 * {@link enumerateSimpleMoveTargetsFromStack} function from
 * movementLogic.ts so that all non-capture movement enumeration
 * semantics remain single-sourced.
 */
export function enumerateSimpleMoveTargetsFromStack(
  boardType: BoardType,
  from: Position,
  player: number,
  board: MovementBoardAdapters
): SimpleMoveTarget[] {
  return enumerateSimpleMoveTargetsFromStackCore(boardType, from, player, board);
}

/**
 * Enumerate all legal movement targets on a board as Position arrays.
 *
 * This is a convenience wrapper around enumerateSimpleMoveTargetsFromStack
 * that returns only the destination positions from a specific origin.
 */
export function enumerateMovementTargets(state: GameState, fromPosition: Position): Position[] {
  const boardView = createMovementBoardView(state.board);
  const player = state.currentPlayer;

  const targets = enumerateSimpleMoveTargetsFromStack(
    state.board.type,
    fromPosition,
    player,
    boardView
  );

  return targets.map((t) => t.to);
}

/**
 * Enumerate all simple (non-capturing) moves for a player.
 *
 * Iterates over all stacks controlled by the player and returns Move
 * objects for each valid simple move.
 */
export function enumerateSimpleMovesForPlayer(state: GameState, player: number): Move[] {
  const moves: Move[] = [];
  const boardView = createMovementBoardView(state.board);
  const moveNumber = state.moveHistory.length + 1;

  for (const stack of state.board.stacks.values()) {
    if (stack.controllingPlayer !== player || stack.stackHeight <= 0) {
      continue;
    }

    // A legacy stack may store its origin as a pair. Emit a canonical cube action.
    const from =
      stack.position.z == null
        ? (alternatePosition(stack.position, state.board.type) ?? stack.position)
        : stack.position;
    const targets = enumerateSimpleMoveTargetsFromStack(state.board.type, from, player, boardView);

    for (const target of targets) {
      moves.push({
        id: `move-${positionToString(target.from)}-${positionToString(target.to)}${directionId(target)}-${moveNumber}`,
        type: 'move_stack',
        player,
        from: target.from,
        to: target.to,
        ...(target.direction && { direction: target.direction }),
        moveNumber,
        timestamp: new Date(),
        thinkTime: 0,
      });
    }
  }

  return moves;
}

/**
 * Enumerate all movement moves (alias matching design doc).
 */
export function enumerateAllMovementMoves(state: GameState, player: number): Move[] {
  return enumerateSimpleMovesForPlayer(state, player);
}

// ═══════════════════════════════════════════════════════════════════════════
// Mutation Functions
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Apply a movement mutation to the state.
 *
 * Keep the action API and its missing-stack error while sharing all path and
 * landing effects with the orchestrator (RR-CANON-R092).
 *
 * Preconditions: The move has been validated by validateMovement.
 */
export function mutateMovement(state: GameState, action: MoveStackAction): GameState {
  if (!state.board.stacks.has(storedKey(state.board.stacks, action.from, state.board.type))) {
    throw new Error('MovementMutator: No stack at origin');
  }
  return applySimpleMovement(state, {
    from: action.from,
    to: action.to,
    direction: action.direction,
    player: action.playerId,
    ...(action.leaves && { leaves: action.leaves }),
  }).nextState;
}

/**
 * Apply a non-capturing stack movement with full marker effects.
 *
 * This is a higher-level mutation function that includes marker path
 * processing (flipping opponent markers, collapsing own markers along path).
 *
 * Responsibilities:
 *
 * - Leave a departure marker at `from` (unless `leaveDepartureMarker === false`)
 * - Process intermediate markers along the path:
 *   - Own markers collapse to territory
 *   - Opponent markers flip to mover's color
 * - Move or merge the stack at `from` into `to`
 * - Handle the "landing on any marker eliminates the top ring" rule
 * - Update per-player and global elimination counters
 *
 * Preconditions:
 *
 * - The move has already been validated using validateMovement or equivalent.
 * - The provided GameState must obey standard board invariants.
 *
 * Note: Hosts are responsible for updating currentPhase, currentPlayer,
 * decision-phase flags, and history; this helper focuses on board effects.
 */
export function applySimpleMovement(
  state: GameState,
  params: SimpleMovementParams
): MovementApplicationOutcome {
  // Deep copy state for immutability
  const newBoard: BoardState = {
    ...state.board,
    stacks: new Map(state.board.stacks),
    markers: new Map(state.board.markers),
    collapsedSpaces: new Map(state.board.collapsedSpaces),
    eliminatedRings: { ...state.board.eliminatedRings },
  };

  const newState = {
    ...state,
    board: newBoard,
    players: state.players.map((p) => ({ ...p })),
    moveHistory: [...state.moveHistory],
  } as GameState & {
    totalRingsEliminated: number;
    lastMoveAt: Date;
    totalRingsInPlay: number;
  };

  const fromKey = storedKey(state.board.stacks, params.from, state.board.type);
  const toKey = positionToString(params.to);
  const standing = newState.board.stacks.get(fromKey);

  if (!standing) {
    throw new Error('applySimpleMovement: No stack at origin');
  }
  const split = splitForStep(state, standing, { ...params, type: 'move_stack' });
  const stack = split ? split.goes : standing;

  const eliminatedRingsByPlayer: { [player: number]: number } = {};
  let markerEffectsApplied = false;

  // 1. Remove stack from origin
  newState.board.stacks.delete(fromKey);

  // 2. BEFORE applying marker effects, capture landing marker state for marker elimination check
  // This is critical because applyMarkerEffectsAlongPathOnBoard may modify/delete markers at landing,
  // so we must capture the state before that happens.
  const landingMarkerKey = storedKey(state.board.markers, params.to, state.board.type);
  const landingMarkerBeforeEffects = newState.board.markers.get(landingMarkerKey);

  // Apply marker effects along the path
  const leaveDepartureMarker = !split && params.leaveDepartureMarker !== false;
  const helpers = createMarkerHelpers(() => {
    markerEffectsApplied = true;
  });

  // Track initial collapsed count to detect new collapses
  const initialCollapsedCount = newState.board.collapsedSpaces.size;

  applyMarkerEffectsAlongPathOnBoard(
    newState.board,
    params.from,
    params.to,
    params.player,
    helpers,
    { leaveDepartureMarker, direction: params.direction }
  );

  if (split) keepRing(newState.board, fromKey, split.stays, state.rulesOptions);

  // Check if any marker effects were applied
  if (newState.board.collapsedSpaces.size > initialCollapsedCount) {
    markerEffectsApplied = true;
  }

  // 3. Handle landing on any marker (using pre-captured state)
  // Per RR-CANON-R091/R092: landing on any marker (own or opponent) removes the marker
  // and eliminates the top ring of the moving stack's cap.
  if (landingMarkerBeforeEffects) {
    // Landing on marker (own or opponent):
    // - Remove the marker (already done by applyMarkerEffectsAlongPathOnBoard for own marker,
    //   but for opponent marker we need to delete it explicitly)
    newState.board.markers.delete(landingMarkerKey);

    // - Eliminate the TOP ring of the moving stack's cap
    // TOP ring is rings[0] per actual codebase convention (consistent with calculateCapHeight)
    // If a ring stayed behind, another player's may be on top now. It counts for the one who moved.
    const topRingOwner = split ? params.player : stack.rings[0];
    const newRings = stack.rings.slice(1); // Remove first element (the top)

    // Update elimination counts
    newState.totalRingsEliminated = (newState.totalRingsEliminated || 0) + 1;
    newState.board.eliminatedRings[topRingOwner] =
      (newState.board.eliminatedRings[topRingOwner] || 0) + 1;

    eliminatedRingsByPlayer[topRingOwner] = (eliminatedRingsByPlayer[topRingOwner] || 0) + 1;

    const player = newState.players.find((p) => p.playerNumber === topRingOwner);
    if (player) {
      player.eliminatedRings++;
    }

    // If stack becomes empty (was height 1), it's gone. Otherwise place it.
    if (newRings.length > 0) {
      newState.board.stacks.set(toKey, {
        position: params.to,
        rings: newRings,
        stackHeight: newRings.length,
        capHeight: calculateCapHeight(newRings),
        controllingPlayer: newRings[0], // New top ring is the controller
      });
    }

    markerEffectsApplied = true;
  } else {
    // Check for landing on existing stack (merge). This is only reachable
    // for own-stack merges; movement validators/enumerators never allow
    // landing on opponent stacks.
    const existingStack = newState.board.stacks.get(toKey);
    if (existingStack) {
      // Merge: existing destination rings remain on top, moving stack goes below.
      const newRings = [...existingStack.rings, ...stack.rings];
      newState.board.stacks.set(toKey, {
        position: params.to,
        rings: newRings,
        stackHeight: newRings.length,
        capHeight: calculateCapHeight(newRings),
        controllingPlayer: newRings[0],
      });
    } else {
      // Landing on empty space
      newState.board.stacks.set(toKey, {
        ...stack,
        position: params.to,
      });
    }
  }

  // 4. Account for any new collapsed territory created by marker effects.
  const finalCollapsedCount = newState.board.collapsedSpaces.size;
  const collapsedDelta = finalCollapsedCount - initialCollapsedCount;

  if (collapsedDelta > 0) {
    const updatedPlayers = newState.players.map((p) =>
      p.playerNumber === params.player
        ? {
            ...p,
            territorySpaces: (p.territorySpaces ?? 0) + collapsedDelta,
          }
        : p
    );

    newState.players = updatedPlayers;
  }

  // 5. Update timestamps
  newState.lastMoveAt = new Date();

  return {
    nextState: newState,
    markerEffectsApplied,
    eliminatedRingsByPlayer,
  };
}

/**
 * Apply movement and return a result type for easier error handling.
 *
 * This is a wrapper around applySimpleMovement that catches errors
 * and returns a discriminated union result.
 */
export function applyMovement(state: GameState, move: Move): MovementMutationResult {
  if (move.type !== 'move_stack') {
    return {
      success: false,
      reason: `Expected 'move_stack' move, got '${move.type}'`,
    };
  }

  if (!move.from) {
    return {
      success: false,
      reason: 'Move.from is required for movement moves',
    };
  }

  try {
    const outcome = applySimpleMovement(state, {
      from: move.from,
      to: move.to,
      direction: move.direction,
      player: move.player,
      ...(move.leaves && { leaves: move.leaves }),
    });

    return {
      success: true,
      newState: outcome.nextState,
    };
  } catch (error) {
    return {
      success: false,
      reason: error instanceof Error ? error.message : 'Unknown error',
    };
  }
}
