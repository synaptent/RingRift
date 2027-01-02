import {
  BoardType,
  Position,
  BoardState,
  GameState,
  ProgressSnapshot,
  BoardSummary,
  positionToString,
  type GameStatus,
  type GamePhase,
  type RulesOptions,
} from '../types/game';
import { debugLog, flagEnabled } from '../utils/envFlags';
import { planeAround, pointOnRay, squareOn } from './joinedEdges';
import { storedKey, storedPosition } from './positionKeys';
import { isDeparture, playsOnAfterDeparture } from './departures';

/**
 * Shared, browser-safe core helpers for RingRift engine logic.
 *
 * **SSoT (Single Source of Truth):** This file is part of the TypeScript
 * shared engine (`src/shared/engine/**`), which is the *primary executable
 * derivation* of the canonical rules defined in `RULES_CANONICAL_SPEC.md`.
 *
 * All implementations—Python AI service, client sandbox, backend hosts, and
 * replay systems—must derive from and faithfully mirror the behaviour of this
 * shared engine. If any implementation disagrees with this code, that
 * implementation must be updated to match—not the other way around.
 *
 * These functions are intentionally pure and depend only on shared
 * types so they can be used by both the Node.js GameEngine wrapper
 * and any future client-side/local-engine harnesses.
 */

/**
 * A simple direction vector in board-local coordinates. For hex boards,
 * directions use cube coordinates (x,y,z) with x + y + z = 0.
 */
export interface Direction {
  x: number;
  y: number;
  z?: number;
}

/**
 * Canonical 8-direction Moore neighborhood for square boards.
 */
export const SQUARE_MOORE_DIRECTIONS: Direction[] = [
  { x: 1, y: 0 }, // E
  { x: 1, y: 1 }, // SE
  { x: 0, y: 1 }, // S
  { x: -1, y: 1 }, // SW
  { x: -1, y: 0 }, // W
  { x: -1, y: -1 }, // NW
  { x: 0, y: -1 }, // N
  { x: 1, y: -1 }, // NE
];

/**
 * Canonical 6-direction set for hexagonal boards in cube coordinates.
 */
export const HEX_DIRECTIONS: Direction[] = [
  { x: 1, y: 0, z: -1 }, // East
  { x: 0, y: 1, z: -1 }, // Southeast
  { x: -1, y: 1, z: 0 }, // Southwest
  { x: -1, y: 0, z: 1 }, // West
  { x: 0, y: -1, z: 1 }, // Northwest
  { x: 1, y: -1, z: 0 }, // Northeast
];

/**
 * Get canonical movement/capture directions for a given board type.
 *
 * Square boards use 8-direction Moore adjacency; hex boards use the
 * 6 standard cube-coordinate directions.
 */
export function getMovementDirectionsForBoardType(boardType: BoardType): Direction[] {
  if (boardType === 'hexagonal' || boardType === 'hex8') {
    return HEX_DIRECTIONS;
  }
  return SQUARE_MOORE_DIRECTIONS;
}

/**
 * Count the number of rings of a given player's colour that are currently
 * on the board in any stack, regardless of which player controls those
 * stacks. This is used for own-colour supply cap checks (ringsPerPlayer).
 *
 * Rule reference:
 * - RR-CANON-R020 / Compact §1.1 – own-colour supply cap.
 */
export function countRingsOnBoardForPlayer(board: BoardState, playerNumber: number): number {
  let count = 0;

  for (const stack of board.stacks.values()) {
    // RingStack.rings is ordered top→bottom, but for counting by colour
    // only the owner ID matters, not position within the stack.
    for (const owner of stack.rings) {
      if (owner === playerNumber) {
        count += 1;
      }
    }
  }

  return count;
}

/**
 * Count the total number of rings of a given player's colour that are
 * currently in play: all rings of that colour on the board in any stack
 * (regardless of controlling player) plus that player's rings in hand.
 *
 * This mirrors the formal definition of the ringsPerPlayer own-colour
 * supply cap in the compact/canonical rules.
 */
export function countRingsInPlayForPlayer(state: GameState, playerNumber: number): number {
  const countOnBoard = countRingsOnBoardForPlayer(state.board, playerNumber);

  const player = state.players.find((p) => p.playerNumber === playerNumber);
  const ringsInHand = player ? player.ringsInHand : 0;

  return countOnBoard + ringsInHand;
}

/**
 * Compute the ring-elimination victory threshold for a game.
 *
 * Rule reference:
 * - RR-CANON-R061 – Ring-elimination victory threshold.
 *
 * Canonical formula:
 * - victoryThreshold = round((2/3) × ringsPerPlayer + (1/3) × opponentsCombinedStartingRings)
 * - opponentsCombinedStartingRings = ringsPerPlayer × (numPlayers - 1)
 *
 * Simplified:
 * - victoryThreshold = round(ringsPerPlayer × (2/3 + 1/3 × (numPlayers - 1)))
 */
export function computeRingEliminationVictoryThreshold(
  ringsPerPlayer: number,
  numPlayers: number
): number {
  return Math.round(ringsPerPlayer * (2 / 3 + (1 / 3) * (numPlayers - 1)));
}

/** Whether the game has the land target of RR-CANON-R064. `territoryRules` is its older name. */
export function usesLandTarget({
  rulesOptions,
}: {
  rulesOptions?: RulesOptions | undefined;
}): boolean {
  return rulesOptions?.landTarget === 'alone' || rulesOptions?.territoryRules === 'land-target';
}

/**
 * Calculate the minimum territory spaces required for territory victory.
 * Rule Reference: RR-CANON-R062-v2 – Territory victory threshold (dynamic).
 *
 * The territory victory rule requires BOTH:
 *   1. Territory >= floor(totalSpaces / numPlayers) + 1 (this function)
 *   2. Territory > sum of all opponent territories (checked at evaluation)
 *
 * This dual-condition rule makes territory victory more achievable in
 * multiplayer games while maintaining balance through the dominance check.
 *
 * `landSpaces` replaces that number. With `landTarget: 'alone'` it is the land target of
 * RR-CANON-R064, otherwise more than 2 / (players + 2) of the board, and condition 2 does not apply.
 *
 * @param totalSpaces - Total number of spaces on the board
 * @param numPlayers - Number of players in the game
 * @param rulesOptions - The game's rules
 * @returns Minimum territory spaces required for victory consideration
 */
export function computeTerritoryVictoryMinimum(
  totalSpaces: number,
  numPlayers: number,
  rulesOptions?: RulesOptions
): number {
  if (rulesOptions?.landSpaces) return rulesOptions.landSpaces;
  if (usesLandTarget({ rulesOptions })) {
    return Math.floor((2 * totalSpaces) / (numPlayers + 2)) + 1;
  }
  return Math.floor(totalSpaces / numPlayers) + 1;
}

/**
 * Calculate cap height for a ring stack.
 *
 * Rule Reference: RR-CANON-R145 - Cap height is consecutive rings of
 * the same color from the top of the stack.
 *
 * Territory self-elimination costs the entire cap. Eligible stacks:
 * - (i) Mixed-colour stack: P controls with other players' rings buried beneath.
 *       Cap = top consecutive P rings. Eliminating exposes buried rings.
 * - (ii) Single-colour stack (height > 1): Entire stack is the cap.
 *        Eliminating removes the stack from the board.
 * - (iii) Height-1 stack: Cap height = 1 (single ring).
 */
export function calculateCapHeight(rings: number[]): number {
  if (rings.length === 0) return 0;

  const topColor = rings[0];
  let capHeight = 1;

  for (let i = 1; i < rings.length; i++) {
    if (rings[i] === topColor) {
      capHeight++;
    } else {
      break;
    }
  }

  return capHeight;
}

/**
 * Get all positions along a straight-line path between two positions
 * in board-local coordinates. This is used for marker processing and
 * movement path validation.
 */
export function getPathPositions(from: Position, to: Position): Position[] {
  const path: Position[] = [from];

  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const hasZ = typeof from.z === 'number' || typeof to.z === 'number';
  const fromZ = hasZ ? (typeof from.z === 'number' ? from.z : -from.x - from.y) : 0;
  const toZ = hasZ ? (typeof to.z === 'number' ? to.z : -to.x - to.y) : 0;
  const dz = hasZ ? toZ - fromZ : 0;

  const steps = Math.max(Math.abs(dx), Math.abs(dy), Math.abs(dz));
  const stepX = steps > 0 ? dx / steps : 0;
  const stepY = steps > 0 ? dy / steps : 0;
  const stepZ = steps > 0 ? dz / steps : 0;

  for (let i = 1; i <= steps; i++) {
    const pos: Position = {
      x: Math.round(from.x + stepX * i),
      y: Math.round(from.y + stepY * i),
    };
    // Only add z to intermediate positions when z is an actual number on at least one endpoint.
    // This preserves 2D square positions (no z: 0 pollution from z: null) while inferring
    // z = -x - y cleanly for mixed 2D/3D hex endpoints.
    if (hasZ) {
      pos.z = Math.round(fromZ + stepZ * i);
    }
    path.push(pos);
  }

  return path;
}

/**
 * {@link getPathPositions} on this board. With joined edges the path follows
 * `direction`, over the edge if need be.
 */
export function getPathOnBoard(
  board: Pick<BoardState, 'edges'>,
  from: Position,
  to: Position,
  direction: Position | undefined
): Position[] {
  if (!board.edges) return getPathPositions(from, to);
  const end = pointOnRay(from, to, direction);
  if (!end) throw new Error('A move on joined edges must name the direction it takes');
  return getPathPositions(from, end).map((pos) => squareOn(board, pos));
}

/**
 * Calculate distance between two positions based on board type.
 * - Square boards: Chebyshev (king-move) distance
 * - Hex boards: cube-coordinate distance
 */
export function calculateDistance(boardType: BoardType, from: Position, to: Position): number {
  if (boardType === 'hexagonal' || boardType === 'hex8') {
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const fromZ = typeof from.z === 'number' ? from.z : -from.x - from.y;
    const toZ = typeof to.z === 'number' ? to.z : -to.x - to.y;
    const dz = toZ - fromZ;
    return (Math.abs(dx) + Math.abs(dy) + Math.abs(dz)) / 2;
  }

  const dx = Math.abs(to.x - from.x);
  const dy = Math.abs(to.y - from.y);
  // Chebyshev distance aligns with 8-direction movement: one step per king move.
  const dist = Math.max(dx, dy);
  return dist;
}

/**
 * Minimal, board-agnostic view used for validating capture segments.
 * Implemented by adapters in the server RuleEngine/GameEngine and any
 * future client-side harnesses.
 */
export interface CaptureSegmentBoardView {
  /** Set when left joins right and top joins bottom. */
  edges?: BoardState['edges'] | undefined;
  /** True if the position is on the board and addressable. */
  isValidPosition(pos: Position): boolean;
  /** True if this space is a collapsed territory space (cannot move/capture through or land on). */
  isCollapsedSpace(pos: Position): boolean;
  /**
   * Lightweight stack view at a position. Only the controlling player,
   * cap height, and total stack height are required for capture rules.
   */
  getStackAt(pos: Position):
    | {
        controllingPlayer: number;
        capHeight: number;
        stackHeight: number;
      }
    | undefined;
  /** Optional marker lookup for landing-on-own-marker checks. */
  getMarkerOwner?(pos: Position): number | undefined;
}

/**
 * Minimal, board-agnostic view used for movement + capture reachability
 * checks ("does this stack have any legal move or capture?"). This is
 * deliberately similar to CaptureSegmentBoardView but separated to keep
 * responsibilities clear.
 */
export interface MovementBoardView {
  /** Set when left joins right and top joins bottom. */
  edges?: BoardState['edges'] | undefined;
  /** True if the position is on the board and addressable. */
  isValidPosition(pos: Position): boolean;
  /** True if this space is a collapsed territory space (cannot move/capture through or land on). */
  isCollapsedSpace(pos: Position): boolean;
  /** Lightweight stack view (controlling player, cap height, total height). */
  getStackAt(pos: Position):
    | {
        controllingPlayer: number;
        capHeight: number;
        stackHeight: number;
      }
    | undefined;
  /** Optional marker lookup used for landing-on-own-marker checks. */
  getMarkerOwner?(pos: Position): number | undefined;
}

/**
 * Shared, rules-aligned validator for a single overtaking capture
 * segment from `from` over `target` to `landing` for `player`.
 *
 * This function is intentionally pure and depends only on a minimal
 * board view so it can be used by:
 * - The server RuleEngine (via a BoardManager adapter)
 * - The server GameEngine
 * - Any client/local harnesses that want to reason about captures
 *
 * Rule References: Sections 10.1, 10.2, FAQ Q3.
 */
export function validateCaptureSegmentOnBoard(
  boardType: BoardType,
  from: Position,
  target: Position,
  landing: Position,
  player: number,
  board: CaptureSegmentBoardView,
  direction?: Position
): boolean {
  const debug = flagEnabled('RINGRIFT_DEBUG_CAPTURE');

  // Keys on square boards use two integer coordinates. Hex keys use
  // all three cube coordinates. Reject mixed keys before path traversal.
  const hex = boardType === 'hexagonal' || boardType === 'hex8';
  if (
    !from ||
    !target ||
    !landing ||
    !Number.isInteger(from.x) ||
    !Number.isInteger(from.y) ||
    !Number.isInteger(target.x) ||
    !Number.isInteger(target.y) ||
    !Number.isInteger(landing.x) ||
    !Number.isInteger(landing.y) ||
    (hex
      ? !Number.isInteger(from.z) || !Number.isInteger(target.z) || !Number.isInteger(landing.z)
      : from.z != null || target.z != null || landing.z != null)
  ) {
    return false;
  }

  if (
    !board.isValidPosition(from) ||
    !board.isValidPosition(target) ||
    !board.isValidPosition(landing)
  ) {
    debugLog(debug, 'Invalid position(s)');
    return false;
  }

  if (board.edges) {
    const over = pointOnRay(from, target, direction);
    const end = pointOnRay(from, landing, direction);
    if (!over || !end) return false;
    const plane = planeAround(board, from);
    return validateCaptureSegmentOnBoard(boardType, from, over, end, player, plane);
  }

  const attacker = board.getStackAt(from);
  if (!attacker || attacker.controllingPlayer !== player) {
    debugLog(debug, 'Invalid attacker', attacker, player);
    return false;
  }

  const targetStack = board.getStackAt(target);
  if (!targetStack) {
    debugLog(debug, 'No target stack');
    return false;
  }

  // Cap height must be >= target's cap height (Section 10.1)
  if (attacker.capHeight < targetStack.capHeight) {
    debugLog(debug, 'Insufficient cap height', attacker.capHeight, targetStack.capHeight);
    return false;
  }

  // Rule fix: Players can overtake their own stacks
  // (No same-player restriction per rules clarification)

  // Direction: must be straight line along a valid axis.
  const dx = target.x - from.x;
  const dy = target.y - from.y;
  const dz = (target.z || 0) - (from.z || 0);

  if (boardType === 'hexagonal' || boardType === 'hex8') {
    // In cube coordinates, moving along an axis means exactly two
    // coordinates change (the third is implied by x + y + z = 0).
    const coordChanges = [dx !== 0, dy !== 0, dz !== 0].filter(Boolean).length;
    if (coordChanges !== 2) {
      debugLog(debug, 'Invalid hex direction');
      return false;
    }
  } else {
    // Square boards: orthogonal or diagonal only.
    if (dx === 0 && dy === 0) {
      debugLog(debug, 'Zero movement');
      return false;
    }
    if (dx !== 0 && dy !== 0 && Math.abs(dx) !== Math.abs(dy)) {
      debugLog(debug, 'Invalid square direction');
      return false;
    }
  }

  const targetSteps = Math.max(Math.abs(dx), Math.abs(dy), Math.abs(dz));
  const stepX = dx / targetSteps;
  const stepY = dy / targetSteps;
  const stepZ = dz / targetSteps;

  // Path from attacker to target (exclusive) must be clear of stacks
  // and collapsed spaces. Markers are allowed.
  const fromZ = from.z ?? 0;
  for (let i = 1; i < targetSteps; i++) {
    const pos: Position = hex
      ? { x: from.x + stepX * i, y: from.y + stepY * i, z: fromZ + stepZ * i }
      : { x: from.x + stepX * i, y: from.y + stepY * i };
    if (!board.isValidPosition(pos)) {
      debugLog(debug, 'Invalid path pos', pos);
      return false;
    }
    if (board.isCollapsedSpace(pos)) {
      debugLog(debug, 'Path blocked by collapsed', pos);
      return false;
    }
    const stack = board.getStackAt(pos);
    if (stack) {
      debugLog(debug, 'Path blocked by stack', pos);
      return false;
    }
  }

  // Landing must be beyond target in the same direction from `from`.
  const dx2 = landing.x - from.x;
  const dy2 = landing.y - from.y;
  const dz2 = (landing.z || 0) - (from.z || 0);

  // R101 requires one straight ray, including any zero component.
  // A sign check alone admits a bend after jumping the target.
  const landingSteps = Math.max(Math.abs(dx2), Math.abs(dy2), Math.abs(dz2));
  if (
    landingSteps <= targetSteps ||
    dx * landingSteps !== dx2 * targetSteps ||
    dy * landingSteps !== dy2 * targetSteps ||
    dz * landingSteps !== dz2 * targetSteps
  ) {
    debugLog(debug, 'Landing must be beyond target on the same ray');
    return false;
  }

  // Total distance must be at least stack height (Section 10.2).
  // "The capturing stack must move a distance equal to or greater than its height (H)."
  // This allows extended landings beyond the target as long as the path is clear.
  const segmentDistance = calculateDistance(boardType, from, landing);
  if (segmentDistance < attacker.stackHeight) {
    debugLog(
      debug,
      'Distance < stackHeight',
      segmentDistance,
      typeof segmentDistance,
      attacker.stackHeight,
      typeof attacker.stackHeight
    );
    return false;
  }

  // Path from target to landing (exclusive) must also be clear.
  for (let i = targetSteps + 1; i < landingSteps; i++) {
    const pos: Position = hex
      ? { x: from.x + stepX * i, y: from.y + stepY * i, z: fromZ + stepZ * i }
      : { x: from.x + stepX * i, y: from.y + stepY * i };
    if (!board.isValidPosition(pos)) {
      debugLog(debug, 'Invalid landing path pos', pos);
      return false;
    }
    if (board.isCollapsedSpace(pos)) {
      debugLog(debug, 'Landing path blocked by collapsed', pos);
      return false;
    }
    const stack = board.getStackAt(pos);
    if (stack) {
      debugLog(debug, 'Landing path blocked by stack', pos);
      return false;
    }
  }

  // Landing space must be empty (no stack) and not collapsed.
  if (board.isCollapsedSpace(landing)) {
    debugLog(debug, 'Landing is collapsed');
    return false;
  }
  const landingStack = board.getStackAt(landing);
  if (landingStack) {
    debugLog(debug, 'Landing occupied by stack');
    return false;
  }

  // RR-CANON-R091/R101: Landing on any marker (own or opponent) is legal.
  // The marker is removed and the top cap ring is eliminated.
  // Validation allows this; mutation handles the elimination cost.

  return true;
}

/**
 * Shared helper to answer the question: "Does this stack have at least
 * one legal non-capture move or overtaking capture?" for a given board
 * type and minimal board view. This is used by both the backend
 * RuleEngine and the client sandbox to enforce no-dead-placement and
 * forced-elimination semantics while keeping the core logic in one
 * place.
 */
export function hasAnyLegalMoveOrCaptureFromOnBoard(
  boardType: BoardType,
  from: Position,
  player: number,
  board: MovementBoardView,
  options?: {
    /** Optional cap on how far to search for non-capture moves. */
    maxNonCaptureDistance?: number;
    /** Optional cap on how far beyond the target to search for capture landings. */
    maxCaptureLandingDistance?: number;
    /** Do not count moves that end on a marker. */
    sparesMarkers?: boolean;
    /** Enable detailed debug logging for this check */
    debug?: boolean;
  }
): boolean {
  if (board.edges) {
    const plane = planeAround(board, from);
    return hasAnyLegalMoveOrCaptureFromOnBoard(boardType, from, player, plane, options);
  }
  const debug = options?.debug || process.env.RINGRIFT_DEBUG_MOVEMENT === 'true';
  const stack = board.getStackAt(from);
  if (!stack || stack.controllingPlayer !== player) {
    if (debug) {
      debugLog(debug, '[hasAnyLegalMove] No stack or wrong player at', from, 'player:', player);
    }
    return false;
  }

  const isHex = boardType === 'hexagonal' || boardType === 'hex8';
  const fromZ = isHex ? (typeof from.z === 'number' ? from.z : -from.x - from.y) : 0;
  const normalizedFrom: Position = isHex ? { x: from.x, y: from.y, z: fromZ } : from;
  const directions = getMovementDirectionsForBoardType(boardType);

  const defaultMaxNonCapture = options?.maxNonCaptureDistance ?? stack.stackHeight + 5;
  const defaultMaxCaptureLanding = options?.maxCaptureLandingDistance ?? stack.stackHeight + 5;

  if (debug) {
    debugLog(
      debug,
      '[hasAnyLegalMove] Checking stack at',
      positionToString(normalizedFrom),
      'height:',
      stack.stackHeight,
      'boardType:',
      boardType,
      'directions:',
      directions.length,
      'maxDist:',
      defaultMaxNonCapture
    );
  }

  // === Non-capture movement ===
  // Walk each ray incrementally in O(stackHeight): any invalid, collapsed, or
  // stack-occupied cell blocks the entire ray, and the first unobstructed cell
  // at distance >= stackHeight is immediately a legal non-capture landing.
  const maxNonCapture = Math.max(0, defaultMaxNonCapture);
  if (maxNonCapture >= stack.stackHeight) {
    for (const dir of directions) {
      for (let step = 1; step <= stack.stackHeight || options?.sparesMarkers; step++) {
        const target: Position =
          dir.z !== undefined
            ? { x: from.x + dir.x * step, y: from.y + dir.y * step, z: fromZ + dir.z * step }
            : { x: from.x + dir.x * step, y: from.y + dir.y * step };

        if (!board.isValidPosition(target)) {
          break; // Off board in this direction
        }

        if (board.isCollapsedSpace(target)) {
          break; // Cannot move through or into collapsed space
        }

        const cellStack = board.getStackAt(target);
        if (cellStack && cellStack.stackHeight > 0) {
          // Cannot pass through or land on another stack.
          break;
        }

        if (step >= stack.stackHeight) {
          if (options?.sparesMarkers && board.getMarkerOwner?.(target) !== undefined) continue;
          // Empty space or marker at minimum legal distance (RR-CANON-R091/R092).
          if (debug) {
            debugLog(
              debug,
              '[hasAnyLegalMove] FOUND non-capture move from',
              positionToString(normalizedFrom),
              'to',
              positionToString(target),
              'distance:',
              step
            );
          }
          return true;
        }
      }
    }
  }

  // === Capture reachability ===
  const captureView: CaptureSegmentBoardView = {
    isValidPosition: (pos: Position) => board.isValidPosition(pos),
    isCollapsedSpace: (pos: Position) => board.isCollapsedSpace(pos),
    getStackAt: (pos: Position) => board.getStackAt(pos),
    getMarkerOwner: (pos: Position) => board.getMarkerOwner?.(pos),
  };

  for (const dir of directions) {
    let step = 1;
    let targetPos: Position | undefined;

    // Find first stack along this ray that could be a capture target
    while (true) {
      const pos: Position =
        dir.z !== undefined
          ? { x: from.x + dir.x * step, y: from.y + dir.y * step, z: fromZ + dir.z * step }
          : { x: from.x + dir.x * step, y: from.y + dir.y * step };

      if (!board.isValidPosition(pos)) {
        break;
      }

      if (board.isCollapsedSpace(pos)) {
        break;
      }

      const stackAtPos = board.getStackAt(pos);
      if (stackAtPos && stackAtPos.stackHeight > 0) {
        // Rule fix: can overtake own stacks; only capHeight comparison matters.
        if (stack.capHeight >= stackAtPos.capHeight) {
          targetPos = pos;
        }
        break;
      }

      step++;
    }

    if (!targetPos) continue;

    const targetZ = isHex ? (targetPos.z ?? -targetPos.x - targetPos.y) : 0;

    // From the target, search for valid landing positions beyond it.
    for (let landingStep = 1; landingStep <= defaultMaxCaptureLanding; landingStep++) {
      const landing: Position =
        dir.z !== undefined
          ? {
              x: targetPos.x + dir.x * landingStep,
              y: targetPos.y + dir.y * landingStep,
              z: targetZ + dir.z * landingStep,
            }
          : {
              x: targetPos.x + dir.x * landingStep,
              y: targetPos.y + dir.y * landingStep,
            };

      if (!board.isValidPosition(landing)) {
        break;
      }

      if (board.isCollapsedSpace(landing)) {
        break;
      }

      const landingStack = board.getStackAt(landing);
      if (landingStack && landingStack.stackHeight > 0) {
        break;
      }

      // Use the shared capture-segment validator to ensure full
      // consistency with all other capture checks.
      if (
        validateCaptureSegmentOnBoard(
          boardType,
          normalizedFrom,
          targetPos,
          landing,
          player,
          captureView
        )
      ) {
        if (debug) {
          debugLog(
            debug,
            '[hasAnyLegalMove] FOUND capture from',
            positionToString(normalizedFrom),
            'over',
            positionToString(targetPos),
            'to',
            positionToString(landing)
          );
        }
        return true;
      }
    }
  }

  if (debug) {
    debugLog(debug, '[hasAnyLegalMove] NO legal moves found from', positionToString(from));
  }
  return false;
}

/**
 * Compute the canonical S-invariant snapshot for a given GameState.
 *
 * S = M + C + E
 *   M = markers.size
 *   C = collapsedSpaces.size
 *   E = totalRingsEliminated (falling back to the sum of
 *       board.eliminatedRings when needed).
 */
export function computeProgressSnapshot(state: GameState): ProgressSnapshot {
  const markers = state.board.markers.size;
  const collapsed = state.board.collapsedSpaces.size;

  const eliminatedFromBoard = Object.values(state.board.eliminatedRings ?? {}).reduce(
    (sum, value) => sum + value,
    0
  );

  const eliminated =
    (state as GameState & { totalRingsEliminated?: number }).totalRingsEliminated ??
    eliminatedFromBoard;

  const S = markers + collapsed + eliminated;
  return { markers, collapsed, eliminated, S };
}

/**
 * Build a lightweight, order-independent summary of a BoardState. This is
 * primarily used for parity debugging and log output and is kept stable
 * across engines so that backend and sandbox traces can be compared.
 */
export function summarizeBoard(board: BoardState): BoardSummary {
  const stacks: string[] = [];
  for (const [key, stack] of board.stacks.entries()) {
    stacks.push(`${key}:${stack.controllingPlayer}:${stack.stackHeight}:${stack.capHeight}`);
  }
  stacks.sort();

  const markers: string[] = [];
  for (const [key, marker] of board.markers.entries()) {
    markers.push(`${key}:${marker.player}`);
  }
  markers.sort();

  const collapsedSpaces: string[] = [];
  for (const [key, owner] of board.collapsedSpaces.entries()) {
    collapsedSpaces.push(`${key}:${owner}`);
  }
  collapsedSpaces.sort();

  return { stacks, markers, collapsedSpaces };
}

/**
 * Legacy fingerprint of a GameState for reading pre-v2 evidence. A human-readable string
 * representation useful for debugging parity issues between engines.
 *
 * Format: meta#players#stacks#markers#collapsed
 * - meta: currentPlayer:currentPhase:gameStatus
 * - players: sorted pipe-separated player stats (playerNumber:ringsInHand:eliminatedRings:territorySpaces)
 * - stacks: sorted pipe-separated stack info (posKey:controller:height:capHeight)
 * - markers: sorted pipe-separated marker info (posKey:player)
 * - collapsed: sorted pipe-separated collapsed space info (posKey:owner)
 *
 * This format is designed to be identical between TypeScript and Python implementations.
 */
export function legacyFingerprintGameState(state: GameState): string {
  const boardSummary = summarizeBoard(state.board);

  const playersMeta = state.players
    .map((p) => `${p.playerNumber}:${p.ringsInHand}:${p.eliminatedRings}:${p.territorySpaces}`)
    .sort()
    .join('|');

  // Canonicalise terminal status strings so that legacy 'finished'
  // and newer 'completed' values fingerprint identically. This keeps
  // the cross-engine hash stable even when hosts use different but
  // equivalent terminal status labels.
  const canonicalStatus: GameStatus =
    state.gameStatus === 'finished' ? ('completed' as GameStatus) : state.gameStatus;

  // For terminal states, currentPlayer/currentPhase are host-local
  // metadata and not semantically meaningful. Canonicalise them so
  // that engines which differ only in their choice of terminal
  // phase/player still produce identical fingerprints.
  // Note: 'game_over' is the canonical terminal phase as of RR-PARITY-FIX-2024-12.
  const isTerminal = canonicalStatus === 'completed' || canonicalStatus === 'abandoned';
  const metaPlayer = isTerminal ? 0 : state.currentPlayer;
  const metaPhase: GamePhase = isTerminal ? 'game_over' : state.currentPhase;

  // RR-PARITY-FIX-2025-12-21: Include pendingLineRewardElimination in hash
  // to detect ANM divergence between TS and Python. This flag affects
  // hasPhaseLocalInteractiveMove in LINE_PROCESSING phase.
  const pendingLine = state.pendingLineRewardElimination ? '1' : '0';

  let meta = `${metaPlayer}:${metaPhase}:${canonicalStatus}:${pendingLine}`;
  if (state.rulesOptions?.turnProtocol === 'explicit-v2') {
    meta +=
      ':v2:' +
      (state.lpsRoundsRequired ?? state.rulesOptions.lpsRoundsRequired ?? 3) +
      ':' +
      (state.turnEvidence ?? []).map((row) => row.join(',')).join('/');
    if (state.rulesOptions.departureProtocol === 'r185-v1') {
      meta +=
        ':r185:' +
        state.moveHistory
          .filter((m) => m.type === 'resign' || m.type === 'timeout')
          .map((m) => m.player + '-' + m.type)
          .join(',');
    }
  } else if (playsOnAfterDeparture(state)) {
    // Who left decides who can still win, and nothing on the board shows it.
    const left = state.moveHistory.filter((m) => isDeparture(m.type));
    if (left.length) meta += ':left:' + left.map((m) => m.player + '-' + m.type).join(',');
  }
  if (state.rulesOptions?.scoring && state.turnPoints) {
    const { points, ringsAtTurnStart, stackAtTurnStart } = state.turnPoints;
    meta += `:${state.rulesOptions.scoring}:${points.join(',')}:${ringsAtTurnStart}`;
    if (stackAtTurnStart !== undefined) meta += `:stack-${stackAtTurnStart}`;
  }
  if (state.realMoves) {
    const { idle, solo, soloTurns, turn } = state.realMoves;
    meta += `:real:${idle.join(',')}:${solo}:${soloTurns}:${turn ?? ''}`;
  }

  if (state.board.edges) meta += `:edges-${state.board.territoryJoins ?? 'sides'}`;
  if (state.board.leftRings) meta += `:left-${[...state.board.leftRings].sort().join(',')}`;

  return [
    meta,
    playersMeta,
    boardSummary.stacks.join('|'),
    boardSummary.markers.join('|'),
    boardSummary.collapsedSpaces.join('|'),
  ].join('#');
}

/** Include the ordered stack contents in TS (top-first) order in both engines.
 * A buried ring can change the next capture or a recovery decision even when
 * the controller, height and cap agree. Ignore inactive host-local cursors.
 */
export function fingerprintGameState(state: GameState): string {
  const active = state.gameStatus === 'active';
  const required =
    active && state.currentPhase === 'movement' ? (state.mustMoveFromStackKey ?? '-') : '-';
  const chain =
    active && state.currentPhase === 'chain_capture' && state.chainCapturePosition
      ? positionToString(state.chainCapturePosition)
      : '-';
  const ordered = Array.from(
    state.board.stacks,
    ([key, stack]) => key + '=' + stack.rings.join(',')
  )
    .sort()
    .join('|');
  return [
    legacyFingerprintGameState(state),
    ['rings-v2', state.boardType, state.winner ?? 0, required, chain].join(':'),
    ordered,
  ].join('#');
}

/** Historical API name. This compact 16-hex parity key uses simpleHash, not SHA-256. */
export function hashGameStateSHA256(state: GameState): string {
  return simpleHash(fingerprintGameState(state));
}

/** Read old checkpoints only with an independent comparison of the recorded board. */
export function legacyCheckpointHash(state: GameState): string {
  return simpleHash(legacyFingerprintGameState(state));
}

/**
 * Simple string hash function that produces consistent results across
 * environments and matches Python's _simple_hash implementation in
 * app/db/game_replay.py.
 *
 * Note: This is NOT cryptographically secure - only for parity comparison.
 */
function simpleHash(str: string): string {
  let h1 = 0xdeadbeef | 0;
  let h2 = 0x41c6ce57 | 0;

  for (let i = 0; i < str.length; i += 1) {
    const ch = str.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761) | 0;
    h2 = Math.imul(h2 ^ ch, 1597334677) | 0;
  }

  h1 = (Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909)) | 0;
  h2 = (Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909)) | 0;

  // Combine into 16 hex chars without relying on 53-bit double precision.
  const hi = h2 >>> 0;
  const lo = h1 >>> 0;
  const hiHex = hi.toString(16).padStart(8, '0');
  const loHex = lo.toString(16).padStart(8, '0');
  return (hiHex + loHex).slice(0, 16);
}

/**
 * Legacy hash function - returns the readable fingerprint string.
 * @deprecated Use fingerprintGameState for readable output or hashGameStateSHA256 for compact comparison.
 */
export function hashGameState(state: GameState): string {
  return fingerprintGameState(state);
}

export interface MarkerPathHelpers {
  setMarker(position: Position, playerNumber: number, board: BoardState): void;
  collapseMarker(position: Position, playerNumber: number, board: BoardState): void;
  flipMarker(position: Position, playerNumber: number, board: BoardState): void;
}

/**
 * Apply marker effects for a move or capture segment from `from` to `to` on
 * the given board, using the provided helper callbacks.
 *
 * By default this mirrors the backend movement behaviour:
 *   - Leave a marker on the true departure space.
 *   - Process intermediate markers (collapse/flip).
 *   - Remove a same-colour marker on the landing space.
 *
 * Callers that need finer-grained control (e.g. capture segments that want
 * to avoid placing a departure marker on an intermediate stack such as the
 * capture target) can pass options to disable the departure marker while
 * still reusing the intermediate/landing semantics.
 */
export function applyMarkerEffectsAlongPathOnBoard(
  board: BoardState,
  from: Position,
  to: Position,
  playerNumber: number,
  helpers: MarkerPathHelpers,
  options?: { leaveDepartureMarker?: boolean; direction?: Position | undefined }
): void {
  const path = getPathOnBoard(board, from, to, options?.direction);
  if (path.length === 0) return;

  const leaveDepartureMarker = options?.leaveDepartureMarker !== false;

  // Leave a marker on the departure space if it isn't already collapsed.
  if (
    leaveDepartureMarker &&
    !board.collapsedSpaces.has(storedKey(board.collapsedSpaces, from, board.type))
  ) {
    const existing = board.markers.get(storedKey(board.markers, from, board.type));
    if (!existing) {
      helpers.setMarker(from, playerNumber, board);
    }
  }

  // Process intermediate positions (excluding endpoints)
  for (let i = 1; i < path.length - 1; i++) {
    const pos = storedPosition(board.markers, path[i], board.type);
    if (board.collapsedSpaces.has(storedKey(board.collapsedSpaces, pos, board.type))) {
      continue;
    }
    const marker = board.markers.get(positionToString(pos));
    if (!marker) {
      continue;
    }
    if (marker.player === playerNumber) {
      // Own marker collapses to territory
      helpers.collapseMarker(pos, playerNumber, board);
    } else {
      // Opponent marker flips to mover's color
      helpers.flipMarker(pos, playerNumber, board);
    }
  }

  // Landing: remove own marker if present
  const landingKey = storedKey(board.markers, to, board.type);
  const landingMarker = board.markers.get(landingKey);
  if (landingMarker && landingMarker.player === playerNumber) {
    board.markers.delete(landingKey);
  }
}
