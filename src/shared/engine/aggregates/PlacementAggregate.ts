/**
 * ═══════════════════════════════════════════════════════════════════════════
 * PlacementAggregate - Consolidated Ring Placement Domain
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * This aggregate consolidates all ring placement validation, mutation, and
 * enumeration logic from:
 *
 * - validators/PlacementValidator.ts
 * - mutators/PlacementMutator.ts
 * - placementHelpers.ts
 *
 * Rule Reference: Section 4.1 - Ring Placement
 *
 * Design principles:
 * - Pure functions: No side effects, return new state
 * - Type safety: Full TypeScript typing
 * - Backward compatibility: Source files continue to export their functions
 */

import type { GameState, BoardState, Position, Move, BoardType } from '../../types/game';
import { BOARD_CONFIGS, positionToString } from '../../types/game';

import type { ValidationResult, PlaceRingAction, SkipPlacementAction } from '../types';

import {
  hasAnyLegalMoveOrCaptureFromOnBoard,
  MovementBoardView,
  countRingsOnBoardForPlayer,
  calculateCapHeight,
} from '../core';

import { isEligibleForRecovery } from '../playerStateHelpers';

import { hasBoardCoordinates, isValidPosition } from '../validators/utils';

// ═══════════════════════════════════════════════════════════════════════════
// Types
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Context required to validate a prospective ring placement independently of
 * any particular engine/GameState host.
 */
export interface PlacementContext {
  /** Logical board type ('square8' | 'square19' | 'hexagonal'). */
  boardType: BoardType;
  /** Numeric player index performing the placement. */
  player: number;
  /** Rings the player currently has in hand (unplaced). */
  ringsInHand: number;
  /** Per-player cap for total rings that may ever be placed on the board. */
  ringsPerPlayerCap: number;
  /**
   * Optional optimisation: precomputed total number of this player's rings
   * currently on the board, counting all rings of their colour in every
   * stack (regardless of which player controls those stacks).
   * When omitted, the validator computes this from the board.
   */
  ringsOnBoard?: number;
  /**
   * Optional optimisation: precomputed global capacity remaining for the
   * player (min(ringsPerPlayerCap - ringsOnBoard, ringsInHand)). When
   * provided, the validator trusts this value and avoids recomputing it.
   */
  maxAvailableGlobal?: number;
}

/**
 * Result of validating a placement at a specific cell with an optional
 * requested placement count.
 */
export interface PlacementValidationResult {
  valid: boolean;
  /**
   * Maximum number of rings that may be placed at `to` in a single action
   * given the current board occupancy and global capacity constraints.
   * When validation fails due to count, this still reports the legal cap.
   */
  maxPlacementCount?: number;
  /** Optional human-readable explanation for invalid placements. */
  reason?: string;
  /** Optional machine-readable error code. */
  code?: string;
}

/**
 * Result of applying a canonical `place_ring` move.
 */
export interface PlacementApplicationOutcome {
  /**
   * Next GameState after applying the placement, including:
   *
   * - updated board stacks/markers in accordance with applyPlacementOnBoard,
   * - decremented `ringsInHand` for the acting player, and
   * - updated `lastMoveAt` and `moveHistory` (when hosts choose to record
   *   the move here rather than in a higher-level GameEngine wrapper).
   */
  nextState: GameState;

  /**
   * Number of rings actually placed as part of this move. This will usually
   * equal `move.placementCount ?? 1` but is modelled explicitly so callers
   * can distinguish between:
   *
   * - requested count (from the wire payload), and
   * - effective count (clamped by supply / per-cell caps).
   */
  appliedCount: number;
}

/**
 * Result of evaluating whether the active player is allowed to perform a
 * `skip_placement` decision in the current state.
 */
export interface SkipPlacementEligibilityResult {
  /**
   * True when a `skip_placement` move is legal for the specified player in
   * the current state; false otherwise.
   */
  eligible: boolean;
  /**
   * Optional human-readable explanation for why skip is disallowed. Provided
   * only when `eligible === false`.
   */
  reason?: string;
  /**
   * Optional machine-readable code describing the reason.
   */
  code?: string;
}

// ═══════════════════════════════════════════════════════════════════════════
// Internal Helpers
// ═══════════════════════════════════════════════════════════════════════════

function computeRingsOnBoardForPlayer(board: BoardState, player: number): number {
  return countRingsOnBoardForPlayer(board, player);
}

// ═══════════════════════════════════════════════════════════════════════════
// Validation Functions
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Canonical, host-agnostic validator for ring placement on a concrete board.
 *
 * Responsibilities:
 * - Enforce board geometry / collapsed-space / marker-stack exclusivity.
 * - Enforce per-player ring cap and ringsInHand supply.
 * - Enforce single-ring vs multi-ring placement rules:
 *   - Existing stacks: at most 1 ring per action.
 *   - Empty cells: up to 3 rings per action (subject to capacity).
 * - Enforce no-dead-placement via hasAnyLegalMoveOrCaptureFromOnBoard.
 *
 * This helper does not know about phases or turn order; callers are
 * responsible for ensuring it is only used during ring_placement and for
 * the active player.
 */
export function validatePlacementOnBoard(
  board: BoardState,
  to: Position,
  requestedCount: number,
  ctx: PlacementContext
): PlacementValidationResult {
  // Basic supply check
  if (ctx.ringsInHand <= 0) {
    return {
      valid: false,
      reason: 'No rings in hand to place',
      code: 'INSUFFICIENT_RINGS',
      maxPlacementCount: 0,
    };
  }

  // Position validity
  if (!isValidPosition(to, ctx.boardType, board.size)) {
    return {
      valid: false,
      reason: 'Position off board',
      code: 'INVALID_POSITION',
      maxPlacementCount: 0,
    };
  }

  const posKey = positionToString(to);

  // Collapsed territory spaces are never legal for placement.
  if (board.collapsedSpaces.has(posKey)) {
    return {
      valid: false,
      reason: 'Cannot place on collapsed space',
      code: 'COLLAPSED_SPACE',
      maxPlacementCount: 0,
    };
  }

  // Stack/marker exclusivity: never allow placement onto an existing marker.
  if (board.markers.has(posKey)) {
    return {
      valid: false,
      reason: 'Cannot place on a marker',
      code: 'MARKER_BLOCKED',
      maxPlacementCount: 0,
    };
  }

  const existingStack = board.stacks.get(posKey);
  const isOccupied = !!(existingStack && existingStack.rings.length > 0);

  const ringsOnBoard =
    ctx.ringsOnBoard !== undefined
      ? ctx.ringsOnBoard
      : computeRingsOnBoardForPlayer(board, ctx.player);

  const remainingByCap = ctx.ringsPerPlayerCap - ringsOnBoard;
  const remainingBySupply = ctx.ringsInHand;
  const maxAvailableGlobal =
    ctx.maxAvailableGlobal !== undefined
      ? ctx.maxAvailableGlobal
      : Math.min(remainingByCap, remainingBySupply);

  if (maxAvailableGlobal <= 0) {
    return {
      valid: false,
      reason: 'No rings available to place (cap reached or no rings in hand)',
      code: 'NO_RINGS_AVAILABLE',
      maxPlacementCount: 0,
    };
  }

  const perCellCap = isOccupied ? 1 : 3;
  const maxPlacementCount = Math.min(perCellCap, maxAvailableGlobal);

  if (maxPlacementCount <= 0) {
    return {
      valid: false,
      reason: 'No rings available to place at this position',
      code: 'NO_RINGS_AVAILABLE',
      maxPlacementCount: 0,
    };
  }

  const count = requestedCount;
  if (!Number.isInteger(count) || count < 1 || count > maxPlacementCount) {
    return {
      valid: false,
      reason: isOccupied
        ? 'Can only place 1 ring on an existing stack'
        : 'Must place between 1 and 3 rings on an empty space',
      code: 'INVALID_COUNT',
      maxPlacementCount,
    };
  }

  // --- No-dead-placement: resulting stack must have at least one legal move/capture.

  const hypotheticalStack = existingStack
    ? {
        controllingPlayer: ctx.player,
        stackHeight: existingStack.stackHeight + count,
        capHeight:
          existingStack.controllingPlayer === ctx.player ? existingStack.capHeight + count : count,
      }
    : {
        controllingPlayer: ctx.player,
        stackHeight: count,
        capHeight: count,
      };

  const movementView: MovementBoardView = {
    edges: board.edges,
    isValidPosition: (pos: Position) => isValidPosition(pos, ctx.boardType, board.size),
    isCollapsedSpace: (pos: Position) => board.collapsedSpaces.has(positionToString(pos)),
    getStackAt: (pos: Position) => {
      const key = positionToString(pos);
      if (key === posKey) {
        return hypotheticalStack;
      }
      const stack = board.stacks.get(key);
      if (!stack) return undefined;
      return {
        controllingPlayer: stack.controllingPlayer,
        capHeight: stack.capHeight,
        stackHeight: stack.stackHeight,
      };
    },
    getMarkerOwner: (pos: Position) => {
      const marker = board.markers.get(positionToString(pos));
      return marker?.player;
    },
  };

  const hasLegalMove = hasAnyLegalMoveOrCaptureFromOnBoard(
    ctx.boardType,
    to,
    ctx.player,
    movementView
  );

  if (!hasLegalMove) {
    return {
      valid: false,
      reason: 'Placement would result in a stack with no legal moves or captures',
      code: 'NO_LEGAL_MOVES',
      maxPlacementCount,
    };
  }

  return { valid: true, maxPlacementCount };
}

/**
 * GameEngine-facing placement validator. This is a thin wrapper around the
 * board-level validatePlacementOnBoard helper that adds phase/turn checks
 * and maps errors into the shared ValidationResult shape.
 */
export function validatePlacement(state: GameState, action: PlaceRingAction): ValidationResult {
  // 1. Phase check
  if (state.currentPhase !== 'ring_placement') {
    return { valid: false, reason: 'Not in ring placement phase', code: 'INVALID_PHASE' };
  }

  // 2. Turn check
  if (action.playerId !== state.currentPlayer) {
    return { valid: false, reason: 'Not your turn', code: 'NOT_YOUR_TURN' };
  }

  const player = state.players.find((p) => p.playerNumber === action.playerId);
  if (!player) {
    return { valid: false, reason: 'Player not found', code: 'PLAYER_NOT_FOUND' };
  }

  if (!hasBoardCoordinates(action.position, state.board.type)) {
    return { valid: false, reason: 'Invalid placement coordinates', code: 'INVALID_POSITION' };
  }
  if (!Number.isInteger(action.count) || action.count <= 0) {
    return { valid: false, reason: 'Must place at least 1 ring', code: 'INVALID_COUNT' };
  }

  if (player.ringsInHand <= 0 || player.ringsInHand < action.count) {
    return {
      valid: false,
      reason: 'Not enough rings in hand',
      code: 'INSUFFICIENT_RINGS',
    };
  }

  const boardType = state.board.type;
  const boardConfig = BOARD_CONFIGS[boardType];
  const ringsPerPlayerCap = state.rulesOptions?.ringsPerPlayer ?? boardConfig.ringsPerPlayer;

  const ctx: PlacementContext = {
    boardType,
    player: action.playerId,
    ringsInHand: player.ringsInHand,
    ringsPerPlayerCap,
  };

  const result = validatePlacementOnBoard(state.board, action.position, action.count, ctx);

  if (!result.valid) {
    return {
      valid: false,
      reason: result.reason ?? 'Invalid placement',
      code: result.code ?? 'INVALID_PLACEMENT',
    };
  }

  return { valid: true };
}

/**
 * Validate a SKIP_PLACEMENT action for the shared GameEngine.
 */
export function validateSkipPlacement(
  state: GameState,
  action: SkipPlacementAction
): ValidationResult {
  // 1. Phase check
  if (state.currentPhase !== 'ring_placement') {
    return { valid: false, reason: 'Not in ring placement phase', code: 'INVALID_PHASE' };
  }

  // 2. Turn check
  if (action.playerId !== state.currentPlayer) {
    return { valid: false, reason: 'Not your turn', code: 'NOT_YOUR_TURN' };
  }

  const player = state.players.find((p) => p.playerNumber === action.playerId);
  if (!player) {
    return { valid: false, reason: 'Player not found', code: 'PLAYER_NOT_FOUND' };
  }

  // 3. Supply: skip_placement is only valid when the player still holds rings.
  if (player.ringsInHand <= 0) {
    return {
      valid: false,
      reason: 'Cannot skip placement with no rings in hand; use no_placement_action',
      code: 'NO_RINGS_IN_HAND',
    };
  }

  // R075: skip_placement needs at least one legal placement to decline.
  if (enumeratePlacementOptions(state, action.playerId).length === 0) {
    return {
      valid: false,
      reason: 'Cannot skip placement when no legal placement exists; use no_placement_action',
      code: 'NO_LEGAL_PLACEMENT',
    };
  }

  const boardView: MovementBoardView = {
    edges: state.board.edges,
    isValidPosition: (pos: Position) => isValidPosition(pos, state.board.type, state.board.size),
    isCollapsedSpace: (pos: Position) => state.board.collapsedSpaces.has(positionToString(pos)),
    getStackAt: (pos: Position) => {
      const key = positionToString(pos);
      const stack = state.board.stacks.get(key);
      if (!stack) return undefined;
      return {
        controllingPlayer: stack.controllingPlayer,
        capHeight: stack.capHeight,
        stackHeight: stack.stackHeight,
      };
    },
    getMarkerOwner: (pos: Position) => {
      const marker = state.board.markers.get(positionToString(pos));
      return marker?.player;
    },
  };

  let hasControlledStack = false;
  let hasLegalActionFromStack = false;

  for (const stack of state.board.stacks.values()) {
    if (stack.controllingPlayer !== action.playerId || stack.stackHeight <= 0) {
      continue;
    }
    hasControlledStack = true;

    if (
      hasAnyLegalMoveOrCaptureFromOnBoard(
        state.board.type,
        stack.position,
        action.playerId,
        boardView
      )
    ) {
      hasLegalActionFromStack = true;
      break;
    }
  }

  if (!hasControlledStack) {
    // RR-CANON-R201/RR-CANON-R110: Recovery eligibility is independent of rings
    // in hand. A recovery-eligible player (no stacks, marker(s), buried ring)
    // may voluntarily record skip_placement to reach movement and attempt a
    // recovery slide.
    if (isEligibleForRecovery(state, action.playerId)) {
      return { valid: true };
    }
    return {
      valid: false,
      reason: 'Cannot skip placement when you control no stacks on the board',
      code: 'NO_CONTROLLED_STACKS',
    };
  }

  if (!hasLegalActionFromStack) {
    return {
      valid: false,
      reason: 'Cannot skip placement when no legal moves or captures are available',
      code: 'NO_LEGAL_ACTIONS',
    };
  }

  return { valid: true };
}

// ═══════════════════════════════════════════════════════════════════════════
// Query / Enumeration Functions
// ═══════════════════════════════════════════════════════════════════════════

/**
 * A cell where the player may place, with the smallest legal ring count.
 * The count is above 1 when only a taller placement is legal there (for
 * example when only a cap of 2 or 3 can make the capture that keeps the
 * new stack from being dead).
 */
export interface PlacementOption {
  position: Position;
  minCount: number;
  /** A larger count can unlock a capture or prevent a simple move. */
  counts: number[];
}

/**
 * Enumerate every cell where some placement is legal for a player: 1 ring on
 * an existing stack, 1 to 3 rings on an empty cell (within supply and cap).
 * Checking only 1 ring missed cells where only 2 or 3 rings are legal, so
 * hosts offered no placement there and last-player-standing could count a
 * player as unable to place.
 */
export function enumeratePlacementOptions(state: GameState, player: number): PlacementOption[] {
  const playerObj = state.players.find((p) => p.playerNumber === player);
  if (!playerObj) return [];

  if (playerObj.ringsInHand <= 0) return [];

  const boardType = state.board.type;
  const boardConfig = BOARD_CONFIGS[boardType];
  const board = state.board;
  const ringsPerPlayerCap = state.rulesOptions?.ringsPerPlayer ?? boardConfig.ringsPerPlayer;

  const ctx: PlacementContext = {
    boardType,
    player,
    ringsInHand: playerObj.ringsInHand,
    ringsPerPlayerCap,
    ringsOnBoard: computeRingsOnBoardForPlayer(board, player),
  };

  // Pre-compute maxAvailableGlobal for efficiency
  const remainingByCap = ctx.ringsPerPlayerCap - (ctx.ringsOnBoard ?? 0);
  const maxAvailableGlobal = Math.min(remainingByCap, ctx.ringsInHand);
  ctx.maxAvailableGlobal = maxAvailableGlobal;

  if (maxAvailableGlobal <= 0) return [];

  const options: PlacementOption[] = [];
  const size = board.size;

  const consider = (pos: Position): void => {
    const stack = board.stacks.get(positionToString(pos));
    const perCellCap = stack && stack.rings.length > 0 ? 1 : 3;
    const maxCount = Math.min(perCellCap, maxAvailableGlobal);
    const counts: number[] = [];
    for (let count = 1; count <= maxCount; count++) {
      if (validatePlacementOnBoard(board, pos, count, ctx).valid) {
        counts.push(count);
      }
    }
    if (counts.length) options.push({ position: pos, minCount: counts[0], counts });
  };

  // Different iteration for hexagonal vs square boards
  if (boardType === 'hexagonal' || boardType === 'hex8') {
    // boardSize is the bounding box (2*radius + 1). Radius = (size - 1) / 2.
    const radius = (size - 1) / 2;
    for (let q = -radius; q <= radius; q++) {
      const r1 = Math.max(-radius, -q - radius);
      const r2 = Math.min(radius, -q + radius);
      for (let r = r1; r <= r2; r++) {
        consider({ x: q, y: r, z: -q - r });
      }
    }
  } else {
    // Square boards use simple x,y grid
    for (let x = 0; x < size; x++) {
      for (let y = 0; y < size; y++) {
        consider({ x, y });
      }
    }
  }

  return options;
}

/**
 * True when `enumeratePlacementOptions(state, player)` would return at least
 * one option. Uses the same setup, iteration order and per-cell validity test
 * as the enumerator but stops at the first valid (cell, count).
 */
export function hasAnyPlacementOption(state: GameState, player: number): boolean {
  const playerObj = state.players.find((p) => p.playerNumber === player);
  if (!playerObj) return false;

  if (playerObj.ringsInHand <= 0) return false;

  const boardType = state.board.type;
  const boardConfig = BOARD_CONFIGS[boardType];
  const board = state.board;
  const ringsPerPlayerCap = state.rulesOptions?.ringsPerPlayer ?? boardConfig.ringsPerPlayer;

  const ctx: PlacementContext = {
    boardType,
    player,
    ringsInHand: playerObj.ringsInHand,
    ringsPerPlayerCap,
    ringsOnBoard: computeRingsOnBoardForPlayer(board, player),
  };

  const remainingByCap = ctx.ringsPerPlayerCap - (ctx.ringsOnBoard ?? 0);
  const maxAvailableGlobal = Math.min(remainingByCap, ctx.ringsInHand);
  ctx.maxAvailableGlobal = maxAvailableGlobal;

  if (maxAvailableGlobal <= 0) return false;

  const size = board.size;

  const cellHasOption = (pos: Position): boolean => {
    const stack = board.stacks.get(positionToString(pos));
    const perCellCap = stack && stack.rings.length > 0 ? 1 : 3;
    const maxCount = Math.min(perCellCap, maxAvailableGlobal);
    for (let count = 1; count <= maxCount; count++) {
      if (validatePlacementOnBoard(board, pos, count, ctx).valid) {
        return true;
      }
    }
    return false;
  };

  if (boardType === 'hexagonal' || boardType === 'hex8') {
    const radius = (size - 1) / 2;
    for (let q = -radius; q <= radius; q++) {
      const r1 = Math.max(-radius, -q - radius);
      const r2 = Math.min(radius, -q + radius);
      for (let r = r1; r <= r2; r++) {
        if (cellHasOption({ x: q, y: r, z: -q - r })) return true;
      }
    }
  } else {
    for (let x = 0; x < size; x++) {
      for (let y = 0; y < size; y++) {
        if (cellHasOption({ x, y })) return true;
      }
    }
  }

  return false;
}

/**
 * Enumerate all cells where some placement (1-3 rings) is legal for a player.
 */
export function enumeratePlacementPositions(state: GameState, player: number): Position[] {
  return enumeratePlacementOptions(state, player).map((o) => o.position);
}

/**
 * Replay-only compatibility (RR-CANON-R075, user decision 21 Dec 2026).
 *
 * Records made before R075 was tightened wrote `skip_placement` where the
 * player held rings but had no legal placement; the canonical record is now
 * `no_placement_action`. Both are board-neutral and advance to movement for
 * the same player, so replay paths accept the old record and apply it exactly
 * like `no_placement_action`. Live play must not use this: there the skip is
 * refused by evaluateSkipPlacementEligibility.
 */
export function isLegacyBlockedSkipPlacement(state: GameState, move: Move): boolean {
  if (move.type !== 'skip_placement' || state.currentPhase !== 'ring_placement') return false;
  if (move.player !== state.currentPlayer) return false;
  const player = state.players.find((p) => p.playerNumber === move.player);
  if (!player || player.ringsInHand <= 0) return false;
  if (enumeratePlacementOptions(state, move.player).length > 0) return false;
  // Only a skip the pre-R075 rules accepted (a stack with a legal move or
  // capture, or recovery eligibility). Mirrors Python _is_legacy_blocked_skip.
  return evaluateSkipPlacementEligibility(state, move.player, { requireLegalPlacement: false })
    .eligible;
}

/**
 * Evaluate whether skip placement is legal for the specified player.
 */
export function evaluateSkipPlacementEligibility(
  state: GameState,
  player: number,
  options?: { requireLegalPlacement?: boolean }
): SkipPlacementEligibilityResult {
  // Phase check
  if (state.currentPhase !== 'ring_placement') {
    return {
      eligible: false,
      reason: 'Not in ring placement phase',
      code: 'INVALID_PHASE',
    };
  }

  // Turn check
  if (player !== state.currentPlayer) {
    return {
      eligible: false,
      reason: 'Not your turn',
      code: 'NOT_YOUR_TURN',
    };
  }

  const playerObj = state.players.find((p) => p.playerNumber === player);
  if (!playerObj) {
    return {
      eligible: false,
      reason: 'Player not found',
      code: 'PLAYER_NOT_FOUND',
    };
  }

  // Per canonical rules: when a player has zero rings in hand, they cannot
  // voluntarily skip placement. The only legal bookkeeping move in that
  // situation is `no_placement_action` (forced no-op).
  if (playerObj.ringsInHand <= 0) {
    return {
      eligible: false,
      reason: 'Cannot skip placement with no rings in hand',
      code: 'NO_RINGS_IN_HAND',
    };
  }

  // R075: skip_placement records a declined choice, so at least one legal
  // placement must exist. With rings in hand but no legal placement the only
  // legal record is no_placement_action.
  if (
    (options?.requireLegalPlacement ?? true) &&
    enumeratePlacementOptions(state, player).length === 0
  ) {
    return {
      eligible: false,
      reason: 'Cannot skip placement when no legal placement exists; use no_placement_action',
      code: 'NO_LEGAL_PLACEMENT',
    };
  }

  const boardView: MovementBoardView = {
    edges: state.board.edges,
    isValidPosition: (pos: Position) => isValidPosition(pos, state.board.type, state.board.size),
    isCollapsedSpace: (pos: Position) => state.board.collapsedSpaces.has(positionToString(pos)),
    getStackAt: (pos: Position) => {
      const key = positionToString(pos);
      const stack = state.board.stacks.get(key);
      if (!stack) return undefined;
      return {
        controllingPlayer: stack.controllingPlayer,
        capHeight: stack.capHeight,
        stackHeight: stack.stackHeight,
      };
    },
    getMarkerOwner: (pos: Position) => {
      const marker = state.board.markers.get(positionToString(pos));
      return marker?.player;
    },
  };

  let hasControlledStack = false;
  let hasLegalActionFromStack = false;

  for (const stack of state.board.stacks.values()) {
    if (stack.controllingPlayer !== player || stack.stackHeight <= 0) {
      continue;
    }
    hasControlledStack = true;

    if (hasAnyLegalMoveOrCaptureFromOnBoard(state.board.type, stack.position, player, boardView)) {
      hasLegalActionFromStack = true;
      break;
    }
  }

  if (!hasControlledStack) {
    if (isEligibleForRecovery(state, player)) {
      return { eligible: true };
    }
    return {
      eligible: false,
      reason: 'Cannot skip placement when you control no stacks on the board',
      code: 'NO_CONTROLLED_STACKS',
    };
  }

  if (!hasLegalActionFromStack) {
    return {
      eligible: false,
      reason: 'Cannot skip placement when no legal moves or captures are available',
      code: 'NO_LEGAL_ACTIONS',
    };
  }

  return { eligible: true };
}

// ═══════════════════════════════════════════════════════════════════════════
// Mutation Functions
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Apply placement mutation to board only.
 *
 * Canonical board-level placement mutator used by both the shared GameEngine
 * and client/server hosts. This applies a placement for `playerId` at
 * `position` and returns a new BoardState with:
 *
 * - stack/marker exclusivity enforced (any marker at the destination is
 *   cleared before writing the stack),
 * - new rings added on top of the stack (front of the `rings` array),
 * - capHeight / stackHeight / controllingPlayer recomputed from the
 *   resulting ring sequence.
 */
export function applyPlacementOnBoard(
  board: BoardState,
  position: Position,
  playerId: number,
  count: number
): BoardState {
  const effectiveCount = Math.max(1, count);

  const newBoard: BoardState = {
    ...board,
    stacks: new Map(board.stacks),
    markers: new Map(board.markers),
  };

  const posKey = positionToString(position);

  // Maintain stack/marker exclusivity
  newBoard.markers.delete(posKey);

  const existingStack = newBoard.stacks.get(posKey);
  const placementRings = new Array(effectiveCount).fill(playerId);

  if (existingStack && existingStack.rings.length > 0) {
    const rings = [...placementRings, ...existingStack.rings];
    newBoard.stacks.set(posKey, {
      ...existingStack,
      rings,
      stackHeight: rings.length,
      capHeight: calculateCapHeight(rings),
      controllingPlayer: rings[0],
    });
  } else {
    const rings = placementRings;
    newBoard.stacks.set(posKey, {
      position,
      rings,
      stackHeight: rings.length,
      capHeight: calculateCapHeight(rings),
      controllingPlayer: rings[0],
    });
  }

  return newBoard;
}

/**
 * Apply placement mutation to full GameState.
 *
 * GameEngine-level placement mutator. This is a thin wrapper around
 * applyPlacementOnBoard that is responsible for updating player
 * ringsInHand and bookkeeping fields on GameState.
 */
export function mutatePlacement(state: GameState, action: PlaceRingAction): GameState {
  const players = state.players.map((p) => ({ ...p }));
  const player = players.find((p) => p.playerNumber === action.playerId);

  if (!player) {
    throw new Error('PlacementMutator: Player not found');
  }

  const toSpend = Math.min(action.count, player.ringsInHand);
  if (toSpend <= 0) {
    return state;
  }
  player.ringsInHand -= toSpend;

  const updatedBoard = applyPlacementOnBoard(
    state.board as BoardState,
    action.position,
    action.playerId,
    toSpend
  );

  // Defensive invariant: a ring placement must never "un-collapse" existing
  // territory. Collapsed spaces represent persistent territory control and
  // are only released via explicit territory-processing decisions. If the
  // board-level placement mutator ever produces a board with fewer collapsed
  // spaces than the input, preserve the original collapsedSpaces map.
  if (updatedBoard.collapsedSpaces.size < state.board.collapsedSpaces.size) {
    updatedBoard.collapsedSpaces = new Map(state.board.collapsedSpaces);
  }

  const newState: GameState & { totalRingsInPlay: number; lastMoveAt: Date } = {
    ...(state as GameState & { totalRingsInPlay: number; lastMoveAt: Date }),
    board: updatedBoard,
    players,
    moveHistory: [...state.moveHistory],
    lastMoveAt: new Date(),
  };

  return newState;
}

/**
 * Apply placement via Move representation.
 *
 * This helper assumes the move has already been validated by the shared
 * placement validators or an equivalent rules layer.
 */
export function applyPlacementMove(state: GameState, move: Move): PlacementApplicationOutcome {
  if (move.type !== 'place_ring') {
    throw new Error(`applyPlacementMove: Expected 'place_ring' move, got '${move.type}'`);
  }

  const playerObj = state.players.find((p) => p.playerNumber === move.player);
  if (!playerObj) {
    throw new Error('applyPlacementMove: Player not found');
  }

  const requestedCount = move.placementCount ?? 1;
  const effectiveCount = Math.min(requestedCount, playerObj.ringsInHand);

  if (effectiveCount <= 0) {
    // No rings to place - return state unchanged with zero applied
    return {
      nextState: state,
      appliedCount: 0,
    };
  }

  // Create action for the mutatePlacement call
  const action: PlaceRingAction = {
    type: 'PLACE_RING',
    playerId: move.player,
    position: move.to,
    count: effectiveCount,
  };

  const nextState = mutatePlacement(state, action);

  return {
    nextState,
    appliedCount: effectiveCount,
  };
}
