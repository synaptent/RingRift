/**
 * ===============================================================================
 * RecoveryAggregate - Recovery Action Domain
 * ===============================================================================
 *
 * This aggregate handles recovery action validation, enumeration, and mutation
 * for temporarily eliminated players who can slide a marker to complete a line.
 *
 * Rule Reference: RR-CANON-R110–R115 (Recovery Action)
 *
 * Key Rules:
 * - RR-CANON-R110: Recovery eligibility (no stacks, has markers, has buried rings; independent of rings in hand)
 * - RR-CANON-R111: Marker slide adjacency (Moore for square, hex-adjacency for hex)
 * - RR-CANON-R112: Line requirement (at least lineLength markers), overlength allowed with Option 1/2
 * - RR-CANON-R113: Buried ring extraction cost:
 *   - Option 1 (collapse all): 1 buried ring extraction
 *   - Option 2 (collapse lineLength, overlength only): 0 (free)
 *   **Note:** Recovery moves use buried ring extraction, NOT stack cap elimination.
 *   This is intentionally cheaper than normal territory processing which requires
 *   an entire stack cap.
 * - RR-CANON-R114: Cascade processing (territory regions after line collapse)
 *   **Note:** Recovery moves CAN cause territory disconnection. If a recovery slide
 *   (line or fallback) results in territory disconnection, the triggered territory
 *   processing uses the recovery exception cost (1 buried ring, not entire cap).
 * - RR-CANON-R115: Recording semantics (recovery_slide move type)
 *
 * Cost Model (Option 1 / Option 2):
 * - Exact-length lines: Always collapse all markers, cost = 1 buried ring
 * - Overlength lines: Player chooses:
 *   - Option 1: Collapse all markers, cost = 1 buried ring
 *   - Option 2: Collapse exactly lineLength consecutive markers, cost = 0 (free)
 * - Two or more lines completed at once: the player chooses which one to
 *   collapse, and collapsePositions records the choice for both options.
 *
 * Design principles:
 * - Pure functions: No side effects, return new state
 * - Type safety: Full TypeScript typing
 * - Consistent with other aggregates
 */

import type { GameState, BoardState, Position, Move, LineInfo, RingStack } from '../../types/game';
import { isSquareBoard, positionToString, stringToPosition } from '../../types/game';

import { hasBoardCoordinates, isValidPosition as inBounds } from '../validators/utils';
import { getEffectiveLineLengthThreshold } from '../rulesConfig';
import { isEligibleForRecovery } from '../playerStateHelpers';
import { hasAnyGlobalMovementOrCapture } from '../globalActions';
import { hasAnyPlacementOption } from './PlacementAggregate';
import { calculateCapHeight } from '../core';
import { isPieceOfLine, piecesOfLine, squareOn } from '../joinedEdges';
import { isRecoveryStackStrikeV1Enabled } from '../../utils/envFlags';

// ===============================================================================
// Types
// ===============================================================================

/**
 * Recovery option type.
 * - Option 1: Collapse all markers in the line, pay 1 buried ring
 * - Option 2: Collapse exactly lineLength consecutive markers, pay 0 (free, overlength only)
 */
export type RecoveryOption = 1 | 2;

/**
 * Recovery mode type - which success criterion was met (RR-CANON-R112).
 * - "line": Condition (a) - completes a line of at least lineLength markers
 * - "fallback": Condition (b) - no line available, any adjacent slide is permitted (including territory disconnection)
 * - "stack_strike": Fallback-class recovery (RR-CANON-R112). On by default;
 *   RINGRIFT_RECOVERY_STACK_STRIKE_V1=0 turns it off. When no line-forming recovery exists,
 *   a player may slide a marker onto an adjacent stack to eliminate that stack's
 *   top ring; the marker is removed. Costs 1 buried ring extraction.
 */
export type RecoveryMode = 'line' | 'fallback' | 'stack_strike';

/**
 * A valid recovery slide move.
 */
export interface RecoverySlideMove extends Move {
  type: 'recovery_slide';
  player: number;
  /** Source marker position */
  from: Position;
  /** Adjacent destination (empty cell for line/fallback; stack cell for stack_strike) */
  to: Position;
  /**
   * Which recovery criterion was satisfied (RR-CANON-R112).
   * - "line": Completed a line of lineLength markers
   * - "fallback": No line available, any adjacent slide (including territory disconnection)
   */
  recoveryMode?: RecoveryMode;
  /**
   * Which option to use for overlength lines (line mode only).
   * - Option 1: Collapse all markers, pay 1 buried ring
   * - Option 2: Collapse exactly lineLength markers, pay 0 (free)
   * Required for overlength lines. For exact-length lines, this is ignored (always Option 1).
   */
  option?: RecoveryOption;
  /**
   * For Option 2: which consecutive markers to collapse (exactly lineLength positions).
   * Must include the destination position. Required when option = 2.
   * For Option 1: the whole chosen line, when the slide completes two or more
   * (RR-CANON-R112/R115). Omitted when there is only one line.
   */
  collapsePositions?: Position[];
  /**
   * Stacks from which to extract buried rings for self-elimination cost.
   * - For line mode Option 1: Length must be 1
   * - For line mode Option 2: Length must be 0 (empty array)
   * - For fallback/stack_strike mode: Length must be 1
   * Each string is a position key (e.g., "3,4").
   */
  extractionStacks: string[];
}

/**
 * A potential recovery slide target (before option and extraction stacks are chosen).
 * A slide that completes several lines at once has one target per line.
 */
export interface RecoverySlideTarget {
  /** Source marker position */
  from: Position;
  /** Adjacent destination */
  to: Position;
  /** Length of the line that would be formed */
  formedLineLength: number;
  /** Whether this is an overlength line (> lineLength) */
  isOverlength: boolean;
  /** Cost for Option 1 (collapse all): always 1 */
  option1Cost: 1;
  /** Whether Option 2 is available (only for overlength lines) */
  option2Available: boolean;
  /** Cost for Option 2 (collapse lineLength): always 0 */
  option2Cost: 0;
  /** Positions of all markers in the formed line */
  linePositions: Position[];
}

/**
 * Expanded recovery targets per RR-CANON-R112:
 * - If any line-forming recovery slide exists, only line targets are legal.
 * - Otherwise, any adjacent slide to an empty cell is a legal fallback.
 */
export interface ExpandedRecoverySlideTarget extends RecoverySlideTarget {
  recoveryMode: RecoveryMode;
}

/**
 * Result of applying a recovery slide.
 */
export interface RecoveryApplicationOutcome {
  /** Updated game state after recovery */
  nextState: GameState;
  /** The line that was formed (undefined for fallback mode) */
  formedLine: LineInfo | undefined;
  /** Which markers were actually collapsed (all for Option 1, lineLength for Option 2, empty for fallback) */
  collapsedPositions: Position[];
  /** Which option was used (1 or 2, undefined for fallback mode) */
  optionUsed: RecoveryOption | undefined;
  /** Number of buried rings extracted (1 for Option 1/fallback, 0 for Option 2) */
  extractionCount: number;
  /** Territory spaces gained */
  territoryGained: number;
}

/**
 * Validation result for recovery moves.
 */
export interface RecoveryValidationResult {
  valid: boolean;
  reason?: string;
  code?: string;
}

// ===============================================================================
// Enumeration
// ===============================================================================

/**
 * Enumerate all valid recovery slide targets for a player.
 *
 * Returns targets without extraction stack selection - the caller must
 * choose which option and extraction stacks when constructing the full move.
 *
 * Cost Model (Option 1 / Option 2):
 * - Exact-length lines: Only Option 1 available (cost = 1 buried ring)
 * - Overlength lines: Player chooses:
 *   - Option 1: Collapse all markers, cost = 1 buried ring
 *   - Option 2: Collapse exactly lineLength markers, cost = 0 (free)
 *
 * @param state - Current game state
 * @param playerNumber - Player to enumerate recovery moves for
 * @returns Array of valid recovery slide targets
 */
export function enumerateRecoverySlideTargets(
  state: GameState,
  playerNumber: number
): RecoverySlideTarget[] {
  // Check eligibility first
  if (!isEligibleForRecovery(state, playerNumber)) {
    return [];
  }

  const lineLength = getEffectiveLineLengthThreshold(state.board.type, state.players.length);
  const payingStackCount = enumerateEligibleExtractionStacks(state.board, playerNumber).length;
  const targets: RecoverySlideTarget[] = [];

  // Get adjacency directions based on board type
  const directions = getAdjacencyDirections(state.board.type);

  // For each marker owned by the player
  for (const [posKey, marker] of state.board.markers) {
    if (marker.player !== playerNumber) continue;

    const fromPos = stringToPosition(posKey);

    // Check each adjacent direction
    for (const dir of directions) {
      const toPos = squareOn(state.board, addPositions(fromPos, dir));

      // Must be valid position
      if (!isValidPosition(toPos, state.board)) continue;

      // Must be empty (no stack, no marker, not collapsed)
      if (getStack(toPos, state.board)) continue;
      if (getMarker(toPos, state.board) !== undefined) continue;
      if (isCollapsedSpace(toPos, state.board)) continue;

      // R112(a): one target per line of at least lineLength this slide completes.
      for (const line of getCompletedLines(state.board, toPos, playerNumber, lineLength, fromPos)) {
        const isOverlength = line.length > lineLength;

        // For exact-length: need 1 buried ring (Option 1 only)
        // For overlength: Option 2 is free, so always legal
        if (payingStackCount >= 1 || isOverlength) {
          targets.push({
            from: fromPos,
            to: toPos,
            formedLineLength: line.length,
            isOverlength,
            option1Cost: 1,
            option2Available: isOverlength,
            option2Cost: 0,
            linePositions: line.positions,
          });
        }
      }
    }
  }

  return targets;
}

/**
 * Enumerate recovery slide targets using the expanded fallback rule (RR-CANON-R112).
 *
 * - If at least one line-forming recovery slide exists, return those line-mode
 *   targets only (recoveryMode = 'line').
 * - Otherwise, return all adjacent-empty slides from any owned marker as fallback
 *   repositioning targets (recoveryMode = 'fallback').
 */
export function enumerateExpandedRecoverySlideTargets(
  state: GameState,
  playerNumber: number
): ExpandedRecoverySlideTarget[] {
  const lineTargets = enumerateRecoverySlideTargets(state, playerNumber);
  if (lineTargets.length > 0) {
    return lineTargets.map((t) => ({ ...t, recoveryMode: 'line' }));
  }

  // Eligibility check first (RR-CANON-R110).
  if (!isEligibleForRecovery(state, playerNumber)) {
    return [];
  }

  // Fallback repositioning still requires a buried ring extraction cost.
  const payingStackCount = enumerateEligibleExtractionStacks(state.board, playerNumber).length;
  if (payingStackCount < 1) {
    return [];
  }

  const directions = getAdjacencyDirections(state.board.type);
  const stackStrikeEnabled = isRecoveryStackStrikeV1Enabled();
  const targets: ExpandedRecoverySlideTarget[] = [];

  for (const [posKey, marker] of state.board.markers) {
    if (marker.player !== playerNumber) continue;

    const fromPos = stringToPosition(posKey);

    for (const dir of directions) {
      const toPos = squareOn(state.board, addPositions(fromPos, dir));

      if (!isValidPosition(toPos, state.board)) continue;
      if (getMarker(toPos, state.board) !== undefined) continue;
      if (isCollapsedSpace(toPos, state.board)) continue;

      const destStack = getStack(toPos, state.board);
      if (destStack) {
        if (stackStrikeEnabled) {
          targets.push({
            from: fromPos,
            to: toPos,
            formedLineLength: 1,
            isOverlength: false,
            option1Cost: 1,
            option2Available: false,
            option2Cost: 0,
            linePositions: [],
            recoveryMode: 'stack_strike',
          });
        }
        continue;
      }

      targets.push({
        from: fromPos,
        to: toPos,
        formedLineLength: 1,
        isOverlength: false,
        option1Cost: 1,
        option2Available: false,
        option2Cost: 0,
        linePositions: [],
        recoveryMode: 'fallback',
      });
    }
  }

  return targets;
}

/**
 * Check if a player has any valid recovery moves.
 *
 * This is a quick check for LPS purposes - returns true if at least one
 * recovery slide is available.
 *
 * Uses the expanded recovery criteria (RR-CANON-R112):
 * (a) Line formation - completes a line of lineLength markers
 * (b) Fallback repositioning - if no line available, any adjacent slide is permitted
 *     (including slides that cause territory disconnection)
 *
 * @param state - Current game state
 * @param playerNumber - Player to check
 * @returns True if at least one recovery move is available
 */
export function hasAnyRecoveryMove(state: GameState, playerNumber: number): boolean {
  // Quick eligibility check first
  if (!isEligibleForRecovery(state, playerNumber)) {
    return false;
  }

  const payingStackCount = enumerateEligibleExtractionStacks(state.board, playerNumber).length;
  if (payingStackCount < 1) {
    return false;
  }

  // Use early-exit enumeration
  const lineLength = getEffectiveLineLengthThreshold(state.board.type, state.players.length);
  const directions = getAdjacencyDirections(state.board.type);
  const stackStrikeEnabled = isRecoveryStackStrikeV1Enabled();
  let validFallbackExists = false;

  for (const [posKey, marker] of state.board.markers) {
    if (marker.player !== playerNumber) continue;

    const fromPos = stringToPosition(posKey);

    for (const dir of directions) {
      const toPos = squareOn(state.board, addPositions(fromPos, dir));

      if (!isValidPosition(toPos, state.board)) continue;
      if (isCollapsedSpace(toPos, state.board)) continue;
      const destStack = getStack(toPos, state.board);
      if (destStack) {
        if (stackStrikeEnabled) {
          validFallbackExists = true;
        }
        continue;
      }
      if (getMarker(toPos, state.board) !== undefined) continue;

      if (getCompletedLines(state.board, toPos, playerNumber, lineLength, fromPos).length > 0) {
        // Line recovery found
        return true;
      }

      // Per RR-CANON-R112(b): any adjacent slide is valid for fallback, including territory disconnection
      // All non-line slides to empty adjacent cells are valid fallbacks
      if (!validFallbackExists) {
        validFallbackExists = true;
      }
    }
  }

  // If no line recovery found, but valid fallback exists
  return validFallbackExists;
}

/**
 * Information about an eligible extraction stack.
 */
export interface EligibleExtractionStack {
  /** Position key of the stack (e.g., "3,4") */
  positionKey: string;
  /** Position of the stack */
  position: Position;
  /** Index of the bottommost buried ring in the stack.rings array */
  bottomRingIndex: number;
  /** Total stack height */
  stackHeight: number;
  /** Current controlling player (top ring owner) */
  controllingPlayer: number;
}

/**
 * Enumerate all stacks from which a player can extract a buried ring.
 *
 * Per RR-CANON-R113: The player chooses which stack to extract from if
 * multiple stacks contain their buried rings. The bottommost ring from
 * the chosen stack is extracted.
 *
 * A stack is eligible if:
 * 1. It contains at least one of the player's rings
 * 2. At least one of those rings is buried (not the top ring)
 *
 * @param board - Current board state
 * @param playerNumber - Player seeking extraction
 * @returns Array of eligible extraction stacks with metadata
 */
export function enumerateEligibleExtractionStacks(
  board: BoardState,
  playerNumber: number
): EligibleExtractionStack[] {
  const eligibleStacks: EligibleExtractionStack[] = [];

  for (const [posKey, stack] of board.stacks) {
    // Find the bottommost ring of this player
    // Per game.ts:283, rings[0] = top, rings[length-1] = bottom
    // Use lastIndexOf to find the bottommost occurrence (highest index)
    const bottomRingIndex = stack.rings.lastIndexOf(playerNumber);

    // Player has no ring in this stack
    if (bottomRingIndex === -1) continue;

    // Check if it's buried (not the top ring)
    // Per game.ts:283, rings[0] is the top ring
    const isTopRing = bottomRingIndex === 0;
    if (isTopRing) continue; // Not buried, cannot extract

    eligibleStacks.push({
      positionKey: posKey,
      position: stringToPosition(posKey),
      bottomRingIndex,
      stackHeight: stack.stackHeight,
      controllingPlayer: stack.controllingPlayer,
    });
  }

  return eligibleStacks;
}

/**
 * Calculate the cost of a recovery slide for a given option.
 *
 * Cost Model (Option 1 / Option 2):
 * - Option 1 (collapse all): 1 buried ring extraction
 * - Option 2 (collapse lineLength, overlength only): 0 (free)
 *
 * @param option - Which option (1 or 2)
 * @returns Number of buried rings required
 */
export function calculateRecoveryCost(option: RecoveryOption): number {
  return option === 1 ? 1 : 0;
}

// ===============================================================================
// Validation
// ===============================================================================

/**
 * Adjacency alone can step off the board. Square records allow a null z,
 * while legacy axial hex records omit z. Infer it only for validation, so
 * replay keeps the original keys and rejects inconsistent cube triples.
 */
export function hasInvalidRecoveryCoordinates(
  board: BoardState,
  move: Pick<Move, 'from' | 'to'>
): boolean {
  return [move.from, move.to].some((pos) => {
    if (!pos) return true;
    const cell = !isSquareBoard(board.type) && pos.z == null ? { ...pos, z: -pos.x - pos.y } : pos;
    return !hasBoardCoordinates(cell, board.type) || !isValidPosition(cell, board);
  });
}

/**
 * Validate a recovery slide move.
 *
 * @param state - Current game state
 * @param move - Move to validate
 * @returns Validation result
 */
export function validateRecoverySlide(
  state: GameState,
  move: RecoverySlideMove
): RecoveryValidationResult {
  const { player, from, to, option, collapsePositions, extractionStacks } = move;
  const payingStackCount = enumerateEligibleExtractionStacks(state.board, player).length;
  const stackStrikeEnabled = isRecoveryStackStrikeV1Enabled();

  // Check eligibility
  if (!isEligibleForRecovery(state, player)) {
    return {
      valid: false,
      reason: 'Player is not eligible for recovery action',
      code: 'RECOVERY_NOT_ELIGIBLE',
    };
  }

  if (hasInvalidRecoveryCoordinates(state.board, move)) {
    return {
      valid: false,
      reason: 'Invalid recovery coordinates',
      code: 'RECOVERY_INVALID_COORDINATES',
    };
  }

  // Check from position has player's marker (supports both 2D and 3D hex keys)
  if (getMarker(from, state.board) !== player) {
    return {
      valid: false,
      reason: 'No marker at source position',
      code: 'RECOVERY_NO_MARKER_AT_SOURCE',
    };
  }

  // Check to position is adjacent
  if (!isAdjacent(from, to, state.board)) {
    return {
      valid: false,
      reason: 'Destination is not adjacent to source',
      code: 'RECOVERY_NOT_ADJACENT',
    };
  }

  const destStack = getStack(to, state.board);
  const destMarker = getMarker(to, state.board);
  const destCollapsed = isCollapsedSpace(to, state.board);

  // Destination validation depends on mode.
  if (move.recoveryMode === 'stack_strike') {
    if (!stackStrikeEnabled) {
      return {
        valid: false,
        reason: 'Stack-strike recovery is not enabled',
        code: 'RECOVERY_STACK_STRIKE_DISABLED',
      };
    }
    if (!destStack) {
      return {
        valid: false,
        reason: 'Stack-strike recovery requires a destination stack',
        code: 'RECOVERY_STACK_STRIKE_NO_STACK',
      };
    }
    if (destMarker !== undefined) {
      return {
        valid: false,
        reason: 'Destination has a marker',
        code: 'RECOVERY_DEST_HAS_MARKER',
      };
    }
    if (destCollapsed) {
      return {
        valid: false,
        reason: 'Destination is collapsed space',
        code: 'RECOVERY_DEST_COLLAPSED',
      };
    }
  } else {
    // Line/fallback require empty destination.
    if (destStack) {
      return {
        valid: false,
        reason: 'Destination has a stack',
        code: 'RECOVERY_DEST_HAS_STACK',
      };
    }
    if (destMarker !== undefined) {
      return {
        valid: false,
        reason: 'Destination has a marker',
        code: 'RECOVERY_DEST_HAS_MARKER',
      };
    }
    if (destCollapsed) {
      return {
        valid: false,
        reason: 'Destination is collapsed space',
        code: 'RECOVERY_DEST_COLLAPSED',
      };
    }
  }

  // Check for fallback mode (RR-CANON-R112(b))
  // Fallback slides bypass line formation check but still cost 1 buried ring
  const { recoveryMode } = move;
  if (recoveryMode === 'fallback' || recoveryMode === 'stack_strike') {
    // RR-CANON-R112(b): fallback repositioning is only legal when no line-forming
    // recovery slide exists anywhere for this player.
    const lineTargets = enumerateRecoverySlideTargets(state, player);
    if (lineTargets.length > 0) {
      return {
        valid: false,
        reason: 'Fallback recovery is only allowed when no line-forming recovery slide exists',
        code: 'RECOVERY_FALLBACK_NOT_ALLOWED',
      };
    }

    // Fallback mode: no line required, but need buried rings for cost
    // Per RR-CANON-R112(b): any adjacent slide is permitted, including territory disconnection
    // Validate extraction stacks for fallback cost (1 buried ring)
    if (extractionStacks.length !== 1) {
      return {
        valid: false,
        reason: `Fallback recovery requires exactly 1 extraction stack, got ${extractionStacks.length}`,
        code: 'RECOVERY_WRONG_EXTRACTION_COUNT',
      };
    }
    if (payingStackCount < 1) {
      return {
        valid: false,
        reason: 'Fallback recovery requires at least 1 buried ring',
        code: 'RECOVERY_INSUFFICIENT_BURIED_RINGS',
      };
    }
    // Validate the extraction stack
    const stackKey = extractionStacks[0];
    const stack = state.board.stacks.get(stackKey);
    if (!stack) {
      return {
        valid: false,
        reason: `No stack at extraction position ${stackKey}`,
        code: 'RECOVERY_INVALID_EXTRACTION_STACK',
      };
    }
    const hasBuriedRing = stack.rings
      .slice(1) // All except top (rings[0] is top)
      .some((ringPlayer) => ringPlayer === player);
    if (!hasBuriedRing) {
      return {
        valid: false,
        reason: `No buried ring for player ${player} at ${stackKey}`,
        code: 'RECOVERY_NO_BURIED_RING_IN_STACK',
      };
    }
    return { valid: true };
  }

  // Line mode: Check line formation (RR-CANON-R112(a))
  const lineLength = getEffectiveLineLengthThreshold(state.board.type, state.players.length);
  const lines = getCompletedLines(state.board, to, player, lineLength, from);

  if (lines.length === 0) {
    return {
      valid: false,
      reason: `Slide does not form a line of at least ${lineLength} markers`,
      code: 'RECOVERY_INSUFFICIENT_LINE',
    };
  }

  const chosenLine = chooseRecoveryLine(lines, lineLength, option, collapsePositions);
  if (!chosenLine) {
    return {
      valid: false,
      reason: 'Collapse positions do not name one of the lines this slide completes',
      code: 'RECOVERY_INVALID_LINE_CHOICE',
    };
  }
  const isOverlength = chosenLine.length > lineLength;

  // Determine effective option
  // For exact-length lines, option is ignored (always Option 1)
  // For overlength lines, option must be specified
  let effectiveOption: RecoveryOption = 1;
  if (isOverlength) {
    if (option === undefined) {
      return {
        valid: false,
        reason: 'Overlength line requires option (1 or 2) to be specified',
        code: 'RECOVERY_OPTION_REQUIRED',
      };
    }
    effectiveOption = option;
  }

  // Validate Option 2 specific requirements
  if (effectiveOption === 2) {
    if (!collapsePositions) {
      return {
        valid: false,
        reason: 'Option 2 requires collapsePositions to be specified',
        code: 'RECOVERY_COLLAPSE_POSITIONS_REQUIRED',
      };
    }

    if (collapsePositions.length !== lineLength) {
      return {
        valid: false,
        reason: `Option 2 requires exactly ${lineLength} collapse positions, got ${collapsePositions.length}`,
        code: 'RECOVERY_WRONG_COLLAPSE_COUNT',
      };
    }

    // Verify collapsePositions are consecutive and part of the formed line
    const validationResult = validateCollapsePositions(
      collapsePositions,
      chosenLine.positions,
      to,
      state.board
    );
    if (!validationResult.valid) {
      return validationResult;
    }
  }

  // Check extraction cost matches selected option
  const expectedCost = calculateRecoveryCost(effectiveOption);
  if (expectedCost > 0 && payingStackCount < expectedCost) {
    return {
      valid: false,
      reason: 'Not enough buried rings to pay recovery cost',
      code: 'RECOVERY_INSUFFICIENT_BURIED_RINGS',
    };
  }
  if (extractionStacks.length !== expectedCost) {
    return {
      valid: false,
      reason: `Option ${effectiveOption} requires ${expectedCost} extractions, got ${extractionStacks.length}`,
      code: 'RECOVERY_WRONG_EXTRACTION_COUNT',
    };
  }

  // Validate each extraction stack (for Option 1)
  for (const stackKey of extractionStacks) {
    const stack = state.board.stacks.get(stackKey);
    if (!stack) {
      return {
        valid: false,
        reason: `No stack at extraction position ${stackKey}`,
        code: 'RECOVERY_INVALID_EXTRACTION_STACK',
      };
    }

    // Check stack has player's buried ring
    const hasBuriedRing = stack.rings
      .slice(1) // All except top (rings[0] is top)
      .includes(player);
    if (!hasBuriedRing) {
      return {
        valid: false,
        reason: `Stack at ${stackKey} has no buried ring of player ${player}`,
        code: 'RECOVERY_NO_BURIED_RING_IN_STACK',
      };
    }
  }

  return { valid: true };
}

/**
 * Validate that collapse positions are consecutive and part of the formed line.
 */
function validateCollapsePositions(
  collapsePositions: Position[],
  linePositions: Position[],
  destinationPos: Position,
  board: BoardState
): RecoveryValidationResult {
  const boardType = board.type;
  const isHex = boardType === 'hexagonal' || boardType === 'hex8';
  const canonKey = (p: Position) =>
    isHex ? `${p.x},${p.y},${p.z ?? (-p.x - p.y || 0)}` : positionToString(p);

  // All collapse positions must be in the formed line
  const lineKeys = new Set(linePositions.map(canonKey));
  for (const pos of collapsePositions) {
    const key = canonKey(pos);
    if (!lineKeys.has(key)) {
      return {
        valid: false,
        reason: `Collapse position ${key} is not part of the formed line`,
        code: 'RECOVERY_INVALID_COLLAPSE_POSITION',
      };
    }
  }

  // Destination must be included in collapse positions
  const destKey = canonKey(destinationPos);
  if (!collapsePositions.some((p) => canonKey(p) === destKey)) {
    return {
      valid: false,
      reason: 'Collapse positions must include the destination position',
      code: 'RECOVERY_DEST_NOT_IN_COLLAPSE',
    };
  }

  if (board.edges) {
    return isPieceOfLine(board, linePositions, collapsePositions)
      ? { valid: true }
      : {
          valid: false,
          reason: 'Collapse positions must be consecutive',
          code: 'RECOVERY_COLLAPSE_NOT_CONSECUTIVE',
        };
  }

  // Collapse positions must be consecutive
  // Sort by position along the line direction
  const sortedCollapse = [...collapsePositions].sort((a, b) => {
    const lineStart = linePositions[0];
    const distA = Math.abs(a.x - lineStart.x) + Math.abs(a.y - lineStart.y);
    const distB = Math.abs(b.x - lineStart.x) + Math.abs(b.y - lineStart.y);
    return distA - distB;
  });

  // Verify adjacency between consecutive positions
  for (let i = 0; i < sortedCollapse.length - 1; i++) {
    if (!isAdjacent(sortedCollapse[i], sortedCollapse[i + 1], board)) {
      return {
        valid: false,
        reason: 'Collapse positions must be consecutive',
        code: 'RECOVERY_COLLAPSE_NOT_CONSECUTIVE',
      };
    }
  }

  return { valid: true };
}

// ===============================================================================
// Application
// ===============================================================================

/**
 * Apply a recovery slide move to the game state.
 *
 * This function:
 * 1. Moves the marker from -> to
 * 2. Detects the formed line
 * 3. Collapses markers based on selected option:
 *    - Option 1: Collapse all markers in the line
 *    - Option 2: Collapse only the specified lineLength consecutive markers
 * 4. Extracts buried rings as self-elimination cost (Option 1 only)
 * 5. Updates territory and eliminated ring counts
 *
 * Note: Territory cascade (disconnected regions) is NOT handled here.
 * That should be handled by the turn orchestrator after this function returns.
 *
 * @param state - Current game state
 * @param move - Recovery slide move to apply
 * @returns Application outcome with new state
 */
export function applyRecoverySlide(
  state: GameState,
  move: RecoverySlideMove
): RecoveryApplicationOutcome {
  const { player, from, to, option, collapsePositions, extractionStacks, recoveryMode } = move;

  if (hasInvalidRecoveryCoordinates(state.board, move)) {
    throw new Error('Invalid recovery coordinates');
  }

  // Clone state for mutation
  const nextState = cloneGameState(state);
  const board = nextState.board;

  const isHex = board.type === 'hexagonal' || board.type === 'hex8';
  const toKey = positionToString(to);
  const toAltKey = isHex ? getHexAltKey(to) : undefined;

  const deleteMarkerAt = (pos: Position): void => {
    board.markers.delete(positionToString(pos));
    if (isHex) {
      board.markers.delete(getHexAltKey(pos));
    }
  };

  const playerState = nextState.players.find((p) => p.playerNumber === player);

  // RR-CANON-R060/R113. Both the strike and the recovery cost count toward
  // the acting player's score and the global progress invariant.
  function creditElimination(): void {
    nextState.totalRingsEliminated = (nextState.totalRingsEliminated ?? 0) + 1;
    board.eliminatedRings[player] = (board.eliminatedRings[player] ?? 0) + 1;
    if (playerState) playerState.eliminatedRings++;
  }

  function payRecoveryCost(): number {
    let count = 0;
    for (const stackKey of extractionStacks) {
      const stack = board.stacks.get(stackKey);
      if (!stack) continue;
      // TS stores the top ring first. Extract the bottommost matching ring.
      const index = stack.rings.lastIndexOf(player);
      if (index === -1) continue;
      stack.rings.splice(index, 1);
      stack.stackHeight--;
      count++;
      creditElimination();
      if (!stack.rings.length) {
        board.stacks.delete(stackKey);
      } else {
        stack.controllingPlayer = stack.rings[0];
        stack.capHeight = calculateCapHeight(stack.rings);
      }
    }
    return count;
  }

  // Stack-strike recovery (v1, enabled by default).
  if (recoveryMode === 'stack_strike') {
    if (!isRecoveryStackStrikeV1Enabled()) {
      throw new Error('Stack-strike recovery is not enabled');
    }

    // 1. Remove the marker (sacrificed).
    deleteMarkerAt(from);

    // 2. Eliminate top ring of the attacked stack and credit to recovering player.
    const attackedStackKey = board.stacks.has(toKey)
      ? toKey
      : toAltKey !== undefined && board.stacks.has(toAltKey)
        ? toAltKey
        : toKey;
    const attackedStack = board.stacks.get(attackedStackKey);
    if (!attackedStack || attackedStack.rings.length === 0) {
      throw new Error('Stack-strike recovery requires a destination stack');
    }

    attackedStack.rings.shift(); // rings[0] is top ring
    attackedStack.stackHeight--;

    creditElimination();

    if (attackedStack.rings.length === 0) {
      board.stacks.delete(attackedStackKey);
    } else {
      attackedStack.controllingPlayer = attackedStack.rings[0];
      attackedStack.capHeight = calculateCapHeight(attackedStack.rings);
    }

    const extractionCount = payRecoveryCost();

    return {
      nextState,
      formedLine: undefined,
      collapsedPositions: [],
      optionUsed: undefined,
      extractionCount,
      territoryGained: 0,
    };
  }

  // 1. Move the marker from -> to (clearing both 2D/3D hex keys at `from`)
  deleteMarkerAt(from);
  board.markers.set(toKey, {
    player,
    position: to,
    type: 'regular',
  });

  if (recoveryMode === 'fallback') {
    const extractionCount = payRecoveryCost();

    return {
      nextState,
      formedLine: undefined,
      collapsedPositions: [],
      optionUsed: undefined,
      extractionCount,
      territoryGained: 0,
    };
  }

  // Line mode: detect and collapse the formed line
  const lineLength = getEffectiveLineLengthThreshold(board.type, nextState.players.length);
  const formedLine = chooseRecoveryLine(
    getCompletedLines(board, to, player, lineLength),
    lineLength,
    option,
    collapsePositions
  );
  if (!formedLine) {
    throw new Error('Recovery slide did not form a valid line');
  }

  const isOverlength = formedLine.length > lineLength;

  // Determine effective option and collapse positions
  let effectiveOption: RecoveryOption = 1;
  let positionsToCollapse: Position[];

  if (isOverlength && option === 2) {
    // Option 2: Collapse only the specified positions
    effectiveOption = 2;
    if (!collapsePositions || collapsePositions.length !== lineLength) {
      throw new Error(
        `Option 2 requires exactly ${lineLength} collapse positions, got ${collapsePositions?.length ?? 0}`
      );
    }
    positionsToCollapse = collapsePositions;
  } else {
    // Option 1 (or exact-length): Collapse all markers in the line
    effectiveOption = 1;
    positionsToCollapse = formedLine.positions;
  }

  // 3. Collapse markers - selected markers become collapsed spaces (territory)
  const collapsedKeys = new Set<string>();
  let newlyCollapsedCount = 0;
  for (const pos of positionsToCollapse) {
    const posKey = positionToString(pos);
    const posAltKey = isHex ? getHexAltKey(pos) : undefined;
    if (collapsedKeys.has(posKey) || (posAltKey !== undefined && collapsedKeys.has(posAltKey))) {
      continue;
    }
    collapsedKeys.add(posKey);
    if (posAltKey !== undefined) {
      collapsedKeys.add(posAltKey);
    }

    deleteMarkerAt(pos);
    const wasCollapsed =
      board.collapsedSpaces.has(posKey) ||
      (posAltKey !== undefined && board.collapsedSpaces.has(posAltKey));
    board.collapsedSpaces.set(posKey, player);
    if (!wasCollapsed) {
      newlyCollapsedCount++;
    }
  }

  // Update player's territory count
  if (playerState && newlyCollapsedCount > 0) {
    playerState.territorySpaces += newlyCollapsedCount;
  }

  const extractionCount = effectiveOption === 1 ? payRecoveryCost() : 0;

  return {
    nextState,
    formedLine,
    collapsedPositions: positionsToCollapse,
    optionUsed: effectiveOption,
    extractionCount,
    territoryGained: newlyCollapsedCount,
  };
}

function getHexAltKey(pos: Position): string {
  return typeof pos.z === 'number'
    ? `${pos.x},${pos.y}`
    : `${pos.x},${pos.y},${-pos.x - pos.y || 0}`;
}

// ===============================================================================
// Helpers
// ===============================================================================

/**
 * Get adjacency directions based on board type.
 * Square boards use Moore neighborhood (8 directions).
 * Hex boards use 6 hex-adjacent directions.
 */
function getAdjacencyDirections(boardType: string): Position[] {
  if (boardType === 'hexagonal' || boardType === 'hex8') {
    // 6 hex-adjacent directions
    return [
      { x: 1, y: 0, z: -1 },
      { x: 1, y: -1, z: 0 },
      { x: 0, y: -1, z: 1 },
      { x: -1, y: 0, z: 1 },
      { x: -1, y: 1, z: 0 },
      { x: 0, y: 1, z: -1 },
    ];
  } else {
    // Moore neighborhood (8 directions) for square boards
    return [
      { x: 1, y: 0 },
      { x: 1, y: 1 },
      { x: 0, y: 1 },
      { x: -1, y: 1 },
      { x: -1, y: 0 },
      { x: -1, y: -1 },
      { x: 0, y: -1 },
      { x: 1, y: -1 },
    ];
  }
}

/**
 * Check if two positions are adjacent.
 */
function isAdjacent(from: Position, to: Position, board: BoardState): boolean {
  const boardType = board.type;
  const directions = getAdjacencyDirections(boardType);
  const isHex = boardType === 'hexagonal' || boardType === 'hex8';
  const fromZ = isHex ? (from.z ?? (-from.x - from.y || 0)) : 0;
  const toZ = isHex ? (to.z ?? (-to.x - to.y || 0)) : 0;
  return directions.some((d) => {
    const { x, y } = squareOn(board, { x: from.x + d.x, y: from.y + d.y });
    return x === to.x && y === to.y && (!isHex || fromZ + (d.z ?? 0) === toZ);
  });
}

/**
 * Add two positions.
 */
function addPositions(a: Position, b: Position): Position {
  const result: Position = {
    x: a.x + b.x,
    y: a.y + b.y,
  };
  // Only include z if both positions have it defined
  if (a.z !== undefined && b.z !== undefined) {
    result.z = a.z + b.z;
  }
  return result;
}

/**
 * Check if a position is valid on the board.
 */
function isValidPosition(position: Position, board: BoardState): boolean {
  return inBounds(position, board.type, board.size);
}

/**
 * Get marker at position.
 * RR-PARITY-FIX-2025-12-22: For hex boards, tries both "x,y,z" and "x,y" key formats
 * to match Python's _get_position_keys_for_lookup behavior.
 */
function getMarker(position: Position, board: BoardState): number | undefined {
  const posKey = positionToString(position);
  const marker = board.markers.get(posKey);
  if (marker) return marker.player;

  // For hex boards, also try alternate key format (with or without z)
  const isHex = board.type === 'hexagonal' || board.type === 'hex8';
  if (isHex) {
    const parts = posKey.split(',');
    if (parts.length === 3) {
      // Primary was "x,y,z", also try "x,y"
      const shortKey = `${parts[0]},${parts[1]}`;
      const shortMarker = board.markers.get(shortKey);
      if (shortMarker) return shortMarker.player;
    } else if (parts.length === 2) {
      // Primary was "x,y", also try "x,y,z"
      const z = -Number(parts[0]) - Number(parts[1]);
      const fullKey = `${parts[0]},${parts[1]},${z}`;
      const fullMarker = board.markers.get(fullKey);
      if (fullMarker) return fullMarker.player;
    }
  }

  return undefined;
}

/**
 * Get stack at position.
 * RR-PARITY-FIX-2025-12-22: For hex boards, tries both key formats.
 */
function getStack(position: Position, board: BoardState): RingStack | undefined {
  const posKey = positionToString(position);
  const stack = board.stacks.get(posKey);
  if (stack) return stack;

  // For hex boards, also try alternate key format (with or without z)
  const isHex = board.type === 'hexagonal' || board.type === 'hex8';
  if (isHex) {
    const parts = posKey.split(',');
    if (parts.length === 3) {
      const shortKey = `${parts[0]},${parts[1]}`;
      const shortStack = board.stacks.get(shortKey);
      if (shortStack) return shortStack;
    } else if (parts.length === 2) {
      const z = -Number(parts[0]) - Number(parts[1]);
      const fullKey = `${parts[0]},${parts[1]},${z}`;
      const fullStack = board.stacks.get(fullKey);
      if (fullStack) return fullStack;
    }
  }

  return undefined;
}

/**
 * Check if position is a collapsed space.
 * RR-PARITY-FIX-2025-12-22: For hex boards, tries both key formats.
 */
function isCollapsedSpace(position: Position, board: BoardState): boolean {
  const posKey = positionToString(position);
  if (board.collapsedSpaces.has(posKey)) return true;

  // For hex boards, also try alternate key format (with or without z)
  const isHex = board.type === 'hexagonal' || board.type === 'hex8';
  if (isHex) {
    const parts = posKey.split(',');
    if (parts.length === 3) {
      const shortKey = `${parts[0]},${parts[1]}`;
      if (board.collapsedSpaces.has(shortKey)) return true;
    } else if (parts.length === 2) {
      const z = -Number(parts[0]) - Number(parts[1]);
      const fullKey = `${parts[0]},${parts[1]},${z}`;
      if (board.collapsedSpaces.has(fullKey)) return true;
    }
  }

  return false;
}

/**
 * Every line of at least minLength that a marker of `player` at `to` completes,
 * in getLineDirections order. Pass `from` to test a slide that has not been
 * made yet: that marker is treated as already moved to `to`.
 */
function getCompletedLines(
  board: BoardState,
  to: Position,
  player: number,
  minLength: number,
  from?: Position
): LineInfo[] {
  let view = board;
  if (from) {
    const markers = new Map(board.markers);
    markers.delete(positionToString(from));
    if (board.type === 'hexagonal' || board.type === 'hex8') {
      markers.delete(getHexAltKey(from));
    }
    view = { ...board, markers };
  }

  return getLineDirections(board.type)
    .map((direction) => {
      const positions = collectLinePositionsInDirection(to, direction, player, view);
      return { positions, player, length: positions.length, direction };
    })
    .filter((line) => line.length >= minLength);
}

/**
 * The completed line a recovery move collapses (RR-CANON-R112/R115).
 *
 * With one line there is nothing to choose. With several, collapsePositions
 * names the choice: the whole line for Option 1, a segment of an overlength
 * line for Option 2. Returns undefined when it names none of them.
 *
 * Records made before the choice existed have no collapsePositions on
 * Option 1. They collapsed the first line in getLineDirections order, so
 * replay keeps doing that. Live play always names the line, because both
 * hosts apply a move taken from enumerateRecoveryMoves.
 */
function chooseRecoveryLine(
  lines: LineInfo[],
  lineLength: number,
  option: RecoveryOption | undefined,
  collapsePositions: Position[] | undefined
): LineInfo | undefined {
  if (lines.length <= 1 || !collapsePositions) return lines[0];

  // x and y identify a cell on every board; hex records may omit z.
  const cell = (p: Position) => `${p.x},${p.y}`;
  const chosen = new Set(collapsePositions.map(cell));
  return lines.find((line) => {
    if (option === 2 ? line.length <= lineLength : line.length !== chosen.size) return false;
    const cells = new Set(line.positions.map(cell));
    return [...chosen].every((key) => cells.has(key));
  });
}

/**
 * Collect all positions in a line from a starting point in both directions.
 */
function collectLinePositionsInDirection(
  start: Position,
  direction: Position,
  player: number,
  board: BoardState
): Position[] {
  const positions: Position[] = [start];

  // Check forward
  let current = start;
  while (positions.length < board.size) {
    const next = squareOn(board, addPositions(current, direction));
    if (!isValidPosition(next, board)) break;
    const markerPlayer = getMarker(next, board);
    if (markerPlayer !== player) break;
    if (isCollapsedSpace(next, board) || getStack(next, board)) break;
    positions.push(next);
    current = next;
  }

  // Check backward
  const reverseDir: Position = {
    x: -direction.x,
    y: -direction.y,
  };
  if (direction.z !== undefined) {
    reverseDir.z = -direction.z;
  }
  current = start;
  while (positions.length < board.size) {
    const prev = squareOn(board, addPositions(current, reverseDir));
    if (!isValidPosition(prev, board)) break;
    const markerPlayer = getMarker(prev, board);
    if (markerPlayer !== player) break;
    if (isCollapsedSpace(prev, board) || getStack(prev, board)) break;
    positions.unshift(prev);
    current = prev;
  }

  return positions;
}

/**
 * Get line directions for line detection.
 * Different from adjacency - only need 4 directions (or 3 for hex)
 * since we check both directions from each point.
 */
function getLineDirections(boardType: string): Position[] {
  if (boardType === 'hexagonal' || boardType === 'hex8') {
    return [
      { x: 1, y: 0, z: -1 },
      { x: 1, y: -1, z: 0 },
      { x: 0, y: -1, z: 1 },
    ];
  } else {
    return [
      { x: 1, y: 0 }, // Horizontal
      { x: 0, y: 1 }, // Vertical
      { x: 1, y: 1 }, // Diagonal SE
      { x: 1, y: -1 }, // Diagonal NE
    ];
  }
}

/**
 * Deep clone a game state for mutation.
 */
function cloneGameState(state: GameState): GameState {
  return {
    ...state,
    board: {
      ...state.board,
      stacks: new Map([...state.board.stacks].map(([k, v]) => [k, { ...v, rings: [...v.rings] }])),
      markers: new Map([...state.board.markers].map(([k, v]) => [k, { ...v }])),
      collapsedSpaces: new Map(state.board.collapsedSpaces),
      eliminatedRings: { ...state.board.eliminatedRings },
    },
    players: state.players.map((p) => ({ ...p })),
  };
}

/**
 * Whether a player who could slide may pass instead (`skip_recovery`, RR-CANON-R115). In games with
 * `rulesOptions.recovery` only a player who can neither place nor move may.
 */
export const mayDeclineRecovery = (state: GameState, player: number): boolean =>
  !state.rulesOptions?.recovery ||
  (!hasAnyPlacementOption(state, player) && !hasAnyGlobalMovementOrCapture(state, player));

/**
 * All explicit R110–115 choices, including the right to skip recovery.
 *
 * RR-CANON-R075 (user decision 21 Dec 2026, Mission 1222 brief 051):
 * skip_recovery records a declined choice, so it is offered only when at least
 * one legal recovery slide exists. An eligible player with no slide is offered
 * nothing here and records no_movement_action instead.
 */
export function enumerateRecoveryMoves(state: GameState, player: number): Move[] {
  const moveNumber = state.moveHistory.length + 1;
  const recoveryMoves: Move[] = [];
  if (isEligibleForRecovery(state, player)) {
    const recoveryTargets = enumerateExpandedRecoverySlideTargets(state, player);
    const lineLength = getEffectiveLineLengthThreshold(state.board.type, state.players.length);
    const payments = enumerateEligibleExtractionStacks(state.board, player);
    for (const target of recoveryTargets) {
      const { from, to, recoveryMode, linePositions } = target;
      // R112/R115: a slide can complete several lines. Each is its own choice.
      const sameSlide = recoveryTargets.filter((t) => t.from === from && t.to === to);
      const severalLines = sameSlide.length > 1;
      const id =
        `recovery-${recoveryMode}-${positionToString(from)}-${positionToString(to)}-${moveNumber}` +
        (severalLines ? `-line-${sameSlide.indexOf(target) + 1}` : '');
      const base = {
        type: 'recovery_slide' as const,
        player,
        from,
        to,
        recoveryMode,
        timestamp: new Date(),
        thinkTime: 0,
        moveNumber,
      };

      // R112: the free segment must contain the landing cell. A prefix of
      // the formed line does not necessarily include it.
      if (target.option2Available) {
        const pieces = piecesOfLine(state.board, linePositions, lineLength);
        for (const [start, collapsePositions] of pieces.entries()) {
          if (!collapsePositions.some((p) => positionToString(p) === positionToString(to)))
            continue;
          recoveryMoves.push({
            ...base,
            id: `${id}-free-${start}`,
            recoveryOption: 2,
            collapsePositions,
            extractionStacks: [],
          });
        }
      }

      // R113: each eligible stack represents a different board outcome.
      for (const { positionKey } of payments) {
        recoveryMoves.push({
          ...base,
          id: `${id}-pay-${positionKey}`,
          ...(recoveryMode === 'line' && { recoveryOption: 1 as const }),
          ...(severalLines && { collapsePositions: linePositions }),
          extractionStacks: [positionKey],
        });
      }
    }
  }

  if (recoveryMoves.length > 0 && mayDeclineRecovery(state, player)) {
    // RR-CANON-R115: with at least one slide available, the player may
    // explicitly skip recovery.
    recoveryMoves.unshift({
      id: `skip-recovery-${moveNumber}`,
      type: 'skip_recovery',
      player,
      to: { x: 0, y: 0 }, // Sentinel
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber,
    });
  }

  return state.mustMoveFromStackKey
    ? recoveryMoves.filter((m) => m.from && positionToString(m.from) === state.mustMoveFromStackKey)
    : recoveryMoves;
}

/**
 * Replay-only compatibility (RR-CANON-R075, user decision 21 Dec 2026).
 *
 * Records made before R075 was tightened wrote `skip_recovery` where the
 * recovery-eligible player had no legal slide; the canonical record is now
 * `no_movement_action`. Both are board-neutral and advance to line_processing
 * for the same player, so recorded-replay paths accept the old record and
 * apply it exactly like `no_movement_action`. Live play must not use this:
 * there the skip is refused (TurnStateMachine SKIP_RECOVERY guard).
 */
export function isLegacyNoSlideSkipRecovery(state: GameState, move: Move): boolean {
  if (move.type !== 'skip_recovery' || state.currentPhase !== 'movement') return false;
  if (move.player !== state.currentPlayer) return false;
  if (!isEligibleForRecovery(state, move.player)) return false;
  return !enumerateRecoveryMoves(state, move.player).some((m) => m.type === 'recovery_slide');
}
