import { BoardType, Position } from '../types/game';
import { getMovementDirectionsForBoardType, MovementBoardView } from './core';
import { planeAround, squareAndDirection } from './joinedEdges';

/**
 * Shared helpers for non-capturing movement reachability.
 *
 * These functions are intentionally board-agnostic and operate on the
 * minimal {@link MovementBoardView} interface so they can be reused by
 * the backend RuleEngine as well as the client sandbox engine
 * and shared GameEngine parity tests.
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
 * Enumerate all legal simple (non-capturing) movement targets for the
 * stack controlled by {@code player} at {@code from} on a given board.
 *
 * Semantics are aligned with:
 *
 * - MovementAggregate.enumerateSimpleMovesForPlayer,
 * - Sandbox ClientSandboxEngine.getValidLandingPositionsForCurrentPlayer, and
 * - hasAnyLegalMoveOrCaptureFromOnBoard in the shared core.
 *
 * Rules encoded:
 *
 * - Movement follows a straight ray along the canonical direction set
 *   for the board type (8-direction Moore for square, 6 cube axes for hex).
 * - The stack must move a distance >= its stackHeight.
 * - The path (excluding endpoints) must be clear of stacks and collapsed
 *   spaces; markers are allowed on the path.
 * - Landing is allowed on:
 *   - Empty spaces;
 *   - Spaces containing any marker (own or opponent) - per RR-CANON-R091/R092.
 *     Landing on a marker removes it and eliminates a ring from the cap.
 * - Landing on an existing stack is NOT allowed (stacks block the ray).
 */
export function enumerateSimpleMoveTargetsFromStack(
  boardType: BoardType,
  from: Position,
  player: number,
  board: MovementBoardAdapters
): SimpleMoveTarget[] {
  if (board.edges) {
    const plane = planeAround(board, from);
    return enumerateSimpleMoveTargetsFromStack(boardType, from, player, plane).map(({ to }) => ({
      from,
      ...squareAndDirection(from, to),
    }));
  }

  const stack = board.getStackAt(from);
  if (!stack || stack.controllingPlayer !== player || stack.stackHeight <= 0) {
    return [];
  }

  const isHex = boardType === 'hexagonal' || boardType === 'hex8';
  const fromZ = isHex ? (typeof from.z === 'number' ? from.z : -from.x - from.y) : 0;
  const minDistance = stack.stackHeight;
  const directions = getMovementDirectionsForBoardType(boardType);
  const results: SimpleMoveTarget[] = [];

  for (const dir of directions) {
    // Walk outward step-by-step along this ray in O(L). Because any invalid,
    // collapsed, or stack-occupied cell terminates the ray immediately, every
    // earlier cell 1..(step-1) is already proven unobstructed, and along every
    // canonical direction the board distance equals `step`.
    for (let step = 1; ; step += 1) {
      const to: Position =
        dir.z !== undefined
          ? {
              x: from.x + dir.x * step,
              y: from.y + dir.y * step,
              z: fromZ + dir.z * step,
            }
          : {
              x: from.x + dir.x * step,
              y: from.y + dir.y * step,
            };

      if (!board.isValidPosition(to)) {
        break; // Off board along this ray.
      }

      if (board.isCollapsedSpace(to)) {
        break; // Cannot move into or pass through collapsed territory.
      }

      const landingStack = board.getStackAt(to);
      if (landingStack && landingStack.stackHeight > 0) {
        // Landing on or passing through an existing stack is NOT allowed.
        // Rule 8.1: "Cannot pass through other rings or stacks"
        // Rule 8.2: "Landing on ... empty or occupied by a single marker"
        break;
      }

      // Empty space or marker-only cell (RR-CANON-R091/R092).
      if (step >= minDistance) {
        results.push({ from, to });
      }
    }
  }

  return results;
}
