import type { BoardState, BoardType, Position } from '../types/game';
import type { MovementBoardView } from './core';
import { positionKeys, storedKey } from './positionKeys';
import { isValidPosition } from './validators/utils';

/** Only a valid cube triple and the corresponding axial pair share a hex cell. */
export function matchesStackKey(pos: Position, key: string, type: BoardType): boolean {
  return positionKeys(pos, type).includes(key);
}

/** Movement, jump validation and chain searches must see the same occupied cells. */
export function createMovementBoardView(board: BoardState) {
  return {
    edges: board.edges,
    isValidPosition: (pos) => isValidPosition(pos, board.type, board.size),
    isCollapsedSpace: (pos) =>
      board.collapsedSpaces.has(storedKey(board.collapsedSpaces, pos, board.type)),
    getStackAt: (pos) => {
      const key = storedKey(board.stacks, pos, board.type);
      const stack = board.stacks.get(key);
      if (!stack) return undefined;
      const { controllingPlayer, stackHeight } = stack;
      // No stack is tall enough to jump a ring that was left there this turn.
      const capHeight = board.leftRings?.includes(key) ? Infinity : stack.capHeight;
      return { controllingPlayer, capHeight, stackHeight };
    },
    getMarkerOwner: (pos) => board.markers.get(storedKey(board.markers, pos, board.type))?.player,
  } satisfies MovementBoardView;
}
