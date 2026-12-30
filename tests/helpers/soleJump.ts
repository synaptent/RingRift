import { getMovementDirectionsForBoardType } from '../../src/shared/engine/core';
import type { GameState, Position } from '../../src/shared/types/game';
import { addCollapsedSpace, addStack } from '../utils/fixtures';

/** A blocked stack can only move by jumping east. No chain is in progress. */
export function setUpSoleJump(state: GameState) {
  const { board, boardType, players } = state;
  const east = (x: number): Position =>
    boardType === 'square8' ? { x, y: 0 } : { x, y: 0, z: -x };
  const from = east(0);
  const captureTarget = east(1);
  const to = east(2);
  state.currentPhase = 'movement';
  addStack(board, from, 1, 2);
  addStack(board, captureTarget, 2);
  players[0].ringsInHand -= 2;
  players[1].ringsInHand--;
  for (const dir of getMovementDirectionsForBoardType(boardType)) {
    if (dir.x === 1 && dir.y === 0) continue;
    if (boardType === 'square8' && (dir.x < 0 || dir.y < 0)) continue;
    addCollapsedSpace(board, dir, 2);
  }
  addCollapsedSpace(board, east(3), 2);
  players[1].territorySpaces = board.collapsedSpaces.size;
  return { from, to, captureTarget };
}
