import type { GameState, Move, Position } from '../../src/shared/types/game';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { addMarker, addStack, createTestMove } from '../utils/fixtures';

/** Give a square-board scenario a real R143 option and an outside stack. */
export function addCornerClaim(state: GameState, actionTaken = true): Move {
  const { board, currentPlayer } = state;
  const x = board.size - 1;
  // One stack pays, so the claim must be allowed to cost the last one.
  delete state.rulesOptions?.territoryClaim;
  addMarker(board, { x, y: 1 }, currentPlayer);
  addMarker(board, { x: x - 1, y: 0 }, currentPlayer);
  let payer = [...board.stacks.values()].find((s) => s.controllingPlayer === currentPlayer);
  if (!payer) {
    addStack(board, { x: 4, y: 4 }, currentPlayer);
    payer = board.stacks.get('4,4')!;
  }
  if (actionTaken && !state.moveHistory.length) {
    state.moveHistory = [
      createTestMove(currentPlayer, {
        type: 'move_stack',
        from: { x: 2, y: 4 },
        to: payer.position,
      }) as Move,
    ];
  }
  const claim = getValidMoves(state).find(
    (m) =>
      m.type === 'choose_territory_option' &&
      m.disconnectedRegions?.[0]?.spaces.some((p) => p.x === x && p.y === 0)
  );
  if (!claim) throw new Error('Expected a claimable top-right corner');
  return claim;
}

/** Enclose each declared region with actual orthogonally adjacent markers. */
export function surroundRegions(state: GameState, ...regions: { spaces: Position[] }[]) {
  const cells = regions.flatMap((r) => r.spaces);
  for (const pos of cells) {
    for (const [dx, dy] of [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
    ]) {
      const x = pos.x + dx;
      const y = pos.y + dy;
      if (!cells.some((p) => p.x === x && p.y === y))
        addMarker(state.board, { x, y }, state.currentPlayer);
    }
  }
}
