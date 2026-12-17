import { addMarker, addStack, createTestGameState } from '../utils/fixtures';
import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { validateMoveWithFSM } from '../../src/shared/engine/fsm/FSMAdapter';
import type { BoardType, Move } from '../../src/shared/types/game';

const boards: BoardType[] = ['square8', 'hex8', 'square19', 'hexagonal'];
function line(boardType: BoardType) {
  const game = createTestGameState({
    boardType,
    currentPhase: 'line_processing',
    currentPlayer: 1,
    gameStatus: 'active',
  });
  const pos = (x: number, y = 0) =>
    boardType.startsWith('hex') ? { x: x - 2, y, z: 2 - x - y } : { x, y };
  addStack(game.board, pos(1, 2), 1, 2);
  addStack(game.board, pos(3, 1), 2, 2);
  for (let i = 0; i < 5; i++) addMarker(game.board, pos(i), 1);
  const moves = getValidMoves(game);
  const all = moves.find((m) => m.collapsedMarkers?.length === 5)!;
  const segment = moves.find((m) => m.collapsedMarkers?.length === 4)!;
  return { game, all, segment, pos };
}

describe.each(boards)('R121–123 line decisions on %s', (board) => {
  it('permits a minimum contiguous segment or full collapse and a single ring', () => {
    const { game, all, segment } = line(board);
    const partial = processTurn(game, segment).nextState;
    expect(partial.board.collapsedSpaces.size).toBe(4);
    expect(partial.pendingLineRewardElimination).toBeFalsy();
    const pending = processTurn(game, all).nextState;
    expect(pending.board.collapsedSpaces.size).toBe(5);
    expect(pending.pendingLineRewardElimination).toBe(true);
    const [pay] = getValidMoves(pending);
    const next = processTurn(pending, pay).nextState;
    expect(next.players[0].eliminatedRings).toBe(1);
    expect(next.pendingLineRewardElimination).toBeFalsy();
  });
  it('rejects false passes, invented lines and invalid segments before applying', () => {
    const { game, all, pos, segment } = line(board);
    const declared = all.formedLines![0];
    const cells = declared.positions;
    const bogus: Partial<Move>[] = [
      { type: 'no_line_action' },
      { formedLines: [] },
      { formedLines: [declared, declared] },
      { formedLines: [{ ...declared, player: 2 }] },
      { formedLines: [{ ...declared, length: 6 }] },
      { formedLines: [{ ...declared, positions: [pos(3, 1), ...cells.slice(1)] }] },
      { collapsedMarkers: [cells[0], cells[1], cells[3], cells[4]] },
      { collapsedMarkers: [cells[0], ...cells.slice(0, 3)] },
      { collapsedMarkers: [pos(3, 1)] },
      { collapsedMarkers: [] },
      { type: 'process_line', collapsedMarkers: segment.collapsedMarkers },
      { type: 'eliminate_rings_from_stack', to: pos(1, 2), eliminationContext: 'line' },
    ];
    for (const update of bogus) {
      const bad = { ...all, ...update } as Move;
      expect(validateMoveWithFSM(game, bad).valid).toBe(false);
      expect(() => processTurn(game, bad)).toThrow();
    }
    expect(game.board.collapsedSpaces.size).toBe(0);
  });
  it('cannot change the payment, repeat the line or skip a debt', () => {
    const { game, all, pos } = line(board);
    const pending = processTurn(game, all).nextState;
    const [pay] = getValidMoves(pending);
    const bogus: Partial<Move>[] = [
      { eliminationContext: 'territory' },
      { eliminationContext: 'recovery' },
      { eliminatedRings: [{ player: 1, count: 2 }] },
      { eliminatedRings: [{ player: 2, count: 1 }] },
      { to: pos(3, 1) },
      { type: 'no_line_action' },
      all,
    ];
    const missing = { ...pay };
    delete missing.eliminationContext;
    for (const bad of [missing, ...bogus.map((update) => ({ ...pay, ...update }) as Move)]) {
      expect(validateMoveWithFSM(pending, bad).valid).toBe(false);
      expect(() => processTurn(pending, bad)).toThrow();
    }
    expect(pending.players[0].eliminatedRings).toBe(0);
  });
});
