/**
 * A process_line on an overlength line (from older records and Python AIs)
 * collapses the whole line, as in Python. It used to be a no-op that left
 * the game stuck in line_processing.
 */
import { applyProcessLineDecision } from '../../src/shared/engine/aggregates/LineAggregate';
import { createTestGameState } from '../utils/fixtures';
import type { Move } from '../../src/shared/types/game';

describe('process_line on an overlength line', () => {
  it('collapses every marker of the line', () => {
    const state = createTestGameState({ numPlayers: 2, boardType: 'square8' });
    state.currentPhase = 'line_processing';
    state.currentPlayer = 1;
    const positions = [0, 1, 2, 3, 4].map((x) => ({ x, y: 0 }));
    for (const p of positions) {
      state.board.markers.set(`${p.x},${p.y}`, { position: p, player: 1, type: 'regular' } as any);
    }
    state.board.stacks.set('7,7', {
      position: { x: 7, y: 7 },
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 1,
      composition: [{ player: 1, count: 1 }],
      rings: [1],
    } as any);
    const line = { player: 1, positions, length: 5, direction: { x: 1, y: 0 } };
    state.board.formedLines = [line as any];

    const move = {
      id: 'pl',
      type: 'process_line',
      player: 1,
      to: positions[0],
      formedLines: [line],
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: 1,
    } as unknown as Move;

    const { nextState, pendingLineRewardElimination } = applyProcessLineDecision(state, move);

    for (const p of positions) {
      expect(nextState.board.collapsedSpaces.get(`${p.x},${p.y}`)).toBe(1);
    }
    expect(pendingLineRewardElimination).toBe(true);
  });
});
