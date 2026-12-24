import { AIEngine } from '../../src/server/game/ai/AIEngine';
import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import {
  addStack,
  createTestBoard,
  createTestGameState,
  createTestPlayer,
} from '../utils/fixtures';
import { positionToString } from '../../src/shared/types/game';

describe('local AI fallback in forced elimination', () => {
  it('returns a legal elimination when the AI service has no usable move', () => {
    const board = createTestBoard('square8');
    addStack(board, { x: 0, y: 0 }, 1, 1);
    for (const [x, y] of [
      [1, 0],
      [0, 1],
      [1, 1],
    ])
      addStack(board, { x, y }, 2, 3);
    for (let x = 0; x < 8; x++)
      for (let y = 0; y < 8; y++)
        if (x > 1 || y > 1) board.collapsedSpaces.set(positionToString({ x, y }), 2);
    const state = createTestGameState({
      board,
      players: [createTestPlayer(1, { ringsInHand: 0 }), createTestPlayer(2, { ringsInHand: 0 })],
      currentPlayer: 1,
      currentPhase: 'forced_elimination',
    });
    const legal = getValidMoves(state);
    expect(legal.map((m) => m.type)).toEqual(['forced_elimination']);

    const move = new AIEngine().getLocalFallbackMove(1, state, () => 0);
    expect(move).toMatchObject({ type: 'forced_elimination', player: 1, to: { x: 0, y: 0 } });
    if (!move) throw new Error('no fallback move');
    expect(processTurn(state, move).nextState.board.stacks.has('0,0')).toBe(false);
  });
});
