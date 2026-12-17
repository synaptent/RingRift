import bundle from '../fixtures/contract-vectors/v2/forced_elimination.vectors.json';
import {
  deserializeGameState,
  type SerializedGameState,
} from '../../src/shared/engine/contracts/serialization';
import { validateMoveWithFSM } from '../../src/shared/engine/fsm/FSMAdapter';
import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import type { Move } from '../../src/shared/types/game';

function trapped() {
  const input = bundle.vectors.find(
    (v) => v.id === 'forced_elimination.anm_guard.hexagonal'
  )!.input;
  const s = deserializeGameState(input.state as unknown as SerializedGameState);
  const moves = getValidMoves(s);
  expect(moves).toHaveLength(1);
  return { s, move: moves[0] };
}

describe('R205–206 forced elimination choices', () => {
  it('takes every ring in the exposed cap even without a receipt', () => {
    const { s, move } = trapped();
    delete move.eliminatedRings;
    delete move.eliminationFromStack;
    const next = processTurn(s, move).nextState;
    expect(next.players[0].eliminatedRings).toBe(2);
    expect(next.currentPlayer).toBe(2);
    expect(next.board.stacks.has('0,0,0')).toBe(false);
    expect(next.board.stacks.get('0,3,-3')?.stackHeight).toBe(2);
  });

  it.each([
    'opponent',
    'empty',
    'unblocked',
    'wrong price',
    'wrong player',
    'wrong phase',
    'recovery',
    'line',
  ])('rejects %s before advancing', (kind) => {
    const { s, move } = trapped();
    const m: Move = { ...move };
    switch (kind) {
      case 'opponent':
        m.to = { x: 0, y: 3, z: -3 };
        break;
      case 'empty':
        m.to = { x: 0, y: 2, z: -2 };
        break;
      case 'unblocked':
        s.board.collapsedSpaces.clear();
        expect(getValidMoves(s)).toHaveLength(0);
        break;
      case 'wrong price':
        m.eliminatedRings = [{ player: 1, count: 1 }];
        break;
      case 'wrong player':
        m.player = 2;
        break;
      case 'wrong phase':
        s.currentPhase = 'territory_processing';
        break;
      case 'recovery':
        m.eliminationContext = 'recovery';
        break;
      case 'line':
        m.eliminationContext = 'line';
        break;
    }
    expect(() => processTurn(s, m)).toThrow(/forced|player|turn/i);
    expect(validateMoveWithFSM(s, m).valid).toBe(false);
    expect(s.currentPlayer).toBe(1);
    expect(s.board.stacks.get('0,0,0')?.stackHeight).toBe(2);
  });
});
