import { validateMoveWithFSM } from '../../src/shared/engine/fsm/FSMAdapter';
import { validateCapture } from '../../src/shared/engine/aggregates/CaptureAggregate';
import { processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { positionToString, type Move, type Position } from '../../src/shared/types/game';
import { createTestGameState, addStack } from '../utils/fixtures';

describe.each(['hex8', 'hexagonal', 'square8', 'square19'] as const)(
  'Capture legality on %s',
  (boardType) => {
    const hex = boardType.startsWith('hex');
    const pos = (x: number, y = 0): Position => (hex ? { x, y, z: -x - y } : { x, y });
    function setup() {
      const state = createTestGameState({
        boardType,
        currentPhase: 'movement',
        gameStatus: 'active',
        currentPlayer: 1,
      });
      addStack(state.board, pos(0), 1, 3);
      addStack(state.board, pos(1), 2);
      const move: Move = {
        id: 'jump',
        type: 'overtaking_capture',
        player: 1,
        from: pos(0),
        captureTarget: pos(1),
        to: pos(3),
        timestamp: new Date(0),
        moveNumber: 1,
        thinkTime: 0,
      };
      return { state, move };
    }
    it('allows a straight segment exactly as long as the attacker is high', () => {
      const { state, move } = setup();
      expect(validateMoveWithFSM(state, move).valid).toBe(true);
      const next = processTurn(state, move).nextState;
      expect(next.board.stacks.get(positionToString(pos(3)))?.stackHeight).toBe(4);
      expect(next.board.stacks.has(positionToString(pos(1)))).toBe(false);
    });

    it.each(['capture', 'chain_capture'] as const)(
      'refuses %s without a prior landing',
      (phase) => {
        const { state, move } = setup();
        state.currentPhase = phase;
        if (phase === 'chain_capture') move.type = 'continue_capture_segment';
        expect(() => processTurn(state, move)).toThrow(/capture/i);
      }
    );

    it.each([
      'short',
      'bent',
      'fractional',
      'blocked',
      'occupied',
      'cap',
      'placement',
      'post-move',
      'continuation',
    ])('rejects %s before mutation', (kind) => {
      const { state, move } = setup();
      const other = pos(0, 2);
      switch (kind) {
        case 'short':
          move.to = pos(2);
          break;
        case 'bent':
          move.to = pos(3, hex ? -1 : 1);
          break;
        case 'fractional':
          move.to = pos(3.5);
          break;
        case 'blocked':
          state.board.collapsedSpaces.set(positionToString(pos(2)), 2);
          break;
        case 'occupied':
          addStack(state.board, pos(3), 1);
          break;
        case 'cap':
          addStack(state.board, pos(1), 2, 4);
          break;
        case 'placement':
          addStack(state.board, other, 1);
          state.mustMoveFromStackKey = positionToString(other);
          break;
        case 'post-move':
          addStack(state.board, other, 1);
          state.currentPhase = 'capture';
          state.moveHistory = [
            { ...move, type: 'move_stack', to: other, from: pos(0, 3), captureTarget: undefined },
          ];
          break;
        case 'continuation':
          addStack(state.board, other, 1);
          state.currentPhase = 'chain_capture';
          state.chainCapturePosition = other;
          move.type = 'continue_capture_segment';
          break;
      }
      const before = Array.from(state.board.stacks.entries());
      expect(() => processTurn(state, move)).toThrow(/capture/i);
      expect(validateMoveWithFSM(state, move).valid).toBe(false);
      expect(
        validateCapture(state, {
          type: 'OVERTAKING_CAPTURE',
          playerId: 1,
          from: move.from!,
          captureTarget: move.captureTarget!,
          to: move.to,
        }).valid
      ).toBe(false);
      expect(Array.from(state.board.stacks.entries())).toEqual(before);
    });
  }
);
