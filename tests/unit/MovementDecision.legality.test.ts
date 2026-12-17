import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { validateMoveWithFSM } from '../../src/shared/engine/fsm/FSMAdapter';
import { positionToString, type BoardType, type Move } from '../../src/shared/types/game';
import { createTestGameState, addStack, addMarker } from '../utils/fixtures';

describe.each<BoardType>(['square8', 'hex8', 'square19', 'hexagonal'])(
  'R090–092 movement on %s',
  (boardType) => {
    function setup() {
      const state = createTestGameState({ boardType, currentPhase: 'movement', currentPlayer: 1 });
      const pos = (x: number, y = 0) =>
        boardType.startsWith('hex') ? { x, y, z: -x - y } : { x, y };
      addStack(state.board, pos(0), 1, 2);
      addStack(state.board, pos(1), 2);
      addStack(state.board, pos(0, 3), 1);
      state.board.collapsedSpaces.set(positionToString(pos(0, 1)), 1);
      const move: Move = {
        id: 'walk',
        type: 'move_stack',
        player: 1,
        from: pos(0),
        to: pos(2, 2),
        timestamp: new Date(0),
        thinkTime: 0,
        moveNumber: 1,
      };
      return { state, move, pos };
    }
    it('crosses and lands on markers, including the cap price', () => {
      const { state, move, pos } = setup();
      const legal = boardType.startsWith('hex') ? pos(2, -2) : pos(2, 2);
      addMarker(state.board, boardType.startsWith('hex') ? pos(1, -1) : pos(1, 1), 2);
      addMarker(state.board, legal, 1);
      const result = processTurn(state, { ...move, to: legal }).nextState;
      expect(result.board.stacks.get(positionToString(legal))?.stackHeight).toBe(1);
      expect(result.players[0].eliminatedRings).toBe(1);
      expect(result.board.markers.has(positionToString(legal))).toBe(false);
    });
    it('accepts every generated move and validates each origin', () => {
      const { state } = setup();
      const moves = getValidMoves(state).filter((m) => m.type === 'move_stack');
      expect(moves.length).toBeGreaterThan(0);
      for (const m of moves) expect(validateMoveWithFSM(state, m).valid).toBe(true);
    });
    it.each([
      'short',
      'blocked',
      'collapsed',
      'occupied',
      'same',
      'bent',
      'off',
      'other',
      'wrong stack',
      'noop',
      'fractional',
      'alias',
    ])('rejects %s before mutation', (kind) => {
      const { state, move, pos } = setup();
      const direct = boardType.startsWith('hex') ? pos(2, -2) : pos(2, 2);
      move.to = direct;
      switch (kind) {
        case 'short':
          move.to = boardType.startsWith('hex') ? pos(1, -1) : pos(1, 1);
          break;
        case 'blocked':
          move.to = pos(2);
          break;
        case 'collapsed':
          move.to = pos(0, 2);
          break;
        case 'occupied':
          move.to = pos(0, 3);
          break;
        case 'same':
          move.to = pos(0);
          break;
        case 'bent':
          move.to = pos(2, 1);
          break;
        case 'off':
          move.to = pos(20);
          break;
        case 'other':
          move.from = pos(1);
          move.to = pos(2);
          break;
        case 'wrong stack':
          state.mustMoveFromStackKey = positionToString(pos(0, 3));
          break;
        case 'noop':
          move.type = 'no_movement_action';
          delete move.from;
          move.to = pos(0);
          break;
        case 'fractional':
          move.to = boardType.startsWith('hex') ? pos(2.5, -2.5) : pos(2.5, 2.5);
          break;
        case 'alias':
          move.to = boardType.startsWith('hex') ? { x: 2, y: -2 } : { x: 2, y: 2, z: 0 };
          break;
      }
      const before = [...state.board.stacks.keys()];
      expect(() => processTurn(state, move)).toThrow(/movement|stack|position|board/i);
      expect(validateMoveWithFSM(state, move).valid).toBe(false);
      expect([...state.board.stacks.keys()]).toEqual(before);
      expect(state.moveHistory).toHaveLength(0);
    });
  }
);
