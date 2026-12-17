import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { validateMoveWithFSM } from '../../src/shared/engine/fsm/FSMAdapter';
import {
  positionToString,
  BOARD_CONFIGS,
  type BoardType,
  type Move,
} from '../../src/shared/types/game';
import { createTestGameState, addStack, addMarker } from '../utils/fixtures';

describe.each<BoardType>(['square8', 'hex8', 'square19', 'hexagonal'])(
  'R080–082 placement on %s',
  (boardType) => {
    function setup() {
      const state = createTestGameState({
        boardType,
        currentPhase: 'ring_placement',
        currentPlayer: 1,
      });
      const hex = boardType.startsWith('hex');
      const pos = (x: number, y = 0) => (hex ? { x, y, z: -x - y } : { x, y });
      state.players[0].ringsInHand = BOARD_CONFIGS[boardType].ringsPerPlayer;
      const move: Move = {
        id: 'place',
        type: 'place_ring',
        player: 1,
        to: pos(0),
        timestamp: new Date(0),
        thinkTime: 0,
        moveNumber: 1,
      };
      return { state, move, pos, hex };
    }

    it.each([undefined, 1, 2, 3])('allows %s rings on a free opening', (count) => {
      const { state, move } = setup();
      if (count !== undefined) move.placementCount = count;
      const result = processTurn(state, move).nextState;
      expect(result.board.stacks.get(positionToString(move.to))?.stackHeight).toBe(count ?? 1);
      expect(result.players[0].ringsInHand).toBe(state.players[0].ringsInHand - (count ?? 1));
    });

    it.each([
      'zero',
      'negative',
      'large',
      'fraction',
      'supply',
      'occupied',
      'collapsed',
      'marker',
      'off',
      'alias',
      'dead',
      'skip',
      'noop',
    ])('rejects %s without spending rings', (kind) => {
      const { state, move, pos, hex } = setup();
      const key = positionToString(move.to);
      switch (kind) {
        case 'zero':
          move.placementCount = 0;
          break;
        case 'negative':
          move.placementCount = -1;
          break;
        case 'large':
          move.placementCount = 4;
          break;
        case 'fraction':
          move.placementCount = 1.5;
          break;
        case 'supply':
          state.players[0].ringsInHand = 1;
          move.placementCount = 2;
          break;
        case 'occupied':
          addStack(state.board, move.to, 2);
          move.placementCount = 2;
          break;
        case 'collapsed':
          state.board.collapsedSpaces.set(key, 2);
          break;
        case 'marker':
          addMarker(state.board, move.to, 2);
          break;
        case 'off':
          move.to = pos(20);
          break;
        case 'alias':
          move.to = hex ? { x: 0, y: 0 } : { x: 0, y: 0, z: 0 };
          break;
        case 'dead':
          for (const x of [-1, 0, 1])
            for (const y of [-1, 0, 1]) {
              if ((x || y) && (hex ? Math.abs(x + y) < 2 : x >= 0 && y >= 0))
                state.board.collapsedSpaces.set(positionToString(pos(x, y)), 2);
            }
          break;
        case 'skip':
          move.type = 'skip_placement';
          break;
        case 'noop':
          move.type = 'no_placement_action';
          break;
      }
      const prior = state.players[0].ringsInHand;
      expect(() => processTurn(state, move)).toThrow(/placement|ring|position|board/i);
      expect(validateMoveWithFSM(state, move).valid).toBe(false);
      expect(state.players[0].ringsInHand).toBe(prior);
      expect(state.moveHistory).toHaveLength(0);
    });

    it('allows the recovery exception with rings still in hand', () => {
      const { state, pos } = setup();
      state.players[0].ringsInHand--;
      addStack(state.board, pos(0), 2);
      Object.assign(state.board.stacks.get(positionToString(pos(0)))!, {
        rings: [2, 1],
        stackHeight: 2,
      });
      addMarker(state.board, pos(3), 1);
      const skip = getValidMoves(state).find((m) => m.type === 'skip_placement')!;
      expect(skip).toBeDefined();
      expect(processTurn(state, skip).nextState.currentPhase).toBe('movement');
    });
  }
);
