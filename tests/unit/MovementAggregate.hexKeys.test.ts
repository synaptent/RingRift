import type { GameState as EngineState } from '../../src/shared/engine/types';
import { validateMovement as validateAction } from '../../src/shared/engine/validators/MovementValidator';
import { GameEngine } from '../../src/shared/engine/GameEngine';
import { hasAnyGlobalMovementOrCapture } from '../../src/shared/engine/globalActions';
import {
  applySimpleMovement,
  mutateMovement,
  validateMovement,
} from '../../src/shared/engine/aggregates/MovementAggregate';
import {
  getValidMoves,
  processTurn,
  validateMove,
} from '../../src/shared/engine/orchestration/turnOrchestrator';
import type { Move, Position } from '../../src/shared/types/game';
import { addMarker, addStack, createTestGameState } from '../utils/fixtures';

const axial = (x: number): Position => ({ x, y: 0 });
const cube = (x: number): Position => ({ x, y: 0, z: -x || 0 });
const action = { type: 'MOVE_STACK' as const, playerId: 1, from: cube(-3), to: cube(1) };

describe.each(['hex8', 'hexagonal'] as const)(
  '%s movement and capture choices on axial saves',
  (boardType) => {
    function opening() {
      return createTestGameState({ boardType, currentPlayer: 1, currentPhase: 'movement' });
    }

    it('keeps axial actions in the legacy validator but checks the required stack', () => {
      const state = opening();
      addStack(state.board, axial(-3), 1);
      addStack(state.board, cube(3), 1);
      const pair = { ...action, from: axial(-3), to: axial(1) };
      expect(validateAction(state, pair).valid).toBe(true);
      expect(validateAction(state, { ...pair, to: cube(1) }).valid).toBe(true);
      state.mustMoveFromStackKey = '3,0,-3';
      expect(validateAction(state, pair).valid).toBe(false);
      expect(validateMovement(state, action).valid).toBe(false);
    });

    it('offers a jump over an axial stack without letting an ordinary move pass through it', () => {
      const state = opening();
      addStack(state.board, cube(-3), 1);
      addStack(state.board, axial(-2), 2);
      const moves = getValidMoves(state);
      expect(moves.some((m) => m.type === 'overtaking_capture' && m.to.x === 1)).toBe(true);
      expect(moves.some((m) => m.type === 'move_stack' && m.to.y === 0 && m.to.x >= -2)).toBe(
        false
      );
      expect(validateMovement(state, action).valid).toBe(false);
    });

    it('treats a ring of collapsed neighbors as blocking movement and captures', () => {
      const state = opening();
      addStack(state.board, cube(0), 1);
      for (const key of ['0,1', '1,0', '1,-1', '0,-1', '-1,0', '-1,1'])
        state.board.collapsedSpaces.set(key, 2);
      expect(hasAnyGlobalMovementOrCapture(state, 1)).toBe(false);
      expect(getValidMoves(state).map((m) => m.type)).toEqual(['no_movement_action']);
      expect(validateMovement(state, { ...action, from: cube(0) }).valid).toBe(false);
    });

    it('emits usable cube actions for the required stack, including after an axial save', () => {
      const state = opening();
      state.mustMoveFromStackKey = '-3,0';
      addStack(state.board, axial(-3), 1);
      addStack(state.board, axial(-2), 2);
      addStack(state.board, cube(2), 1);
      const moves = getValidMoves(state);
      expect(moves.some((m) => m.type === 'overtaking_capture')).toBe(true);
      expect(moves.some((m) => m.type === 'move_stack')).toBe(true);
      for (const move of moves) {
        expect(move.from).toEqual(cube(-3));
        expect(validateMove(state, move).valid).toBe(true);
      }
      expect(validateMovement(state, { ...action, from: cube(2) }).valid).toBe(false);
      const move = moves.find((m) => m.type === 'move_stack' && m.to.y === 1 && m.to.x === -3);
      if (!move) throw new Error('Missing move from the stored stack');
      const next = processTurn(state, move).nextState;
      expect(next.board.stacks.has('-3,0')).toBe(false);
      expect(next.board.stacks.get('-3,1,2')?.rings).toEqual([1]);
    });

    it('finds the optional capture from a prior axial landing and no other stack', () => {
      const state = opening();
      addStack(state.board, axial(-3), 1);
      addStack(state.board, axial(-2), 2);
      addStack(state.board, cube(2), 1);
      state.currentPhase = 'capture';
      const last: Move = {
        type: 'move_stack',
        from: cube(-4),
        to: axial(-3),
        player: 1,
        moveNumber: 1,
        thinkTime: 0,
        timestamp: new Date(),
        id: 'saved',
      };
      state.moveHistory = [last];
      const captures = getValidMoves(state).filter((m) => m.type === 'overtaking_capture');
      expect(captures.length).toBeGreaterThan(0);
      for (const move of captures) {
        expect(move.from).toEqual(cube(-3));
        expect(validateMove(state, move).valid).toBe(true);
      }
    });

    it.each(['orchestrator', 'simple', 'aggregate', 'action'])(
      'handles intermediate and landing markers once via %s',
      (entry) => {
        const state = opening();
        addStack(state.board, cube(-3), 1, 2);
        addMarker(state.board, axial(-2), 1);
        addMarker(state.board, axial(-1), 2);
        addMarker(state.board, axial(1), 2);
        const engine = new GameEngine(state as EngineState);
        const next = (() => {
          if (entry === 'orchestrator') {
            const move = getValidMoves(state).find(
              (m) => m.type === 'move_stack' && m.to.x === 1 && m.to.y === 0
            );
            if (!move) throw new Error('Missing move onto opponent marker');
            return processTurn(state, move).nextState;
          }
          if (entry === 'aggregate') return mutateMovement(state, action);
          if (entry === 'action') {
            expect(engine.processAction(action).type).toBe('ACTION_PROCESSED');
            return engine.getGameState();
          }
          return applySimpleMovement(state, { from: action.from, to: action.to, player: 1 })
            .nextState;
        })();
        expect(next.board.collapsedSpaces.get('-2,0')).toBe(1);
        expect(next.board.markers.get('-1,0')?.player).toBe(1);
        expect(next.board.markers.has('1,0')).toBe(false);
        expect(next.board.stacks.get('1,0,-1')?.rings).toEqual([1]);
        expect(next.totalRingsEliminated).toBe(1);
        expect(next.players[0].territorySpaces).toBe(1);
        expect(state.board.markers.get('-1,0')?.player).toBe(2);
        expect(state.board.collapsedSpaces.size).toBe(0);
      }
    );
  }
);

it('applies passed marker effects on a square board through the action engine', () => {
  const state = createTestGameState({
    boardType: 'square8',
    currentPlayer: 1,
    currentPhase: 'movement',
  });
  addStack(state.board, axial(0), 1);
  addMarker(state.board, axial(1), 1);
  addMarker(state.board, axial(2), 2);
  const engine = new GameEngine(state as EngineState);
  expect(engine.processAction({ ...action, from: axial(0), to: axial(3) }).type).toBe(
    'ACTION_PROCESSED'
  );
  const next = engine.getGameState();
  expect(next.board.collapsedSpaces.get('1,0')).toBe(1);
  expect(next.board.markers.get('2,0')?.player).toBe(1);
  expect(next.board.stacks.get('3,0')?.rings).toEqual([1]);
  expect(next.players[0].territorySpaces).toBe(1);
  expect(state.board.markers.size).toBe(2);
});
