import type { GameState as EngineState } from '../../src/shared/engine/types';
import { GameEngine } from '../../src/shared/engine/GameEngine';
import {
  applyCaptureSegment,
  enumerateAllCaptureMoves,
  validateCapture,
} from '../../src/shared/engine/aggregates/CaptureAggregate';
import {
  getValidMoves,
  processTurn,
  validateMove,
} from '../../src/shared/engine/orchestration/turnOrchestrator';
import { validateCapture as validateAction } from '../../src/shared/engine/validators/CaptureValidator';
import { positionToString, type Position } from '../../src/shared/types/game';
import { addMarker, addStack, createTestGameState } from '../utils/fixtures';

const axial = (x: number): Position => ({ x, y: 0 });
const cube = (x: number): Position => ({ x, y: 0, z: -x || 0 });
const capture = (from: number, target: number, to: number) => ({
  type: 'OVERTAKING_CAPTURE' as const,
  playerId: 1,
  from: cube(from),
  captureTarget: cube(target),
  to: cube(to),
});

describe.each(['hex8', 'hexagonal'] as const)('%s captures with legacy axial keys', (boardType) => {
  function opening() {
    return createTestGameState({ boardType, currentPlayer: 1, currentPhase: 'movement' });
  }

  it.each(['move', 'capture'])(
    'supports a %s from a freshly capped axial stack in the action engine',
    (choice) => {
      const state = opening();
      state.currentPhase = 'ring_placement';
      addStack(state.board, axial(-3), 2);
      addStack(state.board, cube(-2), 2);
      const engine = new GameEngine(state as EngineState);
      expect(
        engine.processAction({ type: 'PLACE_RING', playerId: 1, position: axial(-3), count: 1 })
          .type
      ).toBe('ACTION_PROCESSED');
      const to = choice === 'move' ? { x: -3, y: 2, z: 1 } : cube(-1);
      const result =
        choice === 'move'
          ? engine.processAction({ type: 'MOVE_STACK', playerId: 1, from: axial(-3), to })
          : engine.processAction(capture(-3, -2, -1));
      expect(result.type).toBe('ACTION_PROCESSED');
      const next = engine.getGameState();
      expect(next.board.stacks.has('-3,0')).toBe(false);
      expect(next.board.stacks.get(positionToString(to))?.rings).toEqual(
        choice === 'move' ? [1, 2] : [1, 2, 2]
      );
      expect(state.board.stacks.get('-3,0')?.rings).toEqual([2]);
    }
  );

  it('enumerates and applies a segment against a stored target without losing its remaining rings', () => {
    const state = opening();
    addStack(state.board, axial(-3), 1, 2);
    addStack(state.board, axial(-2), 2, 2);
    const move = getValidMoves(state).find(
      (m) => m.type === 'overtaking_capture' && m.to.x === -1 && m.to.y === 0
    );
    if (!move) throw new Error('Missing capture on saved stack');
    expect(move.from).toEqual(cube(-3));
    expect(validateMove(state, move).valid).toBe(true);
    const next = processTurn(state, move).nextState;
    expect(next.board.stacks.get('-1,0,1')?.rings).toEqual([1, 1, 2]);
    expect(next.board.stacks.get('-2,0')?.rings).toEqual([2]);
    expect(next.board.stacks.size).toBe(2);
    expect(state.board.stacks.get('-2,0')?.rings).toEqual([2, 2]);
  });

  it.each([-2, 0, 1])(
    'rejects both kinds of axial blocker at x=%i before, after or on the landing',
    (x) => {
      for (const blocker of ['stack', 'collapsed']) {
        const state = opening();
        addStack(state.board, cube(-3), 1);
        addStack(state.board, cube(-1), 2);
        if (blocker === 'stack') addStack(state.board, axial(x), 2);
        else state.board.collapsedSpaces.set(positionToString(axial(x)), 2);
        const action = capture(-3, -1, 1);
        expect(validateCapture(state, action).valid).toBe(false);
        expect(validateAction(state as EngineState, action).valid).toBe(false);
        expect(
          enumerateAllCaptureMoves(state, 1).some((m) => m.captureTarget?.x === -1 && m.to.x === 1)
        ).toBe(false);
        const engine = new GameEngine(state as EngineState);
        expect(engine.processAction(action).type).toBe('ERROR_OCCURRED');
        expect(engine.getGameState()).toBe(state);
      }
    }
  );

  it('accounts for passed and landing markers exactly once and stops after a change of control', () => {
    const state = opening();
    addStack(state.board, cube(-3), 1);
    addStack(state.board, cube(0), 2);
    addStack(state.board, cube(3), 2);
    addMarker(state.board, axial(-2), 1);
    addMarker(state.board, axial(1), 2);
    addMarker(state.board, axial(2), 2);
    const { nextState: next, chainContinuationRequired } = applyCaptureSegment(state, {
      from: cube(-3),
      target: cube(0),
      landing: cube(2),
      player: 1,
    });
    expect(next.board.markers.has('-2,0')).toBe(false);
    expect(next.board.collapsedSpaces.get('-2,0')).toBe(1);
    expect(next.players[0].territorySpaces).toBe(1);
    expect(next.board.markers.get('1,0')?.player).toBe(1);
    expect(next.board.markers.has('2,0')).toBe(false);
    expect(next.board.stacks.get('2,0,-2')?.rings).toEqual([2]);
    expect(next.totalRingsEliminated).toBe(1);
    expect(next.players[0].eliminatedRings).toBe(1);
    expect(chainContinuationRequired).toBe(false);
    expect(state.board.markers.size).toBe(3);
    expect(state.players[0].eliminatedRings).toBe(0);
  });

  it('requires a continuation to an axial target in both hosts and after restoring the chain', () => {
    const state = opening();
    addStack(state.board, cube(-3), 1);
    addStack(state.board, cube(-2), 2);
    addStack(state.board, axial(0), 2);
    const engine = new GameEngine(state as EngineState);
    expect(engine.processAction(capture(-3, -2, -1)).type).toBe('ACTION_PROCESSED');
    expect(engine.getGameState().currentPhase).toBe('chain_capture');
    const continued = new GameEngine(engine.getGameState());
    expect(continued.processAction({ ...capture(-1, 0, 1), type: 'CONTINUE_CHAIN' }).type).toBe(
      'ACTION_PROCESSED'
    );
    expect(continued.getGameState().board.stacks.get('1,0,-1')?.rings).toEqual([1, 2, 2]);
    const move = getValidMoves(state).find((m) => m.type === 'overtaking_capture' && m.to.x === -1);
    if (!move) throw new Error('Missing opening segment');
    const after = processTurn(state, move).nextState;
    expect(after.currentPhase).toBe('chain_capture');
    const restored = { ...after, chainCapturePosition: axial(-1) };
    const segment = getValidMoves(restored).find(
      (m) => m.type === 'continue_capture_segment' && m.to.x === 1
    );
    if (!segment) throw new Error('Missing mandatory continuation');
    expect(validateMove(restored, segment).valid).toBe(true);
    expect(processTurn(restored, segment).nextState.board.stacks.get('1,0,-1')?.rings).toEqual([
      1, 2, 2,
    ]);
  });
});
