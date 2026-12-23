import { GameEngine } from '../../src/shared/engine/GameEngine';
import { validateCapture } from '../../src/shared/engine/aggregates/CaptureAggregate';
import {
  serializeGameState,
  deserializeGameState,
} from '../../src/shared/engine/contracts/serialization';
import type { OvertakingCaptureAction, ContinueChainAction } from '../../src/shared/engine/types';
import type { GameState, Position } from '../../src/shared/types/game';
import { addStack, createTestGameState } from '../utils/fixtures';

function snapshot(engine: GameEngine) {
  // These fixtures start with a full shared state. The action engine exposes
  // a narrower read-only view of that state to its callers.
  return serializeGameState(engine.getGameState() as GameState);
}

function reload(engine: GameEngine) {
  return deserializeGameState(JSON.parse(JSON.stringify(snapshot(engine))));
}

function capture(x: number, from: number, to: number): OvertakingCaptureAction {
  return {
    type: 'OVERTAKING_CAPTURE',
    playerId: 1,
    from: { x, y: from },
    captureTarget: { x, y: from + 1 },
    to: { x, y: to },
  };
}

function continueFrom(x: number, from: number, to: number): ContinueChainAction {
  return { ...capture(x, from, to), type: 'CONTINUE_CHAIN' };
}

// Two independent capture rays. A player may choose either on the first
// segment but must then keep using the stack that just landed (R103).
function opening(boardType: 'square8' | 'hex8' = 'square8') {
  const state = createTestGameState({ boardType, currentPhase: 'movement', currentPlayer: 1 });
  const square = boardType === 'square8';
  const put = (x: number, y: number, owner: number) => {
    const cell: Position = square ? { x, y } : { x, y, z: -x - y };
    addStack(state.board, cell, owner);
  };
  const first = square ? 0 : -3;
  put(0, first, 1);
  put(0, first + 1, 2);
  put(0, first + 3, 2);
  if (square) put(0, 5, 2);
  const other = square ? 5 : -3;
  put(other, 0, 1);
  put(other, 1, 2);
  return state;
}

function start() {
  const engine = new GameEngine(opening());
  expect(engine.processAction(capture(0, 0, 2)).type).toBe('ACTION_PROCESSED');
  expect(engine.getGameState().currentPhase).toBe('chain_capture');
  return engine;
}

function expectRefusal(engine: GameEngine, action: ContinueChainAction | OvertakingCaptureAction) {
  const prior = snapshot(engine);
  expect(engine.processAction(action)).toMatchObject({
    type: 'ERROR_OCCURRED',
    payload: { code: 'CAPTURE_CHAIN_REQUIRED' },
  });
  expect(snapshot(engine)).toEqual(prior);
}

describe('Capture chain restoration (RR-CANON-R103)', () => {
  it('does not switch stacks during an uninterrupted chain', () => {
    expect(new GameEngine(opening()).processAction(capture(5, 0, 2)).type).toBe('ACTION_PROCESSED');
    expectRefusal(start(), continueFrom(5, 0, 2));
  });

  it('publishes the active stack in both the state and its saved contract', () => {
    const engine = start();
    expect(snapshot(engine).chainCapturePosition).toEqual({ x: 0, y: 2 });
    expect(reload(engine).chainCapturePosition).toEqual({ x: 0, y: 2 });
  });

  it.each([continueFrom(5, 0, 2), capture(5, 0, 2)])(
    'preserves rejection of a switch via $type after reopening',
    (action) => {
      const engine = start();
      expectRefusal(engine, action);
      expectRefusal(new GameEngine(reload(engine)), action);
    }
  );

  it('respects a saved marker independently of the engine that created the snapshot', () => {
    const state = reload(start());
    state.chainCapturePosition = { x: 0, y: 2 };
    expect(validateCapture(state, capture(5, 0, 2)).valid).toBe(false);
    expect(validateCapture(state, capture(0, 2, 4)).valid).toBe(true);
    expectRefusal(new GameEngine(state), continueFrom(5, 0, 2));
  });

  it('updates the landing after another jump and clears it on completion', () => {
    const live = start();
    const restored = new GameEngine(reload(live));
    for (const engine of [live, restored]) {
      const second = continueFrom(0, 2, 4);
      expect(engine.processAction(second).type).toBe('ACTION_PROCESSED');
      expect(engine.getGameState().currentPhase).toBe('chain_capture');
      expect(reload(engine).chainCapturePosition).toEqual(second.to);
      expectRefusal(new GameEngine(reload(engine)), continueFrom(5, 0, 2));
    }
    const last = new GameEngine(reload(restored));
    for (const engine of [live, last]) {
      expect(engine.processAction(continueFrom(0, 4, 7)).type).toBe('ACTION_PROCESSED');
      expect(engine.getGameState()).toMatchObject({
        currentPlayer: 2,
        currentPhase: 'ring_placement',
      });
      expect(snapshot(engine)).not.toHaveProperty('chainCapturePosition');
      expect(reload(engine).chainCapturePosition).toBeUndefined();
    }
    expect(snapshot(last).board).toEqual(snapshot(live).board);
  });

  it('accepts equivalent axial and cube coordinates and rejects other hex stacks', () => {
    const engine = new GameEngine(opening('hex8'));
    expect(engine.processAction(capture(0, -3, -1)).type).toBe('ACTION_PROCESSED');
    expect(engine.getGameState().currentPhase).toBe('chain_capture');
    const hex = reload(engine);
    expect(hex.chainCapturePosition).toEqual({ x: 0, y: -1, z: 1 });
    expectRefusal(new GameEngine(hex), continueFrom(-3, 0, 2));
    expect(new GameEngine(hex).processAction(continueFrom(0, -1, 1)).type).toBe('ACTION_PROCESSED');
    hex.chainCapturePosition = { x: 0, y: -1 };
    expect(
      new GameEngine(hex).processAction({
        ...continueFrom(0, -1, 1),
        from: { x: 0, y: -1, z: 1 },
      }).type
    ).toBe('ACTION_PROCESSED');
  });

  it('keeps a markerless legacy save loadable without inventing a stack', () => {
    const state = reload(start());
    delete state.chainCapturePosition;
    expect(new GameEngine(state).processAction(continueFrom(0, 2, 4)).type).toBe(
      'ACTION_PROCESSED'
    );
  });

  it('ignores an obsolete marker outside a chain', () => {
    const state = opening();
    state.chainCapturePosition = { x: 0, y: 2 };
    const engine = new GameEngine(state);
    expect(engine.processAction(capture(5, 0, 2)).type).toBe('ACTION_PROCESSED');
    expect(snapshot(engine)).not.toHaveProperty('chainCapturePosition');
  });
});
