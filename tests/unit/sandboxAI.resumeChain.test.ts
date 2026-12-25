import { maybeRunAITurnSandbox, type SandboxAIHooks } from '../../src/client/sandbox/sandboxAI';
import { SandboxOpponents } from '../../src/client/utils/aiOpponent';
import type { GameState, Move, Position } from '../../src/shared/types/game';
import { createTestGameState, createTestPlayer } from '../utils/fixtures';

// Script only the host boundary. The built-in opponent uses its real cancellation
// signal and the two real browser yields. No game service or search is involved.
function chain(interrupt = true) {
  const opponents = new SandboxOpponents(true);
  let state = createTestGameState({
    currentPlayer: 1,
    currentPhase: 'capture',
    gameStatus: 'active',
    players: [createTestPlayer(1, { type: 'ai' }), createTestPlayer(2)],
  });
  const path = [
    [0, 0],
    [2, 0],
    [4, 0],
    [6, 0],
    [6, 2],
    [6, 4],
    [6, 6],
  ].map(([x, y]) => ({ x, y }));
  const moves: Move[] = path.slice(1).map((to, i) => {
    const from = path[i];
    return {
      id: String(i),
      type: i ? 'continue_capture_segment' : 'overtaking_capture',
      from,
      to,
      player: 1,
      captureTarget: { x: (from.x + to.x) / 2, y: (from.y + to.y) / 2 },
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: i + 1,
    };
  });
  const next = () => moves[state.moveHistory.length];
  // The host offers a different landing first at the point of interruption.
  const options = () =>
    state.moveHistory.length === 4 ? [{ ...next(), to: { x: 6, y: 5 } }, next()] : [next()];
  const legal = jest.fn(options);
  const segments = jest.fn((from: Position, player: number) => {
    expect(from).toEqual(next().from);
    expect(player).toBe(1);
    return options().map((m) => {
      if (!m.captureTarget) throw new Error('Missing scripted target');
      return { from, target: m.captureTarget, landing: m.to };
    });
  });
  const apply = jest.fn(async (action: Move) => {
    if (interrupt && action.moveNumber === 4) {
      // This input runs only when the chain yields back to the browser.
      window.setTimeout(() => opponents.cancelPending(), 0);
    }
    expect(action).toMatchObject({ ...next(), id: '', timestamp: expect.any(Date) });
    const currentPhase = action.moveNumber === moves.length ? 'line_processing' : 'chain_capture';
    state = {
      ...state,
      currentPhase,
      chainCapturePosition: action.to,
      moveHistory: [...state.moveHistory, action],
      history: [...state.history, { action } as GameState['history'][number]],
    };
  });
  const hooks = {
    opponents: () => opponents,
    getGameState: () => state,
    getValidMovesForCurrentPlayer: legal,
    enumerateCaptureSegmentsFrom: segments,
    setLastAIMove: jest.fn(),
    applyCanonicalMove: apply,
    hasPendingTerritorySelfElimination: () => false,
    hasPendingLineRewardElimination: () => false,
    canCurrentPlayerSwapSides: () => false,
    getPlayerStacks: () => [],
  } as unknown as SandboxAIHooks;
  const play = () => maybeRunAITurnSandbox(hooks, () => 0);
  async function pause() {
    await resume();
    expect(state.currentPhase).toBe('chain_capture');
    expect(state.moveHistory).toHaveLength(4);
  }
  async function resume() {
    const running = play();
    await jest.runAllTimersAsync();
    await running;
  }
  return { pause, resume, legal, apply, segments, hooks, moves, opponents };
}

describe('local opponent after pausing a capture chain', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  it('finishes from the fourth landing without repeating the first capture', async () => {
    const { pause, resume, hooks, moves } = chain();
    await pause();
    await resume();
    const state = hooks.getGameState();
    expect(state.currentPhase).toBe('line_processing');
    expect(state.moveHistory.map((m) => m.to)).toEqual(moves.map((m) => m.to));
    expect(hooks.setLastAIMove).toHaveBeenLastCalledWith(
      expect.objectContaining({ moveNumber: 5, type: 'continue_capture_segment' })
    );
  });

  it('plays the same route when left uninterrupted', async () => {
    const { resume, hooks, moves } = chain(false);
    await resume();
    expect(hooks.getGameState().moveHistory.map((m) => m.to)).toEqual(moves.map((m) => m.to));
  });

  it('cannot resume with a skip or the other seat’s moves', async () => {
    const { pause, resume, legal, apply, moves } = chain();
    await pause();
    legal.mockReturnValue([
      { ...moves[4], type: 'skip_capture' },
      { ...moves[4], player: 2 },
    ]);
    await resume();
    expect(apply).toHaveBeenCalledTimes(4);
  });

  it('leaves a chain without a legal continuation untouched', async () => {
    const { pause, resume, legal, apply, segments } = chain();
    await pause();
    legal.mockReturnValue([]);
    await resume();
    expect(apply).toHaveBeenCalledTimes(4);
    expect(segments).toHaveBeenCalledTimes(3);
  });

  it('can cancel the resumed turn before it moves and resume again', async () => {
    const { pause, resume, apply, opponents } = chain();
    await pause();
    const stopped = resume();
    opponents.cancelPending();
    await stopped;
    expect(apply).toHaveBeenCalledTimes(4);
    await resume();
    expect(apply).toHaveBeenCalledTimes(6);
  });
});
