import { act, renderHook } from '@testing-library/react';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import { useBoardPlayback } from '../../../src/client/hooks/useBoardPlayback';
import { useSandboxAILoop } from '../../../src/client/hooks/useSandboxAILoop';
import type { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import type { GameState, Move } from '../../../src/shared/types/game';
import {
  addStack,
  createTestBoard,
  createTestGameState,
  createTestPlayer,
} from '../../utils/fixtures';

// The watchdog, the loop and the playback are real. Only the moves are made up.
const mockStates = new Map<Move, GameState>();
jest.mock('../../../src/shared/engine/orchestration/turnOrchestrator', () => ({
  ...jest.requireActual('../../../src/shared/engine/orchestration/turnOrchestrator'),
  processTurn: (_before: GameState, move: Move) => ({ nextState: mockStates.get(move) }),
}));

const AREAS = 3;
const SPACES = 7;

/** Computer 1 claims and pays for several areas, and then it is computer 2's turn. */
function claims() {
  const moves: Move[] = [];
  const snapshot = () => {
    const board = createTestBoard('square8');
    const paid = Math.floor(moves.length / 2);
    const filled = Math.ceil(moves.length / 2) * SPACES;
    for (let i = 0; i < filled; i++) board.collapsedSpaces.set(`${i % 8},${Math.floor(i / 8)}`, 1);
    for (let x = paid; x <= AREAS; x++) addStack(board, { x, y: 7 }, 1);
    return createTestGameState({
      board,
      currentPhase: 'ring_placement',
      currentPlayer: moves.length === 2 * AREAS ? 2 : 1,
      moveHistory: [...moves],
      players: [
        createTestPlayer(1, { type: 'ai', eliminatedRings: paid, territorySpaces: filled }),
        createTestPlayer(2, { type: 'ai' }),
      ],
    });
  };
  const start = snapshot();
  for (let x = 0; x < AREAS; x++) {
    for (const type of ['choose_territory_option', 'eliminate_rings_from_stack'] as const) {
      const move = { player: 1, type, to: { x, y: type[0] === 'c' ? 0 : 7 } } as Move;
      moves.push(move);
      mockStates.set(move, snapshot());
    }
  }
  return { start, end: snapshot() };
}

describe('two computers in a row that play in the browser', () => {
  beforeEach(() => jest.useFakeTimers());
  afterEach(() => {
    jest.useRealTimers();
    jest.restoreAllMocks();
  });

  it('warns about a slow computer only once the board has shown the move before', async () => {
    const { start, end } = claims();
    let state = start;
    const secondTurn = jest.fn();
    const { result } = renderHook(
      () => {
        const sandbox = useSandbox();
        const playback = useBoardPlayback(sandbox.sandboxEngine && state, {
          over: false,
          localSeats: [],
          practice: true,
        });
        const { runSandboxAiTurnLoop } = useSandboxAILoop({
          setSelected: jest.fn(),
          setValidTargets: jest.fn(),
          whenShown: playback.whenShown,
        });
        return { sandbox, runSandboxAiTurnLoop };
      },
      { wrapper: SandboxProvider }
    );
    const wait = (ms: number) => act(() => jest.advanceTimersByTimeAsync(ms));

    let engine!: ClientSandboxEngine;
    act(() => {
      engine = result.current.sandbox.initLocalSandboxEngine({
        boardType: 'square8',
        numPlayers: 2,
        playerTypes: ['ai', 'ai'],
        interactionHandler: { requestChoice: jest.fn() },
      });
      jest.spyOn(engine, 'getGameState').mockImplementation(() => state);
      jest.spyOn(engine, 'maybeRunAITurn').mockImplementation(() => {
        if (state === start) {
          state = end;
          return Promise.resolve();
        }
        secondTurn();
        return new Promise(() => {}); // Computer 2 never answers.
      });
    });
    act(() => void result.current.runSandboxAiTurnLoop());

    let shownFor = 0;
    for (; !secondTurn.mock.calls.length && shownFor < 20000; shownFor += 100) {
      await wait(100);
      expect(result.current.sandbox.sandboxStallWarning).toBeNull();
    }
    expect(secondTurn).toHaveBeenCalledTimes(1);
    expect(shownFor).toBeGreaterThan(9000);

    // From here the usual time counts, so a computer that hangs is still noticed.
    await wait(7000);
    expect(result.current.sandbox.sandboxStallWarning).toBeNull();
    await wait(3000);
    expect(result.current.sandbox.sandboxStallWarning).toMatch(/taking longer than it should/);
  });
});
