import React from 'react';
import { render, act, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { BackendGameHost } from '../../../src/client/pages/BackendGameHost';
import { useGame } from '../../../src/client/contexts/GameContext';
import { useAuth } from '../../../src/client/contexts/AuthContext';
import type { GameState, BoardState, Player } from '../../../src/shared/types/game';
import { inferTotalRingsInPlay } from '../../utils/fixtures';

jest.mock('../../../src/client/contexts/GameContext', () => ({
  useGame: jest.fn(),
}));

jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: jest.fn(),
}));

// Render-count spy: counts every render of BoardView.
const mockBoardViewRenders = { count: 0, host: 0, hostFn: 0, last: null as number | null };
jest.mock('../../../src/client/components/BoardView', () => ({
  __esModule: true,
  BoardView: () => {
    mockBoardViewRenders.count += 1;
    return 'BoardView';
  },
}));

jest.mock('../../../src/client/hooks/useBackendDecisionUI', () => {
  const actual = jest.requireActual('../../../src/client/hooks/useBackendDecisionUI');
  return {
    __esModule: true,
    ...actual,
    useBackendDecisionUI: () => {
      const r = actual.useBackendDecisionUI();
      mockBoardViewRenders.hostFn += 1;
      mockBoardViewRenders.last = r.choiceTimeRemainingMs;
      return r;
    },
  };
});

const mockedUseGame = useGame as jest.MockedFunction<typeof useGame>;
const mockedUseAuth = useAuth as jest.MockedFunction<typeof useAuth>;

function createGameState(): GameState {
  const board: BoardState = {
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
    size: 8,
    type: 'square8',
  };
  const players: Player[] = [1, 2].map((n) => ({
    id: `user-${n}`,
    username: n === 1 ? 'Alice' : 'Bob',
    playerNumber: n,
    type: 'human',
    isReady: true,
    timeRemaining: 600_000,
    ringsInHand: 18,
    eliminatedRings: 0,
    territorySpaces: 0,
  })) as Player[];

  return {
    id: 'game-123',
    boardType: 'square8',
    board,
    players,
    currentPhase: 'line_processing',
    currentPlayer: 1,
    moveHistory: [],
    history: [],
    timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
    spectators: [],
    gameStatus: 'active',
    createdAt: new Date(),
    lastMoveAt: new Date(),
    isRated: false,
    maxPlayers: 2,
    totalRingsInPlay: inferTotalRingsInPlay(players, board),
    totalRingsEliminated: 0,
    victoryThreshold: 10,
    territoryVictoryThreshold: 32,
  };
}

describe('BackendGameHost decision countdown re-renders', () => {
  afterEach(() => {
    jest.useRealTimers();
  });

  // Currently FAILS (8 renders over 2 s): BackendBoardSection is not memoised and the host
  // builds fresh props every render. Marked as failing until that is fixed (brief 024 STOP).
  it.failing('does not re-render BoardView on each 250 ms countdown tick', () => {
    jest.useFakeTimers();
    mockBoardViewRenders.count = 0;

    mockedUseAuth.mockReturnValue({
      user: { id: 'user-1' } as any,
      isLoading: false,
      login: jest.fn(),
      register: jest.fn(),
      logout: jest.fn(),
      updateUser: jest.fn(),
    } as any);

    const gameState = createGameState();
    const pendingChoice = {
      id: 'choice-1',
      playerNumber: 1,
      type: 'line_reward_option',
      prompt: 'How do you want to process this line?',
      timeoutMs: 30_000,
      options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
    } as any;

    // Stable context value so only the internal countdown state changes.
    mockedUseGame.mockReturnValue({
      gameId: gameState.id,
      gameState,
      validMoves: [],
      isConnecting: false,
      error: null,
      victoryState: null,
      connectToGame: jest.fn(),
      disconnect: jest.fn(),
      pendingChoice,
      choiceDeadline: Date.now() + 30_000,
      respondToChoice: jest.fn(),
      submitMove: jest.fn(),
      sendChatMessage: jest.fn(),
      chatMessages: [],
      connectionStatus: 'connected',
      lastHeartbeatAt: null,
      disconnectedOpponents: [],
    } as any);

    render(
      <MemoryRouter initialEntries={['/game/game-123']}>
        <React.Profiler id="host" onRender={() => { mockBoardViewRenders.host += 1; }}>
          <BackendGameHost gameId="game-123" />
        </React.Profiler>
      </MemoryRouter>
    );

    // Let mount effects settle, then measure only the ticking period.
    act(() => {
      jest.advanceTimersByTime(0);
    });
    const before = mockBoardViewRenders.count;
    expect(before).toBeGreaterThan(0);

    // Advance tick by tick: a single act() would batch all updates into one render.
    for (let i = 0; i < 8; i += 1) {
      act(() => {
        jest.advanceTimersByTime(250);
      });
    }

    const tickRenders = mockBoardViewRenders.count - before;
    // eslint-disable-next-line no-console

    expect(tickRenders).toBeLessThanOrEqual(1);
  });
});
