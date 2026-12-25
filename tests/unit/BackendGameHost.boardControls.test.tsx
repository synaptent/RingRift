import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { BackendGameHost } from '../../src/client/pages/BackendGameHost';
import { useGame } from '../../src/client/contexts/GameContext';
import { useAuth } from '../../src/client/contexts/AuthContext';
import type { GameState, BoardState, Player } from '../../src/shared/types/game';
import { inferTotalRingsInPlay } from '../utils/fixtures';

jest.mock('../../src/client/contexts/GameContext', () => ({
  useGame: jest.fn(),
}));

jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: jest.fn(),
}));

// Stub out heavy presentational components that are not relevant to overlay wiring.
// Important: avoid JSX or imports inside the mock factory to satisfy Jest's
// "module factory must not reference out-of-scope variables" rule.
jest.mock('../../src/client/components/BoardView', () => ({
  __esModule: true,
  BoardView: () => 'BoardView',
}));

jest.mock('../../src/client/components/GameEventLog', () => ({
  __esModule: true,
  GameEventLog: () => 'GameEventLog',
}));

jest.mock('../../src/client/components/ChoiceDialog', () => ({
  __esModule: true,
  ChoiceDialog: () => null,
}));

jest.mock('../../src/client/components/VictoryModal', () => ({
  __esModule: true,
  VictoryModal: () => null,
}));

// Keep the real BoardControlsOverlay API but simplify its rendering so we can
// assert mode wiring without depending on copy/layout.
jest.mock('../../src/client/components/BoardControlsOverlay', () => ({
  __esModule: true,
  BoardControlsOverlay: ({ mode }: { mode: 'backend' | 'sandbox' | 'spectator' }) =>
    `BoardControlsOverlay-${mode}`,
}));

const mockedUseGame = useGame as jest.MockedFunction<typeof useGame>;
const mockedUseAuth = useAuth as jest.MockedFunction<typeof useAuth>;

function createTestGameState(): GameState {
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

  const players: Player[] = [
    {
      id: 'user-1',
      username: 'Alice',
      playerNumber: 1,
      type: 'human',
      isReady: true,
      timeRemaining: 600_000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
    {
      id: 'user-2',
      username: 'Bob',
      playerNumber: 2,
      type: 'human',
      isReady: true,
      timeRemaining: 600_000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
  ];

  return {
    id: 'game-123',
    boardType: 'square8',
    board,
    players,
    currentPhase: 'ring_placement',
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

describe('BackendGameHost board controls overlay wiring', () => {
  beforeEach(() => {
    jest.clearAllMocks();

    mockedUseAuth.mockReturnValue({
      user: { id: 'user-1' } as any,
      isLoading: false,
      login: jest.fn(),
      register: jest.fn(),
      logout: jest.fn(),
      updateUser: jest.fn(),
    } as any);

    const gameState = createTestGameState();

    mockedUseGame.mockReturnValue({
      boardSession: new AbortController().signal,
      gameId: gameState.id,
      gameState,
      validMoves: [],
      isConnecting: false,
      error: null,
      victoryState: null,
      connectToGame: jest.fn(),
      disconnect: jest.fn(),
      pendingChoice: null,
      choiceDeadline: null,
      respondToChoice: jest.fn(),
      submitMove: jest.fn(),
      sendChatMessage: jest.fn(),
      chatMessages: [],
      connectionStatus: 'connected',
      lastHeartbeatAt: Date.now(),
      disconnectedOpponents: [],
    } as any);
  });

  function renderHost() {
    render(
      <MemoryRouter initialEntries={['/game/game-123']}>
        <BackendGameHost gameId="game-123" />
      </MemoryRouter>
    );
  }

  it('opens the board controls overlay in backend mode when the help button is clicked', () => {
    renderHost();

    expect(screen.queryByTestId('board-controls-overlay')).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId('board-controls-button'));

    // With the simplified mock, we only assert that some overlay marker is present.
    // The specific text content ("BoardControlsOverlay-backend") comes from the mock.
    expect(screen.getByText('BoardControlsOverlay-backend')).toBeInTheDocument();
  });

  it('toggles the overlay with the "?" keyboard shortcut', () => {
    renderHost();

    expect(screen.queryByText('BoardControlsOverlay-backend')).not.toBeInTheDocument();

    fireEvent.keyDown(window, { key: '?', shiftKey: true });

    expect(screen.getByText('BoardControlsOverlay-backend')).toBeInTheDocument();

    fireEvent.keyDown(window, { key: '?', shiftKey: true });

    expect(screen.queryByText('BoardControlsOverlay-backend')).not.toBeInTheDocument();
  });

  it('closes the overlay with Escape when it is open', () => {
    renderHost();

    fireEvent.keyDown(window, { key: '?', shiftKey: true });
    expect(screen.getByText('BoardControlsOverlay-backend')).toBeInTheDocument();

    fireEvent.keyDown(window, { key: 'Escape' });

    expect(screen.queryByText('BoardControlsOverlay-backend')).not.toBeInTheDocument();
  });

  it.each([false, true])('offers Resign until you have left (left: %s)', (left) => {
    const gameState = createTestGameState();
    gameState.players.push({ ...gameState.players[1], id: 'user-3', playerNumber: 3 });
    gameState.maxPlayers = 3;
    gameState.currentPlayer = 2;
    gameState.rulesOptions = { departureProtocol: 'play-on-v1' };
    if (left) {
      gameState.moveHistory = [
        { id: 'r', type: 'resign', player: 1, to: { x: 0, y: 0 }, moveNumber: 1 } as any,
      ];
    }
    mockedUseGame.mockReturnValue({ ...mockedUseGame(), gameState });
    renderHost();
    expect(screen.queryAllByTestId('resign-button').length > 0).toBe(!left);
    if (!left) {
      fireEvent.click(screen.getAllByTestId('resign-button')[0]);
      expect(screen.getByRole('alertdialog')).toHaveTextContent('the others play on');
    }
  });

  it.each([false, true])('waits for a lost connection until they have left (left: %s)', (left) => {
    const gameState = createTestGameState();
    gameState.players.push({ ...gameState.players[1], id: 'user-3', playerNumber: 3 });
    gameState.maxPlayers = 3;
    gameState.rulesOptions = { departureProtocol: 'play-on-v1' };
    if (left) {
      gameState.moveHistory = [
        { id: 'r', type: 'resign', player: 2, to: { x: 0, y: 0 }, moveNumber: 1 } as any,
      ];
    }
    mockedUseGame.mockReturnValue({
      ...mockedUseGame(),
      gameState,
      disconnectedOpponents: [{ id: 'user-2', username: 'Bob', disconnectedAt: 0 }],
    });
    renderHost();
    expect(screen.queryAllByText(/Bob has lost their connection/).length > 0).toBe(!left);
  });
});
