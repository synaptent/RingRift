import { render, screen, fireEvent } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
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

jest.mock('../../src/client/components/VictoryModal', () => ({
  __esModule: true,
  VictoryModal: () => null,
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

    expect(screen.getByTestId('board-controls-overlay')).toBeInTheDocument();
    // Resign is specific to an online player, never practice or a spectator.
    expect(screen.getByTestId('board-controls-keyboard-section')).toHaveTextContent(/resign/i);
  });

  it('keeps a capture prompt usable when R is pressed over its options', async () => {
    const user = userEvent.setup();
    const gameState = createTestGameState();
    gameState.currentPhase = 'capture';
    const respondToChoice = jest.fn();
    mockedUseGame.mockReturnValue({
      ...mockedUseGame(),
      gameState,
      pendingChoice: {
        id: 'capture',
        gameId: gameState.id,
        playerNumber: 1,
        type: 'capture_direction',
        prompt: 'Select capture direction',
        options: [
          { targetPosition: { x: 1, y: 1 }, landingPosition: { x: 2, y: 2 }, capturedCapHeight: 2 },
          { targetPosition: { x: 0, y: 1 }, landingPosition: { x: 0, y: 2 }, capturedCapHeight: 1 },
        ],
      },
      respondToChoice,
    });
    renderHost();
    expect(screen.getByTestId('resign-button')).toBeInTheDocument();
    const [first, second] = screen.getAllByRole('option');
    expect(first).toHaveFocus();
    await user.keyboard('r');
    expect(screen.queryByTestId('resign-confirm-button')).toBeNull();
    expect(respondToChoice).not.toHaveBeenCalled();
    expect(first).toHaveFocus();
    await user.keyboard('{ArrowDown}');
    expect(second).toHaveFocus();
    await user.keyboard('{Enter}');
    expect(respondToChoice).toHaveBeenCalledTimes(1);
    expect(respondToChoice).toHaveBeenCalledWith(
      expect.objectContaining({ id: 'capture' }),
      expect.objectContaining({ landingPosition: { x: 0, y: 2 } })
    );
  });

  it('keeps keyboard resignation behind Controls until the player closes it', () => {
    renderHost();
    fireEvent.click(screen.getByTestId('board-controls-button'));
    const close = screen.getByTestId('board-controls-close-button');
    fireEvent.keyDown(close, { key: 'R' });
    expect(screen.queryByTestId('resign-confirm-button')).toBeNull();
    expect(close).toHaveFocus();

    fireEvent.keyDown(close, { key: '?' });
    expect(screen.queryByTestId('board-controls-overlay')).toBeNull();
    fireEvent.keyDown(document.body, { key: 'r' });
    expect(screen.getByTestId('resign-cancel-button')).toHaveFocus();
  });

  it('keeps resignation out of a native dialog even when focus falls back to the document', () => {
    renderHost();
    const layer = render(<dialog open />);
    fireEvent.keyDown(document.body, { key: 'r' });
    expect(screen.queryByTestId('resign-confirm-button')).toBeNull();

    layer.rerender(<dialog />);
    fireEvent.keyDown(document.body, { key: 'r' });
    expect(screen.getByTestId('resign-confirm-button')).toBeEnabled();
  });

  it('ignores resignation and help while key code 229 is the only IME signal', () => {
    renderHost();
    fireEvent.keyDown(document.body, { key: 'r', keyCode: 229 });
    expect(screen.queryByTestId('resign-confirm-button')).toBeNull();
    fireEvent.keyDown(document.body, { key: '?', keyCode: 229 });
    expect(screen.queryByTestId('board-controls-overlay')).toBeNull();
  });

  it('toggles the overlay with the "?" keyboard shortcut', () => {
    renderHost();

    expect(screen.queryByTestId('board-controls-overlay')).not.toBeInTheDocument();

    fireEvent.keyDown(window, { key: '?', shiftKey: true });

    expect(screen.getByTestId('board-controls-overlay')).toBeInTheDocument();

    fireEvent.keyDown(window, { key: '?', shiftKey: true });

    expect(screen.queryByTestId('board-controls-overlay')).not.toBeInTheDocument();
  });

  it.each([{ isComposing: true }, { keyCode: 229 }, { repeat: true }])(
    'keeps Controls through an IME or repeated Escape (%j) until a fresh Escape',
    (key) => {
      renderHost();
      const opener = screen.getByTestId('board-controls-button');
      opener.focus();
      fireEvent.keyDown(opener, { key: '?', shiftKey: true });
      const close = screen.getByTestId('board-controls-close-button');
      expect(close).toHaveFocus();
      fireEvent.keyDown(close, { key: 'Escape', ...key });
      expect(close).toHaveFocus();
      fireEvent.keyDown(close, { key: 'Escape' });
      expect(screen.queryByTestId('board-controls-overlay')).not.toBeInTheDocument();
      expect(opener).toHaveFocus();
    }
  );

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
