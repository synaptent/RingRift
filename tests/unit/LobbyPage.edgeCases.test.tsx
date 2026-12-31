import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { BrowserRouter } from 'react-router-dom';
import LobbyPage from '../../src/client/pages/LobbyPage';
import { gameApi } from '../../src/client/services/api';
import { useLobbyGames } from '../../src/client/hooks/useLobbyGames';
import { useMatchmaking } from '../../src/client/hooks/useMatchmaking';
import { useAuth } from '../../src/client/contexts/AuthContext';
import type { Game } from '../../src/shared/types/game';

jest.mock('../../src/client/services/api');
jest.mock('../../src/client/hooks/useLobbyGames');
jest.mock('../../src/client/hooks/useMatchmaking');
jest.mock('../../src/client/contexts/AuthContext');
jest.mock('../../src/client/components/AILevelAvailability', () => ({
  AILevelAvailability: () => null,
}));

const mockNavigate = jest.fn();
jest.mock('react-router-dom', () => ({
  ...jest.requireActual('react-router-dom'),
  useNavigate: () => mockNavigate,
}));

const mockedUseLobbyGames = useLobbyGames as jest.MockedFunction<typeof useLobbyGames>;
const mockedUseMatchmaking = useMatchmaking as jest.MockedFunction<typeof useMatchmaking>;
const mockedUseAuth = useAuth as jest.MockedFunction<typeof useAuth>;

function makeGame(overrides: Partial<Game> = {}): Game {
  return {
    id: 'game-1',
    boardType: 'square8',
    maxPlayers: 4,
    isRated: false,
    allowSpectators: true,
    status: 'waiting',
    timeControl: {
      type: 'blitz',
      initialTime: 600,
      increment: 0,
    },
    player1: {
      id: 'u1',
      username: 'Alice',
      rating: 1500,
    },
    player1Id: 'u1',
    player2Id: null,
    player3Id: null,
    player4Id: null,
    createdAt: '2026-01-01T12:00:00Z',
    updatedAt: '2026-01-01T12:00:00Z',
    ...overrides,
  } as unknown as Game;
}

describe('LobbyPage edge cases', () => {
  const joinQueue = jest.fn();

  beforeEach(() => {
    jest.clearAllMocks();
    mockedUseAuth.mockReturnValue({
      user: { id: 'viewer-1', username: 'Viewer', rating: 1500 },
    } as ReturnType<typeof useAuth>);
    mockedUseMatchmaking.mockReturnValue({
      inQueue: false,
      estimatedWaitTime: null,
      queuePosition: null,
      searchCriteria: null,
      matchFound: false,
      error: null,
      isConnecting: false,
      joinQueue,
      leaveQueue: jest.fn(),
    } as unknown as ReturnType<typeof useMatchmaking>);
    mockedUseLobbyGames.mockReturnValue({
      checkingSeatIds: new Set<string>(),
      availableGames: [],
      activeGames: [],
      isLoadingGames: false,
      fetchAvailableGames: jest.fn(),
      removeGame: jest.fn(),
    } as unknown as ReturnType<typeof useLobbyGames>);
  });

  it('does not treat unchecked showInProgress or whitespace-only search as active filters, and trims search queries', () => {
    mockedUseLobbyGames.mockReturnValue({
      checkingSeatIds: new Set<string>(),
      availableGames: [makeGame({ status: 'active' })],
      activeGames: [],
      isLoadingGames: false,
      fetchAvailableGames: jest.fn(),
      removeGame: jest.fn(),
    } as unknown as ReturnType<typeof useLobbyGames>);

    render(
      <BrowserRouter>
        <LobbyPage />
      </BrowserRouter>
    );

    const checkbox = screen.getByLabelText('Show games in progress');
    fireEvent.click(checkbox);
    expect(screen.getByRole('button', { name: /Watch/i })).toBeVisible();
    fireEvent.click(checkbox);
    expect(screen.queryByRole('button', { name: /Watch/i })).toBeNull();

    expect(screen.getByText('No games available')).toBeInTheDocument();
    expect(screen.queryByText('No games match your filters')).not.toBeInTheDocument();

    const searchInput = screen.getByLabelText('Search');
    fireEvent.change(searchInput, { target: { value: '   ' } });
    expect(screen.getByText('No games available')).toBeInTheDocument();
  });

  it('sorts Most Players using reserved AI seats and trims blank creator usernames + invalid dates', () => {
    const oneHuman = makeGame({
      id: 'g-small',
      player1: { id: 'u1', username: '   ', rating: 1500 },
      player1Id: 'u1',
      maxPlayers: 4,
      createdAt: '2026-01-01T12:00:00Z' as unknown as Date,
    });
    const humanPlusTwoAi = makeGame({
      id: 'g-big',
      player1: { id: 'u2', username: 'Bob', rating: 1600 },
      player1Id: 'u2',
      maxPlayers: 4,
      gameState: JSON.stringify({ aiOpponents: { count: 2 } }) as unknown as Game['gameState'],
      createdAt: 'not-a-valid-date' as unknown as Date,
    });

    mockedUseLobbyGames.mockReturnValue({
      checkingSeatIds: new Set<string>(),
      availableGames: [oneHuman, humanPlusTwoAi],
      activeGames: [
        {
          id: 'active-bad-date',
          boardType: 'square8',
          playerCount: 2,
          moveCount: 4,
          isRated: false,
          createdAt: 'not-a-valid-date',
        },
      ],
      isLoadingGames: false,
      fetchAvailableGames: jest.fn(),
      removeGame: jest.fn(),
    } as unknown as ReturnType<typeof useLobbyGames>);

    render(
      <BrowserRouter>
        <LobbyPage />
      </BrowserRouter>
    );

    // Blank username falls back to Unknown's Game, and malformed active game date does not show Invalid Date
    expect(screen.getByText("Unknown's Game")).toBeInTheDocument();
    expect(screen.queryByText(/Invalid Date/i)).not.toBeInTheDocument();

    // Trimmed search finds Bob even with leading/trailing spaces
    fireEvent.change(screen.getByLabelText('Search'), { target: { value: '  bob  ' } });
    expect(screen.getByTestId('lobby-game-g-big')).toBeInTheDocument();
    expect(screen.queryByTestId('lobby-game-g-small')).not.toBeInTheDocument();

    // Clear search and sort by Most Players: g-big (1 human + 2 AI = 3) must rank before g-small (1)
    fireEvent.change(screen.getByLabelText('Search'), { target: { value: '' } });
    fireEvent.change(screen.getByLabelText('Sort games by'), { target: { value: 'players' } });
    const cards = screen.getAllByTestId(/^lobby-game-/);
    expect(cards[0]).toHaveAttribute('data-testid', 'lobby-game-g-big');
    expect(cards[1]).toHaveAttribute('data-testid', 'lobby-game-g-small');
  });

  it('guards non-finite user rating when joining matchmaking and deduplicates concurrent Join Game clicks', async () => {
    mockedUseAuth.mockReturnValue({
      user: { id: 'viewer-1', username: 'Viewer', rating: Number.NaN },
    } as ReturnType<typeof useAuth>);

    let resolveJoin!: () => void;
    (gameApi.joinGame as jest.Mock).mockImplementation(
      () =>
        new Promise<{ id: string }>((res) => {
          resolveJoin = () => res({ id: 'g-join' });
        })
    );

    mockedUseLobbyGames.mockReturnValue({
      checkingSeatIds: new Set<string>(),
      availableGames: [makeGame({ id: 'g-join' })],
      activeGames: [],
      isLoadingGames: false,
      fetchAvailableGames: jest.fn(),
      removeGame: jest.fn(),
    } as unknown as ReturnType<typeof useLobbyGames>);

    render(
      <BrowserRouter>
        <LobbyPage />
      </BrowserRouter>
    );

    // Find Match with NaN user rating must fall back to 1200 (min 1000, max 1400)
    fireEvent.click(screen.getByRole('button', { name: 'Find Match' }));
    fireEvent.click(screen.getByRole('button', { name: 'Start Searching' }));
    expect(joinQueue).toHaveBeenCalledWith(
      expect.objectContaining({
        ratingRange: { min: 1000, max: 1400 },
      })
    );

    // Double-clicking Join Game while in-flight fires joinGame only once
    const joinButton = screen.getByRole('button', { name: 'Join Game' });
    fireEvent.click(joinButton);
    fireEvent.click(joinButton);
    expect(gameApi.joinGame).toHaveBeenCalledTimes(1);

    resolveJoin();
    await waitFor(() => expect(mockNavigate).toHaveBeenCalledWith('/game/g-join'));
  });
});
