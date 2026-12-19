import React from 'react';
import { render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { BrowserRouter } from 'react-router-dom';
import ProfilePage from '../../src/client/pages/ProfilePage';
import { authApi, gameApi, userApi } from '../../src/client/services/api';
import type { User } from '../../src/shared/types/user';
import type { GameResult } from '../../src/shared/types/game';

jest.mock('../../src/client/services/api');
jest.mock('../../src/client/hooks/useDocumentTitle', () => ({
  useDocumentTitle: jest.fn(),
}));

const mockUseAuth = jest.fn();
jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => mockUseAuth(),
}));

function createMockUser(overrides: Partial<User> = {}): User {
  return {
    id: 'user-1',
    username: 'TestUser',
    email: 'test@example.com',
    createdAt: new Date().toISOString(),
    updatedAt: new Date().toISOString(),
    rating: 1200,
    gamesPlayed: 10,
    gamesWon: 6,
    ...overrides,
  } as User;
}

type ResultReason = GameResult['reason'];

function createMockGame(overrides: Partial<any> = {}, resultReason?: ResultReason) {
  return {
    id: 'game-1',
    boardType: 'square8',
    status: 'completed',
    winnerId: 'user-1',
    createdAt: new Date().toISOString(),
    endedAt: new Date().toISOString(),
    maxPlayers: 2,
    player1Id: 'user-1',
    player2Id: 'user-2',
    resultReason,
    ...overrides,
  };
}

describe('ProfilePage recent games reason labels', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockUseAuth.mockReturnValue({ user: createMockUser() });
  });

  it.each([
    { reason: 'ring_elimination', expected: 'Ring Elimination' },
    { reason: 'territory_control', expected: 'Territory Control' },
    { reason: 'timeout', expected: 'Timeout' },
    { reason: 'resignation', expected: 'Resignation' },
    { reason: 'abandonment', expected: 'Abandonment' },
  ] as { reason: ResultReason; expected: string }[])(
    'renders "$expected" label for resultReason=$reason in recent games',
    async ({ reason, expected }) => {
      const user = createMockUser();
      const game = createMockGame({}, reason);

      (authApi.getProfile as jest.Mock).mockResolvedValue(user);
      (gameApi.getUserGames as jest.Mock).mockResolvedValue({
        games: [game],
        pagination: { total: 1, limit: 100, offset: 0, hasMore: false },
      });
      (userApi.getStats as jest.Mock).mockResolvedValue({ stats: { ratingHistory: [] } });

      render(
        <BrowserRouter>
          <ProfilePage />
        </BrowserRouter>
      );

      await waitFor(() => {
        expect(screen.getByText(/Recent Games/i)).toBeInTheDocument();
      });

      expect(gameApi.getUserGames).toHaveBeenCalledWith(user.id, {
        limit: 100,
        status: 'completed',
      });
      expect(gameApi.getGames).not.toHaveBeenCalled();

      // Victory/Defeat label still present (may also match "First Victory" achievement)
      expect(screen.getAllByText(/Victory/i).length).toBeGreaterThanOrEqual(1);

      // Reason-specific label appears alongside board type
      expect(screen.getByText(expected)).toBeInTheDocument();
    }
  );
});

describe('ProfilePage games request outcomes', () => {
  const renderPage = () =>
    render(
      <BrowserRouter>
        <ProfilePage />
      </BrowserRouter>
    );

  beforeEach(() => {
    jest.clearAllMocks();
    mockUseAuth.mockReturnValue({ user: createMockUser() });
    (authApi.getProfile as jest.Mock).mockResolvedValue(createMockUser());
    (userApi.getStats as jest.Mock).mockResolvedValue({ stats: { ratingHistory: [] } });
  });

  it('says the games could not be loaded when the games request fails', async () => {
    (gameApi.getUserGames as jest.Mock).mockRejectedValue(new Error('Network error'));

    renderPage();

    await waitFor(() => {
      expect(screen.getByText(/Recent Games/i)).toBeInTheDocument();
    });
    // One message each in recent games, per-board stats and achievements
    expect(screen.getAllByText('Could not load games')).toHaveLength(3);
    expect(screen.queryByText('No games played yet')).not.toBeInTheDocument();
    expect(screen.queryByText('View All Games')).not.toBeInTheDocument();
  });

  it('shows no zero per-board statistics when the games request fails', async () => {
    (gameApi.getUserGames as jest.Mock).mockRejectedValue(new Error('Network error'));

    renderPage();

    await waitFor(() => {
      expect(screen.getAllByText('Could not load games').length).toBeGreaterThan(0);
    });
    expect(screen.queryByText('games')).not.toBeInTheDocument();
    expect(screen.queryByText(/win \(/)).not.toBeInTheDocument();
  });

  it('still shows the profile when the games request fails', async () => {
    (gameApi.getUserGames as jest.Mock).mockRejectedValue(new Error('Network error'));

    renderPage();

    expect(await screen.findByText('TestUser')).toBeInTheDocument();
    expect(screen.getByTestId('profile-rating')).toHaveTextContent('1200');
  });

  it('still says "No games played yet" for a successful empty list', async () => {
    (gameApi.getUserGames as jest.Mock).mockResolvedValue({
      games: [],
      pagination: { total: 0, limit: 100, offset: 0, hasMore: false },
    });

    renderPage();

    expect(await screen.findByText('No games played yet')).toBeInTheDocument();
    expect(screen.queryByText('Could not load games')).not.toBeInTheDocument();
  });

  it('renders a successful list with per-board statistics and no failure message', async () => {
    (gameApi.getUserGames as jest.Mock).mockResolvedValue({
      games: [createMockGame(), createMockGame({ id: 'game-2', winnerId: 'user-2' })],
      pagination: { total: 2, limit: 100, offset: 0, hasMore: false },
    });

    renderPage();

    expect(await screen.findByText('Stats by Board')).toBeInTheDocument();
    expect(screen.getByText('Square 8x8', { selector: 'div' })).toBeInTheDocument();
    expect(screen.getByText('win (1W / 1L)')).toBeInTheDocument();
    expect(screen.getAllByRole('link', { name: 'View Game' })).toHaveLength(2);
    expect(screen.queryByText('Could not load games')).not.toBeInTheDocument();
    expect(screen.queryByText('No games played yet')).not.toBeInTheDocument();
  });

  it('shows no 0/N progress or unlock prompt in Achievements when the games request fails', async () => {
    (authApi.getProfile as jest.Mock).mockResolvedValue(
      createMockUser({ gamesPlayed: 0, gamesWon: 0, rating: 1200 })
    );
    (gameApi.getUserGames as jest.Mock).mockRejectedValue(new Error('Network error'));

    renderPage();

    const heading = await screen.findByRole('heading', { name: 'Achievements' });
    const section = heading.parentElement?.parentElement as HTMLElement;
    expect(section).toHaveTextContent('Could not load games');
    expect(screen.getAllByText('Could not load games')).toHaveLength(3);
    expect(screen.queryByText(/^\d+\/\d+$/)).not.toBeInTheDocument();
    expect(screen.queryByText('Play games to unlock achievements!')).not.toBeInTheDocument();
    // progress bar (no role: found by its fill element's classes) and locked preview
    expect(section.querySelector('.bg-emerald-500.h-2')).toBeNull();
    expect(screen.queryByText('Locked')).not.toBeInTheDocument();
  });

  it('keeps achievements that come from the profile when the games request fails', async () => {
    (gameApi.getUserGames as jest.Mock).mockRejectedValue(new Error('Network error'));

    renderPage();

    // gamesPlayed=10, gamesWon=6 in the default mock profile
    expect(await screen.findByRole('img', { name: 'First Victory' })).toBeInTheDocument();
  });

  it('still shows the unlock prompt and 0/N for a successful empty list', async () => {
    (authApi.getProfile as jest.Mock).mockResolvedValue(
      createMockUser({ gamesPlayed: 0, gamesWon: 0, rating: 1200 })
    );
    (gameApi.getUserGames as jest.Mock).mockResolvedValue({
      games: [],
      pagination: { total: 0, limit: 100, offset: 0, hasMore: false },
    });

    renderPage();

    expect(await screen.findByText('Play games to unlock achievements!')).toBeInTheDocument();
    expect(screen.getByText(/^0\/\d+$/)).toBeInTheDocument();
    const heading = screen.getByRole('heading', { name: 'Achievements' });
    const section = heading.parentElement?.parentElement as HTMLElement;
    expect(section.querySelector('.bg-emerald-500.h-2')).not.toBeNull();
    expect(screen.getByText('Locked')).toBeInTheDocument();
  });
});

describe('ProfilePage rating history from the stats reply', () => {
  const renderPage = () =>
    render(
      <BrowserRouter>
        <ProfilePage />
      </BrowserRouter>
    );

  // The real `GET /users/stats` payload nests the history under `stats`.
  const statsWith = (ratingHistory: unknown[]) => ({
    stats: {
      rating: 1200,
      gamesPlayed: 10,
      gamesWon: 6,
      gamesLost: 4,
      winRate: 60,
      recentGames: [],
      ratingHistory,
    },
  });

  beforeEach(() => {
    jest.clearAllMocks();
    mockUseAuth.mockReturnValue({ user: createMockUser() });
    (authApi.getProfile as jest.Mock).mockResolvedValue(createMockUser());
    // One completed game. The page sets the games and the per-board stats after it reads the
    // stats reply, so "Stats by Board" appears only if that read did not throw.
    (gameApi.getUserGames as jest.Mock).mockResolvedValue({
      games: [createMockGame()],
      pagination: { total: 1, limit: 100, offset: 0, hasMore: false },
    });
  });

  it('draws the chart when the stats payload carries a history', async () => {
    (userApi.getStats as jest.Mock).mockResolvedValue(
      statsWith([
        { date: '2025-01-01T00:00:00.000Z', rating: 1180, change: 0, gameId: null },
        { date: '2025-01-02T00:00:00.000Z', rating: 1200, change: 20, gameId: 'g1' },
      ])
    );

    renderPage();

    expect(await screen.findByText('Stats by Board')).toBeInTheDocument();
    expect(screen.getByText('Rating History')).toBeInTheDocument();
    expect(screen.queryByText('No rating history yet')).not.toBeInTheDocument();
  });

  it.each([
    ['an empty history', statsWith([])],
    ['non-array history', { stats: { ratingHistory: { length: 3 } } }],
    ['no history field', { stats: { rating: 1200 } }],
    ['no stats object', {}],
    ['a null reply', null],
    [
      'a history at the top level instead of under stats',
      {
        ratingHistory: [
          { date: '2025-01-01T00:00:00.000Z', rating: 1180, change: 0, gameId: null },
          { date: '2025-01-02T00:00:00.000Z', rating: 1200, change: 20, gameId: 'g1' },
        ],
      },
    ],
  ])('shows no history and does not crash for %s', async (_name, reply) => {
    (userApi.getStats as jest.Mock).mockResolvedValue(reply);

    renderPage();

    expect(await screen.findByText('Stats by Board')).toBeInTheDocument();
    // Once in the recent-games row and once in the per-board stats card.
    expect(screen.getAllByText('Square 8x8')).toHaveLength(2);
    expect(screen.getByText('No rating history yet')).toBeInTheDocument();
    expect(screen.queryByText('Failed to load profile data')).not.toBeInTheDocument();
  });

  it('shows no history when the stats request fails', async () => {
    (userApi.getStats as jest.Mock).mockRejectedValue(new Error('Network error'));

    renderPage();

    expect(await screen.findByText('Stats by Board')).toBeInTheDocument();
    expect(screen.getByText('No rating history yet')).toBeInTheDocument();
  });
});
