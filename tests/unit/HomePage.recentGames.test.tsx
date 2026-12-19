import { render, screen, waitFor, act } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import HomePage from '../../src/client/pages/HomePage';
import { gameApi } from '../../src/client/services/api';

jest.mock('../../src/client/services/api');
jest.mock('../../src/client/hooks/useDocumentTitle', () => ({
  useDocumentTitle: jest.fn(),
}));
jest.mock('../../src/client/hooks/useSiteStats', () => ({
  useSiteStats: () => null,
}));
// Stable reference: the page's fetch callback depends on `user`.
const mockAuth = { user: { id: 'user-1', username: 'TestUser' } };
jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => mockAuth,
}));

const getUserGames = gameApi.getUserGames as jest.Mock;

const BANNER = 'Dismiss welcome banner';

function makeGame(id: string) {
  return {
    id,
    boardType: 'square8',
    status: 'completed',
    playerCount: 2,
    maxPlayers: 2,
    winnerId: 'user-1',
    createdAt: new Date('2026-01-01T00:00:00Z').toISOString(),
    moveCount: 10,
  };
}

function reply(games: unknown[]) {
  return { games, pagination: { total: games.length, limit: 5, offset: 0, hasMore: false } };
}

function renderPage() {
  return render(
    <MemoryRouter>
      <HomePage />
    </MemoryRouter>
  );
}

describe('HomePage recent games and welcome banner', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    getUserGames.mockReset();
    localStorage.clear();
  });

  it('shows the welcome banner when the request succeeds with no games', async () => {
    getUserGames.mockResolvedValue(reply([]));
    renderPage();
    expect(await screen.findByLabelText(BANNER)).toBeInTheDocument();
  });

  it('does not show the welcome banner when the request succeeds with games', async () => {
    getUserGames.mockResolvedValue(reply([makeGame('g1')]));
    renderPage();
    await waitFor(() => expect(getUserGames).toHaveBeenCalled());
    await waitFor(() => expect(screen.getByText(/Recent Games/i)).toBeInTheDocument());
    expect(screen.queryByLabelText(BANNER)).not.toBeInTheDocument();
  });

  it('does not show the welcome banner when the request fails', async () => {
    let reject!: (e: Error) => void;
    getUserGames.mockReturnValue(
      new Promise((_, rej) => {
        reject = rej;
      })
    );
    renderPage();
    await act(async () => {
      reject(new Error('network down'));
    });
    expect(screen.queryByLabelText(BANNER)).not.toBeInTheDocument();
  });

  it('sets no state when unmounted before the request settles', async () => {
    const errorSpy = jest.spyOn(console, 'error').mockImplementation(() => {});
    let reject!: (e: Error) => void;
    getUserGames.mockReturnValue(
      new Promise((_, rej) => {
        reject = rej;
      })
    );
    const { unmount } = renderPage();
    unmount();
    await act(async () => {
      reject(new Error('late failure'));
    });
    expect(errorSpy).not.toHaveBeenCalled();
    errorSpy.mockRestore();
  });
});
