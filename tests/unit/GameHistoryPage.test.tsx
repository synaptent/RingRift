import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import GameHistoryPage from '../../src/client/pages/GameHistoryPage';
import { gameApi } from '../../src/client/services/api';

jest.mock('../../src/client/services/api');
jest.mock('../../src/client/hooks/useDocumentTitle', () => ({
  useDocumentTitle: jest.fn(),
}));
// Stable reference: the page's fetch callback depends on `user`.
const mockAuth = { user: { id: 'user-1', username: 'TestUser' } };
jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => mockAuth,
}));

const getUserGames = gameApi.getUserGames as jest.Mock;

function makeGame(id: string, overrides: Record<string, unknown> = {}) {
  return {
    id,
    boardType: 'square8',
    status: 'completed',
    playerCount: 2,
    maxPlayers: 2,
    winnerId: 'user-1',
    createdAt: new Date('2026-01-01T00:00:00Z').toISOString(),
    moveCount: 42,
    ...overrides,
  };
}

function reply(games: unknown[], total = games.length) {
  return { games, pagination: { total, limit: 20, offset: 0, hasMore: false } };
}

function renderPage() {
  return render(
    <MemoryRouter>
      <GameHistoryPage />
    </MemoryRouter>
  );
}

describe('GameHistoryPage', () => {
  let consoleError: jest.SpyInstance;

  beforeEach(() => {
    jest.clearAllMocks();
    getUserGames.mockReset();
    consoleError = jest.spyOn(console, 'error').mockImplementation(() => {});
  });

  afterEach(() => {
    consoleError.mockRestore();
  });

  it('renders games on success', async () => {
    getUserGames.mockResolvedValue(reply([makeGame('g1'), makeGame('g2', { winnerId: 'u2' })]));
    renderPage();

    expect(await screen.findByText('Victory')).toBeInTheDocument();
    expect(screen.getByText('Defeat')).toBeInTheDocument();
    expect(screen.getByText('2 total games')).toBeInTheDocument();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('renders the empty message when there are no games', async () => {
    getUserGames.mockResolvedValue(reply([]));
    renderPage();

    expect(await screen.findByText('No completed games yet')).toBeInTheDocument();
    expect(screen.getByText('0 total games')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Try Again' })).not.toBeInTheDocument();
  });

  it('shows an error and retry, not the empty message, when the request fails', async () => {
    getUserGames.mockRejectedValue(new Error('network down'));
    renderPage();

    expect(await screen.findByText('Failed to load game history')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Try Again' })).toBeInTheDocument();
    expect(screen.queryByText('No completed games yet')).not.toBeInTheDocument();
    expect(screen.queryByText(/total games/)).not.toBeInTheDocument();
    expect(consoleError).toHaveBeenCalled();
  });

  it('retry requests again and a successful reply shows games and clears the error', async () => {
    getUserGames.mockRejectedValueOnce(new Error('boom'));
    getUserGames.mockResolvedValueOnce(reply([makeGame('g1')]));
    renderPage();

    fireEvent.click(await screen.findByRole('button', { name: 'Try Again' }));

    expect(await screen.findByText('Victory')).toBeInTheDocument();
    expect(screen.queryByText('Failed to load game history')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Try Again' })).not.toBeInTheDocument();
    expect(getUserGames).toHaveBeenCalledTimes(2);
  });

  it('when paging fails, shows only the error (not the previous page rows); retry reloads that page', async () => {
    getUserGames.mockResolvedValueOnce(reply([makeGame('g1')], 40));
    getUserGames.mockRejectedValueOnce(new Error('boom'));
    getUserGames.mockResolvedValueOnce(reply([makeGame('g21', { winnerId: 'u2' })], 40));
    renderPage();

    await screen.findByText('Victory');
    fireEvent.click(screen.getByRole('button', { name: 'Next' }));

    expect(await screen.findByText('Failed to load game history')).toBeInTheDocument();
    expect(screen.queryByText('Victory')).not.toBeInTheDocument();
    expect(screen.queryByText('No completed games yet')).not.toBeInTheDocument();
    expect(screen.queryByText(/total games/)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Try Again' }));
    expect(await screen.findByText('Defeat')).toBeInTheDocument();
    await waitFor(() =>
      expect(screen.queryByText('Failed to load game history')).not.toBeInTheDocument()
    );
    // Retry asked for the page that failed (offset 20), not page 1.
    expect(getUserGames).toHaveBeenLastCalledWith(
      'user-1',
      expect.objectContaining({ offset: 20 })
    );
  });
});
