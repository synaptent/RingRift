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
const first = { id: 'user-1', username: 'TestUser' };
const mockAuth: { user: typeof first | null } = { user: first };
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

function page() {
  return (
    <MemoryRouter>
      <HomePage />
    </MemoryRouter>
  );
}

function renderPage() {
  return render(page());
}

describe('HomePage recent games and welcome banner', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    getUserGames.mockReset();
    localStorage.clear();
  });

  describe('home history ownership', () => {
    const second = { id: 'user-2', username: 'Second' };
    function pending() {
      let resolve!: (value: ReturnType<typeof reply>) => void;
      let reject!: (error: Error) => void;
      getUserGames.mockReturnValueOnce(
        new Promise<ReturnType<typeof reply>>((yes, no) => {
          resolve = yes;
          reject = no;
        })
      );
      return { resolve, reject };
    }

    afterEach(() => {
      mockAuth.user = first;
    });

    it('removes loaded game links immediately when the account changes', async () => {
      getUserGames.mockResolvedValueOnce(reply([makeGame('old')]));
      const request = pending();
      const view = renderPage();
      await screen.findByText('Recent Games');
      mockAuth.user = second;
      view.rerender(page());
      expect(screen.queryByText('Recent Games')).not.toBeInTheDocument();
      expect(screen.queryByLabelText(BANNER)).not.toBeInTheDocument();
      expect(getUserGames).toHaveBeenLastCalledWith(second.id, { limit: 5, status: 'completed' });
      await act(async () => request.resolve(reply([])));
      expect(screen.getByLabelText(BANNER)).toBeInTheDocument();
    });

    it('shows no prior games or welcome banner after a failed replacement request', async () => {
      getUserGames.mockResolvedValueOnce(reply([makeGame('old')]));
      const request = pending();
      const view = renderPage();
      await screen.findByText('Recent Games');
      mockAuth.user = second;
      view.rerender(page());
      await act(async () => request.reject(new Error('offline')));
      expect(screen.queryByText('Recent Games')).not.toBeInTheDocument();
      expect(screen.queryByLabelText(BANNER)).not.toBeInTheDocument();
      expect(view.container.querySelector('a[href="/game/old"]')).toBeNull();
    });

    it('does not revive loaded rows when the same account signs back in', async () => {
      getUserGames.mockResolvedValueOnce(reply([makeGame('old')]));
      const request = pending();
      const view = renderPage();
      await screen.findByText('Recent Games');
      mockAuth.user = null;
      view.rerender(page());
      expect(screen.queryByText('Recent Games')).not.toBeInTheDocument();
      mockAuth.user = first;
      view.rerender(page());
      expect(view.container.querySelector('a[href="/game/old"]')).toBeNull();
      await act(async () => request.resolve(reply([makeGame('current')])));
      expect(view.container.querySelector('a[href="/game/current"]')).toHaveTextContent('W');
    });

    it('keeps the new account result on late completion and same-account rerender', async () => {
      const old = pending();
      getUserGames.mockResolvedValueOnce(reply([{ ...makeGame('current'), winnerId: second.id }]));
      const view = renderPage();
      mockAuth.user = second;
      view.rerender(page());
      await screen.findByText('Recent Games');
      await act(async () => old.resolve(reply([])));
      mockAuth.user = { ...second, username: 'Updated' };
      view.rerender(page());
      expect(view.container.querySelector('a[href="/game/current"]')).toHaveTextContent('W');
      expect(screen.queryByLabelText(BANNER)).not.toBeInTheDocument();
      expect(getUserGames).toHaveBeenCalledTimes(2);
    });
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
