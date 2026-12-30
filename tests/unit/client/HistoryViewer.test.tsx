import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import HomePage from '../../../src/client/pages/HomePage';
import GameHistoryPage from '../../../src/client/pages/GameHistoryPage';
import api from '../../../src/client/services/api';
import { loadOnlineReview } from '../../../src/client/services/gameReview';
import { createTestGameState } from '../../utils/fixtures';

// Storage can change in another tab before React observes the new account.
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'first', username: 'First' } }),
}));
jest.mock('../../../src/client/hooks/useSiteStats', () => ({ useSiteStats: () => null }));

function signIn(userId: string) {
  localStorage.setItem('token', 'mock.' + btoa(JSON.stringify({ userId })) + '.test');
}

describe('completed game requests during an account switch', () => {
  const adapter = api.defaults.adapter;
  const sent = jest.fn();
  let previous: string | null;
  let errors: jest.SpyInstance;

  beforeEach(() => {
    previous = localStorage.getItem('token');
    signIn('first');
    errors = jest.spyOn(console, 'error').mockImplementation(() => {});
    sent.mockReset();
    api.defaults.adapter = async (config) => {
      sent(config.url);
      const { searchParams } = new URL(config.url ?? '', 'https://example.test');
      const limit = Number(searchParams.get('limit'));
      const offset = Number(searchParams.get('offset'));
      const total = limit + 1;
      const games = Array.from({ length: offset ? 1 : limit }, (_, i) => ({
        id: 'game-' + (offset + i),
        status: 'completed',
        boardType: 'square8',
        playerCount: 2,
        maxPlayers: 2,
        moveCount: 4,
        createdAt: '2026-01-01T00:00:00Z',
      }));
      const data = { games, pagination: { limit, offset, total, hasMore: offset === 0 } };
      return { config, status: 200, statusText: 'OK', headers: {}, data: { success: true, data } };
    };
  });

  afterEach(() => {
    errors.mockRestore();
    if (adapter === undefined) delete api.defaults.adapter;
    else api.defaults.adapter = adapter;
    if (previous === null) localStorage.removeItem('token');
    else localStorage.setItem('token', previous);
  });

  it('keeps hosted review reads with the viewer even before the storage event', async () => {
    const game = createTestGameState();
    const review = () => loadOnlineReview(game, undefined, undefined, undefined, 'first');
    signIn('second');
    await expect(review()).rejects.toThrow(/sign-in changed/i);
    expect(sent).not.toHaveBeenCalled();
    signIn('first');
    // The list adapter does not supply recordings. The original viewer
    // should reach both endpoints and get a normal response error.
    await expect(review()).rejects.toThrow(/could not load/i);
    expect(sent.mock.calls.map(([url]) => url).sort()).toEqual([
      '/games/' + game.id,
      '/games/' + game.id + '/history',
    ]);
  });

  it('drops pending hosted review reads if the account changes in flight', async () => {
    sent.mockImplementationOnce(() => signIn('second'));
    await expect(
      loadOnlineReview(createTestGameState(), undefined, undefined, undefined, 'first')
    ).rejects.toThrow(/sign-in changed/i);
    expect(sent).toHaveBeenCalled();
  });

  it.each([HomePage, GameHistoryPage])(
    'never sends a queued %p read as the next player',
    async (Page) => {
      const index = api.interceptors.request.use((config) => {
        signIn('second');
        return config;
      });
      try {
        await act(async () => {
          render(
            <MemoryRouter>
              <Page />
            </MemoryRouter>
          );
        });
        expect(sent).not.toHaveBeenCalled();
      } finally {
        api.interceptors.request.eject(index);
      }
    }
  );

  it('discards recent games received after the account changed', async () => {
    sent.mockImplementationOnce(() => signIn('second'));
    await act(async () => {
      render(
        <MemoryRouter>
          <HomePage />
        </MemoryRouter>
      );
    });
    expect(sent).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole('heading', { name: /recent games/i })).not.toBeInTheDocument();
  });

  it('withholds late page exports and retries the requested offset only as the original player', async () => {
    await act(async () => {
      render(
        <MemoryRouter>
          <GameHistoryPage />
        </MemoryRouter>
      );
    });
    expect(screen.getByText('CSV')).toBeVisible();
    sent.mockImplementationOnce(() => signIn('second'));
    const click = async (name: string) =>
      act(async () => {
        fireEvent.click(screen.getByRole('button', { name }));
      });
    await click('Next');
    expect(screen.queryByText('JSON')).not.toBeInTheDocument();
    expect(screen.queryByText('CSV')).not.toBeInTheDocument();
    await click('Try Again');
    expect(sent).toHaveBeenCalledTimes(2);
    signIn('first');
    await click('Try Again');
    expect(sent).toHaveBeenCalledTimes(3);
    expect(sent).toHaveBeenLastCalledWith(expect.stringContaining('offset=20'));
    expect(screen.getByText('JSON')).toBeVisible();
    expect(screen.getByText('View')).toHaveAttribute('href', '/game/game-20');
  });
});
