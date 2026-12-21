import { StrictMode } from 'react';
import { act, render, screen, waitFor, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import GameHistoryPage from '../../src/client/pages/GameHistoryPage';
import { gameApi } from '../../src/client/services/api';

jest.mock('../../src/client/services/api');
jest.mock('../../src/client/hooks/useDocumentTitle', () => ({
  useDocumentTitle: jest.fn(),
}));
const mockAuth: { user: { id: string; username: string } | null } = {
  user: { id: 'user-1', username: 'TestUser' },
};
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
  return render(page());
}

function page() {
  return (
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

  describe('history request ownership', () => {
    const first = mockAuth.user;
    const second = { id: 'user-2', username: 'Second' };
    const current = reply([
      makeGame('current', { winnerId: second.id }),
      makeGame('lost'),
      makeGame('drawn', { winnerId: null }),
    ]);
    function pending() {
      let resolve!: (value: ReturnType<typeof reply>) => void;
      let reject!: (error: Error) => void;
      const promise = new Promise<ReturnType<typeof reply>>((yes, no) => {
        resolve = yes;
        reject = no;
      });
      getUserGames.mockReturnValueOnce(promise);
      return { resolve, reject };
    }

    afterEach(() => {
      mockAuth.user = first;
    });

    it('keeps the current list and count after a late response for another user', async () => {
      const old = pending();
      getUserGames.mockResolvedValueOnce(current);
      const view = renderPage();
      mockAuth.user = second;
      view.rerender(page());
      await screen.findByText('3 total games');
      await act(async () => old.resolve(reply([makeGame('old')], 51)));
      expect(screen.getByText('3 total games')).toBeInTheDocument();
      expect(screen.getAllByText('View')[0]).toHaveAttribute('href', '/game/current');
    });

    it('does not show a stale error over the new list', async () => {
      const old = pending();
      getUserGames.mockResolvedValueOnce(current);
      const view = renderPage();
      mockAuth.user = second;
      view.rerender(page());
      await screen.findByText('Victory');
      await act(async () => old.reject(new Error('stale')));
      expect(screen.queryByRole('alert')).not.toBeInTheDocument();
      expect(screen.getByText('3 total games')).toBeInTheDocument();
    });

    it('keeps a new request loading without exposing old links or export controls', async () => {
      const old = pending();
      const active = pending();
      const view = renderPage();
      mockAuth.user = second;
      view.rerender(page());
      await act(async () => old.resolve(reply([makeGame('old')])));
      expect(screen.queryByText('View')).not.toBeInTheDocument();
      expect(screen.queryByText(/^(CSV|JSON)$/)).not.toBeInTheDocument();
      expect(screen.queryByText(/total games/)).not.toBeInTheDocument();
      await act(async () => active.reject(new Error('current')));
      expect(screen.getByRole('alert')).toHaveTextContent('Failed to load');
    });

    it('discards loaded rows and export controls when the account goes away', async () => {
      getUserGames.mockResolvedValueOnce(current);
      const view = renderPage();
      await screen.findByText('CSV');
      mockAuth.user = null;
      view.rerender(page());
      expect(screen.queryByText(/^(CSV|JSON)$/)).not.toBeInTheDocument();
      expect(screen.queryAllByText('View')).toHaveLength(0);
      expect(getUserGames).toHaveBeenCalledTimes(1);
    });

    it('opens page one without the previous account filters after changing accounts', async () => {
      getUserGames
        .mockResolvedValueOnce(reply([makeGame('old')], 41))
        .mockResolvedValueOnce(reply([makeGame('next')], 41))
        .mockResolvedValueOnce(current);
      const view = renderPage();
      fireEvent.click(await screen.findByText('Next'));
      await screen.findByText('Page 2 of 3');
      fireEvent.change(screen.getAllByRole('combobox')[1], { target: { value: 'wins' } });
      mockAuth.user = second;
      view.rerender(page());
      await screen.findByText('3 total games');
      expect(getUserGames).toHaveBeenLastCalledWith(
        second.id,
        expect.objectContaining({ offset: 0 })
      );
      expect(screen.getAllByText('View')).toHaveLength(3);
    });

    it('ignores an earlier page-one response after moving to page two', async () => {
      // Strict Mode starts two initial reads. Resolve the superseding one first.
      const old = pending();
      getUserGames
        .mockResolvedValueOnce(reply([makeGame('first')], 35))
        .mockResolvedValueOnce(reply([makeGame('next', { winnerId: second.id })], 35));
      render(<StrictMode>{page()}</StrictMode>);
      fireEvent.click(await screen.findByText('Next'));
      await screen.findByText('Page 2 of 2');
      await act(async () => old.resolve(reply([makeGame('late')], 35)));
      expect(screen.getByText('View')).toHaveAttribute('href', '/game/next');
      expect(screen.getByText('Defeat')).toBeInTheDocument();
      expect(screen.getByText('Page 2 of 2')).toBeInTheDocument();
    });

    it('exports both formats for the active account only', async () => {
      const old = pending();
      getUserGames.mockResolvedValueOnce(current);
      const view = renderPage();
      mockAuth.user = second;
      view.rerender(page());
      await screen.findByText('JSON');
      await act(async () => old.resolve(reply([makeGame('old')])));
      const blobs: Blob[] = [];
      const { createObjectURL, revokeObjectURL } = URL;
      const click = jest.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
      URL.createObjectURL = (blob) => {
        blobs.push(blob as Blob);
        return 'blob:history';
      };
      URL.revokeObjectURL = jest.fn();
      try {
        fireEvent.click(screen.getByText('JSON'));
        fireEvent.click(screen.getByText('CSV'));
      } finally {
        click.mockRestore();
        if (createObjectURL) URL.createObjectURL = createObjectURL;
        else Reflect.deleteProperty(URL, 'createObjectURL');
        if (revokeObjectURL) URL.revokeObjectURL = revokeObjectURL;
        else Reflect.deleteProperty(URL, 'revokeObjectURL');
      }
      const [json, csv] = await Promise.all(
        blobs.map(
          (blob) =>
            new Promise<string>((resolve, reject) => {
              const reader = new FileReader();
              reader.onload = () => resolve(String(reader.result));
              reader.onerror = () => reject(reader.error);
              reader.readAsText(blob);
            })
        )
      );
      expect(JSON.parse(json)).toEqual([
        expect.objectContaining({ gameId: 'current', result: 'Win' }),
        expect.objectContaining({ gameId: 'lost', result: 'Loss' }),
        expect.objectContaining({ gameId: 'drawn', result: 'Draw' }),
      ]);
      expect(csv).not.toContain('"old"');
      expect(csv).toMatch(/"Win".*"current"/);
      expect(csv).toMatch(/"Loss".*"lost"/);
      expect(csv).toMatch(/"Draw".*"drawn"/);
    });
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
