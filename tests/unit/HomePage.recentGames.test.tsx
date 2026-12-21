import { render, screen, waitFor, act, fireEvent } from '@testing-library/react';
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

  describe('welcome storage', () => {
    const key = 'ringrift:welcome-dismissed';
    beforeEach(() => {
      getUserGames.mockResolvedValue(reply([]));
    });
    afterEach(() => {
      jest.restoreAllMocks();
    });

    it('keeps home navigation when a preference read is blocked', async () => {
      const read = Storage.prototype.getItem;
      jest.spyOn(Storage.prototype, 'getItem').mockImplementation(function (this: Storage, name) {
        if (name === key) throw new DOMException('Blocked', 'SecurityError');
        return read.call(this, name);
      });
      await act(async () => {
        renderPage();
      });
      expect(screen.getByLabelText(BANNER)).toBeVisible();
      expect(screen.getByRole('link', { name: /Play Now/ })).toHaveAttribute(
        'href',
        '/sandbox?preset=learn-basics'
      );
    });

    it.each(['QuotaExceededError', 'SecurityError'])(
      'still dismisses for this visit on %s',
      async (name) => {
        renderPage();
        const button = await screen.findByLabelText(BANNER);
        const write = jest.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
          throw new DOMException('Cannot write', name);
        });
        fireEvent.click(button);
        expect(write).toHaveBeenCalledWith(key, '1');
        expect(localStorage.getItem(key)).toBeNull();
        expect(screen.queryByLabelText(BANNER)).not.toBeInTheDocument();
        expect(screen.getByRole('link', { name: /Play Now/ })).toBeVisible();
      }
    );

    it('remembers dismissal on later visits when the preference was saved', async () => {
      const view = renderPage();
      fireEvent.click(await screen.findByLabelText(BANNER));
      expect(localStorage.getItem(key)).toBe('1');
      view.unmount();
      await act(async () => {
        renderPage();
      });
      expect(getUserGames).toHaveBeenCalledTimes(2);
      expect(screen.queryByLabelText(BANNER)).not.toBeInTheDocument();
    });
  });

  describe('recent games recovery', () => {
    const game = makeGame('valid');

    it.each([
      ['null response', null],
      ['missing list', {}],
      ['empty-looking object', { ...reply([]), games: { length: 0 } }],
      ['plain object', { ...reply([]), games: {} }],
      ['mixed response', reply([null, game])],
      ['missing id', reply([{ ...game, id: undefined }])],
      ['non-string id', reply([{ ...game, id: 88 }])],
      ['ambiguous game link', reply([game, game])],
      ['unfinished game', reply([{ ...game, status: 'active' }])],
      ['unreadable board', reply([{ ...game, boardType: {} }])],
      ['contradictory total', { games: [], pagination: reply([game]).pagination }],
      ['wrong offset', { games: [], pagination: { ...reply([]).pagination, offset: 5 } }],
    ])('preserves navigation without games or onboarding on %s', async (_, data) => {
      getUserGames.mockResolvedValueOnce(data);
      await act(async () => {
        renderPage();
      });
      expect(screen.getByRole('link', { name: /Play Now/ })).toHaveAttribute(
        'href',
        '/sandbox?preset=learn-basics'
      );
      expect(screen.getByText('Practice Mode')).toBeInTheDocument();
      expect(screen.queryByText('Recent Games')).not.toBeInTheDocument();
      expect(screen.queryByLabelText(BANNER)).not.toBeInTheDocument();
      expect(document.querySelector('a[href^="/game/"]')).toBeNull();
    });

    it('hides invalid end dates without losing the game result', async () => {
      getUserGames.mockResolvedValueOnce(
        reply([
          { ...game, winnerId: null, winnerSeat: 2, endedAt: 'not-a-date' },
          { ...makeGame('draw'), winnerId: null, endedAt: { toString: null } },
        ])
      );
      await act(async () => {
        renderPage();
      });
      expect(screen.getByText('L').closest('a')).toHaveAttribute('href', '/game/valid');
      expect(screen.getByText('D').closest('a')).toHaveAttribute('href', '/game/draw');
      expect(screen.queryByText(/invalid date/i)).not.toBeInTheDocument();
    });

    it('lets players start a game while the optional history is still pending', () => {
      getUserGames.mockReturnValueOnce(new Promise(() => {}));
      renderPage();
      expect(screen.getByRole('link', { name: /Play Now/ })).toHaveAttribute(
        'href',
        '/sandbox?preset=learn-basics'
      );
      expect(screen.queryByLabelText(BANNER)).not.toBeInTheDocument();
    });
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

describe('home challenge link', () => {
  const clipboard = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  const command = Object.getOwnPropertyDescriptor(document, 'execCommand');
  const write = jest.fn<Promise<void>, [string]>();
  const legacy = jest.fn<boolean, [string]>();
  const url = window.location.origin + '/sandbox?preset=sq8-1h-1ai';
  const copied = () => screen.queryByText(/link copied/i);
  async function copy() {
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /challenge a friend/i }));
    });
  }
  function delay() {
    let resolve!: () => void;
    let reject!: (err: Error) => void;
    write.mockReturnValueOnce(
      new Promise<void>((yes, no) => {
        resolve = yes;
        reject = no;
      })
    );
    return { resolve, reject };
  }
  beforeEach(() => {
    mockAuth.user = null;
    jest.useFakeTimers();
    write.mockReset().mockResolvedValue(undefined);
    legacy.mockReset().mockReturnValue(false);
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText: write },
    });
    Object.defineProperty(document, 'execCommand', { configurable: true, value: legacy });
  });
  afterEach(() => {
    if (clipboard) Object.defineProperty(navigator, 'clipboard', clipboard);
    else Reflect.deleteProperty(navigator, 'clipboard');
    if (command) Object.defineProperty(document, 'execCommand', command);
    else Reflect.deleteProperty(document, 'execCommand');
    mockAuth.user = first;
    jest.useRealTimers();
  });

  it('renews the confirmation for two seconds after every success', async () => {
    renderPage();
    await copy();
    expect(write).toHaveBeenCalledWith(url);
    act(() => {
      jest.advanceTimersByTime(1500);
    });
    await copy();
    act(() => {
      jest.advanceTimersByTime(1999);
    });
    expect(copied()).toBeInTheDocument();
    act(() => {
      jest.advanceTimersByTime(1);
    });
    expect(copied()).toBeNull();
    expect(legacy).not.toHaveBeenCalled();
  });

  it.each(['missing', 'denied'])(
    'honors a successful fallback with %s clipboard access',
    async (reason) => {
      if (reason === 'missing') Reflect.deleteProperty(navigator, 'clipboard');
      else write.mockRejectedValueOnce(new Error('denied'));
      legacy.mockReturnValueOnce(true);
      renderPage();
      await copy();
      expect(legacy).toHaveBeenCalledWith('copy');
      expect(copied()).toBeInTheDocument();
      expect(document.querySelector('textarea')).toBeNull();
    }
  );

  it.each(['refused', 'threw'])(
    'offers manual copy when fallback %s, then allows a retry',
    async (reason) => {
      write.mockRejectedValueOnce(new Error('denied'));
      if (reason === 'threw')
        legacy.mockImplementationOnce(() => {
          throw new Error('blocked');
        });
      renderPage();
      await copy();
      expect(copied()).toBeNull();
      expect(document.querySelector('textarea')).toBeNull();
      const input = screen.getByRole('textbox', { name: /copy.*link/i });
      expect(input).toHaveValue(url);
      expect(input).toHaveAttribute('readonly');
      fireEvent.focus(input);
      expect(input).toHaveProperty('selectionEnd', url.length);
      await copy();
      expect(copied()).toBeInTheDocument();
      expect(screen.queryByRole('textbox')).toBeNull();
    }
  );

  it('does not attempt fallback for an older rejection', async () => {
    const old = delay();
    renderPage();
    await copy();
    await copy();
    await act(async () => old.reject(new Error('late')));
    expect(legacy).not.toHaveBeenCalled();
    expect(copied()).toBeInTheDocument();
  });
  it('does not replace a newer manual link with a late success', async () => {
    const old = delay();
    renderPage();
    await copy();
    write.mockRejectedValueOnce(new Error('denied'));
    await copy();
    await act(async () => old.resolve());
    expect(copied()).toBeNull();
    expect(screen.getByRole('textbox')).toHaveValue(url);
  });

  it('clears the timer and ignores outstanding copies after leaving Home', async () => {
    const view = renderPage();
    await copy();
    const old = delay();
    await copy();
    view.unmount();
    await act(async () => old.reject(new Error('late')));
    jest.runAllTicks();
    expect(legacy).not.toHaveBeenCalled();
    expect(jest.getTimerCount()).toBe(0);
  });
});
