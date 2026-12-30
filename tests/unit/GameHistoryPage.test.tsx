import { Profiler, StrictMode } from 'react';
import { act, render, screen, waitFor, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import userEvent from '@testing-library/user-event';
import { Link, MemoryRouter, Route, Routes, useNavigate } from 'react-router-dom';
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
    isRated: false,
    winnerId: 'user-1',
    createdAt: new Date('2026-01-01T00:00:00Z').toISOString(),
    moveCount: 42,
    ...overrides,
  };
}

function reply(games: unknown[], total = games.length, offset = 0) {
  return { games, pagination: { total, limit: 20, offset, hasMore: offset + 20 < total } };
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
  let priorToken: string | null;

  function storeAccount(userId: string, version = 1) {
    localStorage.setItem('token', 'mock.' + btoa(JSON.stringify({ userId, version })) + '.test');
  }

  beforeEach(() => {
    jest.clearAllMocks();
    priorToken = localStorage.getItem('token');
    storeAccount('user-1');
    getUserGames.mockReset();
    consoleError = jest.spyOn(console, 'error').mockImplementation(() => {});
  });

  afterEach(() => {
    consoleError.mockRestore();
    if (priorToken === null) localStorage.removeItem('token');
    else localStorage.setItem('token', priorToken);
  });

  async function downloadBoth(filenames: string[] = []) {
    const blobs: Blob[] = [];
    const { createObjectURL, revokeObjectURL } = URL;
    const click = jest.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (
      this: HTMLAnchorElement
    ) {
      filenames.push(this.download);
    });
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
    return Promise.all(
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
  }

  it('keeps unavailable results out of draws on screen and in both downloads', async () => {
    getUserGames.mockResolvedValueOnce(
      reply([
        makeGame('unknown', { winnerId: null, outcome: 'timeout', outcomeAvailable: false }),
        makeGame('draw', { winnerId: null, outcome: 'draw', moveCount: 7 }),
      ])
    );
    renderPage();
    await screen.findByText('42 moves');
    expect(screen.getByText('Unavailable', { selector: 'span' })).toBeVisible();
    expect(screen.getAllByText('Draw')).toHaveLength(1);
    const [json, csv] = await downloadBoth();
    expect(JSON.parse(json)).toEqual([
      expect.objectContaining({ gameId: 'unknown', result: 'Unavailable' }),
      expect.objectContaining({ gameId: 'draw', result: 'Draw' }),
    ]);
    expect(csv).toContain('"Unavailable","timeout"');
    fireEvent.change(screen.getAllByRole('combobox')[1], { target: { value: 'draws' } });
    expect(screen.queryByText('42 moves')).toBeNull();
    expect(screen.getByText('7 moves')).toBeVisible();
    fireEvent.change(screen.getAllByRole('combobox')[1], { target: { value: 'unavailable' } });
    expect(screen.getByText('42 moves')).toBeVisible();
    expect(screen.queryByText('7 moves')).toBeNull();
  });

  describe('page recovery', () => {
    const first = Array.from({ length: 20 }, (_, i) => makeGame('first-' + i));

    it('never offers the previous rows for download under a new page number', async () => {
      getUserGames
        .mockResolvedValueOnce(reply(first, 21))
        .mockResolvedValueOnce(reply([makeGame('last')], 21, 20));
      const downloadable: Array<string | null> = [];
      render(
        <Profiler
          id="history"
          onRender={() => {
            // Observe even the first commit before the loading effect runs.
            if (screen.queryByText('Page 2 of 2') && screen.queryByText('JSON')) {
              downloadable.push(
                screen.getAllByRole('link', { name: 'View' })[0].getAttribute('href')
              );
            }
          }}
        >
          {page()}
        </Profiler>
      );
      fireEvent.click(await screen.findByText('Next'));
      await screen.findByText('Page 2 of 2');
      expect(new Set(downloadable)).toEqual(new Set(['/game/last']));
    });

    it.each([
      ['a new game', ['a', 'b', 'c']],
      ['a removed game', ['a']],
      ['a repeated game at the same total', ['first-19', 'b']],
    ] as const)('offers a fresh start after %s without mixing downloads', async (_, ids) => {
      getUserGames
        .mockResolvedValueOnce(reply(first, 22))
        .mockResolvedValueOnce(
          reply(
            ids.map((id) => makeGame(id)),
            20 + ids.length,
            20
          )
        )
        .mockResolvedValueOnce(reply(first, 20 + ids.length));
      renderPage();
      fireEvent.click(await screen.findByText('Next'));
      await screen.findByText('Page 2 of 2');
      expect(screen.getByText(/history changed between pages/i)).toBeVisible();
      const [json, csv] = await downloadBoth();
      expect(JSON.parse(json).map((row: { gameId: string }) => row.gameId)).toEqual(ids);
      expect(csv).not.toContain('"first-0"');
      expect(csv.split('\n')).toHaveLength(ids.length + 1);
      expect(getUserGames).toHaveBeenCalledTimes(2);
      const refresh = screen.getByRole('button', { name: 'Refresh from first page' });
      refresh.focus();
      fireEvent.click(refresh);
      await screen.findByText('Page 1 of 2');
      expect(screen.getByRole('region', { name: 'Game history page 1 of 2' })).toHaveFocus();
      expect(screen.queryByText(/history changed between pages/i)).toBeNull();
      expect(getUserGames.mock.calls.map(([, options]) => options.offset)).toEqual([0, 20, 0]);
    });

    it('keeps the warning on later pages but never across accounts', async () => {
      const original = mockAuth.user;
      const second = Array.from({ length: 20 }, (_, i) => makeGame('second-' + i));
      getUserGames
        .mockResolvedValueOnce(reply(first, 41))
        .mockResolvedValueOnce(reply(second, 42, 20))
        .mockResolvedValueOnce(reply([makeGame('a'), makeGame('b')], 42, 40))
        .mockResolvedValueOnce(reply([makeGame('other', { moveCount: 7 })]));
      const view = renderPage();
      fireEvent.click(await screen.findByText('Next'));
      await screen.findByText('Page 2 of 3');
      fireEvent.click(screen.getByText('Next'));
      await screen.findByText('Page 3 of 3');
      expect(screen.getByText('Refresh from first page')).toBeVisible();
      try {
        mockAuth.user = { id: 'user-2', username: 'Other' };
        view.rerender(page());
        await screen.findByText('7 moves');
        expect(screen.queryByText('Refresh from first page')).toBeNull();
        expect(screen.queryByText('Reload this page')).toBeNull();
      } finally {
        mockAuth.user = original;
      }
    });

    it('detects a repeated game that appears only when a short page is reloaded', async () => {
      const last = makeGame('last');
      getUserGames
        .mockResolvedValueOnce(reply(first, 22))
        .mockResolvedValueOnce(reply([last], 22, 20))
        .mockResolvedValueOnce(reply([first[19], last], 22, 20));
      renderPage();
      fireEvent.click(await screen.findByText('Next'));
      fireEvent.click(await screen.findByRole('button', { name: 'Reload this page' }));
      await screen.findByText('Page 2 of 2');
      expect(screen.getByText(/history changed between pages/i)).toBeVisible();
      expect(screen.getByRole('button', { name: 'Refresh from first page' })).toBeEnabled();
    });

    it('reloads an incomplete final page at the same offset and preserves the filter', async () => {
      const known = makeGame('known');
      const recovered = makeGame('recovered', { boardType: 'hex8' });
      getUserGames
        .mockResolvedValueOnce(reply(first, 22))
        .mockResolvedValueOnce(reply([known], 22, 20))
        .mockResolvedValueOnce(reply([known, recovered], 22, 20));
      renderPage();
      fireEvent.click(await screen.findByText('Next'));
      await screen.findByText('Page 2 of 2');
      expect(screen.getByText('Next')).toBeDisabled();
      expect(screen.getByText('Downloads include only 1 of 22 games.')).toBeVisible();
      fireEvent.change(screen.getAllByRole('combobox')[0], { target: { value: 'hex8' } });
      expect(screen.queryByText('JSON')).toBeNull();
      const reload = screen.getByRole('button', { name: 'Reload this page' });
      reload.focus();
      fireEvent.click(reload);
      await screen.findByText('JSON');
      expect(screen.getByRole('region', { name: 'Game history page 2 of 2' })).toHaveFocus();
      expect(screen.queryByText('Reload this page')).toBeNull();
      expect(screen.queryByText('Refresh from first page')).toBeNull();
      expect(screen.getAllByRole('combobox')[0]).toHaveValue('hex8');
      expect(getUserGames.mock.calls.map(([, options]) => options.offset)).toEqual([0, 20, 20]);
      const names: string[] = [];
      const [json, csv] = await downloadBoth(names);
      expect(names).toEqual([
        'ringrift-games-partial-page-2.json',
        'ringrift-games-partial-page-2.csv',
      ]);
      expect(JSON.parse(json)).toEqual([expect.objectContaining({ gameId: 'recovered' })]);
      expect(csv).toContain('"recovered"');
      expect(csv).not.toContain('"known"');
    });
  });

  describe('download scope', () => {
    it('identifies the visible subset by count and page on both downloads', async () => {
      const rows = Array.from({ length: 20 }, (_, i) => makeGame('first-' + i));
      getUserGames
        .mockResolvedValueOnce(reply(rows, 21))
        .mockResolvedValueOnce(reply([makeGame('last')], 21, 20));
      renderPage();
      await screen.findByText('Page 1 of 2');
      expect(screen.getByText('Downloads include only 20 of 21 games.')).toBeVisible();
      fireEvent.click(screen.getByText('Next'));
      await screen.findByText('Page 2 of 2');
      expect(screen.getByText('Downloads include only 1 of 21 games.')).toBeVisible();
      for (const name of ['CSV', 'JSON']) {
        expect(screen.getByRole('button', { name })).toHaveAccessibleDescription(
          'Downloads include only 1 of 21 games.'
        );
      }
      const names: string[] = [];
      const [json, csv] = await downloadBoth(names);
      expect(names).toEqual([
        'ringrift-games-partial-page-2.json',
        'ringrift-games-partial-page-2.csv',
      ]);
      expect(JSON.parse(json)).toEqual([expect.objectContaining({ gameId: 'last' })]);
      expect(csv.split('\n')).toHaveLength(2);
      expect(getUserGames).toHaveBeenCalledTimes(2);
    });

    it('marks a filtered page as partial and restores ordinary names after clearing filters', async () => {
      getUserGames.mockResolvedValueOnce(
        reply([makeGame('one'), makeGame('two', { boardType: 'hex8' })])
      );
      renderPage();
      const [board] = await screen.findAllByRole('combobox');
      fireEvent.change(board, { target: { value: 'hex8' } });
      const names: string[] = [];
      await downloadBoth(names);
      expect(names).toEqual([
        'ringrift-games-partial-page-1.json',
        'ringrift-games-partial-page-1.csv',
      ]);
      expect(screen.getByText('Downloads include only 1 of 2 games.')).toBeVisible();
      fireEvent.change(board, { target: { value: 'all' } });
      expect(screen.queryByText(/Downloads include only/)).toBeNull();
      expect(screen.getByText('CSV')).not.toHaveAttribute('aria-describedby');
      await downloadBoth(names);
      expect(names.slice(2)).toEqual(['ringrift-games.json', 'ringrift-games.csv']);
      expect(getUserGames).toHaveBeenCalledTimes(1);
    });

    it('preserves names for a complete history', async () => {
      getUserGames.mockResolvedValueOnce(reply([makeGame('only')]));
      renderPage();
      await screen.findByText('JSON');
      expect(screen.queryByText(/Downloads include only/)).toBeNull();
      const names: string[] = [];
      await downloadBoth(names);
      expect(names).toEqual(['ringrift-games.json', 'ringrift-games.csv']);
    });
  });

  describe('recorded history metadata', () => {
    it.each([
      ['missing counts', { playerCount: null }],
      ['only one surviving account', { playerCount: 1, numPlayers: 1 }],
      ['contradictory counts', { playerCount: 2, numPlayers: 3 }],
      ['non-numeric alias', { playerCount: undefined, numPlayers: '3' }],
      ['fractional alias', { playerCount: undefined, numPlayers: 2.5 }],
      ['alias above capacity', { playerCount: undefined, numPlayers: 5 }],
    ] as const)('does not invent a player count for %s', async (_, fields) => {
      getUserGames.mockResolvedValueOnce(reply([makeGame('old', { maxPlayers: 4, ...fields })]));
      renderPage();
      await screen.findByText('JSON');
      expect(screen.getByText('Player count unavailable')).toBeVisible();
      expect(screen.getByRole('link', { name: 'View' })).toHaveAttribute('href', '/game/old');
      const [json, csv] = await downloadBoth();
      expect(JSON.parse(json)).toEqual([expect.objectContaining({ players: null })]);
      expect(csv).toContain('"Square 8x8","","Win"');
    });

    it('uses the recorded count or its valid alias even in a larger room', async () => {
      getUserGames.mockResolvedValueOnce(
        reply([
          makeGame('present', { maxPlayers: 4, playerCount: 2 }),
          makeGame('alias', { maxPlayers: 4, playerCount: undefined, numPlayers: 3 }),
        ])
      );
      renderPage();
      await screen.findByText('JSON');
      expect(screen.getByText('2p')).toBeVisible();
      expect(screen.getByText('3p')).toBeVisible();
      const [json, csv] = await downloadBoth();
      expect(JSON.parse(json)).toEqual([
        expect.objectContaining({ players: 2 }),
        expect.objectContaining({ players: 3 }),
      ]);
      expect(csv).toContain('"Square 8x8","2","Win"');
      expect(csv).toContain('"Square 8x8","3","Win"');
    });

    it('keeps a missing rating flag distinct from explicit rated and unrated games', async () => {
      getUserGames.mockResolvedValueOnce(
        reply([
          makeGame('unknown', { isRated: undefined }),
          makeGame('casual', { isRated: false }),
          makeGame('ranked', { isRated: true }),
        ])
      );
      renderPage();
      await screen.findByText('Rated');
      const [json, csv] = await downloadBoth();
      expect(JSON.parse(json)).toEqual([
        expect.objectContaining({ gameId: 'unknown', rated: null }),
        expect.objectContaining({ gameId: 'casual', rated: 'No' }),
        expect.objectContaining({ gameId: 'ranked', rated: 'Yes' }),
      ]);
      expect(csv).toContain('"42","","unknown"');
      expect(csv).toContain('"42","No","casual"');
      expect(csv).toContain('"42","Yes","ranked"');
    });
  });

  describe('recoverable history downloads', () => {
    it.each(['=1+2', '+1', '-3', '@text', '  =2', '\t+1', '\r\n-3', '\uFEFF@text'])(
      'exports %j as a literal CSV field while keeping the exact JSON value',
      async (value) => {
        getUserGames.mockResolvedValueOnce(
          reply([makeGame('new', { outcome: value }), makeGame('old', { resultReason: value })])
        );
        renderPage();
        await screen.findByText('JSON');
        const [json, csv] = await downloadBoth();
        expect(JSON.parse(json)).toEqual([
          expect.objectContaining({ gameId: 'new', outcome: value, resultReason: null }),
          expect.objectContaining({ gameId: 'old', outcome: value, resultReason: value }),
        ]);
        // Both outcomes and the older row's recorded reason must be literal.
        expect(csv.split(`"'${value}"`)).toHaveLength(4);
      }
    );

    it('protects a leading minus on the ID and still escapes ordinary CSV punctuation', async () => {
      const outcome = 'Draw, "same"\npoints=4';
      getUserGames.mockResolvedValueOnce(reply([makeGame('-123', { outcome })]));
      renderPage();
      await screen.findByText('CSV');
      const [json, csv] = await downloadBoth();
      expect(JSON.parse(json)).toEqual([expect.objectContaining({ gameId: '-123', outcome })]);
      expect(csv).toContain('"Draw, ""same""\npoints=4","42","No","\'-123"');
    });

    it('exports valid rows with blank dates for unavailable timestamps', async () => {
      getUserGames.mockResolvedValueOnce(
        reply([
          makeGame('ok'),
          makeGame('bad', { createdAt: 'not-a-date' }),
          makeGame('empty', { createdAt: '' }),
          makeGame('none', { createdAt: null }),
        ])
      );
      renderPage();
      await screen.findByText('JSON');
      const [json, csv] = await downloadBoth();
      expect(JSON.parse(json).map((row: { date: string }) => row.date)).toEqual([
        '2026-01-01T00:00:00.000Z',
        '',
        '',
        '',
      ]);
      expect(
        csv
          .split('\n')
          .slice(1)
          .map((row) => row.split(',')[0])
      ).toEqual(['"2026-01-01T00:00:00.000Z"', '""', '""', '""']);
      expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    });

    it('leaves the server missing-date placeholder blank in both downloads', async () => {
      getUserGames.mockResolvedValueOnce(
        reply([makeGame('undated', { createdAt: new Date(0).toISOString() })])
      );
      renderPage();
      await screen.findByText('JSON');
      const [json, csv] = await downloadBoth();
      expect(JSON.parse(json)).toEqual([expect.objectContaining({ gameId: 'undated', date: '' })]);
      expect(csv.split('\n')[1]).toMatch(/^"",/);
      expect(screen.getByText('Date unavailable')).toBeVisible();
    });

    it('does not show invalid or epoch dates for missing timestamps', async () => {
      getUserGames.mockResolvedValueOnce(
        reply([makeGame('bad', { createdAt: 'not-a-date' }), makeGame('none', { createdAt: null })])
      );
      renderPage();
      await screen.findByText('CSV');
      expect(screen.getAllByText('Date unavailable')).toHaveLength(2);
    });

    it.each([
      ['CSV', 'url'],
      ['JSON', 'url'],
      ['CSV', 'click'],
      ['JSON', 'click'],
    ])('cleans up and retries %s after a failed %s', async (format, failure) => {
      getUserGames.mockResolvedValueOnce(reply([makeGame('ok')]));
      renderPage();
      const button = await screen.findByRole('button', { name: format });
      const { createObjectURL, revokeObjectURL } = URL;
      const click = jest.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
      const create = jest.fn().mockReturnValue('blob:retry');
      const blocked = () => {
        throw new Error('blocked');
      };
      if (failure === 'url') create.mockImplementationOnce(blocked);
      else {
        create.mockReturnValueOnce('blob:blocked');
        click.mockImplementationOnce(blocked);
      }
      URL.createObjectURL = create;
      URL.revokeObjectURL = jest.fn();
      const expected = failure === 'click' ? 1 : 0;
      const user = userEvent.setup();
      // jsdom needs an explicit click for the default action of a repeated Enter.
      const repeatEnter = () => {
        if (fireEvent.keyDown(button, { key: 'Enter', repeat: true })) {
          fireEvent.click(button, { detail: 0 });
        }
      };
      try {
        button.focus();
        await user.keyboard('{Enter}');
        expect(document.querySelector('a[download]')).toBeNull();
        expect(URL.revokeObjectURL).toHaveBeenCalledTimes(expected);
        if (expected) expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:blocked');
        expect(screen.getByRole('alert')).toHaveTextContent(format);
        expect(screen.getByText('JSON')).toBeEnabled();
        expect(screen.getByText('CSV')).toBeEnabled();
        repeatEnter();
        expect(create).toHaveBeenCalledTimes(1);
        expect(screen.getByRole('alert')).toHaveTextContent(format);
        await user.keyboard('{Enter}');
        repeatEnter();
        expect(create).toHaveBeenCalledTimes(2);
        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
        expect(document.querySelector('a[download]')).toBeNull();
        expect(click).toHaveBeenCalledTimes(expected + 1);
        expect(URL.revokeObjectURL).toHaveBeenCalledTimes(expected + 1);
        expect(URL.revokeObjectURL).toHaveBeenLastCalledWith('blob:retry');
        expect(getUserGames).toHaveBeenCalledTimes(1);
      } finally {
        document.querySelectorAll('a[download]').forEach((link) => link.remove());
        click.mockRestore();
        if (createObjectURL) URL.createObjectURL = createObjectURL;
        else Reflect.deleteProperty(URL, 'createObjectURL');
        if (revokeObjectURL) URL.revokeObjectURL = revokeObjectURL;
        else Reflect.deleteProperty(URL, 'revokeObjectURL');
      }
    });
  });

  describe('invalid game history', () => {
    const game = makeGame('ok');
    it.each([
      ['missing games', { pagination: reply([]).pagination }],
      ['non-array', { ...reply([]), games: {} }],
      ['null row', reply([null])],
      ['missing link', reply([makeGame('')])],
      ['malformed link', reply([makeGame('one/two')])],
      ['padded winner', reply([makeGame('bad', { winnerId: ' user-1 ' })])],
      ['unknown board', reply([makeGame('bad', { boardType: 'other' })])],
      ['active', reply([makeGame('open', { status: 'active', winnerId: null })])],
      ['bad winner', reply([makeGame('bad', { winnerId: null, winnerSeat: 3 })])],
      ['bad result', reply([makeGame('bad', { outcome: {} })])],
      ['bad move count', reply([makeGame('bad', { moveCount: -1 })])],
      ['mixed page', reply([game, makeGame('bad', { isRated: 'false' })])],
      ['duplicate games', reply([game, game])],
      [
        'string total',
        { ...reply([game]), pagination: { ...reply([game]).pagination, total: '1' } },
      ],
      ['negative total', reply([game], -1)],
      ['nonfinite total', reply([game], NaN)],
      ['inconsistent total', reply([game], 0)],
      ['inconsistent empty page', reply([], 42)],
      ['wrong offset', reply([game], 30, 20)],
    ])('withholds results and downloads for %s until a valid retry', async (_, data) => {
      getUserGames.mockResolvedValueOnce(data).mockResolvedValueOnce(reply([game]));
      await act(async () => {
        renderPage();
      });
      expect(screen.queryAllByText(/^(CSV|JSON|View|Victory|Defeat|Draw)$/)).toHaveLength(0);
      expect(screen.queryByText(/total games|No completed games yet/)).not.toBeInTheDocument();
      expect(screen.getByRole('alert')).toBeInTheDocument();
      await act(async () => {
        fireEvent.click(screen.getByText('Try Again'));
      });
      expect(screen.getByText('View')).toHaveAttribute('href', '/game/ok');
      expect(screen.getByText('CSV')).toBeEnabled();
    });

    it('offers a route back if a later page stays unusable', async () => {
      getUserGames
        .mockResolvedValueOnce(reply([game], 21))
        .mockResolvedValueOnce(reply([null], 21, 20))
        .mockResolvedValueOnce(reply([game], 21));
      renderPage();
      fireEvent.click(await screen.findByText('Next'));
      await screen.findByRole('alert');
      expect(screen.queryByText('CSV')).not.toBeInTheDocument();
      fireEvent.click(screen.getByText('Back to first page'));
      await screen.findByText('Page 1 of 2');
      expect(getUserGames.mock.calls.map(([, options]) => options.offset)).toEqual([0, 20, 0]);
    });

    it('keeps unreadable date values out of rows and downloads', async () => {
      getUserGames.mockResolvedValueOnce(
        reply([makeGame('undated', { createdAt: { toString: null } })])
      );
      await act(async () => {
        renderPage();
      });
      expect(screen.getByText('Date unavailable')).toBeInTheDocument();
      const [json] = await downloadBoth();
      expect(JSON.parse(json)[0].date).toBe('');
    });

    it('returns to the first page when the previous last page disappears', async () => {
      getUserGames
        .mockResolvedValueOnce(reply([game], 21))
        .mockResolvedValueOnce(reply([], 1, 20))
        .mockResolvedValueOnce(reply([makeGame('remaining')]));
      renderPage();
      const next = await screen.findByText('Next');
      next.focus();
      fireEvent.click(next);
      await waitFor(() =>
        expect(screen.getByText('View')).toHaveAttribute('href', '/game/remaining')
      );
      expect(screen.getByRole('region', { name: 'Game history results' })).toHaveFocus();
      expect(getUserGames.mock.calls.map(([, options]) => options.offset)).toEqual([0, 20, 0]);
      expect(screen.queryByText('No completed games yet')).not.toBeInTheDocument();
    });

    describe('recorded history ending', () => {
      it.each([
        ['Victory', 'Win', 'user-1', 1],
        ['Defeat', 'Loss', null, 2],
        ['Draw', 'Draw', null, null],
      ] as const)(
        'shows a stalemate alongside %s and preserves the stored category',
        async (label, result, winnerId, winnerSeat) => {
          getUserGames.mockResolvedValueOnce(
            reply([
              makeGame('finished', {
                winnerId,
                winnerSeat,
                outcome: 'draw',
                resultReason: 'game_completed',
              }),
            ])
          );
          renderPage();
          await screen.findByText('42 moves');
          expect(screen.getByText('Structural Stalemate')).toBeVisible();
          expect(screen.getByText(label)).toBeVisible();
          if (winnerSeat) expect(screen.queryByText('Draw')).toBeNull();
          const [json, csv] = await downloadBoth();
          expect(JSON.parse(json)).toEqual([
            expect.objectContaining({
              gameId: 'finished',
              result,
              outcome: 'draw',
              resultReason: 'game_completed',
            }),
          ]);
          expect(csv).toContain(`"${result}","draw","42","No","finished","game_completed"`);
          fireEvent.change(screen.getAllByRole('combobox')[1], { target: { value: 'draws' } });
          expect(!!screen.queryByText('Structural Stalemate')).toBe(winnerSeat == null);
        }
      );

      it('groups points and ring elimination without changing the saved result in downloads', async () => {
        const reason = 'ring_elimination';
        getUserGames.mockResolvedValueOnce(
          reply([
            makeGame('current', { outcome: reason, resultReason: reason }),
            makeGame('older', { resultReason: reason, boardType: 'hex8' }),
          ])
        );
        renderPage();
        await screen.findByText('JSON');

        expect(screen.getAllByText('Points or ring elimination')).toHaveLength(2);
        const [json, csv] = await downloadBoth();
        for (const gameId of ['current', 'older']) {
          expect(JSON.parse(json)).toContainEqual(
            expect.objectContaining({ gameId, outcome: reason, resultReason: reason })
          );
          expect(csv).toContain(`"${reason}","42","No","${gameId}","${reason}"`);
        }
      });

      it('keeps the original columns and distinguishes an absent reason from a recorded one', async () => {
        getUserGames.mockResolvedValueOnce(
          reply([
            makeGame('missing', { outcome: 'draw' }),
            makeGame('empty', { outcome: 'draw', resultReason: null }),
            makeGame('older', { resultReason: 'timeout' }),
          ])
        );
        renderPage();
        await screen.findByText('JSON');
        const [json, csv] = await downloadBoth();
        expect(csv.split('\n')[0]).toBe(
          'date,board,players,result,outcome,moves,rated,gameId,resultReason'
        );
        expect(JSON.parse(json)).toEqual([
          expect.objectContaining({ gameId: 'missing', outcome: 'draw', resultReason: null }),
          expect.objectContaining({ gameId: 'empty', outcome: 'draw', resultReason: null }),
          expect.objectContaining({ gameId: 'older', outcome: 'timeout', resultReason: 'timeout' }),
        ]);
        expect(csv).toContain('"missing",""');
        expect(csv).toContain('"empty",""');
        expect(csv).toContain('"timeout","42","No","older","timeout"');
      });

      it('quotes a formula-like reason in CSV while retaining its full text in JSON', async () => {
        const resultReason = '=text, "long"\nending';
        getUserGames.mockResolvedValueOnce(
          reply([makeGame('detail', { outcome: 'draw', resultReason })])
        );
        renderPage();
        await screen.findByText('JSON');
        const [json, csv] = await downloadBoth();
        expect(JSON.parse(json)[0]).toMatchObject({ outcome: 'draw', resultReason });
        expect(csv).toContain(`"detail","'=text, ""long""\nending"`);
      });

      it('shows a plain draw once and never invents a stalemate', async () => {
        getUserGames.mockResolvedValueOnce(
          reply([
            makeGame('plain', { winnerId: null, outcome: 'draw', resultReason: 'draw' }),
            makeGame('legacy', { winnerSeat: 1, outcome: 'draw' }),
          ])
        );
        renderPage();
        await screen.findByText('Victory');
        expect(screen.getByText('Draw')).toBeVisible();
        expect(screen.queryByText('Structural Stalemate')).toBeNull();
        fireEvent.change(screen.getAllByRole('combobox')[1], { target: { value: 'draws' } });
        const [json, csv] = await downloadBoth();
        expect(JSON.parse(json)).toEqual([
          expect.objectContaining({
            gameId: 'plain',
            result: 'Draw',
            outcome: 'draw',
            resultReason: 'draw',
          }),
        ]);
        expect(csv).toContain('"Draw","draw","42","No","plain","draw"');
      });
    });

    it('calls an abandoned game abandoned, unless someone was given the win', async () => {
      getUserGames.mockResolvedValueOnce(
        reply([
          makeGame('left', { winnerId: null, outcome: 'abandonment' }),
          makeGame('awarded', { outcome: 'abandonment' }),
          makeGame('drawn', { winnerId: null, outcome: 'draw' }),
        ])
      );
      renderPage();
      expect(await screen.findByText('Abandoned', { selector: 'span' })).toBeVisible();
      expect(screen.getAllByText('Abandonment')).toHaveLength(1);
      expect(screen.getByText('Victory')).toBeVisible();
      expect(screen.getByText('Draw')).toBeVisible();
      fireEvent.change(screen.getAllByRole('combobox')[1], { target: { value: 'abandoned' } });
      const [json] = await downloadBoth();
      expect(JSON.parse(json)).toEqual([
        expect.objectContaining({ gameId: 'left', result: 'Abandoned', outcome: 'abandonment' }),
      ]);
    });

    it('keeps a loss to an AI separate from a draw in rows, filters and downloads', async () => {
      getUserGames.mockResolvedValueOnce(
        reply([
          makeGame('lost', { winnerId: null, winnerSeat: 2, resultReason: 'timeout' }),
          makeGame('drawn', { winnerId: null }),
        ])
      );
      renderPage();
      await screen.findByText('Defeat');
      expect(screen.getByText('Draw')).toBeInTheDocument();
      fireEvent.change(screen.getAllByRole('combobox')[1], { target: { value: 'losses' } });
      expect(screen.queryByText('Draw')).not.toBeInTheDocument();
      const [json, csv] = await downloadBoth();
      expect(JSON.parse(json)).toEqual([
        expect.objectContaining({ gameId: 'lost', result: 'Loss', outcome: 'timeout' }),
      ]);
      expect(csv).toContain('"Loss","timeout"');
    });
  });

  describe('filtered history pagination', () => {
    const mixed = [
      makeGame('square'),
      makeGame('hex', { boardType: 'hex8' }),
      makeGame('lost', { boardType: 'hex8', winnerId: 'another' }),
    ];

    it('keeps Next available when only a later page matches the board', async () => {
      getUserGames
        .mockResolvedValueOnce(reply([makeGame('first')], 45))
        .mockResolvedValueOnce(reply(mixed, 45, 20));
      renderPage();
      await screen.findByText('Page 1 of 3');
      fireEvent.change(screen.getAllByRole('combobox')[0], { target: { value: 'hex8' } });
      expect(screen.getByText('Page 1 of 3')).toBeInTheDocument();
      expect(screen.getByText('Previous')).toBeDisabled();
      expect(screen.getByText('Next')).toBeEnabled();
      expect(screen.queryAllByText(/^(CSV|JSON)$/)).toHaveLength(0);
      expect(getUserGames).toHaveBeenCalledTimes(1);
      fireEvent.click(screen.getByText('Next'));
      await screen.findByText('Page 2 of 3');
      expect(getUserGames).toHaveBeenLastCalledWith(
        'user-1',
        {
          offset: 20,
          limit: 20,
          status: 'completed',
          signal: expect.any(AbortSignal),
        },
        'user-1'
      );
      expect(screen.getAllByText('View')).toHaveLength(2);
      expect(screen.getAllByRole('combobox')[0]).toHaveValue('hex8');
    });

    it('allows going back from a middle page with no matching result', async () => {
      const loss = reply([makeGame('lost', { winnerId: 'another' })], 45);
      getUserGames
        .mockResolvedValueOnce(loss)
        .mockResolvedValueOnce(reply([makeGame('win')], 45, 20))
        .mockResolvedValueOnce(loss);
      renderPage();
      await screen.findByText('Page 1 of 3');
      fireEvent.change(screen.getAllByRole('combobox')[1], { target: { value: 'losses' } });
      fireEvent.click(screen.getByText('Next'));
      await screen.findByText('45 total games');
      expect(screen.getByText('Previous')).toBeEnabled();
      fireEvent.click(screen.getByText('Previous'));
      await screen.findByText('Page 1 of 3');
      expect(getUserGames).toHaveBeenLastCalledWith(
        'user-1',
        expect.objectContaining({ offset: 0 }),
        'user-1'
      );
      expect(screen.getByText('Defeat')).toBeInTheDocument();
      expect(screen.getAllByRole('combobox')[1]).toHaveValue('losses');
    });

    it('explains the page limit and keeps the final-page boundary', async () => {
      getUserGames
        .mockResolvedValueOnce(reply([makeGame('first')], 21))
        .mockResolvedValueOnce(reply([makeGame('last')], 21, 20));
      renderPage();
      fireEvent.click(await screen.findByText('Next'));
      await screen.findByText('Page 2 of 2');
      fireEvent.change(screen.getAllByRole('combobox')[1], { target: { value: 'draws' } });
      expect(screen.getByText(/No games on this page match.*another page/i)).toBeInTheDocument();
      expect(screen.getByText('Next')).toBeDisabled();
      expect(screen.getByText('Previous')).toBeEnabled();
      expect(screen.queryByText('No completed games yet')).not.toBeInTheDocument();
      expect(getUserGames).toHaveBeenCalledTimes(2);
    });

    it('exports only rows matching both filters on the selected page', async () => {
      getUserGames
        .mockResolvedValueOnce(reply([makeGame('old', { boardType: 'hex8' })], 23))
        .mockResolvedValueOnce(reply(mixed, 23, 20));
      renderPage();
      await screen.findByText('Page 1 of 2');
      const [board, result] = screen.getAllByRole('combobox');
      fireEvent.change(board, { target: { value: 'hex8' } });
      fireEvent.change(result, { target: { value: 'wins' } });
      fireEvent.click(screen.getByText('Next'));
      await screen.findByText('Page 2 of 2');
      const [json, csv] = await downloadBoth();
      expect(JSON.parse(json)).toEqual([expect.objectContaining({ gameId: 'hex', result: 'Win' })]);
      expect(csv.split('\n')).toHaveLength(2);
      expect(csv).toContain('"hex"');
      expect(getUserGames).toHaveBeenCalledTimes(2);
    });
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

    describe('return from a game', () => {
      const match = { boardType: 'hex8', winnerId: 'another' };
      const firstPage = Array.from({ length: 20 }, (_, i) => makeGame('opening-' + i));

      function Game() {
        const navigate = useNavigate();
        return (
          <>
            <button onClick={() => navigate(-1)}>Go back</button>
            <Link to="/history">New visit</Link>
          </>
        );
      }

      function Forward() {
        const navigate = useNavigate();
        return <button onClick={() => navigate(1)}>Go forward</button>;
      }

      async function openGame() {
        mockAuth.user = { id: 'user-1', username: 'TestUser' };
        getUserGames
          .mockResolvedValueOnce(reply(firstPage, 23))
          .mockResolvedValueOnce(
            reply([makeGame('target', match), makeGame('old', match), makeGame('other')], 23, 20)
          );
        render(
          <MemoryRouter initialEntries={['/history']}>
            <button>Outside</button>
            <Forward />
            <Routes>
              <Route path="/history" element={<GameHistoryPage />} />
              <Route path="/game/:gameId" element={<Game />} />
            </Routes>
          </MemoryRouter>
        );
        fireEvent.click(await screen.findByText('Next'));
        await screen.findByText('Page 2 of 2');
        fireEvent.change(screen.getByLabelText('Board type'), { target: { value: 'hex8' } });
        fireEvent.change(screen.getByLabelText('Result'), { target: { value: 'losses' } });
        const links = screen.getAllByRole('link', { name: 'View' });
        expect(links).toHaveLength(2);
        links[0].focus();
        await userEvent.setup().keyboard('{Enter}');
        await screen.findByText('Go back');
      }

      it('refetches the filtered page and focuses the same game after reordering', async () => {
        await openGame();
        const loading = pending();
        fireEvent.click(screen.getByText('Go back'));
        await waitFor(() => expect(getUserGames).toHaveBeenCalledTimes(3));
        expect(getUserGames).toHaveBeenLastCalledWith(
          'user-1',
          expect.objectContaining({ offset: 20 }),
          'user-1'
        );
        expect(screen.queryByText('View')).not.toBeInTheDocument();
        expect(screen.queryByText('JSON')).not.toBeInTheDocument();
        await act(async () =>
          loading.resolve(
            reply(
              [
                makeGame('added', match),
                makeGame('hidden', { boardType: 'hex8' }),
                makeGame('target', { ...match, moveCount: 71 }),
              ],
              23,
              20
            )
          )
        );
        expect(screen.getByLabelText('Board type')).toHaveValue('hex8');
        expect(screen.getByLabelText('Result')).toHaveValue('losses');
        expect(screen.queryByText(/history changed/i)).not.toBeInTheDocument();
        expect(document.activeElement).toHaveAttribute('href', '/game/target');
        const [json, csv] = await downloadBoth();
        expect(JSON.parse(json)).toEqual([
          expect.objectContaining({ gameId: 'added' }),
          expect.objectContaining({ gameId: 'target', moves: 71 }),
        ]);
        expect(csv).not.toMatch(/old|hidden/);
      });

      it.each([1, 2])(
        'returns to the same View link after retrying %i time(s)',
        async (failures) => {
          const user = userEvent.setup();
          await openGame();
          for (let i = 0; i < failures; i++)
            getUserGames.mockRejectedValueOnce(new Error('offline'));
          getUserGames.mockResolvedValueOnce(
            reply([makeGame('newer', match), makeGame('target', match), makeGame('other')], 23, 20)
          );
          fireEvent.click(screen.getByText('Go back'));
          for (let i = 0; i < failures; i++) {
            expect(await screen.findByRole('alert')).toHaveFocus();
            await user.tab();
            expect(screen.getByRole('button', { name: 'Try Again' })).toHaveFocus();
            await user.keyboard('{Enter}');
          }
          expect(await screen.findByText('Page 2 of 2')).toBeVisible();
          expect(document.activeElement).toHaveAttribute('href', '/game/target');
          expect(getUserGames).toHaveBeenCalledTimes(3 + failures);
        }
      );

      it('does not take focus back from outside the page when retry succeeds', async () => {
        const user = userEvent.setup();
        await openGame();
        getUserGames.mockRejectedValueOnce(new Error('offline'));
        const retry = pending();
        fireEvent.click(screen.getByText('Go back'));
        (await screen.findByText('Try Again')).focus();
        await user.keyboard('{Enter}');
        const outside = screen.getByRole('button', { name: 'Outside' });
        outside.focus();
        await act(async () => retry.resolve(reply([makeGame('target', match)], 21, 20)));
        expect(screen.getByText('View')).toHaveAttribute('href', '/game/target');
        expect(outside).toHaveFocus();
      });

      it('ends the return when the player chooses the first page instead of retrying', async () => {
        const user = userEvent.setup();
        await openGame();
        getUserGames
          .mockRejectedValueOnce(new Error('offline'))
          .mockResolvedValueOnce(reply([makeGame('target', match)]));
        fireEvent.click(screen.getByText('Go back'));
        (await screen.findByText('Back to first page')).focus();
        await user.keyboard('{Enter}');
        expect(screen.getByText('View')).toHaveAttribute('href', '/game/target');
        expect(screen.getByRole('region', { name: 'Game history results' })).toHaveFocus();
      });

      it('retries the selected page after a failed return without exporting stale rows', async () => {
        await openGame();
        getUserGames
          .mockRejectedValueOnce(new Error('offline'))
          .mockResolvedValueOnce(reply([makeGame('retried', match)], 21, 20));
        fireEvent.click(screen.getByText('Go back'));
        const retry = await screen.findByText('Try Again');
        expect(screen.getByRole('alert')).toHaveFocus();
        expect(screen.queryByText('CSV')).not.toBeInTheDocument();
        expect(screen.queryByText('View')).not.toBeInTheDocument();
        fireEvent.click(retry);
        expect(await screen.findByText('View')).toHaveAttribute('href', '/game/retried');
        expect(getUserGames.mock.calls.map(([, options]) => options.offset)).toEqual([
          0, 20, 20, 20,
        ]);
      });

      it('remembers the adjacent page when a game moves across the boundary', async () => {
        await openGame();
        getUserGames.mockResolvedValueOnce(
          reply([makeGame('opening-19'), makeGame('target', match), makeGame('other')], 23, 20)
        );
        fireEvent.click(screen.getByText('Go back'));
        expect(await screen.findByText(/history changed/i)).toBeVisible();
        expect(screen.getByText('View')).toHaveFocus();
      });

      it('keeps the updated filters on another Forward and Back through the same entry', async () => {
        await openGame();
        const rows = reply([makeGame('target', match)], 21, 20);
        getUserGames.mockResolvedValueOnce(rows).mockResolvedValueOnce(rows);
        fireEvent.click(screen.getByText('Go back'));
        await screen.findByText('Page 2 of 2');
        fireEvent.change(screen.getByLabelText('Result'), { target: { value: 'all' } });
        fireEvent.click(screen.getByText('Go forward'));
        fireEvent.click(await screen.findByText('Go back'));
        await waitFor(() => expect(getUserGames).toHaveBeenCalledTimes(4));
        expect(getUserGames.mock.calls[3][1].offset).toBe(20);
        await screen.findByText('Page 2 of 2');
        expect(screen.getByLabelText('Board type')).toHaveValue('hex8');
        expect(screen.getByLabelText('Result')).toHaveValue('all');
        expect(screen.getByText('View')).toHaveFocus();
      });

      it('returns to the first page if the last page vanished', async () => {
        await openGame();
        getUserGames
          .mockResolvedValueOnce(reply([], 1, 20))
          .mockResolvedValueOnce(reply([makeGame('remaining', match)]));
        fireEvent.click(screen.getByText('Go back'));
        await waitFor(() => expect(getUserGames).toHaveBeenCalledTimes(4));
        expect(getUserGames.mock.calls.map(([, options]) => options.offset)).toEqual([
          0, 20, 20, 0,
        ]);
        expect(screen.getByText('View')).toHaveAttribute('href', '/game/remaining');
        expect(screen.getByRole('region', { name: 'Game history results' })).toHaveFocus();
      });

      it('warns on a changed total and leaves the keyboard outside if the player moved it', async () => {
        await openGame();
        const loading = pending();
        fireEvent.click(screen.getByText('Go back'));
        await waitFor(() => expect(getUserGames).toHaveBeenCalledTimes(3));
        screen.getByText('Outside').focus();
        await act(async () => loading.resolve(reply([makeGame('target', match)], 21, 20)));
        expect(screen.getByText(/history changed/i)).toBeVisible();
        expect(screen.getByText('Outside')).toHaveFocus();
      });

      it.each(['new visit', 'different account', 'new sign-in'])(
        'starts fresh for a %s',
        async (mode) => {
          await openGame();
          if (mode === 'different account') mockAuth.user = second;
          if (mode === 'new sign-in') mockAuth.user = { id: 'user-1', username: 'TestUser' };
          getUserGames.mockResolvedValueOnce(reply([makeGame('fresh')]));
          fireEvent.click(screen.getByText(mode === 'new visit' ? 'New visit' : 'Go back'));
          expect(await screen.findByText('View')).toHaveAttribute('href', '/game/fresh');
          expect(getUserGames).toHaveBeenLastCalledWith(
            mockAuth.user?.id,
            expect.objectContaining({ offset: 0 }),
            mockAuth.user?.id
          );
          expect(screen.getByLabelText('Board type')).toHaveValue('all');
          expect(screen.getByLabelText('Result')).toHaveValue('all');
        }
      );
    });

    it('names both game history filters', async () => {
      getUserGames.mockResolvedValueOnce(reply([makeGame('opening')]));
      renderPage();
      expect(await screen.findByRole('combobox', { name: 'Board type' })).toHaveDisplayValue(
        'All Boards'
      );
      expect(screen.getByRole('combobox', { name: 'Result' })).toHaveDisplayValue('All Results');
    });

    it('keeps the keyboard at the new history results in both directions', async () => {
      const user = userEvent.setup();
      const games = Array.from({ length: 20 }, (_, i) => makeGame('id-' + i));
      getUserGames.mockResolvedValueOnce(reply(games, 21));
      const last = pending();
      getUserGames.mockResolvedValueOnce(reply(games, 21));
      renderPage();
      const next = await screen.findByRole('button', { name: 'Next' });
      expect(next).not.toHaveFocus();
      next.focus();
      await user.keyboard('{Enter}');
      expect(document.activeElement).toHaveAttribute('aria-busy', 'true');
      await act(async () => last.resolve(reply([makeGame('final')], 21, 20)));
      expect(screen.getByRole('region', { name: 'Game history page 2 of 2' })).toHaveFocus();
      await user.tab();
      expect(screen.getByRole('link', { name: 'View' })).toHaveFocus();
      await user.tab();
      expect(screen.getByRole('button', { name: 'Previous' })).toHaveFocus();
      await user.keyboard('{Enter}');
      expect(screen.getByRole('region', { name: 'Game history page 1 of 2' })).toHaveFocus();
    });

    it.each(['Try Again', 'Back to first page'])(
      'keeps the history error in reach and returns to results after %s',
      async (action) => {
        const user = userEvent.setup();
        const retryPage = action === 'Try Again';
        getUserGames.mockResolvedValueOnce(reply([makeGame('opening')], 21));
        getUserGames.mockRejectedValueOnce(new Error('offline'));
        getUserGames.mockResolvedValueOnce(reply([makeGame('after')], 21, retryPage ? 20 : 0));
        renderPage();
        (await screen.findByRole('button', { name: 'Next' })).focus();
        await user.keyboard('{Enter}');
        expect(screen.getByRole('alert')).toHaveFocus();
        await user.tab();
        if (!retryPage) await user.tab();
        expect(screen.getByRole('button', { name: action })).toHaveFocus();
        await user.keyboard('{Enter}');
        expect(
          screen.getByRole('region', {
            name: retryPage ? 'Game history page 2 of 2' : 'Game history page 1 of 2',
          })
        ).toHaveFocus();
      }
    );

    it('leaves focus outside game history when the player moves on during a read', async () => {
      getUserGames.mockResolvedValueOnce(reply([makeGame('first')], 21));
      const last = pending();
      render(
        <>
          <button>Elsewhere</button>
          {page()}
        </>
      );
      const next = await screen.findByRole('button', { name: 'Next' });
      next.focus();
      fireEvent.click(next);
      const outside = screen.getByText('Elsewhere');
      outside.focus();
      await act(async () => last.resolve(reply([makeGame('final')], 21, 20)));
      expect(outside).toHaveFocus();
    });

    describe('bounded history reads', () => {
      beforeEach(() => {
        jest.useFakeTimers({ doNotFake: ['queueMicrotask', 'nextTick'] });
      });

      afterEach(() => {
        jest.useRealTimers();
      });

      it('makes a stalled page retryable even when cancellation is ignored', async () => {
        getUserGames.mockResolvedValueOnce(reply([makeGame('first')], 22));
        const stalled = pending();
        getUserGames.mockResolvedValueOnce(reply([makeGame('fresh')], 22, 20));
        const view = renderPage();
        await act(async () => jest.advanceTimersByTimeAsync(0));
        fireEvent.click(screen.getByText('Next'));
        await act(async () => jest.advanceTimersByTimeAsync(14_999));
        expect(screen.queryByText('Try Again')).not.toBeInTheDocument();
        await act(async () => jest.advanceTimersByTimeAsync(1));
        const retry = screen.getByText('Try Again');
        expect(getUserGames.mock.calls[1][1].signal.aborted).toBe(true);
        expect(screen.queryAllByText(/^(CSV|JSON|View)$/)).toHaveLength(0);
        expect(getUserGames).toHaveBeenCalledTimes(2);

        fireEvent.click(retry);
        await act(async () => stalled.resolve(reply([makeGame('stale')], 50)));
        expect(getUserGames.mock.calls[2][1].offset).toBe(20);
        expect(getUserGames.mock.calls[2][1].signal.aborted).toBe(false);
        expect(screen.getByText('View')).toHaveAttribute('href', '/game/fresh');
        expect(screen.getByText('Page 2 of 2')).toBeInTheDocument();
        expect(screen.getByText('CSV')).toBeEnabled();
        view.unmount();
        expect(jest.getTimerCount()).toBe(0);
      });

      it('aborts both replaced and unmounted reads without showing an error', async () => {
        pending();
        pending();
        const view = renderPage();
        mockAuth.user = second;
        view.rerender(page());
        const signals = getUserGames.mock.calls.map(([, options]) => options.signal?.aborted);
        expect(signals).toEqual([true, false]);
        view.unmount();
        expect(getUserGames.mock.calls[1][1].signal.aborted).toBe(true);
        expect(jest.getTimerCount()).toBe(0);
        await act(async () => jest.advanceTimersByTimeAsync(15_000));
        expect(consoleError).not.toHaveBeenCalledWith(
          'Failed to fetch game history:',
          expect.anything()
        );
      });

      it('retires the deadline on success without aborting a completed read', async () => {
        getUserGames.mockResolvedValueOnce(current);
        renderPage();
        await act(async () => jest.advanceTimersByTimeAsync(15_001));
        expect(screen.getByText('3 total games')).toBeInTheDocument();
        expect(getUserGames.mock.calls[0][1].signal?.aborted).toBe(false);
        expect(screen.queryByText('Try Again')).not.toBeInTheDocument();
      });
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
        .mockResolvedValueOnce(reply([makeGame('next')], 41, 20))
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
        expect.objectContaining({ offset: 0 }),
        second.id
      );
      expect(screen.getAllByText('View')).toHaveLength(3);
    });

    it('ignores an earlier page-one response after moving to page two', async () => {
      // Strict Mode starts two initial reads. Resolve the superseding one first.
      const old = pending();
      getUserGames
        .mockResolvedValueOnce(reply([makeGame('first')], 35))
        .mockResolvedValueOnce(reply([makeGame('next', { winnerId: second.id })], 35, 20));
      render(<StrictMode>{page()}</StrictMode>);
      fireEvent.click(await screen.findByText('Next'));
      await screen.findByText('Page 2 of 2');
      await act(async () => old.resolve(reply([makeGame('late')], 35)));
      expect(screen.getByText('View')).toHaveAttribute('href', '/game/next');
      expect(screen.getByText('Defeat')).toBeInTheDocument();
      expect(screen.getByText('Page 2 of 2')).toBeInTheDocument();
    });

    it.each(['account switch', 'sign-out', 'unreadable token'])(
      'protects already displayed history from a download after %s in another tab',
      async (change) => {
        getUserGames.mockResolvedValueOnce(reply([makeGame('first-only')]));
        renderPage();
        await screen.findByText('CSV');
        // No storage event has reached this tab yet.
        if (change === 'account switch') storeAccount(second.id);
        else if (change === 'sign-out') localStorage.removeItem('token');
        else localStorage.setItem('token', 'invalid');

        const filenames: string[] = [];
        expect(await downloadBoth(filenames)).toEqual([]);
        expect(filenames).toEqual([]);
        expect(screen.getByRole('alert')).toHaveTextContent(/reload/i);

        storeAccount('user-1', 2);
        const [json, csv] = await downloadBoth();
        expect(JSON.parse(json)[0].gameId).toBe('first-only');
        expect(csv).toContain('first-only');
        expect(screen.queryByRole('alert')).toBeNull();
        expect(getUserGames).toHaveBeenCalledTimes(1);
      }
    );

    it('exports both formats for the active account only', async () => {
      const old = pending();
      getUserGames.mockResolvedValueOnce(current);
      const view = renderPage();
      storeAccount(second.id);
      mockAuth.user = second;
      view.rerender(page());
      await screen.findByText('JSON');
      await act(async () => old.resolve(reply([makeGame('old')])));
      const [json, csv] = await downloadBoth();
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

  it('distinguishes identical history rows and their View links before opening a game', async () => {
    const ids = ['practice', 'practice-001', 'practice-002'];
    getUserGames.mockResolvedValue(reply(ids.map((id) => makeGame(id))));
    renderPage();
    const links = await screen.findAllByRole('link', { name: 'View' });
    expect(links).toHaveLength(ids.length);
    ids.forEach((id, index) => {
      expect(screen.getByText('Game ID ' + id)).toBeVisible();
      expect(links[index]).toHaveAccessibleDescription(new RegExp('Victory.*Game ID ' + id + '$'));
      expect(links[index]).toHaveAttribute('href', '/game/' + id);
    });
  });

  it('keeps the right history ID after a filter hides another game with the same prefix', async () => {
    getUserGames.mockResolvedValue(
      reply([
        makeGame('practice-001'),
        makeGame('practice-002', { boardType: 'hex8' }),
        makeGame('abcd1234-5678'),
      ])
    );
    renderPage();
    const board = await screen.findByRole('combobox', { name: 'Board type' });
    expect(screen.getByText('Game ID abcd1234…')).toHaveAttribute('title', 'abcd1234-5678');
    fireEvent.change(board, { target: { value: 'hex8' } });
    const link = screen.getByRole('link', { name: 'View' });
    expect(link).toHaveAccessibleDescription(/Hex Small.*Game ID practice-002$/);
    expect(link).toHaveAttribute('href', '/game/practice-002');
    expect(screen.queryByText('Game ID practice-001')).not.toBeInTheDocument();
    expect(getUserGames).toHaveBeenCalledTimes(1);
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
    getUserGames.mockResolvedValueOnce(reply([makeGame('g21', { winnerId: 'u2' })], 40, 20));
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
      expect.objectContaining({ offset: 20 }),
      'user-1'
    );
  });
});
