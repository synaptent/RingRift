import { useLayoutEffect } from 'react';
import { render, screen, act } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter, Routes, Route, Link, useParams } from 'react-router-dom';
import PlayerProfilePage from '../../src/client/pages/PlayerProfilePage';
import { userApi } from '../../src/client/services/api';

jest.mock('../../src/client/services/api');
jest.mock('../../src/client/components/RatingHistoryChart', () => ({
  RatingHistoryChart: () => null,
}));

const mockUseAuth = jest.fn();
jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => mockUseAuth(),
}));

type Profile = Awaited<ReturnType<typeof userApi.getPublicProfile>>;

function makeProfile(id: string, username: string): Profile {
  return {
    user: {
      id,
      username,
      rating: 1500,
      gamesPlayed: 3,
      gamesWon: 2,
      winRate: 67,
      isProvisional: false,
      memberSince: '2026-01-01T00:00:00.000Z',
    },
    recentGames: [],
    ratingHistory: [],
  } as unknown as Profile;
}

interface Deferred<T> {
  promise: Promise<T>;
  resolve: (v: T) => void;
  reject: (e: unknown) => void;
}

function deferred<T>(): Deferred<T> {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function RouteSnapshot({ record }: { record: (id: string, heading: string | undefined) => void }) {
  const { userId } = useParams();
  useLayoutEffect(() => {
    record(userId ?? '', document.querySelector('h1')?.textContent ?? undefined);
  }, [record, userId]);
  return null;
}

function renderAt(userId: string, record?: (id: string, heading: string | undefined) => void) {
  return render(
    <MemoryRouter initialEntries={[`/player/${userId}`]}>
      <Link to="/player/B">go-to-B</Link>
      <Routes>
        <Route
          path="/player/:userId"
          element={
            <>
              <PlayerProfilePage />
              {record && <RouteSnapshot record={record} />}
            </>
          }
        />
        <Route path="/profile" element={<h1>My Profile</h1>} />
      </Routes>
    </MemoryRouter>
  );
}

describe('PlayerProfilePage stale replies', () => {
  let consoleError: jest.SpyInstance;

  beforeEach(() => {
    jest.clearAllMocks();
    mockUseAuth.mockReturnValue({ user: { id: 'me' } });
    consoleError = jest.spyOn(console, 'error').mockImplementation(() => undefined);
  });

  afterEach(() => {
    consoleError.mockRestore();
  });

  function setupAB() {
    const a = deferred<Profile>();
    const b = deferred<Profile>();
    (userApi.getPublicProfile as jest.Mock).mockImplementation((id: string) =>
      id === 'A' ? a.promise : b.promise
    );
    return { a, b };
  }

  it('shows player B when B resolves first and A resolves last', async () => {
    const { a, b } = setupAB();
    renderAt('A');
    act(() => {
      screen.getByText('go-to-B').click();
    });
    expect(userApi.getPublicProfile).toHaveBeenCalledWith('B', expect.any(AbortSignal));

    await act(async () => {
      b.resolve(makeProfile('B', 'Bravo'));
    });
    await act(async () => {
      a.resolve(makeProfile('A', 'Alpha'));
    });

    expect(screen.getByRole('heading', { name: 'Bravo' })).toBeInTheDocument();
    expect(screen.queryByText('Alpha')).not.toBeInTheDocument();
  });

  it('ignores a late rejection for the previous player', async () => {
    const { a, b } = setupAB();
    renderAt('A');
    act(() => {
      screen.getByText('go-to-B').click();
    });

    await act(async () => {
      b.resolve(makeProfile('B', 'Bravo'));
    });
    await act(async () => {
      a.reject(new Error('Alpha exploded'));
    });

    expect(screen.getByRole('heading', { name: 'Bravo' })).toBeInTheDocument();
    expect(screen.queryByText('Alpha exploded')).not.toBeInTheDocument();
  });

  it('keeps loading for B when A resolves while B is still pending', async () => {
    const { a, b } = setupAB();
    renderAt('A');
    act(() => {
      screen.getByText('go-to-B').click();
    });

    await act(async () => {
      a.resolve(makeProfile('A', 'Alpha'));
    });
    expect(screen.getByRole('status')).toBeInTheDocument();
    expect(screen.queryByText('Player not found')).not.toBeInTheDocument();
    expect(screen.queryByText('Alpha')).not.toBeInTheDocument();

    await act(async () => {
      b.resolve(makeProfile('B', 'Bravo'));
    });
    expect(screen.getByRole('heading', { name: 'Bravo' })).toBeInTheDocument();
  });

  it('keeps loading for B when A rejects while B is still pending', async () => {
    const { a, b } = setupAB();
    renderAt('A');
    act(() => {
      screen.getByText('go-to-B').click();
    });

    await act(async () => {
      a.reject(new Error('Alpha exploded'));
    });
    expect(screen.getByRole('status')).toBeInTheDocument();
    expect(screen.queryByText('Player not found')).not.toBeInTheDocument();
    expect(screen.queryByText('Alpha exploded')).not.toBeInTheDocument();

    await act(async () => {
      b.resolve(makeProfile('B', 'Bravo'));
    });
    expect(screen.getByRole('heading', { name: 'Bravo' })).toBeInTheDocument();
  });

  it('does not report React errors when the reply arrives after unmount', async () => {
    const { a } = setupAB();
    const { unmount } = renderAt('A');
    unmount();

    await act(async () => {
      a.resolve(makeProfile('A', 'Alpha'));
    });

    expect(consoleError).not.toHaveBeenCalled();
  });

  describe('public recent games', () => {
    const profile = makeProfile('A', 'Alpha');
    const game: Profile['recentGames'][number] = {
      id: 'match',
      boardType: 'square8',
      endedAt: null,
      maxPlayers: 4,
      winnerId: 'A',
      player1: null,
      player2: { id: 'A', username: 'Alpha' },
      player3: null,
      player4: null,
    };

    it.each([
      ['Win', { winnerId: 'A', winnerSeat: 1 }],
      ['Loss', { winnerId: null, winnerSeat: 2 }],
      ['Draw', { winnerId: null }],
    ] as const)(
      'spells out %s for readers and silences the duplicate letter',
      async (result, fields) => {
        jest.mocked(userApi.getPublicProfile).mockResolvedValueOnce({
          ...profile,
          recentGames: [{ ...game, maxPlayers: 2, ...fields }],
        });
        renderAt('A');
        expect(await screen.findByText('Square 8x8')).toBeInTheDocument();
        expect(screen.getByText(result)).toBeInTheDocument();
        expect(screen.getByText(result[0])).toHaveAttribute('aria-hidden', 'true');
      }
    );

    it('groups the full opponent names and date with the right result under a long player name', async () => {
      const username = 'W'.repeat(32);
      const endedAt = '2026-12-29T17:00:00.000Z';
      const opponents = ['M'.repeat(32), 'N'.repeat(32), 'W'.repeat(31) + 'D'];
      jest.mocked(userApi.getPublicProfile).mockResolvedValueOnce({
        ...makeProfile('A', username),
        recentGames: [
          {
            ...game,
            endedAt,
            player1: { id: 'B', username: opponents[0] },
            player2: { id: 'A', username },
            player3: { id: 'C', username: opponents[1] },
            player4: { id: 'D', username: opponents[2] },
          },
          { ...game, id: 'unknown', winnerId: null, outcomeAvailable: false },
        ],
      });
      renderAt('A');
      expect(await screen.findByRole('heading', { name: username })).toBeVisible();
      const rows = screen.getAllByRole('listitem');
      expect(rows).toHaveLength(2);
      expect(rows[0]).toHaveTextContent('vs ' + opponents.join(', '));
      expect(rows[0].querySelector('time')).toHaveAttribute('datetime', endedAt);
      expect(rows[0]).toHaveTextContent(new Date(endedAt).toLocaleDateString());
      expect(rows[1]).toHaveTextContent('Result unavailable');
      expect(rows[1].querySelector('time')).toBeNull();
    });

    describe('bounded public profile', () => {
      const read = userApi.getPublicProfile as jest.Mock;
      const retry = () => screen.getByRole('button', { name: 'Try again' });
      beforeEach(() => {
        jest.useFakeTimers({ doNotFake: ['nextTick', 'queueMicrotask'] });
        read.mockReset();
      });
      afterEach(() => {
        jest.useRealTimers();
      });

      it('lets the viewer retry the same player after timeout and ignores the stale reply', async () => {
        const pending = deferred<Profile>();
        read.mockReturnValueOnce(pending.promise).mockResolvedValueOnce(profile);
        renderAt('A');
        await act(async () => jest.advanceTimersByTimeAsync(14_999));
        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
        await act(async () => jest.advanceTimersByTimeAsync(1));
        expect(screen.getByRole('alert')).toHaveTextContent(/timed out/i);
        expect(read).toHaveBeenCalledTimes(1);
        expect(read.mock.calls[0][1].aborted).toBe(true);
        await act(async () => retry().click());
        expect(read.mock.calls.map(([id]) => id)).toEqual(['A', 'A']);
        expect(read.mock.calls[1][1].aborted).toBe(false);
        await act(async () => pending.resolve(makeProfile('A', 'Stale')));
        expect(screen.getByRole('heading', { name: 'Alpha' })).toBeInTheDocument();
        expect(document.title).toBe("Alpha's Profile - RingRift");
        expect(jest.getTimerCount()).toBe(0);
      });

      it('cancels both superseded and unmounted reads', () => {
        setupAB();
        const view = renderAt('A');
        act(() => screen.getByText('go-to-B').click());
        expect(read.mock.calls.map(([, signal]) => signal?.aborted)).toEqual([true, false]);
        view.unmount();
        expect(read.mock.calls[1][1].aborted).toBe(true);
        expect(jest.getTimerCount()).toBe(0);
      });

      it.each([
        ['empty', null],
        ['unidentified', {}],
        ['different player', makeProfile('B', 'Bravo')],
        ['missing name', { ...profile, user: { ...profile.user, username: null } }],
        ['blank name', { ...profile, user: { ...profile.user, username: '   ' } }],
        ['invalid rating', { ...profile, user: { ...profile.user, rating: Infinity } }],
        ['non-array games', { ...profile, recentGames: {} }],
        ['invalid game', { ...profile, recentGames: [null] }],
        [
          'invalid seat',
          { ...profile, recentGames: [{ ...game, player1: { id: 'B', username: 22 } }] },
        ],
        ['invalid rating series', { ...profile, ratingHistory: {} }],
        ['invalid chart row', { ...profile, ratingHistory: [null, null] }],
      ])('withholds %s from the title and page until a valid retry', async (_, data) => {
        read.mockResolvedValueOnce(data).mockResolvedValueOnce(profile);
        await act(async () => {
          renderAt('A');
        });
        expect(screen.getByRole('alert')).toBeInTheDocument();
        expect(screen.queryByRole('heading', { level: 1 })).not.toBeInTheDocument();
        expect(document.title).toBe('Player Profile - RingRift');
        await act(async () => retry().click());
        expect(screen.getByRole('heading', { name: 'Alpha' })).toBeInTheDocument();
        expect(consoleError).not.toHaveBeenCalled();
      });

      it('keeps the leaderboard link and presents a neutral missing-player message on 404', async () => {
        read.mockRejectedValueOnce(
          Object.assign(new Error('Request failed with status code 404'), {
            response: { status: 404 },
          })
        );
        await act(async () => {
          renderAt('A');
        });
        expect(screen.getByRole('alert')).toHaveTextContent('Player not found');
        expect(screen.getByText('Back to Leaderboard')).toHaveAttribute('href', '/leaderboard');
        expect(retry()).toBeEnabled();
      });
    });

    it('distinguishes unavailable results from no completed games', async () => {
      jest
        .mocked(userApi.getPublicProfile)
        .mockResolvedValueOnce({ ...profile, recentGamesAvailable: false });
      renderAt('A');
      expect(await screen.findByText('Alpha')).toBeInTheDocument();
      expect(screen.getByText('Recent games are unavailable.')).toBeInTheDocument();
      expect(screen.queryByText(/no (public|completed) games/i)).not.toBeInTheDocument();
    });

    it.each([{}, { recentGamesAvailable: true }])(
      'limits empty claims to public results with %j',
      async (fields) => {
        jest.mocked(userApi.getPublicProfile).mockResolvedValueOnce({ ...profile, ...fields });
        renderAt('A');
        expect(await screen.findByText('Alpha')).toBeInTheDocument();
        expect(screen.getByText('No public games to show.')).toBeInTheDocument();
      }
    );

    describe('recent game ownership', () => {
      const owner = { id: 'A', username: 'Alpha' };
      const other = { id: 'B', username: 'Bravo' };
      const suspect = { ...game, id: 'ambiguous', player1: other, boardType: 'hexagonal' };
      const foreign = { ...suspect, player2: null };
      const valid = { ...game, winnerId: null };

      it.each([
        ['unrelated win', [foreign]],
        ['unrelated loss', [{ ...foreign, winnerId: 'B' }]],
        ['unrelated draw', [{ ...foreign, winnerId: null }]],
        ['owner outside seat count', [{ ...foreign, maxPlayers: 2, player3: owner }]],
        [
          'opponent outside seat count',
          [{ ...game, id: 'extra', boardType: 'hexagonal', maxPlayers: 2, player3: other }],
        ],
        ['duplicate owner', [{ ...suspect, player3: owner }]],
        ['duplicate opponent', [{ ...suspect, player4: other }]],
        ['conflicting copies', [suspect, { ...suspect, winnerId: 'B' }]],
        ['different players under one game id', [foreign, suspect]],
      ] as const)('hides %s and keeps the other results in order', async (_, rows) => {
        jest.mocked(userApi.getPublicProfile).mockResolvedValueOnce({
          ...profile,
          recentGames: [valid, ...rows, { ...valid, id: 'last', boardType: 'hex8', winnerId: 'A' }],
        });
        renderAt('A');
        expect(await screen.findByText('Square 8x8')).toBeInTheDocument();
        expect(screen.queryByText('Hex Large')).toBeNull();
        expect(screen.queryByText(/Bravo/)).toBeNull();
        expect(screen.getAllByText(/^[WLD]$/).map((badge) => badge.textContent)).toEqual([
          'D',
          'W',
        ]);
        expect(screen.getByText('Some recent games are unavailable.')).toBeVisible();
        expect(document.title).toBe("Alpha's Profile - RingRift");
        expect(consoleError).not.toHaveBeenCalled();
      });

      it('keeps profile stats when no result can be attributed safely', async () => {
        jest
          .mocked(userApi.getPublicProfile)
          .mockResolvedValueOnce({ ...profile, recentGames: [foreign] });
        renderAt('A');
        expect(await screen.findByText('Alpha')).toBeInTheDocument();
        expect(screen.getByText('1500')).toBeVisible();
        expect(screen.queryByText(/Bravo|Hex Large|^[WLD]$/)).toBeNull();
        expect(screen.getByText('Recent games are unavailable.')).toBeVisible();
        expect(screen.queryByText('No public games to show.')).toBeNull();
      });

      it('keeps valid later seats with empty bot slots and honors account wins after swaps', async () => {
        jest.mocked(userApi.getPublicProfile).mockResolvedValueOnce({
          ...profile,
          recentGames: [
            { ...game, player2: null, player3: owner, maxPlayers: 3, winnerSeat: 1 },
            { ...game, id: 'four', player2: null, player4: owner, winnerSeat: 4, winnerId: null },
          ],
        });
        renderAt('A');
        expect(await screen.findByText('Alpha')).toBeInTheDocument();
        expect(screen.getAllByText(/^[WLD]$/).map((badge) => badge.textContent)).toEqual([
          'W',
          'L',
        ]);
        expect(screen.queryByText(/unavailable/i)).toBeNull();
      });
    });

    it('shows an unavailable result without awarding a win, loss or draw', async () => {
      jest.mocked(userApi.getPublicProfile).mockResolvedValueOnce({
        ...profile,
        recentGames: [{ ...game, winnerId: null, outcomeAvailable: false }],
      });
      renderAt('A');
      expect(await screen.findByText('Square 8x8')).toBeInTheDocument();
      expect(screen.queryByText(/^[WLD]$/)).toBeNull();
      expect(screen.getByText('Result unavailable')).toBeVisible();
    });

    it('calls a game abandoned when nobody was given the win', async () => {
      jest.mocked(userApi.getPublicProfile).mockResolvedValueOnce({
        ...profile,
        recentGames: [{ ...game, winnerId: null, resultReason: 'abandonment' }],
      });
      renderAt('A');
      expect(await screen.findByText('Abandoned')).toBeVisible();
      expect(screen.queryByText(/^[WLD]$|unavailable/)).toBeNull();
    });

    it.each([
      ['another account', { winnerId: 'B' }, 'L'],
      ['a bot', { winnerId: null, winnerSeat: 1 }, 'L'],
      ['a bot in the original human seat after a swap', { winnerId: null, winnerSeat: 2 }, 'L'],
      ['a recorded draw', { winnerId: null }, 'D'],
    ] as const)('shows the correct result for %s', async (_, result, label) => {
      jest.mocked(userApi.getPublicProfile).mockResolvedValueOnce({
        ...profile,
        recentGames: [{ ...game, maxPlayers: 2, ...result }],
      });
      renderAt('A');
      expect(await screen.findByText('Square 8x8')).toBeInTheDocument();
      expect(screen.getByText(label)).toBeVisible();
    });

    it('omits the opponent label when only the profile owner is named', async () => {
      jest
        .mocked(userApi.getPublicProfile)
        .mockResolvedValueOnce({ ...profile, recentGames: [game] });
      renderAt('A');
      expect(await screen.findByText('Square 8x8')).toBeInTheDocument();
      expect(screen.getByText('W')).toBeInTheDocument();
      expect(screen.queryByText(/^vs/i)).not.toBeInTheDocument();
    });

    it('shows just the named opponents in seat order', async () => {
      jest.mocked(userApi.getPublicProfile).mockResolvedValueOnce({
        ...profile,
        recentGames: [
          {
            ...game,
            player1: { id: 'B', username: 'Bravo' },
            player3: { id: 'C', username: ' ' },
            player4: { id: 'D', username: 'Delta' },
          },
        ],
      });
      renderAt('A');
      expect(await screen.findByText('Square 8x8')).toBeInTheDocument();
      expect(screen.getByText('vs Bravo, Delta')).toBeInTheDocument();
    });
  });

  describe('public profile identity', () => {
    async function changePlayer(record?: (id: string, heading: string | undefined) => void) {
      const { a, b } = setupAB();
      renderAt('A', record);
      await act(async () => a.resolve(makeProfile('A', 'Alpha')));
      expect(document.title).toBe("Alpha's Profile - RingRift");
      act(() => screen.getByText('go-to-B').click());
      return b;
    }

    it('uses a neutral title while the next player loads', async () => {
      const next = await changePlayer();
      expect(screen.getByRole('status')).toBeInTheDocument();
      expect(screen.queryByText('Alpha')).toBeNull();
      expect(document.title).toBe('Player Profile - RingRift');
      await act(async () => next.resolve(makeProfile('B', 'Bravo')));
      expect(document.title).toBe("Bravo's Profile - RingRift");
    });

    it('never commits the old heading under the new URL', async () => {
      const record = jest.fn();
      await changePlayer(record);
      expect(record).toHaveBeenCalledWith('B', undefined);
    });

    it('keeps the old name out of the title after the replacement fails', async () => {
      const next = await changePlayer();
      await act(async () => next.reject(new Error('Offline')));
      expect(screen.getByText('Offline')).toBeInTheDocument();
      expect(screen.getByRole('link', { name: 'Back to Leaderboard' })).toHaveAttribute(
        'href',
        '/leaderboard'
      );
      expect(screen.queryByText('Alpha')).toBeNull();
      expect(document.title).toBe('Player Profile - RingRift');
    });

    it('does not display a successful response for a different player', async () => {
      (userApi.getPublicProfile as jest.Mock).mockResolvedValueOnce(makeProfile('B', 'Bravo'));
      await act(async () => {
        renderAt('A');
      });
      expect(screen.queryByText('Bravo')).toBeNull();
      expect(screen.getByText('Player not found')).toBeInTheDocument();
      expect(document.title).toBe('Player Profile - RingRift');
    });

    it('redirects to the current account without requesting a public view', async () => {
      renderAt('me');
      expect(await screen.findByRole('heading', { name: 'My Profile' })).toBeInTheDocument();
      expect(userApi.getPublicProfile).not.toHaveBeenCalled();
    });
  });

  it('renders a normal single load', async () => {
    (userApi.getPublicProfile as jest.Mock).mockResolvedValue(makeProfile('A', 'Alpha'));
    renderAt('A');

    expect(await screen.findByRole('heading', { name: 'Alpha' })).toBeInTheDocument();
  });

  it('still shows the page error for a failed single load', async () => {
    (userApi.getPublicProfile as jest.Mock).mockRejectedValue(new Error('Boom'));
    renderAt('A');

    expect(await screen.findByText('Boom')).toBeInTheDocument();
  });
});
