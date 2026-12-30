import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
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

describe('profile account lifetime', () => {
  const first = createMockUser();
  const second = createMockUser({ id: 'user-2', username: 'SecondUser', rating: 1580 });
  const page = () => (
    <BrowserRouter>
      <ProfilePage />
    </BrowserRouter>
  );
  function setAccount(user: User | null) {
    mockUseAuth.mockReturnValue({ user });
    (authApi.getProfile as jest.Mock).mockResolvedValue(user);
  }

  function delay(method: jest.Mock) {
    let resolve!: (user: User) => void;
    let reject!: (reason: Error) => void;
    method.mockReturnValueOnce(
      new Promise<User>((yes, no) => {
        resolve = yes;
        reject = no;
      })
    );
    return { resolve, reject };
  }

  beforeEach(() => {
    jest.clearAllMocks();
    setAccount(first);
    (gameApi.getUserGames as jest.Mock).mockImplementation(async (userId: string) => ({
      games: [createMockGame({ id: 'game-' + userId, winnerId: userId })],
    }));
    (userApi.getStats as jest.Mock).mockResolvedValue({ stats: { ratingHistory: [] } });
  });

  describe('profile read boundaries', () => {
    beforeEach(() => {
      jest.useFakeTimers({ doNotFake: ['nextTick', 'queueMicrotask'] });
    });
    afterEach(() => {
      jest.useRealTimers();
    });

    const statsSignal = () => (userApi.getStats as jest.Mock).mock.calls[0][0] as AbortSignal;
    const gamesSignal = () =>
      (gameApi.getUserGames as jest.Mock).mock.calls[0][1].signal as AbortSignal;
    const advance = async (ms: number) => act(async () => jest.advanceTimersByTimeAsync(ms));

    describe('required profile recovery', () => {
      const getProfile = authApi.getProfile as jest.Mock;
      const retry = () => screen.getByRole('button', { name: 'Try again' });

      it('times out once, retries for the same account, and ignores a late response', async () => {
        const old = delay(getProfile);
        const errors = jest.spyOn(console, 'error').mockImplementation(() => {});
        try {
          render(page());
          await advance(14_999);
          expect(screen.queryByRole('alert')).not.toBeInTheDocument();
          await advance(1);
          expect(screen.getByRole('alert')).toHaveTextContent('Failed to load profile data');
          expect(getProfile).toHaveBeenCalledTimes(1);
          expect(getProfile.mock.calls[0][0].aborted).toBe(true);
          const fresh = delay(getProfile);
          fireEvent.click(retry());
          expect(screen.queryByRole('alert')).not.toBeInTheDocument();
          expect(screen.queryByText('Try again')).not.toBeInTheDocument();
          expect(getProfile.mock.calls[1][0].aborted).toBe(false);
          await act(async () => fresh.resolve(first));
          await act(async () => old.resolve({ ...first, username: 'Stale' }));
          expect(screen.getByRole('heading', { name: 'TestUser' })).toBeInTheDocument();
          expect(getProfile).toHaveBeenCalledTimes(2);
          expect(getProfile.mock.calls.map(([, owner]) => owner)).toEqual([first.id, first.id]);
          expect(screen.getByText('View Game')).toHaveAttribute('href', '/game/game-user-1');
          expect(authApi.updateProfile).not.toHaveBeenCalled();
          expect(jest.getTimerCount()).toBe(0);
        } finally {
          errors.mockRestore();
        }
      });

      it('keeps a failed or mismatched retry from rendering another account', async () => {
        const errors = jest.spyOn(console, 'error').mockImplementation(() => {});
        try {
          getProfile.mockRejectedValueOnce(new Error('offline')).mockResolvedValueOnce(second);
          render(page());
          await advance(0);
          fireEvent.click(retry());
          await advance(0);
          expect(screen.getByRole('alert')).toHaveTextContent('Failed to load profile data');
          expect(screen.queryByText('SecondUser')).not.toBeInTheDocument();
          fireEvent.click(retry());
          await advance(0);
          expect(screen.getByText('TestUser')).toBeInTheDocument();
        } finally {
          errors.mockRestore();
        }
      });

      it('discards a retry when another account takes its place', async () => {
        getProfile.mockResolvedValueOnce(second);
        const view = render(page());
        await advance(0);
        const old = delay(getProfile);
        fireEvent.click(retry());
        setAccount(second);
        view.rerender(page());
        expect(getProfile.mock.calls[1][0].aborted).toBe(true);
        await act(async () => old.resolve(first));
        expect(screen.getByRole('heading', { name: 'SecondUser' })).toBeInTheDocument();
        expect(screen.queryByText('TestUser')).not.toBeInTheDocument();
      });

      it('retires the pending required request immediately when leaving', async () => {
        const late = delay(getProfile);
        const view = render(page());
        const errors = jest.spyOn(console, 'error').mockImplementation(() => {});
        try {
          view.unmount();
          expect(getProfile.mock.calls[0][0]?.aborted).toBe(true);
          expect(jest.getTimerCount()).toBe(0);
          await advance(15_000);
          await act(async () => late.reject(new Error('stale')));
          expect(errors).not.toHaveBeenCalled();
        } finally {
          errors.mockRestore();
        }
      });
    });

    it('retries only games while keeping the current edit and rating intact', async () => {
      const games = gameApi.getUserGames as jest.Mock;
      games.mockRejectedValueOnce(new Error('offline'));
      render(page());
      await advance(0);
      fireEvent.click(screen.getByText('Edit Profile'));
      fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'Draft' } });
      const retry = screen.getByRole('button', { name: 'Retry games' });
      retry.focus();
      fireEvent.click(retry);
      await advance(0);
      expect(screen.getByRole('heading', { name: 'Recent Games' })).toHaveFocus();
      expect(screen.getByLabelText('Username')).toHaveValue('Draft');
      expect(screen.getByText('View Game')).toHaveAttribute('href', '/game/game-user-1');
      expect(screen.getByText('Stats by Board')).toBeVisible();
      expect(screen.queryByText('Could not load games')).not.toBeInTheDocument();
      expect(games).toHaveBeenCalledTimes(2);
      expect(games.mock.calls[1][1].signal).not.toBe(gamesSignal());
      expect(games.mock.calls.map(([, , viewer]) => viewer)).toEqual([first.id, first.id]);
      expect(authApi.getProfile).toHaveBeenCalledTimes(1);
      expect(userApi.getStats).toHaveBeenCalledTimes(1);
      expect(authApi.updateProfile).not.toHaveBeenCalled();
    });

    it('retries only ratings and rejects a partial chart before recovery', async () => {
      const ratings = userApi.getStats as jest.Mock;
      ratings
        .mockRejectedValueOnce(new Error('offline'))
        .mockResolvedValueOnce({ stats: { ratingHistory: [{ date: 'bad' }] } });
      render(page());
      await advance(0);
      const retry = () => screen.getByRole('button', { name: 'Retry rating history' });
      fireEvent.click(retry());
      await advance(0);
      expect(screen.getByText('Could not load rating history')).toBeVisible();
      retry().focus();
      fireEvent.click(retry());
      await advance(0);
      expect(screen.getByText('No rating history yet')).toBeVisible();
      expect(screen.getByRole('group', { name: 'Rating history' })).toHaveFocus();
      expect(screen.queryByText('Retry rating history')).not.toBeInTheDocument();
      expect(ratings).toHaveBeenCalledTimes(3);
      expect(ratings.mock.calls.map(([, viewer]) => viewer)).toEqual([
        first.id,
        first.id,
        first.id,
      ]);
      expect(gameApi.getUserGames).toHaveBeenCalledTimes(1);
      expect(authApi.getProfile).toHaveBeenCalledTimes(1);
    });

    it('aborts optional retries on account replacement and ignores both late responses', async () => {
      const ratings = userApi.getStats as jest.Mock;
      const games = gameApi.getUserGames as jest.Mock;
      for (const method of [ratings, games]) method.mockRejectedValueOnce(new Error('offline'));
      const oldGames = delay(games);
      const oldRatings = delay(ratings);
      const view = render(page());
      await advance(0);
      fireEvent.click(screen.getByText('Retry rating history'));
      fireEvent.click(screen.getByText('Retry games'));
      expect(screen.getByText('Loading recent games…')).toBeVisible();
      expect(screen.getByText('Loading rating history…')).toBeVisible();
      expect(screen.queryByText('Retry games')).not.toBeInTheDocument();
      setAccount(second);
      view.rerender(page());
      await advance(0);
      expect(games.mock.calls[1][1].signal.aborted).toBe(true);
      expect(ratings.mock.calls[1][0].aborted).toBe(true);
      expect(games.mock.calls[2][2]).toBe(second.id);
      expect(ratings.mock.calls[2][1]).toBe(second.id);
      await act(async () => {
        oldGames.reject(new Error('late'));
        oldRatings.reject(new Error('late'));
      });
      expect(screen.getByText('View Game')).toHaveAttribute('href', '/game/game-user-2');
      expect(screen.queryByRole('alert')).not.toBeInTheDocument();
      expect(jest.getTimerCount()).toBe(0);
    });

    it('bounds a stuck games retry and keeps the retry available', async () => {
      const games = gameApi.getUserGames as jest.Mock;
      games.mockResolvedValueOnce({ games: [null] });
      delay(games);
      render(page());
      await advance(0);
      fireEvent.click(screen.getByText('Retry games'));
      await advance(15_000);
      expect(games.mock.calls[1][1].signal.aborted).toBe(true);
      expect(screen.getByText('Retry games')).toBeEnabled();
      expect(games).toHaveBeenCalledTimes(2);
      expect(jest.getTimerCount()).toBe(0);
    });

    it.each(['ratings', 'games', 'both'])(
      'opens the account immediately while %s are loading',
      async (stalled) => {
        if (stalled !== 'games') delay(userApi.getStats as jest.Mock);
        if (stalled !== 'ratings') delay(gameApi.getUserGames as jest.Mock);
        render(page());
        await advance(0);
        expect(screen.getByRole('heading', { name: 'TestUser' })).toBeVisible();
        expect(screen.getByText('Edit Profile')).toBeEnabled();
        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
        expect(screen.queryByText('No games played yet')).not.toBeInTheDocument();
        expect(screen.queryAllByText('View Game')).toHaveLength(stalled === 'ratings' ? 1 : 0);
        if (stalled !== 'ratings') {
          expect(screen.getByText('Loading recent games…')).toBeVisible();
          expect(screen.queryByText('Locked')).not.toBeInTheDocument();
          expect(screen.queryByText('Play games to unlock achievements!')).not.toBeInTheDocument();
        }
        expect(
          screen.getByText(
            stalled === 'games' ? 'No rating history yet' : 'Loading rating history…'
          )
        ).toBeVisible();
      }
    );

    it('loads games during an edit without resetting the draft or waiting for ratings', async () => {
      let finish!: () => void;
      (gameApi.getUserGames as jest.Mock).mockReturnValueOnce(
        new Promise((resolve) => {
          finish = () => resolve({ games: [createMockGame({ outcome: 'timeout' })] });
        })
      );
      delay(userApi.getStats as jest.Mock);
      render(page());
      await advance(0);
      fireEvent.click(screen.getByText('Edit Profile'));
      const username = screen.getByLabelText('Username');
      username.focus();
      fireEvent.change(username, { target: { value: 'Draft' } });
      await act(async () => finish());
      expect(screen.getByText('View Game')).toHaveAttribute('href', '/game/game-1');
      expect(screen.getByText('Timeout')).toBeVisible();
      expect(screen.getByText('Stats by Board')).toBeVisible();
      expect(screen.queryByText('Loading recent games…')).not.toBeInTheDocument();
      expect(username).toHaveFocus();
      expect(username).toHaveValue('Draft');
      await advance(15_000);
      expect(username).toHaveValue('Draft');
      expect(gameApi.getUserGames).toHaveBeenCalledTimes(1);
      expect(authApi.getProfile).toHaveBeenCalledTimes(1);
      expect(authApi.updateProfile).not.toHaveBeenCalled();
    });

    it('rejects a mismatched profile without waiting for either optional request', async () => {
      (authApi.getProfile as jest.Mock).mockResolvedValueOnce(second);
      delay(gameApi.getUserGames as jest.Mock);
      delay(userApi.getStats as jest.Mock);
      render(page());
      await advance(0);
      expect(screen.getByRole('alert')).toHaveTextContent('Failed to load profile data');
      expect(screen.queryByText('SecondUser')).not.toBeInTheDocument();
      expect(gamesSignal().aborted).toBe(true);
      expect(statsSignal().aborted).toBe(true);
      expect(jest.getTimerCount()).toBe(0);
    });

    it.each(['ratings', 'games', 'both'])('renders the profile when %s stall', async (stalled) => {
      if (stalled !== 'games') delay(userApi.getStats as jest.Mock);
      if (stalled !== 'ratings') delay(gameApi.getUserGames as jest.Mock);
      render(page());
      await advance(15_000);
      expect(screen.getByRole('heading', { name: 'TestUser' })).toBeInTheDocument();
      expect(screen.queryAllByText('Could not load games')).toHaveLength(
        stalled === 'ratings' ? 0 : 3
      );
      expect(screen.queryByText('No games played yet')).not.toBeInTheDocument();
      expect(screen.queryAllByText('View Game')).toHaveLength(stalled === 'ratings' ? 1 : 0);
      expect(
        screen.getByText(
          stalled === 'games' ? 'No rating history yet' : 'Could not load rating history'
        )
      ).toBeInTheDocument();
      expect(statsSignal().aborted).toBe(stalled !== 'games');
      expect(gamesSignal().aborted).toBe(stalled !== 'ratings');
      expect(jest.getTimerCount()).toBe(0);
    });

    it('does not turn late optional results into games or overwrite a draft', async () => {
      let finish!: () => void;
      (gameApi.getUserGames as jest.Mock).mockReturnValueOnce(
        new Promise((resolve) => {
          finish = () => resolve({ games: [createMockGame()] });
        })
      );
      render(page());
      await advance(15_000);
      fireEvent.click(screen.getByText('Edit Profile'));
      fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'Draft' } });
      await act(async () => finish());
      expect(screen.getByLabelText('Username')).toHaveValue('Draft');
      expect(screen.queryByText('View Game')).not.toBeInTheDocument();
    });

    it('cancels both reads on account replacement and unmount', async () => {
      for (const method of [userApi.getStats, gameApi.getUserGames]) {
        delay(method as jest.Mock);
        delay(method as jest.Mock);
      }
      const view = render(page());
      setAccount(second);
      view.rerender(page());
      expect(statsSignal()?.aborted).toBe(true);
      expect(gamesSignal()?.aborted).toBe(true);
      view.unmount();
      expect((userApi.getStats as jest.Mock).mock.calls[1][0].aborted).toBe(true);
      expect((gameApi.getUserGames as jest.Mock).mock.calls[1][1].signal.aborted).toBe(true);
      expect(jest.getTimerCount()).toBe(0);
    });

    it('keeps the required profile unavailable and cancels both reads on profile failure', async () => {
      delay(userApi.getStats as jest.Mock);
      delay(gameApi.getUserGames as jest.Mock);
      const required = delay(authApi.getProfile as jest.Mock);
      const errors = jest.spyOn(console, 'error').mockImplementation(() => {});
      try {
        render(page());
        await act(async () => required.reject(new Error('unavailable')));
        expect(screen.getByText('Failed to load profile data')).toBeInTheDocument();
        expect(screen.queryByText('TestUser')).not.toBeInTheDocument();
        expect(statsSignal()?.aborted).toBe(true);
        expect(gamesSignal()?.aborted).toBe(true);
        expect(jest.getTimerCount()).toBe(0);
      } finally {
        errors.mockRestore();
      }
    });
  });

  it.each(['success', 'failure'])(
    'ignores late profile %s after switching accounts',
    async (outcome) => {
      const old = delay(authApi.getProfile as jest.Mock);
      const view = render(page());
      setAccount(second);
      await act(async () => view.rerender(page()));
      await act(async () => {
        if (outcome === 'success') old.resolve(first);
        else old.reject(new Error('expired'));
      });
      expect(screen.getByRole('heading', { name: 'SecondUser' })).toBeInTheDocument();
      expect(screen.getByTestId('profile-rating')).toHaveTextContent('1580');
      expect(screen.getByText('View Game')).toHaveAttribute('href', '/game/game-user-2');
      expect(screen.queryByText('Failed to load profile data')).not.toBeInTheDocument();
    }
  );

  it('does not carry a draft or edit failure to another account', async () => {
    (authApi.updateProfile as jest.Mock).mockRejectedValueOnce(new Error('name is taken'));
    const view = render(page());
    fireEvent.click(await screen.findByText('Edit Profile'));
    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'NewDraft' } });
    fireEvent.click(screen.getByText('Save Changes'));
    await screen.findByText('name is taken');
    setAccount(second);
    view.rerender(page());
    expect(screen.queryByDisplayValue('NewDraft')).not.toBeInTheDocument();
    expect(screen.queryByText('name is taken')).not.toBeInTheDocument();
    fireEvent.click(await screen.findByText('Edit Profile'));
    expect(screen.getByLabelText('Username')).toHaveValue('SecondUser');
  });

  it('loads once when the account first becomes available and clears it on sign-out', async () => {
    mockUseAuth.mockReturnValue({ user: null });
    const view = render(page());
    expect(authApi.getProfile).not.toHaveBeenCalled();
    expect(userApi.getStats).not.toHaveBeenCalled();
    setAccount(first);
    view.rerender(page());
    expect(await screen.findByText('View Game')).toHaveAttribute('href', '/game/game-user-1');
    setAccount({ ...first });
    view.rerender(page());
    expect(gameApi.getUserGames).toHaveBeenCalledTimes(1);
    setAccount(null);
    view.rerender(page());
    expect(screen.queryByText('View Game')).not.toBeInTheDocument();
    expect(screen.queryByText('TestUser')).not.toBeInTheDocument();
  });

  it('isolates a pending save from the next account', async () => {
    const save = delay(authApi.updateProfile as jest.Mock);
    const view = render(page());
    fireEvent.click(await screen.findByText('Edit Profile'));
    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'OldEdit' } });
    fireEvent.click(screen.getByText('Save Changes'));
    expect(authApi.updateProfile).toHaveBeenCalledWith({ username: 'OldEdit' }, 'user-1');
    setAccount(second);
    view.rerender(page());
    await act(async () => save.resolve({ ...first, username: 'OldEdit' }));
    expect(screen.queryByText('OldEdit')).not.toBeInTheDocument();
    expect(screen.getByText('SecondUser')).toBeInTheDocument();
  });

  it('never presents a mismatched profile as the active account', async () => {
    (authApi.getProfile as jest.Mock).mockResolvedValueOnce(second);
    await act(async () => {
      render(page());
    });
    expect(screen.queryByText('SecondUser')).not.toBeInTheDocument();
    expect(screen.getByText('Failed to load profile data')).toBeInTheDocument();
  });

  it('rejects an update reply with a different account id', async () => {
    (authApi.updateProfile as jest.Mock).mockResolvedValueOnce(second);
    render(page());
    fireEvent.click(await screen.findByText('Edit Profile'));
    await act(async () => {
      fireEvent.click(screen.getByText('Save Changes'));
    });
    expect(screen.queryByText('SecondUser')).not.toBeInTheDocument();
    expect(screen.getByText('Failed to update profile')).toBeInTheDocument();
  });

  it('applies a successful edit to the same account', async () => {
    (authApi.updateProfile as jest.Mock).mockResolvedValueOnce({ ...first, username: 'Renamed' });
    render(page());
    fireEvent.click(await screen.findByText('Edit Profile'));
    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'Renamed' } });
    fireEvent.click(screen.getByText('Save Changes'));
    expect(await screen.findByRole('heading', { name: 'Renamed' })).toBeInTheDocument();
  });
});

describe('ProfilePage recent games reason labels', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockUseAuth.mockReturnValue({ user: createMockUser() });
  });

  it.each([
    { reason: 'ring_elimination', expected: 'Points or ring elimination' },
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

      expect(gameApi.getUserGames).toHaveBeenCalledWith(
        user.id,
        {
          limit: 100,
          status: 'completed',
          signal: expect.any(AbortSignal),
        },
        user.id
      );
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

  it.each([
    ['timeout', 'Timeout'],
    ['territory_control', 'Territory Control'],
    ['ring_elimination', 'Points or ring elimination'],
  ])('explains a defeat from the recorded outcome %s alone', async (outcome, label) => {
    (gameApi.getUserGames as jest.Mock).mockResolvedValue({
      games: [createMockGame({ winnerId: 'user-2', outcome })],
    });
    renderPage();
    await screen.findByText('Defeat');
    expect(screen.getByText(label)).toBeVisible();
  });

  it('uses the recorded outcome while preserving a structural tiebreak', async () => {
    (gameApi.getUserGames as jest.Mock).mockResolvedValue({
      games: [
        createMockGame({ id: 'timed-out', outcome: 'timeout' }, 'resignation'),
        createMockGame({ id: 'structural', outcome: 'draw' }, 'game_completed'),
        createMockGame({ id: 'old-win', outcome: 'draw' }),
      ],
    });
    renderPage();
    await screen.findByText('Structural Stalemate');
    expect(screen.getByText('Timeout')).toBeVisible();
    expect(screen.queryByText('Resignation')).not.toBeInTheDocument();
    expect(screen.queryByText('Draw')).not.toBeInTheDocument();
  });

  it('distinguishes recent games on the same day before following View Game', async () => {
    const shared = 'a'.repeat(63);
    const ids = [shared + '1', shared + '2', 'bbbbbbbb-3333'];
    (gameApi.getUserGames as jest.Mock).mockResolvedValue({
      games: ids.map((id) => createMockGame({ id, createdAt: '2026-01-01T12:00:00Z' })),
    });

    renderPage();
    const links = await screen.findAllByRole('link', { name: 'View Game' });
    expect(links).toHaveLength(ids.length);
    ids.forEach((id, index) => {
      const label = 'Game ID ' + (index === 2 ? 'bbbbbbbb…' : id);
      expect(screen.getByText(label)).toHaveAttribute('title', id);
      expect(links[index]).toHaveAccessibleDescription(new RegExp('Victory.*' + label + '$'));
      expect(links[index]).toHaveAttribute('href', '/game/' + id);
    });
  });

  it('counts an unavailable result as played without inventing a draw, loss or win rate', async () => {
    (gameApi.getUserGames as jest.Mock).mockResolvedValue({
      games: [
        createMockGame({ id: 'unknown', winnerId: null, outcomeAvailable: false }),
        createMockGame({ id: 'draw', winnerId: null }, 'draw'),
        createMockGame({ id: 'loss', winnerId: 'user-2' }),
        createMockGame({ id: 'win' }),
      ],
    });
    renderPage();
    await screen.findByText('Victory');
    expect(screen.getByText('Unavailable')).toBeVisible();
    const counts = screen.getByText('1W / 1D / 1L / 1 unknown');
    expect(counts.parentElement).not.toHaveTextContent('%');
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

  describe('corrupt history isolation', () => {
    const valid = createMockGame({ id: 'valid', moveCount: 3 });
    it.each([
      ['non-game', null],
      ['blank game ID', createMockGame({ id: '' })],
      ['duplicate game', valid],
      ['not completed', createMockGame({ status: 'active', maxPlayers: 4 })],
      ['impossible room size', createMockGame({ maxPlayers: 99 })],
      ['winner outside room', createMockGame({ winnerId: null, winnerSeat: 4 })],
      ['malformed move count', createMockGame({ moveCount: -1 })],
      ['unknown board', createMockGame({ boardType: 'unknown' })],
      ['malformed reason', createMockGame({ resultReason: {} })],
    ])('makes game data unavailable for %s without losing the loaded user', async (_, bad) => {
      (gameApi.getUserGames as jest.Mock).mockResolvedValue({
        games: [valid, bad],
        pagination: { offset: 0, total: 2, limit: 100, hasMore: false },
      });
      await act(async () => {
        renderPage();
      });
      expect(screen.getByRole('heading', { name: 'TestUser' })).toBeInTheDocument();
      expect(screen.getByText('Edit Profile')).toBeEnabled();
      expect(screen.getAllByText('Could not load games')).toHaveLength(3);
      expect(screen.queryByText('Failed to load profile data')).not.toBeInTheDocument();
      expect(screen.getByText('First Victory')).toBeInTheDocument();
      expect(screen.queryByText('Crowd Pleaser')).not.toBeInTheDocument();
      expect(screen.queryByText('Locked')).not.toBeInTheDocument();
      expect(screen.queryByText(/win \(/)).not.toBeInTheDocument();
      expect(screen.queryByText('View Game')).not.toBeInTheDocument();
    });

    it.each([{ total: 5 }, { hasMore: true }, { total: -1 }, { offset: 1 }, { hasMore: 'false' }])(
      'never treats a contradictory empty page as a new player %j',
      async (pagination) => {
        (gameApi.getUserGames as jest.Mock).mockResolvedValue({ games: [], pagination });
        await act(async () => {
          renderPage();
        });
        expect(screen.getAllByText('Could not load games')).toHaveLength(3);
        expect(screen.queryByText('No games played yet')).not.toBeInTheDocument();
      }
    );

    it('still initializes and saves the username after invalid history', async () => {
      (gameApi.getUserGames as jest.Mock).mockResolvedValue({ games: [null] });
      (authApi.updateProfile as jest.Mock).mockResolvedValueOnce(
        createMockUser({ username: 'Renamed' })
      );
      renderPage();
      fireEvent.click(await screen.findByText('Edit Profile'));
      expect(screen.getByLabelText('Username')).toHaveValue('TestUser');
      fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'Renamed' } });
      fireEvent.click(screen.getByText('Save Changes'));
      expect(await screen.findByText('Renamed')).toBeInTheDocument();
      expect(authApi.updateProfile).toHaveBeenCalledWith({ username: 'Renamed' }, 'user-1');
      expect(screen.getAllByText('Could not load games')).toHaveLength(3);
    });

    it('keeps a valid legacy result with an unreadable date', async () => {
      (gameApi.getUserGames as jest.Mock).mockResolvedValue({
        games: [createMockGame({ createdAt: null })],
      });
      await act(async () => {
        renderPage();
      });
      expect(screen.getByText('View Game')).toHaveAttribute('href', '/game/game-1');
      expect(screen.getByText('Date unavailable')).toBeInTheDocument();
    });
  });

  describe('achievement coverage', () => {
    it.each([{ total: 101, hasMore: false }, { hasMore: true }])(
      'does not lock unknown history achievements on partial data %j',
      async (pagination) => {
        (gameApi.getUserGames as jest.Mock).mockResolvedValue({
          games: [createMockGame()],
          pagination,
        });
        renderPage();

        const locked = (await screen.findByText('Locked')).parentElement;
        expect(locked).toHaveTextContent('Veteran');
        expect(locked).not.toHaveTextContent(/Board Explorer|Crowd Pleaser/);
        expect(
          screen.getByText('Older games may confirm Board Explorer and Crowd Pleaser.')
        ).toBeInTheDocument();
        expect(screen.getByRole('img', { name: 'First Victory' })).toBeInTheDocument();
        expect(screen.queryByText(/^\d+\/\d+$/)).not.toBeInTheDocument();
        expect(document.querySelector('.bg-emerald-500.h-2')).toBeNull();
        expect(gameApi.getUserGames).toHaveBeenCalledTimes(1);
      }
    );

    it('keeps achievements proven by the recent page', async () => {
      (gameApi.getUserGames as jest.Mock).mockResolvedValue({
        games: [createMockGame({ maxPlayers: 4 })],
        pagination: { total: 110, hasMore: true },
      });
      renderPage();
      expect(await screen.findByRole('img', { name: 'Crowd Pleaser' })).toBeInTheDocument();
      expect(screen.getByText('Older games may confirm Board Explorer.')).toBeInTheDocument();
      expect(screen.queryByText(/^\d+\/\d+$/)).not.toBeInTheDocument();
    });

    it('shows definitive progress if both game-based achievements are already proven', async () => {
      (gameApi.getUserGames as jest.Mock).mockResolvedValue({
        games: ['square8', 'square19', 'hex8', 'hexagonal'].map((boardType) =>
          createMockGame({ id: boardType, boardType, maxPlayers: 4 })
        ),
        pagination: { total: 110, hasMore: true },
      });
      renderPage();
      expect(await screen.findByRole('img', { name: 'Board Explorer' })).toBeInTheDocument();
      expect(screen.getByRole('img', { name: 'Crowd Pleaser' })).toBeInTheDocument();
      expect(screen.getByText(/^\d+\/\d+$/)).toBeInTheDocument();
      expect(screen.queryByText(/Older games may confirm/)).not.toBeInTheDocument();
    });

    it('keeps missing achievements locked with a complete response', async () => {
      (gameApi.getUserGames as jest.Mock).mockResolvedValue({
        games: [createMockGame()],
        pagination: { total: 1, hasMore: false },
      });
      renderPage();
      const locked = (await screen.findByText('Locked')).parentElement;
      expect(locked).toHaveTextContent('Board Explorer');
      expect(locked).toHaveTextContent('Crowd Pleaser');
      expect(screen.getByText(/^\d+\/\d+$/)).toBeInTheDocument();
      expect(screen.queryByText(/Older games may confirm/)).not.toBeInTheDocument();
    });
  });

  describe('per-board results', () => {
    it('agrees with recent results and divides wins by all games, including draws', async () => {
      const games = [
        createMockGame(),
        createMockGame({ id: 'draw', winnerId: null, winnerSeat: null }),
        createMockGame({ id: 'loss', winnerId: 'user-2' }),
        createMockGame({ id: 'anonymous', winnerId: null, winnerSeat: 2 }),
        createMockGame({ id: 'hex', boardType: 'hex8', winnerId: null }),
      ];
      (gameApi.getUserGames as jest.Mock).mockResolvedValue({
        games,
        pagination: { total: 5, limit: 100, offset: 0, hasMore: false },
      });
      renderPage();

      expect(await screen.findByText('Stats by Board')).toBeInTheDocument();
      expect(screen.getByText('Victory')).toBeInTheDocument();
      expect(screen.getAllByText('Draw')).toHaveLength(2);
      expect(screen.getAllByText('Defeat')).toHaveLength(2);
      expect(screen.getByText('win (1W / 1D / 2L)').parentElement).toHaveTextContent('25%');
      expect(screen.getByText('win (0W / 1D / 0L)')).toBeInTheDocument();
      expect(screen.queryByText(/Based on your/)).not.toBeInTheDocument();
    });

    it.each([true, false])('labels the loaded subset even when hasMore is %s', async (hasMore) => {
      (gameApi.getUserGames as jest.Mock).mockResolvedValue({
        games: [createMockGame(), createMockGame({ id: 'game-2', winnerId: 'user-2' })],
        pagination: { total: 128, limit: 2, offset: 0, hasMore },
      });
      renderPage();

      expect(await screen.findByText('Stats by Board')).toBeInTheDocument();
      expect(
        screen.getByText('Based on your most recent 2 of 128 completed games.')
      ).toBeInTheDocument();
      expect(screen.getByText('win (1W / 1L)')).toBeInTheDocument();
      expect(gameApi.getUserGames).toHaveBeenCalledTimes(1);
    });

    it('shows an abandoned game for what it is and leaves it out of the record', async () => {
      (gameApi.getUserGames as jest.Mock).mockResolvedValue({
        games: [createMockGame(), createMockGame({ id: 'left', winnerId: null }, 'abandonment')],
        pagination: { total: 2, limit: 100, offset: 0, hasMore: false },
      });
      renderPage();

      expect(await screen.findByText('Abandoned')).toBeInTheDocument();
      expect(screen.queryByText('Abandonment')).not.toBeInTheDocument();
      expect(screen.getByText('win (1W / 0L)').parentElement).toHaveTextContent('100%');
    });

    it('labels a partial list without inventing a missing count', async () => {
      (gameApi.getUserGames as jest.Mock).mockResolvedValue({
        games: [createMockGame()],
        pagination: { hasMore: true },
      });
      renderPage();
      expect(await screen.findByText('Stats by Board')).toBeInTheDocument();
      expect(
        screen.getByText('Based on your most recent completed games only.')
      ).toBeInTheDocument();
    });

    it('treats a missing game list as unavailable', async () => {
      (gameApi.getUserGames as jest.Mock).mockResolvedValue({ pagination: { total: 1 } });
      renderPage();
      expect(await screen.findByText('Stats by Board')).toBeInTheDocument();
      expect(screen.getAllByText('Could not load games')).toHaveLength(3);
      expect(screen.queryByText('No games played yet')).not.toBeInTheDocument();
    });

    it('does not invent a total for a legacy response', async () => {
      (gameApi.getUserGames as jest.Mock).mockResolvedValue({ games: [createMockGame()] });
      renderPage();
      expect(await screen.findByText('Stats by Board')).toBeInTheDocument();
      expect(screen.getByText('win (1W / 0L)')).toBeInTheDocument();
      expect(screen.queryByText(/Based on your/)).not.toBeInTheDocument();
    });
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

  it('reserves the empty state for a successful empty history', async () => {
    (userApi.getStats as jest.Mock).mockResolvedValue(statsWith([]));
    renderPage();
    expect(await screen.findByText('No rating history yet')).toBeInTheDocument();
    expect(screen.queryByText('Could not load rating history')).not.toBeInTheDocument();
    expect(screen.getByText('Stats by Board')).toBeInTheDocument();
    expect(screen.getAllByText('Square 8x8')).toHaveLength(2);
  });

  it.each([
    ['a missing data point', statsWith([null])],
    ['an invalid date', statsWith([{ date: 'invalid', rating: 1200, change: 1 }])],
    ['a missing change', statsWith([{ date: '2025-01-01', rating: 1200 }])],
    ['a nonnumeric rating', statsWith([{ date: '2025-01-01', rating: 'oops', change: 1 }])],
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
  ])('marks rating history unavailable and keeps games for %s', async (_name, reply) => {
    (userApi.getStats as jest.Mock).mockResolvedValue(reply);

    renderPage();

    expect(await screen.findByText('Stats by Board')).toBeInTheDocument();
    // Once in the recent-games row and once in the per-board stats card.
    expect(screen.getAllByText('Square 8x8')).toHaveLength(2);
    expect(screen.getByText('Could not load rating history')).toHaveAttribute('role', 'alert');
    expect(screen.queryByText('No rating history yet')).not.toBeInTheDocument();
    expect(screen.queryByText('Failed to load profile data')).not.toBeInTheDocument();
  });

  it('keeps the profile and games when the stats request fails', async () => {
    (userApi.getStats as jest.Mock).mockRejectedValue(new Error('Network error'));

    renderPage();

    expect(await screen.findByText('Stats by Board')).toBeInTheDocument();
    expect(screen.getByText('Could not load rating history')).toHaveAttribute('role', 'alert');
    expect(screen.getByTestId('profile-rating')).toHaveTextContent('1200');
    expect(screen.getByText('Games Played').parentElement).toHaveTextContent('10');
    expect(screen.queryByText('No rating history yet')).not.toBeInTheDocument();
    expect(screen.queryByText('Failed to load profile data')).not.toBeInTheDocument();
  });

  it('shows Draw once for plain draws while keeping distinct structural stalemate reasons', async () => {
    (gameApi.getUserGames as jest.Mock).mockResolvedValue({
      games: [
        createMockGame({
          id: 'plain-draw',
          winnerId: null,
          winnerSeat: undefined,
          outcome: 'draw',
          resultReason: 'draw',
        }),
        createMockGame({
          id: 'tiebreak-win',
          winnerId: 'user-1',
          winnerSeat: 1,
          outcome: 'draw',
          resultReason: 'game_completed',
        }),
      ],
      pagination: { total: 2, offset: 0, limit: 10, hasMore: false },
    });

    renderPage();

    expect(await screen.findByText('Structural Stalemate')).toBeInTheDocument();
    expect(screen.getAllByText('Draw')).toHaveLength(1);
    expect(screen.getAllByText('Victory')).toHaveLength(1);
  });
});
