/**
 * Safety & correctness regression tests for AuthContext, runWithTimeout, and gameReview.
 */

import React from 'react';
import { renderHook, act } from '@testing-library/react';
import { AuthProvider, useAuth } from '../../src/client/contexts/AuthContext';
import { runWithTimeout } from '../../src/shared/utils/timeout';
import { loadGuestReview, loadOnlineReview } from '../../src/client/services/gameReview';
import { authApi, gameApi } from '../../src/client/services/api';
import * as LocalGameStorage from '../../src/client/services/LocalGameStorage';
import { createTestGameState } from '../utils/fixtures';
import { AUTH_UNAUTHORIZED_EVENT } from '../../src/client/utils/authEvents';
import type { User } from '../../src/shared/types/user';

jest.mock('../../src/client/services/api', () => ({
  authApi: {
    getProfile: jest.fn(),
    login: jest.fn(),
    register: jest.fn(),
    logout: jest.fn(),
  },
  gameApi: {
    getGameHistory: jest.fn(),
    getGameDetails: jest.fn(),
  },
}));

jest.mock('../../src/client/services/LocalGameStorage', () => ({
  getGuestGame: jest.fn(),
}));

describe('AuthContext race & storage safety invariants', () => {
  const wrapper = ({ children }: { children: React.ReactNode }) => (
    <AuthProvider>{children}</AuthProvider>
  );

  beforeEach(() => {
    jest.clearAllMocks();
    localStorage.clear();
  });

  it('ignores stale getProfile() resolution after logout so a logged-out user is never silently re-logged in', async () => {
    let resolveProfile!: (user: User) => void;
    (authApi.getProfile as jest.Mock).mockReturnValueOnce(
      new Promise<User>((resolve) => {
        resolveProfile = resolve;
      })
    );
    localStorage.setItem('token', 'old-token');

    const { result } = renderHook(() => useAuth(), { wrapper });

    // User logs out before initial getProfile() finishes
    act(() => {
      result.current.logout();
    });
    expect(result.current.user).toBeNull();
    expect(localStorage.getItem('token')).toBeNull();

    // Now stale getProfile() resolves
    await act(async () => {
      resolveProfile({ id: 'u1', username: 'StaleUser' } as User);
      await Promise.resolve();
    });

    expect(result.current.user).toBeNull();
  });

  it('does not delete a newly logged-in token when an earlier getProfile() rejects with 401', async () => {
    let rejectProfile!: (err: unknown) => void;
    (authApi.getProfile as jest.Mock).mockReturnValueOnce(
      new Promise<User>((_resolve, reject) => {
        rejectProfile = reject;
      })
    );
    (authApi.login as jest.Mock).mockResolvedValueOnce({
      user: { id: 'u2', username: 'FreshUser' } as User,
      token: 'fresh-token',
    });
    localStorage.setItem('token', 'expired-token');

    const { result } = renderHook(() => useAuth(), { wrapper });

    await act(async () => {
      await result.current.login('fresh@example.com', 'password');
    });
    expect(localStorage.getItem('token')).toBe('fresh-token');
    expect(result.current.user?.id).toBe('u2');

    // Now the stale initial getProfile() fails with 401
    await act(async () => {
      rejectProfile({ response: { status: 401 } });
      await Promise.resolve();
    });

    expect(localStorage.getItem('token')).toBe('fresh-token');
    expect(result.current.user?.id).toBe('u2');
  });

  it('still signs in when a late 401 from the previous session arrives during login', async () => {
    (authApi.getProfile as jest.Mock).mockReturnValueOnce(new Promise<User>(() => undefined));
    let resolveLogin!: (value: { user: User; token: string }) => void;
    (authApi.login as jest.Mock).mockReturnValueOnce(
      new Promise((resolve) => {
        resolveLogin = resolve;
      })
    );
    const { result } = renderHook(() => useAuth(), { wrapper });

    let pending!: Promise<void>;
    act(() => {
      pending = result.current.login('player@example.com', 'password');
    });
    act(() => {
      window.dispatchEvent(new Event(AUTH_UNAUTHORIZED_EVENT));
    });
    await act(async () => {
      resolveLogin({ user: { id: 'u4', username: 'Player' } as User, token: 'new-token' });
      await pending;
    });

    expect(localStorage.getItem('token')).toBe('new-token');
    expect(result.current.user?.id).toBe('u4');
  });

  it('applies back-to-back updateUser calls without dropping earlier updates (functional state updater)', async () => {
    (authApi.login as jest.Mock).mockResolvedValueOnce({
      user: { id: 'u1', username: 'Alice', rating: 1200, gamesPlayed: 1 } as User,
      token: 'tok-1',
    });

    const { result } = renderHook(() => useAuth(), { wrapper });

    await act(async () => {
      await result.current.login('a@example.com', 'pw');
    });

    act(() => {
      result.current.updateUser({ rating: 1500 });
      result.current.updateUser({ gamesPlayed: 10 });
    });

    expect(result.current.user?.rating).toBe(1500);
    expect(result.current.user?.gamesPlayed).toBe(10);
  });
});

describe('runWithTimeout safety invariants', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.clearAllTimers();
    jest.useRealTimers();
  });

  it('does not immediately time out on Infinity or >32-bit timeoutMs and clamps negative durationMs to 0', async () => {
    let resolveOp!: (v: string) => void;
    const opPromise = runWithTimeout(
      () =>
        new Promise<string>((resolve) => {
          resolveOp = resolve;
        }),
      {
        timeoutMs: Number.POSITIVE_INFINITY,
        now: jest.fn().mockReturnValueOnce(1000).mockReturnValueOnce(900),
      }
    );

    jest.advanceTimersByTime(10_000);
    resolveOp('completed');
    const result = await opPromise;

    expect(result.kind).toBe('ok');
    expect(result.value).toBe('completed');
    expect(result.durationMs).toBe(0);

    // > 2_147_483_647 ms must NOT overflow Node's 32-bit setTimeout to 1ms
    let resolveLong!: (v: string) => void;
    const longPromise = runWithTimeout(
      () =>
        new Promise<string>((resolve) => {
          resolveLong = resolve;
        }),
      { timeoutMs: 3_000_000_000 }
    );
    jest.advanceTimersByTime(60_000);
    resolveLong('still-ok');
    const longResult = await longPromise;
    expect(longResult.kind).toBe('ok');
    expect(longResult.value).toBe('still-ok');
  });
});

describe('gameReview malformed-input safety invariants', () => {
  it('throws domain error instead of TypeError on corrupted browser storage in loadGuestReview', async () => {
    (LocalGameStorage.getGuestGame as jest.Mock).mockResolvedValueOnce({
      initialState: null,
      finalState: null,
      metadata: null,
      moves: [],
    });

    await expect(loadGuestReview('corrupt-id')).rejects.toThrow(
      'The recorded game is incomplete or inconsistent.'
    );
  });

  it('throws domain error instead of TypeError when online history response omits moves array', async () => {
    (gameApi.getGameHistory as jest.Mock).mockResolvedValueOnce({
      gameId: 'g-missing-moves',
      result: { winner: 1 },
      moves: undefined,
    });
    (gameApi.getGameDetails as jest.Mock).mockResolvedValueOnce({ id: 'g-missing-moves' });

    const game = createTestGameState({ id: 'g-missing-moves' });
    await expect(loadOnlineReview(game)).rejects.toThrow(
      'No completed move record is available for this game.'
    );
  });

  it.each([null, {}, { id: 'g-no-players', players: undefined }])(
    'throws domain error instead of TypeError when online details are %j',
    async (details) => {
      (gameApi.getGameHistory as jest.Mock).mockResolvedValueOnce({
        gameId: 'g-no-players',
        result: { winner: 1 },
        moves: [{}],
      });
      (gameApi.getGameDetails as jest.Mock).mockResolvedValueOnce(details);

      const game = createTestGameState({ id: 'g-no-players' });
      await expect(loadOnlineReview(game)).rejects.toThrow(
        'No completed move record is available for this game.'
      );
    }
  );
});
