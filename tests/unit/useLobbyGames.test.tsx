/**
 * Unit tests for useLobbyGames.
 *
 * Only the edges are mocked: the game API, socket.io-client, the socket
 * session binder and the socket base URL. The hook itself is real.
 *
 * @jest-environment jsdom
 */

import { act, renderHook } from '@testing-library/react';
import { io } from 'socket.io-client';
import type { Game } from '../../src/shared/types/game';
import {
  gameApi,
  gameViewerSession,
  type GameSummary,
  type UserGamesResponse,
} from '../../src/client/services/api';
import { bindSocketSession } from '../../src/client/services/socketSession';
import { useLobbyGames } from '../../src/client/hooks/useLobbyGames';

jest.mock('../../src/client/services/api', () => ({
  gameViewerSession: jest.fn(() => 1),
  gameApi: {
    getAvailableGames: jest.fn(),
    getGames: jest.fn(),
    getUserGames: jest.fn(),
    getGame: jest.fn(),
  },
}));
jest.mock('socket.io-client', () => ({ io: jest.fn() }));
jest.mock('../../src/client/services/socketSession', () => ({ bindSocketSession: jest.fn() }));
jest.mock('../../src/client/utils/socketBaseUrl', () => ({
  getSocketBaseUrl: () => 'http://lobby.test',
}));

const mockAvailable = jest.mocked(gameApi.getAvailableGames);
const mockOwn = jest.mocked(gameApi.getGames);
const mockActive = jest.mocked(gameApi.getUserGames);
const mockGetGame = jest.mocked(gameApi.getGame);
const mockIo = jest.mocked(io);
const mockBind = jest.mocked(bindSocketSession);

class FakeSocket {
  handlers = new Map<string, (...args: unknown[]) => void>();
  on = jest.fn((event: string, handler: (...args: unknown[]) => void) => {
    this.handlers.set(event, handler);
    return this;
  });
  // Retain the callback snapshots so fire() can simulate queued delivery even
  // after the hook removes a listener.
  off = jest.fn();
  emit = jest.fn();
  disconnect = jest.fn();
  fire(event: string, ...args: unknown[]) {
    const handler = this.handlers.get(event);
    if (!handler) throw new Error(`no handler registered for ${event}`);
    handler(...args);
  }
}

type Deferred<T> = {
  promise: Promise<T>;
  resolve: (value: T) => void;
  reject: (reason: unknown) => void;
};

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

// The hook never reads gameState, so the fixtures carry an empty one. The cast
// is needed because a real GameState has many required fields.
function makeGame(id: string, over: Partial<Game> = {}): Game {
  return {
    id,
    boardType: 'square8',
    maxPlayers: 2,
    timeControl: { initialTime: 600, increment: 0, type: 'rapid' },
    isRated: false,
    allowSpectators: true,
    status: 'waiting',
    gameState: {} as Game['gameState'],
    createdAt: new Date(0),
    updatedAt: new Date(0),
    ...over,
  };
}

function makeSummary(id: string, status: GameSummary['status']): GameSummary {
  return {
    id,
    boardType: 'square8',
    status,
    playerCount: 1,
    maxPlayers: 2,
    createdAt: '2026-01-01T00:00:00Z',
    moveCount: 0,
  };
}

const listOf = (games: Game[]) => ({ games });
const pageOf = (games: Game[]) => ({ games, total: games.length, page: 1, totalPages: 1 });
const summariesOf = (games: GameSummary[]): UserGamesResponse => ({
  games,
  pagination: { total: games.length, limit: 20, offset: 0, hasMore: false },
});
const view = (games: Game[]) => games.map((g) => `${g.id}:${g.boardType}`);
const ids = (games: { id: string }[]) => games.map((g) => g.id);

const flush = () =>
  act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
  });

async function settle<T>(request: Deferred<T>, value: T) {
  await act(async () => {
    request.resolve(value);
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

async function fail<T>(request: Deferred<T>, reason: unknown) {
  await act(async () => {
    request.reject(reason);
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

async function mount(userId = 'u1') {
  const view = renderHook(({ id }) => useLobbyGames(id), { initialProps: { id: userId } });
  await flush();
  return view;
}

let sockets: FakeSocket[];
let stopSession: jest.Mock;
let errorSpy: jest.SpyInstance;
let errorCalls: unknown[][];
let savedToken: string | null;
const sessionToken = (userId: string) => 'test.' + btoa(JSON.stringify({ userId })) + '.signature';

function signInAs(userId: string) {
  if (userId) localStorage.setItem('token', sessionToken(userId));
  else localStorage.removeItem('token');
  return userId;
}

const socket = (index = 0) => {
  const found = sockets[index];
  if (!found) throw new Error(`socket ${index} was not created`);
  return found;
};

beforeEach(() => {
  savedToken = localStorage.getItem('token');
  signInAs('u1');
  sockets = [];
  stopSession = jest.fn();
  errorCalls = [];
  errorSpy = jest.spyOn(console, 'error').mockImplementation((...args: unknown[]) => {
    errorCalls.push(args);
  });
  mockAvailable.mockResolvedValue(listOf([]));
  mockOwn.mockResolvedValue(pageOf([]));
  mockActive.mockResolvedValue(summariesOf([]));
  mockGetGame.mockRejectedValue(new Error('unexpected getGame'));
  // The cast is needed because FakeSocket implements only what the hook uses.
  mockIo.mockImplementation(() => {
    const created = new FakeSocket();
    sockets.push(created);
    return created as unknown as ReturnType<typeof io>;
  });
  mockBind.mockImplementation(() => stopSession);
});

afterEach(() => {
  // console.error calls are recorded in errorCalls by the spy's implementation, not read from
  // errorSpy.mock.calls: tests/setup-core.ts:100-102 registers a global afterEach that calls
  // jest.clearAllMocks(). In a scratch copy of this file with a console.error('planted') call
  // added to a test, the earlier assertion on errorSpy.mock.calls here did not fail.
  // Tests that expect console output assert it and then empty errorCalls.
  try {
    expect(errorCalls).toEqual([]);
  } finally {
    errorSpy.mockRestore();
    if (savedToken === null) localStorage.removeItem('token');
    else localStorage.setItem('token', savedToken);
  }
});

describe('active lobby pages', () => {
  afterEach(() => {
    mockActive.mockReset();
  });

  function page(offset: number, total: number) {
    const limit = offset === 0 ? 20 : 100;
    const games = Array.from({ length: Math.min(limit, total - offset) }, (_, i) =>
      makeSummary('room-' + (offset + i), 'active')
    );
    return { games, pagination: { offset, limit, total, hasMore: offset + limit < total } };
  }

  it('finds older games in order and suppresses stale waiting actions across pages', async () => {
    const first = page(0, 121);
    const second = page(20, 121);
    const last = page(120, 121);
    mockActive
      .mockResolvedValueOnce(first)
      .mockResolvedValueOnce(second)
      .mockResolvedValueOnce(last);
    mockAvailable.mockResolvedValueOnce(listOf([makeGame('room-120'), makeGame('open')]));
    const { result } = await mount();
    expect(ids(result.current.activeGames)).toEqual(
      ids([...first.games, ...second.games, ...last.games])
    );
    expect(ids(result.current.availableGames)).toEqual(['open']);
    expect(result.current.activeIncomplete).toBe(false);
    const signal = mockActive.mock.calls[0][1]?.signal;
    expect(signal).toBeInstanceOf(AbortSignal);
    expect(mockActive.mock.calls.slice(1)).toEqual(
      [20, 120].map((offset) => ['u1', { status: 'active', limit: 100, offset, signal }, 'u1'])
    );
  });

  it.each(['missing row', 'unsafe id', 'unknown status', 'legacy response'])(
    'keeps unconfirmed Resume links on a mixed active page (%s)',
    async (problem) => {
      mockActive.mockResolvedValueOnce(
        summariesOf([makeSummary('old', 'active'), makeSummary('ended', 'active')])
      );
      const { result } = await mount();
      const legacy = problem === 'legacy response';
      let unreadable: unknown = null;
      if (problem === 'unsafe id') unreadable = makeSummary('../old', 'active');
      if (problem === 'unknown status')
        unreadable = { ...makeSummary('old', 'active'), status: 'unknown' };
      const games = [
        makeSummary('fresh', 'active'),
        unreadable as GameSummary,
        makeSummary('ended', 'finished'),
      ];
      mockAvailable.mockResolvedValueOnce(listOf([makeGame('old'), makeGame('open')]));
      mockActive.mockResolvedValueOnce(
        legacy ? ({ games } as UserGamesResponse) : summariesOf(games)
      );
      await act(async () => {
        await result.current.fetchAvailableGames();
      });
      const logs = errorCalls.splice(0);
      expect(ids(result.current.activeGames)).toEqual(['old', 'fresh']);
      expect(result.current.activeIncomplete).toBe(true);
      expect(ids(result.current.availableGames)).toEqual(['open']);
      expect(logs).toEqual([['Invalid rows in active lobby list']]);

      mockActive.mockResolvedValueOnce(summariesOf([]));
      await act(async () => {
        await result.current.fetchAvailableGames();
      });
      expect(result.current.activeGames).toEqual([]);
      expect(result.current.activeIncomplete).toBe(false);
    }
  );

  it('keeps previously confirmed and newly visible links if an older page fails', async () => {
    mockActive.mockResolvedValueOnce(summariesOf([makeSummary('old', 'active')]));
    const { result } = await mount();
    const older = deferred<UserGamesResponse>();
    const first = page(0, 21);
    mockActive.mockResolvedValueOnce(first).mockReturnValueOnce(older.promise);
    act(() => socket().fire('lobby:my_games_changed'));
    await flush();
    expect(ids(result.current.activeGames)).toEqual(expect.arrayContaining(['room-0', 'old']));
    const error = new Error('page two unavailable');
    await fail(older, error);
    expect(errorCalls.splice(0)).toEqual([['Failed to fetch active games:', error]]);
    expect(result.current.activeIncomplete).toBe(true);
    expect(result.current.activeGames).toHaveLength(21);
    mockActive.mockResolvedValueOnce(first).mockResolvedValueOnce(page(20, 21));
    await act(async () => {
      await result.current.fetchAvailableGames();
    });
    expect(ids(result.current.activeGames)).toEqual([...ids(first.games), 'room-20']);
    expect(result.current.activeIncomplete).toBe(false);
  });

  it.each(['offset', 'count', 'total', 'duplicate'])(
    'stops at a shifted or incomplete page (%s) without dropping earlier links',
    async (problem) => {
      const next = page(20, 122);
      if (problem === 'offset') next.pagination.offset = 0;
      if (problem === 'count') next.games.pop();
      if (problem === 'total') next.pagination.total++;
      if (problem === 'duplicate') next.games[0].id = 'room-0';
      mockActive.mockResolvedValueOnce(page(0, 122)).mockResolvedValueOnce(next);
      const { result } = await mount();
      expect(mockActive).toHaveBeenCalledTimes(2);
      expect(result.current.activeIncomplete).toBe(true);
      expect(ids(result.current.activeGames).filter((id) => id === 'room-0')).toHaveLength(1);
      expect(result.current.isRefreshingGames).toBe(false);
    }
  );

  it('uses the original deadline for older pages and keeps the completed lists', async () => {
    jest.useFakeTimers({ doNotFake: ['nextTick', 'queueMicrotask'] });
    try {
      const first = deferred<UserGamesResponse>();
      const late = deferred<UserGamesResponse>();
      mockActive.mockReturnValueOnce(first.promise).mockReturnValueOnce(late.promise);
      mockAvailable.mockResolvedValueOnce(listOf([makeGame('open')]));
      const { result } = renderHook(() => useLobbyGames('u1'));
      await act(async () => {
        jest.advanceTimersByTime(14_000);
        first.resolve(page(0, 121));
      });
      expect(result.current.activeGames).toHaveLength(20);
      expect(result.current.isRefreshingGames).toBe(true);
      await act(async () => {
        jest.advanceTimersByTime(1000);
      });
      expect(errorCalls.splice(0)).toEqual([['Failed to fetch active games:', expect.any(Error)]]);
      expect(mockActive.mock.calls[1][1]?.signal?.aborted).toBe(true);
      expect(result.current.isRefreshingGames).toBe(false);
      expect(result.current.activeIncomplete).toBe(true);
      expect(ids(result.current.availableGames)).toEqual(['open']);
      await act(async () => late.resolve(page(20, 121)));
      expect(result.current.activeGames).toHaveLength(20);
      expect(mockActive).toHaveBeenCalledTimes(2);
      expect(jest.getTimerCount()).toBe(0);
    } finally {
      jest.useRealTimers();
    }
  });

  it('ignores a late continuation after the account changes', async () => {
    const later = deferred<UserGamesResponse>();
    mockActive.mockResolvedValueOnce(page(0, 121)).mockReturnValueOnce(later.promise);
    const { result, rerender } = await mount();
    expect(result.current.activeGames).toHaveLength(20);
    const continuation = mockActive.mock.calls[1][1]?.signal;
    mockActive.mockResolvedValueOnce(summariesOf([makeSummary('mine', 'active')]));
    rerender({ id: signInAs('u2') });
    await flush();
    expect(continuation?.aborted).toBe(true);
    await settle(later, page(20, 121));
    expect(mockActive).toHaveBeenCalledTimes(3);
    expect(ids(result.current.activeGames)).toEqual(['mine']);
  });
});

describe('personal waiting room pages', () => {
  const rooms = Array.from({ length: 21 }, (_, index) =>
    makeGame('private-' + index, { player2Id: 'u1', allowSpectators: false })
  );
  const first = { games: rooms.slice(0, 20), total: 21, page: 1, totalPages: 2 };
  const last = { ...first, games: rooms.slice(20), page: 2 };

  afterEach(() => {
    mockOwn.mockReset();
  });

  it('returns the oldest private seat without fetching public discovery twice', async () => {
    mockOwn.mockResolvedValueOnce(first).mockResolvedValueOnce(last);
    const { result } = await mount();
    expect(ids(result.current.availableGames)).toEqual(ids(rooms));
    expect(result.current.roomsIncomplete).toBe(false);
    expect(mockAvailable).toHaveBeenCalledTimes(1);
    expect(mockOwn.mock.calls[1]).toEqual([
      { status: 'waiting', page: 2, limit: 20, signal: mockOwn.mock.calls[0][0]?.signal },
      'u1',
    ]);
  });

  it('lets a newer cancellation win over a delayed page', async () => {
    const older = deferred<typeof last>();
    mockOwn.mockResolvedValueOnce(first).mockReturnValueOnce(older.promise);
    const { result } = await mount();
    expect(mockOwn).toHaveBeenCalledTimes(2);
    act(() => socket().fire('lobby:game_cancelled', { gameId: 'private-20' }));
    await settle(older, last);
    expect(ids(result.current.availableGames)).toEqual(ids(first.games));
    expect(result.current.roomsIncomplete).toBe(false);
  });

  it.each(['failed', 'repeated', 'shifted'])(
    'keeps the first page if the next is %s',
    async (cause) => {
      mockOwn.mockResolvedValueOnce(first);
      if (cause === 'failed') mockOwn.mockRejectedValueOnce(new Error('lost'));
      else mockOwn.mockResolvedValueOnce(cause === 'repeated' ? first : { ...last, total: 22 });
      const { result } = await mount();
      expect(result.current.roomsIncomplete).toBe(true);
      expect(ids(result.current.availableGames)).toEqual(ids(first.games));
      expect(mockOwn).toHaveBeenCalledTimes(2);
    }
  );
});

describe('seat lookup lifetime', () => {
  beforeEach(() => {
    jest.useFakeTimers({ doNotFake: ['nextTick', 'queueMicrotask'] });
    mockAvailable.mockResolvedValue(listOf([makeGame('A'), makeGame('B')]));
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  async function loaded() {
    const hook = renderHook(({ id }) => useLobbyGames(id), { initialProps: { id: 'u1' } });
    await act(async () => {});
    return hook;
  }

  function start(gameId = 'A') {
    const lookup = deferred<Game>();
    mockGetGame.mockReturnValueOnce(lookup.promise);
    act(() => socket().fire('lobby:game_joined', { gameId, playerCount: 2 }));
    const signal = mockGetGame.mock.lastCall?.[1];
    return { ...lookup, signal };
  }

  it('retires pre-disconnect rooms on timeout and preserves a newly confirmed seat', async () => {
    const { result } = await loaded();
    const late = deferred<ReturnType<typeof listOf>>();
    mockAvailable.mockReturnValueOnce(late.promise);
    await act(async () => {
      socket().fire('connect');
      socket().fire('connect');
    });
    const seat = start('B');
    await act(async () => seat.resolve(makeGame('B', { boardType: 'hex8' })));
    expect([...result.current.checkingSeatIds]).toEqual(['A']);
    await act(async () => {
      jest.advanceTimersByTime(15_000);
    });
    expect(errorCalls.splice(0)).toEqual([['Failed to fetch games:', expect.any(Error)]]);
    expect(result.current.checkingSeatIds.size).toBe(0);
    expect(view(result.current.availableGames)).toEqual(['B:hex8']);
    await act(async () => late.resolve(listOf([makeGame('A')])));
    expect(view(result.current.availableGames)).toEqual(['B:hex8']);
    expect(jest.getTimerCount()).toBe(0);
  });

  it('keeps an invalidated card pending through a newer list and unrelated updates', async () => {
    const { result } = await loaded();
    const stale = start();
    const list = deferred<ReturnType<typeof listOf>>();
    mockAvailable.mockReturnValueOnce(list.promise);
    act(() => {
      void result.current.fetchAvailableGames();
    });
    expect(stale.signal?.aborted).toBe(true);
    const b = start('B');
    await act(async () => {
      b.resolve(makeGame('B', { boardType: 'hex8' }));
      stale.resolve(makeGame('A'));
    });
    expect([...result.current.checkingSeatIds]).toEqual(['A']);
    await act(async () => list.resolve(listOf([makeGame('A')])));
    expect(result.current.checkingSeatIds.size).toBe(0);
    expect(view(result.current.availableGames)).toEqual(['B:hex8', 'A:square8']);
  });

  it('keeps an older list from enabling actions during a newer lookup', async () => {
    const { result } = await loaded();
    const list = deferred<ReturnType<typeof listOf>>();
    mockAvailable.mockReturnValueOnce(list.promise);
    act(() => {
      void result.current.fetchAvailableGames();
    });
    const old = start();
    const current = start();
    await act(async () => {
      list.resolve(listOf([makeGame('A')]));
      old.resolve(makeGame('A'));
    });
    expect([...result.current.checkingSeatIds]).toEqual(['A']);
    await act(async () => current.resolve(makeGame('A', { boardType: 'hex8' })));
    expect(result.current.checkingSeatIds.size).toBe(0);
    expect(view(result.current.availableGames)).toEqual(['A:hex8']);
  });

  it('retires a pending seat when Resume takes over before the lookup finishes', async () => {
    const { result } = await loaded();
    const active = deferred<UserGamesResponse>();
    mockActive.mockReturnValueOnce(active.promise);
    act(() => {
      void result.current.fetchAvailableGames();
    });
    const late = start();
    expect(result.current.checkingSeatIds.has('A')).toBe(true);
    await act(async () => active.resolve(summariesOf([makeSummary('A', 'active')])));
    expect(late.signal?.aborted).toBe(true);
    await act(async () => late.resolve(makeGame('A')));
    expect(result.current.checkingSeatIds.size).toBe(0);
    expect(ids(result.current.availableGames)).toEqual(['B']);
    expect(ids(result.current.activeGames)).toEqual(['A']);
    expect(result.current.roomsIncomplete).toBe(false);
  });

  it('retires only the stale room at the deadline even when reads ignore abort', async () => {
    const { result } = await loaded();
    const late = start();
    await act(async () => {
      jest.advanceTimersByTime(14_999);
    });
    expect([...result.current.checkingSeatIds]).toEqual(['A']);
    expect(ids(result.current.availableGames)).toEqual(['A', 'B']);
    await act(async () => {
      jest.advanceTimersByTime(1);
    });
    expect(ids(result.current.availableGames)).toEqual(['B']);
    expect(late.signal?.aborted).toBe(true);
    expect(result.current.checkingSeatIds.size).toBe(0);
    await act(async () => late.resolve(makeGame('A')));
    expect(ids(result.current.availableGames)).toEqual(['B']);
    expect(mockGetGame).toHaveBeenCalledTimes(1);
    expect(mockAvailable).toHaveBeenCalledTimes(1);
    expect(result.current.roomsIncomplete).toBe(true);
  });

  it('keeps each failed seat lookup incomplete until its own update or a newer list', async () => {
    const { result } = await loaded();
    const older = deferred<ReturnType<typeof listOf>>();
    mockAvailable.mockReturnValueOnce(older.promise);
    act(() => {
      void result.current.fetchAvailableGames();
    });
    const wrong = start();
    const invalid = start('B');
    await act(async () => {
      wrong.resolve(makeGame('another'));
      invalid.resolve(makeGame('B', { maxPlayers: 0 }));
    });
    expect(result.current.roomsIncomplete).toBe(true);
    await act(async () => older.resolve(listOf([makeGame('A'), makeGame('B')])));
    expect(result.current.availableGames).toEqual([]);
    expect(result.current.roomsIncomplete).toBe(true);

    act(() => socket().fire('lobby:game_started', { gameId: 'A' }));
    expect(result.current.roomsIncomplete).toBe(true);
    const retry = start('B');
    await act(async () => retry.resolve(makeGame('B', { boardType: 'hex8' })));
    expect(view(result.current.availableGames)).toEqual(['B:hex8']);
    expect(result.current.roomsIncomplete).toBe(false);
  });

  it('does not turn a failed list into a complete one after a single seat recovers', async () => {
    mockAvailable.mockRejectedValueOnce(new Error('offline'));
    const { result } = await loaded();
    expect(errorCalls.splice(0)).toEqual([['Failed to fetch games:', expect.any(Error)]]);
    const lost = start();
    await act(async () => lost.reject(new Error('unreachable')));
    act(() => socket().fire('lobby:game_cancelled', { gameId: 'A' }));
    expect(result.current.roomsIncomplete).toBe(true);
    await act(async () => result.current.fetchAvailableGames());
    expect(result.current.roomsIncomplete).toBe(false);
  });

  it.each([
    [404, 'GAME_NOT_FOUND', false],
    [404, 'RESOURCE_GAME_NOT_FOUND', false],
    [404, 'RESOURCE_ROUTE_NOT_FOUND', true],
    [503, 'GAME_NOT_FOUND', true],
  ] as const)(
    'distinguishes a missing game from an outage (%s %s)',
    async (status, code, missing) => {
      const { result } = await loaded();
      const seat = start();
      await act(async () => seat.reject({ response: { status, data: { error: { code } } } }));
      expect(ids(result.current.availableGames)).toEqual(['B']);
      expect(result.current.roomsIncomplete).toBe(missing);
    }
  );

  it('only clears the warning for a cancelled seat when the lookup matches the room', async () => {
    const { result } = await loaded();
    const cancelled = { status: 'cancelled' as Game['status'] };
    const wrong = start('A');
    await act(async () => wrong.resolve(makeGame('B', cancelled)));
    expect(ids(result.current.availableGames)).toEqual(['B']);
    expect(result.current.roomsIncomplete).toBe(true);

    const confirmed = start('A');
    await act(async () => confirmed.resolve(makeGame('A', cancelled)));
    expect(ids(result.current.availableGames)).toEqual(['B']);
    expect(result.current.checkingSeatIds.size).toBe(0);
    expect(result.current.roomsIncomplete).toBe(false);
  });

  it('keeps recovery available for an unreadable status until cancellation', async () => {
    const { result } = await loaded();
    const unknown = start();
    await act(async () => unknown.resolve(makeGame('A', { status: 'unknown' as Game['status'] })));
    expect(ids(result.current.availableGames)).toEqual(['B']);
    expect(result.current.roomsIncomplete).toBe(true);
    act(() => socket().fire('lobby:game_cancelled', { gameId: 'A' }));
    expect(result.current.roomsIncomplete).toBe(false);
  });

  it('only cancels the old read for the same room and clears finished timers', async () => {
    const { result } = await loaded();
    const old = start();
    const other = start('B');
    const newer = start();
    expect(old.signal?.aborted).toBe(true);
    expect(other.signal?.aborted).toBe(false);
    expect(newer.signal?.aborted).toBe(false);
    await act(async () => {
      newer.resolve(makeGame('A', { boardType: 'hex8' }));
      other.resolve(makeGame('B'));
      old.reject(new Error('obsolete'));
    });
    expect(jest.getTimerCount()).toBe(0);
    expect(view(result.current.availableGames).sort()).toEqual(['A:hex8', 'B:square8']);
  });

  it.each(['cancel', 'start', 'remove', 'refresh', 'socket refresh', 'switch', 'unmount'])(
    'aborts a pending seat read on %s',
    async (action) => {
      const { result, unmount, rerender } = await loaded();
      const late = start();
      await act(async () => {
        if (action === 'cancel') socket().fire('lobby:game_cancelled', { gameId: 'A' });
        if (action === 'start') socket().fire('lobby:game_started', { gameId: 'A' });
        if (action === 'remove') result.current.removeGame('A');
        if (action === 'refresh') await result.current.fetchAvailableGames();
        if (action === 'socket refresh') socket().fire('lobby:my_games_changed');
        if (action === 'switch') rerender({ id: signInAs('u2') });
        if (action === 'unmount') unmount();
      });
      expect(late.signal?.aborted).toBe(true);
      expect(jest.getTimerCount()).toBe(0);
      const before = view(result.current.availableGames);
      await act(async () => late.resolve(makeGame('A', { boardType: 'hex8' })));
      expect(view(result.current.availableGames)).toEqual(before);
    }
  );
});

describe('useLobbyGames list deadline', () => {
  beforeEach(() => {
    jest.useFakeTimers({ doNotFake: ['nextTick', 'queueMicrotask'] });
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  it.each(['public', 'own', 'active'])('releases other lists when %s stalls', async (stalled) => {
    const late = deferred<never>();
    mockAvailable.mockResolvedValue(listOf([makeGame('P'), makeGame('gone')]));
    mockOwn.mockResolvedValue(pageOf([makeGame('W')]));
    mockActive.mockResolvedValue(summariesOf([makeSummary('A', 'active')]));
    if (stalled === 'public') mockAvailable.mockReturnValueOnce(late.promise);
    if (stalled === 'own') mockOwn.mockReturnValueOnce(late.promise);
    if (stalled === 'active') mockActive.mockReturnValueOnce(late.promise);
    const { result } = renderHook(() => useLobbyGames('u1'));
    await act(async () => {});
    act(() => {
      socket().fire('lobby:game_cancelled', { gameId: 'gone' });
      socket().fire('lobby:game_created', makeGame('live'));
    });
    await act(async () => {
      jest.advanceTimersByTime(15_000);
    });
    const expectedErrors = [...errorCalls];
    errorCalls.length = 0;
    expect(result.current.isLoadingGames).toBe(false);
    expect(result.current.isRefreshingGames).toBe(false);
    expect(result.current.activeIncomplete).toBe(stalled === 'active');
    expect(result.current.roomsIncomplete).toBe(stalled !== 'active');
    const rooms = [
      'live',
      ...(stalled === 'public' ? [] : ['P']),
      ...(stalled === 'own' ? [] : ['W']),
    ];
    expect(ids(result.current.availableGames)).toEqual(rooms);
    expect(ids(result.current.activeGames)).toEqual(stalled === 'active' ? [] : ['A']);
    expect(expectedErrors).toEqual([
      [
        stalled === 'active' ? 'Failed to fetch active games:' : 'Failed to fetch games:',
        expect.any(Error),
      ],
    ]);
    expect(mockAvailable.mock.calls[0]?.[0]?.signal?.aborted).toBe(true);
    await act(async () => {
      late.reject(new Error('too late'));
    });
    expect(ids(result.current.availableGames)).toEqual(rooms);
    expect(jest.getTimerCount()).toBe(0);
  });

  it('retires stale refreshes and cancels on account change and unmount', async () => {
    const late = deferred<{ games: Game[] }>();
    mockAvailable.mockReturnValue(late.promise);
    const { result, rerender, unmount } = renderHook(useLobbyGames, { initialProps: 'u1' });
    const first = mockAvailable.mock.calls[0]?.[0]?.signal;
    const finished = jest.fn();
    act(() => {
      result.current.fetchAvailableGames()?.then(finished);
    });
    expect(first?.aborted).toBe(true);
    const current = mockAvailable.mock.calls[1]?.[0]?.signal;
    rerender(signInAs('u2'));
    await act(async () => {});
    expect(current?.aborted).toBe(true);
    expect(finished).toHaveBeenCalledTimes(1);
    const last = mockAvailable.mock.calls[2]?.[0]?.signal;
    expect(last?.aborted).toBe(false);
    unmount();
    expect(last?.aborted).toBe(true);
    expect(jest.getTimerCount()).toBe(0);
    await act(async () => {
      late.resolve(listOf([makeGame('retired')]));
    });
  });
});

describe('useLobbyGames initial load', () => {
  it('requests the three lists with literal arguments and ends loading', async () => {
    const view = renderHook(() => useLobbyGames('u1'));
    expect(view.result.current.isLoadingGames).toBe(true);
    await flush();

    expect(mockAvailable).toHaveBeenCalledTimes(1);
    const signal = mockAvailable.mock.calls[0]?.[0]?.signal;
    expect(signal instanceof AbortSignal).toBe(true);
    expect(Object.keys(mockAvailable.mock.calls[0]?.[0] ?? {}).sort()).toEqual(['limit', 'signal']);
    expect(mockAvailable.mock.calls[0]?.[0]?.limit).toBe(100);
    expect(mockOwn.mock.calls.map(([p]) => ({ ...p, signal: p?.signal === signal }))).toEqual([
      { status: 'waiting', signal: true },
    ]);
    expect(
      mockActive.mock.calls.map(([id, p]) => [id, { ...p, signal: p?.signal === signal }])
    ).toEqual([['u1', { status: 'active', limit: 20, signal: true }]]);
    expect(view.result.current.isLoadingGames).toBe(false);
  });

  it('tracks the public limit separately from personal seats and socket changes', async () => {
    const games = Array.from({ length: 100 }, (_, i) => makeGame('table-' + i));
    mockAvailable.mockResolvedValueOnce(listOf(games));
    const { result } = await mount();
    expect(result.current.publicLimit).toBe(100);
    act(() => socket().fire('lobby:game_cancelled', { gameId: 'table-0' }));
    expect(result.current.availableGames).toHaveLength(99);
    expect(result.current.publicLimit).toBe(100);
    mockAvailable.mockResolvedValueOnce(listOf(games.slice(1)));
    mockOwn.mockResolvedValueOnce(pageOf([makeGame('mine')]));
    await act(async () => {
      await result.current.fetchAvailableGames();
    });
    expect(result.current.availableGames).toHaveLength(100);
    expect(result.current.publicLimit).toBeNull();
    expect(result.current.roomsIncomplete).toBe(false);
  });

  it('lists public games first, then own rooms, and the own copy wins for a shared id', async () => {
    mockAvailable.mockResolvedValue(listOf([makeGame('A'), makeGame('B')]));
    mockOwn.mockResolvedValue(pageOf([makeGame('B', { boardType: 'hex8' }), makeGame('C')]));
    const { result } = await mount();

    expect(view(result.current.availableGames)).toEqual(['A:square8', 'B:hex8', 'C:square8']);
  });

  it('keeps only active entries in the active list', async () => {
    mockActive.mockResolvedValue(
      summariesOf([
        makeSummary('S1', 'active'),
        makeSummary('S2', 'finished'),
        makeSummary('S3', 'waiting'),
        makeSummary('S4', 'active'),
      ])
    );
    const { result } = await mount();

    expect(ids(result.current.activeGames)).toEqual(['S1', 'S4']);
  });

  it('makes only the public request when there is no user id', async () => {
    mockAvailable.mockResolvedValue(listOf([makeGame('A')]));
    const { result } = await mount('');

    expect(mockAvailable).toHaveBeenCalledTimes(1);
    const signal = mockAvailable.mock.calls[0]?.[0]?.signal;
    expect(signal instanceof AbortSignal).toBe(true);
    expect(Object.keys(mockAvailable.mock.calls[0]?.[0] ?? {}).sort()).toEqual(['limit', 'signal']);
    expect(mockAvailable.mock.calls[0]?.[0]?.limit).toBe(100);
    expect(mockOwn.mock.calls).toEqual([]);
    expect(mockActive.mock.calls).toEqual([]);
    expect(ids(result.current.availableGames)).toEqual(['A']);
    expect(result.current.activeGames).toEqual([]);
    expect(result.current.isLoadingGames).toBe(false);
  });
});

describe('room card metadata', () => {
  const host = { id: 'user', username: 'Drew' };
  function malformed(overrides: Record<string, unknown>) {
    return { ...makeGame('bad'), ...overrides } as Game;
  }

  it.each(['public', 'own'])(
    'filters invalid %s rooms without disturbing their neighbors',
    async (source) => {
      const first = makeGame('first');
      const last = makeGame('last', { maxPlayers: 4, player1: host });
      const bad = [
        ...[undefined, null, {}, '3', 0, 2.5, 99, NaN].map((maxPlayers) => ({ maxPlayers })),
        ...[
          'invalid',
          {},
          { initialTime: {}, increment: 0 },
          { initialTime: NaN, increment: 5 },
          { initialTime: -5, increment: 0 },
          { initialTime: 300, increment: {} },
          { initialTime: 300, increment: NaN },
          { initialTime: 300, increment: -1 },
        ].map((timeControl) => ({ timeControl })),
        { player1: 3 },
        { player1: { ...host, username: {} } },
        { createdAt: { toString: null } },
      ].map((fields, index) => ({ ...malformed(fields), id: 'bad-' + index }));
      const rows = [first, ...bad, last];
      if (source === 'public') mockAvailable.mockResolvedValueOnce(listOf(rows));
      else mockOwn.mockResolvedValueOnce(pageOf(rows));
      const { result } = renderHook(() => useLobbyGames('u1'));
      await act(async () => {});
      expect(ids(result.current.availableGames)).toEqual(['first', 'last']);
      expect(result.current.availableGames[0]).toBe(first);
      expect(result.current.availableGames[1]).toBe(last);
      expect(errorCalls.splice(0)).toEqual([['Invalid rows in ' + source + ' lobby list']]);
    }
  );

  it.each(['short', '123456789', 'abcd/efg', '\ud800', { code: '12345678' }])(
    'omits invalid invitation format %# across lists, announcements and seat changes',
    async (inviteCode) => {
      const room = malformed({ inviteCode, player1: { ...host, rating: 'unknown' } });
      mockAvailable.mockResolvedValueOnce(listOf([room]));
      const { result } = renderHook(() => useLobbyGames('u1'));
      await act(async () => {});
      function check(id: string) {
        const current = result.current.availableGames[0];
        expect(current?.id).toBe(id);
        expect(current?.inviteCode).toBeUndefined();
        expect(current?.player1).toStrictEqual(host);
      }
      check('bad');
      act(() => socket().fire('lobby:game_created', { ...room, id: 'live' }));
      check('live');
      mockGetGame.mockResolvedValueOnce(room);
      await act(async () => socket().fire('lobby:game_joined', { gameId: room.id }));
      check('bad');
      expect(room.inviteCode).toBe(inviteCode);
    }
  );

  it.each([{}, 'high', NaN])(
    'omits unreadable host rating %j on all three paths without mutating the input',
    async (rating) => {
      const room = malformed({ player1: { ...host, rating }, createdAt: '2026-11-30T11:00:00Z' });
      mockAvailable.mockResolvedValueOnce(listOf([room]));
      const { result } = renderHook(() => useLobbyGames('u1'));
      await act(async () => {});
      const displayed = () => result.current.availableGames[0]?.player1;
      expect(displayed()).toStrictEqual(host);
      act(() => socket().fire('lobby:game_created', { ...room, id: 'live' }));
      expect(ids(result.current.availableGames)).toEqual(['live', 'bad']);
      expect(displayed()).toStrictEqual(host);
      mockGetGame.mockResolvedValueOnce(room);
      await act(async () => socket().fire('lobby:game_joined', { gameId: room.id }));
      expect(ids(result.current.availableGames)).toEqual(['bad', 'live']);
      expect(displayed()).toStrictEqual(host);
      expect(room.player1?.rating).toBe(rating);
    }
  );

  it('ignores a bad creation and removes only an invalid seat lookup', async () => {
    mockAvailable.mockResolvedValueOnce(listOf([makeGame('A'), makeGame('B')]));
    const { result } = renderHook(() => useLobbyGames('u1'));
    await act(async () => {});
    act(() =>
      socket().fire(
        'lobby:game_created',
        malformed({ timeControl: { initialTime: 60, increment: {} } })
      )
    );
    expect(ids(result.current.availableGames)).toEqual(['A', 'B']);
    mockGetGame.mockResolvedValueOnce(malformed({ id: 'A', maxPlayers: '2' }));
    await act(async () => socket().fire('lobby:game_joined', { gameId: 'A' }));
    expect(ids(result.current.availableGames)).toEqual(['B']);
  });
  it('preserves valid zero rating and legacy rooms lacking clock or host details', async () => {
    const legacy = malformed({ timeControl: null, player1: null });
    const rated = makeGame('rated', { player1: { ...host, rating: 0 } });
    mockAvailable.mockResolvedValueOnce(listOf([legacy, rated]));
    const { result } = renderHook(() => useLobbyGames('u1'));
    await act(async () => {});
    expect(result.current.availableGames).toEqual([legacy, rated]);
  });
});

describe('useLobbyGames malformed lists', () => {
  function expectListError(source: string) {
    const errors = errorCalls.splice(0);
    expect(errors).toEqual([[expect.stringContaining(source)]]);
  }

  it.each(['public', 'own', 'active'])(
    'isolates a non-array %s list and preserves live changes',
    async (source) => {
      mockActive.mockResolvedValueOnce(summariesOf([makeSummary('prior', 'active')]));
      const { result } = await mount();
      // The transport types cannot represent these malformed API responses.
      const malformed = { games: {} as unknown as Game[] };
      mockAvailable.mockResolvedValueOnce(
        source === 'public' ? malformed : listOf([makeGame('A')])
      );
      mockOwn.mockResolvedValueOnce(pageOf(source === 'own' ? malformed.games : [makeGame('B')]));
      mockActive.mockResolvedValueOnce(
        summariesOf(
          source === 'active'
            ? (malformed.games as unknown as GameSummary[])
            : [makeSummary('C', 'active')]
        )
      );
      await act(async () => {
        const refresh = result.current.fetchAvailableGames();
        socket().fire('lobby:game_created', makeGame('live'));
        await refresh;
      });
      expectListError(source);
      expect(result.current.isLoadingGames).toBe(false);
      expect(ids(result.current.activeGames)).toEqual([source === 'active' ? 'prior' : 'C']);
      expect(ids(result.current.availableGames)).toEqual([
        'live',
        ...(source === 'public' ? [] : ['A']),
        ...(source === 'own' ? [] : ['B']),
      ]);
    }
  );

  it.each(['public', 'own', 'active'])(
    'keeps usable %s rows despite bad neighbors',
    async (source) => {
      const { result } = await mount();
      const invalid = [
        null,
        {},
        { ...makeGame('X'), id: 5 },
        makeGame(' '),
        makeGame('wrong/room'),
        { ...makeGame('Y'), boardType: null },
      ];
      mockAvailable.mockResolvedValueOnce(
        listOf([...(source === 'public' ? (invalid as unknown as Game[]) : []), makeGame('A')])
      );
      mockOwn.mockResolvedValueOnce(
        pageOf([...(source === 'own' ? (invalid as unknown as Game[]) : []), makeGame('B')])
      );
      mockActive.mockResolvedValueOnce(
        summariesOf([
          ...(source === 'active' ? (invalid as unknown as GameSummary[]) : []),
          makeSummary('C', 'active'),
        ])
      );
      await act(async () => {
        await result.current.fetchAvailableGames();
      });
      expectListError(source);
      expect(ids(result.current.availableGames)).toEqual(['A', 'B']);
      expect(ids(result.current.activeGames)).toEqual(['C']);
    }
  );

  describe('active resume metadata', () => {
    it('keeps the link and replaces unreadable counts without changing the API rows', async () => {
      const healthy = makeSummary('healthy', 'active');
      const damaged = [
        { value: 1 },
        [2],
        true,
        '2',
        -1,
        0.5,
        NaN,
        Infinity,
        Number.MAX_SAFE_INTEGER + 1,
      ].map((value, i) =>
        Object.freeze({ ...healthy, id: 'other' + i, playerCount: value, moveCount: value })
      );
      mockActive.mockResolvedValueOnce(
        summariesOf([...(damaged as unknown as GameSummary[]), healthy])
      );
      const { result } = renderHook(() => useLobbyGames('u1'));
      await act(async () => {});
      expect(result.current.activeGames).toEqual([
        ...damaged.map((row) => ({ ...row, playerCount: '?', moveCount: '?' })),
        healthy,
      ]);
    });

    it('distinguishes missing seats from zero moves and accepts older timestamps', async () => {
      const game = makeSummary('initial', 'active');
      const rows = [0, new Date(0), game.createdAt].map((createdAt, i) => ({
        ...game,
        id: 'old' + i,
        createdAt,
        playerCount: [undefined, 0, 3][i],
      }));
      const full = { ...game, maxPlayers: 4, playerCount: 4, moveCount: 40 };
      mockActive.mockResolvedValueOnce(summariesOf([...(rows as unknown as GameSummary[]), full]));
      const { result } = renderHook(() => useLobbyGames('u1'));
      await act(async () => {});
      expect(result.current.activeGames).toEqual([
        ...rows.map((row) => ({ ...row, playerCount: '?' })),
        full,
      ]);
    });

    it('keeps prior links on an unreadable date batch, accepts good neighbors and respects a real empty list', async () => {
      const previous = makeSummary('previous', 'active');
      const healthy = makeSummary('current', 'active');
      const invalid = [
        null,
        false,
        [],
        { toString: null },
        'not a date',
        new Date(NaN),
        Number.MAX_VALUE,
      ].map((createdAt, i) => ({
        ...previous,
        id: 'invalid' + i,
        createdAt,
      })) as unknown as GameSummary[];
      mockActive.mockResolvedValueOnce(summariesOf([previous]));
      const { result } = renderHook(() => useLobbyGames('u1'));
      await act(async () => {});
      for (const [batch, expected] of [
        [invalid, [previous]],
        [invalid.concat(healthy), [healthy]],
        [[], []],
      ] as const) {
        mockActive.mockResolvedValueOnce(summariesOf([...batch]));
        await act(async () => {
          await result.current.fetchAvailableGames();
        });
        if (batch.length) expectListError('active');
        expect(result.current.activeGames).toEqual(expected);
      }
    });
  });

  it.each([undefined, null])('retains the active list for an absent body (%s)', async (body) => {
    mockActive.mockResolvedValueOnce(summariesOf([makeSummary('previous', 'active')]));
    const { result } = await mount();
    mockActive.mockResolvedValueOnce(body as unknown as UserGamesResponse);
    mockAvailable.mockResolvedValueOnce(listOf([makeGame('A')]));
    await act(async () => {
      await result.current.fetchAvailableGames();
    });
    expectListError('active');
    expect(ids(result.current.availableGames)).toEqual(['A']);
    expect(ids(result.current.activeGames)).toEqual(['previous']);
  });
});

describe('useLobbyGames a request fails alone', () => {
  it('logs a failed public request, still fills own and active lists, and ends loading', async () => {
    const reason = new Error('public down');
    mockAvailable.mockRejectedValue(reason);
    mockOwn.mockResolvedValue(pageOf([makeGame('C')]));
    mockActive.mockResolvedValue(summariesOf([makeSummary('S1', 'active')]));
    const { result } = await mount();

    expect(errorCalls).toEqual([['Failed to fetch games:', reason]]);
    errorCalls.length = 0;
    expect(ids(result.current.availableGames)).toEqual(['C']);
    expect(ids(result.current.activeGames)).toEqual(['S1']);
    expect(result.current.isLoadingGames).toBe(false);
  });

  it('logs a failed own-rooms request, still fills public and active lists, and ends loading', async () => {
    const reason = new Error('own down');
    mockAvailable.mockResolvedValue(listOf([makeGame('A')]));
    mockOwn.mockRejectedValue(reason);
    mockActive.mockResolvedValue(summariesOf([makeSummary('S1', 'active')]));
    const { result } = await mount();

    expect(errorCalls).toEqual([['Failed to fetch games:', reason]]);
    errorCalls.length = 0;
    expect(ids(result.current.availableGames)).toEqual(['A']);
    expect(ids(result.current.activeGames)).toEqual(['S1']);
    expect(result.current.isLoadingGames).toBe(false);
  });

  it('logs a failed active-games request on the first load, still fills the rooms, and ends loading', async () => {
    const reason = new Error('active down');
    mockAvailable.mockResolvedValue(listOf([makeGame('A')]));
    mockOwn.mockResolvedValue(pageOf([makeGame('C')]));
    mockActive.mockRejectedValue(reason);
    const { result } = await mount();

    expect(errorCalls).toEqual([['Failed to fetch active games:', reason]]);
    errorCalls.length = 0;
    expect(ids(result.current.availableGames)).toEqual(['A', 'C']);
    expect(result.current.activeGames).toEqual([]);
    expect(result.current.isLoadingGames).toBe(false);
  });

  it('keeps the previous active games when a later active-games request fails', async () => {
    mockActive.mockResolvedValue(summariesOf([makeSummary('S1', 'active')]));
    const { result } = await mount();
    expect(ids(result.current.activeGames)).toEqual(['S1']);

    const reason = new Error('active down');
    mockActive.mockRejectedValue(reason);
    mockAvailable.mockResolvedValue(listOf([makeGame('A')]));
    await act(async () => {
      await result.current.fetchAvailableGames();
    });

    expect(errorCalls).toEqual([['Failed to fetch active games:', reason]]);
    errorCalls.length = 0;
    expect(ids(result.current.activeGames)).toEqual(['S1']);
    expect(ids(result.current.availableGames)).toEqual(['A']);
  });

  // NOTE(owner): src/client/hooks/useLobbyGames.ts:65-68 builds the new list from the
  // fetched games plus only those previous entries that a live event changed. This
  // test shows that a failed public request on a later refresh drops the previously
  // listed public game 'A' while the own room 'C' stays. Whether that is intended
  // is not established.
  it('drops previously listed public games when a later public request fails', async () => {
    mockAvailable.mockResolvedValue(listOf([makeGame('A')]));
    mockOwn.mockResolvedValue(pageOf([makeGame('C')]));
    const { result } = await mount();
    expect(ids(result.current.availableGames)).toEqual(['A', 'C']);

    const reason = new Error('public down');
    mockAvailable.mockRejectedValue(reason);
    await act(async () => {
      await result.current.fetchAvailableGames();
    });

    expect(errorCalls).toEqual([['Failed to fetch games:', reason]]);
    errorCalls.length = 0;
    expect(ids(result.current.availableGames)).toEqual(['C']);
  });
});

describe('optional lobby updates', () => {
  const unavailable = () => {
    throw new Error('synthetic private detail');
  };
  function expectWarning() {
    expect(errorCalls).toEqual([['Lobby socket error:', 'Live updates unavailable']]);
    errorCalls.length = 0;
  }
  beforeEach(() => {
    mockAvailable.mockResolvedValue(listOf([makeGame('public')]));
    mockOwn.mockResolvedValue(pageOf([makeGame('own')]));
    mockActive.mockResolvedValue(summariesOf([makeSummary('playing', 'active')]));
  });

  it.each(['storage', 'socket', 'session', 'registration', 'subscribe'])(
    'retains lists, refresh and cleanup after %s fails',
    async (phase) => {
      const storage = jest.spyOn(Storage.prototype, 'getItem');
      try {
        if (phase === 'storage') storage.mockImplementation(unavailable);
        if (phase === 'socket') mockIo.mockImplementationOnce(unavailable);
        if (phase === 'session') mockBind.mockImplementationOnce(unavailable);
        if (phase === 'registration')
          mockIo.mockImplementationOnce(() => {
            const partial = new FakeSocket();
            sockets.push(partial);
            const register = partial.on.getMockImplementation();
            partial.on.mockImplementation((name, handler) => {
              if (name === 'lobby:game_started') return unavailable();
              return register?.(name, handler) ?? partial;
            });
            return partial as unknown as ReturnType<typeof io>;
          });
        const { result, unmount } = renderHook(() => useLobbyGames('u1'));
        if (phase === 'subscribe') {
          socket().emit.mockImplementationOnce(unavailable);
          act(() => socket().fire('connect'));
        }
        await act(async () => {});
        expectWarning();
        expect(result.current.updatesPaused).toBe(true);
        expect(result.current.isLoadingGames).toBe(false);
        expect(ids(result.current.availableGames)).toEqual(['public', 'own']);
        expect(ids(result.current.activeGames)).toEqual(['playing']);
        if (phase === 'storage') expect(mockIo).not.toHaveBeenCalled();
        if (phase === 'session' || phase === 'registration' || phase === 'subscribe') {
          const retired = socket();
          expect(retired.disconnect).toHaveBeenCalledTimes(1);
          for (const [event, handler] of retired.handlers)
            expect(retired.off).toHaveBeenCalledWith(event, handler);
          if (phase !== 'session') expect(stopSession).toHaveBeenCalledTimes(1);
          act(() => {
            retired.handlers.get('connect')?.();
            retired.handlers.get('lobby:game_created')?.(makeGame('late'));
            retired.handlers.get('lobby:game_joined')?.({ gameId: 'late' });
            retired.handlers.get('lobby:my_games_changed')?.();
          });
          expect(mockAvailable).toHaveBeenCalledTimes(1);
          expect(mockGetGame).not.toHaveBeenCalled();
          expect(ids(result.current.availableGames)).toEqual(['public', 'own']);
        }

        mockAvailable.mockResolvedValueOnce(listOf([makeGame('fresh')]));
        await act(async () => {
          await result.current.fetchAvailableGames();
        });
        expect(ids(result.current.availableGames)).toEqual(['fresh', 'own']);
        expect(result.current.updatesPaused).toBe(true);
        mockAvailable.mockReturnValueOnce(new Promise(() => {}));
        let pending: Promise<void> | undefined;
        act(() => {
          pending = result.current.fetchAvailableGames();
        });
        expect(result.current.isRefreshingGames).toBe(true);
        const signal = mockAvailable.mock.lastCall?.[0]?.signal;
        expect(signal?.aborted).toBe(false);
        unmount();
        expect(signal?.aborted).toBe(true);
        await pending;
        if (sockets.length) expect(socket().disconnect).toHaveBeenCalledTimes(1);
        expect(result.current.fetchAvailableGames()).toBeUndefined();
      } finally {
        storage.mockRestore();
      }
    }
  );

  it.each(['session', 'unsubscribe', 'listener', 'disconnect'])(
    'finishes teardown on a %s exception',
    async (phase) => {
      const { unmount } = renderHook(() => useLobbyGames('u1'));
      await act(async () => {});
      const old = socket();
      if (phase === 'session') stopSession.mockImplementationOnce(unavailable);
      if (phase === 'unsubscribe') old.emit.mockImplementationOnce(unavailable);
      if (phase === 'listener') old.off.mockImplementationOnce(unavailable);
      if (phase === 'disconnect') old.disconnect.mockImplementationOnce(unavailable);
      expect(unmount).not.toThrow();
      expectWarning();
      expect(old.off).toHaveBeenCalledTimes(7);
      expect(stopSession).toHaveBeenCalledTimes(1);
      expect(old.disconnect).toHaveBeenCalledTimes(1);
    }
  );
});

describe('first lobby subscription', () => {
  const waiting = makeGame('mine', { player1Id: 'u1', allowSpectators: false });

  it.each(['start', 'cancellation', 'still waiting'])(
    'checks a first seat read that finishes after subscribe (%s)',
    async (outcome) => {
      const before = deferred<ReturnType<typeof pageOf>>();
      mockOwn.mockReturnValueOnce(before.promise);
      const { result } = await mount();
      await act(async () => socket().fire('connect'));
      expect(mockOwn).toHaveBeenCalledTimes(1);
      if (outcome === 'start')
        mockActive.mockResolvedValueOnce(summariesOf([makeSummary(waiting.id, 'active')]));
      if (outcome === 'still waiting') mockOwn.mockResolvedValueOnce(pageOf([waiting]));
      await settle(before, pageOf([waiting]));
      expect(mockOwn).toHaveBeenCalledTimes(2);
      expect(mockActive).toHaveBeenCalledTimes(2);
      expect(ids(result.current.activeGames)).toEqual(outcome === 'start' ? ['mine'] : []);
      expect(ids(result.current.availableGames)).toEqual(
        outcome === 'still waiting' ? ['mine'] : []
      );
      expect(result.current.checkingSeatIds.size).toBe(0);
      expect(result.current.isRefreshingGames).toBe(false);
    }
  );

  it.each(['empty', 'discovery'])(
    'avoids a second initial read for %s with no waiting seat',
    async (mode) => {
      if (mode === 'discovery')
        mockAvailable.mockResolvedValueOnce(listOf([makeGame('other', { player1Id: 'host' })]));
      await mount();
      await act(async () => socket().fire('connect'));
      expect(mockAvailable).toHaveBeenCalledTimes(1);
      expect(mockOwn).toHaveBeenCalledTimes(1);
      expect(mockActive).toHaveBeenCalledTimes(1);
    }
  );

  it('leaves a newer cancellation in control while an initial response is pending', async () => {
    const before = deferred<ReturnType<typeof pageOf>>();
    mockOwn.mockReturnValueOnce(before.promise);
    const { result } = await mount();
    act(() => {
      socket().fire('connect');
      socket().fire('lobby:game_cancelled', { gameId: waiting.id });
    });
    await settle(before, pageOf([waiting]));
    expect(mockOwn).toHaveBeenCalledTimes(1);
    expect(result.current.availableGames).toEqual([]);
  });
});

describe('first Resume check', () => {
  const live = makeSummary('playing', 'active');
  const connect = () => socket().fire('connect');

  afterEach(() => {
    mockActive.mockReset();
  });

  it.each(['list', 'active only'])('checks a late %s read once after subscribe', async (source) => {
    const before = deferred<UserGamesResponse>();
    if (source === 'list') mockActive.mockReturnValueOnce(before.promise);
    const { result } = await mount();
    if (source === 'active only') {
      mockActive.mockReturnValueOnce(before.promise);
      act(() => {
        result.current.refreshActiveGames();
      });
    }
    const reads = mockActive.mock.calls.length;
    await act(async () => connect());
    expect(mockActive).toHaveBeenCalledTimes(reads);
    await settle(before, summariesOf([live]));
    expect(result.current.activeGames).toEqual([]);
    expect(result.current.isCheckingActive).toBe(false);
    expect(mockActive).toHaveBeenCalledTimes(reads + 1);
    expect(mockOwn).toHaveBeenCalledTimes(1);
    expect(mockAvailable).toHaveBeenCalledTimes(1);
  });

  it('retains Resume with a warning when the confirmation fails', async () => {
    mockActive.mockResolvedValueOnce(summariesOf([live]));
    const { result } = await mount();
    const reason = new Error('lost connection');
    mockActive.mockRejectedValueOnce(reason);
    await act(async () => connect());
    expect(errorCalls.splice(0)).toEqual([['Failed to fetch active games:', reason]]);
    expect(ids(result.current.activeGames)).toEqual(['playing']);
    expect(result.current.activeIncomplete).toBe(true);
    expect(mockActive).toHaveBeenCalledTimes(2);
  });

  it('shares the full refresh for a waiting seat that arrives after subscribe', async () => {
    const before = deferred<ReturnType<typeof pageOf>>();
    mockOwn.mockReturnValueOnce(before.promise);
    mockActive.mockResolvedValueOnce(summariesOf([live]));
    const { result } = await mount();
    await act(async () => connect());
    await settle(before, pageOf([makeGame('mine', { player1Id: 'u1' })]));
    expect(result.current.activeGames).toEqual([]);
    expect(mockOwn).toHaveBeenCalledTimes(2);
    expect(mockActive).toHaveBeenCalledTimes(2);
  });

  it('coalesces a public cancellation while an initial read is pending', async () => {
    const before = deferred<UserGamesResponse>();
    mockActive.mockReturnValueOnce(before.promise);
    const { result } = await mount();
    act(() => {
      connect();
      socket().fire('lobby:game_cancelled', { gameId: live.id });
    });
    await settle(before, summariesOf([live]));
    expect(result.current.activeGames).toEqual([]);
    expect(mockActive).toHaveBeenCalledTimes(2);
  });

  it('leaves a newer personal check alone when discovery finishes late', async () => {
    const before = deferred<ReturnType<typeof listOf>>();
    mockAvailable.mockReturnValueOnce(before.promise);
    const { result } = await mount();
    await act(async () => connect());
    mockActive.mockResolvedValueOnce(summariesOf([live]));
    await act(async () => {
      result.current.refreshActiveGames();
    });
    await settle(before, listOf([]));
    expect(ids(result.current.activeGames)).toEqual(['playing']);
    expect(mockActive).toHaveBeenCalledTimes(2);
  });
});

describe('useLobbyGames socket connection', () => {
  it('creates no socket without a token', async () => {
    localStorage.removeItem('token');
    const { result } = await mount();

    expect(result.current.updatesPaused).toBe(true);
    expect(mockIo.mock.calls).toEqual([]);
    expect(mockBind.mock.calls).toEqual([]);
  });

  it('creates one socket with the base URL, transports and the token', async () => {
    await mount();

    expect(mockIo.mock.calls).toEqual([
      [
        'http://lobby.test',
        { transports: ['websocket', 'polling'], auth: { token: sessionToken('u1') } },
      ],
    ]);
    expect(mockBind).toHaveBeenCalledTimes(1);
    expect(mockBind.mock.calls[0]?.[0]).toBe(socket());
  });

  it('logs a startup failure and refreshes only after the first successful subscription', async () => {
    const { result } = await mount();
    const fail = mockBind.mock.calls[0]?.[1];
    const reason = new Error('session lost');
    act(() => fail?.(reason));

    expect(errorCalls).toEqual([['Lobby socket error:', reason]]);
    errorCalls.length = 0;
    expect(result.current.updatesPaused).toBe(true);
    expect(mockAvailable).toHaveBeenCalledTimes(1);
    mockAvailable.mockResolvedValueOnce(listOf([makeGame('new')]));
    await act(async () => socket().fire('connect'));
    expect(result.current.updatesPaused).toBe(false);
    expect(ids(result.current.availableGames)).toEqual(['new']);
    expect(mockAvailable).toHaveBeenCalledTimes(2);
  });

  it('retires a slow initial list when several startup attempts precede subscription', async () => {
    const older = deferred<UserGamesResponse>();
    mockActive.mockReturnValueOnce(older.promise);
    const { result } = await mount();
    const retry = mockBind.mock.calls[0]?.[2];
    act(() => {
      retry?.();
      retry?.();
    });
    expect(mockActive).toHaveBeenCalledTimes(1);
    mockActive.mockResolvedValueOnce(summariesOf([makeSummary('new', 'active')]));
    await act(async () => socket().fire('connect'));
    expect(mockActive).toHaveBeenCalledTimes(2);
    expect(mockActive.mock.calls[0]?.[1]?.signal?.aborted).toBe(true);
    await settle(older, summariesOf([makeSummary('stale', 'active')]));
    expect(ids(result.current.activeGames)).toEqual(['new']);
    expect(result.current.activeIncomplete).toBe(false);
    expect(result.current.updatesPaused).toBe(false);
  });

  it('subscribes on connect without an extra refresh the first time', async () => {
    await mount();
    expect(mockAvailable).toHaveBeenCalledTimes(1);

    await act(async () => socket().fire('connect'));

    expect(socket().emit.mock.calls).toEqual([['lobby:subscribe']]);
    expect(mockAvailable).toHaveBeenCalledTimes(1);
  });

  it('keeps stale seats paused through a superseding personal read but accepts new socket seats', async () => {
    mockAvailable.mockResolvedValueOnce(listOf([makeGame('A'), makeGame('B')]));
    mockOwn.mockResolvedValueOnce(pageOf([makeGame('C', { allowSpectators: false })]));
    const { result } = await mount();
    const old = deferred<ReturnType<typeof listOf>>();
    const next = deferred<ReturnType<typeof listOf>>();
    mockAvailable.mockReturnValueOnce(old.promise).mockReturnValueOnce(next.promise);
    await act(async () => {
      socket().fire('connect');
      socket().fire('connect');
    });
    expect([...result.current.checkingSeatIds].sort()).toEqual(['A', 'B', 'C']);
    act(() => socket().fire('lobby:my_games_changed'));
    await settle(old, listOf([makeGame('A')]));
    expect([...result.current.checkingSeatIds].sort()).toEqual(['A', 'B', 'C']);
    mockGetGame.mockResolvedValueOnce(makeGame('B', { boardType: 'hex8' }));
    await act(async () => {
      socket().fire('lobby:game_created', makeGame('D'));
      socket().fire('lobby:game_joined', { gameId: 'B', playerCount: 2 });
    });
    expect([...result.current.checkingSeatIds].sort()).toEqual(['A', 'C']);
    await settle(next, listOf([makeGame('B')]));
    expect(result.current.checkingSeatIds.size).toBe(0);
    expect(view(result.current.availableGames)).toEqual(['B:hex8', 'D:square8']);
  });

  it('checks a public start once more if an older personal read missed it', async () => {
    const mine = makeGame('A', { player1Id: 'u1' });
    mockOwn.mockResolvedValue(pageOf([mine]));
    const { result } = await mount();
    const old = deferred<UserGamesResponse>();
    mockActive
      .mockReturnValueOnce(old.promise)
      .mockResolvedValueOnce(summariesOf([makeSummary('A', 'active')]));
    act(() => {
      socket().fire('lobby:my_games_changed');
      socket().fire('lobby:game_started', { gameId: 'A' });
      socket().fire('lobby:game_started', { gameId: 'A' });
    });
    expect(result.current.availableGames).toEqual([]);
    expect(mockActive).toHaveBeenCalledTimes(2);
    await settle(old, summariesOf([]));
    expect(ids(result.current.activeGames)).toEqual(['A']);
    expect(result.current.availableGames).toEqual([]);
    expect(mockActive).toHaveBeenCalledTimes(3);
    expect(mockOwn).toHaveBeenCalledTimes(2);
    expect(mockAvailable).toHaveBeenCalledTimes(2);
  });

  it('only checks a public start for a seat the viewer still holds', async () => {
    const mine = makeGame('A', { player2Id: 'u1' });
    mockOwn.mockResolvedValueOnce(pageOf([mine]));
    mockAvailable.mockResolvedValue(listOf([makeGame('B')]));
    const { result } = await mount();
    mockGetGame.mockResolvedValueOnce(makeGame('A', { player2Id: 'other' }));
    await act(async () => socket().fire('lobby:game_joined', { gameId: 'A' }));
    act(() => {
      socket().fire('lobby:game_started', { gameId: 'A' });
      socket().fire('lobby:game_started', { gameId: 'B' });
      socket().fire('lobby:game_started', { gameId: 'unrelated' });
    });
    expect(mockActive).toHaveBeenCalledTimes(1);
    act(() => socket().fire('lobby:game_created', mine));
    await act(async () => socket().fire('lobby:game_started', { gameId: 'A' }));
    expect(mockActive).toHaveBeenCalledTimes(2);
    // A public message alone cannot create a private Resume.
    expect(result.current.activeGames).toEqual([]);
  });

  it('ignores a pending public start confirmation after switching accounts', async () => {
    mockOwn.mockResolvedValueOnce(pageOf([makeGame('A', { player2Id: 'u1' })]));
    const { result, rerender } = await mount();
    const response = deferred<UserGamesResponse>();
    mockActive.mockReturnValueOnce(response.promise);
    act(() => socket().fire('lobby:game_started', { gameId: 'A' }));
    expect(mockActive).toHaveBeenCalledTimes(2);
    const signal = mockActive.mock.lastCall?.[1]?.signal;
    rerender({ id: signInAs('u2') });
    await flush();
    expect(signal?.aborted).toBe(true);
    await settle(response, summariesOf([makeSummary('A', 'active')]));
    expect(result.current.activeGames).toEqual([]);
    expect(mockActive).toHaveBeenCalledTimes(3);
  });

  it('recognizes a public start before the initial waiting list reveals the seat', async () => {
    const old = deferred<ReturnType<typeof pageOf>>();
    mockOwn.mockReturnValueOnce(old.promise);
    const { result } = await mount();
    mockActive.mockResolvedValue(summariesOf([makeSummary('A', 'active')]));
    act(() => socket().fire('lobby:game_started', { gameId: 'A' }));
    expect(mockActive).toHaveBeenCalledTimes(1);
    await settle(old, pageOf([makeGame('A', { player1Id: 'u1' })]));
    expect(ids(result.current.activeGames)).toEqual(['A']);
    expect(result.current.availableGames).toEqual([]);
    expect(mockActive).toHaveBeenCalledTimes(2);
  });

  it('recovers a public start after a failed seat lookup, without reopening the waiting card', async () => {
    mockOwn.mockResolvedValueOnce(pageOf([makeGame('A', { player1Id: 'u1' })]));
    const { result } = await mount();
    mockGetGame.mockRejectedValueOnce(new Error('offline'));
    await act(async () => socket().fire('lobby:game_joined', { gameId: 'A' }));
    expect(result.current.availableGames).toEqual([]);
    expect(result.current.roomsIncomplete).toBe(true);
    mockActive.mockResolvedValue(summariesOf([makeSummary('A', 'active')]));
    await act(async () => socket().fire('lobby:game_started', { gameId: 'A' }));
    expect(ids(result.current.activeGames)).toEqual(['A']);
    expect(result.current.roomsIncomplete).toBe(false);
    expect(mockActive).toHaveBeenCalledTimes(2);
  });

  it('checks only the viewing player’s public start from a newly learned active seat', async () => {
    const { result } = await mount();
    mockGetGame.mockResolvedValueOnce(makeGame('B', { status: 'active', player2Id: 'another' }));
    await act(async () => socket().fire('lobby:game_joined', { gameId: 'B' }));
    expect(mockActive).toHaveBeenCalledTimes(1);
    mockActive.mockResolvedValue(summariesOf([makeSummary('A', 'active')]));
    mockGetGame.mockResolvedValueOnce(makeGame('A', { status: 'active', player2Id: 'u1' }));
    await act(async () => socket().fire('lobby:game_joined', { gameId: 'A' }));
    expect(ids(result.current.activeGames)).toEqual(['A']);
    expect(mockActive).toHaveBeenCalledTimes(2);
  });

  it('keeps Resume when a slow seat read and waiting list straddle the public start', async () => {
    mockOwn.mockResolvedValueOnce(pageOf([makeGame('A', { player1Id: 'u1' })]));
    const { result } = await mount();
    const seat = deferred<Game>();
    const own = deferred<ReturnType<typeof pageOf>>();
    mockGetGame.mockReturnValueOnce(seat.promise);
    mockOwn.mockReturnValueOnce(own.promise);
    mockActive.mockResolvedValueOnce(summariesOf([makeSummary('A', 'active')]));
    // joinGame broadcasts a seat change, GameSession notifies the players
    // after starting, then joinGame announces the public start.
    await act(async () => {
      socket().fire('lobby:game_joined', { gameId: 'A', playerCount: 2 });
      socket().fire('lobby:my_games_changed');
      socket().fire('lobby:game_started', { gameId: 'A' });
    });
    expect(ids(result.current.activeGames)).toEqual(['A']);
    expect(result.current.availableGames).toEqual([]);
    await settle(seat, makeGame('A'));
    await settle(own, pageOf([makeGame('A')]));
    expect(ids(result.current.activeGames)).toEqual(['A']);
    expect(result.current.availableGames).toEqual([]);
    expect(result.current.checkingSeatIds.size).toBe(0);
    expect(mockActive).toHaveBeenCalledTimes(2);
  });

  it('subscribes and refreshes again on a reconnect', async () => {
    await mount();
    await act(async () => socket().fire('connect'));
    mockAvailable.mockResolvedValue(listOf([makeGame('R')]));
    await act(async () => socket().fire('connect'));
    await flush();

    expect(socket().emit.mock.calls).toEqual([['lobby:subscribe'], ['lobby:subscribe']]);
    expect(mockAvailable).toHaveBeenCalledTimes(2);
  });
});

describe('useLobbyGames live events', () => {
  async function loaded() {
    mockAvailable.mockResolvedValue(listOf([makeGame('A'), makeGame('B')]));
    const mounted = await mount();
    expect(ids(mounted.result.current.availableGames)).toEqual(['A', 'B']);
    return mounted;
  }

  describe('live room validity', () => {
    it.each([
      null,
      makeGame(' '),
      { ...makeGame('B'), id: 5 },
      makeGame('wrong/room'),
      { ...makeGame('B'), boardType: 'constructor' },
      { ...makeGame('new'), boardType: 'unknown' },
    ])(
      'ignores a malformed creation and accepts a later valid event (case %#)',
      async (payload) => {
        const { result } = await loaded();
        act(() => socket().fire('lobby:game_created', payload));
        expect(view(result.current.availableGames)).toEqual(['A:square8', 'B:square8']);
        act(() => socket().fire('lobby:game_created', makeGame('C', { boardType: 'hex8' })));
        expect(view(result.current.availableGames)).toEqual(['C:hex8', 'A:square8', 'B:square8']);
      }
    );

    it.each(['game_joined', 'game_started', 'game_cancelled'])(
      'ignores %s without a usable room ID',
      async (event) => {
        const { result } = await loaded();
        const before = result.current.availableGames;
        for (const payload of [
          {},
          { gameId: 7 },
          { gameId: '  ' },
          { gameId: 'room?other' },
          null,
          undefined,
        ]) {
          await act(async () => socket().fire('lobby:' + event, payload));
          expect(mockGetGame).not.toHaveBeenCalled();
          expect(result.current.availableGames).toBe(before);
        }
      }
    );

    it('retires a seat after a matching lookup with an unknown board', async () => {
      const { result } = await loaded();
      mockGetGame.mockResolvedValueOnce({
        ...makeGame('B'),
        boardType: 'unknown',
      } as unknown as Game);
      await act(async () => socket().fire('lobby:game_joined', { gameId: 'B', playerCount: 2 }));
      expect(ids(result.current.availableGames)).toEqual(['A']);
    });

    it('ignores a malformed creation without retiring a valid in-flight seat read', async () => {
      const { result } = await loaded();
      const pending = deferred<Game>();
      mockGetGame.mockReturnValueOnce(pending.promise);
      act(() => {
        socket().fire('lobby:game_joined', { gameId: 'B', playerCount: 2 });
        socket().fire('lobby:game_created', { ...makeGame('B'), boardType: null });
      });
      expect(mockGetGame.mock.calls[0]?.[1]?.aborted).toBe(false);
      await settle(pending, makeGame('B', { boardType: 'hex8' }));
      expect(view(result.current.availableGames)).toEqual(['B:hex8', 'A:square8']);
    });
  });

  it('adds a created waiting game at the front', async () => {
    const { result } = await loaded();
    act(() => socket().fire('lobby:game_created', makeGame('N')));

    expect(ids(result.current.availableGames)).toEqual(['N', 'A', 'B']);
  });

  it('replaces an existing entry with a created game of the same id and moves it to the front', async () => {
    const { result } = await loaded();
    act(() => socket().fire('lobby:game_created', makeGame('B', { boardType: 'hex8' })));

    expect(view(result.current.availableGames)).toEqual(['B:hex8', 'A:square8']);
  });

  it('removes an existing entry when its created game is no longer waiting', async () => {
    const { result } = await loaded();
    act(() => socket().fire('lobby:game_created', makeGame('B', { status: 'active' })));

    expect(ids(result.current.availableGames)).toEqual(['A']);
  });

  it('does not add a created game that is not waiting', async () => {
    const { result } = await loaded();
    act(() => socket().fire('lobby:game_created', makeGame('N', { status: 'active' })));

    expect(ids(result.current.availableGames)).toEqual(['A', 'B']);
  });

  it('removes a started game by id', async () => {
    const { result } = await loaded();
    act(() =>
      socket().fire('lobby:game_started', {
        gameId: 'A',
        status: 'active',
        startedAt: undefined,
        playerCount: 2,
      })
    );

    expect(ids(result.current.availableGames)).toEqual(['B']);
  });

  it('removes a cancelled game by id', async () => {
    const { result } = await loaded();
    act(() => socket().fire('lobby:game_cancelled', { gameId: 'B' }));

    expect(ids(result.current.availableGames)).toEqual(['A']);
  });

  it('refreshes the lists when the player own games change', async () => {
    const { result } = await loaded();
    mockAvailable.mockResolvedValue(listOf([makeGame('Z')]));
    await act(async () => socket().fire('lobby:my_games_changed'));
    await flush();

    expect(mockAvailable).toHaveBeenCalledTimes(2);
    expect(ids(result.current.availableGames)).toEqual(['Z']);
  });

  it('looks up a joined game and replaces the entry with the returned copy', async () => {
    const { result } = await loaded();
    mockGetGame.mockResolvedValue(makeGame('B', { boardType: 'hex8' }));
    await act(async () => socket().fire('lobby:game_joined', { gameId: 'B', playerCount: 2 }));
    await flush();

    expect(mockGetGame.mock.calls).toEqual([['B', expect.any(AbortSignal), 'u1']]);
    expect(view(result.current.availableGames)).toEqual(['B:hex8', 'A:square8']);
  });

  it('removes a joined game when the lookup is rejected', async () => {
    const { result } = await loaded();
    mockGetGame.mockRejectedValue(new Error('gone'));
    await act(async () => socket().fire('lobby:game_joined', { gameId: 'B', playerCount: 2 }));
    await flush();

    expect(ids(result.current.availableGames)).toEqual(['A']);
  });

  // NOTE(owner): src/client/hooks/useLobbyGames.ts:80-81 handles a rejected lookup by
  // removing the room without logging. The afterEach of this file asserts that
  // nothing reached console.error in the test above.

  it('removes a joined game when the lookup returns a game with a different id', async () => {
    const { result } = await loaded();
    mockGetGame.mockResolvedValue(makeGame('OTHER'));
    await act(async () => socket().fire('lobby:game_joined', { gameId: 'B', playerCount: 2 }));
    await flush();

    expect(ids(result.current.availableGames)).toEqual(['A']);
  });

  it('removes a joined game when the lookup returns a game that is no longer waiting', async () => {
    const { result } = await loaded();
    mockGetGame.mockResolvedValue(makeGame('B', { status: 'active' }));
    await act(async () => socket().fire('lobby:game_joined', { gameId: 'B', playerCount: 2 }));
    await flush();

    expect(ids(result.current.availableGames)).toEqual(['A']);
    expect(result.current.roomsIncomplete).toBe(false);
  });
});

describe('useLobbyGames races', () => {
  type Available = { games: Game[] };

  it('keeps a game created while the list was loading when the list lacks it', async () => {
    const list = deferred<Available>();
    mockAvailable.mockReturnValueOnce(list.promise);
    const { result } = await mount();
    act(() => socket().fire('lobby:game_created', makeGame('N')));
    await settle(list, listOf([makeGame('A')]));

    expect(ids(result.current.availableGames)).toEqual(['N', 'A']);
    expect(result.current.isLoadingGames).toBe(false);
  });

  it('keeps the live copy of a created game when the list returns an older copy', async () => {
    const list = deferred<Available>();
    mockAvailable.mockReturnValueOnce(list.promise);
    const { result } = await mount();
    act(() => socket().fire('lobby:game_created', makeGame('N', { boardType: 'hex8' })));
    await settle(list, listOf([makeGame('N', { boardType: 'square19' }), makeGame('A')]));

    expect(view(result.current.availableGames)).toEqual(['N:hex8', 'A:square8']);
  });

  it('keeps a game removed when the list returns it after a cancellation', async () => {
    const list = deferred<Available>();
    mockAvailable.mockReturnValueOnce(list.promise);
    const { result } = await mount();
    act(() => socket().fire('lobby:game_cancelled', { gameId: 'A' }));
    await settle(list, listOf([makeGame('A'), makeGame('B')]));

    expect(ids(result.current.availableGames)).toEqual(['B']);
  });

  it('keeps a game removed when the own-rooms list returns it after a start event', async () => {
    const own = deferred<ReturnType<typeof pageOf>>();
    mockOwn.mockReturnValueOnce(own.promise);
    const { result } = await mount();
    act(() =>
      socket().fire('lobby:game_started', {
        gameId: 'C',
        status: 'active',
        startedAt: undefined,
        playerCount: 2,
      })
    );
    await settle(own, pageOf([makeGame('C'), makeGame('D')]));

    expect(ids(result.current.availableGames)).toEqual(['D']);
  });

  it('ignores an older refresh that resolves after a newer one', async () => {
    const older = deferred<Available>();
    const newer = deferred<Available>();
    mockAvailable.mockReturnValueOnce(older.promise).mockReturnValueOnce(newer.promise);
    const { result } = await mount();
    let second: Promise<void> | undefined;
    act(() => {
      second = result.current.fetchAvailableGames();
    });
    await settle(newer, listOf([makeGame('B')]));
    await second;
    expect(ids(result.current.availableGames)).toEqual(['B']);

    await settle(older, listOf([makeGame('A')]));

    expect(ids(result.current.availableGames)).toEqual(['B']);
    expect(result.current.isLoadingGames).toBe(false);
  });

  it('ignores an older refresh that resolves before a newer one', async () => {
    const older = deferred<Available>();
    const newer = deferred<Available>();
    mockAvailable.mockReturnValueOnce(older.promise).mockReturnValueOnce(newer.promise);
    const { result } = await mount();
    act(() => {
      void result.current.fetchAvailableGames();
    });
    await settle(older, listOf([makeGame('A')]));

    expect(result.current.availableGames).toEqual([]);
    expect(result.current.isLoadingGames).toBe(true);

    await settle(newer, listOf([makeGame('B')]));

    expect(ids(result.current.availableGames)).toEqual(['B']);
    expect(result.current.isLoadingGames).toBe(false);
  });

  it('does not log a failure of an older refresh that a newer one replaced', async () => {
    const older = deferred<Available>();
    mockAvailable.mockReturnValueOnce(older.promise);
    const { result } = await mount();
    mockAvailable.mockResolvedValue(listOf([makeGame('B')]));
    await act(async () => {
      await result.current.fetchAvailableGames();
    });
    await fail(older, new Error('stale failure'));
    expect(result.current.roomsIncomplete).toBe(false);

    expect(errorCalls).toEqual([]);
    expect(ids(result.current.availableGames)).toEqual(['B']);
  });

  describe('with a joined-game lookup in flight', () => {
    async function loaded() {
      mockAvailable.mockResolvedValue(listOf([makeGame('A'), makeGame('B')]));
      return mount();
    }

    it('ignores the lookup result after a cancellation of the same room', async () => {
      const { result } = await loaded();
      const lookup = deferred<Game>();
      mockGetGame.mockReturnValueOnce(lookup.promise);
      act(() => socket().fire('lobby:game_joined', { gameId: 'A', playerCount: 2 }));
      act(() => socket().fire('lobby:game_cancelled', { gameId: 'A' }));
      await settle(lookup, makeGame('A', { boardType: 'hex8' }));

      expect(ids(result.current.availableGames)).toEqual(['B']);
    });

    it('ignores the lookup result after a created event for the same room', async () => {
      const { result } = await loaded();
      const lookup = deferred<Game>();
      mockGetGame.mockReturnValueOnce(lookup.promise);
      act(() => socket().fire('lobby:game_joined', { gameId: 'A', playerCount: 2 }));
      act(() => socket().fire('lobby:game_created', makeGame('A', { boardType: 'hex8' })));
      await settle(lookup, makeGame('A', { boardType: 'square19' }));

      expect(view(result.current.availableGames)).toEqual(['A:hex8', 'B:square8']);
    });

    it('ignores a lookup rejection after a created event for the same room', async () => {
      const { result } = await loaded();
      const lookup = deferred<Game>();
      mockGetGame.mockReturnValueOnce(lookup.promise);
      act(() => socket().fire('lobby:game_joined', { gameId: 'A', playerCount: 2 }));
      act(() => socket().fire('lobby:game_created', makeGame('A', { boardType: 'hex8' })));
      await fail(lookup, new Error('late failure'));

      expect(view(result.current.availableGames)).toEqual(['A:hex8', 'B:square8']);
      expect(result.current.roomsIncomplete).toBe(false);
    });

    it('ignores the lookup result when a refresh started after the lookup', async () => {
      const { result } = await loaded();
      const lookup = deferred<Game>();
      mockGetGame.mockReturnValueOnce(lookup.promise);
      act(() => socket().fire('lobby:game_joined', { gameId: 'A', playerCount: 2 }));
      mockAvailable.mockResolvedValue(listOf([makeGame('A'), makeGame('B')]));
      await act(async () => {
        await result.current.fetchAvailableGames();
      });
      await settle(lookup, makeGame('A', { boardType: 'hex8' }));

      expect(view(result.current.availableGames)).toEqual(['A:square8', 'B:square8']);
    });

    it('applies only the newer of two lookups when the older resolves last', async () => {
      const { result } = await loaded();
      const older = deferred<Game>();
      const newer = deferred<Game>();
      mockGetGame.mockReturnValueOnce(older.promise).mockReturnValueOnce(newer.promise);
      act(() => socket().fire('lobby:game_joined', { gameId: 'A', playerCount: 2 }));
      act(() => socket().fire('lobby:game_joined', { gameId: 'A', playerCount: 3 }));
      await settle(newer, makeGame('A', { boardType: 'hex8' }));
      await settle(older, makeGame('A', { boardType: 'square19' }));

      expect(view(result.current.availableGames)).toEqual(['A:hex8', 'B:square8']);
    });

    it('applies only the newer of two lookups when the older resolves first', async () => {
      const { result } = await loaded();
      const older = deferred<Game>();
      const newer = deferred<Game>();
      mockGetGame.mockReturnValueOnce(older.promise).mockReturnValueOnce(newer.promise);
      act(() => socket().fire('lobby:game_joined', { gameId: 'A', playerCount: 2 }));
      act(() => socket().fire('lobby:game_joined', { gameId: 'A', playerCount: 3 }));
      await settle(older, makeGame('A', { boardType: 'square19' }));

      expect(view(result.current.availableGames)).toEqual(['A:square8', 'B:square8']);

      await settle(newer, makeGame('A', { boardType: 'hex8' }));

      expect(view(result.current.availableGames)).toEqual(['A:hex8', 'B:square8']);
    });

    it('ignores an older lookup rejection after a newer lookup for the same room', async () => {
      const { result } = await loaded();
      const older = deferred<Game>();
      const newer = deferred<Game>();
      mockGetGame.mockReturnValueOnce(older.promise).mockReturnValueOnce(newer.promise);
      act(() => socket().fire('lobby:game_joined', { gameId: 'A', playerCount: 2 }));
      act(() => socket().fire('lobby:game_joined', { gameId: 'A', playerCount: 3 }));
      await fail(older, new Error('old lookup failed'));

      expect(ids(result.current.availableGames)).toEqual(['A', 'B']);

      await settle(newer, makeGame('A', { boardType: 'hex8' }));

      expect(view(result.current.availableGames)).toEqual(['A:hex8', 'B:square8']);
    });
  });
});

describe('useLobbyGames retired socket', () => {
  it('detaches exactly its own seven listeners', async () => {
    const { unmount } = await mount();
    const old = socket();
    const registrations = [...old.on.mock.calls];
    unmount();
    expect(registrations).toHaveLength(7);
    expect(old.off).toHaveBeenCalledWith('disconnect', old.handlers.get('disconnect'));
    expect(old.off.mock.calls).toHaveLength(registrations.length);
    for (const [event, handler] of registrations) {
      expect(old.off).toHaveBeenCalledWith(event, handler);
    }
  });

  it.each(['account switch', 'unmount'])(
    'ignores queued seat and connect events after %s',
    async (reason) => {
      const { result, rerender, unmount } = await mount();
      const old = socket();
      act(() => old.fire('connect'));
      if (reason === 'unmount') unmount();
      else rerender({ id: signInAs('u2') });
      await act(async () => {
        old.fire('disconnect');
        mockBind.mock.calls[0]?.[1]?.(new Error('retired session error'));
        mockBind.mock.calls[0]?.[2]?.();
        old.fire('connect');
        old.fire('lobby:game_joined', { gameId: 'other-room', playerCount: 2 });
        old.fire('lobby:my_games_changed');
      });
      expect({
        subscriptions: old.emit.mock.calls,
        lookups: mockGetGame.mock.calls,
        refreshes: mockAvailable.mock.calls.length,
      }).toEqual({
        subscriptions: [['lobby:subscribe'], ['lobby:unsubscribe']],
        lookups: [],
        refreshes: reason === 'unmount' ? 1 : 2,
      });
      if (reason === 'account switch') {
        expect(result.current.updatesPaused).toBe(false);
        mockGetGame.mockResolvedValueOnce(makeGame('current-room'));
        await act(async () => {
          socket(1).fire('connect');
          socket(1).fire('lobby:game_joined', { gameId: 'current-room', playerCount: 2 });
        });
        expect(mockGetGame.mock.calls).toEqual([['current-room', expect.any(AbortSignal), 'u2']]);
        expect(socket(1).emit.mock.calls).toEqual([['lobby:subscribe']]);
      }
    }
  );
});

describe('useLobbyGames unmount', () => {
  it('unsubscribes, disconnects and stops the session binding', async () => {
    const { unmount } = await mount();
    unmount();

    expect(socket().emit.mock.calls).toEqual([['lobby:unsubscribe']]);
    expect(socket().disconnect).toHaveBeenCalledTimes(1);
    expect(stopSession).toHaveBeenCalledTimes(1);
  });

  it('unmounts cleanly when there is no socket', async () => {
    localStorage.removeItem('token');
    const { unmount } = await mount();

    expect(() => unmount()).not.toThrow();
    expect(stopSession).not.toHaveBeenCalled();
  });

  it('logs nothing when a request is rejected after unmount', async () => {
    const available = deferred<{ games: Game[] }>();
    const own = deferred<ReturnType<typeof pageOf>>();
    const active = deferred<UserGamesResponse>();
    mockAvailable.mockReturnValueOnce(available.promise);
    mockOwn.mockReturnValueOnce(own.promise);
    mockActive.mockReturnValueOnce(active.promise);
    const { unmount } = await mount();
    unmount();
    await fail(available, new Error('late public'));
    await fail(own, new Error('late own'));
    await fail(active, new Error('late active'));

    expect(errorCalls).toEqual([]);
  });

  it('logs nothing when a lookup is rejected after unmount', async () => {
    mockAvailable.mockResolvedValue(listOf([makeGame('A')]));
    const { unmount } = await mount();
    const lookup = deferred<Game>();
    mockGetGame.mockReturnValueOnce(lookup.promise);
    act(() => socket().fire('lobby:game_joined', { gameId: 'A', playerCount: 2 }));
    unmount();
    await fail(lookup, new Error('late lookup'));

    expect(errorCalls).toEqual([]);
    expect(mockGetGame.mock.calls).toEqual([['A', expect.any(AbortSignal), 'u1']]);
  });

  it('ignores a socket event fired after unmount', async () => {
    mockAvailable.mockResolvedValue(listOf([makeGame('A')]));
    const { result, unmount } = await mount();
    unmount();
    act(() => socket().fire('lobby:game_created', makeGame('N')));
    act(() => socket().fire('lobby:game_cancelled', { gameId: 'A' }));
    await act(async () => socket().fire('lobby:my_games_changed'));
    await flush();

    expect(ids(result.current.availableGames)).toEqual(['A']);
    // A late event must not start another batch that can outlive cleanup.
    expect(mockAvailable).toHaveBeenCalledTimes(1);
    expect(mockOwn).toHaveBeenCalledTimes(1);
    expect(mockActive).toHaveBeenCalledTimes(1);
    expect(errorCalls).toEqual([]);
  });

  it('returns undefined from fetchAvailableGames and removeGame after unmount without a request', async () => {
    const { result, unmount } = await mount();
    unmount();

    expect(result.current.fetchAvailableGames()).toBeUndefined();
    expect(result.current.removeGame('A')).toBeUndefined();
    expect(mockAvailable).toHaveBeenCalledTimes(1);
  });
});

describe('lobby account boundary', () => {
  it.each(['list', 'socket'])(
    'after sign-out during a %s check, reports a pause only if the socket retired',
    async (source) => {
      const { result } = await mount();
      act(() => socket().fire('connect'));
      signInAs('');
      jest.mocked(gameViewerSession).mockReturnValueOnce(null);
      await act(async () => {
        if (source === 'socket') socket().fire('lobby:my_games_changed');
        else await result.current.fetchAvailableGames();
      });
      expect(result.current.roomsIncomplete).toBe(true);
      expect(result.current.activeIncomplete).toBe(true);
      expect(result.current.isRefreshingGames).toBe(false);
      signInAs('u1');
      await act(async () => {
        await result.current.fetchAvailableGames();
      });
      expect(result.current.roomsIncomplete).toBe(false);
      expect(result.current.activeIncomplete).toBe(false);
      expect(socket().disconnect).toHaveBeenCalledTimes(source === 'socket' ? 1 : 0);
      expect(result.current.updatesPaused).toBe(source === 'socket');
    }
  );

  it.each(['u2', ''])(
    'hides private and active rooms in the first frame after switching to "%s"',
    async (nextId) => {
      mockOwn.mockResolvedValueOnce(pageOf([makeGame('personal')]));
      mockActive.mockResolvedValueOnce(summariesOf([makeSummary('active', 'active')]));
      const frames: ReturnType<typeof useLobbyGames>[] = [];
      const { result, rerender } = renderHook(
        ({ id }) => {
          const state = useLobbyGames(id);
          if (id === nextId) frames.push(state);
          return state;
        },
        { initialProps: { id: 'u1' } }
      );
      await act(async () => {});
      expect(ids(result.current.availableGames)).toEqual(['personal']);
      expect(ids(result.current.activeGames)).toEqual(['active']);
      const request = deferred<{ games: Game[] }>();
      mockAvailable.mockReturnValueOnce(request.promise);
      rerender({ id: signInAs(nextId) });
      expect(frames.length).toBeGreaterThan(0);
      for (const state of frames) {
        expect(state.availableGames).toEqual([]);
        expect(state.activeGames).toEqual([]);
        expect(state.isLoadingGames).toBe(true);
      }
      await act(async () => request.resolve(listOf([makeGame('public')])));
      expect(ids(result.current.availableGames)).toEqual(['public']);
      expect(result.current.isLoadingGames).toBe(false);
    }
  );

  it.each(['during', 'after'])(
    'ignores an old removal %s the next account refresh',
    async (timing) => {
      const { result, rerender } = renderHook(useLobbyGames, { initialProps: 'u1' });
      await act(async () => {});
      const { removeGame } = result.current;
      const request = deferred<{ games: Game[] }>();
      mockAvailable.mockReturnValueOnce(request.promise);
      rerender(signInAs('u2'));
      if (timing === 'during') act(() => removeGame('same'));
      await act(async () => request.resolve(listOf([makeGame('same')])));
      if (timing === 'after') act(() => removeGame('same'));
      expect(ids(result.current.availableGames)).toEqual(['same']);
      act(() => result.current.removeGame('same'));
      expect(result.current.availableGames).toEqual([]);
    }
  );

  it.each([false, true])(
    'does not let old actions refresh a later session, including return to the same id (%s)',
    async (returning) => {
      const { result, rerender } = renderHook(useLobbyGames, { initialProps: 'u1' });
      await act(async () => {});
      const stale = result.current;
      await act(async () => rerender(signInAs('u2')));
      if (returning) await act(async () => rerender(signInAs('u1')));
      const calls = returning ? 3 : 2;
      await act(async () => {
        await stale.fetchAvailableGames();
      });
      expect(mockAvailable).toHaveBeenCalledTimes(calls);
      expect(mockOwn).toHaveBeenCalledTimes(calls);
      expect(mockActive).toHaveBeenCalledTimes(calls);
      await act(async () => {
        await result.current.fetchAvailableGames();
      });
      expect(mockAvailable).toHaveBeenCalledTimes(calls + 1);
    }
  );

  it('keeps previous handlers working across unrelated same-user renders', async () => {
    const { result, rerender } = renderHook(useLobbyGames, { initialProps: 'u1' });
    await act(async () => {});
    const { fetchAvailableGames, removeGame } = result.current;
    rerender('u1');
    mockAvailable.mockResolvedValueOnce(listOf([makeGame('new')]));
    await act(async () => {
      await fetchAvailableGames();
    });
    expect(ids(result.current.availableGames)).toEqual(['new']);
    act(() => removeGame('new'));
    expect(result.current.availableGames).toEqual([]);
    expect(mockIo).toHaveBeenCalledTimes(1);
  });
});

describe('useLobbyGames user change', () => {
  it('does not carry partial results or warnings into the next account', async () => {
    mockOwn.mockRejectedValueOnce(new Error('unavailable'));
    mockActive.mockResolvedValueOnce(
      summariesOf([makeSummary('old', 'active'), makeSummary('../bad', 'active')])
    );
    const { result, rerender } = await mount('u1');
    expect(
      errorCalls
        .splice(0)
        .map(([message]) => message)
        .sort()
    ).toEqual(['Failed to fetch games:', 'Invalid rows in active lobby list']);
    expect(result.current.activeIncomplete).toBe(true);
    expect(result.current.roomsIncomplete).toBe(true);
    expect(ids(result.current.activeGames)).toEqual(['old']);
    const pending = deferred<ReturnType<typeof listOf>>();
    mockAvailable.mockReturnValueOnce(pending.promise);
    rerender({ id: signInAs('u2') });
    expect(result.current.activeIncomplete).toBe(false);
    expect(result.current.roomsIncomplete).toBe(false);
    expect(result.current.activeGames).toEqual([]);
    await settle(pending, listOf([]));
    expect(result.current.isRefreshingGames).toBe(false);
  });

  it('clears the lists, shows loading and starts a new load and socket for the new user', async () => {
    mockAvailable.mockResolvedValue(listOf([makeGame('A')]));
    mockActive.mockResolvedValue(summariesOf([makeSummary('S1', 'active')]));
    const { result, rerender } = await mount('u1');
    expect(ids(result.current.availableGames)).toEqual(['A']);

    const next = deferred<{ games: Game[] }>();
    mockAvailable.mockReturnValueOnce(next.promise);
    rerender({ id: signInAs('u2') });

    expect(result.current.availableGames).toEqual([]);
    expect(result.current.activeGames).toEqual([]);
    expect(result.current.isLoadingGames).toBe(true);
    expect(
      mockActive.mock.calls.map(([id, p]) => [id, { ...p, signal: p?.signal?.aborted }])
    ).toEqual([
      ['u1', { status: 'active', limit: 20, signal: false }],
      ['u2', { status: 'active', limit: 20, signal: false }],
    ]);
    expect(mockOwn.mock.calls.map(([p]) => ({ ...p, signal: p?.signal?.aborted }))).toEqual([
      { status: 'waiting', signal: false },
      { status: 'waiting', signal: false },
    ]);
    expect(sockets).toHaveLength(2);
    expect(socket(0).emit.mock.calls).toEqual([['lobby:unsubscribe']]);
    expect(socket(0).disconnect).toHaveBeenCalledTimes(1);
    expect(stopSession).toHaveBeenCalledTimes(1);
    expect(socket(1).disconnect).not.toHaveBeenCalled();

    await settle(next, listOf([makeGame('B')]));
    expect(ids(result.current.availableGames)).toEqual(['B']);
    expect(result.current.isLoadingGames).toBe(false);
  });

  it('ignores the response of the old user when it arrives after the change', async () => {
    const oldList = deferred<{ games: Game[] }>();
    const newList = deferred<{ games: Game[] }>();
    mockAvailable.mockReturnValueOnce(oldList.promise).mockReturnValueOnce(newList.promise);
    const { result, rerender } = await mount('u1');
    rerender({ id: signInAs('u2') });
    await settle(oldList, listOf([makeGame('A')]));

    expect(result.current.availableGames).toEqual([]);
    expect(result.current.isLoadingGames).toBe(true);

    await settle(newList, listOf([makeGame('B')]));

    expect(ids(result.current.availableGames)).toEqual(['B']);
    expect(result.current.activeGames).toEqual([]);
  });

  it('logs nothing for an old-user failure that arrives after the change', async () => {
    const oldList = deferred<{ games: Game[] }>();
    mockAvailable.mockReturnValueOnce(oldList.promise);
    const { rerender } = await mount('u1');
    rerender({ id: signInAs('u2') });
    await flush();
    await fail(oldList, new Error('old user failure'));

    expect(errorCalls).toEqual([]);
  });

  it('ignores events and lookups from the old socket after the change', async () => {
    mockAvailable.mockResolvedValue(listOf([makeGame('A')]));
    const { result, rerender } = await mount('u1');
    const lookup = deferred<Game>();
    mockGetGame.mockReturnValueOnce(lookup.promise);
    act(() => socket(0).fire('lobby:game_joined', { gameId: 'A', playerCount: 2 }));
    rerender({ id: signInAs('u2') });
    await flush();
    expect(ids(result.current.availableGames)).toEqual(['A']);

    act(() => socket(0).fire('lobby:game_created', makeGame('N')));
    act(() => socket(0).fire('lobby:game_cancelled', { gameId: 'A' }));
    await settle(lookup, makeGame('A', { boardType: 'hex8' }));

    expect(view(result.current.availableGames)).toEqual(['A:square8']);
  });
});

describe('useLobbyGames returned actions', () => {
  it('refreshes the lists when fetchAvailableGames is called', async () => {
    const { result } = await mount();
    mockAvailable.mockResolvedValue(listOf([makeGame('A')]));
    mockActive.mockResolvedValue(summariesOf([makeSummary('S1', 'active')]));
    await act(async () => {
      await result.current.fetchAvailableGames();
    });

    expect(mockAvailable).toHaveBeenCalledTimes(2);
    expect(ids(result.current.availableGames)).toEqual(['A']);
    expect(ids(result.current.activeGames)).toEqual(['S1']);
  });

  it('removes a game by id when removeGame is called', async () => {
    mockAvailable.mockResolvedValue(listOf([makeGame('A'), makeGame('B')]));
    const { result } = await mount();
    act(() => {
      result.current.removeGame('A');
    });

    expect(ids(result.current.availableGames)).toEqual(['B']);
  });
});

describe('public cancellations and personal Resume cards', () => {
  const playing = makeSummary('playing', 'active');
  const other = makeSummary('other', 'active');
  const cancel = (gameId: string) => socket().fire('lobby:game_cancelled', { gameId });

  afterEach(() => {
    // Leave no queued response for another test if a recheck never fired.
    mockActive.mockReset();
  });

  it('checks a cancelled Resume against the account without reloading waiting rooms', async () => {
    mockActive.mockResolvedValueOnce(summariesOf([playing, other]));
    mockAvailable.mockResolvedValue(listOf([makeGame('waiting')]));
    const { result } = await mount();
    mockActive.mockResolvedValueOnce(summariesOf([other]));
    act(() => cancel('playing'));
    await flush();
    expect(ids(result.current.activeGames)).toEqual(['other']);
    expect(ids(result.current.availableGames)).toEqual(['waiting']);
    expect(mockActive).toHaveBeenCalledTimes(2);
    expect(mockActive).toHaveBeenLastCalledWith(
      'u1',
      expect.objectContaining({ status: 'active', limit: 20 }),
      'u1'
    );
    expect(mockOwn).toHaveBeenCalledTimes(1);
    expect(mockAvailable).toHaveBeenCalledTimes(1);
    expect(mockGetGame).not.toHaveBeenCalled();
  });

  it('keeps a game that played on after a departure', async () => {
    mockActive.mockResolvedValueOnce(summariesOf([playing]));
    const { result } = await mount();
    mockActive.mockResolvedValueOnce(summariesOf([{ ...playing, moveCount: 31 }]));
    act(() => cancel('playing'));
    expect(ids(result.current.activeGames)).toEqual(['playing']);
    await flush();
    expect(result.current.activeGames[0]?.moveCount).toBe(31);
  });

  it('preserves the last good Resume on failure and waits for a new notice', async () => {
    mockActive.mockResolvedValueOnce(summariesOf([playing]));
    const { result } = await mount();
    const reason = new Error('Temporarily offline');
    mockActive.mockRejectedValueOnce(reason);
    act(() => cancel('playing'));
    await flush();
    expect(errorCalls.splice(0)).toEqual([['Failed to fetch active games:', reason]]);
    expect(result.current.activeIncomplete).toBe(true);
    expect(ids(result.current.activeGames)).toEqual(['playing']);
    expect(mockActive).toHaveBeenCalledTimes(2);
    act(() => cancel('playing'));
    await flush();
    expect(result.current.activeGames).toEqual([]);
    expect(mockActive).toHaveBeenCalledTimes(3);
    expect(result.current.activeIncomplete).toBe(false);
  });

  it('checks a stale first active response once, even while discovery stalls', async () => {
    const before = deferred<UserGamesResponse>();
    const discovery = deferred<ReturnType<typeof listOf>>();
    mockAvailable.mockReturnValueOnce(discovery.promise);
    mockActive.mockReturnValueOnce(before.promise).mockResolvedValueOnce(summariesOf([other]));
    const { result } = await mount();
    act(() => {
      cancel('playing');
      cancel('playing');
      cancel('unrelated');
    });
    expect(mockActive).toHaveBeenCalledTimes(1);
    await settle(before, summariesOf([playing, other]));
    expect(result.current.isLoadingGames).toBe(true);
    expect(ids(result.current.activeGames)).toEqual(['other']);
    expect(mockActive).toHaveBeenCalledTimes(2);
    await settle(discovery, listOf([makeGame('playing'), makeGame('waiting')]));
    expect(ids(result.current.availableGames)).toEqual(['waiting']);
  });

  it('does not repeat a personal refresh that already removed the game', async () => {
    mockActive.mockResolvedValueOnce(summariesOf([playing]));
    const { result } = await mount();
    const fresh = deferred<UserGamesResponse>();
    mockActive.mockReturnValueOnce(fresh.promise);
    act(() => {
      socket().fire('lobby:my_games_changed');
      cancel('playing');
    });
    await settle(fresh, summariesOf([other]));
    expect(ids(result.current.activeGames)).toEqual(['other']);
    expect(mockActive).toHaveBeenCalledTimes(2);
  });

  it('ignores starts, malformed notices and cancellations for other games', async () => {
    mockActive.mockResolvedValueOnce(summariesOf([playing]));
    const { result } = await mount();
    act(() => {
      socket().fire('lobby:game_started', { gameId: 'playing' });
      cancel('elsewhere');
      cancel('../playing');
    });
    await flush();
    expect(ids(result.current.activeGames)).toEqual(['playing']);
    expect(mockActive).toHaveBeenCalledTimes(1);
  });

  it('drops the last Resume if a queued recheck observes a new sign-in', async () => {
    mockActive.mockResolvedValueOnce(summariesOf([playing]));
    const { result } = await mount();
    const late = deferred<UserGamesResponse>();
    mockActive.mockReturnValueOnce(late.promise);
    act(() => cancel('playing'));
    expect(mockActive).toHaveBeenCalledTimes(2);
    const viewer = jest.mocked(gameViewerSession).mockReturnValue(null);
    try {
      await settle(late, summariesOf([other]));
      expect(result.current.activeGames).toEqual([]);
    } finally {
      viewer.mockReturnValue(1);
    }
  });

  it('retains Resume after the deadline and ignores a late result', async () => {
    mockActive.mockResolvedValueOnce(summariesOf([playing]));
    const { result } = await mount();
    const late = deferred<UserGamesResponse>();
    mockActive.mockReturnValueOnce(late.promise);
    jest.useFakeTimers({ doNotFake: ['nextTick', 'queueMicrotask'] });
    try {
      act(() => cancel('playing'));
      const signal = mockActive.mock.lastCall?.[1]?.signal;
      await act(async () => {
        jest.advanceTimersByTime(15_000);
      });
      expect(signal?.aborted).toBe(true);
      expect(errorCalls.splice(0)).toEqual([['Failed to fetch active games:', expect.any(Error)]]);
    } finally {
      jest.useRealTimers();
    }
    await settle(late, summariesOf([]));
    expect(ids(result.current.activeGames)).toEqual(['playing']);
    expect(mockActive).toHaveBeenCalledTimes(2);
  });

  it.each(['account', 'refresh', 'unmount'])('retires a late check on %s', async (change) => {
    mockActive.mockResolvedValueOnce(summariesOf([playing]));
    const { result, rerender, unmount } = await mount();
    const late = deferred<UserGamesResponse>();
    mockActive.mockReturnValueOnce(late.promise).mockResolvedValue(summariesOf([other]));
    act(() => cancel('playing'));
    expect(mockActive).toHaveBeenCalledTimes(2);
    const signal = mockActive.mock.lastCall?.[1]?.signal;
    if (change === 'account') rerender({ id: signInAs('u2') });
    if (change === 'refresh') act(() => socket().fire('lobby:my_games_changed'));
    if (change === 'unmount') unmount();
    expect(signal?.aborted).toBe(true);
    await settle(late, summariesOf([playing]));
    if (change !== 'unmount') expect(ids(result.current.activeGames)).toEqual(['other']);
  });
});

describe('waiting controls after Resume is available', () => {
  it.each(['created', 'joined', 'refresh'])(
    'keeps a stale %s copy off the waiting list',
    async (source) => {
      mockActive.mockResolvedValue(summariesOf([makeSummary('playing', 'active')]));
      mockAvailable.mockResolvedValue(listOf([makeGame('other')]));
      const { result } = await mount();
      expect(ids(result.current.activeGames)).toEqual(['playing']);
      const stale = makeGame('playing');
      if (source === 'refresh') {
        const reason = new Error('active list unavailable');
        mockActive.mockRejectedValueOnce(reason);
        mockOwn.mockResolvedValueOnce(pageOf([stale]));
        await act(async () => {
          await result.current.fetchAvailableGames();
        });
        expect(errorCalls).toEqual([['Failed to fetch active games:', reason]]);
        errorCalls.length = 0;
      } else if (source === 'joined') {
        mockGetGame.mockResolvedValueOnce(stale);
        await act(async () =>
          socket().fire('lobby:game_joined', { gameId: 'playing', playerCount: 2 })
        );
        await flush();
      } else {
        act(() => socket().fire('lobby:game_created', stale));
      }
      expect(ids(result.current.activeGames)).toEqual(['playing']);
      expect(ids(result.current.availableGames)).toEqual(['other']);
    }
  );

  it('discards the stale copy even while the next public read is pending', async () => {
    mockActive.mockResolvedValueOnce(summariesOf([makeSummary('playing', 'active')]));
    const { result } = await mount();
    act(() => socket().fire('lobby:game_created', makeGame('playing')));
    const pending = deferred<{ games: Game[] }>();
    mockAvailable.mockReturnValueOnce(pending.promise);
    act(() => socket().fire('lobby:my_games_changed'));
    await flush();
    expect(result.current.activeGames).toEqual([]);
    expect(result.current.availableGames).toEqual([]);
    await settle(pending, listOf([makeGame('new')]));
    expect(ids(result.current.availableGames)).toEqual(['new']);
  });

  it('allows a fresh waiting response once a successful refresh clears Resume', async () => {
    mockActive.mockResolvedValueOnce(summariesOf([makeSummary('playing', 'active')]));
    const { result } = await mount();
    mockOwn.mockResolvedValueOnce(pageOf([makeGame('playing')]));
    await act(async () => {
      await result.current.fetchAvailableGames();
    });
    expect(result.current.activeGames).toEqual([]);
    expect(ids(result.current.availableGames)).toEqual(['playing']);
    act(() => socket().fire('lobby:game_cancelled', { gameId: 'playing' }));
    expect(result.current.availableGames).toEqual([]);
  });

  it('does not carry the active ids across accounts', async () => {
    mockActive.mockResolvedValueOnce(summariesOf([makeSummary('playing', 'active')]));
    const { result, rerender } = await mount();
    expect(ids(result.current.activeGames)).toEqual(['playing']);
    mockAvailable.mockResolvedValueOnce(listOf([makeGame('playing')]));
    rerender({ id: signInAs('u2') });
    await flush();
    expect(result.current.activeGames).toEqual([]);
    expect(ids(result.current.availableGames)).toEqual(['playing']);
  });
});
