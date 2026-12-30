import { act, renderHook } from '@testing-library/react';
import { io } from 'socket.io-client';
import api from '../../../src/client/services/api';
import { useLobbyGames } from '../../../src/client/hooks/useLobbyGames';

jest.mock('socket.io-client', () => ({ io: jest.fn() }));

const token = (userId: string, generation = 1) =>
  'a.' + btoa(JSON.stringify({ userId, generation })) + '.b';
const second = () => localStorage.setItem('token', token('second'));
const original = api.defaults.adapter;
const sent: Array<[string, unknown]> = [];
const handlers = new Map<string, (payload?: unknown) => unknown>();
const mine = {
  id: 'private',
  boardType: 'hex8',
  status: 'waiting',
  maxPlayers: 2,
  inviteCode: 'abcdefgh',
};
const resume = {
  ...mine,
  id: 'resume',
  status: 'active',
  createdAt: '2026-01-10',
  moveCount: 3,
  playerCount: 2,
};
const active = '/games/user/first?limit=20&status=active';
let onRead: (url: string) => void | Promise<void>;
let errors: jest.SpyInstance;

beforeEach(() => {
  localStorage.setItem('token', token('first'));
  errors = jest.spyOn(console, 'error').mockImplementation(() => {});
  sent.length = 0;
  jest.mocked(io).mockClear();
  handlers.clear();
  const on = jest.fn((name: string, cb: (payload?: unknown) => unknown) => handlers.set(name, cb));
  (io as jest.Mock).mockReturnValue({
    on,
    off: jest.fn(),
    emit: jest.fn(),
    disconnect: jest.fn(),
    io: { on: jest.fn(), off: jest.fn() },
  });
  onRead = () => {};
  api.defaults.adapter = async (config) => {
    const url = config.url ?? '';
    sent.push([url, config.headers.Authorization]);
    await onRead(url);
    const games = url === '/games' ? [mine] : url === active ? [resume] : [];
    return {
      config,
      status: 200,
      statusText: 'OK',
      headers: {},
      data: {
        success: true,
        data: { games, pagination: { limit: 20, total: games.length, offset: 0 }, game: mine },
      },
    };
  };
});
afterEach(() => {
  errors.mockRestore();
  if (original === undefined) delete api.defaults.adapter;
  else api.defaults.adapter = original;
  localStorage.clear();
});
function fire(event: string) {
  const handler = handlers.get(event);
  if (!handler) throw new Error('Missing socket listener for ' + event);
  return handler({ gameId: 'private' });
}

async function load() {
  const hook = renderHook(() => useLobbyGames('first'));
  await act(async () => {});
  return hook;
}
it.each([
  { reason: 'lost first room', count: 1, games: [], partial: true },
  { reason: 'short list', count: 2, games: [mine], partial: true },
  { reason: 'seat just closed', count: 0, games: [mine], partial: true },
  { reason: 'repeated room', count: 2, games: [mine, mine], partial: true },
  { reason: 'wrong page', count: 1, games: [mine], partial: true },
  { reason: 'confirmed single', count: 1, games: [mine], partial: false },
  { reason: 'confirmed empty', count: 0, games: [], partial: false },
  { reason: 'unpaged', count: 1, games: [mine], partial: false },
])(
  'checks a one-page seat response ($reason) without losing usable links',
  async ({ reason, count, games, partial }) => {
    let reads = 0;
    api.defaults.adapter = async (config) => {
      const own = config.url === '/games';
      if (own) reads++;
      const data = own
        ? {
            games,
            ...(reason === 'unpaged'
              ? {}
              : {
                  pagination: {
                    total: count,
                    limit: 20,
                    offset: reason === 'wrong page' ? 20 : 0,
                    hasMore: false,
                  },
                }),
          }
        : { games: config.url === active ? [resume] : [] };
      return { config, status: 200, statusText: 'OK', headers: {}, data: { success: true, data } };
    };
    const { result } = await load();
    expect(result.current.activeGames.map((g) => g.id)).toEqual(['resume']);
    expect(result.current.availableGames.map((g) => g.id)).toEqual(games.length ? ['private'] : []);
    expect(result.current.roomsIncomplete).toBe(partial);
    expect(reads).toBe(1);
  }
);

it('reads signed-in rooms and Resume with a same-account renewal', async () => {
  onRead = () => localStorage.setItem('token', token('first', 2));
  const { result } = await load();
  expect(result.current.availableGames.map((g) => g.id)).toEqual(['private']);
  expect(result.current.activeGames.map((g) => g.id)).toEqual(['resume']);
  expect(sent).toHaveLength(3);
});
it('keeps Resume after a failed empty page until a confirmed empty read', async () => {
  const { result } = await load();
  let confirmed = false;
  api.defaults.adapter = async (config) => ({
    config,
    status: 200,
    statusText: 'OK',
    headers: {},
    data: {
      success: config.url !== active || confirmed,
      data: { games: [], pagination: { limit: 20, total: 0, offset: 0 } },
    },
  });
  await act(async () => {
    await result.current.fetchAvailableGames();
  });
  expect(result.current.activeGames.map((game) => game.id)).toEqual(['resume']);
  expect(errors).toHaveBeenCalledWith('Failed to fetch active games:', expect.any(Error));
  confirmed = true;
  await act(async () => {
    await result.current.fetchAvailableGames();
  });
  expect(result.current.activeGames).toEqual([]);
});
it('does not offer an unconfirmed waiting seat after a failed refresh', async () => {
  const { result } = await load();
  api.defaults.adapter = async (config) => ({
    config,
    status: 200,
    statusText: 'OK',
    headers: {},
    data: {
      success: config.url !== '/games',
      data: { games: config.url === '/games' ? [mine] : [] },
    },
  });
  await act(async () => {
    await result.current.fetchAvailableGames();
  });
  expect(result.current.availableGames).toEqual([]);
  expect(errors).toHaveBeenCalledWith('Failed to fetch games:', expect.any(Error));
});
it('retires a waiting seat when its lookup fails despite a plausible room', async () => {
  const { result } = await load();
  api.defaults.adapter = async (config) => ({
    config,
    status: 200,
    statusText: 'OK',
    headers: {},
    data: { success: false, data: { game: mine } },
  });
  await act(async () => {
    await fire('lobby:game_joined');
  });
  expect(result.current.availableGames).toEqual([]);
  expect(result.current.checkingSeatIds.size).toBe(0);
});
it('never reads the replacement account’s rooms before the storage event reaches React', async () => {
  second();
  const { result } = await load();
  expect(sent).toEqual([]);
  expect(io).not.toHaveBeenCalled();
  expect(result.current.availableGames).toEqual([]);
  expect(result.current.activeGames).toEqual([]);
  expect(result.current.isLoadingGames).toBe(false);
});
it('keeps queued requests with their owner when Axios attaches credentials', async () => {
  const id = api.interceptors.request.use((config) => {
    second();
    return config;
  });
  try {
    const { result } = await load();
    expect(sent).toEqual([]);
    expect(result.current.availableGames).toEqual([]);
    expect(result.current.activeGames).toEqual([]);
  } finally {
    api.interceptors.request.eject(id);
  }
});
it.each(['switch', 'logout'])('drops late rooms and active games after %s', async (why) => {
  onRead = () => (why === 'switch' ? second() : localStorage.removeItem('token'));
  const { result } = await load();
  expect(sent).toHaveLength(3);
  expect(result.current.availableGames).toEqual([]);
  expect(result.current.activeGames).toEqual([]);
  expect(result.current.isLoadingGames).toBe(false);
});
it.each(['refresh', 'lobby:my_games_changed', 'lobby:game_joined'])(
  'cannot read the other account via %s',
  async (event) => {
    const { result } = await load();
    sent.length = 0;
    second();
    await act(async () => {
      if (event === 'refresh') await result.current.fetchAvailableGames();
      else await fire(event);
    });
    expect(sent).toEqual([]);
  }
);
it('never restores a seat after ownership changes during its lookup', async () => {
  const { result } = await load();
  let finish!: () => void;
  const slow = new Promise<void>((resolve) => {
    finish = resolve;
  });
  onRead = () => slow;
  let lookup: unknown;
  await act(async () => {
    lookup = fire('lobby:game_joined');
  });
  expect([...result.current.checkingSeatIds]).toEqual(['private']);
  second();
  await act(async () => {
    finish();
    await lookup;
  });
  expect(result.current.checkingSeatIds.size).toBe(0);
  expect(result.current.availableGames).toEqual([]);
});

it('clears old resume cards on a refresh after sign-out, even before React receives the event', async () => {
  const { result } = await load();
  expect(result.current.activeGames.map((g) => g.id)).toEqual(['resume']);
  localStorage.removeItem('token');
  sent.length = 0;
  await act(async () => {
    await result.current.fetchAvailableGames();
  });
  expect(sent).toEqual([]);
  expect(result.current.activeGames).toEqual([]);
  expect(result.current.availableGames).toEqual([]);
});

it.each(['switch', 'seat lookup', 'profile read'])(
  'drops completed cards if a %s changes the session while discovery is pending',
  async (action) => {
    let finish!: () => void;
    const slow = new Promise<void>((resolve) => {
      finish = resolve;
    });
    onRead = (url) => (url === '/games/lobby/available' ? slow : undefined);
    const { result } = await load();
    expect(result.current.activeGames.map((g) => g.id)).toEqual(['resume']);
    second();
    // A different request can observe the switch before the first account returns.
    if (action === 'seat lookup') {
      await act(async () => {
        await fire('lobby:game_joined');
      });
      expect(sent).toHaveLength(3);
    }
    if (action === 'profile read') await api.get('/users/profile');
    if (action !== 'switch') localStorage.setItem('token', token('first', 3));
    await act(async () => finish());
    expect(result.current.availableGames).toEqual([]);
    expect(result.current.activeGames).toEqual([]);
    expect(result.current.isLoadingGames).toBe(false);
    expect(errors).not.toHaveBeenCalled();
    if (action !== 'switch') {
      await act(async () => result.current.fetchAvailableGames());
      expect(result.current.availableGames.map((g) => g.id)).toEqual(['private']);
      expect(result.current.activeGames.map((g) => g.id)).toEqual(['resume']);
    }
  }
);

it('clears Resume on sign-out even after the initial token was unavailable', async () => {
  localStorage.removeItem('token');
  const { result } = await load();
  localStorage.setItem('token', token('first'));
  await act(async () => result.current.fetchAvailableGames());
  expect(result.current.activeGames.map((g) => g.id)).toEqual(['resume']);
  localStorage.removeItem('token');
  await act(async () => result.current.fetchAvailableGames());
  expect(result.current.activeGames).toEqual([]);
  expect(result.current.availableGames).toEqual([]);
  expect(errors).not.toHaveBeenCalled();
});

it('does not carry a previous session’s Resume through a failed active list on a new sign-in', async () => {
  const { result } = await load();
  expect(result.current.activeGames.map((g) => g.id)).toEqual(['resume']);
  second();
  await api.get('/users/profile');
  localStorage.setItem('token', token('first', 3));
  onRead = (url) => {
    if (url === active) throw new Error('Active list unavailable');
  };
  await act(async () => result.current.fetchAvailableGames());
  expect(result.current.activeGames).toEqual([]);
  expect(result.current.availableGames.map((g) => g.id)).toEqual(['private']);
  expect(result.current.isLoadingGames).toBe(false);
});
