import { act, renderHook } from '@testing-library/react';
import { io, Manager } from 'socket.io-client';
import { useLobbyGames } from '../../../src/client/hooks/useLobbyGames';
import { gameApi, refreshAccessToken } from '../../../src/client/services/api';

jest.mock('socket.io-client', () => ({
  ...jest.requireActual('socket.io-client'),
  io: jest.fn(),
}));
jest.mock('../../../src/client/services/api', () => ({
  gameViewerSession: () => 1,
  gameApi: {
    getGames: jest.fn(async () => ({ games: [] })),
    getUserGames: jest.fn(async () => ({ games: [] })),
    getAvailableGames: jest.fn(async () => ({ games: [] })),
    getGame: jest.fn(),
  },
  refreshAccessToken: jest.fn(),
}));

const token = (userId: string, generation = 1) =>
  'test.' + btoa(JSON.stringify({ userId, generation })) + '.sig';
const original = token('first');
const renewal = token('first', 2);
const other = token('second');
const denied = new Error('Authentication required');

beforeEach(() => {
  jest.clearAllMocks();
  jest.mocked(io).mockReset();
  jest.mocked(refreshAccessToken).mockReset();
  localStorage.setItem('token', original);
});
afterEach(() => {
  localStorage.removeItem('token');
  jest.restoreAllMocks();
  jest.useRealTimers();
});

async function lobby(viewer = 'first') {
  // Keep the real Manager, namespace and reconnection timer. No transport opens.
  const manager = new Manager({ autoConnect: false });
  const open = jest.fn().mockReturnThis();
  manager.open = open;
  const socket = manager.socket('/', { auth: { token: original } });
  jest.mocked(io).mockImplementation(() => socket.connect());
  const emit = jest.spyOn(socket, 'emit');
  const hook = renderHook(() => useLobbyGames(viewer));
  await act(async () => {});
  open.mockClear();
  const connect = jest.spyOn(socket, 'connect');
  const [retry] = manager.listeners('reconnect_attempt');
  const [reject] = socket.listeners('connect_error');
  const connected = [...socket.listeners('connect')];
  const change = socket.listeners('lobby:my_games_changed')[0];
  return { ...hook, manager, socket, open, emit, connect, retry, reject, connected, change };
}

it.each(['first', ''])('does not attach the replacement account to viewer "%s"', async (viewer) => {
  localStorage.setItem('token', other);
  await lobby(viewer);
  expect(io).not.toHaveBeenCalled();
});

it.each(['switch', 'logout', 'unreadable', 'blocked storage'])(
  'stops the old transport before its reconnect on %s',
  async (reason) => {
    jest.useFakeTimers();
    const { manager, open, socket } = await lobby();
    if (reason === 'switch') localStorage.setItem('token', other);
    else if (reason === 'logout') localStorage.removeItem('token');
    else if (reason === 'unreadable') localStorage.setItem('token', 'broken');
    else
      jest.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
        throw new DOMException('Denied', 'SecurityError');
      });
    act(() => {
      manager['reconnect']();
      jest.runOnlyPendingTimers();
    });
    expect(socket.auth).toEqual({});
    expect(socket.active).toBe(false);
    expect(open).not.toHaveBeenCalled();
  }
);

it('does not adopt replacement credentials on a rejected namespace', async () => {
  const { socket, connect, reject } = await lobby();
  localStorage.setItem('token', other);
  await act(async () => {
    await reject(denied);
  });
  expect(connect).not.toHaveBeenCalled();
  expect(refreshAccessToken).not.toHaveBeenCalled();
  expect(socket.active).toBe(false);
});

it('checks the owner again after an in-flight renewal', async () => {
  const { socket, connect, reject } = await lobby();
  jest.mocked(refreshAccessToken).mockImplementationOnce(async () => {
    localStorage.setItem('token', other);
    return other;
  });
  await act(async () => {
    await reject(denied);
  });
  expect(refreshAccessToken).toHaveBeenCalledTimes(1);
  expect(connect).not.toHaveBeenCalled();
  expect(socket.active).toBe(false);
});

it.each([
  'connect',
  'notice',
  'lobby:game_joined',
  'lobby:game_created',
  'lobby:game_cancelled',
  'lobby:game_started',
])('retires before processing a late %s even if the viewer returns', async (stage) => {
  const { socket, connected, change, emit, retry } = await lobby();
  localStorage.setItem('token', other);
  await act(async () => {
    if (stage === 'connect') connected.forEach((fn) => fn());
    else if (stage === 'notice') await change();
    else
      await socket.listeners(stage)[0]({
        gameId: 'seat',
        id: 'seat',
        boardType: 'hex8',
        maxPlayers: 2,
        status: 'waiting',
      });
  });
  localStorage.setItem('token', original);
  await act(async () => {
    retry(1);
    connected.forEach((fn) => fn());
    await change();
  });
  expect(socket.active).toBe(false);
  expect(emit).not.toHaveBeenCalledWith('lobby:subscribe');
  expect(gameApi.getGames).toHaveBeenCalledTimes(1);
  expect(gameApi.getGame).not.toHaveBeenCalled();
});

it.each(['manager', 'namespace', 'refresh'])(
  'keeps a renewal for the same viewer through %s',
  async (stage) => {
    const { socket, connected, retry, reject, emit, connect } = await lobby();
    if (stage === 'refresh')
      jest.mocked(refreshAccessToken).mockImplementationOnce(async () => {
        localStorage.setItem('token', renewal);
        return renewal;
      });
    else localStorage.setItem('token', renewal);
    await act(async () => {
      if (stage === 'manager') retry(1);
      else await reject(denied);
      connected.forEach((fn) => fn());
    });
    expect(socket.auth).toEqual({ token: renewal });
    expect(socket.active).toBe(true);
    expect(connect).toHaveBeenCalledTimes(stage === 'manager' ? 0 : 1);
    expect(emit).toHaveBeenCalledWith('lobby:subscribe');
  }
);
