import { act, fireEvent, render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { io } from 'socket.io-client';
import LobbyPage from '../../src/client/pages/LobbyPage';
import { gameApi } from '../../src/client/services/api';

jest.mock('../../src/client/services/api');
jest.mock('socket.io-client');
jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'viewer', rating: 1500 } }),
}));
jest.mock('../../src/client/components/AILevelAvailability', () => ({
  AILevelAvailability: () => null,
}));
const mockNavigate = jest.fn();
jest.mock('react-router-dom', () => ({
  ...jest.requireActual('react-router-dom'),
  useNavigate: () => mockNavigate,
}));
const mockRefresh = jest.fn();
jest.mock('../../src/client/hooks/useLobbyGames', () => ({
  useLobbyGames: () => ({
    isLoadingGames: false,
    fetchAvailableGames: mockRefresh,
    activeGames: [],
    checkingSeatIds: new Set<string>(),
    availableGames: ['alpha', 'beta', 'mine'].map((id) => ({
      id,
      boardType: 'hex8',
      status: 'waiting',
      maxPlayers: 3,
      isRated: false,
      timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
      player1: { id: 'host', username: 'Host' },
      player2Id: id === 'mine' ? 'viewer' : 'guest',
      allowSpectators: true,
      createdAt: '2026-01-01T00:00:00Z',
    })),
  }),
}));

function lobby() {
  const handlers: Record<string, (data: unknown) => void> = {};
  const socket = {
    connected: true,
    on: (name: string, fn: (data: unknown) => void) => {
      handlers[name] = fn;
    },
    emit: jest.fn(),
    disconnect: jest.fn(),
  };
  (io as jest.Mock).mockReturnValue(socket);
  const page = render(
    <MemoryRouter>
      <LobbyPage />
    </MemoryRouter>
  );
  return {
    ...page,
    socket,
    event: (name: string, data: unknown) => act(() => handlers[name](data)),
  };
}

const button = (name: string) => screen.getByRole('button', { name });
const room = (id: string) => within(screen.getByTestId('lobby-game-' + id));
const join = (id = 'alpha') => room(id).getByRole('button', { name: 'Join Game' });

beforeEach(() => {
  jest.resetAllMocks();
  localStorage.setItem('token', 'header.' + btoa(JSON.stringify({ userId: 'viewer' })) + '.sig');
  (gameApi.joinGame as jest.Mock).mockResolvedValue({ id: 'alpha' });
});
afterEach(() => {
  localStorage.removeItem('token');
  jest.useRealTimers();
});

it.each(['connecting', 'queued', 'matched'])(
  'keeps public seats free while %s for a rated match',
  async (stage) => {
    const { event, socket } = lobby();
    fireEvent.click(button('Find Match'));
    fireEvent.click(button('Start Searching'));
    expect(socket.emit).toHaveBeenCalledWith('matchmaking:join', expect.anything());
    if (stage !== 'connecting') event('matchmaking-status', { inQueue: true });
    if (stage === 'matched') event('match-found', { gameId: 'cm12345678901234567890123' });

    await act(async () => {
      fireEvent.click(join());
    });
    expect(gameApi.joinGame).not.toHaveBeenCalled();
    expect(join('beta')).toBeDisabled();
    expect(button('Return to game')).toBeEnabled();
    expect(room('beta').getByTitle('Watch this game')).toBeEnabled();
    if (stage === 'matched') {
      expect(mockNavigate.mock.calls).toEqual([['/game/cm12345678901234567890123']]);
      return;
    }
    fireEvent.click(button(stage === 'connecting' ? 'Cancel search' : 'Cancel'));
    await act(async () => {
      fireEvent.click(join());
    });
    expect((gameApi.joinGame as jest.Mock).mock.calls).toEqual([['alpha', 'viewer']]);
    expect(mockNavigate.mock.calls).toEqual([['/game/alpha']]);
  }
);

it('blocks a second seat and an already open search form until a failed join settles', async () => {
  let reject!: (error: Error) => void;
  (gameApi.joinGame as jest.Mock).mockReturnValueOnce(
    new Promise((_, fail) => {
      reject = fail;
    })
  );
  const { socket } = lobby();
  fireEvent.click(button('Find Match'));
  fireEvent.click(join());
  fireEvent.click(join('beta'));
  fireEvent.click(button('Start Searching'));
  expect(socket.emit).not.toHaveBeenCalled();
  expect((gameApi.joinGame as jest.Mock).mock.calls).toEqual([['alpha', 'viewer']]);
  expect(screen.getByTestId('guided-intro-button')).toBeDisabled();
  expect(join()).toBeDisabled();

  await act(async () => reject(new Error('Room filled')));
  expect(mockRefresh).toHaveBeenCalledTimes(1);
  expect(join('beta')).toBeEnabled();
  fireEvent.click(button('Start Searching'));
  expect(socket.emit).toHaveBeenCalledWith('matchmaking:join', expect.anything());
});

it('recovers from an unconfirmed seat without retrying or following a late success', async () => {
  jest.useFakeTimers();
  let resolve!: () => void;
  (gameApi.joinGame as jest.Mock).mockReturnValueOnce(
    new Promise<{ id: string }>((done) => {
      resolve = () => done({ id: 'alpha' });
    })
  );
  lobby();
  fireEvent.click(join());
  await act(async () => {
    jest.advanceTimersByTime(30_000);
  });
  expect(screen.getByRole('alert')).toHaveTextContent(/confirm your seat/i);
  expect(mockRefresh).toHaveBeenCalledTimes(1);
  expect(button('Find Match')).toBeEnabled();
  await act(async () => resolve());
  expect(mockNavigate).not.toHaveBeenCalled();
  expect((gameApi.joinGame as jest.Mock).mock.calls).toEqual([['alpha', 'viewer']]);
});

it('submits once even if two public cards fire before the disabled state renders', async () => {
  lobby();
  const first = join();
  const second = join('beta');
  await act(async () => {
    first.click();
    second.click();
  });
  expect((gameApi.joinGame as jest.Mock).mock.calls).toEqual([['alpha', 'viewer']]);
  expect(mockNavigate.mock.calls).toEqual([['/game/alpha']]);
});

it('retires the seat deadline when the player leaves the lobby', async () => {
  jest.useFakeTimers();
  (gameApi.joinGame as jest.Mock).mockReturnValueOnce(new Promise(() => {}));
  const view = lobby();
  const scheduled = jest.spyOn(globalThis, 'setTimeout');
  const cleared = jest.spyOn(globalThis, 'clearTimeout');
  try {
    fireEvent.click(join());
    expect(screen.getByText(/waiting for seat confirmation/i)).toHaveAttribute('role', 'status');
    const index = scheduled.mock.calls.findIndex(([, ms]) => ms === 30_000);
    expect(index).toBeGreaterThanOrEqual(0);
    const deadline = scheduled.mock.results[index].value;
    expect(cleared).not.toHaveBeenCalledWith(deadline);
    await act(async () => view.unmount());
    expect(cleared).toHaveBeenCalledWith(deadline);
    jest.runAllTicks();
    expect(jest.getTimerCount()).toBe(0);
  } finally {
    scheduled.mockRestore();
    cleared.mockRestore();
  }
  expect(mockRefresh).not.toHaveBeenCalled();
  expect(gameApi.leaveGame).not.toHaveBeenCalled();
});

it.each(['seat', 'search'])(
  'sends only the first request when %s fires first in one render',
  async (first) => {
    const { socket } = lobby();
    fireEvent.click(button('Find Match'));
    const search = button('Start Searching');
    const seat = join();
    await act(async () => {
      (first === 'seat' ? seat : search).click();
      (first === 'seat' ? search : seat).click();
    });
    expect(gameApi.joinGame).toHaveBeenCalledTimes(first === 'seat' ? 1 : 0);
    expect(socket.emit).toHaveBeenCalledTimes(first === 'search' ? 1 : 0);
  }
);

it.each(['pending', 'confirmed'])(
  'keeps a %s rated ticket ahead of public seats when a status omits membership',
  async (stage) => {
    const { event, socket } = lobby();
    fireEvent.click(button('Find Match'));
    fireEvent.click(button('Start Searching'));
    if (stage === 'confirmed') event('matchmaking-status', { inQueue: true });

    event('matchmaking-status', { queuePosition: 2 });
    await act(async () => {
      fireEvent.click(join());
    });
    event('match-found', { gameId: 'cm12345678901234567890123' });

    expect(gameApi.joinGame).not.toHaveBeenCalled();
    expect(mockNavigate.mock.calls).toEqual([['/game/cm12345678901234567890123']]);
    expect(socket.disconnect).toHaveBeenCalledTimes(1);
    expect(join('beta')).toBeDisabled();
  }
);

it('allows a public seat again after an explicit negative queue status', async () => {
  const { event } = lobby();
  fireEvent.click(button('Find Match'));
  fireEvent.click(button('Start Searching'));
  event('matchmaking-status', { inQueue: true });
  event('matchmaking-status', { inQueue: false });
  await act(async () => {
    fireEvent.click(join());
  });
  expect((gameApi.joinGame as jest.Mock).mock.calls).toEqual([['alpha', 'viewer']]);
  expect(mockNavigate.mock.calls).toEqual([['/game/alpha']]);
});
