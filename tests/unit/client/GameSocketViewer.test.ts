import { io, Manager } from 'socket.io-client';
import { SocketGameConnection } from '../../../src/client/services/GameConnection';
import { refreshAccessToken } from '../../../src/client/services/api';

jest.mock('socket.io-client', () => ({
  ...jest.requireActual('socket.io-client'),
  io: jest.fn(),
}));
jest.mock('../../../src/client/services/api', () => ({
  ...jest.requireActual('../../../src/client/services/api'),
  refreshAccessToken: jest.fn(),
}));

const token = (userId: string, generation = 1) =>
  'test.' + btoa(JSON.stringify({ userId, generation })) + '.sig';
const original = token('first');
const renewal = token('first', 2);
const other = token('second');
const denied = new Error('Authentication required');
let game: SocketGameConnection;

beforeEach(() => {
  jest.mocked(io).mockReset();
  jest.mocked(refreshAccessToken).mockReset();
  localStorage.setItem('token', original);
});
afterEach(() => {
  game?.disconnect();
  localStorage.removeItem('token');
  jest.restoreAllMocks();
  jest.useRealTimers();
});

async function room() {
  // Exercise the real namespace and reconnect timer without a transport.
  const manager = new Manager({ autoConnect: false });
  const open = jest.fn().mockReturnThis();
  manager.open = open;
  manager._packet = jest.fn();
  const socket = manager.socket('/', { auth: { token: original } });
  jest.mocked(io).mockImplementation(() => socket.connect());
  const emit = jest.spyOn(socket, 'emit').mockReturnThis();
  const handlers = {
    onGameState: jest.fn(),
    onGameOver: jest.fn(),
    onChoiceRequired: jest.fn(),
    onChoiceCanceled: jest.fn(),
    onChatMessage: jest.fn(),
    onError: jest.fn(),
    onDisconnect: jest.fn(),
    onHeartbeat: jest.fn(),
    onRematchRequested: jest.fn(),
  };
  game = new SocketGameConnection(handlers);
  await game.connect('room');
  open.mockClear();
  const connect = jest.spyOn(socket, 'connect');
  const [reject] = socket.listeners('connect_error');
  const connected = [...socket.listeners('connect')];
  const join = () => {
    socket.connected = true;
    connected.forEach((fn) => fn());
  };
  return { manager, open, socket, connect, emit, handlers, reject, join };
}

it.each(['switch', 'logout', 'unreadable', 'blocked storage'])(
  'retires the room before a Manager reconnect on %s',
  async (reason) => {
    jest.useFakeTimers();
    const { manager, open, socket } = await room();
    if (reason === 'switch') localStorage.setItem('token', other);
    else if (reason === 'logout') localStorage.removeItem('token');
    else if (reason === 'unreadable') localStorage.setItem('token', 'broken');
    else
      jest.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
        throw new DOMException('Denied', 'SecurityError');
      });
    manager['reconnect']();
    jest.runOnlyPendingTimers();
    expect(open).not.toHaveBeenCalled();
    expect(socket.auth).toEqual({});
    expect(socket.active).toBe(false);
    expect(game.status).toBe('disconnected');
  }
);

it.each(['before', 'during'])(
  'does not adopt another account %s a namespace retry',
  async (stage) => {
    const { socket, connect, reject } = await room();
    if (stage === 'before') localStorage.setItem('token', other);
    jest.mocked(refreshAccessToken).mockImplementationOnce(async () => {
      localStorage.setItem('token', other);
      return other;
    });
    await reject(denied);
    expect(connect).not.toHaveBeenCalled();
    expect(refreshAccessToken).toHaveBeenCalledTimes(stage === 'before' ? 0 : 1);
    expect(socket.active).toBe(false);
  }
);

it('does not join under a replacement viewer or revive a retired handshake', async () => {
  const { join, emit } = await room();
  localStorage.setItem('token', other);
  join();
  localStorage.setItem('token', original);
  join();
  expect(emit).not.toHaveBeenCalled();
  expect(game.gameId).toBeNull();
});

it('ignores a transport error that arrives after the account has changed', async () => {
  const { handlers, reject, socket } = await room();
  localStorage.setItem('token', other);
  await reject(new Error('transport error'));
  expect(handlers.onError).not.toHaveBeenCalled();
  expect(socket.active).toBe(false);
  expect(game.status).toBe('disconnected');
});

it('does not publish a copied heartbeat from the previous room', async () => {
  const { manager, handlers } = await room();
  const [ping] = manager.listeners('ping');
  ping();
  expect(handlers.onHeartbeat).toHaveBeenCalledTimes(1);
  game.disconnect();
  ping();
  expect(handlers.onHeartbeat).toHaveBeenCalledTimes(1);
});

it.each(['request_reconnect', 'player_choice_required', 'chat_message', 'rematch_requested'])(
  'retires queued %s before React sees an account switch',
  async (event) => {
    const { join, emit, handlers, socket } = await room();
    join();
    emit.mockClear();
    const [deliver] = socket.listeners(event);
    localStorage.setItem('token', other);
    deliver({});
    localStorage.setItem('token', original);
    deliver({});
    expect(emit).not.toHaveBeenCalled();
    expect(handlers.onChoiceRequired).not.toHaveBeenCalled();
    expect(handlers.onChatMessage).not.toHaveBeenCalled();
    expect(handlers.onRematchRequested).not.toHaveBeenCalled();
    expect(game.status).toBe('disconnected');
  }
);

it.each(['move_stack', 'recovery_slide'] as const)(
  'reports a sent %s only to the same viewer',
  async (type) => {
    const { join, emit } = await room();
    join();
    emit.mockClear();
    const move = {
      id: 'move',
      type,
      player: 1,
      from: { x: 1, y: 1 },
      to: { x: 1, y: 2 },
      timestamp: new Date(0),
      thinkTime: 1,
      moveNumber: 2,
    };
    localStorage.setItem('token', renewal);
    expect(game.submitMove(move)).toBe(true);
    expect(emit).toHaveBeenCalledTimes(1);
    if (type === 'recovery_slide') {
      expect(emit).toHaveBeenCalledWith('player_move_by_id', { gameId: 'room', moveId: 'move' });
    } else {
      expect(emit).toHaveBeenCalledWith('player_move', expect.objectContaining({ gameId: 'room' }));
    }
    emit.mockClear();
    localStorage.setItem('token', other);
    expect(game.submitMove(move)).toBe(false);
    expect(emit).not.toHaveBeenCalled();
    expect(game.gameId).toBeNull();
  }
);

it.each(['move', 'chat', 'rematch', 'fallback'])(
  'drops %s intended for a retired viewer',
  async (action) => {
    const { join, emit } = await room();
    join();
    emit.mockClear();
    localStorage.setItem('token', other);
    if (action === 'move') expect(game.submitMoveById('move')).toBe(false);
    if (action === 'chat') expect(game.sendChatMessage('hi')).toBe(false);
    if (action === 'rematch') game.respondToRematch('request', true);
    if (action === 'fallback') game.respondToAIFallback('offer', 'local');
    expect(emit).not.toHaveBeenCalled();
    expect(game.gameId).toBeNull();
  }
);

it.each(['rotation', 'refresh'])('keeps the room for same-user %s', async (stage) => {
  const { socket, reject, connect, emit, join } = await room();
  if (stage === 'rotation') localStorage.setItem('token', renewal);
  jest.mocked(refreshAccessToken).mockImplementationOnce(async () => {
    localStorage.setItem('token', renewal);
    return renewal;
  });
  await reject(denied);
  expect(socket.auth).toEqual({ token: renewal });
  expect(connect).toHaveBeenCalledTimes(1);
  expect(emit).not.toHaveBeenCalled();
  join();
  expect(emit).toHaveBeenCalledWith('join_game', { gameId: 'room' });
  expect(game.submitMoveById('move')).toBe(true);
  expect(emit).toHaveBeenCalledWith('player_move_by_id', { gameId: 'room', moveId: 'move' });
  expect(game.sendChatMessage('hi')).toBe(true);
  expect(emit).toHaveBeenCalledWith('chat_message', { gameId: 'room', text: 'hi' });
});

it('keeps a live transport on same-account Manager renewal', async () => {
  jest.useFakeTimers();
  const { manager, open, socket } = await room();
  localStorage.setItem('token', renewal);
  manager['reconnect']();
  jest.runOnlyPendingTimers();
  expect(open).toHaveBeenCalledTimes(1);
  expect(socket.auth).toEqual({ token: renewal });
  expect(socket.active).toBe(true);
  expect(game.status).toBe('reconnecting');
});

it('does not adopt another viewer on a same-room manual retry', async () => {
  const { join, socket } = await room();
  join();
  socket.connected = false;
  const [lost] = socket.listeners('disconnect');
  lost('transport close');
  localStorage.setItem('token', other);
  await game.connect('room');
  expect(io).toHaveBeenCalledTimes(1);
  expect(socket.active).toBe(false);
  expect(game.gameId).toBeNull();
});

it('blocks repeated Retry until the previous room is explicitly left', async () => {
  const { join, socket } = await room();
  join();
  localStorage.setItem('token', other);
  const [message] = socket.listeners('chat_message');
  message({});
  await game.connect('room');
  await game.connect('room');
  expect(io).toHaveBeenCalledTimes(1);
  expect(game.gameId).toBeNull();

  // Leaving the route clears the viewer restriction for the next visit.
  game.disconnect();
  await game.connect('room');
  expect(io).toHaveBeenCalledTimes(2);
  expect(io).toHaveBeenLastCalledWith(
    expect.any(String),
    expect.objectContaining({ auth: { token: other } })
  );
});
