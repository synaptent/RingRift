/**
 * WebSocketServer.safetyAndMultiTab.test.ts
 *
 * Regression tests for:
 * 1. matchmaking:join clearing its DB timeout timer on fast resolution,
 *    not logging false timeout warnings when user is null, and falling back
 *    to 1200 on non-finite DB ratings.
 * 2. handleJoinGame leaving the previous game room when switching directly
 *    from gameA to gameB.
 * 3. terminateUserSessions disconnecting ALL live sockets/tabs for a user
 *    (not only the latest socket in userSockets) and terminating sessions
 *    across all joined games.
 * 4. player_choice_response rejecting replies when gameStatus !== 'active'.
 */

import { WebSocketServer } from '../../src/server/websocket/server';
import { logger } from '../../src/server/utils/logger';

const mockUserFindUnique = jest.fn();
const mockGameFindUnique = jest.fn();

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: () => ({
    user: { findUnique: mockUserFindUnique },
    game: { findUnique: mockGameFindUnique },
  }),
}));

jest.mock('../../src/server/utils/logger', () => ({
  logger: {
    info: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
    debug: jest.fn(),
  },
}));

const mockGetMessages = jest.fn().mockResolvedValue([]);
const mockAddToQueue = jest.fn().mockResolvedValue(undefined);
const mockRemoveFromQueue = jest.fn().mockResolvedValue(undefined);

jest.mock('../../src/server/services/PersistentMatchmakingService', () => ({
  PersistentMatchmakingService: jest.fn().mockImplementation(() => ({
    addToQueue: mockAddToQueue,
    removeFromQueue: mockRemoveFromQueue,
    shutdown: jest.fn().mockResolvedValue(undefined),
  })),
}));

jest.mock('../../src/server/websocket/rateLimits', () => ({
  checkChatRateLimit: jest.fn().mockResolvedValue(true),
  checkMatchmakingRateLimit: jest.fn().mockResolvedValue(true),
  checkDiagnosticRateLimit: jest.fn().mockReturnValue(true),
  sweepExpiredInMemoryRateLimitCounters: jest.fn(),
  __testInMemoryCounters: {},
}));

jest.mock('../../src/server/services/ChatPersistenceService', () => ({
  getChatPersistenceService: () => ({
    getMessagesForGame: mockGetMessages,
    saveMessage: jest.fn(),
  }),
}));

const mockGetSession = jest.fn();
const mockGetOrCreateSession = jest.fn();
const mockWithGameLock = jest.fn(async (_gameId: string, op: () => Promise<unknown>) => op());

jest.mock('../../src/server/game/GameSessionManager', () => ({
  GameSessionManager: jest.fn().mockImplementation(() => ({
    getOrCreateSession: mockGetOrCreateSession,
    getSession: mockGetSession,
    hasSession: jest.fn().mockReturnValue(true),
    withGameLock: mockWithGameLock,
    shutdown: jest.fn().mockResolvedValue(undefined),
  })),
}));

const mockSockets = new Map<string, MockSocket>();
let connectionHandler: ((socket: MockSocket) => void) | null = null;

interface MockSocket {
  id: string;
  userId?: string;
  username?: string;
  gameId?: string;
  connected: boolean;
  disconnected: boolean;
  emit: jest.Mock;
  disconnect: jest.Mock;
  join: jest.Mock;
  leave: jest.Mock;
  rooms: Set<string>;
  on: jest.Mock;
  to: jest.Mock;
  handlers: Map<string, (...args: unknown[]) => unknown>;
}

function createMockSocket(id: string, userId?: string): MockSocket {
  const handlers = new Map<string, (...args: unknown[]) => unknown>();
  const socket: MockSocket = {
    id,
    ...(userId ? { userId, username: `name-${userId}` } : {}),
    connected: true,
    disconnected: false,
    emit: jest.fn(),
    disconnect: jest.fn(() => {
      socket.connected = false;
      socket.disconnected = true;
    }),
    join: jest.fn().mockResolvedValue(undefined),
    leave: jest.fn().mockResolvedValue(undefined),
    rooms: new Set<string>(),
    on: jest.fn((event: string, fn: (...args: unknown[]) => unknown) => {
      handlers.set(event, fn);
    }),
    to: jest.fn(() => ({ emit: jest.fn() })),
    handlers,
  };
  return socket;
}

jest.mock('socket.io', () => {
  class FakeSocketIOServer {
    public use = jest.fn();
    public on = jest.fn((event: string, handler: (socket: MockSocket) => void) => {
      if (event === 'connection') {
        connectionHandler = handler;
      }
    });
    public to = jest.fn(() => ({ emit: jest.fn() }));
    public close = jest.fn((cb?: (err?: Error) => void) => {
      cb?.();
      return Promise.resolve();
    });
    public sockets = {
      adapter: { rooms: new Map<string, Set<string>>() },
      sockets: mockSockets,
    };
  }
  return { Server: FakeSocketIOServer };
});

describe('WebSocketServer safety and multi-tab regressions', () => {
  let wsServer: WebSocketServer;

  beforeEach(() => {
    jest.clearAllMocks();
    mockSockets.clear();
    connectionHandler = null;
    wsServer = new WebSocketServer({} as never);
  });

  afterEach(async () => {
    await wsServer.shutdown();
  });

  it('clears the matchmaking DB timeout timer, avoids false timeout log on null user, and guards non-finite rating', async () => {
    const clearTimeoutSpy = jest.spyOn(global, 'clearTimeout');
    const socket = createMockSocket('sock-mm-1', 'user-mm');
    mockSockets.set(socket.id, socket);
    connectionHandler?.(socket);

    const joinHandler = socket.handlers.get('matchmaking:join');
    expect(joinHandler).toBeDefined();

    // Case 1: DB returns null (missing user record) — must NOT log timeout warning, MUST clear timeout.
    mockUserFindUnique.mockResolvedValueOnce(null);
    await joinHandler?.({
      preferences: {
        boardType: 'square8',
        ratingRange: { min: 1000, max: 1400 },
        timeControl: { min: 300, max: 600 },
      },
    });

    expect(clearTimeoutSpy).toHaveBeenCalled();
    expect(logger.warn).not.toHaveBeenCalledWith(
      expect.stringContaining('timed out'),
      expect.anything()
    );
    expect(mockAddToQueue).toHaveBeenLastCalledWith(
      'user-mm',
      'sock-mm-1',
      expect.anything(),
      1200
    );

    // Case 2: DB returns NaN rating — must fall back to 1200.
    mockUserFindUnique.mockResolvedValueOnce({ rating: Number.NaN });
    await joinHandler?.({
      preferences: {
        boardType: 'square8',
        ratingRange: { min: 1000, max: 1400 },
        timeControl: { min: 300, max: 600 },
      },
    });
    expect(mockAddToQueue).toHaveBeenLastCalledWith(
      'user-mm',
      'sock-mm-1',
      expect.anything(),
      1200
    );
    clearTimeoutSpy.mockRestore();
  });

  function switchingPlayer() {
    mockGetSession.mockReset();
    const ai = jest.fn().mockResolvedValue(undefined);
    const socket = createMockSocket('sock-switch', 'user-1');
    socket.gameId = 'game-A';
    mockSockets.set(socket.id, socket);
    wsServer.getGameRooms().set('game-A', new Set(['sock-switch']));

    mockGameFindUnique.mockImplementation(async ({ where }) => ({
      id: where.id,
      allowSpectators: true,
      status: 'active',
      player1Id: 'user-1',
      player2Id: 'user-2',
      player3Id: null,
      player4Id: null,
    }));
    const load = async (id: string) => ({
      getGameState: () => ({
        id,
        gameStatus: 'active',
        currentPhase: 'ring_placement',
        currentPlayer: 1,
        players: [{ id: 'user-1', username: 'u1', type: 'human', playerNumber: 1 }],
        spectators: [],
        board: {
          type: 'square8',
          stacks: new Map(),
          markers: new Map(),
          collapsedSpaces: new Map(),
          territories: new Map(),
          formedLines: [],
          eliminatedRings: {},
          size: 8,
        },
      }),
      getValidMoves: () => [],
      maybePerformAITurn: ai,
    });
    mockGetOrCreateSession.mockImplementation(load);

    const server = wsServer as unknown as {
      handleJoinGame: (s: MockSocket, id: string) => Promise<void>;
      leaveGame: (s: MockSocket, id: string) => Promise<void>;
    };
    socket.rooms.add('game-A');
    socket.join.mockImplementation(async (id: string) => {
      socket.rooms.add(id);
    });
    socket.leave.mockImplementation(async (id: string) => {
      socket.rooms.delete(id);
    });
    return {
      socket,
      ai,
      load,
      join: (id = 'game-B') => server.handleJoinGame(socket, id),
      leave: (id = 'game-B', peer = socket) => server.leaveGame(peer, id),
    };
  }

  const message = {
    id: 'synthetic-message',
    gameId: 'game-B',
    userId: 'user-1',
    username: 'u1',
    message: 'Hello',
    createdAt: new Date('2026-12-29T00:00:00Z'),
  };

  it('leaves the previous room and sends history to the current join', async () => {
    const { socket, join } = switchingPlayer();
    mockGetMessages.mockResolvedValueOnce([message]);
    await join();
    expect(socket.leave).toHaveBeenCalledWith('game-A');
    expect(wsServer.getGameRooms().has('game-A')).toBe(false);
    expect(wsServer.getGameRooms().get('game-B')?.has('sock-switch')).toBe(true);
    expect(socket.gameId).toBe('game-B');
    expect(socket.rooms).toEqual(new Set(['game-B']));
    expect(socket.emit).toHaveBeenCalledWith('chat_history', {
      gameId: 'game-B',
      messages: [{ ...message, createdAt: message.createdAt.toISOString() }],
    });
  });

  it.each(['cancel', 'disconnect', 'failure', 'switch again'])(
    'does not keep a provisional subscription after %s during departure',
    async (mode) => {
      const { socket, join, leave, ai } = switchingPlayer();
      let next: Promise<void> | undefined;
      socket.leave.mockImplementationOnce(async () => {
        if (mode === 'failure') throw new Error('adapter unavailable');
        if (mode === 'cancel') await leave();
        if (mode === 'disconnect') socket.disconnect();
        if (mode === 'switch again') next = join('game-C');
        socket.rooms.delete('game-A');
      });
      if (mode === 'failure') await expect(join()).rejects.toThrow('adapter unavailable');
      else await join();
      await next;

      const remaining =
        mode === 'failure' ? 'game-A' : mode === 'switch again' ? 'game-C' : undefined;
      expect(socket.gameId).toBe(remaining);
      expect(socket.rooms).toEqual(new Set(remaining ? [remaining] : []));
      expect(wsServer.getGameRooms().has('game-B')).toBe(false);
      expect(mockGetMessages).not.toHaveBeenCalledWith('game-B');
      if (remaining) expect(wsServer.getGameRooms().get(remaining)?.has(socket.id)).toBe(true);
      if (mode !== 'switch again') {
        expect(ai).not.toHaveBeenCalled();
        expect(socket.emit).not.toHaveBeenCalled();
      }
    }
  );

  function gate() {
    let entered!: () => void;
    let release!: () => void;
    const started = new Promise<void>((resolve) => {
      entered = resolve;
    });
    const completion = new Promise<void>((resolve) => {
      release = resolve;
    });
    return {
      started,
      release,
      wait() {
        entered();
        return completion;
      },
    };
  }

  it.each([
    ['game-B', false],
    ['game-C', false],
    ['game-B', true],
    ['game-C', true],
  ] as const)(
    'keeps the latest valid room when %s finishes first and B repeated is %s',
    async (first, repeat) => {
      const { socket, join, load } = switchingPlayer();
      const b = gate();
      const c = gate();
      mockGetOrCreateSession.mockImplementation(async (id: string) => {
        await (id === 'game-B' ? b : c).wait();
        return load(id);
      });
      const earlier = join();
      const later = join('game-C');
      await Promise.all([b.started, c.started]);
      if (repeat) await join();
      (first === 'game-B' ? b : c).release();
      await (first === 'game-B' ? earlier : later);
      (first === 'game-B' ? c : b).release();
      await Promise.all([earlier, later]);
      expect(mockGetOrCreateSession).toHaveBeenCalledTimes(2);
      const winner = repeat ? 'game-B' : 'game-C';
      expect(socket.gameId).toBe(winner);
      expect(socket.rooms).toEqual(new Set([winner]));
      expect(wsServer.getGameRooms().get(winner)?.has(socket.id)).toBe(true);
      expect(wsServer.getGameRooms().has(repeat ? 'game-C' : 'game-B')).toBe(false);
    }
  );

  it('stays in the original room when it is requested again before the switch completes', async () => {
    const { socket, join, load } = switchingPlayer();
    const b = gate();
    const a = gate();
    mockGetOrCreateSession.mockImplementation(async (id: string) => {
      await (id === 'game-B' ? b : a).wait();
      return load(id);
    });
    const switching = join();
    await b.started;
    const staying = join('game-A');
    await a.started;
    b.release();
    await switching;
    a.release();
    await staying;
    expect(socket.gameId).toBe('game-A');
    expect(socket.rooms).toEqual(new Set(['game-A']));
  });

  it('keeps an already registered room when its join is repeated during chat loading', async () => {
    const { socket, join, load } = switchingPlayer();
    const history = gate();
    const c = gate();
    mockGetMessages.mockImplementationOnce(async () => {
      await history.wait();
      return [message];
    });
    const active = join();
    await history.started;
    mockGetOrCreateSession.mockImplementationOnce(async (id: string) => {
      await c.wait();
      return load(id);
    });
    const later = join('game-C');
    await c.started;
    await join();
    c.release();
    await later;
    history.release();
    await active;
    expect(socket.gameId).toBe('game-B');
    expect(socket.rooms).toEqual(new Set(['game-B']));
    expect(socket.emit).toHaveBeenCalledWith('chat_history', expect.anything());
  });

  it('keeps the latest switch when the earlier lookup finishes during departure', async () => {
    const { socket, join, load } = switchingPlayer();
    const b = gate();
    const leaving = gate();
    mockGetOrCreateSession.mockImplementationOnce(async (id: string) => {
      await b.wait();
      return load(id);
    });
    socket.leave.mockImplementationOnce(async (id: string) => {
      await leaving.wait();
      socket.rooms.delete(id);
    });
    const earlier = join();
    await b.started;
    const later = join('game-C');
    await leaving.started;
    b.release();
    await new Promise<void>((resolve) => setImmediate(resolve));
    expect(socket.join).toHaveBeenCalledWith('game-B');
    leaving.release();
    await Promise.all([earlier, later]);
    expect(socket.gameId).toBe('game-C');
    expect(socket.rooms).toEqual(new Set(['game-C']));
    expect(wsServer.getGameRooms().has('game-B')).toBe(false);
  });

  it.each(['before', 'during'])(
    'rolls back switches requested %s a failed departure, then allows a retry',
    async (when) => {
      const { socket, join, ai } = switchingPlayer();
      const leaving = gate();
      socket.leave.mockImplementationOnce(async () => {
        await leaving.wait();
        throw new Error('adapter unavailable');
      });
      const first = join();
      if (when === 'during') await leaving.started;
      const second = join('game-C');
      await leaving.started;
      const outcomes = Promise.allSettled([first, second]);
      await new Promise<void>((resolve) => setImmediate(resolve));
      leaving.release();
      expect((await outcomes).map((result) => result.status)).toEqual(['rejected', 'rejected']);
      expect(socket.rooms).toEqual(new Set(['game-A']));
      expect(socket.gameId).toBe('game-A');
      expect(wsServer.getGameRooms()).toEqual(new Map([['game-A', new Set([socket.id])]]));
      expect(socket.emit).not.toHaveBeenCalled();
      expect(ai).not.toHaveBeenCalled();
      await join('game-C');
      expect(socket.rooms).toEqual(new Set(['game-C']));
      expect(socket.gameId).toBe('game-C');
    }
  );

  it.each(['success', 'AI failure', 'leave failure'])(
    'reconciles a rejoin to the departing room after %s',
    async (outcome) => {
      const { socket, join, ai } = switchingPlayer();
      if (outcome === 'AI failure') ai.mockRejectedValue(new Error('AI unavailable'));
      const leaving = gate();
      socket.leave.mockImplementationOnce(async (id: string) => {
        await leaving.wait();
        if (outcome === 'leave failure') throw new Error('adapter unavailable');
        socket.rooms.delete(id);
      });
      const first = join();
      await leaving.started;
      const back = join('game-A');
      await new Promise<void>((resolve) => setImmediate(resolve));
      leaving.release();
      if (outcome === 'AI failure') {
        await Promise.allSettled([first, back]);
        await expect(back).rejects.toThrow('AI unavailable');
        expect(socket.gameId).toBeUndefined();
        expect(socket.rooms.size).toBe(0);
        expect(wsServer.getGameRooms().size).toBe(0);
        return;
      }
      if (outcome === 'leave failure') {
        const results = await Promise.allSettled([first, back]);
        expect(results.map((result) => result.status)).toEqual(['rejected', 'rejected']);
        expect(socket.leave.mock.calls.filter(([id]) => id === 'game-A')).toHaveLength(1);
      } else await Promise.all([first, back]);
      expect(socket.gameId).toBe('game-A');
      expect(socket.rooms).toEqual(new Set(['game-A']));
      expect(wsServer.getGameRooms()).toEqual(new Map([['game-A', new Set([socket.id])]]));
    }
  );

  it.each(['success', 'AI failure'])(
    'owns a fresh join after a provisional subscription was canceled (%s)',
    async (outcome) => {
      const { socket, join, leave, ai } = switchingPlayer();
      const leaving = gate();
      socket.leave.mockImplementationOnce(async (id: string) => {
        await leaving.wait();
        socket.rooms.delete(id);
      });
      if (outcome === 'AI failure') ai.mockRejectedValueOnce(new Error('AI unavailable'));
      const first = join();
      await leaving.started;
      expect(socket.rooms.has('game-B')).toBe(true);
      await leave();
      // A real per-game lock runs the second callback only after the
      // canceled callback has undone its temporary adapter subscription.
      mockWithGameLock.mockImplementationOnce(async (_, run) => {
        await first;
        return run();
      });
      const retry = join();
      leaving.release();
      if (outcome === 'AI failure') {
        await expect(retry).rejects.toThrow('AI unavailable');
        expect(socket.gameId).toBeUndefined();
        expect(socket.rooms.size).toBe(0);
        expect(wsServer.getGameRooms().size).toBe(0);
      } else {
        await retry;
        expect(socket.gameId).toBe('game-B');
        expect(socket.rooms).toEqual(new Set(['game-B']));
        expect(wsServer.getGameRooms().get('game-B')).toEqual(new Set([socket.id]));
      }
      expect(ai).toHaveBeenCalledTimes(1);
    }
  );

  it.each(['left', 'disconnected'])(
    'only tracks the surviving socket when one of two tabs has %s during a failed leave',
    async (mode) => {
      const { socket, join, leave } = switchingPlayer();
      const tab = createMockSocket('tab', 'user-1');
      tab.gameId = 'game-A';
      wsServer.getGameRooms().get('game-A')?.add(tab.id);
      socket.leave.mockImplementationOnce(async () => {
        if (mode === 'left') {
          await leave('game-A', tab);
        } else {
          socket.disconnect();
          socket.rooms.clear();
        }
        throw new Error('adapter unavailable');
      });
      await expect(join()).rejects.toThrow('adapter unavailable');
      expect(wsServer.getGameRooms().get('game-A')).toEqual(
        new Set([mode === 'left' ? socket.id : tab.id])
      );
    }
  );

  it('preserves a valid pending join if the later request is refused', async () => {
    const { socket, join, load } = switchingPlayer();
    mockGetOrCreateSession.mockImplementationOnce(async (id: string) => {
      mockGameFindUnique.mockResolvedValueOnce(null);
      await expect(join('game-C')).rejects.toThrow('Game not found');
      return load(id);
    });
    await join();
    expect(socket.gameId).toBe('game-B');
    expect(socket.rooms).toEqual(new Set(['game-B']));
  });

  it('does not fetch history for a player who left during the AI turn', async () => {
    const { join, ai, leave } = switchingPlayer();
    ai.mockImplementationOnce(leave);
    await join();
    expect(mockGetMessages).not.toHaveBeenCalled();
  });

  it.each(['leave', 'rejoin', 'disconnect'])(
    'drops an obsolete history response after %s',
    async (mode) => {
      const { socket, join, leave } = switchingPlayer();
      mockGetMessages.mockImplementationOnce(async () => {
        if (mode === 'disconnect') socket.disconnect();
        else await leave();
        if (mode === 'rejoin') await join();
        return [message];
      });
      await join();
      expect(mockGetMessages).toHaveBeenCalledWith('game-B');
      expect(socket.emit).not.toHaveBeenCalledWith('chat_history', expect.anything());
      if (mode === 'rejoin') expect(socket.rooms.has('game-B')).toBe(true);
    }
  );

  it('disconnects ALL live tabs/sockets of a terminated user and cleans all room memberships', () => {
    const tab1 = createMockSocket('sock-tab-1', 'banned-user');
    const tab2 = createMockSocket('sock-tab-2', 'banned-user');
    const other = createMockSocket('sock-other', 'innocent-user');

    tab1.gameId = 'game-1';
    tab2.gameId = 'game-2';
    for (const s of [tab1, tab2, other]) {
      mockSockets.set(s.id, s);
      connectionHandler?.(s);
    }

    const session1 = {
      getGameState: () => ({
        gameStatus: 'active',
        players: [{ id: 'banned-user', type: 'human', playerNumber: 1 }],
      }),
      terminate: jest.fn(),
    };
    const session2 = {
      getGameState: () => ({
        gameStatus: 'active',
        players: [{ id: 'banned-user', type: 'human', playerNumber: 1 }],
      }),
      terminate: jest.fn(),
    };
    mockGetSession.mockImplementation((id: string) =>
      id === 'game-1' ? session1 : id === 'game-2' ? session2 : undefined
    );

    wsServer.getGameRooms().set('game-1', new Set(['sock-tab-1']));
    wsServer.getGameRooms().set('game-2', new Set(['sock-tab-2', 'sock-other']));

    const count = wsServer.terminateUserSessions('banned-user', 'Account banned');

    expect(count).toBe(2);
    expect(tab1.disconnect).toHaveBeenCalledWith(true);
    expect(tab2.disconnect).toHaveBeenCalledWith(true);
    expect(other.disconnect).not.toHaveBeenCalled();
    expect(session1.terminate).toHaveBeenCalledWith('session_cleanup');
    expect(session2.terminate).toHaveBeenCalledWith('session_cleanup');
    expect(wsServer.getGameRooms().has('game-1')).toBe(false);
    expect(wsServer.getGameRooms().get('game-2')?.has('sock-tab-2')).toBe(false);
    expect(wsServer.getGameRooms().get('game-2')?.has('sock-other')).toBe(true);
  });

  it('rejects player_choice_response when the game is no longer active', () => {
    const socket = createMockSocket('sock-choice', 'user-1');
    socket.gameId = 'game-done';
    mockSockets.set(socket.id, socket);
    connectionHandler?.(socket);

    const handleChoiceResponse = jest.fn().mockReturnValue(true);
    mockGetSession.mockReturnValueOnce({
      getGameState: () => ({
        gameStatus: 'completed',
        spectators: [],
        players: [{ id: 'user-1', type: 'human', playerNumber: 1 }],
      }),
      getInteractionHandler: () => ({ handleChoiceResponse }),
    });

    const choiceHandler = socket.handlers.get('player_choice_response');
    expect(choiceHandler).toBeDefined();
    choiceHandler?.({
      choiceId: 'c1',
      playerNumber: 1,
      choiceType: 'line_order',
      selectedOption: { moveId: 'm1' },
    });

    expect(handleChoiceResponse).not.toHaveBeenCalled();
    expect(socket.emit).toHaveBeenCalledWith(
      'error',
      expect.objectContaining({
        code: 'CHOICE_REJECTED',
        event: 'player_choice_response',
      })
    );
  });
});
