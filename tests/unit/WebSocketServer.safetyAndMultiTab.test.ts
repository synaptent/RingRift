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
    getMessagesForGame: jest.fn().mockResolvedValue([]),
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
    userId,
    username: userId ? `name-${userId}` : undefined,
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

  it('leaves the previous game room cleanly when a socket joins a different game', async () => {
    const socket = createMockSocket('sock-switch', 'user-1');
    socket.gameId = 'game-A';
    mockSockets.set(socket.id, socket);
    wsServer.getGameRooms().set('game-A', new Set(['sock-switch']));

    mockGameFindUnique.mockResolvedValueOnce({
      id: 'game-B',
      allowSpectators: true,
      status: 'active',
      player1Id: 'user-1',
      player2Id: 'user-2',
      player3Id: null,
      player4Id: null,
    });
    mockGetOrCreateSession.mockResolvedValueOnce({
      getGameState: () => ({
        id: 'game-B',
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
      maybePerformAITurn: jest.fn().mockResolvedValue(undefined),
    });

    await (
      wsServer as unknown as {
        handleJoinGame: (s: MockSocket, id: string) => Promise<void>;
      }
    ).handleJoinGame(socket, 'game-B');

    expect(socket.leave).toHaveBeenCalledWith('game-A');
    expect(wsServer.getGameRooms().has('game-A')).toBe(false);
    expect(wsServer.getGameRooms().get('game-B')?.has('sock-switch')).toBe(true);
    expect(socket.gameId).toBe('game-B');
  });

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
