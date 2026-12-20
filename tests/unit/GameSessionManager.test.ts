/**
 * Tests for GameSessionManager.
 *
 * This file covers:
 * - Session creation and retrieval (getOrCreateSession, getSession)
 * - Session removal with status gauge updates
 * - Distributed locking (withGameLock)
 * - Concurrent operation handling
 */

import { Server as SocketIOServer } from 'socket.io';
import { GameSessionManager } from '../../src/server/game/GameSessionManager';
import { GameSession } from '../../src/server/game/GameSession';

// Mock GameSession
jest.mock('../../src/server/game/GameSession', () => ({
  GameSession: jest.fn().mockImplementation((gameId: string) => ({
    gameId,
    initialize: jest.fn().mockResolvedValue(undefined),
    getSessionStatusSnapshot: jest.fn(() => ({ kind: 'active_turn' })),
    terminate: jest.fn(),
    getGameState: jest.fn(() => ({
      id: gameId,
      gameStatus: 'active',
      players: [],
    })),
  })),
}));

// Mock PythonRulesClient
jest.mock('../../src/server/services/PythonRulesClient', () => ({
  PythonRulesClient: jest.fn().mockImplementation(() => ({
    evaluateMove: jest.fn(),
    healthCheck: jest.fn(),
  })),
}));

// Mock MetricsService
jest.mock('../../src/server/services/MetricsService', () => ({
  getMetricsService: () => ({
    updateGameSessionStatusCurrent: jest.fn(),
    recordGameSessionStatusTransition: jest.fn(),
    recordLockAcquisition: jest.fn(),
    recordLockHoldDuration: jest.fn(),
    recordLockContentionRetry: jest.fn(),
  }),
}));

// Mock Redis cache service
const mockAcquireLock = jest.fn();
const mockReleaseLock = jest.fn();
const mockExtendLock = jest.fn();

jest.mock('../../src/server/cache/redis', () => ({
  getCacheService: jest.fn(() => ({
    acquireLock: mockAcquireLock,
    releaseLock: mockReleaseLock,
    extendLock: mockExtendLock,
  })),
}));

const createMockIo = (): SocketIOServer =>
  ({
    to: jest.fn().mockReturnThis(),
    emit: jest.fn(),
    sockets: {
      adapter: {
        rooms: new Map(),
      },
      sockets: new Map(),
    },
  }) as any;

describe('GameSessionManager', () => {
  let io: SocketIOServer;
  let userSockets: Map<string, string>;
  let manager: GameSessionManager;

  beforeEach(() => {
    jest.clearAllMocks();
    io = createMockIo();
    userSockets = new Map();
    manager = new GameSessionManager(io, userSockets);
    mockAcquireLock.mockResolvedValue(true);
    mockReleaseLock.mockResolvedValue(undefined);
    mockExtendLock.mockResolvedValue(true);
  });

  describe('getOrCreateSession', () => {
    it('creates new session for unknown gameId', async () => {
      const session = await manager.getOrCreateSession('game-1');

      expect(session).toBeDefined();
      expect(session.gameId).toBe('game-1');
      // 5th arg is withLockForGame function
      expect(GameSession).toHaveBeenCalledWith(
        'game-1',
        io,
        expect.anything(),
        userSockets,
        expect.any(Function)
      );
      expect(session.initialize).toHaveBeenCalled();
    });

    it('returns existing session for known gameId', async () => {
      const session1 = await manager.getOrCreateSession('game-1');
      const session2 = await manager.getOrCreateSession('game-1');

      expect(session1).toBe(session2);
      expect(GameSession).toHaveBeenCalledTimes(1);
    });

    it('creates separate sessions for different gameIds', async () => {
      const session1 = await manager.getOrCreateSession('game-1');
      const session2 = await manager.getOrCreateSession('game-2');

      expect(session1).not.toBe(session2);
      expect(session1.gameId).toBe('game-1');
      expect(session2.gameId).toBe('game-2');
      expect(GameSession).toHaveBeenCalledTimes(2);
    });
  });

  describe('getSession', () => {
    it('returns undefined for unknown gameId', () => {
      const session = manager.getSession('unknown-game');

      expect(session).toBeUndefined();
    });

    it('returns session for known gameId', async () => {
      await manager.getOrCreateSession('game-1');
      const session = manager.getSession('game-1');

      expect(session).toBeDefined();
      expect(session?.gameId).toBe('game-1');
    });
  });

  describe('removeSession', () => {
    it('removes existing session', async () => {
      await manager.getOrCreateSession('game-1');
      expect(manager.getSession('game-1')).toBeDefined();

      manager.removeSession('game-1');

      expect(manager.getSession('game-1')).toBeUndefined();
    });

    it('handles removal of non-existent session gracefully', () => {
      // Should not throw
      expect(() => manager.removeSession('non-existent')).not.toThrow();
    });

    it('calls getSessionStatusSnapshot on removal', async () => {
      const session = await manager.getOrCreateSession('game-1');

      manager.removeSession('game-1');

      // Verify snapshot was called to get status for metrics
      expect(session.getSessionStatusSnapshot).toHaveBeenCalled();
    });
  });

  describe('withGameLock', () => {
    it('acquires and releases lock for operation', async () => {
      const operation = jest.fn().mockResolvedValue('result');

      const result = await manager.withGameLock('game-1', operation);

      expect(result).toBe('result');
      // P0 FIX: Lock TTL increased from 5s to 15s. Each holder gets its own
      // token, and only that token releases the lock.
      expect(mockAcquireLock).toHaveBeenCalledWith('lock:game:game-1', 15, expect.any(String));
      const token = mockAcquireLock.mock.calls[0][2];
      expect(operation).toHaveBeenCalled();
      expect(mockReleaseLock).toHaveBeenCalledWith('lock:game:game-1', token);
    });

    it('releases lock even if operation throws', async () => {
      const operation = jest.fn().mockRejectedValue(new Error('Operation failed'));

      await expect(manager.withGameLock('game-1', operation)).rejects.toThrow('Operation failed');

      expect(mockAcquireLock).toHaveBeenCalled();
      expect(mockReleaseLock).toHaveBeenCalled();
    });

    it('retries lock acquisition on failure', async () => {
      mockAcquireLock
        .mockResolvedValueOnce(false)
        .mockResolvedValueOnce(false)
        .mockResolvedValueOnce(true);

      const operation = jest.fn().mockResolvedValue('result');

      const result = await manager.withGameLock('game-1', operation);

      expect(result).toBe('result');
      expect(mockAcquireLock).toHaveBeenCalledTimes(3);
    });

    it('throws "busy" once the wait budget runs out', async () => {
      mockAcquireLock.mockResolvedValue(false);
      manager.lockMaxWaitMs = 600;

      const operation = jest.fn().mockResolvedValue('result');

      await expect(manager.withGameLock('game-1', operation)).rejects.toThrow(
        'Game is busy, please try again'
      );

      expect(mockAcquireLock.mock.calls.length).toBeGreaterThan(1);
      expect(operation).not.toHaveBeenCalled();
    });

    it('keeps the lock alive while a long operation runs', async () => {
      manager.lockTtlSeconds = 0.03; // heartbeat every 10 ms
      // Operation finishes only after the heartbeat has called extendLock (no CPU-timing race).
      let onExtend: () => void = () => {};
      const extended = new Promise<void>((r) => {
        onExtend = r;
      });
      mockExtendLock.mockImplementation(async () => {
        onExtend();
        return true;
      });
      const operation = jest.fn(
        () =>
          new Promise((resolve, reject) => {
            const safety = setTimeout(
              () => reject(new Error('extendLock was never called by the heartbeat')),
              5000
            );
            void extended.then(() => {
              clearTimeout(safety);
              resolve('done');
            });
          })
      );

      await expect(manager.withGameLock('game-1', operation)).resolves.toBe('done');

      const token = mockAcquireLock.mock.calls[0][2];
      expect(mockExtendLock).toHaveBeenCalledWith('lock:game:game-1', token, 0.03);
    });

    it('runs same-game operations one at a time without Redis', async () => {
      const redisModule = require('../../src/server/cache/redis');
      redisModule.getCacheService.mockReturnValue(null);
      try {
        const order: string[] = [];
        const slow = () =>
          new Promise<void>((r) =>
            setTimeout(() => {
              order.push('first-end');
              r();
            }, 30)
          );
        const a = manager.withGameLock('game-1', async () => {
          order.push('first-start');
          await slow();
        });
        const b = manager.withGameLock('game-1', async () => {
          order.push('second-start');
        });
        await Promise.all([a, b]);
        expect(order).toEqual(['first-start', 'first-end', 'second-start']);
      } finally {
        redisModule.getCacheService.mockImplementation(() => ({
          acquireLock: mockAcquireLock,
          releaseLock: mockReleaseLock,
          extendLock: mockExtendLock,
        }));
      }
    });

    it('a caller that gives up waiting does not let the next one skip the holder', async () => {
      const redisModule = require('../../src/server/cache/redis');
      redisModule.getCacheService.mockReturnValue(null);
      try {
        manager.lockMaxWaitMs = 20;
        let holderDone = false;
        let releaseHolder!: () => void;
        const holder = manager.withGameLock('game-1', async () => {
          await new Promise<void>((r) => (releaseHolder = r));
          holderDone = true;
        });
        await expect(manager.withGameLock('game-1', async () => 'x')).rejects.toThrow('busy');

        manager.lockMaxWaitMs = 10_000;
        let sawHolderDone: boolean | undefined;
        const next = manager.withGameLock('game-1', async () => {
          sawHolderDone = holderDone;
        });
        await new Promise((r) => setTimeout(r, 30));
        releaseHolder();
        await Promise.all([holder, next]);
        expect(sawHolderDone).toBe(true);
      } finally {
        redisModule.getCacheService.mockImplementation(() => ({
          acquireLock: mockAcquireLock,
          releaseLock: mockReleaseLock,
          extendLock: mockExtendLock,
        }));
      }
    });

    it('proceeds without lock when Redis is unavailable', async () => {
      // Mock getCacheService to return null
      const redisModule = require('../../src/server/cache/redis');
      redisModule.getCacheService.mockReturnValueOnce(null);

      const operation = jest.fn().mockResolvedValue('result');

      const result = await manager.withGameLock('game-1', operation);

      expect(result).toBe('result');
      expect(operation).toHaveBeenCalled();
      // Lock functions should not be called
      expect(mockAcquireLock).not.toHaveBeenCalled();
    });
  });

  describe('concurrent operations', () => {
    it('returns same session for sequential calls with same gameId', async () => {
      // Sequential requests should return same session
      const session1 = await manager.getOrCreateSession('game-1');
      const session2 = await manager.getOrCreateSession('game-1');
      const session3 = await manager.getOrCreateSession('game-1');

      // All should return the same session instance
      expect(session1).toBe(session2);
      expect(session2).toBe(session3);
    });

    it('handles multiple concurrent session creations for different gameIds', async () => {
      const [session1, session2, session3] = await Promise.all([
        manager.getOrCreateSession('game-1'),
        manager.getOrCreateSession('game-2'),
        manager.getOrCreateSession('game-3'),
      ]);

      expect(session1.gameId).toBe('game-1');
      expect(session2.gameId).toBe('game-2');
      expect(session3.gameId).toBe('game-3');
    });

    it('returns existing session on second call after first completes', async () => {
      const session1 = await manager.getOrCreateSession('game-1');

      // Second call should return same session
      const session2 = await manager.getOrCreateSession('game-1');

      expect(session1).toBe(session2);
      // GameSession constructor should only be called once
      expect(GameSession).toHaveBeenCalledTimes(1);
    });
  });
});

describe('GameSessionManager session lifecycle', () => {
  let io: SocketIOServer;
  let userSockets: Map<string, string>;
  let manager: GameSessionManager;

  beforeEach(() => {
    jest.clearAllMocks();
    io = createMockIo();
    userSockets = new Map();
    manager = new GameSessionManager(io, userSockets);
    mockAcquireLock.mockResolvedValue(true);
  });

  it('tracks multiple active sessions', async () => {
    await manager.getOrCreateSession('game-1');
    await manager.getOrCreateSession('game-2');
    await manager.getOrCreateSession('game-3');

    expect(manager.getSession('game-1')).toBeDefined();
    expect(manager.getSession('game-2')).toBeDefined();
    expect(manager.getSession('game-3')).toBeDefined();
  });

  it('removes sessions independently', async () => {
    await manager.getOrCreateSession('game-1');
    await manager.getOrCreateSession('game-2');
    await manager.getOrCreateSession('game-3');

    manager.removeSession('game-2');

    expect(manager.getSession('game-1')).toBeDefined();
    expect(manager.getSession('game-2')).toBeUndefined();
    expect(manager.getSession('game-3')).toBeDefined();
  });

  it('allows re-creation of removed session', async () => {
    const session1 = await manager.getOrCreateSession('game-1');
    manager.removeSession('game-1');

    const session2 = await manager.getOrCreateSession('game-1');

    expect(session2).not.toBe(session1);
    expect(session2.gameId).toBe('game-1');
  });
});

describe('GameSessionManager error handling', () => {
  let io: SocketIOServer;
  let userSockets: Map<string, string>;
  let manager: GameSessionManager;

  beforeEach(() => {
    jest.clearAllMocks();
    io = createMockIo();
    userSockets = new Map();
    manager = new GameSessionManager(io, userSockets);
  });

  it('handles session initialization failure', async () => {
    const MockGameSession = GameSession as jest.Mock;
    MockGameSession.mockImplementationOnce(() => ({
      gameId: 'game-1',
      initialize: jest.fn().mockRejectedValue(new Error('Init failed')),
    }));

    await expect(manager.getOrCreateSession('game-1')).rejects.toThrow('Init failed');
  });

  it('handles session status snapshot error gracefully', async () => {
    const MockGameSession = GameSession as jest.Mock;
    MockGameSession.mockImplementationOnce(() => ({
      gameId: 'game-1',
      initialize: jest.fn().mockResolvedValue(undefined),
      getSessionStatusSnapshot: jest.fn(() => {
        throw new Error('Snapshot error');
      }),
    }));

    await manager.getOrCreateSession('game-1');

    // Should not throw when removing
    expect(() => manager.removeSession('game-1')).not.toThrow();
  });
  it("drops the game's AI seats from the shared engine when the session is removed", () => {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const { globalAIEngine } = require('../../src/server/game/ai/AIEngine');
    globalAIEngine.createAIFromProfile(2, { difficulty: 5, mode: 'service' }, 'game-to-remove');
    expect(globalAIEngine.getAllAIPlayerNumbers('game-to-remove')).toEqual([2]);

    manager.removeSession('game-to-remove');

    expect(globalAIEngine.getAllAIPlayerNumbers('game-to-remove')).toEqual([]);
  });
});

describe('GameSessionManager stale-session eviction', () => {
  it('terminates evicted sessions so their timers stop', async () => {
    const manager = new GameSessionManager(createMockIo(), new Map());
    const session = await manager.getOrCreateSession('old-game');
    const entry = (manager as any).sessions.get('old-game');
    entry.lastActivityAt = Date.now() - 49 * 60 * 60 * 1000;

    (manager as any).cleanupStaleSessions();

    expect(session.terminate).toHaveBeenCalledWith('session_cleanup');
    expect(manager.hasSession('old-game')).toBe(false);
    manager.stopCleanupInterval();
  });

  it('hasSession does not count as activity', async () => {
    const manager = new GameSessionManager(createMockIo(), new Map());
    await manager.getOrCreateSession('g');
    const entry = (manager as any).sessions.get('g');
    entry.lastActivityAt = 1;
    expect(manager.hasSession('g')).toBe(true);
    expect(entry.lastActivityAt).toBe(1);
    manager.stopCleanupInterval();
  });
});
