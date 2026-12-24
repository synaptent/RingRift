import type { Server as SocketIOServer } from 'socket.io';
import { GameSessionManager } from '../../src/server/game/GameSessionManager';
import { GameSession } from '../../src/server/game/GameSession';
import { WebSocketInteractionHandler } from '../../src/server/game/WebSocketInteractionHandler';
import type { LineOrderChoice } from '../../src/shared/types/game';

jest.mock('../../src/server/game/GameSession', () => ({
  GameSession: jest.fn(),
}));

jest.mock('../../src/server/services/PythonRulesClient', () => ({
  PythonRulesClient: jest.fn().mockImplementation(() => ({
    evaluateMove: jest.fn(),
    healthCheck: jest.fn(),
  })),
}));

const mockUpdateGameSessionStatusCurrent = jest.fn();
const mockRecordLockAcquisition = jest.fn();
const mockRecordLockHoldDuration = jest.fn();
const mockRecordLockContentionRetry = jest.fn();

jest.mock('../../src/server/services/MetricsService', () => ({
  getMetricsService: () => ({
    updateGameSessionStatusCurrent: (...args: unknown[]) =>
      mockUpdateGameSessionStatusCurrent(...args),
    recordGameSessionStatusTransition: jest.fn(),
    recordLockAcquisition: (...args: unknown[]) => mockRecordLockAcquisition(...args),
    recordLockHoldDuration: (...args: unknown[]) => mockRecordLockHoldDuration(...args),
    recordLockContentionRetry: (...args: unknown[]) => mockRecordLockContentionRetry(...args),
    recordRulesParityMismatch: jest.fn(),
    incRulesParityValidMismatch: jest.fn(),
    incRulesParityHashMismatch: jest.fn(),
    incRulesParitySMismatch: jest.fn(),
    incRulesParityGameStatusMismatch: jest.fn(),
  }),
}));

const mockAcquireLock = jest.fn();
const mockReleaseLock = jest.fn();
const mockExtendLock = jest.fn();

jest.mock('../../src/server/cache/redis', () => ({
  getCacheService: jest.fn(() => ({
    acquireLock: (...args: unknown[]) => mockAcquireLock(...args),
    releaseLock: (...args: unknown[]) => mockReleaseLock(...args),
    extendLock: (...args: unknown[]) => mockExtendLock(...args),
  })),
}));

function makeMockIo(): SocketIOServer {
  return {
    to: jest.fn().mockReturnThis(),
    emit: jest.fn(),
    sockets: { adapter: { rooms: new Map() }, sockets: new Map() },
  } as unknown as SocketIOServer;
}

describe('GameSessionManager & WebSocketInteractionHandler regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockAcquireLock.mockResolvedValue(true);
    mockReleaseLock.mockResolvedValue(undefined);
    mockExtendLock.mockResolvedValue(true);
  });

  describe('GameSessionManager', () => {
    it('coalesces concurrent getOrCreateSession calls for the same gameId into a single GameSession', async () => {
      let resolveInit!: () => void;
      (GameSession as unknown as jest.Mock).mockImplementation((gameId: string) => ({
        gameId,
        initialize: jest.fn(
          () =>
            new Promise<void>((res) => {
              resolveInit = res;
            })
        ),
        getSessionStatusSnapshot: jest.fn(() => ({ kind: 'active_turn' })),
      }));

      const manager = new GameSessionManager(makeMockIo(), new Map());
      try {
        const p1 = manager.getOrCreateSession('race-game');
        const p2 = manager.getOrCreateSession('race-game');
        resolveInit();
        const [s1, s2] = await Promise.all([p1, p2]);

        expect(GameSession).toHaveBeenCalledTimes(1);
        expect(s1).toBe(s2);
        expect(manager.getSessionCount()).toBe(1);
      } finally {
        manager.stopCleanupInterval();
      }
    });

    it('clears pending init entry after failed initialize() so retry succeeds', async () => {
      let attempt = 0;
      (GameSession as unknown as jest.Mock).mockImplementation((gameId: string) => {
        attempt += 1;
        return {
          gameId,
          initialize:
            attempt === 1
              ? jest.fn().mockRejectedValue(new Error('transient DB error'))
              : jest.fn().mockResolvedValue(undefined),
          getSessionStatusSnapshot: jest.fn(() => ({ kind: 'active_turn' })),
        };
      });

      const manager = new GameSessionManager(makeMockIo(), new Map());
      try {
        await expect(manager.getOrCreateSession('retry-game')).rejects.toThrow(
          'transient DB error'
        );
        const recovered = await manager.getOrCreateSession('retry-game');
        expect(recovered.gameId).toBe('retry-game');
        expect(GameSession).toHaveBeenCalledTimes(2);
      } finally {
        manager.stopCleanupInterval();
      }
    });

    it('continues evicting remaining stale sessions if one session snapshot throws', async () => {
      (GameSession as unknown as jest.Mock).mockImplementation((gameId: string) => ({
        gameId,
        initialize: jest.fn().mockResolvedValue(undefined),
        getSessionStatusSnapshot:
          gameId === 'bad-session'
            ? jest.fn(() => {
                throw new Error('corrupt state');
              })
            : jest.fn(() => ({ kind: 'completed' })),
      }));

      const nowSpy = jest.spyOn(Date, 'now');
      nowSpy.mockReturnValue(0);

      const manager = new GameSessionManager(makeMockIo(), new Map());
      try {
        await manager.getOrCreateSession('bad-session');
        await manager.getOrCreateSession('stale-completed');

        // Advance > 24h (completed threshold)
        nowSpy.mockReturnValue(25 * 60 * 60 * 1000);
        (manager as unknown as { cleanupStaleSessions: () => void }).cleanupStaleSessions();

        expect(manager.getSession('stale-completed')).toBeUndefined();
        expect(manager.getSession('bad-session')).toBeDefined();
      } finally {
        manager.stopCleanupInterval();
        nowSpy.mockRestore();
      }
    });

    it('records lock hold duration on operation failure and does not mask error if releaseLock throws', async () => {
      mockReleaseLock.mockRejectedValueOnce(new Error('redis disconnect'));
      const manager = new GameSessionManager(makeMockIo(), new Map());
      try {
        await expect(
          manager.withGameLock('game-lock-err', async () => {
            throw new Error('original move error');
          })
        ).rejects.toThrow('original move error');

        expect(mockRecordLockHoldDuration).toHaveBeenCalledTimes(1);
        expect(mockReleaseLock).toHaveBeenCalledWith('lock:game:game-lock-err', expect.any(String));
      } finally {
        manager.stopCleanupInterval();
      }
    });

    it('catches heartbeat extendLock rejections without unhandled rejection', async () => {
      mockExtendLock.mockRejectedValue(new Error('redis blip'));
      const manager = new GameSessionManager(makeMockIo(), new Map());
      manager.lockTtlSeconds = 0.03; // 10ms heartbeat interval
      try {
        const res = await manager.withGameLock('game-hb-err', async () => {
          await new Promise((r) => setTimeout(r, 35));
          return 'ok';
        });
        expect(res).toBe('ok');
        expect(mockExtendLock).toHaveBeenCalled();
      } finally {
        manager.stopCleanupInterval();
      }
    });
  });

  describe('WebSocketInteractionHandler', () => {
    const gameId = 'game:with:colons';

    function makeChoice(id: string, playerNumber: number): LineOrderChoice {
      return {
        id,
        gameId,
        playerNumber,
        type: 'line_order',
        prompt: 'Pick a line',
        options: [{ lineId: 'line-1', markerPositions: [{ x: 1, y: 2 }], moveId: 'move-1' }],
      };
    }

    it('rejects concurrent duplicate requestChoice calls even while onBeforeChoice is awaiting', async () => {
      const io = makeMockIo();
      const handler = new WebSocketInteractionHandler(io, gameId, (p) => `sock-${p}`, 100);
      let releaseBefore!: () => void;
      handler.onBeforeChoice = jest.fn(
        () =>
          new Promise<void>((res) => {
            releaseBefore = res;
          })
      );

      const choice = makeChoice('choice:dup:1', 1);
      const p1 = handler.requestChoice(choice);
      await expect(handler.requestChoice(choice)).rejects.toThrow('already pending');

      releaseBefore();
      // Let onBeforeChoice microtask settle and register pending entry
      await Promise.resolve();
      await Promise.resolve();

      handler.cancelAllChoices();
      await expect(p1).rejects.toThrow('cancelled by server');
      expect(handler.getPendingCount()).toBe(0);
    });

    it('ignores mismatched player responses without destroying the pending choice', async () => {
      const io = makeMockIo();
      const handler = new WebSocketInteractionHandler(io, gameId, (p) => `sock-${p}`, 100);
      const choice = makeChoice('choice:line:42', 1);
      const p = handler.requestChoice(choice);

      // Wrong player responds — must return false and leave player 1's prompt intact
      const accepted = handler.handleChoiceResponse({
        choiceId: choice.id,
        playerNumber: 2,
        choiceType: choice.type,
        selectedOption: choice.options[0],
      });
      expect(accepted).toBe(false);
      expect(handler.getPendingCount()).toBe(1);

      handler.cancelAllChoices();
      await expect(p).rejects.toThrow('cancelled by server');
      expect(handler.getPendingCount()).toBe(0);
    });

    it('accepts valid selectedOption regardless of object property key ordering', async () => {
      const io = makeMockIo();
      const handler = new WebSocketInteractionHandler(io, gameId, (p) => `sock-${p}`, 100);
      const choice = makeChoice('choice:keyorder', 1);
      const p = handler.requestChoice(choice);

      // Same option object with keys in reversed order (nested too)
      const reorderedOption = {
        moveId: 'move-1',
        markerPositions: [{ y: 2, x: 1 }],
        lineId: 'line-1',
      };
      handler.handleChoiceResponse({
        choiceId: choice.id,
        playerNumber: 1,
        choiceType: choice.type,
        selectedOption: reorderedOption,
      });

      await expect(p).resolves.toEqual(
        expect.objectContaining({
          choiceId: choice.id,
          playerNumber: 1,
        })
      );
      expect(handler.getPendingCount()).toBe(0);
    });

    it('treats -0 and 0 as equal when matching selectedOption coordinates and rejects mismatched coordinates', async () => {
      const io = makeMockIo();
      const handler = new WebSocketInteractionHandler(io, gameId, (p) => `sock-${p}`, 100);
      const choice = makeChoice('choice:negzero', 1);
      choice.options[0].markerPositions = [{ x: 0, y: 2 }];
      const p = handler.requestChoice(choice);

      // Negative control: distinct coordinate must not match
      const rejected = handler.handleChoiceResponse({
        choiceId: choice.id,
        playerNumber: 1,
        choiceType: choice.type,
        selectedOption: {
          lineId: 'line-1',
          markerPositions: [{ x: 1, y: 2 }],
          moveId: 'move-1',
        },
      });
      expect(rejected).toBe(false);
      expect(handler.getPendingCount()).toBe(1);

      const accepted = handler.handleChoiceResponse({
        choiceId: choice.id,
        playerNumber: 1,
        choiceType: choice.type,
        selectedOption: {
          lineId: 'line-1',
          markerPositions: [{ x: -0, y: 2 }],
          moveId: 'move-1',
        },
      });
      expect(accepted).toBe(true);
      await expect(p).resolves.toEqual(expect.objectContaining({ choiceId: choice.id }));
      expect(handler.getPendingCount()).toBe(0);
    });

    it('cleans up pending entry and timeout if io.to(target).emit throws synchronously', async () => {
      const io = {
        to: jest.fn().mockReturnValue({
          emit: jest.fn(() => {
            throw new Error('socket emit failed');
          }),
        }),
      } as unknown as SocketIOServer;

      const handler = new WebSocketInteractionHandler(io, gameId, (p) => `sock-${p}`, 100);
      const choice = makeChoice('choice:emit-fail', 1);

      await expect(handler.requestChoice(choice)).rejects.toThrow('socket emit failed');
      expect(handler.getPendingCount()).toBe(0);
    });
  });
});
