/**
 * Safety & correctness regression tests for:
 * - src/server/routes/game/joinGame.ts
 * - src/server/websocket/rateLimits.ts
 * - src/server/errors/ApiError.ts
 * - src/client/hooks/useGameSounds.ts
 *
 * @jest-environment jsdom
 */

import type { Response } from 'express';
import { renderHook } from '@testing-library/react';
import { joinGame } from '../../src/server/routes/game/joinGame';
import { getDatabaseClient } from '../../src/server/database/connection';
import { getRedisClient } from '../../src/server/cache/redis';
import {
  __testInMemoryCounters,
  checkChatRateLimit,
  checkDiagnosticRateLimit,
  checkMatchmakingRateLimit,
  sweepExpiredInMemoryRateLimitCounters,
} from '../../src/server/websocket/rateLimits';
import { ApiError } from '../../src/server/errors/ApiError';
import { ErrorCodes } from '../../src/server/errors/errorCodes';
import { useGameSounds } from '../../src/client/hooks/useGameSounds';
import type { AuthenticatedRequest } from '../../src/server/middleware/auth';
import type { GameRouteContext } from '../../src/server/routes/game/routeContext';

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(),
}));

jest.mock('../../src/server/cache/redis', () => ({
  getRedisClient: jest.fn(),
}));

jest.mock('../../src/server/utils/logger', () => ({
  logger: { warn: jest.fn(), error: jest.fn(), info: jest.fn() },
  httpLogger: { info: jest.fn(), warn: jest.fn(), error: jest.fn() },
}));

const mockPlaySound = jest.fn();
jest.mock('../../src/client/contexts/SoundContext', () => ({
  useSoundOptional: () => ({
    playSound: mockPlaySound,
    turnStartSound: true,
  }),
}));

describe('joinGame safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('isolates post-commit lobby broadcast errors so committed joins never 500', async () => {
    const waitingGame = {
      id: 'game-1',
      status: 'waiting',
      allowSpectators: true,
      maxPlayers: 2,
      player1Id: 'p1',
      player2Id: null,
      player3Id: null,
      player4Id: null,
      gameState: {},
    };
    const updatedGame = { ...waitingGame, player2Id: 'p2' };
    const prisma = {
      game: {
        findUnique: jest.fn().mockResolvedValue(waitingGame),
        update: jest.fn().mockResolvedValue(updatedGame),
      },
    };
    (getDatabaseClient as jest.Mock).mockReturnValue(prisma);

    const wsServer = {
      broadcastLobbyEvent: jest.fn(() => {
        throw new Error('lobby broadcast exploded');
      }),
      refreshSeatsAfterJoin: jest.fn().mockResolvedValue('active'),
      notifyLobbyPlayers: jest.fn(() => {
        throw new Error('notify exploded');
      }),
    };
    const context = {
      getWebSocketServer: () => wsServer,
    } as unknown as GameRouteContext;

    const req = { user: { id: 'p2' } } as unknown as AuthenticatedRequest;
    const json = jest.fn();
    const res = { json } as unknown as Response;

    await expect(joinGame(req, res, context, { id: 'game-1' })).resolves.toBeUndefined();
    expect(json).toHaveBeenCalledWith(
      expect.objectContaining({
        success: true,
        data: { game: updatedGame },
      })
    );
  });

  it('clamps negative/NaN aiOpponents.count so corrupt snapshots cannot bypass maxPlayers', async () => {
    const waitingGame = {
      id: 'game-corrupt-ai',
      status: 'waiting',
      allowSpectators: true,
      maxPlayers: 2,
      player1Id: 'p1',
      player2Id: null,
      player3Id: null,
      player4Id: null,
      gameState: { aiOpponents: { count: -10 } },
    };
    const prisma = {
      game: {
        findUnique: jest.fn().mockResolvedValue(waitingGame),
        update: jest.fn().mockResolvedValue({ ...waitingGame, player2Id: 'p2' }),
      },
    };
    (getDatabaseClient as jest.Mock).mockReturnValue(prisma);

    const broadcastLobbyEvent = jest.fn();
    const context = {
      getWebSocketServer: () => ({
        broadcastLobbyEvent,
        refreshSeatsAfterJoin: jest.fn().mockResolvedValue('waiting'),
        notifyLobbyPlayers: jest.fn(),
      }),
    } as unknown as GameRouteContext;

    const req = { user: { id: 'p2' } } as unknown as AuthenticatedRequest;
    const res = { json: jest.fn() } as unknown as Response;

    await joinGame(req, res, context, { id: 'game-corrupt-ai' });
    // Negative ai count must clamp to 0 -> playerCount = 1 (existing) + 1 (joining) + 0 = 2, not -8
    expect(broadcastLobbyEvent).toHaveBeenCalledWith('lobby:game_joined', {
      gameId: 'game-corrupt-ai',
      playerCount: 2,
    });
  });
});

describe('websocket rateLimits safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    sweepExpiredInMemoryRateLimitCounters(Infinity);
  });

  afterEach(() => {
    sweepExpiredInMemoryRateLimitCounters(Infinity);
  });

  it('falls back to socket.id when userId is empty string and heals stuck TTL=-1 Redis keys', async () => {
    const incr = jest.fn().mockResolvedValueOnce(1).mockResolvedValueOnce(6);
    const expire = jest.fn().mockResolvedValue(1);
    const ttl = jest.fn().mockResolvedValue(-1);
    (getRedisClient as jest.Mock).mockReturnValue({ incr, expire, ttl });

    await checkChatRateLimit({ id: 'sock-1', userId: '' }, 'g1');
    expect(incr).toHaveBeenCalledWith('chat:g1:sock-1');

    const allowed = await checkMatchmakingRateLimit({ id: 'sock-2', userId: 'u2' });
    expect(allowed).toBe(false);
    expect(ttl).toHaveBeenCalledWith('matchmaking:join:u2');
    expect(expire).toHaveBeenCalledWith('matchmaking:join:u2', 60);
  });

  it('still refuses an over-limit message when the expiry check fails', async () => {
    (getRedisClient as jest.Mock).mockReturnValue({
      incr: jest.fn().mockResolvedValue(9999),
      expire: jest.fn().mockResolvedValue(true),
      ttl: jest.fn().mockRejectedValue(new Error('connection lost')),
    });

    await expect(checkChatRateLimit({ id: 'sock-3', userId: 'u3' }, 'g3')).resolves.toBe(false);
    await expect(checkMatchmakingRateLimit({ id: 'sock-3', userId: 'u3' })).resolves.toBe(false);
  });

  it('bounds in-memory counter maps under high unique-key churn', () => {
    (getRedisClient as jest.Mock).mockReturnValue(null);
    for (let i = 0; i < 10_500; i++) {
      checkDiagnosticRateLimit({ id: `flood-sock-${i}` });
    }
    expect(__testInMemoryCounters.diagnostic.size).toBeLessThanOrEqual(10_000);
  });
});

describe('ApiError safety regressions', () => {
  it('preserves requestId set via withRequestId() and validates HTTP status codes', () => {
    const base = new ApiError({
      code: ErrorCodes.AUTH_INVALID_CREDENTIALS,
      statusCode: 999,
    });
    expect(base.statusCode).toBe(401);

    const withReq = base.withRequestId('req-xyz-789');
    expect(withReq.requestId).toBe('req-xyz-789');
    expect(withReq.toResponse().error.requestId).toBe('req-xyz-789');
    // Explicit override to toResponse still takes precedence
    expect(withReq.toResponse('req-override').error.requestId).toBe('req-override');

    const invalidLegacy = Object.assign(new Error('bad status'), {
      code: 'GAME_NOT_FOUND',
      statusCode: Number.NaN,
    });
    const wrapped = ApiError.fromError(invalidLegacy);
    expect(wrapped.statusCode).toBe(404);
  });
});

describe('useGameSounds safety regressions', () => {
  beforeEach(() => {
    mockPlaySound.mockClear();
  });

  it('plays chain_capture sound instead of capture when moveType is chain_capture even with isCapture=true', () => {
    const { result } = renderHook(() => useGameSounds());

    result.current.playMoveSound('chain_capture', true);
    expect(mockPlaySound).toHaveBeenCalledWith('chain_capture');

    mockPlaySound.mockClear();
    result.current.playMoveSound('move_stack', true);
    expect(mockPlaySound).toHaveBeenCalledWith('capture');
  });
});
