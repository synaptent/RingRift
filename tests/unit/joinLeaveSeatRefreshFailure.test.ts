import express from 'express';
import request from 'supertest';
import { useLoopbackApp } from '../helpers/loopbackApp';

// `any` in this file types express middleware and jest.mock factories, which have no useful types here.
// Same error shape as the production handler for the fields these tests read.
function testErrorHandler(err: any, _req: any, res: any, _next: any) {
  const statusCode = err.statusCode || 500;
  const code = err.code || 'SERVER_ERROR';
  res.status(statusCode).json({
    success: false,
    error: { code, message: err.message || 'Internal server error' },
  });
}

const mockGameFindUnique = jest.fn();
const mockGameUpdate = jest.fn();
const mockLoggerError = jest.fn();

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(() => ({
    game: { findUnique: mockGameFindUnique, update: mockGameUpdate },
  })),
  withQueryTimeoutStrict: jest.fn(async (promise: Promise<any>) => ({
    success: true,
    data: await promise,
  })),
}));

jest.mock('../../src/server/middleware/auth', () => ({
  authenticate: (req: any, _res: any, next: any) => {
    req.user = { id: 'user-123' };
    next();
  },
  getAuthUserId: (req: any) => req.user?.id,
  AuthenticatedRequest: {},
}));

jest.mock('../../src/server/middleware/rateLimiter', () => ({
  consumeRateLimit: jest.fn().mockResolvedValue(undefined),
  adaptiveRateLimiter: () => (_req: any, _res: any, next: any) => next(),
  sandboxAiRateLimiter: (_req: any, _res: any, next: any) => next(),
  dataExportRateLimiter: (_req: any, _res: any, next: any) => next(),
  userRatingRateLimiter: (_req: any, _res: any, next: any) => next(),
  userSearchRateLimiter: (_req: any, _res: any, next: any) => next(),
}));

jest.mock('../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), error: mockLoggerError, warn: jest.fn(), debug: jest.fn() },
  httpLogger: { info: jest.fn(), error: jest.fn(), warn: jest.fn() },
  getRequestContext: jest.fn(() => ({})),
  withRequestContext: jest.fn((_req: any, meta: any) => meta),
}));

jest.mock('../../src/server/config', () => ({
  config: {
    isDevelopment: true,
    isProduction: false,
    isTest: true,
    featureFlags: { sandboxAi: true, orchestrator: { adapterEnabled: false } },
    auth: { jwtSecret: 'test-secret-at-least-32-characters-long' },
    ai: { serviceUrl: 'http://localhost:5000' },
  },
}));

jest.mock('../../src/server/services/AIServiceClient', () => ({
  getAIServiceClient: jest.fn(() => null),
}));

jest.mock('../../src/server/services/RatingService', () => ({
  RatingService: { getRatingHistory: jest.fn().mockResolvedValue({ history: [], total: 0 }) },
  RatingUpdateResult: {},
}));

import gameRoutes, { setWebSocketServer } from '../../src/server/routes/game';
import { authenticate } from '../../src/server/middleware/auth';

const createTestApp = useLoopbackApp(() => {
  setWebSocketServer(null);
  const app = express();
  app.use(express.json());
  // The mocked authenticate above is a plain express middleware; the real type is not needed.
  app.use('/api/games', authenticate as any, gameRoutes);
  app.use(testErrorHandler);
  return app;
});

type RefreshOutcome = { resolves: string | undefined } | { rejects: unknown };

/**
 * A fake websocket server whose refresh calls answer from a fixed list, one
 * outcome per call. A call beyond the list rejects, and the call-count
 * assertions in each test catch it.
 */
function installSocketServer(outcomes: RefreshOutcome[]) {
  const log: string[] = [];
  const answers = [...outcomes];
  const nextOutcome = (): Promise<string | undefined> => {
    log.push('refresh');
    const outcome = answers.shift();
    if (!outcome) return Promise.reject(new Error('unexpected extra refresh call'));
    return 'rejects' in outcome
      ? Promise.reject(outcome.rejects)
      : Promise.resolve(outcome.resolves);
  };
  const ws = {
    broadcastLobbyEvent: jest.fn((name: string) => {
      log.push('broadcast ' + name);
    }),
    notifyLobbyPlayers: jest.fn(() => {
      log.push('notify');
    }),
    refreshSeatsAfterJoin: jest.fn((_gameId: string) => nextOutcome()),
    refreshSeatsAfterLeave: jest.fn((_gameId: string, _userId: string, _empty: boolean) =>
      nextOutcome()
    ),
    handlePlayerResignFromHttp: jest.fn(),
  };
  // The fake implements only the members the two routes call.
  setWebSocketServer(ws as unknown as Parameters<typeof setWebSocketServer>[0]);
  return { ws, log };
}

const gameId = '550e8400-e29b-41d4-a716-446655440002';
const inviteCode = 'aBCd-123';
const joinerId = 'user-123';
const waitingRow = {
  id: gameId,
  boardType: 'square8',
  maxPlayers: 3,
  status: 'waiting',
  isRated: true,
  allowSpectators: true,
  inviteCode,
  gameState: '{}',
  player1Id: 'host',
  player2Id: null,
  player3Id: null,
  player4Id: null,
};
const privateRow = { ...waitingRow, allowSpectators: false };

const publicJoinPath = '/api/games/' + gameId + '/join';
const inviteJoinPath = '/api/games/invite/' + inviteCode + '/join';
const leavePath = '/api/games/' + gameId + '/leave';

const publicJoined = { ...waitingRow, player2Id: joinerId };
const privateJoined = { ...privateRow, player2Id: joinerId };
const joinBody = (game: object) => ({
  success: true,
  data: { game: { ...game, gameState: {} } },
  message: 'Joined game successfully',
});
const leftBody = { success: true, message: 'Left game successfully' };

const failureLog = { gameId, userId: joinerId, error: 'socket closed' };

beforeEach(() => {
  jest.clearAllMocks();
  mockGameFindUnique.mockReset();
  mockGameUpdate.mockReset();
});
afterEach(() => setWebSocketServer(null));

describe('join: seat refresh after a committed join', () => {
  it('control: public join, refresh resolves first time, one call and the usual answer', async () => {
    const { ws, log } = installSocketServer([{ resolves: 'waiting' }]);
    mockGameFindUnique.mockResolvedValueOnce(waitingRow);
    mockGameUpdate.mockResolvedValueOnce(publicJoined);
    const res = await request(createTestApp()).post(publicJoinPath).expect(200);
    expect(res.body).toEqual(joinBody(publicJoined));
    expect(ws.refreshSeatsAfterJoin).toHaveBeenCalledTimes(1);
    expect(ws.refreshSeatsAfterJoin).toHaveBeenCalledWith(gameId);
    expect(log).toEqual(['broadcast lobby:game_joined', 'refresh']);
    expect(ws.broadcastLobbyEvent).toHaveBeenCalledTimes(1);
    expect(ws.broadcastLobbyEvent).toHaveBeenCalledWith('lobby:game_joined', {
      gameId,
      playerCount: 2,
    });
    expect(ws.notifyLobbyPlayers).not.toHaveBeenCalled();
    expect(mockLoggerError).not.toHaveBeenCalled();
  });

  it('control: invited private join, refresh resolves first time, notifies the seated players once', async () => {
    const { ws, log } = installSocketServer([{ resolves: 'waiting' }]);
    mockGameFindUnique.mockResolvedValueOnce(privateRow);
    mockGameUpdate.mockResolvedValueOnce(privateJoined);
    const res = await request(createTestApp()).post(inviteJoinPath).expect(200);
    expect(res.body).toEqual(joinBody(privateJoined));
    expect(ws.refreshSeatsAfterJoin).toHaveBeenCalledTimes(1);
    expect(log).toEqual(['refresh', 'notify']);
    expect(ws.notifyLobbyPlayers).toHaveBeenCalledTimes(1);
    expect(ws.notifyLobbyPlayers).toHaveBeenCalledWith(['host', joinerId]);
    expect(ws.broadcastLobbyEvent).not.toHaveBeenCalled();
    expect(mockLoggerError).not.toHaveBeenCalled();
  });

  it('public join: first refresh rejects, second returns active: two calls, success, game_started broadcast', async () => {
    const { ws, log } = installSocketServer([
      { rejects: new Error('socket closed') },
      { resolves: 'active' },
    ]);
    mockGameFindUnique.mockResolvedValueOnce(waitingRow);
    mockGameUpdate.mockResolvedValueOnce(publicJoined);
    const res = await request(createTestApp()).post(publicJoinPath).expect(200);
    expect(res.body).toEqual(joinBody(publicJoined));
    expect(ws.refreshSeatsAfterJoin).toHaveBeenCalledTimes(2);
    expect(log).toEqual([
      'broadcast lobby:game_joined',
      'refresh',
      'refresh',
      'broadcast lobby:game_started',
    ]);
    expect(ws.broadcastLobbyEvent).toHaveBeenCalledTimes(2);
    expect(ws.broadcastLobbyEvent).toHaveBeenNthCalledWith(1, 'lobby:game_joined', {
      gameId,
      playerCount: 2,
    });
    expect(ws.broadcastLobbyEvent).toHaveBeenNthCalledWith(2, 'lobby:game_started', {
      gameId,
      status: 'active',
      startedAt: expect.any(Date),
      playerCount: 2,
    });
    expect(mockLoggerError).not.toHaveBeenCalled();
  });

  it('public join: first refresh rejects, second returns waiting: two calls, success, no game_started', async () => {
    const { ws, log } = installSocketServer([
      { rejects: new Error('socket closed') },
      { resolves: 'waiting' },
    ]);
    mockGameFindUnique.mockResolvedValueOnce(waitingRow);
    mockGameUpdate.mockResolvedValueOnce(publicJoined);
    const res = await request(createTestApp()).post(publicJoinPath).expect(200);
    expect(res.body).toEqual(joinBody(publicJoined));
    expect(ws.refreshSeatsAfterJoin).toHaveBeenCalledTimes(2);
    expect(log).toEqual(['broadcast lobby:game_joined', 'refresh', 'refresh']);
    expect(mockLoggerError).not.toHaveBeenCalled();
  });

  it('invited private join: first refresh rejects, second returns active: two calls, no notification', async () => {
    const { ws, log } = installSocketServer([
      { rejects: new Error('socket closed') },
      { resolves: 'active' },
    ]);
    mockGameFindUnique.mockResolvedValueOnce(privateRow);
    mockGameUpdate.mockResolvedValueOnce(privateJoined);
    const res = await request(createTestApp()).post(inviteJoinPath).expect(200);
    expect(res.body).toEqual(joinBody(privateJoined));
    expect(ws.refreshSeatsAfterJoin).toHaveBeenCalledTimes(2);
    expect(log).toEqual(['refresh', 'refresh']);
    expect(ws.notifyLobbyPlayers).not.toHaveBeenCalled();
    expect(ws.broadcastLobbyEvent).not.toHaveBeenCalled();
  });

  it('public join: both refreshes reject: two calls, success answer, one logged error, no game_started', async () => {
    const { ws, log } = installSocketServer([
      { rejects: new Error('socket closed') },
      { rejects: new Error('socket closed') },
    ]);
    mockGameFindUnique.mockResolvedValueOnce(waitingRow);
    mockGameUpdate.mockResolvedValueOnce(publicJoined);
    const res = await request(createTestApp()).post(publicJoinPath).expect(200);
    expect(res.body).toEqual(joinBody(publicJoined));
    expect(ws.refreshSeatsAfterJoin).toHaveBeenCalledTimes(2);
    expect(log).toEqual(['broadcast lobby:game_joined', 'refresh', 'refresh']);
    expect(ws.broadcastLobbyEvent).toHaveBeenCalledTimes(1);
    expect(ws.notifyLobbyPlayers).not.toHaveBeenCalled();
    expect(mockLoggerError).toHaveBeenCalledTimes(1);
    expect(mockLoggerError).toHaveBeenCalledWith(
      'Seat refresh failed after a committed join',
      failureLog
    );
  });

  it('invited private join: both refreshes reject: two calls, success answer, seated players notified once', async () => {
    const { ws, log } = installSocketServer([
      { rejects: new Error('socket closed') },
      { rejects: new Error('socket closed') },
    ]);
    mockGameFindUnique.mockResolvedValueOnce(privateRow);
    mockGameUpdate.mockResolvedValueOnce(privateJoined);
    const res = await request(createTestApp()).post(inviteJoinPath).expect(200);
    expect(res.body).toEqual(joinBody(privateJoined));
    expect(ws.refreshSeatsAfterJoin).toHaveBeenCalledTimes(2);
    expect(log).toEqual(['refresh', 'refresh', 'notify']);
    expect(ws.notifyLobbyPlayers).toHaveBeenCalledTimes(1);
    expect(ws.notifyLobbyPlayers).toHaveBeenCalledWith(['host', joinerId]);
    expect(ws.broadcastLobbyEvent).not.toHaveBeenCalled();
    expect(mockLoggerError).toHaveBeenCalledTimes(1);
    expect(mockLoggerError).toHaveBeenCalledWith(
      'Seat refresh failed after a committed join',
      failureLog
    );
  });

  it.each([
    ['a string', 'plain failure', 'plain failure'],
    ['undefined', 'undefined', undefined],
  ])(
    'public join: both refreshes reject with %s: logged error text is "%s", no throw',
    async (_title, loggedText, rejection) => {
      const { ws } = installSocketServer([{ rejects: rejection }, { rejects: rejection }]);
      mockGameFindUnique.mockResolvedValueOnce(waitingRow);
      mockGameUpdate.mockResolvedValueOnce(publicJoined);
      const res = await request(createTestApp()).post(publicJoinPath).expect(200);
      expect(res.body).toEqual(joinBody(publicJoined));
      expect(ws.refreshSeatsAfterJoin).toHaveBeenCalledTimes(2);
      expect(mockLoggerError).toHaveBeenCalledTimes(1);
      expect(mockLoggerError).toHaveBeenCalledWith('Seat refresh failed after a committed join', {
        gameId,
        userId: joinerId,
        error: loggedText,
      });
    }
  );

  it('public join: the two refreshes reject with different messages: the logged error is the second one', async () => {
    const { ws } = installSocketServer([
      { rejects: new Error('first failure') },
      { rejects: new Error('second failure') },
    ]);
    mockGameFindUnique.mockResolvedValueOnce(waitingRow);
    mockGameUpdate.mockResolvedValueOnce(publicJoined);
    await request(createTestApp()).post(publicJoinPath).expect(200);
    expect(ws.refreshSeatsAfterJoin).toHaveBeenCalledTimes(2);
    expect(mockLoggerError).toHaveBeenCalledTimes(1);
    expect(mockLoggerError).toHaveBeenCalledWith('Seat refresh failed after a committed join', {
      gameId,
      userId: joinerId,
      error: 'second failure',
    });
  });

  it('stale seats: the write fails with P2025: answers 409 GAME_SEATS_CHANGED and never refreshes', async () => {
    const { ws } = installSocketServer([]);
    mockGameFindUnique.mockResolvedValueOnce(waitingRow);
    mockGameUpdate.mockRejectedValueOnce(Object.assign(new Error('changed'), { code: 'P2025' }));
    const res = await request(createTestApp()).post(publicJoinPath).expect(409);
    expect(res.body.error.code).toBe('GAME_SEATS_CHANGED');
    expect(ws.refreshSeatsAfterJoin).toHaveBeenCalledTimes(0);
    expect(ws.broadcastLobbyEvent).not.toHaveBeenCalled();
    expect(mockLoggerError).not.toHaveBeenCalled();
  });

  it('the write fails with another database error: still answers 500 with that message and never refreshes', async () => {
    const { ws } = installSocketServer([]);
    mockGameFindUnique.mockResolvedValueOnce(waitingRow);
    mockGameUpdate.mockRejectedValueOnce(new Error('database down'));
    const res = await request(createTestApp()).post(publicJoinPath).expect(500);
    expect(res.body).toEqual({
      success: false,
      error: { code: 'SERVER_ERROR', message: 'database down' },
    });
    expect(ws.refreshSeatsAfterJoin).toHaveBeenCalledTimes(0);
    expect(mockLoggerError).not.toHaveBeenCalled();
  });

  it('no websocket server: public join answers the usual success body', async () => {
    mockGameFindUnique.mockResolvedValueOnce(waitingRow);
    mockGameUpdate.mockResolvedValueOnce(publicJoined);
    const res = await request(createTestApp()).post(publicJoinPath).expect(200);
    expect(res.body).toEqual(joinBody(publicJoined));
    expect(mockLoggerError).not.toHaveBeenCalled();
  });
});

describe('leave: seat refresh after a committed departure from a waiting game', () => {
  const sharedRow = { ...waitingRow, player2Id: joinerId };
  const privateShared = { ...privateRow, player2Id: joinerId };
  const soleRow = { ...waitingRow, player1Id: joinerId };

  it('control: public game with one player left, refresh resolves first time: one call, game_joined with count 1', async () => {
    const { ws, log } = installSocketServer([{ resolves: undefined }]);
    mockGameFindUnique.mockResolvedValueOnce(sharedRow);
    mockGameUpdate.mockResolvedValueOnce(waitingRow);
    const res = await request(createTestApp()).post(leavePath).expect(200);
    expect(res.body).toEqual(leftBody);
    expect(ws.refreshSeatsAfterLeave).toHaveBeenCalledTimes(1);
    expect(ws.refreshSeatsAfterLeave).toHaveBeenCalledWith(gameId, joinerId, false);
    expect(log).toEqual(['refresh', 'broadcast lobby:game_joined']);
    expect(ws.broadcastLobbyEvent).toHaveBeenCalledWith('lobby:game_joined', {
      gameId,
      playerCount: 1,
    });
    expect(mockLoggerError).not.toHaveBeenCalled();
  });

  it('control: public game left empty, refresh resolves first time: one call, game_cancelled', async () => {
    const { ws, log } = installSocketServer([{ resolves: undefined }]);
    mockGameFindUnique.mockResolvedValueOnce(soleRow);
    mockGameUpdate.mockResolvedValueOnce(soleRow);
    const res = await request(createTestApp()).post(leavePath).expect(200);
    expect(res.body).toEqual(leftBody);
    expect(ws.refreshSeatsAfterLeave).toHaveBeenCalledTimes(1);
    expect(ws.refreshSeatsAfterLeave).toHaveBeenCalledWith(gameId, joinerId, true);
    expect(log).toEqual(['refresh', 'broadcast lobby:game_cancelled']);
    expect(ws.broadcastLobbyEvent).toHaveBeenCalledWith('lobby:game_cancelled', { gameId });
    expect(mockLoggerError).not.toHaveBeenCalled();
  });

  it('control: private game, refresh resolves first time: one call, remaining and leaving players notified', async () => {
    const { ws, log } = installSocketServer([{ resolves: undefined }]);
    mockGameFindUnique.mockResolvedValueOnce(privateShared);
    mockGameUpdate.mockResolvedValueOnce(privateRow);
    const res = await request(createTestApp()).post(leavePath).expect(200);
    expect(res.body).toEqual(leftBody);
    expect(ws.refreshSeatsAfterLeave).toHaveBeenCalledTimes(1);
    expect(log).toEqual(['refresh', 'notify']);
    expect(ws.notifyLobbyPlayers).toHaveBeenCalledWith(['host', joinerId]);
    expect(ws.broadcastLobbyEvent).not.toHaveBeenCalled();
  });

  it('public game with one player left: first refresh rejects, second resolves: two calls, same answer and broadcast as the control', async () => {
    const { ws, log } = installSocketServer([
      { rejects: new Error('socket closed') },
      { resolves: undefined },
    ]);
    mockGameFindUnique.mockResolvedValueOnce(sharedRow);
    mockGameUpdate.mockResolvedValueOnce(waitingRow);
    const res = await request(createTestApp()).post(leavePath).expect(200);
    expect(res.body).toEqual(leftBody);
    expect(ws.refreshSeatsAfterLeave).toHaveBeenCalledTimes(2);
    expect(ws.refreshSeatsAfterLeave).toHaveBeenNthCalledWith(2, gameId, joinerId, false);
    expect(log).toEqual(['refresh', 'refresh', 'broadcast lobby:game_joined']);
    expect(ws.broadcastLobbyEvent).toHaveBeenCalledWith('lobby:game_joined', {
      gameId,
      playerCount: 1,
    });
    expect(mockLoggerError).not.toHaveBeenCalled();
  });

  it('public game with one player left: both refreshes reject: two calls, success answer, one logged error, game_joined with count 1', async () => {
    const { ws, log } = installSocketServer([
      { rejects: new Error('socket closed') },
      { rejects: new Error('socket closed') },
    ]);
    mockGameFindUnique.mockResolvedValueOnce(sharedRow);
    mockGameUpdate.mockResolvedValueOnce(waitingRow);
    const res = await request(createTestApp()).post(leavePath).expect(200);
    expect(res.body).toEqual(leftBody);
    expect(ws.refreshSeatsAfterLeave).toHaveBeenCalledTimes(2);
    expect(log).toEqual(['refresh', 'refresh', 'broadcast lobby:game_joined']);
    expect(ws.broadcastLobbyEvent).toHaveBeenCalledTimes(1);
    expect(ws.broadcastLobbyEvent).toHaveBeenCalledWith('lobby:game_joined', {
      gameId,
      playerCount: 1,
    });
    expect(mockLoggerError).toHaveBeenCalledTimes(1);
    expect(mockLoggerError).toHaveBeenCalledWith(
      'Seat refresh failed after a committed leave',
      failureLog
    );
  });

  it('public game left empty: both refreshes reject: two calls, success answer, game_cancelled still broadcast', async () => {
    const { ws, log } = installSocketServer([
      { rejects: new Error('socket closed') },
      { rejects: new Error('socket closed') },
    ]);
    mockGameFindUnique.mockResolvedValueOnce(soleRow);
    mockGameUpdate.mockResolvedValueOnce(soleRow);
    const res = await request(createTestApp()).post(leavePath).expect(200);
    expect(res.body).toEqual(leftBody);
    expect(ws.refreshSeatsAfterLeave).toHaveBeenCalledTimes(2);
    expect(log).toEqual(['refresh', 'refresh', 'broadcast lobby:game_cancelled']);
    expect(ws.broadcastLobbyEvent).toHaveBeenCalledTimes(1);
    expect(ws.broadcastLobbyEvent).toHaveBeenCalledWith('lobby:game_cancelled', { gameId });
    expect(mockLoggerError).toHaveBeenCalledTimes(1);
    expect(mockLoggerError).toHaveBeenCalledWith(
      'Seat refresh failed after a committed leave',
      failureLog
    );
  });

  it('private game: both refreshes reject: two calls, success answer, remaining and leaving players notified once', async () => {
    const { ws, log } = installSocketServer([
      { rejects: new Error('socket closed') },
      { rejects: new Error('socket closed') },
    ]);
    mockGameFindUnique.mockResolvedValueOnce(privateShared);
    mockGameUpdate.mockResolvedValueOnce(privateRow);
    const res = await request(createTestApp()).post(leavePath).expect(200);
    expect(res.body).toEqual(leftBody);
    expect(ws.refreshSeatsAfterLeave).toHaveBeenCalledTimes(2);
    expect(log).toEqual(['refresh', 'refresh', 'notify']);
    expect(ws.notifyLobbyPlayers).toHaveBeenCalledTimes(1);
    expect(ws.notifyLobbyPlayers).toHaveBeenCalledWith(['host', joinerId]);
    expect(ws.broadcastLobbyEvent).not.toHaveBeenCalled();
    expect(mockLoggerError).toHaveBeenCalledTimes(1);
    expect(mockLoggerError).toHaveBeenCalledWith(
      'Seat refresh failed after a committed leave',
      failureLog
    );
  });

  it.each([
    ['a string', 'plain failure', 'plain failure'],
    ['undefined', 'undefined', undefined],
  ])(
    'public game: both refreshes reject with %s: logged error text is "%s", no throw',
    async (_title, loggedText, rejection) => {
      const { ws } = installSocketServer([{ rejects: rejection }, { rejects: rejection }]);
      mockGameFindUnique.mockResolvedValueOnce(sharedRow);
      mockGameUpdate.mockResolvedValueOnce(waitingRow);
      const res = await request(createTestApp()).post(leavePath).expect(200);
      expect(res.body).toEqual(leftBody);
      expect(ws.refreshSeatsAfterLeave).toHaveBeenCalledTimes(2);
      expect(mockLoggerError).toHaveBeenCalledTimes(1);
      expect(mockLoggerError).toHaveBeenCalledWith('Seat refresh failed after a committed leave', {
        gameId,
        userId: joinerId,
        error: loggedText,
      });
    }
  );

  it('public game: the two refreshes reject with different messages: the logged error is the second one', async () => {
    const { ws } = installSocketServer([
      { rejects: new Error('first failure') },
      { rejects: new Error('second failure') },
    ]);
    mockGameFindUnique.mockResolvedValueOnce(sharedRow);
    mockGameUpdate.mockResolvedValueOnce(waitingRow);
    await request(createTestApp()).post(leavePath).expect(200);
    expect(ws.refreshSeatsAfterLeave).toHaveBeenCalledTimes(2);
    expect(mockLoggerError).toHaveBeenCalledTimes(1);
    expect(mockLoggerError).toHaveBeenCalledWith('Seat refresh failed after a committed leave', {
      gameId,
      userId: joinerId,
      error: 'second failure',
    });
  });

  it('stale seats: the write fails with P2025: answers 409 GAME_SEATS_CHANGED and never refreshes', async () => {
    const { ws } = installSocketServer([]);
    mockGameFindUnique.mockResolvedValueOnce(sharedRow);
    mockGameUpdate.mockRejectedValueOnce(Object.assign(new Error('changed'), { code: 'P2025' }));
    const res = await request(createTestApp()).post(leavePath).expect(409);
    expect(res.body.error.code).toBe('GAME_SEATS_CHANGED');
    expect(ws.refreshSeatsAfterLeave).toHaveBeenCalledTimes(0);
    expect(ws.broadcastLobbyEvent).not.toHaveBeenCalled();
    expect(mockLoggerError).not.toHaveBeenCalled();
  });

  it('the write fails with another database error: still answers 500 with that message and never refreshes', async () => {
    const { ws } = installSocketServer([]);
    mockGameFindUnique.mockResolvedValueOnce(sharedRow);
    mockGameUpdate.mockRejectedValueOnce(new Error('database down'));
    const res = await request(createTestApp()).post(leavePath).expect(500);
    expect(res.body).toEqual({
      success: false,
      error: { code: 'SERVER_ERROR', message: 'database down' },
    });
    expect(ws.refreshSeatsAfterLeave).toHaveBeenCalledTimes(0);
    expect(mockLoggerError).not.toHaveBeenCalled();
  });

  it('active game: the resignation fails: still answers 503 and never refreshes seats', async () => {
    const { ws } = installSocketServer([]);
    ws.handlePlayerResignFromHttp.mockRejectedValueOnce(new Error('failed save'));
    mockGameFindUnique.mockResolvedValueOnce({ ...sharedRow, status: 'active' });
    const res = await request(createTestApp()).post(leavePath).expect(503);
    expect(res.body.error.code).toBe('SERVER_SERVICE_UNAVAILABLE');
    expect(ws.refreshSeatsAfterLeave).toHaveBeenCalledTimes(0);
    expect(mockGameUpdate).not.toHaveBeenCalled();
    expect(mockLoggerError).toHaveBeenCalledTimes(1);
    expect(mockLoggerError).toHaveBeenCalledWith(
      'Failed to route resignation through GameSession',
      {
        gameId,
        userId: joinerId,
        error: 'failed save',
      }
    );
  });

  it('no websocket server: leaving a waiting game answers the usual success body', async () => {
    mockGameFindUnique.mockResolvedValueOnce(sharedRow);
    mockGameUpdate.mockResolvedValueOnce(waitingRow);
    const res = await request(createTestApp()).post(leavePath).expect(200);
    expect(res.body).toEqual(leftBody);
    expect(mockLoggerError).not.toHaveBeenCalled();
  });
});
