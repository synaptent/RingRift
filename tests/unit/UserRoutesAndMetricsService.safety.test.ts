import express from 'express';
import request from 'supertest';
import client from 'prom-client';
import { mockDb, prismaStub, resetPrismaMockDb } from '../utils/prismaTestUtils';

const mockGameFindMany = jest.fn(async () => []);
const mockPrismaStub = {
  ...prismaStub,
  game: {
    findMany: mockGameFindMany,
  },
};

jest.mock('../../src/server/middleware/rateLimiter', () => ({
  authRegisterRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  authPasswordResetRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  rateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  userSearchRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  userRatingRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  dataExportRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
}));

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: () => mockPrismaStub,
  withQueryTimeoutStrict: async <T>(promise: Promise<T>) => ({
    success: true as const,
    data: await promise,
  }),
}));

const mockGetRatingHistory = jest.fn();
jest.mock('../../src/server/services/RatingService', () => ({
  RatingService: {
    getRatingHistory: (...args: unknown[]) => mockGetRatingHistory(...args),
    getPlayerRating: jest.fn(),
  },
}));

let mockAuthUser = {
  id: 'auth-user-1',
  email: 'user1@example.com',
  username: 'user1',
  role: 'USER',
};

import userRoutes, { setWebSocketServer } from '../../src/server/routes/user';
import { errorHandler } from '../../src/server/middleware/errorHandler';
import { MetricsService, getMetricsService } from '../../src/server/services/MetricsService';

const createTestApp = () => {
  const app = express();
  app.use(express.json());
  app.use('/api/users', (req, _res, next) => {
    (req as { user?: typeof mockAuthUser }).user = mockAuthUser;
    next();
  });
  app.use('/api/users', userRoutes);
  app.use(errorHandler);
  return app;
};

describe('User routes safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    resetPrismaMockDb();
    setWebSocketServer(null);
    mockAuthUser = {
      id: 'auth-user-1',
      email: 'user1@example.com',
      username: 'user1',
      role: 'USER',
    };
    mockGetRatingHistory.mockResolvedValue({ history: [] });
  });

  afterEach(() => {
    setWebSocketServer(null);
  });

  it('still returns 200 and clears refreshToken cookie on DELETE /me even if wsServer.terminateUserSessions throws', async () => {
    mockDb.users.push({
      id: 'auth-user-1',
      email: 'user1@example.com',
      username: 'user1',
      passwordHash: 'hashed:Secret123',
      role: 'USER',
      rating: 1200,
      gamesPlayed: 0,
      gamesWon: 0,
      emailVerified: true,
      isActive: true,
      createdAt: new Date(),
      updatedAt: new Date(),
      tokenVersion: 0,
      deletedAt: null,
    });

    setWebSocketServer({
      terminateUserSessions: jest.fn(() => {
        throw new Error('ws broker unavailable');
      }),
    } as unknown as Parameters<typeof setWebSocketServer>[0]);

    const res = await request(createTestApp()).delete('/api/users/me').send({}).expect(200);
    expect(res.body.success).toBe(true);
    const setCookie = res.headers['set-cookie'];
    expect(setCookie).toBeDefined();
    expect(Array.isArray(setCookie) ? setCookie.join(';') : setCookie).toContain('refreshToken=;');
  });

  it('degrades gracefully on GET /stats when RatingService.getRatingHistory throws and clamps gamesLost/winRate', async () => {
    mockDb.users.push({
      id: 'auth-user-1',
      email: 'user1@example.com',
      username: 'user1',
      passwordHash: 'hashed:Secret123',
      role: 'USER',
      rating: 1350,
      // Out-of-sync counters: gamesWon > gamesPlayed
      gamesPlayed: 3,
      gamesWon: 5,
      emailVerified: true,
      isActive: true,
      createdAt: new Date(),
      updatedAt: new Date(),
    });
    mockGetRatingHistory.mockRejectedValueOnce(new Error('rating history db timeout'));

    const res = await request(createTestApp()).get('/api/users/stats').expect(200);
    expect(res.body.success).toBe(true);
    expect(res.body.data.stats.gamesLost).toBe(0);
    expect(res.body.data.stats.winRate).toBe(100);
    expect(res.body.data.stats.ratingHistory).toHaveLength(1);
    expect(res.body.data.stats.ratingHistory[0].rating).toBe(1350);
  });

  it('sanitizes Content-Disposition filename and clamps export stats in GET /me/export', async () => {
    const weirdId = 'user"evil;filename=pwn.sh';
    mockAuthUser = {
      id: weirdId,
      email: 'user1@example.com',
      username: 'user1',
      role: 'USER',
    };
    mockDb.users.push({
      id: weirdId,
      email: 'user1@example.com',
      username: 'user1',
      passwordHash: 'hashed:Secret123',
      role: 'USER',
      rating: 1200,
      gamesPlayed: 2,
      gamesWon: 4,
      emailVerified: true,
      isActive: true,
      createdAt: new Date(),
      updatedAt: new Date(),
    });

    const res = await request(createTestApp()).get('/api/users/me/export').expect(200);
    const disposition = String(res.headers['content-disposition'] ?? '');
    expect(disposition).not.toContain(';filename=pwn.sh');
    expect(disposition).toMatch(
      /^attachment; filename="ringrift-data-export-[a-zA-Z0-9_-]+\.json"$/
    );
    expect(res.body.statistics.losses).toBe(0);
    expect(res.body.statistics.winRate).toBe(100);
  });
});

describe('MetricsService safety regressions', () => {
  beforeEach(() => {
    MetricsService.resetInstance();
    client.register.clear();
  });

  afterAll(() => {
    MetricsService.resetInstance();
    client.register.clear();
  });

  it('ignores NaN, Infinity, and negative values in histograms so Prometheus _sum is never poisoned', async () => {
    const metrics = getMetricsService();

    metrics.recordHttpRequest('GET', '/api/games', 200, 0.25, 100, 200);
    metrics.recordHttpRequest('GET', '/api/games', 200, Number.NaN, Number.NaN, -10);
    metrics.recordHttpRequest(
      'GET',
      '/api/games',
      200,
      Number.POSITIVE_INFINITY,
      -5,
      Number.POSITIVE_INFINITY
    );
    metrics.recordGameEnded('pvp', Number.NaN);
    metrics.recordAIRequestDuration('mcts', 5, Number.NaN);
    metrics.recordLineDetection(-10);
    metrics.recordCaptureChainDepth(Number.POSITIVE_INFINITY);
    metrics.recordLockHoldDuration(Number.NaN);

    const output = await metrics.getMetrics();
    expect(output).not.toContain('NaN');
    expect(output).toMatch(/http_request_duration_seconds_sum\{[^}]*\} 0\.25/);
    expect(output).not.toContain('ringrift_capture_chain_depth_sum +Inf');
  });

  it('ignores non-finite values and clamps bounds on gauge setters', async () => {
    const metrics = getMetricsService();

    metrics.setOrchestratorErrorRate(0.25);
    metrics.setOrchestratorErrorRate(Number.NaN);
    metrics.setOrchestratorErrorRate(2.5);
    metrics.setOrchestratorRolloutPercentage(50);
    metrics.setOrchestratorRolloutPercentage(Number.NaN);
    metrics.setOrchestratorRolloutPercentage(-10);
    metrics.setActiveGames(5);
    metrics.setActiveGames(Number.NaN);
    metrics.setActiveUsers(-3);
    metrics.setWebSocketConnections(Number.POSITIVE_INFINITY);
    metrics.updateContractTestMetrics(-1, Number.NaN);

    const output = await metrics.getMetrics();
    expect(output).not.toContain('NaN');
    expect(output).toContain('ringrift_orchestrator_error_rate 1');
    expect(output).toContain('ringrift_orchestrator_rollout_percentage 0');
    expect(output).toContain('ringrift_games_active 5');
    expect(output).toContain('ringrift_users_active 0');
    expect(output).toContain('ringrift_contract_tests_passing 0');
  });

  it('normalizes fractional numPlayers to unknown in telemetry events', async () => {
    const metrics = getMetricsService();

    metrics.recordRulesUxEvent({
      type: 'help_open',
      boardType: 'square8',
      numPlayers: 2.5,
    });
    metrics.recordDifficultyCalibrationEvent({
      type: 'game_started',
      boardType: 'square8',
      numPlayers: 3.7,
      difficulty: 5,
      isCalibrationOptIn: true,
    });

    const output = await metrics.getMetrics();
    expect(output).not.toContain('num_players="2.5"');
    expect(output).not.toContain('num_players="3.7"');
    expect(output).toContain('num_players="unknown"');
  });

  it('preserves static lowercase route segments >= 8 chars like /register and /leaderboard in normalizePath', async () => {
    const metrics = getMetricsService();

    metrics.recordHttpRequest('POST', '/api/auth/register', 201, 0.05);
    metrics.recordHttpRequest('GET', '/api/users/leaderboard', 200, 0.05);
    metrics.recordHttpRequest('GET', '/api/games/cm4x7k2qa0000abcd1234wxyz', 200, 0.05);

    const output = await metrics.getMetrics();
    expect(output).toContain('path="/api/auth/register"');
    expect(output).toContain('path="/api/users/leaderboard"');
    expect(output).toContain('path="/api/games/:id"');
  });
});
