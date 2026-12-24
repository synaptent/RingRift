import express from 'express';
import jwt from 'jsonwebtoken';
import request from 'supertest';
import { mockDb, prismaStub, resetPrismaMockDb } from '../utils/prismaTestUtils';

const mockSendPasswordResetEmail = jest.fn(async () => true);
const mockSendVerificationEmail = jest.fn(async () => true);

jest.mock('../../src/server/utils/email', () => ({
  sendVerificationEmail: (...args: unknown[]) => mockSendVerificationEmail(...args),
  sendPasswordResetEmail: (...args: unknown[]) => mockSendPasswordResetEmail(...args),
}));

jest.mock('../../src/server/utils/logger', () => {
  const logger = {
    info: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
    debug: jest.fn(),
  };
  const withRequestContext = (_req: unknown, meta: Record<string, unknown> = {}) => meta;
  const httpLogger = {
    info: (req: unknown, message: string, meta?: Record<string, unknown>) =>
      logger.info(message, withRequestContext(req, meta)),
    warn: (req: unknown, message: string, meta?: Record<string, unknown>) =>
      logger.warn(message, withRequestContext(req, meta)),
    error: (req: unknown, message: string, meta?: Record<string, unknown>) =>
      logger.error(message, withRequestContext(req, meta)),
    debug: (req: unknown, message: string, meta?: Record<string, unknown>) =>
      logger.debug(message, withRequestContext(req, meta)),
  };
  return {
    logger,
    httpLogger,
    withRequestContext,
    redactEmail: (email: string | null | undefined) => email ?? undefined,
    maskSensitiveData: (obj: unknown) => obj,
    maskHeaders: (headers: Record<string, string | string[] | undefined>) => headers,
    stream: { write: jest.fn() },
  };
});

jest.mock('../../src/server/middleware/rateLimiter', () => ({
  authRegisterRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  authPasswordResetRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  rateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
}));

const mockPrismaStub = prismaStub;

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: () => mockPrismaStub,
}));

jest.mock('bcryptjs', () => ({
  hash: jest.fn(async (password: string) => `hashed:${password}`),
  compare: jest.fn(async (password: string, hashed: string) => hashed === `hashed:${password}`),
}));

// Do NOT mock ../../src/server/middleware/auth: this regression verifies the real
// JWT signing and verification lifetime for "Remember me" sessions.
import authRoutes, { __testResetLoginLockoutState } from '../../src/server/routes/auth';
import { errorHandler } from '../../src/server/middleware/errorHandler';

const DAY_SECONDS = 24 * 60 * 60;
const DAY_MS = DAY_SECONDS * 1000;
const SEVEN_DAYS_SECONDS = 7 * DAY_SECONDS;
const THIRTY_DAYS_SECONDS = 30 * DAY_SECONDS;

const createTestApp = () => {
  const app = express();
  app.use(express.json());
  app.use('/api/auth', authRoutes);
  app.use(errorHandler);
  return app;
};

describe('Auth Remember-Me refresh JWT lifetime regression (RR83-2)', () => {
  let currentNowMs: number;
  let dateNowSpy: jest.SpyInstance<number, []>;

  beforeEach(() => {
    jest.clearAllMocks();
    resetPrismaMockDb();
    __testResetLoginLockoutState();

    currentNowMs = Date.UTC(2026, 0, 1, 0, 0, 0);
    dateNowSpy = jest.spyOn(Date, 'now').mockImplementation(() => currentNowMs);

    mockDb.users.push({
      id: 'user-remember-me',
      email: 'remember@example.com',
      username: 'rememberuser',
      passwordHash: 'hashed:CorrectPassword123',
      role: 'USER',
      isActive: true,
      emailVerified: true,
      createdAt: new Date(currentNowMs),
      deletedAt: null,
      tokenVersion: 0,
    });
  });

  afterEach(() => {
    dateNowSpy.mockRestore();
  });

  it('signs a 30-day refresh JWT on login with rememberMe=true and preserves 30-day expiry across /refresh past day 7', async () => {
    const app = createTestApp();

    const loginRes = await request(app)
      .post('/api/auth/login')
      .send({
        email: 'remember@example.com',
        password: 'CorrectPassword123',
        rememberMe: true,
      })
      .expect(200);

    const initialRefreshToken: string = loginRes.body.data.refreshToken;
    const initialDecoded = jwt.decode(initialRefreshToken) as jwt.JwtPayload | null;
    expect(initialDecoded).not.toBeNull();
    expect(typeof initialDecoded?.iat).toBe('number');
    expect(typeof initialDecoded?.exp).toBe('number');
    // Fails on unpatched origin/main (d375d1ffe) where exp - iat === 604800 (7d).
    expect((initialDecoded!.exp as number) - (initialDecoded!.iat as number)).toBe(
      THIRTY_DAYS_SECONDS
    );

    // Advance 8 days (past the 7-day default JWT lifetime, inside the 30-day Remember-Me window).
    currentNowMs += 8 * DAY_MS;

    const refreshRes = await request(app)
      .post('/api/auth/refresh')
      .send({ refreshToken: initialRefreshToken })
      .expect(200);

    const rotatedRefreshToken: string = refreshRes.body.data.refreshToken;
    const rotatedDecoded = jwt.decode(rotatedRefreshToken) as jwt.JwtPayload | null;
    expect(rotatedDecoded).not.toBeNull();
    expect((rotatedDecoded!.exp as number) - (rotatedDecoded!.iat as number)).toBe(
      THIRTY_DAYS_SECONDS
    );

    // Advance another 20 days (still within 30 days of rotation) to verify rotated JWT remains valid.
    currentNowMs += 20 * DAY_MS;

    await request(app)
      .post('/api/auth/refresh')
      .send({ refreshToken: rotatedRefreshToken })
      .expect(200);
  });

  it('keeps standard 7-day refresh JWT lifetime when rememberMe=false and rejects on day 8', async () => {
    const app = createTestApp();

    const loginRes = await request(app)
      .post('/api/auth/login')
      .send({
        email: 'remember@example.com',
        password: 'CorrectPassword123',
        rememberMe: false,
      })
      .expect(200);

    const initialRefreshToken: string = loginRes.body.data.refreshToken;
    const initialDecoded = jwt.decode(initialRefreshToken) as jwt.JwtPayload | null;
    expect(initialDecoded).not.toBeNull();
    expect((initialDecoded!.exp as number) - (initialDecoded!.iat as number)).toBe(
      SEVEN_DAYS_SECONDS
    );

    // Day 3 refresh succeeds and preserves 7-day lifetime.
    currentNowMs += 3 * DAY_MS;
    const midRefreshRes = await request(app)
      .post('/api/auth/refresh')
      .send({ refreshToken: initialRefreshToken })
      .expect(200);

    const rotatedRefreshToken: string = midRefreshRes.body.data.refreshToken;
    const rotatedDecoded = jwt.decode(rotatedRefreshToken) as jwt.JwtPayload | null;
    expect((rotatedDecoded!.exp as number) - (rotatedDecoded!.iat as number)).toBe(
      SEVEN_DAYS_SECONDS
    );

    // Advance 8 days past rotation -> rejected as expired.
    currentNowMs += 8 * DAY_MS;
    const expiredRes = await request(app)
      .post('/api/auth/refresh')
      .send({ refreshToken: rotatedRefreshToken })
      .expect(401);

    expect(expiredRes.body.error.code).toBe('AUTH_REFRESH_TOKEN_EXPIRED');
  });
});
